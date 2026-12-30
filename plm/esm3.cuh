#pragma once
#include "esmc.cuh"
#include <fstream>

// ESM3 Small Open, one unbatched sample with special tokens already present.
namespace esm3forward {
constexpr int C = 1536, Heads = 256;
struct Row {
  int seq, structure, ss8, sasa, function[8], residue[16], confidence, valid;
  float rotation[9], origin[3];
};
static_assert(sizeof(Row) == 42 * 4);

__global__ void encode(const Row* rows, float* x, int n, const float* seq, const float* avg,
                       const float* conf, const float* structure, const float* ss8, const float* sasa,
                       const float* function, const float* residue) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)n * C) return;
  const Row& r = rows[i / C];
  int d = (int)(i % C);
  float a = seq[r.seq * C + d] + avg[C + d] + conf[r.confidence * C + d] + structure[r.structure * C + d]
          + ss8[r.ss8 * C + d] + sasa[r.sasa * C + d] + function[((d / 192) * 260 + r.function[d / 192]) * 192 + d % 192];
  float sum = 0;
  for (int j : r.residue) if (j) sum += residue[j * C + d];
  x[i] = a + sum;
}

// Project five 3-vectors per head to a common frame. Distance queries and keys
// include translation. The head-major layout keeps keys contiguous within a warp.
template<int H>
__global__ void project(const Row* rows, const float* in, float3* out, int n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)n * H * 5) return;
  int r = (int)(i / (5 * H)), v = (int)(i % (5 * H));
  const Row& row = rows[r];
  const float* x = in + i * 3;
  float3 y;
  float* p = &y.x;
  for (int d = 0; d < 3; d++) {
    const float* a = row.rotation + 3 * d;
    p[d] = a[0] * x[0] + a[1] * x[1] + a[2] * x[2] + (v >= H * 3 ? row.origin[d] : 0.f);
  }
  out[(size_t)v * n + r] = y;
}

__device__ inline float reduce(float x) {
  for (int i=16; i; i>>=1) x += __shfl_down_sync(0xffffffff, x, i);
  return x;
}

// One warp per query and head, online softmax with no quadratic score allocation.
// Optional compacted validIdx[0..nValid) skips unframed residues in both queries and keys (only when window == n).
template<int H>
__global__ void geometry(const Row* __restrict__ rows, const float3* __restrict__ vectors, float* __restrict__ out,
                         int n, int window, const float* __restrict__ rotationScale,
                         const float* __restrict__ distanceScale, const int* __restrict__ validIdx = nullptr,
                         int nValid = 0) {
  const bool useValid = (validIdx != nullptr && window == n);
  size_t warp = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int h = (int)(warp % H), qIdx = (int)(warp / H), lane = threadIdx.x & 31;
  int r = 0;
  if (useValid) {
    if (qIdx >= nValid) return;
    r = __ldg(validIdx + qIdx);
  } else {
    if (qIdx >= n) return;
    r = qIdx;
  }
  float* dst = out + 3 * ((size_t)r * H + h);
  if (!rows[r].valid) {
    if (!lane) dst[0] = dst[1] = dst[2] = 0.f;
    return;
  }
  const float3* base = vectors + (size_t)h * n;
  size_t stride = (size_t)H * n;
  float3 q = base[r], u = base[3 * stride + r];
  float rs = log1pf(expf(__ldg(rotationScale + h))) / sqrtf(3.f);
  float ds = log1pf(expf(__ldg(distanceScale + h))) / sqrtf(3.f);
  float m = -INFINITY, z = 0.f, x = 0.f, y = 0.f, b = 0.f;
  if (useValid) {
    for (int idx = lane; idx < nValid; idx += 32) {
      int k = __ldg(validIdx + idx);
      float3 a = base[stride + k], v = base[2 * stride + k], t = base[4 * stride + k];
      float dx = u.x - t.x, dy = u.y - t.y, dz = u.z - t.z;
      float s = rs * (q.x * a.x + q.y * a.y + q.z * a.z) - ds * sqrtf(dx * dx + dy * dy + dz * dz);
      float next = fmaxf(m, s), old = expf(m - next), w = expf(s - next);
      x = x * old + w * v.x; y = y * old + w * v.y; b = b * old + w * v.z; z = z * old + w; m = next;
    }
  } else {
    int start = (r / window) * window;
    for (int k = start + lane; k < start + window; k += 32) {
      if (!rows[k].valid) continue;
      float3 a = base[stride + k], v = base[2 * stride + k], t = base[4 * stride + k];
      float dx = u.x - t.x, dy = u.y - t.y, dz = u.z - t.z;
      float s = rs * (q.x * a.x + q.y * a.y + q.z * a.z) - ds * sqrtf(dx * dx + dy * dy + dz * dz);
      float next = fmaxf(m, s), old = expf(m - next), w = expf(s - next);
      x = x * old + w * v.x; y = y * old + w * v.y; b = b * old + w * v.z; z = z * old + w; m = next;
    }
  }
  float top = m;
  for (int i = 16; i; i >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffff, top, i));
  float f = expf(m - top);
  z = reduce(z * f); x = reduce(x * f); y = reduce(y * f); b = reduce(b * f);
  if (!lane) {
    for (int d = 0; d < 3; ++d) {
      const float* a = rows[r].rotation + d;
      dst[d] = (a[0] * x + a[3] * y + a[6] * b) / z;
    }
  }
}

__global__ void addBias(float* x, const float* bias, int count, int width, bool gelu) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=count) return;
  float a=x[i]+(bias ? bias[i%width] : 0.f);
  x[i]=gelu ? 0.5f*a*(1.f+erff(a*0.7071067811865475f)) : a;
}

inline void geometricBlock(float* x, const Row* rows, const Esmc& e, bool bf16,
                           const int* validIdx = nullptr, int nValid = 0) {
  int n = e.rows;
  float* proj = scratch<float>("geom.proj", (size_t)n * 3840);
  auto* vec = scratch<float3>("geom.vectors", (size_t)n * 1280);
  float* ctx = scratch<float>("geom.ctx", (size_t)n * 768);
  if (bf16) {
    auto* normb = scratch<__nv_bfloat16>("geom.normbf", (size_t)n * C);
    layerNorm<__nv_bfloat16>(x, normb, n, C, Cw("geom/s_norm"), nullptr);
    linear(normb, proj, n, C, 3840, towerKey("geom/proj"));
  } else {
    float* norm = scratch<float>("geom.norm", (size_t)n * C);
    layerNorm(x, norm, n, C, Cw("geom/s_norm"), nullptr);
    towerGemm(norm, "geom/proj", proj, n, C, 3840, 0.f, 1.f, false);
  }
  project<Heads><<<blocks((size_t)n * 1280), 256, 0, STREAM>>>(rows, proj, vec, n);
  if (validIdx) {
    if (nValid < n) CK(cudaMemsetAsync(ctx, 0, (size_t)n * 768 * sizeof(float), STREAM));
    if (nValid > 0) {
      geometry<Heads><<<blocks((size_t)nValid * Heads * 32), 256, 0, STREAM>>>(
          rows, vec, ctx, n, n, Cw("geom/rotation_scale_per_head"),
          Cw("geom/distance_scale_per_head"), validIdx, nValid);
    }
  } else {
    geometry<Heads><<<blocks((size_t)n * Heads * 32), 256, 0, STREAM>>>(
        rows, vec, ctx, n, n, Cw("geom/rotation_scale_per_head"),
        Cw("geom/distance_scale_per_head"));
  }
  towerGemm(ctx, "geom/out_proj", x, n, 768, C, 1.f, 1.f / e.residualScale, bf16);
}

inline const float* backbone(const std::vector<Row>& host, bool bf16) {
  int n = (int)host.size();
  std::vector<int> hValid;
  hValid.reserve(n);
  auto check=[](int id,int limit) {
    if (id<0 || id>=limit) throw std::runtime_error("invalid ESM3 track id");
  };
  for (int i = 0; i < n; ++i) {
    const Row& r = host[i];
    check(r.seq,64); check(r.structure,4101); check(r.ss8,11); check(r.sasa,19);
    check(r.confidence,2); check(r.valid,2);
    for (int v:r.function) check(v,260);
    for (int v:r.residue) check(v,1478);
    if (r.valid) hValid.push_back(i);
  }
  const bool framed = !hValid.empty();
  // Compacted valid-index dispatch skips unframed queries/keys on the BF16 fast path; keep --f32 / FP32
  // fallback on the contiguous k loop so FP32 online-softmax reduction order remains bit-identical.
  const bool compactValid = bf16 && framed && hValid.size() * 4 < (size_t)n * 3;
  auto* rows=scratch<Row>("tracks.rows",n);
  CK(cudaMemcpyAsync(rows,host.data(),host.size()*sizeof(Row),cudaMemcpyHostToDevice,STREAM));
  int* validIdx = nullptr;
  if (compactValid) {
    validIdx = scratch<int>("geom.valid", hValid.size());
    CK(cudaMemcpyAsync(validIdx, hValid.data(), hValid.size() * sizeof(int), cudaMemcpyHostToDevice, STREAM));
  }
  float* x=scratch<float>("tracks.x",(size_t)n*C);
  encode<<<blocks((size_t)n*C),256,0,STREAM>>>(rows,x,n,Cw("embed/weights"),Cw("tracks/plddt"),
      Cw("tracks/structure_per_res_plddt"),Cw("tracks/structure_tokens"),Cw("tracks/ss8"),
      Cw("tracks/sasa"),Cw("tracks/function"),Cw("tracks/residue"));
  Esmc e{n,C,24,4096,48,0,float(sqrt(48./36.))};
  float2* rope = nullptr;
  if (bf16) {
    rope = scratch<float2>("tracks.rope", (size_t)n * 32);
    esmcRopeTableK<<<blocks((size_t)n * 32), 256, 0, STREAM>>>(rope, n);
  }
  int* chain=scratch<int>("tracks.chain",n);
  CK(cudaMemsetAsync(chain,0,(size_t)n*sizeof(int),STREAM));
  struct OneChainGuard {
    bool prev = ESMC_ONE_CHAIN;
    OneChainGuard() { ESMC_ONE_CHAIN = true; }
    ~OneChainGuard() { ESMC_ONE_CHAIN = prev; }
  } oneChainGuard;
  for (int l=0; l<e.layers; ++l)
    esmcBlock(e,x,chain,l,rope,false,[&](float* state) {
      if (!l && framed) geometricBlock(state,rows,e,bf16,validIdx,(int)hValid.size());
    },bf16);
  return x;
}

}  // namespace esm3forward
