// ipa90_tu.cu - Dedicated TU for Track A10-1 exact FP32 StructureModule IPA kernels.
//   Specialized for AF2 standard IPA geometry: Hh=12, Cs=16, Pq=4, Pv=8, C2=128.
//   Opt-out: -DLF_AF2_IPA90=0.
// Adapted from af2/src/structure.cuh (Beer-Ware License Rev. 42).
#define LF_TLS thread_local
#define LF_IPA90_TU 1
#include "ipa90.h"

#if defined(__CUDA_ARCH_FEAT_SM90_ALL) || (LF_AF2_IPA_NONHOPPER && defined(__CUDA_ARCH__) && \
    (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 890 || (!defined(LF_AF2_IPA_SM8X_DEFAULT) && __CUDA_ARCH__ >= 800)))
#define LF_IPA90_DEVICE 1
#else
#define LF_IPA90_DEVICE 0
#endif
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cmath>

#ifndef LF_AF2_IPA_KS_SWIZZLE
#define LF_AF2_IPA_KS_SWIZZLE 1
#endif

namespace ipa90 {

namespace {

constexpr int HH = 12, CS = 16, PQ = 4, PV = 8, C2 = 128;

// Permute float4 columns within a scalar-key row. Eight consecutive keys then
// hit all eight four-bank groups instead of only two; the cooperative stores
// stay conflict-free too. No extra SMEM or floating-point operations.
__device__ __forceinline__ int ksVecCol(int k, int c4) {
#if LF_AF2_IPA_KS_SWIZZLE
  return c4 ^ ((k >> 1) & 3);
#else
  return c4;
#endif
}

__device__ __forceinline__ void rapply(const float* r, const float* p, float* o) {
  for (int a = 0; a < 3; ++a)
    o[a] = r[a * 3] * p[0] + r[a * 3 + 1] * p[1] + r[a * 3 + 2] * p[2] + r[9 + a];
}
__device__ __forceinline__ void rapplyInv(const float* r, const float* p, float* o) {
  float d[3] = {p[0] - r[9], p[1] - r[10], p[2] - r[11]};
  for (int a = 0; a < 3; ++a)
    o[a] = r[a] * d[0] + r[3 + a] * d[1] + r[6 + a] * d[2];
}

// 1. Transpose b2d[L, L, 12] -> b2dT[12, L, L] (once per structureModule call).
//    Grid: (ceil(L/32), L), Block: 128 threads.
__global__ void __launch_bounds__(128, 4)
ipaTransposeB2dK(const float* __restrict__ b2d, float* __restrict__ b2dT, int L) {
#if LF_IPA90_DEVICE
  __shared__ float tile[32][HH + 1];
  const int k0 = (int)blockIdx.x * 32;
  const int q  = (int)blockIdx.y;
  const int kt = min(32, L - k0);
  const int tid = (int)threadIdx.x;
  const float* src = b2d + ((size_t)q * L + k0) * HH;
  for (int i = tid; i < kt * HH; i += 128) {
    const int k = i / HH, h = i - k * HH;
    tile[k][h] = __ldg(src + i);
  }
  __syncthreads();
  const int warp = tid >> 5, lane = tid & 31;
  if (lane < kt) {
#pragma unroll
    for (int h = warp; h < HH; h += 4) {
      b2dT[((size_t)h * L + q) * L + k0 + lane] = tile[lane][h];
    }
  }
#else
  if (threadIdx.x == 0) __trap();      // (launched on Hopper alone)
#endif
}

// 2. Unpack IPA projection into head-major [Hh, L, D] layout for unit-stride coalesced key/value loads.
__global__ void __launch_bounds__(256, 4)
ipaUnpackHeadMajorK(const float* __restrict__ proj,
                    float* __restrict__ qs, float* __restrict__ ks, float* __restrict__ vs,
                    const float* __restrict__ bias, const float* __restrict__ rig,
                    float* __restrict__ qp, float* __restrict__ kp, float* __restrict__ vp,
                    int L, float qScale) {
#if LF_IPA90_DEVICE
  constexpr int Ws = HH * CS;          // 192
  constexpr int Wqp = HH * 3 * PQ;     // 144
  constexpr int Wvp = HH * 3 * PV;     // 288
  constexpr int Wipa = 3 * Ws + 2 * Wqp + Wvp;  // 1152
  constexpr int pts = HH * (2 * PQ + PV);       // 192
  constexpr int work = 3 * Ws;                  // 576
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)L * work) return;
  const int i = (int)(t / work), k = (int)(t - (size_t)i * work);
  const float* row = proj + (size_t)i * Wipa;
  {
    const float v = __ldg(row + k) + __ldg(bias + k);
    if (k < Ws) {
      const int h = k >> 4, c = k & 15;
      qs[((size_t)h * L + i) * CS + c] = v * qScale;
    } else if (k < 2 * Ws) {
      const int u = k - Ws, h = u >> 4, c = u & 15;
      ks[((size_t)h * L + i) * CS + c] = v;
    } else {
      const int u = k - 2 * Ws, h = u >> 4, c = u & 15;
      vs[((size_t)h * L + i) * CS + c] = v;
    }
  }
  if (k < pts) {
    const float* rg = rig + (size_t)i * 12;
    if (k < HH * PQ) {
      const int h = k >> 2, p = k & 3, boff = 3 * Ws + h * 3 * PQ;
      const float* r = row + boff;
      float loc[3] = {__ldg(r + p) + __ldg(bias + boff + p),
                      __ldg(r + PQ + p) + __ldg(bias + boff + PQ + p),
                      __ldg(r + 2 * PQ + p) + __ldg(bias + boff + 2 * PQ + p)}, g[3];
      rapply(rg, loc, g);
      float* dst = qp + (((size_t)h * L + i) * PQ + p) * 3;
      dst[0] = g[0]; dst[1] = g[1]; dst[2] = g[2];
    } else if (k < 2 * HH * PQ) {
      const int kpIdx = k - HH * PQ, h = kpIdx >> 2, p = kpIdx & 3, boff = 3 * Ws + Wqp + h * 3 * PQ;
      const float* r = row + boff;
      float loc[3] = {__ldg(r + p) + __ldg(bias + boff + p),
                      __ldg(r + PQ + p) + __ldg(bias + boff + PQ + p),
                      __ldg(r + 2 * PQ + p) + __ldg(bias + boff + 2 * PQ + p)}, g[3];
      rapply(rg, loc, g);
      float* dst = kp + (((size_t)h * L + i) * PQ + p) * 3;
      dst[0] = g[0]; dst[1] = g[1]; dst[2] = g[2];
    } else {
      const int vpIdx = k - 2 * HH * PQ, h = vpIdx >> 3, p = vpIdx & 7, boff = 3 * Ws + 2 * Wqp + h * 3 * PV;
      const float* r = row + boff;
      float loc[3] = {__ldg(r + p) + __ldg(bias + boff + p),
                      __ldg(r + PV + p) + __ldg(bias + boff + PV + p),
                      __ldg(r + 2 * PV + p) + __ldg(bias + boff + 2 * PV + p)}, g[3];
      rapply(rg, loc, g);
      float* dst = vp + (((size_t)h * L + i) * PV + p) * 3;
      dst[0] = g[0]; dst[1] = g[1]; dst[2] = g[2];
    }
  }
#else
  if (threadIdx.x == 0) __trap();      // (launched on Hopper alone)
#endif
}

// 3. Tiled-SMEM IPA weights + softmax: 8 warps = 8 queries of the SAME head h share BK=64 keys in SMEM,
//    unit-stride b2dT[h, q, k], and SMEM srow[8][L_pad] (for L <= 1536) eliminating attn readback!
//    Grid: (ceil(L/8), 12), Block: 256 threads.
constexpr int W_BK = 64;
constexpr int W_SMEM_LMAX = 1536;

__global__ void __launch_bounds__(256, 2)
ipaWeightsTileK(const float* __restrict__ qs, const float* __restrict__ ks,
                const float* __restrict__ qp, const float* __restrict__ kp,
                const float* __restrict__ b2dT, const float* __restrict__ pw,
                const float* __restrict__ seqMask, float* __restrict__ attn,
                int L, int srowStride) {
#if LF_IPA90_DEVICE
  extern __shared__ __align__(16) uint8_t smem[];
  float* sKs   = reinterpret_cast<float*>(smem);                        // 64 * 16 = 4096 B
  float* sKp   = sKs + W_BK * CS;                                       // 64 * 12 = 3072 B
  float* sMask = sKp + W_BK * (3 * PQ);                                 // 64      =  256 B
  float* sRow0 = sMask + W_BK;                                          // 8 * srowStride floats (if > 0)

  const int tid  = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int h    = (int)blockIdx.y;
  const int q    = (int)blockIdx.x * 8 + warp;
  const bool qOk = (q < L);

  float* row = qOk ? (attn + ((size_t)q * HH + h) * L) : nullptr;
  float* sr  = (srowStride > 0) ? (sRow0 + (size_t)warp * srowStride) : row;
  const float* bRow = qOk ? (b2dT + ((size_t)h * L + q) * L) : nullptr;
  const float w = __ldg(pw + h);
  const float invSqrt3 = sqrtf(1.f / 3.f);

  float4 qv0 = make_float4(0,0,0,0), qv1 = qv0, qv2 = qv0, qv3 = qv0;
  float4 qp0 = qv0, qp1 = qv0, qp2 = qv0;
  float sq = 0.f;
  if (qOk) {
    const float4* qsh = reinterpret_cast<const float4*>(qs + ((size_t)h * L + q) * CS);
    qv0 = __ldg(qsh); qv1 = __ldg(qsh + 1); qv2 = __ldg(qsh + 2); qv3 = __ldg(qsh + 3);
    const float4* qph = reinterpret_cast<const float4*>(qp + ((size_t)h * L + q) * 12);
    qp0 = __ldg(qph); qp1 = __ldg(qph + 1); qp2 = __ldg(qph + 2);
    sq  = __ldg(seqMask + q);
  }

  const float* ksHead = ks + (size_t)h * L * CS;
  const float* kpHead = kp + (size_t)h * L * 12;
  float mx = -INFINITY;

  for (int k0 = 0; k0 < L; k0 += W_BK) {
    const int kt = min(W_BK, L - k0);
    // Load sKs: 256 float4s (1 per thread)
    {
      const int kk = tid >> 2, c4 = tid & 3;
      if (kk < kt)
        reinterpret_cast<float4*>(sKs + kk * CS)[ksVecCol(kk, c4)] =
            __ldg(reinterpret_cast<const float4*>(ksHead + (size_t)(k0 + kk) * CS) + c4);
    }
    // Load sKp: 192 float4s
    if (tid < W_BK * 3) {
      const int kk = tid / 3, c4 = tid - kk * 3;
      if (kk < kt)
        reinterpret_cast<float4*>(sKp + kk * 12)[c4] =
            __ldg(reinterpret_cast<const float4*>(kpHead + (size_t)(k0 + kk) * 12) + c4);
    }
    // Load sMask: 64 floats
    if (tid < kt) sMask[tid] = __ldg(seqMask + k0 + tid);
    __syncthreads();

    if (qOk) {
#pragma unroll
      for (int kk = lane; kk < kt; kk += 32) {
        const float4* kpk = reinterpret_cast<const float4*>(sKp + kk * 12);
        const float4 kp0 = kpk[0], kp1 = kpk[1], kp2 = kpk[2];
        float d2 = 0.f, dx, dy, dz;
        dx = qp0.x - kp0.x; dy = qp0.y - kp0.y; dz = qp0.z - kp0.z; d2 += dx * dx + dy * dy + dz * dz;
        dx = qp0.w - kp0.w; dy = qp1.x - kp1.x; dz = qp1.y - kp1.y; d2 += dx * dx + dy * dy + dz * dz;
        dx = qp1.z - kp1.z; dy = qp1.w - kp1.w; dz = qp2.x - kp2.x; d2 += dx * dx + dy * dy + dz * dz;
        dx = qp2.y - kp2.y; dy = qp2.z - kp2.z; dz = qp2.w - kp2.w; d2 += dx * dx + dy * dy + dz * dz;
        const float4* ksk = reinterpret_cast<const float4*>(sKs + kk * CS);
        const float4 v0 = ksk[ksVecCol(kk, 0)], v1 = ksk[ksVecCol(kk, 1)];
        const float4 v2 = ksk[ksVecCol(kk, 2)], v3 = ksk[ksVecCol(kk, 3)];
        float sc = qv0.x * v0.x + qv0.y * v0.y + qv0.z * v0.z + qv0.w * v0.w
                 + qv1.x * v1.x + qv1.y * v1.y + qv1.z * v1.z + qv1.w * v1.w
                 + qv2.x * v2.x + qv2.y * v2.y + qv2.z * v2.z + qv2.w * v2.w
                 + qv3.x * v3.x + qv3.y * v3.y + qv3.z * v3.z + qv3.w * v3.w;
        float s = -0.5f * w * d2;
        s += sc + __ldg(bRow + k0 + kk);
        s -= 1e5f * (1.f - sq * sMask[kk]);
        s *= invSqrt3;
        sr[k0 + kk] = s;
        mx = fmaxf(mx, s);
      }
    }
    __syncthreads();
  }

  if (!qOk) return;
  for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
  float sum = 0.f;
  for (int k = lane; k < L; k += 32) {
    const float e = __expf(sr[k] - mx);
    sr[k] = e;
    sum += e;
  }
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  const float invSum = 1.f / sum;
  for (int k = lane; k < L; k += 32) row[k] = sr[k] * invSum;
#else
  if (threadIdx.x == 0) __trap();      // (launched on Hopper alone)
#endif
}

// 4. Tiled-SMEM IPA scalar & point outputs: 8 warps = 8 queries of the SAME head h share BK=64 vs/vp in SMEM!
//    Grid: (ceil(L/8), 12), Block: 256 threads.
__global__ void __launch_bounds__(256, 4)
ipaOutputsTileK(const float* __restrict__ attn, const float* __restrict__ vs,
                const float* __restrict__ vp, const float* __restrict__ rig,
                float* __restrict__ final_, int L, int C2in) {
#if LF_IPA90_DEVICE
  __shared__ float sVs[W_BK][CS];       // 4096 B
  __shared__ float sVp[W_BK][3 * PV];   // 6144 B
  __shared__ float sA[8][W_BK];         // 2048 B
  __shared__ float sp[8][3 * PV];       //  768 B

  const int tid  = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int h    = (int)blockIdx.y;
  const int q    = (int)blockIdx.x * 8 + warp;
  const bool qOk = (q < L);

  const float* aRow   = qOk ? (attn + ((size_t)q * HH + h) * L) : nullptr;
  const float* vsHead = vs + (size_t)h * L * CS;
  const float* vpHead = vp + (size_t)h * L * (3 * PV);

  float g0 = 0.f, g1 = 0.f;
  for (int k0 = 0; k0 < L; k0 += W_BK) {
    const int kt = min(W_BK, L - k0);
    // Load sVs: 256 float4s
    {
      const int kk = tid >> 2, c4 = tid & 3;
      if (kk < kt)
        reinterpret_cast<float4*>(sVs[kk])[c4] =
            __ldg(reinterpret_cast<const float4*>(vsHead + (size_t)(k0 + kk) * CS) + c4);
    }
    // Load sVp: 384 float4s (64 * 6)
    for (int i = tid; i < kt * 6; i += 256) {
      const int kk = i / 6, c4 = i - kk * 6;
      reinterpret_cast<float4*>(sVp[kk])[c4] =
          __ldg(reinterpret_cast<const float4*>(vpHead + (size_t)(k0 + kk) * (3 * PV)) + c4);
    }
    // Load sA[warp][0..kt-1]
    if (qOk) {
      if (lane < kt) sA[warp][lane] = __ldg(aRow + k0 + lane);
      if (lane + 32 < kt) sA[warp][lane + 32] = __ldg(aRow + k0 + lane + 32);
    }
    __syncthreads();

    if (qOk) {
      if (lane < 16) {
#pragma unroll 8
        for (int k = 0; k < kt; ++k) g0 += sA[warp][k] * sVs[k][lane];
      } else if (lane < 24) {
        const int c = lane - 16;
#pragma unroll 8
        for (int k = 0; k < kt; ++k) g0 += sA[warp][k] * sVp[k][c];
      } else {
        const int c0 = lane - 16, c1 = lane - 8;
#pragma unroll 8
        for (int k = 0; k < kt; ++k) {
          const float ak = sA[warp][k];
          g0 += ak * sVp[k][c0];
          g1 += ak * sVp[k][c1];
        }
      }
    }
    __syncthreads();
  }

  if (!qOk) return;
  const int Fw = HH * CS + 4 * HH * PV + HH * C2in;
  float* f = final_ + (size_t)q * Fw;
  if (lane < 16) f[h * CS + lane] = g0;
  else sp[warp][lane - 16] = g0;
  if (lane >= 24) sp[warp][lane - 8] = g1;
  __syncwarp();
  if (lane < PV) {
    const int p = lane;
    float g[3] = {sp[warp][p * 3], sp[warp][p * 3 + 1], sp[warp][p * 3 + 2]}, loc[3];
    rapplyInv(rig + (size_t)q * 12, g, loc);
    const int base = HH * CS, idx = h * PV + p;
    f[base + idx] = loc[0];
    f[base + HH * PV + idx] = loc[1];
    f[base + 2 * HH * PV + idx] = loc[2];
    f[base + 3 * HH * PV + idx] = sqrtf(fmaxf(loc[0] * loc[0] + loc[1] * loc[1] + loc[2] * loc[2], 1e-16f));
  }
#else
  if (threadIdx.x == 0) __trap();      // (launched on Hopper alone)
#endif
}

// 5. Vectorized float4 + 4-warp K-split IPA pair term (Hh=12, C2=128):
//    Grid: L blocks (1 query/block), Block: 128 threads (4 warps x 32 lanes x float4 = 128 channels!).
constexpr int PT_KT = 256;
__global__ void __launch_bounds__(128, 4)
ipaPairTermFastK(const float* __restrict__ attn, const float* __restrict__ act2d,
                 float* __restrict__ final_, int L) {
#if LF_IPA90_DEVICE
  __shared__ float as[HH][PT_KT];
  __shared__ float4 red[4][4][32];  // 4 warps x 4 heads x 32 float4 = 8 KB

  const int q    = (int)blockIdx.x;
  const int tid  = (int)threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int c4   = lane;

  float4 acc[HH];
#pragma unroll
  for (int h = 0; h < HH; ++h) acc[h] = make_float4(0.f, 0.f, 0.f, 0.f);

  for (int k0 = 0; k0 < L; k0 += PT_KT) {
    const int kt = min(PT_KT, L - k0);
    for (int t = tid; t < HH * kt; t += 128) {
      const int h = t / kt, k = t - h * kt;
      as[h][k] = __ldg(attn + ((size_t)q * HH + h) * L + k0 + k);
    }
    __syncthreads();

    const float4* a2d = reinterpret_cast<const float4*>(act2d + ((size_t)q * L + k0) * C2) + c4;
#pragma unroll 4
    for (int k = warp; k < kt; k += 4) {
      const float4 v = __ldg(a2d + (size_t)k * 32);
#pragma unroll
      for (int h = 0; h < HH; ++h) {
        const float a = as[h][k];
        acc[h].x = fmaf(a, v.x, acc[h].x);
        acc[h].y = fmaf(a, v.y, acc[h].y);
        acc[h].z = fmaf(a, v.z, acc[h].z);
        acc[h].w = fmaf(a, v.w, acc[h].w);
      }
    }
    __syncthreads();
  }

  constexpr int Fw = HH * CS + 4 * HH * PV + HH * C2;
  float4* dst = reinterpret_cast<float4*>(final_ + (size_t)q * Fw + HH * CS + 4 * HH * PV) + c4;
#pragma unroll
  for (int hg = 0; hg < 3; ++hg) {
#pragma unroll
    for (int j = 0; j < 4; ++j) red[warp][j][lane] = acc[hg * 4 + j];
    __syncthreads();
    {
      const int h = hg * 4 + warp;
      const float4 r0 = red[0][warp][lane], r1 = red[1][warp][lane];
      const float4 r2 = red[2][warp][lane], r3 = red[3][warp][lane];
      dst[(size_t)h * 32] = make_float4(r0.x + r1.x + r2.x + r3.x,
                                        r0.y + r1.y + r2.y + r3.y,
                                        r0.z + r1.z + r2.z + r3.z,
                                        r0.w + r1.w + r2.w + r3.w);
    }
    if (hg < 2) __syncthreads();
  }
#else
  if (threadIdx.x == 0) __trap();      // (launched on Hopper alone)
#endif
}

std::atomic<int> gWeightsAttrSet[64]{};

}  // namespace

bool tu_nonHopperOk() {
  cudaFuncAttributes attr{};
  cudaError_t err = cudaFuncGetAttributes(&attr, ipaWeightsTileK);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
#if defined(LF_AF2_IPA_SM8X_DEFAULT)
  if (attr.ptxVersion != 80 && attr.ptxVersion != 89) return false;
#else
  if (attr.ptxVersion < 80) return false;
#endif
  int dev = 0, optin = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  constexpr int maxSmem = (W_BK * (CS + 3 * PQ + 1) + 8 * W_SMEM_LMAX) * (int)sizeof(float);
  if (optin < maxSmem) return false;
  err = cudaFuncSetAttribute(ipaWeightsTileK, cudaFuncAttributeMaxDynamicSharedMemorySize, maxSmem);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (dev >= 0 && dev < 64) gWeightsAttrSet[dev].store(1, std::memory_order_release);
  return true;
}

void tu_transposeB2d(const float* b2d, float* b2dT, int L, cudaStream_t stream) {
  dim3 grid((unsigned)((L + 31) / 32), (unsigned)L);
  ipaTransposeB2dK<<<grid, 128, 0, stream>>>(b2d, b2dT, L);
}

void tu_unpackHeadMajor(const float* proj, float* qs, float* ks, float* vs,
                        const float* bias, const float* rig,
                        float* qp, float* kp, float* vp,
                        int L, float qScale, cudaStream_t stream) {
  const size_t total = (size_t)L * (3 * HH * CS);
  ipaUnpackHeadMajorK<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(
      proj, qs, ks, vs, bias, rig, qp, kp, vp, L, qScale);
}

void tu_weightsTile(const float* qs, const float* ks, const float* qp, const float* kp,
                    const float* b2dT, const float* pw, const float* seqMask,
                    float* attn, int L, cudaStream_t stream) {
  constexpr int baseSmem = W_BK * (CS + 3 * PQ + 1) * (int)sizeof(float);
  constexpr int maxSmem  = (W_BK * (CS + 3 * PQ + 1) + 8 * W_SMEM_LMAX) * (int)sizeof(float);
  int srowStride = (L <= W_SMEM_LMAX) ? ((L + 7) & ~7) : 0;
  int smemBytes  = baseSmem + 8 * srowStride * (int)sizeof(float);
  if (smemBytes > 49152) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
      (void)cudaGetLastError();
      srowStride = 0;
      smemBytes = baseSmem;
    } else {
      int st = (dev >= 0 && dev < 64) ? gWeightsAttrSet[dev].load(std::memory_order_acquire) : 0;
      if (st == 0) {
        cudaError_t err = cudaFuncSetAttribute(ipaWeightsTileK, cudaFuncAttributeMaxDynamicSharedMemorySize, maxSmem);
        if (err != cudaSuccess) {
          (void)cudaGetLastError();
          st = 2;
        } else {
          st = 1;
        }
        if (dev >= 0 && dev < 64) gWeightsAttrSet[dev].store(st, std::memory_order_release);
      }
      if (st != 1) {
        srowStride = 0;
        smemBytes = baseSmem;
      }
    }
  }
  dim3 grid((unsigned)((L + 7) / 8), (unsigned)HH);
  ipaWeightsTileK<<<grid, 256, smemBytes, stream>>>(qs, ks, qp, kp, b2dT, pw, seqMask, attn, L, srowStride);
}

void tu_outputsTile(const float* attn, const float* vs, const float* vp, const float* rig,
                    float* final_, int L, int C2in, cudaStream_t stream) {
  dim3 grid((unsigned)((L + 7) / 8), (unsigned)HH);
  ipaOutputsTileK<<<grid, 256, 0, stream>>>(attn, vs, vp, rig, final_, L, C2in);
}

void tu_pairTermFast(const float* attn, const float* act2d, float* final_,
                     int L, cudaStream_t stream) {
  ipaPairTermFastK<<<(unsigned)L, 128, 0, stream>>>(attn, act2d, final_, L);
}

}  // namespace ipa90
