// tribg16_tu.cu - Standalone translation unit for TriBG16 / Adaptive Per-Row Cauchy-Schwarz
// Triangle Attention (Zero-Retile Native-d8 Volta sm_70 m8n8k4).
// Compiled out completely when LF_TRIBG16 == 0 (0-byte diff).
// Default mode (LF_TRIBG16_BG == 0): pure exact kept keys (nothing pooled, chart-eligible --approx).
#include "tribg16.h"

#if LF_TRIBG16

#include <cmath>
#include <cstdint>

namespace tribg16 {
namespace {

static constexpr int WD = HEADS * D_HEAD;  // 128
static constexpr int W4 = 4 * WD;          // 512
static constexpr float LOG2E = 1.4426950408889634f;
static constexpr float LN2   = 0.6931471805599453f;

__device__ __forceinline__ uint32_t asU32(half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
__device__ __forceinline__ uint32_t pack2(float a, float b) { return asU32(__floats2half2_rn(a, b)); }

__device__ __forceinline__ int kvOff(int r, int c) {
  return r * 32 + (c ^ (((r >> 1) & 3) << 3));
}
__device__ __forceinline__ int vtOff(int dim, int key) {
  return dim * 16 + ((((key >> 2) ^ ((dim >> 2) & 3)) << 2) | (key & 3));
}

__device__ __forceinline__ float warpSum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(~0u, v, off);
  return v;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
__device__ __forceinline__ void mmaM8N8K4(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}
#endif

// Kernel 1a: O(N^2) static bias marginal weights wBm[H, nk16, 16] for tile-level K summary
__global__ void __launch_bounds__(128) tribg16BiasWeightsK(
    const half* __restrict__ bias, int n, int stride, int nk16,
    float* __restrict__ wBm) {
  const int kb = blockIdx.x, h = blockIdx.y;
  const int tid = threadIdx.x, off = tid & 15, grp = tid >> 4;
  const int k = kb * BK + off;
  const half* bH = bias + (size_t)h * n * stride;

  float sum = 0.f;
  int bad = 0;
  if (k < n) {
    for (int q = grp; q < n; q += 8) {
      float v = __half2float(bH[(size_t)q * stride + k]);
      if (isnan(v) || (isinf(v) && v > 0.f)) bad = 1;
      sum += v;
    }
  }
  __shared__ float sSum[8][16];
  __shared__ int sBad[8][16];
  sSum[grp][off] = sum;
  sBad[grp][off] = bad;
  __syncthreads();

  if (tid < 16) {
    float tot = 0.f;
    int anyBad = 0;
    for (int g = 0; g < 8; ++g) {
      tot += sSum[g][tid];
      anyBad |= sBad[g][tid];
    }
    float meanNat = (k < n) ? (tot / (float)n) * LN2 : -1e9f;
    if (anyBad) meanNat = NAN;
    sSum[0][tid] = meanNat;
  }
  __syncthreads();

  if (tid < 16) {
    float mx = -1e30f;
    int anyNan = 0;
    for (int j = 0; j < 16; ++j) {
      if (kb * BK + j < n) {
        float v = sSum[0][j];
        if (isnan(v) || (isinf(v) && v > 0.f)) anyNan = 1;
        else mx = fmaxf(mx, v);
      }
    }
    sBad[0][tid] = anyNan;
    sSum[1][tid] = (k < n) ? (anyNan ? NAN : expf(sSum[0][tid] - mx)) : 0.f;
  }
  __syncthreads();

  if (tid < 16) {
    const int anyNan = sBad[0][tid];
    float denom = 0.f;
    for (int j = 0; j < 16; ++j) denom += sSum[1][j];
    const int kcnt = min(BK, n - kb * BK);
    float w = 0.f;
    if (k < n) {
      if (anyNan || !isfinite(denom)) w = NAN;
      else if (denom > 0.f) w = sSum[1][tid] / denom;
      else w = 1.f / (float)kcnt;
    }
    wBm[((size_t)h * nk16 + kb) * 16 + tid] = w;
  }
}

// Kernel 1b: O(N^2) static bias tile logsumexp -> bTile64[H, nq64, nkPad] (nat units)
// (and bEff[H, N, nkPad] when LF_TRIBG16_BG == 1)
__global__ void __launch_bounds__(256) tribg16BiasTileQ64K(
    const half* __restrict__ bias, int n, int stride, int nq64, int nk16, int nkPad,
    half* __restrict__ bEff, float* __restrict__ bTile64) {
  const int qb = blockIdx.x, kb = blockIdx.y, h = blockIdx.z;
  const int tid = threadIdx.x;
  const int qi = tid >> 2;
  const int sub = tid & 3;
  const int q = qb * QB + qi;
  const int k0 = kb * BK;
  const int kcnt = min(BK, n - k0);
  const int qcnt = min(QB, n - qb * QB);

  float vals[4];
  float mx = -1e30f;
  int hasNan = 0;
  if (q < n) {
    const half* row = bias + ((size_t)h * n + q) * stride + k0 + sub * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int ki = sub * 4 + i;
      float v = (ki < kcnt) ? __half2float(row[i]) : -1e30f;
      if (ki < kcnt && (isnan(v) || isinf(v))) hasNan = 1;
      vals[i] = v;
      mx = fmaxf(mx, v);
    }
  }
  mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 1));
  mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, 2));
  hasNan |= __shfl_xor_sync(~0u, hasNan, 1);
  hasNan |= __shfl_xor_sync(~0u, hasNan, 2);

  float acc = 0.f;
  if (q < n) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int ki = sub * 4 + i;
      if (ki < kcnt) acc += exp2f(vals[i] - mx);
    }
  }
  acc += __shfl_xor_sync(~0u, acc, 1);
  acc += __shfl_xor_sync(~0u, acc, 2);

  __shared__ float sRowLse[64];
  if (sub == 0) {
    float lse2 = hasNan ? NAN : (mx + log2f(fmaxf(acc, 1e-30f)));
    sRowLse[qi] = (q < n) ? lse2 : -1e30f;
#if LF_TRIBG16_BG
    if (q < n) bEff[((size_t)h * n + q) * nkPad + kb] = __float2half(lse2);
#else
    (void)bEff;
#endif
  }
  __syncthreads();

  if (tid < 32) {
    float v0 = (tid < qcnt) ? sRowLse[tid] : -1e30f;
    float v1 = (tid + 32 < qcnt) ? sRowLse[tid + 32] : -1e30f;
    int bad = (tid < qcnt && !isfinite(v0)) || (tid + 32 < qcnt && !isfinite(v1));
    float rmx = fmaxf(v0, v1);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) rmx = fmaxf(rmx, __shfl_xor_sync(~0u, rmx, off));
    bad = __any_sync(~0u, bad);
    float s = 0.f;
    if (tid < qcnt) s += exp2f(v0 - rmx);
    if (tid + 32 < qcnt) s += exp2f(v1 - rmx);
    s = warpSum(s);
    if (tid == 0) {
      float tileLseNat = bad ? NAN : (rmx + log2f(fmaxf(s, 1e-30f)) - log2f((float)(qcnt * kcnt))) * LN2;
      bTile64[((size_t)h * nq64 + qb) * nkPad + kb] = tileLseNat;
    }
  }
}

// Kernel 2: O(rows * N * D) per-row key envelope (kBar, rK; + vBar only when LF_TRIBG16_BG == 1).
// Row-isolated nonfinite guarantee: any NaN/Inf in K or V of row r marks rK = NAN for that row ONLY,
// forcing full dense fallback on row r while leaving all other rows bit-clean.
__global__ void __launch_bounds__(128, 4) tribg16PoolKVK(
    const half* __restrict__ qkvg, const float* __restrict__ wBm,
    int n, int rows, int nk16,
    half* __restrict__ kBar, half* __restrict__ vBar, half* __restrict__ rK) {
  const int warp = threadIdx.x >> 5;
  const int d = threadIdx.x & 31;
  const int kb = blockIdx.x * 4 + warp;
  if (kb >= nk16) return;

  const int rh = blockIdx.y;
  const int r = rh / HEADS, h = rh % HEADS;
  if (r >= rows) return;
  const float* wPtr = wBm + ((size_t)h * nk16 + kb) * 16;
  const half* rowBase = qkvg + (size_t)r * n * W4 + h * D_HEAD;

  float kReg[16];
  float kSum = 0.f;
#if LF_TRIBG16_BG
  float vSum = 0.f;
#endif
  int laneBad = 0;
  const int k0 = kb * BK;
  const int kcnt = min(BK, n - k0);

#pragma unroll
  for (int j = 0; j < 16; ++j) {
    if (j < kcnt) {
      const float w = wPtr[j];
      const half* p = rowBase + (size_t)(k0 + j) * W4;
      float kv = __half2float(p[WD + d]);
      float vv = __half2float(p[2 * WD + d]);
      if (!isfinite(kv) || !isfinite(vv) || !isfinite(w)) laneBad = 1;
      kReg[j] = kv;
      kSum += w * kv;
#if LF_TRIBG16_BG
      vSum += w * vv;
#endif
    } else {
      kReg[j] = 0.f;
    }
  }

  float maxSq = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    if (j < kcnt) {
      float diff = kReg[j] - kSum;
      maxSq = fmaxf(maxSq, warpSum(diff * diff));
    }
  }
  const int anyBad = __any_sync(~0u, laneBad);

  const size_t tileIdx = ((size_t)r * HEADS + h) * nk16 + kb;
  kBar[tileIdx * D_HEAD + d] = __float2half(anyBad ? NAN : kSum);
#if LF_TRIBG16_BG
  vBar[tileIdx * D_HEAD + d] = __float2half(anyBad ? NAN : vSum);
#else
  (void)vBar;
#endif
  if (d == 0) rK[tileIdx] = __float2half(anyBad ? NAN : sqrtf(maxSq));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
template <int LDB>
__device__ __forceinline__ void attnStep16Native(
    const uint32_t (&qma)[8][2],
    const half* __restrict__ sK16,
    const half* __restrict__ sV16,
    const half* __restrict__ sBbase,
    int rowOff, int colOff, int validK,
    float (&o8)[2][8], float& mx0, float& mx1, float& sOwn0, float& sOwn1) {
  const int lane = threadIdx.x & 31;
  const int bcol = 8 * ((lane >> 3) & 1) + (lane & 3) + 4 * (lane >> 4);
  const int r0   = 8 * ((lane >> 2) & 1) + (lane & 1) + 4 * (lane >> 4);
  const int r2   = r0 + 2;
  const int c0   = 8 * ((lane >> 3) & 1) + 2 * ((lane >> 1) & 1);
  const int odd2 = (lane >> 1) & 1;
  const int bit3 = (lane >> 3) & 1;

  // 1. Preload FP32 Bias directly into Volta m8n8k4 native d8[0..7] layout (0 retile shuffles).
  float2 b01 = __half22float2(*reinterpret_cast<const half2*>(sBbase + (size_t)(rowOff + r0) * LDB + colOff + c0));
  float2 b23 = __half22float2(*reinterpret_cast<const half2*>(sBbase + (size_t)(rowOff + r2) * LDB + colOff + c0));
  float2 b45 = __half22float2(*reinterpret_cast<const half2*>(sBbase + (size_t)(rowOff + r0) * LDB + colOff + c0 + 4));
  float2 b67 = __half22float2(*reinterpret_cast<const half2*>(sBbase + (size_t)(rowOff + r2) * LDB + colOff + c0 + 4));
  float d8[8] = {b01.x, b01.y, b23.x, b23.y, b45.x, b45.y, b67.x, b67.y};

  // 2. QK^T accumulated in FP32 directly onto Bias.
#pragma unroll
  for (int kb4 = 0; kb4 < 8; ++kb4) {
    const uint2 bb = *reinterpret_cast<const uint2*>(sK16 + kvOff(bcol, 4 * kb4));
    mmaM8N8K4(d8, qma[kb4][0], qma[kb4][1], bb.x, bb.y);
  }

  if (validK < 16) {
    if (c0     >= validK) { d8[0] = -INFINITY; d8[2] = -INFINITY; }
    if (c0 + 1 >= validK) { d8[1] = -INFINITY; d8[3] = -INFINITY; }
    if (c0 + 4 >= validK) { d8[4] = -INFINITY; d8[6] = -INFINITY; }
    if (c0 + 5 >= validK) { d8[5] = -INFINITY; d8[7] = -INFINITY; }
  }

  // 3. Row max directly across the 4 lanes sharing (r0, r2): 4 xor shuffles total.
  float t0 = fmaxf(fmaxf(d8[0], d8[1]), fmaxf(d8[4], d8[5]));
  float t1 = fmaxf(fmaxf(d8[2], d8[3]), fmaxf(d8[6], d8[7]));
  t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
  t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 8));
  t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
  t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 8));

  // 4. Online-softmax rescale directly in native o8 layout (0 shuffles).
  float n0 = fmaxf(mx0, t0);
  if (n0 > mx0) {
    float f0 = (mx0 == -INFINITY) ? 0.f : exp2f(mx0 - n0);
    mx0 = n0;
    sOwn0 *= f0;
    o8[0][0] *= f0; o8[0][1] *= f0; o8[0][4] *= f0; o8[0][5] *= f0;
    o8[1][0] *= f0; o8[1][1] *= f0; o8[1][4] *= f0; o8[1][5] *= f0;
  }
  float n1 = fmaxf(mx1, t1);
  if (n1 > mx1) {
    float f2 = (mx1 == -INFINITY) ? 0.f : exp2f(mx1 - n1);
    mx1 = n1;
    sOwn1 *= f2;
    o8[0][2] *= f2; o8[0][3] *= f2; o8[0][6] *= f2; o8[0][7] *= f2;
    o8[1][2] *= f2; o8[1][3] *= f2; o8[1][6] *= f2; o8[1][7] *= f2;
  }

  // 5. FP32 exp2f + FP32 row sums.
  float p0 = exp2f(d8[0] - mx0), p1 = exp2f(d8[1] - mx0);
  float p2 = exp2f(d8[2] - mx1), p3 = exp2f(d8[3] - mx1);
  float p4 = exp2f(d8[4] - mx0), p5 = exp2f(d8[5] - mx0);
  float p6 = exp2f(d8[6] - mx1), p7 = exp2f(d8[7] - mx1);
  sOwn0 += (p0 + p1) + (p4 + p5);
  sOwn1 += (p2 + p3) + (p6 + p7);

  // 6. Pure 2x2 butterfly P -> PV A-fragment (8 shuffles total).
  uint32_t u0 = pack2(p0, p1), u1 = pack2(p2, p3);
  uint32_t u2 = pack2(p4, p5), u3 = pack2(p6, p7);
  uint32_t s_u0 = __shfl_xor_sync(~0u, u0, 2), s_u1 = __shfl_xor_sync(~0u, u1, 2);
  uint32_t s_u2 = __shfl_xor_sync(~0u, u2, 2), s_u3 = __shfl_xor_sync(~0u, u3, 2);
  uint32_t a0_lo = odd2 ? s_u1 : u0, a0_hi = odd2 ? u1 : s_u0;
  uint32_t a1_lo = odd2 ? s_u3 : u2, a1_hi = odd2 ? u3 : s_u2;
  uint32_t x0_lo = __shfl_xor_sync(~0u, a0_lo, 8), x0_hi = __shfl_xor_sync(~0u, a0_hi, 8);
  uint32_t x1_lo = __shfl_xor_sync(~0u, a1_lo, 8), x1_hi = __shfl_xor_sync(~0u, a1_hi, 8);

  // 7. PV on Volta m8n8k4.
  uint32_t A0, A1;
  A0 = bit3 ? x0_lo : a0_lo; A1 = bit3 ? x0_hi : a0_hi;
  {
    uint2 bb0 = *reinterpret_cast<const uint2*>(sV16 + vtOff(     bcol, 0)); mmaM8N8K4(o8[0], A0, A1, bb0.x, bb0.y);
    uint2 bb1 = *reinterpret_cast<const uint2*>(sV16 + vtOff(16 + bcol, 0)); mmaM8N8K4(o8[1], A0, A1, bb1.x, bb1.y);
  }
  A0 = bit3 ? x1_lo : a1_lo; A1 = bit3 ? x1_hi : a1_hi;
  {
    uint2 bb0 = *reinterpret_cast<const uint2*>(sV16 + vtOff(     bcol, 4)); mmaM8N8K4(o8[0], A0, A1, bb0.x, bb0.y);
    uint2 bb1 = *reinterpret_cast<const uint2*>(sV16 + vtOff(16 + bcol, 4)); mmaM8N8K4(o8[1], A0, A1, bb1.x, bb1.y);
  }
  A0 = bit3 ? a0_lo : x0_lo; A1 = bit3 ? a0_hi : x0_hi;
  {
    uint2 bb0 = *reinterpret_cast<const uint2*>(sV16 + vtOff(     bcol, 8)); mmaM8N8K4(o8[0], A0, A1, bb0.x, bb0.y);
    uint2 bb1 = *reinterpret_cast<const uint2*>(sV16 + vtOff(16 + bcol, 8)); mmaM8N8K4(o8[1], A0, A1, bb1.x, bb1.y);
  }
  A0 = bit3 ? a1_lo : x1_lo; A1 = bit3 ? a1_hi : x1_hi;
  {
    uint2 bb0 = *reinterpret_cast<const uint2*>(sV16 + vtOff(     bcol, 12)); mmaM8N8K4(o8[0], A0, A1, bb0.x, bb0.y);
    uint2 bb1 = *reinterpret_cast<const uint2*>(sV16 + vtOff(16 + bcol, 12)); mmaM8N8K4(o8[1], A0, A1, bb1.x, bb1.y);
  }
}
#endif  // __CUDA_ARCH__ == 700

// Kernel 3: QB=64 (4 warps x 16q), Zero-Retile Native-d8 Volta m8n8k4 Adaptive Exact Attention
// (plus optional BG16 coarse pass when LF_TRIBG16_BG == 1).
__global__ void __launch_bounds__(128, 4) tribg16AttnQ64NativeK(
    const half* __restrict__ qkvg,
    const half* __restrict__ bias, int biasStride,
    const half* __restrict__ bEff, const float* __restrict__ bTile64,
    const half* __restrict__ kBar, const half* __restrict__ vBar, const half* __restrict__ rK,
    half* __restrict__ out,
    int n, int rows, int r0Global, int nq64, int nk16, int nkPad,
    float scale, float thrC3) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  constexpr int LDB = 24;
  constexpr int TOP_K = (LF_TRIBG16_TOP_FLOOR > 0 && LF_TRIBG16_TOP_FLOOR <= 16) ? LF_TRIBG16_TOP_FLOOR : 8;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qb = blockIdx.x;
  const int rh = blockIdx.y;
  const int r = rh / HEADS, h = rh % HEADS;
  if (r >= rows) return;

  const int q0 = qb * QB;
  const int qcnt = min(QB, n - q0);
  const int wq0 = q0 + warp * 16;
  const int wqcnt = max(0, min(16, n - wq0));
  const bool warpLive = (wqcnt > 0);

  __shared__ __align__(16) half sK[2][16 * 32];    // 2048 B
  __shared__ __align__(16) half sV[2][32 * 16];    // 2048 B
  __shared__ __align__(16) half sB[2][64 * LDB];   // 6144 B
  __shared__ float sSel[MAX_NK16];                 // 1024 B
  __shared__ uint16_t sFine[MAX_NK16];             // 512 B
#if LF_TRIBG16_BG
  __shared__ uint16_t sBg[MAX_NK16];               // 512 B
#endif
  __shared__ float sQsum[4][32];                   // 512 B
  __shared__ float sRq[4];                         // 16 B
  __shared__ int sCounts[2];                       // 8 B

  const half* rowBase = qkvg + (size_t)r * n * W4 + h * D_HEAD;
  const half* biasHead = bias + (size_t)h * n * biasStride;
  const float* bTileRow = bTile64 + ((size_t)h * nq64 + qb) * nkPad;
  const size_t rhTileBase = ((size_t)r * HEADS + h) * nk16;
  const half* kBarRow = kBar + rhTileBase * D_HEAD;
  const half* rKRow   = rK + rhTileBase;
#if LF_TRIBG16_BG
  const half* bEffHead = bEff + (size_t)h * n * nkPad;
  const half* vBarRow  = vBar + rhTileBase * D_HEAD;
#else
  (void)bEff; (void)vBar;
#endif

  // 1. Load Q[64][32] into sB[0..1], compute Q_bar + r_Q, and pack Volta m8n8k4 qma[8][2].
  half* sQ = &sB[0][0];
  float wSum = 0.f;
  int qBad = 0;
  for (int qi = 0; qi < 16; ++qi) {
    float qv = (qi < wqcnt) ? __half2float(rowBase[(size_t)(wq0 + qi) * W4 + lane]) : 0.f;
    if (qi < wqcnt && !isfinite(qv)) qBad = 1;
    sQ[(warp * 16 + qi) * 32 + lane] = __float2half(qv);
    wSum += qv;
  }
  sQsum[warp][lane] = __any_sync(~0u, qBad) ? NAN : wSum;
  __syncthreads();

  const float qMean = (sQsum[0][lane] + sQsum[1][lane] + sQsum[2][lane] + sQsum[3][lane]) / (float)qcnt;
  const float qNorm = sqrtf(warpSum(qMean * qMean));
  float wRqSq = 0.f;
  for (int qi = 0; qi < wqcnt; ++qi) {
    float diff = __half2float(sQ[(warp * 16 + qi) * 32 + lane]) - qMean;
    wRqSq = fmaxf(wRqSq, warpSum(diff * diff));
  }
  if (lane == 0) sRq[warp] = (!isfinite(qMean) || !isfinite(wRqSq)) ? NAN : wRqSq;

  const float scale2 = scale * LOG2E;
  uint32_t qma[8][2];
  const int arow = 8 * ((lane >> 2) & 1) + (lane & 3) + 4 * (lane >> 4);
#pragma unroll
  for (int kb4 = 0; kb4 < 8; ++kb4) {
    half2 h0 = *reinterpret_cast<const half2*>(sQ + (warp * 16 + arow) * 32 + 4 * kb4);
    half2 h1 = *reinterpret_cast<const half2*>(sQ + (warp * 16 + arow) * 32 + 4 * kb4 + 2);
    float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
    qma[kb4][0] = pack2(f0.x * scale2, f0.y * scale2);
    qma[kb4][1] = pack2(f1.x * scale2, f1.y * scale2);
  }
  __syncthreads();

  float maxRqSq = fmaxf(fmaxf(sRq[0], sRq[1]), fmaxf(sRq[2], sRq[3]));
  if (!isfinite(sRq[0]) || !isfinite(sRq[1]) || !isfinite(sRq[2]) || !isfinite(sRq[3])) maxRqSq = NAN;
  const float rQ = sqrtf(maxRqSq);

  // 2. 4-Warp Parallel Per-Row Cauchy-Schwarz Tile Selector (includes linear cross-terms).
  for (int kb = warp; kb < nk16; kb += 4) {
    float kbd = __half2float(kBarRow[(size_t)kb * D_HEAD + lane]);
    float qk = warpSum(qMean * kbd);
    float kNorm = sqrtf(warpSum(kbd * kbd));
    if (lane == 0) {
      float rk = __half2float(rKRow[kb]);
      float bt = bTileRow[kb];
      sSel[kb] = bt + scale * (qk + rQ * rk + 0.25f * (qNorm * rk + rQ * kNorm));
    }
  }
  __syncthreads();

  if (warp == 0) {
    float lSum = 0.f, lMax = -1e30f;
    int lNan = (!isfinite(rQ)) ? 1 : 0;
    for (int kb = lane; kb < nk16; kb += 32) {
      float sc = sSel[kb];
      if (!isfinite(sc)) lNan = 1;
      lSum += sc;
      lMax = fmaxf(lMax, sc);
    }
    float sSum = warpSum(lSum);
    float sMax = lMax;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sMax = fmaxf(sMax, __shfl_xor_sync(~0u, sMax, off));
    int anyNan = __any_sync(~0u, lNan);

    if (lane == 0) {
      // Reuse dead sQsum[0..1] in SMEM for top-K floor (0 extra registers!)
      float* topV = &sQsum[0][0];
      int*   topI = reinterpret_cast<int*>(&sQsum[1][0]);
      for (int i = 0; i < TOP_K; ++i) { topV[i] = -1e30f; topI[i] = -1; }
      for (int kb = 0; kb < nk16; ++kb) {
        float sc = sSel[kb];
        if (sc > topV[TOP_K - 1]) {
          int pos = TOP_K - 1;
          while (pos > 0 && sc > topV[pos - 1]) {
            topV[pos] = topV[pos - 1];
            topI[pos] = topI[pos - 1];
            --pos;
          }
          topV[pos] = sc;
          topI[pos] = kb;
        }
      }
      const float sMean = sSum / (float)nk16;
      const float gap = fmaxf(0.f, sMax - sMean);
      const float thr = sMean + thrC3 * log1pf(gap);
      const int qLoT = q0 / BK;
      const int qHiT = min(n - 1, q0 + QB - 1) / BK;
      const int rowT = (r0Global + r) / BK;
      int nf = 0, nb = 0;
      for (int kb = 0; kb < nk16; ++kb) {
        bool isTop = false;
        for (int i = 0; i < TOP_K; ++i) if (kb == topI[i]) isTop = true;
        bool isDiag = (kb >= qLoT - 1 && kb <= qHiT + 1);
        bool isRow  = (kb == rowT);
        if (anyNan || isTop || isDiag || isRow || (sSel[kb] >= thr)) {
          sFine[nf++] = (uint16_t)kb;
        }
#if LF_TRIBG16_BG
        else {
          sBg[nb++] = (uint16_t)kb;
        }
#endif
      }
      sCounts[0] = nf;
      sCounts[1] = nb;
    }
  }
  __syncthreads();

  const int nFine = sCounts[0];
#if LF_TRIBG16_BG
  const int nBg = sCounts[1];
#endif

  const bool isVLoader = (tid >= 64);
  const int kvId = tid & 63;
  const int kvKey = kvId >> 2;
  const int kvCol = (kvId & 3) * 8;
  const int bRow = tid >> 1;
  const int bCol = (tid & 1) * 8;
  const bool bRowOk = (bRow < qcnt);

  float o8[2][8] = {};
  float mx0 = -INFINITY, mx1 = -INFINITY;
  float sOwn0 = 0.f, sOwn1 = 0.f;

  // PHASE A: Exact Kept-Key Loop (every kept key gets its own exact Q*K^T + Bias weight & V).
  uint4 regKV, regB;
  int nextVk = 0;
  auto prefetchFine = [&](int fi) {
    const int k0 = (int)sFine[fi] * BK;
    nextVk = min(BK, n - k0);
    if (kvKey < nextVk) {
      const half* p = rowBase + (size_t)(k0 + kvKey) * W4 + (isVLoader ? 2 * WD : WD) + kvCol;
      regKV = *reinterpret_cast<const uint4*>(p);
    } else {
      regKV = make_uint4(0, 0, 0, 0);
    }
    if (bRowOk && bCol + 8 <= nextVk) {
      regB = *reinterpret_cast<const uint4*>(biasHead + (size_t)(q0 + bRow) * biasStride + k0 + bCol);
    } else {
      half tmp[8];
      const half* src = biasHead + (size_t)(q0 + (bRowOk ? bRow : 0)) * biasStride + k0 + bCol;
#pragma unroll
      for (int i = 0; i < 8; ++i) tmp[i] = (bRowOk && bCol + i < nextVk) ? src[i] : __float2half(-6e4f);
      regB = *reinterpret_cast<const uint4*>(tmp);
    }
  };
  auto storeBuf = [&](int buf) {
    if (!isVLoader) {
      *reinterpret_cast<uint4*>(sK[buf] + kvOff(kvKey, kvCol)) = regKV;
    } else {
      const half* vh = reinterpret_cast<const half*>(&regKV);
#pragma unroll
      for (int i = 0; i < 8; ++i) sV[buf][vtOff(kvCol + i, kvKey)] = vh[i];
    }
    *reinterpret_cast<uint4*>(sB[buf] + bRow * LDB + bCol) = regB;
  };

  if (nFine > 0) {
    prefetchFine(0);
    storeBuf(0);
    __syncthreads();
  }
  for (int fi = 0; fi < nFine; ++fi) {
    const int cur = fi & 1;
    const int curVk = nextVk;
    if (fi + 1 < nFine) prefetchFine(fi + 1);
    if (warpLive) {
      attnStep16Native<LDB>(qma, sK[cur], sV[cur], sB[cur], warp * 16, 0, curVk, o8, mx0, mx1, sOwn0, sOwn1);
    }
    if (fi + 1 < nFine) {
      storeBuf(cur ^ 1);
      __syncthreads();
    }
  }

#if LF_TRIBG16_BG
  // Optional PHASE B: Bias-Marginal Coarse Background (research mode only; off by default).
  const int nBgStages = (nBg + 15) >> 4;
  if (nBgStages > 0) {
    __syncthreads();
    const half* beRow = bEffHead + (size_t)(q0 + (bRowOk ? bRow : 0)) * nkPad;
    for (int st = 0; st < nBgStages; ++st) {
      const int bi = st * 16;
      const int vbg = min(16, nBg - bi);
      uint4 bgKV = make_uint4(0, 0, 0, 0);
      if (kvKey < vbg) {
        const int kb = (int)sBg[bi + kvKey];
        const half* src = (isVLoader ? vBarRow : kBarRow) + (size_t)kb * D_HEAD + kvCol;
        bgKV = *reinterpret_cast<const uint4*>(src);
      }
      if (!isVLoader) {
        *reinterpret_cast<uint4*>(sK[0] + kvOff(kvKey, kvCol)) = bgKV;
      } else {
        const half* vh = reinterpret_cast<const half*>(&bgKV);
#pragma unroll
        for (int i = 0; i < 8; ++i) sV[0][vtOff(kvCol + i, kvKey)] = vh[i];
      }
      half tmp[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        int j = bCol + i;
        tmp[i] = (bRowOk && j < vbg) ? beRow[(int)sBg[bi + j]] : __float2half(-6e4f);
      }
      *reinterpret_cast<uint4*>(sB[0] + bRow * LDB + bCol) = *reinterpret_cast<const uint4*>(tmp);
      __syncthreads();
      if (warpLive) {
        attnStep16Native<LDB>(qma, sK[0], sV[0], sB[0], warp * 16, 0, vbg, o8, mx0, mx1, sOwn0, sOwn1);
      }
      if (st + 1 < nBgStages) __syncthreads();
    }
  }
#endif

  // Native-d8 Epilogue (0 m8Retile shuffles) + sigmoid gating.
  if (!warpLive) return;
  sOwn0 += __shfl_xor_sync(~0u, sOwn0, 2); sOwn0 += __shfl_xor_sync(~0u, sOwn0, 8);
  sOwn1 += __shfl_xor_sync(~0u, sOwn1, 2); sOwn1 += __shfl_xor_sync(~0u, sOwn1, 8);
  const float inv0 = 1.f / sOwn0, inv1 = 1.f / sOwn1;

  const int r0 = 8 * ((lane >> 2) & 1) + (lane & 1) + 4 * (lane >> 4);
  const int r2 = r0 + 2;
  const int c0 = 8 * ((lane >> 3) & 1) + 2 * ((lane >> 1) & 1);
  const int i0 = wq0 + r0, i2 = wq0 + r2;
  half* outRow = out + (size_t)r * n * WD + h * D_HEAD;

#pragma unroll
  for (int e = 0; e < 2; ++e) {
    const int d0 = e * 16 + c0;
    const int d4 = d0 + 4;
    if (i0 < n) {
      float2 g0 = __half22float2(*reinterpret_cast<const half2*>(rowBase + (size_t)i0 * W4 + 3 * WD + d0));
      float2 g4 = __half22float2(*reinterpret_cast<const half2*>(rowBase + (size_t)i0 * W4 + 3 * WD + d4));
      *reinterpret_cast<half2*>(outRow + (size_t)i0 * WD + d0) = __floats2half2_rn(
          o8[e][0] * inv0 / (1.f + expf(-g0.x)), o8[e][1] * inv0 / (1.f + expf(-g0.y)));
      *reinterpret_cast<half2*>(outRow + (size_t)i0 * WD + d4) = __floats2half2_rn(
          o8[e][4] * inv0 / (1.f + expf(-g4.x)), o8[e][5] * inv0 / (1.f + expf(-g4.y)));
    }
    if (i2 < n) {
      float2 g0 = __half22float2(*reinterpret_cast<const half2*>(rowBase + (size_t)i2 * W4 + 3 * WD + d0));
      float2 g4 = __half22float2(*reinterpret_cast<const half2*>(rowBase + (size_t)i2 * W4 + 3 * WD + d4));
      *reinterpret_cast<half2*>(outRow + (size_t)i2 * WD + d0) = __floats2half2_rn(
          o8[e][2] * inv1 / (1.f + expf(-g0.x)), o8[e][3] * inv1 / (1.f + expf(-g0.y)));
      *reinterpret_cast<half2*>(outRow + (size_t)i2 * WD + d4) = __floats2half2_rn(
          o8[e][6] * inv1 / (1.f + expf(-g4.x)), o8[e][7] * inv1 / (1.f + expf(-g4.y)));
    }
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)bEff; (void)bTile64;
  (void)kBar; (void)vBar; (void)rK; (void)out;
  (void)n; (void)rows; (void)r0Global; (void)nq64; (void)nk16; (void)nkPad;
  (void)scale; (void)thrC3;
#endif
}

}  // namespace

bool ready() {
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
    (void)cudaGetLastError();
    return false;
  }
  static thread_local int cachedDev = -1;
  static thread_local bool cachedOk = false;
  if (cachedDev == dev) return cachedOk;

  bool ok = false;
  int maj = 0, min = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
    if (maj == 7 && min == 0) {
      cudaFuncAttributes attr{};
      // Native sm_70 cubin (including multi-arch fatbins) has binaryVersion==70 or ptxVersion==70
      // AND allocates the real 12 KB static SMEM (lower-PTX JIT stubs compile #else with sharedSizeBytes==0).
      if (cudaFuncGetAttributes(&attr, tribg16AttnQ64NativeK) == cudaSuccess &&
          (attr.ptxVersion == 70 || attr.binaryVersion == 70) &&
          attr.sharedSizeBytes >= 4096u) {
        if (cudaFuncSetAttribute(tribg16AttnQ64NativeK, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess)
          (void)cudaGetLastError();
        ok = true;
      } else {
        (void)cudaGetLastError();
      }
    }
  } else {
    (void)cudaGetLastError();
  }
  cachedDev = dev;
  cachedOk = ok;
  return ok;
}

bool launch(const half* qkvg, const half* bias, int stride, half* out,
            int n, size_t r0Global, size_t rows, float scale,
            char* work, cudaStream_t stream) {
  if (!work || !qkvg || !bias || !out) return false;
  if (n < LF_TRIBG16_MIN_N || n > MAX_N || rows == 0) return false;
  if (stride < n || (stride & 7) != 0) return false;
  if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out | (uintptr_t)work) & 15u) != 0u) return false;

  const int nk16 = (n + BK - 1) / BK;
  const int nq64 = (n + QB - 1) / QB;
  const int nkPad = (nk16 + 7) & ~7;
  const WorkLayout wl = layout(n, rows);

  float* wBm     = reinterpret_cast<float*>(work + wl.offWBm);
  half*  bEff    = reinterpret_cast<half*>(work + wl.offBEff);
  float* bTile64 = reinterpret_cast<float*>(work + wl.offBTile);
  half*  kBar    = reinterpret_cast<half*>(work + wl.offKBar);
  half*  vBar    = reinterpret_cast<half*>(work + wl.offVBar);
  half*  rK      = reinterpret_cast<half*>(work + wl.offRK);

  tribg16BiasWeightsK<<<dim3(nk16, HEADS), 128, 0, stream>>>(bias, n, stride, nk16, wBm);
  tribg16BiasTileQ64K<<<dim3(nq64, nk16, HEADS), 256, 0, stream>>>(bias, n, stride, nq64, nk16, nkPad, bEff, bTile64);

  const float thrC3 = (float)LF_TRIBG16_C3_MILLI * 1e-3f;
  const size_t maxChunkRows = 65535u / HEADS;
  for (size_t at = 0; at < rows; at += maxChunkRows) {
    const int chunk = (int)((rows - at < maxChunkRows) ? (rows - at) : maxChunkRows);
    const half* qPtr = qkvg + at * (size_t)n * W4;
    half*       oPtr = out  + at * (size_t)n * WD;
    const size_t tileOff = at * (size_t)HEADS * nk16;
    half* kbPtr = kBar + tileOff * D_HEAD;
    half* vbPtr = vBar + tileOff * D_HEAD;
    half* rkPtr = rK   + tileOff;
    tribg16PoolKVK<<<dim3((nk16 + 3) / 4, chunk * HEADS), 128, 0, stream>>>(
        qPtr, wBm, n, chunk, nk16, kbPtr, vbPtr, rkPtr);
    tribg16AttnQ64NativeK<<<dim3(nq64, chunk * HEADS), 128, 0, stream>>>(
        qPtr, bias, stride, bEff, bTile64, kbPtr, vbPtr, rkPtr, oPtr,
        n, chunk, (int)(r0Global + at), nq64, nk16, nkPad, scale, thrC3);
  }
  return true;
}

}  // namespace tribg16

#endif  // LF_TRIBG16
