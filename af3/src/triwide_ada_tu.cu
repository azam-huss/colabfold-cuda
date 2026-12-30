// triwide_ada_tu.cu - Ada Lovelace (sm_89) wide-pair exact FP32-accum E4M3 Triangle Input & Triangle Output
// (C in {256, 320, 384, 448, 512}, --approx ONLY, confidence heads excluded).
//
// Strictly guarded on __CUDA_ARCH__ == 890 && CUDA >= 12.4 so multi-arch builds (sm_75..120a,
// CUDA 12.4 & 12.8+, -DLF_PAIR_FP16=0/1) compile cleanly with zero warnings and zero register spills.
#include "triwide_ada.h"
#if LF_TRI_WIDE_ADA
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include "pair16.h"

namespace triwa {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1204)
#define TRIWA_DEV 1
static __global__ void __launch_bounds__(32) triwaProbeK() {}
#else
#define TRIWA_DEV 0
static __global__ void triwaProbeK() {}
#endif

using F8   = __nv_fp8_e4m3;
using B16  = __nv_bfloat16;
using B162 = __nv_bfloat162;

constexpr float QMAX_E4M3 = 448.0f;

static_assert(TRIIN_SMEM == 32768, "triIn 32 KB SMEM budget");
static_assert((size_t)4 * 2 * 16 * 80 <= TRIIN_SMEM, "triIn a/b epilogue overlay fits");
static_assert((size_t)4 * 16 * 80 <= TRIIN_SMEM, "triIn e4m3 t2 epilogue overlay fits");
static_assert((size_t)4 * 16 * 144 <= (size_t)4 * 2 * 16 * 80, "triIn FP16 t2 overlay fits inside the a/b overlay's footprint");
static_assert((size_t)3 * 64 * 64 <= triOutSmem(256), "triOut 3-stage W8 ring fits in Ps overlay");

__device__ __forceinline__ int kperm(int k) {
  const int b = k & ~15, p = k & 15, t = p >> 2, e = p & 3;
  return b + ((e >> 1) << 3) + (t << 1) + (e & 1);
}

__device__ __forceinline__ int nperm32(int c) {
  const int b = c & ~31, p = c & 31, nt = p >> 3, t = (p >> 1) & 3, e = p & 1;
  return b + (t << 3) + (nt << 1) + e;
}

__device__ __forceinline__ int sw64b(int r, int k16) {
  return r * 64 + ((k16 ^ ((r >> 1) & 3)) << 4);
}

__device__ __forceinline__ int sw64_bf16(int c, int p8) {
  return c * 64 + ((p8 ^ (c & 7)) << 3);
}

__device__ __forceinline__ bool packedP162NonFinite(uint32_t w) {
#if LF_PAIR_FP16
  constexpr uint32_t LO_EXP = 0x7C00u;
  constexpr uint32_t HI_EXP = 0x7C000000u;
#else
  constexpr uint32_t LO_EXP = 0x7F80u;
  constexpr uint32_t HI_EXP = 0x7F800000u;
#endif
  return ((w & LO_EXP) == LO_EXP) || ((w & HI_EXP) == HI_EXP);
}

#if TRIWA_DEV
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }

__device__ __forceinline__ float sigmH(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}

__device__ __forceinline__ float2 bf2f(uint32_t w) {
  return __bfloat1622float2(*reinterpret_cast<const B162*>(&w));
}

__device__ __forceinline__ uint32_t packP162(float a, float b) {
  const P162 v = f2p(a, b);
  uint32_t r;
  memcpy(&r, &v, 4);
  return r;
}

__device__ __forceinline__ float2 unpackP162(uint32_t w) {
  return p2f(*reinterpret_cast<const P162*>(&w));
}

__device__ __forceinline__ uint32_t e4x2(float a, float b) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}

__device__ __forceinline__ uint32_t e4x4(float a, float b, float c, float d) {
  const uint32_t lo = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}

__device__ __forceinline__ float2 e4x2ToF2(uint16_t raw) {
  __nv_fp8x2_e4m3 v;
  v.__x = (__nv_fp8x2_storage_t)raw;
  return float2(v);
}

__device__ __forceinline__ void cp16(void* dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(su(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
}

__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}

__device__ __forceinline__ void ldsm4t(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}

__device__ __forceinline__ void mma8f(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif

// ============================================================================
// PART 1: Ada Wide FP8 Triangle Input (L2-chunked 2-pass, exact FP32 mma8f)
// ============================================================================

// One-time weight packer: Wp[C, 2C], Wgate[C, 2C], Wgl[C, C] -> w8[ntot*128, C] E4M3 + colInv[ntot*128] FP32.
// One block (256 threads) per packed output row `rowTot` in [0, ntot*128).
// KITE law: elementwise !isfinite checked strictly before fmaxf reduction; traps *ovf and poisons NaN.
static __global__ void __launch_bounds__(256)
packTriInAdaK(const half* __restrict__ Wp, const half* __restrict__ Wgate, const half* __restrict__ Wgl,
              uint8_t* __restrict__ w8, float* __restrict__ colInv, int C, unsigned* __restrict__ ovf) {
#if TRIWA_DEV
  const int NAB = C >> 5;
  const int rowTot = (int)blockIdx.x;
  const int t = rowTot >> 7, cl = rowTot & 127;
  const int tid = (int)threadIdx.x;
  uint8_t* dst = w8 + (size_t)rowTot * (size_t)C;

  bool colLive = true;
  const half* srcBase = nullptr;
  int srcLd = 0, srcCol = 0;
  if (t < NAB) {
    const int seg = cl >> 5, i = cl & 31;
    srcBase = (seg & 1) ? Wgate : Wp;
    srcLd = 2 * C;
    srcCol = t * 64 + (seg >> 1) * 32 + i;
  } else {
    srcCol = (t - NAB) * 128 + cl;
    if (srcCol >= C) colLive = false;
    srcBase = Wgl;
    srcLd = C;
  }
  if (!colLive) {
    for (int k = tid; k < C; k += 256) dst[k] = 0;
    if (tid == 0) colInv[rowTot] = 0.f;
    return;
  }

  bool bad = false;
  float am = 0.f;
  for (int k = tid; k < C; k += 256) {
    const float v = __half2float(srcBase[(size_t)k * (size_t)srcLd + srcCol]);
    bad |= !isfinite(v);
    am = fmaxf(am, fabsf(v));
  }

  __shared__ float sAm[8];
  __shared__ unsigned sBad;
  if (tid == 0) sBad = 0u;
  __syncthreads();

  if (__any_sync(~0u, bad) && (tid & 31) == 0) atomicOr(&sBad, 1u);
#pragma unroll
  for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(~0u, am, o));
  if ((tid & 31) == 0) sAm[tid >> 5] = am;
  __syncthreads();

  if (tid < 8) {
    float maxAll = sAm[tid];
#pragma unroll
    for (int o = 4; o; o >>= 1) maxAll = fmaxf(maxAll, __shfl_xor_sync(0xFFu, maxAll, o));
    if (tid == 0) sAm[0] = maxAll;
  }
  __syncthreads();

  const bool colBad = (sBad != 0u);
  if (colBad && tid == 0 && ovf) atomicExch(ovf, 1u);
  const float mx = sAm[0];
  const float inv = (mx > 0.f) ? (mx * (1.f / QMAX_E4M3)) : 0.f;
  const float sc  = (mx > 0.f) ? (1.f / inv) : 0.f;
  if (tid == 0) colInv[rowTot] = colBad ? __int_as_float(0x7FC00000) : inv;

  for (int k = tid; k < C; k += 256) {
    const float v = __half2float(srcBase[(size_t)k * (size_t)srcLd + srcCol]);
    dst[k] = (colBad || !isfinite(v))
        ? (uint8_t)0x7Fu
        : (uint8_t)__nv_cvt_float_to_fp8(v * sc, __NV_SATFINITE, __NV_E4M3);
  }
#else
  (void)Wp; (void)Wgate; (void)Wgl; (void)w8; (void)colInv; (void)C; (void)ovf;
#endif
}

// Pass 1: Fused exact FP32 LayerNorm + KITE pre-fmaxf !isfinite + per-row dynamic E4M3 quant -> x8[cntPad, C] + rowInv[cntPad].
// Supports both P16 (BF16/FP16) and FP32 pair inputs, TR=false (outgoing) and TR=true (incoming).
template <int C, bool TR, class PT>
static __global__ void __launch_bounds__(256, 4)
lnQuantRowAdaK(const float* __restrict__ pairRaw, uint8_t* __restrict__ x8, float* __restrict__ rowInv,
               const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
               int n, int np, size_t qBase, int cnt, int cntPad, unsigned* __restrict__ ovf) {
#if TRIWA_DEV
  constexpr int NK64 = C / 64;
  const int loc = (int)(blockIdx.x * 8 + (threadIdx.x >> 5));
  const int lane = (int)(threadIdx.x & 31);
  if (loc >= cntPad) return;

  uint8_t* dstRow = x8 + (size_t)loc * (size_t)C;
  if (loc >= cnt) {
    if ((lane & 1) == 0) {
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb)
        *reinterpret_cast<uint32_t*>(dstRow + kb * 64 + lane * 2) = 0u;
    }
    if (lane == 0) rowInv[loc] = 0.f;
    return;
  }

  const size_t q = qBase + (size_t)loc;
  const size_t pp = (size_t)np * (size_t)np;
  bool real = false;
  size_t pr = 0;
  if (q < pp) {
    const unsigned u = (unsigned)q, iq = u / (unsigned)np, jq = u - iq * (unsigned)np;
    const unsigned ii = TR ? jq : iq, jj = TR ? iq : jq;
    real = (ii < (unsigned)n && jj < (unsigned)n);
    if (real) pr = (size_t)ii * (size_t)n + jj;
  }

  if (!real) {
    if ((lane & 1) == 0) {
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb)
        *reinterpret_cast<uint32_t*>(dstRow + kb * 64 + lane * 2) = 0u;
    }
    if (lane == 0) rowInv[loc] = 0.f;
    return;
  }

  float v0[NK64], v1[NK64], sum = 0.f;
  if constexpr (std::is_same_v<PT, P16>) {
    const uint32_t* xp = reinterpret_cast<const uint32_t*>(reinterpret_cast<const P16*>(pairRaw) + pr * (size_t)C);
#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const uint32_t raw = __ldg(xp + kb * 32 + lane);
      const float2 f = p2f(*reinterpret_cast<const P162*>(&raw));
      v0[kb] = f.x; v1[kb] = f.y;
      sum += f.x + f.y;
    }
  } else {
    const float2* xp = reinterpret_cast<const float2*>(pairRaw + pr * (size_t)C);
#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const float2 f = __ldg(xp + kb * 32 + lane);
      v0[kb] = f.x; v1[kb] = f.y;
      sum += f.x + f.y;
    }
  }

#pragma unroll
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  const float mean = sum * (1.f / (float)C);

  float var = 0.f;
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    const float d0 = v0[kb] - mean, d1 = v1[kb] - mean;
    v0[kb] = d0; v1[kb] = d1;
    var = fmaf(d0, d0, var);
    var = fmaf(d1, d1, var);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
  const float inv = (var == 0.f && isfinite(mean)) ? 0.f : rsqrtf(var * (1.f / (float)C) + 1e-5f);

  bool bad = !isfinite(mean) || !isfinite(var);
  float am = 0.f;
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    const int c = kb * 64 + lane * 2;
    const float2 s2 = __ldg(reinterpret_cast<const float2*>(lnScale + c));
    const float2 o2 = __ldg(reinterpret_cast<const float2*>(lnOffset + c));
    const float y0 = fmaf(v0[kb] * inv, s2.x, o2.x);
    const float y1 = fmaf(v1[kb] * inv, s2.y, o2.y);
    // KITE LAW: elementwise !isfinite strictly BEFORE fmaxf reduction
    bad |= !(isfinite(y0) && isfinite(y1));
    v0[kb] = y0; v1[kb] = y1;
    am = fmaxf(am, fmaxf(fabsf(y0), fabsf(y1)));
  }

  const bool rowBad = (__any_sync(~0u, bad) != 0);
  if (rowBad && lane == 0 && ovf) atomicExch(ovf, 1u);
#pragma unroll
  for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(~0u, am, o));

  const float invS = (am > 0.f) ? (am * (1.f / QMAX_E4M3)) : 0.f;
  const float sc   = (am > 0.f) ? (1.f / invS) : 0.f;
  if (lane == 0) rowInv[loc] = rowBad ? __int_as_float(0x7FC00000) : invS;

#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    const int c = kb * 64 + lane * 2;
    const uint32_t q16 = rowBad ? 0x7F7Fu : e4x2(v0[kb] * sc, v1[kb] * sc);
    const uint32_t peer = __shfl_xor_sync(~0u, q16, 1);
    if ((lane & 1) == 0) *reinterpret_cast<uint32_t*>(dstRow + c) = q16 | (peer << 16);
  }
#else
  (void)pairRaw; (void)x8; (void)rowInv; (void)lnScale; (void)lnOffset;
  (void)n; (void)np; (void)qBase; (void)cnt; (void)cntPad; (void)ovf;
#endif
}

// Pass 2: 2-CTA/SM 128x128x64 ST=2 swizzled cp.async Ada FP8 GEMM (exact FP32 mma8f) + Fused Gate/Mask/Transpose Epilogue.
// Full-sector coalesced stores: 64 B/ch (4x uint4) for a8/b8, 64 B/row (4x uint4) for e4m3 t2 (half DRAM traffic).
// Zero extra scale loads in inner MMA loop (one multiply in epilogue).
template <int C, bool TR>
static __global__ void __launch_bounds__(128, 2)
triInGemmAdaK(const uint8_t* __restrict__ x8, const uint8_t* __restrict__ w8,
              const float* __restrict__ rowInv, const float* __restrict__ colInv,
              const float* __restrict__ mask, F8* __restrict__ a8, F8* __restrict__ b8, T2In* __restrict__ t2,
              int n, int np, size_t cs, size_t qBase, int liveAb, unsigned* __restrict__ ovf) {
#if TRIWA_DEV
  constexpr int NK64 = C / 64, NAB = C / 32, WM = 64, MT = 4, NT = 8;
  extern __shared__ __align__(128) uint8_t sg[];
  const uint32_t sbase = su(sg);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int ti = (int)blockIdx.x;
  const int t = (ti < liveAb) ? ti : (NAB + (ti - liveAb));
  const int loc0 = (int)blockIdx.y * 128;
  const size_t row0 = qBase + (size_t)loc0;
  const size_t pp = (size_t)np * (size_t)np;

  const int cpR0 = tid >> 2, cpK16 = tid & 3;
  const uint8_t* xBase = x8 + (size_t)loc0 * (size_t)C + (cpK16 << 4);
  const uint8_t* wBase = w8 + (size_t)t * 128u * (size_t)C + (cpK16 << 4);

  auto issue = [&](int kb, int st) {
    uint8_t* sA = sg + (size_t)st * IN_STG_BYTES;
    uint8_t* sB = sA + IN_A_BYTES;
    const size_t kOff = (size_t)kb * 64u;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int r = it * 32 + cpR0;
      const int sw = sw64b(r, cpK16);
      cp16(sA + sw, xBase + (size_t)r * (size_t)C + kOff, true);
      cp16(sB + sw, wBase + (size_t)r * (size_t)C + kOff, true);
    }
    cpCommit();
  };

  issue(0, 0);

  float msk[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float mv = 0.f;
      if (ti < liveAb) {
        const size_t q = row0 + (size_t)(wm * WM + mt * 16 + g + h * 8);
        if (q < pp) {
          const unsigned u = (unsigned)q, iq = u / (unsigned)np, jq = u - iq * (unsigned)np;
          const unsigned ii = TR ? jq : iq, jj = TR ? iq : jq;
          if (ii < (unsigned)n && jj < (unsigned)n) mv = mask ? __ldg(mask + (size_t)ii * (size_t)n + jj) : 1.f;
        }
      }
      msk[mt][h] = mv;
    }

  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j)
      af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch16 = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np_, int kk) -> uint32_t {
    const int row = wn * 64 + np_ * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch16 = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };

  for (int kb = 0; kb < NK64; ++kb) {
    const int st = kb & 1;
    cpWait<0>();
    __syncthreads();
    if (kb + 1 < NK64) issue(kb + 1, st ^ 1);

    const uint32_t aT = sbase + (uint32_t)(st * IN_STG_BYTES);
    const uint32_t bT = aT + IN_A_BYTES;

    uint32_t bReg[NT][2];
    uint32_t aReg[2][4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int np_ = 0; np_ < NT; np_ += 2) {
        uint32_t r[4];
        ldsm4(r, bT + offB(np_, kk));
        bReg[np_][0]     = r[0]; bReg[np_][1]     = r[1];
        bReg[np_ + 1][0] = r[2]; bReg[np_ + 1][1] = r[3];
      }
      ldsm4(aReg[0], aT + offA(0, kk));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int cur = mt & 1, nxt = cur ^ 1;
        if (mt + 1 < MT) ldsm4(aReg[nxt], aT + offA(mt + 1, kk));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt)
          mma8f(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1]);
      }
    }
  }

  __syncthreads();
  bool badEpi = false;
  const float* colBase = colInv + (size_t)t * 128u + wn * 64 + tig * 2;

  if (ti < liveAb) {
    // 64-byte full-sector coalesced a8/b8 stores: 16 ch x 64 rows buffered in overlay SMEM (LDT=80).
    constexpr int LDT = 80;
    uint8_t* Ta = sg + warp * (2 * 16 * LDT);
    uint8_t* Tb = Ta + 16 * LDT;
    const int chBase = t * 32 + wn * 16;

    float2 sp[4], sgt[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      sp[j]  = __ldg(reinterpret_cast<const float2*>(colBase + j * 8));
      sgt[j] = __ldg(reinterpret_cast<const float2*>(colBase + (j + 4) * 8));
    }

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int r0 = mt * 16 + g;
      const int locR0 = loc0 + wm * WM + r0;
      const size_t q0 = qBase + (size_t)locR0;
      const bool live0 = (q0 < pp), live1 = (q0 + 8 < pp);
      const float m0 = msk[mt][0], m1 = msk[mt][1];
      const float ir0 = __ldg(rowInv + locR0);
      const float ir1 = __ldg(rowInv + locR0 + 8);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int ch = j * 4 + tig;
        const float* pv = af[mt][j];
        const float* gv = af[mt][j + 4];
        const float pA0 = pv[0] * (ir0 * sp[j].x),  pB0 = pv[1] * (ir0 * sp[j].y);
        const float gA0 = gv[0] * (ir0 * sgt[j].x), gB0 = gv[1] * (ir0 * sgt[j].y);
        const float pA1 = pv[2] * (ir1 * sp[j].x),  pB1 = pv[3] * (ir1 * sp[j].y);
        const float gA1 = gv[2] * (ir1 * sgt[j].x), gB1 = gv[3] * (ir1 * sgt[j].y);
        const float va0 = pA0 * sigmH(gA0) * m0, vb0 = pB0 * sigmH(gB0) * m0;
        const float va1 = pA1 * sigmH(gA1) * m1, vb1 = pB1 * sigmH(gB1) * m1;
        if (live0) badEpi |= !(isfinite(va0) && isfinite(vb0));
        if (live1) badEpi |= !(isfinite(va1) && isfinite(vb1));
        Ta[ch * LDT + r0]     = (uint8_t)__nv_cvt_float_to_fp8(va0, __NV_SATFINITE, __NV_E4M3);
        Tb[ch * LDT + r0]     = (uint8_t)__nv_cvt_float_to_fp8(vb0, __NV_SATFINITE, __NV_E4M3);
        Ta[ch * LDT + r0 + 8] = (uint8_t)__nv_cvt_float_to_fp8(va1, __NV_SATFINITE, __NV_E4M3);
        Tb[ch * LDT + r0 + 8] = (uint8_t)__nv_cvt_float_to_fp8(vb1, __NV_SATFINITE, __NV_E4M3);
      }
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = lane + 32 * i, chl = idx >> 2, r16 = (idx & 3) * 16;
      const size_t q = row0 + (size_t)(wm * WM + r16);
      if (q < cs) {
        const size_t at = (size_t)(chBase + chl) * cs + q;
        *reinterpret_cast<uint4*>(a8 + at) = *reinterpret_cast<const uint4*>(Ta + chl * LDT + r16);
        *reinterpret_cast<uint4*>(b8 + at) = *reinterpret_cast<const uint4*>(Tb + chl * LDT + r16);
      }
    }
  } else {
    // 64-byte full-sector coalesced e4m3 t2 stores: 16 rows x 64 bytes buffered per mt in overlay SMEM (LDO=80).
    const int cBase = (t - NAB) * 128 + wn * 64;
    if (cBase < C) {
#if LF_TRI_WIDE_ADA_HALFGATE
      constexpr int LDO = 144;   // 64 FP16 gate columns = 128 B a row, +16 B pad
#else
      constexpr int LDO = 80;
#endif
      uint8_t* Os = sg + (size_t)warp * (16 * LDO);
      const int c16 = (lane & 3) * 16, rL = lane >> 2;
      auto t2Row = [&](size_t q) -> size_t {
        if constexpr (!TR) return q;
        const unsigned u = (unsigned)q, iq = u / (unsigned)np;
        return (size_t)(u - iq * (unsigned)np) * (unsigned)np + iq;
      };
      float2 sc[8];
#pragma unroll
      for (int j = 0; j < 8; ++j)
        sc[j] = __ldg(reinterpret_cast<const float2*>(colBase + j * 8));

#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int locBaseMt = loc0 + wm * WM + mt * 16;
        const size_t qBaseMt = qBase + (size_t)locBaseMt;
        const bool live0 = (qBaseMt + g < pp), live1 = (qBaseMt + g + 8 < pp);
        const float ir0 = __ldg(rowInv + locBaseMt + g);
        const float ir1 = __ldg(rowInv + locBaseMt + g + 8);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col = j * 8 + tig * 2;
          const float* fv = af[mt][j];
          const float g0 = fv[0] * (ir0 * sc[j].x), g1 = fv[1] * (ir0 * sc[j].y);
          const float g2 = fv[2] * (ir1 * sc[j].x), g3 = fv[3] * (ir1 * sc[j].y);
          if (live0) badEpi |= !(isfinite(g0) && isfinite(g1));
          if (live1) badEpi |= !(isfinite(g2) && isfinite(g3));
#if LF_TRI_WIDE_ADA_HALFGATE
          // Saturate to FP16's finite range as the E4M3 form saturates to its own (SATFINITE): +-Inf and large values
          // clamp to +-65504, and a NaN stays NaN (fminf/fmaxf alone would return the finite bound for a NaN).
          auto sat = [](float v) { return isnan(v) ? v : fminf(fmaxf(v, -65504.f), 65504.f); };
          auto h2 = [&](float a, float b) { return __floats2half2_rn(sat(a), sat(b)); };
          *reinterpret_cast<__half2*>(Os + g * LDO + col * 2)       = h2(g0, g1);
          *reinterpret_cast<__half2*>(Os + (g + 8) * LDO + col * 2) = h2(g2, g3);
#else
          *reinterpret_cast<uint16_t*>(Os + g * LDO + col)       = (uint16_t)e4x2(g0, g1);
          *reinterpret_cast<uint16_t*>(Os + (g + 8) * LDO + col) = (uint16_t)e4x2(g2, g3);
#endif
        }
        __syncwarp();
        {
#if LF_TRI_WIDE_ADA_HALFGATE
          // FP16 gate rows are 128 B: eight lanes a row, one 16-byte store each, so a warp store fills whole
          // 32-byte sectors once (16 per store instead of 32). Drain layout from KITE's review of #1379.
          (void)c16; (void)rL;
          const int cH = 8 * (lane & 7), rH = lane >> 3;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int rr = 4 * k + rH;
            const size_t q = qBaseMt + (size_t)rr;
            if (q < pp && cBase + cH < C) {
              *reinterpret_cast<uint4*>(t2 + t2Row(q) * (size_t)C + cBase + cH) =
                  *reinterpret_cast<const uint4*>(Os + rr * LDO + 2 * cH);
            }
          }
#else
          if (cBase + c16 < C) {
#pragma unroll
            for (int k = 0; k < 2; ++k) {
              const int rr = k * 8 + rL;
              const size_t q = qBaseMt + (size_t)rr;
              if (q < pp) {
                *reinterpret_cast<uint4*>(t2 + t2Row(q) * (size_t)C + cBase + c16) =
                    *reinterpret_cast<const uint4*>(Os + rr * LDO + c16);
              }
            }
          }
#endif
        }
        if (mt < MT - 1) __syncwarp();
      }
    }
  }
  if (__any_sync(~0u, badEpi) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)x8; (void)w8; (void)rowInv; (void)colInv; (void)mask; (void)a8; (void)b8; (void)t2;
  (void)n; (void)np; (void)cs; (void)qBase; (void)liveAb; (void)ovf;
#endif
}

// ============================================================================
// PART 2: Ada Wide FP8 Triangle Output (zero-scratch single-pass, exact FP32 mma8f)
// ============================================================================

// One-time weight packer: Wout[C, C] half -> tile-major w8[C/64, C/64, 64, 64] E4M3 (kperm on K, nperm32 on N)
// + colInv[C] FP32 in canonical output column order.
// One block (256 threads) per MMA column `n_mma` in [0, C).
static __global__ void __launch_bounds__(256)
packWoutAdaK(const half* __restrict__ Wout, uint8_t* __restrict__ w8, float* __restrict__ colInv,
             int C, unsigned* __restrict__ ovf) {
#if TRIWA_DEV
  const int n_mma = (int)blockIdx.x;
  const int n_canon = nperm32(n_mma);
  const int nb = n_mma >> 6, n_loc = n_mma & 63;
  const int kbTot = C >> 6;
  const int tid = (int)threadIdx.x;

  bool bad = false;
  float am = 0.f;
  for (int k_mma = tid; k_mma < C; k_mma += 256) {
    const float v = __half2float(Wout[(size_t)kperm(k_mma) * (size_t)C + n_canon]);
    bad |= !isfinite(v);
    am = fmaxf(am, fabsf(v));
  }

  __shared__ float sAm[8];
  __shared__ unsigned sBad;
  if (tid == 0) sBad = 0u;
  __syncthreads();

  if (__any_sync(~0u, bad) && (tid & 31) == 0) atomicOr(&sBad, 1u);
#pragma unroll
  for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(~0u, am, o));
  if ((tid & 31) == 0) sAm[tid >> 5] = am;
  __syncthreads();

  if (tid < 8) {
    float maxAll = sAm[tid];
#pragma unroll
    for (int o = 4; o; o >>= 1) maxAll = fmaxf(maxAll, __shfl_xor_sync(0xFFu, maxAll, o));
    if (tid == 0) sAm[0] = maxAll;
  }
  __syncthreads();

  const bool colBad = (sBad != 0u);
  if (colBad && tid == 0 && ovf) atomicExch(ovf, 1u);
  const float mx = sAm[0];
  const float inv = (mx > 0.f) ? (mx * (1.f / QMAX_E4M3)) : 0.f;
  const float sc  = (mx > 0.f) ? (1.f / inv) : 0.f;
  if (tid == 0) colInv[n_canon] = colBad ? __int_as_float(0x7FC00000) : inv;

  for (int k_mma = tid; k_mma < C; k_mma += 256) {
    const int kb = k_mma >> 6, k_loc = k_mma & 63;
    const float v = __half2float(Wout[(size_t)kperm(k_mma) * (size_t)C + n_canon]);
    const size_t dstIdx = (((size_t)nb * (size_t)kbTot + (size_t)kb) * 64u + (size_t)n_loc) * 64u + (size_t)k_loc;
    w8[dstIdx] = (colBad || !isfinite(v))
        ? (uint8_t)0x7Fu
        : (uint8_t)__nv_cvt_float_to_fp8(v * sc, __NV_SATFINITE, __NV_E4M3);
  }
#else
  (void)Wout; (void)w8; (void)colInv; (void)C; (void)ovf;
#endif
}

// Single-pass zero-scratch fused Ada FP8 triangleOut:
//   NW=4 (R=64, 128 threads):  C in {256 (3 blk/SM), 320 (2 blk/SM), 384 (2 blk/SM)}
//   NW=8 (R=128, 256 threads): C in {448 (1 blk/SM, 2x Wout reuse), 512 (1 blk/SM, 2x Wout reuse)}
// T2E8=true reads E4M3 gate (1 B/elem, half DRAM traffic); T2E8=false reads FP16 gate (2 B/elem).
// Unified LIVE-capable loop handles both K == C and 0 < K < C (K % 64 == 0) with 0 B stack / 0 spills.
template <int C, int NW, bool T2E8, int MINB>
static __global__ void __launch_bounds__(NW * 32, MINB)
triOutAdaK(const uint8_t* __restrict__ w8, const float* __restrict__ colInv,
           const B16* __restrict__ prod, const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
           const void* __restrict__ t2Raw, P16* __restrict__ pair,
           int L, int Lp, RectDesc rm, int K, unsigned* __restrict__ ovf) {
#if TRIWA_DEV
  static_assert((C % 64) == 0 && C >= 256 && C <= 512, "wide C multiple of 64");
  static_assert(NW == 4 || NW == 8, "4 or 8 warps");
  constexpr int NTH = NW * 32, R = NW * 16, NST = 3, W_STG = 64 * 64;
  constexpr int K32_TOT = C / 32, KB_TOT = C / 64, NC_TILES = C / 64;

  extern __shared__ __align__(128) uint8_t smraw[];
  B16* Ps = reinterpret_cast<B16*>(smraw);
  const uint32_t sbase = su(smraw);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int kLim = K;
  const int kbLim = K >> 6;
  const int k32Lim = K >> 5;
  const size_t plane = rm.J ? rm.size : (size_t)Lp * (size_t)Lp;
  const size_t stride = (rm.J && rm.stride) ? rm.stride : plane;
  const unsigned Jr = rm.J ? (unsigned)rm.J : (unsigned)Lp;
  const size_t row0 = (size_t)blockIdx.x * (size_t)R;

  auto pairAt = [&](size_t row) -> size_t {
    if (row >= plane) return SIZE_MAX;
    const unsigned u = (unsigned)row, iq = u / Jr;
    const unsigned i = (unsigned)rm.i0 + iq, j = (unsigned)rm.j0 + (u - iq * Jr);
    return (i < (unsigned)L && j < (unsigned)L) ? (size_t)i * (size_t)L + (size_t)j : SIZE_MAX;
  };

  const size_t rowA = row0 + (size_t)warp * 16u + (size_t)g;
  const size_t rowB = rowA + 8u;
  const size_t peA = pairAt(rowA), peB = pairAt(rowB);
  const bool liveA = (peA != SIZE_MAX), liveB = (peB != SIZE_MAX);

  // ---- Phase 1: Load channel-major prod -> swizzled Ps[K][64] -> ldsm4t -> FP32 centerNorm -> reg E4M3 A ----
  uint32_t xa[K32_TOT][4];
  float rowInvA = 0.f, rowInvB = 0.f;
  const int pLoad = tid & 7;
  const int cLoad0 = tid >> 3;
  const int cStep = NTH >> 3;
  const int cLdSub = (lane >> 3) * 8 + (lane & 7);

  constexpr int ROUNDS = NW / 4;
#pragma unroll 1
  for (int rnd = 0; rnd < ROUNDS; ++rnd) {
    const size_t rChunk0 = row0 + (size_t)rnd * 64u;
    const size_t rowL = rChunk0 + (size_t)pLoad * 8u;
    const bool validL = (rowL < plane);
    const size_t srcOff = validL ? rowL : 0;
    for (int c = cLoad0; c < kLim; c += cStep)
      cp16(Ps + sw64_bf16(c, pLoad), prod + (size_t)c * stride + srcOff, validL);
    cpCommit();
    cpWait<0>();
    __syncthreads();

    const bool myRound = (ROUNDS == 1) || ((warp >> 2) == rnd);
    if (myRound) {
      const int wLoc = warp & 3;
      const int pA = wLoc * 2, pB = pA + 1;

      float sumA = 0.f, sumB = 0.f;
      bool badA = false, badB = false;
      for (int k32 = 0; k32 < k32Lim; ++k32) {
        uint32_t ra4[4], rb4[4];
        ldsm4t(ra4, su(Ps + sw64_bf16(k32 * 32 + cLdSub, pA)));
        ldsm4t(rb4, su(Ps + sw64_bf16(k32 * 32 + cLdSub, pB)));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 fa = bf2f(ra4[j]), fb = bf2f(rb4[j]);
          sumA += fa.x + fa.y;
          sumB += fb.x + fb.y;
          badA |= (liveA && !(isfinite(fa.x) && isfinite(fa.y)));
          badB |= (liveB && !(isfinite(fb.x) && isfinite(fb.y)));
        }
      }
      sumA += __shfl_xor_sync(~0u, sumA, 1);
      sumA += __shfl_xor_sync(~0u, sumA, 2);
      sumB += __shfl_xor_sync(~0u, sumB, 1);
      sumB += __shfl_xor_sync(~0u, sumB, 2);
      const float meanA = sumA * (1.f / (float)C), meanB = sumB * (1.f / (float)C);

      float varA = 0.f, varB = 0.f;
      for (int k32 = 0; k32 < k32Lim; ++k32) {
        uint32_t ra4[4], rb4[4];
        ldsm4t(ra4, su(Ps + sw64_bf16(k32 * 32 + cLdSub, pA)));
        ldsm4t(rb4, su(Ps + sw64_bf16(k32 * 32 + cLdSub, pB)));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 fa = bf2f(ra4[j]), fb = bf2f(rb4[j]);
          const float da0 = fa.x - meanA, da1 = fa.y - meanA;
          const float db0 = fb.x - meanB, db1 = fb.y - meanB;
          varA = fmaf(da0, da0, fmaf(da1, da1, varA));
          varB = fmaf(db0, db0, fmaf(db1, db1, varB));
        }
      }
      if (kLim < C) {
        const float deadPerLane = (float)((C - kLim) >> 2);
        varA = fmaf(deadPerLane, meanA * meanA, varA);
        varB = fmaf(deadPerLane, meanB * meanB, varB);
      }
      varA += __shfl_xor_sync(~0u, varA, 1);
      varA += __shfl_xor_sync(~0u, varA, 2);
      varB += __shfl_xor_sync(~0u, varB, 1);
      varB += __shfl_xor_sync(~0u, varB, 2);
      badA |= (liveA && (!isfinite(meanA) || !isfinite(varA)));
      badB |= (liveB && (!isfinite(meanB) || !isfinite(varB)));
      const float invA = (varA == 0.f && isfinite(meanA)) ? 0.f : rsqrtf(varA * (1.f / (float)C) + 1e-5f);
      const float invB = (varB == 0.f && isfinite(meanB)) ? 0.f : rsqrtf(varB * (1.f / (float)C) + 1e-5f);

      // Pass 3: Per-row amax + KITE pre-fmaxf !isfinite across live [0, K).
      float amA = 0.f, amB = 0.f;
      for (int k32 = 0; k32 < k32Lim; ++k32) {
        uint32_t ra4[4], rb4[4];
        ldsm4t(ra4, su(Ps + sw64_bf16(k32 * 32 + cLdSub, pA)));
        ldsm4t(rb4, su(Ps + sw64_bf16(k32 * 32 + cLdSub, pB)));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int ch = k32 * 32 + j * 8 + 2 * t;
          const float2 sc2 = __ldg(reinterpret_cast<const float2*>(cnScale + ch));
          const float2 of2 = __ldg(reinterpret_cast<const float2*>(cnOffset + ch));
          const float2 fa = bf2f(ra4[j]), fb = bf2f(rb4[j]);
          const float a0 = fmaf((fa.x - meanA) * invA, sc2.x, of2.x);
          const float a1 = fmaf((fa.y - meanA) * invA, sc2.y, of2.y);
          const float b0 = fmaf((fb.x - meanB) * invB, sc2.x, of2.x);
          const float b1 = fmaf((fb.y - meanB) * invB, sc2.y, of2.y);
          badA |= (liveA && !(isfinite(a0) && isfinite(a1)));
          badB |= (liveB && !(isfinite(b0) && isfinite(b1)));
          if (liveA) amA = fmaxf(amA, fmaxf(fabsf(a0), fabsf(a1)));
          if (liveB) amB = fmaxf(amB, fmaxf(fabsf(b0), fabsf(b1)));
        }
      }
      amA = fmaxf(amA, __shfl_xor_sync(~0u, amA, 1));
      amA = fmaxf(amA, __shfl_xor_sync(~0u, amA, 2));
      amB = fmaxf(amB, __shfl_xor_sync(~0u, amB, 1));
      amB = fmaxf(amB, __shfl_xor_sync(~0u, amB, 2));

      unsigned bA = badA ? 1u : 0u, bB = badB ? 1u : 0u;
      bA |= __shfl_xor_sync(~0u, bA, 1); bA |= __shfl_xor_sync(~0u, bA, 2);
      bB |= __shfl_xor_sync(~0u, bB, 1); bB |= __shfl_xor_sync(~0u, bB, 2);
      if (__any_sync(~0u, (bA | bB) != 0u) && lane == 0 && ovf) atomicExch(ovf, 1u);

      const float iA = (liveA && amA > 0.f) ? (amA * (1.f / QMAX_E4M3)) : 0.f;
      const float iB = (liveB && amB > 0.f) ? (amB * (1.f / QMAX_E4M3)) : 0.f;
      const float sA = (iA > 0.f) ? (1.f / iA) : 0.f;
      const float sB = (iB > 0.f) ? (1.f / iB) : 0.f;
      rowInvA = bA ? __int_as_float(0x7FC00000) : iA;
      rowInvB = bB ? __int_as_float(0x7FC00000) : iB;

      // Pass 4: Quantize into register-resident xa[k32][4].
#pragma unroll
      for (int k32 = 0; k32 < K32_TOT; ++k32) {
        if (k32 >= k32Lim) break;
        uint32_t ra4[4], rb4[4];
        ldsm4t(ra4, su(Ps + sw64_bf16(k32 * 32 + cLdSub, pA)));
        ldsm4t(rb4, su(Ps + sw64_bf16(k32 * 32 + cLdSub, pB)));
        float yA[8], yB[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int ch = k32 * 32 + j * 8 + 2 * t;
          const float2 sc2 = __ldg(reinterpret_cast<const float2*>(cnScale + ch));
          const float2 of2 = __ldg(reinterpret_cast<const float2*>(cnOffset + ch));
          const float2 fa = bf2f(ra4[j]), fb = bf2f(rb4[j]);
          yA[2 * j]     = fmaf((fa.x - meanA) * invA, sc2.x, of2.x) * sA;
          yA[2 * j + 1] = fmaf((fa.y - meanA) * invA, sc2.y, of2.y) * sA;
          yB[2 * j]     = fmaf((fb.x - meanB) * invB, sc2.x, of2.x) * sB;
          yB[2 * j + 1] = fmaf((fb.y - meanB) * invB, sc2.y, of2.y) * sB;
        }
        xa[k32][0] = bA ? 0x7F7F7F7Fu : (liveA ? e4x4(yA[0], yA[1], yA[2], yA[3]) : 0u);
        xa[k32][1] = bB ? 0x7F7F7F7Fu : (liveB ? e4x4(yB[0], yB[1], yB[2], yB[3]) : 0u);
        xa[k32][2] = bA ? 0x7F7F7F7Fu : (liveA ? e4x4(yA[4], yA[5], yA[6], yA[7]) : 0u);
        xa[k32][3] = bB ? 0x7F7F7F7Fu : (liveB ? e4x4(yB[4], yB[5], yB[6], yB[7]) : 0u);
      }
    }
    __syncthreads();
  }

  // ---- Phase 2: 3-stage cp.async sw64b Wout (BN=64, BK=64) overlaying Ps + Reg-Resident GEMM + 16B Gate+Residual ----
  const int totalTiles = NC_TILES * kbLim;
  const int wR0 = tid >> 2, wK16 = tid & 3;
  constexpr int W_ITERS = (NW == 4) ? 2 : 1;

  auto issueTile = [&](int tIdx, int s) {
    const int nb = tIdx / kbLim, kb = tIdx - nb * kbLim;
    uint8_t* dst = smraw + (size_t)s * (size_t)W_STG;
    const uint8_t* src = w8 + ((size_t)nb * (size_t)KB_TOT + (size_t)kb) * (size_t)W_STG + (wK16 << 4);
#pragma unroll
    for (int it = 0; it < W_ITERS; ++it) {
      const int r = it * 32 + wR0;
      cp16(dst + sw64b(r, wK16), src + (size_t)r * 64u, true);
    }
    cpCommit();
  };

  if (0 < totalTiles) issueTile(0, 0);
  if (1 < totalTiles) issueTile(1, 1);

  auto offB = [&](int rowBase, int kk) -> uint32_t {
    const int row = rowBase + (lane >> 4) * 8 + (lane & 7);
    const int ch16 = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };

  using T2Elem = std::conditional_t<T2E8, uint8_t, half>;
  using T2Vec  = std::conditional_t<T2E8, uint2, uint4>;
  P16* prA = pair + (liveA ? peA * (size_t)C : 0) + t * 8;
  P16* prB = pair + (liveB ? peB * (size_t)C : 0) + t * 8;
  const T2Elem* grA = reinterpret_cast<const T2Elem*>(t2Raw) + (liveA ? rowA * (size_t)C : 0) + t * 8;
  const T2Elem* grB = reinterpret_cast<const T2Elem*>(t2Raw) + (liveB ? rowB * (size_t)C : 0) + t * 8;

  int tileIdx = 0;
  bool badOut = false;
  for (int nb = 0; nb < NC_TILES; ++nb) {
    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;

#pragma unroll
    for (int kb = 0; kb < KB_TOT; ++kb) {
      if (kb >= kbLim) break;
      if (tileIdx + 1 < totalTiles) cpWait<1>();
      else                          cpWait<0>();
      __syncthreads();
      if (tileIdx + 2 < totalTiles) issueTile(tileIdx + 2, (tileIdx + 2) % NST);

      const uint32_t wT = sbase + (uint32_t)((tileIdx % NST) * W_STG);
      const uint32_t* a0 = xa[kb * 2 + 0];
      const uint32_t* a1 = xa[kb * 2 + 1];
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        uint32_t b0[4], b1[4];
        ldsm4(b0, wT + offB(p * 16, 0));
        ldsm4(b1, wT + offB(p * 16, 1));
        mma8f(acc[2 * p],     a0, b0[0], b0[1]);
        mma8f(acc[2 * p + 1], a0, b0[2], b0[3]);
        mma8f(acc[2 * p],     a1, b1[0], b1[1]);
        mma8f(acc[2 * p + 1], a1, b1[2], b1[3]);
      }
      ++tileIdx;
    }

    T2Vec gwA0, gwA1, gwB0, gwB1;
    uint4 pwA0, pwA1, pwB0, pwB1;
    if (liveA) {
      gwA0 = *reinterpret_cast<const T2Vec*>(grA + nb * 64 + 0);
      gwA1 = *reinterpret_cast<const T2Vec*>(grA + nb * 64 + 32);
      pwA0 = *reinterpret_cast<const uint4*>(prA + nb * 64 + 0);
      pwA1 = *reinterpret_cast<const uint4*>(prA + nb * 64 + 32);
    }
    if (liveB) {
      gwB0 = *reinterpret_cast<const T2Vec*>(grB + nb * 64 + 0);
      gwB1 = *reinterpret_cast<const T2Vec*>(grB + nb * 64 + 32);
      pwB0 = *reinterpret_cast<const uint4*>(prB + nb * 64 + 0);
      pwB1 = *reinterpret_cast<const uint4*>(prB + nb * 64 + 32);
    }

    const float4 c0a = __ldg(reinterpret_cast<const float4*>(colInv + nb * 64 + t * 8 + 0));
    const float4 c0b = __ldg(reinterpret_cast<const float4*>(colInv + nb * 64 + t * 8 + 4));
    const float4 c1a = __ldg(reinterpret_cast<const float4*>(colInv + nb * 64 + 32 + t * 8 + 0));
    const float4 c1b = __ldg(reinterpret_cast<const float4*>(colInv + nb * 64 + 32 + t * 8 + 4));
    const float cw0[8] = {c0a.x, c0a.y, c0a.z, c0a.w, c0b.x, c0b.y, c0b.z, c0b.w};
    const float cw1[8] = {c1a.x, c1a.y, c1a.z, c1a.w, c1b.x, c1b.y, c1b.z, c1b.w};

    auto epil8 = [&](P16* dst8, uint4 pw, T2Vec gw, int qBase, int sub, float rInv, const float* cw) {
      const uint32_t ps[4] = {pw.x, pw.y, pw.z, pw.w};
      uint32_t o[4];
      if constexpr (T2E8) {
        const uint16_t gs[4] = {
          (uint16_t)(gw.x & 0xFFFFu), (uint16_t)(gw.x >> 16),
          (uint16_t)(gw.y & 0xFFFFu), (uint16_t)(gw.y >> 16)
        };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 g2 = e4x2ToF2(gs[k]);
          const float2 v  = unpackP162(ps[k]);
          const float r0 = fmaf(acc[qBase + k][sub]     * (rInv * cw[2 * k]),     sigmH(g2.x), v.x);
          const float r1 = fmaf(acc[qBase + k][sub + 1] * (rInv * cw[2 * k + 1]), sigmH(g2.y), v.y);
          o[k] = packP162(r0, r1);
          badOut |= packedP162NonFinite(o[k]);
        }
      } else {
        const uint32_t gs[4] = {gw.x, gw.y, gw.z, gw.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 g2 = __half22float2(*reinterpret_cast<const half2*>(&gs[k]));
          const float2 v  = unpackP162(ps[k]);
          const float r0 = fmaf(acc[qBase + k][sub]     * (rInv * cw[2 * k]),     sigmH(g2.x), v.x);
          const float r1 = fmaf(acc[qBase + k][sub + 1] * (rInv * cw[2 * k + 1]), sigmH(g2.y), v.y);
          o[k] = packP162(r0, r1);
          badOut |= packedP162NonFinite(o[k]);
        }
      }
      *reinterpret_cast<uint4*>(dst8) = make_uint4(o[0], o[1], o[2], o[3]);
    };

    if (liveA) {
      epil8(prA + nb * 64 + 0,  pwA0, gwA0, 0, 0, rowInvA, cw0);
      epil8(prA + nb * 64 + 32, pwA1, gwA1, 4, 0, rowInvA, cw1);
    }
    if (liveB) {
      epil8(prB + nb * 64 + 0,  pwB0, gwB0, 0, 2, rowInvB, cw0);
      epil8(prB + nb * 64 + 32, pwB1, gwB1, 4, 2, rowInvB, cw1);
    }
  }
  if (__any_sync(~0u, badOut) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)w8; (void)colInv; (void)prod; (void)cnScale; (void)cnOffset; (void)t2Raw; (void)pair;
  (void)L; (void)Lp; (void)rm; (void)K; (void)ovf;
#endif
}

// ============================================================================
// Host Launchers & Readiness Probe
// ============================================================================

template <int C>
static bool prepInWidth() {
  cudaFuncAttributes a{};
  auto k0 = triInGemmAdaK<C, false>;
  auto k1 = triInGemmAdaK<C, true>;
  if (cudaFuncGetAttributes(&a, k0) != cudaSuccess || cudaFuncGetAttributes(&a, k1) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(k0, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TRIIN_SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TRIIN_SMEM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

template <int C, int NW, int MINB>
static bool prepOutWidth() {
  cudaFuncAttributes a{};
  auto k0 = triOutAdaK<C, NW, false, MINB>;
  auto k1 = triOutAdaK<C, NW, true,  MINB>;
  if (cudaFuncGetAttributes(&a, k0) != cudaSuccess || cudaFuncGetAttributes(&a, k1) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(k0, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)triOutSmem(C)) != cudaSuccess ||
      cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)triOutSmem(C)) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

bool ready() {
  cudaFuncAttributes p{};
  if (cudaFuncGetAttributes(&p, triwaProbeK) != cudaSuccess || p.maxThreadsPerBlock != 32) {
    (void)cudaGetLastError();
    return false;
  }
  return prepInWidth<256>() && prepInWidth<320>() && prepInWidth<384>() &&
         prepInWidth<448>() && prepInWidth<512>() &&
         prepOutWidth<256, 4, 3>() && prepOutWidth<320, 4, 2>() &&
         prepOutWidth<384, 4, 2>() && prepOutWidth<448, 8, 1>() &&
         prepOutWidth<512, 8, 1>();
}

void packTriIn(const half* Wp, const half* Wgate, const half* Wgl,
               uint8_t* w8, float* colInv, int C, unsigned* ovf, cudaStream_t stream) {
  const int ntot = (C >> 5) + ((C + 127) >> 7);
  const int nRows = ntot * 128;
  if (nRows <= 0) return;
  packTriInAdaK<<<(unsigned)nRows, 256, 0, stream>>>(Wp, Wgate, Wgl, w8, colInv, C, ovf);
}

template <int C, bool TR>
static bool launchTriInWidth(bool pair16, const float* pair, const float* mask,
                             const float* lnScale, const float* lnOffset,
                             const uint8_t* w8, const float* colInv,
                             uint8_t* x8, float* rowInv, int rChunk,
                             F8* a8, F8* b8, T2In* t2,
                             int n, int np, size_t cs, int liveAb, unsigned* ovf, cudaStream_t stream) {
  constexpr int NT2 = (C + 127) / 128;
  const int ntLive = liveAb + NT2;
  for (size_t q0 = 0; q0 < cs; q0 += (size_t)rChunk) {
    const int cnt = (int)std::min<size_t>((size_t)rChunk, cs - q0);
    const int cntPad = (cnt + 127) & ~127;
    if (pair16) {
      lnQuantRowAdaK<C, TR, P16><<<(unsigned)((cntPad + 7) / 8), 256, 0, stream>>>(
          pair, x8, rowInv, lnScale, lnOffset, n, np, q0, cnt, cntPad, ovf);
    } else {
      lnQuantRowAdaK<C, TR, float><<<(unsigned)((cntPad + 7) / 8), 256, 0, stream>>>(
          pair, x8, rowInv, lnScale, lnOffset, n, np, q0, cnt, cntPad, ovf);
    }
    triInGemmAdaK<C, TR><<<dim3((unsigned)ntLive, (unsigned)(cntPad / 128)), 128, TRIIN_SMEM, stream>>>(
        x8, w8, rowInv, colInv, mask, a8, b8, t2, n, np, cs, q0, liveAb, ovf);
  }
  return true;
}

bool launchTriIn(bool pair16, bool tr, int C,
                 const float* pair, const float* mask,
                 const float* lnScale, const float* lnOffset,
                 const uint8_t* w8, const float* colInv,
                 uint8_t* x8, float* rowInv, int rChunk,
                 F8* a8, F8* b8, T2In* t2,
                 int n, int np, size_t cs, int liveAb, unsigned* ovf, cudaStream_t stream) {
  auto go = [&](auto cTag) -> bool {
    constexpr int CC = decltype(cTag)::value;
    if (tr) return launchTriInWidth<CC, true>(pair16, pair, mask, lnScale, lnOffset, w8, colInv, x8, rowInv, rChunk, a8, b8, t2, n, np, cs, liveAb, ovf, stream);
    return launchTriInWidth<CC, false>(pair16, pair, mask, lnScale, lnOffset, w8, colInv, x8, rowInv, rChunk, a8, b8, t2, n, np, cs, liveAb, ovf, stream);
  };
  switch (C) {
    case 256: return go(std::integral_constant<int, 256>{});
    case 320: return go(std::integral_constant<int, 320>{});
    case 384: return go(std::integral_constant<int, 384>{});
    case 448: return go(std::integral_constant<int, 448>{});
    case 512: return go(std::integral_constant<int, 512>{});
    default:  return false;
  }
}

void packTriOut(const half* Wout, uint8_t* w8, float* colInv,
                int C, unsigned* ovf, cudaStream_t stream) {
  if (C <= 0) return;
  packWoutAdaK<<<(unsigned)C, 256, 0, stream>>>(Wout, w8, colInv, C, ovf);
}

bool launchTriOut(bool t2E8, int C,
                  const uint8_t* w8, const float* colInv,
                  const B16* prod, const float* cnScale, const float* cnOffset,
                  const void* t2, void* pair,
                  int L, int Lp, RectDesc rm, int K, unsigned* ovf, cudaStream_t stream) {
  size_t rows = rm.J ? rm.size : (size_t)Lp * (size_t)Lp;
  if (!rm.J && L > 0 && L < Lp) rows = (size_t)(L - 1) * (size_t)Lp + (size_t)L;
  P16* p16 = reinterpret_cast<P16*>(pair);
  const size_t sm = triOutSmem(C);

  auto go = [&](auto eTag) -> bool {
    constexpr bool EE = decltype(eTag)::value;
    switch (C) {
      case 256:
        triOutAdaK<256, 4, EE, 3><<<(unsigned)((rows + 63u) / 64u), 128, sm, stream>>>(w8, colInv, prod, cnScale, cnOffset, t2, p16, L, Lp, rm, K, ovf);
        return true;
      case 320:
        triOutAdaK<320, 4, EE, 2><<<(unsigned)((rows + 63u) / 64u), 128, sm, stream>>>(w8, colInv, prod, cnScale, cnOffset, t2, p16, L, Lp, rm, K, ovf);
        return true;
      case 384:
        triOutAdaK<384, 4, EE, 2><<<(unsigned)((rows + 63u) / 64u), 128, sm, stream>>>(w8, colInv, prod, cnScale, cnOffset, t2, p16, L, Lp, rm, K, ovf);
        return true;
      case 448:
        triOutAdaK<448, 8, EE, 1><<<(unsigned)((rows + 127u) / 128u), 256, sm, stream>>>(w8, colInv, prod, cnScale, cnOffset, t2, p16, L, Lp, rm, K, ovf);
        return true;
      case 512:
        triOutAdaK<512, 8, EE, 1><<<(unsigned)((rows + 127u) / 128u), 256, sm, stream>>>(w8, colInv, prod, cnScale, cnOffset, t2, p16, L, Lp, rm, K, ovf);
        return true;
      default:
        return false;
    }
  };
  return t2E8 ? go(std::true_type{}) : go(std::false_type{});
}

}  // namespace triwa
#endif
