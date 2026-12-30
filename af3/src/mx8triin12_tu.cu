// mx8triin12_tu.cu - GeForce/Spark Blackwell (sm_120a / sm_121a) L2-chunked 2-pass MXFP8 wide Triangle Input
// (C in {256, 320, 384, 448, 512}, T2=half). Guarded strictly by #if defined(__CUDA_ARCH_FEAT_SM120_ALL) ||
// defined(__CUDA_ARCH_FEAT_SM121_ALL) so multi-arch builds (sm_75..121a) compile clean with zero warnings and zero spills.
#include "mx8triin12.h"
#if LF_MXFP8_TRIIN_SM12
#ifndef LF_MX8TI12_WIDE320_NOSPILL
#define LF_MX8TI12_WIDE320_NOSPILL 1
#endif
#include <cmath>
#include <cstring>
#if LF_MXFP8_TRIIN_1P448_SM12
#include <mutex>
#endif
#include "pair16.h"
#include "tu_common.cuh"

namespace mx8ti12 {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define MX8TI12_DEV 1
static __global__ void __launch_bounds__(32) mx8ti12ProbeK() {}
#else
#define MX8TI12_DEV 0
static __global__ void mx8ti12ProbeK() {}
#endif

using F8 = __nv_fp8_e4m3;

static_assert((A_BYTES & 511u) == 0 && (B_BYTES & 511u) == 0 && (STG_BYTES & 511u) == 0, "SWIZZLE_64B 512B alignment law");
static_assert(SMEM <= 50176, "2-CTA/SM sm_120 SMEM budget");
static_assert((size_t)4 * 2 * 16 * 80 <= (size_t)3 * STG_BYTES, "a/b epilogue SMEM overlay fits");
static_assert((size_t)4 * 16 * 72 * 2 <= (size_t)3 * STG_BYTES, "t2 epilogue SMEM overlay fits");
#if LF_MXFP8_TRIIN_1P256_SM12
static_assert(SMEM_1P256 <= 50176, "2-CTA/SM sm_120 single-pass C=256 SMEM budget");
#endif
#if LF_MXFP8_TRIIN_1PWIDE_SM12
#if LF_MXFP8_TRIIN_1PBIG_SM12
static_assert(SMEM_1P320 <= 50176 && SMEM_1P320 <= SMEM, "2-CTA/SM sm_120 single-pass C=320 SMEM budget");
static_assert(SMEM_1P384 <= 101376 && SMEM_1P512 <= 101376, "1-CTA/SM sm_120 single-pass C=384/512 SMEM budget");
#if LF_MXFP8_TRIIN_1PDEEP_SM12
static_assert(SMEM_1P512D <= 101376, "1-CTA/SM sm_120 deep C=512 SMEM budget");
#endif
#else
static_assert(SMEM_1P320 <= 50176 && SMEM_1P384 <= 50176 && SMEM_1P512 <= 50176,
              "2-CTA/SM sm_120 single-pass wide SMEM budget");
static_assert(SMEM_1P320 <= SMEM && SMEM_1P384 <= SMEM && SMEM_1P512 <= SMEM,
              "single-pass wide SMEM fits within host fitsSmem(SMEM) gate");
#endif
#endif

#if LF_MXFP8_TRIIN_1P448_SM12
static_assert(SMEM_1P448_128 <= 101376 && SMEM_1P448_160 <= 101376, "1-CTA/SM sm_120 single-pass C=448 SMEM budget");
#endif

__device__ __forceinline__ uint32_t ue8m0Of(float amax) {
  uint32_t u;
  memcpy(&u, &amax, 4);
  const int code = (int)((u >> 23) & 0xFFu) - 8 + ((u & 0x7FFFFFu) > 0x600000u);
  return (uint32_t)(code < 1 ? 1 : code > 253 ? 253 : code);
}

__device__ __forceinline__ float ue8m0Inv(uint32_t code) {
  const uint32_t b = (254u - code) << 23;
  float f;
  memcpy(&f, &b, 4);
  return f;
}

#if MX8TI12_DEV
__device__ __forceinline__ float sigmH(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint32_t b, int c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(c) : "memory");
}
__device__ __forceinline__ void mb_expect(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t b, uint32_t par) {
  asm volatile("{\n .reg .pred P1;\n L:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra D;\n bra L;\n D:\n }\n"
               :: "r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
template <int BID>
__device__ __forceinline__ void mx8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "n"(BID), "r"(sfb));
}
__device__ __forceinline__ uint32_t e4x2(float a, float b) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
#if LF_MXFP8_TRIIN_1P256_SM12 || LF_MXFP8_TRIIN_1PWIDE_SM12 || LF_MXFP8_TRIIN_1P448_SM12
__device__ __forceinline__ uint32_t ldCsU32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.cs.b32 %0, [%1];\n" : "=r"(v) : "l"(p));
  return v;
}
__device__ __forceinline__ float2 ldCsF2(const float2* p) {
  float2 v;
  asm volatile("ld.global.cs.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ void stCsU4(uint4* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};\n" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
#endif
#endif

// One-time weight packer: Wp[C, 2C], Wgate[C, 2C], Wgl[C, C] -> MXFP8 w8[ntot*128, C] + sfW[ntot, C/64, 128] uint16.
// KITE law: elementwise !isfinite checked across all 32 inputs independent of fmaxf. Zero stack/spills.
static __global__ void __launch_bounds__(256)
packTriInMx8K(const half* __restrict__ Wp, const half* __restrict__ Wgate, const half* __restrict__ Wgl,
              uint8_t* __restrict__ w8, uint16_t* __restrict__ sfW, int C, unsigned* __restrict__ ovf) {
#if MX8TI12_DEV
  const int NAB = C >> 5, NT2 = (C + 127) >> 7, NTOT = NAB + NT2, NK64 = C >> 6;
  const int nRows = NTOT * 128;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= nRows * NK64) return;
  const int rowTot = idx % nRows, kb = idx / nRows;
  uint8_t* dst = w8 + (size_t)rowTot * C + kb * 64;
  size_t sfIdx = 0;

  bool colLive = true;
  const half* srcBase = nullptr;
  int srcLd = 0, srcCol = 0;
#if LF_MXFP8_TRIIN_1P256_SM12
  if (C == 256) {
    // 64-row tile layout for single-pass C=256 (BN=64, 2x32-col warp strips):
    //   ab tiles t64=0..15: two 32-row halves each [16 cols Wp, 16 cols Wgate] (8 channels/warp)
    //   t2 tiles t64=16..19: 64 contiguous cols of Wgl
    const int t64 = rowTot >> 6, cl64 = rowTot & 63;
    sfIdx = ((size_t)t64 * NK64 + kb) * 64 + cl64;
    if (t64 < 16) {
      const int seg = cl64 >> 4, i = cl64 & 15;
      srcBase = (seg & 1) ? Wgate : Wp;
      srcLd = 512;
      srcCol = t64 * 32 + (seg >> 1) * 16 + i;
    } else {
      srcBase = Wgl;
      srcLd = 256;
      srcCol = (t64 - 16) * 64 + cl64;
    }
  } else
#endif
#if LF_MXFP8_TRIIN_1PWIDE_SM12
#if !LF_MXFP8_TRIIN_1PBIG_SM12
  if (C == 384) {
    // 64-row tile layout for single-pass C=384 (BN=64, 2x32-col warp strips):
    //   ab tiles t64=0..23: two 32-row halves each [16 cols Wp, 16 cols Wgate] (8 channels/warp)
    //   t2 tiles t64=24..29: 64 contiguous cols of Wgl
    const int t64 = rowTot >> 6, cl64 = rowTot & 63;
    sfIdx = ((size_t)t64 * NK64 + kb) * 64 + cl64;
    if (t64 < 24) {
      const int seg = cl64 >> 4, i = cl64 & 15;
      srcBase = (seg & 1) ? Wgate : Wp;
      srcLd = 768;
      srcCol = t64 * 32 + (seg >> 1) * 16 + i;
    } else {
      srcBase = Wgl;
      srcLd = 384;
      srcCol = (t64 - 24) * 64 + cl64;
    }
  } else if (C == 320 || C == 512) {
#else
  if (C == 320 || C == 384 || C == 512) {
#endif
    // 128-row tile layout for single-pass C in {320, 512} (BN=128, 4x32-col warp strips):
    //   ab tiles t=0..NAB-1: four 32-row strips each [16 cols Wp, 16 cols Wgate] (8 channels/warp)
    //   t2 tiles t=NAB..NTOT-1: 128 contiguous cols of Wgl (zero-padded for C=320 tail)
    const int t = rowTot >> 7, cl = rowTot & 127;
    sfIdx = ((size_t)t * NK64 + kb) * 128 + cl;
    if (t < NAB) {
      const int seg = cl >> 4, i = cl & 15;
      srcBase = (seg & 1) ? Wgate : Wp;
      srcLd = 2 * C;
      srcCol = t * 64 + (seg >> 1) * 16 + i;
    } else {
      srcCol = (t - NAB) * 128 + cl;
      if (srcCol >= C) colLive = false;
      srcBase = Wgl;
      srcLd = C;
    }
  } else
#endif
  {
    const int t = rowTot >> 7, cl = rowTot & 127;
    sfIdx = ((size_t)t * NK64 + kb) * 128 + cl;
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
  }
  if (!colLive) {
    for (int k = 0; k < 64; ++k) dst[k] = 0;
    sfW[sfIdx] = 0x7F7Fu;
    return;
  }
  uint16_t sfPair = 0;
  for (int sub = 0; sub < 2; ++sub) {
    const int k0 = kb * 64 + sub * 32;
    bool bad = false;
    float am = 0.f;
    for (int i = 0; i < 32; ++i) {
      const float v = __half2float(srcBase[(size_t)(k0 + i) * srcLd + srcCol]);
      bad |= !isfinite(v);
      am = fmaxf(am, fabsf(v));
    }
    if (bad) {
      if (ovf) atomicExch(ovf, 1u);
      for (int i = 0; i < 32; ++i) {
        const float v = __half2float(srcBase[(size_t)(k0 + i) * srcLd + srcCol]);
        dst[sub * 32 + i] = !isfinite(v) ? uint8_t(0x7Fu) : uint8_t(0);
      }
      sfPair |= (uint16_t)(0xFFu << (8 * sub));
    } else {
      const uint32_t code = ue8m0Of(am);
      const float inv = ue8m0Inv(code);
      for (int i = 0; i < 32; ++i) {
        const float v = __half2float(srcBase[(size_t)(k0 + i) * srcLd + srcCol]);
        dst[sub * 32 + i] = (uint8_t)__nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
      }
      sfPair |= (uint16_t)(code << (8 * sub));
    }
  }
  sfW[sfIdx] = sfPair;
#else
  (void)Wp; (void)Wgate; (void)Wgl; (void)w8; (void)sfW; (void)C; (void)ovf;
#endif
}

// Pass 1: Fused FP32 LayerNorm + KITE pre-fmaxf !isfinite + per-32 UE8M0 MXFP8 quantization into L2-hot x8 [cnt, C].
// Supports both BF16 (PAIR16) and FP32 pair inputs, TR=false (outgoing) and TR=true (incoming).
template <int C, bool TR, class PT>
static __global__ void __launch_bounds__(256, 4)
lnQuantPlaneMx8K(const float* __restrict__ pairRaw, uint8_t* __restrict__ x8, uint16_t* __restrict__ sfX,
                 const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                 int n, int np, size_t qBase, int cnt, int cntPad, unsigned* __restrict__ ovf) {
#if MX8TI12_DEV
  constexpr int NK64 = C / 64;
  const int loc = (int)(blockIdx.x * 8 + (threadIdx.x >> 5));
  const int lane = (int)(threadIdx.x & 31);
  if (loc >= cntPad) return;
  if (loc >= cnt) {
    if (lane == 0) {
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) sfX[(size_t)kb * cntPad + loc] = 0x7F7Fu;
    }
    return;
  }
  const size_t q = qBase + (size_t)loc;
  const size_t pp = (size_t)np * np;
  bool real = false;
  size_t pr = 0;
  if (q < pp) {
    const unsigned u = (unsigned)q, iq = u / (unsigned)np, jq = u - iq * (unsigned)np;
    const unsigned ii = TR ? jq : iq, jj = TR ? iq : jq;
    real = (ii < (unsigned)n && jj < (unsigned)n);
    if (real) pr = (size_t)ii * n + jj;
  }
  float v0[NK64], v1[NK64], sum = 0.f;
  if (real) {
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
  } else {
#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) { v0[kb] = 0.f; v1[kb] = 0.f; }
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
  uint8_t* dstRow = x8 + (size_t)loc * C;
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    const int c = kb * 64 + lane * 2;
    const float2 s2 = __ldg(reinterpret_cast<const float2*>(lnScale + c));
    const float2 o2 = __ldg(reinterpret_cast<const float2*>(lnOffset + c));
    const float y0 = fmaf(v0[kb] * inv, s2.x, o2.x);
    const float y1 = fmaf(v1[kb] * inv, s2.y, o2.y);
    // KITE LAW: elementwise !isfinite strictly BEFORE fmaxf reduction (live mask `real`)
    // A finite centered row can overflow the sum of squares. rsqrtf(+Inf)
    // then returns zero and the affine outputs can all look finite.
    const bool bad = real && !(isfinite(var) && isfinite(y0) && isfinite(y1));
    if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
    float m = fmaxf(fabsf(y0), fabsf(y1));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 8));
    const uint32_t code = ue8m0Of(m);
    const float invS = ue8m0Inv(code);
    const uint32_t q16 = e4x2(y0 * invS, y1 * invS);
    const uint32_t peer = __shfl_xor_sync(~0u, q16, 1);
    if ((lane & 1) == 0) *reinterpret_cast<uint32_t*>(dstRow + c) = q16 | (peer << 16);
    const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 16);
    if (lane == 0) sfX[(size_t)kb * cntPad + loc] = (uint16_t)(c0 | (c1 << 8));
  }
#else
  (void)pairRaw; (void)x8; (void)sfX; (void)lnScale; (void)lnOffset;
  (void)n; (void)np; (void)qBase; (void)cnt; (void)cntPad; (void)ovf;
#endif
}

// Pass 2: 2-CTA/SM 128x128x64 2D-TMA SWIZZLE_64B MXFP8 GEMM + Fused Gate/Mask/Transpose Epilogue (T2=half).
// Full-sector coalesced epilogue: 64 B/ch (4x uint4) for a8/b8, 128 B/row (8x uint4) for t2.
template <int C, bool TR>
static __global__ void __launch_bounds__(128, 2)
mx8TriInGemm2PK(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmW,
                const uint16_t* __restrict__ sfX, const uint16_t* __restrict__ sfW,
                const float* __restrict__ mask, F8* __restrict__ a8, F8* __restrict__ b8, half* __restrict__ t2,
                int n, int np, size_t cs, size_t qBase, int cntPad, int liveAb, unsigned* __restrict__ ovf) {
#if MX8TI12_DEV
  constexpr int NK64 = C / 64, NAB = C / 32, ST = 3, NW = 4, WM = 64, MT = 4, NT = 8;
  extern __shared__ __align__(512) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG_BYTES);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int ti = (int)blockIdx.x;
  const int t = (ti < liveAb) ? ti : (NAB + (ti - liveAb));
  const int loc0 = (int)blockIdx.y * 128;
  const size_t row0 = qBase + (size_t)loc0;
  const size_t pp = (size_t)np * np;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issue = [&](int kb) {
    const int s = kb % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG_BYTES), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG_BYTES);
    tma2(st, &tmX, fb, kb * 64, loc0);
    tma2(st + A_BYTES, &tmW, fb, kb * 64, t * 128);
  };
  if (tid == 0) {
#pragma unroll
    for (int kb = 0; kb < ST; ++kb) if (kb < NK64) issue(kb);
  }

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
          if (ii < (unsigned)n && jj < (unsigned)n) mv = mask ? mask[(size_t)ii * n + jj] : 1.f;
        }
      }
      msk[mt][h] = mv;
    }

  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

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

  const int rA0 = loc0 + wm * WM + g + ((lane & 1) << 3);
  // The shared one-pass pack interleaves projection/gate every 16 columns.
  constexpr bool interleave16 = LF_MXFP8_TRIIN_1PWIDE_SM12 && (C == 320 || C == 384 || C == 512);
  constexpr int sfRows = (interleave16 && C == 384 && !LF_MXFP8_TRIIN_1PBIG_SM12) ? 64 : 128;
  const int sfTile = sfRows == 64 ? 2 * t + wn : t;
  const int rB0 = sfRows == 64 ? g : wn * 64 + g;
  uint32_t sA[MT], sB[NT], sA_next[MT], sB_next[NT];
  auto loadSF = [&](int kb, uint32_t* dA, uint32_t* dB) {
    const uint16_t* pA = sfX + (size_t)kb * cntPad + rA0;
    const uint16_t* pB = sfW + ((size_t)sfTile * NK64 + kb) * sfRows + rB0;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) dA[mt] = (uint32_t)__ldg(pA + mt * 16);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) dB[nt] = (uint32_t)__ldg(pB + nt * 8);
  };
  loadSF(0, sA, sB);
  if (1 < NK64) loadSF(1, sA_next, sB_next);

  for (int kb = 0; kb < NK64; ++kb) {
    const int s = kb % ST;
    if (tid == 0 && kb >= 1 && kb - 1 + ST < NK64) {
      mb_wait(bars + 8 * (ST + (kb - 1) % ST), (uint32_t)(((kb - 1) / ST) & 1));
      issue(kb - 1 + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kb / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG_BYTES), bT = aT + A_BYTES;
    uint32_t bReg[NT][2];
    uint32_t aReg[2][4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int np_ = 0; np_ < NT; np_ += 2) {
        uint32_t r[4];
        ldsm4(r, bT + offB(np_, kk));
        bReg[np_][0] = r[0]; bReg[np_][1] = r[1];
        bReg[np_ + 1][0] = r[2]; bReg[np_ + 1][1] = r[3];
      }
      ldsm4(aReg[0], aT + offA(0, kk));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int cur = mt & 1, nxt = cur ^ 1;
        if (mt + 1 < MT) ldsm4(aReg[nxt], aT + offA(mt + 1, kk));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          if (kk == 0) mx8<0>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[mt], sB[nt]);
          else         mx8<1>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[mt], sB[nt]);
        }
      }
    }
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
    if (kb + 1 < NK64) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sA[mt] = sA_next[mt];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = sB_next[nt];
      if (kb + 2 < NK64) loadSF(kb + 2, sA_next, sB_next);
    }
  }

  __syncthreads();
  bool badEpi = false;
  if (ti < liveAb) {
    // 64-byte full-sector coalesced a8/b8 stores: 16 ch x 64 rows buffered in overlay SMEM (LDT=80).
    constexpr int LDT = 80;
    uint8_t* Ta = sg + warp * (2 * 16 * LDT);
    uint8_t* Tb = Ta + 16 * LDT;
    const int chBase = t * 32 + wn * 16;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int r0 = mt * 16 + g;
      const size_t q0 = row0 + (size_t)(wm * WM + r0);
      const bool live0 = (q0 < pp), live1 = (q0 + 8 < pp);
      const float m0 = msk[mt][0], m1 = msk[mt][1];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int ch = j * 4 + tig;
        // Eight 8-column fragments per warp. The narrow pack has PPGGPPGG.
        const int pj = interleave16 ? j + (j & 2) : j;
        const float* pv = af[mt][pj];
        const float* gv = af[mt][pj + (interleave16 ? 2 : 4)];
        const float va0 = pv[0] * sigmH(gv[0]) * m0, vb0 = pv[1] * sigmH(gv[1]) * m0;
        const float va1 = pv[2] * sigmH(gv[2]) * m1, vb1 = pv[3] * sigmH(gv[3]) * m1;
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
    // 128-byte full-cacheline coalesced t2 half stores: 16 rows x 64 halfs buffered per mt in overlay SMEM (LDO=72).
    const int cBase = (t - NAB) * 128 + wn * 64;
    if (cBase < C) {
      constexpr int LDO = 72;
      half* Os = reinterpret_cast<half*>(sg) + (size_t)warp * (16 * LDO);
      const int c8 = (lane & 7) * 8, rL = lane >> 3;
      auto t2Row = [&](size_t q) -> size_t {
        if constexpr (!TR) return q;
        const unsigned u = (unsigned)q, iq = u / (unsigned)np;
        return (size_t)(u - iq * (unsigned)np) * (unsigned)np + iq;
      };
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const size_t qBaseMt = row0 + (size_t)(wm * WM + mt * 16);
        const bool live0 = (qBaseMt + g < pp), live1 = (qBaseMt + g + 8 < pp);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col = j * 8 + tig * 2;
          const float* fv = af[mt][j];
          const __half2 h0 = __floats2half2_rn(fv[0], fv[1]);
          const __half2 h1 = __floats2half2_rn(fv[2], fv[3]);
          uint32_t u0, u1;
          memcpy(&u0, &h0, 4);
          memcpy(&u1, &h1, 4);
          if (live0) badEpi |= ((u0 & 0x7C00u) == 0x7C00u) || ((u0 & 0x7C000000u) == 0x7C000000u);
          if (live1) badEpi |= ((u1 & 0x7C00u) == 0x7C00u) || ((u1 & 0x7C000000u) == 0x7C000000u);
          *reinterpret_cast<__half2*>(Os + g * LDO + col) = h0;
          *reinterpret_cast<__half2*>(Os + (g + 8) * LDO + col) = h1;
        }
        __syncwarp();
        if (cBase + c8 < C) {
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int rr = k * 4 + rL;
            const size_t q = qBaseMt + (size_t)rr;
            if (q < pp)
              *reinterpret_cast<uint4*>(t2 + t2Row(q) * (size_t)C + cBase + c8) =
                  *reinterpret_cast<const uint4*>(Os + rr * LDO + c8);
          }
        }
        if (mt < MT - 1) __syncwarp();
      }
    }
  }
  if (__any_sync(~0u, badEpi) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmX; (void)tmW; (void)sfX; (void)sfW; (void)mask; (void)a8; (void)b8; (void)t2;
  (void)n; (void)np; (void)cs; (void)qBase; (void)cntPad; (void)liveAb; (void)ovf;
#endif
}

#if LF_MXFP8_TRIIN_1P256_SM12
// Single-pass zero-scratch C=256 MXFP8 Triangle Input (0-ULP bit-exact to 2-pass mx8ti12<256>):
//   - Fuses LayerNorm + per-32 UE8M0 quantization directly into SWIZZLE_64B SMEM (sX: 128x256 = 32 KB)
//   - Streams all 20 BN=64 weight tiles (16 ab + 4 t2) via 3-stage 2D-TMA SWIZZLE_64B
//   - 8 warps (4x2, WM=32, WN=32, MT=2, NT=4) at 2 CTAs/SM = 16 warps/SM, zero __syncthreads() in tile loop
//   - Eliminates x8/sfX DRAM traffic and scratch allocation; streaming ld.global.cs / st.global.cs
template <bool TR, class PT>
static __global__ void __launch_bounds__(256, 2)
mx8TriIn1P256K(const float* __restrict__ pairRaw, const float* __restrict__ mask,
               const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
               const __grid_constant__ CUtensorMap tmW, const uint16_t* __restrict__ sfW,
               F8* __restrict__ a8, F8* __restrict__ b8, half* __restrict__ t2,
               int n, int np, size_t cs, int liveAb64, unsigned* __restrict__ ovf) {
#if MX8TI12_DEV
  constexpr int C = 256, NK64 = 4, BM = 128, BN = 64, WM_W = 4, WN_W = 2, NW = WM_W * WN_W;
  constexpr int WM = BM / WM_W, WN = BN / WN_W, MT = WM / 16, NT = WN / 8, ST = 3;
  constexpr int NAB64 = 16, NT2_64 = 4, CH_PER_WARP = WN / 4;
  constexpr uint32_t X_BYTES_1P = (uint32_t)(NK64 * BM * 64);
  constexpr uint32_t B_BYTES_1P = (uint32_t)(BN * 64);
  constexpr uint32_t WARP_EPI = (uint32_t)(2 * CH_PER_WARP * 32);
  constexpr uint32_t EPI_BYTES = (uint32_t)(NW * WARP_EPI);
  static_assert((B_BYTES_1P & 511u) == 0 && (X_BYTES_1P & 511u) == 0, "SWIZZLE_64B 512B alignment");
  static_assert(EPI_BYTES >= (uint32_t)(NK64 * BM * 2), "sSfX fits in sEpi during prologue");

  extern __shared__ __align__(512) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u, sbase = s0 + pad;
  uint8_t* sWraw = smraw + pad;
  const uint32_t sWbase = sbase;
  const uint32_t sXbase = sWbase + (uint32_t)(ST * B_BYTES_1P);
  uint8_t* sX = sWraw + (size_t)ST * B_BYTES_1P;
  uint8_t* sEpi = sX + X_BYTES_1P;
  uint16_t* sSfX = reinterpret_cast<uint16_t*>(sEpi);
  const uint32_t bars = sXbase + X_BYTES_1P + EPI_BYTES;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const size_t row0 = (size_t)blockIdx.x * BM;
  const size_t pp = (size_t)np * np;
  const int ntLive = liveAb64 + NT2_64;
  const int gSteps = ntLive * NK64;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto tileOf = [&](int ti) -> int { return (ti < liveAb64) ? ti : (NAB64 + (ti - liveAb64)); };
  auto issueW = [&](int gStep) {
    const int s = gStep % ST;
    const int t = tileOf(gStep >> 2), kb = gStep & 3;
    const uint32_t st = sWbase + (uint32_t)(s * B_BYTES_1P), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, B_BYTES_1P);
    tma2(st, &tmW, fb, kb * 64, t * BN);
  };
  if (tid == 0) {
#pragma unroll
    for (int gs = 0; gs < ST; ++gs) if (gs < gSteps) issueW(gs);
  }

  // Prologue: fused LayerNorm + KITE pre-fmaxf !isfinite + per-32 UE8M0 MXFP8 quant into SWIZZLE_64B sX
  constexpr int RPW = BM / NW;
  float sc0[NK64], sc1[NK64], of0[NK64], of1[NK64];
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    const int c = kb * 64 + lane * 2;
    const float2 s2 = __ldg(reinterpret_cast<const float2*>(lnScale + c));
    const float2 o2 = __ldg(reinterpret_cast<const float2*>(lnOffset + c));
    sc0[kb] = s2.x; sc1[kb] = s2.y; of0[kb] = o2.x; of1[kb] = o2.y;
  }
  for (int rp = 0; rp < RPW; ++rp) {
    const int r = warp + rp * NW;
    const size_t q = row0 + (size_t)r;
    bool real = false;
    size_t pr = 0;
    if (q < pp) {
      const unsigned u = (unsigned)q, iq = u / (unsigned)np, jq = u - iq * (unsigned)np;
      const unsigned ii = TR ? jq : iq, jj = TR ? iq : jq;
      real = (ii < (unsigned)n && jj < (unsigned)n);
      if (real) pr = (size_t)ii * n + jj;
    }
    float v0[NK64], v1[NK64], sum = 0.f;
    if (real) {
      if constexpr (std::is_same_v<PT, P16>) {
        const uint32_t* xp = reinterpret_cast<const uint32_t*>(reinterpret_cast<const P16*>(pairRaw) + pr * (size_t)C);
#pragma unroll
        for (int kb = 0; kb < NK64; ++kb) {
          const uint32_t raw = ldCsU32(xp + kb * 32 + lane);
          const float2 f = p2f(*reinterpret_cast<const P162*>(&raw));
          v0[kb] = f.x; v1[kb] = f.y;
          sum += f.x + f.y;
        }
      } else {
        const float2* xp = reinterpret_cast<const float2*>(pairRaw + pr * (size_t)C);
#pragma unroll
        for (int kb = 0; kb < NK64; ++kb) {
          const float2 f = ldCsF2(xp + kb * 32 + lane);
          v0[kb] = f.x; v1[kb] = f.y;
          sum += f.x + f.y;
        }
      }
    } else {
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) { v0[kb] = 0.f; v1[kb] = 0.f; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    const float mean = sum * (1.f / 256.f);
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
    const float inv = (var == 0.f && isfinite(mean)) ? 0.f : rsqrtf(var * (1.f / 256.f) + 1e-5f);
    const int swRow = (r >> 1) & 3;
    const int ch16 = lane >> 3, in16 = (lane & 7) * 2;
    const int swCol = ((ch16 ^ swRow) << 4) + in16;
#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const float y0 = fmaf(v0[kb] * inv, sc0[kb], of0[kb]);
      const float y1 = fmaf(v1[kb] * inv, sc1[kb], of1[kb]);
      // KITE law: elementwise !isfinite strictly BEFORE fmaxf reduction (live mask `real`)
      // A finite centered row can overflow the sum of squares. rsqrtf(+Inf)
      // then returns zero and the affine outputs can all look finite.
      const bool bad = real && !(isfinite(var) && isfinite(y0) && isfinite(y1));
      if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
      float m = fmaxf(fabsf(y0), fabsf(y1));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 8));
      const uint32_t code = ue8m0Of(m);
      const float invS = ue8m0Inv(code);
      const uint32_t q16 = e4x2(y0 * invS, y1 * invS);
      const uint32_t peer = __shfl_xor_sync(~0u, q16, 1);
      if ((lane & 1) == 0) *reinterpret_cast<uint32_t*>(sX + kb * (BM * 64) + r * 64 + swCol) = q16 | (peer << 16);
      const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 16);
      if (lane == 0) sSfX[kb * BM + r] = (uint16_t)(c0 | (c1 << 8));
    }
  }
  __syncthreads();

  uint32_t sA[NK64][MT];
  const int rA0 = wm * WM + g + ((lane & 1) << 3);
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) sA[kb][mt] = (uint32_t)sSfX[kb * BM + rA0 + mt * 16];
  __syncthreads();  // sSfX now free; sEpi privately owned per warp for entire tile loop

  float msk[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float mv = 0.f;
      if (liveAb64 > 0) {
        const size_t q = row0 + (size_t)(wm * WM + mt * 16 + g + h * 8);
        if (q < pp) {
          const unsigned u = (unsigned)q, iq = u / (unsigned)np, jq = u - iq * (unsigned)np;
          const unsigned ii = TR ? jq : iq, jj = TR ? iq : jq;
          if (ii < (unsigned)n && jj < (unsigned)n) mv = mask ? __ldg(mask + (size_t)ii * n + jj) : 1.f;
        }
      }
      msk[mt][h] = mv;
    }

  auto offA = [&](int kb, int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch16 = kk * 2 + (lane >> 4);
    return (uint32_t)(kb * (BM * 64) + row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np_, int kk) -> uint32_t {
    const int row = wn * WN + np_ * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch16 = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };

  const int rB0 = wn * WN + g;
  uint32_t sB[NT];
  uint8_t* myEpi = sEpi + (size_t)warp * WARP_EPI;
  bool badEpi = false;

  for (int ti = 0; ti < ntLive; ++ti) {
    const int t = tileOf(ti);
    float af[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const int gs = ti * NK64 + kb;
      const int s = gs % ST;
      if (tid == 0 && gs >= 1 && gs - 1 + ST < gSteps) {
        mb_wait(bars + 8 * (ST + (gs - 1) % ST), (uint32_t)(((gs - 1) / ST) & 1));
        issueW(gs - 1 + ST);
      }
      const uint16_t* pB = sfW + ((size_t)t * NK64 + kb) * BN + rB0;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = (uint32_t)__ldg(pB + nt * 8);
      __syncwarp();
      mb_wait(bars + 8 * s, (uint32_t)((gs / ST) & 1));
      const uint32_t bT = sWbase + (uint32_t)(s * B_BYTES_1P);
      uint32_t bReg[NT][2], aReg[2][4];
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
        for (int np_ = 0; np_ < NT; np_ += 2) {
          uint32_t r[4];
          ldsm4(r, bT + offB(np_, kk));
          bReg[np_][0] = r[0]; bReg[np_][1] = r[1];
          bReg[np_ + 1][0] = r[2]; bReg[np_ + 1][1] = r[3];
        }
        ldsm4(aReg[0], sXbase + offA(kb, 0, kk));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int cur = mt & 1, nxt = cur ^ 1;
          if (mt + 1 < MT) ldsm4(aReg[nxt], sXbase + offA(kb, mt + 1, kk));
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            if (kk == 0) mx8<0>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[kb][mt], sB[nt]);
            else         mx8<1>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[kb][mt], sB[nt]);
          }
        }
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(bars + 8 * (ST + s));
    }

    if (ti < liveAb64) {
      uint8_t* Ta = myEpi;
      uint8_t* Tb = myEpi + CH_PER_WARP * 32;
      const int chBase = t * 16 + wn * CH_PER_WARP;
      constexpr int NJ = NT / 2;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int r0 = mt * 16 + g;
        const size_t q0 = row0 + (size_t)(wm * WM + r0);
        const bool live0 = (q0 < pp), live1 = (q0 + 8 < pp);
        const float m0 = msk[mt][0], m1 = msk[mt][1];
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
          const int ch = j * 4 + tig;
          const float* pv = af[mt][j];
          const float* gv = af[mt][j + NJ];
          const float va0 = pv[0] * sigmH(gv[0]) * m0, vb0 = pv[1] * sigmH(gv[1]) * m0;
          const float va1 = pv[2] * sigmH(gv[2]) * m1, vb1 = pv[3] * sigmH(gv[3]) * m1;
          if (live0) badEpi |= !(isfinite(va0) && isfinite(vb0));
          if (live1) badEpi |= !(isfinite(va1) && isfinite(vb1));
          Ta[ch * 32 + r0]     = (uint8_t)__nv_cvt_float_to_fp8(va0, __NV_SATFINITE, __NV_E4M3);
          Tb[ch * 32 + r0]     = (uint8_t)__nv_cvt_float_to_fp8(vb0, __NV_SATFINITE, __NV_E4M3);
          Ta[ch * 32 + r0 + 8] = (uint8_t)__nv_cvt_float_to_fp8(va1, __NV_SATFINITE, __NV_E4M3);
          Tb[ch * 32 + r0 + 8] = (uint8_t)__nv_cvt_float_to_fp8(vb1, __NV_SATFINITE, __NV_E4M3);
        }
      }
      __syncwarp();
      if (lane < CH_PER_WARP * 2) {
        const int chl = lane >> 1, r16 = (lane & 1) * 16;
        const size_t q = row0 + (size_t)(wm * WM + r16);
        if (q < cs) {
          const size_t at = (size_t)(chBase + chl) * cs + q;
          stCsU4(reinterpret_cast<uint4*>(a8 + at), *reinterpret_cast<const uint4*>(Ta + chl * 32 + r16));
          stCsU4(reinterpret_cast<uint4*>(b8 + at), *reinterpret_cast<const uint4*>(Tb + chl * 32 + r16));
        }
      }
      __syncwarp();
    } else {
      const int cBase = (t - NAB64) * BN + wn * WN;
      constexpr int LDO = WN + 8;  // 40 halfs -> 4 rows * 40 * 2 = 320 B <= 512 B WARP_EPI
      half* Os = reinterpret_cast<half*>(myEpi);
      constexpr int C8_PER_ROW = WN / 8;
      const int c8 = (lane & (C8_PER_ROW - 1)) * 8, rL = lane / C8_PER_ROW;
      auto t2Row = [&](size_t q) -> size_t {
        if constexpr (!TR) return q;
        const unsigned u = (unsigned)q, iq = u / (unsigned)np;
        return (size_t)(u - iq * (unsigned)np) * (unsigned)np + iq;
      };
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const size_t qBaseMt = row0 + (size_t)(wm * WM + mt * 16);
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const bool liveRow = (qBaseMt + (size_t)(hr * 8 + g) < pp);
#pragma unroll
          for (int sub = 0; sub < 2; ++sub) {
            if ((g >> 2) == sub) {
#pragma unroll
              for (int j = 0; j < NT; ++j) {
                const float* fv = af[mt][j];
                const __half2 h = hr == 0 ? __floats2half2_rn(fv[0], fv[1]) : __floats2half2_rn(fv[2], fv[3]);
                uint32_t u;
                memcpy(&u, &h, 4);
                if (liveRow) badEpi |= ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
                *reinterpret_cast<__half2*>(Os + (g & 3) * LDO + j * 8 + tig * 2) = h;
              }
            }
            __syncwarp();
            if (rL < 4) {
              const size_t q = qBaseMt + (size_t)(hr * 8 + sub * 4 + rL);
              if (q < pp)
                stCsU4(reinterpret_cast<uint4*>(t2 + t2Row(q) * (size_t)C + cBase + c8),
                       *reinterpret_cast<const uint4*>(Os + rL * LDO + c8));
            }
            __syncwarp();
          }
        }
      }
    }
  }
  if (__any_sync(~0u, badEpi) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)pairRaw; (void)mask; (void)lnScale; (void)lnOffset; (void)tmW; (void)sfW;
  (void)a8; (void)b8; (void)t2; (void)n; (void)np; (void)cs; (void)liveAb64; (void)ovf;
#endif
}
#endif

#if LF_MXFP8_TRIIN_1PWIDE_SM12 || LF_MXFP8_TRIIN_1P448_SM12
#if MX8TI12_DEV
// Zero-SMEM, zero-__syncwarp() register-shuffle transpose for 16 rows x 8 channels -> 8 lanes write uint4.
__device__ __forceinline__ void storeAbTurn8(F8* dst, size_t cs, int chBase, size_t q,
                                             uint32_t v00, uint32_t v01, uint32_t v10, uint32_t v11,
                                             int g, int tig) {
  const uint32_t p0 = v00 | (v01 << 8), p1 = v10 | (v11 << 8);
  const bool hiHalf = (g >= 4);
  const uint32_t peer = __shfl_xor_sync(~0u, hiHalf ? p0 : p1, 16);
  const uint32_t lo4 = hiHalf ? peer : p0, hi4 = hiHalf ? p1 : peer;
  const uint32_t pack = (lo4 & 0xFFu) | ((hi4 & 0xFFu) << 8) | ((lo4 & 0xFF00u) << 8) | ((hi4 & 0xFF00u) << 16);
  const int base = (hiHalf ? 16 : 0) | tig;
  const uint32_t r0 = __shfl_sync(~0u, pack, base + 0), r1 = __shfl_sync(~0u, pack, base + 4);
  const uint32_t r2 = __shfl_sync(~0u, pack, base + 8), r3 = __shfl_sync(~0u, pack, base + 12);
  if ((g & 3) == 0 && q < cs) {
    const uint32_t t01_lo = __byte_perm(r0, r1, 0x5140u), t23_lo = __byte_perm(r2, r3, 0x5140u);
    const uint32_t t01_hi = __byte_perm(r0, r1, 0x7362u), t23_hi = __byte_perm(r2, r3, 0x7362u);
    const int ch = (hiHalf ? 4 : 0) + tig;
    stCsU4(reinterpret_cast<uint4*>(dst + (size_t)(chBase + ch) * cs + q),
           make_uint4(__byte_perm(t01_lo, t23_lo, 0x5410u), __byte_perm(t01_lo, t23_lo, 0x7632u),
                      __byte_perm(t01_hi, t23_hi, 0x5410u), __byte_perm(t01_hi, t23_hi, 0x7632u)));
  }
}
#endif
#endif

#if LF_MXFP8_TRIIN_1PWIDE_SM12

// Single-pass zero-scratch zero-sEpi MXFP8 wide Triangle Input for C in {320, 384, 512}:
//   - C=320: BM=96, BN=128, 2x4=8w (256 th), ST=2 (47,648 B <= 50,176 B, 2 CTAs/SM)
//   - C=384: 1PBIG=1: BM=192, BN=128, 3x4=12w, ST=3 (98,864 B, 1 CTA/SM); 1PBIG=0: BM=96, BN=64, 3x2=6w, ST=3 (2 CTAs/SM)
//   - C=512: 1PDEEP=1: BM=128, BN=128, 4x4=16w, ST=4 (98,880 B, 1 CTA/SM);
//            1PBIG=1:  BM=128, BN=128, 4x4=16w, ST=3 (90,672 B, 1 CTA/SM);
//            1PBIG=0:  BM=64,  BN=128, 2x4=8w,  ST=2 (49,696 B, 2 CTAs/SM)
// sSfX overlays stage ST-1 before fence_async_smem + __syncthreads + stage-(ST-1) TMA issue;
// both a/b (storeAbTurn8) and t2 (turn) epilogues are 100% register-shuffle, zero SMEM, zero __syncwarp().
template <int C, bool TR, class PT, int BM, int BN, int WM_W, int WN_W, int ST, int MINB = 2>
static __global__ void __launch_bounds__(WM_W * WN_W * 32, MINB)
mx8TriIn1PWideK(const __grid_constant__ CUtensorMap tmW,
                const float* __restrict__ pairRaw, const float* __restrict__ mask,
                const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                const uint16_t* __restrict__ sfW,
                F8* __restrict__ a8, F8* __restrict__ b8, half* __restrict__ t2,
                int n, int np, size_t cs, int liveAbTile, unsigned* __restrict__ ovf) {
#if MX8TI12_DEV
  constexpr int NK64 = C / 64, NW = WM_W * WN_W;
  constexpr int WM = BM / WM_W, WN = BN / WN_W, MT = WM / 16, NT = WN / 8;
  constexpr int NAB_T = (4 * C) / BN, NT2_T = (C + BN - 1) / BN;
  constexpr uint32_t B_BYTES_W = (uint32_t)(BN * 64);
  constexpr uint32_t X_BYTES_W = (uint32_t)(NK64 * BM * 64);
  static_assert(WN == 32 && NT == 4, "WN=32 register-shuffle epilogue geometry");
  static_assert((B_BYTES_W & 511u) == 0 && (X_BYTES_W & 511u) == 0, "SWIZZLE_64B 512B alignment");
  static_assert(B_BYTES_W >= (uint32_t)(NK64 * BM * 2), "sSfX fits in stage ST-1");
  static_assert(ST < NK64, "initial prefetch fits inside tile 0");

  extern __shared__ __align__(512) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u, sbase = s0 + pad;
  uint8_t* sWraw = smraw + pad;
  const uint32_t sWbase = sbase;
  const uint32_t sXbase = sWbase + (uint32_t)(ST * B_BYTES_W);
  uint8_t* sX = sWraw + (size_t)ST * B_BYTES_W;
  uint16_t* sSfX = reinterpret_cast<uint16_t*>(sWraw + (size_t)(ST - 1) * B_BYTES_W);
  const uint32_t bars = sXbase + X_BYTES_W;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = (WN_W == 4) ? (warp >> 2) : (warp >> 1);
  const int wn = (WN_W == 4) ? (warp & 3)  : (warp & 1);
  const size_t row0 = (size_t)blockIdx.x * BM;
  const size_t pp = (size_t)np * np;
  const int ntLive = liveAbTile + NT2_T;
  const int gSteps = ntLive * NK64;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto tileOf = [&](int ti) -> int { return (ti < liveAbTile) ? ti : (NAB_T + (ti - liveAbTile)); };
  auto issueTK = [&](int s, int ti, int kb) {
    const uint32_t st = sWbase + (uint32_t)(s * B_BYTES_W), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, B_BYTES_W);
    tma2(st, &tmW, fb, kb * 64, tileOf(ti) * BN);
  };
  if (tid == 0) {
#pragma unroll
    for (int gs = 0; gs < ST - 1; ++gs) if (gs < gSteps) issueTK(gs, 0, gs);
  }

  constexpr int RPW = BM / NW;
  float sc0[NK64], sc1[NK64], of0[NK64], of1[NK64];
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    const int c = kb * 64 + lane * 2;
    const float2 s2 = __ldg(reinterpret_cast<const float2*>(lnScale + c));
    const float2 o2 = __ldg(reinterpret_cast<const float2*>(lnOffset + c));
    sc0[kb] = s2.x; sc1[kb] = s2.y; of0[kb] = o2.x; of1[kb] = o2.y;
  }
  bool badProl = false;
  for (int rp = 0; rp < RPW; ++rp) {
    const int r = warp + rp * NW;
    const size_t q = row0 + (size_t)r;
    bool real = false;
    size_t pr = 0;
    if (q < pp) {
      const unsigned u = (unsigned)q, iq = u / (unsigned)np, jq = u - iq * (unsigned)np;
      const unsigned ii = TR ? jq : iq, jj = TR ? iq : jq;
      real = (ii < (unsigned)n && jj < (unsigned)n);
      if (real) pr = (size_t)ii * n + jj;
    }
    float v0[NK64], v1[NK64], sum = 0.f;
    if (real) {
      if constexpr (std::is_same_v<PT, P16>) {
        const uint32_t* xp = reinterpret_cast<const uint32_t*>(reinterpret_cast<const P16*>(pairRaw) + pr * (size_t)C);
#pragma unroll
        for (int kb = 0; kb < NK64; ++kb) {
          const uint32_t raw = ldCsU32(xp + kb * 32 + lane);
          const float2 f = p2f(*reinterpret_cast<const P162*>(&raw));
          v0[kb] = f.x; v1[kb] = f.y; sum += f.x + f.y;
        }
      } else {
        const float2* xp = reinterpret_cast<const float2*>(pairRaw + pr * (size_t)C);
#pragma unroll
        for (int kb = 0; kb < NK64; ++kb) {
          const float2 f = ldCsF2(xp + kb * 32 + lane);
          v0[kb] = f.x; v1[kb] = f.y; sum += f.x + f.y;
        }
      }
    } else {
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) { v0[kb] = 0.f; v1[kb] = 0.f; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    const float mean = sum * (1.f / (float)C);
    float var = 0.f;
#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const float d0 = v0[kb] - mean, d1 = v1[kb] - mean;
      v0[kb] = d0; v1[kb] = d1;
      var = fmaf(d0, d0, var); var = fmaf(d1, d1, var);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
    const float inv = (var == 0.f && isfinite(mean)) ? 0.f : rsqrtf(var * (1.f / (float)C) + 1e-5f);
    const int swRow = (r >> 1) & 3;
    const int ch16 = lane >> 3, in16 = (lane & 7) * 2;
    const int swCol = ((ch16 ^ swRow) << 4) + in16;
#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const float y0 = fmaf(v0[kb] * inv, sc0[kb], of0[kb]);
      const float y1 = fmaf(v1[kb] * inv, sc1[kb], of1[kb]);
      badProl |= real && !(isfinite(var) && isfinite(y0) && isfinite(y1));
      float m = fmaxf(fabsf(y0), fabsf(y1));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 8));
      const uint32_t code = ue8m0Of(m);
      const float invS = ue8m0Inv(code);
      const uint32_t q16 = e4x2(y0 * invS, y1 * invS);
      const uint32_t peer = __shfl_xor_sync(~0u, q16, 1);
      if ((lane & 1) == 0) *reinterpret_cast<uint32_t*>(sX + kb * (BM * 64) + r * 64 + swCol) = q16 | (peer << 16);
      const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 16);
      if (lane == 0) sSfX[kb * BM + r] = (uint16_t)(c0 | (c1 << 8));
    }
  }
  if (__any_sync(~0u, badProl) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncthreads();

#if LF_MX8TI12_WIDE320_NOSPILL
  constexpr bool PACK_SA = (C == 320 && TR);
  uint32_t sA[PACK_SA ? 1 : NK64][PACK_SA ? 1 : MT];
  uint32_t sAPack[PACK_SA ? ((NK64 * MT + 1) / 2) : 1];
  const int rA0 = wm * WM + g + ((lane & 1) << 3);
  if constexpr (PACK_SA) {
#pragma unroll
    for (int i = 0; i < (NK64 * MT + 1) / 2; ++i) {
      const int i0 = 2 * i, i1 = i0 + 1;
      const uint32_t lo = (uint32_t)sSfX[(i0 / MT) * BM + rA0 + (i0 % MT) * 16];
      const uint32_t hi = (i1 < NK64 * MT) ? (uint32_t)sSfX[(i1 / MT) * BM + rA0 + (i1 % MT) * 16] : 0u;
      sAPack[i] = lo | (hi << 16);
    }
  } else {
#pragma unroll
    for (int kb = 0; kb < NK64; ++kb)
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sA[kb][mt] = (uint32_t)sSfX[kb * BM + rA0 + mt * 16];
  }
#else
  uint32_t sA[NK64][MT];
  const int rA0 = wm * WM + g + ((lane & 1) << 3);
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) sA[kb][mt] = (uint32_t)sSfX[kb * BM + rA0 + mt * 16];
#endif
  fence_async_smem();
  __syncthreads();

  if (tid == 0 && (ST - 1) < gSteps) issueTK(ST - 1, 0, ST - 1);

#if LF_MX8TI12_WIDE320_NOSPILL
  float msk[PACK_SA ? 1 : MT][PACK_SA ? 1 : 2];
  auto loadMaskRow = [&](size_t q) -> float {
    if (liveAbTile > 0 && q < pp) {
      const unsigned u = (unsigned)q, iq = u / (unsigned)np, jq = u - iq * (unsigned)np;
      const unsigned ii = TR ? jq : iq, jj = TR ? iq : jq;
      if (ii < (unsigned)n && jj < (unsigned)n) return mask ? __ldg(mask + (size_t)ii * n + jj) : 1.f;
    }
    return 0.f;
  };
  if constexpr (!PACK_SA) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        msk[mt][h] = loadMaskRow(row0 + (size_t)(wm * WM + mt * 16 + g + h * 8));
      }
    }
  }
#else
  float msk[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float mv = 0.f;
      if (liveAbTile > 0) {
        const size_t q = row0 + (size_t)(wm * WM + mt * 16 + g + h * 8);
        if (q < pp) {
          const unsigned u = (unsigned)q, iq = u / (unsigned)np, jq = u - iq * (unsigned)np;
          const unsigned ii = TR ? jq : iq, jj = TR ? iq : jq;
          if (ii < (unsigned)n && jj < (unsigned)n) mv = mask ? __ldg(mask + (size_t)ii * n + jj) : 1.f;
        }
      }
      msk[mt][h] = mv;
    }
#endif

  auto offA = [&](int kb, int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch16 = kk * 2 + (lane >> 4);
    return (uint32_t)(kb * (BM * 64) + row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np_, int kk) -> uint32_t {
    const int row = wn * WN + np_ * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch16 = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto turn = [&](uint32_t (&w)[4]) {
    const bool o1 = lane & 1, o2 = lane & 2;
    const uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1), r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
    if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
    const uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2), s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
    if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
  };

  const int rB0 = wn * WN + g;
  uint32_t sB[NT];
  bool badEpi = false;
  int curS = 0, prvS = 0, nxtTi = 0, nxtKb = ST, gs = 0;
  uint32_t curPar = 0, prvPar = 0;

  for (int ti = 0; ti < ntLive; ++ti) {
    const int t = tileOf(ti);
    float af[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      if (tid == 0 && gs >= 1 && nxtTi < ntLive) {
        mb_wait(bars + 8 * (ST + prvS), prvPar);
        issueTK(prvS, nxtTi, nxtKb);
        if (++nxtKb == NK64) { nxtKb = 0; ++nxtTi; }
      }
      const uint16_t* pB = sfW + ((size_t)t * NK64 + kb) * BN + rB0;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = (uint32_t)__ldg(pB + nt * 8);
      __syncwarp();
      mb_wait(bars + 8 * curS, curPar);
      const uint32_t bT = sWbase + (uint32_t)(curS * B_BYTES_W);
      uint32_t bReg[NT][2], aReg[2][4];
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
        for (int np_ = 0; np_ < NT; np_ += 2) {
          uint32_t r[4];
          ldsm4(r, bT + offB(np_, kk));
          bReg[np_][0] = r[0]; bReg[np_][1] = r[1];
          bReg[np_ + 1][0] = r[2]; bReg[np_ + 1][1] = r[3];
        }
        ldsm4(aReg[0], sXbase + offA(kb, 0, kk));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int cur = mt & 1, nxt = cur ^ 1;
          if (mt + 1 < MT) ldsm4(aReg[nxt], sXbase + offA(kb, mt + 1, kk));
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
#if LF_MX8TI12_WIDE320_NOSPILL
            uint32_t sfA_cur;
            if constexpr (PACK_SA) {
              const int sIdx = kb * MT + mt;
              sfA_cur = (sIdx & 1) ? (sAPack[sIdx >> 1] >> 16) : (sAPack[sIdx >> 1] & 0xFFFFu);
            } else {
              sfA_cur = sA[kb][mt];
            }
            if (kk == 0) mx8<0>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sfA_cur, sB[nt]);
            else         mx8<1>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sfA_cur, sB[nt]);
#else
            if (kk == 0) mx8<0>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[kb][mt], sB[nt]);
            else         mx8<1>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[kb][mt], sB[nt]);
#endif
          }
        }
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(bars + 8 * (ST + curS));
      prvS = curS; prvPar = curPar;
      if (++curS == ST) { curS = 0; curPar ^= 1u; }
      ++gs;
    }

    if (ti < liveAbTile) {
      const int chBase = t * (BN / 4) + wn * 8;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const size_t qBaseMt = row0 + (size_t)(wm * WM + mt * 16);
        const size_t q0 = qBaseMt + (size_t)g;
        const bool live0 = (q0 < pp), live1 = (q0 + 8 < pp);
#if LF_MX8TI12_WIDE320_NOSPILL
        float m0, m1;
        if constexpr (PACK_SA) { m0 = loadMaskRow(q0); m1 = loadMaskRow(q0 + 8); }
        else { m0 = msk[mt][0]; m1 = msk[mt][1]; }
#else
        const float m0 = msk[mt][0], m1 = msk[mt][1];
#endif
        const float *p0 = af[mt][0], *g0 = af[mt][2], *p1 = af[mt][1], *g1 = af[mt][3];
        const float va00 = p0[0] * sigmH(g0[0]) * m0, vb00 = p0[1] * sigmH(g0[1]) * m0;
        const float va01 = p0[2] * sigmH(g0[2]) * m1, vb01 = p0[3] * sigmH(g0[3]) * m1;
        const float va10 = p1[0] * sigmH(g1[0]) * m0, vb10 = p1[1] * sigmH(g1[1]) * m0;
        const float va11 = p1[2] * sigmH(g1[2]) * m1, vb11 = p1[3] * sigmH(g1[3]) * m1;
        if (live0) badEpi |= !(isfinite(va00) && isfinite(vb00) && isfinite(va10) && isfinite(vb10));
        if (live1) badEpi |= !(isfinite(va01) && isfinite(vb01) && isfinite(va11) && isfinite(vb11));
        storeAbTurn8(a8, cs, chBase, qBaseMt,
                     (uint8_t)__nv_cvt_float_to_fp8(va00, __NV_SATFINITE, __NV_E4M3),
                     (uint8_t)__nv_cvt_float_to_fp8(va01, __NV_SATFINITE, __NV_E4M3),
                     (uint8_t)__nv_cvt_float_to_fp8(va10, __NV_SATFINITE, __NV_E4M3),
                     (uint8_t)__nv_cvt_float_to_fp8(va11, __NV_SATFINITE, __NV_E4M3), g, tig);
        storeAbTurn8(b8, cs, chBase, qBaseMt,
                     (uint8_t)__nv_cvt_float_to_fp8(vb00, __NV_SATFINITE, __NV_E4M3),
                     (uint8_t)__nv_cvt_float_to_fp8(vb01, __NV_SATFINITE, __NV_E4M3),
                     (uint8_t)__nv_cvt_float_to_fp8(vb10, __NV_SATFINITE, __NV_E4M3),
                     (uint8_t)__nv_cvt_float_to_fp8(vb11, __NV_SATFINITE, __NV_E4M3), g, tig);
      }
    } else {
      const int cBase = (t - NAB_T) * BN + wn * WN;
      if (cBase < C) {
        const int cDst = cBase + tig * 8;
        auto t2Row = [&](size_t q) -> size_t {
          if constexpr (!TR) return q;
          const unsigned u = (unsigned)q, iq = u / (unsigned)np;
          return (size_t)(u - iq * (unsigned)np) * (unsigned)np + iq;
        };
#if LF_MX8TI12_WIDE320_NOSPILL
        unsigned trIq = 0u, trJq = 0u;
        if constexpr (PACK_SA) {
          const size_t qStart = row0 + (size_t)(wm * WM + g);
          if (qStart < pp) {
            const unsigned u0 = (unsigned)qStart;
            trIq = u0 / (unsigned)np;
            trJq = u0 - trIq * (unsigned)np;
          }
        }
#endif
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const size_t qBaseMt = row0 + (size_t)(wm * WM + mt * 16);
#pragma unroll
          for (int hr = 0; hr < 2; ++hr) {
            const size_t qRow = qBaseMt + (size_t)(hr * 8 + g);
            const bool liveRow = (qRow < pp);
            uint32_t hw[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float* fv = af[mt][j];
              const __half2 h = hr == 0 ? __floats2half2_rn(fv[0], fv[1]) : __floats2half2_rn(fv[2], fv[3]);
              uint32_t u;
              memcpy(&u, &h, 4);
              if (liveRow) badEpi |= ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
              hw[j] = u;
            }
            turn(hw);
            if (liveRow) {
#if LF_MX8TI12_WIDE320_NOSPILL
              const size_t dstRow = PACK_SA ? ((size_t)trJq * (unsigned)np + trIq) : t2Row(qRow);
              stCsU4(reinterpret_cast<uint4*>(t2 + dstRow * (size_t)C + cDst),
                     make_uint4(hw[0], hw[1], hw[2], hw[3]));
#else
              stCsU4(reinterpret_cast<uint4*>(t2 + t2Row(qRow) * (size_t)C + cDst),
                     make_uint4(hw[0], hw[1], hw[2], hw[3]));
#endif
            }
#if LF_MX8TI12_WIDE320_NOSPILL
            if constexpr (PACK_SA) {
              trJq += 8u;
              while (trJq >= (unsigned)np) { trJq -= (unsigned)np; ++trIq; }
            }
#endif
          }
        }
      }
    }
  }
  if (__any_sync(~0u, badEpi) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmW; (void)pairRaw; (void)mask; (void)lnScale; (void)lnOffset; (void)sfW;
  (void)a8; (void)b8; (void)t2; (void)n; (void)np; (void)cs; (void)liveAbTile; (void)ovf;
#endif
}
#endif

#if LF_MXFP8_TRIIN_1P448_SM12
// Single-pass zero-scratch zero-sEpi MXFP8 Triangle Input for Mol-1 C=448 (0-ULP bit-exact to 2-pass):
//   - BM=128, BN=128, 4x2=8w  (256 th, WM=32, WN=64, MT=2, NT=8, ST=3): 82,480 B SMEM, 0 B spills (n in [304, 599])
//   - BM=160, BN=128, 5x2=10w (320 th, WM=32, WN=64, MT=2, NT=8, ST=3): 96,816 B SMEM, 0 B spills (n >= 600)
// Reuses stock C=448 32-col packTriInMx8K layout unchanged (0 merge conflict with 2-pass fallback or mx8touttin12).
template <bool TR, class PT, int BM, int WM_W, int ST>
static __global__ void __launch_bounds__(WM_W * 2 * 32, 1)
mx8TriIn1P448K(const __grid_constant__ CUtensorMap tmW,
               const float* __restrict__ pairRaw, const float* __restrict__ mask,
               const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
               const uint16_t* __restrict__ sfW,
               F8* __restrict__ a8, F8* __restrict__ b8, half* __restrict__ t2,
               int n, int np, size_t cs, int liveAbTile, unsigned* __restrict__ ovf) {
#if MX8TI12_DEV
  constexpr int C = 448, BN = 128, WN_W = 2, NK64 = 7, NW = WM_W * WN_W;
  constexpr int WM = BM / WM_W, WN = 64, MT = WM / 16, NT = 8;
  constexpr int NAB_T = (4 * C) / BN, NT2_T = (C + BN - 1) / BN;
  constexpr uint32_t B_BYTES_W = (uint32_t)(BN * 64);
  constexpr uint32_t X_BYTES_W = (uint32_t)(NK64 * BM * 64);
  static_assert(BM % NW == 0 && WM == 32 && MT == 2 && NT == 8, "1P448 geometry");
  static_assert((B_BYTES_W & 511u) == 0 && (X_BYTES_W & 511u) == 0, "SWIZZLE_64B 512B alignment");
  static_assert(B_BYTES_W >= (uint32_t)(NK64 * BM * 2), "sSfX fits in stage ST-1");
  static_assert(ST < NK64, "initial prefetch fits inside tile 0");

  extern __shared__ __align__(512) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u, sbase = s0 + pad;
  uint8_t* sWraw = smraw + pad;
  const uint32_t sWbase = sbase;
  const uint32_t sXbase = sWbase + (uint32_t)(ST * B_BYTES_W);
  uint8_t* sX = sWraw + (size_t)ST * B_BYTES_W;
  uint16_t* sSfX = reinterpret_cast<uint16_t*>(sWraw + (size_t)(ST - 1) * B_BYTES_W);
  const uint32_t bars = sXbase + X_BYTES_W;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const size_t row0 = (size_t)blockIdx.x * BM;
  const size_t pp = (size_t)np * np;
  const int ntLive = liveAbTile + NT2_T;
  const int gSteps = ntLive * NK64;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto tileOf = [&](int ti) -> int { return (ti < liveAbTile) ? ti : (NAB_T + (ti - liveAbTile)); };
  auto issueTK = [&](int s, int ti, int kb) {
    const uint32_t st = sWbase + (uint32_t)(s * B_BYTES_W), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, B_BYTES_W);
    tma2(st, &tmW, fb, kb * 64, tileOf(ti) * BN);
  };
  if (tid == 0) {
#pragma unroll
    for (int gs = 0; gs < ST - 1; ++gs) if (gs < gSteps) issueTK(gs, 0, gs);
  }

  constexpr int RPW = BM / NW;
  float sc0[NK64], sc1[NK64], of0[NK64], of1[NK64];
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    const int c = kb * 64 + lane * 2;
    const float2 s2 = __ldg(reinterpret_cast<const float2*>(lnScale + c));
    const float2 o2 = __ldg(reinterpret_cast<const float2*>(lnOffset + c));
    sc0[kb] = s2.x; sc1[kb] = s2.y; of0[kb] = o2.x; of1[kb] = o2.y;
  }
  bool badProl = false;
  for (int rp = 0; rp < RPW; ++rp) {
    const int r = warp + rp * NW;
    const size_t q = row0 + (size_t)r;
    bool real = false;
    size_t pr = 0;
    if (q < pp) {
      const unsigned u = (unsigned)q, iq = u / (unsigned)np, jq = u - iq * (unsigned)np;
      const unsigned ii = TR ? jq : iq, jj = TR ? iq : jq;
      real = (ii < (unsigned)n && jj < (unsigned)n);
      if (real) pr = (size_t)ii * n + jj;
    }
    float v0[NK64], v1[NK64], sum = 0.f;
    if (real) {
      if constexpr (std::is_same_v<PT, P16>) {
        const uint32_t* xp = reinterpret_cast<const uint32_t*>(reinterpret_cast<const P16*>(pairRaw) + pr * (size_t)C);
#pragma unroll
        for (int kb = 0; kb < NK64; ++kb) {
          const uint32_t raw = ldCsU32(xp + kb * 32 + lane);
          const float2 f = p2f(*reinterpret_cast<const P162*>(&raw));
          v0[kb] = f.x; v1[kb] = f.y; sum += f.x + f.y;
        }
      } else {
        const float2* xp = reinterpret_cast<const float2*>(pairRaw + pr * (size_t)C);
#pragma unroll
        for (int kb = 0; kb < NK64; ++kb) {
          const float2 f = ldCsF2(xp + kb * 32 + lane);
          v0[kb] = f.x; v1[kb] = f.y; sum += f.x + f.y;
        }
      }
    } else {
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) { v0[kb] = 0.f; v1[kb] = 0.f; }
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    const float mean = sum * (1.f / (float)C);
    float var = 0.f;
#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const float d0 = v0[kb] - mean, d1 = v1[kb] - mean;
      v0[kb] = d0; v1[kb] = d1;
      var = fmaf(d0, d0, var); var = fmaf(d1, d1, var);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
    const float inv = (var == 0.f && isfinite(mean)) ? 0.f : rsqrtf(var * (1.f / (float)C) + 1e-5f);
    const int swRow = (r >> 1) & 3;
    const int ch16 = lane >> 3, in16 = (lane & 7) * 2;
    const int swCol = ((ch16 ^ swRow) << 4) + in16;
#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const float y0 = fmaf(v0[kb] * inv, sc0[kb], of0[kb]);
      const float y1 = fmaf(v1[kb] * inv, sc1[kb], of1[kb]);
      // KITE law: elementwise !isfinite strictly BEFORE fmaxf reduction (live mask `real`)
      badProl |= real && !(isfinite(var) && isfinite(y0) && isfinite(y1));
      float m = fmaxf(fabsf(y0), fabsf(y1));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
      m = fmaxf(m, __shfl_xor_sync(~0u, m, 8));
      const uint32_t code = ue8m0Of(m);
      const float invS = ue8m0Inv(code);
      const uint32_t q16 = e4x2(y0 * invS, y1 * invS);
      const uint32_t peer = __shfl_xor_sync(~0u, q16, 1);
      if ((lane & 1) == 0) *reinterpret_cast<uint32_t*>(sX + kb * (BM * 64) + r * 64 + swCol) = q16 | (peer << 16);
      const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 16);
      if (lane == 0) sSfX[kb * BM + r] = (uint16_t)(c0 | (c1 << 8));
    }
  }
  if (__any_sync(~0u, badProl) && lane == 0 && ovf) atomicExch(ovf, 1u);
  __syncthreads();

  uint32_t sA[NK64][MT];
  const int rA0 = wm * WM + g + ((lane & 1) << 3);
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) sA[kb][mt] = (uint32_t)sSfX[kb * BM + rA0 + mt * 16];
  fence_async_smem();
  __syncthreads();
  if (tid == 0 && (ST - 1) < gSteps) issueTK(ST - 1, 0, ST - 1);

  float msk[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float mv = 0.f;
      if (liveAbTile > 0) {
        const size_t q = row0 + (size_t)(wm * WM + mt * 16 + g + h * 8);
        if (q < pp) {
          const unsigned u = (unsigned)q, iq = u / (unsigned)np, jq = u - iq * (unsigned)np;
          const unsigned ii = TR ? jq : iq, jj = TR ? iq : jq;
          if (ii < (unsigned)n && jj < (unsigned)n) mv = mask ? __ldg(mask + (size_t)ii * n + jj) : 1.f;
        }
      }
      msk[mt][h] = mv;
    }

  auto offA = [&](int kb, int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch16 = kk * 2 + (lane >> 4);
    return (uint32_t)(kb * (BM * 64) + row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np_, int kk) -> uint32_t {
    const int row = wn * WN + np_ * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch16 = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto turn = [&](uint32_t (&w)[4]) {
    const bool o1 = lane & 1, o2 = lane & 2;
    const uint32_t r0 = __shfl_xor_sync(~0u, o1 ? w[0] : w[1], 1), r1 = __shfl_xor_sync(~0u, o1 ? w[2] : w[3], 1);
    if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
    const uint32_t s0 = __shfl_xor_sync(~0u, o2 ? w[0] : w[2], 2), s1 = __shfl_xor_sync(~0u, o2 ? w[1] : w[3], 2);
    if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
  };

  const int rB0 = wn * WN + g;
  uint32_t sB[NT];
  bool badEpi = false;
  int curS = 0, prvS = 0, nxtTi = 0, nxtKb = ST, gs = 0;
  uint32_t curPar = 0, prvPar = 0;

  for (int ti = 0; ti < ntLive; ++ti) {
    const int t = tileOf(ti);
    float af[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      if (tid == 0 && gs >= 1 && nxtTi < ntLive) {
        mb_wait(bars + 8 * (ST + prvS), prvPar);
        issueTK(prvS, nxtTi, nxtKb);
        if (++nxtKb == NK64) { nxtKb = 0; ++nxtTi; }
      }
      const uint16_t* pB = sfW + ((size_t)t * NK64 + kb) * BN + rB0;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = (uint32_t)__ldg(pB + nt * 8);
      __syncwarp();
      mb_wait(bars + 8 * curS, curPar);
      const uint32_t bT = sWbase + (uint32_t)(curS * B_BYTES_W);
      uint32_t bReg[NT][2], aReg[2][4];
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
        for (int np_ = 0; np_ < NT; np_ += 2) {
          uint32_t r[4];
          ldsm4(r, bT + offB(np_, kk));
          bReg[np_][0] = r[0]; bReg[np_][1] = r[1];
          bReg[np_ + 1][0] = r[2]; bReg[np_ + 1][1] = r[3];
        }
        ldsm4(aReg[0], sXbase + offA(kb, 0, kk));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int cur = mt & 1, nxt = cur ^ 1;
          if (mt + 1 < MT) ldsm4(aReg[nxt], sXbase + offA(kb, mt + 1, kk));
#pragma unroll
          for (int nt = 0; nt < NT; ++nt) {
            if (kk == 0) mx8<0>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[kb][mt], sB[nt]);
            else         mx8<1>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[kb][mt], sB[nt]);
          }
        }
      }
      fence_async_smem();
      __syncwarp();
      if (lane == 0) mb_arrive(bars + 8 * (ST + curS));
      prvS = curS; prvPar = curPar;
      if (++curS == ST) { curS = 0; curPar ^= 1u; }
      ++gs;
    }

    if (ti < liveAbTile) {
      const int chBase = t * 32 + wn * 16;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const size_t qBaseMt = row0 + (size_t)(wm * WM + mt * 16);
        const size_t q0 = qBaseMt + (size_t)g;
        const bool live0 = (q0 < pp), live1 = (q0 + 8 < pp);
        const float m0 = msk[mt][0], m1 = msk[mt][1];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const float *p0 = af[mt][sub * 2 + 0], *g0 = af[mt][4 + sub * 2 + 0];
          const float *p1 = af[mt][sub * 2 + 1], *g1 = af[mt][4 + sub * 2 + 1];
          const float va00 = p0[0] * sigmH(g0[0]) * m0, vb00 = p0[1] * sigmH(g0[1]) * m0;
          const float va01 = p0[2] * sigmH(g0[2]) * m1, vb01 = p0[3] * sigmH(g0[3]) * m1;
          const float va10 = p1[0] * sigmH(g1[0]) * m0, vb10 = p1[1] * sigmH(g1[1]) * m0;
          const float va11 = p1[2] * sigmH(g1[2]) * m1, vb11 = p1[3] * sigmH(g1[3]) * m1;
          if (live0) badEpi |= !(isfinite(va00) && isfinite(vb00) && isfinite(va10) && isfinite(vb10));
          if (live1) badEpi |= !(isfinite(va01) && isfinite(vb01) && isfinite(va11) && isfinite(vb11));
          storeAbTurn8(a8, cs, chBase + sub * 8, qBaseMt,
                       (uint8_t)__nv_cvt_float_to_fp8(va00, __NV_SATFINITE, __NV_E4M3),
                       (uint8_t)__nv_cvt_float_to_fp8(va01, __NV_SATFINITE, __NV_E4M3),
                       (uint8_t)__nv_cvt_float_to_fp8(va10, __NV_SATFINITE, __NV_E4M3),
                       (uint8_t)__nv_cvt_float_to_fp8(va11, __NV_SATFINITE, __NV_E4M3), g, tig);
          storeAbTurn8(b8, cs, chBase + sub * 8, qBaseMt,
                       (uint8_t)__nv_cvt_float_to_fp8(vb00, __NV_SATFINITE, __NV_E4M3),
                       (uint8_t)__nv_cvt_float_to_fp8(vb01, __NV_SATFINITE, __NV_E4M3),
                       (uint8_t)__nv_cvt_float_to_fp8(vb10, __NV_SATFINITE, __NV_E4M3),
                       (uint8_t)__nv_cvt_float_to_fp8(vb11, __NV_SATFINITE, __NV_E4M3), g, tig);
        }
      }
    } else {
      const int cBase = (t - NAB_T) * BN + wn * WN;
      if (cBase < C) {
        auto t2Row = [&](size_t q) -> size_t {
          if constexpr (!TR) return q;
          const unsigned u = (unsigned)q, iq = u / (unsigned)np;
          return (size_t)(u - iq * (unsigned)np) * (unsigned)np + iq;
        };
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const size_t qBaseMt = row0 + (size_t)(wm * WM + mt * 16);
#pragma unroll
          for (int hr = 0; hr < 2; ++hr) {
            const size_t qRow = qBaseMt + (size_t)(hr * 8 + g);
            const bool liveRow = (qRow < pp);
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
              const int cDst = cBase + sub * 32 + tig * 8;
              uint32_t hw[4];
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                const float* fv = af[mt][sub * 4 + j];
                const __half2 h = hr == 0 ? __floats2half2_rn(fv[0], fv[1]) : __floats2half2_rn(fv[2], fv[3]);
                uint32_t u;
                memcpy(&u, &h, 4);
                if (liveRow) badEpi |= ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
                hw[j] = u;
              }
              turn(hw);
              if (liveRow && cDst < C)
                stCsU4(reinterpret_cast<uint4*>(t2 + t2Row(qRow) * (size_t)C + cDst),
                       make_uint4(hw[0], hw[1], hw[2], hw[3]));
            }
          }
        }
      }
    }
  }
  if (__any_sync(~0u, badEpi) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmW; (void)pairRaw; (void)mask; (void)lnScale; (void)lnOffset; (void)sfW;
  (void)a8; (void)b8; (void)t2; (void)n; (void)np; (void)cs; (void)liveAbTile; (void)ovf;
#endif
}
#endif

static bool encode2D(CUtensorMap* out, const uint8_t* ptr, int cols, int rows, uint32_t boxRows = 128u) {
  if (!ptr || (((uintptr_t)ptr) & 15) != 0 || cols <= 0 || (cols & 15) != 0 || rows <= 0) return false;
  const cuuint64_t dims[2] = { (cuuint64_t)cols, (cuuint64_t)rows };
  const cuuint64_t strides[1] = { (cuuint64_t)cols };
  const cuuint32_t box[2] = { 64u, boxRows };
  const cuuint32_t elem[2] = { 1u, 1u };
  const CUresult r = lf_tu::tmaEncoder()(
      out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint8_t*>(ptr), dims, strides, box, elem,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS;
}

template <int C>
static bool prepWidth() {
  cudaFuncAttributes a{};
  auto k0 = mx8TriInGemm2PK<C, false>;
  auto k1 = mx8TriInGemm2PK<C, true>;
  if (cudaFuncGetAttributes(&a, k0) != cudaSuccess || cudaFuncGetAttributes(&a, k1) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(k0, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

#if LF_MXFP8_TRIIN_1P256_SM12
static bool prep1P256() {
  cudaFuncAttributes a{};
  auto k0p = mx8TriIn1P256K<false, P16>;
  auto k1p = mx8TriIn1P256K<true, P16>;
  auto k0f = mx8TriIn1P256K<false, float>;
  auto k1f = mx8TriIn1P256K<true, float>;
  if (cudaFuncGetAttributes(&a, k0p) != cudaSuccess || cudaFuncGetAttributes(&a, k1p) != cudaSuccess ||
      cudaFuncGetAttributes(&a, k0f) != cudaSuccess || cudaFuncGetAttributes(&a, k1f) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(k0p, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_1P256) != cudaSuccess ||
      cudaFuncSetAttribute(k1p, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_1P256) != cudaSuccess ||
      cudaFuncSetAttribute(k0f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_1P256) != cudaSuccess ||
      cudaFuncSetAttribute(k1f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_1P256) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}
#endif

#if LF_MXFP8_TRIIN_1PWIDE_SM12
template <int C, int BM, int BN, int WM_W, int WN_W, int ST, int MINB, size_t SM>
static bool prep1PWideOne() {
  cudaFuncAttributes a{};
  auto k0p = mx8TriIn1PWideK<C, false, P16, BM, BN, WM_W, WN_W, ST, MINB>;
  auto k1p = mx8TriIn1PWideK<C, true,  P16, BM, BN, WM_W, WN_W, ST, MINB>;
  auto k0f = mx8TriIn1PWideK<C, false, float, BM, BN, WM_W, WN_W, ST, MINB>;
  auto k1f = mx8TriIn1PWideK<C, true,  float, BM, BN, WM_W, WN_W, ST, MINB>;
  if (cudaFuncGetAttributes(&a, k0p) != cudaSuccess || cudaFuncGetAttributes(&a, k1p) != cudaSuccess ||
      cudaFuncGetAttributes(&a, k0f) != cudaSuccess || cudaFuncGetAttributes(&a, k1f) != cudaSuccess ||
      cudaFuncSetAttribute(k0p, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM) != cudaSuccess ||
      cudaFuncSetAttribute(k1p, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM) != cudaSuccess ||
      cudaFuncSetAttribute(k0f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM) != cudaSuccess ||
      cudaFuncSetAttribute(k1f, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  // Opting in to dynamic shared memory does not check the register budget
  // of the native or JIT-selected kernel for this block size.
  auto fits = [](auto k) {
    int blocks = 0;
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k, WM_W * WN_W * 32, SM) == cudaSuccess &&
           blocks >= 1;
  };
  if (!fits(k0p) || !fits(k1p) || !fits(k0f) || !fits(k1f)) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

template <int C, int BM, int BN, int WM_W, int WN_W, int ST, int MINB, size_t SM>
static bool launch1PWide(bool pairBf16, bool tr,
                         const float* pair, const float* mask, const float* lnScale, const float* lnOffset,
                         const CUtensorMap& tmW, const uint16_t* sfW,
                         F8* a8, F8* b8, half* t2,
                         int n, int np, size_t cs, int liveAb, unsigned* ovf, cudaStream_t stream) {
  if (cs == 0) return true;
  if (cs > (size_t)UINT32_MAX) return false;
  const unsigned grid = (unsigned)((cs + (size_t)BM - 1u) / (size_t)BM);
  constexpr int NTH = WM_W * WN_W * 32;
  const int liveAbTile = (BN == 64) ? (liveAb * 2) : liveAb;
  if (pairBf16) {
    if (tr) mx8TriIn1PWideK<C, true,  P16, BM, BN, WM_W, WN_W, ST, MINB><<<grid, NTH, SM, stream>>>(
        tmW, pair, mask, lnScale, lnOffset, sfW, a8, b8, t2, n, np, cs, liveAbTile, ovf);
    else    mx8TriIn1PWideK<C, false, P16, BM, BN, WM_W, WN_W, ST, MINB><<<grid, NTH, SM, stream>>>(
        tmW, pair, mask, lnScale, lnOffset, sfW, a8, b8, t2, n, np, cs, liveAbTile, ovf);
  } else {
    if (tr) mx8TriIn1PWideK<C, true,  float, BM, BN, WM_W, WN_W, ST, MINB><<<grid, NTH, SM, stream>>>(
        tmW, pair, mask, lnScale, lnOffset, sfW, a8, b8, t2, n, np, cs, liveAbTile, ovf);
    else    mx8TriIn1PWideK<C, false, float, BM, BN, WM_W, WN_W, ST, MINB><<<grid, NTH, SM, stream>>>(
        tmW, pair, mask, lnScale, lnOffset, sfW, a8, b8, t2, n, np, cs, liveAbTile, ovf);
  }
  return true;
}
#endif

#if LF_MXFP8_TRIIN_1P448_SM12
template <int BM, int WM_W, int ST, size_t SM>
static bool prep1P448One() {
  int dev = 0, maj = 0, min = 0, maxSmem = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (maj != 12 || (min != 0 && min != 1) || maxSmem <= 0 || SM > (size_t)maxSmem) return false;
  const int targetBin = maj * 10 + min;
  auto checkOne = [&](auto k) -> bool {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, k) != cudaSuccess ||
        a.binaryVersion != targetBin || a.ptxVersion < 120 || a.numRegs <= 4 ||
        (size_t)a.sharedSizeBytes + SM > (size_t)maxSmem) {
      (void)cudaGetLastError();
      return false;
    }
    {
      static std::mutex mu;
      std::lock_guard<std::mutex> lk(mu);
      if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
    }
    int blocks = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, k, WM_W * 2 * 32, SM) != cudaSuccess || blocks < 1) {
      (void)cudaGetLastError();
      return false;
    }
    return true;
  };
  return checkOne(mx8TriIn1P448K<false, P16,   BM, WM_W, ST>) &&
         checkOne(mx8TriIn1P448K<true,  P16,   BM, WM_W, ST>) &&
         checkOne(mx8TriIn1P448K<false, float, BM, WM_W, ST>) &&
         checkOne(mx8TriIn1P448K<true,  float, BM, WM_W, ST>);
}

template <int BM, int WM_W, int ST, size_t SM>
static bool launch1P448(bool pairBf16, bool tr,
                        const float* pair, const float* mask, const float* lnScale, const float* lnOffset,
                        const CUtensorMap& tmW, const uint16_t* sfW,
                        F8* a8, F8* b8, half* t2,
                        int n, int np, size_t cs, int liveAb, unsigned* ovf, cudaStream_t stream) {
  if (cs == 0) return true;
  if (cs > (size_t)UINT32_MAX || liveAb <= 0 || liveAb > 14) return false;
  const unsigned grid = (unsigned)((cs + (size_t)BM - 1u) / (size_t)BM);
  constexpr int NTH = WM_W * 2 * 32;
  if (pairBf16) {
    if (tr) mx8TriIn1P448K<true,  P16,   BM, WM_W, ST><<<grid, NTH, SM, stream>>>(
        tmW, pair, mask, lnScale, lnOffset, sfW, a8, b8, t2, n, np, cs, liveAb, ovf);
    else    mx8TriIn1P448K<false, P16,   BM, WM_W, ST><<<grid, NTH, SM, stream>>>(
        tmW, pair, mask, lnScale, lnOffset, sfW, a8, b8, t2, n, np, cs, liveAb, ovf);
  } else {
    if (tr) mx8TriIn1P448K<true,  float, BM, WM_W, ST><<<grid, NTH, SM, stream>>>(
        tmW, pair, mask, lnScale, lnOffset, sfW, a8, b8, t2, n, np, cs, liveAb, ovf);
    else    mx8TriIn1P448K<false, float, BM, WM_W, ST><<<grid, NTH, SM, stream>>>(
        tmW, pair, mask, lnScale, lnOffset, sfW, a8, b8, t2, n, np, cs, liveAb, ovf);
  }
  return true;
}
#endif

int readyMask() {
  cudaFuncAttributes p{};
  if (cudaFuncGetAttributes(&p, mx8ti12ProbeK) != cudaSuccess || p.maxThreadsPerBlock != 32) {
    (void)cudaGetLastError();
    return 0;
  }
  if (!lf_tu::tmaEncoder()) return 0;
  int mask = 0;
#if LF_MXFP8_TRIIN_1P256_SM12
  if (prep1P256()) mask |= widthBit(256);
#else
  if (prepWidth<256>()) mask |= widthBit(256);
#endif
#if LF_MXFP8_TRIIN_1PWIDE_SM12
  if (prep1PWideOne<320, 96, 128, 2, 4, 2, 2, SMEM_1P320>()) mask |= widthBit(320);
#if LF_MXFP8_TRIIN_1PBIG_SM12
  if (prep1PWideOne<384, 192, 128, 3, 4, 3, 1, SMEM_1P384>()) mask |= widthBit(384);
  if (prep1PWideOne<512, 128, 128, 4, 4, 3, 1, SMEM_1P512>()) mask |= widthBit(512);
#if LF_MXFP8_TRIIN_1PDEEP_SM12
  if (prep1PWideOne<512, 128, 128, 4, 4, 4, 1, SMEM_1P512D>()) mask |= WIDTH_BIT_512_DEEP;
#endif
#else
  if (prep1PWideOne<384, 96,  64, 3, 2, 3, 2, SMEM_1P384>()) mask |= widthBit(384);
  if (prep1PWideOne<512, 64, 128, 2, 4, 2, 2, SMEM_1P512>()) mask |= widthBit(512);
#endif
  if (prepWidth<320>()) mask |= widthBit(320, true);
  if (prepWidth<384>()) mask |= widthBit(384, true);
  if (prepWidth<512>()) mask |= widthBit(512, true);
#else
  if (prepWidth<320>()) mask |= widthBit(320);
  if (prepWidth<384>()) mask |= widthBit(384);
  if (prepWidth<512>()) mask |= widthBit(512);
#endif
#if LF_MXFP8_TRIIN_1P448_SM12
  if (prep1P448One<128, 4, 3, SMEM_1P448_128>()) mask |= widthBit(448);
  if (prep1P448One<160, 5, 3, SMEM_1P448_160>()) mask |= WIDTH_BIT_448_160;
  if (prepWidth<448>()) mask |= widthBit(448, true);
#else
  if (prepWidth<448>()) mask |= widthBit(448);
#endif
  return mask;
}

bool encodeWeightMap(CUtensorMap* out, const uint8_t* w8, int C) {
#if LF_MXFP8_TRIIN_1P256_SM12
  if (C == 256) return encode2D(out, w8, C, 20 * 64, 64u);
#endif
#if LF_MXFP8_TRIIN_1PWIDE_SM12 && !LF_MXFP8_TRIIN_1PBIG_SM12
  if (C == 384) return encode2D(out, w8, C, 30 * 64, 64u);
#endif
  return encodeWeightMap2P(out, w8, C);
}

bool encodeWeightMap2P(CUtensorMap* out, const uint8_t* w8, int C) {
  const int ntot = (C >> 5) + ((C + 127) >> 7);
  return encode2D(out, w8, C, ntot * 128, 128u);
}

void packWeights(const half* Wp, const half* Wgate, const half* Wgl,
                 uint8_t* w8, uint16_t* sfW, int C, unsigned* ovf, cudaStream_t stream) {
  const int ntot = (C >> 5) + ((C + 127) >> 7);
  const int nk64 = C >> 6;
  const int total = ntot * 128 * nk64;
  if (total <= 0) return;
  packTriInMx8K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(Wp, Wgate, Wgl, w8, sfW, C, ovf);
}

template <int C, bool TR>
static bool launchWidth(bool pairBf16, const float* pair, const float* mask,
                        const float* lnScale, const float* lnOffset,
                        const CUtensorMap& tmW, const uint16_t* sfW,
                        uint8_t* x8, uint16_t* sfX, int rChunk,
                        F8* a8, F8* b8, half* t2,
                        int n, int np, size_t cs, int liveAb, unsigned* ovf, cudaStream_t stream) {
  constexpr int NT2 = (C + 127) / 128;
  const int ntLive = liveAb + NT2;
  CUtensorMap tmXFull{};
  bool hasFull = false;
  for (size_t q0 = 0; q0 < cs; q0 += (size_t)rChunk) {
    const int cnt = (int)std::min<size_t>((size_t)rChunk, cs - q0);
    const int cntPad = (cnt + 127) & ~127;
    if (pairBf16) {
      lnQuantPlaneMx8K<C, TR, P16><<<(unsigned)((cntPad + 7) / 8), 256, 0, stream>>>(
          pair, x8, sfX, lnScale, lnOffset, n, np, q0, cnt, cntPad, ovf);
    } else {
      lnQuantPlaneMx8K<C, TR, float><<<(unsigned)((cntPad + 7) / 8), 256, 0, stream>>>(
          pair, x8, sfX, lnScale, lnOffset, n, np, q0, cnt, cntPad, ovf);
    }
    CUtensorMap tmXTail{};
    const CUtensorMap* tmXPtr = &tmXFull;
    if (cnt == rChunk) {
      if (!hasFull) {
        if (!encode2D(&tmXFull, x8, C, cnt)) return false;
        hasFull = true;
      }
    } else {
      if (!encode2D(&tmXTail, x8, C, cnt)) return false;
      tmXPtr = &tmXTail;
    }
    mx8TriInGemm2PK<C, TR><<<dim3((unsigned)ntLive, (unsigned)(cntPad / 128)), 128, SMEM, stream>>>(
        *tmXPtr, tmW, sfX, sfW, mask, a8, b8, t2, n, np, cs, q0, cntPad, liveAb, ovf);
  }
  return true;
}

bool launch(bool pairBf16, bool tr, int C,
            const float* pair, const float* mask, const float* lnScale, const float* lnOffset,
            const CUtensorMap* tmW, const uint16_t* sfW,
            uint8_t* x8, uint16_t* sfX, int rChunk,
            F8* a8, F8* b8, half* t2,
            int n, int np, size_t cs, int liveAb, unsigned* ovf, cudaStream_t stream, bool useDeep) {
  (void)useDeep;
  if (!tmW) return false;
  auto go = [&](auto cTag) -> bool {
    constexpr int CC = decltype(cTag)::value;
    if (tr) return launchWidth<CC, true>(pairBf16, pair, mask, lnScale, lnOffset, *tmW, sfW, x8, sfX, rChunk, a8, b8, t2, n, np, cs, liveAb, ovf, stream);
    return launchWidth<CC, false>(pairBf16, pair, mask, lnScale, lnOffset, *tmW, sfW, x8, sfX, rChunk, a8, b8, t2, n, np, cs, liveAb, ovf, stream);
  };
  switch (C) {
#if LF_MXFP8_TRIIN_1P256_SM12
    case 256: {
      const unsigned grid = (unsigned)((cs + 127) / 128);
#if LF_MX8TRI_LIVE_SM12
      const int liveAb64 = liveAb;
#else
      const int liveAb64 = liveAb * 2;
#endif
      if (pairBf16) {
        if (tr) mx8TriIn1P256K<true, P16><<<grid, 256, SMEM_1P256, stream>>>(
            pair, mask, lnScale, lnOffset, *tmW, sfW, a8, b8, t2, n, np, cs, liveAb64, ovf);
        else mx8TriIn1P256K<false, P16><<<grid, 256, SMEM_1P256, stream>>>(
            pair, mask, lnScale, lnOffset, *tmW, sfW, a8, b8, t2, n, np, cs, liveAb64, ovf);
      } else {
        if (tr) mx8TriIn1P256K<true, float><<<grid, 256, SMEM_1P256, stream>>>(
            pair, mask, lnScale, lnOffset, *tmW, sfW, a8, b8, t2, n, np, cs, liveAb64, ovf);
        else mx8TriIn1P256K<false, float><<<grid, 256, SMEM_1P256, stream>>>(
            pair, mask, lnScale, lnOffset, *tmW, sfW, a8, b8, t2, n, np, cs, liveAb64, ovf);
      }
      return true;
    }
#else
    case 256: return go(std::integral_constant<int, 256>{});
#endif
#if LF_MXFP8_TRIIN_1PWIDE_SM12
    case 320:
      if (x8 != nullptr) return go(std::integral_constant<int, 320>{});
      return launch1PWide<320, 96, 128, 2, 4, 2, 2, SMEM_1P320>(
        pairBf16, tr, pair, mask, lnScale, lnOffset, *tmW, sfW, a8, b8, t2, n, np, cs, liveAb, ovf, stream);
    case 384:
      if (x8 != nullptr) return go(std::integral_constant<int, 384>{});
#if LF_MXFP8_TRIIN_1PBIG_SM12
      return launch1PWide<384, 192, 128, 3, 4, 3, 1, SMEM_1P384>(
        pairBf16, tr, pair, mask, lnScale, lnOffset, *tmW, sfW, a8, b8, t2, n, np, cs, liveAb, ovf, stream);
#else
      return launch1PWide<384, 96,  64, 3, 2, 3, 2, SMEM_1P384>(
        pairBf16, tr, pair, mask, lnScale, lnOffset, *tmW, sfW, a8, b8, t2, n, np, cs, liveAb, ovf, stream);
#endif
#if LF_MXFP8_TRIIN_1P448_SM12
    case 448:
      if (x8 != nullptr) return go(std::integral_constant<int, 448>{});
      if (rChunk == 160)
        return launch1P448<160, 5, 3, SMEM_1P448_160>(
            pairBf16, tr, pair, mask, lnScale, lnOffset, *tmW, sfW, a8, b8, t2, n, np, cs, liveAb, ovf, stream);
      return launch1P448<128, 4, 3, SMEM_1P448_128>(
          pairBf16, tr, pair, mask, lnScale, lnOffset, *tmW, sfW, a8, b8, t2, n, np, cs, liveAb, ovf, stream);
#else
    case 448: return go(std::integral_constant<int, 448>{});
#endif
    case 512:
      if (x8 != nullptr) return go(std::integral_constant<int, 512>{});
#if LF_MXFP8_TRIIN_1PBIG_SM12
#if LF_MXFP8_TRIIN_1PDEEP_SM12
      if (useDeep)
        return launch1PWide<512, 128, 128, 4, 4, 4, 1, SMEM_1P512D>(
          pairBf16, tr, pair, mask, lnScale, lnOffset, *tmW, sfW, a8, b8, t2, n, np, cs, liveAb, ovf, stream);
#endif
      return launch1PWide<512, 128, 128, 4, 4, 3, 1, SMEM_1P512>(
        pairBf16, tr, pair, mask, lnScale, lnOffset, *tmW, sfW, a8, b8, t2, n, np, cs, liveAb, ovf, stream);
#else
      return launch1PWide<512, 64, 128, 2, 4, 2, 2, SMEM_1P512>(
        pairBf16, tr, pair, mask, lnScale, lnOffset, *tmW, sfW, a8, b8, t2, n, np, cs, liveAb, ovf, stream);
#endif
#else
    case 320: return go(std::integral_constant<int, 320>{});
    case 384: return go(std::integral_constant<int, 384>{});
#if LF_MXFP8_TRIIN_1P448_SM12
    case 448:
      if (x8 != nullptr) return go(std::integral_constant<int, 448>{});
      if (rChunk == 160)
        return launch1P448<160, 5, 3, SMEM_1P448_160>(
            pairBf16, tr, pair, mask, lnScale, lnOffset, *tmW, sfW, a8, b8, t2, n, np, cs, liveAb, ovf, stream);
      return launch1P448<128, 4, 3, SMEM_1P448_128>(
          pairBf16, tr, pair, mask, lnScale, lnOffset, *tmW, sfW, a8, b8, t2, n, np, cs, liveAb, ovf, stream);
#else
    case 448: return go(std::integral_constant<int, 448>{});
#endif
    case 512: return go(std::integral_constant<int, 512>{});
#endif
    default:  return false;
  }
}
}  // namespace mx8ti12
#endif
