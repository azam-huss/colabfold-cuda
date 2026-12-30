// triin8_12_tu.cu - Blackwell (sm_120a / sm_121a) row-stationary single-pass MXFP8 Triangle Input
// for RFD4-Proteina (C=384, H=256, BM=192, BN=128, 3x4w, ST=3, FP16 a/b/t2 outputs).
// Zero edits to af3/ or triout.cuh; strictly guarded by __CUDA_ARCH_FEAT_SM120_ALL / SM121_ALL.
#include "triin8_12.h"
#if LF_RFD4P_TRIIN8
#include <cuda_fp8.h>
#include <cmath>
#include <cstring>

namespace rfd4p {
namespace triin8_12 {

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
#define TI8_12_TOOLKIT 1
#else
#define TI8_12_TOOLKIT 0
#endif
#if TI8_12_TOOLKIT && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210) && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define TI8_12_DEV 1
static __global__ void __launch_bounds__(32) triin8ProbeK(int* out) {
  __shared__ int s[512];
  s[threadIdx.x & 511] = (int)threadIdx.x;
  __syncthreads();
  if (out) *out = s[threadIdx.x & 511];
}
#else
#define TI8_12_DEV 0
static __global__ void triin8ProbeK(int* out) { (void)out; }
#endif

static_assert((B_BYTES & 511u) == 0 && (X_BYTES & 511u) == 0, "SWIZZLE_64B 512B alignment");
static_assert(SMEM_BYTES <= 101376u, "sm_120a 1-CTA/SM SMEM cap");
static_assert(B_BYTES >= (size_t)NK64 * BM * 2u, "sSfX fits in stage ST-1");
static_assert(ST < NK64, "initial prefetch fits inside tile 0");

using TmaEncodeFn = CUresult (*)(
    CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*,
    const cuuint64_t*, const cuuint64_t*, const cuuint32_t*, const cuuint32_t*,
    CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

static TmaEncodeFn resolveTmaEncoder() {
  static const TmaEncodeFn fn = []() -> TmaEncodeFn {
    void* sym = nullptr;
#if CUDART_VERSION >= 12050
    cudaDriverEntryPointQueryResult st{};
    if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &st) == cudaSuccess &&
        st == cudaDriverEntryPointSuccess && sym) {
      return reinterpret_cast<TmaEncodeFn>(sym);
    }
    (void)cudaGetLastError();
#elif CUDART_VERSION >= 12000
    cudaDriverEntryPointQueryResult st{};
    if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &sym, cudaEnableDefault, &st) == cudaSuccess &&
        st == cudaDriverEntryPointSuccess && sym) {
      return reinterpret_cast<TmaEncodeFn>(sym);
    }
    (void)cudaGetLastError();
#endif
    return nullptr;
  }();
  return fn;
}

static bool encode2D64B(CUtensorMap* out, const uint8_t* ptr, int cols, int rows, uint32_t boxRows) {
  TmaEncodeFn fn = resolveTmaEncoder();
  if (!fn || !out || !ptr || (((uintptr_t)ptr) & 15u) != 0u || cols <= 0 || (cols & 15) != 0 || rows <= 0)
    return false;
  const cuuint64_t dims[2] = { (cuuint64_t)cols, (cuuint64_t)rows };
  const cuuint64_t strides[1] = { (cuuint64_t)cols };
  const cuuint32_t box[2] = { 64u, boxRows };
  const cuuint32_t elem[2] = { 1u, 1u };
  const CUresult r = fn(out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint8_t*>(ptr),
                        dims, strides, box, elem,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                        CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS;
}

__device__ __forceinline__ float qnanF() { return __uint_as_float(0x7fc00000u); }

__device__ __forceinline__ uint32_t ue8m0Of(float amax) {
  if (!isfinite(amax)) return 0xFFu;
  uint32_t u;
  memcpy(&u, &amax, 4);
  const int code = (int)((u >> 23) & 0xFFu) - 8 + ((u & 0x7FFFFFu) > 0x600000u);
  return (uint32_t)(code < 1 ? 1 : code > 253 ? 253 : code);
}

__device__ __forceinline__ float ue8m0Inv(uint32_t code) {
  if (code == 0xFFu) return qnanF();
  const uint32_t b = (254u - code) << 23;
  float f;
  memcpy(&f, &b, 4);
  return f;
}

#if TI8_12_DEV
constexpr uint64_t RHAD64_SIGNS = 0x9669A55AC33C5AA5ULL;
__device__ __forceinline__ void wht64_reg2(float& v0, float& v1, int lane) {
  const int c0 = (lane & 31) * 2;
  if (((RHAD64_SIGNS >> c0) & 1ULL) == 0ULL) v0 = -v0;
  if (((RHAD64_SIGNS >> (c0 + 1)) & 1ULL) == 0ULL) v1 = -v1;
  const float a = v0 + v1, b = v0 - v1;
  v0 = a; v1 = b;
#pragma unroll
  for (int m = 1; m <= 16; m <<= 1) {
    const bool hi = (lane & m) != 0;
    const float o0 = __shfl_xor_sync(0xffffffffu, v0, m);
    const float o1 = __shfl_xor_sync(0xffffffffu, v1, m);
    v0 = hi ? (o0 - v0) : (v0 + o0);
    v1 = hi ? (o1 - v1) : (v1 + o1);
  }
  v0 *= 0.125f;
  v1 *= 0.125f;
}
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
__device__ __forceinline__ uint32_t ldCsU32(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void stCsU4(uint4* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void swapBit8(uint16_t (&x)[8], int bitMask, int xorLane, int lane) {
  const bool hi = (lane & xorLane) != 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if ((i & bitMask) == 0) {
      const int j = i | bitMask;
      const uint32_t send = (uint32_t)(hi ? x[i] : x[j]);
      const uint32_t recv = __shfl_xor_sync(0xffffffffu, send, xorLane);
      if (hi) x[i] = (uint16_t)recv;
      else    x[j] = (uint16_t)recv;
    }
  }
}
__device__ __forceinline__ void transpose8x8_u16(uint16_t (&x)[8], int lane) {
  swapBit8(x, 1, 4, lane);
  swapBit8(x, 2, 8, lane);
  swapBit8(x, 4, 16, lane);
}
#endif

static __global__ void __launch_bounds__(256)
packTriIn8K(const float* __restrict__ ap, const float* __restrict__ ag,
            const float* __restrict__ bp, const float* __restrict__ bg,
            const float* __restrict__ gl, const float* __restrict__ lnW,
            int raw, uint8_t* __restrict__ w8, uint16_t* __restrict__ sfW) {
#if TI8_12_DEV
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= W_ROWS * NK64) return;
  const int rowTot = idx % W_ROWS, kb = idx / W_ROWS;
  const int t = rowTot >> 7, cl = rowTot & 127;
  const float* srcRow = nullptr;
  if (t < NAB_T) {
    // 4 warps x 32 cols = [16 cols Wp (8 interleaved a/b ch), 16 cols Wg (8 interleaved a/b ch)]
    const int seg = cl >> 4, i = cl & 15;
    const int grp = seg >> 1, isGate = seg & 1;
    const int ch = t * 32 + grp * 8 + (i >> 1);
    const bool isB = (i & 1) != 0;
    const float* mat = isB ? (isGate ? bg : bp) : (isGate ? ag : ap);
    srcRow = mat + (size_t)ch * C_DIM;
  } else {
    srcRow = gl + (size_t)((t - NAB_T) * 128 + cl) * C_DIM;
  }
  float v[64];
  bool nfAny = false;
#pragma unroll
  for (int k = 0; k < 64; ++k) {
    float val = srcRow[kb * 64 + k];
    if (raw) val *= lnW[kb * 64 + k];
    if (!isfinite(val)) nfAny = true;
    if (((RHAD64_SIGNS >> k) & 1ULL) == 0ULL) val = -val;
    v[k] = val;
  }
#pragma unroll
  for (int step = 1; step < 64; step <<= 1) {
#pragma unroll
    for (int k = 0; k < 64; ++k) {
      if ((k & step) == 0) {
        const float a = v[k], b = v[k | step];
        v[k] = a + b;
        v[k | step] = a - b;
      }
    }
  }
  float m0 = 0.f, m1 = 0.f;
  bool nf0 = nfAny, nf1 = nfAny;
#pragma unroll
  for (int k = 0; k < 64; ++k) {
    const float val = v[k] * 0.125f;
    v[k] = val;
    if (k < 32) {
      if (!isfinite(val)) nf0 = true;
      else m0 = fmaxf(m0, fabsf(val));
    } else {
      if (!isfinite(val)) nf1 = true;
      else m1 = fmaxf(m1, fabsf(val));
    }
  }
  const uint32_t c0 = nf0 ? 0xFFu : ue8m0Of(m0);
  const uint32_t c1 = nf1 ? 0xFFu : ue8m0Of(m1);
  const float inv0 = ue8m0Inv(c0), inv1 = ue8m0Inv(c1);
  uint8_t* dst = w8 + (size_t)rowTot * C_DIM + kb * 64;
#pragma unroll
  for (int k = 0; k < 32; ++k) {
    const float s = v[k] * inv0;
    dst[k] = nf0 ? (uint8_t)0x7Fu : (uint8_t)__nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3);
  }
#pragma unroll
  for (int k = 32; k < 64; ++k) {
    const float s = v[k] * inv1;
    dst[k] = nf1 ? (uint8_t)0x7Fu : (uint8_t)__nv_cvt_float_to_fp8(s, __NV_SATFINITE, __NV_E4M3);
  }
  sfW[((size_t)t * NK64 + kb) * BN + cl] = (uint16_t)(c0 | (c1 << 8));
#else
  (void)ap; (void)ag; (void)bp; (void)bg; (void)gl; (void)lnW; (void)raw; (void)w8; (void)sfW;
#endif
}

template <bool RAW>
static __global__ void __launch_bounds__(384, 1)
triIn8_12K(const __grid_constant__ CUtensorMap tmW,
           const half* __restrict__ X, const float* __restrict__ mask,
           const uint16_t* __restrict__ sfW,
           half* __restrict__ a, half* __restrict__ b, half* __restrict__ t2,
           size_t pp, size_t cs, const float2* __restrict__ stats,
           const float* __restrict__ lnW, const float* __restrict__ lnB,
           unsigned gn, unsigned gnp) {
#if TI8_12_DEV
  constexpr int NW = 12, WM_W = 3, WN_W = 4;
  constexpr int WM = BM / WM_W;  // 64
  constexpr int WN = BN / WN_W;  // 32
  constexpr int MT = WM / 16;    // 4
  constexpr int NT = WN / 8;     // 4
  constexpr uint32_t B_B = (uint32_t)B_BYTES;
  constexpr uint32_t X_B = (uint32_t)X_BYTES;

  extern __shared__ __align__(512) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u, sbase = s0 + pad;
  uint8_t* sWraw = smraw + pad;
  const uint32_t sWbase = sbase;
  const uint32_t sXbase = sWbase + (uint32_t)(ST * B_B);
  uint8_t* sX = sWraw + (size_t)ST * B_B;
  uint16_t* sSfX = reinterpret_cast<uint16_t*>(sWraw + (size_t)(ST - 1) * B_B);
  const uint32_t bars = sXbase + X_B;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 2, wn = warp & 3;
  const size_t row0 = (size_t)blockIdx.x * BM;
  const int gSteps = NTOT_T * NK64;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issueTK = [&](int s, int ti, int kb) {
    const uint32_t st = sWbase + (uint32_t)(s * B_B), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, B_B);
    tma2(st, &tmW, fb, kb * 64, ti * BN);
  };
  if (tid == 0) {
#pragma unroll
    for (int gs = 0; gs < ST - 1; ++gs) if (gs < gSteps) issueTK(gs, 0, gs);
  }

  auto pairOf = [&](size_t q, size_t& pr) -> bool {
    if (q >= pp) return false;
    if (!gnp) { pr = q; return true; }
    const unsigned iq = (unsigned)q / gnp, jq = (unsigned)q - iq * gnp;
    if (iq >= gn || jq >= gn) return false;
    pr = (size_t)iq * gn + jq;
    return true;
  };

  float sc0[NK64], sc1[NK64], of0[NK64], of1[NK64];
  if constexpr (RAW) {
#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      const int c = kb * 64 + lane * 2;
      const float2 o2 = lnB ? __ldg(reinterpret_cast<const float2*>(lnB + c)) : make_float2(0.f, 0.f);
      // RAW applies centering, lnW, and lnB in the activation prologue; packed weights remain unscaled.
      const float2 s2 = lnW ? __ldg(reinterpret_cast<const float2*>(lnW + c)) : make_float2(1.f, 1.f);
      sc0[kb] = s2.x; sc1[kb] = s2.y; of0[kb] = o2.x; of1[kb] = o2.y;
    }
  }

  constexpr int RPW = BM / NW;  // 16
  for (int rp = 0; rp < RPW; ++rp) {
    const int r = warp + rp * NW;
    const size_t q = row0 + (size_t)r;
    size_t pr = 0;
    const bool real = pairOf(q, pr);
    float v0[NK64], v1[NK64];
    float mean = 0.f, inv = 1.f;
    bool badRow = false;
    if (real) {
      const uint32_t* xp = reinterpret_cast<const uint32_t*>(X + pr * (size_t)C_DIM);
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const uint32_t u = ldCsU32(xp + kb * 32 + lane);
        const float2 f = __half22float2(*reinterpret_cast<const half2*>(&u));
        v0[kb] = f.x; v1[kb] = f.y;
        if (!isfinite(f.x) || !isfinite(f.y)) badRow = true;
      }
      if constexpr (RAW) {
        const float2 st = __ldg(stats + pr);
        mean = st.x; inv = st.y;
        if (!isfinite(mean) || !isfinite(inv)) badRow = true;
      }
    } else {
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) { v0[kb] = 0.f; v1[kb] = 0.f; }
    }
    const int swRow = (r >> 1) & 3;
    const int ch16 = lane >> 3, in16 = (lane & 7) * 2;
    const int swCol = ((ch16 ^ swRow) << 4) + in16;
#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      float y0 = v0[kb], y1 = v1[kb];
      if constexpr (RAW) {
        if (real) {
          y0 = fmaf((y0 - mean) * inv, sc0[kb], of0[kb]);
          y1 = fmaf((y1 - mean) * inv, sc1[kb], of1[kb]);
          if (!isfinite(y0) || !isfinite(y1)) badRow = true;
        }
      }
      wht64_reg2(y0, y1, lane);
      if (real && (!isfinite(y0) || !isfinite(y1))) badRow = true;
      float m = fmaxf(fabsf(y0), fabsf(y1));
      if (real && badRow) m = qnanF();
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 8));
      const bool myBad = __any_sync(0xffffffffu, real && badRow) != 0;
      const uint32_t code = myBad ? 0xFFu : ue8m0Of(m);
      const float invS = myBad ? 0.f : ue8m0Inv(code);
      const uint32_t q16 = myBad ? 0x7F7Fu : e4x2(y0 * invS, y1 * invS);
      const uint32_t peer = __shfl_xor_sync(0xffffffffu, q16, 1);
      if ((lane & 1) == 0)
        *reinterpret_cast<uint32_t*>(sX + kb * (BM * 64) + r * 64 + swCol) = q16 | (peer << 16);
      const uint32_t c0 = __shfl_sync(0xffffffffu, code, 0), c1 = __shfl_sync(0xffffffffu, code, 16);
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
  fence_async_smem();
  __syncthreads();

  if (tid == 0 && (ST - 1) < gSteps) issueTK(ST - 1, 0, ST - 1);

  float msk[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      size_t pr = 0;
      msk[mt][h] = pairOf(row0 + (size_t)(wm * WM + mt * 16 + g + h * 8), pr)
                       ? (mask ? __ldg(mask + pr) : 1.f)
                       : 0.f;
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
    const uint32_t r0 = __shfl_xor_sync(0xffffffffu, o1 ? w[0] : w[1], 1), r1 = __shfl_xor_sync(0xffffffffu, o1 ? w[2] : w[3], 1);
    if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
    const uint32_t s0 = __shfl_xor_sync(0xffffffffu, o2 ? w[0] : w[2], 2), s1 = __shfl_xor_sync(0xffffffffu, o2 ? w[1] : w[3], 2);
    if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
  };

  const int rB0 = wn * WN + g;
  uint32_t sB[NT];
  int curS = 0, prvS = 0, nxtTi = 0, nxtKb = ST, gs = 0;
  uint32_t curPar = 0, prvPar = 0;

  for (int ti = 0; ti < NTOT_T; ++ti) {
    float af[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
      for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) {
      if (tid == 0 && gs >= 1 && nxtTi < NTOT_T) {
        mb_wait(bars + 8 * (ST + prvS), prvPar);
        issueTK(prvS, nxtTi, nxtKb);
        if (++nxtKb == NK64) { nxtKb = 0; ++nxtTi; }
      }
      const uint16_t* pB = sfW + ((size_t)ti * NK64 + kb) * BN + rB0;
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = (uint32_t)__ldg(pB + nt * 8);
      __syncwarp();
      mb_wait(bars + 8 * curS, curPar);
      const uint32_t bT = sWbase + (uint32_t)(curS * B_B);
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

    if (ti < NAB_T) {
      const int chBase = ti * 32 + wn * 8;
      const size_t qStore = row0 + (size_t)(wm * WM + g * 8);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        uint16_t xa[8], xb[8];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const float* p = af[mt][j];
          const float* q = af[mt][j + 2];
          const float m0 = msk[mt][0], m1 = msk[mt][1];
          xa[mt * 2 + 0] = __half_as_ushort(__float2half_rn(p[0] * sigmH(q[0]) * m0));
          xb[mt * 2 + 0] = __half_as_ushort(__float2half_rn(p[1] * sigmH(q[1]) * m0));
          xa[mt * 2 + 1] = __half_as_ushort(__float2half_rn(p[2] * sigmH(q[2]) * m1));
          xb[mt * 2 + 1] = __half_as_ushort(__float2half_rn(p[3] * sigmH(q[3]) * m1));
        }
        transpose8x8_u16(xa, lane);
        transpose8x8_u16(xb, lane);
        if (qStore < cs) {
          const size_t ch = (size_t)(chBase + j * 4 + tig);
          const uint4 va = make_uint4((uint32_t)xa[0] | ((uint32_t)xa[1] << 16),
                                      (uint32_t)xa[2] | ((uint32_t)xa[3] << 16),
                                      (uint32_t)xa[4] | ((uint32_t)xa[5] << 16),
                                      (uint32_t)xa[6] | ((uint32_t)xa[7] << 16));
          const uint4 vb = make_uint4((uint32_t)xb[0] | ((uint32_t)xb[1] << 16),
                                      (uint32_t)xb[2] | ((uint32_t)xb[3] << 16),
                                      (uint32_t)xb[4] | ((uint32_t)xb[5] << 16),
                                      (uint32_t)xb[6] | ((uint32_t)xb[7] << 16));
          stCsU4(reinterpret_cast<uint4*>(a + ch * cs + qStore), va);
          stCsU4(reinterpret_cast<uint4*>(b + ch * cs + qStore), vb);
        }
      }
    } else {
      const int cDst = (ti - NAB_T) * 128 + wn * 32 + tig * 8;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const size_t qBaseMt = row0 + (size_t)(wm * WM + mt * 16);
#pragma unroll
        for (int hr = 0; hr < 2; ++hr) {
          const size_t qRow = qBaseMt + (size_t)(hr * 8 + g);
          uint32_t hw[4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float* fv = af[mt][j];
            const __half2 h = (hr == 0) ? __floats2half2_rn(fv[0], fv[1]) : __floats2half2_rn(fv[2], fv[3]);
            memcpy(&hw[j], &h, 4);
          }
          turn(hw);
          if (qRow < pp) {
            stCsU4(reinterpret_cast<uint4*>(t2 + qRow * (size_t)C_DIM + cDst),
                   make_uint4(hw[0], hw[1], hw[2], hw[3]));
          }
        }
      }
    }
  }
#else
  (void)tmW; (void)X; (void)mask; (void)sfW; (void)a; (void)b; (void)t2;
  (void)pp; (void)cs; (void)stats; (void)lnW; (void)lnB; (void)gn; (void)gnp;
#endif
}

bool ready(bool capturing) {
#if !TI8_12_TOOLKIT
  (void)capturing;
  return false;
#else
  static thread_local int st[64];
  static thread_local bool initd = false;
  if (!initd) { for (int i = 0; i < 64; ++i) st[i] = -1; initd = true; }
  int dev = -1;
  const cudaError_t devErr = cudaGetDevice(&dev);
  if (devErr != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (dev < 0 || dev >= 64) return false;
  if (st[dev] >= 0) return st[dev] == 1;
  if (capturing) return false;
  int maj = 0, minr = 0, maxSmem = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    st[dev] = 0;
    return false;
  }
  const int cc = maj * 10 + minr;
  if ((cc != 120 && cc != 121) || (size_t)maxSmem < SMEM_BYTES) { st[dev] = 0; return false; }
  cudaFuncAttributes pa{};
  const cudaError_t paErr = cudaFuncGetAttributes(&pa, triin8ProbeK);
  if (paErr != cudaSuccess) {
    (void)cudaGetLastError();
    st[dev] = 0;
    return false;
  }
  if (pa.maxThreadsPerBlock != 32 || pa.sharedSizeBytes < 2048 || pa.numRegs <= 4 ||
      pa.ptxVersion != cc || pa.binaryVersion != cc) {
    st[dev] = 0;
    return false;
  }
  if (!resolveTmaEncoder()) { st[dev] = 0; return false; }
  auto prep = [&](auto k) {
    cudaFuncAttributes ka{};
    int per = 0;
    cudaError_t err = cudaFuncGetAttributes(&ka, k);
    if (err != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (ka.numRegs <= 4 || ka.binaryVersion != cc) return false;
    err = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BYTES);
    if (err != cudaSuccess) { (void)cudaGetLastError(); return false; }
    err = cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (err != cudaSuccess) { (void)cudaGetLastError(); return false; }
    err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, k, 384, SMEM_BYTES);
    if (err != cudaSuccess) { (void)cudaGetLastError(); return false; }
    return per >= 1;
  };
  if (!prep(triIn8_12K<false>) || !prep(triIn8_12K<true>)) {
    st[dev] = 0;
    return false;
  }
  st[dev] = 1;
  return true;
#endif
}

bool packWeights(const float* ap, const float* ag, const float* bp, const float* bg, const float* gl,
                 const float* lnW, const float* lnB, bool raw,
                 uint8_t* w8, uint16_t* sfW, PackedW& out, cudaStream_t stream) {
  (void)lnB; (void)raw;
  if (!ap || !ag || !bp || !bg || !gl || !w8 || !sfW || !ready(false)) return false;
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  const int total = W_ROWS * NK64;
  // Pass raw=0 because lnW is applied with centering in the prologue of triIn8_12K<true>
  packTriIn8K<<<(total + 255) / 256, 256, 0, stream>>>(ap, ag, bp, bg, gl, lnW, 0, w8, sfW);
  if (cudaPeekAtLastError() != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (!encode2D64B(&out.tmW, w8, C_DIM, W_ROWS, (uint32_t)BN)) {
    if (cudaStreamSynchronize(stream) != cudaSuccess) (void)cudaGetLastError();
    return false;
  }
  out.w8 = w8;
  out.sfW = sfW;
  return true;
}

bool launch(const half* X, const float* mask, const PackedW& pw,
            half* a, half* b, half* t2,
            size_t pp, size_t cs, const float2* stats, const float* lnW, const float* lnB,
            unsigned gn, unsigned gnp, cudaStream_t stream) {
  if (!X || !a || !b || !t2 || pp < MIN_PAIRS || (stats && !lnW) || !ready(true)) return false;
  if (cudaPeekAtLastError() != cudaSuccess) return false;
  const unsigned grid = (unsigned)((pp + (size_t)BM - 1u) / (size_t)BM);
  if (stats) {
    triIn8_12K<true><<<grid, 384, SMEM_BYTES, stream>>>(
        pw.tmW, X, mask, pw.sfW, a, b, t2, pp, cs, stats, lnW, lnB, gn, gnp);
  } else {
    triIn8_12K<false><<<grid, 384, SMEM_BYTES, stream>>>(
        pw.tmW, X, mask, pw.sfW, a, b, t2, pp, cs, nullptr, nullptr, nullptr, gn, gnp);
  }
  if (cudaPeekAtLastError() != cudaSuccess) { (void)cudaGetLastError(); return false; }
  return true;
}

}  // namespace triin8_12
}  // namespace rfd4p
#endif
