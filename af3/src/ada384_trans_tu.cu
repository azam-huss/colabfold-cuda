// An L40S's 384-channel pair block in 8 bits: the column attention's output, the transition, the single track's pair logits and the next block's triangle input
// Kernels by Bryan Briney (colabfold-cuda #676, sm89_w4.cu), cut down to those the 384-channel pair block runs (ada384.cuh). Changed here:
// the device guard and the reported sums, as in ada384_pair_tu.cu.
#include "ada384.h"
#include "ada384_dev.cuh"
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace ada384 {


__device__ __forceinline__ __half2 w4AsH2(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
__device__ __forceinline__ uint32_t w4AsU32(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ float w4SigmH(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ void w4Stcs16(void* dst, const uint4& v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = v;
#endif
}
__device__ __forceinline__ void w4Stcs8(void* dst, const uint2& v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("st.global.cs.v2.u32 [%0], {%1,%2};" :: "l"(dst), "r"(v.x), "r"(v.y) : "memory");
#else
  *reinterpret_cast<uint2*>(dst) = v;
#endif
}
__device__ __forceinline__ uint2 w4Ldcs8(const void* src) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint2 r;
  asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(src) ADA384_SM12_CLOBBER);
  return r;
#else
  return *reinterpret_cast<const uint2*>(src);
#endif
}
__device__ __forceinline__ void w4StcsF32(float* dst, float v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(dst), "f"(v) : "memory");
#else
  *dst = v;
#endif
}
__device__ __forceinline__ void w4StcsU16(void* dst, unsigned short v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("st.global.cs.u16 [%0], %1;" :: "l"(dst), "h"(v) : "memory");
#else
  *reinterpret_cast<unsigned short*>(dst) = v;
#endif
}
template <class P> __device__ __forceinline__ P w4ReloadPtr(P p) {
  asm volatile("" : "+l"(p));
  return p;
}
__device__ __forceinline__ float w4ReloadF32(float v) {
  asm volatile("" : "+f"(v));
  return v;
}
__device__ __forceinline__ int w4ReloadI32(int v) {
  asm volatile("" : "+r"(v));
  return v;
}
__device__ __forceinline__ size_t w4ReloadSz(size_t v) {
  asm volatile("" : "+l"(v));
  return v;
}
__device__ __forceinline__ unsigned char w4PackGateU4x2(uint32_t h2u, __half2 scH2) {
  float2 f = __half22float2(__hmul2(w4AsH2(h2u), scH2));
  float t0, t1;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t0) : "f"(0.5f * f.x));
  asm("tanh.approx.f32 %0, %1;" : "=f"(t1) : "f"(0.5f * f.y));
  int q0 = __float2int_rn(__saturatef(fmaf(0.5f, t0, 0.5f)) * 15.f);
  int q1 = __float2int_rn(__saturatef(fmaf(0.5f, t1, 0.5f)) * 15.f);
  return (unsigned char)(q0 | (q1 << 4));
}
__device__ __forceinline__ int w4SwEmit64(int r, int col) {
  return (r << 6) + (col ^ (((r >> 1) & 1) << 5));
}
__device__ __forceinline__ void w4PrefetchL2(const void* p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("prefetch.global.L2 [%0];" :: "l"(p) ADA384_SM12_CLOBBER);
#else
  (void)p;
#endif
}
__device__ __forceinline__ void w4StKeepU2(void* ptr, uint2 v, uint64_t pol) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  (void)pol;
  asm volatile(
    "{\n\t"
    ".reg .b64 lp;\n\t"
    "createpolicy.fractional.L2::evict_last.b64 lp, 1.0;\n\t"
    "st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, lp;\n\t"
    "}" :: "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
#else
  (void)pol;
  *reinterpret_cast<uint2*>(ptr) = v;
#endif
}
__device__ __forceinline__ float2 w4UnpackBf2(uint32_t u) {
  return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xFFFF0000u));
}
__device__ __forceinline__ uint32_t w4PackBf2(float lo, float hi) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
#else
  __nv_bfloat162 h = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
#endif
}
__device__ __forceinline__ float2 w4UnpackH2(uint32_t u) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  float lo, hi;
  asm("{\n\t.reg .b16 h0, h1;\n\tmov.b32 {h0, h1}, %2;\n\tcvt.f32.f16 %0, h0;\n\tcvt.f32.f16 %1, h1;\n\t}"
      : "=f"(lo), "=f"(hi) : "r"(u));
  return make_float2(lo, hi);
#else
  return __half22float2(*reinterpret_cast<const half2*>(&u));
#endif
}
__device__ __forceinline__ uint64_t w4PolicyEvictFirst() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
#else
  return 0ull;
#endif
}
__device__ __forceinline__ void w4CpAsync16First(void* dst, const void* src, bool valid, uint64_t pol) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
               :: "r"(d), "l"(src), "r"(valid ? 16 : 0), "l"(pol) : "memory");
#else
  (void)pol;
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void w4CpAsync16KeepLast(void* dst, const void* src, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("{\n\t.reg .b64 pol;\n\t"
               "createpolicy.fractional.L2::evict_last.b64 pol, 1.0;\n\t"
               "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, pol;\n\t}"
               :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void w4CpCommit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void w4CpWait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void w4Ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
#if ADA384_DEV_ARCH
__device__ __forceinline__ void w4Mma8h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t w4F4ToE4m3(float a, float b, float c, float d) {
  uint32_t lo = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  uint32_t hi = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
__device__ __forceinline__ unsigned short w4F2ToE4m3(float a, float b) {
  return (unsigned short)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ unsigned short w4ScalePackE4m3x2(uint32_t h2u, __half2 scH2) {
  uint32_t s = w4AsU32(__hmul2(w4AsH2(h2u), scH2));
  unsigned short d;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(s));
  return d;
}
#else
__device__ __forceinline__ void w4Mma8h(uint32_t*, const uint32_t*, uint32_t, uint32_t) {}
__device__ __forceinline__ uint32_t w4F4ToE4m3(float, float, float, float) { return 0; }
__device__ __forceinline__ unsigned short w4F2ToE4m3(float, float) { return 0; }
__device__ __forceinline__ unsigned short w4ScalePackE4m3x2(uint32_t, __half2) { return 0; }
#endif

__device__ __forceinline__ int w4Sw64b(int r, int cBytes) { return (r << 6) + (cBytes ^ (((r >> 1) & 3) << 4)); }

// ============================================================================
// ============================================================================

__global__ void packFusedTransW1_8K(const half* __restrict__ W1, F8* __restrict__ out, int C, int I, float s) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)C * 2 * I;
  if (idx >= total) return;
  const int KC = C / 64;
  size_t tileIdx = idx >> 13;            // idx / 8192
  int rem = (int)(idx & 8191);
  int it = (int)(tileIdx / KC), kc = (int)(tileIdx - (size_t)it * KC);
  int ln = rem >> 6, lk = rem & 63;
  int k = kc * 64 + lk;
  int col = (ln < 64) ? (it * 64 + ln) : (I + it * 64 + (ln - 64));
  out[idx] = F8(__half2float(W1[(size_t)k * (2 * I) + col]) * s);
}

__global__ void packFusedTransW2_8K(const half* __restrict__ W2, F8* __restrict__ out, int I, int C, float s) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)I * C;
  if (idx >= total) return;
  const int NC = C / 128;
  size_t tileIdx = idx >> 13;
  int rem = (int)(idx & 8191);
  int it = (int)(tileIdx / NC), ch = (int)(tileIdx - (size_t)it * NC);
  int ln = rem >> 6, lk = rem & 63;
  int k = it * 64 + lk, n = ch * 128 + ln;
  out[idx] = F8(__half2float(W2[(size_t)k * C + n]) * s);
}

// ============================================================================
//   Grid: dim3(np, (np + 127) / 128) -> iq = blockIdx.x, jq0 = blockIdx.y * 128 (142 concurrent CTAs share same jq0,
//   coalescing g8Col[jq, h, iq=0..141, 32] into 4.5 KB L2 streams while outPair, pl, aOut, bOut, t2Out are 128B coalesced!)
//   512 thr (16 warps/SM), 101,376 B (99 KB) SMEM, 4 strictly scoped register phases -> 0 B spills!
// ============================================================================
template <class PT, bool FUSE_HEADS = false, bool DO_NEXT_TRI = true, bool PL16 = false, bool T2OUT_U4 = false>
__global__ void __launch_bounds__(512, 1)
fusedPairTransTriIn8_1x128_384K(const F8* __restrict__ g8Col, const F8* __restrict__ Wo, float alphaGo,
                                float* __restrict__ outPair, const float* __restrict__ sc, const float* __restrict__ of,
                                const F8* __restrict__ W1, const F8* __restrict__ W2, int n, int np, size_t cs, int I,
                                float alpha1, float alpha2,
                                const float* __restrict__ hSc, const float* __restrict__ hOf,
                                void* __restrict__ plOut, int plHeads,
                                const float* __restrict__ nextMask, const float* __restrict__ nextTriSc,
                                const float* __restrict__ nextTriOf, const F8* __restrict__ WpNext, float alphaNext,
                                F8* __restrict__ aOut, F8* __restrict__ bOut, F8* __restrict__ t2Out,
                                const F8* __restrict__ Wh8, const float* __restrict__ hInv,
                                const float* __restrict__ extraBias, unsigned* ovf) {
#if ADA384_DEV_ARCH
  constexpr int C = 384, NTH = 512;
  constexpr int OS_STRIDE = 392;
  constexpr bool kL2PinPair = std::is_same_v<PT, __nv_bfloat16>;
  extern __shared__ __align__(16) unsigned char smem[];  // 101376 B (99 KB)
  // Keep thread-index arithmetic local to each phase on SM12.
  auto phaseTid = []() {
    if constexpr (ADA384_SM12_DEV) { return w4ReloadI32((int)threadIdx.x); }
    return (int)threadIdx.x;
  };
  auto iqIdx = []() -> int {
    int r;
    asm volatile("mad.lo.s32 %0, %1, 16, %2;" : "=r"(r) : "r"((int)blockIdx.z), "r"((int)blockIdx.x));
    return r;
  };
  if (iqIdx() >= (DO_NEXT_TRI ? np : n)) return;

  // Padding rows (iq >= n): zero aOut and bOut with 128B full cache-line stores and exit immediately!
  if constexpr (DO_NEXT_TRI) {
    if (iqIdx() >= n) {
      const int tid = phaseTid();
      const int iq = iqIdx(), jq0 = (int)blockIdx.y * 128;
      int seg = tid & 7;      // 0..7 -> 8 * 16B = 128B full cache line!
      int cStart = tid >> 3;  // 0..63 -> 64 channels/iter x 6 = 384 channels!
      int jq = jq0 + (seg << 4);
      if (jq < np) {
        uint4 z = make_uint4(0, 0, 0, 0);
        size_t iOff = (size_t)iq * np + jq;
#pragma unroll
        for (int it = 0; it < 6; ++it) {
          size_t off = (size_t)(it * 64 + cStart) * cs + iOff;
          w4Stcs16(aOut + off, z);
          w4Stcs16(bOut + off, z);
        }
      }
      return;
    }
  }

  // ---- Scope 1: Phase 0a (g8Col 1x128) + 0b (Wo GEMM) + 0c (2-half OsG -> pair RMW + LN -> Xs) ----
  {
    const int tid = phaseTid(), warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int iq  = iqIdx();
    const int jq0 = (int)blockIdx.y * 128;
    const int wOff0 = w4Sw64b(tid >> 2, (tid & 3) << 4);
    const int bn0 = (lane & 7) + ((lane >> 4) << 3);
    const int bBase = w4Sw64b(bn0, ((lane >> 3) & 1) << 4);
    auto issueG8Col = [&](int it) {
      int u = tid + it * NTH;  // 0..3071
      int d16 = (u & 1) << 4;
      int rFull = (u >> 1) & 127;
      int h = u >> 8;          // 0..11
      int jq = jq0 + rFull;
      bool ok = (jq < n);
      const F8* gSrc = g8Col + (((size_t)(ok ? jq : 0) * 12 + h) * (size_t)n + (size_t)iq) * 32 + d16;
      int kc = h >> 1, ck = ((h & 1) << 5) | d16;
      w4CpAsync16First(smem + kc * 8192 + w4Sw64b(rFull, ck), gSrc, ok, w4PolicyEvictFirst());
    };
    const int wm = warp >> 2, wn = warp & 3;  // WM=4 (32 rows/wm via MI=2), WN=4 (32 cols/wn per ch)
    const int aBase = w4Sw64b((wm * 2) * 16 + (lane & 15), (lane >> 4) << 4);
    auto Wst24 = [&](int b) { return smem + 49152 + b * 24576; };
    auto issueWo3NoCommit = [&](int kc_, int b) {
      unsigned char* dst = Wst24(b);
      const unsigned char* base = reinterpret_cast<const unsigned char*>(Wo) + (size_t)kc_ * 8192 + tid * 16;
      w4CpAsync16KeepLast(dst + wOff0,         base,             true);
      w4CpAsync16KeepLast(dst + 8192 + wOff0,  base + 6 * 8192,  true);
      w4CpAsync16KeepLast(dst + 16384 + wOff0, base + 12 * 8192, true);
    };
    issueG8Col(0);
    issueWo3NoCommit(0, 0);
    w4CpCommit();
#pragma unroll
    for (int it = 1; it < 6; ++it) issueG8Col(it);
    issueWo3NoCommit(1, 1);
    w4CpCommit();

    uint32_t accG[2][12][2] = {};
    int bufG = 0;
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      if (kc == 0) w4CpWait<1>();
      else         w4CpWait<0>();
      __syncthreads();
      if (kc >= 1 && kc + 1 < 6) { issueWo3NoCommit(kc + 1, bufG ^ 1); w4CpCommit(); }
      if (kc == 2 || kc == 3) {
        int rP = (kc == 2 ? 0 : 64) + (tid >> 3);
        int ln = tid & 7;
        if (ln < 6 && jq0 + rP < n) {
          const char* pBase = reinterpret_cast<const char*>(outPair) + (((size_t)iq * (size_t)n + (size_t)(jq0 + rP)) * C) * sizeof(PT);
          w4PrefetchL2(pBase + ln * 128);
          if constexpr (sizeof(PT) == 4) w4PrefetchL2(pBase + ln * 128 + 768);
        }
      }
      const unsigned char* As = smem + kc * 8192;
      const unsigned char* Bs3 = Wst24(bufG);
      uint32_t af[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) w4Ldsm4(af[mi], As + aBase + mi * 1024);
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        const unsigned char* Bs = Bs3 + ch * 8192;
#pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
          int gnj = wn * 2 + nj;
          uint32_t bf[4];
          w4Ldsm4(bf, Bs + bBase + gnj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w4Mma8h(accG[mi][ch * 4 + 2 * nj],     af[mi], bf[0], bf[1]);
            w4Mma8h(accG[mi][ch * 4 + 2 * nj + 1], af[mi], bf[2], bf[3]);
          }
        }
      }
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) w4Ldsm4(af[mi], As + (aBase ^ 32) + mi * 1024);
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        const unsigned char* Bs = Bs3 + ch * 8192;
#pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
          int gnj = wn * 2 + nj;
          uint32_t bf[4];
          w4Ldsm4(bf, Bs + (bBase ^ 32) + gnj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w4Mma8h(accG[mi][ch * 4 + 2 * nj],     af[mi], bf[0], bf[1]);
            w4Mma8h(accG[mi][ch * 4 + 2 * nj + 1], af[mi], bf[2], bf[3]);
          }
        }
      }
      bufG ^= 1;
    }
      check(ovf, accG);
    __syncthreads();

    half* OsG = reinterpret_cast<half*>(smem + 49152);
#pragma unroll 1
    for (int halfB = 0; halfB < 2; ++halfB) {
      if (halfB == 1) __syncthreads();
      if ((wm >> 1) == halfB) {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          int rBaseH = ((wm & 1) * 2 + mi) * 16;
#pragma unroll
          for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              int col = ch * 128 + wn * 32 + j * 8 + tig * 2;
              *reinterpret_cast<uint32_t*>(OsG + (rBaseH + g) * OS_STRIDE + col)     = accG[mi][ch * 4 + j][0];
              *reinterpret_cast<uint32_t*>(OsG + (rBaseH + g + 8) * OS_STRIDE + col) = accG[mi][ch * 4 + j][1];
            }
          }
        }
      }
      __syncthreads();
#pragma unroll 1
      for (int step = 0; step < 2; ++step) {
        const int rA = warp + step * 32, rB = rA + 16;
        const int rFullA = halfB * 64 + rA, rFullB = halfB * 64 + rB;
        const int jqA = jq0 + rFullA, jqB = jq0 + rFullB;
        const bool okA = (jqA < n), okB = (jqB < n);
        const size_t grA = (size_t)iq * (size_t)n + (size_t)jqA;
        const size_t grB = (size_t)iq * (size_t)n + (size_t)jqB;
        if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
          __nv_bfloat16* dstA = reinterpret_cast<__nv_bfloat16*>(outPair) + grA * C;
          __nv_bfloat16* dstB = reinterpret_cast<__nv_bfloat16*>(outPair) + grB * C;
          uint2 pwA0 = okA ? *reinterpret_cast<const uint2*>(dstA + lane * 4)        : make_uint2(0u, 0u);
          uint2 pwA1 = okA ? *reinterpret_cast<const uint2*>(dstA + (lane + 32) * 4) : make_uint2(0u, 0u);
          uint2 pwA2 = okA ? *reinterpret_cast<const uint2*>(dstA + (lane + 64) * 4) : make_uint2(0u, 0u);
          uint2 pwB0 = okB ? *reinterpret_cast<const uint2*>(dstB + lane * 4)        : make_uint2(0u, 0u);
          uint2 pwB1 = okB ? *reinterpret_cast<const uint2*>(dstB + (lane + 32) * 4) : make_uint2(0u, 0u);
          uint2 pwB2 = okB ? *reinterpret_cast<const uint2*>(dstB + (lane + 64) * 4) : make_uint2(0u, 0u);
          auto finRowBf = [&](int r, int rFull, bool ok, __nv_bfloat16* dst, uint2 pw0, uint2 pw1, uint2 pw2) {
            float s = 0.f, ss = 0.f;
            if (ok) {
              const half* dp = OsG + r * OS_STRIDE;
              auto upd = [&](int kk, uint2 pw) -> uint2 {
                int c = (lane + 32 * kk) * 4;
                uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
                float2 x0 = w4UnpackBf2(pw.x), x1 = w4UnpackBf2(pw.y);
                float2 y0 = w4UnpackH2(dw.x),  y1 = w4UnpackH2(dw.y);
                uint2 nw = make_uint2(w4PackBf2(x0.x + y0.x * alphaGo, x0.y + y0.y * alphaGo),
                                      w4PackBf2(x1.x + y1.x * alphaGo, x1.y + y1.y * alphaGo));
                if constexpr (kL2PinPair) w4StKeepU2(dst + c, nw, 0ull);
                else                      *reinterpret_cast<uint2*>(dst + c) = nw;
                float2 r0 = w4UnpackBf2(nw.x), r1 = w4UnpackBf2(nw.y);
                s += r0.x + r0.y + r1.x + r1.y;
                ss += r0.x * r0.x + r0.y * r0.y + r1.x * r1.x + r1.y * r1.y;
                return nw;
              };
              pw0 = upd(0, pw0); pw1 = upd(1, pw1); pw2 = upd(2, pw2);
            }
            for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
            float mean = s / C, inv = rsqrtf(varNonNeg(ss / C - mean * mean) + 1e-5f);
            auto emitLn = [&](int kk, uint2 pw) {
              int c = (lane + 32 * kk) * 4;
              float2 r0 = w4UnpackBf2(pw.x), r1 = w4UnpackBf2(pw.y);
              float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
              float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
              int kc = c >> 6, ck = c & 63;
              *reinterpret_cast<uint32_t*>(smem + kc * 8192 + w4Sw64b(rFull, ck)) = w4F4ToE4m3(
                ((r0.x - mean) * inv * s4.x + o4.x) * XN,
                ((r0.y - mean) * inv * s4.y + o4.y) * XN,
                ((r1.x - mean) * inv * s4.z + o4.z) * XN,
                ((r1.y - mean) * inv * s4.w + o4.w) * XN);
            };
            emitLn(0, pw0); emitLn(1, pw1); emitLn(2, pw2);
          };
          finRowBf(rA, rFullA, okA, dstA, pwA0, pwA1, pwA2);
          asm volatile("" ::: "memory");
          finRowBf(rB, rFullB, okB, dstB, pwB0, pwB1, pwB2);
        } else {
          float4 pvA[3], pvB[3];
          float* dstA = outPair + grA * C;
          float* dstB = outPair + grB * C;
          if (okA) {
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) pvA[kk] = *reinterpret_cast<const float4*>(dstA + (lane + 32 * kk) * 4);
          }
          if (okB) {
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) pvB[kk] = *reinterpret_cast<const float4*>(dstB + (lane + 32 * kk) * 4);
          }
          auto finRowF32 = [&](int r, int rFull, bool ok, float* dst, float4 (&pv)[3]) {
            float v[12], s = 0.f, ss = 0.f;
            if (ok) {
              const half* dp = OsG + r * OS_STRIDE;
#pragma unroll
              for (int kk = 0; kk < 3; ++kk) {
                int c = (lane + 32 * kk) * 4;
                uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
                const half2* dd = reinterpret_cast<const half2*>(&dw);
                float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
                pv[kk].x += y0.x * alphaGo; pv[kk].y += y0.y * alphaGo; pv[kk].z += y1.x * alphaGo; pv[kk].w += y1.y * alphaGo;
                *reinterpret_cast<float4*>(dst + c) = pv[kk];
                v[kk * 4 + 0] = pv[kk].x; v[kk * 4 + 1] = pv[kk].y; v[kk * 4 + 2] = pv[kk].z; v[kk * 4 + 3] = pv[kk].w;
                s += pv[kk].x + pv[kk].y + pv[kk].z + pv[kk].w;
                ss += pv[kk].x * pv[kk].x + pv[kk].y * pv[kk].y + pv[kk].z * pv[kk].z + pv[kk].w * pv[kk].w;
              }
            } else {
#pragma unroll
              for (int k = 0; k < 12; ++k) v[k] = 0.f;
            }
            for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
            float mean = s / C, inv = rsqrtf(varNonNeg(ss / C - mean * mean) + 1e-5f);
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
              float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
              int kc = c >> 6, ck = c & 63;
              *reinterpret_cast<uint32_t*>(smem + kc * 8192 + w4Sw64b(rFull, ck)) = w4F4ToE4m3(
                ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN,
                ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN,
                ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN,
                ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN);
            }
          };
          finRowF32(rA, rFullA, okA, dstA, pvA);
          finRowF32(rB, rFullB, okB, dstB, pvB);
        }
      }
    }
  }
  __syncthreads();

  // ---- Scope 2 + Scope 3: Pair Transition + 4-Quarter Epilogue (pair RMW + Heads + Xs_next) ----
  {
    const int tid = phaseTid(), warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int NTILES = I / 64;
    const int wm = warp >> 2, wn = warp & 3;
    uint32_t acc[2][12][2] = {};
    {
      const int wOff0 = w4Sw64b(tid >> 2, (tid & 3) << 4);
      const int aBase = w4Sw64b((wm * 2) * 16 + (lane & 15), (lane >> 4) << 4);
      const int gBase = w4Sw64b(lane & 15, (lane >> 4) << 4);
      const int bn0 = (lane & 7) + ((lane >> 4) << 3);
      const int bBase = w4Sw64b(bn0, ((lane >> 3) & 1) << 4);
      auto GwOf = [&](int mi) { return smem + 49152 + (wm * 2 + mi) * 1024; };
      uint32_t xa[2][2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        w4Ldsm4(xa[mi][0], smem + aBase + mi * 1024);
        w4Ldsm4(xa[mi][1], smem + (aBase ^ 32) + mi * 1024);
      }
      __syncthreads();
      auto Wst6 = [&](int s)  { return (s < 5) ? (smem + 57344 + s * 8192) : smem; };
      auto issueTriple = [&](const F8* srcBase, int buf) {
        const unsigned char* src = reinterpret_cast<const unsigned char*>(srcBase) + tid * 16;
        const int sBase = buf * 3;
        w4CpAsync16KeepLast(Wst6(sBase)     + wOff0, src,         true);
        w4CpAsync16KeepLast(Wst6(sBase + 1) + wOff0, src + 8192,  true);
        w4CpAsync16KeepLast(Wst6(sBase + 2) + wOff0, src + 16384, true);
        w4CpCommit();
      };
      issueTriple(W1, 0);
      int buf = 0;
#pragma unroll 1
      for (int it = 0; it < NTILES; ++it) {
        {
          uint32_t upG[2][2][2] = {}, upV[2][2][2] = {};
          auto runUpReg = [&](auto kcTag, const unsigned char* Bs) {
            constexpr int K = decltype(kcTag)::value;
            uint32_t bf[4];
            w4Ldsm4(bf, Bs + bBase + wn * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(upG[mi][0], xa[mi][2 * K], bf[0], bf[1]);
              w4Mma8h(upG[mi][1], xa[mi][2 * K], bf[2], bf[3]);
            }
            w4Ldsm4(bf, Bs + (bBase ^ 32) + wn * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(upG[mi][0], xa[mi][2 * K + 1], bf[0], bf[1]);
              w4Mma8h(upG[mi][1], xa[mi][2 * K + 1], bf[2], bf[3]);
            }
            w4Ldsm4(bf, Bs + bBase + (4 + wn) * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(upV[mi][0], xa[mi][2 * K], bf[0], bf[1]);
              w4Mma8h(upV[mi][1], xa[mi][2 * K], bf[2], bf[3]);
            }
            w4Ldsm4(bf, Bs + (bBase ^ 32) + (4 + wn) * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(upV[mi][0], xa[mi][2 * K + 1], bf[0], bf[1]);
              w4Mma8h(upV[mi][1], xa[mi][2 * K + 1], bf[2], bf[3]);
            }
          };
          auto runUpSmem = [&](int kc, const unsigned char* Bs) {
            const unsigned char* As = smem + kc * 8192;
            uint32_t af[2][4], bf[4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) w4Ldsm4(af[mi], As + aBase + mi * 1024);
            w4Ldsm4(bf, Bs + bBase + wn * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(upG[mi][0], af[mi], bf[0], bf[1]);
              w4Mma8h(upG[mi][1], af[mi], bf[2], bf[3]);
            }
            w4Ldsm4(bf, Bs + bBase + (4 + wn) * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(upV[mi][0], af[mi], bf[0], bf[1]);
              w4Mma8h(upV[mi][1], af[mi], bf[2], bf[3]);
            }
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) w4Ldsm4(af[mi], As + (aBase ^ 32) + mi * 1024);
            w4Ldsm4(bf, Bs + (bBase ^ 32) + wn * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(upG[mi][0], af[mi], bf[0], bf[1]);
              w4Mma8h(upG[mi][1], af[mi], bf[2], bf[3]);
            }
            w4Ldsm4(bf, Bs + (bBase ^ 32) + (4 + wn) * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(upV[mi][0], af[mi], bf[0], bf[1]);
              w4Mma8h(upV[mi][1], af[mi], bf[2], bf[3]);
            }
          };
          w4CpWait<0>();
          __syncthreads();
          issueTriple(W1 + (size_t)(it * 6 + 3) * 8192, buf ^ 1);
          const int sb0 = buf * 3;
          runUpReg(std::integral_constant<int, 0>{}, Wst6(sb0));
          runUpSmem(1, Wst6(sb0 + 1));
          runUpSmem(2, Wst6(sb0 + 2));
          buf ^= 1;

          w4CpWait<0>();
          __syncthreads();
          issueTriple(W2 + (size_t)(it * 3) * 8192, buf ^ 1);
          const int sb1 = buf * 3;
          runUpSmem(3, Wst6(sb1));
          runUpSmem(4, Wst6(sb1 + 1));
          runUpSmem(5, Wst6(sb1 + 2));
          buf ^= 1;

          check(ovf, upG, upV);
          const float halfAlpha1 = 0.5f * alpha1;
          const float alpha1Sq   = alpha1 * alpha1;
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            unsigned char* Gw = GwOf(mi);
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              float2 g0 = __half22float2(w4AsH2(upG[mi][j][0])), v0 = __half22float2(w4AsH2(upV[mi][j][0]));
              float2 g1 = __half22float2(w4AsH2(upG[mi][j][1])), v1 = __half22float2(w4AsH2(upV[mi][j][1]));
              int col = wn * 16 + j * 8 + tig * 2;
              if (n > 256) {
                float t0x, t0y, t1x, t1y;
                asm("tanh.approx.f32 %0, %1;" : "=f"(t0x) : "f"(g0.x * halfAlpha1));
                asm("tanh.approx.f32 %0, %1;" : "=f"(t0y) : "f"(g0.y * halfAlpha1));
                asm("tanh.approx.f32 %0, %1;" : "=f"(t1x) : "f"(g1.x * halfAlpha1));
                asm("tanh.approx.f32 %0, %1;" : "=f"(t1y) : "f"(g1.y * halfAlpha1));
                *reinterpret_cast<unsigned short*>(Gw + w4Sw64b(g, col)) = w4F2ToE4m3(
                  (g0.x * v0.x) * (alpha1Sq * fmaf(0.5f, t0x, 0.5f)),
                  (g0.y * v0.y) * (alpha1Sq * fmaf(0.5f, t0y, 0.5f)));
                *reinterpret_cast<unsigned short*>(Gw + w4Sw64b(g + 8, col)) = w4F2ToE4m3(
                  (g1.x * v1.x) * (alpha1Sq * fmaf(0.5f, t1x, 0.5f)),
                  (g1.y * v1.y) * (alpha1Sq * fmaf(0.5f, t1y, 0.5f)));
              } else {
                float a0 = g0.x * alpha1, b0 = g0.y * alpha1, a1 = g1.x * alpha1, b1 = g1.y * alpha1;
                *reinterpret_cast<unsigned short*>(Gw + w4Sw64b(g, col))     = w4F2ToE4m3(a0 * w4SigmH(a0) * (v0.x * alpha1), b0 * w4SigmH(b0) * (v0.y * alpha1));
                *reinterpret_cast<unsigned short*>(Gw + w4Sw64b(g + 8, col)) = w4F2ToE4m3(a1 * w4SigmH(a1) * (v1.x * alpha1), b1 * w4SigmH(b1) * (v1.y * alpha1));
              }
            }
          }
        }
        w4CpWait<0>();
        __syncthreads();
        if (it + 1 < NTILES) {
          issueTriple(W1 + (size_t)((it + 1) * 6) * 8192, buf ^ 1);
        } else if constexpr (FUSE_HEADS && !(!DO_NEXT_TRI && std::is_same_v<PT, __nv_bfloat16>)) {
          // Prefetch Wb8 (6144 B) into smem[37376..43520) (inside dead Xs [8192..49152)) overlapped with final W2 MMAs!
          const F8* Wh8L = w4ReloadPtr(Wh8);
          if (tid < 384) {
            int blk = tid >> 6, rem = tid & 63, ln = rem >> 2, lk = (rem & 3) << 4;
            w4CpAsync16KeepLast(smem + 37376 + blk * 1024 + w4Sw64b(ln, lk), Wh8L + tid * 16, true);
          }
          w4CpCommit();
        }
        if constexpr (!kL2PinPair) {
          if (it >= NTILES - 2) {
            int rP = (it == NTILES - 2 ? 0 : 64) + (tid >> 3);
            int ln = tid & 7;
            int jqP = (int)blockIdx.y * 128 + rP;
            if (ln < 6 && jqP < n) {
              const char* pBase = reinterpret_cast<const char*>(outPair) + (((size_t)iqIdx() * (size_t)n + (size_t)jqP) * C) * sizeof(PT);
              w4PrefetchL2(pBase + ln * 128);
              if constexpr (sizeof(PT) == 4) w4PrefetchL2(pBase + ln * 128 + 768);
            }
          }
        }
        {
          uint32_t ga[2][4];
          const int sb2 = buf * 3;
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) w4Ldsm4(ga[mi], GwOf(mi) + gBase);
#pragma unroll
          for (int ch = 0; ch < 2; ++ch) {
            const unsigned char* Bs = Wst6(sb2 + ch);
#pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
              int gnj = wn * 2 + nj;
              uint32_t bf[4];
              w4Ldsm4(bf, Bs + bBase + gnj * 1024);
#pragma unroll
              for (int mi = 0; mi < 2; ++mi) {
                w4Mma8h(acc[mi][ch * 4 + 2 * nj],     ga[mi], bf[0], bf[1]);
                w4Mma8h(acc[mi][ch * 4 + 2 * nj + 1], ga[mi], bf[2], bf[3]);
              }
            }
          }
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) w4Ldsm4(ga[mi], GwOf(mi) + (gBase ^ 32));
#pragma unroll
          for (int ch = 0; ch < 2; ++ch) {
            const unsigned char* Bs = Wst6(sb2 + ch);
#pragma unroll
            for (int nj = 0; nj < 2; ++nj) {
              int gnj = wn * 2 + nj;
              uint32_t bf[4];
              w4Ldsm4(bf, Bs + (bBase ^ 32) + gnj * 1024);
#pragma unroll
              for (int mi = 0; mi < 2; ++mi) {
                w4Mma8h(acc[mi][ch * 4 + 2 * nj],     ga[mi], bf[0], bf[1]);
                w4Mma8h(acc[mi][ch * 4 + 2 * nj + 1], ga[mi], bf[2], bf[3]);
              }
            }
          }
        }
        {
          uint32_t ga[2][4];
          const unsigned char* Bs = Wst6(buf * 3 + 2);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) w4Ldsm4(ga[mi], GwOf(mi) + gBase);
#pragma unroll
          for (int nj = 0; nj < 2; ++nj) {
            int gnj = wn * 2 + nj;
            uint32_t bf[4];
            w4Ldsm4(bf, Bs + bBase + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(acc[mi][8 + 2 * nj],     ga[mi], bf[0], bf[1]);
              w4Mma8h(acc[mi][8 + 2 * nj + 1], ga[mi], bf[2], bf[3]);
            }
          }
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) w4Ldsm4(ga[mi], GwOf(mi) + (gBase ^ 32));
#pragma unroll
          for (int nj = 0; nj < 2; ++nj) {
            int gnj = wn * 2 + nj;
            uint32_t bf[4];
            w4Ldsm4(bf, Bs + (bBase ^ 32) + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(acc[mi][8 + 2 * nj],     ga[mi], bf[0], bf[1]);
              w4Mma8h(acc[mi][8 + 2 * nj + 1], ga[mi], bf[2], bf[3]);
            }
          }
        }
        buf ^= 1;
      }
      if constexpr (FUSE_HEADS && !(!DO_NEXT_TRI && std::is_same_v<PT, __nv_bfloat16>)) w4CpWait<0>();
    }
      check(ovf, acc);
    __syncthreads();

    // Scope 3: 4-quarter epilogue (32 rows/quarter)
    if constexpr (!DO_NEXT_TRI && std::is_same_v<PT, __nv_bfloat16> && FUSE_HEADS) {
            // Os(0): [0..24576), Os(1): [27648..52224), Os(2): [52224..76800), Os(3): [76800..101376) (stride 384 halfs = 768 B).
      // After qB=0 reads Os(0), [0..26624) holds myTile8 [0..12288), Wb8 [12288..18432), PlPart [18432..26624) - 100% disjoint!
      {
        half* dstQ = reinterpret_cast<half*>(smem + (wm == 0 ? 0 : (27648 + (wm - 1) * 24576)));
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          int rBaseH = mi * 16;
#pragma unroll
          for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              int col = ch * 128 + wn * 32 + j * 8 + tig * 2;
              *reinterpret_cast<uint32_t*>(dstQ + (rBaseH + g) * 384 + col)     = acc[mi][ch * 4 + j][0];
              *reinterpret_cast<uint32_t*>(dstQ + (rBaseH + g + 8) * 384 + col) = acc[mi][ch * 4 + j][1];
            }
          }
        }
      }
      __syncthreads();
      auto myTile8Ptr = [&]() -> unsigned char* { return smem; };
      auto Wb8Ptr     = [&]() -> unsigned char* { return smem + 12288; };
      auto PlPartPtr  = [&]() -> float*         { return reinterpret_cast<float*>(smem + 18432); };
      auto emitPlQuarter = [&](int qDone) {
        if (warp < plHeads) {
          float scH = __ldg(hInv + warp) * (1.f / XN);
          float v = ((PlPartPtr()[warp * 32 + lane] + PlPartPtr()[(16 + warp) * 32 + lane]) +
                     (PlPartPtr()[(32 + warp) * 32 + lane] + PlPartPtr()[(48 + warp) * 32 + lane])) * scH;
          int jqE = (int)blockIdx.y * 128 + qDone * 32 + lane;
          if (jqE < n) {
            const int iqE = iqIdx();
            if (extraBias) v += __ldg(extraBias + (size_t)iqE * (size_t)n + (size_t)jqE);
            size_t pOff = (size_t)warp * ((size_t)n * (size_t)n) + (size_t)iqE * (size_t)n + (size_t)jqE;
            if constexpr (PL16) w4StcsU16(static_cast<half*>(plOut)  + pOff, __half_as_ushort(__float2half(v)));
            else                w4StcsF32(static_cast<float*>(plOut) + pOff, v);
          }
        }
      };
      auto runWb8Mma = [&]() {
        const int kGrp = warp >> 2, rTile = (warp >> 1) & 1, nt = warp & 1;
        const int aLoc = rTile * 1024 + w4Sw64b(lane & 15, (lane >> 4) << 4);
        const int bBaseBias = w4Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
        uint32_t bh[2] = {};
#pragma unroll
        for (int s = 0; s < 3; ++s) {
          int k32 = kGrp * 3 + s, kc = k32 >> 1, ks = (k32 & 1) << 5;
          uint32_t af[4], bf[4];
          w4Ldsm4(af, myTile8Ptr() + kc * 2048 + (aLoc ^ ks));
          w4Ldsm4(bf, Wb8Ptr() + kc * 1024 + (bBaseBias ^ ks));
          w4Mma8h(bh, af, nt ? bf[2] : bf[0], nt ? bf[3] : bf[1]);
        }
      check(ovf, bh);
        float2 b01 = __half22float2(w4AsH2(bh[0])), b23 = __half22float2(w4AsH2(bh[1]));
        int h = nt * 8 + tig * 2, lr0 = rTile * 16 + g;
        float* myPl = PlPartPtr() + (kGrp * 16 + h) * 32;
        myPl[lr0] = b01.x; myPl[32 + lr0] = b01.y;
        myPl[lr0 + 8] = b23.x; myPl[32 + lr0 + 8] = b23.y;
      };
      // qB = 0: read Os(0) [0..24576), RMW outPair, keep pwA/pwB in regs, sync, then load Wb8 + write myTile8(0)
      {
        const int iq = iqIdx();
        const int jq0 = (int)blockIdx.y * 128;
        const half* os0 = reinterpret_cast<const half*>(smem);
        uint2 pwA[3], pwB[3];
        float meanA, invA, meanB, invB;
        auto doRow0 = [&](int r, uint2 (&pwOut)[3], float& meanOut, float& invOut) {
          const int jq = jq0 + r;
          const bool ok = (jq < n);
          __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(outPair) + ((size_t)iq * (size_t)n + (size_t)jq) * C;
          float s = 0.f, ss = 0.f;
          if (ok) {
            const half* dp = os0 + r * 384;
            uint2 pwL0 = w4Ldcs8(dst + lane * 4);
            uint2 pwL1 = w4Ldcs8(dst + (lane + 32) * 4);
            uint2 pwL2 = w4Ldcs8(dst + (lane + 64) * 4);
            uint2 dwL0 = *reinterpret_cast<const uint2*>(dp + lane * 4);
            uint2 dwL1 = *reinterpret_cast<const uint2*>(dp + (lane + 32) * 4);
            uint2 dwL2 = *reinterpret_cast<const uint2*>(dp + (lane + 64) * 4);
            auto fin0 = [&](int kk, uint2 pw, uint2 dw) -> uint2 {
              int c = (lane + 32 * kk) * 4;
              float2 x0 = w4UnpackBf2(pw.x), x1 = w4UnpackBf2(pw.y);
              float2 y0 = w4UnpackH2(dw.x),  y1 = w4UnpackH2(dw.y);
              uint2 nw = make_uint2(w4PackBf2(x0.x + y0.x * alpha2, x0.y + y0.y * alpha2),
                                    w4PackBf2(x1.x + y1.x * alpha2, x1.y + y1.y * alpha2));
              w4Stcs8(dst + c, nw);
              float2 f0 = w4UnpackBf2(nw.x), f1 = w4UnpackBf2(nw.y);
              s += f0.x + f0.y + f1.x + f1.y;
              ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
              return nw;
            };
            pwOut[0] = fin0(0, pwL0, dwL0);
            pwOut[1] = fin0(1, pwL1, dwL1);
            pwOut[2] = fin0(2, pwL2, dwL2);
          } else {
            pwOut[0] = pwOut[1] = pwOut[2] = make_uint2(0u, 0u);
          }
          for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
          meanOut = s / C;
          invOut = rsqrtf(varNonNeg(ss / C - meanOut * meanOut) + 1e-5f);
        };
        doRow0(warp,      pwA, meanA, invA);
        doRow0(warp + 16, pwB, meanB, invB);
        __syncthreads();
        if (tid < 384) {
          int blk = tid >> 6, rem = tid & 63, ln = rem >> 2, lk = (rem & 3) << 4;
          w4CpAsync16KeepLast(Wb8Ptr() + blk * 1024 + w4Sw64b(ln, lk), Wh8 + tid * 16, true);
        }
        w4CpCommit();
        auto emitRow0 = [&](int r, const uint2 (&pwIn)[3], float mean, float inv) {
#pragma unroll
          for (int kk = 0; kk < 3; ++kk) {
            int c = (lane + 32 * kk) * 4;
            int kc = c >> 6, ck = c & 63;
            float2 f0 = w4UnpackBf2(pwIn[kk].x), f1 = w4UnpackBf2(pwIn[kk].y);
            float4 s4 = __ldg(reinterpret_cast<const float4*>(hSc + c));
            float4 o4 = __ldg(reinterpret_cast<const float4*>(hOf + c));
            *reinterpret_cast<uint32_t*>(myTile8Ptr() + kc * 2048 + w4Sw64b(r, ck)) = w4F4ToE4m3(
              ((f0.x - mean) * inv * s4.x + o4.x) * XN, ((f0.y - mean) * inv * s4.y + o4.y) * XN,
              ((f1.x - mean) * inv * s4.z + o4.z) * XN, ((f1.y - mean) * inv * s4.w + o4.w) * XN);
          }
        };
        emitRow0(warp,      pwA, meanA, invA);
        emitRow0(warp + 16, pwB, meanB, invB);
        w4CpWait<0>();
        __syncthreads();
        runWb8Mma();
        __syncthreads();
      }
#pragma unroll 1
      for (int qB = 1; qB < 4; ++qB) {
        emitPlQuarter(qB - 1);
        const half* osQ = reinterpret_cast<const half*>(smem + 27648 + (qB - 1) * 24576);
#pragma unroll 1
        for (int rr = 0; rr < 2; ++rr) {
          const int iq = iqIdx();
          const int jq0 = (int)blockIdx.y * 128;
          const int r = warp + rr * 16;
          const int jq = jq0 + qB * 32 + r;
          const bool ok = (jq < n);
          __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(outPair) + ((size_t)iq * (size_t)n + (size_t)jq) * C;
          uint2 pw0 = make_uint2(0u, 0u), pw1 = make_uint2(0u, 0u), pw2 = make_uint2(0u, 0u);
          float s = 0.f, ss = 0.f;
          if (ok) {
            const half* dp = osQ + r * 384;
            uint2 pwL0 = w4Ldcs8(dst + lane * 4);
            uint2 pwL1 = w4Ldcs8(dst + (lane + 32) * 4);
            uint2 pwL2 = w4Ldcs8(dst + (lane + 64) * 4);
            uint2 dwL0 = *reinterpret_cast<const uint2*>(dp + lane * 4);
            uint2 dwL1 = *reinterpret_cast<const uint2*>(dp + (lane + 32) * 4);
            uint2 dwL2 = *reinterpret_cast<const uint2*>(dp + (lane + 64) * 4);
            auto upd = [&](int kk, uint2 pw, uint2 dw) -> uint2 {
              int c = (lane + 32 * kk) * 4;
              float2 x0 = w4UnpackBf2(pw.x), x1 = w4UnpackBf2(pw.y);
              float2 y0 = w4UnpackH2(dw.x),  y1 = w4UnpackH2(dw.y);
              uint2 nw = make_uint2(w4PackBf2(x0.x + y0.x * alpha2, x0.y + y0.y * alpha2),
                                    w4PackBf2(x1.x + y1.x * alpha2, x1.y + y1.y * alpha2));
              w4Stcs8(dst + c, nw);
              float2 f0 = w4UnpackBf2(nw.x), f1 = w4UnpackBf2(nw.y);
              s += f0.x + f0.y + f1.x + f1.y;
              ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
              return nw;
            };
            pw0 = upd(0, pwL0, dwL0); pw1 = upd(1, pwL1, dwL1); pw2 = upd(2, pwL2, dwL2);
          }
          for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
          float mean = s / C, inv = rsqrtf(varNonNeg(ss / C - mean * mean) + 1e-5f);
          auto emitH = [&](int kk, uint2 pw) {
            int c = (lane + 32 * kk) * 4;
            int kc = c >> 6, ck = c & 63;
            float2 f0 = w4UnpackBf2(pw.x), f1 = w4UnpackBf2(pw.y);
            float4 s4 = __ldg(reinterpret_cast<const float4*>(hSc + c));
            float4 o4 = __ldg(reinterpret_cast<const float4*>(hOf + c));
            *reinterpret_cast<uint32_t*>(myTile8Ptr() + kc * 2048 + w4Sw64b(r, ck)) = w4F4ToE4m3(
              ((f0.x - mean) * inv * s4.x + o4.x) * XN, ((f0.y - mean) * inv * s4.y + o4.y) * XN,
              ((f1.x - mean) * inv * s4.z + o4.z) * XN, ((f1.y - mean) * inv * s4.w + o4.w) * XN);
          };
          emitH(0, pw0); emitH(1, pw1); emitH(2, pw2);
        }
        __syncthreads();
        runWb8Mma();
        __syncthreads();
      }
      emitPlQuarter(3);
    } else {
        // Pipelined 9-barrier epilogue (18 -> 9 barriers): overlaps Os(qB+1) store with Wb8 MMA(qB) and PlPart(qB-1) reduce with pair RMW(qB)!
    const float* hScL       = w4ReloadPtr(hSc);
    const float* hOfL       = w4ReloadPtr(hOf);
    void*        plOutL     = w4ReloadPtr(plOut);
    int          plHeadsL   = w4ReloadI32(plHeads);
    const float* nextTriScL = w4ReloadPtr(nextTriSc);
    const float* nextTriOfL = w4ReloadPtr(nextTriOf);
    const float* hInvL      = w4ReloadPtr(hInv);
    const float* extraBiasL = w4ReloadPtr(extraBias);
    const float  alpha2L    = w4ReloadF32(alpha2);
    auto OsPtr      = [&]() -> half*          { return reinterpret_cast<half*>(smem); };
    auto myTile8Ptr = [&]() -> unsigned char* { return smem + 25088; };
    auto Wb8Ptr     = [&]() -> unsigned char* { return smem + 37376; };
    auto PlPartPtr  = [&]() -> float*         { return reinterpret_cast<float*>(smem + 43520); };
    auto XsNextPtr  = [&]() -> unsigned char* { return smem + 52224; };
    auto storeOsQuarter = [&](int qTarget) {
      if (wm == qTarget) {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          int rBaseH = mi * 16;
#pragma unroll
          for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              int col = ch * 128 + wn * 32 + j * 8 + tig * 2;
              *reinterpret_cast<uint32_t*>(OsPtr() + (rBaseH + g) * OS_STRIDE + col)     = acc[mi][ch * 4 + j][0];
              *reinterpret_cast<uint32_t*>(OsPtr() + (rBaseH + g + 8) * OS_STRIDE + col) = acc[mi][ch * 4 + j][1];
            }
          }
        }
      }
    };
    auto emitPlQuarter = [&](int qDone) {
      if (warp < plHeadsL) {
        float scH = __ldg(hInvL + warp) * (1.f / XN);
        float v = ((PlPartPtr()[warp * 32 + lane] + PlPartPtr()[(16 + warp) * 32 + lane]) +
                   (PlPartPtr()[(32 + warp) * 32 + lane] + PlPartPtr()[(48 + warp) * 32 + lane])) * scH;
        int jqE = (int)blockIdx.y * 128 + qDone * 32 + lane;
        if (jqE < n) {
          const int iqE = iqIdx();
          if (extraBiasL) v += __ldg(extraBiasL + (size_t)iqE * (size_t)n + (size_t)jqE);
          size_t pOff = (size_t)warp * ((size_t)n * (size_t)n) + (size_t)iqE * (size_t)n + (size_t)jqE;
          if constexpr (PL16) w4StcsU16(static_cast<half*>(plOutL)  + pOff, __half_as_ushort(__float2half(v)));
          else                w4StcsF32(static_cast<float*>(plOutL) + pOff, v);
        }
      }
    };
    storeOsQuarter(0);
    __syncthreads();
#pragma unroll 1
    for (int qB = 0; qB < 4; ++qB) {
      if constexpr (FUSE_HEADS) {
        if (qB > 0) emitPlQuarter(qB - 1);
      }
      if constexpr (std::is_same_v<PT, __nv_bfloat16> && !FUSE_HEADS) {
        const int iq = iqIdx();
        const int jq0 = (int)blockIdx.y * 128;
        const int r0 = warp, r1 = warp + 16;
        const int rFull0 = qB * 32 + r0, rFull1 = qB * 32 + r1;
        const int jqA = jq0 + rFull0, jqB = jq0 + rFull1;
        const bool okA = (jqA < n), okB = (jqB < n);
        __nv_bfloat16* dstA = reinterpret_cast<__nv_bfloat16*>(outPair) + ((size_t)iq * (size_t)n + (size_t)jqA) * C;
        __nv_bfloat16* dstB = reinterpret_cast<__nv_bfloat16*>(outPair) + ((size_t)iq * (size_t)n + (size_t)jqB) * C;
        uint2 pw0_0 = okA ? w4Ldcs8(dstA + lane * 4)        : make_uint2(0u, 0u);
        uint2 pw0_1 = okA ? w4Ldcs8(dstA + (lane + 32) * 4) : make_uint2(0u, 0u);
        uint2 pw0_2 = okA ? w4Ldcs8(dstA + (lane + 64) * 4) : make_uint2(0u, 0u);
        uint2 pw1_0 = okB ? w4Ldcs8(dstB + lane * 4)        : make_uint2(0u, 0u);
        uint2 pw1_1 = okB ? w4Ldcs8(dstB + (lane + 32) * 4) : make_uint2(0u, 0u);
        uint2 pw1_2 = okB ? w4Ldcs8(dstB + (lane + 64) * 4) : make_uint2(0u, 0u);
        auto finQ3Row = [&](int r, int rFull, bool ok, __nv_bfloat16* dst, uint2 pw0, uint2 pw1, uint2 pw2) {
          float s = 0.f, ss = 0.f;
          if (ok) {
            const half* dp = OsPtr() + r * OS_STRIDE;
            auto upd = [&](int kk, uint2 pw) -> uint2 {
              int c = (lane + 32 * kk) * 4;
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              float2 x0 = w4UnpackBf2(pw.x), x1 = w4UnpackBf2(pw.y);
              float2 y0 = w4UnpackH2(dw.x),  y1 = w4UnpackH2(dw.y);
              uint2 nw = make_uint2(w4PackBf2(x0.x + y0.x * alpha2L, x0.y + y0.y * alpha2L),
                                    w4PackBf2(x1.x + y1.x * alpha2L, x1.y + y1.y * alpha2L));
              w4Stcs8(dst + c, nw);
              float2 f0 = w4UnpackBf2(nw.x), f1 = w4UnpackBf2(nw.y);
              s += f0.x + f0.y + f1.x + f1.y;
              ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
              return nw;
            };
            pw0 = upd(0, pw0); pw1 = upd(1, pw1); pw2 = upd(2, pw2);
          }
          if constexpr (DO_NEXT_TRI) {
            for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
            float mean = s / C, inv = rsqrtf(varNonNeg(ss / C - mean * mean) + 1e-5f);
            auto emitT = [&](int kk, uint2 pw) {
              int c = (lane + 32 * kk) * 4;
              int kc = c >> 6, ck = c & 63;
              float2 f0 = w4UnpackBf2(pw.x), f1 = w4UnpackBf2(pw.y);
              float4 ts4 = __ldg(reinterpret_cast<const float4*>(nextTriScL + c));
              float4 to4 = __ldg(reinterpret_cast<const float4*>(nextTriOfL + c));
              *reinterpret_cast<uint32_t*>(XsNextPtr() + kc * 8192 + w4Sw64b(rFull, ck)) = w4F4ToE4m3(
                ((f0.x - mean) * inv * ts4.x + to4.x) * XN, ((f0.y - mean) * inv * ts4.y + to4.y) * XN,
                ((f1.x - mean) * inv * ts4.z + to4.z) * XN, ((f1.y - mean) * inv * ts4.w + to4.w) * XN);
            };
            emitT(0, pw0); emitT(1, pw1); emitT(2, pw2);
          }
        };
        finQ3Row(r0, rFull0, okA, dstA, pw0_0, pw0_1, pw0_2);
        asm volatile("" ::: "memory");
        finQ3Row(r1, rFull1, okB, dstB, pw1_0, pw1_1, pw1_2);
      } else if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
#pragma unroll 1
        for (int rr = 0; rr < 2; ++rr) {
          const int iq = iqIdx();
          const int jq0 = (int)blockIdx.y * 128;
          const int r = warp + rr * 16;
          const int rFull = qB * 32 + r;
          const int jq = jq0 + rFull;
          const bool ok = (jq < n);
          __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(outPair) + ((size_t)iq * (size_t)n + (size_t)jq) * C;
          uint2 pw0 = make_uint2(0u, 0u), pw1 = make_uint2(0u, 0u), pw2 = make_uint2(0u, 0u);
          float s = 0.f, ss = 0.f;
          if (ok) {
            const half* dp = OsPtr() + r * OS_STRIDE;
            uint2 pwL0 = w4Ldcs8(dst + lane * 4);
            uint2 pwL1 = w4Ldcs8(dst + (lane + 32) * 4);
            uint2 pwL2 = w4Ldcs8(dst + (lane + 64) * 4);
            uint2 dwL0 = *reinterpret_cast<const uint2*>(dp + lane * 4);
            uint2 dwL1 = *reinterpret_cast<const uint2*>(dp + (lane + 32) * 4);
            uint2 dwL2 = *reinterpret_cast<const uint2*>(dp + (lane + 64) * 4);
            auto upd = [&](int kk, uint2 pw, uint2 dw) -> uint2 {
              int c = (lane + 32 * kk) * 4;
              float2 x0 = w4UnpackBf2(pw.x), x1 = w4UnpackBf2(pw.y);
              float2 y0 = w4UnpackH2(dw.x),  y1 = w4UnpackH2(dw.y);
              uint2 nw = make_uint2(w4PackBf2(x0.x + y0.x * alpha2L, x0.y + y0.y * alpha2L),
                                    w4PackBf2(x1.x + y1.x * alpha2L, x1.y + y1.y * alpha2L));
              w4Stcs8(dst + c, nw);
              float2 f0 = w4UnpackBf2(nw.x), f1 = w4UnpackBf2(nw.y);
              s += f0.x + f0.y + f1.x + f1.y;
              ss += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
              return nw;
            };
            pw0 = upd(0, pwL0, dwL0);
            pw1 = upd(1, pwL1, dwL1);
            pw2 = upd(2, pwL2, dwL2);
          }
          for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
          float mean = s / C, inv = rsqrtf(varNonNeg(ss / C - mean * mean) + 1e-5f);
          auto emitH = [&](int kk, uint2 pw) {
            int c = (lane + 32 * kk) * 4;
            int kc = c >> 6, ck = c & 63;
            float2 f0 = w4UnpackBf2(pw.x), f1 = w4UnpackBf2(pw.y);
            float4 s4 = __ldg(reinterpret_cast<const float4*>(hScL + c));
            float4 o4 = __ldg(reinterpret_cast<const float4*>(hOfL + c));
            *reinterpret_cast<uint32_t*>(myTile8Ptr() + kc * 2048 + w4Sw64b(r, ck)) = w4F4ToE4m3(
              ((f0.x - mean) * inv * s4.x + o4.x) * XN, ((f0.y - mean) * inv * s4.y + o4.y) * XN,
              ((f1.x - mean) * inv * s4.z + o4.z) * XN, ((f1.y - mean) * inv * s4.w + o4.w) * XN);
          };
          emitH(0, pw0); emitH(1, pw1); emitH(2, pw2);
          if constexpr (DO_NEXT_TRI) {
            asm volatile("" ::: "memory");
            auto emitT = [&](int kk, uint2 pw) {
              int c = (lane + 32 * kk) * 4;
              int kc = c >> 6, ck = c & 63;
              float2 f0 = w4UnpackBf2(pw.x), f1 = w4UnpackBf2(pw.y);
              float4 ts4 = __ldg(reinterpret_cast<const float4*>(nextTriScL + c));
              float4 to4 = __ldg(reinterpret_cast<const float4*>(nextTriOfL + c));
              *reinterpret_cast<uint32_t*>(XsNextPtr() + kc * 8192 + w4Sw64b(rFull, ck)) = w4F4ToE4m3(
                ((f0.x - mean) * inv * ts4.x + to4.x) * XN, ((f0.y - mean) * inv * ts4.y + to4.y) * XN,
                ((f1.x - mean) * inv * ts4.z + to4.z) * XN, ((f1.y - mean) * inv * ts4.w + to4.w) * XN);
            };
            emitT(0, pw0); emitT(1, pw1); emitT(2, pw2);
          }
        }
      } else {      // (braced: dev/check_if_constexpr.py)
#pragma unroll 1
      for (int rr = 0; rr < 2; ++rr) {
        const int iq = iqIdx();
        const int jq0 = (int)blockIdx.y * 128;
        int r = warp + rr * 16;
        int rFull = qB * 32 + r;
        int jq = jq0 + rFull;
        bool ok = (jq < n);
        size_t gr = (size_t)iq * (size_t)n + (size_t)jq;
        uint2 pw[3];
        float s = 0.f, ss = 0.f;
        if (ok) {
          const half* dp = OsPtr() + r * OS_STRIDE;
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(outPair) + gr * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              pw[kk] = kL2PinPair ? w4Ldcs8(dst + c) : *reinterpret_cast<const uint2*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw[kk]);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
              float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
              pp[0] = __floats2bfloat162_rn(x0.x + y0.x * alpha2, x0.y + y0.y * alpha2);
              pp[1] = __floats2bfloat162_rn(x1.x + y1.x * alpha2, x1.y + y1.y * alpha2);
              if constexpr (kL2PinPair) w4Stcs8(dst + c, pw[kk]);
              else                      *reinterpret_cast<uint2*>(dst + c) = pw[kk];
              float2 r0 = __bfloat1622float2(pp[0]), r1 = __bfloat1622float2(pp[1]);
              s += r0.x + r0.y + r1.x + r1.y;
              ss += r0.x * r0.x + r0.y * r0.y + r1.x * r1.x + r1.y * r1.y;
            }
          } else {
            float* dst = outPair + gr * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              float4 pv = *reinterpret_cast<const float4*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
              pv.x += y0.x * alpha2; pv.y += y0.y * alpha2; pv.z += y1.x * alpha2; pv.w += y1.y * alpha2;
              *reinterpret_cast<float4*>(dst + c) = pv;
              s += pv.x + pv.y + pv.z + pv.w;
              ss += pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;
            }
          }
        } else if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
#pragma unroll
          for (int kk = 0; kk < 3; ++kk) pw[kk] = make_uint2(0u, 0u);
        }
        if constexpr (FUSE_HEADS || DO_NEXT_TRI) {
          for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
          float mean = s / C, inv = rsqrtf(varNonNeg(ss / C - mean * mean) + 1e-5f);
          if constexpr (FUSE_HEADS) {
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              int kc = c >> 6, ck = c & 63;
              float4 rv;
              if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
                const __nv_bfloat162* pp = reinterpret_cast<const __nv_bfloat162*>(&pw[kk]);
                float2 r0 = __bfloat1622float2(pp[0]), r1 = __bfloat1622float2(pp[1]);
                rv = make_float4(r0.x, r0.y, r1.x, r1.y);
              } else {
                rv = ok ? *reinterpret_cast<const float4*>(outPair + gr * C + c) : make_float4(0.f, 0.f, 0.f, 0.f);
              }
              float4 s4 = __ldg(reinterpret_cast<const float4*>(hSc + c));
              float4 o4 = __ldg(reinterpret_cast<const float4*>(hOf + c));
              *reinterpret_cast<uint32_t*>(myTile8Ptr() + kc * 2048 + w4Sw64b(r, ck)) = w4F4ToE4m3(
                ((rv.x - mean) * inv * s4.x + o4.x) * XN, ((rv.y - mean) * inv * s4.y + o4.y) * XN,
                ((rv.z - mean) * inv * s4.z + o4.z) * XN, ((rv.w - mean) * inv * s4.w + o4.w) * XN);
            }
          }
          if constexpr (FUSE_HEADS && DO_NEXT_TRI) asm volatile("" ::: "memory");
          if constexpr (DO_NEXT_TRI) {
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              int kc = c >> 6, ck = c & 63;
              float4 rv;
              if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
                const __nv_bfloat162* pp = reinterpret_cast<const __nv_bfloat162*>(&pw[kk]);
                float2 r0 = __bfloat1622float2(pp[0]), r1 = __bfloat1622float2(pp[1]);
                rv = make_float4(r0.x, r0.y, r1.x, r1.y);
              } else {
                rv = ok ? *reinterpret_cast<const float4*>(outPair + gr * C + c) : make_float4(0.f, 0.f, 0.f, 0.f);
              }
              float4 ts4 = __ldg(reinterpret_cast<const float4*>(nextTriSc + c));
              float4 to4 = __ldg(reinterpret_cast<const float4*>(nextTriOf + c));
              *reinterpret_cast<uint32_t*>(XsNextPtr() + kc * 8192 + w4Sw64b(rFull, ck)) = w4F4ToE4m3(
                ((rv.x - mean) * inv * ts4.x + to4.x) * XN, ((rv.y - mean) * inv * ts4.y + to4.y) * XN,
                ((rv.z - mean) * inv * ts4.z + to4.z) * XN, ((rv.w - mean) * inv * ts4.w + to4.w) * XN);
            }
          }
        }
      }
      }
      __syncthreads();
      if (qB + 1 < 4) storeOsQuarter(qB + 1);
      if constexpr (FUSE_HEADS) {
        {
          const int kGrp = warp >> 2, rTile = (warp >> 1) & 1, nt = warp & 1;
          const int aLoc = rTile * 1024 + w4Sw64b(lane & 15, (lane >> 4) << 4);
          const int bBaseBias = w4Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
          uint32_t bh[2] = {};
#pragma unroll
          for (int s = 0; s < 3; ++s) {
            int k32 = kGrp * 3 + s, kc = k32 >> 1, ks = (k32 & 1) << 5;
            uint32_t af[4], bf[4];
            w4Ldsm4(af, myTile8Ptr() + kc * 2048 + (aLoc ^ ks));
            w4Ldsm4(bf, Wb8Ptr() + kc * 1024 + (bBaseBias ^ ks));
            w4Mma8h(bh, af, nt ? bf[2] : bf[0], nt ? bf[3] : bf[1]);
          }
      check(ovf, bh);
          float2 b01 = __half22float2(w4AsH2(bh[0])), b23 = __half22float2(w4AsH2(bh[1]));
          int h = nt * 8 + tig * 2, lr0 = rTile * 16 + g;
          float* myPl = PlPartPtr() + (kGrp * 16 + h) * 32;
          myPl[lr0] = b01.x; myPl[32 + lr0] = b01.y;
          myPl[lr0 + 8] = b23.x; myPl[32 + lr0 + 8] = b23.y;
        }
        __syncthreads();
      } else if (qB + 1 < 4) {
        __syncthreads();
      }
    }
    if constexpr (FUSE_HEADS) {
      emitPlQuarter(3);
    }
    }
  }
  if constexpr (!DO_NEXT_TRI) return;
  if constexpr (!FUSE_HEADS) __syncthreads();

  // ---- Scope 4: Phase 4 — 16-Warp (tSub=2, wm4=4, wn2=2) Next-Block Outgoing triIn (128B coalesced aOut/bOut!) ----
  {
    const int tid = phaseTid(), warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    const int iq  = iqIdx();
    const int jq0 = (int)blockIdx.y * 128;
    const int wOff0 = w4Sw64b(tid >> 2, (tid & 3) << 4);
    const float* nextMaskL  = w4ReloadPtr(nextMask);
    const F8*    WpNextL    = w4ReloadPtr(WpNext);
    const float  alphaNextL = w4ReloadF32(alphaNext);
    F8*          aOutL      = w4ReloadPtr(aOut);
    F8*          bOutL      = w4ReloadPtr(bOut);
    F8*          t2OutL     = w4ReloadPtr(t2Out);
    const size_t csL        = w4ReloadSz(cs);
    unsigned char* XsNext = smem + 52224;  // [52224..101376): 6 x 8192 B
    const int tSub = warp >> 3;            // 0..1
    const int wm4  = (warp & 7) >> 1;      // 0..3
    const int wn2  = warp & 1;             // 0..1
    const int aLoc4 = (wm4 * 32) * 64 + w4Sw64b(lane & 15, (lane >> 4) << 4);
    auto maskVal = [&](int jq) -> float {
      if (jq >= n) return 0.f;
      return nextMaskL ? nextMaskL[(size_t)iq * n + jq] : 1.f;
    };
    float msk[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      int jBase = jq0 + (wm4 * 2 + mi) * 16 + g;
      msk[mi][0] = maskVal(jBase);
      msk[mi][1] = maskVal(jBase + 8);
    }
    const int bn2 = wn2 * 64 + (lane & 7) + ((lane >> 4) << 3);
    const int bBase2 = w4Sw64b(bn2, ((lane >> 3) & 1) << 4);
    const __half2 alphaNextH2 = __float2half2_rn(alphaNextL);

    uint32_t xa2[2][4][4];  // Preload XsNext kc=0..1 (32 regs), freeing [52224..68608) for Es!
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
      for (int kc = 0; kc < 2; ++kc) {
        w4Ldsm4(xa2[mi][2 * kc],     XsNext + kc * 8192 + aLoc4 + mi * 1024);
        w4Ldsm4(xa2[mi][2 * kc + 1], XsNext + kc * 8192 + (aLoc4 ^ 32) + mi * 1024);
      }
    }
    __syncthreads();

    auto Wst16 = [&](int s) { return smem + s * 16384; };  // [0..49152): 3-stage x 16 KB
    auto issuePairW16 = [&](int tpI, int kcI, int st) {
      unsigned char* dst = Wst16(st);
      if (tpI < 7) {
        const unsigned char* src0 = reinterpret_cast<const unsigned char*>(WpNextL) + (size_t)((2 * tpI) * 6 + kcI) * 8192 + tid * 16;
        w4CpAsync16KeepLast(dst + wOff0,        src0,         true);
        w4CpAsync16KeepLast(dst + 8192 + wOff0, src0 + 49152, true);
      } else {
        const unsigned char* src0 = reinterpret_cast<const unsigned char*>(WpNextL) + (size_t)(84 + kcI) * 8192 + tid * 16;
        w4CpAsync16KeepLast(dst + wOff0, src0, true);
      }
      w4CpCommit();
    };
    issuePairW16(0, 0, 0);
    issuePairW16(0, 1, 1);

#pragma unroll 1
    for (int tp = 0; tp < 7; ++tp) {
      uint32_t accN[2][8][2] = {};
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        const int st = kc % 3;
        w4CpWait<1>();
        __syncthreads();
        issuePairW16((kc < 4) ? tp : (tp + 1), (kc < 4) ? (kc + 2) : (kc - 4), (kc + 2) % 3);
        if (kc == 0 && tp > 0) {
          const F8* EsPrev = reinterpret_cast<const F8*>(smem + 52224);
          const int seg = tid & 7;
          const int g64 = tid >> 3;
          const int jq = jq0 + (seg << 4);
          if (jq < np) {
            const size_t off = (size_t)((tp - 1) * 64 + g64) * csL + (size_t)iq * np + jq;
            w4Stcs16(aOutL + off, *reinterpret_cast<const uint4*>(EsPrev + g64 * 128 + ((seg ^ (g64 & 7)) << 4)));
            w4Stcs16(bOutL + off, *reinterpret_cast<const uint4*>(EsPrev + (64 + g64) * 128 + ((seg ^ ((64 + g64) & 7)) << 4)));
          }
        }
        const unsigned char* Bs = Wst16(st) + tSub * 8192;
        if (kc < 2) {
#pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            uint32_t bf[4];
            w4Ldsm4(bf, Bs + bBase2 + nj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(accN[mi][2 * nj],     xa2[mi][2 * kc], bf[0], bf[1]);
              w4Mma8h(accN[mi][2 * nj + 1], xa2[mi][2 * kc], bf[2], bf[3]);
            }
            w4Ldsm4(bf, Bs + (bBase2 ^ 32) + nj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(accN[mi][2 * nj],     xa2[mi][2 * kc + 1], bf[0], bf[1]);
              w4Mma8h(accN[mi][2 * nj + 1], xa2[mi][2 * kc + 1], bf[2], bf[3]);
            }
          }
        } else {
          uint32_t af[2][4];
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) w4Ldsm4(af[mi], XsNext + kc * 8192 + aLoc4 + mi * 1024);
#pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            uint32_t bf[4];
            w4Ldsm4(bf, Bs + bBase2 + nj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(accN[mi][2 * nj],     af[mi], bf[0], bf[1]);
              w4Mma8h(accN[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
            }
          }
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) w4Ldsm4(af[mi], XsNext + kc * 8192 + (aLoc4 ^ 32) + mi * 1024);
#pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            uint32_t bf[4];
            w4Ldsm4(bf, Bs + (bBase2 ^ 32) + nj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(accN[mi][2 * nj],     af[mi], bf[0], bf[1]);
              w4Mma8h(accN[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
            }
          }
        }
      }
      check(ovf, accN);
      if (tp < 6) {
        unsigned char* EsU8 = smem + 52224;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          int sub16 = wm4 * 2 + mi;  // 0..7
          float m0 = msk[mi][0], m1 = msk[mi][1];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int chl = j * 4 + tig;   // 0..15
            int arrA = tSub * 32 + wn2 * 16 + chl;  // 0..63
            int arrB = 64 + arrA;                   // 64..127
            float2 p0 = __half22float2(w4AsH2(accN[mi][j][0])),     p1 = __half22float2(w4AsH2(accN[mi][j][1]));
            float2 q0 = __half22float2(w4AsH2(accN[mi][j + 4][0])), q1 = __half22float2(w4AsH2(accN[mi][j + 4][1]));
            unsigned short e0 = w4F2ToE4m3((p0.x * alphaNextL) * w4SigmH(q0.x * alphaNextL) * m0,
                                            (p0.y * alphaNextL) * w4SigmH(q0.y * alphaNextL) * m0);
            unsigned short e1 = w4F2ToE4m3((p1.x * alphaNextL) * w4SigmH(q1.x * alphaNextL) * m1,
                                            (p1.y * alphaNextL) * w4SigmH(q1.y * alphaNextL) * m1);
            int offA = arrA * 128 + ((sub16 ^ (arrA & 7)) << 4);
            int offB = arrB * 128 + ((sub16 ^ (arrB & 7)) << 4);
            EsU8[offA + g]     = (unsigned char)(e0 & 0xFFu);
            EsU8[offB + g]     = (unsigned char)(e0 >> 8);
            EsU8[offA + g + 8] = (unsigned char)(e1 & 0xFFu);
            EsU8[offB + g + 8] = (unsigned char)(e1 >> 8);
          }
        }
      } else {
        // tp == 6: tiles 12 (tSub=0) and 13 (tSub=1) -> t2Out cols 0..255
        const int cBase = tSub * 128 + wn2 * 64;
        if constexpr (T2OUT_U4) {
          unsigned char* OsU4 = smem + 52224;  // [128 rows][128 B] = 16384 B in dead [52224..68608)
          const int cByte = cBase >> 1;        // 0, 32, 64, 96
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            int r0 = wm4 * 32 + mi * 16 + g;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              int colByte = cByte + j * 4 + tig;
              OsU4[r0 * 128 + colByte]       = w4PackGateU4x2(accN[mi][j][0], alphaNextH2);
              OsU4[(r0 + 8) * 128 + colByte] = w4PackGateU4x2(accN[mi][j][1], alphaNextH2);
            }
          }
          __syncthreads();
          {
            const int seg = tid & 7;     // 8 * 16B = 128B full cache line per jq row!
            const int rHalf = tid >> 3;  // 0..63
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
              int rFull = pass * 64 + rHalf;
              int jq = jq0 + rFull;
              if (jq < np) {
                w4Stcs16(t2OutL + ((size_t)iq * np + jq) * 192 + (seg << 4),
                         *reinterpret_cast<const uint4*>(OsU4 + rFull * 128 + (seg << 4)));
              }
            }
          }
        } else {
          F8* myOs = reinterpret_cast<F8*>(smem + 52224 + warp * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              int col = j * 8 + tig * 2;
              *reinterpret_cast<unsigned short*>(myOs + w4SwEmit64(g, col))     = w4ScalePackE4m3x2(accN[mi][j][0], alphaNextH2);
              *reinterpret_cast<unsigned short*>(myOs + w4SwEmit64(g + 8, col)) = w4ScalePackE4m3x2(accN[mi][j][1], alphaNextH2);
            }
            __syncwarp();
#pragma unroll
            for (int it = 0; it < 2; ++it) {
              int idx = it * 32 + lane, lr = idx >> 2, c16 = (idx & 3) << 4;
              int jq = jq0 + wm4 * 32 + mi * 16 + lr;
              if (jq < np) {
                const uint4 v = *reinterpret_cast<const uint4*>(myOs + w4SwEmit64(lr, c16));
                w4Stcs16(t2OutL + ((size_t)iq * np + jq) * C + cBase + c16, v);
              }
            }
            __syncwarp();
          }
        }
      }
    }

    // Tile t = 14 -> t2Out cols 256..383: all 16 warps (wm4=0..3, wn4=tSub*2+wn2=0..3 -> 32 cols/warp) reuse live xa2!
    {
      const int wn4 = tSub * 2 + wn2;  // 0..3
      const int bn0 = (lane & 7) + ((lane >> 4) << 3);
      const int bBase = w4Sw64b(bn0, ((lane >> 3) & 1) << 4);
      uint32_t acc14[2][4][2] = {};
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        const int st = kc % 3;
        if (kc < 5) w4CpWait<1>();
        else        w4CpWait<0>();
        __syncthreads();
        if (kc < 4) issuePairW16(7, kc + 2, (kc + 2) % 3);
        const unsigned char* Bs = Wst16(st);
        if (kc < 2) {
#pragma unroll
          for (int nj = 0; nj < 2; ++nj) {
            int gnj = wn4 * 2 + nj;
            uint32_t bf[4];
            w4Ldsm4(bf, Bs + bBase + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(acc14[mi][2 * nj],     xa2[mi][2 * kc], bf[0], bf[1]);
              w4Mma8h(acc14[mi][2 * nj + 1], xa2[mi][2 * kc], bf[2], bf[3]);
            }
            w4Ldsm4(bf, Bs + (bBase ^ 32) + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(acc14[mi][2 * nj],     xa2[mi][2 * kc + 1], bf[0], bf[1]);
              w4Mma8h(acc14[mi][2 * nj + 1], xa2[mi][2 * kc + 1], bf[2], bf[3]);
            }
          }
        } else {
          uint32_t af[2][4];
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) w4Ldsm4(af[mi], XsNext + kc * 8192 + aLoc4 + mi * 1024);
#pragma unroll
          for (int nj = 0; nj < 2; ++nj) {
            int gnj = wn4 * 2 + nj;
            uint32_t bf[4];
            w4Ldsm4(bf, Bs + bBase + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(acc14[mi][2 * nj],     af[mi], bf[0], bf[1]);
              w4Mma8h(acc14[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
            }
          }
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) w4Ldsm4(af[mi], XsNext + kc * 8192 + (aLoc4 ^ 32) + mi * 1024);
#pragma unroll
          for (int nj = 0; nj < 2; ++nj) {
            int gnj = wn4 * 2 + nj;
            uint32_t bf[4];
            w4Ldsm4(bf, Bs + (bBase ^ 32) + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w4Mma8h(acc14[mi][2 * nj],     af[mi], bf[0], bf[1]);
              w4Mma8h(acc14[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
            }
          }
        }
      }
      check(ovf, acc14);
      const int cBase = 256 + wn4 * 32;
      if constexpr (T2OUT_U4) {
        unsigned char* OsU4 = smem + 52224;  // [128 rows][64 B] = 8192 B in dead [52224..60416)
        const int cByte = wn4 * 16;          // 0, 16, 32, 48 -> bytes 128..191
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          int r0 = wm4 * 32 + mi * 16 + g;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int colByte = cByte + j * 4 + tig;
            OsU4[r0 * 64 + colByte]       = w4PackGateU4x2(acc14[mi][j][0], alphaNextH2);
            OsU4[(r0 + 8) * 64 + colByte] = w4PackGateU4x2(acc14[mi][j][1], alphaNextH2);
          }
        }
        __syncthreads();
        {
          const int seg = tid & 3;     // 4 * 16B = 64B (2 full 32B sectors!) per jq row
          const int rFull = tid >> 2;  // 0..127
          const int jq = jq0 + rFull;
          if (jq < np) {
            w4Stcs16(t2OutL + ((size_t)iq * np + jq) * 192 + 128 + (seg << 4),
                     *reinterpret_cast<const uint4*>(OsU4 + rFull * 64 + (seg << 4)));
          }
        }
      } else {
        F8* myOs = reinterpret_cast<F8*>(smem + 52224 + warp * 1024);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int col = j * 8 + tig * 2;
            *reinterpret_cast<unsigned short*>(myOs + g * 32 + col)       = w4ScalePackE4m3x2(acc14[mi][j][0], alphaNextH2);
            *reinterpret_cast<unsigned short*>(myOs + (g + 8) * 32 + col) = w4ScalePackE4m3x2(acc14[mi][j][1], alphaNextH2);
          }
          __syncwarp();
          int lr = lane >> 1, c16 = (lane & 1) << 4;
          int jq = jq0 + wm4 * 32 + mi * 16 + lr;
          if (jq < np) {
            const uint4 v = *reinterpret_cast<const uint4*>(myOs + lr * 32 + c16);
            w4Stcs16(t2OutL + ((size_t)iq * np + jq) * C + cBase + c16, v);
          }
          __syncwarp();
        }
      }
    }
  }
#endif
}

constexpr size_t TRANS_BYTES = 101376;
#if LF_ADA384_SM12
bool transReady(const KernelChecks& check) {
  return check.probe(ada384ProbeK) &&
         check.kernel(packFusedTransW1_8K, 256) && check.kernel(packFusedTransW2_8K, 256) &&
         check.kernel(fusedPairTransTriIn8_1x128_384K<__nv_bfloat16, false, false, false, false>, 512, TRANS_BYTES) &&
         check.kernel(fusedPairTransTriIn8_1x128_384K<__nv_bfloat16, false, true, false, false>, 512, TRANS_BYTES) &&
         check.kernel(fusedPairTransTriIn8_1x128_384K<__nv_bfloat16, true, false, false, false>, 512, TRANS_BYTES) &&
         check.kernel(fusedPairTransTriIn8_1x128_384K<__nv_bfloat16, true, true, false, false>, 512, TRANS_BYTES);
}
#else
// (a kernel whose shared memory was refused must not be launched)
template <class K>
static void smem(K k, bool& done, size_t bytes) {
  if (done) return;
  if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes) != cudaSuccess) {
    fprintf(stderr, "ada384: %zu bytes of shared memory refused\n", bytes); std::exit(1);
  }
  done = true;
}
#endif

void packW1(const half* W, F8* out, int I, float s, cudaStream_t st) {
  packFusedTransW1_8K<<<(unsigned)(((size_t)C * 2 * I + 255) / 256), 256, 0, st>>>(W, out, C, I, s);
}
void packW2(const half* W, F8* out, int I, float s, cudaStream_t st) {
  packFusedTransW2_8K<<<(unsigned)(((size_t)C * I + 255) / 256), 256, 0, st>>>(W, out, I, C, s);
}
void colOutTrans(const F8* out, const F8* Wo, float alphaO, float* pair, const float* sc, const float* of, const F8* W1, const F8* W2, int n, int np, int I,
                 float a1, float a2, const Heads& h, const Next& x, unsigned* ovf, cudaStream_t s) {
  constexpr size_t bytes = TRANS_BYTES;
  auto go = [&](auto H, auto T) {
    constexpr bool HD = decltype(H)::value, TI = decltype(T)::value;
#if !LF_ADA384_SM12
    static thread_local bool done = false;
    smem(fusedPairTransTriIn8_1x128_384K<__nv_bfloat16, HD, TI, false, false>, done, bytes);
#endif
    const int m = TI ? np : n;
    fusedPairTransTriIn8_1x128_384K<__nv_bfloat16, HD, TI, false, false><<<dim3(16, (m + 127) / 128, (m + 15) / 16), 512, bytes, s>>>(
      out, Wo, alphaO, pair, sc, of, W1, W2, n, m, TI ? (size_t)np * np : 0, I, a1, a2, h.sc, h.of, h.out, 16, x.mask, x.sc, x.of, x.W, x.alpha, x.a, x.b, x.t2,
      h.W, h.inv, nullptr, ovf);
  };
  auto t = [&](auto H) { if (x.a) go(H, std::true_type{}); else go(H, std::false_type{}); };
  if (h.out) t(std::true_type{}); else t(std::false_type{});
}
}  // namespace ada384
