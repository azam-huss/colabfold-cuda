// An L40S's 384-channel pair block in 8 bits: triangle input, and the kernels that end one update and begin the next
// Kernels by Bryan Briney (colabfold-cuda #676, sm89_w9.cu), cut down to those the 384-channel pair block runs (ada384.cuh). Changed here:
// the device guard (this card's code alone, and a compiler that knows the FP8 products with FP16 sums), FP16 sums that overflow are reported, and the 4-bit gates are not used.
#include "ada384.h"
#include "ada384_dev.cuh"
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace ada384 {


constexpr float W9_LOG2E = 1.4426950408889634f;

__device__ __forceinline__ __half2 w9AsH2(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
__device__ __forceinline__ uint32_t w9AsU32(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ float w9SigmH(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
}

__device__ __forceinline__ void w9Stcs16(void* dst, const uint4& v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = v;
#endif
}
__device__ __forceinline__ void w9StKeep16(void* dst, const uint4& v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
               :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = v;
#endif
}
__device__ __forceinline__ uint64_t w9PolicyEvictFirst() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  return p;
#else
  return 0ull;
#endif
}
__device__ __forceinline__ void w9CpAsync16First(void* dst, const void* src, bool valid, uint64_t pol) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
               :: "r"(d), "l"(src), "r"(valid ? 16 : 0), "l"(pol) : "memory");
#else
  (void)pol;
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void w9CpAsync16KeepLast(void* dst, const void* src, bool valid) {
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
__device__ __forceinline__ unsigned char w9PackGateU4x2(uint32_t h2u, __half2 scH2) {
  float2 f = __half22float2(__hmul2(w9AsH2(h2u), scH2));
  float t0, t1;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t0) : "f"(0.5f * f.x));
  asm("tanh.approx.f32 %0, %1;" : "=f"(t1) : "f"(0.5f * f.y));
  int q0 = __float2int_rn(__saturatef(fmaf(0.5f, t0, 0.5f)) * 15.f);
  int q1 = __float2int_rn(__saturatef(fmaf(0.5f, t1, 0.5f)) * 15.f);
  return (unsigned char)(q0 | (q1 << 4));
}
__device__ __forceinline__ int w9SwEmit64(int r, int col) {
  return (r << 6) + (col ^ (((r >> 1) & 1) << 5));
}
__device__ __forceinline__ void w9PrefetchL2(const void* p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("prefetch.global.L2 [%0];" :: "l"(p) ADA384_SM12_CLOBBER);
#else
  (void)p;
#endif
}
template <bool CS = true>
__device__ __forceinline__ void w9Store16(void* dst, const uint4& v) {
  if constexpr (CS) { w9Stcs16(dst, v); }
  else              { *reinterpret_cast<uint4*>(dst) = v; }
}
__device__ __forceinline__ void w9CpAsync16(void* dst, const void* src, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void w9CpCommit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void w9CpWait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void w9Ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
#if ADA384_DEV_ARCH
__device__ __forceinline__ void w9Mma8h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t w9F4ToE4m3(float a, float b, float c, float d) {
  uint32_t lo = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  uint32_t hi = (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
__device__ __forceinline__ unsigned short w9F2ToE4m3(float a, float b) {
  return (unsigned short)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ unsigned short w9ScalePackE4m3x2(uint32_t h2u, __half2 scH2) {
  uint32_t s = w9AsU32(__hmul2(w9AsH2(h2u), scH2));
  unsigned short d;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(s));
  return d;
}
#else
__device__ __forceinline__ void w9Mma8h(uint32_t*, const uint32_t*, uint32_t, uint32_t) {}
__device__ __forceinline__ uint32_t w9F4ToE4m3(float, float, float, float) { return 0; }
__device__ __forceinline__ unsigned short w9F2ToE4m3(float, float) { return 0; }
__device__ __forceinline__ unsigned short w9ScalePackE4m3x2(uint32_t, __half2) { return 0; }
#endif
__device__ __forceinline__ int w9Sw64b(int r, int cB) { return (r << 6) + (cB ^ (((r >> 1) & 3) << 4)); }
__device__ __forceinline__ int w9VtPerm64(int lk) {
  int g = lk & 31;
  return (lk & 32) + (g & 16) + ((g & 15) < 8 ? ((g & 7) >> 1) * 4 + (g & 1) : ((g & 7) >> 1) * 4 + 2 + (g & 1));
}
__device__ __forceinline__ int w9Perm16(int u) { return ((u & 6) << 1) | ((u & 8) >> 2) | (u & 1); }
__device__ __forceinline__ int w9PSw64_16(int c, int r)  { return (c << 6) + (r ^ (((c >> 2) & 3) << 4)); }
__device__ __forceinline__ int w9PSw128_16(int c, int r) { return (c << 7) + (r ^ (((c >> 2) & 7) << 4)); }
__device__ __forceinline__ unsigned char w9BiasToE5m2Raw(float x) {
#if ADA384_DEV_ARCH
  return (unsigned char)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E5M2);
#else
  (void)x; return 0;
#endif
}

template <class PT> __device__ __forceinline__ void w9LdPair4(const PT* p, float& v0, float& v1, float& v2, float& v3) {
  if constexpr (std::is_same_v<PT, float>) {
    float4 w = *reinterpret_cast<const float4*>(p);
    v0 = w.x; v1 = w.y; v2 = w.z; v3 = w.w;
  } else {
    uint2 w = *reinterpret_cast<const uint2*>(p);
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&w);
    float2 a = __bfloat1622float2(h[0]), b = __bfloat1622float2(h[1]);
    v0 = a.x; v1 = a.y; v2 = b.x; v3 = b.y;
  }
}

// ============================================================================
//   1) triOutInFused8_16x4_384K:   16 i x 4 j (0% i-padding for np%16==0, -18.8% CTAs at n=200!)
//   2) triOutGridRowIn8_16x4_384K: 16 j x 4 i (2 CTAs/SM vs 1 CTA/SM, -18.8% pairs at n=200, inline oddTail!)
//   3) gridOutRowColIn8_16x4_384K: 16 i x 4 j (2 CTAs/SM vs 1 CTA/SM, 128B g8Row reads, inline oddTail!)
// ============================================================================
template <class PT, bool CS = true>
__global__ void __launch_bounds__(256, 2)
triOutInFused8_16x4_384K(const F8* __restrict__ prodOut, const float* __restrict__ prodScale, const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
                         const F8* __restrict__ WpOut, const F8* __restrict__ t2Out, float* __restrict__ pair,
                         const float* __restrict__ mask, const float* __restrict__ inSc, const float* __restrict__ inOf,
                         const F8* __restrict__ WpIn, F8* __restrict__ aIn, F8* __restrict__ bIn, F8* __restrict__ t2In,
                         int n, int np, size_t cs, float alphaOut, float epsOut, float alphaIn, unsigned* ovf) {
#if ADA384_DEV_ARCH
  uint32_t ovfTop = 0u;
  constexpr int C = 384, WN = 2, NTH = 256;
  extern __shared__ __align__(16) unsigned char smem[];  // 49152 B -> 2 CTAs/SM (16 warps/SM)!
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;  // wm = dr (0..3)
  const int i0 = (int)blockIdx.x * 16;
  const int j0 = (int)blockIdx.y * 4;

  // Phase 1a: Direct cp.async of p8_T [384_c, np_j, np_i] for 16 i x 4 j into Ps [0..24576)
  F8* Ps = reinterpret_cast<F8*>(smem);
  unsigned char* XsOut = smem + 24576;
#pragma unroll
  for (int it = 0; it < 6; ++it) {
    int u = tid + it * NTH;
    int c = u >> 2, dr = u & 3;
    int jqLd = j0 + dr;
    bool ok = (jqLd < n) && (i0 < np);
    w9CpAsync16(Ps + w9PSw64_16(c, dr << 4),
                prodOut + (size_t)c * cs + (size_t)(ok ? jqLd : 0) * np + (ok ? i0 : 0), ok);
  }
  w9CpCommit();
  w9CpWait<0>();
  __syncthreads();

  // Phase 1b: centerNorm(p8_T) -> XsOut [24576..49152)
  {
    unsigned char* myXs = XsOut + wm * (16 * C);
    const int T64 = (np + 63) >> 6;
    float ps[12];      // (the product's scale in this tile: one kernel block lies in one)
    { const float* sp = prodScale + ((size_t)(j0 >> 6) * T64 + (i0 >> 6)) * C;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        const float4 u4 = __ldg(reinterpret_cast<const float4*>(sp + (lane + 32 * kk) * 4));
        ps[kk * 4 + 0] = u4.x; ps[kk * 4 + 1] = u4.y; ps[kk * 4 + 2] = u4.z; ps[kk * 4 + 3] = u4.w;
      }
    }
    for (int lr = wn; lr < 16; lr += WN) {
      int r = wm * 16 + lr;
      float v[12], s = 0.f;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c0 = (lane + 32 * kk) * 4;
        int rSw = r ^ (((c0 >> 2) & 3) << 4);
        const F8* base = Ps + (c0 << 6) + rSw;
        v[kk * 4 + 0] = float(base[0]) * ps[kk * 4 + 0];
        v[kk * 4 + 1] = float(base[64]) * ps[kk * 4 + 1];
        v[kk * 4 + 2] = float(base[128]) * ps[kk * 4 + 2];
        v[kk * 4 + 3] = float(base[192]) * ps[kk * 4 + 3];
        s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
      }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      float mean = s / C, q = 0.f;
#pragma unroll
      for (int k = 0; k < 12; ++k) { float d = v[k] - mean; q += d * d; }
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
      float inv = rsqrtf(q / C + epsOut);
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c = (lane + 32 * kk) * 4;
        float4 s4 = __ldg(reinterpret_cast<const float4*>(cnScale + c));
        float4 o4 = __ldg(reinterpret_cast<const float4*>(cnOffset + c));
        int kc = c >> 6, ck = c & 63;
        *reinterpret_cast<uint32_t*>(myXs + kc * 1024 + w9Sw64b(lr, ck)) = w9F4ToE4m3(
          ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN,
          ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN,
          ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN,
          ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN);
      }
    }
  }
  __syncthreads();

  auto Wst = [&](int s) { return smem + s * 8192; };
  const int wDstOff = w9Sw64b(tid >> 2, (tid & 3) << 4);
  const int aLoc = w9Sw64b(lane & 15, (lane >> 4) << 4);
  const int bn0 = wn * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int bBase = w9Sw64b(bn0, ((lane >> 3) & 1) << 4);

  {
    auto issueOutW = [&](int sIdx, int st) {
      unsigned char* dst = Wst(st) + wDstOff;
      const unsigned char* src = reinterpret_cast<const unsigned char*>(WpOut) + (size_t)sIdx * 8192 + tid * 16;
      w9CpAsync16(dst, src, true);
      w9CpAsync16(dst + 4096, src + 4096, true);
      w9CpCommit();
    };
    issueOutW(0, 0);
    issueOutW(1, 1);

    uint32_t accOut[24][2] = {};
    const unsigned char* myXsOut = XsOut + wm * (16 * C);
#pragma unroll
    for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        int sIdx = ch * 6 + kc, st = sIdx % 3;
        if (sIdx < 17) w9CpWait<1>();
        else           w9CpWait<0>();
        __syncthreads();
        if (sIdx + 2 < 18) issueOutW(sIdx + 2, (sIdx + 2) % 3);
        const unsigned char* Bs = Wst(st);
        uint32_t af0[4], af1[4];
        w9Ldsm4(af0, myXsOut + kc * 1024 + aLoc);
        w9Ldsm4(af1, myXsOut + kc * 1024 + (aLoc ^ 32));
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf0[4], bf1[4];
          w9Ldsm4(bf0, Bs + bBase + nj * 1024);
          w9Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
          w9Mma8h(accOut[ch * 8 + 2 * nj],     af0, bf0[0], bf0[1]);
          w9Mma8h(accOut[ch * 8 + 2 * nj + 1], af0, bf0[2], bf0[3]);
          w9Mma8h(accOut[ch * 8 + 2 * nj],     af1, bf1[0], bf1[1]);
          w9Mma8h(accOut[ch * 8 + 2 * nj + 1], af1, bf1[2], bf1[3]);
        }
      }
    }
      take(ovfTop, accOut);
    __syncthreads();

    half* Os = reinterpret_cast<half*>(smem);
    unsigned char* XsIn = smem + 24576;
    for (int halfB = 0; halfB < 2; ++halfB) {
      if (halfB == 1) __syncthreads();
      if ((wm >> 1) == halfB) {
        int rBaseH = (wm & 1) * 16;
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = ch * 128 + wn * 64 + j * 8 + tig * 2;
            *reinterpret_cast<uint32_t*>(Os + (rBaseH + g) * C + col)     = accOut[ch * 8 + j][0];
            *reinterpret_cast<uint32_t*>(Os + (rBaseH + g + 8) * C + col) = accOut[ch * 8 + j][1];
          }
        }
      }
      __syncthreads();
      for (int r = warp; r < 32; r += 8) {
        int rFull = halfB * 32 + r;
        int dr = rFull >> 4, di = rFull & 15;
        int iq = i0 + di, jq = j0 + dr;
        float v[12], s = 0.f, ss = 0.f;
        if (iq < n && jq < n) {
          size_t padRow = (size_t)iq * np + jq;
          size_t prRow  = (size_t)iq * n + jq;
          const F8* t2p = t2Out + padRow * C;
          const half* dp = Os + r * C;
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              uint32_t gq = *reinterpret_cast<const uint32_t*>(t2p + c);
              __nv_fp8x4_e4m3 g4; g4.__x = gq;
              float4 gf = float4(g4);
              __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
              float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
              pp[0] = __floats2bfloat162_rn(x0.x + (y0.x * alphaOut) * w9SigmH(gf.x), x0.y + (y0.y * alphaOut) * w9SigmH(gf.y));
              pp[1] = __floats2bfloat162_rn(x1.x + (y1.x * alphaOut) * w9SigmH(gf.z), x1.y + (y1.y * alphaOut) * w9SigmH(gf.w));
              *reinterpret_cast<uint2*>(dst + c) = pw;
              float2 r0f = __bfloat1622float2(pp[0]), r1f = __bfloat1622float2(pp[1]);
              v[kk * 4 + 0] = r0f.x; v[kk * 4 + 1] = r0f.y; v[kk * 4 + 2] = r1f.x; v[kk * 4 + 3] = r1f.y;
              s += r0f.x + r0f.y + r1f.x + r1f.y;
              ss += r0f.x * r0f.x + r0f.y * r0f.y + r1f.x * r1f.x + r1f.y * r1f.y;
            }
          } else {
            float* dst = pair + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              float4 pv = *reinterpret_cast<const float4*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              uint32_t gq = *reinterpret_cast<const uint32_t*>(t2p + c);
              __nv_fp8x4_e4m3 g4; g4.__x = gq;
              float4 gf = float4(g4);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
              pv.x += (y0.x * alphaOut) * w9SigmH(gf.x); pv.y += (y0.y * alphaOut) * w9SigmH(gf.y);
              pv.z += (y1.x * alphaOut) * w9SigmH(gf.z); pv.w += (y1.y * alphaOut) * w9SigmH(gf.w);
              *reinterpret_cast<float4*>(dst + c) = pv;
              v[kk * 4 + 0] = pv.x; v[kk * 4 + 1] = pv.y; v[kk * 4 + 2] = pv.z; v[kk * 4 + 3] = pv.w;
              s += pv.x + pv.y + pv.z + pv.w;
              ss += pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;
            }
          }
        } else {
#pragma unroll
          for (int k = 0; k < 12; ++k) v[k] = 0.f;
        }
        for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
        float mean = s / C, inv = rsqrtf(varNonNeg(ss / C - mean * mean) + 1e-5f);
        unsigned char* dstXs = XsIn + dr * (16 * C);
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          int c = (lane + 32 * kk) * 4;
          float4 s4 = __ldg(reinterpret_cast<const float4*>(inSc + c));
          float4 o4 = __ldg(reinterpret_cast<const float4*>(inOf + c));
          int kc = c >> 6, ck = c & 63;
          *reinterpret_cast<uint32_t*>(dstXs + kc * 1024 + w9Sw64b(di, ck)) = w9F4ToE4m3(
            ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN,
            ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN,
            ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN,
            ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN);
        }
      }
    }
  }
  __syncthreads();

  uint32_t xa[12][4];
  const unsigned char* myXsIn = smem + 24576 + wm * (16 * C);
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    w9Ldsm4(xa[2 * kc],     myXsIn + kc * 1024 + aLoc);
    w9Ldsm4(xa[2 * kc + 1], myXsIn + kc * 1024 + (aLoc ^ 32));
  }
  __syncthreads();

  auto issueInW = [&](int sIdx, int st) {
    unsigned char* dst = Wst(st) + wDstOff;
    const unsigned char* src = reinterpret_cast<const unsigned char*>(WpIn) + (size_t)sIdx * 8192 + tid * 16;
    w9CpAsync16(dst, src, true);
    w9CpAsync16(dst + 4096, src + 4096, true);
    w9CpCommit();
  };
  issueInW(0, 0);
  issueInW(1, 1);
  issueInW(2, 2);

  unsigned char* myEs = smem + 32768 + warp * 1024;
  const int jqW = j0 + wm;
  auto maskVal = [&](int iq) -> float {
    if (iq >= n || jqW >= n) return 0.f;
    return mask ? mask[(size_t)iq * n + jqW] : 1.f;
  };
  const float msk0 = maskVal(i0 + g);
  const float msk1 = maskVal(i0 + g + 8);

  for (int t = 0; t < 15; ++t) {
    uint32_t acc[8][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      int sIdx = t * 6 + kc, st = sIdx & 3, rem = 89 - sIdx;
      if (rem >= 2)      w9CpWait<2>();
      else if (rem == 1) w9CpWait<1>();
      else               w9CpWait<0>();
      __syncthreads();
      if (sIdx + 3 < 90) issueInW(sIdx + 3, (sIdx + 3) & 3);
      const unsigned char* Bs = Wst(st);
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        uint32_t bf0[4], bf1[4];
        w9Ldsm4(bf0, Bs + bBase + nj * 1024);
        w9Ldsm4(bf1, Bs + (bBase ^ 32) + nj * 1024);
        w9Mma8h(acc[2 * nj],     xa[2 * kc],     bf0[0], bf0[1]);
        w9Mma8h(acc[2 * nj + 1], xa[2 * kc],     bf0[2], bf0[3]);
        w9Mma8h(acc[2 * nj],     xa[2 * kc + 1], bf1[0], bf1[1]);
        w9Mma8h(acc[2 * nj + 1], xa[2 * kc + 1], bf1[2], bf1[3]);
      }
    }
      take(ovfTop, acc);
    if (t < 12) {
      F8* Tw = reinterpret_cast<F8*>(myEs);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int chl = j * 4 + tig;
        float2 p0 = __half22float2(w9AsH2(acc[j][0])),     p1 = __half22float2(w9AsH2(acc[j][1]));
        float2 q0 = __half22float2(w9AsH2(acc[j + 4][0])), q1 = __half22float2(w9AsH2(acc[j + 4][1]));
        Tw[chl * 16 + g]            = F8((p0.x * alphaIn) * w9SigmH(q0.x * alphaIn) * msk0);
        Tw[chl * 16 + g + 8]        = F8((p1.x * alphaIn) * w9SigmH(q1.x * alphaIn) * msk1);
        Tw[(16 + chl) * 16 + g]     = F8((p0.y * alphaIn) * w9SigmH(q0.y * alphaIn) * msk0);
        Tw[(16 + chl) * 16 + g + 8] = F8((p1.y * alphaIn) * w9SigmH(q1.y * alphaIn) * msk1);
      }
      __syncwarp();
      if (jqW < np && i0 < np) {
        if (lane < 16) {
          size_t off = (size_t)(t * 32 + wn * 16 + lane) * cs + (size_t)jqW * np + i0;
          w9Store16<CS>(aIn + off, *reinterpret_cast<const uint4*>(Tw + lane * 16));
        } else {
          size_t off = (size_t)(t * 32 + wn * 16 + (lane - 16)) * cs + (size_t)jqW * np + i0;
          w9Store16<CS>(bIn + off, *reinterpret_cast<const uint4*>(Tw + lane * 16));
        }
      }
      __syncwarp();
    } else {
      F8* myOs = reinterpret_cast<F8*>(myEs);
      const int cBase = (t - 12) * 128 + wn * 64;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        float2 f0 = __half22float2(w9AsH2(acc[j][0])), f1 = __half22float2(w9AsH2(acc[j][1]));
        *reinterpret_cast<unsigned short*>(myOs + g * 64 + col)       = w9F2ToE4m3(f0.x * alphaIn, f0.y * alphaIn);
        *reinterpret_cast<unsigned short*>(myOs + (g + 8) * 64 + col) = w9F2ToE4m3(f1.x * alphaIn, f1.y * alphaIn);
      }
      __syncwarp();
      if (jqW < np) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
          int idx = it * 32 + lane, lr = idx >> 2, c16 = (idx & 3) << 4;
          int iq = i0 + lr;
          if (iq < np)
            w9Store16<CS>(t2In + ((size_t)iq * np + jqW) * C + cBase + c16, *reinterpret_cast<const uint4*>(myOs + lr * 64 + c16));
        }
      }
      __syncwarp();
    }
  }
  report(ovfTop, ovf);
#endif
}

// ============================================================================
//   Fast iq>=n zero-exit, 100% coalesced pair load, xa kc=0..2 preloaded (-50% Xs ldmatrix), 128B coalesced a/b stores!
// ============================================================================
template <class PT, bool TR, bool CS = true>
__global__ void __launch_bounds__(512, 1)
triInFused8_1x128_384K(const float* __restrict__ pair, const float* __restrict__ mask,
                       const float* __restrict__ sc, const float* __restrict__ of,
                       const F8* __restrict__ Wp, F8* __restrict__ a, F8* __restrict__ b, F8* __restrict__ t2,
                       int n, int np, size_t cs, float alpha, const F8* __restrict__ preXn8, unsigned* ovf) {
#if ADA384_DEV_ARCH
  uint32_t ovfTop = 0u;
  constexpr int C = 384;
  extern __shared__ __align__(16) unsigned char smem[];  // 98304 B (96 KB)
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int j0 = (int)blockIdx.x * 128;
  const int iq = (int)blockIdx.y;

  // Padding rows (iq >= n): zero a & b with 128B full cache-line stores and exit immediately!
  if (iq >= n) {
    int seg = tid & 7, cStart = tid >> 3;  // 8*16B=128B, 64 ch/iter x 6 = 384 ch
    int jq = j0 + (seg << 4);
    if (jq < np) {
      uint4 z = make_uint4(0, 0, 0, 0);
      size_t iOff = (size_t)iq * (size_t)np + (size_t)jq;
#pragma unroll
      for (int it = 0; it < 6; ++it) {
        size_t off = (size_t)(it * 64 + cStart) * cs + iOff;
        w9Store16<CS>(a + off, z);
        w9Store16<CS>(b + off, z);
      }
    }
    return;
  }

  // Phase 1: LayerNorm (or preXn8) -> Xs [0..49152) (6 kc x 8192 B)
  if (!TR && preXn8) {
    for (int r = warp; r < 128; r += 16) {
      int jq = j0 + r;
      bool real = (jq < n);
      const F8* src = real ? (preXn8 + ((size_t)iq * (size_t)n + (size_t)jq) * C) : nullptr;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c = (lane + 32 * kk) * 4;
        int kc = c >> 6, ck = c & 63;
        uint32_t pack = real ? *reinterpret_cast<const uint32_t*>(src + c) : 0u;
        *reinterpret_cast<uint32_t*>(smem + kc * 8192 + w9Sw64b(r, ck)) = pack;
      }
    }
  } else {
    float sc0[12], of0[12];
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      int c = (lane + 32 * kk) * 4;
      float4 s4 = __ldg(reinterpret_cast<const float4*>(sc + c));
      float4 o4 = __ldg(reinterpret_cast<const float4*>(of + c));
      sc0[kk * 4 + 0] = s4.x; sc0[kk * 4 + 1] = s4.y; sc0[kk * 4 + 2] = s4.z; sc0[kk * 4 + 3] = s4.w;
      of0[kk * 4 + 0] = o4.x; of0[kk * 4 + 1] = o4.y; of0[kk * 4 + 2] = o4.z; of0[kk * 4 + 3] = o4.w;
    }
    for (int r = warp; r < 128; r += 16) {
      int jq = j0 + r;
      float v[12], s = 0.f, ss = 0.f;
      if (jq < n) {
        size_t pr = TR ? ((size_t)jq * (size_t)n + (size_t)iq) : ((size_t)iq * (size_t)n + (size_t)jq);
        const PT* xp = reinterpret_cast<const PT*>(pair) + pr * C;
#pragma unroll
        for (int kk = 0; kk < 3; ++kk) {
          w9LdPair4(xp + (lane + 32 * kk) * 4, v[kk * 4 + 0], v[kk * 4 + 1], v[kk * 4 + 2], v[kk * 4 + 3]);
          s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
          ss += v[kk * 4 + 0] * v[kk * 4 + 0] + v[kk * 4 + 1] * v[kk * 4 + 1] + v[kk * 4 + 2] * v[kk * 4 + 2] + v[kk * 4 + 3] * v[kk * 4 + 3];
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
        int kc = c >> 6, ck = c & 63;
        *reinterpret_cast<uint32_t*>(smem + kc * 8192 + w9Sw64b(r, ck)) = w9F4ToE4m3(
          ((v[kk * 4 + 0] - mean) * inv * sc0[kk * 4 + 0] + of0[kk * 4 + 0]) * XN,
          ((v[kk * 4 + 1] - mean) * inv * sc0[kk * 4 + 1] + of0[kk * 4 + 1]) * XN,
          ((v[kk * 4 + 2] - mean) * inv * sc0[kk * 4 + 2] + of0[kk * 4 + 2]) * XN,
          ((v[kk * 4 + 3] - mean) * inv * sc0[kk * 4 + 3] + of0[kk * 4 + 3]) * XN);
      }
    }
  }
  __syncthreads();

  // Phase 2: 16-warp (tSub=2, wm4=4, wn2=2) BN=256 (48 GEMM barriers vs 90!) + xa kc=0..2 preloaded!
  {
    const int tSub = warp >> 3;        // 0..1
    const int wm4  = (warp & 7) >> 1;  // 0..3
    const int wn2  = warp & 1;         // 0..1
    const int aLoc4 = (wm4 * 32) * 64 + w9Sw64b(lane & 15, (lane >> 4) << 4);
    uint32_t xa[2][6][4];  // Preload Xs kc=0..2 (48 regs), freeing smem[0..24576) while kc=3..5 stay in [24576..49152)!
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
      for (int kc = 0; kc < 3; ++kc) {
        w9Ldsm4(xa[mi][2 * kc],     smem + kc * 8192 + aLoc4 + mi * 1024);
        w9Ldsm4(xa[mi][2 * kc + 1], smem + kc * 8192 + (aLoc4 ^ 32) + mi * 1024);
      }
    }
    __syncthreads();

    const int wOff0 = w9Sw64b(tid >> 2, (tid & 3) << 4);
    auto Wst16 = [&](int s) { return smem + 49152 + s * 16384; };
    auto issuePairW16 = [&](int pIdx, int st) {
      unsigned char* dst = Wst16(st);
      if (pIdx < 42) {
        int tpI = pIdx / 6, kcI = pIdx - tpI * 6;
        const unsigned char* src0 = reinterpret_cast<const unsigned char*>(Wp) + (size_t)((2 * tpI) * 6 + kcI) * 8192 + tid * 16;
        w9CpAsync16(dst + wOff0,        src0,         true);
        w9CpAsync16(dst + 8192 + wOff0, src0 + 49152, true);
      } else {
        const unsigned char* src0 = reinterpret_cast<const unsigned char*>(Wp) + (size_t)(84 + (pIdx - 42)) * 8192 + tid * 16;
        w9CpAsync16(dst + wOff0, src0, true);
      }
      w9CpCommit();
    };
    issuePairW16(0, 0);
    issuePairW16(1, 1);

    auto maskVal = [&](int jq) -> float {
      if (jq >= n) return 0.f;
      if (!mask) return 1.f;
      size_t pr = TR ? ((size_t)jq * (size_t)n + (size_t)iq) : ((size_t)iq * (size_t)n + (size_t)jq);
      return mask[pr];
    };
    float msk[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      int jBase = j0 + wm4 * 32 + mi * 16 + g;
      msk[mi][0] = maskVal(jBase);
      msk[mi][1] = maskVal(jBase + 8);
    }

    const int bn2 = wn2 * 64 + (lane & 7) + ((lane >> 4) << 3);
    const int bBase2 = w9Sw64b(bn2, ((lane >> 3) & 1) << 4);
    const int bBase0 = w9Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
    const __half2 alphaH2 = __float2half2_rn(alpha);

#pragma unroll 1
    for (int tp = 0; tp < 7; ++tp) {
      uint32_t acc[2][8][2] = {};
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        int pIdx = tp * 6 + kc, st = pIdx % 3;
        w9CpWait<1>();
        __syncthreads();
        issuePairW16(pIdx + 2, (pIdx + 2) % 3);
        const unsigned char* Bs = Wst16(st) + tSub * 8192;
        if (kc < 3) {
#pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            uint32_t bf[4];
            w9Ldsm4(bf, Bs + bBase2 + nj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc[mi][2 * nj],     xa[mi][2 * kc], bf[0], bf[1]);
              w9Mma8h(acc[mi][2 * nj + 1], xa[mi][2 * kc], bf[2], bf[3]);
            }
            w9Ldsm4(bf, Bs + (bBase2 ^ 32) + nj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc[mi][2 * nj],     xa[mi][2 * kc + 1], bf[0], bf[1]);
              w9Mma8h(acc[mi][2 * nj + 1], xa[mi][2 * kc + 1], bf[2], bf[3]);
            }
          }
        } else {
          uint32_t af0[2][4], af1[2][4];
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Ldsm4(af0[mi], smem + kc * 8192 + aLoc4 + mi * 1024);
            w9Ldsm4(af1[mi], smem + kc * 8192 + (aLoc4 ^ 32) + mi * 1024);
          }
#pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            uint32_t bf[4];
            w9Ldsm4(bf, Bs + bBase2 + nj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc[mi][2 * nj],     af0[mi], bf[0], bf[1]);
              w9Mma8h(acc[mi][2 * nj + 1], af0[mi], bf[2], bf[3]);
            }
            w9Ldsm4(bf, Bs + (bBase2 ^ 32) + nj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc[mi][2 * nj],     af1[mi], bf[0], bf[1]);
              w9Mma8h(acc[mi][2 * nj + 1], af1[mi], bf[2], bf[3]);
            }
          }
        }
      }
      take(ovfTop, acc);
      if (tp < 6) {
        F8* Es = reinterpret_cast<F8*>(smem);  // [128 arr: 64 a + 64 b][128 jq] = 16 KB at smem[0..16384)
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          int sub16 = wm4 * 2 + mi;  // 0..7
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int chl = j * 4 + tig;
            int arrA = tSub * 32 + wn2 * 16 + chl;
            int arrB = 64 + arrA;
            float2 p0 = __half22float2(w9AsH2(acc[mi][j][0])),     p1 = __half22float2(w9AsH2(acc[mi][j][1]));
            float2 q0 = __half22float2(w9AsH2(acc[mi][j + 4][0])), q1 = __half22float2(w9AsH2(acc[mi][j + 4][1]));
            int offA = arrA * 128 + ((sub16 ^ (arrA & 7)) << 4);
            int offB = arrB * 128 + ((sub16 ^ (arrB & 7)) << 4);
            Es[offA + g]     = F8((p0.x * alpha) * w9SigmH(q0.x * alpha) * msk[mi][0]);
            Es[offA + g + 8] = F8((p1.x * alpha) * w9SigmH(q1.x * alpha) * msk[mi][1]);
            Es[offB + g]     = F8((p0.y * alpha) * w9SigmH(q0.y * alpha) * msk[mi][0]);
            Es[offB + g + 8] = F8((p1.y * alpha) * w9SigmH(q1.y * alpha) * msk[mi][1]);
          }
        }
        __syncthreads();
        int seg = tid & 7, g64 = tid >> 3;
        int jq = j0 + (seg << 4);
        if (jq < np) {
          size_t off = (size_t)(tp * 64 + g64) * cs + (size_t)iq * (size_t)np + (size_t)jq;
          w9Store16<CS>(a + off, *reinterpret_cast<const uint4*>(Es + g64 * 128 + ((seg ^ (g64 & 7)) << 4)));
          w9Store16<CS>(b + off, *reinterpret_cast<const uint4*>(Es + (64 + g64) * 128 + ((seg ^ ((64 + g64) & 7)) << 4)));
        }
      } else {
        F8* myOs = reinterpret_cast<F8*>(smem + warp * 1024);
        const int cBase = tSub * 128 + wn2 * 64;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = j * 8 + tig * 2;
            *reinterpret_cast<unsigned short*>(myOs + g * 64 + col)       = w9ScalePackE4m3x2(acc[mi][j][0], alphaH2);
            *reinterpret_cast<unsigned short*>(myOs + (g + 8) * 64 + col) = w9ScalePackE4m3x2(acc[mi][j][1], alphaH2);
          }
          __syncwarp();
#pragma unroll
          for (int it = 0; it < 2; ++it) {
            int idx = it * 32 + lane, lr = idx >> 2, c16 = (idx & 3) << 4;
            int jq = j0 + wm4 * 32 + mi * 16 + lr;
            if (jq < np) {
              size_t dstRow = TR ? ((size_t)jq * (size_t)np + (size_t)iq) : ((size_t)iq * (size_t)np + (size_t)jq);
              w9Store16<CS>(t2 + dstRow * C + cBase + c16, *reinterpret_cast<const uint4*>(myOs + lr * 64 + c16));
            }
          }
          __syncwarp();
        }
      }
    }

    // Tile t = 14 -> t2 cols 256..383
    {
      const int wn4 = tSub * 2 + wn2;  // 0..3
      uint32_t acc14[2][4][2] = {};
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        int pIdx = 42 + kc, st = pIdx % 3;
        if (pIdx < 47) w9CpWait<1>();
        else           w9CpWait<0>();
        __syncthreads();
        if (pIdx + 2 < 48) issuePairW16(pIdx + 2, (pIdx + 2) % 3);
        const unsigned char* Bs = Wst16(st);
        if (kc < 3) {
#pragma unroll
          for (int nj = 0; nj < 2; ++nj) {
            int gnj = wn4 * 2 + nj;
            uint32_t bf[4];
            w9Ldsm4(bf, Bs + bBase0 + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc14[mi][2 * nj],     xa[mi][2 * kc], bf[0], bf[1]);
              w9Mma8h(acc14[mi][2 * nj + 1], xa[mi][2 * kc], bf[2], bf[3]);
            }
            w9Ldsm4(bf, Bs + (bBase0 ^ 32) + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc14[mi][2 * nj],     xa[mi][2 * kc + 1], bf[0], bf[1]);
              w9Mma8h(acc14[mi][2 * nj + 1], xa[mi][2 * kc + 1], bf[2], bf[3]);
            }
          }
        } else {
          uint32_t af0[2][4], af1[2][4];
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Ldsm4(af0[mi], smem + kc * 8192 + aLoc4 + mi * 1024);
            w9Ldsm4(af1[mi], smem + kc * 8192 + (aLoc4 ^ 32) + mi * 1024);
          }
#pragma unroll
          for (int nj = 0; nj < 2; ++nj) {
            int gnj = wn4 * 2 + nj;
            uint32_t bf[4];
            w9Ldsm4(bf, Bs + bBase0 + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc14[mi][2 * nj],     af0[mi], bf[0], bf[1]);
              w9Mma8h(acc14[mi][2 * nj + 1], af0[mi], bf[2], bf[3]);
            }
            w9Ldsm4(bf, Bs + (bBase0 ^ 32) + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc14[mi][2 * nj],     af1[mi], bf[0], bf[1]);
              w9Mma8h(acc14[mi][2 * nj + 1], af1[mi], bf[2], bf[3]);
            }
          }
        }
      }
      take(ovfTop, acc14);
      F8* myOs = reinterpret_cast<F8*>(smem + warp * 1024);
      const int cBase = 256 + wn4 * 32;
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          int col = j * 8 + tig * 2;
          *reinterpret_cast<unsigned short*>(myOs + g * 32 + col)       = w9ScalePackE4m3x2(acc14[mi][j][0], alphaH2);
          *reinterpret_cast<unsigned short*>(myOs + (g + 8) * 32 + col) = w9ScalePackE4m3x2(acc14[mi][j][1], alphaH2);
        }
        __syncwarp();
        int lr = lane >> 1, c16 = (lane & 1) << 4;
        int jq = j0 + wm4 * 32 + mi * 16 + lr;
        if (jq < np) {
          size_t dstRow = TR ? ((size_t)jq * (size_t)np + (size_t)iq) : ((size_t)iq * (size_t)np + (size_t)jq);
          w9Store16<CS>(t2 + dstRow * C + cBase + c16, *reinterpret_cast<const uint4*>(myOs + lr * 32 + c16));
        }
        __syncwarp();
      }
    }
  }
  report(ovfTop, ovf);
#endif
}

// ============================================================================
//   Single-pass 128B prodOut load + 16-warp 2x24KB WpOut + 16-warp (tSub=2, wm4=4, wn2=2) WpIn + 128B coalesced aIn/bIn!
// ============================================================================
template <class PT, bool CS = true, bool T2OUT_U4 = false, bool T2IN_U4 = false>
__global__ void __launch_bounds__(512, 1)
triOutInFused8_128x1_384K(const F8* __restrict__ prodOut, const float* __restrict__ prodScale, const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
                          const F8* __restrict__ WpOut, const F8* __restrict__ t2Out, float* __restrict__ pair,
                          const float* __restrict__ mask, const float* __restrict__ inSc, const float* __restrict__ inOf,
                          const F8* __restrict__ WpIn, F8* __restrict__ aIn, F8* __restrict__ bIn, F8* __restrict__ t2In,
                          int n, int np, size_t cs, float alphaOut, float epsOut, float alphaIn, unsigned* ovf) {
#if ADA384_DEV_ARCH
  uint32_t ovfTop = 0u;
  constexpr int C = 384, NTH = 512;
  constexpr int OS_STRIDE = 392;
  extern __shared__ __align__(16) unsigned char smem[];  // 100352 B
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int i0 = (int)blockIdx.x * 128;
  const int jq = (int)blockIdx.y;

  // Padding cols (jq >= n): zero aIn & bIn with 128B full cache-line stores and return!
  if (jq >= n) {
    int seg = tid & 7;      // 0..7 -> 8 * 16B = 128B full cache line!
    int cStart = tid >> 3;  // 0..63 -> 64 ch/iter x 6 = 384 channels!
    int iq = i0 + (seg << 4);
    if (iq < np) {
      uint4 z = make_uint4(0, 0, 0, 0);
      size_t jOff = (size_t)jq * np + iq;
#pragma unroll
      for (int it = 0; it < 6; ++it) {
        size_t off = (size_t)(it * 64 + cStart) * cs + jOff;
        w9Store16<CS>(aIn + off, z);
        w9Store16<CS>(bIn + off, z);
      }
    }
    return;
  }

  // Phase 1a + 1b: Single-pass 128B coalesced prodOut [384, jq, i0..i0+127] -> Ps [49152..98304) -> centerNorm -> Xs [0..49152)
  {
    F8* Ps = reinterpret_cast<F8*>(smem + 49152);
#pragma unroll
    for (int it = 0; it < 6; ++it) {
      int u = tid + it * NTH;  // 0..3071
      int c = u >> 3, dc16 = (u & 7) << 4;
      int iq = i0 + dc16;
      bool ok = (iq < np);
      w9CpAsync16(Ps + w9PSw128_16(c, dc16),
                  prodOut + (size_t)c * cs + (size_t)jq * np + (ok ? iq : 0), ok);
    }
    w9CpCommit();
    float cs0[12], co0[12];
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      int c = (lane + 32 * kk) * 4;
      float4 s4 = __ldg(reinterpret_cast<const float4*>(cnScale + c));
      float4 o4 = __ldg(reinterpret_cast<const float4*>(cnOffset + c));
      cs0[kk * 4 + 0] = s4.x; cs0[kk * 4 + 1] = s4.y; cs0[kk * 4 + 2] = s4.z; cs0[kk * 4 + 3] = s4.w;
      co0[kk * 4 + 0] = o4.x; co0[kk * 4 + 1] = o4.y; co0[kk * 4 + 2] = o4.z; co0[kk * 4 + 3] = o4.w;
    }
    w9CpWait<0>();
    __syncthreads();
    const int T64 = (np + 63) >> 6;
    float ps[12];
    for (int di = warp; di < 128; di += 16) {
      if (di == warp || di == warp + 64) {      // (the product's scale in this tile of 64)
      const float* sp = prodScale + ((size_t)(jq >> 6) * T64 + min((i0 + di) >> 6, T64 - 1)) * C;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        const float4 u4 = __ldg(reinterpret_cast<const float4*>(sp + (lane + 32 * kk) * 4));
        ps[kk * 4 + 0] = u4.x; ps[kk * 4 + 1] = u4.y; ps[kk * 4 + 2] = u4.z; ps[kk * 4 + 3] = u4.w;
      }
      }
      float v[12], s = 0.f;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c0 = (lane + 32 * kk) * 4;
        int rSw = di ^ (((c0 >> 2) & 7) << 4);
        const F8* base = Ps + (c0 << 7) + rSw;
        v[kk * 4 + 0] = float(base[0]) * ps[kk * 4 + 0];
        v[kk * 4 + 1] = float(base[128]) * ps[kk * 4 + 1];
        v[kk * 4 + 2] = float(base[256]) * ps[kk * 4 + 2];
        v[kk * 4 + 3] = float(base[384]) * ps[kk * 4 + 3];
        s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
      }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      float mean = s / C, q = 0.f;
#pragma unroll
      for (int k = 0; k < 12; ++k) { float d = v[k] - mean; q += d * d; }
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
      float inv = rsqrtf(q / C + epsOut);
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c = (lane + 32 * kk) * 4;
        int kc = c >> 6, ck = c & 63;
        *reinterpret_cast<uint32_t*>(smem + kc * 8192 + w9Sw64b(di, ck)) = w9F4ToE4m3(
          ((v[kk * 4 + 0] - mean) * inv * cs0[kk * 4 + 0] + co0[kk * 4 + 0]) * XN,
          ((v[kk * 4 + 1] - mean) * inv * cs0[kk * 4 + 1] + co0[kk * 4 + 1]) * XN,
          ((v[kk * 4 + 2] - mean) * inv * cs0[kk * 4 + 2] + co0[kk * 4 + 2]) * XN,
          ((v[kk * 4 + 3] - mean) * inv * cs0[kk * 4 + 3] + co0[kk * 4 + 3]) * XN);
      }
    }
  }
  __syncthreads();

  const int wOff0 = w9Sw64b(tid >> 2, (tid & 3) << 4);
  const int bn0 = (lane & 7) + ((lane >> 4) << 3);
  const int bBase0 = w9Sw64b(bn0, ((lane >> 3) & 1) << 4);

  // Phase 1c + 1d -> 2a scoped: WpOut -> 2-half Os -> t2Out gate + pair RMW + inSc/inOf LN -> Xs [0..49152)
  {
    const int wm8 = warp >> 1, wn2 = warp & 1;  // WM=8 (16 rows/wm8), WN=2 (64 cols/wn2 per ch)
    const int aBase8 = w9Sw64b(wm8 * 16 + (lane & 15), (lane >> 4) << 4);
    auto Wst24_3 = [&](int b) { return (b == 0) ? (smem + 49152) : ((b == 1) ? (smem + 73728) : smem); };
    auto issueWo3 = [&](int kc_, int b) {
      unsigned char* dst = Wst24_3(b);
      const unsigned char* base = reinterpret_cast<const unsigned char*>(WpOut) + (size_t)kc_ * 8192 + tid * 16;
      w9CpAsync16(dst + wOff0,         base,             true);
      w9CpAsync16(dst + 8192 + wOff0,  base + 6 * 8192,  true);
      w9CpAsync16(dst + 16384 + wOff0, base + 12 * 8192, true);
      w9CpCommit();
    };
    issueWo3(0, 0);
    issueWo3(1, 1);
    uint32_t xa0[3][2][4];
#pragma unroll
    for (int kc = 0; kc < 3; ++kc) {
      w9Ldsm4(xa0[kc][0], smem + kc * 8192 + aBase8);
      w9Ldsm4(xa0[kc][1], smem + kc * 8192 + (aBase8 ^ 32));
    }
    __syncthreads();
    issueWo3(2, 2);

    uint32_t accOut[24][2] = {};
    auto runWoStepReg = [&](const uint32_t (&a0)[4], const uint32_t (&a1)[4], const unsigned char* Bs3) {
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        const unsigned char* Bs = Bs3 + ch * 8192;
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          int gnj = wn2 * 4 + nj;
          uint32_t bf[4];
          w9Ldsm4(bf, Bs + bBase0 + gnj * 1024);
          w9Mma8h(accOut[ch * 8 + 2 * nj],     a0, bf[0], bf[1]);
          w9Mma8h(accOut[ch * 8 + 2 * nj + 1], a0, bf[2], bf[3]);
          w9Ldsm4(bf, Bs + (bBase0 ^ 32) + gnj * 1024);
          w9Mma8h(accOut[ch * 8 + 2 * nj],     a1, bf[0], bf[1]);
          w9Mma8h(accOut[ch * 8 + 2 * nj + 1], a1, bf[2], bf[3]);
        }
      }
    };
    auto runWoStepSmem = [&](const unsigned char* As, const unsigned char* Bs3) {
      uint32_t af[4];
      w9Ldsm4(af, As + aBase8);
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        const unsigned char* Bs = Bs3 + ch * 8192;
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          int gnj = wn2 * 4 + nj;
          uint32_t bf[4];
          w9Ldsm4(bf, Bs + bBase0 + gnj * 1024);
          w9Mma8h(accOut[ch * 8 + 2 * nj],     af, bf[0], bf[1]);
          w9Mma8h(accOut[ch * 8 + 2 * nj + 1], af, bf[2], bf[3]);
        }
      }
      w9Ldsm4(af, As + (aBase8 ^ 32));
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        const unsigned char* Bs = Bs3 + ch * 8192;
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          int gnj = wn2 * 4 + nj;
          uint32_t bf[4];
          w9Ldsm4(bf, Bs + (bBase0 ^ 32) + gnj * 1024);
          w9Mma8h(accOut[ch * 8 + 2 * nj],     af, bf[0], bf[1]);
          w9Mma8h(accOut[ch * 8 + 2 * nj + 1], af, bf[2], bf[3]);
        }
      }
    };
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      if (kc == 0)     w9CpWait<2>();
      else if (kc < 5) w9CpWait<1>();
      else             w9CpWait<0>();
      __syncthreads();
      if (kc >= 1 && kc + 2 < 6) issueWo3(kc + 2, (kc + 2) % 3);
      const unsigned char* Bs3 = Wst24_3(kc % 3);
      if (kc == 0)      runWoStepReg(xa0[0][0], xa0[0][1], Bs3);
      else if (kc == 1) runWoStepReg(xa0[1][0], xa0[1][1], Bs3);
      else if (kc == 2) runWoStepReg(xa0[2][0], xa0[2][1], Bs3);
      else              runWoStepSmem(smem + kc * 8192, Bs3);
    }
      take(ovfTop, accOut);
    __syncthreads();

    half* Os = reinterpret_cast<half*>(smem + 49152);  // 64 rows x OS_STRIDE half
#pragma unroll 1
    for (int halfB = 0; halfB < 2; ++halfB) {
      if (halfB == 1) __syncthreads();
      if ((wm8 >> 2) == halfB) {
        int rBaseH = (wm8 & 3) * 16;
#pragma unroll
        for (int ch = 0; ch < 3; ++ch) {
#pragma unroll
          for (int j = 0; j < 8; ++j) {
            int col = ch * 128 + wn2 * 64 + j * 8 + tig * 2;
            *reinterpret_cast<uint32_t*>(Os + (rBaseH + g) * OS_STRIDE + col)     = accOut[ch * 8 + j][0];
            *reinterpret_cast<uint32_t*>(Os + (rBaseH + g + 8) * OS_STRIDE + col) = accOut[ch * 8 + j][1];
          }
        }
      }
      __syncthreads();
      for (int r = warp; r < 64; r += 16) {
        int rFull = halfB * 64 + r;
        int iq = i0 + rFull;
        float v[12], s = 0.f, ss = 0.f;
        if (iq < n) {
          size_t padRow = (size_t)iq * np + jq;
          size_t prRow  = (size_t)iq * n + jq;
          const F8* t2p = t2Out + padRow * (T2OUT_U4 ? 192 : C);
          const half* dp = Os + r * OS_STRIDE;
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
              float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
              if constexpr (T2OUT_U4) {
                uint16_t gq16 = __ldg(reinterpret_cast<const uint16_t*>(t2p + (c >> 1)));
                const float scU4 = alphaOut * (1.f / 15.f);
                pp[0] = __floats2bfloat162_rn(x0.x + y0.x * (scU4 * (float)(gq16 & 0xFu)),
                                              x0.y + y0.y * (scU4 * (float)((gq16 >> 4) & 0xFu)));
                pp[1] = __floats2bfloat162_rn(x1.x + y1.x * (scU4 * (float)((gq16 >> 8) & 0xFu)),
                                              x1.y + y1.y * (scU4 * (float)(gq16 >> 12)));
              } else {
                uint32_t gq = *reinterpret_cast<const uint32_t*>(t2p + c);
                __nv_fp8x4_e4m3 g4; g4.__x = gq;
                float4 gf = float4(g4);
                pp[0] = __floats2bfloat162_rn(x0.x + (y0.x * alphaOut) * w9SigmH(gf.x), x0.y + (y0.y * alphaOut) * w9SigmH(gf.y));
                pp[1] = __floats2bfloat162_rn(x1.x + (y1.x * alphaOut) * w9SigmH(gf.z), x1.y + (y1.y * alphaOut) * w9SigmH(gf.w));
              }
              *reinterpret_cast<uint2*>(dst + c) = pw;
              float2 r0 = __bfloat1622float2(pp[0]), r1 = __bfloat1622float2(pp[1]);
              v[kk * 4 + 0] = r0.x; v[kk * 4 + 1] = r0.y; v[kk * 4 + 2] = r1.x; v[kk * 4 + 3] = r1.y;
              s += r0.x + r0.y + r1.x + r1.y;
              ss += r0.x * r0.x + r0.y * r0.y + r1.x * r1.x + r1.y * r1.y;
            }
          } else {
            float* dst = pair + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              float4 pv = *reinterpret_cast<const float4*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
              if constexpr (T2OUT_U4) {
                uint16_t gq16 = __ldg(reinterpret_cast<const uint16_t*>(t2p + (c >> 1)));
                const float scU4 = alphaOut * (1.f / 15.f);
                pv.x += y0.x * (scU4 * (float)(gq16 & 0xFu));
                pv.y += y0.y * (scU4 * (float)((gq16 >> 4) & 0xFu));
                pv.z += y1.x * (scU4 * (float)((gq16 >> 8) & 0xFu));
                pv.w += y1.y * (scU4 * (float)(gq16 >> 12));
              } else {
                uint32_t gq = *reinterpret_cast<const uint32_t*>(t2p + c);
                __nv_fp8x4_e4m3 g4; g4.__x = gq;
                float4 gf = float4(g4);
                pv.x += (y0.x * alphaOut) * w9SigmH(gf.x); pv.y += (y0.y * alphaOut) * w9SigmH(gf.y);
                pv.z += (y1.x * alphaOut) * w9SigmH(gf.z); pv.w += (y1.y * alphaOut) * w9SigmH(gf.w);
              }
              *reinterpret_cast<float4*>(dst + c) = pv;
              v[kk * 4 + 0] = pv.x; v[kk * 4 + 1] = pv.y; v[kk * 4 + 2] = pv.z; v[kk * 4 + 3] = pv.w;
              s += pv.x + pv.y + pv.z + pv.w;
              ss += pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;
            }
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
          float4 s4 = __ldg(reinterpret_cast<const float4*>(inSc + c));
          float4 o4 = __ldg(reinterpret_cast<const float4*>(inOf + c));
          int kc = c >> 6, ck = c & 63;
          *reinterpret_cast<uint32_t*>(smem + kc * 8192 + w9Sw64b(rFull, ck)) = w9F4ToE4m3(
            ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN,
            ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN,
            ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN,
            ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN);
        }
      }
    }
  }
  __syncthreads();

  // Phase 2b: 16-warp (tSub=2, wm4=4, wn2=2) WpIn GEMM -> 128B coalesced aIn/bIn + 2-op t2In!
  {
    const int tSub = warp >> 3;        // 0..1
    const int wm4  = (warp & 7) >> 1;  // 0..3
    const int wn2  = warp & 1;         // 0..1
    const int aLoc4 = (wm4 * 32) * 64 + w9Sw64b(lane & 15, (lane >> 4) << 4);
    uint32_t xa[2][4][4];  // Preload Xs kc=0..1 (32 regs), freeing smem[0..16384)!
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
      for (int kc = 0; kc < 2; ++kc) {
        w9Ldsm4(xa[mi][2 * kc],     smem + kc * 8192 + aLoc4 + mi * 1024);
        w9Ldsm4(xa[mi][2 * kc + 1], smem + kc * 8192 + (aLoc4 ^ 32) + mi * 1024);
      }
    }
    __syncthreads();

    auto maskVal = [&](int iq) -> float {
      if (iq >= n) return 0.f;
      return mask ? mask[(size_t)iq * n + jq] : 1.f;
    };
    float msk[2][2];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      int iBase = i0 + wm4 * 32 + mi * 16 + g;
      msk[mi][0] = maskVal(iBase);
      msk[mi][1] = maskVal(iBase + 8);
    }

    const int bn2 = wn2 * 64 + (lane & 7) + ((lane >> 4) << 3);
    const int bBase2 = w9Sw64b(bn2, ((lane >> 3) & 1) << 4);
    const __half2 alphaInH2 = __float2half2_rn(alphaIn);

    auto Wst16 = [&](int s) { return smem + 49152 + s * 16384; };  // [49152..98304): 3-stage x 16 KB
    auto issuePairW16 = [&](int tpI, int kcI, int st) {
      unsigned char* dst = Wst16(st);
      if (tpI < 7) {
        const unsigned char* src0 = reinterpret_cast<const unsigned char*>(WpIn) + (size_t)((2 * tpI) * 6 + kcI) * 8192 + tid * 16;
        w9CpAsync16(dst + wOff0,        src0,         true);
        w9CpAsync16(dst + 8192 + wOff0, src0 + 49152, true);
      } else {
        const unsigned char* src0 = reinterpret_cast<const unsigned char*>(WpIn) + (size_t)(84 + kcI) * 8192 + tid * 16;
        w9CpAsync16(dst + wOff0, src0, true);
      }
      w9CpCommit();
    };
    issuePairW16(0, 0, 0);
    issuePairW16(0, 1, 1);

#pragma unroll 1
    for (int tp = 0; tp < 7; ++tp) {
      uint32_t acc[2][8][2] = {};
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        const int st = kc % 3;
        w9CpWait<1>();
        __syncthreads();
        issuePairW16((kc < 4) ? tp : (tp + 1), (kc < 4) ? (kc + 2) : (kc - 4), (kc + 2) % 3);
        const unsigned char* Bs = Wst16(st) + tSub * 8192;
        if (kc < 2) {
#pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            uint32_t bf[4];
            w9Ldsm4(bf, Bs + bBase2 + nj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc[mi][2 * nj],     xa[mi][2 * kc], bf[0], bf[1]);
              w9Mma8h(acc[mi][2 * nj + 1], xa[mi][2 * kc], bf[2], bf[3]);
            }
            w9Ldsm4(bf, Bs + (bBase2 ^ 32) + nj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc[mi][2 * nj],     xa[mi][2 * kc + 1], bf[0], bf[1]);
              w9Mma8h(acc[mi][2 * nj + 1], xa[mi][2 * kc + 1], bf[2], bf[3]);
            }
          }
        } else {
          uint32_t af[2][4];
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) w9Ldsm4(af[mi], smem + kc * 8192 + aLoc4 + mi * 1024);
#pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            uint32_t bf[4];
            w9Ldsm4(bf, Bs + bBase2 + nj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc[mi][2 * nj],     af[mi], bf[0], bf[1]);
              w9Mma8h(acc[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
            }
          }
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) w9Ldsm4(af[mi], smem + kc * 8192 + (aLoc4 ^ 32) + mi * 1024);
#pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            uint32_t bf[4];
            w9Ldsm4(bf, Bs + (bBase2 ^ 32) + nj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc[mi][2 * nj],     af[mi], bf[0], bf[1]);
              w9Mma8h(acc[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
            }
          }
        }
      }
      take(ovfTop, acc);
      if (tp < 6) {
        F8* Es = reinterpret_cast<F8*>(smem);  // [128 arr: 64 aIn + 64 bIn][128 iq] = 16 KB at smem[0..16384)
        unsigned char* EsU8 = smem;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          int sub16 = wm4 * 2 + mi;  // 0..7
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int chl = j * 4 + tig;   // 0..15
            int arrA = tSub * 32 + wn2 * 16 + chl;  // 0..63
            int arrB = 64 + arrA;                   // 64..127
            float2 p0 = __half22float2(w9AsH2(acc[mi][j][0])),     p1 = __half22float2(w9AsH2(acc[mi][j][1]));
            float2 q0 = __half22float2(w9AsH2(acc[mi][j + 4][0])), q1 = __half22float2(w9AsH2(acc[mi][j + 4][1]));
            unsigned short e0 = w9F2ToE4m3((p0.x * alphaIn) * w9SigmH(q0.x * alphaIn) * msk[mi][0],
                                            (p0.y * alphaIn) * w9SigmH(q0.y * alphaIn) * msk[mi][0]);
            unsigned short e1 = w9F2ToE4m3((p1.x * alphaIn) * w9SigmH(q1.x * alphaIn) * msk[mi][1],
                                            (p1.y * alphaIn) * w9SigmH(q1.y * alphaIn) * msk[mi][1]);
            int offA = arrA * 128 + ((sub16 ^ (arrA & 7)) << 4);
            int offB = arrB * 128 + ((sub16 ^ (arrB & 7)) << 4);
            EsU8[offA + g]     = (unsigned char)(e0 & 0xFFu);
            EsU8[offB + g]     = (unsigned char)(e0 >> 8);
            EsU8[offA + g + 8] = (unsigned char)(e1 & 0xFFu);
            EsU8[offB + g + 8] = (unsigned char)(e1 >> 8);
          }
        }
        asm volatile("bar.sync %0, 256;" :: "r"(tSub + 1) : "memory");
        int localTid = tid & 255;
        int seg = localTid & 7;      // 0..7 -> 8 * 16B = 128B full cache line!
        int g32 = localTid >> 3;     // 0..31 -> 32 channels per tSub!
        int arrOff = tSub * 32 + g32;
        int iq = i0 + (seg << 4);
        if (iq < np) {
          size_t off = (size_t)(tp * 64 + arrOff) * cs + (size_t)jq * np + iq;
          w9Store16<CS>(aIn + off, *reinterpret_cast<const uint4*>(Es + arrOff * 128 + ((seg ^ (arrOff & 7)) << 4)));
          w9Store16<CS>(bIn + off, *reinterpret_cast<const uint4*>(Es + (64 + arrOff) * 128 + ((seg ^ ((64 + arrOff) & 7)) << 4)));
        }
      } else {
        const int cBase = tSub * 128 + wn2 * 64;
        if constexpr (T2IN_U4) {
          unsigned char* myOs = smem + warp * 512;
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              int col = j * 8 + tig * 2;
              myOs[g * 32 + (col >> 1)]       = w9PackGateU4x2(acc[mi][j][0], alphaInH2);
              myOs[(g + 8) * 32 + (col >> 1)] = w9PackGateU4x2(acc[mi][j][1], alphaInH2);
            }
            __syncwarp();
            int lr = lane >> 1, b16 = (lane & 1) << 4;
            int iq = i0 + wm4 * 32 + mi * 16 + lr;
            if (iq < np) {
              w9Store16<CS>(t2In + ((size_t)iq * np + jq) * 192 + (cBase >> 1) + b16,
                            *reinterpret_cast<const uint4*>(myOs + lr * 32 + b16));
            }
            __syncwarp();
          }
        } else {
          F8* myOs = reinterpret_cast<F8*>(smem + warp * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
              int col = j * 8 + tig * 2;
              *reinterpret_cast<unsigned short*>(myOs + w9SwEmit64(g, col))     = w9ScalePackE4m3x2(acc[mi][j][0], alphaInH2);
              *reinterpret_cast<unsigned short*>(myOs + w9SwEmit64(g + 8, col)) = w9ScalePackE4m3x2(acc[mi][j][1], alphaInH2);
            }
            __syncwarp();
#pragma unroll
            for (int it = 0; it < 2; ++it) {
              int idx = it * 32 + lane, lr = idx >> 2, c16 = (idx & 3) << 4;
              int iq = i0 + wm4 * 32 + mi * 16 + lr;
              if (iq < np) {
                w9Store16<CS>(t2In + ((size_t)iq * np + jq) * C + cBase + c16,
                              *reinterpret_cast<const uint4*>(myOs + w9SwEmit64(lr, c16)));
              }
            }
            __syncwarp();
          }
        }
      }
    }

    // Tile t = 14 -> t2In cols 256..383: all 16 warps (wm4=0..3, wn4=tSub*2+wn2=0..3 -> 32 cols/warp) reuse live xa!
    {
      const int wn4 = tSub * 2 + wn2;  // 0..3
      uint32_t acc14[2][4][2] = {};
#pragma unroll
      for (int kc = 0; kc < 6; ++kc) {
        const int st = kc % 3;
        if (kc < 5) w9CpWait<1>();
        else        w9CpWait<0>();
        __syncthreads();
        if (kc < 4) issuePairW16(7, kc + 2, (kc + 2) % 3);
        const unsigned char* Bs = Wst16(st);
        if (kc < 2) {
#pragma unroll
          for (int nj = 0; nj < 2; ++nj) {
            int gnj = wn4 * 2 + nj;
            uint32_t bf[4];
            w9Ldsm4(bf, Bs + bBase0 + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc14[mi][2 * nj],     xa[mi][2 * kc], bf[0], bf[1]);
              w9Mma8h(acc14[mi][2 * nj + 1], xa[mi][2 * kc], bf[2], bf[3]);
            }
            w9Ldsm4(bf, Bs + (bBase0 ^ 32) + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc14[mi][2 * nj],     xa[mi][2 * kc + 1], bf[0], bf[1]);
              w9Mma8h(acc14[mi][2 * nj + 1], xa[mi][2 * kc + 1], bf[2], bf[3]);
            }
          }
        } else {
          uint32_t af[2][4];
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) w9Ldsm4(af[mi], smem + kc * 8192 + aLoc4 + mi * 1024);
#pragma unroll
          for (int nj = 0; nj < 2; ++nj) {
            int gnj = wn4 * 2 + nj;
            uint32_t bf[4];
            w9Ldsm4(bf, Bs + bBase0 + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc14[mi][2 * nj],     af[mi], bf[0], bf[1]);
              w9Mma8h(acc14[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
            }
          }
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) w9Ldsm4(af[mi], smem + kc * 8192 + (aLoc4 ^ 32) + mi * 1024);
#pragma unroll
          for (int nj = 0; nj < 2; ++nj) {
            int gnj = wn4 * 2 + nj;
            uint32_t bf[4];
            w9Ldsm4(bf, Bs + (bBase0 ^ 32) + gnj * 1024);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
              w9Mma8h(acc14[mi][2 * nj],     af[mi], bf[0], bf[1]);
              w9Mma8h(acc14[mi][2 * nj + 1], af[mi], bf[2], bf[3]);
            }
          }
        }
      }
      take(ovfTop, acc14);
      const int cBase = 256 + wn4 * 32;
      if constexpr (T2IN_U4) {
        unsigned char* myOs = smem + warp * 256;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int col = j * 8 + tig * 2;
            myOs[g * 16 + (col >> 1)]       = w9PackGateU4x2(acc14[mi][j][0], alphaInH2);
            myOs[(g + 8) * 16 + (col >> 1)] = w9PackGateU4x2(acc14[mi][j][1], alphaInH2);
          }
          __syncwarp();
          if (lane < 16) {
            int iq = i0 + wm4 * 32 + mi * 16 + lane;
            if (iq < np) {
              w9Store16<CS>(t2In + ((size_t)iq * np + jq) * 192 + (cBase >> 1),
                            *reinterpret_cast<const uint4*>(myOs + lane * 16));
            }
          }
          __syncwarp();
        }
      } else {
        F8* myOs = reinterpret_cast<F8*>(smem + warp * 1024);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            int col = j * 8 + tig * 2;
            *reinterpret_cast<unsigned short*>(myOs + g * 32 + col)       = w9ScalePackE4m3x2(acc14[mi][j][0], alphaInH2);
            *reinterpret_cast<unsigned short*>(myOs + (g + 8) * 32 + col) = w9ScalePackE4m3x2(acc14[mi][j][1], alphaInH2);
          }
          __syncwarp();
          int lr = lane >> 1, c16 = (lane & 1) << 4;
          int iq = i0 + wm4 * 32 + mi * 16 + lr;
          if (iq < np) {
            w9Store16<CS>(t2In + ((size_t)iq * np + jq) * C + cBase + c16, *reinterpret_cast<const uint4*>(myOs + lr * 32 + c16));
          }
          __syncwarp();
        }
      }
    }
  }
  report(ovfTop, ovf);
#endif
}

// ============================================================================
//   Shared Phase 2b helper w9GridQkvgBias8_128: 16-warp (tSub=2, wm4=4, wn2=2) Wqkvg + 128B coalesced Vt8/bias8,
//   strictly guarded by < NK so odd-64 NK (n=130, 400, 800, 1200) never writes OOB!
// ============================================================================
template <bool CS, bool G4_MODE = false>
__device__ __forceinline__ void
w9GridQkvgBias8_128(unsigned char* smem, const F8* __restrict__ Wqkvg, const F8* __restrict__ Wbias8,
                    const float* __restrict__ biasInv, F8* __restrict__ Q8, F8* __restrict__ K8,
                    F8* __restrict__ Vt8, F8* __restrict__ G8, F8* __restrict__ bias8,
                    size_t rl, int k0, int n, int NK, int NP_Q, int heads,
                    float alphaQkvg, float qScaleLog2e, uint32_t& ovfTop) {
#if ADA384_DEV_ARCH
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int tSub = warp >> 3;        // 0..1
  const int wm4  = (warp & 7) >> 1;  // 0..3
  const int wn2  = warp & 1;         // 0..1
  const int aLoc4 = (wm4 * 32) * 64 + w9Sw64b(lane & 15, (lane >> 4) << 4);
  // On SM12 keep all six input tiles in shared memory. Two weight stages leave the last
  // 16 KiB for output, avoiding 32 live input registers per thread across all six passes.
  constexpr int STAGES = ADA384_SM12_DEV ? 2 : 3;
  constexpr int PRELOAD = ADA384_SM12_DEV ? 0 : 2;
  unsigned char* emit = ADA384_SM12_DEV ? smem + 81920 : smem;
  uint32_t xa[2][4][4];
#pragma unroll
  for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
    for (int kc = 0; kc < PRELOAD; ++kc) {
      w9Ldsm4(xa[mi][2 * kc],     smem + kc * 8192 + aLoc4 + mi * 1024);
      w9Ldsm4(xa[mi][2 * kc + 1], smem + kc * 8192 + (aLoc4 ^ 32) + mi * 1024);
    }
  }
  if constexpr (PRELOAD != 0) { __syncthreads(); }

  const int wOff0 = w9Sw64b(tid >> 2, (tid & 3) << 4);
  const int bn2 = wn2 * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int bBase2 = w9Sw64b(bn2, ((lane >> 3) & 1) << 4);

  auto emitQKG = [&](int tTile, uint32_t (&acc)[2][8][2], unsigned char* myOs) {
    const int kind = tTile / 3, chunk = tTile - kind * 3;
    const int hBase = chunk * 4 + wn2 * 2;
    const int lr = lane >> 1;
    if (G4_MODE && kind == 3) {
      const __half2 scOutH2 = __float2half2_rn(alphaQkvg);
      const int hSub = lane & 1;
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        unsigned char* mOs = myOs + mi * 512;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int col = j * 8 + tig * 2;
          mOs[g * 32 + (col >> 1)]       = w9PackGateU4x2(acc[mi][j][0], scOutH2);
          mOs[(g + 8) * 32 + (col >> 1)] = w9PackGateU4x2(acc[mi][j][1], scOutH2);
        }
      }
      __syncwarp();
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        int pos = k0 + wm4 * 32 + mi * 16 + lr;
        if (pos < n) {
          w9Store16<CS>(G8 + ((rl * 12 + hBase + hSub) * (size_t)n + (size_t)pos) * 16,
                        *reinterpret_cast<const uint4*>(myOs + mi * 512 + lr * 32 + hSub * 16));
        }
      }
      __syncwarp();
      return;
    }
    F8* dst = (kind == 0) ? Q8 : (kind == 1) ? K8 : G8;
    const int seqStride = (kind == 1) ? NK : n;
    const float scOut = (kind == 0) ? (alphaQkvg * qScaleLog2e) : alphaQkvg;
    const __half2 scOutH2 = __float2half2_rn(scOut);
    const int d16 = (lane & 1) << 4;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int col = j * 8 + tig * 2;
        *reinterpret_cast<unsigned short*>(myOs + w9SwEmit64(g, col))     = w9ScalePackE4m3x2(acc[mi][j][0], scOutH2);
        *reinterpret_cast<unsigned short*>(myOs + w9SwEmit64(g + 8, col)) = w9ScalePackE4m3x2(acc[mi][j][1], scOutH2);
      }
      __syncwarp();
      int pos = k0 + wm4 * 32 + mi * 16 + lr;
      if (pos < n) {
        w9Store16<CS>(dst + ((rl * 12 + hBase)     * (size_t)seqStride + (size_t)pos) * 32 + d16, *reinterpret_cast<const uint4*>(myOs + w9SwEmit64(lr, d16)));
        w9Store16<CS>(dst + ((rl * 12 + hBase + 1) * (size_t)seqStride + (size_t)pos) * 32 + d16, *reinterpret_cast<const uint4*>(myOs + w9SwEmit64(lr, 32 + d16)));
      } else if (kind == 1 && pos < NK) {
        uint4 z = make_uint4(0, 0, 0, 0);
        w9Store16<CS>(dst + ((rl * 12 + hBase)     * (size_t)NK + (size_t)pos) * 32 + d16, z);
        w9Store16<CS>(dst + ((rl * 12 + hBase + 1) * (size_t)NK + (size_t)pos) * 32 + d16, z);
      }
      __syncwarp();
    }
  };

  auto emitVtHalf64 = [&](int jHalf, uint32_t (&acc)[2][8][2], unsigned char* VtHalf8K) {
    const __half2 scOutH2 = __float2half2_rn(alphaQkvg);
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      int sub16 = wm4 * 2 + mi;
      int dc0 = sub16 * 16 + g, dc1 = dc0 + 8;
      int p0 = w9VtPerm64(g), p1 = w9VtPerm64(g + 8);
      bool ok0 = (k0 + dc0 < n), ok1 = (k0 + dc1 < n);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        int j = jHalf * 4 + jj;
        int lch64 = wn2 * 32 + jj * 8 + tig * 2;
        int offA = lch64 * 128 + ((sub16 ^ (lch64 & 7)) << 4);
        int offB = (lch64 + 1) * 128 + ((sub16 ^ ((lch64 + 1) & 7)) << 4);
        if (ok0) {
          unsigned short e0 = w9ScalePackE4m3x2(acc[mi][j][0], scOutH2);
          VtHalf8K[offA + p0] = (unsigned char)(e0 & 0xFF);
          VtHalf8K[offB + p0] = (unsigned char)(e0 >> 8);
        } else { VtHalf8K[offA + p0] = 0; VtHalf8K[offB + p0] = 0; }
        if (ok1) {
          unsigned short e1 = w9ScalePackE4m3x2(acc[mi][j][1], scOutH2);
          VtHalf8K[offA + p1] = (unsigned char)(e1 & 0xFF);
          VtHalf8K[offB + p1] = (unsigned char)(e1 >> 8);
        } else { VtHalf8K[offA + p1] = 0; VtHalf8K[offB + p1] = 0; }
      }
    }
  };
  auto storeVtHalf64 = [&](int chunk, int jHalf, const unsigned char* VtHalf8K) {
    int localTid = tid & 255;
    int seg = localTid & 7, ch0 = localTid >> 3;
    int pos16 = k0 + (seg << 4);
    if (pos16 < NK) {
      const size_t rowBase = rl * 384 + (size_t)chunk * 128 + (size_t)jHalf * 32;
      w9Store16<CS>(Vt8 + (rowBase + ch0)      * (size_t)NK + pos16,
                    *reinterpret_cast<const uint4*>(VtHalf8K + ch0 * 128 + ((seg ^ (ch0 & 7)) << 4)));
      w9Store16<CS>(Vt8 + (rowBase + 64 + ch0) * (size_t)NK + pos16,
                    *reinterpret_cast<const uint4*>(VtHalf8K + (ch0 + 32) * 128 + ((seg ^ ((ch0 + 32) & 7)) << 4)));
    }
  };

  auto Wst16 = [&](int s) { return smem + 49152 + s * 16384; };  // 16 KiB per stage
  auto issuePairGW16 = [&](int tpI, int kcI, int st) {
    unsigned char* dst = Wst16(st);
    if (tpI < 6) {
      const unsigned char* src0 = reinterpret_cast<const unsigned char*>(Wqkvg) + (size_t)((2 * tpI) * 6 + kcI) * 8192 + tid * 16;
      w9CpAsync16KeepLast(dst + wOff0,        src0,         true);
      w9CpAsync16KeepLast(dst + 8192 + wOff0, src0 + 49152, true);
    } else if (tpI == 6 && kcI == 0) {
      if (tid < 384) {
        const unsigned char* src = reinterpret_cast<const unsigned char*>(Wbias8);
        int blk = tid >> 6, rem = tid & 63, ln = rem >> 2, lk = (rem & 3) << 4;
        w9CpAsync16KeepLast(dst + blk * 1024 + w9Sw64b(ln, lk), src + tid * 16, true);
      }
    }
    w9CpCommit();
  };
  issuePairGW16(0, 0, 0);
  if constexpr (STAGES == 3) { issuePairGW16(0, 1, 1); }

#pragma unroll 1
  for (int tp = 0; tp < 6; ++tp) {
    uint32_t acc[2][8][2] = {};
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      const int st = kc % STAGES;
      w9CpWait<STAGES - 2>();
      __syncthreads();
#if ADA384_SM12_DEV
      // The last prefetch is bias tile (6, 0) into stage zero.
      issuePairGW16(tp + (kc == 5), (kc + 1) % 6, st ^ 1);
#else
      const int nTp = (kc < 4) ? tp : (tp + 1);
      const int nKc = (kc < 4) ? (kc + 2) : (kc - 4);
      if (nTp < 6 || (nTp == 6 && nKc == 0)) issuePairGW16(nTp, nKc, (kc + 2) % 3);
      else                                   w9CpCommit();
#endif
      if (kc == 0 && tp == 4) {
        storeVtHalf64(tSub, 1, emit + tSub * 8192);
      } else if (kc == 0 && tp == 5 && tSub == 0) {
        storeVtHalf64(2, 1, emit);
      }
      const unsigned char* Bs = Wst16(st) + tSub * 8192;
      if (kc < PRELOAD) {
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          uint32_t bf[4];
          w9Ldsm4(bf, Bs + bBase2 + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc[mi][2 * nj],     xa[mi][2 * kc], bf[0], bf[1]);
            w9Mma8h(acc[mi][2 * nj + 1], xa[mi][2 * kc], bf[2], bf[3]);
          }
          w9Ldsm4(bf, Bs + (bBase2 ^ 32) + nj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(acc[mi][2 * nj],     xa[mi][2 * kc + 1], bf[0], bf[1]);
            w9Mma8h(acc[mi][2 * nj + 1], xa[mi][2 * kc + 1], bf[2], bf[3]);
          }
        }
      } else {
        uint32_t af[4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
          w9Ldsm4(af, smem + kc * 8192 + aLoc4 + mi * 1024);
#pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            uint32_t bf[4];
            w9Ldsm4(bf, Bs + bBase2 + nj * 1024);
            w9Mma8h(acc[mi][2 * nj],     af, bf[0], bf[1]);
            w9Mma8h(acc[mi][2 * nj + 1], af, bf[2], bf[3]);
          }
          w9Ldsm4(af, smem + kc * 8192 + (aLoc4 ^ 32) + mi * 1024);
#pragma unroll
          for (int nj = 0; nj < 4; ++nj) {
            uint32_t bf[4];
            w9Ldsm4(bf, Bs + (bBase2 ^ 32) + nj * 1024);
            w9Mma8h(acc[mi][2 * nj],     af, bf[0], bf[1]);
            w9Mma8h(acc[mi][2 * nj + 1], af, bf[2], bf[3]);
          }
        }
      }
    }
    take(ovfTop, acc);
    if (tp == 3) {
      unsigned char* myVt8K = emit + tSub * 8192;
      emitVtHalf64(0, acc, myVt8K);
      asm volatile("bar.sync %0, 256;" :: "r"(tSub + 1) : "memory");
      storeVtHalf64(tSub, 0, myVt8K);
      asm volatile("bar.sync %0, 256;" :: "r"(tSub + 1) : "memory");
      emitVtHalf64(1, acc, myVt8K);
    } else if (tp == 4) {
      if (tSub == 1) {
        emitQKG(9, acc, emit + 8192 + (warp - 8) * 1024);
      } else {
        emitVtHalf64(0, acc, emit);
        asm volatile("barrier.sync 1, 256;" ::: "memory");
        storeVtHalf64(2, 0, emit);
        asm volatile("barrier.sync 1, 256;" ::: "memory");
        emitVtHalf64(1, acc, emit);
      }
    } else {
      emitQKG(2 * tp + tSub, acc, emit + warp * 1024);
    }
  }

  // Bias8 Epilogue: Wbias8 in Wst16(0) (6 KB), split mi=tSub across all 16 warps -> 128B coalesced bias8 stores!
  w9CpWait<0>();
  __syncthreads();
  const unsigned char* Wb = Wst16(0);
  const int bBaseBias = w9Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
  uint32_t bh[2] = {};
#pragma unroll
  for (int kc = 0; kc < 6; ++kc) {
    uint32_t bf[4];
    w9Ldsm4(bf, Wb + kc * 1024 + bBaseBias);
    uint32_t b0 = wn2 ? bf[2] : bf[0], b1 = wn2 ? bf[3] : bf[1];
    if (kc < PRELOAD) {
      if (tSub == 0) w9Mma8h(bh, xa[0][2 * kc], b0, b1);
      else           w9Mma8h(bh, xa[1][2 * kc], b0, b1);
    } else {
      uint32_t af[4];
      w9Ldsm4(af, smem + kc * 8192 + aLoc4 + tSub * 1024);
      w9Mma8h(bh, af, b0, b1);
    }
    w9Ldsm4(bf, Wb + kc * 1024 + (bBaseBias ^ 32));
    b0 = wn2 ? bf[2] : bf[0]; b1 = wn2 ? bf[3] : bf[1];
    if (kc < PRELOAD) {
      if (tSub == 0) w9Mma8h(bh, xa[0][2 * kc + 1], b0, b1);
      else           w9Mma8h(bh, xa[1][2 * kc + 1], b0, b1);
    } else {
      uint32_t af[4];
      w9Ldsm4(af, smem + kc * 8192 + (aLoc4 ^ 32) + tSub * 1024);
      w9Mma8h(bh, af, b0, b1);
    }
  }
  take(ovfTop, bh);
  const float2 b01 = __half22float2(w9AsH2(bh[0]));
  const float2 b23 = __half22float2(w9AsH2(bh[1]));
  const float bacc[4] = { b01.x, b01.y, b23.x, b23.y };
  const float kLog = W9_LOG2E / XN;
  const int h = wn2 * 8 + tig * 2;
  float s0 = __ldg(biasInv + h) * kLog, s1 = __ldg(biasInv + h + 1) * kLog;
  unsigned char* BsOut8 = emit;  // [16 heads][128 pos] = 2048 B in the output tile
  int dc0 = wm4 * 32 + tSub * 16 + g, dc1 = dc0 + 8;
  int d0 = (dc0 & ~15) + w9Perm16(dc0 & 15), d1 = (dc1 & ~15) + w9Perm16(dc1 & 15);
  bool ok0 = (k0 + dc0 < n), ok1 = (k0 + dc1 < n);
  BsOut8[h * 128 + d0]       = ok0 ? w9BiasToE5m2Raw(bacc[0] * s0) : (unsigned char)0xFBu;
  BsOut8[(h + 1) * 128 + d0] = ok0 ? w9BiasToE5m2Raw(bacc[1] * s1) : (unsigned char)0xFBu;
  BsOut8[h * 128 + d1]       = ok1 ? w9BiasToE5m2Raw(bacc[2] * s0) : (unsigned char)0xFBu;
  BsOut8[(h + 1) * 128 + d1] = ok1 ? w9BiasToE5m2Raw(bacc[3] * s1) : (unsigned char)0xFBu;
  __syncthreads();
  if (tid < heads * 8) {
    int hh = tid >> 3, p16 = (tid & 7) << 4;
    if (k0 + p16 < NK) {
      F8* bDst = bias8 + ((size_t)hh * (size_t)NP_Q + rl) * (size_t)NK + k0 + p16;
      const uint4 bv = *reinterpret_cast<const uint4*>(BsOut8 + hh * 128 + p16);
      if ((size_t)heads * (size_t)NP_Q * (size_t)NK <= (32ull << 20)) w9StKeep16(bDst, bv);
      else                                                            w9Store16<false>(bDst, bv);
    }
  }
#endif
}

template <class PT, bool CS = true, bool G4_MODE = false, bool T2IN_U4 = false>
__global__ void __launch_bounds__(512, 1)
triOutGridRowIn8_1x128_384K(const F8* __restrict__ prodIn, const float* __restrict__ prodScale, const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
                            const F8* __restrict__ WpOut, const F8* __restrict__ t2In, float* __restrict__ pair,
                            const float* __restrict__ gSc, const float* __restrict__ gOf,
                            const F8* __restrict__ Wqkvg, const F8* __restrict__ Wbias8, const float* __restrict__ biasInv,
                            F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
                            F8* __restrict__ bias8, int n, int np, int NK, int NP_Q, int heads, size_t cs,
                            float alphaOut, float epsOut, float alphaQkvg, float qScaleLog2e, unsigned* ovf) {
#if ADA384_DEV_ARCH
  uint32_t ovfTop = 0u;
  constexpr int C = 384, NTH = 512;
  constexpr int OS_STRIDE = 392;
  extern __shared__ __align__(16) unsigned char smem[];  // 100352 B
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int k0 = (int)blockIdx.x * 128;
  const int iq = (int)blockIdx.y;

  // Phase 1a + 1b: Single-pass 128B coalesced prodIn [384, iq, k0..k0+127] -> Ps [49152..98304) -> centerNorm -> Xs [0..49152)
  {
    F8* Ps = reinterpret_cast<F8*>(smem + 49152);
#pragma unroll
    for (int it = 0; it < 6; ++it) {
      int u = tid + it * NTH;
      int c = u >> 3, dc16 = (u & 7) << 4;
      int jq = k0 + dc16;
      bool ok = (jq < np);
      w9CpAsync16First(Ps + w9PSw128_16(c, dc16),
                       prodIn + (size_t)c * cs + (size_t)iq * (size_t)np + (ok ? jq : 0), ok, w9PolicyEvictFirst());
    }
    w9CpCommit();
    float cs0[12], co0[12];
#pragma unroll
    for (int kk = 0; kk < 3; ++kk) {
      int c = (lane + 32 * kk) * 4;
      float4 s4 = __ldg(reinterpret_cast<const float4*>(cnScale + c));
      float4 o4 = __ldg(reinterpret_cast<const float4*>(cnOffset + c));
      cs0[kk * 4 + 0] = s4.x; cs0[kk * 4 + 1] = s4.y; cs0[kk * 4 + 2] = s4.z; cs0[kk * 4 + 3] = s4.w;
      co0[kk * 4 + 0] = o4.x; co0[kk * 4 + 1] = o4.y; co0[kk * 4 + 2] = o4.z; co0[kk * 4 + 3] = o4.w;
    }
    w9CpWait<0>();
    __syncthreads();
    const int T64 = (np + 63) >> 6;
    float ps[12];
    for (int dc = warp; dc < 128; dc += 16) {
      if (dc == warp || dc == warp + 64) {      // (the product's scale in this tile of 64)
      const float* sp = prodScale + ((size_t)(iq >> 6) * T64 + min((k0 + dc) >> 6, T64 - 1)) * C;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        const float4 u4 = __ldg(reinterpret_cast<const float4*>(sp + (lane + 32 * kk) * 4));
        ps[kk * 4 + 0] = u4.x; ps[kk * 4 + 1] = u4.y; ps[kk * 4 + 2] = u4.z; ps[kk * 4 + 3] = u4.w;
      }
      }
      float v[12], s = 0.f;
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c0 = (lane + 32 * kk) * 4;
        int rSw = dc ^ (((c0 >> 2) & 7) << 4);
        const F8* base = Ps + (c0 << 7) + rSw;
        v[kk * 4 + 0] = float(base[0]) * ps[kk * 4 + 0];
        v[kk * 4 + 1] = float(base[128]) * ps[kk * 4 + 1];
        v[kk * 4 + 2] = float(base[256]) * ps[kk * 4 + 2];
        v[kk * 4 + 3] = float(base[384]) * ps[kk * 4 + 3];
        s += v[kk * 4 + 0] + v[kk * 4 + 1] + v[kk * 4 + 2] + v[kk * 4 + 3];
      }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      float mean = s / C, q = 0.f;
#pragma unroll
      for (int k = 0; k < 12; ++k) { float d = v[k] - mean; q += d * d; }
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
      float inv = rsqrtf(q / C + epsOut);
#pragma unroll
      for (int kk = 0; kk < 3; ++kk) {
        int c = (lane + 32 * kk) * 4;
        int kc = c >> 6, ck = c & 63;
        *reinterpret_cast<uint32_t*>(smem + kc * 8192 + w9Sw64b(dc, ck)) = w9F4ToE4m3(
          ((v[kk * 4 + 0] - mean) * inv * cs0[kk * 4 + 0] + co0[kk * 4 + 0]) * XN,
          ((v[kk * 4 + 1] - mean) * inv * cs0[kk * 4 + 1] + co0[kk * 4 + 1]) * XN,
          ((v[kk * 4 + 2] - mean) * inv * cs0[kk * 4 + 2] + co0[kk * 4 + 2]) * XN,
          ((v[kk * 4 + 3] - mean) * inv * cs0[kk * 4 + 3] + co0[kk * 4 + 3]) * XN);
      }
    }
  }
  __syncthreads();

  // Phase 1c + 1d + 2a scoped: WpOut -> 2-half Os -> t2In gate + pair RMW + gSc/gOf LN -> Xs [0..49152)
  {
    const int wOff0 = w9Sw64b(tid >> 2, (tid & 3) << 4);
    const int bBase0 = w9Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
    const int wm = warp >> 2, wn = warp & 3;
    const int aBase = (wm * 32) * 64 + w9Sw64b(lane & 15, (lane >> 4) << 4);
    auto Wst24 = [&](int b) { return smem + 49152 + b * 24576; };
    auto issueWo3 = [&](int kc_, int b) {
      unsigned char* dst = Wst24(b);
      const unsigned char* base = reinterpret_cast<const unsigned char*>(WpOut) + (size_t)kc_ * 8192 + tid * 16;
      w9CpAsync16KeepLast(dst + wOff0,         base,             true);
      w9CpAsync16KeepLast(dst + 8192 + wOff0,  base + 6 * 8192,  true);
      w9CpAsync16KeepLast(dst + 16384 + wOff0, base + 12 * 8192, true);
      w9CpCommit();
    };
    issueWo3(0, 0);

    uint32_t accOut[2][12][2] = {};
    int buf = 0;
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      w9CpWait<0>();
      __syncthreads();
      if (kc + 1 < 6) issueWo3(kc + 1, buf ^ 1);
      const unsigned char* As = smem + kc * 8192;
      const unsigned char* Bs3 = Wst24(buf);
      uint32_t af[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) w9Ldsm4(af[mi], As + aBase + mi * 1024);
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        const unsigned char* Bs = Bs3 + ch * 8192;
#pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
          int gnj = wn * 2 + nj;
          uint32_t bf[4];
          w9Ldsm4(bf, Bs + bBase0 + gnj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(accOut[mi][ch * 4 + 2 * nj],     af[mi], bf[0], bf[1]);
            w9Mma8h(accOut[mi][ch * 4 + 2 * nj + 1], af[mi], bf[2], bf[3]);
          }
        }
      }
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) w9Ldsm4(af[mi], As + (aBase ^ 32) + mi * 1024);
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        const unsigned char* Bs = Bs3 + ch * 8192;
#pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
          int gnj = wn * 2 + nj;
          uint32_t bf[4];
          w9Ldsm4(bf, Bs + (bBase0 ^ 32) + gnj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(accOut[mi][ch * 4 + 2 * nj],     af[mi], bf[0], bf[1]);
            w9Mma8h(accOut[mi][ch * 4 + 2 * nj + 1], af[mi], bf[2], bf[3]);
          }
        }
      }
      buf ^= 1;
    }
      take(ovfTop, accOut);
    __syncthreads();

    half* Os = reinterpret_cast<half*>(smem + 49152);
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
              *reinterpret_cast<uint32_t*>(Os + (rBaseH + g) * OS_STRIDE + col)     = accOut[mi][ch * 4 + j][0];
              *reinterpret_cast<uint32_t*>(Os + (rBaseH + g + 8) * OS_STRIDE + col) = accOut[mi][ch * 4 + j][1];
            }
          }
        }
      }
      __syncthreads();
      for (int r = warp; r < 64; r += 16) {
        int rFull = halfB * 64 + r;
        int jq = k0 + rFull;
        float v[12], s = 0.f, ss = 0.f;
        if (jq < n) {
          size_t padRow = (size_t)iq * (size_t)np + (size_t)jq;
          size_t prRow  = (size_t)iq * (size_t)n  + (size_t)jq;
          const F8* t2p = t2In + padRow * (T2IN_U4 ? 192 : C);
          const half* dp = Os + r * OS_STRIDE;
          if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(pair) + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              uint2 pw = *reinterpret_cast<const uint2*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
              float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
              if constexpr (T2IN_U4) {
                uint16_t gq16 = __ldg(reinterpret_cast<const uint16_t*>(t2p + (c >> 1)));
                const float scU4 = alphaOut * (1.f / 15.f);
                pp[0] = __floats2bfloat162_rn(x0.x + y0.x * (scU4 * (float)(gq16 & 0xFu)),
                                              x0.y + y0.y * (scU4 * (float)((gq16 >> 4) & 0xFu)));
                pp[1] = __floats2bfloat162_rn(x1.x + y1.x * (scU4 * (float)((gq16 >> 8) & 0xFu)),
                                              x1.y + y1.y * (scU4 * (float)(gq16 >> 12)));
              } else {
                uint32_t gq = *reinterpret_cast<const uint32_t*>(t2p + c);
                __nv_fp8x4_e4m3 g4; g4.__x = gq;
                float4 gf = float4(g4);
                pp[0] = __floats2bfloat162_rn(x0.x + (y0.x * alphaOut) * w9SigmH(gf.x), x0.y + (y0.y * alphaOut) * w9SigmH(gf.y));
                pp[1] = __floats2bfloat162_rn(x1.x + (y1.x * alphaOut) * w9SigmH(gf.z), x1.y + (y1.y * alphaOut) * w9SigmH(gf.w));
              }
              *reinterpret_cast<uint2*>(dst + c) = pw;
              float2 r0f = __bfloat1622float2(pp[0]), r1f = __bfloat1622float2(pp[1]);
              v[kk * 4 + 0] = r0f.x; v[kk * 4 + 1] = r0f.y; v[kk * 4 + 2] = r1f.x; v[kk * 4 + 3] = r1f.y;
              s += r0f.x + r0f.y + r1f.x + r1f.y;
              ss += r0f.x * r0f.x + r0f.y * r0f.y + r1f.x * r1f.x + r1f.y * r1f.y;
            }
          } else {
            float* dst = pair + prRow * C;
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              float4 pv = *reinterpret_cast<const float4*>(dst + c);
              uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
              const half2* dd = reinterpret_cast<const half2*>(&dw);
              float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
              if constexpr (T2IN_U4) {
                uint16_t gq16 = __ldg(reinterpret_cast<const uint16_t*>(t2p + (c >> 1)));
                const float scU4 = alphaOut * (1.f / 15.f);
                pv.x += y0.x * (scU4 * (float)(gq16 & 0xFu));
                pv.y += y0.y * (scU4 * (float)((gq16 >> 4) & 0xFu));
                pv.z += y1.x * (scU4 * (float)((gq16 >> 8) & 0xFu));
                pv.w += y1.y * (scU4 * (float)(gq16 >> 12));
              } else {
                uint32_t gq = *reinterpret_cast<const uint32_t*>(t2p + c);
                __nv_fp8x4_e4m3 g4; g4.__x = gq;
                float4 gf = float4(g4);
                pv.x += (y0.x * alphaOut) * w9SigmH(gf.x); pv.y += (y0.y * alphaOut) * w9SigmH(gf.y);
                pv.z += (y1.x * alphaOut) * w9SigmH(gf.z); pv.w += (y1.y * alphaOut) * w9SigmH(gf.w);
              }
              *reinterpret_cast<float4*>(dst + c) = pv;
              v[kk * 4 + 0] = pv.x; v[kk * 4 + 1] = pv.y; v[kk * 4 + 2] = pv.z; v[kk * 4 + 3] = pv.w;
              s += pv.x + pv.y + pv.z + pv.w;
              ss += pv.x * pv.x + pv.y * pv.y + pv.z * pv.z + pv.w * pv.w;
            }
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
          float4 s4 = __ldg(reinterpret_cast<const float4*>(gSc + c));
          float4 o4 = __ldg(reinterpret_cast<const float4*>(gOf + c));
          int kc = c >> 6, ck = c & 63;
          *reinterpret_cast<uint32_t*>(smem + kc * 8192 + w9Sw64b(rFull, ck)) = w9F4ToE4m3(
            ((v[kk * 4 + 0] - mean) * inv * s4.x + o4.x) * XN,
            ((v[kk * 4 + 1] - mean) * inv * s4.y + o4.y) * XN,
            ((v[kk * 4 + 2] - mean) * inv * s4.z + o4.z) * XN,
            ((v[kk * 4 + 3] - mean) * inv * s4.w + o4.w) * XN);
        }
      }
    }
  }
  __syncthreads();

  w9GridQkvgBias8_128<CS, G4_MODE>(smem, Wqkvg, Wbias8, biasInv, Q8, K8, Vt8, G8, bias8,
                                   (size_t)iq, k0, n, NK, NP_Q, heads, alphaQkvg, qScaleLog2e, ovfTop);
  report(ovfTop, ovf);
#endif
}

template <class PT, bool CS = true, bool G4_MODE = false>
__global__ void __launch_bounds__(512, 1)
gridOutRowColIn8_128x1_384K(const F8* __restrict__ g8Row, const F8* __restrict__ Wo, float* __restrict__ pair,
                            const float* __restrict__ gSc, const float* __restrict__ gOf,
                            const F8* __restrict__ Wqkvg, const F8* __restrict__ Wbias8, const float* __restrict__ biasInv,
                            F8* __restrict__ Q8, F8* __restrict__ K8, F8* __restrict__ Vt8, F8* __restrict__ G8,
                            F8* __restrict__ bias8, int n, int NK, int NP_Q, int heads,
                            float alphaOut, float alphaQkvg, float qScaleLog2e, unsigned* ovf) {
#if ADA384_DEV_ARCH
  uint32_t ovfTop = 0u;
  constexpr int C = 384, NTH = 512;
  constexpr int OS_STRIDE = 392;
  extern __shared__ __align__(16) unsigned char smem[];  // 100352 B
  const int jq = (int)blockIdx.z * 8 + (int)blockIdx.x;
  if (jq >= n) return;
  const int k0 = (int)blockIdx.y * 128;
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;

  // Phase 1a + 1b + 2a scoped: g8Row [n_i, 12, n_j, 32] + Wo -> 2-half Os -> pair RMW + LN -> Xs
  {
    const int wOff0 = w9Sw64b(tid >> 2, (tid & 3) << 4);
    const int bBase0 = w9Sw64b((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);
    auto issueG8Row = [&](int it) {
      int u = tid + it * NTH;  // 0..3071
      int d16 = (u & 1) << 4;
      int di = (u >> 1) & 127;
      int h = u >> 8;          // 0..11
      int iq = k0 + di;
      bool ok = (iq < n);
      const F8* src = g8Row + (((size_t)(ok ? iq : 0) * 12 + h) * (size_t)n + (size_t)jq) * 32 + d16;
      int kc = h >> 1, ck = ((h & 1) << 5) | d16;
      w9CpAsync16First(smem + kc * 8192 + w9Sw64b(di, ck), src, ok, w9PolicyEvictFirst());
    };
    const int wm = warp >> 2, wn = warp & 3;
    const int aBase = (wm * 32) * 64 + w9Sw64b(lane & 15, (lane >> 4) << 4);
    auto Wst24 = [&](int b) { return smem + 49152 + b * 24576; };
    auto issueWo3NoCommit = [&](int kc_, int b) {
      unsigned char* dst = Wst24(b);
      const unsigned char* base = reinterpret_cast<const unsigned char*>(Wo) + (size_t)kc_ * 8192 + tid * 16;
      w9CpAsync16KeepLast(dst + wOff0,         base,             true);
      w9CpAsync16KeepLast(dst + 8192 + wOff0,  base + 6 * 8192,  true);
      w9CpAsync16KeepLast(dst + 16384 + wOff0, base + 12 * 8192, true);
    };
    issueG8Row(0);
    issueWo3NoCommit(0, 0);
    w9CpCommit();
#pragma unroll
    for (int it = 1; it < 6; ++it) issueG8Row(it);
    issueWo3NoCommit(1, 1);
    w9CpCommit();

    uint32_t accOut[2][12][2] = {};
    int buf = 0;
#pragma unroll
    for (int kc = 0; kc < 6; ++kc) {
      if (kc == 0) w9CpWait<1>();
      else         w9CpWait<0>();
      __syncthreads();
      if (kc >= 1 && kc + 1 < 6) { issueWo3NoCommit(kc + 1, buf ^ 1); w9CpCommit(); }
      if (kc == 2 || kc == 3) {
        int rP = (kc == 2 ? 0 : 64) + (tid >> 3);
        int ln = tid & 7;
        if (ln < 6 && k0 + rP < n) {
          const char* pBase = reinterpret_cast<const char*>(pair) + (((size_t)(k0 + rP) * (size_t)n + (size_t)jq) * C) * sizeof(PT);
          w9PrefetchL2(pBase + ln * 128);
          if constexpr (sizeof(PT) == 4) w9PrefetchL2(pBase + ln * 128 + 768);
        }
      }
      const unsigned char* As = smem + kc * 8192;
      const unsigned char* Bs3 = Wst24(buf);
      uint32_t af[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) w9Ldsm4(af[mi], As + aBase + mi * 1024);
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        const unsigned char* Bs = Bs3 + ch * 8192;
#pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
          int gnj = wn * 2 + nj;
          uint32_t bf[4];
          w9Ldsm4(bf, Bs + bBase0 + gnj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(accOut[mi][ch * 4 + 2 * nj],     af[mi], bf[0], bf[1]);
            w9Mma8h(accOut[mi][ch * 4 + 2 * nj + 1], af[mi], bf[2], bf[3]);
          }
        }
      }
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) w9Ldsm4(af[mi], As + (aBase ^ 32) + mi * 1024);
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) {
        const unsigned char* Bs = Bs3 + ch * 8192;
#pragma unroll
        for (int nj = 0; nj < 2; ++nj) {
          int gnj = wn * 2 + nj;
          uint32_t bf[4];
          w9Ldsm4(bf, Bs + (bBase0 ^ 32) + gnj * 1024);
#pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            w9Mma8h(accOut[mi][ch * 4 + 2 * nj],     af[mi], bf[0], bf[1]);
            w9Mma8h(accOut[mi][ch * 4 + 2 * nj + 1], af[mi], bf[2], bf[3]);
          }
        }
      }
      buf ^= 1;
    }
      take(ovfTop, accOut);
    __syncthreads();

    half* Os = reinterpret_cast<half*>(smem + 49152);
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
              *reinterpret_cast<uint32_t*>(Os + (rBaseH + g) * OS_STRIDE + col)     = accOut[mi][ch * 4 + j][0];
              *reinterpret_cast<uint32_t*>(Os + (rBaseH + g + 8) * OS_STRIDE + col) = accOut[mi][ch * 4 + j][1];
            }
          }
        }
      }
      __syncthreads();
#pragma unroll 1
      for (int step = 0; step < 2; ++step) {
        const int rA = warp + step * 32, rB = rA + 16;
        const int rFullA = halfB * 64 + rA, rFullB = halfB * 64 + rB;
        const int iqA = k0 + rFullA, iqB = k0 + rFullB;
        const bool okA = (iqA < n), okB = (iqB < n);
        if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
          uint2 pwA[3], pwB[3];
          __nv_bfloat16* dstA = reinterpret_cast<__nv_bfloat16*>(pair) + ((size_t)iqA * (size_t)n + (size_t)jq) * C;
          __nv_bfloat16* dstB = reinterpret_cast<__nv_bfloat16*>(pair) + ((size_t)iqB * (size_t)n + (size_t)jq) * C;
          if (okA) {
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) pwA[kk] = *reinterpret_cast<const uint2*>(dstA + (lane + 32 * kk) * 4);
          }
          if (okB) {
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) pwB[kk] = *reinterpret_cast<const uint2*>(dstB + (lane + 32 * kk) * 4);
          }
          auto finRowBf = [&](int r, int rFull, bool ok, __nv_bfloat16* dst, uint2 (&pw)[3]) {
            float s = 0.f, ss = 0.f;
            if (ok) {
              const half* dp = Os + r * OS_STRIDE;
#pragma unroll
              for (int kk = 0; kk < 3; ++kk) {
                int c = (lane + 32 * kk) * 4;
                uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
                __nv_bfloat162* pp = reinterpret_cast<__nv_bfloat162*>(&pw[kk]);
                const half2* dd = reinterpret_cast<const half2*>(&dw);
                float2 x0 = __bfloat1622float2(pp[0]), x1 = __bfloat1622float2(pp[1]);
                float2 y0 = __half22float2(dd[0]),     y1 = __half22float2(dd[1]);
                pp[0] = __floats2bfloat162_rn(x0.x + y0.x * alphaOut, x0.y + y0.y * alphaOut);
                pp[1] = __floats2bfloat162_rn(x1.x + y1.x * alphaOut, x1.y + y1.y * alphaOut);
                *reinterpret_cast<uint2*>(dst + c) = pw[kk];
                float2 r0f = __bfloat1622float2(pp[0]), r1f = __bfloat1622float2(pp[1]);
                s += r0f.x + r0f.y + r1f.x + r1f.y;
                ss += r0f.x * r0f.x + r0f.y * r0f.y + r1f.x * r1f.x + r1f.y * r1f.y;
              }
            } else {
#pragma unroll
              for (int kk = 0; kk < 3; ++kk) pw[kk] = make_uint2(0u, 0u);
            }
            for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
            float mean = s / C, inv = rsqrtf(varNonNeg(ss / C - mean * mean) + 1e-5f);
#pragma unroll
            for (int kk = 0; kk < 3; ++kk) {
              int c = (lane + 32 * kk) * 4;
              const __nv_bfloat162* pp = reinterpret_cast<const __nv_bfloat162*>(&pw[kk]);
              float2 r0f = __bfloat1622float2(pp[0]), r1f = __bfloat1622float2(pp[1]);
              float4 s4 = __ldg(reinterpret_cast<const float4*>(gSc + c));
              float4 o4 = __ldg(reinterpret_cast<const float4*>(gOf + c));
              int kc = c >> 6, ck = c & 63;
              *reinterpret_cast<uint32_t*>(smem + kc * 8192 + w9Sw64b(rFull, ck)) = w9F4ToE4m3(
                ((r0f.x - mean) * inv * s4.x + o4.x) * XN,
                ((r0f.y - mean) * inv * s4.y + o4.y) * XN,
                ((r1f.x - mean) * inv * s4.z + o4.z) * XN,
                ((r1f.y - mean) * inv * s4.w + o4.w) * XN);
            }
          };
          finRowBf(rA, rFullA, okA, dstA, pwA);
          finRowBf(rB, rFullB, okB, dstB, pwB);
        } else {
          float4 pvA[3], pvB[3];
          float* dstA = pair + ((size_t)iqA * (size_t)n + (size_t)jq) * C;
          float* dstB = pair + ((size_t)iqB * (size_t)n + (size_t)jq) * C;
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
              const half* dp = Os + r * OS_STRIDE;
#pragma unroll
              for (int kk = 0; kk < 3; ++kk) {
                int c = (lane + 32 * kk) * 4;
                uint2 dw = *reinterpret_cast<const uint2*>(dp + c);
                const half2* dd = reinterpret_cast<const half2*>(&dw);
                float2 y0 = __half22float2(dd[0]), y1 = __half22float2(dd[1]);
                pv[kk].x += y0.x * alphaOut; pv[kk].y += y0.y * alphaOut; pv[kk].z += y1.x * alphaOut; pv[kk].w += y1.y * alphaOut;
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
              float4 s4 = __ldg(reinterpret_cast<const float4*>(gSc + c));
              float4 o4 = __ldg(reinterpret_cast<const float4*>(gOf + c));
              int kc = c >> 6, ck = c & 63;
              *reinterpret_cast<uint32_t*>(smem + kc * 8192 + w9Sw64b(rFull, ck)) = w9F4ToE4m3(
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

  w9GridQkvgBias8_128<CS, G4_MODE>(smem, Wqkvg, Wbias8, biasInv, Q8, K8, Vt8, G8, bias8,
                                   (size_t)jq, k0, n, NK, NP_Q, heads, alphaQkvg, qScaleLog2e, ovfTop);
  report(ovfTop, ovf);
#endif
}

using B16 = __nv_bfloat16;
constexpr size_t TRI_IN_BYTES = 98304, TRI_SMALL_BYTES = 49152, PAIR_BYTES = 100352;
#if LF_ADA384_SM12
bool pairReady(const KernelChecks& check) {
  return check.probe(ada384ProbeK) &&
         check.kernel(triInFused8_1x128_384K<B16, false, true>, 512, TRI_IN_BYTES) &&
         check.kernel(triOutInFused8_16x4_384K<B16, true>, 256, TRI_SMALL_BYTES) &&
         check.kernel(triOutInFused8_128x1_384K<B16, true, false, false>, 512, PAIR_BYTES) &&
         check.kernel(triOutGridRowIn8_1x128_384K<B16, true, false, false>, 512, PAIR_BYTES) &&
         check.kernel(gridOutRowColIn8_128x1_384K<B16, true, false>, 512, PAIR_BYTES);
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

void triIn(const float* pair, const float* mask, const float* sc, const float* of, const F8* W, F8* a, F8* b, F8* t2, int n, int np,
           float alpha, unsigned* ovf, cudaStream_t s) {
  constexpr size_t bytes = TRI_IN_BYTES;
#if !LF_ADA384_SM12
  static thread_local bool done = false;
  smem(triInFused8_1x128_384K<B16, false, true>, done, bytes);
#endif
  triInFused8_1x128_384K<B16, false, true><<<dim3((np + 127) / 128, np), 512, bytes, s>>>(pair, mask, sc, of, W, a, b, t2, n, np, (size_t)np * np, alpha, nullptr, ovf);
}
void triOutIn(const F8* prod, const float* prodScale, const float* cSc, const float* cOf, const F8* Wout, const F8* t2, float* pair, const float* mask, const float* sc,
              const float* of, const F8* Win, F8* a, F8* b, F8* t2In, int n, int np, float alphaOut, float eps, float alphaIn, unsigned* ovf, cudaStream_t s) {
  const size_t cs = (size_t)np * np;
  if (n <= 512) {      // (64 pairs a block, two blocks an SM: less padding on a small plane)
    constexpr size_t bytes = TRI_SMALL_BYTES;
#if !LF_ADA384_SM12
    static thread_local bool done = false;
    smem(triOutInFused8_16x4_384K<B16, true>, done, bytes);
#endif
    triOutInFused8_16x4_384K<B16, true><<<dim3(np / 16, (np + 3) / 4), 256, bytes, s>>>(prod, prodScale, cSc, cOf, Wout, t2, pair, mask, sc, of, Win, a, b, t2In, n, np, cs, alphaOut, eps, alphaIn, ovf);
    return;
  }
  constexpr size_t bytes = PAIR_BYTES;
#if !LF_ADA384_SM12
  static thread_local bool done = false;
  smem(triOutInFused8_128x1_384K<B16, true, false, false>, done, bytes);
#endif
  triOutInFused8_128x1_384K<B16, true, false, false><<<dim3((np + 127) / 128, np), 512, bytes, s>>>(prod, prodScale, cSc, cOf, Wout, t2, pair, mask, sc, of, Win, a, b, t2In, n, np, cs, alphaOut, eps, alphaIn, ovf);
}
void triOutRowIn(const F8* prod, const float* prodScale, const float* cSc, const float* cOf, const F8* Wout, const F8* t2, float* pair, const float* sc, const float* of,
                 const F8* Wq, const F8* Wb, const float* bInv, const Attn& o, int n, int np, float alphaOut, float eps, float alphaQ, float qScale, unsigned* ovf, cudaStream_t s) {
  constexpr size_t bytes = PAIR_BYTES;
#if !LF_ADA384_SM12
  static thread_local bool done = false;
  smem(triOutGridRowIn8_1x128_384K<B16, true, false, false>, done, bytes);
#endif
  triOutGridRowIn8_1x128_384K<B16, true, false, false><<<dim3((o.NK + 127) / 128, n), 512, bytes, s>>>(prod, prodScale, cSc, cOf, Wout, t2, pair, sc, of, Wq, Wb, bInv, o.Q, o.K, o.V, o.G, o.bias,
    n, np, o.NK, o.NQ, HEADS, (size_t)np * np, alphaOut, eps, alphaQ, qScale, ovf);
}
void rowOutColIn(const F8* out, const F8* Wo, float* pair, const float* sc, const float* of, const F8* Wq, const F8* Wb, const float* bInv, const Attn& o,
                 int n, float alphaOut, float alphaQ, float qScale, unsigned* ovf, cudaStream_t s) {
  constexpr size_t bytes = PAIR_BYTES;
#if !LF_ADA384_SM12
  static thread_local bool done = false;
  smem(gridOutRowColIn8_128x1_384K<B16, true, false>, done, bytes);
#endif
  gridOutRowColIn8_128x1_384K<B16, true, false><<<dim3(8, (o.NK + 127) / 128, (n + 7) / 8), 512, bytes, s>>>(out, Wo, pair, sc, of, Wq, Wb, bInv, o.Q, o.K, o.V, o.G, o.bias,
    n, o.NK, o.NQ, HEADS, alphaOut, alphaQ, qScale, ovf);
}
}  // namespace ada384
