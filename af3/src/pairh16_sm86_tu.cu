// pairh16_sm86_tu.cu - Standalone TU for CuBeans-evolved sm_86/sm_89 Cauchy-Schwarz HMMA.16816.F16
// Pairformer Bridges (triIn, toutTin, toutGin, goutGin, C=128).
//
// Gated strictly behind LF_PAIRH16_SM86 (default 0: compiles to empty stubs, 0 kernels).
// Bean v0.5.3 spec: af3/src/bean/pairh16_sm86.bean
#include "pairh16_sm86.h"
#include "pair16.h"
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>
#include <type_traits>

#if LF_PAIRH16_SM86

namespace pairh16_sm86 {
namespace {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 900)
#define PAIRH16_DEV 1
#else
#define PAIRH16_DEV 0
#endif

constexpr int C = 128;
constexpr int NQ = 512;

#if PAIRH16_DEV
constexpr int KS = 8;
constexpr float LOG2E = 1.44269504088896340736f;
constexpr size_t SMEM_TOUT_TIN_H16 = 49152;
constexpr size_t SMEM_TOUT_GIN_H16 = 49152;
constexpr size_t SMEM_GOUT_GIN_H16 = 49152;
__device__ __forceinline__ uint32_t su(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(su(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
}

__device__ __forceinline__ void cpAsync16Ca(void* dst, const void* src, bool ok) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(su(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
}

__device__ __forceinline__ void cpCommit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)) : "memory");
}

__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)) : "memory");
}

__device__ __forceinline__ void mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma16816f(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float sigmH(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}

__device__ __forceinline__ uint32_t packH2(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  uint32_t u;
  std::memcpy(&u, &h, 4);
  return u;
}

__device__ __forceinline__ uint32_t h2NonFin(uint32_t u) {
  return ((u & 0x7C00u) == 0x7C00u) | ((u & 0x7C000000u) == 0x7C000000u);
}

__device__ __forceinline__ float2 u32ToF2(uint32_t u) {
  half2 h;
  std::memcpy(&h, &u, 4);
  return __half22float2(h);
}

template <int NC>
__device__ __forceinline__ int stageSw(int k, int c) {
  if constexpr (NC == 16) {
    return k * 16 + (c ^ (((k >> 2) & 1) << 3));
  } else {
    return k * 32 + (c ^ (((k >> 1) & 3) << 3));
  }
}

__device__ __forceinline__ int sw64(int k, int c) { return k * 64 + (c ^ ((k & 7) << 3)); }
__device__ __forceinline__ int sw128(int r, int c) { return r * 128 + (c ^ ((r & 7) << 3)); }

__device__ __forceinline__ void q4Transpose(uint32_t (&w)[4], int lane) {
  const bool o1 = (lane & 1) != 0, o2 = (lane & 2) != 0;
  uint32_t r0 = __shfl_xor_sync(0xffffffffu, o1 ? w[0] : w[1], 1);
  uint32_t r1 = __shfl_xor_sync(0xffffffffu, o1 ? w[2] : w[3], 1);
  if (o1) { w[0] = r0; w[2] = r1; } else { w[1] = r0; w[3] = r1; }
  uint32_t s0 = __shfl_xor_sync(0xffffffffu, o2 ? w[0] : w[2], 2);
  uint32_t s1 = __shfl_xor_sync(0xffffffffu, o2 ? w[1] : w[3], 2);
  if (o2) { w[0] = s0; w[1] = s1; } else { w[2] = s0; w[3] = s1; }
}

template <class PT>
__device__ __forceinline__ float4 pairLd4(const float* p, size_t i) {
  if constexpr (std::is_same_v<PT, float>) {
    return *reinterpret_cast<const float4*>(p + i);
  } else {
    const uint2 w = *reinterpret_cast<const uint2*>(reinterpret_cast<const PT*>(p) + i);
    P162 a2, b2;
    std::memcpy(&a2, &w.x, 4);
    std::memcpy(&b2, &w.y, 4);
    const float2 a = p2f(a2), b = p2f(b2);
    return make_float4(a.x, a.y, b.x, b.y);
  }
}

__device__ __forceinline__ int csShift(float ss, float ob, float maxW) {
  const float B = 1.01f * (sqrtf((float)C * ss) + ob);
  int s = 0;
  if (B > 0.f && B < 3.0e38f && isfinite(maxW)) {
    const int e = (int)((__float_as_uint(B) >> 23) & 0xFFu) - 127;
    s = e - 10;
    if (maxW > 0.f) {
      const int ew = (int)((__float_as_uint(maxW) >> 23) & 0xFFu) - 127;
      if (s < ew - 14) s = ew - 14;
    }
    if (s < -14) s = -14;
    if (s > 14) s = 14;
  }
  return s;
}
#endif

// -----------------------------------------------------------------------------
// Weight packers (1 warp per column, Cauchy-Schwarz power-of-2 prescaling)
// -----------------------------------------------------------------------------
__global__ void packTriInK(const half* __restrict__ Wp, const half* __restrict__ Wgate,
                           const half* __restrict__ Wg, const float* __restrict__ lnS,
                           const float* __restrict__ lnO, half* __restrict__ wtSc,
                           float* __restrict__ colUnsc) {
#if PAIRH16_DEV
  const int col = (int)(blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
  const int lane = (int)threadIdx.x & 31;
  if (col >= 5 * C) return;
  const int part = (col < 2 * C) ? 0 : ((col < 4 * C) ? 1 : 2);
  const int lc = (part == 0) ? col : ((part == 1) ? col - 2 * C : col - 4 * C);
  const half* srcW = (part == 0) ? Wp : ((part == 1) ? Wgate : Wg);
  const int ld = (part < 2) ? (2 * C) : C;
  float ss = 0.f, ob = 0.f, maxW = 0.f;
  for (int k = lane; k < C; k += 32) {
    const float w = __half2float(srcW[(size_t)k * ld + lc]);
    const float gw = lnS[k] * w;
    ss = fmaf(gw, gw, ss);
    ob += fabsf(lnO[k] * w);
    maxW = fmaxf(maxW, fabsf(w));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    ss += __shfl_xor_sync(0xffffffffu, ss, o);
    ob += __shfl_xor_sync(0xffffffffu, ob, o);
    maxW = fmaxf(maxW, __shfl_xor_sync(0xffffffffu, maxW, o));
  }
  const int s = csShift(ss, ob, maxW);
  const float mulW = __uint_as_float((uint32_t)(127 - s) << 23);
  if (lane == 0) colUnsc[col] = __uint_as_float((uint32_t)(127 + s) << 23);
  constexpr int NC = 16;
  const int tile = lc / NC, inTile = lc % NC;
  const size_t segOff = (size_t)(part == 0 ? 0 : (part == 1 ? 2 * C * C : 4 * C * C)) +
                        (size_t)tile * C * NC + inTile;
  for (int k = lane; k < C; k += 32) {
    wtSc[segOff + (size_t)k * NC] = __float2half(__half2float(srcW[(size_t)k * ld + lc]) * mulW);
  }
#else
  (void)Wp; (void)Wgate; (void)Wg; (void)lnS; (void)lnO; (void)wtSc; (void)colUnsc;
#endif
}

__global__ void packWoutK(const half* __restrict__ Wout, const float* __restrict__ cnScale,
                          const float* __restrict__ cnOffset, half* __restrict__ woutSc,
                          float* __restrict__ colUnsc) {
#if PAIRH16_DEV
  const int col = (int)(blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
  const int lane = (int)threadIdx.x & 31;
  if (col >= C) return;
  float ss = 0.f, ob = 0.f, maxW = 0.f;
  for (int k = lane; k < C; k += 32) {
    const float w = __half2float(Wout[(size_t)k * C + col]);
    const float gw = cnScale[k] * w;
    ss = fmaf(gw, gw, ss);
    ob += fabsf(cnOffset[k] * w);
    maxW = fmaxf(maxW, fabsf(w));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    ss += __shfl_xor_sync(0xffffffffu, ss, o);
    ob += __shfl_xor_sync(0xffffffffu, ob, o);
    maxW = fmaxf(maxW, __shfl_xor_sync(0xffffffffu, maxW, o));
  }
  const int s = csShift(ss, ob, maxW);
  const float mulW = __uint_as_float((uint32_t)(127 - s) << 23);
  if (lane == 0) colUnsc[col] = __uint_as_float((uint32_t)(127 + s) << 23);
  // Layout matches triangleOutTiles(Wout, 128, 32): [4][128][32]
  const int tile = col >> 5, inTile = col & 31;
  const size_t base = (size_t)tile * C * 32 + inTile;
  for (int k = lane; k < C; k += 32) {
    woutSc[base + (size_t)k * 32] = __float2half(__half2float(Wout[(size_t)k * C + col]) * mulW);
  }
#else
  (void)Wout; (void)cnScale; (void)cnOffset; (void)woutSc; (void)colUnsc;
#endif
}

__global__ void packWqK(const half* __restrict__ Wq, const float* __restrict__ gLnScale,
                        const float* __restrict__ gLnOffset, half* __restrict__ wqSc,
                        float* __restrict__ colUnsc) {
#if PAIRH16_DEV
  const int col = (int)(blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
  const int lane = (int)threadIdx.x & 31;
  if (col >= NQ) return;
  float ss = 0.f, ob = 0.f, maxW = 0.f;
  for (int k = lane; k < C; k += 32) {
    const float w = __half2float(Wq[(size_t)k * NQ + col]);
    const float gw = gLnScale[k] * w;
    ss = fmaf(gw, gw, ss);
    ob += fabsf(gLnOffset[k] * w);
    maxW = fmaxf(maxW, fabsf(w));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    ss += __shfl_xor_sync(0xffffffffu, ss, o);
    ob += __shfl_xor_sync(0xffffffffu, ob, o);
    maxW = fmaxf(maxW, __shfl_xor_sync(0xffffffffu, maxW, o));
  }
  const int s = csShift(ss, ob, maxW);
  const float mulW = __uint_as_float((uint32_t)(127 - s) << 23);
  if (lane == 0) colUnsc[col] = __uint_as_float((uint32_t)(127 + s) << 23);
  for (int k = lane; k < C; k += 32) {
    wqSc[(size_t)k * NQ + col] = __float2half(__half2float(Wq[(size_t)k * NQ + col]) * mulW);
  }
#else
  (void)Wq; (void)gLnScale; (void)gLnOffset; (void)wqSc; (void)colUnsc;
#endif
}

// -----------------------------------------------------------------------------
// Kernel 1: triInH16Sm86K — CuBeans-evolved 4-warp R=64 4-CTA/SM (20 KB static SMEM)
// -----------------------------------------------------------------------------
template <class PT>
__global__ void __launch_bounds__(128, 4)
triInH16Sm86K(const float* __restrict__ pair, const float* __restrict__ mask,
              const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
              const half* __restrict__ Wt, const float* __restrict__ scCol,
              __nv_bfloat16* __restrict__ aOut, __nv_bfloat16* __restrict__ bOut,
              half* __restrict__ t2Out, int n, int np, size_t cs, int ab1,
              unsigned* __restrict__ ovf) {
#if PAIRH16_DEV
  constexpr int WARPS = 4, NTH = 128, R = 64, NC = 16, CH = 8, LDX = C + 8, LDT = R + 8;
  constexpr size_t STAGE = (size_t)2 * C * NC * 2; // 8,192 B
  constexpr size_t SMEM_BYTES = 20480;             // max(64*136*2=17408, 2*8192 + 2*8*72*2=18688, 2*8192 + 64*32*2=20480)
  __shared__ __align__(16) unsigned char smem[SMEM_BYTES];

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R;
  const size_t pp = (size_t)np * np;
  const unsigned npu = (unsigned)np, nu = (unsigned)n;
  auto pairOf = [&](size_t q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    const unsigned u = (unsigned)q, i = u / npu, j = u - i * npu;
    return (i < nu && j < nu) ? (size_t)i * nu + j : SIZE_MAX;
  };

  half* Xs = reinterpret_cast<half*>(smem);
  {
    float sc[4], of[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { sc[i] = lnScale[4 * lane + i]; of[i] = lnOffset[4 * lane + i]; }
    constexpr int RPW = R / WARPS; // 16 rows/warp
    for (int bi = 0; bi < RPW; ++bi) {
      const int r = warp + bi * WARPS;
      const size_t row = pairOf(row0 + r);
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (row != SIZE_MAX) v = pairLd4<PT>(pair, row * C + 4 * lane);
      float s = (v.x + v.y) + (v.z + v.w);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
      const float mean = s * (1.f / 128.f);
      const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
      float var = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) var += __shfl_xor_sync(0xffffffffu, var, o);
      const float inv = rsqrtf(var * (1.f / 128.f) + 1e-5f);
      uint2 out2 = make_uint2(0u, 0u);
      if (row != SIZE_MAX) {
        const half2 o0 = __floats2half2_rn(d0 * inv * sc[0] + of[0], d1 * inv * sc[1] + of[1]);
        const half2 o1 = __floats2half2_rn(d2 * inv * sc[2] + of[2], d3 * inv * sc[3] + of[3]);
        std::memcpy(&out2.x, &o0, 4); std::memcpy(&out2.y, &o1, 4);
      }
      *reinterpret_cast<uint2*>(Xs + r * LDX + 4 * lane) = out2;
    }
  }
  __syncthreads();

  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    ldsm4(xa[ks], Xs + (warp * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
  }
  __syncthreads();

  auto W0 = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * STAGE); };
  auto W1 = [&](int s) { return W0(s) + C * NC; };
  __nv_bfloat16* Ta = reinterpret_cast<__nv_bfloat16*>(smem + 2 * STAGE);
  __nv_bfloat16* Tb = Ta + CH * LDT;

  constexpr int abSteps = C / CH; // 16
  const int nAb = (ab1 > 0 && ab1 < abSteps) ? ab1 : abSteps;
  const int steps = nAb + 4;
  auto stepOf = [&](int it) { return (it < nAb) ? it : (abSteps + (it - nAb)); };

  const int k0 = tid >> 1;      // 0..63
  const int c0_ = (tid & 1) * 8;
  auto issue = [&](int j, int st) {
    half *w0 = W0(st), *w1 = W1(st);
    const half* base = (j < abSteps)
        ? (Wt + (size_t)j * C * NC)
        : (Wt + (size_t)4 * C * C + (size_t)(2 * (j - abSteps)) * C * NC);
    const size_t w1Off = (j < abSteps) ? (size_t)2 * C * C : (size_t)C * NC;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int kr = k0 + i * 64;
      const int dstOff = stageSw<16>(kr, c0_);
      const size_t srcOff = (size_t)kr * NC + c0_;
      cpAsync16(w0 + dstOff, base + srcOff, true);
      cpAsync16(w1 + dstOff, base + srcOff + w1Off, true);
    }
    cpCommit();
  };

  issue(stepOf(0), 0);
  const int lr0 = warp * 16 + g, lr1 = lr0 + 8;
  const size_t pr0 = pairOf(row0 + lr0), pr1 = pairOf(row0 + lr1);
  const float m0 = (pr0 != SIZE_MAX) ? (mask ? mask[pr0] : 1.f) : 0.f;
  const float m1 = (pr1 != SIZE_MAX) ? (mask ? mask[pr1] : 1.f) : 0.f;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int cl = (lane >> 4) * 8;
  uint32_t bad = 0u;

  for (int it = 0; it < steps; ++it) {
    const int j = stepOf(it), st = it & 1;
    const bool gating = (j >= abSteps);
    if (it + 1 < steps) {
      issue(stepOf(it + 1), st ^ 1);
      cpWait<1>();
    } else {
      cpWait<0>();
    }
    __syncthreads();

    const half *w0 = W0(st), *w1 = W1(st);
    uint32_t ph[2][2] = {}, qh[2][2] = {};
    uint32_t f0[4], f1[4];
    ldsm4t(f0, w0 + stageSw<16>(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      ldsm4t(f1, w1 + stageSw<16>(ks * 16 + kl, cl));
      mma16816h(ph[0], xa[ks], f0[0], f0[1]);
      mma16816h(ph[1], xa[ks], f0[2], f0[3]);
      if (ks + 1 < KS) ldsm4t(f0, w0 + stageSw<16>((ks + 1) * 16 + kl, cl));
      mma16816h(qh[0], xa[ks], f1[0], f1[1]);
      mma16816h(qh[1], xa[ks], f1[2], f1[3]);
    }
    const int pCol0 = gating ? (4 * C + 2 * (j - abSteps) * NC + tig * 2) : (j * NC + tig * 2);
    const int qCol0 = gating ? (pCol0 + NC) : (2 * C + pCol0);

    if (!gating) {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const float2 sp = __ldg(reinterpret_cast<const float2*>(scCol + pCol0 + nt * 8));
        const float2 sq = __ldg(reinterpret_cast<const float2*>(scCol + qCol0 + nt * 8));
        if (pr0 != SIZE_MAX) bad |= h2NonFin(ph[nt][0]) | h2NonFin(qh[nt][0]);
        if (pr1 != SIZE_MAX) bad |= h2NonFin(ph[nt][1]) | h2NonFin(qh[nt][1]);
        const float2 fp0 = u32ToF2(ph[nt][0]), fp1 = u32ToF2(ph[nt][1]);
        const float2 fq0 = u32ToF2(qh[nt][0]), fq1 = u32ToF2(qh[nt][1]);
        const int ch = nt * 4 + tig;
        Ta[ch * LDT + lr0] = __float2bfloat16((fp0.x * sp.x) * sigmH(fq0.x * sq.x) * m0);
        Tb[ch * LDT + lr0] = __float2bfloat16((fp0.y * sp.y) * sigmH(fq0.y * sq.y) * m0);
        Ta[ch * LDT + lr1] = __float2bfloat16((fp1.x * sp.x) * sigmH(fq1.x * sq.x) * m1);
        Tb[ch * LDT + lr1] = __float2bfloat16((fp1.y * sp.y) * sigmH(fq1.y * sq.y) * m1);
      }
      __syncthreads();
      // 8 channels x 8 uint4 chunks = 64 stores (first 64 threads)
      if (tid < 64) {
        const int ch0 = tid >> 3, r8 = (tid & 7) * 8;
        if (row0 + r8 < cs) {
          const size_t at = (size_t)(j * CH + ch0) * cs + row0 + r8;
          *reinterpret_cast<uint4*>(aOut + at) = *reinterpret_cast<const uint4*>(Ta + ch0 * LDT + r8);
          *reinterpret_cast<uint4*>(bOut + at) = *reinterpret_cast<const uint4*>(Tb + ch0 * LDT + r8);
        }
      }
      __syncthreads();
    } else {
      const int c0 = 2 * (j - abSteps) * NC;
      half* Ys = reinterpret_cast<half*>(smem + 2 * STAGE);
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const float2 sp = __ldg(reinterpret_cast<const float2*>(scCol + pCol0 + nt * 8));
        const float2 sq = __ldg(reinterpret_cast<const float2*>(scCol + qCol0 + nt * 8));
        if (pr0 != SIZE_MAX) bad |= h2NonFin(ph[nt][0]) | h2NonFin(qh[nt][0]);
        if (pr1 != SIZE_MAX) bad |= h2NonFin(ph[nt][1]) | h2NonFin(qh[nt][1]);
        const float2 fp0 = u32ToF2(ph[nt][0]), fp1 = u32ToF2(ph[nt][1]);
        const float2 fq0 = u32ToF2(qh[nt][0]), fq1 = u32ToF2(qh[nt][1]);
        const uint32_t up0 = (pr0 != SIZE_MAX) ? packH2(fp0.x * sp.x, fp0.y * sp.y) : 0u;
        const uint32_t up1 = (pr1 != SIZE_MAX) ? packH2(fp1.x * sp.x, fp1.y * sp.y) : 0u;
        const uint32_t uq0 = (pr0 != SIZE_MAX) ? packH2(fq0.x * sq.x, fq0.y * sq.y) : 0u;
        const uint32_t uq1 = (pr1 != SIZE_MAX) ? packH2(fq1.x * sq.x, fq1.y * sq.y) : 0u;
        if (pr0 != SIZE_MAX) bad |= h2NonFin(up0) | h2NonFin(uq0);
        if (pr1 != SIZE_MAX) bad |= h2NonFin(up1) | h2NonFin(uq1);
        *reinterpret_cast<uint32_t*>(Ys + lr0 * 32 + nt * 8 + tig * 2) = up0;
        *reinterpret_cast<uint32_t*>(Ys + lr1 * 32 + nt * 8 + tig * 2) = up1;
        *reinterpret_cast<uint32_t*>(Ys + lr0 * 32 + 16 + nt * 8 + tig * 2) = uq0;
        *reinterpret_cast<uint32_t*>(Ys + lr1 * 32 + 16 + nt * 8 + tig * 2) = uq1;
      }
      __syncthreads();
      // 64 rows x 4 uint4 chunks = 256 stores (2 iters x 128 threads)
#pragma unroll
      for (int sIt = 0; sIt < 2; ++sIt) {
        const int u = sIt * NTH + tid;
        const int r = u >> 2, cc = (u & 3) * 8;
        if (row0 + r < pp) {
          *reinterpret_cast<uint4*>(t2Out + (row0 + r) * C + c0 + cc) =
              *reinterpret_cast<const uint4*>(Ys + r * 32 + cc);
        }
      }
      __syncthreads();
    }
  }
  if (__any_sync(0xffffffffu, bad != 0u) && lane == 0 && ovf) {
    atomicExch(ovf, 1u);
  }
#else
  (void)pair; (void)mask; (void)lnScale; (void)lnOffset; (void)Wt; (void)scCol;
  (void)aOut; (void)bOut; (void)t2Out; (void)n; (void)np; (void)cs; (void)ab1; (void)ovf;
#endif
}

// -----------------------------------------------------------------------------
// Kernel 2: toutTinH16Sm86K — TriOut(out) + TriIn(in), C=128 PAIR16, Phase1+Phase2 HMMA.F16
//   8 warps (256t), R=128, 49,152 B SMEM (2 CTAs/SM = 16 warps/SM on sm_86/sm_89)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2)
toutTinH16Sm86K(const __nv_bfloat16* __restrict__ prod,
                const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
                const half* __restrict__ WoutSc, const float* __restrict__ scOut,
                half* __restrict__ t2, float* __restrict__ pair,
                const float* __restrict__ mask,
                const float* __restrict__ inLnScale, const float* __restrict__ inLnOffset,
                const half* __restrict__ WtInSc, const float* __restrict__ scIn,
                __nv_bfloat16* __restrict__ aIn, __nv_bfloat16* __restrict__ bIn,
                int n, int np, size_t cs, int abLim, unsigned* __restrict__ ovf) {
#if PAIRH16_DEV
  constexpr int WARPS = 8, R = 128, NTH = 256, LDP = R + 8, LDT = R + 8;
  constexpr size_t ST_OUT = (size_t)C * 32 * 2;    // 8 KB
  constexpr size_t ST_IN  = (size_t)4 * C * 16 * 2; // 16 KB
  __shared__ __align__(16) unsigned char smem[SMEM_TOUT_TIN_H16];

  __nv_bfloat16* Ps = reinterpret_cast<__nv_bfloat16*>(smem);
  float* stat = reinterpret_cast<float*>(Ps + C * LDP);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R, pp = (size_t)np * np;
  const unsigned npu = (unsigned)np, nu = (unsigned)n;
  auto pairAt = [&](size_t q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    const unsigned u = (unsigned)q, i = u / npu, j = u - i * npu;
    return (i < nu && j < nu) ? (size_t)i * nu + j : SIZE_MAX;
  };

  for (int t = tid; t < C * (R / 8); t += NTH) {
    const int c = t >> 4, r = (t & 15) * 8;
    const size_t row = row0 + r;
    cpAsync16(Ps + c * LDP + r, prod + (size_t)c * cs + (row < cs ? row : 0), row < cs);
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();

  {
    constexpr int W = 8, G = 4;
    auto reduce = [&](float (&s)[G]) {
      s[0] += s[2]; s[1] += s[3]; s[0] += s[1];
      float v = s[0];
      v += __shfl_xor_sync(0xffffffffu, v, 4, W);
      v += __shfl_xor_sync(0xffffffffu, v, 2, W);
      v += __shfl_xor_sync(0xffffffffu, v, 1, W);
      return v;
    };
    for (int base = 0; base < R; base += 2 * WARPS * G) {
      const int r = base + 2 * (warp * G + lane / W);
      uint32_t words[G][4];
#pragma unroll
      for (int j = 0; j < G; ++j) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          words[j][k] = *reinterpret_cast<const uint32_t*>(Ps + (lane % W + W * j + 32 * k) * LDP + r);
        }
      }
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float sum[G] = {}, sq[G] = {};
#pragma unroll
        for (int j = 0; j < G; ++j) {
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            sum[j] += (float)reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e];
          }
        }
        const float mean = reduce(sum) / C;
#pragma unroll
        for (int j = 0; j < G; ++j) {
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float x = (float)reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e] - mean;
            sq[j] += x * x;
          }
        }
        const float var = reduce(sq) / C;
        if (lane % W == 0) { stat[r + e] = mean; stat[R + r + e] = rsqrtf(var + 1e-5f); }
      }
    }
  }
  __syncthreads();

  const int ra = warp * 16 + g, rb = ra + 8;
  const bool liveRa = (pairAt(row0 + ra) != SIZE_MAX);
  const bool liveRb = (pairAt(row0 + rb) != SIZE_MAX);
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  auto nrm = [&](int r, float m, float inv, int k) {
    return ((float)Ps[k * LDP + r] - m) * inv * __ldg(cnScale + k) + __ldg(cnOffset + k);
  };
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k = ks * 16 + 2 * tig;
    xa[ks][0] = liveRa ? packH2(nrm(ra, ma, ia, k),     nrm(ra, ma, ia, k + 1)) : 0u;
    xa[ks][1] = liveRb ? packH2(nrm(rb, mb, ib, k),     nrm(rb, mb, ib, k + 1)) : 0u;
    xa[ks][2] = liveRa ? packH2(nrm(ra, ma, ia, k + 8), nrm(ra, ma, ia, k + 9)) : 0u;
    xa[ks][3] = liveRb ? packH2(nrm(rb, mb, ib, k + 8), nrm(rb, mb, ib, k + 9)) : 0u;
  }
  __syncthreads();

  auto WsOut = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * ST_OUT); };
  auto issueOut = [&](int nC, int st) {
    const int k0 = tid >> 2, c0_ = (tid & 3) * 8;
    half* w = WsOut(st) + stageSw<32>(k0, c0_);
    const half* s = WoutSc + ((size_t)nC * C + k0) * 32 + c0_;
    cpAsync16Ca(w,           s,           true);
    cpAsync16Ca(w + 64 * 32, s + 64 * 32, true);
    cpCommit();
  };
  auto WInSub = [&](int st, int sub, int which) {
    return reinterpret_cast<half*>(smem + (size_t)st * ST_IN + (size_t)(sub * 2 + which) * C * 16 * 2);
  };
  const int abPairs = (abLim + 1) >> 1;
  const int steps = abPairs + 2;
  auto issueInPair = [&](int it, int st) {
    const int k0 = tid >> 1, c0_ = (tid & 1) * 8;
    const int sw0 = stageSw<16>(k0, c0_);
    if (it < abPairs) {
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int j = it * 2 + sub;
        const bool ok = j < abLim;
        const half* base = WtInSc + (size_t)(ok ? j : 0) * C * 16 + (size_t)k0 * 16 + c0_;
        cpAsync16Ca(WInSub(st, sub, 0) + sw0, base, ok);
        cpAsync16Ca(WInSub(st, sub, 1) + sw0, base + (size_t)2 * C * C, ok);
      }
    } else {
      const int tPair = it - abPairs;
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const half* base = WtInSc + (size_t)4 * C * C + (size_t)(tPair * 4 + sub * 2) * C * 16 + (size_t)k0 * 16 + c0_;
        cpAsync16Ca(WInSub(st, sub, 0) + sw0, base, true);
        cpAsync16Ca(WInSub(st, sub, 1) + sw0, base + (size_t)C * 16, true);
      }
    }
    cpCommit();
  };

  issueOut(0, 0);
  uint32_t prIdx[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const size_t row = row0 + warp * 16 + g + 8 * h;
    const size_t pi = pairAt(row);
    prIdx[h] = (pi != SIZE_MAX) ? (uint32_t)pi : 0xFFFFFFFFu;
  }

  uint32_t* zSmem = reinterpret_cast<uint32_t*>(smem + 2 * ST_OUT); // [128][64] packed P162 (32 KB)
  float sumZ[2] = {0.f, 0.f};
  uint32_t bad = 0u;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;

#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint4 pw[2], gw[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (prIdx[h] != 0xFFFFFFFFu) {
        const size_t row = row0 + warp * 16 + g + 8 * h;
        gw[h] = *reinterpret_cast<const uint4*>(t2 + row * C + nC * 32 + tig * 8);
        pw[h] = *reinterpret_cast<const uint4*>(reinterpret_cast<const P16*>(pair) + (size_t)prIdx[h] * C + nC * 32 + tig * 8);
      }
    }
    cpWait<0>();
    __syncthreads();
    if (nC + 1 < 4) issueOut(nC + 1, (nC & 1) ^ 1);
    const half* w = WsOut(nC & 1);
    uint32_t accH[4][2] = {};
    uint32_t fb[2][4];
    ldsm4t(fb[0], w + stageSw<32>(kl, cl));
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const int cur = s & 1, m = 2 * (s & 1);
      if (s + 1 < 16) ldsm4t(fb[cur ^ 1], w + stageSw<32>(((s + 1) >> 1) * 16 + kl, ((s + 1) & 1) * 16 + cl));
      mma16816h(accH[m],     xa[s >> 1], fb[cur][0], fb[cur][1]);
      mma16816h(accH[m + 1], xa[s >> 1], fb[cur][2], fb[cur][3]);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[2][4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float2 sc = __ldg(reinterpret_cast<const float2*>(scOut + nC * 32 + s * 8 + tig * 2));
        if (prIdx[h] != 0xFFFFFFFFu) bad |= h2NonFin(accH[s][h]);
        const float2 fh = u32ToF2(accH[s][h]);
        ov[0][s] = __float_as_uint(fh.x * sc.x);
        ov[1][s] = __float_as_uint(fh.y * sc.y);
      }
      q4Transpose(ov[0], lane);
      q4Transpose(ov[1], lane);
      const int rRow = warp * 16 + g + 8 * h;
      if (prIdx[h] == 0xFFFFFFFFu) {
        *reinterpret_cast<uint4*>(zSmem + rRow * 64 + nC * 16 + tig * 4) = make_uint4(0u, 0u, 0u, 0u);
        continue;
      }
      const uint32_t ps[4] = {pw[h].x, pw[h].y, pw[h].z, pw[h].w};
      const uint32_t gs[4] = {gw[h].x, gw[h].y, gw[h].z, gw[h].w};
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float2 g2 = u32ToF2(gs[s]);
        P162 p2;
        std::memcpy(&p2, &ps[s], 4);
        float2 v = p2f(p2);
        v.x += __uint_as_float(ov[0][s]) * sigmH(g2.x);
        v.y += __uint_as_float(ov[1][s]) * sigmH(g2.y);
        const P162 b = f2p(v.x, v.y);
        std::memcpy(&o[s], &b, 4);
        const float2 zf = p2f(b);
        sumZ[h] += zf.x + zf.y;
      }
      const uint4 out4 = make_uint4(o[0], o[1], o[2], o[3]);
      *reinterpret_cast<uint4*>(zSmem + rRow * 64 + nC * 16 + tig * 4) = out4;
      *reinterpret_cast<uint4*>(reinterpret_cast<P16*>(pair) + (size_t)prIdx[h] * C + nC * 32 + tig * 8) = out4;
    }
  }

  __syncthreads(); // smem[0..16KB) is now FREE; overlap Phase 2 stage 0 with LayerNorm!
  issueInPair(0, 0);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sumZ[h] += __shfl_xor_sync(0xffffffffu, sumZ[h], 1);
    sumZ[h] += __shfl_xor_sync(0xffffffffu, sumZ[h], 2);
  }
  const float mean0 = sumZ[0] * (1.f / 128.f), mean1 = sumZ[1] * (1.f / 128.f);
  const int rRow0 = warp * 16 + g, rRow1 = rRow0 + 8;
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    const uint4 z0 = *reinterpret_cast<const uint4*>(zSmem + rRow0 * 64 + nC * 16 + tig * 4);
    const uint4 z1 = *reinterpret_cast<const uint4*>(zSmem + rRow1 * 64 + nC * 16 + tig * 4);
    const uint32_t a0[4] = {z0.x, z0.y, z0.z, z0.w};
    const uint32_t a1[4] = {z1.x, z1.y, z1.z, z1.w};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      P162 p0, p1;
      std::memcpy(&p0, &a0[s], 4);
      std::memcpy(&p1, &a1[s], 4);
      const float2 v0 = p2f(p0), v1 = p2f(p1);
      const float d0x = v0.x - mean0, d0y = v0.y - mean0;
      const float d1x = v1.x - mean1, d1y = v1.y - mean1;
      q0 += d0x * d0x + d0y * d0y;
      q1 += d1x * d1x + d1y * d1y;
    }
  }
  q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
  q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
  const float inv0 = rsqrtf(q0 * (1.f / 128.f) + 1e-5f);
  const float inv1 = rsqrtf(q1 * (1.f / 128.f) + 1e-5f);
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    const uint4 z0 = *reinterpret_cast<const uint4*>(zSmem + rRow0 * 64 + nC * 16 + tig * 4);
    const uint4 z1 = *reinterpret_cast<const uint4*>(zSmem + rRow1 * 64 + nC * 16 + tig * 4);
    const uint32_t a0[4] = {z0.x, z0.y, z0.z, z0.w};
    const uint32_t a1[4] = {z1.x, z1.y, z1.z, z1.w};
    uint32_t hA[4], hB[4];
    const int cBase = nC * 32 + tig * 8;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float2 sc2 = __ldg(reinterpret_cast<const float2*>(inLnScale + cBase + 2 * s));
      const float2 of2 = __ldg(reinterpret_cast<const float2*>(inLnOffset + cBase + 2 * s));
      P162 p0, p1;
      std::memcpy(&p0, &a0[s], 4);
      std::memcpy(&p1, &a1[s], 4);
      const float2 v0 = p2f(p0), v1 = p2f(p1);
      hA[s] = (prIdx[0] != 0xFFFFFFFFu) ? packH2((v0.x - mean0) * inv0 * sc2.x + of2.x, (v0.y - mean0) * inv0 * sc2.y + of2.y) : 0u;
      hB[s] = (prIdx[1] != 0xFFFFFFFFu) ? packH2((v1.x - mean1) * inv1 * sc2.x + of2.x, (v1.y - mean1) * inv1 * sc2.y + of2.y) : 0u;
    }
    q4Transpose(hA, lane); q4Transpose(hB, lane);
    xa[2 * nC][0] = hA[0];     xa[2 * nC][1] = hB[0];     xa[2 * nC][2] = hA[1];     xa[2 * nC][3] = hB[1];
    xa[2 * nC + 1][0] = hA[2]; xa[2 * nC + 1][1] = hB[2]; xa[2 * nC + 1][2] = hA[3]; xa[2 * nC + 1][3] = hB[3];
  }

  __nv_bfloat16* Ta = reinterpret_cast<__nv_bfloat16*>(smem + 2 * ST_IN);
  __nv_bfloat16* Tb = Ta + 16 * LDT;
  const int lr0 = warp * 16 + g, lr1 = lr0 + 8;
  const size_t pM0 = pairAt(row0 + lr0), pM1 = pairAt(row0 + lr1);
  const float m0 = (pM0 != SIZE_MAX) ? (mask ? mask[pM0] : 1.f) : 0.f;
  const float m1 = (pM1 != SIZE_MAX) ? (mask ? mask[pM1] : 1.f) : 0.f;

  for (int it = 0; it < steps; ++it) {
    const int st = it & 1;
    cpWait<0>();
    __syncthreads();
    if (it + 1 < steps) issueInPair(it + 1, st ^ 1);
    if (it < abPairs) {
#pragma unroll 1
      for (int sub = 0; sub < 2; ++sub) {
        const int j = 2 * it + sub;
        if (j >= abLim) break;
        const half *w0 = WInSub(st, sub, 0), *w1 = WInSub(st, sub, 1);
        uint32_t ph[2][2] = {}, qh[2][2] = {};
        uint32_t f0[4], f1[4];
        ldsm4t(f0, w0 + stageSw<16>(kl, cl));
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          ldsm4t(f1, w1 + stageSw<16>(ks * 16 + kl, cl));
          mma16816h(ph[0], xa[ks], f0[0], f0[1]); mma16816h(ph[1], xa[ks], f0[2], f0[3]);
          if (ks + 1 < KS) ldsm4t(f0, w0 + stageSw<16>((ks + 1) * 16 + kl, cl));
          mma16816h(qh[0], xa[ks], f1[0], f1[1]); mma16816h(qh[1], xa[ks], f1[2], f1[3]);
        }
        const int pCol0 = j * 16 + tig * 2;
        const int qCol0 = 2 * C + pCol0;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const float2 sp = __ldg(reinterpret_cast<const float2*>(scIn + pCol0 + nt * 8));
          const float2 sq = __ldg(reinterpret_cast<const float2*>(scIn + qCol0 + nt * 8));
          if (prIdx[0] != 0xFFFFFFFFu) bad |= h2NonFin(ph[nt][0]) | h2NonFin(qh[nt][0]);
          if (prIdx[1] != 0xFFFFFFFFu) bad |= h2NonFin(ph[nt][1]) | h2NonFin(qh[nt][1]);
          const float2 fp0 = u32ToF2(ph[nt][0]), fp1 = u32ToF2(ph[nt][1]);
          const float2 fq0 = u32ToF2(qh[nt][0]), fq1 = u32ToF2(qh[nt][1]);
          const int ch = sub * 8 + nt * 4 + tig;
          Ta[ch * LDT + lr0] = __float2bfloat16((fp0.x * sp.x) * sigmH(fq0.x * sq.x) * m0);
          Tb[ch * LDT + lr0] = __float2bfloat16((fp0.y * sp.y) * sigmH(fq0.y * sq.y) * m0);
          Ta[ch * LDT + lr1] = __float2bfloat16((fp1.x * sp.x) * sigmH(fq1.x * sq.x) * m1);
          Tb[ch * LDT + lr1] = __float2bfloat16((fp1.y * sp.y) * sigmH(fq1.y * sq.y) * m1);
        }
      }
      __syncthreads();
      uint32_t stTid;
      asm volatile("mov.u32 %0, %%tid.x;" : "=r"(stTid));
      const int ch0 = (int)(stTid >> 4), r8 = (int)((stTid & 15u) * 8u);
      const int chGlob = it * 16 + ch0;
      if (chGlob < abLim * 8 && row0 + r8 < cs) {
        const size_t at = (size_t)chGlob * cs + row0 + r8;
        *reinterpret_cast<uint4*>(aIn + at) = *reinterpret_cast<const uint4*>(Ta + ch0 * LDT + r8);
        *reinterpret_cast<uint4*>(bIn + at) = *reinterpret_cast<const uint4*>(Tb + ch0 * LDT + r8);
      }
    } else {
      const int tPair = it - abPairs;
#pragma unroll 1
      for (int sub = 0; sub < 2; ++sub) {
        const half *w0 = WInSub(st, sub, 0), *w1 = WInSub(st, sub, 1);
        uint32_t ph[2][2] = {}, qh[2][2] = {};
        uint32_t f0[4], f1[4];
        ldsm4t(f0, w0 + stageSw<16>(kl, cl));
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          ldsm4t(f1, w1 + stageSw<16>(ks * 16 + kl, cl));
          mma16816h(ph[0], xa[ks], f0[0], f0[1]); mma16816h(ph[1], xa[ks], f0[2], f0[3]);
          if (ks + 1 < KS) ldsm4t(f0, w0 + stageSw<16>((ks + 1) * 16 + kl, cl));
          mma16816h(qh[0], xa[ks], f1[0], f1[1]); mma16816h(qh[1], xa[ks], f1[2], f1[3]);
        }
        const int c0 = (tPair * 2 + sub) * 32;
        const int gCol0 = 4 * C + c0 + tig * 2;
        uint32_t wA[4], wB[4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          const float2 sp = __ldg(reinterpret_cast<const float2*>(scIn + gCol0 + nt * 8));
          const float2 sq = __ldg(reinterpret_cast<const float2*>(scIn + gCol0 + 16 + nt * 8));
          if (prIdx[0] != 0xFFFFFFFFu) bad |= h2NonFin(ph[nt][0]) | h2NonFin(qh[nt][0]);
          if (prIdx[1] != 0xFFFFFFFFu) bad |= h2NonFin(ph[nt][1]) | h2NonFin(qh[nt][1]);
          const float2 fp0 = u32ToF2(ph[nt][0]), fp1 = u32ToF2(ph[nt][1]);
          const float2 fq0 = u32ToF2(qh[nt][0]), fq1 = u32ToF2(qh[nt][1]);
          wA[nt]     = (prIdx[0] != 0xFFFFFFFFu) ? packH2(fp0.x * sp.x, fp0.y * sp.y) : 0u;
          wB[nt]     = (prIdx[1] != 0xFFFFFFFFu) ? packH2(fp1.x * sp.x, fp1.y * sp.y) : 0u;
          wA[nt + 2] = (prIdx[0] != 0xFFFFFFFFu) ? packH2(fq0.x * sq.x, fq0.y * sq.y) : 0u;
          wB[nt + 2] = (prIdx[1] != 0xFFFFFFFFu) ? packH2(fq1.x * sq.x, fq1.y * sq.y) : 0u;
          if (prIdx[0] != 0xFFFFFFFFu) bad |= h2NonFin(wA[nt]) | h2NonFin(wA[nt + 2]);
          if (prIdx[1] != 0xFFFFFFFFu) bad |= h2NonFin(wB[nt]) | h2NonFin(wB[nt + 2]);
        }
        q4Transpose(wA, lane); q4Transpose(wB, lane);
        const size_t rA = row0 + lr0, rB = row0 + lr1;
        if (rA < pp) *reinterpret_cast<uint4*>(t2 + rA * C + c0 + tig * 8) = make_uint4(wA[0], wA[1], wA[2], wA[3]);
        if (rB < pp) *reinterpret_cast<uint4*>(t2 + rB * C + c0 + tig * 8) = make_uint4(wB[0], wB[1], wB[2], wB[3]);
      }
    }
  }
  if (__any_sync(0xffffffffu, bad != 0u) && lane == 0 && ovf) {
    atomicExch(ovf, 1u);
  }
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)WoutSc; (void)scOut; (void)t2; (void)pair;
  (void)mask; (void)inLnScale; (void)inLnOffset; (void)WtInSc; (void)scIn; (void)aIn; (void)bIn;
  (void)n; (void)np; (void)cs; (void)abLim; (void)ovf;
#endif
}

// -----------------------------------------------------------------------------
// Kernel 3: toutGinH16Sm86K — TriOut(in) + GridRow In (+bias), C=128 PAIR16
//   8 warps (256t), R=128, 49,152 B SMEM (2 CTAs/SM), Phase1 Wout + Phase2 Wq HMMA.F16, Wb exact F32
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2)
toutGinH16Sm86K(const __nv_bfloat16* __restrict__ prod,
                const float* __restrict__ cnScale, const float* __restrict__ cnOffset,
                const half* __restrict__ WoutSc, const float* __restrict__ scOut,
                const half* __restrict__ t2In, float* __restrict__ pair,
                const float* __restrict__ gLnScale, const float* __restrict__ gLnOffset,
                const half* __restrict__ WqSc, const float* __restrict__ scQ,
                const half* __restrict__ Wb, const float* __restrict__ qb,
                half* __restrict__ qkvgOut, half* __restrict__ biasOut,
                int n, int np, size_t cs, int heads, int biasStride, unsigned* __restrict__ ovf) {
#if PAIRH16_DEV
  constexpr int WARPS = 8, R = 128, NTH = 256, LDP = R + 8, NC_G = 64;
  constexpr size_t ST_OUT = (size_t)C * 32 * 2;   // 8 KB
  constexpr size_t ST_G   = (size_t)C * NC_G * 2; // 16 KB (3 stages = 48 KB)
  __shared__ __align__(16) unsigned char smem[SMEM_TOUT_GIN_H16];

  __nv_bfloat16* Ps = reinterpret_cast<__nv_bfloat16*>(smem);
  float* stat = reinterpret_cast<float*>(Ps + C * LDP);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R, pp = (size_t)np * np;
  const unsigned npu = (unsigned)np, nu = (unsigned)n;
  auto pairAt = [&](size_t q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    const unsigned u = (unsigned)q, i = u / npu, j = u - i * npu;
    return (i < nu && j < nu) ? (size_t)i * nu + j : SIZE_MAX;
  };

  for (int t = tid; t < C * (R / 8); t += NTH) {
    const int c = t >> 4, r = (t & 15) * 8;
    const size_t row = row0 + r;
    cpAsync16(Ps + c * LDP + r, prod + (size_t)c * cs + (row < cs ? row : 0), row < cs);
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();

  {
    constexpr int W = 8, G = 4;
    auto reduce = [&](float (&s)[G]) {
      s[0] += s[2]; s[1] += s[3]; s[0] += s[1];
      float v = s[0];
      v += __shfl_xor_sync(0xffffffffu, v, 4, W);
      v += __shfl_xor_sync(0xffffffffu, v, 2, W);
      v += __shfl_xor_sync(0xffffffffu, v, 1, W);
      return v;
    };
    for (int base = 0; base < R; base += 2 * WARPS * G) {
      const int r = base + 2 * (warp * G + lane / W);
      uint32_t words[G][4];
#pragma unroll
      for (int j = 0; j < G; ++j) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          words[j][k] = *reinterpret_cast<const uint32_t*>(Ps + (lane % W + W * j + 32 * k) * LDP + r);
        }
      }
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float sum[G] = {}, sq[G] = {};
#pragma unroll
        for (int j = 0; j < G; ++j) {
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            sum[j] += (float)reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e];
          }
        }
        const float mean = reduce(sum) / C;
#pragma unroll
        for (int j = 0; j < G; ++j) {
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float x = (float)reinterpret_cast<const __nv_bfloat16*>(&words[j][k])[e] - mean;
            sq[j] += x * x;
          }
        }
        const float var = reduce(sq) / C;
        if (lane % W == 0) { stat[r + e] = mean; stat[R + r + e] = rsqrtf(var + 1e-5f); }
      }
    }
  }
  __syncthreads();

  const int ra = warp * 16 + g, rb = ra + 8;
  const bool liveRa = (pairAt(row0 + ra) != SIZE_MAX);
  const bool liveRb = (pairAt(row0 + rb) != SIZE_MAX);
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  auto nrm = [&](int r, float m, float inv, int k) {
    return ((float)Ps[k * LDP + r] - m) * inv * __ldg(cnScale + k) + __ldg(cnOffset + k);
  };
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k = ks * 16 + 2 * tig;
    xa[ks][0] = liveRa ? packH2(nrm(ra, ma, ia, k),     nrm(ra, ma, ia, k + 1)) : 0u;
    xa[ks][1] = liveRb ? packH2(nrm(rb, mb, ib, k),     nrm(rb, mb, ib, k + 1)) : 0u;
    xa[ks][2] = liveRa ? packH2(nrm(ra, ma, ia, k + 8), nrm(ra, ma, ia, k + 9)) : 0u;
    xa[ks][3] = liveRb ? packH2(nrm(rb, mb, ib, k + 8), nrm(rb, mb, ib, k + 9)) : 0u;
  }
  __syncthreads();

  auto WsOut = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * ST_OUT); };
  auto issueOut = [&](int nC, int st) {
    const int k0 = tid >> 2, c0_ = (tid & 3) * 8;
    half* w = WsOut(st) + stageSw<32>(k0, c0_);
    const half* s = WoutSc + ((size_t)nC * C + k0) * 32 + c0_;
    cpAsync16Ca(w,           s,           true);
    cpAsync16Ca(w + 64 * 32, s + 64 * 32, true);
    cpCommit();
  };
  auto WsG = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * ST_G); };
  auto issueG = [&](int j, int st) {
    const int k0 = tid >> 3, c0 = (tid & 7) * 8;
    half* w = WsG(st);
    const half* s = WqSc + (size_t)k0 * NQ + j * NC_G + c0;
#pragma unroll
    for (int it = 0; it < 4; ++it) cpAsync16Ca(w + sw64(k0 + it * 32, c0), s + (size_t)it * 32 * NQ, true);
    cpCommit();
  };

  issueOut(0, 0);
  uint32_t prIdx[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const size_t row = row0 + warp * 16 + g + 8 * h;
    const size_t pi = pairAt(row);
    prIdx[h] = (pi != SIZE_MAX) ? (uint32_t)pi : 0xFFFFFFFFu;
  }

  uint32_t* zSmem = reinterpret_cast<uint32_t*>(smem + 2 * ST_OUT); // [128][64] packed P162 (32 KB)
  float sumZ[2] = {0.f, 0.f};
  uint32_t bad = 0u;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;

#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    uint4 pw[2], gw[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (prIdx[h] != 0xFFFFFFFFu) {
        const size_t row = row0 + warp * 16 + g + 8 * h;
        gw[h] = *reinterpret_cast<const uint4*>(t2In + row * C + nC * 32 + tig * 8);
        pw[h] = *reinterpret_cast<const uint4*>(reinterpret_cast<const P16*>(pair) + (size_t)prIdx[h] * C + nC * 32 + tig * 8);
      }
    }
    cpWait<0>();
    __syncthreads();
    if (nC + 1 < 4) issueOut(nC + 1, (nC & 1) ^ 1);
    const half* w = WsOut(nC & 1);
    uint32_t accH[4][2] = {};
    uint32_t fb[2][4];
    ldsm4t(fb[0], w + stageSw<32>(kl, cl));
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      const int cur = s & 1, m = 2 * (s & 1);
      if (s + 1 < 16) ldsm4t(fb[cur ^ 1], w + stageSw<32>(((s + 1) >> 1) * 16 + kl, ((s + 1) & 1) * 16 + cl));
      mma16816h(accH[m],     xa[s >> 1], fb[cur][0], fb[cur][1]);
      mma16816h(accH[m + 1], xa[s >> 1], fb[cur][2], fb[cur][3]);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[2][4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float2 sc = __ldg(reinterpret_cast<const float2*>(scOut + nC * 32 + s * 8 + tig * 2));
        if (prIdx[h] != 0xFFFFFFFFu) bad |= h2NonFin(accH[s][h]);
        const float2 fh = u32ToF2(accH[s][h]);
        ov[0][s] = __float_as_uint(fh.x * sc.x);
        ov[1][s] = __float_as_uint(fh.y * sc.y);
      }
      q4Transpose(ov[0], lane);
      q4Transpose(ov[1], lane);
      const int rRow = warp * 16 + g + 8 * h;
      if (prIdx[h] == 0xFFFFFFFFu) {
        *reinterpret_cast<uint4*>(zSmem + rRow * 64 + nC * 16 + tig * 4) = make_uint4(0u, 0u, 0u, 0u);
        continue;
      }
      const uint32_t ps[4] = {pw[h].x, pw[h].y, pw[h].z, pw[h].w};
      const uint32_t gs[4] = {gw[h].x, gw[h].y, gw[h].z, gw[h].w};
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const float2 g2 = u32ToF2(gs[s]);
        P162 p2;
        std::memcpy(&p2, &ps[s], 4);
        float2 v = p2f(p2);
        v.x += __uint_as_float(ov[0][s]) * sigmH(g2.x);
        v.y += __uint_as_float(ov[1][s]) * sigmH(g2.y);
        const P162 b = f2p(v.x, v.y);
        std::memcpy(&o[s], &b, 4);
        const float2 zf = p2f(b);
        sumZ[h] += zf.x + zf.y;
      }
      const uint4 out4 = make_uint4(o[0], o[1], o[2], o[3]);
      *reinterpret_cast<uint4*>(zSmem + rRow * 64 + nC * 16 + tig * 4) = out4;
      *reinterpret_cast<uint4*>(reinterpret_cast<P16*>(pair) + (size_t)prIdx[h] * C + nC * 32 + tig * 8) = out4;
    }
  }

  __syncthreads(); // smem[0..16KB) is now FREE; overlap Wq stage 0 with LayerNorm!
  issueG(0, 0);

#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sumZ[h] += __shfl_xor_sync(0xffffffffu, sumZ[h], 1);
    sumZ[h] += __shfl_xor_sync(0xffffffffu, sumZ[h], 2);
  }
  const float mean0 = sumZ[0] * (1.f / 128.f), mean1 = sumZ[1] * (1.f / 128.f);
  const int rRow0 = warp * 16 + g, rRow1 = rRow0 + 8;
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    const uint4 z0 = *reinterpret_cast<const uint4*>(zSmem + rRow0 * 64 + nC * 16 + tig * 4);
    const uint4 z1 = *reinterpret_cast<const uint4*>(zSmem + rRow1 * 64 + nC * 16 + tig * 4);
    const uint32_t a0[4] = {z0.x, z0.y, z0.z, z0.w};
    const uint32_t a1[4] = {z1.x, z1.y, z1.z, z1.w};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      P162 p0, p1;
      std::memcpy(&p0, &a0[s], 4);
      std::memcpy(&p1, &a1[s], 4);
      const float2 v0 = p2f(p0), v1 = p2f(p1);
      const float d0x = v0.x - mean0, d0y = v0.y - mean0;
      const float d1x = v1.x - mean1, d1y = v1.y - mean1;
      q0 += d0x * d0x + d0y * d0y;
      q1 += d1x * d1x + d1y * d1y;
    }
  }
  q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
  q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
  const float inv0 = rsqrtf(q0 * (1.f / 128.f) + 1e-5f);
  const float inv1 = rsqrtf(q1 * (1.f / 128.f) + 1e-5f);
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    const uint4 z0 = *reinterpret_cast<const uint4*>(zSmem + rRow0 * 64 + nC * 16 + tig * 4);
    const uint4 z1 = *reinterpret_cast<const uint4*>(zSmem + rRow1 * 64 + nC * 16 + tig * 4);
    const uint32_t a0[4] = {z0.x, z0.y, z0.z, z0.w};
    const uint32_t a1[4] = {z1.x, z1.y, z1.z, z1.w};
    uint32_t hA[4], hB[4];
    const int cBase = nC * 32 + tig * 8;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float2 sc2 = __ldg(reinterpret_cast<const float2*>(gLnScale + cBase + 2 * s));
      const float2 of2 = __ldg(reinterpret_cast<const float2*>(gLnOffset + cBase + 2 * s));
      P162 p0, p1;
      std::memcpy(&p0, &a0[s], 4);
      std::memcpy(&p1, &a1[s], 4);
      const float2 v0 = p2f(p0), v1 = p2f(p1);
      hA[s] = (prIdx[0] != 0xFFFFFFFFu) ? packH2((v0.x - mean0) * inv0 * sc2.x + of2.x, (v0.y - mean0) * inv0 * sc2.y + of2.y) : 0u;
      hB[s] = (prIdx[1] != 0xFFFFFFFFu) ? packH2((v1.x - mean1) * inv1 * sc2.x + of2.x, (v1.y - mean1) * inv1 * sc2.y + of2.y) : 0u;
    }
    q4Transpose(hA, lane); q4Transpose(hB, lane);
    xa[2 * nC][0] = hA[0];     xa[2 * nC][1] = hB[0];     xa[2 * nC][2] = hA[1];     xa[2 * nC][3] = hB[1];
    xa[2 * nC + 1][0] = hA[2]; xa[2 * nC + 1][1] = hB[2]; xa[2 * nC + 1][2] = hA[3]; xa[2 * nC + 1][3] = hB[3];
  }

  __syncthreads(); // All warps done reading zSmem; WsG(1) and WsG(2) are now FREE!
  issueG(1, 1);
#pragma unroll 1
  for (int j = 0; j < 8; ++j) {
    const int st = j % 3;
    cpWait<1>();
    __syncthreads();
    if (j + 2 < 8) {
      issueG(j + 2, (j + 2) % 3);
    } else if (j == 6) {
      const int kb0 = tid >> 1, cb0 = (tid & 1) * 8;
      half* Wbs = WsG(2);
      cpAsync16Ca(Wbs + stageSw<16>(kb0, cb0), Wb + (size_t)kb0 * 16 + cb0, true);
      cpCommit();
    }
    const half* w = WsG(st);
    uint32_t accH[8][2] = {};
    uint32_t f[2][4];
    ldsm4t(f[0], w + sw64(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int cur = (ks * 4 + n2) & 1;
        if (n2 + 1 < 4) ldsm4t(f[cur ^ 1], w + sw64(ks * 16 + kl, (n2 + 1) * 16 + cl));
        else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + sw64((ks + 1) * 16 + kl, cl));
        mma16816h(accH[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
        mma16816h(accH[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
    if (__any_sync(0xffffffffu, prIdx[0] != 0xFFFFFFFFu || prIdx[1] != 0xFFFFFFFFu)) {
#pragma unroll
      for (int h4 = 0; h4 < 2; ++h4) {
        uint32_t wA[4], wB[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int nt = h4 * 4 + q;
          const float2 sc = __ldg(reinterpret_cast<const float2*>(scQ + j * 64 + nt * 8 + tig * 2));
          if (prIdx[0] != 0xFFFFFFFFu) bad |= h2NonFin(accH[nt][0]);
          if (prIdx[1] != 0xFFFFFFFFu) bad |= h2NonFin(accH[nt][1]);
          float2 f0 = u32ToF2(accH[nt][0]), f1 = u32ToF2(accH[nt][1]);
          f0.x *= sc.x; f0.y *= sc.y; f1.x *= sc.x; f1.y *= sc.y;
          if (qb && j >= 6) {
            const float2 qbv = __ldg(reinterpret_cast<const float2*>(qb + (j - 6) * 64 + nt * 8 + tig * 2));
            f0.x += qbv.x; f0.y += qbv.y;
            f1.x += qbv.x; f1.y += qbv.y;
          }
          wA[q] = (prIdx[0] != 0xFFFFFFFFu) ? packH2(f0.x, f0.y) : 0u;
          wB[q] = (prIdx[1] != 0xFFFFFFFFu) ? packH2(f1.x, f1.y) : 0u;
          if (prIdx[0] != 0xFFFFFFFFu) bad |= h2NonFin(wA[q]);
          if (prIdx[1] != 0xFFFFFFFFu) bad |= h2NonFin(wB[q]);
        }
        q4Transpose(wA, lane); q4Transpose(wB, lane);
        const int col = j * NC_G + h4 * 32 + tig * 8;
        if (prIdx[0] != 0xFFFFFFFFu) *reinterpret_cast<uint4*>(qkvgOut + (size_t)prIdx[0] * NQ + col) = make_uint4(wA[0], wA[1], wA[2], wA[3]);
        if (prIdx[1] != 0xFFFFFFFFu) *reinterpret_cast<uint4*>(qkvgOut + (size_t)prIdx[1] * NQ + col) = make_uint4(wB[0], wB[1], wB[2], wB[3]);
      }
    }
  }
  cpWait<0>();
  __syncthreads();
  const half* Wbs = WsG(2);
  float bacc[2][4] = {};
  uint32_t fb[2][4];
  ldsm4t(fb[0], Wbs + stageSw<16>(kl, cl));
  if (heads <= 8) {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fb[cur ^ 1], Wbs + stageSw<16>((ks + 1) * 16 + kl, cl));
      mma16816f(bacc[0], xa[ks], fb[cur][0], fb[cur][1]);
    }
  } else {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fb[cur ^ 1], Wbs + stageSw<16>((ks + 1) * 16 + kl, cl));
      mma16816f(bacc[0], xa[ks], fb[cur][0], fb[cur][1]);
      mma16816f(bacc[1], xa[ks], fb[cur][2], fb[cur][3]);
    }
  }
  for (int nt = 0; nt < 2; ++nt) {
    const int h0 = nt * 8 + tig * 2;
    if (h0 >= heads) continue;
    auto stB = [&](uint32_t p, float v0, float v1) {
      if (p == 0xFFFFFFFFu) return;
      const unsigned pu = p, pi = pu / nu, pj = pu - pi * nu;
      half* d0 = biasOut + ((size_t)h0 * nu + pi) * biasStride;
      d0[pj] = __float2half(v0 * LOG2E);
      if (biasStride > n && pj + 1 == nu) for (int z = n; z < biasStride; ++z) d0[z] = __float2half(0.f);
      if (h0 + 1 < heads) {
        half* d1 = biasOut + ((size_t)(h0 + 1) * nu + pi) * biasStride;
        d1[pj] = __float2half(v1 * LOG2E);
        if (biasStride > n && pj + 1 == nu) for (int z = n; z < biasStride; ++z) d1[z] = __float2half(0.f);
      }
    };
    stB(prIdx[0], bacc[nt][0], bacc[nt][1]);
    stB(prIdx[1], bacc[nt][2], bacc[nt][3]);
  }
  if (__any_sync(0xffffffffu, bad != 0u) && lane == 0 && ovf) {
    atomicExch(ovf, 1u);
  }
#else
  (void)prod; (void)cnScale; (void)cnOffset; (void)WoutSc; (void)scOut; (void)t2In; (void)pair;
  (void)gLnScale; (void)gLnOffset; (void)WqSc; (void)scQ; (void)Wb; (void)qb;
  (void)qkvgOut; (void)biasOut; (void)n; (void)np; (void)cs; (void)heads; (void)biasStride; (void)ovf;
#endif
}

// -----------------------------------------------------------------------------
// Kernel 4: goutGinH16Sm86K — GridRow Out (F32) + GridCol In (Wq HMMA.F16, Wb F32), C=128 PAIR16
//   8 warps (256t), 16x8 2D tile (R=128), 49,152 B SMEM (2 CTAs/SM)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2)
goutGinH16Sm86K(const half* __restrict__ gatheredRow, const half* __restrict__ WoutRow, const float* __restrict__ obRow,
                float* __restrict__ pair,
                const float* __restrict__ gLnScale, const float* __restrict__ gLnOffset,
                const half* __restrict__ WqColSc, const float* __restrict__ scQCol,
                const half* __restrict__ WbCol, const float* __restrict__ qbCol,
                half* __restrict__ qkvgCol, half* __restrict__ biasCol,
                int n, int heads, int biasStride, bool swapBias, unsigned* __restrict__ ovf) {
#if PAIRH16_DEV
  constexpr int NC_G = 64;
  constexpr size_t ST_G = (size_t)C * NC_G * 2; // 16 KB
  __shared__ __align__(16) unsigned char smem[SMEM_GOUT_GIN_H16];

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const unsigned nu = (unsigned)n;
  auto ijOf = [&](int r, unsigned& iOut, unsigned& jOut) -> bool {
    iOut = blockIdx.y * 16u + (unsigned)(r >> 3);
    jOut = blockIdx.x * 8u + (unsigned)(r & 7);
    return iOut < nu && jOut < nu;
  };
  half* Gs = reinterpret_cast<half*>(smem);
  auto Ws = [&](int st) { return reinterpret_cast<half*>(smem + (size_t)st * ST_G); };
  {
    const int k0 = tid >> 3, c0 = (tid & 7) * 8;
    half* w0 = Ws(2);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      cpAsync16Ca(w0 + sw64(k0 + it * 32, c0), WoutRow + (size_t)(k0 + it * 32) * C + c0, true);
    }
  }
  {
    const int r0_ = tid >> 4, c0 = (tid & 15) * 8;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int r = r0_ + it * 16;
      unsigned ri, rj;
      const bool ok = ijOf(r, ri, rj);
      cpAsync16(Gs + sw128(r, c0), gatheredRow + (ok ? ((size_t)ri * nu + rj) : 0) * C + c0, ok);
    }
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();

  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    ldsm4(xa[ks], Gs + sw128(warp * 16 + (lane & 15), ks * 16 + (lane >> 4) * 8));
  }
  __syncthreads();

  auto issueG = [&](int j, int st) {
    const int k0 = tid >> 3, c0 = (tid & 7) * 8;
    half* w = Ws(st);
    const half* s = WqColSc + (size_t)k0 * NQ + j * NC_G + c0;
#pragma unroll
    for (int it = 0; it < 4; ++it) cpAsync16Ca(w + sw64(k0 + it * 32, c0), s + (size_t)it * 32 * NQ, true);
    cpCommit();
  };
  {
    const int k0 = tid >> 3, c0 = (tid & 7) * 8;
    half* w = Ws(0);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      cpAsync16Ca(w + sw64(k0 + it * 32, c0), WoutRow + (size_t)(k0 + it * 32) * C + 64 + c0, true);
    }
    cpCommit();
  }

  unsigned pi[2], pj[2];
  bool live[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    live[h] = ijOf(warp * 16 + g + 8 * h, pi[h], pj[h]);
  }

  float sumZ[2] = {0.f, 0.f};
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  uint32_t* zSmem0 = reinterpret_cast<uint32_t*>(Ws(1)); // [128][32] packed P162 (cols 0..63), 16 KB
  uint32_t* zSmem1 = reinterpret_cast<uint32_t*>(Ws(2)); // [128][32] packed P162 (cols 64..127), 16 KB

#pragma unroll 1
  for (int hh = 0; hh < 2; ++hh) {
    if (hh == 1) {
      cpWait<0>();
      __syncthreads(); // Ws(0) ready (WoutRow[64..127]); Ws(2) is now FREE for zSmem1!
    }
    const half* w = (hh == 0) ? Ws(2) : Ws(0);
    uint32_t* zDst = (hh == 0) ? zSmem0 : zSmem1;
    float acc[8][4] = {};
    uint32_t f[2][4];
    ldsm4t(f[0], w + sw64(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int cur = (ks * 4 + n2) & 1;
        if (n2 + 1 < 4) ldsm4t(f[cur ^ 1], w + sw64(ks * 16 + kl, (n2 + 1) * 16 + cl));
        else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + sw64((ks + 1) * 16 + kl, cl));
        mma16816f(acc[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
        mma16816f(acc[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
#pragma unroll
    for (int h4 = 0; h4 < 2; ++h4) {
      const int colOff = hh * 64 + h4 * 32 + tig * 8;
      const int zOff = h4 * 16 + tig * 4;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t ov[2][4];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
#pragma unroll
          for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[h4 * 4 + s][2 * h + e]);
          q4Transpose(ov[e], lane);
        }
        const int rRow = warp * 16 + g + 8 * h;
        if (!live[h]) {
          *reinterpret_cast<uint4*>(zDst + rRow * 32 + zOff) = make_uint4(0u, 0u, 0u, 0u);
          continue;
        }
        const size_t rIdx = (size_t)pi[h] * nu + pj[h];
        const uint4 pw = *reinterpret_cast<const uint4*>(reinterpret_cast<const P16*>(pair) + rIdx * C + colOff);
        const uint32_t ps[4] = {pw.x, pw.y, pw.z, pw.w};
        uint32_t o[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          P162 p2;
          std::memcpy(&p2, &ps[s], 4);
          const float2 v = p2f(p2);
          float ox = __uint_as_float(ov[0][s]), oy = __uint_as_float(ov[1][s]);
          if (obRow) {
            const float2 ob = __ldg(reinterpret_cast<const float2*>(obRow + colOff + 2 * s));
            ox += ob.x;
            oy += ob.y;
          }
          const P162 b = f2p(v.x + ox, v.y + oy);
          std::memcpy(&o[s], &b, 4);
          const float2 zf = p2f(b);
          sumZ[h] += zf.x + zf.y;
        }
        const uint4 out4 = make_uint4(o[0], o[1], o[2], o[3]);
        *reinterpret_cast<uint4*>(zDst + rRow * 32 + zOff) = out4;
        *reinterpret_cast<uint4*>(reinterpret_cast<P16*>(pair) + rIdx * C + colOff) = out4;
      }
    }
  }
  __syncthreads(); // Ws(0) is now FREE; issue WqCol stage 0 overlapped with LayerNorm!
  issueG(0, 0);

#pragma unroll
  for (int h = 0; h < 2; ++h) {
    sumZ[h] += __shfl_xor_sync(0xffffffffu, sumZ[h], 1);
    sumZ[h] += __shfl_xor_sync(0xffffffffu, sumZ[h], 2);
  }
  const float mean0 = sumZ[0] * (1.f / 128.f), mean1 = sumZ[1] * (1.f / 128.f);
  const int rRow0 = warp * 16 + g, rRow1 = rRow0 + 8;
  float q0 = 0.f, q1 = 0.f;
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    const uint32_t* zSrc = (nC < 2) ? zSmem0 : zSmem1;
    const int zOff = (nC & 1) * 16 + tig * 4;
    const uint4 z0 = *reinterpret_cast<const uint4*>(zSrc + rRow0 * 32 + zOff);
    const uint4 z1 = *reinterpret_cast<const uint4*>(zSrc + rRow1 * 32 + zOff);
    const uint32_t a0[4] = {z0.x, z0.y, z0.z, z0.w};
    const uint32_t a1[4] = {z1.x, z1.y, z1.z, z1.w};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      P162 p0, p1;
      std::memcpy(&p0, &a0[s], 4);
      std::memcpy(&p1, &a1[s], 4);
      const float2 v0 = p2f(p0), v1 = p2f(p1);
      const float d0x = v0.x - mean0, d0y = v0.y - mean0;
      const float d1x = v1.x - mean1, d1y = v1.y - mean1;
      q0 += d0x * d0x + d0y * d0y;
      q1 += d1x * d1x + d1y * d1y;
    }
  }
  q0 += __shfl_xor_sync(0xffffffffu, q0, 1); q0 += __shfl_xor_sync(0xffffffffu, q0, 2);
  q1 += __shfl_xor_sync(0xffffffffu, q1, 1); q1 += __shfl_xor_sync(0xffffffffu, q1, 2);
  const float inv0 = rsqrtf(q0 * (1.f / 128.f) + 1e-5f);
  const float inv1 = rsqrtf(q1 * (1.f / 128.f) + 1e-5f);
#pragma unroll
  for (int nC = 0; nC < 4; ++nC) {
    const uint32_t* zSrc = (nC < 2) ? zSmem0 : zSmem1;
    const int zOff = (nC & 1) * 16 + tig * 4;
    const uint4 z0 = *reinterpret_cast<const uint4*>(zSrc + rRow0 * 32 + zOff);
    const uint4 z1 = *reinterpret_cast<const uint4*>(zSrc + rRow1 * 32 + zOff);
    const uint32_t a0[4] = {z0.x, z0.y, z0.z, z0.w};
    const uint32_t a1[4] = {z1.x, z1.y, z1.z, z1.w};
    uint32_t hA[4], hB[4];
    const int cBase = nC * 32 + tig * 8;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float2 sc2 = __ldg(reinterpret_cast<const float2*>(gLnScale + cBase + 2 * s));
      const float2 of2 = __ldg(reinterpret_cast<const float2*>(gLnOffset + cBase + 2 * s));
      P162 p0, p1;
      std::memcpy(&p0, &a0[s], 4);
      std::memcpy(&p1, &a1[s], 4);
      const float2 v0 = p2f(p0), v1 = p2f(p1);
      hA[s] = live[0] ? packH2((v0.x - mean0) * inv0 * sc2.x + of2.x, (v0.y - mean0) * inv0 * sc2.y + of2.y) : 0u;
      hB[s] = live[1] ? packH2((v1.x - mean1) * inv1 * sc2.x + of2.x, (v1.y - mean1) * inv1 * sc2.y + of2.y) : 0u;
    }
    q4Transpose(hA, lane); q4Transpose(hB, lane);
    xa[2 * nC][0] = hA[0];     xa[2 * nC][1] = hB[0];     xa[2 * nC][2] = hA[1];     xa[2 * nC][3] = hB[1];
    xa[2 * nC + 1][0] = hA[2]; xa[2 * nC + 1][1] = hB[2]; xa[2 * nC + 1][2] = hA[3]; xa[2 * nC + 1][3] = hB[3];
  }

  __syncthreads(); // All warps done reading zSmem0/zSmem1; Ws(1) and Ws(2) are now FREE!
  uint32_t bad = 0u;
  issueG(1, 1);
#pragma unroll 1
  for (int j = 0; j < 8; ++j) {
    const int st = j % 3;
    cpWait<1>();
    __syncthreads();
    if (j + 2 < 8) {
      issueG(j + 2, (j + 2) % 3);
    } else if (j == 6) {
      const int kb0 = tid >> 1, cb0 = (tid & 1) * 8;
      half* Wbs = Ws(2);
      cpAsync16Ca(Wbs + stageSw<16>(kb0, cb0), WbCol + (size_t)kb0 * 16 + cb0, true);
      cpCommit();
    }
    const half* w = Ws(st);
    uint32_t accH[8][2] = {};
    uint32_t f[2][4];
    ldsm4t(f[0], w + sw64(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 4; ++n2) {
        const int cur = (ks * 4 + n2) & 1;
        if (n2 + 1 < 4) ldsm4t(f[cur ^ 1], w + sw64(ks * 16 + kl, (n2 + 1) * 16 + cl));
        else if (ks + 1 < KS) ldsm4t(f[cur ^ 1], w + sw64((ks + 1) * 16 + kl, cl));
        mma16816h(accH[2 * n2],     xa[ks], f[cur][0], f[cur][1]);
        mma16816h(accH[2 * n2 + 1], xa[ks], f[cur][2], f[cur][3]);
      }
    }
    if (__any_sync(0xffffffffu, live[0] || live[1])) {
#pragma unroll
      for (int h4 = 0; h4 < 2; ++h4) {
        uint32_t wA[4], wB[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int nt = h4 * 4 + q;
          const float2 sc = __ldg(reinterpret_cast<const float2*>(scQCol + j * 64 + nt * 8 + tig * 2));
          if (live[0]) bad |= h2NonFin(accH[nt][0]);
          if (live[1]) bad |= h2NonFin(accH[nt][1]);
          float2 f0 = u32ToF2(accH[nt][0]), f1 = u32ToF2(accH[nt][1]);
          f0.x *= sc.x; f0.y *= sc.y; f1.x *= sc.x; f1.y *= sc.y;
          if (qbCol && j >= 6) {
            const float2 qbv = __ldg(reinterpret_cast<const float2*>(qbCol + (j - 6) * 64 + nt * 8 + tig * 2));
            f0.x += qbv.x; f0.y += qbv.y;
            f1.x += qbv.x; f1.y += qbv.y;
          }
          wA[q] = live[0] ? packH2(f0.x, f0.y) : 0u;
          wB[q] = live[1] ? packH2(f1.x, f1.y) : 0u;
          if (live[0]) bad |= h2NonFin(wA[q]);
          if (live[1]) bad |= h2NonFin(wB[q]);
        }
        q4Transpose(wA, lane); q4Transpose(wB, lane);
        const int col = j * NC_G + h4 * 32 + tig * 8;
        if (live[0]) *reinterpret_cast<uint4*>(qkvgCol + ((size_t)pj[0] * nu + pi[0]) * NQ + col) = make_uint4(wA[0], wA[1], wA[2], wA[3]);
        if (live[1]) *reinterpret_cast<uint4*>(qkvgCol + ((size_t)pj[1] * nu + pi[1]) * NQ + col) = make_uint4(wB[0], wB[1], wB[2], wB[3]);
      }
    }
  }
  cpWait<0>();
  __syncthreads();
  const half* Wbs = Ws(2);
  float bacc[2][4] = {};
  uint32_t fb[2][4];
  ldsm4t(fb[0], Wbs + stageSw<16>(kl, cl));
  if (heads <= 8) {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fb[cur ^ 1], Wbs + stageSw<16>((ks + 1) * 16 + kl, cl));
      mma16816f(bacc[0], xa[ks], fb[cur][0], fb[cur][1]);
    }
  } else {
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      const int cur = ks & 1;
      if (ks + 1 < KS) ldsm4t(fb[cur ^ 1], Wbs + stageSw<16>((ks + 1) * 16 + kl, cl));
      mma16816f(bacc[0], xa[ks], fb[cur][0], fb[cur][1]);
      mma16816f(bacc[1], xa[ks], fb[cur][2], fb[cur][3]);
    }
  }
  for (int nt = 0; nt < 2; ++nt) {
    const int h0 = nt * 8 + tig * 2;
    if (h0 >= heads) continue;
    auto stB = [&](int h, float v0, float v1) {
      if (!live[h]) return;
      const unsigned bi = swapBias ? pj[h] : pi[h], bj = swapBias ? pi[h] : pj[h];
      half* d0 = biasCol + ((size_t)h0 * nu + bi) * biasStride;
      d0[bj] = __float2half(v0 * LOG2E);
      if (biasStride > n && bj + 1 == nu) for (int z = n; z < biasStride; ++z) d0[z] = __float2half(0.f);
      if (h0 + 1 < heads) {
        half* d1 = biasCol + ((size_t)(h0 + 1) * nu + bi) * biasStride;
        d1[bj] = __float2half(v1 * LOG2E);
        if (biasStride > n && bj + 1 == nu) for (int z = n; z < biasStride; ++z) d1[z] = __float2half(0.f);
      }
    };
    stB(0, bacc[nt][0], bacc[nt][1]);
    stB(1, bacc[nt][2], bacc[nt][3]);
  }
  if (__any_sync(0xffffffffu, bad != 0u) && lane == 0 && ovf) {
    atomicExch(ovf, 1u);
  }
#else
  (void)gatheredRow; (void)WoutRow; (void)obRow; (void)pair; (void)gLnScale; (void)gLnOffset;
  (void)WqColSc; (void)scQCol; (void)WbCol; (void)qbCol; (void)qkvgCol; (void)biasCol;
  (void)n; (void)heads; (void)biasStride; (void)swapBias; (void)ovf;
#endif
}

struct TlsState {
  int dev;
  int ok;
};
static thread_local TlsState gTls = { -1, -1 };
static std::atomic<int> gDevState[64];
static std::once_flag gDevInitOnce;

static void initDevStates() {
  std::call_once(gDevInitOnce, [] {
    for (int i = 0; i < 64; ++i) gDevState[i].store(-1, std::memory_order_relaxed);
  });
}

static bool archAttrOk(const cudaFuncAttributes& a) {
  if (a.ptxVersion < 80 || a.numRegs <= 4) return false;
  if (a.binaryVersion > 0) return a.binaryVersion >= 80 && a.binaryVersion < 90;
  return a.ptxVersion < 90;
}

template <class K>
static bool checkKern(K kern) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, kern) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return archAttrOk(a);
}

}  // namespace

bool ready(int cc, bool capturing) {
  // Strictly sm_86/sm_87 (2x HMMA.16816.F16 rate); professional sm_89 (RTX 6000 Ada / L40S) has 1:1 F16:F32 rate.
  if (cc != 86 && cc != 87) return false;
  initDevStates();
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    gTls = { -1, 0 };
    return false;
  }
  if (dev < 0 || dev >= 64) {
    gTls = { -1, 0 };
    return false;
  }
  if (gTls.dev == dev && gTls.ok >= 0) return gTls.ok != 0;
  const int cached = gDevState[dev].load(std::memory_order_acquire);
  if (cached >= 0) {
    gTls = { dev, cached };
    return cached != 0;
  }
  if (capturing) return false;
  const bool ok =
      checkKern(packTriInK) && checkKern(packWoutK) && checkKern(packWqK) &&
      checkKern(triInH16Sm86K<P16>) && checkKern(triInH16Sm86K<float>) &&
      checkKern(toutTinH16Sm86K) && checkKern(toutGinH16Sm86K) && checkKern(goutGinH16Sm86K);
  gDevState[dev].store(ok ? 1 : 0, std::memory_order_release);
  gTls = { dev, ok ? 1 : 0 };
  return ok;
}

bool readyGoutGin(int cc, bool capturing) {
  return (cc == 86 || cc == 87) && ready(cc, capturing);
}

void packTriIn(const half* Wp, const half* Wgate, const half* Wg,
               const float* lnS, const float* lnO,
               half* wtSc, float* colUnsc, cudaStream_t stream) {
  packTriInK<<<(unsigned)((5 * C + 7) / 8), 256, 0, stream>>>(Wp, Wgate, Wg, lnS, lnO, wtSc, colUnsc);
}

void packWout(const half* Wout, const float* cnScale, const float* cnOffset,
              half* woutSc, float* colUnsc, cudaStream_t stream) {
  packWoutK<<<(unsigned)((C + 7) / 8), 256, 0, stream>>>(Wout, cnScale, cnOffset, woutSc, colUnsc);
}

void packWq(const half* Wq, const float* gLnScale, const float* gLnOffset,
            half* wqSc, float* colUnsc, cudaStream_t stream) {
  packWqK<<<(unsigned)((NQ + 7) / 8), 256, 0, stream>>>(Wq, gLnScale, gLnOffset, wqSc, colUnsc);
}

void launchTriInBf16(bool pair16, const float* pair, const float* mask,
                     const float* lnScale, const float* lnOffset,
                     const half* wtSc, const float* colUnsc,
                     __nv_bfloat16* a, __nv_bfloat16* b, half* t2,
                     int n, int np, size_t cs, int ab1,
                     unsigned* ovf, cudaStream_t stream) {
  const unsigned nb = (unsigned)((cs + 63) / 64);
  if (pair16) {
    triInH16Sm86K<P16><<<nb, 128, 0, stream>>>(
        pair, mask, lnScale, lnOffset, wtSc, colUnsc, a, b, t2, n, np, cs, ab1, ovf);
  } else {
    triInH16Sm86K<float><<<nb, 128, 0, stream>>>(
        pair, mask, lnScale, lnOffset, wtSc, colUnsc, a, b, t2, n, np, cs, ab1, ovf);
  }
}

void launchToutTin(const __nv_bfloat16* prod,
                   const float* cnScale, const float* cnOffset,
                   const half* woutSc, const float* scOut,
                   half* t2, float* pair, const float* mask,
                   const float* inLnScale, const float* inLnOffset,
                   const half* wtInSc, const float* scIn,
                   __nv_bfloat16* aIn, __nv_bfloat16* bIn,
                   int n, int np, size_t cs, int abLim,
                   unsigned* ovf, cudaStream_t stream) {
  const unsigned nb = (unsigned)((cs + 127) / 128);
  toutTinH16Sm86K<<<nb, 256, 0, stream>>>(
      prod, cnScale, cnOffset, woutSc, scOut, t2, pair, mask,
      inLnScale, inLnOffset, wtInSc, scIn, aIn, bIn, n, np, cs, abLim, ovf);
}

void launchToutGin(const __nv_bfloat16* prod,
                   const float* cnScale, const float* cnOffset,
                   const half* woutSc, const float* scOut,
                   const half* t2In, float* pair,
                   const float* gLnScale, const float* gLnOffset,
                   const half* wqSc, const float* scQ,
                   const half* Wb, const float* qb,
                   half* qkvgOut, half* biasOut,
                   int n, int np, size_t cs, int heads, int biasStride,
                   unsigned* ovf, cudaStream_t stream) {
  const unsigned nb = (unsigned)((cs + 127) / 128);
  toutGinH16Sm86K<<<nb, 256, 0, stream>>>(
      prod, cnScale, cnOffset, woutSc, scOut, t2In, pair,
      gLnScale, gLnOffset, wqSc, scQ, Wb, qb, qkvgOut, biasOut,
      n, np, cs, heads, biasStride, ovf);
}

void launchGoutGin(const half* gatheredRow, const half* WoutRow, const float* obRow,
                   float* pair,
                   const float* gLnScale, const float* gLnOffset,
                   const half* wqColSc, const float* scQCol,
                   const half* WbCol, const float* qbCol,
                   half* qkvgCol, half* biasCol,
                   int n, int heads, int biasStride, bool swapBias,
                   unsigned* ovf, cudaStream_t stream) {
  const dim3 grid((unsigned)((n + 7) / 8), (unsigned)((n + 15) / 16));
  goutGinH16Sm86K<<<grid, 256, 0, stream>>>(
      gatheredRow, WoutRow, obRow, pair, gLnScale, gLnOffset,
      wqColSc, scQCol, WbCol, qbCol, qkvgCol, biasCol,
      n, heads, biasStride, swapBias, ovf);
}

}  // namespace pairh16_sm86

#else

namespace pairh16_sm86 {
bool ready(int, bool) { return false; }
bool readyGoutGin(int, bool) { return false; }
void packTriIn(const half*, const half*, const half*, const float*, const float*, half*, float*, cudaStream_t) {}
void packWout(const half*, const float*, const float*, half*, float*, cudaStream_t) {}
void packWq(const half*, const float*, const float*, half*, float*, cudaStream_t) {}
void launchTriInBf16(bool, const float*, const float*, const float*, const float*, const half*, const float*, __nv_bfloat16*, __nv_bfloat16*, half*, int, int, size_t, int, unsigned*, cudaStream_t) {}
void launchToutTin(const __nv_bfloat16*, const float*, const float*, const half*, const float*, half*, float*, const float*, const float*, const float*, const half*, const float*, __nv_bfloat16*, __nv_bfloat16*, int, int, size_t, int, unsigned*, cudaStream_t) {}
void launchToutGin(const __nv_bfloat16*, const float*, const float*, const half*, const float*, const half*, float*, const float*, const float*, const half*, const float*, const half*, const float*, half*, half*, int, int, size_t, int, int, unsigned*, cudaStream_t) {}
void launchGoutGin(const half*, const half*, const float*, float*, const float*, const float*, const half*, const float*, const half*, const float*, half*, half*, int, int, int, bool, unsigned*, cudaStream_t) {}
}  // namespace pairh16_sm86

#endif
