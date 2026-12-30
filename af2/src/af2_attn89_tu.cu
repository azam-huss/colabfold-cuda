// af2_attn89_tu.cu - Dedicated TU for Ada Lovelace (sm_89) FP8 m16n8k32.f16 (724 TFLOP/s) AF2 Attention Suite.
//   Opt-in compile switch: -DLF_AF2_ATTN89=1 (default OFF=0 -> empty TU, 0 SASS).
//   Runtime dispatch strictly requires ccOf() == 89 && lfmath::allowApprox() (--approx).
// Adapted from af3/src/flash.cuh, af3/src/fp8kern.cuh, and af3/src/gin8h12_tu.cu (THE BEER-WARE LICENSE, Revision 42).
#define LF_TLS thread_local
#define LF_ATTN89_TU 1
#include "af2_attn89.h"

#if LF_AF2_ATTN89
#include <cstdint>
#include <type_traits>

namespace attn89 {

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && defined(CUDART_VERSION) && (CUDART_VERSION >= 12080) && \
    defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
#define LF_ATTN89_DEV 1
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool valid) {
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ bool badH2(uint32_t u) {
  return (u & 0x7C00u) == 0x7C00u || (u & 0x7C000000u) == 0x7C000000u;
}
__device__ __forceinline__ uint8_t sigmU8(float x) {
  return (uint8_t)__float2uint_rn(255.f / (1.f + __expf(-x)));
}
__device__ __forceinline__ void mma8h(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
    : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma8f(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t ex2h2(uint32_t x) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x2(uint32_t h) {
  __half2_raw r; r.x = (unsigned short)(h & 0xFFFFu); r.y = (unsigned short)(h >> 16);
  return __nv_cvt_halfraw2_to_fp8x2(r, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ int swx8(int r, int c) {
  return r * 128 + ((((c >> 4) ^ r) & 7) << 4) + (c & 15);
}
#else
#define LF_ATTN89_DEV 0
#endif

constexpr size_t GO8H_SMEM = 34816;
constexpr size_t GI8H_SMEM = 49152;

}  // namespace

// =================================================================================================
// 0. af2QuantW8hK: row-major half W[K, N] -> row-major e4m3 W8[N, K] with per-quarter scales.
// =================================================================================================
__global__ void af2QuantW8hK(const half* __restrict__ W, __nv_fp8_e4m3* __restrict__ W8,
                             int K, int N, int qSize, float s0, float s1, float s2, float s3) {
#if LF_ATTN89_DEV
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t total = (size_t)N * K;
  if (t >= total) return;
  const int nn = (int)(t / (size_t)K);
  const int k  = (int)(t - (size_t)nn * K);
  const int q  = nn / qSize;
  const float s = (q == 0) ? s0 : (q == 1 ? s1 : (q == 2 ? s2 : s3));
  W8[t] = __nv_fp8_e4m3(__half2float(W[(size_t)k * N + nn]) * s);
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// =================================================================================================
// 1. af2Flash8hK<NB>:
//    2 warps/row x 2 MT x 4 rows/CTA = 256 threads, BQ=64, BK=64, D=32.
//    SMEM: 48 KB (NB=false) or 32 KB (NB=true) -> 2 blk/SM = 16 warps/SM on sm_89!
//    - Swizzled ldsm4 bias loads (8 ldsm4 vs 32 scalar LDS.32 per tile!)
//    - 4-tile active rescale guard + epilogue pvOvf sticky fallback
//    - Reads compact uint8_t G8 = round(sigmoid(g)*255) (-50% gate HBM read, 0 epilogue expf!)
// =================================================================================================
template <bool NB>
__global__ void __launch_bounds__(256, 2)
af2Flash8hK(const uint8_t* __restrict__ Q8,
            const uint8_t* __restrict__ K8, const uint8_t* __restrict__ Vt8,
            const uint8_t* __restrict__ G8, const half* __restrict__ bias, int biasStride,
            uint8_t* __restrict__ out8,
            int n, int NK, int heads, size_t rows, int sw,
            unsigned* __restrict__ pvOvf) {
#if LF_ATTN89_DEV
  constexpr int WARPS = 2, MT = 2, RR = 4, D = 32, BK = 64, T = 256, BQ = 64, NT = 8, C8 = 8, C16 = 4;
  constexpr int BSZ = NB ? 0 : (BQ * BK * 2);
  constexpr int SB  = BSZ + 2 * RR * BK * 32;
  static_assert(2 * SB <= 49152 && (size_t)WARPS * RR * MT * 16 * 64 <= 2 * SB, "fits 48 KB for 2 blk/SM");
  extern __shared__ __align__(16) uint8_t f8hSm[];

  const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g = lane >> 2, t = lane & 3, mi = lane >> 3, l7 = lane & 7;
  const int rr = warp / WARPS, wq = warp % WARPS, W = heads * D;
  const size_t perHead = (rows + RR - 1) / RR;
  unsigned b = blockIdx.y, qt = blockIdx.x;
  if (sw > 0) {
    const unsigned nq = gridDim.x, ph = (unsigned)perHead, L = blockIdx.y * nq + blockIdx.x, phb = ph * nq;
    const unsigned r = L % phb, group = r / (sw * nq), within = r % (sw * nq), left = ph - group * sw;
    const unsigned gsz = left < (unsigned)sw ? left : (unsigned)sw;
    b = (L / phb) * ph + group * sw + within % gsz; qt = within / gsz;
  }
  const int h = (int)(b / (unsigned)perHead), q0 = (int)qt * BQ;
  const size_t row0 = (size_t)(b % (unsigned)perHead) * RR;
  const bool warpLive = q0 + wq * MT * 16 < n;

  auto asH2 = [](uint32_t u) -> __half2 { return *reinterpret_cast<const __half2*>(&u); };
  auto asU32 = [](__half2 x) -> uint32_t { return *reinterpret_cast<const uint32_t*>(&x); };
  auto mulU = [&](uint32_t a, uint32_t b2) -> uint32_t { return asU32(__hmul2(asH2(a), asH2(b2))); };
  auto maxU = [&](uint32_t a, uint32_t b2) -> uint32_t { return asU32(__hmax2(asH2(a), asH2(b2))); };

  const half* biasH = NB ? nullptr : (bias + (size_t)h * n * biasStride);
  const uint8_t* K8H = K8 + h * 32;
  const uint8_t* Vt8H = Vt8 + (size_t)(h * 32) * NK;

  auto load = [&](int j0, uint8_t* S) {
    if constexpr (!NB) {
#pragma unroll
      for (int i = tid; i < BQ * C8; i += T) {
        const int r = i >> 3, c = i & 7, q = q0 + r;
        const bool ok = q < n && j0 + c * 8 < n;
        cpAsync16(S + r * BK * 2 + ((c ^ (r & 7)) << 4), ok ? (biasH + (size_t)q * biasStride + j0 + c * 8) : biasH, ok);
      }
    }
    uint8_t* Ks = S + BSZ;
#pragma unroll
    for (int i = tid; i < RR * BK * 2; i += T) {
      const int c = i & 1, r = (i >> 1) & 63, x = i >> 7;
      const size_t rx = row0 + x < rows ? row0 + x : rows - 1;
      const bool ok = j0 + r < n;
      cpAsync16(Ks + x * BK * 32 + r * 32 + ((c ^ ((r >> 2) & 1)) << 4),
                ok ? (K8H + (rx * n + j0 + r) * (size_t)W + c * 16) : K8H, ok);
    }
    uint8_t* Vs = Ks + RR * BK * 32;
#pragma unroll
    for (int i = tid; i < RR * 32 * C16; i += T) {
      const int c = i & 3, r = (i >> 2) & 31, x = i >> 7;
      const size_t rx = row0 + x < rows ? row0 + x : rows - 1;
      uint8_t* d = Vs + x * 32 * BK + r * BK + ((c ^ ((r >> 1) & (C16 - 1))) << 4);
      const bool ok = j0 + c * 16 < NK;
      cpAsync16(d, ok ? (Vt8H + (rx * W + r) * (size_t)NK + j0 + c * 16) : Vt8H, ok);
    }
    cpCommit();
  };
  load(0, f8hSm);

  uint32_t qa[MT][4], o[MT][4][2], lh[MT][2];
  __half2 mx[MT];
  {
    const size_t row = (row0 + rr < rows) ? (row0 + rr) : (rows - 1);
    auto q4 = [&](int qi, int e) -> uint32_t {
      if (qi >= n) return 0u;
      return *reinterpret_cast<const uint32_t*>(Q8 + ((row * n + qi) * (size_t)W) + h * 32 + e);
    };
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      const int qb = q0 + (wq * MT + m) * 16 + g;
      qa[m][0] = q4(qb, 4 * t);       qa[m][1] = q4(qb + 8, 4 * t);
      qa[m][2] = q4(qb, 16 + 4 * t);  qa[m][3] = q4(qb + 8, 16 + 4 * t);
      lh[m][0] = lh[m][1] = 0u;
      mx[m] = asH2(0xFC00FC00u);
#pragma unroll
      for (int d = 0; d < 4; ++d) { o[m][d][0] = o[m][d][1] = 0u; }
    }
  }

  for (int jb = 0, j0 = 0; j0 < n; ++jb, j0 += BK) {
    uint8_t* S = f8hSm + (jb & 1) * SB;
    cpWait<0>();
    __syncthreads();
    if (j0 + BK < n) load(j0 + BK, f8hSm + ((jb + 1) & 1) * SB);
    if (!warpLive) continue;
    const uint8_t* Bs = S;
    const int kLane = (((mi >> 1) * 8 + l7) << 5) + (((mi & 1) ^ (l7 >> 2)) << 4);
    const uint8_t* Ks = S + BSZ + rr * BK * 32 + kLane;
    const uint8_t* Vs = S + BSZ + RR * BK * 32 + rr * 32 * BK;

    uint32_t s[MT][NT][2];
    const int br0 = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int bc0 = lane >> 4;
#pragma unroll
    for (int np = 0; np < NT / 2; ++np) {
      uint32_t kb[4];
      ldsm4(kb, Ks + np * 512);
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        if constexpr (NB) {
          s[m][np * 2][0] = 0u;     s[m][np * 2][1] = 0u;
          s[m][np * 2 + 1][0] = 0u; s[m][np * 2 + 1][1] = 0u;
        } else {
          const int rb = (wq * MT + m) * 16 + br0;
          uint32_t r4[4];
          ldsm4(r4, Bs + rb * BK * 2 + (((np * 2 + bc0) ^ (rb & 7)) << 4));
          s[m][np * 2][0]     = r4[0]; s[m][np * 2][1]     = r4[1];
          s[m][np * 2 + 1][0] = r4[2]; s[m][np * 2 + 1][1] = r4[3];
        }
        mma8h(s[m][np * 2],     qa[m], kb[0], kb[1]);
        mma8h(s[m][np * 2 + 1], qa[m], kb[2], kb[3]);
      }
    }
    if (j0 + BK > n) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        const int kk = j0 + nt * 8 + 2 * t;
#pragma unroll
        for (int m = 0; m < MT; ++m) {
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            if (kk >= n) s[m][nt][r] = 0xFC00FC00u;
            else if (kk + 1 >= n) s[m][nt][r] = (s[m][nt][r] & 0xFFFFu) | 0xFC000000u;
          }
        }
      }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
      uint32_t a = s[m][0][0], b2 = s[m][0][1];
#pragma unroll
      for (int nt = 1; nt < NT; ++nt) { a = maxU(a, s[m][nt][0]); b2 = maxU(b2, s[m][nt][1]); }
      uint32_t bm = maxU(__byte_perm(a, b2, 0x5410u), __byte_perm(a, b2, 0x7632u));
      const bool need = (jb == 0) || (asU32(__hgt2(asH2(bm), __hadd2(mx[m], asH2(0x38003800u)))) != 0u);
      if (__any_sync(0xFFFFFFFFu, need)) {
        bm = maxU(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 1));
        bm = maxU(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, 2));
        const __half2 nm = (jb == 0) ? asH2(bm) : __hmax2(mx[m], asH2(bm));
        const uint32_t sc = (jb == 0) ? 0u : ex2h2(asU32(__hsub2(mx[m], nm)));
        mx[m] = nm;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const uint32_t sr = __byte_perm(sc, sc, r ? 0x3232u : 0x1010u);
          lh[m][r] = mulU(lh[m][r], sr);
#pragma unroll
          for (int d = 0; d < 4; ++d) { o[m][d][r] = mulU(o[m][d][r], sr); }
        }
      }
    }
    auto exp2E4 = [&](uint32_t s0, uint32_t s1, uint32_t hnp) -> uint32_t {
      const uint32_t lo = e4m3x2(ex2h2(asU32(__hsub2(asH2(s0), asH2(hnp)))));
      const uint32_t hi = e4m3x2(ex2h2(asU32(__hsub2(asH2(s1), asH2(hnp)))));
      return lo | (hi << 16);
    };
#pragma unroll
    for (int kt = 0; kt < 2; ++kt) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        const uint32_t bq = asU32(__hsub2(mx[m], asH2(0x40004000u)));
        const uint32_t hn0 = __byte_perm(bq, bq, 0x1010u), hn1 = __byte_perm(bq, bq, 0x3232u);
#pragma unroll
        for (int x = 0; x < 4; ++x) {
          pa[m][x] = exp2E4(s[m][kt * 4 + (x & 2)][x & 1], s[m][kt * 4 + (x & 2) + 1][x & 1], (x & 1) ? hn1 : hn0);
        }
        mma8h(lh[m], pa[m], 0x38383838u, 0x38383838u);
      }
#pragma unroll
      for (int et = 0; et < 4; et += 2) {
        const int r = et * 8 + (mi >> 1) * 8 + l7, c = kt * 2 + (mi & 1);
        uint32_t vb[4];
        ldsm4(vb, Vs + r * BK + ((c ^ ((r >> 1) & (C16 - 1))) << 4));
#pragma unroll
        for (int m = 0; m < MT; ++m) {
          mma8h(o[m][et], pa[m], vb[0], vb[1]);
          mma8h(o[m][et + 1], pa[m], vb[2], vb[3]);
        }
      }
    }
    if (((jb & 3) == 3) && (j0 + BK < n)) {
#pragma unroll
      for (int m = 0; m < MT; ++m) {
        uint32_t om0 = o[m][0][0] & 0x7FFF7FFFu, om1 = o[m][0][1] & 0x7FFF7FFFu;
#pragma unroll
        for (int d = 1; d < 4; ++d) {
          om0 = maxU(om0, o[m][d][0] & 0x7FFF7FFFu);
          om1 = maxU(om1, o[m][d][1] & 0x7FFF7FFFu);
        }
        const uint32_t om = maxU(__byte_perm(om0, om1, 0x5410u), __byte_perm(om0, om1, 0x7632u));
        const uint32_t kf = asU32(__hmax2(__hgt2(asH2(__byte_perm(lh[m][0], lh[m][1], 0x5410u)), asH2(0x60006000u)),
                                          __hgt2(asH2(om), asH2(0x70007000u))));
        if (__any_sync(0xFFFFFFFFu, kf != 0u)) {
          uint32_t kr = maxU(kf, __shfl_xor_sync(0xFFFFFFFFu, kf, 1));
          kr = maxU(kr, __shfl_xor_sync(0xFFFFFFFFu, kr, 2));
          mx[m] = __hfma2(asH2(kr), asH2(0x40004000u), mx[m]);
          const uint32_t sc = asU32(__hfma2(asH2(kr), asH2(0xBA00BA00u), asH2(0x3C003C00u)));
#pragma unroll
          for (int r = 0; r < 2; ++r) {
            const uint32_t sr = __byte_perm(sc, sc, r ? 0x3232u : 0x1010u);
            lh[m][r] = mulU(lh[m][r], sr);
#pragma unroll
            for (int d = 0; d < 4; ++d) { o[m][d][r] = mulU(o[m][d][r], sr); }
          }
        }
      }
    }
  }
  __syncthreads();
  const size_t row = row0 + rr;
  if (row >= rows || !warpLive) return;
  uint8_t* Os = f8hSm + (size_t)warp * (MT * 16 * 64);
#pragma unroll
  for (int m = 0; m < MT; ++m) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t lu = lh[m][r];
      const float inv = ((lu & 0x7C00u) == 0x7C00u) ? __int_as_float(0x7FC00000) : (1.f / __low2float(asH2(lu)));
#pragma unroll
      for (int d = 0; d < 4; ++d) {
        const float2 ov = __half22float2(asH2(o[m][d][r]));
        *reinterpret_cast<uint32_t*>(Os + (m * 16 + g + r * 8) * 64 + d * 16 + t * 4) =
            asU32(__floats2half2_rn(ov.x * inv, ov.y * inv));
      }
    }
  }
  __syncwarp();

  auto gate8FromU8 = [&](uint32_t v, uint32_t g2) -> uint32_t {
    const float2 a = __half22float2(asH2(v));
    constexpr float k = O8_SCALE / 255.f;
    const float x = a.x * ((float)(g2 & 0xFFu) * k);
    const float y = a.y * ((float)((g2 >> 8) & 0xFFu) * k);
    return __nv_cvt_float2_to_fp8x2(make_float2(x, y), __NV_SATFINITE, __NV_E4M3);
  };

  uint32_t bad = 0u;
#pragma unroll
  for (int i = 0; i < 2 * MT; ++i) {
    const int idx = lane + 32 * i, rw = idx >> 2, c = idx & 3, q = q0 + wq * MT * 16 + rw;
    if (q < n) {
      const uint4 v = *reinterpret_cast<const uint4*>(Os + rw * 64 + c * 16);
      bad |= badH2(v.x) | badH2(v.y) | badH2(v.z) | badH2(v.w);
      const uint2 g8 = *reinterpret_cast<const uint2*>(G8 + ((row * n + q) * (size_t)W) + h * 32 + c * 8);
      uint2 o2;
      o2.x = gate8FromU8(v.x, g8.x) | (gate8FromU8(v.y, g8.x >> 16) << 16);
      o2.y = gate8FromU8(v.z, g8.y) | (gate8FromU8(v.w, g8.y >> 16) << 16);
      *reinterpret_cast<uint2*>(out8 + ((row * n + q) * (size_t)W) + h * 32 + c * 8) = o2;
    }
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// =================================================================================================
// 2. af2GridIn8hK<PT>: 724 TFLOP/s mma8h Q/K/V + exact FP32 mma8f Gate(->G8) & Pair Bias (C=128, VT16).
// =================================================================================================
template <class PT>
__global__ void __launch_bounds__(256, 2)
af2GridIn8hK(const float* __restrict__ pair, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
             const __nv_fp8_e4m3* __restrict__ W8, const float* __restrict__ qb,
             float invQ, float invK, float invV, float invG,
             const __nv_fp8_e4m3* __restrict__ Wb8, float alphaB,
             uint8_t* __restrict__ Q8, uint8_t* __restrict__ K8, uint8_t* __restrict__ Vt8, uint8_t* __restrict__ G8,
             half* __restrict__ bias, int n, int NK, int heads, int stride, bool tr, bool swap,
             unsigned* __restrict__ pvOvf) {
#if LF_ATTN89_DEV
  constexpr int C = 128, ST = 16384;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* Wst = smem;
  uint8_t* Xs  = smem + ST;
  uint8_t* YsBase = smem + 2 * ST;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const unsigned per = ((unsigned)n + 15u) / 16u;
  const unsigned T = blockIdx.x * 8u + (unsigned)warp;
  const unsigned gr = T / per;
  const unsigned p0 = (T - gr * per) * 16u;
  const unsigned tileLen = (gr < (unsigned)n) ? ((p0 + 16u <= (unsigned)n) ? 16u : ((unsigned)n - p0)) : 0u;

  auto issueW = [&](int s, int st) {
    uint8_t* dst = Wst + st * ST;
    const __nv_fp8_e4m3* src = W8 + (size_t)s * ST;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int u = it * 256 + tid, nn = u >> 3, c = (u & 7) * 16;
      cpAsync16(dst + swx8(nn, c), src + (size_t)nn * C + c, true);
    }
    cpCommit();
  };
  auto issueWb = [&](int st) {
    uint8_t* dst = Wst + st * ST;
    if (tid < 128) {
      const int nn = tid >> 3, c = (tid & 7) * 16;
      cpAsync16(dst + swx8(nn, c), Wb8 + (size_t)nn * C + c, true);
    }
    cpCommit();
  };

  issueW(0, 0);

  // Warp-local LayerNorm -> E4M3 Xs (XN_SCALE_H = 8.f), KITE-clean bounds
  {
    const PT* pairP = reinterpret_cast<const PT*>(pair);
    float sc[4], of[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) { sc[k] = __ldg(lnScale + lane + 32 * k); of[k] = __ldg(lnOffset + lane + 32 * k); }
#pragma unroll 1
    for (int base = 0; base < 16; base += 8) {
      PT w[8][4];
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        const unsigned p = p0 + (unsigned)(base + b);
        const bool ok = (unsigned)(base + b) < tileLen;
        const size_t row = ok ? (tr ? ((size_t)p * n + gr) : ((size_t)gr * n + p)) : 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) { w[b][k] = ok ? pairP[row * C + lane + 32 * k] : PT(0.f); }
      }
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        float v[4], s = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) { v[k] = (float)w[b][k]; s += v[k]; }
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
        const float mean = s * (1.f / 128.f);
        float q = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) { const float d = v[k] - mean; q += d * d; }
        for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
        const float inv = rsqrtf(fmaxf(q * (1.f / 128.f), 0.f) + 1e-5f);
        const int r = warp * 16 + base + b;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int c = lane + 32 * k;
          const float y = ((v[k] - mean) * inv * sc[k] + of[k]) * XN_SCALE_H;
          Xs[swx8(r, c)] = (uint8_t)__nv_cvt_float_to_fp8(y, __NV_SATFINITE, __NV_E4M3);
        }
      }
    }
  }
  cpWait<0>();
  __syncthreads();

  uint32_t xa[4][4];
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    ldsm4(xa[ks], Xs + swx8(warp * 16 + (lane & 15), ks * 32 + (lane >> 4) * 16));
  }
  __syncthreads();

  issueW(1, 1);
  uint8_t* ys = YsBase + warp * 2048;
  bool ovf = false;

  // Quarters s = 0 (Q), 1 (K), 2 (V): 724 TFLOP/s mma8h!
#pragma unroll 1
  for (int s = 0; s < 3; ++s) {
    const int st = s & 1;
    if (s > 0) {
      cpWait<0>();
      __syncthreads();
      issueW(s + 1, st ^ 1);
    }
    const uint8_t* w = Wst + st * ST;
    const float invS = (s == 0) ? invQ : (s == 1 ? invK : invV);
#pragma unroll 1
    for (int hf = 0; hf < 2; ++hf) {
      const int col = hf * 64;
      uint32_t acc[8][2];
#pragma unroll
      for (int t = 0; t < 8; ++t) { acc[t][0] = acc[t][1] = 0u; }
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
        for (int n2 = 0; n2 < 4; ++n2) {
          uint32_t fb[4];
          const int nn = col + n2 * 16 + (lane & 7) + ((lane >> 4) << 3);
          ldsm4(fb, w + swx8(nn, ks * 32 + ((lane >> 3) & 1) * 16));
          mma8h(acc[2 * n2],     xa[ks], fb[0], fb[1]);
          mma8h(acc[2 * n2 + 1], xa[ks], fb[2], fb[3]);
        }
      }
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        if ((g < (int)tileLen && badH2(acc[t][0])) || (g + 8 < (int)tileLen && badH2(acc[t][1]))) ovf = true;
        const int off = ((t ^ g) << 4) + tig * 4;
        *reinterpret_cast<uint32_t*>(ys + g * 128 + off)       = acc[t][0];
        *reinterpret_cast<uint32_t*>(ys + (g + 8) * 128 + off) = acc[t][1];
      }
      __syncwarp();

      if (tileLen > 0u) {
        if (s == 2) {
          uint32_t b[16];
#pragma unroll
          for (int i = 0; i < 16; ++i) {
            const uint32_t h2u = *reinterpret_cast<const uint32_t*>(ys + i * 128 + (((lane >> 2) ^ (i & 7)) << 4) + (lane & 3) * 4);
            if ((unsigned)i < tileLen) {
              const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2u));
              b[i] = __nv_cvt_float2_to_fp8x2(make_float2(f.x * invS, f.y * invS), __NV_SATFINITE, __NV_E4M3);
            } else {
              b[i] = 0u;
            }
          }
          uint32_t w0[4], w1[4];
#pragma unroll
          for (int wi = 0; wi < 4; ++wi) {
            const uint32_t x0 = b[2 * wi], x1 = b[2 * wi + 1], x2 = b[2 * wi + 8], x3 = b[2 * wi + 9];
            w0[wi] = (x0 & 0xFFu) | ((x1 & 0xFFu) << 8) | ((x2 & 0xFFu) << 16) | ((x3 & 0xFFu) << 24);
            w1[wi] = ((x0 >> 8) & 0xFFu) | (((x1 >> 8) & 0xFFu) << 8) | (((x2 >> 8) & 0xFFu) << 16) | (((x3 >> 8) & 0xFFu) << 24);
          }
          uint8_t* cl = Vt8 + ((size_t)gr * C + col + lane * 2) * (size_t)NK;
          *reinterpret_cast<uint4*>(cl + p0) = make_uint4(w0[0], w0[1], w0[2], w0[3]);
          *reinterpret_cast<uint4*>(cl + NK + p0) = make_uint4(w1[0], w1[1], w1[2], w1[3]);
          if (p0 + 16u >= (unsigned)n) {
            for (unsigned q = p0 + 16u; q < (unsigned)NK; q += 16u) {
              *reinterpret_cast<uint4*>(cl + q) = make_uint4(0u, 0u, 0u, 0u);
              *reinterpret_cast<uint4*>(cl + NK + q) = make_uint4(0u, 0u, 0u, 0u);
            }
          }
        } else {
          uint8_t* dst = (s == 0) ? Q8 : K8;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int r = i * 4 + (lane >> 3), c = lane & 7;
            if ((unsigned)r >= tileLen) continue;
            const uint4 h = *reinterpret_cast<const uint4*>(ys + r * 128 + ((c ^ (r & 7)) << 4));
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h.w));
            uint2 v8;
            v8.x = __nv_cvt_float2_to_fp8x2(make_float2(f0.x * invS, f0.y * invS), __NV_SATFINITE, __NV_E4M3) |
                   (__nv_cvt_float2_to_fp8x2(make_float2(f1.x * invS, f1.y * invS), __NV_SATFINITE, __NV_E4M3) << 16);
            v8.y = __nv_cvt_float2_to_fp8x2(make_float2(f2.x * invS, f2.y * invS), __NV_SATFINITE, __NV_E4M3) |
                   (__nv_cvt_float2_to_fp8x2(make_float2(f3.x * invS, f3.y * invS), __NV_SATFINITE, __NV_E4M3) << 16);
            *reinterpret_cast<uint2*>(dst + ((size_t)gr * n + p0 + r) * C + col + c * 8) = v8;
          }
        }
      }
      __syncwarp();
    }
  }

  // Quarter s = 3 (Gate): exact FP32 mma8f + sigmoid -> compact uint8_t G8
  {
    cpWait<0>();
    __syncthreads();
    if (bias) issueWb(0);
    const uint8_t* w = Wst + ST;
#pragma unroll 1
    for (int hf = 0; hf < 2; ++hf) {
      const int col = hf * 64;
      float accF[8][4] = {};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
        for (int n2 = 0; n2 < 4; ++n2) {
          uint32_t fb[4];
          const int nn = col + n2 * 16 + (lane & 7) + ((lane >> 4) << 3);
          ldsm4(fb, w + swx8(nn, ks * 32 + ((lane >> 3) & 1) * 16));
          mma8f(accF[2 * n2],     xa[ks], fb[0], fb[1]);
          mma8f(accF[2 * n2 + 1], xa[ks], fb[2], fb[3]);
        }
      }
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        const int c = t * 8 + tig * 2;
        const float2 b2 = qb ? __ldg(reinterpret_cast<const float2*>(qb + 3 * C + col + c)) : make_float2(0.f, 0.f);
        ys[g * 64 + c]           = sigmU8(accF[t][0] * invG + b2.x);
        ys[g * 64 + c + 1]       = sigmU8(accF[t][1] * invG + b2.y);
        ys[(g + 8) * 64 + c]     = sigmU8(accF[t][2] * invG + b2.x);
        ys[(g + 8) * 64 + c + 1] = sigmU8(accF[t][3] * invG + b2.y);
      }
      __syncwarp();
      if (tileLen > 0u) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int r = i * 4 + (lane >> 3), c8 = (lane & 7) * 8;
          if ((unsigned)r >= tileLen) continue;
          *reinterpret_cast<uint2*>(G8 + ((size_t)gr * n + p0 + r) * C + col + c8) =
              *reinterpret_cast<const uint2*>(ys + r * 64 + c8);
        }
      }
      __syncwarp();
    }
  }

  // Exact FP32 pair bias projection via mma8f
  if (bias) {
    cpWait<0>();
    __syncthreads();
    if (tileLen > 0u) {
      const uint8_t* Wbs = Wst;
      float bacc[2][4] = {};
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t fb[4];
        const int nn = (lane & 7) + ((lane >> 4) << 3);
        ldsm4(fb, Wbs + swx8(nn, ks * 32 + ((lane >> 3) & 1) * 16));
        mma8f(bacc[0], xa[ks], fb[0], fb[1]);
        if (heads > 8) mma8f(bacc[1], xa[ks], fb[2], fb[3]);
      }
      if (swap == tr) {
        half* Yb = reinterpret_cast<half*>(ys);
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
          if (nt == 1 && heads <= 8) break;
          const int h = nt * 8 + tig * 2;
          Yb[h * 20 + g]           = __float2half(LOG2E * alphaB * bacc[nt][0]);
          Yb[(h + 1) * 20 + g]     = __float2half(LOG2E * alphaB * bacc[nt][1]);
          Yb[h * 20 + g + 8]       = __float2half(LOG2E * alphaB * bacc[nt][2]);
          Yb[(h + 1) * 20 + g + 8] = __float2half(LOG2E * alphaB * bacc[nt][3]);
        }
        __syncwarp();
        const int r = lane & 15;
        if ((unsigned)r < tileLen) {
          const size_t base = (size_t)gr * stride + p0 + r, hStep = (size_t)n * stride;
          for (int h = lane >> 4; h < heads; h += 2) bias[h * hStep + base] = Yb[h * 20 + r];
        }
      } else {
#pragma unroll
        for (int half8 = 0; half8 < 2; ++half8) {
          const int r = g + half8 * 8;
          if ((unsigned)r >= tileLen) continue;
          const unsigned qa = gr, qbb = p0 + (unsigned)r;
          const unsigned a = tr ? qbb : qa, b2 = tr ? qa : qbb;
          const size_t i = swap ? b2 : a, jj = swap ? a : b2;
#pragma unroll
          for (int nt = 0; nt < 2; ++nt) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int h = nt * 8 + tig * 2 + e;
              if (h < heads) bias[((size_t)h * n + i) * stride + jj] = __float2half(LOG2E * alphaB * bacc[nt][half8 * 2 + e]);
            }
          }
        }
      }
    }
  }
  if (__any_sync(0xFFFFFFFFu, ovf) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// =================================================================================================
// 3. gridOut8hK<PT>: 724 TFLOP/s mma8h TriAttn output projection + residual (C=128).
// =================================================================================================
template <class PT>
__global__ void __launch_bounds__(256, 2)
gridOut8hK(const uint8_t* __restrict__ O8, const __nv_fp8_e4m3* __restrict__ W8, float alpha,
           const float* __restrict__ ob, float* __restrict__ pair, int n, size_t q0, size_t rows, bool tr,
           unsigned* __restrict__ pvOvf) {
#if LF_ATTN89_DEV
  constexpr int C = 128, WARPS = 8, R = 16 * WARPS, NTH = 32 * WARPS, KS = C / 32, LDY = C + 8;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* Ws = smem;
  uint8_t* Xs = smem + 16384;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * R;

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int u = it * NTH + tid, nn = u >> 3, c = (u & 7) * 16;
    cpAsync16(Ws + swx8(nn, c), W8 + (size_t)nn * C + c, true);
    const size_t q = row0 + nn;
    const bool ok = q < rows;
    cpAsync16(Xs + swx8(nn, c), ok ? (O8 + q * C + c) : O8, ok);
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();

  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    ldsm4(xa[ks], Xs + swx8(warp * 16 + (lane & 15), ks * 32 + (lane >> 4) * 16));
  }

  uint32_t acc[16][2];
#pragma unroll
  for (int n1 = 0; n1 < 16; ++n1) { acc[n1][0] = acc[n1][1] = 0u; }
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
    for (int n2 = 0; n2 < 8; ++n2) {
      uint32_t fb[4];
      const int nn = n2 * 16 + (lane & 7) + ((lane >> 4) << 3);
      ldsm4(fb, Ws + swx8(nn, ks * 32 + ((lane >> 3) & 1) * 16));
      mma8h(acc[2 * n2],     xa[ks], fb[0], fb[1]);
      mma8h(acc[2 * n2 + 1], xa[ks], fb[2], fb[3]);
    }
  }
  __syncthreads();

  half* Ys = reinterpret_cast<half*>(smem) + warp * 16 * LDY;
  const size_t qBase = row0 + (size_t)warp * 16;
  bool ovf = false;
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const uint32_t a0 = acc[nt][0], a1 = acc[nt][1];
    if ((qBase + (size_t)g < rows && badH2(a0)) || (qBase + (size_t)(g + 8) < rows && badH2(a1))) ovf = true;
    const int c = nt * 8 + tig * 2;
    *reinterpret_cast<uint32_t*>(Ys + g * LDY + c)       = a0;
    *reinterpret_cast<uint32_t*>(Ys + (g + 8) * LDY + c) = a1;
  }
  __syncwarp();
  if (__any_sync(0xFFFFFFFFu, ovf) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);

  const int ec = lane * 4;
  const float4 b4 = ob ? __ldg(reinterpret_cast<const float4*>(ob + ec)) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int rl = 0; rl < 16; ++rl) {
    const size_t q = row0 + warp * 16 + rl;
    if (q >= rows) break;
    const unsigned Q = (unsigned)(q0 + q), a = Q / (unsigned)n;
    const size_t pe = tr ? ((size_t)(Q - a * (unsigned)n) * n + a) : (size_t)Q;
    const uint2 h4 = *reinterpret_cast<const uint2*>(Ys + rl * LDY + ec);
    const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&h4.x));
    const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&h4.y));
    if constexpr (std::is_same_v<PT, float>) {
      float4 v = *reinterpret_cast<const float4*>(pair + pe * C + ec);
      v.x += a0.x * alpha + b4.x; v.y += a0.y * alpha + b4.y;
      v.z += a1.x * alpha + b4.z; v.w += a1.y * alpha + b4.w;
      *reinterpret_cast<float4*>(pair + pe * C + ec) = v;
    } else {
      uint2* p = reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(pair) + pe * C + ec);
      const uint2 raw = *p;
      const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
      const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
      const __nv_bfloat162 o0 = __floats2bfloat162_rn(lo.x + a0.x * alpha + b4.x, lo.y + a0.y * alpha + b4.y);
      const __nv_bfloat162 o1 = __floats2bfloat162_rn(hi.x + a1.x * alpha + b4.z, hi.y + a1.y * alpha + b4.w);
      *p = make_uint2(*reinterpret_cast<const uint32_t*>(&o0), *reinterpret_cast<const uint32_t*>(&o1));
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

bool tu_ready() {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12080) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
  cudaFuncAttributes attr{};
  cudaError_t err = cudaFuncGetAttributes(&attr, af2Flash8hK<false>);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (attr.ptxVersion != 89) return false;
  auto setAttr = [](auto k, int bytes) -> bool {
    cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (e != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    return true;
  };
  return setAttr(af2Flash8hK<false>, 49152) && setAttr(af2Flash8hK<true>, 32768) &&
         setAttr(af2GridIn8hK<__nv_bfloat16>, (int)GI8H_SMEM) && setAttr(af2GridIn8hK<float>, (int)GI8H_SMEM) &&
         setAttr(gridOut8hK<__nv_bfloat16>, (int)GO8H_SMEM) && setAttr(gridOut8hK<float>, (int)GO8H_SMEM);
#else
  return false;
#endif
}

void tu_quantW8h(const half* W, __nv_fp8_e4m3* W8, int K, int N, int nQuarters,
                 const float* scales, cudaStream_t stream) {
  const size_t total = (size_t)N * K;
  const int qSize = N / nQuarters;
  const float s0 = scales[0];
  const float s1 = nQuarters > 1 ? scales[1] : s0;
  const float s2 = nQuarters > 2 ? scales[2] : s0;
  const float s3 = nQuarters > 3 ? scales[3] : s0;
  af2QuantW8hK<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(W, W8, K, N, qSize, s0, s1, s2, s3);
}

void tu_gridIn8hTri(bool pairBf16, const float* pair,
                    const float* lnScale, const float* lnOffset,
                    const __nv_fp8_e4m3* W8, const float* qb,
                    float invQ, float invK, float invV, float invG,
                    const __nv_fp8_e4m3* Wb8, float alphaB,
                    uint8_t* Q8, uint8_t* K8, uint8_t* Vt8, uint8_t* G8,
                    half* bias, int n, int NK, int heads, int stride, bool tr, bool swap,
                    unsigned* pvOvf, cudaStream_t stream) {
  const unsigned per = ((unsigned)n + 15u) / 16u;
  const unsigned blocks = (unsigned)(((size_t)n * per + 7) / 8);
  if (pairBf16) {
    af2GridIn8hK<__nv_bfloat16><<<blocks, 256, GI8H_SMEM, stream>>>(
        pair, lnScale, lnOffset, W8, qb, invQ, invK, invV, invG, Wb8, alphaB,
        Q8, K8, Vt8, G8, bias, n, NK, heads, stride, tr, swap, pvOvf);
  } else {
    af2GridIn8hK<float><<<blocks, 256, GI8H_SMEM, stream>>>(
        pair, lnScale, lnOffset, W8, qb, invQ, invK, invV, invG, Wb8, alphaB,
        Q8, K8, Vt8, G8, bias, n, NK, heads, stride, tr, swap, pvOvf);
  }
}

bool tu_flash8hMsa(bool noBias,
                   const uint8_t* Q8, const uint8_t* K8, const uint8_t* Vt8, const uint8_t* G8,
                   const half* bias, int biasStride,
                   uint8_t* out8,
                   int n, int NK, int heads, size_t rows,
                   unsigned* pvOvf, cudaStream_t stream) {
  if (n <= 0 || rows == 0 || heads <= 0 || heads > 65535) return false;
  constexpr int BQ = 64, RR = 4, D = 32;
  const int sw = (!noBias && n >= 3500) ? 4 : 0;
  const size_t W = (size_t)heads * D;
  const size_t rowStride = (size_t)n * W;
  const size_t vtRowStride = W * (size_t)NK;
  const size_t per = (size_t)(65535 / heads) * RR;
  for (size_t at = 0; at < rows; at += per) {
    const size_t r = (rows - at < per) ? (rows - at) : per;
    const dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)(((r + RR - 1) / RR) * (size_t)heads));
    const size_t off = at * rowStride;
    const size_t vtOff = at * vtRowStride;
    if (noBias) {
      af2Flash8hK<true><<<grid, 256, 32768, stream>>>(
          Q8 + off, K8 + off, Vt8 + vtOff, G8 + off, nullptr, 0, out8 + off, n, NK, heads, r, 0, pvOvf);
    } else {
      af2Flash8hK<false><<<grid, 256, 49152, stream>>>(
          Q8 + off, K8 + off, Vt8 + vtOff, G8 + off, bias, biasStride, out8 + off, n, NK, heads, r, sw, pvOvf);
    }
  }
  return true;
}

void tu_gridOut8h(bool pairBf16, const uint8_t* O8, const __nv_fp8_e4m3* Wout8h, float alpha,
                  const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr,
                  unsigned* pvOvf, cudaStream_t stream) {
  const unsigned blocks = (unsigned)((rows + 127) / 128);
  if (pairBf16) {
    gridOut8hK<__nv_bfloat16><<<blocks, 256, GO8H_SMEM, stream>>>(O8, Wout8h, alpha, ob, pair, n, q0, rows, tr, pvOvf);
  } else {
    gridOut8hK<float><<<blocks, 256, GO8H_SMEM, stream>>>(O8, Wout8h, alpha, ob, pair, n, q0, rows, tr, pvOvf);
  }
}

}  // namespace attn89
#endif  // LF_AF2_ATTN89
