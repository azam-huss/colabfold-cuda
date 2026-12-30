// th16_sm86_tu.cu - Standalone TU for CuBeans-evolved sm_86/sm_89 4-CTA/SM HMMA.16816.F16 TriMul.
//
// Gated strictly behind LF_TRICONTRACT_H16_SM86 (default 0: compiles to empty stubs, 0 kernels).
// Bean v0.5.3 spec: af3/src/bean/th16_sm86.bean
//
// CuBeans-evolved @cuda schedule (128x64x32, 4x1 warps = 128 threads, ST=2 cp.async.cg,
// PK=0 pure FP16 acc under margin=1 Cauchy-Schwarz prescaling, GRP=8 L2 CTA swizzle,
// 24,576 B static SMEM -> 4 CTAs/SM = 16 warps/SM on 100 KB sm_86/sm_89, 119-120 regs, 0 B spills).
#include "th16_sm86.h"
#include <atomic>
#include <cmath>
#include <cstring>
#include <mutex>

#if LF_TRICONTRACT_H16_SM86

namespace th16_sm86 {
namespace {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 900)
#define TH16_SM86_DEV 1
#else
#define TH16_SM86_DEV 0
#endif

constexpr int BM = 128;
constexpr int BN = 64;
constexpr int BK = 32;
constexpr int WGM = 4;
constexpr int WGN = 1;
constexpr int NW = WGM * WGN;       // 4 warps
constexpr int NTH = 32 * NW;        // 128 threads
constexpr int WTM = BM / WGM;       // 32
constexpr int WTN = BN / WGN;       // 64
constexpr int MT = WTM / 16;        // 2
constexpr int NT = WTN / 8;         // 8
constexpr int K_STEPS = BK / 16;    // 2
constexpr int ST = 2;
constexpr int GRP = 8;
constexpr uint32_t TX = (uint32_t)(BM * BK * 2);     // 8,192 B
constexpr uint32_t TY = (uint32_t)(BN * BK * 2);     // 4,096 B
constexpr uint32_t STAGE = TX + TY;                  // 12,288 B
constexpr size_t PIPE_BYTES = (size_t)ST * STAGE;    // 24,576 B (24 KB <= 48 KB)
constexpr int EPI_CLD = BN / 2 + 4;                  // 36 uint32 words
constexpr size_t EPI_BYTES = (size_t)BM * EPI_CLD * 4; // 18,432 B <= 24,576 B
static_assert(EPI_BYTES <= PIPE_BYTES, "th16_sm86 epilogue staging must fit inside pipeline SMEM");

#if TH16_SM86_DEV
__device__ __forceinline__ uint32_t su(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ void cp16z(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}

__device__ __forceinline__ void cpCommit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}

__device__ __forceinline__ void ldsm4t(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}

__device__ __forceinline__ void mmaC(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
      : "+r"(d[0]), "+r"(d[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t swzOutOff(int row, int ck4) {
  return (uint32_t)(row * 64 + ((ck4 ^ (row & 3)) << 4));
}

__device__ __forceinline__ uint32_t swzInOff(int box, int kRow, int ck8) {
  return (uint32_t)(box * (BK * 128) + kRow * 128 + ((ck8 ^ (kRow & 7)) << 4));
}
#endif

// Cauchy-Schwarz weight-derived per-channel power-of-2 prescales (margin=1: B * 2^-s in [2, 4)).
// Guarantees |a_c| < 4, |b_c| < 4 for any finite LayerNorm input => |a_c * b_c| < 16
// => sum over np <= 3,840 is provably < 61,440 < 65,504 in pure FP16 accumulation.
__global__ void scalesK(const float* __restrict__ lnS, const float* __restrict__ lnO,
                        const half* __restrict__ Wp, int C,
                        float* __restrict__ sc, int* __restrict__ sh) {
#if TH16_SM86_DEV
  const int col = (int)(blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5));
  const int lane = (int)threadIdx.x & 31;
  if (col >= 2 * C) return;
  float ss = 0.f, ob = 0.f;
  for (int k = lane; k < C; k += 32) {
    const float w = __half2float(Wp[(size_t)k * 2 * C + col]);
    const float gw = lnS[k] * w;
    ss = fmaf(gw, gw, ss);
    ob += fabsf(lnO[k] * w);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    ss += __shfl_xor_sync(0xffffffffu, ss, o);
    ob += __shfl_xor_sync(0xffffffffu, ob, o);
  }
  if (lane != 0) return;
  const float B = 1.01f * (sqrtf((float)C * ss) + ob);
  int s = 0;
  if (B > 0.f && B < 3.0e38f) {
    const int e = (int)((__float_as_uint(B) >> 23) & 0xFFu) - 127;
    s = e - 1;
    if (s < -40) s = -40;
    if (s > 60) s = 60;
  }
  const int c = col >> 1;
  const int side = col & 1;
  sc[side * C + c] = __uint_as_float((uint32_t)(127 - s) << 23);
  sh[side * C + c] = s;
#else
  (void)lnS; (void)lnO; (void)Wp; (void)C; (void)sc; (void)sh;
#endif
}

__global__ void scalesJoinK(const int* __restrict__ sh, int C, float* __restrict__ sc) {
#if TH16_SM86_DEV
  const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (c < C) {
    sc[2 * C + c] = __uint_as_float((uint32_t)(127 + sh[c] + sh[C + c]) << 23);
  }
#else
  (void)sh; (void)C; (void)sc;
#endif
}

template <bool IN_DIR>
__global__ void __launch_bounds__(NTH, 2)
th16Sm86K(const half* __restrict__ X,
          const half* __restrict__ Y,
          __nv_bfloat16* __restrict__ P,
          int np, size_t cs, float alpha,
          const float* __restrict__ epi,
          unsigned* __restrict__ ovfp) {
#if TH16_SM86_DEV
  __shared__ __align__(16) unsigned char smem[PIPE_BYTES];
  const uint32_t smBase = su(smem);

  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp;       // WGM=4, WGN=1
  const int ch = (int)blockIdx.z;

  const int nTilesM = (np + BM - 1) / BM;
  const int nTilesN = (np + BN - 1) / BN;
  const int lin = (int)blockIdx.x;
  const int per = GRP * nTilesN;
  const int gId = lin / per;
  const int firstM = gId * GRP;
  const int mSpan = min(GRP, nTilesM - firstM);
  const int rem = lin - gId * per;
  const int tm = firstM + (rem % mSpan);
  const int tn = rem / mSpan;

  const int m0 = tm * BM;
  const int n0 = tn * BN;
  if (m0 >= np || n0 >= np) return;

  const half* xPlane = X + (size_t)ch * cs;
  const half* yPlane = Y + (size_t)ch * cs;
  const int nk = (np + BK - 1) / BK;

  auto issueTile = [&](int kt, int st) {
    const uint32_t sX = smBase + (uint32_t)st * STAGE;
    const uint32_t sY = sX + TX;
    if constexpr (!IN_DIR) {
      constexpr int CHUNKS_K = BK / 8;         // 4
      constexpr int ROWS_PER_IT = NTH / CHUNKS_K; // 32
      const int r0 = tid >> 2;
      const int ck = tid & 3;
      const int kOff = kt * BK + ck * 8;
      const bool kOk = kOff < np;
#pragma unroll
      for (int i = 0; i < BM / ROWS_PER_IT; ++i) {
        const int r = r0 + i * ROWS_PER_IT;
        const int gr = m0 + r;
        const bool ok = kOk && (gr < np);
        cp16z(sX + swzOutOff(r, ck), ok ? (xPlane + (size_t)gr * np + kOff) : xPlane, ok);
      }
#pragma unroll
      for (int i = 0; i < BN / ROWS_PER_IT; ++i) {
        const int r = r0 + i * ROWS_PER_IT;
        const int gr = n0 + r;
        const bool ok = kOk && (gr < np);
        cp16z(sY + swzOutOff(r, ck), ok ? (yPlane + (size_t)gr * np + kOff) : yPlane, ok);
      }
    } else {
      // Incoming: X=B[k][m] (2 boxes of 64 cols), Y=A[k][n] (1 box of 64 cols).
      constexpr int BOXES_X = BM / 64;   // 2
      constexpr int BOXES_Y = BN / 64;   // 1
      constexpr int K_PER_IT = NTH / 8;  // 16
      const int k0 = tid >> 3;
      const int ck8 = tid & 7;
#pragma unroll
      for (int bx = 0; bx < BOXES_X; ++bx) {
        const int gc = m0 + bx * 64 + ck8 * 8;
        const bool cOk = gc < np;
#pragma unroll
        for (int ki = 0; ki < BK / K_PER_IT; ++ki) {
          const int kr = k0 + ki * K_PER_IT;
          const int gk = kt * BK + kr;
          const bool ok = cOk && (gk < np);
          cp16z(sX + swzInOff(bx, kr, ck8), ok ? (xPlane + (size_t)gk * np + gc) : xPlane, ok);
        }
      }
#pragma unroll
      for (int by = 0; by < BOXES_Y; ++by) {
        const int gc = n0 + by * 64 + ck8 * 8;
        const bool cOk = gc < np;
#pragma unroll
        for (int ki = 0; ki < BK / K_PER_IT; ++ki) {
          const int kr = k0 + ki * K_PER_IT;
          const int gk = kt * BK + kr;
          const bool ok = cOk && (gk < np);
          cp16z(sY + swzInOff(by, kr, ck8), ok ? (yPlane + (size_t)gk * np + gc) : yPlane, ok);
        }
      }
    }
    cpCommit();
  };

  if (nk > 0) issueTile(0, 0);

  uint32_t hc[MT][NT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      hc[mt][nt][0] = 0u;
      hc[mt][nt][1] = 0u;
    }
  }

  const int mi = lane >> 3;
  const int swz = lane & 7;

  for (int kt = 0; kt < nk; ++kt) {
    const int s = kt & 1;
    if (kt + 1 < nk) issueTile(kt + 1, s ^ 1);
    if (kt + 1 < nk) {
      cpWait<1>();
    } else {
      cpWait<0>();
    }
    __syncthreads();

    const uint32_t sX = smBase + (uint32_t)s * STAGE;
    const uint32_t sY = sX + TX;

#pragma unroll
    for (int j = 0; j < K_STEPS; ++j) {
      uint32_t fb[NT][2];
#pragma unroll
      for (int q = 0; q < NT / 2; ++q) {
        uint32_t r[4];
        const int c0 = q * 16;
        if constexpr (!IN_DIR) {
          ldsm4(r, sY + swzOutOff(c0 + (mi >> 1) * 8 + swz, 2 * j + (mi & 1)));
        } else {
          const int ck = ((c0 & 63) >> 3) + (mi >> 1);
          ldsm4t(r, sY + swzInOff(0, 16 * j + (mi & 1) * 8 + swz, ck));
        }
        fb[2 * q][0] = r[0];     fb[2 * q][1] = r[1];
        fb[2 * q + 1][0] = r[2]; fb[2 * q + 1][1] = r[3];
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t fa[4];
        const int r0 = wm * WTM + mt * 16;
        if constexpr (!IN_DIR) {
          ldsm4(fa, sX + swzOutOff(r0 + (mi & 1) * 8 + swz, 2 * j + (mi >> 1)));
        } else {
          const int ck = ((r0 & 63) >> 3) + (mi & 1);
          ldsm4t(fa, sX + swzInOff(r0 >> 6, 16 * j + (mi >> 1) * 8 + swz, ck));
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          mmaC(hc[mt][nt], fa, fb[nt][0], fb[nt][1]);
        }
      }
    }
    __syncthreads();
  }

  // Epilogue: fused alpha * epi[ch] unscaling + bitwise non-finite pvOvf trap + SMEM-staged uint4 BF16 store
  const float sc = alpha * epi[ch];
  int bad = 0;
  const int g = lane >> 2;
  const int t = lane & 3;
  uint32_t* Cs = reinterpret_cast<uint32_t*>(smem);

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int r = wm * WTM + mt * 16 + g;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int c = nt * 4 + t;
      __half2 h0, h1;
      std::memcpy(&h0, &hc[mt][nt][0], 4);
      std::memcpy(&h1, &hc[mt][nt][1], 4);
      const float2 f0 = __half22float2(h0);
      const float2 f1 = __half22float2(h1);
      const float v0 = f0.x * sc;
      const float v1 = f0.y * sc;
      const float v2 = f1.x * sc;
      const float v3 = f1.y * sc;
      bad |= ((__float_as_uint(v0) & 0x7F800000u) == 0x7F800000u);
      bad |= ((__float_as_uint(v1) & 0x7F800000u) == 0x7F800000u);
      bad |= ((__float_as_uint(v2) & 0x7F800000u) == 0x7F800000u);
      bad |= ((__float_as_uint(v3) & 0x7F800000u) == 0x7F800000u);
      const __nv_bfloat162 b0 = __floats2bfloat162_rn(v0, v1);
      const __nv_bfloat162 b1 = __floats2bfloat162_rn(v2, v3);
      uint32_t u0, u1;
      std::memcpy(&u0, &b0, 4);
      std::memcpy(&u1, &b1, 4);
      Cs[r * EPI_CLD + c] = u0;
      Cs[(r + 8) * EPI_CLD + c] = u1;
    }
  }
  if (__any_sync(0xffffffffu, bad) && lane == 0 && ovfp) {
    atomicExch(ovfp, 1u);
  }
  __syncthreads();

  __nv_bfloat16* pPlane = P + (size_t)ch * cs;
  constexpr int CPR = BN / 8;  // 8 uint4 chunks per row
#pragma unroll
  for (int it = 0; it < (BM * CPR) / NTH; ++it) {
    const int u = it * NTH + tid;
    const int r = u / CPR;
    const int cc = u % CPR;
    const int row = m0 + r;
    const int col = n0 + cc * 8;
    if (row < np && col < np) {
      *reinterpret_cast<uint4*>(pPlane + (size_t)row * np + col) =
          *reinterpret_cast<const uint4*>(Cs + r * EPI_CLD + cc * 4);
    }
  }
#else
  (void)X; (void)Y; (void)P; (void)np; (void)cs; (void)alpha; (void)epi; (void)ovfp;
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

}  // namespace

bool ready(int cc, bool capturing) {
  if (cc != 86 && cc != 87 && cc != 89) return false;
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

  cudaFuncAttributes aS{}, aJ{}, aO{}, aI{};
  const bool ok =
      cudaFuncGetAttributes(&aS, scalesK) == cudaSuccess && archAttrOk(aS) &&
      cudaFuncGetAttributes(&aJ, scalesJoinK) == cudaSuccess && archAttrOk(aJ) &&
      cudaFuncGetAttributes(&aO, th16Sm86K<false>) == cudaSuccess && archAttrOk(aO) &&
      cudaFuncGetAttributes(&aI, th16Sm86K<true>) == cudaSuccess && archAttrOk(aI);
  if (!ok) (void)cudaGetLastError();
  gDevState[dev].store(ok ? 1 : 0, std::memory_order_release);
  gTls = { dev, ok ? 1 : 0 };
  return ok;
}

void launchScales(const float* lnS, const float* lnO, const half* Wp, int C,
                  float* sc, int* sh, cudaStream_t stream) {
  if (C < 1) return;
  scalesK<<<(unsigned)((2 * C + 7) / 8), 256, 0, stream>>>(lnS, lnO, Wp, C, sc, sh);
  scalesJoinK<<<(unsigned)((C + 127) / 128), 128, 0, stream>>>(sh, C, sc);
}

void launchRun(bool outgoing, int np, size_t cs, int K, float alpha,
               const half* a, const half* b, __nv_bfloat16* p,
               const float* epi, unsigned* ovf, cudaStream_t stream) {
  if (K < 1 || np < 1) return;
  const int nTilesM = (np + BM - 1) / BM;
  const int nTilesN = (np + BN - 1) / BN;
  const dim3 grid((unsigned)(nTilesM * nTilesN), 1, (unsigned)K);
  if (outgoing) {
    th16Sm86K<false><<<grid, NTH, 0, stream>>>(a, b, p, np, cs, alpha, epi, ovf);
  } else {
    th16Sm86K<true><<<grid, NTH, 0, stream>>>(b, a, p, np, cs, alpha, epi, ovf);
  }
}

}  // namespace th16_sm86

#else

namespace th16_sm86 {
bool ready(int, bool) { return false; }
void launchScales(const float*, const float*, const half*, int, float*, int*, cudaStream_t) {}
void launchRun(bool, int, size_t, int, float, const half*, const half*, __nv_bfloat16*, const float*, unsigned*, cudaStream_t) {}
}  // namespace th16_sm86

#endif
