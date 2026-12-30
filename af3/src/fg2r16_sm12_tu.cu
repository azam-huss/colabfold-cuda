// fg2r16_sm12_tu.cu - Separate translation unit for Blackwell (sm_120 / sm_121) 0-ULP 16-wide pair grid attention.
// Exact bit-for-bit parity with stock flashGrid2R<16, 2, 48, 2, 2, false, false, OT, false, false>.
// Compiled out cleanly when LF_FG2R16_SM12 == 0 (0 symbols emitted).
#include "fg2r16_sm12.h"
#if LF_FG2R16_SM12
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <type_traits>
#include <unordered_map>

namespace fg2r16_sm12 {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#define FG2R16_SM12_DEV 1
static __global__ void __launch_bounds__(32) fg2r16Sm12ProbeK() {}
#else
#define FG2R16_SM12_DEV 0
static __global__ void fg2r16Sm12ProbeK() {}
#endif

#if FG2R16_SM12_DEV
static constexpr float LOG2E_F = 1.4426950408889634074f;
static constexpr uint32_t ONES_H2 = 0x3C003C00u;
__device__ __forceinline__ uint32_t asU32(__half2 h) { return *reinterpret_cast<const uint32_t*>(&h); }
__device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
__device__ __forceinline__ uint32_t pack2(float a, float b) { return asU32(__floats2half2_rn(a, b)); }
__device__ __forceinline__ float sigmH(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ uint32_t ex2h2(uint32_t x) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x));
  return r;
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void mma16816h(uint32_t c[2], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
      : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816(float c[4], const uint32_t a[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816_lsum(float& l0, float& l2, const uint32_t a[4], uint32_t b0, uint32_t b1) {
  float c[4] = { l0, 0.f, l2, 0.f };
  mma16816(c, a, b0, b1);
  l0 = c[0];
  l2 = c[2];
}
#endif

// Zero-pad XOR-swizzled 2-stage D=16 BK=48 kernel (MT=2, WARPS=2/row, RR in {4, 8}):
//   - K/V layout: [48][16] halves, col8 ^ ((row >> 2) & 1) -> 0 bank conflicts, 3,072 B/row.
//   - Bias layout: [64][48] halves, col8 ^ ((row >> 2) & 1) (exact involution on 0..5) -> 0 bank conflicts, 6,144 B shared.
//   - mt-sequential score tile (sh[6][2] = 12 regs) keeps every instantiation <= 128 regs with 0 B stack/spills.
//   - No __restrict__ on pointer arguments for strict alias safety.
template <class OT, int RR, int MIN_BLK>
static __global__ void __launch_bounds__(RR * 64, MIN_BLK)
fg2r16Sm12K(const half* qkvg, const half* bias, int biasStride, OT* out,
            int n, int heads, float scale, const float* qBias, int rowsTotal,
            size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride, int sw) {
#if FG2R16_SM12_DEV
  static_assert(std::is_same_v<OT, half> || std::is_same_v<OT, __nv_bfloat16>, "OT must be half or bf16");
  static_assert(RR == 4 || RR == 8, "RR must be 4 or 8");
  constexpr int MT = 2, LDK = 16, LDB = 48;
  constexpr int NT = RR * 64;
  constexpr size_t STAGE = (size_t)(RR * 2 * BK * LDK + BQ * LDB) * 2u;
  constexpr size_t YS_BYTES = (size_t)RR * 2u * 32u * (D + 8u) * 2u;
  static_assert(YS_BYTES <= 2u * STAGE, "Ys fits inside 2-stage smem");

  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(smem);

  const int rg = (int)threadIdx.x >> 6;
  const int tr = (int)threadIdx.x & 63;
  const int warp = tr >> 5;
  const int lane = tr & 31;
  const int g = lane >> 2;
  const int tig = lane & 3;

  auto kvOffSw = [](int row, int col8) -> uint32_t { return (uint32_t)(row * LDK + ((col8 ^ ((row >> 2) & 1)) << 3)) * 2u; };
  auto bOffSw  = [](int row, int col8) -> uint32_t { return (uint32_t)(row * LDB + ((col8 ^ ((row >> 2) & 1)) << 3)) * 2u; };

  auto KstU = [&](int s) -> uint32_t { return smBase + (uint32_t)((size_t)s * STAGE + (size_t)rg * 2u * BK * LDK * 2u); };
  auto VstU = [&](int s) -> uint32_t { return KstU(s) + (uint32_t)(BK * LDK * 2); };
  auto BstU = [&](int s) -> uint32_t { return smBase + (uint32_t)((size_t)s * STAGE + (size_t)RR * 2u * BK * LDK * 2u); };

  const int perHead = (rowsTotal + RR - 1) / RR;
  int b = (int)blockIdx.y;
  int qt = (int)blockIdx.x;
  if (sw > 0) {
    const int nq = (int)gridDim.x;
    const int L = b * nq + qt;
    const int perHeadBlocks = perHead * nq;
    const int r = L % perHeadBlocks;
    const int group = r / (sw * nq);
    const int within = r % (sw * nq);
    const int left = perHead - group * sw;
    const int gsz = left < sw ? left : sw;
    b = (L / perHeadBlocks) * perHead + group * sw + within % gsz;
    qt = within / gsz;
  } else if (sw < 0) {
    b = ((int)blockIdx.y % heads) * perHead + (int)blockIdx.y / heads;
    qt = (int)blockIdx.x;
  }

  const int h = b / perHead;
  int rl = (b % perHead) * RR + rg;
  const bool live = rl < rowsTotal;
  if (!live) rl = rowsTotal - 1;

  const int Wd = heads * D;
  const half* base = qkvg + (size_t)rl * rowStride + (size_t)h * D;
  const int q0 = (int)qt * BQ;
  const half* biasHead = bias + (size_t)h * (size_t)n * (size_t)biasStride;

  constexpr int B_CHUNKS = BQ * 6;
  constexpr int B_PER = (B_CHUNKS + NT - 1) / NT;

  auto cpAsync16U = [](uint32_t s, const void* src, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(src), "r"(ok ? 16 : 0) : "memory");
  };
  auto ldsm4U = [](uint32_t r[4], uint32_t s) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
  };
  auto ldsm4tU = [](uint32_t r[4], uint32_t s) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(s));
  };

  const half* kvRun = base + Wd;
  const half* bRun = biasHead;
  const size_t kvStep = (size_t)BK * posStride;

  auto issue = [&](int j0, int st) {
    const uint32_t K = KstU(st), V = VstU(st), B = BstU(st);
    const bool last = j0 + BK > n;
    if (!last) {
      {
        const int jj = tr >> 1, c8 = tr & 1;
        const uint32_t off = kvOffSw(jj, c8);
        const half* src = kvRun + (size_t)jj * posStride + c8 * 8;
        cpAsync16U(K + off, src, true);
        cpAsync16U(V + off, src + Wd, true);
      }
      if (tr < 32) {
        const int u = 64 + tr, jj = u >> 1, c8 = u & 1;
        const uint32_t off = kvOffSw(jj, c8);
        const half* src = kvRun + (size_t)jj * posStride + c8 * 8;
        cpAsync16U(K + off, src, true);
        cpAsync16U(V + off, src + Wd, true);
      }
#pragma unroll 1
      for (int k = 0; k < B_PER; ++k) {
        const int u = k * NT + (int)threadIdx.x;
        if (B_CHUNKS % NT == 0 || u < B_CHUNKS) {
          const int qi = u / 6, c8 = u % 6, i = q0 + qi;
          const bool ok = i < n;
          cpAsync16U(B + bOffSw(qi, c8), ok ? (bRun + (size_t)i * (size_t)biasStride + c8 * 8) : biasHead, ok);
        }
      }
      kvRun += kvStep;
      bRun += BK;
      cpCommit();
      return;
    }
    {
      const int jj = tr >> 1, c8 = tr & 1;
      const uint32_t off = kvOffSw(jj, c8);
      const bool ok = j0 + jj < n;
      const half* src = ok ? (kvRun + (size_t)jj * posStride + c8 * 8) : base;
      cpAsync16U(K + off, src, ok);
      cpAsync16U(V + off, src + Wd, ok);
    }
    if (tr < 32) {
      const int u = 64 + tr, jj = u >> 1, c8 = u & 1;
      const uint32_t off = kvOffSw(jj, c8);
      const bool ok = j0 + jj < n;
      const half* src = ok ? (kvRun + (size_t)jj * posStride + c8 * 8) : base;
      cpAsync16U(K + off, src, ok);
      cpAsync16U(V + off, src + Wd, ok);
    }
#pragma unroll 1
    for (int k = 0; k < B_PER; ++k) {
      const int u = k * NT + (int)threadIdx.x;
      if (B_CHUNKS % NT == 0 || u < B_CHUNKS) {
        const int qi = u / 6, c8 = u % 6, i = q0 + qi;
        const bool ok = (i < n) && (j0 + c8 * 8 < n);
        cpAsync16U(B + bOffSw(qi, c8), ok ? (bRun + (size_t)i * (size_t)biasStride + c8 * 8) : biasHead, ok);
      }
    }
    cpCommit();
  };

  issue(0, 0);

  auto q2 = [&](int i, int e) -> uint32_t {
    if (i >= n) return 0u;
    float2 f = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i * posStride + e));
    if (qBias) {
      f.x += qBias[h * D + e];
      f.y += qBias[h * D + e + 1];
    }
    return pack2(f.x * scale * LOG2E_F, f.y * scale * LOG2E_F);
  };

  const bool warpLive = q0 + warp * 32 < n;
  uint32_t qa[MT][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int i0 = q0 + warp * 32 + mt * 16 + g;
    const int e = tig * 2;
    qa[mt][0] = q2(i0, e);
    qa[mt][1] = q2(i0 + 8, e);
    qa[mt][2] = q2(i0, e + 8);
    qa[mt][3] = q2(i0 + 8, e + 8);
  }

  float o[MT][2][4] = {};
  float mx[MT][2];
  float lsum0[MT] = {}, lsum2[MT] = {};
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;

  const int tiles = (n + BK - 1) / BK;
  for (int tile = 0; tile < tiles; ++tile) {
    const int st = tile & 1;
    cpWait<0>();
    __syncthreads();
    if (tile + 1 < tiles) issue((tile + 1) * BK, st ^ 1);
    if (warpLive) {
      const uint32_t K = KstU(st), V = VstU(st), B = BstU(st);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        uint32_t sh[6][2];
        const int brow = warp * 32 + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
        for (int nt = 0; nt < 6; nt += 2) {
          uint32_t r4[4];
          ldsm4U(r4, B + bOffSw(brow, nt + (lane >> 4)));
          sh[nt][0] = r4[0]; sh[nt][1] = r4[1];
          sh[nt + 1][0] = r4[2]; sh[nt + 1][1] = r4[3];
        }
        if (tile == tiles - 1) {
#pragma unroll
          for (int nt = 0; nt < 6; ++nt) {
            const int jg = tile * BK + nt * 8 + tig * 2;
            if (jg >= n) {
              sh[nt][0] = (sh[nt][0] & 0xFFFF0000u) | 0xFC00u;
              sh[nt][1] = (sh[nt][1] & 0xFFFF0000u) | 0xFC00u;
            }
            if (jg + 1 >= n) {
              sh[nt][0] = (sh[nt][0] & 0xFFFFu) | 0xFC000000u;
              sh[nt][1] = (sh[nt][1] & 0xFFFFu) | 0xFC000000u;
            }
          }
        }
#pragma unroll
        for (int nt = 0; nt < 6; nt += 2) {
          uint32_t kb[4];
          ldsm4U(kb, K + kvOffSw((nt + (lane >> 4)) * 8 + (lane & 7), (lane >> 3) & 1));
          mma16816h(sh[nt], qa[mt], kb[0], kb[1]);
          mma16816h(sh[nt + 1], qa[mt], kb[2], kb[3]);
        }
        __half2 x0 = asH2(sh[0][0]), x1 = asH2(sh[0][1]);
#pragma unroll
        for (int nt = 1; nt < 6; ++nt) {
          x0 = __hmax2(x0, asH2(sh[nt][0]));
          x1 = __hmax2(x1, asH2(sh[nt][1]));
        }
        float t0 = fmaxf(__low2float(x0), __high2float(x0));
        float t1 = fmaxf(__low2float(x1), __high2float(x1));
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1));
        t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1));
        t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
        __half2 hn0, hn1;
        if (tile == 0) {
          const float n0 = __half2float(__float2half(t0));
          const float n1 = __half2float(__float2half(t1));
          mx[mt][0] = n0; mx[mt][1] = n1;
          hn0 = __float2half2_rn(n0); hn1 = __float2half2_rn(n1);
        } else {
          const float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0)));
          const float n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
          const float c0 = exp2f(mx[mt][0] - n0);
          const float c1 = exp2f(mx[mt][1] - n1);
          mx[mt][0] = n0; mx[mt][1] = n1;
#pragma unroll
          for (int et = 0; et < 2; ++et) {
            o[mt][et][0] *= c0; o[mt][et][1] *= c0;
            o[mt][et][2] *= c1; o[mt][et][3] *= c1;
          }
          lsum0[mt] *= c0; lsum2[mt] *= c1;
          hn0 = __float2half2_rn(n0); hn1 = __float2half2_rn(n1);
        }
#pragma unroll
        for (int t = 0; t < 3; ++t) {
          uint32_t vb[4], pa[4];
          ldsm4tU(vb, V + kvOffSw(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), lane >> 4));
          pa[0] = ex2h2(asU32(__hsub2(asH2(sh[2 * t][0]), hn0)));
          pa[1] = ex2h2(asU32(__hsub2(asH2(sh[2 * t][1]), hn1)));
          pa[2] = ex2h2(asU32(__hsub2(asH2(sh[2 * t + 1][0]), hn0)));
          pa[3] = ex2h2(asU32(__hsub2(asH2(sh[2 * t + 1][1]), hn1)));
          mma16816_lsum(lsum0[mt], lsum2[mt], pa, ONES_H2, ONES_H2);
          mma16816(o[mt][0], pa, vb[0], vb[1]);
          mma16816(o[mt][1], pa, vb[2], vb[3]);
        }
      }
    }
  }

  __syncthreads();
  if (!live || !warpLive) return;

  OT* Ys = reinterpret_cast<OT*>(smem) + (size_t)(threadIdx.x >> 5) * 32u * (D + 8u);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float inv0 = 1.f / lsum0[mt];
    const float inv1 = 1.f / lsum2[mt];
    const int r0 = q0 + warp * 32 + mt * 16 + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int et = 0; et < 2; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 ga0 = r0 < n ? __half22float2(*reinterpret_cast<const half2*>(base + (size_t)r0 * posStride + 3 * Wd + e))
                                : make_float2(0.f, 0.f);
      const float2 ga1 = r1 < n ? __half22float2(*reinterpret_cast<const half2*>(base + (size_t)r1 * posStride + 3 * Wd + e))
                                : make_float2(0.f, 0.f);
      const float y00 = o[mt][et][0] * inv0 * sigmH(ga0.x);
      const float y01 = o[mt][et][1] * inv0 * sigmH(ga0.y);
      const float y10 = o[mt][et][2] * inv1 * sigmH(ga1.x);
      const float y11 = o[mt][et][3] * inv1 * sigmH(ga1.y);
      if constexpr (std::is_same_v<OT, half>) {
        *reinterpret_cast<half2*>(Ys + (mt * 16 + g) * (D + 8) + e)     = __floats2half2_rn(y00, y01);
        *reinterpret_cast<half2*>(Ys + (mt * 16 + g + 8) * (D + 8) + e) = __floats2half2_rn(y10, y11);
      } else {
        *reinterpret_cast<__nv_bfloat162*>(Ys + (mt * 16 + g) * (D + 8) + e)     = __floats2bfloat162_rn(y00, y01);
        *reinterpret_cast<__nv_bfloat162*>(Ys + (mt * 16 + g + 8) * (D + 8) + e) = __floats2bfloat162_rn(y10, y11);
      }
    }
  }
  __syncwarp();
#pragma unroll
  for (int r0 = 0; r0 < 32; r0 += 16) {
    const int r = r0 + (lane >> 1);
    const int c = (lane & 1) * 8;
    const int i = q0 + warp * 32 + r;
    if (i < n) {
      *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + (size_t)h * D + c) =
          *reinterpret_cast<const uint4*>(Ys + r * (D + 8) + c);
    }
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)out; (void)n; (void)heads; (void)scale; (void)qBias;
  (void)rowsTotal; (void)rowStride; (void)posStride; (void)outRowStride; (void)outPosStride; (void)sw;
#endif
}

static bool probeDeviceReady(int dev) {
  int maj = 0, minr = 0, maxOpt = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxOpt, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (maj != 12 || (minr != 0 && minr != 1)) return false;
  const int targetBin = maj * 10 + minr;

  cudaFuncAttributes ap{};
  if (cudaFuncGetAttributes(&ap, fg2r16Sm12ProbeK) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (ap.binaryVersion != targetBin || ap.ptxVersion < 120 || ap.maxThreadsPerBlock != 32) return false;

  static std::mutex attrMu;
  auto prep = [&](const void* fn, int threads, size_t smem, int minBlk) -> bool {
    cudaFuncAttributes a{};
    if (cudaFuncGetAttributes(&a, fn) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (a.binaryVersion != targetBin || a.ptxVersion < 120 || a.numRegs <= 4) return false;
    if (a.sharedSizeBytes + smem > (size_t)maxOpt) return false;
    if (smem > 48u * 1024u) {
      std::lock_guard<std::mutex> lk(attrMu);
      if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
    }
    int occ = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, fn, threads, smem) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    return occ >= minBlk;
  };
  return prep(reinterpret_cast<const void*>(fg2r16Sm12K<half, RR4, 2>), RR4 * 64, RR4_SMEM, 2) &&
         prep(reinterpret_cast<const void*>(fg2r16Sm12K<__nv_bfloat16, RR4, 2>), RR4 * 64, RR4_SMEM, 2) &&
         prep(reinterpret_cast<const void*>(fg2r16Sm12K<half, RR8, 1>), RR8 * 64, RR8_SMEM, 1) &&
         prep(reinterpret_cast<const void*>(fg2r16Sm12K<__nv_bfloat16, RR8, 1>), RR8 * 64, RR8_SMEM, 1);
}

bool ready(bool capturing) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  static std::mutex mu;
  static std::unordered_map<int, int> cache;
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(dev);
    if (it != cache.end()) return it->second != 0;
  }
  if (capturing) return false;
  const bool ok = probeDeviceReady(dev);
  std::lock_guard<std::mutex> lk(mu);
  cache[dev] = ok ? 1 : 0;
  return ok;
}

template <class OT>
static bool launchImpl(const half* qkvg, const half* bias, int biasStride, OT* out,
                       int n, int heads, float scale, const float* qBias, size_t rows,
                       size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                       int sw, cudaStream_t stream) {
  if (!qkvg || !bias || !out || n < 1 || heads < 1 || heads > 65535 || rows < 32 || biasStride < n) return false;
  if ((biasStride & 7) != 0 || (rowStride & 7u) != 0 || (posStride & 7u) != 0 ||
      (outRowStride & 7u) != 0 || (outPosStride & 7u) != 0) {
    return false;
  }
  if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15u) != 0) return false;
  if (qBias && (((uintptr_t)qBias) & 3u) != 0) return false;
  if ((size_t)(n + BQ - 1) / (size_t)BQ > 0x7FFFFFFFull) return false;

  const bool useRR8 = (n >= RR8_MIN_N && rows >= RR8_MIN_ROWS);
  const int rr = useRR8 ? RR8 : RR4;
  const size_t per = (size_t)(65535 / heads) * (size_t)rr;
  if (per == 0) return false;

  for (size_t at = 0; at < rows; at += per) {
    const size_t r = std::min(per, rows - at);
    const size_t perHead = (r + (size_t)rr - 1u) / (size_t)rr;
    const dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)(perHead * (size_t)heads));
    if (useRR8) {
      fg2r16Sm12K<OT, RR8, 1><<<grid, RR8 * 64, RR8_SMEM, stream>>>(
          qkvg + at * rowStride, bias, biasStride, out + at * outRowStride,
          n, heads, scale, qBias, (int)r, rowStride, posStride, outRowStride, outPosStride, sw);
    } else {
      fg2r16Sm12K<OT, RR4, 2><<<grid, RR4 * 64, RR4_SMEM, stream>>>(
          qkvg + at * rowStride, bias, biasStride, out + at * outRowStride,
          n, heads, scale, qBias, (int)r, rowStride, posStride, outRowStride, outPosStride, sw);
    }
  }
  return true;
}

bool launchHalf(const half* qkvg, const half* bias, int biasStride, half* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, cudaStream_t stream) {
  return launchImpl<half>(qkvg, bias, biasStride, out, n, heads, scale, qBias, rows,
                          rowStride, posStride, outRowStride, outPosStride, sw, stream);
}

bool launchBf16(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, cudaStream_t stream) {
  return launchImpl<__nv_bfloat16>(qkvg, bias, biasStride, out, n, heads, scale, qBias, rows,
                                   rowStride, posStride, outRowStride, outPosStride, sw, stream);
}
}  // namespace fg2r16_sm12
#endif
