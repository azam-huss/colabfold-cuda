// af2_flash80_tu.cu - Dedicated TU for Ampere (sm_80 A100) High-Occupancy D=32 BK=64 Flash Attention.
//   RR=2, WARPS=2, MT=2 (128 threads), BQ=64, BK=64, D=32.
//   Zero-padding XOR-swizzled SMEM: 49152 B (NB=false) / 32768 B (NB=true) -> 3 blocks/SM = 12 warps/SM on A100!
//   (+50% higher occupancy than stock flashGrid2R<BK=64> which uses 59392 B -> only 2 blk/SM = 8 warps/SM!)
//   Opt-out: -DLF_AF2_SM8X=0 or -DLF_AF2_FLASH80=0 (empty TU).
// Adapted from af3/src/flash.cuh (THE BEER-WARE LICENSE, Revision 42).
#define LF_TLS thread_local
#define LF_FLASH80_TU 1
#include "af2_flash80.h"

#if LF_AF2_FLASH80
#include <cstdint>
#include <type_traits>

namespace flash80 {

namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
constexpr float LOG2E = 1.4426950408889634f;
constexpr uint32_t ONES_H2 = 0x3C003C00u;

__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool valid) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = valid ? *reinterpret_cast<const uint4*>(src) : make_uint4(0, 0, 0, 0);
#endif
}
__device__ __forceinline__ void cpCommit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void cpWait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void mma16816_lsum(float& l0, float& l2, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  float d1 = 0.f, d3 = 0.f;
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(l0), "+f"(d1), "+f"(l2), "+f"(d3) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ uint32_t ex2h2(uint32_t x) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x));
  return r;
}
__device__ __forceinline__ float sigm(float x) {
  return 1.f / (1.f + __expf(-x));
}
template <class OT>
__device__ __forceinline__ uint32_t badOT2(uint32_t u) {
  constexpr uint32_t M = std::is_same_v<OT, half> ? 0x7C00u : 0x7F80u;
  return (((u & M) == M) || ((u & (M << 16)) == (M << 16))) ? 1u : 0u;
}

// Zero-bank-conflict swizzle for [BK=64][D=32] half (64B/row = 4 chunks of 16B = 8 halves)
__device__ __forceinline__ int swKV(int r, int c8) {
  return r * 32 + ((c8 ^ ((r >> 1) & 3)) << 3);
}
// Zero-bank-conflict swizzle for [BQ=64][BK=64] half (128B/row = 8 chunks of 16B = 8 halves)
__device__ __forceinline__ int swB(int r, int c8) {
  return r * 64 + ((c8 ^ (r & 7)) << 3);
}
#endif

}  // namespace

// =================================================================================================
// af2Flash80K<NB, OT>:
//   RR=2, WARPS=2, MT=2 (128 threads), BQ=64, BK=64, D=32.
//   SMEM: 49152 B (NB=false) or 32768 B (NB=true) -> 3 blocks/SM = 12 warps/SM on A100 (164 KB)!
//   KITE-clean integer offsets (never forms out-of-range pointers) + double-buffered kb/vb +
//   ldsm4 swizzled bias + ACC16 + SPEC_RISE=4 + 0 spills.
// =================================================================================================
template <bool NB, class OT>
__global__ void __launch_bounds__(128, 3)
af2Flash80K(const half* __restrict__ qkvg, const half* __restrict__ bias, int biasStride,
            OT* __restrict__ out, int n, int heads, size_t rowsTotal, float scale, int sw,
            unsigned* __restrict__ pvOvf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
  constexpr int WARPS = 2, MT = 2, RR = 2, D = 32, BK = 64, BQ = 64, NTR = 64;
  constexpr size_t KV_BYTES = (size_t)RR * BK * D * 2;          // 8192 B
  constexpr size_t B_BYTES  = NB ? 0 : (size_t)BQ * BK * 2;     // 8192 B or 0
  constexpr size_t STAGE    = 2 * KV_BYTES + B_BYTES;           // 24576 B (48 KB total) or 16384 B (32 KB total)
  static_assert(2 * STAGE <= 49152 && (size_t)WARPS * RR * 16 * MT * (D + 8) * 2 <= 2 * STAGE, "fits 48 KB for 3 blk/SM");
  extern __shared__ __align__(16) uint8_t smem[];

  const int tid = (int)threadIdx.x;
  const int rg = tid / NTR, tr = tid % NTR;
  const int warp = tr >> 5, lane = tr & 31, g = lane >> 2, tig = lane & 3;

  const size_t perHead = (rowsTotal + RR - 1) / RR;
  unsigned b = blockIdx.y, qt = blockIdx.x;
  if (sw < 0) {
    const unsigned nq = gridDim.x, L = blockIdx.y * nq + blockIdx.x;
    const unsigned rgrp = L / (unsigned)(heads * nq), rem = L - rgrp * (unsigned)(heads * nq);
    b = (rem % (unsigned)heads) * (unsigned)perHead + rgrp;
    qt = rem / (unsigned)heads;
  } else if (sw > 0) {
    const unsigned nq = gridDim.x, ph = (unsigned)perHead, L = blockIdx.y * nq + blockIdx.x, phb = ph * nq;
    const unsigned r = L % phb, group = r / (sw * nq), within = r % (sw * nq), left = ph - group * sw;
    const unsigned gsz = left < (unsigned)sw ? left : (unsigned)sw;
    b = (L / phb) * ph + group * sw + within % gsz;
    qt = within / gsz;
  }
  const int h = (int)(b / (unsigned)perHead), q0 = (int)qt * BQ;
  const size_t rBase = (size_t)(b % (unsigned)perHead) * RR;
  const size_t rl = rBase + rg;
  const bool live = rl < rowsTotal;
  const size_t Wd = (size_t)heads * D;
  const size_t rowStride = (size_t)n * 4 * Wd, posStride = 4 * Wd;
  const size_t outRowStride = (size_t)n * Wd, outPosStride = Wd;

  const half* base = qkvg + (live ? rl : rowsTotal - 1) * rowStride + h * D;
  const half* biasHead = NB ? nullptr : (bias + (size_t)h * n * biasStride);

  auto asH2 = [](uint32_t u) -> __half2 { return *reinterpret_cast<const __half2*>(&u); };
  auto asU32 = [](__half2 x) -> uint32_t { return *reinterpret_cast<const uint32_t*>(&x); };
  auto pack2 = [&](float a, float b2) -> uint32_t { return asU32(__floats2half2_rn(a, b2)); };

  auto Kst = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * STAGE) + rg * BK * D; };
  auto Vst = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * STAGE + KV_BYTES) + rg * BK * D; };
  auto Bst = [&](int s) { return reinterpret_cast<half*>(smem + (size_t)s * STAGE + 2 * KV_BYTES); };

  // Integer running offsets (KITE-clean: never form out-of-range pointers even when unreferenced).
  const int kvJ0 = tr >> 2, kvC8 = tr & 3;
  const int kvOffSmem = swKV(kvJ0, kvC8);
  size_t kvOff = (size_t)kvJ0 * posStride + Wd + (size_t)kvC8 * 8;
  const size_t kv16Step = (size_t)16 * posStride;
  const size_t kvStep = (size_t)BK * posStride;

  const int bQi0 = tid >> 3, bC8 = tid & 7;
  const int bOffSmem = swB(bQi0, bC8);
  const size_t bRowBase = (size_t)(q0 + bQi0 < n ? (q0 + bQi0) : 0) * biasStride + (size_t)bC8 * 8;
  const size_t b16Step = (size_t)16 * biasStride;
  size_t bOff = bRowBase;
  uint32_t bMask = 0u;
  if constexpr (!NB) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (q0 + k * 16 + bQi0 < n) bMask |= (1u << k);
    }
  }

  auto issue = [&](int j0, int st) {
    half *K = Kst(st), *V = Vst(st), *B = Bst(st);
    const bool last = j0 + BK > n;
    if (!last) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const half* kp = base + kvOff + k * kv16Step;
        cpAsync16(K + kvOffSmem + k * 512, kp, true);
        cpAsync16(V + kvOffSmem + k * 512, kp + Wd, true);
      }
      kvOff += kvStep;
      if constexpr (!NB) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const bool ok = (bMask >> k) & 1u;
          cpAsync16(B + bOffSmem + k * 1024, ok ? (biasHead + bOff + k * b16Step) : biasHead, ok);
        }
        bOff += BK;
      }
      cpCommit();
      return;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const bool ok = j0 + k * 16 + kvJ0 < n;
      const half* kp = ok ? (base + kvOff + k * kv16Step) : base;
      cpAsync16(K + kvOffSmem + k * 512, kp, ok);
      cpAsync16(V + kvOffSmem + k * 512, ok ? (kp + Wd) : base, ok);
    }
    if constexpr (!NB) {
      const bool cOk = j0 + bC8 * 8 < n;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const bool ok = cOk && (((bMask >> k) & 1u) != 0u);
        cpAsync16(B + bOffSmem + k * 1024, ok ? (biasHead + bOff + k * b16Step) : biasHead, ok);
      }
    }
    cpCommit();
  };

  issue(0, 0);

  // Overlapped gate prefetch into the idle stage under the last tile (NB=true: 16 KB stage >= 10240 + 8192? false -> direct)
  constexpr size_t YS_BYTES = (size_t)WARPS * RR * 16 * MT * (D + 8) * 2;  // 10240 B
  constexpr size_t G_OFF = (YS_BYTES + 127) / 128 * 128;
  constexpr bool GATE_SM = NB && (G_OFF + (size_t)RR * BQ * D * 2 <= STAGE);

  auto q2 = [&](int i, int e) -> uint32_t {
    if (i >= n) return 0u;
    const float2 f = __half22float2(*reinterpret_cast<const half2*>(base + (size_t)i * posStride + e));
    return pack2(f.x * scale * LOG2E, f.y * scale * LOG2E);
  };
  auto ib = [&](int mt) { return q0 + warp * 16 * MT + mt * 16 + g; };
  const bool warpLive = q0 + warp * 16 * MT < n;

  uint32_t qa[MT][2][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int e = ks * 16 + tig * 2;
      qa[mt][ks][0] = q2(ib(mt), e);     qa[mt][ks][1] = q2(ib(mt) + 8, e);
      qa[mt][ks][2] = q2(ib(mt), e + 8); qa[mt][ks][3] = q2(ib(mt) + 8, e + 8);
    }
  }

  uint32_t o[MT][4][2] = {};
  float mx[MT][2], lsum0[MT] = {}, lsum2[MT] = {};
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) { mx[mt][0] = mx[mt][1] = -INFINITY; }

  const int tiles = (n + BK - 1) / BK;
  for (int tile = 0; tile < tiles; ++tile) {
    const int st = tile & 1;
    cpWait<0>();
    __syncthreads();
    if (tile + 1 < tiles) {
      issue((tile + 1) * BK, st ^ 1);
    } else if constexpr (GATE_SM) {
      half* G = reinterpret_cast<half*>(smem + (size_t)(st ^ 1) * STAGE + G_OFF) + (size_t)rg * BQ * D;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int u = k * NTR + tr, qi = u >> 2, c = (u & 3) * 8, i = q0 + qi;
        cpAsync16(G + qi * D + c, i < n ? (base + (size_t)i * posStride + 3 * Wd + c) : base, i < n);
      }
      cpCommit();
    }

    if (warpLive) {
      const half *K = Kst(st), *V = Vst(st), *B = Bst(st);
      uint32_t sh[MT][BK / 8][2];
      if constexpr (!NB) {
        const int br0 = (lane & 7) + ((lane >> 3) & 1) * 8, bc0 = lane >> 4;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int rb = warp * 16 * MT + mt * 16 + br0;
#pragma unroll
          for (int nt = 0; nt < BK / 8; nt += 2) {
            uint32_t r4[4];
            ldsm4(r4, B + swB(rb, nt + bc0));
            sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1];
            sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
          }
        }
      }
      uint32_t kb[2][4];
      ldsm4(kb[0], K + swKV(lane & 7, lane >> 3));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int nt = 0; nt < BK / 8; ++nt) {
          if constexpr (NB) { sh[mt][nt][0] = 0u; sh[mt][nt][1] = 0u; }
          if (tile == tiles - 1) {
            const int jg = tile * BK + nt * 8 + tig * 2;
            if (jg >= n) {
              sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u;
              sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u;
            }
            if (jg + 1 >= n) {
              sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u;
              sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u;
            }
          }
        }
      }
#pragma unroll
      for (int nt = 0; nt < BK / 8; ++nt) {
        const int cur = nt & 1;
        if (nt + 1 < BK / 8) ldsm4(kb[cur ^ 1], K + swKV((nt + 1) * 8 + (lane & 7), lane >> 3));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816h(sh[mt][nt], qa[mt][0], kb[cur][0], kb[cur][1]);
          mma16816h(sh[mt][nt], qa[mt][1], kb[cur][2], kb[cur][3]);
        }
      }

      constexpr float SPEC_RISE = 4.f;
      __half2 hn[MT][2];
      float t0_[MT], t1_[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = asH2(sh[mt][0][0]), x1 = asH2(sh[mt][0][1]);
#pragma unroll
        for (int nt = 1; nt < BK / 8; ++nt) { x0 = __hmax2(x0, asH2(sh[mt][nt][0])); x1 = __hmax2(x1, asH2(sh[mt][nt][1])); }
        t0_[mt] = fmaxf(__low2float(x0), __high2float(x0));
        t1_[mt] = fmaxf(__low2float(x1), __high2float(x1));
      }
      bool full = true;
      if (tile > 0) {
        bool over = false;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) { over |= t0_[mt] > mx[mt][0] + SPEC_RISE || t1_[mt] > mx[mt][1] + SPEC_RISE; }
        full = __any_sync(~0u, over);
        if (!full) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            hn[mt][0] = __float2half2_rn(mx[mt][0] + 8.f);
            hn[mt][1] = __float2half2_rn(mx[mt][1] + 8.f);
          }
        }
      }
      uint32_t vb[2][4];
      ldsm4t(vb[0], V + swKV(((lane >> 3) & 1) * 8 + (lane & 7), lane >> 4));
      if (full) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          float t0 = t0_[mt], t1 = t1_[mt];
          t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
          t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
          if (tile == 0) {
            const float n0 = __half2float(__float2half(t0)), n1 = __half2float(__float2half(t1));
            mx[mt][0] = n0; mx[mt][1] = n1;
            hn[mt][0] = __float2half2_rn(n0 + 8.f); hn[mt][1] = __float2half2_rn(n1 + 8.f);
          } else {
            const float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0)));
            const float n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
            const float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
            mx[mt][0] = n0; mx[mt][1] = n1;
            const __half2 h0 = __float2half2_rn(c0), h1 = __float2half2_rn(c1);
#pragma unroll
            for (int et = 0; et < 4; ++et) {
              o[mt][et][0] = asU32(__hmul2(asH2(o[mt][et][0]), h0));
              o[mt][et][1] = asU32(__hmul2(asH2(o[mt][et][1]), h1));
            }
            lsum0[mt] *= c0; lsum2[mt] *= c1;
            hn[mt][0] = __float2half2_rn(n0 + 8.f); hn[mt][1] = __float2half2_rn(n1 + 8.f);
          }
        }
      }
#pragma unroll
      for (int t = 0; t < BK / 16; ++t) {
        uint32_t pa[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          pa[mt][0] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][0]), hn[mt][0])));
          pa[mt][1] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t][1]), hn[mt][1])));
          pa[mt][2] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][0]), hn[mt][0])));
          pa[mt][3] = ex2h2(asU32(__hsub2(asH2(sh[mt][2 * t + 1][1]), hn[mt][1])));
          mma16816_lsum(lsum0[mt], lsum2[mt], pa[mt], ONES_H2, ONES_H2);
        }
#pragma unroll
        for (int et = 0; et < 4; et += 2) {
          const int cur = (t * 2 + (et >> 1)) & 1;
          if (et + 2 < 4)
            ldsm4t(vb[cur ^ 1], V + swKV(t * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), 2 + (lane >> 4)));
          else if (t + 1 < BK / 16)
            ldsm4t(vb[cur ^ 1], V + swKV((t + 1) * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), lane >> 4));
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            mma16816h(o[mt][et],     pa[mt], vb[cur][0], vb[cur][1]);
            mma16816h(o[mt][et + 1], pa[mt], vb[cur][2], vb[cur][3]);
          }
        }
      }
    }
  }

  if constexpr (GATE_SM) { cpWait<0>(); __syncthreads(); }
  half2 ga[MT][4], gb[MT][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int i0 = ib(mt), i1 = i0 + 8;
    if constexpr (GATE_SM) {
      const half* G = reinterpret_cast<const half*>(smem + (size_t)(tiles & 1) * STAGE + G_OFF) + (size_t)rg * BQ * D;
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        const int e = et * 8 + tig * 2;
        ga[mt][et] = *reinterpret_cast<const half2*>(G + (i0 - q0) * D + e);
        gb[mt][et] = *reinterpret_cast<const half2*>(G + (i1 - q0) * D + e);
      }
    } else {
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        const int e = et * 8 + tig * 2;
        ga[mt][et] = i0 < n ? *reinterpret_cast<const half2*>(base + (size_t)i0 * posStride + 3 * Wd + e) : half2{};
        gb[mt][et] = i1 < n ? *reinterpret_cast<const half2*>(base + (size_t)i1 * posStride + 3 * Wd + e) : half2{};
      }
    }
  }
  if constexpr (!GATE_SM) { __syncthreads(); }

  half* Ys = reinterpret_cast<half*>(smem) + (size_t)(tid >> 5) * (16 * MT) * (D + 8);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const float inv0 = 1.f / lsum0[mt], inv1 = 1.f / lsum2[mt];
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const int e = et * 8 + tig * 2;
      const float2 a = __half22float2(ga[mt][et]), b2 = __half22float2(gb[mt][et]);
      const float2 f0 = __half22float2(asH2(o[mt][et][0])), f1 = __half22float2(asH2(o[mt][et][1]));
      auto cv = [](float x, float y) {
        if constexpr (std::is_same_v<OT, half>) { return __floats2half2_rn(x, y); }
        else { return __floats2bfloat162_rn(x, y); }
      };
      using OT2 = decltype(cv(0.f, 0.f));
      *reinterpret_cast<OT2*>(Ys + (mt * 16 + g) * (D + 8) + e)     = cv(f0.x * inv0 * sigm(a.x), f0.y * inv0 * sigm(a.y));
      *reinterpret_cast<OT2*>(Ys + (mt * 16 + g + 8) * (D + 8) + e) = cv(f1.x * inv1 * sigm(b2.x), f1.y * inv1 * sigm(b2.y));
    }
  }
  __syncwarp();
  uint32_t bad = 0u;
#pragma unroll
  for (int r0 = 0; r0 < 16 * MT; r0 += 8) {
    const int r = r0 + (lane >> 2), c = (lane & 3) * 8;
    const int i = q0 + warp * 16 * MT + r;
    if (live && i < n) {
      const uint4 v = *reinterpret_cast<const uint4*>(Ys + r * (D + 8) + c);
      *reinterpret_cast<uint4*>(out + rl * outRowStride + (size_t)i * outPosStride + h * D + c) = v;
      bad |= badOT2<OT>(v.x) | badOT2<OT>(v.y) | badOT2<OT>(v.z) | badOT2<OT>(v.w);
    }
  }
  if (pvOvf && __any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0) atomicExch(pvOvf, 1u);
#else
  if (threadIdx.x == 0) __trap();
#endif
}

bool tu_ready() {
  cudaFuncAttributes attr{};
  cudaError_t err = cudaFuncGetAttributes(&attr, af2Flash80K<false, half>);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (attr.ptxVersion != 80) return false;
  auto setAttr = [](auto k, int bytes) -> bool {
    cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (e != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    return true;
  };
  return setAttr(af2Flash80K<false, half>, 49152) &&
         setAttr(af2Flash80K<false, __nv_bfloat16>, 49152) &&
         setAttr(af2Flash80K<true, half>, 32768) &&
         setAttr(af2Flash80K<true, __nv_bfloat16>, 32768);
}

bool tu_flash80(bool noBias, bool outBf16,
                const half* qkvg, const half* bias, int biasStride,
                void* out, int n, int heads, size_t rows, float scale,
                unsigned* pvOvf, cudaStream_t stream) {
  if (n <= 0 || rows == 0 || heads <= 0 || heads > 65535) return false;
  constexpr int BQ = 64, RR = 2, D = 32;
  const int sb = noBias ? 32768 : 49152;
  const int sw = (!noBias && n >= 3500) ? 4 : -1;
  const size_t Wd = (size_t)heads * D;
  const size_t rowStride = (size_t)n * 4 * Wd;
  const size_t outRowStride = (size_t)n * Wd;
  const size_t per = (size_t)(65535 / heads) * RR;

  for (size_t at = 0; at < rows; at += per) {
    const size_t r = (rows - at < per) ? (rows - at) : per;
    const dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)(((r + RR - 1) / RR) * (size_t)heads));
    const half* qk = qkvg + at * rowStride;
    if (noBias) {
      if (outBf16) af2Flash80K<true, __nv_bfloat16><<<grid, 128, sb, stream>>>(qk, bias, biasStride, (__nv_bfloat16*)out + at * outRowStride, n, heads, r, scale, sw, pvOvf);
      else         af2Flash80K<true, half><<<grid, 128, sb, stream>>>(qk, bias, biasStride, (half*)out + at * outRowStride, n, heads, r, scale, sw, pvOvf);
    } else {
      if (outBf16) af2Flash80K<false, __nv_bfloat16><<<grid, 128, sb, stream>>>(qk, bias, biasStride, (__nv_bfloat16*)out + at * outRowStride, n, heads, r, scale, sw, pvOvf);
      else         af2Flash80K<false, half><<<grid, 128, sb, stream>>>(qk, bias, biasStride, (half*)out + at * outRowStride, n, heads, r, scale, sw, pvOvf);
    }
  }
  return true;
}

}  // namespace flash80
#endif  // LF_AF2_FLASH80
