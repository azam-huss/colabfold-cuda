// An L40S's 384-channel pair block in 8 bits: its attention, its triangle product and the weights in E4M3
// Kernels by Bryan Briney (colabfold-cuda #676, sm89_w5, w6 and sm89_opt.cu), cut down to those the 384-channel pair block runs (ada384.cuh). Changed here:
// the device guard, as in ada384_pair_tu.cu; the attention and the product report FP16 sums that overflowed; weights that are not finite stay so.
#include "ada384.h"
#include "ada384_dev.cuh"
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <algorithm>

namespace ada384 {

__device__ __forceinline__ __half2 w6AsH2(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
__device__ __forceinline__ uint32_t w6AsU32(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ float w6SigmH(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ __half2 w6ConstH2(uint32_t u) { return *reinterpret_cast<const __half2*>(&u); }
__device__ __forceinline__ uint4 w6Ldcs16(const void* src) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(src) : "memory");
  return v;
#else
  return *reinterpret_cast<const uint4*>(src);
#endif
}
__device__ __forceinline__ void w6Stcs16(void* dst, const uint4& v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
               :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = v;
#endif
}
__device__ __forceinline__ void w6CpAsync16S(uint32_t smemDst, const void* src, int validBytes) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(smemDst), "l"(src), "r"(validBytes) : "memory");
#else
  (void)smemDst; (void)src; (void)validBytes;
#endif
}
__device__ __forceinline__ uint64_t w6PolicyEvictLast() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  uint64_t p;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
  return p;
#else
  return 0ull;
#endif
}
__device__ __forceinline__ void w6CpAsync16SKeep(uint32_t smemDst, const void* src, int validBytes, uint64_t policy) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;"
               :: "r"(smemDst), "l"(src), "r"(validBytes), "l"(policy) : "memory");
#else
  (void)smemDst; (void)src; (void)validBytes; (void)policy;
#endif
}
__device__ __forceinline__ void w6CpCommit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N> __device__ __forceinline__ void w6CpWait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}
__device__ __forceinline__ void w6Ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
#if ADA384_DEV_ARCH
__device__ __forceinline__ void w6Mma8h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ unsigned short w6F2ToE4m3(float a, float b) {
  return (unsigned short)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ uint32_t w6PackE4m3x4ScoresBias135(uint32_t s0, uint32_t s1, __half2 bias135) {
  const __half2 hMin = w6ConstH2(0x58005800u);  // 128.0h -> low byte 0x00 (0.0 e4m3)
  // With kHnOff=2.957f and kSpecTol=0.65f, s + bias135 <= 140.0h (0x5860) << 143.75h (0x587E) across all FP16 mx in [-8192,8192]!
  __half2 y0 = __hmax2(__hadd2(w6AsH2(s0), bias135), hMin);
  __half2 y1 = __hmax2(__hadd2(w6AsH2(s1), bias135), hMin);
  return __byte_perm(w6AsU32(y0), w6AsU32(y1), 0x6420u);
}
__device__ __forceinline__ void w6UnpackBias8Pair(uint32_t packed4, uint32_t& hEven, uint32_t& hOdd) {
  // E5M2 byte is the exact high byte of IEEE FP16 -> 0 CVT, 0 HMUL2, pure 1-cycle PRMT!
  hEven = __byte_perm(0u, packed4, 0x5040u);
  hOdd  = __byte_perm(0u, packed4, 0x7060u);
}
#else
__device__ __forceinline__ void w6Mma8h(uint32_t*, const uint32_t*, uint32_t, uint32_t) {}
__device__ __forceinline__ unsigned short w6F2ToE4m3(float, float) { return 0; }
__device__ __forceinline__ uint32_t w6PackE4m3x4ScoresBias135(uint32_t, uint32_t, __half2) { return 0; }
__device__ __forceinline__ void w6UnpackBias8Pair(uint32_t, uint32_t&, uint32_t&) {}
#endif

__device__ __forceinline__ int w6Sw64b(int r, int cBytes)  { return (r << 6) + (cBytes ^ (((r >> 1) & 3) << 4)); }

// ============================================================================
// 5b-W14) Pillar A: Interleaved 8-bit bias8 + NK-padded K8 + 3-Stage Zero-Spill Flash8 D=32!
// - Zero bounds checks on j0/qi inside cp.async (K8 padded to NK, bias8 padded to [NP_Q, NK] with 0xFE for j>=n!)
// - Zero tail-mask instructions inside K-tile loop!
// - Single-pointer constant-offset LDGSTS (3-4 LDGSTS/thread/tile, 0 pointer-array spills!)
// - 2 w6Ldsm4 calls per mt unpack interleaved perm16 bias8 via native cvt.rn.f16x2.e4m3x2 * 0.25h!
// ============================================================================

template <int WARPS, int MT, int RR, int IR, int STAGES, int MINB, bool SPEC, bool G4_MODE = false>
__global__ void __launch_bounds__(WARPS * RR * 32, MINB)
flash8AllHmBias8K(const F8* __restrict__ Q8, const F8* __restrict__ K8, const F8* __restrict__ Vt8,
                  const F8* __restrict__ G8, const F8* __restrict__ bias8, int NP_Q,
                  F8* __restrict__ out8, int n, int NK, int heads, size_t rows, unsigned* ovf) {
#if ADA384_DEV_ARCH
  constexpr int D = 32, BK = 64, BQ = 16 * MT * WARPS, NR = RR * IR;
  constexpr int NT = WARPS * RR * 32, NTR = WARPS * 32;
  constexpr int KSTR = BK * D, VSTR = D * BK, KV = KSTR + VSTR, BSTR8 = BQ * BK, STAGE = NR * KV + BSTR8;
  static_assert(BQ * 4 <= 2 * NT, "flash8AllHmBias8K Bs8 max 2 loads/thr");
  static_assert(BQ * 4 <= NT || (NT >> 2) % 8 == 0, "Bs8 row step must preserve swizzle");
  static_assert(NTR >= 128 || (128 % NTR) == 0, "flash8AllHmBias8K KV divisibility");
  constexpr int NK_LD = NTR < 128 ? (128 / NTR) : 1;
  constexpr int NB_LD = (BQ * 4 >= NT) ? ((BQ * 4) / NT) : 1;
  constexpr int B_ROW_STEP = NT >> 2;  // rows added per m in Bs8 cp.async (multiple of 8 -> swizzle invariant!)
  extern __shared__ __align__(16) unsigned char smem[];
  const int W = heads * D;
  const int q0 = (int)blockIdx.x * BQ;
  const int rowsI = (int)rows;
  int h, rBase;
  if constexpr (STAGES == 4) {
    h = (int)blockIdx.z;
    rBase = (int)blockIdx.y * NR;
  } else {
    const unsigned perHead = (unsigned)((rowsI + NR - 1) / NR);
    h = (int)(blockIdx.y / perHead);
    rBase = (int)((blockIdx.y % perHead) * (unsigned)NR);
  }
  const int tid = (int)threadIdx.x, rw = tid / NTR, tloc = tid - rw * NTR;
  const int warp = tloc >> 5, lane = tloc & 31, g = lane >> 2, tig = lane & 3;
  const int rGroupI = rBase + rw * IR;

  auto kOff = [](int key, int c16) { return key * D + ((c16 ^ ((key >> 2) & 1)) << 4); };
  auto vOff = [](int dim, int k16) { return dim * BK + ((k16 ^ ((dim >> 1) & 3)) << 4); };

  const uint32_t smBase = (uint32_t)__cvta_generic_to_shared(smem);
  const int tKV = tloc < 128 ? tloc : 0;
  const int lk_t = tKV >> 1, kc16_t = tKV & 1;
  const int vdim_t = tKV >> 2, vk16_t = tKV & 3;
  const int bTidRow = (BQ * 4 < NT) ? (tid < BQ * 4 ? (tid >> 2) : 0) : (tid >> 2);
  const uint32_t smK0 = smBase + (uint32_t)((rw * IR) * KV + kOff(lk_t, kc16_t));
  const uint32_t smV0 = smBase + (uint32_t)((rw * IR) * KV + KSTR + vOff(vdim_t, vk16_t));
  const uint32_t smB0 = smBase + (uint32_t)(NR * KV + w6Sw64b(bTidRow, (tid & 3) << 4));

  const uint8_t* gK[IR];
  const uint8_t* gV[IR];
  int szKV[IR];
#pragma unroll
  for (int ir = 0; ir < IR; ++ir) {
    int rl = rGroupI + ir;
    bool live = rl < rowsI;
    size_t rlSafe = (size_t)(live ? rl : 0);
    szKV[ir] = live ? 16 : 0;
    gK[ir] = reinterpret_cast<const uint8_t*>(K8) + ((rlSafe * heads + h) * (size_t)NK + lk_t) * D + (kc16_t << 4);
    gV[ir] = reinterpret_cast<const uint8_t*>(Vt8) + (rlSafe * W + h * D + vdim_t) * (size_t)NK + (vk16_t << 4);
  }
  const uint8_t* gB = reinterpret_cast<const uint8_t*>(bias8) + ((size_t)h * NP_Q + q0 + bTidRow) * (size_t)NK + ((tid & 3) << 4);
  const uint32_t bStepBytes = (uint32_t)B_ROW_STEP * (uint32_t)NK;
  const int tiles = NK >> 6;
  const int fullTiles = (n + 31) >> 6;
  constexpr bool kW36Attn = (STAGES == 4 && IR == 1);
  const int startTile = (kW36Attn && fullTiles > 0)
    ? (((int)blockIdx.x * 2 < fullTiles) ? ((int)blockIdx.x * 2) : (fullTiles - 1)) : 0;
  const int bfLeft  = startTile;
  const int bfRight = (fullTiles > 0) ? (fullTiles - 1 - startTile) : 0;
  const int bfLim   = 2 * ((bfLeft < bfRight) ? bfLeft : bfRight);
  auto tileOf = [&](int seq) -> int {
    if constexpr (kW36Attn) {
      if (seq >= fullTiles) return seq;
      if (seq == 0) return startTile;
      if (seq <= bfLim) {
        int d = (seq + 1) >> 1;
        return (seq & 1) ? (startTile + d) : (startTile - d);
      }
      return (bfLeft < bfRight) ? seq : (fullTiles - 1 - seq);
    } else {
      return seq;
    }
  };
  auto issueBs16 = [&](uint32_t dst, const void* src) {
    if constexpr (STAGES == 4) w6CpAsync16SKeep(dst, src, 16, w6PolicyEvictLast());
    else                       w6CpAsync16S(dst, src, 16);
  };

  auto issueKvAtNoCommit = [&](int seq, int st) {
    const uint32_t stOff = (uint32_t)(st * STAGE);
    const int t = tileOf(seq);
    if (NTR <= 128 || tloc < 128) {
#pragma unroll
      for (int ir = 0; ir < IR; ++ir) {
        const uint8_t* kp = gK[ir] + (size_t)t * (BK * D);
        const uint8_t* vp = gV[ir] + (size_t)t * BK;
#pragma unroll
        for (int m = 0; m < NK_LD; ++m) {
          w6CpAsync16S(smK0 + stOff + (uint32_t)(ir * KV + m * (NTR * 16)), kp + (size_t)m * (NTR >> 1) * D, szKV[ir]);
          w6CpAsync16S(smV0 + stOff + (uint32_t)(ir * KV + m * (NTR * 16)), vp + (size_t)m * (NTR >> 2) * NK, szKV[ir]);
        }
      }
    }
  };
  auto issueBsAtNoCommit = [&](int seq, int st) {
    const uint32_t stOff = (uint32_t)(st * STAGE);
    const int t = tileOf(seq);
    const uint8_t* bp = gB + (size_t)t * BK;
    if constexpr (BQ * 4 < NT) {
      if (tid < BQ * 4) issueBs16(smB0 + stOff, bp);
    } else if constexpr (BQ * 4 == NT) {
      issueBs16(smB0 + stOff, bp);
    } else if constexpr ((BQ * 4) % NT == 0) {
#pragma unroll
      for (int m = 0; m < NB_LD; ++m) {
        issueBs16(smB0 + stOff + (uint32_t)(m * B_ROW_STEP * 64), bp + (size_t)m * bStepBytes);
      }
    } else {
      issueBs16(smB0 + stOff, bp);
      if (tid < BQ * 4 - NT) {
        issueBs16(smB0 + stOff + (uint32_t)(B_ROW_STEP * 64), bp + (size_t)bStepBytes);
      }
    }
  };
  auto issueStageAtNoCommit = [&](int seq, int st) {
    issueKvAtNoCommit(seq, st);
    issueBsAtNoCommit(seq, st);
  };
  auto issueStageNoCommit = [&](int st) {
    const uint32_t stOff = (uint32_t)(st * STAGE);
    if (NTR <= 128 || tloc < 128) {
#pragma unroll
      for (int ir = 0; ir < IR; ++ir) {
#pragma unroll
        for (int m = 0; m < NK_LD; ++m) {
          w6CpAsync16S(smK0 + stOff + (uint32_t)(ir * KV + m * (NTR * 16)), gK[ir] + (size_t)m * (NTR >> 1) * D, szKV[ir]);
          w6CpAsync16S(smV0 + stOff + (uint32_t)(ir * KV + m * (NTR * 16)), gV[ir] + (size_t)m * (NTR >> 2) * NK, szKV[ir]);
        }
        gK[ir] += BK * D;
        gV[ir] += BK;
      }
    }
    if constexpr (BQ * 4 < NT) {
      if (tid < BQ * 4) issueBs16(smB0 + stOff, gB);
    } else if constexpr (BQ * 4 == NT) {
      issueBs16(smB0 + stOff, gB);
    } else if constexpr ((BQ * 4) % NT == 0) {
#pragma unroll
      for (int m = 0; m < NB_LD; ++m) {
        issueBs16(smB0 + stOff + (uint32_t)(m * B_ROW_STEP * 64), gB + (size_t)m * bStepBytes);
      }
    } else {
      issueBs16(smB0 + stOff, gB);
      if (tid < BQ * 4 - NT) {
        issueBs16(smB0 + stOff + (uint32_t)(B_ROW_STEP * 64), gB + (size_t)bStepBytes);
      }
    }
    gB += BK;
  };
  auto issueNext = [&](int st) {
    issueStageNoCommit(st);
    w6CpCommit();
  };

  constexpr bool kZeroDrain = false;
  constexpr bool kPrologueOverlap = (STAGES == 4 && IR == 1) && ((STAGES - 2) * STAGE >= (WARPS * RR) * (16 * MT) * 32);
  const bool didPrologue01 = kPrologueOverlap && (fullTiles >= 2);
  if (didPrologue01) {
    if constexpr (kZeroDrain) {
      if constexpr (kW36Attn) {
        issueStageAtNoCommit(0, 0); w6CpCommit();
        if (tiles > 1) { issueStageAtNoCommit(1, 1); w6CpCommit(); }
      } else {
        issueNext(0);
        if (tiles > 1) issueNext(1);
      }
    } else {
      if constexpr (kW36Attn) {
        issueStageAtNoCommit(0, 0);
        if (tiles > 1) issueStageAtNoCommit(1, 1);
        w6CpCommit();
      } else {
        issueStageNoCommit(0);
        if (tiles > 1) issueStageNoCommit(1);
        w6CpCommit();
      }
    }
  }

  // Load Q8 into registers using smem[0..] (or smem[2*STAGE..] overlapped with Stages 0 & 1 cp.async!)
  uint32_t qa[IR][MT][4];
  {
    constexpr int Q_STRIDE = 32;
    uint8_t* Qs = smem + (didPrologue01 ? (2 * STAGE) : 0) + (tid >> 5) * (16 * MT) * Q_STRIDE;
#pragma unroll
    for (int ir = 0; ir < IR; ++ir) {
      int rl = rGroupI + ir;
      bool live = rl < rowsI;
      const uint8_t* qBase = reinterpret_cast<const uint8_t*>(Q8) + (((size_t)(live ? rl : 0) * heads + h) * (size_t)n) * D;
#pragma unroll
      for (int it = 0; it < MT; ++it) {
        int idx = it * 32 + lane, r = idx >> 1, c16 = (idx & 1) << 4;
        int qi = q0 + warp * 16 * MT + r;
        if (live && qi < n) *reinterpret_cast<uint4*>(Qs + r * Q_STRIDE + c16) = w6Ldcs16(qBase + (size_t)qi * D + c16);
        else                *reinterpret_cast<uint4*>(Qs + r * Q_STRIDE + c16) = make_uint4(0, 0, 0, 0);
      }
      __syncwarp();
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        int r0 = mt * 16 + g, r1 = r0 + 8;
        qa[ir][mt][0] = *reinterpret_cast<const uint32_t*>(Qs + r0 * Q_STRIDE + 4 * tig);
        qa[ir][mt][1] = *reinterpret_cast<const uint32_t*>(Qs + r1 * Q_STRIDE + 4 * tig);
        qa[ir][mt][2] = *reinterpret_cast<const uint32_t*>(Qs + r0 * Q_STRIDE + 16 + 4 * tig);
        qa[ir][mt][3] = *reinterpret_cast<const uint32_t*>(Qs + r1 * Q_STRIDE + 16 + 4 * tig);
      }
      __syncwarp();
    }
  }
  __syncthreads();

  uint32_t oh[IR][MT][4][2] = {};
  uint32_t lsh[IR][MT][2] = {};
  const float kSpecTol = 0.65f;
  const float bBase135 = (n <= 1024) ? 136.957f : 136.457f;
  __half2 bias135[IR][MT][2];
#pragma unroll
  for (int ir = 0; ir < IR; ++ir)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) bias135[ir][mt][0] = bias135[ir][mt][1] = w6ConstH2(0u);
  __half2 mxH2[IR][MT];
  __half2 mxTol0[IR][MT];
  __half2 mxTol1[IR][MT];
#pragma unroll
  for (int ir = 0; ir < IR; ++ir)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      mxH2[ir][mt] = w6ConstH2(0xFBFFFBFFu);  // -65504.h
      mxTol0[ir][mt] = w6ConstH2(0u);
      mxTol1[ir][mt] = w6ConstH2(0u);
    }

  int st = 0;

  const int bSw0 = w6Sw64b(warp * 16 * MT + (lane & 7) + ((lane >> 3) & 1) * 8, (lane >> 4) << 4);
  const int kSw0 = kOff(((lane >> 4) << 3) + (lane & 7), (lane >> 3) & 1);
  const int vSw0 = vOff(((lane >> 4) << 3) + (lane & 7), (lane >> 3) & 1);

  auto runTile = [&](int tile, int stCur, auto hasHiTag) {
    constexpr bool HAS_HI = decltype(hasHiTag)::value;
    const uint8_t* stagePtr = smem + stCur * STAGE;
    const uint8_t* Bs8 = stagePtr + NR * KV;
#pragma unroll
    for (int ir = 0; ir < IR; ++ir) {
      const uint8_t* Ks = stagePtr + (rw * IR + ir) * KV;
      const uint8_t* Vs = Ks + KSTR;
      {
        uint32_t sh[MT][HAS_HI ? 8 : 4][2];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          uint32_t bTmp[4];
          w6Ldsm4(bTmp, Bs8 + bSw0 + mt * 1024);
          w6UnpackBias8Pair(bTmp[0], sh[mt][0][0], sh[mt][1][0]);
          w6UnpackBias8Pair(bTmp[1], sh[mt][0][1], sh[mt][1][1]);
          w6UnpackBias8Pair(bTmp[2], sh[mt][2][0], sh[mt][3][0]);
          w6UnpackBias8Pair(bTmp[3], sh[mt][2][1], sh[mt][3][1]);
          if constexpr (HAS_HI) {
            w6Ldsm4(bTmp, Bs8 + (bSw0 ^ 32) + mt * 1024);
            w6UnpackBias8Pair(bTmp[0], sh[mt][4][0], sh[mt][5][0]);
            w6UnpackBias8Pair(bTmp[1], sh[mt][4][1], sh[mt][5][1]);
            w6UnpackBias8Pair(bTmp[2], sh[mt][6][0], sh[mt][7][0]);
            w6UnpackBias8Pair(bTmp[3], sh[mt][6][1], sh[mt][7][1]);
          }
        }
#pragma unroll
        for (int nt = 0; nt < (HAS_HI ? 8 : 4); nt += 2) {
          uint32_t kb[4];
          w6Ldsm4(kb, Ks + kSw0 + nt * 256);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            w6Mma8h(sh[mt][nt],     qa[ir][mt], kb[0], kb[1]);
            w6Mma8h(sh[mt][nt + 1], qa[ir][mt], kb[2], kb[3]);
          }
        }
        __half2 x0_[MT], x1_[MT];
        __half2 x0Lo_[MT], x1Lo_[MT], x0Hi_[MT], x1Hi_[MT];
        uint32_t overMask = 0u;
        uint32_t nzMask = 0u;
        const __half2 hMin = w6ConstH2((STAGES == 4) ? 0x58005800u : 0x58005800u);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          __half2 x0, x1;
          if constexpr (kW36Attn) {
            __half2 x0Lo = w6AsH2(sh[mt][0][0]), x1Lo = w6AsH2(sh[mt][0][1]);
#pragma unroll
            for (int nt = 1; nt < 4; ++nt) {
              x0Lo = __hmax2(x0Lo, w6AsH2(sh[mt][nt][0]));
              x1Lo = __hmax2(x1Lo, w6AsH2(sh[mt][nt][1]));
            }
            x0Lo_[mt] = x0Lo; x1Lo_[mt] = x1Lo;
            if constexpr (HAS_HI) {
              __half2 x0Hi = w6AsH2(sh[mt][4][0]), x1Hi = w6AsH2(sh[mt][4][1]);
#pragma unroll
              for (int nt = 5; nt < 8; ++nt) {
                x0Hi = __hmax2(x0Hi, w6AsH2(sh[mt][nt][0]));
                x1Hi = __hmax2(x1Hi, w6AsH2(sh[mt][nt][1]));
              }
              x0Hi_[mt] = x0Hi; x1Hi_[mt] = x1Hi;
              x0 = __hmax2(x0Lo, x0Hi);
              x1 = __hmax2(x1Lo, x1Hi);
            } else {
              x0 = x0Lo; x1 = x1Lo;
            }
          } else {
            x0 = w6AsH2(sh[mt][0][0]); x1 = w6AsH2(sh[mt][0][1]);
#pragma unroll
            for (int nt = 1; nt < (HAS_HI ? 8 : 4); ++nt) {
              x0 = __hmax2(x0, w6AsH2(sh[mt][nt][0]));
              x1 = __hmax2(x1, w6AsH2(sh[mt][nt][1]));
            }
          }
          x0_[mt] = x0; x1_[mt] = x1;
          if constexpr (SPEC) {
            if (tile > 0 && ((w6AsU32(__hgt2(x0, mxTol0[ir][mt])) | w6AsU32(__hgt2(x1, mxTol1[ir][mt]))) != 0u))
              overMask |= (1u << mt);
          }
        }
        if (!SPEC || tile == 0) overMask = (1u << MT) - 1u;
        else asm("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(overMask) : "r"(overMask));
        if (overMask) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            if (overMask & (1u << mt)) {
              __half2 lo2 = w6AsH2(__byte_perm(w6AsU32(x0_[mt]), w6AsU32(x1_[mt]), 0x5410u));
              __half2 hi2 = w6AsH2(__byte_perm(w6AsU32(x0_[mt]), w6AsU32(x1_[mt]), 0x7632u));
              __half2 r = __hmax2(lo2, hi2);
              r = __hmax2(r, w6AsH2(__shfl_xor_sync(~0u, w6AsU32(r), 1)));
              r = __hmax2(r, w6AsH2(__shfl_xor_sync(~0u, w6AsU32(r), 2)));
              float2 rf = __half22float2(r);
              float2 mp = __half22float2(mxH2[ir][mt]);
              float n0 = __half2float(__float2half((tile == 0) ? rf.x : fmaxf(mp.x, rf.x)));
              float n1 = __half2float(__float2half((tile == 0) ? rf.y : fmaxf(mp.y, rf.y)));
              if (tile > 0) {
                float c0, c1;
                if constexpr (STAGES == 4) {
                  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(c0) : "f"(mp.x - n0));
                  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(c1) : "f"(mp.y - n1));
                } else {
                  c0 = exp2f(mp.x - n0); c1 = exp2f(mp.y - n1);
                }
                __half2 hc0 = __float2half2_rn(c0), hc1 = __float2half2_rn(c1);
#pragma unroll
                for (int et = 0; et < 4; ++et) {
                  oh[ir][mt][et][0] = w6AsU32(__hmul2(w6AsH2(oh[ir][mt][et][0]), hc0));
                  oh[ir][mt][et][1] = w6AsU32(__hmul2(w6AsH2(oh[ir][mt][et][1]), hc1));
                }
                lsh[ir][mt][0] = w6AsU32(__hmul2(w6AsH2(lsh[ir][mt][0]), hc0));
                lsh[ir][mt][1] = w6AsU32(__hmul2(w6AsH2(lsh[ir][mt][1]), hc1));
              }
              mxH2[ir][mt] = __floats2half2_rn(n0, n1);
              mxTol0[ir][mt] = __float2half2_rn(n0 + kSpecTol);
              mxTol1[ir][mt] = __float2half2_rn(n1 + kSpecTol);
              bias135[ir][mt][0] = __float2half2_rn(bBase135 - fmaxf(n0, -8192.f));
              bias135[ir][mt][1] = __float2half2_rn(bBase135 - fmaxf(n1, -8192.f));
            }
          }
        }
        if constexpr (kW36Attn) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            if ((w6AsU32(__hgt2(__hadd2(x0Lo_[mt], bias135[ir][mt][0]), hMin)) |
                 w6AsU32(__hgt2(__hadd2(x1Lo_[mt], bias135[ir][mt][1]), hMin))) != 0u) nzMask |= (1u << mt);
            if constexpr (HAS_HI) {
              if ((w6AsU32(__hgt2(__hadd2(x0Hi_[mt], bias135[ir][mt][0]), hMin)) |
                   w6AsU32(__hgt2(__hadd2(x1Hi_[mt], bias135[ir][mt][1]), hMin))) != 0u) nzMask |= (4u << mt);
            }
          }
          asm("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(nzMask) : "r"(nzMask));
        }
        uint32_t pa0[MT][4], vb0[4], vb1[4];
        if (!kW36Attn || (nzMask & 3u) != 0u) {
          w6Ldsm4(vb0, Vs + vSw0);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            if (!kW36Attn || (nzMask & (1u << mt))) {
              pa0[mt][0] = w6PackE4m3x4ScoresBias135(sh[mt][0][0], sh[mt][1][0], bias135[ir][mt][0]);
              pa0[mt][1] = w6PackE4m3x4ScoresBias135(sh[mt][0][1], sh[mt][1][1], bias135[ir][mt][1]);
              pa0[mt][2] = w6PackE4m3x4ScoresBias135(sh[mt][2][0], sh[mt][3][0], bias135[ir][mt][0]);
              pa0[mt][3] = w6PackE4m3x4ScoresBias135(sh[mt][2][1], sh[mt][3][1], bias135[ir][mt][1]);
            }
          }
          w6Ldsm4(vb1, Vs + vSw0 + 1024);
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            if (!kW36Attn || (nzMask & (1u << mt))) {
              w6Mma8h(lsh[ir][mt],   pa0[mt], 0x30303030u, 0x30303030u);
              w6Mma8h(oh[ir][mt][0], pa0[mt], vb0[0], vb0[1]);
              w6Mma8h(oh[ir][mt][1], pa0[mt], vb0[2], vb0[3]);
              w6Mma8h(oh[ir][mt][2], pa0[mt], vb1[0], vb1[1]);
              w6Mma8h(oh[ir][mt][3], pa0[mt], vb1[2], vb1[3]);
            }
          }
        }
        if constexpr (HAS_HI) {
          if (!kW36Attn || (nzMask & 12u) != 0u) {
            w6Ldsm4(vb0, Vs + (vSw0 ^ 32));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              if (!kW36Attn || (nzMask & (4u << mt))) {
                pa0[mt][0] = w6PackE4m3x4ScoresBias135(sh[mt][4][0], sh[mt][5][0], bias135[ir][mt][0]);
                pa0[mt][1] = w6PackE4m3x4ScoresBias135(sh[mt][4][1], sh[mt][5][1], bias135[ir][mt][1]);
                pa0[mt][2] = w6PackE4m3x4ScoresBias135(sh[mt][6][0], sh[mt][7][0], bias135[ir][mt][0]);
                pa0[mt][3] = w6PackE4m3x4ScoresBias135(sh[mt][6][1], sh[mt][7][1], bias135[ir][mt][1]);
              }
            }
            w6Ldsm4(vb1, Vs + (vSw0 ^ 32) + 1024);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              if (!kW36Attn || (nzMask & (4u << mt))) {
                w6Mma8h(lsh[ir][mt],   pa0[mt], 0x30303030u, 0x30303030u);
                w6Mma8h(oh[ir][mt][0], pa0[mt], vb0[0], vb0[1]);
                w6Mma8h(oh[ir][mt][1], pa0[mt], vb0[2], vb0[3]);
                w6Mma8h(oh[ir][mt][2], pa0[mt], vb1[0], vb1[1]);
                w6Mma8h(oh[ir][mt][3], pa0[mt], vb1[2], vb1[3]);
              }
            }
          }
        }
      }
    }
  };

  if constexpr (STAGES == 4 && IR == 1) {
    if (fullTiles >= 2) {
      int tile = 0;
      {
        uint32_t sh[MT][8][2];
        auto unpackBiasFull = [&](int stIdx) {
          const uint8_t* Bs8 = smem + stIdx * STAGE + NR * KV;
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            uint32_t bTmp[4];
            w6Ldsm4(bTmp, Bs8 + bSw0 + mt * 1024);
            w6UnpackBias8Pair(bTmp[0], sh[mt][0][0], sh[mt][1][0]);
            w6UnpackBias8Pair(bTmp[1], sh[mt][0][1], sh[mt][1][1]);
            w6UnpackBias8Pair(bTmp[2], sh[mt][2][0], sh[mt][3][0]);
            w6UnpackBias8Pair(bTmp[3], sh[mt][2][1], sh[mt][3][1]);
            w6Ldsm4(bTmp, Bs8 + (bSw0 ^ 32) + mt * 1024);
            w6UnpackBias8Pair(bTmp[0], sh[mt][4][0], sh[mt][5][0]);
            w6UnpackBias8Pair(bTmp[1], sh[mt][4][1], sh[mt][5][1]);
            w6UnpackBias8Pair(bTmp[2], sh[mt][6][0], sh[mt][7][0]);
            w6UnpackBias8Pair(bTmp[3], sh[mt][6][1], sh[mt][7][1]);
          }
        };
        auto runQkMaxPa0 = [&](int tCur, const uint8_t* Ks, const uint8_t* Vs, uint32_t (&pa0)[MT][4], uint32_t (&vb0)[4], uint32_t (&vb1)[4], uint32_t& nzMaskOut) {
          __half2 x0_[MT], x1_[MT];
          __half2 x0Lo_[MT], x1Lo_[MT], x0Hi_[MT], x1Hi_[MT];
          uint32_t nzMask = 0u;
          const __half2 hMin = w6ConstH2((STAGES == 4) ? 0x58005800u : 0x58005800u);
          if constexpr (kW36Attn) {
#pragma unroll
            for (int nt = 0; nt < 8; nt += 2) {
              uint32_t kb[4];
              w6Ldsm4(kb, Ks + kSw0 + nt * 256);
#pragma unroll
              for (int mt = 0; mt < MT; ++mt) {
                w6Mma8h(sh[mt][nt],     qa[0][mt], kb[0], kb[1]);
                w6Mma8h(sh[mt][nt + 1], qa[0][mt], kb[2], kb[3]);
              }
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              __half2 x0Lo = w6AsH2(sh[mt][0][0]), x1Lo = w6AsH2(sh[mt][0][1]);
#pragma unroll
              for (int nt = 1; nt < 4; ++nt) {
                x0Lo = __hmax2(x0Lo, w6AsH2(sh[mt][nt][0]));
                x1Lo = __hmax2(x1Lo, w6AsH2(sh[mt][nt][1]));
              }
              x0Lo_[mt] = x0Lo; x1Lo_[mt] = x1Lo;
            }
          } else {
#pragma unroll
            for (int nt = 0; nt < 8; nt += 2) {
              uint32_t kb[4];
              w6Ldsm4(kb, Ks + kSw0 + nt * 256);
#pragma unroll
              for (int mt = 0; mt < MT; ++mt) {
                w6Mma8h(sh[mt][nt],     qa[0][mt], kb[0], kb[1]);
                w6Mma8h(sh[mt][nt + 1], qa[0][mt], kb[2], kb[3]);
              }
            }
          }
          uint32_t overMask = 0u;
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            __half2 x0, x1;
            if constexpr (kW36Attn) {
              __half2 x0Hi = w6AsH2(sh[mt][4][0]), x1Hi = w6AsH2(sh[mt][4][1]);
#pragma unroll
              for (int nt = 5; nt < 8; ++nt) {
                x0Hi = __hmax2(x0Hi, w6AsH2(sh[mt][nt][0]));
                x1Hi = __hmax2(x1Hi, w6AsH2(sh[mt][nt][1]));
              }
              x0Hi_[mt] = x0Hi; x1Hi_[mt] = x1Hi;
              x0 = __hmax2(x0Lo_[mt], x0Hi);
              x1 = __hmax2(x1Lo_[mt], x1Hi);
            } else {
              x0 = w6AsH2(sh[mt][0][0]); x1 = w6AsH2(sh[mt][0][1]);
#pragma unroll
              for (int nt = 1; nt < 8; ++nt) {
                x0 = __hmax2(x0, w6AsH2(sh[mt][nt][0]));
                x1 = __hmax2(x1, w6AsH2(sh[mt][nt][1]));
              }
            }
            x0_[mt] = x0; x1_[mt] = x1;
            if constexpr (SPEC) {
              if (tCur > 0 && ((w6AsU32(__hgt2(x0, mxTol0[0][mt])) | w6AsU32(__hgt2(x1, mxTol1[0][mt]))) != 0u))
                overMask |= (1u << mt);
            }
          }
          if (!SPEC || tCur == 0) {
            overMask = (1u << MT) - 1u;
          } else {
            asm("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(overMask) : "r"(overMask));
          }
          if (overMask) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              if (overMask & (1u << mt)) {
                __half2 lo2 = w6AsH2(__byte_perm(w6AsU32(x0_[mt]), w6AsU32(x1_[mt]), 0x5410u));
                __half2 hi2 = w6AsH2(__byte_perm(w6AsU32(x0_[mt]), w6AsU32(x1_[mt]), 0x7632u));
                __half2 r = __hmax2(lo2, hi2);
                r = __hmax2(r, w6AsH2(__shfl_xor_sync(~0u, w6AsU32(r), 1)));
                r = __hmax2(r, w6AsH2(__shfl_xor_sync(~0u, w6AsU32(r), 2)));
                float2 rf = __half22float2(r);
                float2 mp = __half22float2(mxH2[0][mt]);
                float n0 = __half2float(__float2half((tCur == 0) ? rf.x : fmaxf(mp.x, rf.x)));
                float n1 = __half2float(__float2half((tCur == 0) ? rf.y : fmaxf(mp.y, rf.y)));
                if (tCur > 0) {
                  float c0, c1;
                  if constexpr (STAGES == 4) {
                    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(c0) : "f"(mp.x - n0));
                    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(c1) : "f"(mp.y - n1));
                  } else {
                    c0 = exp2f(mp.x - n0); c1 = exp2f(mp.y - n1);
                  }
                  __half2 hc0 = __float2half2_rn(c0), hc1 = __float2half2_rn(c1);
#pragma unroll
                  for (int et = 0; et < 4; ++et) {
                    oh[0][mt][et][0] = w6AsU32(__hmul2(w6AsH2(oh[0][mt][et][0]), hc0));
                    oh[0][mt][et][1] = w6AsU32(__hmul2(w6AsH2(oh[0][mt][et][1]), hc1));
                  }
                  lsh[0][mt][0] = w6AsU32(__hmul2(w6AsH2(lsh[0][mt][0]), hc0));
                  lsh[0][mt][1] = w6AsU32(__hmul2(w6AsH2(lsh[0][mt][1]), hc1));
                }
                mxH2[0][mt] = __floats2half2_rn(n0, n1);
                mxTol0[0][mt] = __float2half2_rn(n0 + kSpecTol);
                mxTol1[0][mt] = __float2half2_rn(n1 + kSpecTol);
                bias135[0][mt][0] = __float2half2_rn(bBase135 - fmaxf(n0, -8192.f));
                bias135[0][mt][1] = __float2half2_rn(bBase135 - fmaxf(n1, -8192.f));
              }
            }
          }
          if constexpr (kW36Attn) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              if ((w6AsU32(__hgt2(__hadd2(x0Lo_[mt], bias135[0][mt][0]), hMin)) |
                   w6AsU32(__hgt2(__hadd2(x1Lo_[mt], bias135[0][mt][1]), hMin))) != 0u) nzMask |= (1u << mt);
              if ((w6AsU32(__hgt2(__hadd2(x0Hi_[mt], bias135[0][mt][0]), hMin)) |
                   w6AsU32(__hgt2(__hadd2(x1Hi_[mt], bias135[0][mt][1]), hMin))) != 0u) nzMask |= (4u << mt);
            }
            asm("redux.sync.or.b32 %0, %1, 0xffffffff;" : "=r"(nzMask) : "r"(nzMask));
          }
          if (!kW36Attn || (nzMask & 3u) != 0u) {
            w6Ldsm4(vb0, Vs + vSw0);
            w6Ldsm4(vb1, Vs + vSw0 + 1024);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              if (!kW36Attn || (nzMask & (1u << mt))) {
                pa0[mt][0] = w6PackE4m3x4ScoresBias135(sh[mt][0][0], sh[mt][1][0], bias135[0][mt][0]);
                pa0[mt][1] = w6PackE4m3x4ScoresBias135(sh[mt][0][1], sh[mt][1][1], bias135[0][mt][1]);
                pa0[mt][2] = w6PackE4m3x4ScoresBias135(sh[mt][2][0], sh[mt][3][0], bias135[0][mt][0]);
                pa0[mt][3] = w6PackE4m3x4ScoresBias135(sh[mt][2][1], sh[mt][3][1], bias135[0][mt][1]);
              }
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              if (!kW36Attn || (nzMask & (1u << mt))) {
                w6Mma8h(lsh[0][mt],   pa0[mt], 0x30303030u, 0x30303030u);
                w6Mma8h(oh[0][mt][0], pa0[mt], vb0[0], vb0[1]);
                w6Mma8h(oh[0][mt][1], pa0[mt], vb0[2], vb0[3]);
                w6Mma8h(oh[0][mt][2], pa0[mt], vb1[0], vb1[1]);
                w6Mma8h(oh[0][mt][3], pa0[mt], vb1[2], vb1[3]);
              }
            }
          }
          if (!kW36Attn || (nzMask & 12u) != 0u) {
            w6Ldsm4(vb0, Vs + (vSw0 ^ 32));
            w6Ldsm4(vb1, Vs + (vSw0 ^ 32) + 1024);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
              if (!kW36Attn || (nzMask & (4u << mt))) {
                pa0[mt][0] = w6PackE4m3x4ScoresBias135(sh[mt][4][0], sh[mt][5][0], bias135[0][mt][0]);
                pa0[mt][1] = w6PackE4m3x4ScoresBias135(sh[mt][4][1], sh[mt][5][1], bias135[0][mt][1]);
                pa0[mt][2] = w6PackE4m3x4ScoresBias135(sh[mt][6][0], sh[mt][7][0], bias135[0][mt][0]);
                pa0[mt][3] = w6PackE4m3x4ScoresBias135(sh[mt][6][1], sh[mt][7][1], bias135[0][mt][1]);
              }
            }
          }
          nzMaskOut = nzMask;
        };

                if (!didPrologue01) {
          if constexpr (kW36Attn) {
            issueStageAtNoCommit(0, 0);
            if (tiles > 1) issueStageAtNoCommit(1, 1);
          } else {
            issueStageNoCommit(0);
            if (tiles > 1) issueStageNoCommit(1);
          }
          w6CpCommit();
        }
        if (tiles > 2) {
          if constexpr (kW36Attn) {
            issueStageAtNoCommit(2, 2);
            if (tiles > 3) issueStageAtNoCommit(3, 3);
          } else {
            issueStageNoCommit(2);
            if (tiles > 3) issueStageNoCommit(3);
          }
          w6CpCommit();
          w6CpWait<1>();
        } else {
          w6CpWait<0>();
        }
        __syncthreads();
        auto pv1AndUnpackBias = [&](int nextSt, bool doUnpack, const uint32_t (&pa0)[MT][4], const uint32_t (&vb0)[4], const uint32_t (&vb1)[4], uint32_t nzMask) {
          const uint8_t* BsN = smem + nextSt * STAGE + NR * KV;
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            if (!kW36Attn || (nzMask & (4u << mt))) {
              w6Mma8h(lsh[0][mt],   pa0[mt], 0x30303030u, 0x30303030u);
              w6Mma8h(oh[0][mt][0], pa0[mt], vb0[0], vb0[1]);
              w6Mma8h(oh[0][mt][1], pa0[mt], vb0[2], vb0[3]);
              w6Mma8h(oh[0][mt][2], pa0[mt], vb1[0], vb1[1]);
              w6Mma8h(oh[0][mt][3], pa0[mt], vb1[2], vb1[3]);
            }
            if (doUnpack) {
              uint32_t bTmp[4];
              w6Ldsm4(bTmp, BsN + bSw0 + mt * 1024);
              w6UnpackBias8Pair(bTmp[0], sh[mt][0][0], sh[mt][1][0]);
              w6UnpackBias8Pair(bTmp[1], sh[mt][0][1], sh[mt][1][1]);
              w6UnpackBias8Pair(bTmp[2], sh[mt][2][0], sh[mt][3][0]);
              w6UnpackBias8Pair(bTmp[3], sh[mt][2][1], sh[mt][3][1]);
              w6Ldsm4(bTmp, BsN + (bSw0 ^ 32) + mt * 1024);
              w6UnpackBias8Pair(bTmp[0], sh[mt][4][0], sh[mt][5][0]);
              w6UnpackBias8Pair(bTmp[1], sh[mt][4][1], sh[mt][5][1]);
              w6UnpackBias8Pair(bTmp[2], sh[mt][6][0], sh[mt][7][0]);
              w6UnpackBias8Pair(bTmp[3], sh[mt][6][1], sh[mt][7][1]);
            }
          }
        };
        unpackBiasFull(0);
#pragma unroll 1
        for (; tile + 1 < fullTiles; tile += 2) {
          const int st0 = tile & 3, st1 = (tile + 1) & 3;
          uint32_t pa0[MT][4], vb0[4], vb1[4], nzMask = 0xFu;
          // Even tile: sh already holds Bs8(st0)!
          {
            const uint8_t* Ks0 = smem + st0 * STAGE + rw * KV;
            runQkMaxPa0(tile, Ks0, Ks0 + KSTR, pa0, vb0, vb1, nzMask);
            pv1AndUnpackBias(st1, true, pa0, vb0, vb1, nzMask);
          }
          // Odd tile + 1: sh already holds Bs8(st1)!
          {
            const uint8_t* Ks1 = smem + st1 * STAGE + rw * KV;
            runQkMaxPa0(tile + 1, Ks1, Ks1 + KSTR, pa0, vb0, vb1, nzMask);
            // All SMEM reads of st0 & st1 are done -> wait, sync, and refill st0/st1 BEFORE PV(pa1)!
            w6CpWait<0>();
            __syncthreads();
            if (tile + 4 < tiles) {
              if constexpr (kW36Attn) {
                issueStageAtNoCommit(tile + 4, st0);
                if (tile + 5 < tiles) issueStageAtNoCommit(tile + 5, st1);
              } else {
                issueStageNoCommit(st0);
                if (tile + 5 < tiles) issueStageNoCommit(st1);
              }
              w6CpCommit();
            }
            pv1AndUnpackBias((tile + 2) & 3, tile + 3 < fullTiles, pa0, vb0, vb1, nzMask);
          }
        }
      }
      if (tile < fullTiles) {
        runTile(tile, tile & 3, std::true_type{});
        ++tile;
      }
      if (fullTiles < tiles) {
        w6CpWait<0>();
        __syncthreads();
        runTile(fullTiles, fullTiles & 3, std::false_type{});
      }
    } else {
      issueNext(0);
      if (tiles > 1) issueNext(1);
      if constexpr (STAGES == 4) {
        if (tiles > 2) issueNext(2);
      }
      for (int tile = 0; tile < fullTiles; ++tile) {
        int stCur = (STAGES == 4) ? (tile & 3) : st;
        if constexpr (STAGES == 4) {
          if (tile + 2 < tiles)      w6CpWait<2>();
          else if (tile + 1 < tiles) w6CpWait<1>();
          else                       w6CpWait<0>();
          __syncthreads();
          if (tile + 3 < tiles) issueNext((tile + 3) & 3);
        } else {
          int stNext = (st == 0 ? 2 : st - 1);
          if (tile + 1 < tiles) w6CpWait<1>();
          else                  w6CpWait<0>();
          __syncthreads();
          if (tile + 2 < tiles) issueNext(stNext);
        }
        runTile(tile, stCur, std::true_type{});
        if constexpr (STAGES == 3) { if (++st == STAGES) st = 0; }
      }
      if (fullTiles < tiles) {
        int stCur = (STAGES == 4) ? (fullTiles & 3) : st;
        w6CpWait<0>();
        __syncthreads();
        runTile(fullTiles, stCur, std::false_type{});
      }
    }
  } else {
    issueNext(0);
    if constexpr (STAGES >= 3) {
      if (tiles > 1) issueNext(1);
    }
    for (int tile = 0; tile < fullTiles; ++tile) {
      int stCur = st;
      if constexpr (STAGES == 3) {
        int stNext = (st == 0 ? 2 : st - 1);
        if (tile + 1 < tiles) w6CpWait<1>();
        else                  w6CpWait<0>();
        __syncthreads();
        if (tile + 2 < tiles) issueNext(stNext);
      } else {
        w6CpWait<0>();
        __syncthreads();
        if (tile + 1 < tiles) issueNext(st ^ 1);
      }
      runTile(tile, stCur, std::true_type{});
      if constexpr (STAGES == 2) st ^= 1;
      else if constexpr (STAGES == 3) { if (++st == STAGES) st = 0; }
    }
    if (fullTiles < tiles) {
      w6CpWait<0>();
      __syncthreads();
      runTile(fullTiles, st, std::false_type{});
    }
  }
  __syncthreads();

  // Epilogue: recompute q0/h/rGroup from blockIdx to keep loop register pressure minimal!
  {
    const int q0E = (int)blockIdx.x * BQ;
    int hE, rGroupE;
    if constexpr (STAGES == 4) {
      hE = (int)blockIdx.z;
      rGroupE = (int)blockIdx.y * NR + rw * IR;
    } else {
      const unsigned perHeadE = (unsigned)(((int)rows + NR - 1) / NR);
      hE = (int)(blockIdx.y / perHeadE);
      rGroupE = (int)((blockIdx.y % perHeadE) * (unsigned)NR) + rw * IR;
    }
    uint8_t* Os = smem + (size_t)(tid >> 5) * (16 * MT) * 48;
#pragma unroll
    for (int ir = 0; ir < IR; ++ir) {
      int rl = rGroupE + ir;
      bool live = rl < (int)rows;
      size_t hmOff = ((size_t)(live ? rl : 0) * heads + hE) * (size_t)n * D;
      const uint8_t* gBase = reinterpret_cast<const uint8_t*>(G8) + (G4_MODE ? (hmOff >> 1) : hmOff);
      uint8_t* oBase = reinterpret_cast<uint8_t*>(out8) + hmOff;
      if constexpr (G4_MODE) {
#pragma unroll
        for (int r = lane; r < 16 * MT; r += 32) {
          int qi = q0E + warp * 16 * MT + r;
          uint4 gv = make_uint4(0, 0, 0, 0);
          if (live && qi < n) {
            if (n > 320) gv = w6Ldcs16(gBase + (size_t)qi * 16);
            else         gv = *reinterpret_cast<const uint4*>(gBase + (size_t)qi * 16);
          }
          *reinterpret_cast<uint4*>(Os + r * 48 + 32) = gv;
        }
      } else {
#pragma unroll
        for (int it = 0; it < MT; ++it) {
          int idx = it * 32 + lane, r = idx >> 1, c16 = (idx & 1) << 4;
          int qi = q0E + warp * 16 * MT + r;
          if (live && qi < n) {
            if (n > 320) *reinterpret_cast<uint4*>(Os + r * 48 + c16) = w6Ldcs16(gBase + (size_t)qi * D + c16);
            else         *reinterpret_cast<uint4*>(Os + r * 48 + c16) = *reinterpret_cast<const uint4*>(gBase + (size_t)qi * D + c16);
          } else *reinterpret_cast<uint4*>(Os + r * 48 + c16) = make_uint4(0, 0, 0, 0);
        }
      }
      __syncwarp();
      // The FP16 sums, before the output's clamp to E4M3 can hide them: a row's softmax sum must be positive and finite, and its
      // four partial outputs finite (CODEX). A row that fails sends the job to the FP32 sums (af3.cu, retryGroup)
      uint32_t bad = 0u;
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          if (!(live && q0E + warp * 16 * MT + mt * 16 + g + 8 * j < n)) continue;
          bad |= (lsh[ir][mt][j] & 0xffffu) - 1u >= 0x7bffu ? 1u : 0u;
          bad |= notFinite(maxAbs(maxAbs(oh[ir][mt][0][j], oh[ir][mt][1][j]), maxAbs(oh[ir][mt][2][j], oh[ir][mt][3][j])));
        }
      }
      if (__any_sync(~0u, bad != 0u) && lane == 0) atomicExch(ovf, 1u);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        int r0 = mt * 16 + g, r1 = r0 + 8;
        const float inv0 = 0.5f / fmaxf(__low2float(w6AsH2(lsh[ir][mt][0])), 1e-6f);
        const float inv1 = 0.5f / fmaxf(__low2float(w6AsH2(lsh[ir][mt][1])), 1e-6f);
        if constexpr (G4_MODE) {
          const float inv0g = inv0 * (1.f / 15.f), inv1g = inv1 * (1.f / 15.f);
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            int e = et * 8 + tig * 2;
            unsigned char b0 = Os[r0 * 48 + 32 + (e >> 1)];
            unsigned char b1 = Os[r1 * 48 + 32 + (e >> 1)];
            float ga0 = (float)(b0 & 0xFu), ga1 = (float)(b0 >> 4);
            float gb0 = (float)(b1 & 0xFu), gb1 = (float)(b1 >> 4);
            float2 o0 = __half22float2(w6AsH2(oh[ir][mt][et][0]));
            float2 o1 = __half22float2(w6AsH2(oh[ir][mt][et][1]));
            *reinterpret_cast<unsigned short*>(Os + r0 * 48 + e) = w6F2ToE4m3(o0.x * inv0g * ga0, o0.y * inv0g * ga1);
            *reinterpret_cast<unsigned short*>(Os + r1 * 48 + e) = w6F2ToE4m3(o1.x * inv1g * gb0, o1.y * inv1g * gb1);
          }
        } else {
#pragma unroll
          for (int et = 0; et < 4; ++et) {
            int e = et * 8 + tig * 2;
            __nv_fp8x2_e4m3 g0, g1;
            g0.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(Os + r0 * 48 + e);
            g1.__x = *reinterpret_cast<const __nv_fp8x2_storage_t*>(Os + r1 * 48 + e);
            float2 a = float2(g0), b = float2(g1);
            float2 o0 = __half22float2(w6AsH2(oh[ir][mt][et][0]));
            float2 o1 = __half22float2(w6AsH2(oh[ir][mt][et][1]));
            *reinterpret_cast<unsigned short*>(Os + r0 * 48 + e) = w6F2ToE4m3(o0.x * inv0 * w6SigmH(a.x), o0.y * inv0 * w6SigmH(a.y));
            *reinterpret_cast<unsigned short*>(Os + r1 * 48 + e) = w6F2ToE4m3(o1.x * inv1 * w6SigmH(b.x), o1.y * inv1 * w6SigmH(b.y));
          }
        }
      }
      __syncwarp();
#pragma unroll
      for (int it = 0; it < MT; ++it) {
        int idx = it * 32 + lane, r = idx >> 1, c16 = (idx & 1) << 4;
        int qi = q0E + warp * 16 * MT + r;
        if (live && qi < n) {
          if (n > 320) w6Stcs16(oBase + (size_t)qi * D + c16, *reinterpret_cast<const uint4*>(Os + r * 48 + c16));
          else         *reinterpret_cast<uint4*>(oBase + (size_t)qi * D + c16) = *reinterpret_cast<const uint4*>(Os + r * 48 + c16);
        }
      }
      __syncwarp();
    }
  }
#endif
}


__device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
__device__ __forceinline__ uint32_t asU32(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ void stcs16(void* dst, const uint4& v) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
  *reinterpret_cast<uint4*>(dst) = v;
#endif
}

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
#if ADA384_DEV_ARCH
__device__ __forceinline__ void mma8h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t e4m3x2h(uint32_t h) {
  unsigned short d; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(d) : "r"(h)); return d;
}
#else
__device__ __forceinline__ void mma8h(uint32_t*, const uint32_t*, uint32_t, uint32_t) {}
__device__ __forceinline__ uint32_t e4m3x2h(uint32_t) { return 0; }
#endif
__device__ __forceinline__ int sw64b(int r, int cBytes)  { return (r << 6) + ((((cBytes >> 4) ^ ((r >> 1) & 3)) << 4)); }

// ============================================================================
// Weight packing & absmax kernels
// ============================================================================

__global__ void absMaxHalfK(const half* __restrict__ w, size_t n, unsigned* __restrict__ out) {
  unsigned m = 0u;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const unsigned a = __float_as_uint(__half2float(w[i])) & 0x7FFFFFFFu;
    if (a > m) m = a;
  }
  for (int o = 16; o; o >>= 1) {
    const unsigned v = __shfl_xor_sync(~0u, m, o);
    if (v > m) m = v;
  }
  if ((threadIdx.x & 31) == 0 && m != 0u) atomicMax(out, m > 0x7F800000u ? 0x7FC00000u : m);
}

__global__ void packWeight8_128x64K(const half* __restrict__ W, F8* __restrict__ out, int K, int N, float s) {
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)K * N;
  if (idx >= total) return;
  int nt = (int)(idx / ((size_t)K * 128));
  size_t rem = idx - (size_t)nt * K * 128;
  int kc = (int)(rem / 8192);
  int rem2 = (int)(rem & 8191);
  int ln = rem2 >> 6, lk = rem2 & 63;
  int k = kc * 64 + lk, n = nt * 128 + ln;
  out[idx] = F8(__half2float(W[(size_t)k * N + n]) * s);
}

__global__ void packTriIn8K(const half* __restrict__ Wp, const half* __restrict__ Wg, const half* __restrict__ Wl,
                            F8* __restrict__ out, int C, float s) {
  const int NAB = C / 32;
  size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)5 * C * C;
  if (idx >= total) return;
  int t = (int)(idx / ((size_t)C * 128));
  size_t rem = idx - (size_t)t * C * 128;
  int kc = (int)(rem / 8192);
  int rem2 = (int)(rem & 8191);
  int ln = rem2 >> 6, lk = rem2 & 63;
  int k = kc * 64 + lk;
  float v;
  if (t < NAB) {
    int wn = ln >> 6, inw = ln & 63;
    const half* src = (inw < 32) ? Wp : Wg;
    int col = (t * 2 + wn) * 32 + (inw & 31);
    v = __half2float(src[(size_t)k * (2 * C) + col]);
  } else {
    int col = (t - NAB) * 128 + ln;
    v = __half2float(Wl[(size_t)k * C + col]);
  }
  out[idx] = F8(v * s);
}

#if ADA384_DEV_ARCH
__device__ __forceinline__ void mma8f(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif
template <bool FULL_TILE>
__global__ void __launch_bounds__(128, 2)
fp8GemmTN_128_2S_H16K(int m, int n, int k,
                      const unsigned char* __restrict__ A, int lda, long long sA,
                      const unsigned char* __restrict__ B, int ldb, long long sB,
                      unsigned char* __restrict__ Cm, int ldc, long long sC, float* __restrict__ scale, unsigned* ovf) {
#if ADA384_DEV_ARCH
  extern __shared__ __align__(16) unsigned char smem[];
  const int tilesR = (n + 127) >> 7;
  const int tilesC = (m + 127) >> 7;
  const int bIdx   = (int)blockIdx.y;
  const int lin    = (int)blockIdx.x;
  constexpr int GROUP_R = 4;
  const int groupSize = GROUP_R * tilesC;
  const int groupId   = lin / groupSize;
  const int firstR    = groupId * GROUP_R;
  const int remR      = tilesR - firstR;
  const int curGroupR = remR < GROUP_R ? remR : GROUP_R;
  const int inGroup   = lin - groupId * groupSize;
  const int tr        = firstR + (inGroup % curGroupR);
  const int tc        = inGroup / curGroupR;
  const int r0        = tr * 128;
  const int c0        = tc * 128;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp & 1, wn = warp >> 1;  // WM=2 (64 rows/warp), WN=2 (64 cols/warp)
  const int r_t = tid >> 2, c_t = (tid & 3) << 4;
  const int dAB = sw64b(r_t, c_t);
  const int aBase = sw64b(wm * 64 + (lane & 15), (lane >> 4) << 4);
  const int bBase = sw64b(wn * 64 + (lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) << 4);

  auto As = [&](int st) { return smem + st * 16384; };
  auto Bs = [&](int st) { return smem + st * 16384 + 8192; };

  const unsigned char* bBatch = B + (size_t)bIdx * (size_t)sB;
  const unsigned char* aBatch = A + (size_t)bIdx * (size_t)sA;
  const unsigned char *srcB[4], *srcA[4];
  bool okB[4], okA[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int rr = r0 + r_t + 32 * i;
    const int cc = c0 + r_t + 32 * i;
    okB[i] = FULL_TILE || (rr < n);
    okA[i] = FULL_TILE || (cc < m);
    srcB[i] = bBatch + (size_t)(okB[i] ? rr : 0) * (size_t)ldb + c_t;
    srcA[i] = aBatch + (size_t)(okA[i] ? cc : 0) * (size_t)lda + c_t;
  }

  const int KC = (k + 63) >> 6;
  auto issue = [&](int kc) {
    if (kc < KC) {
      unsigned char *dstA = As(kc & 1) + dAB, *dstB = Bs(kc & 1) + dAB;
      const int lk = kc << 6;
      if constexpr (FULL_TILE) {
#pragma unroll
        for (int i = 0; i < 4; ++i) cpAsync16(dstA + i * 2048, srcB[i] + lk, true);
#pragma unroll
        for (int i = 0; i < 4; ++i) cpAsync16(dstB + i * 2048, srcA[i] + lk, true);
      } else {
        const bool okK = (lk + c_t < k);
#pragma unroll
        for (int i = 0; i < 4; ++i) cpAsync16(dstA + i * 2048, srcB[i] + lk, okB[i] && okK);
#pragma unroll
        for (int i = 0; i < 4; ++i) cpAsync16(dstB + i * 2048, srcA[i] + lk, okA[i] && okK);
      }
    }
    cpCommit();
  };

  issue(0);
  float acc[4][8][4] = {};      // (FP32 sums: 64 terms alone can pass FP16's range from 300 tokens on)
  uint32_t af[2][4][4], bf[2][4][4];
  auto load = [&](int buf, int st, int ks_) {
    const unsigned char *a0 = As(st) + (aBase ^ (ks_ * 32));
    const unsigned char *b0 = Bs(st) + (bBase ^ (ks_ * 32));
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) ldsm4(af[buf][mi], a0 + mi * 1024);
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) ldsm4(bf[buf][nj], b0 + nj * 1024);
  };
  auto mmas = [&](int buf) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        mma8f(acc[mi][2 * nj],     af[buf][mi], bf[buf][nj][0], bf[buf][nj][1]);
        mma8f(acc[mi][2 * nj + 1], af[buf][mi], bf[buf][nj][2], bf[buf][nj][3]);
      }
  };
  cpWait<0>(); __syncthreads();
  issue(1); load(0, 0, 0);
#pragma unroll 2
  for (int kc = 0; kc < KC; ++kc) {
    load(1, kc & 1, 1); mmas(0);
    if (kc + 1 < KC) { cpWait<0>(); __syncthreads(); issue(kc + 2); load(0, (kc + 1) & 1, 0); }
    mmas(1);
  }
  cpWait<0>();
  __syncthreads();

  // This warp's 64 x 64 products share a scale: a few channels hold sums a thousand times the others', and one scale for all of them
  // clamps those or loses the rest
  uint32_t top = 0u;      // (as bits, where infinities and NaNs are the largest)
#pragma unroll
  for (int mi = 0; mi < 4; ++mi)
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int h = 0; h < 4; ++h) top = max(top, __float_as_uint(acc[mi][j][h]) & 0x7fffffffu);
#pragma unroll
  for (int b = 16; b; b >>= 1) top = max(top, __shfl_xor_sync(~0u, top, b));
  if (top >= 0x7f800000u && lane == 0) atomicExch(ovf, 1u);
  const float fit = top ? fminf(448.f / __uint_as_float(top), 1048576.f) : 1.f;
  if (lane == 0) {
    const int r64 = 2 * tr + wm, c64 = 2 * tc + wn, T = (n + 63) >> 6;
    if (r64 < T && c64 < T) scale[((size_t)r64 * T + c64) * C + bIdx] = 1.f / fit;
  }
  unsigned char* Os = smem + warp * 4096;
#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const int rA = mi * 16 + g, rB = rA + 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = j * 8 + tig * 2;
      const uint32_t h0 = asU32(__floats2half2_rn(acc[mi][j][0] * fit, acc[mi][j][1] * fit));
      const uint32_t h1 = asU32(__floats2half2_rn(acc[mi][j][2] * fit, acc[mi][j][3] * fit));
      *reinterpret_cast<unsigned short*>(Os + sw64b(rA, col) + (col & 15)) = (unsigned short)e4m3x2h(h0);
      *reinterpret_cast<unsigned short*>(Os + sw64b(rB, col) + (col & 15)) = (unsigned short)e4m3x2h(h1);
    }
  }
  __syncwarp();
  unsigned char* cOut = Cm + (size_t)bIdx * (size_t)sC;
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int idx = it * 32 + lane;
    const int r = idx >> 2, c16 = (idx & 3) << 4;
    const int gr = r0 + wm * 64 + r, gc = c0 + wn * 64 + c16;
    if (FULL_TILE || (gr < n && gc < m)) {
      stcs16(cOut + (size_t)gr * (size_t)ldc + gc, *reinterpret_cast<const uint4*>(Os + sw64b(r, c16)));
    }
  }
#endif
}


// ============================================================================
// Pack Bias Weight [C, 16] half -> [C/64][16][64] e4m3 with PER-HEAD scaling!
// ============================================================================
__global__ void packBiasW8PerHeadK(const half* __restrict__ W, F8* __restrict__ out,
                                   float* __restrict__ invScale, int C) {
  int h = (int)blockIdx.x;  // 0..15
  int tid = (int)threadIdx.x;
  unsigned m = 0u;
  for (int k = tid; k < C; k += blockDim.x) {
    const unsigned a = __float_as_uint(__half2float(W[(size_t)k * 16 + h])) & 0x7FFFFFFFu;
    if (a > m) m = a;
  }
  for (int o = 16; o; o >>= 1) {
    const unsigned v = __shfl_xor_sync(~0u, m, o);
    if (v > m) m = v;
  }
  __shared__ unsigned sm[8];
  if ((tid & 31) == 0) sm[tid >> 5] = m > 0x7F800000u ? 0x7FC00000u : m;
  __syncthreads();
  if (tid == 0) {
    unsigned v = 0u;
    int nw = blockDim.x >> 5;
    for (int i = 0; i < nw; ++i) if (sm[i] > v) v = sm[i];
    sm[0] = v;
  }
  __syncthreads();
  const unsigned mxBits = sm[0];
  const bool bad = (mxBits >= 0x7F800000u);
  const float mx = __uint_as_float(mxBits);
  int e = 0;
  if (!bad && mxBits != 0u) {
    while (e < 120 && mx * ldexpf(1.f, e + 1) <= 128.f) ++e;
    while (e > -120 && mx * ldexpf(1.f, e) > 128.f) --e;
  }
  const float s = bad ? __uint_as_float(0x7FC00000u) : ldexpf(1.f, e);      // (non-finite weight poisons both scale and invScale)
  const float inv = bad ? __uint_as_float(0x7FC00000u) : ldexpf(1.f, -e);
  if (tid == 0) invScale[h] = inv;
  for (int k = tid; k < C; k += blockDim.x) {
    int kc = k >> 6, lk = k & 63;
    out[(size_t)kc * 1024 + h * 64 + lk] = F8(__half2float(W[(size_t)k * 16 + h]) * s);
  }
}

constexpr int WARPS = 4, MT = 2, RR = 4, BQ = 16 * MT * WARPS;
constexpr size_t ATTN_BYTES = 4 * (RR * 4096 + BQ * 64), PRODUCT_BYTES = 32768;
#if LF_ADA384_SM12
bool attnReady(const KernelChecks& check) {
  return check.probe(ada384ProbeK) &&
         check.kernel(flash8AllHmBias8K<WARPS, MT, RR, 1, 4, 1, true, false>, WARPS * RR * 32, ATTN_BYTES) &&
         check.kernel(fp8GemmTN_128_2S_H16K<true>, 128, PRODUCT_BYTES) &&
         check.kernel(fp8GemmTN_128_2S_H16K<false>, 128, PRODUCT_BYTES) &&
         check.kernel(absMaxHalfK, 256) && check.kernel(packWeight8_128x64K, 256) &&
         check.kernel(packTriIn8K, 256) && check.kernel(packBiasW8PerHeadK, 128);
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

void attn(const Attn& a, F8* out, int n, unsigned* ovf, cudaStream_t s) {
  constexpr size_t bytes = ATTN_BYTES;
  static_assert(bytes >= (size_t)WARPS * RR * 16 * MT * 48);
#if !LF_ADA384_SM12
  static thread_local bool done = false;
  smem(flash8AllHmBias8K<WARPS, MT, RR, 1, 4, 1, true, false>, done, bytes);
#endif
  flash8AllHmBias8K<WARPS, MT, RR, 1, 4, 1, true, false><<<dim3((n + BQ - 1) / BQ, (n + RR - 1) / RR, HEADS), WARPS * RR * 32, bytes, s>>>(
    a.Q, a.K, a.V, a.G, a.bias, a.NQ, out, n, a.NK, HEADS, (size_t)n, ovf);
}
void product(const F8* A, const F8* B, F8* out, float* scale, int np, unsigned* ovf, cudaStream_t s) {
  const unsigned t = (unsigned)((np + 127) >> 7);
  const size_t cs = (size_t)np * np;
  constexpr size_t bytes = PRODUCT_BYTES;
  auto u = [](const F8* p) { return reinterpret_cast<const unsigned char*>(p); };
  auto go = [&](auto full) {
    constexpr bool FULL = decltype(full)::value;
#if !LF_ADA384_SM12
    static thread_local bool done = false;
    smem(fp8GemmTN_128_2S_H16K<FULL>, done, bytes);
#endif
    fp8GemmTN_128_2S_H16K<FULL><<<dim3(t * t, C), 128, bytes, s>>>(np, np, np, u(A), np, (long long)cs, u(B), np, (long long)cs,
                                                                  reinterpret_cast<unsigned char*>(out), np, (long long)cs, scale, ovf);
  };
  if ((np & 127) == 0) go(std::true_type{}); else go(std::false_type{});
}
void absMax(const half* W, size_t n, unsigned* top, cudaStream_t s) { absMaxHalfK<<<(unsigned)std::min<size_t>((n + 255) / 256, 4096), 256, 0, s>>>(W, n, top); }
void packTN(const half* W, F8* out, int K, int N, float sc, cudaStream_t s) { packWeight8_128x64K<<<(unsigned)(((size_t)K * N + 255) / 256), 256, 0, s>>>(W, out, K, N, sc); }
void packTriIn(const half* Wp, const half* Wg, const half* Wl, F8* out, float sc, cudaStream_t s) {
  packTriIn8K<<<(unsigned)(((size_t)5 * C * C + 255) / 256), 256, 0, s>>>(Wp, Wg, Wl, out, C, sc);
}
void packBias(const half* W, F8* out, float* inv, cudaStream_t s) { packBiasW8PerHeadK<<<16, 128, 0, s>>>(W, out, inv, C); }
}  // namespace ada384
