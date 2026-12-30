// Ampere (sm_80 / sm_86) FlashAttention-2 forward and backward upgrades for grad/flash.cuh, gated by LF_GRAD_FLASH80.
//   - bwdBf80WarpRowK2_BC128<DKV, CLIP>: Wave-3 Move-37 128-key x 2-row backward for D=32 with shared pair bias
//     (sb == 0, K >= 128, B >= 2, grid >= 216: AF3 Pairformer N=256..1024, tri, af3tri, AF2 L=256/384, grid512/768/1024).
//     Runs 256 threads (8 warps x 16 keys = 128 keys/CTA, QT=32) at 128 regs, 0 B stack/spills, 74.1 KB SMEM ->
//     2 CTAs/SM = 16 warps/SM on A100/A30. Cuts dQ atomics 2x, cuts Q+dO L2/HBM reads 2x, cuts dnb atomics 2x with
//     thread-private DnbRed (zero cross-thread dnb sync, overlapped with u=1 & dQ MMAs), uses HOut grid order (kb
//     fastest, bg middle, h outermost) to shrink Bias+dnb L2 working set 4x (24 MB -> 6 MB at N=1024), keeps K/V
//     100% SMEM-stationary and dK/dV 100% register-stationary (zero K/V reload, zero dKV SMEM swap), and preserves
//     exact biasBf accuracy (dB ~2e-7 vs FP64).
//   - bwdBf80SingleK_BC128<DKV, CLIP>: Wave-3 128-key x 1-row backward for --no-db / non-rowShared (K >= 128,
//     grid >= 216). Runs 256 threads at <= 127 regs, 0 B stack/spills, 41.5 KB SMEM -> 2 CTAs/SM = 16 warps/SM on
//     A100/A30/RTX 3050 (+33% occupancy over 12w/SM base/W2), cutting dQ atomics and Q+dO reads 2x with HOut L2 order.
//   - bwdBf80RowK<DKV, G, CLIP>, bwdBf80SingleK<DKV, CLIP>: BC=64 fallbacks for K < 128 or small CTA counts
//     (< 216), upgraded with HOut grid order (4x smaller Bias+dnb L2 working set).
//   - gridFwdBf80K<WQ> & fwdBf80K<OT, WQ, CLIP>: XOR-swizzled ldmatrix.x4 / ldmatrix.x4.trans forward kernels using
//     standard unscaled biasBf (multiplied by LOG2E in FP32, matching bwdBf80* and backwardBf), dynamic kaZero fast
//     path, NaN-safe alpha==1 skip, 4-stage software-pipelined EX2 interleaved with PV HMMA, and HOut grid order
//     (4x smaller Bias L2 footprint); 0 B spills, 16 warps/SM.
//
// Portability: all sm_80 PTX is guarded by __CUDA_ARCH__ >= 800 so sm_75 builds emit clean empty stubs, and host
// dispatch checks device compute capability in [80, 89), opt-in SMEM headroom, and ptxVersion in [80, 89) per device
// under a mutex with CUDA stream capture guards.
#pragma once
#include <array>
#include <atomic>
#include <climits>
#include <mutex>

#ifndef LF_GRAD_FLASH80
#define LF_GRAD_FLASH80 0
#endif
#ifndef LF_GRAD_FLASH80_BWD_G
#define LF_GRAD_FLASH80_BWD_G 0   // 0: auto (BC128 primary, BC64 fallback); 1,2,4: force BC64 RowK/SingleK
#endif
#ifndef LF_GRAD_FLASH80_BC128
#define LF_GRAD_FLASH80_BC128 1
#endif
#ifndef LF_GRAD_FLASH80_MIN_CTAS_128
#define LF_GRAD_FLASH80_MIN_CTAS_128 216
#endif

namespace grad {
namespace flash {

#if LF_GRAD_FLASH80

// Runtime toggle (default true when compiled with -DLF_GRAD_FLASH80=1) and thread-local dispatch trace for gates.
inline bool FLASH80_ENABLED = true;
enum Flash80Path {
  F80_NONE = 0,
  F80_GRID_FWD = 1,
  F80_FWD = 2,
  F80_BWD_WR2_128 = 3,
  F80_BWD_SGL_128 = 4,
  F80_BWD_ROW4 = 5,
  F80_BWD_ROW2 = 6,
  F80_BWD_SGL64 = 7,
};
inline thread_local Flash80Path FLASH80_LAST_FWD = F80_NONE;
inline thread_local Flash80Path FLASH80_LAST_BWD = F80_NONE;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ int swz32(int r, int c8) { return r * 32 + ((c8 ^ ((r >> 1) & 3)) << 3); }
__device__ __forceinline__ int swz64(int r, int c8) { return r * 64 + ((c8 ^ (r & 7)) << 3); }
__device__ __forceinline__ int swz128(int r, int c8) { return r * 128 + ((c8 ^ (r & 7)) << 3); }
__device__ __forceinline__ void cpWait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }

template <int ROWS>
__device__ __forceinline__ void loadH32Swz(uint16_t* dst, const HSrc& s, int b, int h, int n0) {
  constexpr int CH = 4;
  constexpr int NS = (ROWS * CH + THREADS - 1) / THREADS;
  const uint16_t* base = hrow(s, b, h, n0);
#pragma unroll
  for (int j = 0; j < NS; ++j) {
    const int i = threadIdx.x + j * THREADS;
    if ((ROWS * CH) % THREADS != 0 && i >= ROWS * CH) break;
    const int r = i >> 2, c8 = i & 3;
    const bool on = n0 + r < s.N;
    cp16(dst + swz32(r, c8), on ? base + (long long)r * s.sN + (c8 << 3) : s.p, on);
  }
}

__device__ __forceinline__ void loadBias64Swz(uint16_t* dst, const uint16_t* tp, int ld, int q0) {
  const uint16_t* base = tp + (size_t)q0 * ld;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int i = threadIdx.x + j * THREADS;
    const int r = i >> 3, c8 = i & 7;
    cp16(dst + swz64(r, c8), base + (size_t)r * ld + (c8 << 3), true);
  }
}

__device__ __forceinline__ void loadQV64x3(float* qv, const float* lseb, const float* lgb, const float* Dib, int q0, int Q) {
  if (threadIdx.x < 64) {
    const int j = threadIdx.x, q = q0 + j;
    const bool in = q < Q;
    cp4(qv + 3 * j,     in ? lseb + q : lseb, in);
    cp4(qv + 3 * j + 1, in ? lgb  + q : lgb,  in);
    cp4(qv + 3 * j + 2, in ? Dib  + q : Dib,  in);
  }
}

// Compute P and dS for one 16-query micro-tile u in {0, 1} (keeps peak sa/dpt registers at 16 instead of 32).
// Hoists the common non-fully-masked CLIP=false check via __all_sync to avoid speculative dual-branch FSEL bloat.
template <bool CLIP>
__device__ __forceinline__ void computePAndDS16_80(
    float (&sa)[2][4], float (&dpt)[2][4], const uint16_t* T, bool hasTp, int kl0,
    const float* qv, int hq, int u, int q0, int Q, bool fullQ, int lane, int t,
    float scale, float ka0, float ka1) {
  const float sl2 = scale * LOG2E;
  const float ckL0 = ka0 * LOG2E, ckL1 = ka1 * LOG2E;
  uint32_t bw[4] = {0u, 0u, 0u, 0u};
  if (hasTp) {
    const int m = u * 4 + (lane >> 3);
    const int br = (hq * 4 + (m >> 1)) * 8 + (lane & 7);
    const int bc8 = (kl0 >> 3) + (m & 1);
    ldT4(bw, T + swz64(br, bc8));
  }
  if constexpr (!CLIP) {
    const int qe0 = hq * 32 + (u * 2) * 8 + 2 * t;
    const int qe1 = qe0 + 8;
    const bool fastAll = fullQ && qv[3 * qe0] > -1e8f && qv[3 * (qe0 + 1)] > -1e8f
                               && qv[3 * qe1] > -1e8f && qv[3 * (qe1 + 1)] > -1e8f;
    if (__all_sync(~0u, fastAll)) {
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int qe = hq * 32 + (u * 2 + k) * 8 + 2 * t;
        const float cq0 = fmaf(qv[3 * qe],     LOG2E, LOG2E * qv[3 * qe + 1]);
        const float cq1 = fmaf(qv[3 * (qe+1)], LOG2E, LOG2E * qv[3 * (qe+1) + 1]);
        const float Dq0 = qv[3 * qe + 2], Dq1 = qv[3 * (qe+1) + 2];
        const uint32_t bb0 = bw[k * 2], bb1 = bw[k * 2 + 1];
        const float p00 = ex2(fmaf(sa[k][0], sl2, fmaf(__uint_as_float(bb0 << 16),        LOG2E, ckL0 - cq0)));
        const float p01 = ex2(fmaf(sa[k][1], sl2, fmaf(__uint_as_float(bb0 & 0xffff0000u), LOG2E, ckL0 - cq1)));
        const float p10 = ex2(fmaf(sa[k][2], sl2, fmaf(__uint_as_float(bb1 << 16),        LOG2E, ckL1 - cq0)));
        const float p11 = ex2(fmaf(sa[k][3], sl2, fmaf(__uint_as_float(bb1 & 0xffff0000u), LOG2E, ckL1 - cq1)));
        sa[k][0] = p00; sa[k][1] = p01; sa[k][2] = p10; sa[k][3] = p11;
        dpt[k][0] = p00 * (dpt[k][0] - Dq0);
        dpt[k][1] = p01 * (dpt[k][1] - Dq1);
        dpt[k][2] = p10 * (dpt[k][2] - Dq0);
        dpt[k][3] = p11 * (dpt[k][3] - Dq1);
      }
      return;
    }
  }
  const float hiC = CLIP ? 1e8f : INFINITY;
  const float loC0 = (!CLIP || ka0 == -INFINITY) ? -INFINITY : -1e8f;
  const float loC1 = (!CLIP || ka1 == -INFINITY) ? -INFINITY : -1e8f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int qe = hq * 32 + (u * 2 + k) * 8 + 2 * t;
    const float v0x = qv[3 * qe],     v0y = qv[3 * qe + 1],     Dq0 = qv[3 * qe + 2];
    const float v1x = qv[3 * (qe+1)], v1y = qv[3 * (qe+1) + 1], Dq1 = qv[3 * (qe+1) + 2];
    const float Lq0  = (fullQ || q0 + qe     < Q) && v0x != -INFINITY ? v0x : INFINITY;
    const float Lq1  = (fullQ || q0 + qe + 1 < Q) && v1x != -INFINITY ? v1x : INFINITY;
    const float Lgq0 = LOG2E * v0y, Lgq1 = LOG2E * v1y;
    const float cq0  = !CLIP ? fmaf(Lq0, LOG2E, Lgq0) : 0.f;
    const float cq1  = !CLIP ? fmaf(Lq1, LOG2E, Lgq1) : 0.f;
#pragma unroll
    for (int hk = 0; hk < 2; ++hk) {
      const uint32_t bb = bw[k * 2 + hk];
      const float kaH = hk ? ka1 : ka0;
      const float ckH = hk ? ckL1 : ckL0;
      const float loH = hk ? loC1 : loC0;
      const float b_0 = __uint_as_float(bb << 16);
      const float b_1 = __uint_as_float(bb & 0xffff0000u);
      float e0, e1;
      if constexpr (!CLIP) {
        e0 = (Lq0 > -1e8f) ? fmaf(sa[k][hk * 2],     sl2, fmaf(b_0, LOG2E, ckH - cq0))
                           : fmaf(fmaf(sa[k][hk * 2],     scale, kaH + b_0) - Lq0, LOG2E, -Lgq0);
        e1 = (Lq1 > -1e8f) ? fmaf(sa[k][hk * 2 + 1], sl2, fmaf(b_1, LOG2E, ckH - cq1))
                           : fmaf(fmaf(sa[k][hk * 2 + 1], scale, kaH + b_1) - Lq1, LOG2E, -Lgq1);
      } else {
        const float x0 = fminf(fmaxf(fmaf(sa[k][hk * 2],     scale, kaH + b_0), loH), hiC);
        const float x1 = fminf(fmaxf(fmaf(sa[k][hk * 2 + 1], scale, kaH + b_1), loH), hiC);
        e0 = fmaf(x0 - Lq0, LOG2E, -Lgq0);
        e1 = fmaf(x1 - Lq1, LOG2E, -Lgq1);
      }
      const float p0 = ex2(e0), p1 = ex2(e1);
      sa[k][hk * 2]      = p0;
      sa[k][hk * 2 + 1]  = p1;
      dpt[k][hk * 2]     = p0 * (dpt[k][hk * 2]     - Dq0);
      dpt[k][hk * 2 + 1] = p1 * (dpt[k][hk * 2 + 1] - Dq1);
    }
  }
}
// Minimal-register, exact-biasBf computePAndDS16 for BC=128 kernels (QT=32, float4 QV stride, KaS-loaded ka).
template <bool CLIP, int TB_SHIFT>
__device__ __forceinline__ void computePAndDS16_Z(
    float (&sa)[2][4], float (&dpt)[2][4], const uint16_t* T, bool hasTp, int kl0,
    const float* qv, const float* kaRow, int u, int q0, int Q, bool fullQ, int lane, int g, int t, float scale) {
  const float sl2 = scale * LOG2E;
  uint32_t bw[4] = {0u, 0u, 0u, 0u};
  if (hasTp) {
    const int m = u * 4 + (lane >> 3);
    const int br = (m >> 1) * 8 + (lane & 7);
    const int bc8 = (kl0 >> 3) + (m & 1);
    if constexpr (TB_SHIFT == 6) ldT4(bw, T + swz64(br, bc8));
    else                         ldT4(bw, T + swz128(br, bc8));
  }
  const float ka0 = kaRow[kl0 + g];
  const float ka1 = kaRow[kl0 + g + 8];
  if constexpr (!CLIP) {
    const int qe0 = (u * 2) * 8 + 2 * t;
    const int qe1 = qe0 + 8;
    const bool fastAll = fullQ && qv[4 * qe0] > -1e8f && qv[4 * (qe0 + 1)] > -1e8f
                               && qv[4 * qe1] > -1e8f && qv[4 * (qe1 + 1)] > -1e8f;
    if (__all_sync(~0u, fastAll)) {
      const float ck0 = ka0 * LOG2E, ck1 = ka1 * LOG2E;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int qe = (u * 2 + k) * 8 + 2 * t;
        const float cq0 = fmaf(qv[4 * qe],     LOG2E, LOG2E * qv[4 * qe + 1]);
        const float cq1 = fmaf(qv[4 * (qe+1)], LOG2E, LOG2E * qv[4 * (qe+1) + 1]);
        const float Dq0 = qv[4 * qe + 2], Dq1 = qv[4 * (qe+1) + 2];
        const uint32_t bb0 = bw[k * 2], bb1 = bw[k * 2 + 1];
        const float p00 = ex2(fmaf(sa[k][0], sl2, fmaf(__uint_as_float(bb0 << 16),        LOG2E, ck0 - cq0)));
        const float p01 = ex2(fmaf(sa[k][1], sl2, fmaf(__uint_as_float(bb0 & 0xffff0000u), LOG2E, ck0 - cq1)));
        const float p10 = ex2(fmaf(sa[k][2], sl2, fmaf(__uint_as_float(bb1 << 16),        LOG2E, ck1 - cq0)));
        const float p11 = ex2(fmaf(sa[k][3], sl2, fmaf(__uint_as_float(bb1 & 0xffff0000u), LOG2E, ck1 - cq1)));
        sa[k][0] = p00; sa[k][1] = p01; sa[k][2] = p10; sa[k][3] = p11;
        dpt[k][0] = p00 * (dpt[k][0] - Dq0);
        dpt[k][1] = p01 * (dpt[k][1] - Dq1);
        dpt[k][2] = p10 * (dpt[k][2] - Dq0);
        dpt[k][3] = p11 * (dpt[k][3] - Dq1);
      }
      return;
    }
  }
  const float hiC = CLIP ? 1e8f : INFINITY;
  const float loC0 = (!CLIP || ka0 == -INFINITY) ? -INFINITY : -1e8f;
  const float loC1 = (!CLIP || ka1 == -INFINITY) ? -INFINITY : -1e8f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int qe = (u * 2 + k) * 8 + 2 * t;
    const float v0x = qv[4 * qe],     v0y = qv[4 * qe + 1],     Dq0 = qv[4 * qe + 2];
    const float v1x = qv[4 * (qe+1)], v1y = qv[4 * (qe+1) + 1], Dq1 = qv[4 * (qe+1) + 2];
    const float Lq0  = (fullQ || q0 + qe     < Q) && v0x != -INFINITY ? v0x : INFINITY;
    const float Lq1  = (fullQ || q0 + qe + 1 < Q) && v1x != -INFINITY ? v1x : INFINITY;
    const float Lgq0 = LOG2E * v0y, Lgq1 = LOG2E * v1y;
    const float cq0  = !CLIP ? fmaf(Lq0, LOG2E, Lgq0) : 0.f;
    const float cq1  = !CLIP ? fmaf(Lq1, LOG2E, Lgq1) : 0.f;
#pragma unroll
    for (int hk = 0; hk < 2; ++hk) {
      const uint32_t bb = bw[k * 2 + hk];
      const float kaH = hk ? ka1 : ka0;
      const float ckH = kaH * LOG2E;
      const float loH = hk ? loC1 : loC0;
      const float b_0 = __uint_as_float(bb << 16);
      const float b_1 = __uint_as_float(bb & 0xffff0000u);
      float e0, e1;
      if constexpr (!CLIP) {
        e0 = (Lq0 > -1e8f) ? fmaf(sa[k][hk * 2],     sl2, fmaf(b_0, LOG2E, ckH - cq0))
                           : fmaf(fmaf(sa[k][hk * 2],     scale, kaH + b_0) - Lq0, LOG2E, -Lgq0);
        e1 = (Lq1 > -1e8f) ? fmaf(sa[k][hk * 2 + 1], sl2, fmaf(b_1, LOG2E, ckH - cq1))
                           : fmaf(fmaf(sa[k][hk * 2 + 1], scale, kaH + b_1) - Lq1, LOG2E, -Lgq1);
      } else {
        const float x0 = fminf(fmaxf(fmaf(sa[k][hk * 2],     scale, kaH + b_0), loH), hiC);
        const float x1 = fminf(fmaxf(fmaf(sa[k][hk * 2 + 1], scale, kaH + b_1), loH), hiC);
        e0 = fmaf(x0 - Lq0, LOG2E, -Lgq0);
        e1 = fmaf(x1 - Lq1, LOG2E, -Lgq1);
      }
      const float p0 = ex2(e0), p1 = ex2(e1);
      sa[k][hk * 2]      = p0;
      sa[k][hk * 2 + 1]  = p1;
      dpt[k][hk * 2]     = p0 * (dpt[k][hk * 2]     - Dq0);
      dpt[k][hk * 2 + 1] = p1 * (dpt[k][hk * 2 + 1] - Dq1);
    }
  }
}
#endif

template <int G>
inline constexpr size_t bwdBf80RowSmem() {
  // dKV[(G-1)*16KB] + Tb[8KB] + Stg[2*8KB] + Kb[4KB] + QV[2*768B]
  // G=4: 79,360 B (77.5 KB -> 2 CTAs/SM with 8 KB margin under 163 KB opt-in on A100/A30)
  // G=2: 46,592 B (45.5 KB -> 2 CTAs/SM on 100 KB sm_86 and 72 KB L1 on A100/A30)
  return (size_t)(G - 1) * 16384 + 8192 + 16384 + 4096 + 1536;
}
inline constexpr size_t bwdBf80WarpRow2Bc128Smem() {
  // Kb[16KB] + Vb[16KB] + Stg[8KB] + Sb[8KB] + Tb[8KB] + DnbRed[16KB] + QV[1KB] + KaS[1KB] + RgPtrs[128B] = 75,904 B (74.1 KB)
  // 2 * 75,904 = 151,808 B <= 166,912 B (163 KB opt-in) -> 2 CTAs/SM = 16 warps/SM on A100 & A30!
  return 16384 + 16384 + 8192 + 8192 + 8192 + 16384 + 1024 + 1024 + 128;
}
inline constexpr size_t bwdBf80SingleBc128Smem() {
  // Kb[8KB] + Stg[8KB] + Sb[8KB] + Tb[16KB] + QV[1KB] + KaS[512B] = 42,496 B (41.5 KB -> 2 CTAs/SM = 16w/SM on A100/A30/3050!)
  return 8192 + 8192 + 8192 + 16384 + 1024 + 512;
}
inline constexpr size_t bwdBf80SingleSmem() {
  // Kb[4KB] + Stg[2*8KB] + Tb[2*8KB] + QV[2*768B] = 38,400 B (37.5 KB -> 3 CTAs/SM on A100/A30)
  return 4096 + 16384 + 16384 + 1536;
}
template <int WQ>
inline constexpr size_t fwdBf80Smem() {
  // 2 * (K[4KB] + V[4KB] + Bias[16*WQ*64*2] + KA[256B]) -> WQ=8: 49,664 B (48.5 KB), WQ=4: 33,280 B (32.5 KB)
  return 2 * (4096 + 4096 + (size_t)16 * WQ * 64 * 2 + 256);
}

// Wave-3 Move-37 primary shared-bias backward: BC=128 keys x G=2 rows, 256 threads (8 warps x 16 keys), QT=32.
// 128 regs, 0 B stack/spills, 74.1 KB SMEM -> 2 CTAs/SM = 16 warps/SM on A100/A30.
// Cuts dQ atomics 2x, cuts Q+dO reads 2x, cuts dnb atomics 2x (thread-private DnbRed, zero cross-thread sync,
// overlapped with u=1 & dQ MMAs), HOut grid order (4x smaller Bias+dnb L2 footprint).
template <class DKV, bool CLIP>
__global__ void __launch_bounds__(256, 2)
bwdBf80WarpRowK2_BC128(Sdpa a, BiasTile bt, HSrc qs_, HSrc ks_, HSrc vs_, HSrc os_,
                       const float* __restrict__ lse, const float* __restrict__ Di,
                       float* __restrict__ dq, int lddq, DKV* __restrict__ dk, int lddk,
                       DKV* __restrict__ dv, int lddv, bool accK, bool accV,
                       uint16_t* __restrict__ dqo, int ldqo, unsigned* __restrict__ cnt) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int D = 32, BC128 = 128;
  extern __shared__ __align__(16) unsigned char sm80[];
  uint16_t* Kb     = reinterpret_cast<uint16_t*>(sm80);              // 16384 B
  uint16_t* Vb     = reinterpret_cast<uint16_t*>(sm80 + 16384);      // 16384 B
  uint16_t* Stg    = reinterpret_cast<uint16_t*>(sm80 + 32768);      //  8192 B
  uint16_t* Sb     = reinterpret_cast<uint16_t*>(sm80 + 40960);      //  8192 B
  uint16_t* Tb     = reinterpret_cast<uint16_t*>(sm80 + 49152);      //  8192 B
  float4*   DnbRed = reinterpret_cast<float4*>(sm80 + 57344);        // 16384 B
  float*    QV     = reinterpret_cast<float*>(sm80 + 73728);         //  1024 B
  float*    KaS    = reinterpret_cast<float*>(sm80 + 74752);         //  1024 B
  uint64_t* RgPtrs = reinterpret_cast<uint64_t*>(sm80 + 75776);      //   128 B

  const int nkb = (a.K + BC128 - 1) / BC128;
  const int nbg = (a.B + 1) / 2;
  // HOut grid order: kb fastest, bg middle, h outermost -> 4x smaller Bias+dnb L2 footprint!
  const int kb  = blockIdx.x % nkb;
  const int bg  = (blockIdx.x / nkb) % nbg;
  const int h   = blockIdx.x / (nkb * nbg);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int k0 = kb * BC128, kl0 = warp * 16;
  const int nq = (a.Q + 31) / 32;

  if (tid < 2) {
    const int r = tid;
    const int bInit = bg * 2 + r;
    const int bl = bInit < a.B ? bInit : (a.B - 1);
    const size_t bh = (size_t)bl * a.H + h;
    RgPtrs[r * 8 + 0] = (uint64_t)((size_t)bl * qs_.sB + (size_t)h * qs_.sH);
    RgPtrs[r * 8 + 1] = (uint64_t)((size_t)bl * os_.sB + (size_t)h * os_.sH);
    RgPtrs[r * 8 + 2] = (uint64_t)(bh * a.Q);
    RgPtrs[r * 8 + 3] = (uint64_t)((bh + (size_t)a.B * a.H) * a.Q);
    RgPtrs[r * 8 + 4] = (uint64_t)((size_t)h * bt.sh + k0);
    RgPtrs[r * 8 + 5] = (uint64_t)((size_t)bl * a.Q * lddq + h * D);
    RgPtrs[r * 8 + 6] = (uint64_t)((size_t)bl * a.K * lddk + h * D);
    RgPtrs[r * 8 + 7] = (uint64_t)((size_t)bl * a.K * lddv + h * D);
  }
  auto ldRowOff = [&](int r, int idx) -> size_t {
    uint64_t v;
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(RgPtrs + r * 8 + idx));
    asm volatile("ld.shared.u64 %0, [%1];" : "=l"(v) : "r"(addr) : "memory");
    return (size_t)v;
  };

  auto kbRow  = [&](int r) { return Kb + r * 4096; };
  auto vbRow  = [&](int r) { return Vb + r * 4096; };
  auto stageQ = [&](int st) { return Stg + st * 2048; };
  auto stageO = [&](int st) { return Stg + st * 2048 + 1024; };
  auto qvPtr  = [&](int st) { return QV + st * 128; };

  auto loadKV128 = [&](uint16_t* dst, const HSrc& s, int bl) {
    const uint16_t* base = hrow(s, bl, h, k0);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int i = tid + j * 256, r = i >> 2, c8 = i & 3;
      const bool on = k0 + r < s.N;
      cp16(dst + swz32(r, c8), on ? base + (long long)r * s.sN + (c8 << 3) : s.p, on);
    }
  };
  auto issueQO = [&](int st, int r, int q0) {
    if (tid < 128) {
      const int rr = tid >> 2, c8 = tid & 3;
      const bool on = q0 + rr < qs_.N;
      cp16(stageQ(st) + swz32(rr, c8), on ? qs_.p + ldRowOff(r, 0) + (long long)(q0 + rr) * qs_.sN + (c8 << 3) : qs_.p, on);
    } else {
      const int i = tid - 128, rr = i >> 2, c8 = i & 3;
      const bool on = q0 + rr < os_.N;
      cp16(stageO(st) + swz32(rr, c8), on ? os_.p + ldRowOff(r, 1) + (long long)(q0 + rr) * os_.sN + (c8 << 3) : os_.p, on);
    }
    if (tid < 32) {
      const size_t bhOff = ldRowOff(r, 2);
      const float* lseb = lse + bhOff;
      const float* lgb  = lse + ldRowOff(r, 3);
      const float* Dib  = Di + bhOff;
      float* qv = qvPtr(st);
      const int q = q0 + tid;
      const bool in = q < a.Q;
      cp4(qv + 4 * tid,     in ? lseb + q : lseb, in);
      cp4(qv + 4 * tid + 1, in ? lgb  + q : lgb,  in);
      cp4(qv + 4 * tid + 2, in ? Dib  + q : Dib,  in);
    }
  };
  auto issueTb = [&](int q0) {
    if (bt.p) {
      const uint16_t* base = bt.p + ldRowOff(0, 4) + (size_t)q0 * bt.ld;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int i = tid + j * 256, rr = i >> 4, c8 = i & 15;
        const bool inK = k0 + (c8 << 3) < bt.ld;
        cp16(Tb + swz128(rr, c8), inK ? base + (size_t)rr * bt.ld + (c8 << 3) : bt.p, inK);
      }
    }
  };

  int qCur = (nq > 1) ? (int)((unsigned)(bg + kb) % (unsigned)nq) : 0;
  __syncthreads();
  {
    const int b0 = bg * 2;
    const int bl0 = b0 < a.B ? b0 : (a.B - 1);
    const int bl1 = (b0 + 1) < a.B ? (b0 + 1) : (a.B - 1);
    loadKV128(kbRow(0), ks_, bl0);
    loadKV128(vbRow(0), vs_, bl0);
    loadKV128(kbRow(1), ks_, bl1);
    loadKV128(vbRow(1), vs_, bl1);
    if (tid < 128) {
      KaS[tid]       = keyAdd(a, bl0, h, k0 + tid);
      KaS[128 + tid] = keyAdd(a, bl1, h, k0 + tid);
    }
    issueQO(0, 0, qCur * 32);
    issueTb(qCur * 32);
    cpCommit();
  }

  float dka0[4][4], dva0[4][4], dka1[4][4], dva1[4][4];
#pragma unroll
  for (int n = 0; n < 4; ++n)
#pragma unroll
    for (int e = 0; e < 4; ++e) dka0[n][e] = dva0[n][e] = dka1[n][e] = dva1[n][e] = 0.f;

  cpWait0();
  __syncthreads();

  for (int it = 0; it < nq; ++it) {
    const int q0 = qCur * 32;
    const int qNext = (qCur + 1 < nq) ? (qCur + 1) : 0;
    const bool fullQ = q0 + 32 <= a.Q;
    const bool fullTile = fullQ && (k0 + BC128 <= a.K);

    auto runRow = [&](int R, int st, float (&dkaR)[4][4], float (&dvaR)[4][4]) {
      const bool vr = (bg * 2 + R) < a.B;
      const uint16_t* Qs = stageQ(st);
      const uint16_t* Os = stageO(st);
      const uint16_t* Kr = kbRow(R);
      const uint16_t* Vr = vbRow(R);
      const float* qv = qvPtr(st);
      const float* kaRow = KaS + R * 128;

      const int m_kv = lane >> 3, kr_kv = kl0 + (m_kv & 1) * 8 + (lane & 7), c_kv = m_kv >> 1;
      const int off_kv0 = swz32(kr_kv, c_kv), off_kv1 = swz32(kr_kv, 2 + c_kv);

#pragma unroll 1
      for (int u = 0; u < 2; ++u) {
        float saH[2][4], dptH[2][4];
#pragma unroll
        for (int k = 0; k < 2; ++k)
#pragma unroll
          for (int e = 0; e < 4; ++e) saH[k][e] = dptH[k][e] = 0.f;

        {
          uint32_t ka0f[4], ka1f[4];
          ldsm4(ka0f, Kr + off_kv0);
          ldsm4(ka1f, Kr + off_kv1);
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            const int qr = (u * 2 + k) * 8 + (lane & 7), c8 = lane >> 3;
            uint32_t qb4[4];
            ldsm4(qb4, Qs + swz32(qr, c8));
            mma16(saH[k], ka0f, qb4[0], qb4[1]);
            mma16(saH[k], ka1f, qb4[2], qb4[3]);
          }
        }
        {
          uint32_t va0f[4], va1f[4];
          ldsm4(va0f, Vr + off_kv0);
          ldsm4(va1f, Vr + off_kv1);
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            const int qr = (u * 2 + k) * 8 + (lane & 7), c8 = lane >> 3;
            uint32_t ob4[4];
            ldsm4(ob4, Os + swz32(qr, c8));
            mma16(dptH[k], va0f, ob4[0], ob4[1]);
            mma16(dptH[k], va1f, ob4[2], ob4[3]);
          }
        }

        computePAndDS16_Z<CLIP, 7>(saH, dptH, Tb, bt.p != nullptr, kl0, qv, kaRow, u, q0, a.Q, fullQ, lane, g, t, a.scale);

        const int mr = u * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
        {
          uint32_t pa[4];
          cToA(pa, saH[0], saH[1]);
#pragma unroll
          for (int np = 0; np < 2; ++np) {
            uint32_t bo[4];
            ldT4(bo, Os + swz32(mr, np * 2 + (lane >> 4)));
            mma16(dvaR[2 * np],     pa, bo[0], bo[1]);
            mma16(dvaR[2 * np + 1], pa, bo[2], bo[3]);
          }
        }
        {
          uint32_t da[4];
          cToA(da, dptH[0], dptH[1]);
#pragma unroll
          for (int np = 0; np < 2; ++np) {
            uint32_t bq[4];
            ldT4(bq, Qs + swz32(mr, np * 2 + (lane >> 4)));
            mma16(dkaR[2 * np],     da, bq[0], bq[1]);
            mma16(dkaR[2 * np + 1], da, bq[2], bq[3]);
          }
        }
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const int jj = u * 2 + k;
          *reinterpret_cast<uint32_t*>(Sb + swz32(kl0 + g,     jj) + 2 * t) = bf2(dptH[k][0], dptH[k][1]);
          *reinterpret_cast<uint32_t*>(Sb + swz32(kl0 + g + 8, jj) + 2 * t) = bf2(dptH[k][2], dptH[k][3]);
        }

        if (a.bias[0].grad) {
          if (R == 0) {
            if (vr) {
              DnbRed[(u * 2 + 0) * 256 + tid] = make_float4(dptH[0][0], dptH[0][1], dptH[0][2], dptH[0][3]);
              DnbRed[(u * 2 + 1) * 256 + tid] = make_float4(dptH[1][0], dptH[1][1], dptH[1][2], dptH[1][3]);
            } else {
              DnbRed[(u * 2 + 0) * 256 + tid] = make_float4(0.f, 0.f, 0.f, 0.f);
              DnbRed[(u * 2 + 1) * 256 + tid] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
          } else {
            real* g0 = a.bias[0].grad + h * a.bias[0].sh + k0;
            const int bsq0 = (int)a.bias[0].sq;
            const int qb = q0 + 2 * t;
            const int base = qb * bsq0 + kl0 + g;
            if (fullTile) {
#pragma unroll
              for (int k = 0; k < 2; ++k) {
                const int jj = u * 2 + k;
                const float4 p = DnbRed[jj * 256 + tid];
                const int o0 = base + jj * 8 * bsq0;
                atomicAdd(g0 + o0,            p.x + (vr ? dptH[k][0] : 0.f));
                atomicAdd(g0 + o0 + bsq0,     p.y + (vr ? dptH[k][1] : 0.f));
                atomicAdd(g0 + o0 + 8,        p.z + (vr ? dptH[k][2] : 0.f));
                atomicAdd(g0 + o0 + bsq0 + 8, p.w + (vr ? dptH[k][3] : 0.f));
              }
            } else {
#pragma unroll
              for (int k = 0; k < 2; ++k) {
                const int jj = u * 2 + k;
                const float4 p = DnbRed[jj * 256 + tid];
                const float vv[4] = {
                  p.x + (vr ? dptH[k][0] : 0.f), p.y + (vr ? dptH[k][1] : 0.f),
                  p.z + (vr ? dptH[k][2] : 0.f), p.w + (vr ? dptH[k][3] : 0.f)
                };
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                  const int qo = jj * 8 + (e & 1), ko = (e >> 1) * 8;
                  if (qb + qo < a.Q && k0 + kl0 + g + ko < a.K)
                    atomicAdd(g0 + base + qo * bsq0 + ko, vv[e]);
                }
              }
            }
          }
        }
      }

      __syncthreads();
      if (R == 1 && it + 1 < nq) {
        issueTb(qNext * 32);
        cpCommit();
      }

      const int q8_w = (warp & 1) * 2, n_w = warp >> 1, qw = (warp & 1) * 16;
      float dqa[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        uint32_t A[4], bk[2];
        {
          const int m = lane >> 3;
          const int k = s * 16 + (m >> 1) * 8 + (lane & 7);
          ldT4(A, Sb + swz32(k, q8_w + (m & 1)));
        }
        const int kr = s * 16 + (lane & 15);
        const unsigned bkAddr = static_cast<unsigned>(__cvta_generic_to_shared(Kr + swz32(kr, n_w)));
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                     : "=r"(bk[0]), "=r"(bk[1]) : "r"(bkAddr) : "memory");
        mma16(dqa, A, bk[0], bk[1]);
      }
      if (vr) {
        float* dqb = dq + ldRowOff(R, 5);
        const int odd = g & 1;
#pragma unroll
        for (int r2 = 0; r2 < 2; ++r2) {
          const int qe = q0 + qw + (g & ~1) + r2 * 8;
          float* rowp = dqb + (long long)qe * lddq + n_w * 8 + 2 * t + odd;
          const float c0 = dqa[r2 * 2] * a.scale, c1 = dqa[r2 * 2 + 1] * a.scale;
          const float x = __shfl_xor_sync(~0u, odd ? c0 : c1, 4);
          if (fullQ || qe < a.Q)       atomicAdd(rowp, odd ? x : c0);
          if (fullQ || (qe + 1) < a.Q) atomicAdd(rowp + lddq, odd ? c1 : x);
        }
      }
    };

    issueQO(1, 1, q0);
    cpCommit();
    runRow(0, 0, dka0, dva0);
    cpWait0();
    __syncthreads();

    if (it + 1 < nq) { issueQO(0, 0, qNext * 32); cpCommit(); }
    runRow(1, 1, dka1, dva1);
    qCur = qNext;
    if (it + 1 < nq) {
      cpWait0();
      __syncthreads();
    }
  }

  if (dqo) {
    int* lastP = reinterpret_cast<int*>(QV);
    __threadfence();
    __syncthreads();
    for (int r = 0; r < 2; ++r) {
      const int bEnd = bg * 2 + r;
      if (bEnd < a.B && tid == 0) {
        const size_t bh = (size_t)bEnd * a.H + h;
        lastP[r] = (atomicAdd(cnt + bh, 1u) == (unsigned)(nkb - 1));
      }
    }
    __syncthreads();
    for (int r = 0; r < 2; ++r) {
      const int bEnd = bg * 2 + r;
      if (bEnd < a.B && lastP[r]) {
        __threadfence();
        const float* dqb = dq + ldRowOff(r, 5);
        for (int i = tid; i < a.Q * (D / 4); i += 256) {
          const int qq = i / (D / 4), c = (i % (D / 4)) * 4;
          const float4 v = __ldcg(reinterpret_cast<const float4*>(dqb + (long long)qq * lddq + c));
          *reinterpret_cast<uint2*>(dqo + ((size_t)bEnd * a.Q + qq) * ldqo + h * D + c) = make_uint2(bf2(v.x, v.y), bf2(v.z, v.w));
        }
      }
    }
  }

  auto writeRowKV = [&](int R, const float (&dkaR)[4][4], const float (&dvaR)[4][4]) {
    const int bEnd = bg * 2 + R;
    if (bEnd >= a.B) return;
    DKV* dkb = dk + ldRowOff(R, 6);
    DKV* dvb = dv + ldRowOff(R, 7);
#pragma unroll
    for (int r2 = 0; r2 < 2; ++r2) {
      const int kk = k0 + kl0 + g + r2 * 8;
      if (kk >= a.K) continue;
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        DKV* pk = dkb + (long long)kk * lddk + n * 8 + 2 * t;
        DKV* pv = dvb + (long long)kk * lddv + n * 8 + 2 * t;
        float xk0 = dkaR[n][r2 * 2] * a.scale, xk1 = dkaR[n][r2 * 2 + 1] * a.scale;
        float xv0 = dvaR[n][r2 * 2],           xv1 = dvaR[n][r2 * 2 + 1];
        if (accK) { xk0 += ldOut(pk); xk1 += ldOut(pk + 1); }
        if (accV) { xv0 += ldOut(pv); xv1 += ldOut(pv + 1); }
        st2(pk, xk0, xk1);
        st2(pv, xv0, xv1);
      }
    }
  };
  writeRowKV(0, dka0, dva0);
  writeRowKV(1, dka1, dva1);
#endif
}

// Wave-3 Move-37 primary single-row / --no-db backward: BC=128 keys x G=1 row, 256 threads (8 warps x 16 keys), QT=32.
// <= 127 regs, 0 B stack/spills, 41.5 KB SMEM -> 2 CTAs/SM = 16 warps/SM on A100, A30, and RTX 3050.
// Cuts dQ atomics 2x, cuts Q+dO reads 2x, +33% occupancy vs 12w/SM base/W2, HOut grid order.
template <class DKV, bool CLIP>
__global__ void __launch_bounds__(256, 2)
bwdBf80SingleK_BC128(Sdpa a, BiasTile bt, HSrc qs_, HSrc ks_, HSrc vs_, HSrc os_,
                     const float* __restrict__ lse, const float* __restrict__ Di,
                     float* __restrict__ dq, int lddq, DKV* __restrict__ dk, int lddk,
                     DKV* __restrict__ dv, int lddv, bool accK, bool accV,
                     uint16_t* __restrict__ dqo, int ldqo, unsigned* __restrict__ cnt) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int D = 32, BC128 = 128;
  extern __shared__ __align__(16) unsigned char sm80[];
  uint16_t* Kb  = reinterpret_cast<uint16_t*>(sm80);              //  8192 B
  uint16_t* Stg = reinterpret_cast<uint16_t*>(sm80 + 8192);       //  8192 B
  uint16_t* Sb  = reinterpret_cast<uint16_t*>(sm80 + 16384);      //  8192 B
  uint16_t* Tb  = reinterpret_cast<uint16_t*>(sm80 + 24576);      // 16384 B
  float*    QV  = reinterpret_cast<float*>(sm80 + 40960);         //  1024 B
  float*    KaS = reinterpret_cast<float*>(sm80 + 41984);         //   512 B

  const int nkb = (a.K + BC128 - 1) / BC128;
  const int kb  = blockIdx.x % nkb;
  const int b   = (blockIdx.x / nkb) % a.B;
  const int h   = blockIdx.x / (nkb * a.B);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int k0 = kb * BC128, kl0 = warp * 16;
  const size_t bh = (size_t)b * a.H + h;
  const uint16_t* tp = bt.p ? bt.p + b * bt.sb + h * bt.sh + k0 : nullptr;
  const float* lseb = lse + bh * a.Q;
  const float* lgb  = lseb + (size_t)a.B * a.H * a.Q;
  const float* Dib  = Di + bh * a.Q;
  const int nq = (a.Q + 31) / 32;

  auto stageQ = [&](int st) { return Stg + st * 2048; };
  auto stageO = [&](int st) { return Stg + st * 2048 + 1024; };
  auto qvPtr  = [&](int st) { return QV + st * 128; };

  auto issue = [&](int st, int q0) {
    if (tid < 128) {
      const int r = tid >> 2, c8 = tid & 3;
      const bool on = q0 + r < qs_.N;
      cp16(stageQ(st) + swz32(r, c8), on ? hrow(qs_, b, h, q0 + r) + (c8 << 3) : qs_.p, on);
    } else {
      const int i = tid - 128, r = i >> 2, c8 = i & 3;
      const bool on = q0 + r < os_.N;
      cp16(stageO(st) + swz32(r, c8), on ? hrow(os_, b, h, q0 + r) + (c8 << 3) : os_.p, on);
    }
    if (tp) {
      const uint16_t* base = tp + (size_t)q0 * bt.ld;
      uint16_t* dst = Tb + st * 4096;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int i = tid + j * 256, r = i >> 4, c8 = i & 15;
        const bool inK = k0 + (c8 << 3) < bt.ld;
        cp16(dst + swz128(r, c8), inK ? base + (size_t)r * bt.ld + (c8 << 3) : bt.p, inK);
      }
    }
    if (tid < 32) {
      float* qv = qvPtr(st);
      const int q = q0 + tid;
      const bool in = q < a.Q;
      cp4(qv + 4 * tid,     in ? lseb + q : lseb, in);
      cp4(qv + 4 * tid + 1, in ? lgb  + q : lgb,  in);
      cp4(qv + 4 * tid + 2, in ? Dib  + q : Dib,  in);
    }
  };

  int qCur = (nq > 1) ? (int)((unsigned)(b + kb) % (unsigned)nq) : 0;
  {
    const uint16_t* base = hrow(ks_, b, h, k0);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int i = tid + j * 256, r = i >> 2, c8 = i & 3;
      const bool on = k0 + r < ks_.N;
      cp16(Kb + swz32(r, c8), on ? base + (long long)r * ks_.sN + (c8 << 3) : ks_.p, on);
    }
  }
  if (tid < 128) KaS[tid] = keyAdd(a, b, h, k0 + tid);
  issue(0, qCur * 32);
  cpCommit();

  uint32_t va[2][4];
#pragma unroll
  for (int s = 0; s < 2; ++s) aFragS(va[s], vs_, b, h, k0 + kl0 + g, s * 16 + 2 * t);

  float dka[4][4], dva[4][4];
#pragma unroll
  for (int n = 0; n < 4; ++n)
#pragma unroll
    for (int e = 0; e < 4; ++e) dka[n][e] = dva[n][e] = 0.f;

  float* dqb = dq + (size_t)b * a.Q * lddq + h * D;
  real* g0 = a.bias[0].grad ? a.bias[0].grad + a.bias[0].off(b) + h * a.bias[0].sh + k0 : nullptr;
  const int bsq0 = (int)a.bias[0].sq;
  const int q8_w = (warp & 1) * 2, n_w = warp >> 1, qw = (warp & 1) * 16;
  const int odd = g & 1;
  const int m_kv = lane >> 3, kr_kv = kl0 + (m_kv & 1) * 8 + (lane & 7), c_kv = m_kv >> 1;
  const int off_kv0 = swz32(kr_kv, c_kv), off_kv1 = swz32(kr_kv, 2 + c_kv);

  for (int it = 0; it < nq; ++it) {
    const int st = it & 1, q0 = qCur * 32;
    const int qNext = (qCur + 1 < nq) ? (qCur + 1) : 0;
    if (it + 1 < nq) issue(st ^ 1, qNext * 32);
    qCur = qNext;
    cpCommit();
    cpWait1();
    __syncthreads();

    const bool fullQ = q0 + 32 <= a.Q;
    const bool fullTile = fullQ && (k0 + BC128 <= a.K);
    const uint16_t* Qs = stageQ(st);
    const uint16_t* Os = stageO(st);
    const uint16_t* T  = Tb + st * 4096;
    const float* qv    = qvPtr(st);

    uint32_t ka[2][4];
    ldsm4(ka[0], Kb + off_kv0);
    ldsm4(ka[1], Kb + off_kv1);

#pragma unroll 1
    for (int u = 0; u < 2; ++u) {
      float saH[2][4], dptH[2][4];
#pragma unroll
      for (int k = 0; k < 2; ++k)
#pragma unroll
        for (int e = 0; e < 4; ++e) saH[k][e] = dptH[k][e] = 0.f;
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int qr = (u * 2 + k) * 8 + (lane & 7), c8 = lane >> 3;
        uint32_t qb4[4], ob4[4];
        ldsm4(qb4, Qs + swz32(qr, c8));
        ldsm4(ob4, Os + swz32(qr, c8));
        mma16(saH[k],  ka[0], qb4[0], qb4[1]);
        mma16(saH[k],  ka[1], qb4[2], qb4[3]);
        mma16(dptH[k], va[0], ob4[0], ob4[1]);
        mma16(dptH[k], va[1], ob4[2], ob4[3]);
      }

      computePAndDS16_Z<CLIP, 7>(saH, dptH, T, tp != nullptr, kl0, qv, KaS, u, q0, a.Q, fullQ, lane, g, t, a.scale);

      if (g0) {
        const int qb = q0 + 2 * t;
        const int base = qb * bsq0 + kl0 + g;
        if (fullTile) {
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            const int o0 = base + (u * 2 + k) * 8 * bsq0;
            atomicAdd(g0 + o0,            dptH[k][0]);
            atomicAdd(g0 + o0 + bsq0,     dptH[k][1]);
            atomicAdd(g0 + o0 + 8,        dptH[k][2]);
            atomicAdd(g0 + o0 + bsq0 + 8, dptH[k][3]);
          }
        } else {
#pragma unroll
          for (int k = 0; k < 2; ++k)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int qo = (u * 2 + k) * 8 + (e & 1), ko = (e >> 1) * 8;
              if (qb + qo < a.Q && k0 + kl0 + g + ko < a.K)
                atomicAdd(g0 + base + qo * bsq0 + ko, dptH[k][e]);
            }
        }
      }

      const int mr = u * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
      {
        uint32_t pa[4], da[4];
        cToA(pa, saH[0], saH[1]);
        cToA(da, dptH[0], dptH[1]);
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bo[4], bq[4];
          ldT4(bo, Os + swz32(mr, np * 2 + (lane >> 4)));
          ldT4(bq, Qs + swz32(mr, np * 2 + (lane >> 4)));
          mma16(dva[2 * np],     pa, bo[0], bo[1]);
          mma16(dva[2 * np + 1], pa, bo[2], bo[3]);
          mma16(dka[2 * np],     da, bq[0], bq[1]);
          mma16(dka[2 * np + 1], da, bq[2], bq[3]);
        }
      }
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int jj = u * 2 + k;
        *reinterpret_cast<uint32_t*>(Sb + swz32(kl0 + g,     jj) + 2 * t) = bf2(dptH[k][0], dptH[k][1]);
        *reinterpret_cast<uint32_t*>(Sb + swz32(kl0 + g + 8, jj) + 2 * t) = bf2(dptH[k][2], dptH[k][3]);
      }
    }
    __syncthreads();

    float dqa[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      uint32_t A[4], bk[2];
      {
        const int m = lane >> 3;
        const int k = s * 16 + (m >> 1) * 8 + (lane & 7);
        ldT4(A, Sb + swz32(k, q8_w + (m & 1)));
      }
      const int kr = s * 16 + (lane & 15);
      const unsigned bkAddr = static_cast<unsigned>(__cvta_generic_to_shared(Kb + swz32(kr, n_w)));
      asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                   : "=r"(bk[0]), "=r"(bk[1]) : "r"(bkAddr) : "memory");
      mma16(dqa, A, bk[0], bk[1]);
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int qe = q0 + qw + (g & ~1) + r * 8;
      float* rowp = dqb + (long long)qe * lddq + n_w * 8 + 2 * t + odd;
      const float c0 = dqa[r * 2] * a.scale, c1 = dqa[r * 2 + 1] * a.scale;
      const float x = __shfl_xor_sync(~0u, odd ? c0 : c1, 4);
      if (fullQ || qe < a.Q)       atomicAdd(rowp, odd ? x : c0);
      if (fullQ || (qe + 1) < a.Q) atomicAdd(rowp + lddq, odd ? c1 : x);
    }
    __syncthreads();
  }

  if (dqo) {
    int* lastP = reinterpret_cast<int*>(QV);
    __threadfence();
    __syncthreads();
    if (tid == 0) *lastP = (atomicAdd(cnt + bh, 1u) == (unsigned)(nkb - 1));
    __syncthreads();
    if (*lastP) {
      __threadfence();
      for (int i = tid; i < a.Q * (D / 4); i += 256) {
        const int qq = i / (D / 4), c = (i % (D / 4)) * 4;
        const float4 v = __ldcg(reinterpret_cast<const float4*>(dqb + (long long)qq * lddq + c));
        *reinterpret_cast<uint2*>(dqo + ((size_t)b * a.Q + qq) * ldqo + h * D + c) = make_uint2(bf2(v.x, v.y), bf2(v.z, v.w));
      }
    }
  }
  DKV* dkb = dk + (size_t)b * a.K * lddk + h * D;
  DKV* dvb = dv + (size_t)b * a.K * lddv + h * D;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int kk = k0 + kl0 + g + r * 8;
    if (kk >= a.K) continue;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      DKV* pk = dkb + (long long)kk * lddk + n * 8 + 2 * t;
      DKV* pv = dvb + (long long)kk * lddv + n * 8 + 2 * t;
      float xk0 = dka[n][r * 2] * a.scale, xk1 = dka[n][r * 2 + 1] * a.scale;
      float xv0 = dva[n][r * 2],           xv1 = dva[n][r * 2 + 1];
      if (accK) { xk0 += ldOut(pk); xk1 += ldOut(pk + 1); }
      if (accV) { xv0 += ldOut(pv); xv1 += ldOut(pv + 1); }
      st2(pk, xk0, xk1);
      st2(pv, xv0, xv1);
    }
  }
#endif
}

template <class DKV, int G, bool CLIP>
__global__ void __launch_bounds__(THREADS, 2)
bwdBf80RowK(Sdpa a, BiasTile bt, HSrc qs_, HSrc ks_, HSrc vs_, HSrc os_,
            const float* __restrict__ lse, const float* __restrict__ Di,
            float* __restrict__ dq, int lddq, DKV* __restrict__ dk, int lddk,
            DKV* __restrict__ dv, int lddv, bool accK, bool accV,
            uint16_t* __restrict__ dqo, int ldqo, unsigned* __restrict__ cnt) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int D = 32;
  constexpr size_t DKV_BYTES = (size_t)(G - 1) * 16384;
  constexpr size_t QV_STRIDE = 192;
  extern __shared__ __align__(16) unsigned char sm80[];
  float4*   dKV  = reinterpret_cast<float4*>(sm80);
  uint16_t* Tb   = reinterpret_cast<uint16_t*>(sm80 + DKV_BYTES);
  uint16_t* Stg  = reinterpret_cast<uint16_t*>(sm80 + DKV_BYTES + 8192);
  uint16_t* Kb   = reinterpret_cast<uint16_t*>(sm80 + DKV_BYTES + 8192 + 16384);
  float*    QV   = reinterpret_cast<float*>(sm80 + DKV_BYTES + 8192 + 16384 + 4096);

  const int nkb = (a.K + BC - 1) / BC;
  const int nbg = (a.B + G - 1) / G;
  const int kb  = blockIdx.x % nkb;
  const int bg  = (blockIdx.x / nkb) % nbg;
  const int h   = blockIdx.x / (nkb * nbg);
  const int b0  = bg * G;
  const int ng  = (a.B - b0) < G ? (a.B - b0) : G;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int k0 = kb * BC, kl0 = warp * 16;
  const uint16_t* tp = bt.p ? bt.p + h * bt.sh + k0 : nullptr;
  const size_t BHQ = (size_t)a.B * a.H * a.Q;
  const int nq = (a.Q + 63) / 64;
  const float sl2 = a.scale * LOG2E;
  const float hiC = CLIP ? 1e8f : INFINITY;

  auto stageQ  = [&](int st, int hq) { return Stg + st * 4096 + hq * 2048; };
  auto stageO  = [&](int st, int hq) { return Stg + st * 4096 + hq * 2048 + 1024; };
  auto stageSb = [&](int st, int hq) { return Stg + st * 4096 + hq * 2048; };

  auto issueQOV = [&](int st, int b, int q0) {
    loadH32Swz<32>(stageQ(st, 0), qs_, b, h, q0);
    loadH32Swz<32>(stageO(st, 0), os_, b, h, q0);
    loadH32Swz<32>(stageQ(st, 1), qs_, b, h, q0 + 32);
    loadH32Swz<32>(stageO(st, 1), os_, b, h, q0 + 32);
    const size_t bh = (size_t)b * a.H + h;
    const float* lseb = lse + bh * a.Q;
    loadQV64x3(QV + st * QV_STRIDE, lseb, lseb + BHQ, Di + bh * a.Q, q0, a.Q);
  };

  float dka[4][4], dva[4][4];
  auto zeroKV = [&]() {
#pragma unroll
    for (int n = 0; n < 4; ++n)
#pragma unroll
      for (int e = 0; e < 4; ++e) dka[n][e] = dva[n][e] = 0.f;
  };
  auto storeKV = [&](int slot) {
    float4* p = dKV + slot * 1024 + threadIdx.x;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      p[n * 128]       = make_float4(dka[n][0], dka[n][1], dka[n][2], dka[n][3]);
      p[(n + 4) * 128] = make_float4(dva[n][0], dva[n][1], dva[n][2], dva[n][3]);
    }
  };
  auto swapKV = [&](int slot) {
    float4* p = dKV + slot * 1024 + threadIdx.x;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      float4 tk = p[n * 128];
      p[n * 128] = make_float4(dka[n][0], dka[n][1], dka[n][2], dka[n][3]);
      dka[n][0] = tk.x; dka[n][1] = tk.y; dka[n][2] = tk.z; dka[n][3] = tk.w;
      float4 tv = p[(n + 4) * 128];
      p[(n + 4) * 128] = make_float4(dva[n][0], dva[n][1], dva[n][2], dva[n][3]);
      dva[n][0] = tv.x; dva[n][1] = tv.y; dva[n][2] = tv.z; dva[n][3] = tv.w;
    }
  };
  auto loadKV = [&](int slot) {
    const float4* p = dKV + slot * 1024 + threadIdx.x;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      float4 tk = p[n * 128];
      dka[n][0] = tk.x; dka[n][1] = tk.y; dka[n][2] = tk.z; dka[n][3] = tk.w;
      float4 tv = p[(n + 4) * 128];
      dva[n][0] = tv.x; dva[n][1] = tv.y; dva[n][2] = tv.z; dva[n][3] = tv.w;
    }
  };

  real* g0 = a.bias[0].grad ? a.bias[0].grad + h * a.bias[0].sh + k0 : nullptr;
  const int bsq0 = (int)a.bias[0].sq;
  const int qStart = nq > 1 ? ((bg + kb) % nq) : 0;
  auto qTileOf = [&](int it) { int q = qStart + it; return q >= nq ? q - nq : q; };

  const int q0_init = qTileOf(0) * 64;
  issueQOV(0, b0, q0_init);
  loadH32Swz<64>(Kb, ks_, b0, h, k0);
  if (tp) loadBias64Swz(Tb, tp, bt.ld, q0_init);
  cpCommit();

  int st = 0;
  uint32_t va[2][4];
  float ka0 = keyAdd(a, b0, h, k0 + kl0 + g);
  float ka1 = keyAdd(a, b0, h, k0 + kl0 + g + 8);
#pragma unroll
  for (int s = 0; s < 2; ++s) aFragS(va[s], vs_, b0, h, k0 + kl0 + g, s * 16 + 2 * t);

  for (int it = 0; it < nq; ++it) {
    const int q0 = qTileOf(it) * 64;
    const bool rev = (it & 1) != 0;
    const bool fullQ = q0 + 64 <= a.Q;
    const bool fullTile = fullQ && (k0 + BC <= a.K);

    float dnb0[4][4], dnb1[4][4];
#pragma unroll
    for (int jj = 0; jj < 4; ++jj)
#pragma unroll
      for (int e = 0; e < 4; ++e) dnb0[jj][e] = dnb1[jj][e] = 0.f;

    for (int gg = 0; gg < ng; ++gg) {
      const int row = rev ? (ng - 1 - gg) : gg;
      const int b = b0 + row;
      if (it == 0) zeroKV();

      const bool hasNext = (gg + 1 < ng) || (it + 1 < nq);
      const bool nextChangesRow = (gg + 1 < ng);
      int next_b = b, next_q0 = q0;
      if (nextChangesRow) {
        const int nrow = rev ? (ng - 1 - (gg + 1)) : (gg + 1);
        next_b = b0 + nrow;
      } else if (it + 1 < nq) {
        next_q0 = qTileOf(it + 1) * 64;
      }

      if (hasNext) {
        issueQOV(st ^ 1, next_b, next_q0);
        cpCommit();
        cpWait1();
      } else {
        cpWait0();
      }
      __syncthreads();

      uint32_t ka[2][4];
      {
        const int m = lane >> 3;
        const int kr = kl0 + (m & 1) * 8 + (lane & 7);
        const int c_bit = m >> 1;
        ldsm4(ka[0], Kb + swz32(kr, c_bit));
        ldsm4(ka[1], Kb + swz32(kr, 2 + c_bit));
      }

      const float ckL0 = ka0 * LOG2E, ckL1 = ka1 * LOG2E;
      const float loC0 = (!CLIP || ka0 == -INFINITY) ? -INFINITY : -1e8f;
      const float loC1 = (!CLIP || ka1 == -INFINITY) ? -INFINITY : -1e8f;
      const float* qv = QV + st * QV_STRIDE;

      auto runHq = [&](int hq, float (&dnbH)[4][4]) {
        const uint16_t* Qs = stageQ(st, hq);
        const uint16_t* Os = stageO(st, hq);
        float sa[4][4], dpt[4][4];
#pragma unroll
        for (int jj = 0; jj < 4; ++jj)
#pragma unroll
          for (int e = 0; e < 4; ++e) sa[jj][e] = dpt[jj][e] = 0.f;

#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          uint32_t qb4[4], ob4[4];
          const int qr = jj * 8 + (lane & 7);
          const int c8 = lane >> 3;
          ldsm4(qb4, Qs + swz32(qr, c8));
          ldsm4(ob4, Os + swz32(qr, c8));
          mma16(sa[jj],  ka[0], qb4[0], qb4[1]);
          mma16(sa[jj],  ka[1], qb4[2], qb4[3]);
          mma16(dpt[jj], va[0], ob4[0], ob4[1]);
          mma16(dpt[jj], va[1], ob4[2], ob4[3]);
        }

        uint32_t bw[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        if (tp) {
#pragma unroll
          for (int x = 0; x < 2; ++x) {
            const int m = x * 4 + (lane >> 3);
            const int br = (hq * 4 + (m >> 1)) * 8 + (lane & 7);
            const int bc8 = (kl0 >> 3) + (m & 1);
            ldT4(bw + 4 * x, Tb + swz64(br, bc8));
          }
        }

#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          const int qe = hq * 32 + jj * 8 + 2 * t;
          const float v0x = qv[3 * qe],     v0y = qv[3 * qe + 1],     v0z = qv[3 * qe + 2];
          const float v1x = qv[3 * (qe+1)], v1y = qv[3 * (qe+1) + 1], v1z = qv[3 * (qe+1) + 2];
          const float Lq0  = (fullQ || q0 + qe     < a.Q) && v0x != -INFINITY ? v0x : INFINITY;
          const float Lq1  = (fullQ || q0 + qe + 1 < a.Q) && v1x != -INFINITY ? v1x : INFINITY;
          const float Lgq0 = LOG2E * v0y, Lgq1 = LOG2E * v1y;
          const float Dq0  = v0z,         Dq1  = v1z;
          const float cq0  = !CLIP ? fmaf(Lq0, LOG2E, Lgq0) : 0.f;
          const float cq1  = !CLIP ? fmaf(Lq1, LOG2E, Lgq1) : 0.f;
#pragma unroll
          for (int hk = 0; hk < 2; ++hk) {
            const uint32_t bb = bw[jj * 2 + hk];
            const float kaH = hk ? ka1 : ka0;
            const float ckH = hk ? ckL1 : ckL0;
            const float loH = hk ? loC1 : loC0;
            const float b_0 = __uint_as_float(bb << 16);
            const float b_1 = __uint_as_float(bb & 0xffff0000u);
            float e0, e1;
            if constexpr (!CLIP) {
              e0 = (Lq0 > -1e8f) ? fmaf(sa[jj][hk * 2],     sl2, fmaf(b_0, LOG2E, ckH - cq0))
                                 : fmaf(fmaf(sa[jj][hk * 2],     a.scale, kaH + b_0) - Lq0, LOG2E, -Lgq0);
              e1 = (Lq1 > -1e8f) ? fmaf(sa[jj][hk * 2 + 1], sl2, fmaf(b_1, LOG2E, ckH - cq1))
                                 : fmaf(fmaf(sa[jj][hk * 2 + 1], a.scale, kaH + b_1) - Lq1, LOG2E, -Lgq1);
            } else {
              const float x0 = fminf(fmaxf(fmaf(sa[jj][hk * 2],     a.scale, kaH + b_0), loH), hiC);
              const float x1 = fminf(fmaxf(fmaf(sa[jj][hk * 2 + 1], a.scale, kaH + b_1), loH), hiC);
              e0 = fmaf(x0 - Lq0, LOG2E, -Lgq0);
              e1 = fmaf(x1 - Lq1, LOG2E, -Lgq1);
            }
            const float p0 = ex2(e0), p1 = ex2(e1);
            const float ds0 = p0 * (dpt[jj][hk * 2]     - Dq0);
            const float ds1 = p1 * (dpt[jj][hk * 2 + 1] - Dq1);
            sa[jj][hk * 2]      = p0;  sa[jj][hk * 2 + 1]  = p1;
            dpt[jj][hk * 2]     = ds0; dpt[jj][hk * 2 + 1] = ds1;
            dnbH[jj][hk * 2]     += ds0;
            dnbH[jj][hk * 2 + 1] += ds1;
          }
        }

#pragma unroll
        for (int u = 0; u < 2; ++u) {
          uint32_t pa[4], da[4];
          cToA(pa, sa[2 * u], sa[2 * u + 1]);
          cToA(da, dpt[2 * u], dpt[2 * u + 1]);
          const int mr = u * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
#pragma unroll
          for (int np = 0; np < 2; ++np) {
            const int c8 = np * 2 + (lane >> 4);
            uint32_t bo[4], bq[4];
            ldT4(bo, Os + swz32(mr, c8));
            ldT4(bq, Qs + swz32(mr, c8));
            mma16(dva[2 * np],     pa, bo[0], bo[1]);
            mma16(dva[2 * np + 1], pa, bo[2], bo[3]);
            mma16(dka[2 * np],     da, bq[0], bq[1]);
            mma16(dka[2 * np + 1], da, bq[2], bq[3]);
          }
        }

        __syncthreads();
        uint16_t* SbH = stageSb(st, hq);
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
          *reinterpret_cast<uint32_t*>(SbH + swz32(kl0 + g,     jj) + 2 * t) = bf2(dpt[jj][0], dpt[jj][1]);
          *reinterpret_cast<uint32_t*>(SbH + swz32(kl0 + g + 8, jj) + 2 * t) = bf2(dpt[jj][2], dpt[jj][3]);
        }
      };

      runHq(0, dnb0);
      runHq(1, dnb1);
      if (nextChangesRow) {
#pragma unroll
        for (int s = 0; s < 2; ++s) aFragS(va[s], vs_, next_b, h, k0 + kl0 + g, s * 16 + 2 * t);
        ka0 = keyAdd(a, next_b, h, k0 + kl0 + g);
        ka1 = keyAdd(a, next_b, h, k0 + kl0 + g + 8);
      }
      __syncthreads();

      const int hq_w = warp >> 1;
      const int q8_w = (warp & 1) * 2;
      const int qw   = warp * 16;
      const uint16_t* SbW = stageSb(st, hq_w);
      float dqa[4][4];
#pragma unroll
      for (int n = 0; n < 4; ++n) dqa[n][0] = dqa[n][1] = dqa[n][2] = dqa[n][3] = 0.f;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        uint32_t A[4];
        {
          const int m = lane >> 3;
          const int k = s * 16 + (m >> 1) * 8 + (lane & 7);
          ldT4(A, SbW + swz32(k, q8_w + (m & 1)));
        }
        const int kr = s * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t bk[4];
          ldT4(bk, Kb + swz32(kr, np * 2 + (lane >> 4)));
          mma16(dqa[2 * np],     A, bk[0], bk[1]);
          mma16(dqa[2 * np + 1], A, bk[2], bk[3]);
        }
      }

      __syncthreads();
      if (nextChangesRow) {
        loadH32Swz<64>(Kb, ks_, next_b, h, k0);
        cpCommit();
      } else if (it + 1 < nq && tp) {
        loadBias64Swz(Tb, tp, bt.ld, next_q0);
        cpCommit();
      }

      float* dqb = dq + (size_t)b * a.Q * lddq + h * D;
      const int odd = g & 1;
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const int qe = q0 + qw + (g & ~1) + r * 8;
        float* rowp = dqb + (long long)qe * lddq + 2 * t + odd;
        const bool in0 = fullQ || qe < a.Q;
        const bool in1 = fullQ || (qe + 1 < a.Q);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
          const float c0 = dqa[n][r * 2] * a.scale, c1 = dqa[n][r * 2 + 1] * a.scale;
          const float x = __shfl_xor_sync(~0u, odd ? c0 : c1, 4);
          if (in0) atomicAdd(rowp + n * 8, odd ? x : c0);
          if (in1) atomicAdd(rowp + lddq + n * 8, odd ? c1 : x);
        }
      }

      if (nextChangesRow) {
        const int slot = rev ? (ng - 2 - gg) : gg;
        if (it == 0) storeKV(slot);
        else swapKV(slot);
      }
      st ^= 1;
    }

    if (g0) {
      auto flushDnb = [&](int hq, const float (&dnbH)[4][4]) {
        const int qb = q0 + hq * 32 + 2 * t;
        const int base = qb * bsq0 + kl0 + g;
        if (fullTile) {
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const int o0 = base + jj * 8 * bsq0;
            atomicAdd(g0 + o0,            dnbH[jj][0]);
            atomicAdd(g0 + o0 + bsq0,     dnbH[jj][1]);
            atomicAdd(g0 + o0 + 8,        dnbH[jj][2]);
            atomicAdd(g0 + o0 + bsq0 + 8, dnbH[jj][3]);
          }
        } else {
#pragma unroll
          for (int jj = 0; jj < 4; ++jj)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int qo = jj * 8 + (e & 1), ko = (e >> 1) * 8;
              if (qb + qo < a.Q && k0 + kl0 + g + ko < a.K)
                atomicAdd(g0 + base + qo * bsq0 + ko, dnbH[jj][e]);
            }
        }
      };
      flushDnb(0, dnb0);
      flushDnb(1, dnb1);
    }
  }

  if (dqo) {
    int* lastP = reinterpret_cast<int*>(QV + 380);
    __threadfence();
    __syncthreads();
    for (int r = 0; r < ng; ++r) {
      const int b = b0 + r;
      const size_t bh = (size_t)b * a.H + h;
      if (threadIdx.x == 0) *lastP = (atomicAdd(cnt + bh, 1u) == (unsigned)(nkb - 1));
      __syncthreads();
      if (*lastP) {
        __threadfence();
        const float* dqb = dq + (size_t)b * a.Q * lddq + h * D;
        for (int i = threadIdx.x; i < a.Q * (D / 4); i += THREADS) {
          const int qq = i / (D / 4), c = (i % (D / 4)) * 4;
          const float4 v = __ldcg(reinterpret_cast<const float4*>(dqb + (long long)qq * lddq + c));
          *reinterpret_cast<uint2*>(dqo + ((size_t)b * a.Q + qq) * ldqo + h * D + c) = make_uint2(bf2(v.x, v.y), bf2(v.z, v.w));
        }
      }
      __syncthreads();
    }
  }

  auto writeRowKV = [&](int b) {
    DKV* dkb = dk + (size_t)b * a.K * lddk + h * D;
    DKV* dvb = dv + (size_t)b * a.K * lddv + h * D;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int kk = k0 + kl0 + g + r * 8;
      if (kk >= a.K) continue;
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        DKV* pk = dkb + (long long)kk * lddk + n * 8 + 2 * t;
        DKV* pv = dvb + (long long)kk * lddv + n * 8 + 2 * t;
        float xk0 = dka[n][r * 2] * a.scale, xk1 = dka[n][r * 2 + 1] * a.scale;
        float xv0 = dva[n][r * 2],           xv1 = dva[n][r * 2 + 1];
        if (accK) { xk0 += ldOut(pk); xk1 += ldOut(pk + 1); }
        if (accV) { xv0 += ldOut(pv); xv1 += ldOut(pv + 1); }
        st2(pk, xk0, xk1);
        st2(pv, xv0, xv1);
      }
    }
  };

  const bool nqOdd = (nq & 1) != 0;
  const int regRow = nqOdd ? (ng - 1) : 0;
  writeRowKV(b0 + regRow);
  for (int s = 0; s < ng - 1; ++s) {
    loadKV(s);
    const int row = nqOdd ? s : (s + 1);
    writeRowKV(b0 + row);
  }
#endif
}

template <class DKV, bool CLIP>
__global__ void __launch_bounds__(THREADS, 3)
bwdBf80SingleK(Sdpa a, BiasTile bt, HSrc qs_, HSrc ks_, HSrc vs_, HSrc os_,
               const float* __restrict__ lse, const float* __restrict__ Di,
               float* __restrict__ dq, int lddq, DKV* __restrict__ dk, int lddk,
               DKV* __restrict__ dv, int lddv, bool accK, bool accV,
               uint16_t* __restrict__ dqo, int ldqo, unsigned* __restrict__ cnt) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int D = 32;
  constexpr size_t QV_STRIDE = 192;
  extern __shared__ __align__(16) unsigned char sm80[];
  uint16_t* Kb  = reinterpret_cast<uint16_t*>(sm80);
  uint16_t* Stg = reinterpret_cast<uint16_t*>(sm80 + 4096);
  uint16_t* Tb  = reinterpret_cast<uint16_t*>(sm80 + 4096 + 16384);
  float*    QV  = reinterpret_cast<float*>(sm80 + 4096 + 16384 + 16384);

  const int nkb = (a.K + BC - 1) / BC;
  const int kb  = blockIdx.x % nkb;
  const int b   = (blockIdx.x / nkb) % a.B;
  const int h   = blockIdx.x / (nkb * a.B);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int k0 = kb * BC, kl0 = warp * 16;
  const size_t bh = (size_t)b * a.H + h;
  const uint16_t* tp = bt.p ? bt.p + b * bt.sb + h * bt.sh + k0 : nullptr;
  const float* lseb = lse + bh * a.Q;
  const float* lgb  = lseb + (size_t)a.B * a.H * a.Q;
  const float* Dib  = Di + bh * a.Q;
  const int nq = (a.Q + 63) / 64;

  auto stageQ  = [&](int st, int hq) { return Stg + st * 4096 + hq * 2048; };
  auto stageO  = [&](int st, int hq) { return Stg + st * 4096 + hq * 2048 + 1024; };
  auto stageSb = [&](int st, int hq) { return Stg + st * 4096 + hq * 2048; };

  const int qStart = nq > 1 ? ((b + kb) % nq) : 0;
  auto qTileOf = [&](int it) { int q = qStart + it; return q >= nq ? q - nq : q; };

  loadH32Swz<64>(Kb, ks_, b, h, k0);
  auto issue = [&](int st, int q0) {
    loadH32Swz<32>(stageQ(st, 0), qs_, b, h, q0);
    loadH32Swz<32>(stageO(st, 0), os_, b, h, q0);
    loadH32Swz<32>(stageQ(st, 1), qs_, b, h, q0 + 32);
    loadH32Swz<32>(stageO(st, 1), os_, b, h, q0 + 32);
    if (tp) loadBias64Swz(Tb + st * 4096, tp, bt.ld, q0);
    loadQV64x3(QV + st * QV_STRIDE, lseb, lgb, Dib, q0, a.Q);
  };
  issue(0, qTileOf(0) * 64);
  cpCommit();

  const float ka0 = keyAdd(a, b, h, k0 + kl0 + g);
  const float ka1 = keyAdd(a, b, h, k0 + kl0 + g + 8);

  uint32_t ka[2][4], va[2][4];
#pragma unroll
  for (int s = 0; s < 2; ++s) {
    aFragS(ka[s], ks_, b, h, k0 + kl0 + g, s * 16 + 2 * t);
    aFragS(va[s], vs_, b, h, k0 + kl0 + g, s * 16 + 2 * t);
  }
  float dka[4][4], dva[4][4];
#pragma unroll
  for (int n = 0; n < 4; ++n)
#pragma unroll
    for (int e = 0; e < 4; ++e) dka[n][e] = dva[n][e] = 0.f;

  float* dqb = dq + (size_t)b * a.Q * lddq + h * D;
  real* g0 = a.bias[0].grad ? a.bias[0].grad + a.bias[0].off(b) + h * a.bias[0].sh + k0 : nullptr;
  const int bsq0 = (int)a.bias[0].sq;

  for (int it = 0; it < nq; ++it) {
    const int st = it & 1, q0 = qTileOf(it) * 64;
    if (it + 1 < nq) issue(st ^ 1, qTileOf(it + 1) * 64);
    cpCommit();
    cpWait1();
    __syncthreads();

    const bool fullQ = q0 + 64 <= a.Q;
    const bool fullTile = fullQ && (k0 + BC <= a.K);
    const uint16_t* T = Tb + st * 4096;
    const float* qv = QV + st * QV_STRIDE;

#pragma unroll 1
    for (int hq = 0; hq < 2; ++hq) {
      const uint16_t* Qs = stageQ(st, hq);
      const uint16_t* Os = stageO(st, hq);
      float sa[4][4], dpt[4][4];
#pragma unroll
      for (int jj = 0; jj < 4; ++jj)
#pragma unroll
        for (int e = 0; e < 4; ++e) sa[jj][e] = dpt[jj][e] = 0.f;

#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        uint32_t qb4[4], ob4[4];
        const int qr = jj * 8 + (lane & 7);
        const int c8 = lane >> 3;
        ldsm4(qb4, Qs + swz32(qr, c8));
        ldsm4(ob4, Os + swz32(qr, c8));
        mma16(sa[jj],  ka[0], qb4[0], qb4[1]);
        mma16(sa[jj],  ka[1], qb4[2], qb4[3]);
        mma16(dpt[jj], va[0], ob4[0], ob4[1]);
        mma16(dpt[jj], va[1], ob4[2], ob4[3]);
      }

#pragma unroll
      for (int u = 0; u < 2; ++u) {
        float sa2[2][4], dp2[2][4];
#pragma unroll
        for (int k = 0; k < 2; ++k)
#pragma unroll
          for (int e = 0; e < 4; ++e) { sa2[k][e] = sa[u * 2 + k][e]; dp2[k][e] = dpt[u * 2 + k][e]; }
        computePAndDS16_80<CLIP>(sa2, dp2, T, tp != nullptr, kl0, qv, hq, u, q0, a.Q, fullQ, lane, t, a.scale, ka0, ka1);
#pragma unroll
        for (int k = 0; k < 2; ++k)
#pragma unroll
          for (int e = 0; e < 4; ++e) { sa[u * 2 + k][e] = sa2[k][e]; dpt[u * 2 + k][e] = dp2[k][e]; }
      }

      if (g0) {
        const int qb = q0 + hq * 32 + 2 * t;
        const int base = qb * bsq0 + kl0 + g;
        if (fullTile) {
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) {
            const int o0 = base + jj * 8 * bsq0;
            atomicAdd(g0 + o0,            dpt[jj][0]);
            atomicAdd(g0 + o0 + bsq0,     dpt[jj][1]);
            atomicAdd(g0 + o0 + 8,        dpt[jj][2]);
            atomicAdd(g0 + o0 + bsq0 + 8, dpt[jj][3]);
          }
        } else {
#pragma unroll
          for (int jj = 0; jj < 4; ++jj)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const int qo = jj * 8 + (e & 1), ko = (e >> 1) * 8;
              if (qb + qo < a.Q && k0 + kl0 + g + ko < a.K)
                atomicAdd(g0 + base + qo * bsq0 + ko, dpt[jj][e]);
            }
        }
      }

#pragma unroll
      for (int u = 0; u < 2; ++u) {
        uint32_t pa[4], da[4];
        cToA(pa, sa[2 * u], sa[2 * u + 1]);
        cToA(da, dpt[2 * u], dpt[2 * u + 1]);
        const int mr = u * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          const int c8 = np * 2 + (lane >> 4);
          uint32_t bo[4], bq[4];
          ldT4(bo, Os + swz32(mr, c8));
          ldT4(bq, Qs + swz32(mr, c8));
          mma16(dva[2 * np],     pa, bo[0], bo[1]);
          mma16(dva[2 * np + 1], pa, bo[2], bo[3]);
          mma16(dka[2 * np],     da, bq[0], bq[1]);
          mma16(dka[2 * np + 1], da, bq[2], bq[3]);
        }
      }

      __syncthreads();
      uint16_t* SbH = stageSb(st, hq);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) {
        *reinterpret_cast<uint32_t*>(SbH + swz32(kl0 + g,     jj) + 2 * t) = bf2(dpt[jj][0], dpt[jj][1]);
        *reinterpret_cast<uint32_t*>(SbH + swz32(kl0 + g + 8, jj) + 2 * t) = bf2(dpt[jj][2], dpt[jj][3]);
      }
    }
    __syncthreads();

    const int hq_w = warp >> 1;
    const int q8_w = (warp & 1) * 2;
    const int qw   = warp * 16;
    const uint16_t* SbW = stageSb(st, hq_w);
    float dqa[4][4];
#pragma unroll
    for (int n = 0; n < 4; ++n) dqa[n][0] = dqa[n][1] = dqa[n][2] = dqa[n][3] = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      uint32_t A[4];
      {
        const int m = lane >> 3;
        const int k = s * 16 + (m >> 1) * 8 + (lane & 7);
        ldT4(A, SbW + swz32(k, q8_w + (m & 1)));
      }
      const int kr = s * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
#pragma unroll
      for (int np = 0; np < 2; ++np) {
        uint32_t bk[4];
        ldT4(bk, Kb + swz32(kr, np * 2 + (lane >> 4)));
        mma16(dqa[2 * np],     A, bk[0], bk[1]);
        mma16(dqa[2 * np + 1], A, bk[2], bk[3]);
      }
    }
    const int odd = g & 1;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int qe = q0 + qw + (g & ~1) + r * 8;
      float* rowp = dqb + (long long)qe * lddq + 2 * t + odd;
      const bool in0 = fullQ || qe < a.Q;
      const bool in1 = fullQ || (qe + 1 < a.Q);
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        const float c0 = dqa[n][r * 2] * a.scale, c1 = dqa[n][r * 2 + 1] * a.scale;
        const float x = __shfl_xor_sync(~0u, odd ? c0 : c1, 4);
        if (in0) atomicAdd(rowp + n * 8, odd ? x : c0);
        if (in1) atomicAdd(rowp + lddq + n * 8, odd ? c1 : x);
      }
    }
    __syncthreads();
  }

  if (dqo) {
    int* lastP = reinterpret_cast<int*>(QV + 380);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) *lastP = (atomicAdd(cnt + bh, 1u) == (unsigned)(nkb - 1));
    __syncthreads();
    if (*lastP) {
      __threadfence();
      for (int i = threadIdx.x; i < a.Q * (D / 4); i += THREADS) {
        const int qq = i / (D / 4), c = (i % (D / 4)) * 4;
        const float4 v = __ldcg(reinterpret_cast<const float4*>(dqb + (long long)qq * lddq + c));
        *reinterpret_cast<uint2*>(dqo + ((size_t)b * a.Q + qq) * ldqo + h * D + c) = make_uint2(bf2(v.x, v.y), bf2(v.z, v.w));
      }
    }
  }
  DKV* dkb = dk + (size_t)b * a.K * lddk + h * D;
  DKV* dvb = dv + (size_t)b * a.K * lddv + h * D;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int kk = k0 + kl0 + g + r * 8;
    if (kk >= a.K) continue;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      DKV* pk = dkb + (long long)kk * lddk + n * 8 + 2 * t;
      DKV* pv = dvb + (long long)kk * lddv + n * 8 + 2 * t;
      float xk0 = dka[n][r * 2] * a.scale, xk1 = dka[n][r * 2 + 1] * a.scale;
      float xv0 = dva[n][r * 2],           xv1 = dva[n][r * 2 + 1];
      if (accK) { xk0 += ldOut(pk); xk1 += ldOut(pk + 1); }
      if (accV) { xv0 += ldOut(pv); xv1 += ldOut(pv + 1); }
      st2(pk, xk0, xk1);
      st2(pv, xv0, xv1);
    }
  }
#endif
}

// Upgraded gridFwdBf80K<WQ>: uses standard unscaled biasBf (multiplied by LOG2E in FP32, matching bwdBf80* and
// backwardBf), dynamic kaZero fast path, NaN-safe alpha==1 rescale skip, and 4-stage software-pipelined EX2 (SFU)
// interleaved with PV HMMA (Tensor Core).
template <int WQ>
__global__ void __launch_bounds__(32 * WQ, 512 / (32 * WQ))
gridFwdBf80K(Sdpa a, BiasTile bt, HSrc qs_, HSrc ks_, HSrc vs_,
             __nv_bfloat16* __restrict__ o, int ldo, float* __restrict__ lse,
             __nv_bfloat16* __restrict__ gate, int ldg,
             __nv_bfloat16* __restrict__ og, int ldog,
             const float* __restrict__ ka2, int kpad) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int D = 32, GQ = 16 * WQ, NT = 32 * WQ;
  constexpr size_t STAGE = 4096 + 4096 + (size_t)GQ * 64 * 2 + 256;
  extern __shared__ __align__(16) unsigned char gsm[];
  auto Ks  = [&](int st) { return reinterpret_cast<uint16_t*>(gsm + st * STAGE); };
  auto Vs  = [&](int st) { return reinterpret_cast<uint16_t*>(gsm + st * STAGE + 4096); };
  auto Ts  = [&](int st) { return reinterpret_cast<uint16_t*>(gsm + st * STAGE + 8192); };
  auto KAs = [&](int st) { return reinterpret_cast<float*>(gsm + st * STAGE + 8192 + (size_t)GQ * 64 * 2); };

  const int nqb = (a.Q + GQ - 1) / GQ;
  const int qb  = blockIdx.x % nqb;
  const int b   = (blockIdx.x / nqb) % a.B;
  const int h   = blockIdx.x / (nqb * a.B);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int q0 = qb * GQ, qw = q0 + warp * 16;
  const float sl2 = (float)a.scale * LOG2E;
  const uint16_t* tp = bt.p ? bt.p + h * bt.sh + (size_t)q0 * bt.ld : nullptr;

  constexpr int KC = 256 / NT;
  const uint16_t *kp[KC], *vp[KC];
#pragma unroll
  for (int j = 0; j < KC; ++j) {
    const int i = threadIdx.x + j * NT;
    const int r = i >> 2, c8 = i & 3;
    kp[j] = hrow(ks_, b, h, r) + (c8 << 3);
    vp[j] = hrow(vs_, b, h, r) + (c8 << 3);
  }
  const int b_r0 = threadIdx.x >> 3, b_c8 = threadIdx.x & 7;
  const uint16_t* bsrc = tp ? tp + (size_t)b_r0 * bt.ld + (b_c8 << 3) : nullptr;
  const float* kasrc = ka2 + (size_t)b * kpad + (threadIdx.x & 15) * 4;

  auto issue = [&](int st, int k0) {
    uint16_t* K = Ks(st);
    uint16_t* V = Vs(st);
#pragma unroll
    for (int j = 0; j < KC; ++j) {
      const int i = threadIdx.x + j * NT;
      const int r = i >> 2, c8 = i & 3;
      const int off = swz32(r, c8);
      const bool on = k0 + r < a.K;  // K and V can have different physical padding.
      cp16(K + off, on ? kp[j] + (long long)k0 * ks_.sN : ks_.p, on);
      cp16(V + off, on ? vp[j] + (long long)k0 * vs_.sN : vs_.p, on);
    }
    if (tp) {
      uint16_t* T = Ts(st);
      constexpr int RSTEP = NT / 8;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int r = b_r0 + j * RSTEP;
        const bool on = q0 + r < a.Q;
        cp16(T + swz64(r, b_c8), on ? bsrc + (size_t)(j * RSTEP) * bt.ld + k0 : bt.p, on);
      }
    }
    if (threadIdx.x < 16) cp16(KAs(st) + threadIdx.x * 4, kasrc + k0, true);
  };

  issue(0, 0);
  cpCommit();

  uint32_t qa[2][4];
#pragma unroll
  for (int s = 0; s < 2; ++s) aFragS(qa[s], qs_, b, h, qw + g, s * 16 + 2 * t);
  float oacc[4][4];
#pragma unroll
  for (int n = 0; n < 4; ++n) oacc[n][0] = oacc[n][1] = oacc[n][2] = oacc[n][3] = 0.f;
  float mx[2] = {-INFINITY, -INFINITY}, sum[2] = {0.f, 0.f};

  const int nk = (a.K + BC - 1) / BC;
  for (int it = 0; it < nk; ++it) {
    const int st = it & 1, k0 = it * BC;
    if (it + 1 < nk) issue(st ^ 1, k0 + BC);
    cpCommit();
    cpWait1();
    __syncthreads();
    const uint16_t *K = Ks(st), *V = Vs(st), *T = Ts(st);
    const float* ka = KAs(st);

    bool kaZero = false;
    if (k0 + BC <= a.K) {
      const float2 kv2 = *reinterpret_cast<const float2*>(ka + lane * 2);
      const bool nz = (__float_as_uint(kv2.x) | __float_as_uint(kv2.y)) != 0u;
      kaZero = (__ballot_sync(~0u, nz) == 0u);
    }

    float sacc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) sacc[j][0] = sacc[j][1] = sacc[j][2] = sacc[j][3] = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      uint32_t kb4[4];
      ldsm4(kb4, K + swz32(j * 8 + (lane & 7), lane >> 3));
      mma16(sacc[j], qa[0], kb4[0], kb4[1]);
      mma16(sacc[j], qa[1], kb4[2], kb4[3]);
    }

    float rmax[2] = {-INFINITY, -INFINITY};
    const int tr = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int tc_hi = lane >> 4;
    if (kaZero) {
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        uint32_t r4[4] = {0u, 0u, 0u, 0u};
        if (tp) ldsm4(r4, T + swz64(tr, j + tc_hi));
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const uint32_t w = r4[jj * 2 + (e >> 1)];
            const float bias = __uint_as_float((e & 1) ? (w & 0xffff0000u) : (w << 16));
            const float x = fmaf(sacc[j + jj][e], sl2, bias * LOG2E);
            sacc[j + jj][e] = x;
            rmax[e >> 1] = fmaxf(rmax[e >> 1], x);
          }
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 8; j += 2) {
        uint32_t r4[4] = {0u, 0u, 0u, 0u};
        if (tp) ldsm4(r4, T + swz64(tr, j + tc_hi));
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const float2 kk = *reinterpret_cast<const float2*>(ka + (j + jj) * 8 + 2 * t);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const uint32_t w = r4[jj * 2 + (e >> 1)];
            const float bias = __uint_as_float((e & 1) ? (w & 0xffff0000u) : (w << 16));
            const float x = fmaf(sacc[j + jj][e], sl2, fmaf(bias, LOG2E, (e & 1) ? kk.y : kk.x));
            sacc[j + jj][e] = x;
            rmax[e >> 1] = fmaxf(rmax[e >> 1], x);
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(~0u, rmax[r], 1));
      rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(~0u, rmax[r], 2));
    }
    float nm[2];
    if (__any_sync(~0u, !(rmax[0] <= mx[0]) || !(rmax[1] <= mx[1]))) {
      float alpha[2];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float m = fmaxf(mx[r], rmax[r]);
        alpha[r] = (m == -INFINITY || m == mx[r]) ? 1.f : ex2(mx[r] - m);
        mx[r] = m;
        nm[r] = m == -INFINITY ? 0.f : m;
        sum[r] *= alpha[r];
      }
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        oacc[n][0] *= alpha[0]; oacc[n][1] *= alpha[0]; oacc[n][2] *= alpha[1]; oacc[n][3] *= alpha[1];
      }
    } else {
      nm[0] = mx[0] == -INFINITY ? 0.f : mx[0];
      nm[1] = mx[1] == -INFINITY ? 0.f : mx[1];
    }

    float rs[2] = {0.f, 0.f};
    auto makePa = [&](uint32_t (&pa)[4], int u) {
      float p0[4], p1[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        p0[e] = ex2(sacc[2 * u][e]     - nm[e >> 1]);
        p1[e] = ex2(sacc[2 * u + 1][e] - nm[e >> 1]);
        rs[e >> 1] += p0[e] + p1[e];
      }
      cToA(pa, p0, p1);
    };
    uint32_t paCur[4], paNxt[4];
    makePa(paCur, 0);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int vr = u * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
      uint32_t bv0[4], bv1[4];
      ldT4(bv0, V + swz32(vr, lane >> 4));
      ldT4(bv1, V + swz32(vr, 2 + (lane >> 4)));
      mma16(oacc[0], paCur, bv0[0], bv0[1]);
      mma16(oacc[1], paCur, bv0[2], bv0[3]);
      if (u + 1 < 4) makePa(paNxt, u + 1);
      mma16(oacc[2], paCur, bv1[0], bv1[1]);
      mma16(oacc[3], paCur, bv1[2], bv1[3]);
      if (u + 1 < 4) { paCur[0] = paNxt[0]; paCur[1] = paNxt[1]; paCur[2] = paNxt[2]; paCur[3] = paNxt[3]; }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      rs[r] += __shfl_xor_sync(~0u, rs[r], 1);
      rs[r] += __shfl_xor_sync(~0u, rs[r], 2);
      sum[r] += rs[r];
    }
    __syncthreads();
  }

  const size_t bh = (size_t)b * a.H + h, N = (size_t)a.B * a.H * a.Q;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int qq = qw + g + r * 8;
    if (qq >= a.Q) continue;
    const bool nz = (sum[r] != 0.f);
    const float inv = nz ? 1.f / sum[r] : 0.f;
    const size_t row = (size_t)b * a.Q + qq;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int c = h * D + n * 8 + 2 * t;
      const uint32_t ow = bf2(oacc[n][r * 2] * inv, oacc[n][r * 2 + 1] * inv);
      *reinterpret_cast<uint32_t*>(o + row * ldo + c) = ow;
      if (gate) {
        uint32_t* gp = reinterpret_cast<uint32_t*>(gate + row * ldg + c);
        const uint32_t gw = *gp;
        const float s0 = __bfloat162float(__float2bfloat16(1.f / (1.f + __expf(-__uint_as_float(gw << 16))))),
                    s1 = __bfloat162float(__float2bfloat16(1.f / (1.f + __expf(-__uint_as_float(gw & 0xffff0000u)))));
        *gp = bf2(s0, s1);
        *reinterpret_cast<uint32_t*>(og + row * ldog + c) = bf2(__uint_as_float(ow << 16) * s0, __uint_as_float(ow & 0xffff0000u) * s1);
      }
    }
    if (t == 0) {
      const size_t i = bh * a.Q + qq;
      lse[i] = nz ? (isnan(sum[r]) ? sum[r] : mx[r] / LOG2E) : -INFINITY;
      lse[N + i] = nz ? logf(sum[r]) : 0.f;
    }
  }
#endif
}

template <class OT, int WQ, bool CLIP>
__global__ void __launch_bounds__(32 * WQ, 512 / (32 * WQ))
fwdBf80K(Sdpa a, BiasTile bt, HSrc qs_, HSrc ks_, HSrc vs_, OT* __restrict__ o, int ldo, float* __restrict__ lse) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int D = 32, GQ = 16 * WQ, NT = 32 * WQ;
  constexpr size_t STAGE = 4096 + 4096 + (size_t)GQ * 64 * 2 + 256;
  extern __shared__ __align__(16) unsigned char gsm[];
  auto Ks  = [&](int st) { return reinterpret_cast<uint16_t*>(gsm + st * STAGE); };
  auto Vs  = [&](int st) { return reinterpret_cast<uint16_t*>(gsm + st * STAGE + 4096); };
  auto Ts  = [&](int st) { return reinterpret_cast<uint16_t*>(gsm + st * STAGE + 8192); };
  auto KAs = [&](int st) { return reinterpret_cast<float*>(gsm + st * STAGE + 8192 + (size_t)GQ * 64 * 2); };

  const int nqb = (a.Q + GQ - 1) / GQ;
  const int qb  = blockIdx.x % nqb;
  const int b   = (blockIdx.x / nqb) % a.B;
  const int h   = blockIdx.x / (nqb * a.B);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int q0 = qb * GQ, qw = q0 + warp * 16;
  const float sl2 = (float)a.scale * LOG2E;
  const float hiC = CLIP ? 1e8f : INFINITY;
  const uint16_t* tp = bt.p ? bt.p + b * bt.sb + h * bt.sh + (size_t)q0 * bt.ld : nullptr;

  constexpr int KC = 256 / NT;
  const uint16_t *kp[KC], *vp[KC];
#pragma unroll
  for (int j = 0; j < KC; ++j) {
    const int i = threadIdx.x + j * NT;
    const int r = i >> 2, c8 = i & 3;
    kp[j] = hrow(ks_, b, h, r) + (c8 << 3);
    vp[j] = hrow(vs_, b, h, r) + (c8 << 3);
  }
  const int b_r0 = threadIdx.x >> 3, b_c8 = threadIdx.x & 7;
  const uint16_t* bsrc = tp ? tp + (size_t)b_r0 * bt.ld + (b_c8 << 3) : nullptr;

  auto issue = [&](int st, int k0) {
    uint16_t* K = Ks(st);
    uint16_t* V = Vs(st);
#pragma unroll
    for (int j = 0; j < KC; ++j) {
      const int i = threadIdx.x + j * NT;
      const int r = i >> 2, c8 = i & 3;
      const int off = swz32(r, c8);
      const bool on = k0 + r < a.K;  // K and V can have different physical padding.
      cp16(K + off, on ? kp[j] + (long long)k0 * ks_.sN : ks_.p, on);
      cp16(V + off, on ? vp[j] + (long long)k0 * vs_.sN : vs_.p, on);
    }
    if (tp) {
      uint16_t* T = Ts(st);
      constexpr int RSTEP = NT / 8;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int r = b_r0 + j * RSTEP;
        const bool on = q0 + r < a.Q;
        cp16(T + swz64(r, b_c8), on ? bsrc + (size_t)(j * RSTEP) * bt.ld + k0 : bt.p, on);
      }
    }
  };
  issue(0, 0);
  cpCommit();
  if (threadIdx.x < 64) {
    const float ka = keyAdd(a, b, h, threadIdx.x);
    KAs(0)[threadIdx.x] = CLIP ? ka : ka * LOG2E;
  }

  uint32_t qa[2][4];
#pragma unroll
  for (int s = 0; s < 2; ++s) aFragS(qa[s], qs_, b, h, qw + g, s * 16 + 2 * t);
  float oacc[4][4];
#pragma unroll
  for (int n = 0; n < 4; ++n) oacc[n][0] = oacc[n][1] = oacc[n][2] = oacc[n][3] = 0.f;
  float mx[2] = {-INFINITY, -INFINITY}, sum[2] = {0.f, 0.f};

  const int nk = (a.K + BC - 1) / BC;
  for (int it = 0; it < nk; ++it) {
    const int st = it & 1, k0 = it * BC;
    float nka = 0.f;
    if (it + 1 < nk) {
      issue(st ^ 1, k0 + BC);
      if (threadIdx.x < 64) {
        const float ka = keyAdd(a, b, h, k0 + BC + threadIdx.x);
        nka = CLIP ? ka : ka * LOG2E;
      }
    }
    cpCommit();
    cpWait1();
    __syncthreads();
    const uint16_t *K = Ks(st), *V = Vs(st), *T = Ts(st);
    const float* ka = KAs(st);

    float sacc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) sacc[j][0] = sacc[j][1] = sacc[j][2] = sacc[j][3] = 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      uint32_t kb4[4];
      ldsm4(kb4, K + swz32(j * 8 + (lane & 7), lane >> 3));
      mma16(sacc[j], qa[0], kb4[0], kb4[1]);
      mma16(sacc[j], qa[1], kb4[2], kb4[3]);
    }

    float rmax[2] = {-INFINITY, -INFINITY};
    const int tr = warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int tc_hi = lane >> 4;
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      uint32_t r4[4] = {0u, 0u, 0u, 0u};
      if (tp) ldsm4(r4, T + swz64(tr, j + tc_hi));
#pragma unroll
      for (int jj = 0; jj < 2; ++jj) {
        const float2 kk = *reinterpret_cast<const float2*>(ka + (j + jj) * 8 + 2 * t);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const uint32_t w = r4[jj * 2 + (e >> 1)];
          const float bias = __uint_as_float((e & 1) ? (w & 0xffff0000u) : (w << 16));
          const float kv = (e & 1) ? kk.y : kk.x;
          float x;
          if constexpr (CLIP) {
            if (kv == -INFINITY) x = -INFINITY;
            else x = fminf(fmaxf(fmaf(sacc[j + jj][e], a.scale, kv + bias), -1e8f), hiC) * LOG2E;
          } else {
            x = fmaf(sacc[j + jj][e], sl2, fmaf(bias, LOG2E, kv));
          }
          sacc[j + jj][e] = x;
          rmax[e >> 1] = fmaxf(rmax[e >> 1], x);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(~0u, rmax[r], 1));
      rmax[r] = fmaxf(rmax[r], __shfl_xor_sync(~0u, rmax[r], 2));
    }
    float nm[2];
    if (__any_sync(~0u, !(rmax[0] <= mx[0]) || !(rmax[1] <= mx[1]))) {
      float alpha[2];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float m = fmaxf(mx[r], rmax[r]);
        alpha[r] = (m == -INFINITY || m == mx[r]) ? 1.f : ex2(mx[r] - m);
        mx[r] = m;
        nm[r] = m == -INFINITY ? 0.f : m;
        sum[r] *= alpha[r];
      }
#pragma unroll
      for (int n = 0; n < 4; ++n) {
        oacc[n][0] *= alpha[0]; oacc[n][1] *= alpha[0]; oacc[n][2] *= alpha[1]; oacc[n][3] *= alpha[1];
      }
    } else {
      nm[0] = mx[0] == -INFINITY ? 0.f : mx[0];
      nm[1] = mx[1] == -INFINITY ? 0.f : mx[1];
    }

    float rs[2] = {0.f, 0.f};
    auto makePa = [&](uint32_t (&pa)[4], int u) {
      float p0[4], p1[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        p0[e] = ex2(sacc[2 * u][e]     - nm[e >> 1]);
        p1[e] = ex2(sacc[2 * u + 1][e] - nm[e >> 1]);
        rs[e >> 1] += p0[e] + p1[e];
      }
      cToA(pa, p0, p1);
    };
    uint32_t paCur[4], paNxt[4];
    makePa(paCur, 0);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int vr = u * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
      uint32_t bv0[4], bv1[4];
      ldT4(bv0, V + swz32(vr, lane >> 4));
      ldT4(bv1, V + swz32(vr, 2 + (lane >> 4)));
      mma16(oacc[0], paCur, bv0[0], bv0[1]);
      mma16(oacc[1], paCur, bv0[2], bv0[3]);
      if (u + 1 < 4) makePa(paNxt, u + 1);
      mma16(oacc[2], paCur, bv1[0], bv1[1]);
      mma16(oacc[3], paCur, bv1[2], bv1[3]);
      if (u + 1 < 4) { paCur[0] = paNxt[0]; paCur[1] = paNxt[1]; paCur[2] = paNxt[2]; paCur[3] = paNxt[3]; }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      rs[r] += __shfl_xor_sync(~0u, rs[r], 1);
      rs[r] += __shfl_xor_sync(~0u, rs[r], 2);
      sum[r] += rs[r];
    }
    if (it + 1 < nk && threadIdx.x < 64) KAs(st ^ 1)[threadIdx.x] = nka;
    __syncthreads();
  }

  OT* ob = o + (size_t)b * a.Q * ldo + h * D;
  const size_t bh = (size_t)b * a.H + h, N = (size_t)a.B * a.H * a.Q;
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int qq = qw + g + r * 8;
    if (qq >= a.Q) continue;
    const bool nz = (sum[r] != 0.f);
    const float inv = nz ? 1.f / sum[r] : 0.f;
#pragma unroll
    for (int n = 0; n < 4; ++n)
      st2(ob + (long long)qq * ldo + n * 8 + 2 * t, oacc[n][r * 2] * inv, oacc[n][r * 2 + 1] * inv);
    if (t == 0) {
      const size_t i = bh * a.Q + qq;
      lse[i] = nz ? (isnan(sum[r]) ? sum[r] : mx[r] / LOG2E) : -INFINITY;
      lse[N + i] = nz ? logf(sum[r]) : 0.f;
    }
  }
#endif
}

inline bool flash80DeviceOk(int dev, const void* fn, size_t minOptin) {
  int major = 0, minor = 0, optin = 0;
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  const int cc = major * 10 + minor;
#ifndef LF_GRAD_FLASH80_MAX_CC
#define LF_GRAD_FLASH80_MAX_CC 89
#endif
  constexpr int maxCc = LF_GRAD_FLASH80_MAX_CC;
  if (cc < 80 || cc >= maxCc || (size_t)optin < minOptin) return false;
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, fn) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return fa.ptxVersion >= 80 && fa.ptxVersion < maxCc;
}

template <class Fn>
inline bool flash80PrepKernel(int dev, Fn fn, size_t needSmem, size_t minOptin, bool carveout100 = false) {
  if (!flash80DeviceOk(dev, (const void*)fn, minOptin)) return false;
  if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)needSmem) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  if (carveout100 && cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return true;
}

// Per-device, thread-safe, CUDA-capture-safe attribute initializer (matches flash_tc5.cuh::bwdTcRun).
// Returns 0 on failure / active capture before cache warm; otherwise bit 7 (0x80) | kernel-ok bitmask.
template <class InitFn>
inline uint8_t flash80GetState(std::mutex& mu, std::array<std::atomic<uint8_t>, 64>& cache, InitFn&& initFn) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
    cudaGetLastError();
    return 0;
  }
  uint8_t st = dev < (int)cache.size() ? cache[dev].load(std::memory_order_acquire) : uint8_t(0);
  if (st & 0x80u) return st;
  std::lock_guard<std::mutex> hold(mu);
  st = dev < (int)cache.size() ? cache[dev].load(std::memory_order_relaxed) : uint8_t(0);
  if (st & 0x80u) return st;
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  // With --default-stream per-thread, even a zero handle can be capturing.
  // Only a valid active capture can record the fallback. Leave this cache cold.
  GK(cudaStreamIsCapturing(STREAM, &cs));
  if (cs == cudaStreamCaptureStatusActive) return 0;
  if (cs == cudaStreamCaptureStatusInvalidated) GK(cudaErrorStreamCaptureInvalidated);
  st = (uint8_t)(0x80u | (initFn(dev) & 0x7fu));
  if (dev < (int)cache.size()) cache[dev].store(st, std::memory_order_release);
  return st;
}

inline bool launchGridFwdBf80(const Sdpa& a, const BiasTile& bt, const __nv_bfloat16* q, int ldq,
                              const __nv_bfloat16* k, int ldk, const __nv_bfloat16* v, int ldv,
                              __nv_bfloat16* o, int ldo, float* lse, __nv_bfloat16* gate, int ldg,
                              __nv_bfloat16* og, int ldog, const float* ka2, int kpad) {
  FLASH80_LAST_FWD = F80_NONE;
  if (!FLASH80_ENABLED || a.D != 32 || a.B <= 0 || a.Q <= 0 || a.K <= 0) return false;
  static std::mutex mu;
  static std::array<std::atomic<uint8_t>, 64> cache{};
  const uint8_t st = flash80GetState(mu, cache, [](int dev) -> uint8_t {
    constexpr size_t s8 = fwdBf80Smem<8>(), s4 = fwdBf80Smem<4>();
    uint8_t bits = 0;
    if (flash80PrepKernel(dev, gridFwdBf80K<8>, s8, s8)) bits |= 1u;
    if (flash80PrepKernel(dev, gridFwdBf80K<4>, s4, s4)) bits |= 2u;
    return bits;
  });
  const bool ok8 = (st & 1u) != 0, ok4 = (st & 2u) != 0;
  if (!ok8 && !ok4) return false;
  const HSrc qs_ = hsrc<32>(q, ldq, a.B, a.Q, a.H), ks_ = hsrc<32>(k, ldk, a.B, a.K, a.H), vs_ = hsrc<32>(v, ldv, a.B, a.K, a.H);
  if (ok8 && a.Q >= 64) {
    const size_t grid = (size_t)((a.Q + 127) / 128) * a.H * a.B;
    gridFwdBf80K<8><<<(unsigned)grid, 256, fwdBf80Smem<8>(), STREAM>>>(a, bt, qs_, ks_, vs_, o, ldo, lse, gate, ldg, og, ldog, ka2, kpad);
    GK(cudaGetLastError());
    FLASH80_LAST_FWD = F80_GRID_FWD;
    return true;
  }
  if (ok4) {
    const size_t grid = (size_t)((a.Q + 63) / 64) * a.H * a.B;
    gridFwdBf80K<4><<<(unsigned)grid, 128, fwdBf80Smem<4>(), STREAM>>>(a, bt, qs_, ks_, vs_, o, ldo, lse, gate, ldg, og, ldog, ka2, kpad);
    GK(cudaGetLastError());
    FLASH80_LAST_FWD = F80_GRID_FWD;
    return true;
  }
  return false;
}

template <class OT>
inline bool launchFwdBf80(const Sdpa& a, const BiasTile& bt, const HSrc& qs_, const HSrc& ks_, const HSrc& vs_,
                          OT* o, int ldo, float* lse) {
  FLASH80_LAST_FWD = F80_NONE;
  if (!FLASH80_ENABLED || a.D != 32 || a.B <= 0 || a.Q <= 0 || a.K <= 0 || a.seqQ || a.seqK || a.bias[1].p) return false;
  static std::mutex mu;
  static std::array<std::atomic<uint8_t>, 64> cache{};
  const uint8_t st = flash80GetState(mu, cache, [](int dev) -> uint8_t {
    constexpr size_t s8 = fwdBf80Smem<8>(), s4 = fwdBf80Smem<4>();
    uint8_t bits = 0;
    if (flash80PrepKernel(dev, fwdBf80K<OT, 8, false>, s8, s8) &&
        flash80PrepKernel(dev, fwdBf80K<OT, 8, true>,  s8, s8)) bits |= 1u;
    if (flash80PrepKernel(dev, fwdBf80K<OT, 4, false>, s4, s4) &&
        flash80PrepKernel(dev, fwdBf80K<OT, 4, true>,  s4, s4)) bits |= 2u;
    return bits;
  });
  const bool ok8 = (st & 1u) != 0, ok4 = (st & 2u) != 0;
  if (ok8 && a.Q >= 64) {
    const size_t grid = (size_t)((a.Q + 127) / 128) * a.H * a.B;
    if (a.clip) fwdBf80K<OT, 8, true><<<(unsigned)grid, 256, fwdBf80Smem<8>(), STREAM>>>(a, bt, qs_, ks_, vs_, o, ldo, lse);
    else        fwdBf80K<OT, 8, false><<<(unsigned)grid, 256, fwdBf80Smem<8>(), STREAM>>>(a, bt, qs_, ks_, vs_, o, ldo, lse);
    GK(cudaGetLastError());
    FLASH80_LAST_FWD = F80_FWD;
    return true;
  }
  if (ok4) {
    const size_t grid = (size_t)((a.Q + 63) / 64) * a.H * a.B;
    if (a.clip) fwdBf80K<OT, 4, true><<<(unsigned)grid, 128, fwdBf80Smem<4>(), STREAM>>>(a, bt, qs_, ks_, vs_, o, ldo, lse);
    else        fwdBf80K<OT, 4, false><<<(unsigned)grid, 128, fwdBf80Smem<4>(), STREAM>>>(a, bt, qs_, ks_, vs_, o, ldo, lse);
    GK(cudaGetLastError());
    FLASH80_LAST_FWD = F80_FWD;
    return true;
  }
  return false;
}

// All four dBias loops keep the within-tile offsets in int. The key tile
// origin is already in g0. Even masked lanes form qb * sq before the store
// predicate, so include the last padded query and a full 128-key tile.
constexpr bool flash80BiasOffsetsFit(int q, long long sq) {
  const long long padded = ((long long)q + 63) / 64 * 64;
  return q > 0 && sq >= 0 && sq <= INT_MAX && (padded - 1) * sq + 127 <= INT_MAX;
}

template <class DKV>
inline bool launchBwdBf80(const Sdpa& a, const BiasTile& bt, const HSrc& qs_, const HSrc& ks_, const HSrc& vs_,
                          const HSrc& os_, const float* lse, const float* Di, float* dq, int lddq, DKV* dk, int lddk,
                          DKV* dv, int lddv, bool accK, bool accV, uint16_t* dqoK, int ldqo, unsigned* cnt,
                          bool rowShared, bool hasFx) {
  FLASH80_LAST_BWD = F80_NONE;
  if (!FLASH80_ENABLED || a.D != 32 || a.B <= 0 || a.Q <= 0 || a.K <= 0 || a.seqQ || a.seqK || a.dqFx || hasFx || a.bias[1].grad)
    return false;
  if (a.bias[0].grad && !flash80BiasOffsetsFit(a.Q, a.bias[0].sq)) return false;
  static std::mutex mu;
  static std::array<std::atomic<uint8_t>, 64> cache{};
  const uint8_t st = flash80GetState(mu, cache, [](int dev) -> uint8_t {
    constexpr size_t sw2_128 = bwdBf80WarpRow2Bc128Smem(), ss128 = bwdBf80SingleBc128Smem();
    constexpr size_t s4 = bwdBf80RowSmem<4>(), s2 = bwdBf80RowSmem<2>(), s1 = bwdBf80SingleSmem();
    uint8_t bits = 0;
    // BC=128 kernels: 74.1 KB (2 CTAs/SM on 163 KB sm_80, 1 CTA/SM on 99 KB sm_86) and 41.5 KB (2 CTAs/SM on both).
    if (flash80PrepKernel(dev, bwdBf80WarpRowK2_BC128<DKV, false>, sw2_128, sw2_128, true) &&
        flash80PrepKernel(dev, bwdBf80WarpRowK2_BC128<DKV, true>,  sw2_128, sw2_128, true)) bits |= 1u;
    if (flash80PrepKernel(dev, bwdBf80SingleK_BC128<DKV, false>, ss128, 2 * ss128, true) &&
        flash80PrepKernel(dev, bwdBf80SingleK_BC128<DKV, true>,  ss128, 2 * ss128, true)) bits |= 2u;
    // BC=64 fallbacks require >= 2 CTAs/SM SMEM headroom for Row4 (160 KB+) and Row2 (96 KB+).
    if (flash80PrepKernel(dev, bwdBf80RowK<DKV, 4, false>, s4, 2 * s4, true) &&
        flash80PrepKernel(dev, bwdBf80RowK<DKV, 4, true>,  s4, 2 * s4, true)) bits |= 4u;
    if (flash80PrepKernel(dev, bwdBf80RowK<DKV, 2, false>, s2, 2 * s2, true) &&
        flash80PrepKernel(dev, bwdBf80RowK<DKV, 2, true>,  s2, 2 * s2, true)) bits |= 8u;
    if (flash80PrepKernel(dev, bwdBf80SingleK<DKV, false>, s1, s1, true) &&
        flash80PrepKernel(dev, bwdBf80SingleK<DKV, true>,  s1, s1, true)) bits |= 16u;
    return bits;
  });
  const bool okWR2_128 = (st & 1u) != 0, okSgl128 = (st & 2u) != 0;
  const bool okRow4 = (st & 4u) != 0, okRow2 = (st & 8u) != 0, okSgl = (st & 16u) != 0;

  const int nkb = (a.K + BC - 1) / BC;
  const int nkb128 = (a.K + 127) / 128;
  const bool canRow = rowShared && (!bt.p || bt.sb == 0) && (!a.bias[0].p || a.bias[0].sq != 0) && !a.bias[1].p;
  if (canRow) {
    const int wantG = LF_GRAD_FLASH80_BWD_G;
    if (wantG == 0 && LF_GRAD_FLASH80_BC128 && okWR2_128 && a.K >= 128 && a.B >= 2) {
      const size_t grid128 = (size_t)nkb128 * a.H * ((a.B + 1) / 2);
      if (grid128 >= (size_t)LF_GRAD_FLASH80_MIN_CTAS_128) {
        if (a.clip)
          bwdBf80WarpRowK2_BC128<DKV, true><<<(unsigned)grid128, 256, bwdBf80WarpRow2Bc128Smem(), STREAM>>>(
              a, bt, qs_, ks_, vs_, os_, lse, Di, dq, lddq, dk, lddk, dv, lddv, accK, accV, dqoK, ldqo, cnt);
        else
          bwdBf80WarpRowK2_BC128<DKV, false><<<(unsigned)grid128, 256, bwdBf80WarpRow2Bc128Smem(), STREAM>>>(
              a, bt, qs_, ks_, vs_, os_, lse, Di, dq, lddq, dk, lddk, dv, lddv, accK, accV, dqoK, ldqo, cnt);
        GK(cudaGetLastError());
        FLASH80_LAST_BWD = F80_BWD_WR2_128;
        return true;
      }
    }
    if ((wantG == 0 || wantG == 4) && okRow4 && a.B >= 4) {
      const size_t grid = (size_t)nkb * a.H * ((a.B + 3) / 4);
      if (a.clip) bwdBf80RowK<DKV, 4, true><<<(unsigned)grid, THREADS, bwdBf80RowSmem<4>(), STREAM>>>(a, bt, qs_, ks_, vs_, os_, lse, Di, dq, lddq, dk, lddk, dv, lddv, accK, accV, dqoK, ldqo, cnt);
      else        bwdBf80RowK<DKV, 4, false><<<(unsigned)grid, THREADS, bwdBf80RowSmem<4>(), STREAM>>>(a, bt, qs_, ks_, vs_, os_, lse, Di, dq, lddq, dk, lddk, dv, lddv, accK, accV, dqoK, ldqo, cnt);
      GK(cudaGetLastError());
      FLASH80_LAST_BWD = F80_BWD_ROW4;
      return true;
    }
    if ((wantG == 0 || wantG == 2) && okRow2 && a.B >= 2) {
      const size_t grid = (size_t)nkb * a.H * ((a.B + 1) / 2);
      if (a.clip) bwdBf80RowK<DKV, 2, true><<<(unsigned)grid, THREADS, bwdBf80RowSmem<2>(), STREAM>>>(a, bt, qs_, ks_, vs_, os_, lse, Di, dq, lddq, dk, lddk, dv, lddv, accK, accV, dqoK, ldqo, cnt);
      else        bwdBf80RowK<DKV, 2, false><<<(unsigned)grid, THREADS, bwdBf80RowSmem<2>(), STREAM>>>(a, bt, qs_, ks_, vs_, os_, lse, Di, dq, lddq, dk, lddk, dv, lddv, accK, accV, dqoK, ldqo, cnt);
      GK(cudaGetLastError());
      FLASH80_LAST_BWD = F80_BWD_ROW2;
      return true;
    }
  }
  if (LF_GRAD_FLASH80_BC128 && okSgl128 && a.K >= 128) {
    const size_t grid128 = (size_t)nkb128 * a.H * a.B;
    if (grid128 >= (size_t)LF_GRAD_FLASH80_MIN_CTAS_128) {
      if (a.clip)
        bwdBf80SingleK_BC128<DKV, true><<<(unsigned)grid128, 256, bwdBf80SingleBc128Smem(), STREAM>>>(
            a, bt, qs_, ks_, vs_, os_, lse, Di, dq, lddq, dk, lddk, dv, lddv, accK, accV, dqoK, ldqo, cnt);
      else
        bwdBf80SingleK_BC128<DKV, false><<<(unsigned)grid128, 256, bwdBf80SingleBc128Smem(), STREAM>>>(
            a, bt, qs_, ks_, vs_, os_, lse, Di, dq, lddq, dk, lddk, dv, lddv, accK, accV, dqoK, ldqo, cnt);
      GK(cudaGetLastError());
      FLASH80_LAST_BWD = F80_BWD_SGL_128;
      return true;
    }
  }
  if (okSgl) {
    const size_t grid = (size_t)nkb * a.H * a.B;
    if (a.clip) bwdBf80SingleK<DKV, true><<<(unsigned)grid, THREADS, bwdBf80SingleSmem(), STREAM>>>(a, bt, qs_, ks_, vs_, os_, lse, Di, dq, lddq, dk, lddk, dv, lddv, accK, accV, dqoK, ldqo, cnt);
    else        bwdBf80SingleK<DKV, false><<<(unsigned)grid, THREADS, bwdBf80SingleSmem(), STREAM>>>(a, bt, qs_, ks_, vs_, os_, lse, Di, dq, lddq, dk, lddk, dv, lddv, accK, accV, dqoK, ldqo, cnt);
    GK(cudaGetLastError());
    FLASH80_LAST_BWD = F80_BWD_SGL64;
    return true;
  }
  return false;
}

#endif  // LF_GRAD_FLASH80

}  // namespace flash
}  // namespace grad
