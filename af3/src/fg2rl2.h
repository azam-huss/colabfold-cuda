// fg2rl2.h - Ada (sm_89, n >= 512) and GeForce Blackwell (sm_120, at least 256 CTAs) L2-tiled 32-wide FP16-accum grid attention.
// Separate translation unit (fg2rl2_tu.cu); BOTH LF_FG2R_L2_SM12=0 and LF_FG2R_L2_SM89=0 must be set to compile it out.
// Uses standard sm_80+ mma.sync.f16.f16 + cp.async + ldmatrix (no sm_120a PTX required).
// Not launched on sm_121 (on a GB10 only mode 2 was timed, and it gained nothing).
//
// Scope control:
//   -DLF_FG2R_L2_SM12=0 -DLF_FG2R_L2_SM89=0 : compiled out
//   -DLF_FG2R_L2_SM12=1 : 128x2 BK=32 swizzled Bias, 2 CTAs/SM (32 KB SMEM, 8wx2=16w/SM, 0 spills, -23.6% @ L=1400 / -17.6% @ L=400)
//   -DLF_FG2R_L2_SM12=2 : 192x2 BK=48, 1 CTA/SM (66 KB SMEM, 12w, 0 spills, -13.1% @ L=1400 / -2.9% @ L=400, 0-ulp SHA-256 bit-exact!)
#pragma once
#ifndef LF_FG2R_L2_SM12
#define LF_FG2R_L2_SM12 1
#endif
// (sm_12x mode 1: 3-stage unrolled ring, hoisted integer offsets, peeled first/last tiles,
// cached hn and exact round-down FP16 SPEC thresholds, 0 B spills; --define=LF_FG2RL2_ST3_SM12=0 restores stock 2-stage)
#ifndef LF_FG2RL2_ST3_SM12
#define LF_FG2RL2_ST3_SM12 1
#endif
// Opt-in 1-CTA/SM RR=4 3-stage (512 threads = 16 warps/SM, 72 KB SMEM -> +24 KB L1 vs 2x48 KB, 0 B spills, 0-ULP bit-exact):
// halves Bias reads (8 KB shared across 4 rows vs 2) and cuts cp.async issue count 4 -> 3/thread (1 K + 1 V + 1 B).
#ifndef LF_FG2RL2_RR4_SM12
#define LF_FG2RL2_RR4_SM12 0
#endif
#ifndef LF_FG2RL2_RR4_MIN_N
#define LF_FG2RL2_RR4_MIN_N 900
#endif
#ifndef LF_FG2RL2_ST3_SM89
#define LF_FG2RL2_ST3_SM89 1
#endif
// (Ada, 512 tokens and up: on with LF_FA2_A16_SM89)
#ifndef LF_FG2R_L2_SM89
#define LF_FG2R_L2_SM89 1
#endif
#if LF_FG2R_L2_SM12 || LF_FG2R_L2_SM89
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace fg2rl2 {
constexpr int WARPS = (LF_FG2R_L2_SM12 == 2) ? 6 : 4;
constexpr int MT = 2;
constexpr int BK = (LF_FG2R_L2_SM12 == 2) ? 48 : 32;
constexpr int RR = 2;
constexpr int MINB = (LF_FG2R_L2_SM12 == 2) ? 1 : 2;                 // mode 1: 2 CTAs/SM (48 KB x 2 = 96 KB, 16w/SM)
constexpr bool SWZ_BIAS = (LF_FG2R_L2_SM12 != 2);
constexpr int BQ = 16 * MT * WARPS;                                  // 128 (mode 1) or 192 (mode 2) queries/CTA
constexpr int LDB = SWZ_BIAS ? BK : (BK + 8);
constexpr size_t STAGE = (size_t)RR * 2 * BK * 32 * 2 + (size_t)BQ * LDB * 2;
constexpr bool ST3_SM12 = (LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_ST3_SM12);
constexpr bool ST3_SM89 = (LF_FG2R_L2_SM12 != 2 && LF_FG2R_L2_SM89 && LF_FG2RL2_ST3_SM89);
constexpr size_t SMEM = (ST3_SM12 || ST3_SM89) ? (3 * STAGE) : (2 * STAGE);

// Returns true iff native device code is present (ptxVersion == 89 on sm_89, >= 120 on sm_12x) and dynamic SMEM is configured
// for all 3 instantiations (<half, false>, <half, true>, <__nv_bfloat16, false>). Called once outside capture.
bool ready(int cc);

// If pvOvf is non-null, epilogue sets *pvOvf = 1u on non-normal-positive lsum or post-RNE overflow/Inf/NaN on live rows.
// Pass pvOvf = nullptr under PV_HACC_HOLD so --save-embeddings and --embeddings-only execute the identical kernel.
void launchHalf(bool nogate, const half* qkvg, const half* bias, int biasStride, half* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, unsigned* pvOvf, cudaStream_t stream);

void launchBf16(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, unsigned* pvOvf, cudaStream_t stream);
#if LF_FG2R_L2_SM12 == 1 && LF_FG2RL2_RR4_SM12
constexpr int RR4 = 4;
constexpr size_t STAGE_RR4 = (size_t)RR4 * 2 * BK * 32 * 2 + (size_t)BQ * LDB * 2;  // 24,576 B
constexpr size_t SMEM_RR4 = 3 * STAGE_RR4;                                           // 73,728 B (1 CTA/SM)
static_assert(SMEM_RR4 == 73728 && SMEM_RR4 + 1024 <= (100 << 10), "fits sm_120 100 KB SMEM");
static_assert((size_t)WARPS * RR4 * 16 * 64 <= SMEM_RR4, "epilogue Os fits stages");

bool readyRR4();

void launchHalfRR4(bool nogate, const half* qkvg, const half* bias, int biasStride, half* out,
                   int n, int heads, float scale, const float* qBias, size_t rows,
                   size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                   int sw, unsigned* pvOvf, cudaStream_t stream);

void launchBf16RR4(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                   int n, int heads, float scale, const float* qBias, size_t rows,
                   size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                   int sw, unsigned* pvOvf, cudaStream_t stream);
#endif
}  // namespace fg2rl2
#endif
