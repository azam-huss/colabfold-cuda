// fg2r16_sm12.h - Blackwell (sm_120 / sm_121) 0-ULP bit-exact 16-wide pair grid attention
// (template pair attention: D=16, BK=48, unmasked, FP32 P*V accum, exact parity with flashGrid2R<16, 2, 48, 2, 2>).
//
// Separate translation unit (fg2r16_sm12_tu.cu) so af3.o SASS is untouched when compiled off
// (LF_FG2R16_SM12=0 -> 0 symbols emitted, 0-byte af3.o SASS diff).
//
// Structural upgrades over stock flashGrid2R<16, 2, 48, 2, 2> (RR=2, 12 warps/SM, padded LDK=24/LDB=56):
//   - Zero-pad XOR-swizzled K/V (LDK=16, col8 ^ ((row >> 2) & 1)) and Bias (LDB=48, col8 ^ ((row >> 2) & 1))
//     with mt-sequential score staging (sh[6][2] = 12 regs -> <= 128 regs, 0 B stack/spills):
//     1) RR=4, ST=2, MIN_BLK=2 (36,864 B <= 48 KB -> 2 CTAs/SM = 16 warps/SM, 2x less bias traffic; n < 800 or rows < 256)
//     2) RR=8, ST=2, MIN_BLK=1 (61,440 B          -> 1 CTA/SM  = 16 warps/SM, 4x less bias traffic; n >= 800 && rows >= 256)
//
// Compile-time control:
//   --define=LF_FG2R16_SM12=0 : (default) compiled out completely
//   --define=LF_FG2R16_SM12=1 : opt-in on sm_120 / sm_121 across all precision modes (0-ULP bit-exact)
#pragma once
#ifndef LF_FG2R16_SM12
#define LF_FG2R16_SM12 0
#endif

#if LF_FG2R16_SM12
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace fg2r16_sm12 {
constexpr int D = 16;
constexpr int BK = 48;
constexpr int BQ = 64;

// RR=4 tier: 256 threads/CTA, STAGE = (4*2*48*16 + 64*48)*2 = 18,432 B, SMEM = 36,864 B (2 CTAs/SM = 16 warps/SM)
constexpr int RR4 = 4;
constexpr size_t RR4_STAGE = (size_t)(RR4 * 2 * BK * D + BQ * BK) * 2u;   // 18,432 B
constexpr size_t RR4_SMEM  = 2u * RR4_STAGE;                               // 36,864 B

// RR=8 tier: 512 threads/CTA, STAGE = (8*2*48*16 + 64*48)*2 = 30,720 B, SMEM = 61,440 B (1 CTA/SM = 16 warps/SM)
constexpr int RR8 = 8;
constexpr size_t RR8_STAGE = (size_t)(RR8 * 2 * BK * D + BQ * BK) * 2u;   // 30,720 B
constexpr size_t RR8_SMEM  = 2u * RR8_STAGE;                               // 61,440 B
constexpr int RR8_MIN_N    = 800;
constexpr size_t RR8_MIN_ROWS = 256;

// Cached per-device readiness probe (safe inside CUDA Graph capture once warmed eagerly).
bool ready(bool capturing);

// Exact 0-ULP bit-for-bit launchers matching flashGrid2R<16, 2, 48, 2, 2, false, false, OT, false, false>.
bool launchHalf(const half* qkvg, const half* bias, int biasStride, half* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, cudaStream_t stream);

bool launchBf16(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, cudaStream_t stream);
}  // namespace fg2r16_sm12
#endif
