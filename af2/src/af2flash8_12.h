// af2flash8_12.h - Blackwell and opt-in Ada 2-CTA/SM RR=4 FP32-accum FP8 pair attention for AlphaFold 2 (cf-af2).
// Separate translation unit (af2flash8_12_tu.cu) so af2.cu's unit is untouched and -DLF_AF2_FLASH8_12=0 restores stock SASS bit-exact.
//   - WARPS=2, MT=2, RR=4 (BQ=64, BK=64, D=32, 256 threads/CTA, 49,152 B SMEM -> 2 CTAs/SM = 16 warps/SM).
//   - Hoisted unpredicated cp.async loads, swizzled bank-conflict-free Bs[64][64], single-pass HMAX2 SPEC check,
//     on-the-fly E4M3 P packing (<=128 regs, 0 B stack/spills), and swizzled half epilogue.
//   - 0-ULP bit-exact to stock flash8<2, 64, 2, 3, SPEC=true, NOGATE=true> (Q8=true, vtDone=true).
// Set -DLF_AF2_FLASH8_12=0 for 0-diff opt-out.
#pragma once
#ifndef LF_AF2_FLASH8_12
#define LF_AF2_FLASH8_12 1
#endif
#include "af2grid12.h"  // shared Ada switch and kernel attribute checks
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

namespace af2flash8 {
constexpr int D_HEAD  = 32;
constexpr int BQ      = 64;
constexpr int BK      = 64;
constexpr int RR      = 4;
constexpr size_t SMEM = (size_t)2 * (BQ * BK * 2 + RR * (BK * D_HEAD + D_HEAD * BK));  // 49,152 B (2 CTAs/SM in 100 KB)

#if LF_AF2_FLASH8_12
bool ready(int cc);
void launch(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
            const half* bias, int biasStride, half* out,
            int n, int NK, int heads, size_t rows, int sw, bool spec, cudaStream_t stream);
#endif
}  // namespace af2flash8
