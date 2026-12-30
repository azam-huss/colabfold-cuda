// trans_wide_ada.h - Ada Lovelace (sm_89) single-kernel fused FP8 wide-model pair transition
// (C in {256, 320, 384, 448, 512}, I > 0 && I % 32 == 0: Protenix-2, Chai-1, Mol-1, OpenDDE, IntelliFold-2).
//
// LF_TRANS_WIDE_ADA=0 disables the kernel. With FP8 and --approx on sm_89,
// LF_TRANS_WIDE_ADA_MODELS selects Protenix-2 (1), OpenDDE (2), other named
// models (4). Only Protenix-2 is enabled by default. Variants use their own names.
//
// Eliminates all intermediate [rows, 2I] / [rows, I] HBM traffic and tr.gatedbf scratch VRAM, using exact FP32
// per-row LN(x) scales, per-channel W1 scales, and exact FP32 block-32 dynamic scales on both SwiGLU h and W2.
#pragma once

#ifndef LF_TRANS_WIDE_ADA
#define LF_TRANS_WIDE_ADA 1
#endif
#ifndef LF_TRANS_WIDE_ADA_MODELS
#define LF_TRANS_WIDE_ADA_MODELS 1
#endif

#if LF_TRANS_WIDE_ADA
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace trans_wide_ada {

inline constexpr bool supportedC(int C) {
  return C == 256 || C == 320 || C == 384 || C == 448 || C == 512;
}

// Block row tile BM = 16 * WM (WN = 2 col-warps; C in {320, 384} use WM=3 -> 36.9 / 43.9 KiB SMEM -> 2 CTAs/SM = 12 warps/SM).
inline constexpr int wmFor(int C) {
  return (C == 320 || C == 384) ? 3 : 4;
}

inline constexpr size_t smemFor(int C) {
  const size_t BM = (size_t)wmFor(C) * 16u;
  // Y[KC][BM][64] + w0[32*C] + w1[32*C] + H[BM*32] + maxTmp[BM*2*4]
  const size_t body = BM * (size_t)C + 2u * 32u * (size_t)C + BM * 32u + BM * 8u;
  // Epilogue staging: (WM*2 warps) * 16 rows * 36 floats * 4 B
  const size_t epi = (size_t)(wmFor(C) * 2) * 16u * 36u * 4u;
  return body > epi ? body : epi;
}

inline constexpr size_t w1Bytes(int C, int I)    { return (size_t)2 * (size_t)I * (size_t)C; }
inline constexpr size_t w1InvCount(int I)        { return (size_t)2 * (size_t)I; }
inline constexpr size_t w2Bytes(int C, int I)    { return (size_t)I * (size_t)C; }
inline constexpr size_t w2InvCount(int C, int I) { return (size_t)(I / 32) * (size_t)C; }

// Runtime capability probe (never called during CUDA graph capture).
bool ready();

// One-time weight packers with pre-fmaxf !isfinite traps into *ovf.
void packWeights(const half* W1, const half* W2,
                 uint8_t* w1_8, float* w1Inv, uint8_t* w2_8, float* w2Inv,
                 int C, int I, unsigned* ovf, cudaStream_t stream);

// Single-kernel fused wide PairTransition: dst += SwiGLU(LN(x) @ W1) @ W2 (supports dst == x and dst != x).
bool launch(const float* x, float* dst,
            const float* lnScale, const float* lnOffset,
            const uint8_t* w1_8, const float* w1Inv,
            const uint8_t* w2_8, const float* w2Inv,
            size_t rows, int C, int I, unsigned* ovf, cudaStream_t stream);

}  // namespace trans_wide_ada
#endif
