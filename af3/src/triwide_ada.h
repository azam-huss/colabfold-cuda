// triwide_ada.h - Ada Lovelace (sm_89) wide-pair FP8 Triangle Input & Triangle Output
// (C in {256, 320, 384, 448, 512}, --approx ONLY, confidence heads excluded).
//
// Separate translation unit (triwide_ada_tu.cu) so af3.cu stays untouched and leaving
// LF_TRI_WIDE_ADA=0 restores base SASS 100% bit-exact across every architecture.
//
// Compile-time switch (default 0; opt-in via build.sh --define=LF_TRI_WIDE_ADA=1):
//   -DLF_TRI_WIDE_ADA=0 : compiled out (empty TU, 0-instruction SASS diff)
//   -DLF_TRI_WIDE_ADA=1 : Ada sm_89 exact FP32-accum E4M3 (mma.sync.m16n8k32.f32.e4m3.e4m3.f32)
//                         with per-row/per-col dynamic scaling, E4M3 t2 gate (half gate traffic),
//                         KITE pre-fmaxf !isfinite + post-pack pvOvf traps, and native CUDA 12.4+.
#pragma once
#ifndef LF_TRI_WIDE_ADA
#define LF_TRI_WIDE_ADA 0
#endif
#ifndef LF_TRIWA_OUT_ONLY_SM89
#define LF_TRIWA_OUT_ONLY_SM89 0
#endif
// LF_TRI_WIDE_ADA_HALFGATE=1: triInGemmAdaK writes the gate t2 in FP16 instead of E4M3, and the output
// side reads it with triOutAdaK<..., T2E8=false>, which already exists. Default 0: today's E4M3 gate.
#ifndef LF_TRI_WIDE_ADA_HALFGATE
#define LF_TRI_WIDE_ADA_HALFGATE 0
#endif

#if LF_TRI_WIDE_ADA
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <algorithm>

namespace triwa {

using T2In = std::conditional_t<LF_TRI_WIDE_ADA_HALFGATE != 0, half, __nv_fp8_e4m3>;   // the gate triIn writes

struct RectDesc {
  int i0 = 0;
  int J = 0;
  int j0 = 0;
  size_t size = 0;
  size_t stride = 0;
};

// 16 MB L2-hot x8 chunk. The "33% of a 48 MB L2" this once aimed at was the wrong figure: the L40, L40S and
// RTX 6000 Ada all report l2CacheSize = 100,663,296 B (96 MB), so 16 MB is about 17% of it, and
// gridin_wide_ada.h sizes its own chunk against the real 100 MB. Raising it to 32 MB was measured on an
// RTX 6000 Ada (142 SM) and is NOT worth it: Protenix-2 --fp8 --approx, warm trunk against this 16 MB,
// 32 MB lost 0.4-0.7 points at 400 tokens and 0.3-0.6 at 1,000 in both run orders, and was level at 200,
// while the output stayed byte-identical and triInGemmAdaK launches halved at 1,000 tokens.
// Keep 16 MB unless a card says otherwise.
constexpr size_t CHUNK_X8_BYTES = 16ull << 20;

// Rows of x8 one chunk holds at this width, and the padded row count behind tri.adax / tri.adari.
// One definition, used by the launch (triwide_ada_host.cuh) and by the scratch lever
// (pairtrack.cuh), so the bytes reserved and the bytes allocated cannot drift apart.
inline int chunkRows(int C) {
  return std::max(128, (int)((CHUNK_X8_BYTES / (size_t)C) / 128 * 128));
}
inline size_t chunkPadRows(int C, size_t cs) {
  return ((size_t)std::min<size_t>((size_t)chunkRows(C), cs) + 127) & ~(size_t)127;
}

constexpr uint32_t IN_A_BYTES = 128u * 64u;     // 8,192 B
constexpr uint32_t IN_B_BYTES = 128u * 64u;     // 8,192 B
constexpr uint32_t IN_STG_BYTES = IN_A_BYTES + IN_B_BYTES;  // 16,384 B
constexpr size_t TRIIN_SMEM = (size_t)2 * IN_STG_BYTES;     // 32,768 B (32 KB -> 2 CTAs/SM, <= 48 KB)

constexpr size_t triOutSmem(int C) {
  return (size_t)C * 64u * 2u;  // Ps[C][64] BF16 (32..64 KB); Phase-2 3*4KB W8 ring overlays Ps
}

// Runtime probe: returns true iff this binary carries sm_89 SASS (CUDA >= 12.4, verified via
// 32-thread launch-bound probe) and configures dynamic SMEM for all 5 wide widths (C in {256..512}).
bool ready();

// One-time weight packer for triIn:
//   Wp[C, 2C], Wgate[C, 2C], Wgl[C, C] (FP16) -> w8[ntot*128, C] (E4M3) + colInv[ntot*128] (FP32).
// Elementwise !isfinite checked strictly before fmaxf reduction; traps into *ovf and poisons NaN.
void packTriIn(const half* Wp, const half* Wgate, const half* Wgl,
               uint8_t* w8, float* colInv, int C, unsigned* ovf, cudaStream_t stream);

// Launches L2-chunked 2-pass Ada FP8 wide triIn:
//   1) lnQuantRowAdaK<C, TR, PT>: exact FP32 LN + KITE pre-fmaxf !isfinite + per-row dynamic E4M3 -> x8, rowInv
//   2) triInGemmAdaK<C, TR>: 128x128x64 ST=2 swizzled cp.async -> exact FP32 mma8f -> coalesced e4m3 a8, b8 & t2
bool launchTriIn(bool pair16, bool tr, int C,
                 const float* pair, const float* mask,
                 const float* lnScale, const float* lnOffset,
                 const uint8_t* w8, const float* colInv,
                 uint8_t* x8, float* rowInv, int rChunk,
                 __nv_fp8_e4m3* a8, __nv_fp8_e4m3* b8, T2In* t2,
                 int n, int np, size_t cs, int liveAb, unsigned* ovf, cudaStream_t stream);

// One-time weight packer for triOut:
//   Wout[C, C] (FP16) -> tile-major w8[C/64, C/64, 64, 64] (E4M3, kperm on K, nperm32 on N) + colInv[C] (canonical FP32).
// Elementwise !isfinite checked strictly before fmaxf reduction; traps into *ovf and poisons NaN.
void packTriOut(const half* Wout, uint8_t* w8, float* colInv,
                int C, unsigned* ovf, cudaStream_t stream);

// Launches zero-scratch single-pass Ada FP8 wide triOut:
//   pair[pe] += (centerNorm(prod) @ Wout) * sigmoid(t2)
// where pair has compile-time P16 storage (BF16 default, FP16 when -DLF_PAIR_FP16=1),
// and t2 is E4M3 when t2E8 is true (half DRAM traffic when paired with triIn) or FP16 when false.
// Supports both K == C and live-pruned 0 < K < C (K % 64 == 0) and RectDesc rectangles.
bool launchTriOut(bool t2E8, int C,
                  const uint8_t* w8, const float* colInv,
                  const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                  const void* t2, void* pair,
                  int L, int Lp, RectDesc rm, int K, unsigned* ovf, cudaStream_t stream);

}  // namespace triwa
#endif
