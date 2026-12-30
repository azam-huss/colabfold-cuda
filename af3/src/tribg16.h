// tribg16.h - Bitter-Lesson-evolved Adaptive Per-Row Cauchy-Schwarz Triangle Attention
// for Volta sm_70 (Zero-Retile Native-d8 m8n8k4).
//
// Formal spec: af3/src/bean/tribg16.bean
//
// Default OFF (LF_TRIBG16=0 -> 0-byte diff). Opt-in ONLY under --approx (lfmath::allowApprox()),
// gated off on overflow retries (!fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD), with clean fallback
// to stock flashGrid<half> on OOM, unaligned pointers, unsupported arch/shape, or nonfinite inputs.
// Separate translation unit (tribg16_tu.cu); zero getenv(), zero raw exit(), zero dynamic libcuda.
//
// Default mode (LF_TRIBG16_BG=0): PURE EXACT KEPT KEYS — every kept key receives its own exact
// Q*K^T + Bias weight and V value; NOTHING is pooled or averaged (chart-eligible --approx).
// Optional research mode (LF_TRIBG16_BG=1): adds bias-marginal coarse background (BG16) for
// unselected key tiles (opt-in level outside main charts).
//
// Compile-time switches (pass via build.sh --define=NAME=VALUE):
//   LF_TRIBG16             : 1 enables under --approx on sm_70, 0 compiled out (default 0)
//   LF_TRIBG16_BG          : 0 pure exact kept keys (default, nothing pooled), 1 +BG16 coarse background
//   LF_TRIBG16_MIN_N       : minimum sequence length N to activate (default 769)
//   LF_TRIBG16_SKIP_BLOCKS : leading blocks per stack kept dense (default 2)
//   LF_TRIBG16_C3_MILLI    : adaptive log1p threshold coeff x1000 (default 250 for BG=0, 880 for BG=1)
//   LF_TRIBG16_TOP_FLOOR   : minimum kept tiles per query block (default 8 for BG=0, 4 for BG=1)
//   LF_TRIBG16_ALL_MODELS  : 1 also permits non-allowlisted H=4,D=32 models (default 0)
#pragma once

#ifndef LF_TRIBG16
#define LF_TRIBG16 0
#endif
#ifndef LF_TRIBG16_BG
#define LF_TRIBG16_BG 0
#endif
#ifndef LF_TRIBG16_MIN_N
#define LF_TRIBG16_MIN_N 769
#endif
#ifndef LF_TRIBG16_SKIP_BLOCKS
#define LF_TRIBG16_SKIP_BLOCKS 2
#endif
#ifndef LF_TRIBG16_C3_MILLI
#if LF_TRIBG16_BG
#define LF_TRIBG16_C3_MILLI 880
#else
#define LF_TRIBG16_C3_MILLI 250
#endif
#endif
#ifndef LF_TRIBG16_TOP_FLOOR
#if LF_TRIBG16_BG
#define LF_TRIBG16_TOP_FLOOR 4
#else
#define LF_TRIBG16_TOP_FLOOR 8
#endif
#endif
#ifndef LF_TRIBG16_ALL_MODELS
#define LF_TRIBG16_ALL_MODELS 0
#endif

#if LF_TRIBG16

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace tribg16 {

static constexpr int HEADS = 4;
static constexpr int D_HEAD = 32;
static constexpr int QB = 64;
static constexpr int BK = 16;
static constexpr int MAX_NK16 = 256;          // supports up to N = 4096
static constexpr int MAX_N = MAX_NK16 * BK;   // 4096

inline constexpr size_t align16(size_t bytes) { return (bytes + 15u) & ~size_t(15u); }

// True iff pre names one of the first LF_TRIBG16_SKIP_BLOCKS blocks of its stack
// ("trunk.pairformerBlocks.<k>.", "trunk.msaBlocks.<k>.", ".blocks.<k>.").
inline bool isEarlyBlock(const char* pre) {
  if constexpr (LF_TRIBG16_SKIP_BLOCKS <= 0) {
    return false;
  }
  if (!pre) return false;
  const char* p = std::strstr(pre, "locks.");
  if (!p) return false;
  p += 6;
  if (*p < '0' || *p > '9') return false;
  int idx = 0;
  while (*p >= '0' && *p <= '9') {
    idx = idx * 10 + (*p - '0');
    ++p;
  }
  return *p == '.' && idx < LF_TRIBG16_SKIP_BLOCKS;
}

// Set at model load time in af3.cu (outside any CUDA graph capture).
inline bool ON = false;

inline bool eligible(int cc, int n, int heads, int d, size_t rows, const char* pre) {
  if (!ON || cc != 70 || heads != HEADS || d != D_HEAD || rows == 0) return false;
  if (n < LF_TRIBG16_MIN_N || n > MAX_N) return false;
  if (isEarlyBlock(pre)) return false;
  return true;
}

struct WorkLayout {
  size_t offWBm;
  size_t offBEff;
  size_t offBTile;
  size_t offKBar;
  size_t offVBar;
  size_t offRK;
  size_t totalBytes;
};

inline WorkLayout layout(int n, size_t rows) {
  const size_t nk16 = (size_t)(n + BK - 1) / BK;
  const size_t nq64 = (size_t)(n + QB - 1) / QB;
  const size_t nkPad = (nk16 + 7u) & ~size_t(7u);
  WorkLayout w{};
  size_t cur = 0;
  w.offWBm   = cur; cur = align16(cur + (size_t)HEADS * nk16 * BK * sizeof(float));
#if LF_TRIBG16_BG
  w.offBEff  = cur; cur = align16(cur + (size_t)HEADS * (size_t)n * nkPad * sizeof(half));
#else
  w.offBEff  = cur;
#endif
  w.offBTile = cur; cur = align16(cur + (size_t)HEADS * nq64 * nkPad * sizeof(float));
  w.offKBar  = cur; cur = align16(cur + rows * (size_t)HEADS * nk16 * D_HEAD * sizeof(half));
#if LF_TRIBG16_BG
  w.offVBar  = cur; cur = align16(cur + rows * (size_t)HEADS * nk16 * D_HEAD * sizeof(half));
#else
  w.offVBar  = cur;
#endif
  w.offRK    = cur; cur = align16(cur + rows * (size_t)HEADS * nk16 * sizeof(half));
  w.totalBytes = cur;
  return w;
}

inline size_t workspaceBytes(int n, size_t rows) { return layout(n, rows).totalBytes; }

inline size_t fixedBytes(int n) {
  const size_t nk16 = (size_t)(n + BK - 1) / BK;
  const size_t nq64 = (size_t)(n + QB - 1) / QB;
  const size_t nkPad = (nk16 + 7u) & ~size_t(7u);
  return align16((size_t)HEADS * nk16 * BK * sizeof(float))
#if LF_TRIBG16_BG
       + align16((size_t)HEADS * (size_t)n * nkPad * sizeof(half))
#endif
       + align16((size_t)HEADS * nq64 * nkPad * sizeof(float));
}

inline size_t bytesPerRow(int n) {
  const size_t nk16 = (size_t)(n + BK - 1) / BK;
#if LF_TRIBG16_BG
  return (size_t)HEADS * nk16 * (2 * D_HEAD + 1) * sizeof(half) + 64u;
#else
  return (size_t)HEADS * nk16 * (D_HEAD + 1) * sizeof(half) + 64u;
#endif
}

// Per-device TLS check: confirms cc == 70, native sm_70 PTX compiled in, and configures
// preferred SMEM carveout outside any CUDA graph capture.
bool ready();

// Launch TriBG16 on contiguous [rows, n, 512] qkvg and [4, n, stride] log2-scaled bias -> [rows, n, 128] out.
// Returns false without launching if pointers/stride are unaligned or workspace is nullptr (caller falls back to dense).
bool launch(const half* qkvg, const half* bias, int stride, half* out,
            int n, size_t r0Global, size_t rows, float scale,
            char* work, cudaStream_t stream);

}  // namespace tribg16

#endif  // LF_TRIBG16
