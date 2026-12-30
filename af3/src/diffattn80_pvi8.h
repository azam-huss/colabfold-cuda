// diffattn80_pvi8.h - Standalone TU interface for CuBeans-evolved Ampere/Ada 4x-rate
// IMMA.16832.U8S8 P@V Diffusion Attention (D=48, sm_80 / sm_86 / sm_87 / sm_89).
//
// Default OFF (-DLF_DIFF_ATTN80_PVI8=0): compiles to empty stubs with 0 SASS kernels.
// Bean v0.5.3 spec: af3/src/bean/diffattn80_pvi8.bean
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifndef LF_DIFF_ATTN80_PVI8
#define LF_DIFF_ATTN80_PVI8 0
#endif

namespace diffattn80_pvi8 {

inline constexpr size_t align256(size_t v) { return (v + 255u) & ~size_t(255u); }
inline constexpr int bias8Stride(int n) { return ((n + 15) / 16) * 16; }
inline constexpr int nPad64(int n) { return ((n + 63) / 64) * 64; }

inline constexpr size_t bias8DataBytes(int heads, int n) {
  return align256((size_t)heads * (size_t)n * (size_t)bias8Stride(n));
}
inline constexpr size_t bias8ScaleBytes(int heads, int n) {
  return align256((size_t)heads * (size_t)n * sizeof(half));
}
inline constexpr size_t bias8BlockBytes(int heads, int n) {
  return bias8DataBytes(heads, n) + bias8ScaleBytes(heads, n);
}

inline constexpr size_t wsBytes(int rows, int heads, int n) {
  const size_t rh = (size_t)rows * (size_t)heads;
  const size_t vI8B = align256(rh * (size_t)(nPad64(n) / 32) * 48u * 32u);
  const size_t scB  = align256(rh * 48u * sizeof(float));
  const size_t muB  = align256(2u * rh * 48u * sizeof(float));
  return vI8B + scB + muB;
}

inline bool eligible(int cc, int n, int heads, int D) {
  return (cc == 80 || cc == 86 || cc == 87 || cc == 89) &&
         D == 48 && heads > 0 && n >= 256 && n <= 4096;
}

#if LF_DIFF_ATTN80_PVI8
bool ready(int cc);
void quantizeBias8(const half* biasHalf, int stride16, int8_t* blockBuf,
                   int n, int heads, cudaStream_t stream);
bool run(const half* qkvg, const int8_t* biasI8Block, int biasStride8,
         const float* qBias, half* out, uint8_t* ws,
         int n, int heads, int rows, float scale,
         unsigned* ovf, cudaStream_t stream);
#else
inline bool ready(int) { return false; }
inline void quantizeBias8(const half*, int, int8_t*, int, int, cudaStream_t) {}
inline bool run(const half*, const int8_t*, int, const float*, half*, uint8_t*,
                int, int, int, float, unsigned*, cudaStream_t) { return false; }
#endif

}  // namespace diffattn80_pvi8
