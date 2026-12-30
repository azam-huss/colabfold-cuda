// diffnative48.h - 100%-Exact Zero-Retile Native-d8 Volta sm_70 m8n8k4 D=48 Gated Attention.
//
// Formal spec: af3/src/bean/diffnative48.bean
//
// Default OFF (LF_DIFF_NATIVE48=0 -> 0-byte diff). Pure exact FP16-input FP32-accumulated
// FlashAttention-2 matching flashGridHalf<48> precision (zero sparsity, zero approximation,
// zero extra VRAM, arbitrary N >= 1, arbitrary heads >= 1, zero cross-sample coupling).
// Separate translation unit (diffnative48_tu.cu); zero getenv(), zero raw exit(), zero dynamic libcuda.
//
// Compile-time switch (pass via build.sh --define=LF_DIFF_NATIVE48=1):
//   LF_DIFF_NATIVE48 : 1 enables Volta sm_70 Zero-Retile Native-d8 D=48 attention, 0 compiled out (default 0)
#pragma once

#ifndef LF_DIFF_NATIVE48
#define LF_DIFF_NATIVE48 0
#endif

#if LF_DIFF_NATIVE48

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace diffnative48 {

static constexpr int D_HEAD = 48;
static constexpr int QB = 64;
static constexpr int QW = 16;
static constexpr int BK = 16;

// Per-device TLS check: confirms cc == 70, native sm_70 cubin (including multi-arch fatbins)
// with real static SMEM allocated (rejecting lower-PTX empty stubs), and clears sticky CUDA errors.
bool ready();

// Launch 100%-exact D=48 gated attention on contiguous [rows, n, 4*heads*48] qkvg and
// [heads, n, stride] log2-scaled bias -> [rows, n, heads*48] out.
// Returns false without launching on unsupported arch/alignment/args (caller falls back to flashGridHalf<48>).
bool launch(const half* qkvg, const half* bias, int stride, half* out,
            int n, int heads, size_t rows, float scale, const float* qBias, cudaStream_t stream);

}  // namespace diffnative48

#endif  // LF_DIFF_NATIVE48
