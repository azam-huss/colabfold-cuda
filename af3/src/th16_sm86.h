// th16_sm86.h - CuBeans-evolved sm_86/sm_89 4-CTA/SM HMMA.16816.F16 Triangle Contraction.
//
// Standalone translation unit (th16_sm86_tu.cu), gated strictly behind compile-time
// LF_TRICONTRACT_H16_SM86 (default 0: compiled out, 0-byte diff when off).
// Bean v0.5.3 spec: af3/src/bean/th16_sm86.bean
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifndef LF_TRICONTRACT_H16_SM86
#define LF_TRICONTRACT_H16_SM86 0
#endif

namespace th16_sm86 {

// Provably overflow-free pure FP16 accumulation limit under margin=1 Cauchy-Schwarz scaling
// (|a_c| < 4, |b_c| < 4 => |a_c * b_c| < 16 => sum over np <= 3840 is < 61,440 < 65,504).
constexpr int MAX_NP = 3840;

// Verifies Ampere/Ada (sm_86/87/89) binary/PTX availability for all 4 kernels and caches
// per-device atomic + TLS state. If capturing is true and uncached, fails closed without API calls.
bool ready(int cc, bool capturing = false);

// Computes per-channel Cauchy-Schwarz power-of-2 scales once per weight set:
//   sc[0..C):   2^-s_a (margin=1: B_a * 2^-s_a in [2, 4))
//   sc[C..2C):  2^-s_b (margin=1: B_b * 2^-s_b in [2, 4))
//   sc[2C..3C): 2^(s_a + s_b) (epilogue unscale factor)
// Requires sc has >= 3*C floats and sh has >= 2*C ints.
void launchScales(const float* lnS, const float* lnO, const half* Wp, int C,
                  float* sc, int* sh, cudaStream_t stream);

// Contracts K planes of prescaled FP16 (a, b) into BF16 p with fused per-channel
// alpha * epi[c] unscaling and bitwise non-finite pvOvf trap.
//   outgoing=true  : p[c][m][n] = alpha * epi[c] * sum_k a[c][m][k] * b[c][n][k]
//   outgoing=false : p[c][m][n] = alpha * epi[c] * sum_k b[c][k][m] * a[c][k][n]
void launchRun(bool outgoing, int np, size_t cs, int K, float alpha,
               const half* a, const half* b, __nv_bfloat16* p,
               const float* epi, unsigned* ovf, cudaStream_t stream);

}  // namespace th16_sm86
