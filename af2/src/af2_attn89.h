// af2_attn89.h - Ada Lovelace (sm_89) FP8 m16n8k32.f16 (724 TFLOP/s on L40S) Attention Suite for AlphaFold 2:
//   1. af2Flash8hK: overflow-guarded 724 TFLOP/s FP8 flash attention with swizzled ldsm4 bias (4x fewer LDS),
//      4-tile rescale guard, compact uint8_t G8 = round(sigmoid(g)*255) (-50% gate traffic, 0 epilogue expf!),
//      and active pvOvf sticky fallback.
//   2. af2GridIn8hK: 724 TFLOP/s mma8h Q/K/V + exact FP32 mma8f Gate(->G8) & Pair Bias (XN_SCALE_H=8.f),
//      VT16 coalesced uint4 Vt8, compact Q8/K8/G8, active pvOvf fallback.
//   3. gridOut8hK / gridOut8K: 724 TFLOP/s mma8h (with pvOvf) & 362 TFLOP/s mma8f TriAttn output projection (C=128).
//
// Compile-time switch (DEFAULTS OFF = 0 pending FoldBench accuracy scoring; strictly --approx-gated when ON):
//   - LF_AF2_ATTN89=0 : off (default: empty TU, 0-instruction SASS diff)
//   - LF_AF2_ATTN89=1 : enabled on sm_89 strictly behind lfmath::allowApprox() (--approx)
// Adapted from af3/src/flash.cuh, af3/src/fp8kern.cuh, and af3/src/gin8h12_tu.cu (THE BEER-WARE LICENSE, Revision 42).
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstddef>

#ifndef LF_AF2_ATTN89
#define LF_AF2_ATTN89 0
#endif

#if LF_AF2_ATTN89 && !defined(LF_ATTN89_TU)
#include <atomic>
#endif
namespace attn89 {

constexpr float O8_SCALE   = 4.f;  // attention output scale into e4m3 (covers |o| <= 112 without saturation)
constexpr float XN_SCALE_H = 8.f;  // 2x finer LN scale for af2GridIn8hK

#if LF_AF2_ATTN89
bool tu_ready();

void tu_quantW8h(const half* W, __nv_fp8_e4m3* W8, int K, int N, int nQuarters,
                 const float* scales, cudaStream_t stream);

void tu_gridIn8hTri(bool pairBf16, const float* pair,
                    const float* lnScale, const float* lnOffset,
                    const __nv_fp8_e4m3* W8, const float* qb,
                    float invQ, float invK, float invV, float invG,
                    const __nv_fp8_e4m3* Wb8, float alphaB,
                    uint8_t* Q8, uint8_t* K8, uint8_t* Vt8, uint8_t* G8,
                    half* bias, int n, int NK, int heads, int stride, bool tr, bool swap,
                    unsigned* pvOvf, cudaStream_t stream);

bool tu_flash8hMsa(bool noBias,
                   const uint8_t* Q8, const uint8_t* K8, const uint8_t* Vt8, const uint8_t* G8,
                   const half* bias, int biasStride,
                   uint8_t* out8,
                   int n, int NK, int heads, size_t rows,
                   unsigned* pvOvf, cudaStream_t stream);

void tu_gridOut8h(bool pairBf16, const uint8_t* O8, const __nv_fp8_e4m3* Wout8h, float alpha,
                  const float* ob, float* pair, int n, size_t q0, size_t rows, bool tr,
                  unsigned* pvOvf, cudaStream_t stream);

#if !defined(LF_ATTN89_TU)
inline bool on() {
#if !defined(LF_FP8_EMULATE) || !LF_FP8_EMULATE
  if (ccOf() != 89) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (dev < 0 || dev >= 64) return tu_ready() && lfmath::allowApprox();
  static std::atomic<int> cache[64]{};
  int v = cache[dev].load(std::memory_order_acquire);
  if (v == 0) {
    v = tu_ready() ? 2 : 1;
    cache[dev].store(v, std::memory_order_release);
  }
  return v == 2 && lfmath::allowApprox();
#else
  return false;
#endif
}
#endif
#else
#if !defined(LF_ATTN89_TU)
inline bool on() { return false; }
#endif
#endif

}  // namespace attn89
