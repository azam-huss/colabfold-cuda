// ipa90.h - Track A10-1: Exact FP32 tiled-SMEM & head-major StructureModule IPA kernels.
//   Eliminates stride-12 b2d reads (12x traffic), redundant HBM reads of ks/kp/vs/vp across
//   queries (8x+ reuse in SMEM), and attn readback during softmax (L <= 1536 SMEM srow).
//   100% strict IEEE FP32 math matching af2/src/structure.cuh.
// Opt-out: -DLF_AF2_IPA90=0.
// Adapted from af2/src/structure.cuh (Beer-Ware License Rev. 42).
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>

#ifndef LF_AF2_SM8X
#define LF_AF2_SM8X 1
#endif
#ifndef LF_AF2_IPA90
#define LF_AF2_IPA90 1
#endif
#ifndef LF_AF2_IPA_NONHOPPER
#define LF_AF2_IPA_NONHOPPER LF_AF2_SM8X
#define LF_AF2_IPA_SM8X_DEFAULT
#endif

#if LF_AF2_IPA_NONHOPPER && !defined(LF_IPA90_TU)
#include <atomic>
#endif
namespace ipa90 {

bool tu_nonHopperOk();
void tu_transposeB2d(const float* b2d, float* b2dT, int L, cudaStream_t stream);
void tu_unpackHeadMajor(const float* proj, float* qs, float* ks, float* vs,
                        const float* bias, const float* rig,
                        float* qp, float* kp, float* vp,
                        int L, float qScale, cudaStream_t stream);
void tu_weightsTile(const float* qs, const float* ks, const float* qp, const float* kp,
                    const float* b2dT, const float* pw, const float* seqMask,
                    float* attn, int L, cudaStream_t stream);
void tu_outputsTile(const float* attn, const float* vs, const float* vp, const float* rig,
                    float* final_, int L, int C2, cudaStream_t stream);
void tu_pairTermFast(const float* attn, const float* act2d, float* final_,
                     int L, cudaStream_t stream);

#if !defined(LF_IPA90_TU)
inline bool on() {
#if LF_AF2_IPA_NONHOPPER
  if (LF_AF2_IPA90 == 0) return false;
  if (hopperKernels()) return true;
  const int cc = ccOf();
#if defined(LF_AF2_IPA_SM8X_DEFAULT)
  if (cc != 80 && cc != 89) return false;
#else
  // Preserve the wider opt-in probe when the caller explicitly enables IPA.
  if (cc < 80) return false;
#endif
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (dev < 0 || dev >= 64) return tu_nonHopperOk();
  static std::atomic<int> cache[64]{};
  int v = cache[dev].load(std::memory_order_acquire);
  if (v == 0) {
    v = tu_nonHopperOk() ? 2 : 1;
    cache[dev].store(v, std::memory_order_release);
  }
  return v == 2;
#else
  return (LF_AF2_IPA90 != 0) && hopperKernels();
#endif
}
#endif

}  // namespace ipa90

#if !defined(LF_IPA90_TU)
#undef LF_AF2_IPA_SM8X_DEFAULT
#endif
