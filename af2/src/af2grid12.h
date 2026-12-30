// af2grid12.h - Blackwell and opt-in Ada fused pair-attention input + gated output kernels for AlphaFold 2 (cf-af2).
// Separate translation unit (af2grid12_tu.cu) so af2.cu's unit is untouched and -DLF_AF2_GRID12=0 restores stock SASS bit-exact.
//   - af2Grid12InK<F8_KV, Q8> (32 KiB, 8 warps) defers gating. With F8_KV (L >= 256), vt8 uses uint4 stores and Q is half
//     unless LF_AF2_GRID12_Q8 && gridQ8Built() && !allowApprox(). Only sm_121 takes the FP16 QKV path. Both reuse the [512][128] weights.
//   - af2Grid12OutGK:    Resident 32 KB FP16 Wout + 16 KB E4M3 Wg8 (83 KB SMEM, 8 warps, 0 B spills). Computes E4M3 gate
//                        hidden behind pair + gathered loads (0 extra DRAM), applies sigmoid(half(gate)) in registers, exact FP16 Wout.
// Set -DLF_AF2_GRID12=0 for 0-diff opt-out.
#pragma once
#ifndef LF_AF2_GRID12
#define LF_AF2_GRID12 1
#endif
// The queries as e4m3 too (sm_120, 8-bit mode); 0 keeps them f16, as a DGX Spark has them. Scored on an RTX PRO 6000, AlphaFold 2 on 81
// complexes, two seeds pooled: acceptable interfaces +0.28 points [-0.65, +1.26], mean DockQ +0.0019 [-0.0049, +0.0087]
#ifndef LF_AF2_GRID12_Q8
#define LF_AF2_GRID12_Q8 1
#endif
// Opt in both FP8 grid projections and RR=4 attention on sm_89. The two TU
// switches remain independent. QK uses FP16-accumulating E4M3 MMA (CUDA 12.8).
#ifndef LF_AF2_GRID12_SM89
#define LF_AF2_GRID12_SM89 0
#endif
static_assert(LF_AF2_GRID12_SM89 == 0 || LF_AF2_GRID12_SM89 == 1, "LF_AF2_GRID12_SM89 must be 0 or 1");
#if LF_AF2_GRID12_SM89 && defined(__CUDACC_VER_MAJOR__) && __CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208
#define AF2GRID12_ADA 1
#else
#define AF2GRID12_ADA 0
#endif
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace af2grid12 {
constexpr size_t IN_SMEM  = 32768;  // 2 * 8192 (W stages) + 8 * 2048 (per-warp Xw) per CTA, before the driver reservation
constexpr size_t OUT_SMEM = 84992;  // 32768 (Wout FP16) + 16384 (Wg8 E4M3) + 1024 (LN sc/of) + 8 * 4352 (Xw)

inline bool checked(cudaError_t status) {
  if (status == cudaSuccess) return true;
  (void)cudaGetLastError();
  return false;
}

#if AF2GRID12_ADA
inline std::mutex& attr89Mu() {
  static std::mutex mu;
  return mu;
}

// The empty probe marks the device pass by its launch bound. Check registers
// on each actual kernel, and verify the dynamic limit after opting in.
template <class K>
inline bool configure89(K kernel, int bytes, int limit, bool rr4 = false) {
  std::lock_guard<std::mutex> lock(attr89Mu());
  cudaFuncAttributes a{};
  if (!checked(cudaFuncGetAttributes(&a, kernel)) || a.binaryVersion != 89 || a.ptxVersion < 89 ||
      a.numRegs <= 4 || a.maxThreadsPerBlock < 256 || a.sharedSizeBytes + bytes > (size_t)limit) return false;
  if (a.maxDynamicSharedSizeBytes < bytes &&
      (!checked(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)) ||
       !checked(cudaFuncGetAttributes(&a, kernel)) || a.maxDynamicSharedSizeBytes < bytes)) return false;
  // Request the 100 KiB carveout. Two RR=4 blocks need 96 KiB plus reservations.
  if (!checked(cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                    cudaSharedmemCarveoutMaxShared))) return false;
  if (!rr4) return true;
  int blocks = 0;
  return a.numRegs <= 128 && a.localSizeBytes == 0 &&
         checked(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, 256, bytes)) && blocks >= 2;
}
#endif

#if LF_AF2_GRID12
bool ready(int cc, int& sms);

void launchIn(bool f8, bool q8, const void* pairBf16, const float* lnScale, const float* lnOffset,
              const __nv_fp8_e4m3* W8, float alpha, half* out, int n, int row0, int nRows, bool tr,
              const __nv_fp8_e4m3* Wb8, float alphaB, half* bias, int heads, int stride, bool swap,
              uint8_t* kv8, uint8_t* vt8, float q8s, cudaStream_t stream);

void launchOutG(const half* gathered, const half* Wout, const __nv_fp8_e4m3* Wg8, float alphaG,
                const float* lnScale, const float* lnOffset, const float* qb, const float* ob,
                void* pairBf16, int n, size_t q0, size_t rows, bool tr, int sms, cudaStream_t stream);
#endif
}  // namespace af2grid12
