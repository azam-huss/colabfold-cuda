// af2_msa_ada.h - Ada Lovelace (sm_89) Main MSA16 (C=256, H=8, D=32, I=1024) E4M3 engine for cf-af2.
//
// Compile-time switch:
//   - LF_AF2_MSA_ADA=0 : off (an empty unit)
//   - LF_AF2_MSA_ADA=1 : on, but not with --approx
//   - LF_AF2_MSA_ADA=2 : with --approx too. 81 FoldBench complexes x 2 seeds, with LF_AF2_OPM_ADA, mean DockQ:
//                        default mode -0.0010 [-0.0050, +0.0023]; --approx -0.0041 [-0.0137, +0.0029], limit -0.02
//                        It enables Ada sm_89 FP8 Main MSA16 Row Attention, Packed Resident-KV Column
//                        Attention, and Fused ColOut + MSA Transition (plus standalone fast MSA Transition).
//   - LF_AF2_MSA_ADA_SM12 (requires LF_AF2_MSA_ADA != 0) selects sm_120a / sm_121a independently:
//     0 off (default), 1 FP8 without --approx, 2 FP8 including --approx. The FoldBench results above are Ada only.
//
// Architecture & safety contract:
//   - Reuses existing f8m::weight(...) packed E4M3 weights and fatt.qkvg / fatt.o16 scratch (<= 0 extra VRAM).
//   - Exact FP32-accum mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 across all GEMMs and P*V;
//     Q*K^T uses mma8h on CUDA 12.8+ (matching stock flash8) with automatic mma8f fallback on CUDA 12.4.
//   - Every E4M3 store is guarded by !(fabsf(v) <= 448.f) (trapping NaN, Inf, and >448 saturation) and
//     every BF16 store by pre-pack !isfinite + post-pack bf16x2NonFinite, wired into fl90::pvOvfDev().
//   - Requires f8m::on() (excludes --no-fp8 and --f32) and no pvOvf retry. Row attention also excludes
//     dropout keep, masked MSA, and rows <= 2048.
#pragma once

#ifndef LF_AF2_MSA_ADA
#define LF_AF2_MSA_ADA 2
#endif
#ifndef LF_AF2_MSA_ADA_SM12
#define LF_AF2_MSA_ADA_SM12 0
#endif
#if LF_AF2_MSA_ADA_SM12 < 0 || LF_AF2_MSA_ADA_SM12 > 2
#error "LF_AF2_MSA_ADA_SM12 must be 0, 1 or 2"
#endif

#if LF_AF2_MSA_ADA
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

namespace af2_msa_ada {

constexpr int C_WIDTH    = 256;
constexpr int HEADS      = 8;
constexpr int HEAD_DIM   = 32;
constexpr int TRANS_I    = 1024;
constexpr int MAX_COL_N  = 704;   // KT_N <= 11 -> <= 48 KB SMEM at 2 CTAs/SM (covers 508, 512, 512+4 templates=516)
constexpr float XN_SCALE    = 16.f;
constexpr float MID_SCALE   = 8.f;
constexpr float V_E8_SCALE  = 2.f;
constexpr float G_E8_SCALE  = 16.f;
constexpr float OUT_E8_SCALE = 8.f;

constexpr size_t SMEM_QKVG    = 49152u;   // 2 CTAs/SM
constexpr size_t SMEM_ROWFL   = 49152u;   // 2 CTAs/SM
constexpr size_t SMEM_OUTLN   = 40960u;   // 2 CTAs/SM
constexpr size_t SMEM_TRANS   = 98304u;   // 1 CTA/SM (16 warps/SM)

inline size_t colFlashSmem(int N) {
  const int kt = (N + 63) / 64;
  return (size_t)(kt + 1) * 4096u;
}

inline size_t rowPackBytes(int N, int L) {
  const int nk = ((L + 63) / 64) * 64;
  const size_t rows = (size_t)N * (size_t)L;
  return 3u * rows * (size_t)C_WIDTH + (size_t)N * (size_t)C_WIDTH * (size_t)nk;
}

inline size_t colPackBytes(int L, int N) {
  const int kt = (N + 63) / 64;
  return (size_t)L * (size_t)HEADS * (size_t)(kt * 8192);
}

// Runtime capability probe (checks sm_89 ptxVersion == 89 and opt-in SMEM; never call during graph capture).
bool ready();

#if LF_AF2_MSA_ADA_SM12
// Call with a clean error slot. Leave asynchronous and unrelated errors for the caller.
inline bool probeOk(cudaError_t status) {
  if (status == cudaSuccess) return true;
  if ((status == cudaErrorInvalidValue || status == cudaErrorInvalidDeviceFunction ||
       status == cudaErrorNoKernelImageForDevice || status == cudaErrorNotSupported) &&
      cudaPeekAtLastError() == status)
    (void)cudaGetLastError();
  return false;
}
bool readySm12(int dev, int cc);
#endif

// 1) Row QKVG: xn8 [N, L, 256] @ wq8 [1024, 256]^T -> Q8 [N,L,256], K8 [N,L,256], G8 [N,L,256], V8T [N,8,32,NK].
void launchRowQkvg(const __nv_fp8_e4m3* xn8, const __nv_fp8_e4m3* wq8, const float* gateBias,
                   uint8_t* q8, uint8_t* k8, uint8_t* v8t, uint8_t* g8,
                   int N, int L, float baseScale, float attnScale, unsigned* ovf, cudaStream_t stream);

// 2) Row Flash Attention (RR=4 bias sharing, 2 CTAs/SM): Q8/K8/V8T/G8 + bias -> O8 [N, L, 256].
void launchRowFlash(const uint8_t* q8, const uint8_t* k8, const uint8_t* v8t, const uint8_t* g8,
                    const half* bias, int biasStride, uint8_t* o8,
                    int N, int L, unsigned* ovf, cudaStream_t stream);

// 3) Row OutLn (+ optional coalesced [N, L, 256] -> [L, N, 256] transpose): O8 @ wo8^T + bias + BF16 msa -> LN -> xn2.
void launchOutLn(const uint8_t* o8, const __nv_fp8_e4m3* wo8, const float* bias,
                 __nv_bfloat16* msa, const float* lnS, const float* lnO, __nv_fp8_e4m3* xn2,
                 float outScale, int N, int L, bool transCol, unsigned* ovf, cudaStream_t stream);

// 4) Col QKVG Pack: contiguous xn8 [L, N, 256] @ wq8 [1024, 256]^T -> per-(l, h) packed colPack.
void launchColQkvgPack(const __nv_fp8_e4m3* xn8, const __nv_fp8_e4m3* wq8, const float* gateBias,
                       uint8_t* colPack, int L, int N, float baseScale, float attnScale,
                       unsigned* ovf, cudaStream_t stream);

// 5) Col Resident-KV Flash Attention (N <= MAX_COL_N, 1 barrier total): colPack -> O8 [N, L, 256].
void launchColFlash(const uint8_t* colPack, uint8_t* o8, int L, int N, unsigned* ovf, cudaStream_t stream);

// 6a) Fused ColOut + MSA Transition (16 warps/SM, BM=128, NC=64, 3-stage): O8 @ wo8^T + bO + msa -> LN -> W1/ReLU/W2 -> msa.
void launchColOutTrans(const uint8_t* o8, const __nv_fp8_e4m3* wo8, const float* bO, float sO,
                       __nv_bfloat16* msa, const float* lnS, const float* lnO,
                       const __nv_fp8_e4m3* w1t, const __nv_fp8_e4m3* w2t,
                       const float* b1, const float* b2, float s1, float s2,
                       size_t rows, unsigned* ovf, cudaStream_t stream);

// 6b) Standalone Fast MSA Transition (16 warps/SM, BM=128, NC=64, 3-stage): xn8 (or LN(msa)) -> W1/ReLU/W2 -> msa.
void launchMsaTrans(const __nv_fp8_e4m3* xn8, __nv_bfloat16* msa,
                    const float* lnS, const float* lnO,
                    const __nv_fp8_e4m3* w1t, const __nv_fp8_e4m3* w2t,
                    const float* b1, const float* b2, float s1, float s2,
                    size_t rows, unsigned* ovf, cudaStream_t stream);

}  // namespace af2_msa_ada
#endif
