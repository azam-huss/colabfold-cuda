// ef2mx8.h - Standalone GeForce RTX 5090 (sm_120a, 170 SMs) 0-BYTE MXFP8 unit-scale (kind::mxf8f6f4)
// acceleration for cf-ef2 (Cycle 015 M3):
//   1) mx8Tri12K: unit-scale (0x7F7F7F7Fu) triContractTN replacement for np > 512
//   2) triIn8K256Mxu: unit-scale (0x7F7F) copy of f8t::triIn8K256<4,2,1,3,PT,false>
//   3) transitionUpF8MxuK: unit-scale (0x7F7F) copy of tf8::transitionUpF8K<__nv_bfloat16,false>
//   4) ef2Trans1PE8_64_8WMxuK: unit-scale (0x7F7F) copy of ef2tr12::ef2Trans1PE8_64_8WK (6B ESMFold2-Fast)
//
// Strictly isolated to ef2/src/ef2mx8_tu.cu (0 SASS change to PRO 6000 188-SM kernels, fp8tri.cu,
// transf8.cuh, af3/, msap, bioemu2, or build.sh). Opt-in via --define=LF_EF2_MX8_SM12=1.
#pragma once
#ifndef LF_EF2_MX8_SM12
#define LF_EF2_MX8_SM12 0
#endif
#ifndef LF_EF2_MX8TRI12_TAIL
#define LF_EF2_MX8TRI12_TAIL 1
#endif
#if LF_EF2_MX8_SM12
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstddef>
#include <cstdint>

namespace ef2mx8 {
constexpr int READY_48K = 1 << 0;
constexpr int READY_72K = 1 << 1;
constexpr int READY_TRIIN = 1 << 2;
constexpr int READY_TRANS = 1 << 3;
constexpr int READY_EF2TR12 = 1 << 4;

// Strict GeForce RTX 5090 SKU gate (cc == 120 && sms == 170 && "GeForce" in name).
// Cached per device outside CUDA graph capture.
bool geforce12();
int initMask(cudaStream_t stream = nullptr);
void warm(cudaStream_t stream = nullptr);

// Returns 64-aligned Lp on GeForce RTX 5090 for L >= 640 (avoids ldA % 64 != 0 thrash cliff
// in mx8Tri12K while keeping np == ld == Lp and 0-BYTE exactness); else (L + 15) / 16 * 16.
int triPadLp(int L, cudaStream_t stream = nullptr);

// Unit-scale MXFP8 triContractTN (matches col-major fp8GemmTN for np > 512).
bool launchTriContract(int np, int ldA, size_t csA, int ldC, size_t csC, int C, float alpha,
                       const void* a, const void* b, __nv_bfloat16* p, cudaStream_t stream);

// Unit-scale MXFP8 triIn8K256<4,2,1,3,PT,false> (0-BYTE exact to f8t::triIn8K256 TILES4).
bool launchTriIn8_256(bool pairBf16, const float* pair, const float* mask,
                      const float* lnScale, const float* lnOffset,
                      const __nv_fp8_e4m3* Wt8, float alpha,
                      __nv_fp8_e4m3* a, __nv_fp8_e4m3* b, __nv_fp8_e4m3* t2,
                      int n, int np, size_t cs,
                      int ri0, int rJ, int rj0, size_t rsize, bool rT, int rab0, int rab1,
                      cudaStream_t stream);

// Unit-scale MXFP8 transitionUpF8K<__nv_bfloat16,false> (0-BYTE exact to tf8::transitionUpF8K).
bool launchTransitionUpF8(const float* x, const float* lnScale, const float* lnOffset,
                          const __nv_fp8_e4m3* W1f8, float invS,
                          __nv_fp8_e4m3* gated, size_t rows, int I,
                          cudaStream_t stream);

// Unit-scale MXFP8 ef2Trans1PE8_64_8WK (0-BYTE exact to ef2tr12::ef2Trans1PE8_64_8WK, 6B ESMFold2-Fast #1 kernel).
bool launchEf2Trans1P(const CUtensorMap& tmW1, const CUtensorMap& tmW2,
                      float invS1, float invS2,
                      __nv_bfloat16* pair, const float* lnScale, const float* lnOffset,
                      size_t rows, int I, unsigned* ovf, cudaStream_t stream);
}  // namespace ef2mx8
#endif
