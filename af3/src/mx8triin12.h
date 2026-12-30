// mx8triin12.h - GeForce/Spark Blackwell (sm_120a / sm_121a) MXFP8 (kind::mxf8f6f4, e4m3 + ue8m0/32, native f32 accum)
// L2-chunked 2-pass wide Triangle Input (C in {256, 320, 384, 448, 512}, T2=half): separate translation unit (mx8triin12_tu.cu)
// so af3.cu's unit is untouched and --define=LF_MXFP8_TRIIN_SM12=0 restores base SASS 100% bit-exact.
//
// Scope control:
//   -DLF_MXFP8_TRIIN_SM12=0 : compiled out (pure-SASS SHA-256 bit-exact opt-out)
//   -DLF_MXFP8_TRIIN_SM12=1 : active on sm_120a / sm_121a in `default` and `--fp8 --approx` (fp8Tensor()) for wide C >= 256;
//                             leaves C=128, --no-fp8*, --f32, and non-sm_120a/121a cards 100% untouched.
#pragma once
#ifndef LF_MX8TRI_LIVE_SM12
#define LF_MX8TRI_LIVE_SM12 1
#endif
#ifndef LF_MXFP8_TRIIN_SM12
#define LF_MXFP8_TRIIN_SM12 1      // (FoldBench, RTX PRO 6000, five wide models, seeds 42 and 43: share acceptable +0.29 [-0.78, +1.30] points)
#endif
#if LF_MXFP8_TRIIN_SM12
#ifndef LF_MXFP8_TRIIN_1P256_SM12
#define LF_MXFP8_TRIIN_1P256_SM12 1  // single-pass zero-scratch C=256 (0-ULP bit-exact to 2-pass mx8ti12<256>)
#endif
#ifndef LF_MXFP8_TRIIN_1PWIDE_SM12
#define LF_MXFP8_TRIIN_1PWIDE_SM12 1  // single-pass zero-scratch C in {320, 384, 512} (0-ULP bit-exact to 2-pass)
#endif
#ifndef LF_MXFP8_TRIIN_1PBIG_SM12
#define LF_MXFP8_TRIIN_1PBIG_SM12 1   // 1-CTA/SM BN=128 single-pass C in {384, 512} (BM=192/128, ST=3, 0 B spills)
#endif
#ifndef LF_MXFP8_TRIIN_1P448_SM12
#define LF_MXFP8_TRIIN_1P448_SM12 1   // one block an SM, one pass at 448 channels (BM=128 8w / BM=160 10w, three stages, no spills)
#endif
#ifndef LF_MXFP8_TRIIN_1P448_MIN_N
#ifdef LF_MXFP8_TRIIN_1PWIDE_MIN_N
#define LF_MXFP8_TRIIN_1P448_MIN_N LF_MXFP8_TRIIN_1PWIDE_MIN_N
#else
#define LF_MXFP8_TRIIN_1P448_MIN_N 304
#endif
#endif
#ifndef LF_MXFP8_TRIIN_1P448_BIG_MIN_N
#define LF_MXFP8_TRIIN_1P448_BIG_MIN_N 600
#endif
#ifndef LF_MXFP8_TRIIN_1PDEEP_SM12
#define LF_MXFP8_TRIIN_1PDEEP_SM12 0  // 0-ULP deep-ring C=512 BM=128 BN=128 4x4 ST=4 MINB=1 (98,880 B)
#endif
// An explicit common floor still controls all wide kernels (0 always uses one pass).
// The 384-channel kernel can be tuned separately.
#ifndef LF_MXFP8_TRIIN_1PWIDE_384_MIN_N
#ifdef LF_MXFP8_TRIIN_1PWIDE_MIN_N
#define LF_MXFP8_TRIIN_1PWIDE_384_MIN_N LF_MXFP8_TRIIN_1PWIDE_MIN_N
#elif LF_MXFP8_TRIIN_1PBIG_SM12
#define LF_MXFP8_TRIIN_1PWIDE_384_MIN_N 304
#else
#define LF_MXFP8_TRIIN_1PWIDE_384_MIN_N 448
#endif
#endif
#ifndef LF_MXFP8_TRIIN_1PWIDE_MIN_N
#define LF_MXFP8_TRIIN_1PWIDE_MIN_N 304
#endif
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace mx8ti12 {
constexpr uint32_t A_BYTES = 128u * 64u;
constexpr uint32_t B_BYTES = 128u * 64u;
constexpr uint32_t STG_BYTES = A_BYTES + B_BYTES;
constexpr size_t SMEM = 512u + (size_t)3 * STG_BYTES + 6 * 8;   // 49,712 B <= 50,176 B -> 2 CTAs/SM
#if LF_MXFP8_TRIIN_1P256_SM12
constexpr size_t SMEM_1P256 = 512u + (size_t)3 * (64u * 64u) + (size_t)4 * (128u * 64u) +
                              (size_t)8 * (2u * 8u * 32u) + 6u * 8u;  // 49,712 B <= 50,176 B -> 2 CTAs/SM
#endif
#if LF_MXFP8_TRIIN_1PWIDE_SM12
// Zero-sEpi single-pass wide triIn (sSfX overlays last TMA stage; register-shuffle a/b & t2 epilogues):
//   C=320: BM=96,  BN=128, 2x4=8w,  ST=2 -> 47,648 B <= 50,176 B (2 CTAs/SM)
//   C=384: 1PBIG=1: BM=192, BN=128, 3x4=12w, ST=3 -> 98,864 B (1 CTA/SM, 12w/SM); 1PBIG=0: BM=96, BN=64, 3x2=6w, ST=3 (2 CTAs/SM)
//   C=512: 1PBIG=1: BM=128, BN=128, 4x4=16w, ST=3 -> 90,672 B (1 CTA/SM, 16w/SM); 1PBIG=0: BM=64, BN=128, 2x4=8w, ST=2 (2 CTAs/SM)
constexpr size_t SMEM_1P320 = 512u + (size_t)2 * (128u * 64u) + (size_t)5 * (96u * 64u) + 4u * 8u;
#if LF_MXFP8_TRIIN_1PBIG_SM12
constexpr size_t SMEM_1P384 = 512u + (size_t)3 * (128u * 64u) + (size_t)6 * (192u * 64u) + 6u * 8u;
constexpr size_t SMEM_1P512 = 512u + (size_t)3 * (128u * 64u) + (size_t)8 * (128u * 64u) + 6u * 8u;
#if LF_MXFP8_TRIIN_1PDEEP_SM12
constexpr size_t SMEM_1P512D = 512u + (size_t)4 * (128u * 64u) + (size_t)8 * (128u * 64u) + 8u * 8u;  // 98,880 B <= 101,376 B
#endif
#else
constexpr size_t SMEM_1P384 = 512u + (size_t)3 * (64u * 64u)  + (size_t)6 * (96u * 64u) + 6u * 8u;
constexpr size_t SMEM_1P512 = 512u + (size_t)2 * (128u * 64u) + (size_t)8 * (64u * 64u) + 4u * 8u;
#endif
#endif
#if LF_MXFP8_TRIIN_1P448_SM12
// Zero-sEpi single-pass C=448 (BN=128, WN=64, 2 warps across N — reuses stock 32-col packTriInMx8K unchanged):
//   BM=128 (4x2=8w,  ST=3): 82,480 B <= 101,376 B (1 CTA/SM, used for n in [304, 599])
//   BM=160 (5x2=10w, ST=3): 96,816 B <= 101,376 B (1 CTA/SM, used for n >= 600)
constexpr size_t SMEM_1P448_128 = 512u + (size_t)3 * (128u * 64u) + (size_t)7 * (128u * 64u) + 6u * 8u;
constexpr size_t SMEM_1P448_160 = 512u + (size_t)3 * (128u * 64u) + (size_t)7 * (160u * 64u) + 6u * 8u;
constexpr int WIDTH_BIT_448_160 = 1 << 14;
#endif
constexpr size_t CHUNK_X8_BYTES = 16ull << 20;                  // 16 MB L2-hot X8 chunk (<= 16% of RTX 5090 L2)

// A width whose shared-memory setup fails falls back before its weights are packed.
// The caller checks C in {256,320,384,448,512} before indexing this mask.
// Keep the short-input two-pass setup independent of the one-pass kernel.
constexpr int widthBit(int C, bool shortWide = false) { return 1 << (C / 64 + (shortWide ? 5 : 0)); }
constexpr int WIDTH_BIT_512_DEEP = 1 << 15;
int readyMask();

// Encodes a 2D SWIZZLE_64B TMA descriptor for packed weight tensor w8 [ntot*128, C].
bool encodeWeightMap(CUtensorMap* out, const uint8_t* w8, int C);
bool encodeWeightMap2P(CUtensorMap* out, const uint8_t* w8, int C);

// Packs Wp[C, 2C], Wgate[C, 2C], Wgl[C, C] -> MXFP8 w8[ntot*128, C] + sfW[ntot, C/64, 128] uint16.
// Zero padding on C=320 and C=448. Elementwise !isfinite check traps into *ovf.
void packWeights(const half* Wp, const half* Wgate, const half* Wgl,
                 uint8_t* w8, uint16_t* sfW, int C, unsigned* ovf, cudaStream_t stream);

// At C=320,384,512, null x8 requests the one-pass kernel when enabled.
// A non-null x8 selects L2-chunked 2-pass MXFP8 wide triIn:
//   1) lnQuantPlaneMx8K<C, TR, PT>: LayerNorm(pair) + KITE pre-fmaxf !isfinite + per-32 UE8M0 MXFP8 quant -> x8 + sfX
//   2) mx8TriInGemm2PK<C, TR>: 2D-TMA SWIZZLE_64B 128x128x64 2-CTA/SM QMMA.SF -> gated e4m3 a8, b8 + half t2
bool launch(bool pairBf16, bool tr, int C,
            const float* pair, const float* mask, const float* lnScale, const float* lnOffset,
            const CUtensorMap* tmW, const uint16_t* sfW,
            uint8_t* x8, uint16_t* sfX, int rChunk,
            __nv_fp8_e4m3* a8, __nv_fp8_e4m3* b8, half* t2,
            int n, int np, size_t cs, int liveAb, unsigned* ovf, cudaStream_t stream, bool useDeep = false);
}  // namespace mx8ti12
#endif
