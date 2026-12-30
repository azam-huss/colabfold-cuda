// ef2mx8_tu.cu - Standalone GeForce RTX 5090 (sm_120a, 170 SMs) 0-BYTE MXFP8 unit-scale TU for cf-ef2.
// Auto-compiled by build.sh into cf-ef2 only (msap/bioemu2/af3 untouched). Leaves fp8tri.cu and
// transf8.cuh completely untouched so 188-SM RTX PRO 6000 SASS is bit-identical to upstream/faster.
#include "ef2mx8.h"
#if LF_EF2_MX8_SM12
#include <atomic>
#include <cstring>
#include <mutex>
#include <type_traits>
#include "../../af3/src/fp8smem.cuh"

namespace ef2mx8 {
namespace {
using F8 = __nv_fp8_e4m3;

constexpr int SMEM_36K = 3 * (64 + 128) * 64;   // 36,864 B (64x128x64, 3 stages, 2 CTAs/SM)
constexpr int SMEM_48K = 3 * (128 + 128) * 64;  // 49,152 B (128x128x64, 3 stages, 2 CTAs/SM)
constexpr int SMEM_72K = 3 * (128 + 256) * 64;  // 73,728 B (128x256x64, 3 stages, 1 CTA/SM)

constexpr int C256 = 256;
constexpr int TI_NC = 16, TI_CH = 8, TI_KS = 8, TI_WARPS = 4, TI_MT = 2, TI_R = 128, TI_NTH = 128;
constexpr int TI_LDT = TI_R + 8;
constexpr size_t TI_STAGE = (size_t)2 * TI_NC * C256;     // 8,192 B
constexpr size_t TI_SMEM = (size_t)TI_R * C256;           // 32,768 B (max of rows=32768, 2*STAGE+tail=20480)

constexpr int TR_WARPS = 8, TR_R = 128, TR_XR = 32, TR_ROUNDS = 4, TR_LDX = C256 + 8;
constexpr int TR_NC = 32, TR_LDW = C256 + 16, TR_LDO = TR_NC + 16;
constexpr size_t TR_XS = (size_t)TR_XR * TR_LDX * 2;
constexpr size_t TR_STAGE = (size_t)2 * TR_NC * TR_LDW;
constexpr size_t TR_SMEM = 2 * TR_STAGE + (size_t)TR_WARPS * 16 * TR_LDO;
static_assert(TR_XS <= TR_STAGE, "the normed rows fit in a stage");

constexpr int TR12_BM = 64, TR12_KC = 4, TR12_NST = 3, TR12_NW = 8;
constexpr int TR12_RM = 16, TR12_W2_TILE_N = 128, TR12_W2_NTILES = 2, TR12_W2_WN = 64, TR12_NT_W2 = 16;
constexpr int TR12_W_STG = 128 * 64;
constexpr size_t TR12_OFF_W   = 0;
constexpr size_t TR12_OFF_SX  = (size_t)TR12_NST * TR12_W_STG;
constexpr size_t TR12_OFF_SH  = TR12_OFF_SX + (size_t)TR12_KC * TR12_BM * 64;
constexpr size_t TR12_OFF_BAR = (TR12_OFF_SH + (size_t)TR12_BM * 64 + 15u) & ~size_t(15);
constexpr size_t TR12_SMEM    = TR12_OFF_BAR + (size_t)2 * TR12_NST * 8 + 512;
static_assert(TR12_SMEM == 45616 && TR12_SMEM <= 49152, "ef2Trans1P 2 CTA/SM SMEM budget");

#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
#define LF_EF2_MX8_DEV 1
#else
#define LF_EF2_MX8_DEV 0
#endif

__global__ void ef2Mx8ProbeK(int* out) {
#if LF_EF2_MX8_DEV
  __shared__ int s[512];
  s[threadIdx.x & 511] = (int)threadIdx.x;
  __syncthreads();
  if (out) *out = s[threadIdx.x & 511];
#else
  (void)out;
#endif
}

#if LF_EF2_MX8_DEV
__device__ __forceinline__ uint32_t su(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cpAsync16(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpAsync16p(void* dst, const void* src, bool valid) {
  cpAsync16(su(dst), src, valid);
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4p(uint32_t* r, const void* p) {
  ldsm4(r, su(p));
}
__device__ __forceinline__ void mx8UnitArg(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t unit) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %10, {0,0};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(unit));
}
__device__ __forceinline__ void mx8UnitImm(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("{\n .reg .b32 s;\n mov.b32 s, 0x7F7F;\n "
               "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, s, {0,0}, s, {0,0};\n}"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t sw64(int r, int c16) {
  return (uint32_t)(r * 64 + ((c16 ^ ((r >> 1) & 3)) << 4));
}
__device__ __forceinline__ int swx256(int r, int c) {
  return r * C256 + ((((c >> 4) ^ r) & 15) << 4) + (c & 15);
}
template <int BN> __device__ __forceinline__ int epIdx(int r, int col) {
  const int c8 = col >> 3, ci = col & 7;
  return r * BN + ((c8 ^ (r & 7)) << 3) + ci;
}
__device__ __forceinline__ float sigmH(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ uint32_t h2e4(uint32_t h) {
  __half2_raw r;
  r.x = (unsigned short)(h & 0xFFFF);
  r.y = (unsigned short)(h >> 16);
  return __nv_cvt_halfraw2_to_fp8x2(r, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ void t2St(F8* p, float x, float y) {
  *reinterpret_cast<unsigned short*>(p) = __nv_cvt_float2_to_fp8x2(make_float2(x, y), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ uint32_t f8x4(const half* p) {
  uint2 v = *reinterpret_cast<const uint2*>(p);
  float2 f0 = __half22float2(*reinterpret_cast<half2*>(&v.x));
  float2 f1 = __half22float2(*reinterpret_cast<half2*>(&v.y));
  __nv_fp8x2_e4m3 lo(f0), hi(f1);
  return (uint32_t)lo.__x | ((uint32_t)hi.__x << 16);
}
__device__ __forceinline__ void ldB8(uint32_t* fb, const unsigned char* Ws, int ks, int lane) {
  const int n = (lane & 7) + ((lane >> 4) << 3);
  ldsm4p(fb, Ws + swx256(n, ks * 32 + ((lane >> 3) & 1) * 16));
}
__device__ __forceinline__ void ldA8(uint32_t* xa, const unsigned char* Xs, int r0, int ks, int lane) {
  ldsm4p(xa, Xs + swx256(r0 + (lane & 15), ks * 32 + (lane >> 4) * 16));
}
__device__ __forceinline__ void mb_init(uint32_t b, int c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(c) : "memory");
}
__device__ __forceinline__ void mb_expect(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t b, uint32_t par) {
  asm volatile("{\n .reg .pred P1;\n L_mb_%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra D_mb_%=;\n bra L_mb_%=;\n D_mb_%=:\n }\n"
               :: "r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void fence_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ float siluT(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return x * fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ uint32_t e4x2(float a, float b) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ uint32_t e4x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
#endif

// ---- 1) Unit-scale MXFP8 triContractTN (exact match to PR #1240 mx8Tri12K) ----
template <int BM, int BN, int WM, int WN, int STAGES, int MINB, int GROUP_M = 8>
__global__ void __launch_bounds__(WM * WN * 32, MINB)
mx8Tri12K(const uint8_t* __restrict__ A, const uint8_t* __restrict__ B, __nv_bfloat16* __restrict__ C,
          int np, int ldA, int ldC, size_t strideA, size_t strideC, float alpha, uint32_t unit) {
#if LF_EF2_MX8_DEV
  constexpr int BK = 64, NTH = WM * WN * 32, RM = BM / WM, RN = BN / WN, MT = RM / 16, NT = RN / 8, K_STEPS = BK / 32;
  constexpr uint32_t A_BYTES = (uint32_t)(BM * BK), B_BYTES = (uint32_t)(BN * BK), STAGE = A_BYTES + B_BYTES;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t sb = su(smem);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp / WN, wn = warp % WN, batch = (int)blockIdx.z;
  const int numM = (np + BM - 1) / BM, numN = (np + BN - 1) / BN, lin = (int)blockIdx.x;
  const int grpTiles = GROUP_M * numN, grpId = lin / grpTiles, firstM = grpId * GROUP_M;
  const int grpM = (numM - firstM < GROUP_M) ? (numM - firstM) : GROUP_M;
  const int inGrp = lin - grpId * grpTiles;
  const int m0 = (firstM + (inGrp % grpM)) * BM, n0 = (inGrp / grpM) * BN;
  const uint8_t* Ab = A + (size_t)batch * strideA;
  const uint8_t* Bb = B + (size_t)batch * strideA;

  constexpr int A_CH = (BM * BK) / 16, B_CH = (BN * BK) / 16;
  constexpr int A_PER = A_CH / NTH, B_PER = B_CH / NTH;
  static_assert(A_CH % NTH == 0 && B_CH % NTH == 0, "tile chunks divisible by threads");

  const uint8_t* aPtr[A_PER]; uint32_t aOff[A_PER]; bool aRowOk[A_PER];
#pragma unroll
  for (int i = 0; i < A_PER; ++i) {
    const int u = i * NTH + tid, r = u >> 2, c16 = u & 3, mr = m0 + r;
    aRowOk[i] = (mr < np);
    aPtr[i] = Ab + (size_t)(aRowOk[i] ? mr : 0) * ldA + (c16 << 4);
    aOff[i] = sw64(r, c16);
  }
  const uint8_t* bPtr[B_PER]; uint32_t bOff[B_PER]; bool bRowOk[B_PER];
#pragma unroll
  for (int i = 0; i < B_PER; ++i) {
    const int u = i * NTH + tid, r = u >> 2, c16 = u & 3, nr = n0 + r;
    bRowOk[i] = (nr < np);
    bPtr[i] = Bb + (size_t)(bRowOk[i] ? nr : 0) * ldA + (c16 << 4);
    bOff[i] = A_BYTES + sw64(r, c16);
  }
  auto issueFull = [&](int k0, int st) {
    const uint32_t stBase = sb + (uint32_t)st * STAGE;
#pragma unroll
    for (int i = 0; i < A_PER; ++i) cpAsync16(stBase + aOff[i], aPtr[i] + k0, aRowOk[i]);
#pragma unroll
    for (int i = 0; i < B_PER; ++i) cpAsync16(stBase + bOff[i], bPtr[i] + k0, bRowOk[i]);
    cpCommit();
  };
  auto issueTail = [&](int k0, int st) {
    const uint32_t stBase = sb + (uint32_t)st * STAGE;
#pragma unroll
    for (int i = 0; i < A_PER; ++i) {
      const int u = i * NTH + tid, c16 = u & 3;
      const bool ok = aRowOk[i] && (k0 + (c16 << 4) < np);
      cpAsync16(stBase + aOff[i], ok ? (aPtr[i] + k0) : Ab, ok);
    }
#pragma unroll
    for (int i = 0; i < B_PER; ++i) {
      const int u = i * NTH + tid, c16 = u & 3;
      const bool ok = bRowOk[i] && (k0 + (c16 << 4) < np);
      cpAsync16(stBase + bOff[i], ok ? (bPtr[i] + k0) : Bb, ok);
    }
    cpCommit();
  };
  const int nK = (np + BK - 1) / BK, fullK = np / BK;
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < fullK) issueFull(s * BK, s);
    else if (s < nK) issueTail(s * BK, s);
    else cpCommit();
  }
  float acc[MT][NT][4] = {};
  const int aRow = wm * RM + (lane & 15), aC16 = lane >> 4;
  const int bRow = wn * RN + (lane & 7) + ((lane >> 4) * 8), bC16 = (lane >> 3) & 1;
  for (int kt = 0; kt < nK; ++kt) {
    cpWait<STAGES - 2>();
    __syncthreads();
    const int nxt = kt + STAGES - 1;
    if (nxt < fullK) issueFull(nxt * BK, nxt % STAGES);
    else if (nxt < nK) issueTail(nxt * BK, nxt % STAGES);
    else cpCommit();
    const uint32_t aSt = sb + (uint32_t)(kt % STAGES) * STAGE, bSt = aSt + A_BYTES;
#pragma unroll
    for (int ks = 0; ks < K_STEPS; ++ks) {
      uint32_t af[MT][4];
#pragma unroll
      for (int mi = 0; mi < MT; ++mi) ldsm4(af[mi], aSt + sw64(aRow + mi * 16, ks * 2 + aC16));
      uint32_t bf[2][4];
      ldsm4(bf[0], bSt + sw64(bRow, ks * 2 + bC16));
#pragma unroll
      for (int nj = 0; nj < NT; nj += 2) {
        const int cur = (nj >> 1) & 1;
        if (nj + 2 < NT) ldsm4(bf[cur ^ 1], bSt + sw64(bRow + (nj + 2) * 8, ks * 2 + bC16));
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
          mx8UnitArg(acc[mi][nj],     af[mi], bf[cur][0], bf[cur][1], unit);
          mx8UnitArg(acc[mi][nj + 1], af[mi], bf[cur][2], bf[cur][3], unit);
        }
      }
    }
  }
  static_assert((size_t)BM * BN * 2 <= (size_t)STAGES * (BM + BN) * BK, "epilogue fits in smem");
  __syncthreads();
  __nv_bfloat16* ep = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
  for (int mi = 0; mi < MT; ++mi) {
    const int r0 = wm * RM + mi * 16 + g, r1 = r0 + 8;
#pragma unroll
    for (int nj = 0; nj < NT; ++nj) {
      const int c0 = wn * RN + nj * 8 + tig * 2;
      *reinterpret_cast<__nv_bfloat162*>(ep + epIdx<BN>(r0, c0)) =
          __floats2bfloat162_rn(alpha * acc[mi][nj][0], alpha * acc[mi][nj][1]);
      *reinterpret_cast<__nv_bfloat162*>(ep + epIdx<BN>(r1, c0)) =
          __floats2bfloat162_rn(alpha * acc[mi][nj][2], alpha * acc[mi][nj][3]);
    }
  }
  __syncthreads();
  __nv_bfloat16* Cb = C + (size_t)batch * strideC;
  constexpr int VECS_PER_ROW = BN / 8, TOT_VECS = BM * VECS_PER_ROW, EP_ITERS = TOT_VECS / NTH;
  static_assert(TOT_VECS % NTH == 0, "epilogue vectors divisible by threads");
#pragma unroll
  for (int i = 0; i < EP_ITERS; ++i) {
    const int v = i * NTH + tid, r = v / VECS_PER_ROW, c8 = v % VECS_PER_ROW;
    const int gr = m0 + r, gc = n0 + (c8 << 3);
    if (gr < np && gc + 7 < np)
      *reinterpret_cast<uint4*>(Cb + (size_t)gr * ldC + gc) = *reinterpret_cast<const uint4*>(ep + epIdx<BN>(r, c8 << 3));
  }
#else
  (void)A; (void)B; (void)C; (void)np; (void)ldA; (void)ldC; (void)strideA; (void)strideC; (void)alpha; (void)unit;
#endif
}

// ---- 2) Unit-scale MXFP8 triIn8K256Mxu (exact match to f8t::triIn8K256<4,2,1,3,PT,false>) ----
struct RectP { int i0, J, j0; size_t size; bool T; int ab0, ab1; };

template <class PT>
__global__ void __launch_bounds__(TI_NTH, 3)
triIn8K256MxuK(const float* __restrict__ pair, const float* __restrict__ mask,
                const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                const F8* __restrict__ Wt8, float alpha,
                F8* __restrict__ a, F8* __restrict__ b, F8* __restrict__ t2,
                int n, int np, size_t cs, RectP rm) {
#if LF_EF2_MX8_DEV
  const unsigned pp = rm.J ? (unsigned)rm.size : (unsigned)np * (unsigned)np;
  if (rm.J) cs = rm.size;
  const unsigned Jr = rm.J ? (unsigned)rm.J : (unsigned)np;
  auto pairOf = [&](unsigned q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = q, iq = u / Jr, i = rm.i0 + iq, j = rm.j0 + (u - iq * Jr);
    if (rm.T) { unsigned x = i; i = j; j = x; }
    return i < (unsigned)n && j < (unsigned)n ? (size_t)i * n + j : SIZE_MAX;
  };
  auto t2Row = [&](unsigned q) -> size_t {
    if (!rm.T) return q;
    unsigned u = q, iq = u / Jr;
    return (size_t)(u - iq * Jr) * (pp / Jr) + iq;
  };
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* Xs = smem;
  auto W0 = [&](int s) { return smem + s * TI_STAGE; };
  auto W1 = [&](int s) { return W0(s) + TI_NC * C256; };
  F8* Ta = (F8*)(smem + 2 * TI_STAGE);
  F8* Tb = Ta + TI_CH * TI_LDT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const unsigned row0 = blockIdx.x * TI_R;
  const int abSteps = C256 / TI_CH;
  const int ab0 = rm.ab0, nAb = (rm.ab1 < 0 ? abSteps : rm.ab1) - rm.ab0;
  const int steps = nAb + (t2 ? C256 / TI_NC / 2 : 0);
  auto stepOf = [&](int i) { return i < nAb ? ab0 + i : abSteps + (i - nAb); };
  constexpr int PIECES = TI_NC * (C256 / 16);
  auto issue = [&](int j, int st) {
    const size_t t0 = j < abSteps ? (size_t)j : (size_t)4 * C256 / TI_NC + 2 * (j - abSteps);
    const size_t t1 = j < abSteps ? (size_t)2 * C256 / TI_NC + j : t0 + 1;
    for (int t = (int)threadIdx.x; t < PIECES; t += TI_NTH) {
      const int nn = t / (C256 / 16), c = (t % (C256 / 16)) * 16;
      cpAsync16p(W0(st) + swx256(nn, c), Wt8 + (t0 * TI_NC + nn) * C256 + c, true);
      cpAsync16p(W1(st) + swx256(nn, c), Wt8 + (t1 * TI_NC + nn) * C256 + c, true);
    }
    cpCommit();
  };
  constexpr int K = C256 / 32, RPW = TI_R / TI_WARPS, B = 4;
  float sc[K], of[K];
#pragma unroll
  for (int k = 0; k < K; ++k) { sc[k] = lnScale[lane + 32 * k]; of[k] = lnOffset[lane + 32 * k]; }
  for (int base = 0; base < RPW; base += B) {
    PT w[B][K];
#pragma unroll
    for (int bi = 0; bi < B; ++bi) {
      const size_t row = pairOf(row0 + warp + (base + bi) * TI_WARPS);
      const PT* xp = reinterpret_cast<const PT*>(pair) + (row != SIZE_MAX ? row * C256 + lane : 0);
#pragma unroll
      for (int k = 0; k < K; ++k) w[bi][k] = row != SIZE_MAX ? xp[32 * k] : PT(0.f);
    }
#pragma unroll
    for (int bi = 0; bi < B; ++bi) {
      float v[K], s = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k) { v[k] = (float)w[bi][k]; s += v[k]; }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      const float mean = s / C256;
      float q = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k) { const float d = v[k] - mean; q += d * d; }
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
      const float inv = rsqrtf(q / C256 + 1e-5f);
      const int r = warp + (base + bi) * TI_WARPS;
#pragma unroll
      for (int k = 0; k < K; ++k) {
        const int c = lane + 32 * k;
        const float y = ((v[k] - mean) * inv * sc[k] + of[k]) * 16.f;
        Xs[swx256(r, c)] = (unsigned char)__nv_cvt_float_to_fp8(y, __NV_SATFINITE, __NV_E4M3);
      }
    }
  }
  __syncthreads();
  uint32_t xa[TI_MT][TI_KS][4];
#pragma unroll
  for (int mt = 0; mt < TI_MT; ++mt)
#pragma unroll
    for (int ks = 0; ks < TI_KS; ++ks) ldA8(xa[mt][ks], Xs, (warp * TI_MT + mt) * 16, ks, lane);
  __syncthreads();
  issue(stepOf(0), 0);

  const int lrBase = warp * (16 * TI_MT) + g;
  float m0[TI_MT], m1[TI_MT];
#pragma unroll
  for (int mt = 0; mt < TI_MT; ++mt) {
    const int lr0 = lrBase + mt * 16, lr1 = lr0 + 8;
    const size_t pr0 = pairOf(row0 + lr0), pr1 = pairOf(row0 + lr1);
    m0[mt] = pr0 != SIZE_MAX ? (mask ? mask[pr0] : 1.f) : 0.f;
    m1[mt] = pr1 != SIZE_MAX ? (mask ? mask[pr1] : 1.f) : 0.f;
  }
  for (int it = 0; it < steps; ++it) {
    const int j = stepOf(it), st = it & 1;
    const bool gating = j >= abSteps;
    cpWait<0>();
    __syncthreads();
    if (it + 1 < steps) issue(stepOf(it + 1), st ^ 1);
    const unsigned char *w0 = W0(st), *w1 = W1(st);
    float p[TI_MT][TI_NC / 8][4] = {}, q[TI_MT][TI_NC / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < TI_KS; ++ks) {
      uint32_t f0[4], f1[4];
      ldB8(f0, w0, ks, lane);
      ldB8(f1, w1, ks, lane);
#pragma unroll
      for (int mt = 0; mt < TI_MT; ++mt) {
        mx8UnitImm(p[mt][0], xa[mt][ks], f0[0], f0[1]);
        mx8UnitImm(p[mt][1], xa[mt][ks], f0[2], f0[3]);
        mx8UnitImm(q[mt][0], xa[mt][ks], f1[0], f1[1]);
        mx8UnitImm(q[mt][1], xa[mt][ks], f1[2], f1[3]);
      }
    }
#pragma unroll
    for (int mt = 0; mt < TI_MT; ++mt)
#pragma unroll
      for (int nt = 0; nt < TI_NC / 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) { p[mt][nt][e] *= alpha; q[mt][nt][e] *= alpha; }
    if (gating) {
      const int c0 = 2 * (j - abSteps) * TI_NC;
      if (!rm.T) {
        half* Ys = reinterpret_cast<half*>(smem + 2 * TI_STAGE) + warp * 16 * 32;
        const int sw0 = (g >> 1) & 3;
#pragma unroll
        for (int mt = 0; mt < TI_MT; ++mt) {
#pragma unroll
          for (int nt = 0; nt < TI_NC / 8; ++nt) {
            const int c8p = (nt ^ sw0) * 8 + tig * 2, c8q = ((nt + 2) ^ sw0) * 8 + tig * 2;
            *reinterpret_cast<half2*>(Ys + g * 32 + c8p) = __floats2half2_rn(p[mt][nt][0], p[mt][nt][1]);
            *reinterpret_cast<half2*>(Ys + (g + 8) * 32 + c8p) = __floats2half2_rn(p[mt][nt][2], p[mt][nt][3]);
            *reinterpret_cast<half2*>(Ys + g * 32 + c8q) = __floats2half2_rn(q[mt][nt][0], q[mt][nt][1]);
            *reinterpret_cast<half2*>(Ys + (g + 8) * 32 + c8q) = __floats2half2_rn(q[mt][nt][2], q[mt][nt][3]);
          }
          __syncwarp();
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int r = i * 8 + g, c = tig * 8, csw = (tig ^ sw0) * 8;
            const unsigned qa = row0 + (warp * TI_MT + mt) * 16 + r;
            if (qa < pp) {
              const uint4 h = *reinterpret_cast<const uint4*>(Ys + r * 32 + csw);
              *reinterpret_cast<uint2*>(t2 + (size_t)qa * C256 + c0 + c) =
                  make_uint2(h2e4(h.x) | h2e4(h.y) << 16, h2e4(h.z) | h2e4(h.w) << 16);
            }
          }
          __syncwarp();
        }
      } else {
#pragma unroll
        for (int mt = 0; mt < TI_MT; ++mt) {
          const int lr0 = lrBase + mt * 16, lr1 = lr0 + 8;
#pragma unroll
          for (int nt = 0; nt < TI_NC / 8; ++nt) {
            const int c = c0 + nt * 8 + tig * 2;
            const unsigned qa = row0 + lr0, qb = row0 + lr1;
            const size_t ra = t2Row(qa), rb = t2Row(qb);
            if (qa < pp) t2St(t2 + ra * C256 + c, p[mt][nt][0], p[mt][nt][1]);
            if (qb < pp) t2St(t2 + rb * C256 + c, p[mt][nt][2], p[mt][nt][3]);
            if (qa < pp) t2St(t2 + ra * C256 + c + TI_NC, q[mt][nt][0], q[mt][nt][1]);
            if (qb < pp) t2St(t2 + rb * C256 + c + TI_NC, q[mt][nt][2], q[mt][nt][3]);
          }
        }
      }
    } else {
#pragma unroll
      for (int mt = 0; mt < TI_MT; ++mt) {
        const int lr0 = lrBase + mt * 16, lr1 = lr0 + 8;
#pragma unroll
        for (int nt = 0; nt < TI_NC / 8; ++nt) {
          const int ch = nt * 4 + tig;
          Ta[ch * TI_LDT + lr0] = F8(p[mt][nt][0] * sigmH(q[mt][nt][0]) * m0[mt]);
          Tb[ch * TI_LDT + lr0] = F8(p[mt][nt][1] * sigmH(q[mt][nt][1]) * m0[mt]);
          Ta[ch * TI_LDT + lr1] = F8(p[mt][nt][2] * sigmH(q[mt][nt][2]) * m1[mt]);
          Tb[ch * TI_LDT + lr1] = F8(p[mt][nt][3] * sigmH(q[mt][nt][3]) * m1[mt]);
        }
      }
      __syncthreads();
      for (int t = (int)threadIdx.x; t < TI_CH * (TI_R / 8); t += TI_NTH) {
        const int ch = t / (TI_R / 8), rr = (t % (TI_R / 8)) * 8;
        const unsigned row = row0 + rr;
        if (row < cs) {
          const size_t at = (size_t)(j * TI_CH + ch) * cs + row;
          if (a) *reinterpret_cast<uint2*>(a + at) = *reinterpret_cast<const uint2*>(Ta + ch * TI_LDT + rr);
          if (b) *reinterpret_cast<uint2*>(b + at) = *reinterpret_cast<const uint2*>(Tb + ch * TI_LDT + rr);
        }
      }
    }
  }
#else
  (void)pair; (void)mask; (void)lnScale; (void)lnOffset; (void)Wt8; (void)alpha;
  (void)a; (void)b; (void)t2; (void)n; (void)np; (void)cs; (void)rm;
#endif
}

// ---- 3) Unit-scale MXFP8 transitionUpF8MxuK (exact match to tf8::transitionUpF8K<__nv_bfloat16, false>) ----
__global__ void __launch_bounds__(TR_WARPS * 32, 2)
transitionUpF8MxuK(const float* __restrict__ x, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                   const F8* __restrict__ W1f8, float invS, F8* __restrict__ gated, size_t rows, int I) {
#if LF_EF2_MX8_DEV
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* stages = smem;
  half* Xs = reinterpret_cast<half*>(smem + TR_STAGE);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t row0 = (size_t)blockIdx.x * TR_R;
  const int chunks = I / TR_NC;
  auto issue = [&](int j, int st) {
    const unsigned char* src = reinterpret_cast<const unsigned char*>(W1f8) + (size_t)j * 2 * TR_NC * C256;
    unsigned char* dst = stages + st * TR_STAGE;
#pragma unroll
    for (int it = 0; it < (2 * TR_NC * C256 / 16) / (TR_WARPS * 32); ++it) {
      const int piece = it * TR_WARPS * 32 + threadIdx.x, row = piece / (C256 / 16), col = (piece % (C256 / 16)) * 16;
      cpAsync16p(dst + row * TR_LDW + col, src + (size_t)row * C256 + col, true);
    }
    cpCommit();
  };
  issue(0, 0);
  uint32_t xa[C256 / 32][4];
  constexpr int RPW = TR_XR / TR_WARPS;  // 4 rows/warp/round
  float sc[8], of[8];
  const int chBase = lane * 8;
  *reinterpret_cast<float4*>(sc)     = *reinterpret_cast<const float4*>(lnScale + chBase);
  *reinterpret_cast<float4*>(sc + 4) = *reinterpret_cast<const float4*>(lnScale + chBase + 4);
  *reinterpret_cast<float4*>(of)     = *reinterpret_cast<const float4*>(lnOffset + chBase);
  *reinterpret_cast<float4*>(of + 4) = *reinterpret_cast<const float4*>(lnOffset + chBase + 4);

#pragma unroll 1
  for (int rd = 0; rd < TR_ROUNDS; ++rd) {
    uint4 w[RPW];
#pragma unroll
    for (int bi = 0; bi < RPW; ++bi) {
      const size_t row = row0 + (size_t)rd * TR_XR + (size_t)(warp + bi * TR_WARPS);
      w[bi] = row < rows ? *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(x) + row * C256 + chBase)
                         : make_uint4(0u, 0u, 0u, 0u);
    }
#pragma unroll
    for (int bi = 0; bi < RPW; ++bi) {
      const __nv_bfloat16* h = reinterpret_cast<const __nv_bfloat16*>(&w[bi]);
      float v[8];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(h + 2 * e));
        v[2 * e] = f.x; v[2 * e + 1] = f.y;
      }
      float s = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) s += v[k];
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      const float mean = s / C256;
      float q = 0.f;
#pragma unroll
      for (int k = 0; k < 8; ++k) { const float d = v[k] - mean; q += d * d; }
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
      const float inv = rsqrtf(q / C256 + 1e-5f);
      const int r = warp + bi * TR_WARPS;
      uint4 o4; half2* oh = reinterpret_cast<half2*>(&o4);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        oh[e] = __floats2half2_rn((v[2 * e] - mean) * inv * sc[2 * e] + of[2 * e],
                                  (v[2 * e + 1] - mean) * inv * sc[2 * e + 1] + of[2 * e + 1]);
      }
      *reinterpret_cast<uint4*>(Xs + r * TR_LDX + chBase) = o4;
    }
    __syncthreads();
    if (warp * 16 / TR_XR == rd) {
      const half* ra = Xs + (warp * 16 - rd * TR_XR + g) * TR_LDX;
      const half* rb = ra + 8 * TR_LDX;
#pragma unroll
      for (int ks = 0; ks < C256 / 32; ++ks) {
        const int k = ks * 32 + tig * 4;
        xa[ks][0] = f8x4(ra + k); xa[ks][1] = f8x4(rb + k);
        xa[ks][2] = f8x4(ra + k + 16); xa[ks][3] = f8x4(rb + k + 16);
      }
    }
    __syncthreads();
  }
  for (int j = 0; j < chunks; ++j) {
    const int st = j & 1;
    cpWait<0>();
    __syncthreads();
    if (j + 1 < chunks) issue(j + 1, st ^ 1);
    const unsigned char* Wa = stages + st * TR_STAGE;
    const unsigned char* Wb = Wa + TR_NC * TR_LDW;
    unsigned char* Os = smem + 2 * TR_STAGE + (size_t)warp * 16 * TR_LDO;
    float ha[TR_NC / 8][4] = {}, hb[TR_NC / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < C256 / 32; ++ks) {
#pragma unroll
      for (int nt = 0; nt < TR_NC / 8; ++nt) {
        const int m = lane >> 3;
        const unsigned char* src = (m < 2 ? Wa : Wb) + (nt * 8 + (lane & 7)) * TR_LDW + ks * 32 + (m & 1) * 16;
        uint32_t f[4];
        ldsm4p(f, src);
        mx8UnitImm(ha[nt], xa[ks], f[0], f[1]);
        mx8UnitImm(hb[nt], xa[ks], f[2], f[3]);
      }
    }
#pragma unroll
    for (int nt = 0; nt < TR_NC / 8; ++nt) {
      auto gate = [&](int e) { const float va = ha[nt][e] * invS, vb = hb[nt][e] * invS; return va * sigmH(va) * vb; };
      const int c = nt * 8 + tig * 2;
      *reinterpret_cast<__nv_fp8x2_e4m3*>(Os + g * TR_LDO + c) = __nv_fp8x2_e4m3(make_float2(gate(0), gate(1)));
      *reinterpret_cast<__nv_fp8x2_e4m3*>(Os + (g + 8) * TR_LDO + c) = __nv_fp8x2_e4m3(make_float2(gate(2), gate(3)));
    }
    __syncwarp();
    const int orow = lane >> 1, ocol = (lane & 1) * 16;
    const size_t row = row0 + (size_t)warp * 16 + (size_t)orow;
    if (row < rows)
      *reinterpret_cast<uint4*>(gated + row * I + j * TR_NC + ocol) =
          *reinterpret_cast<const uint4*>(Os + orow * TR_LDO + ocol);
    __syncwarp();
  }
#else
  (void)x; (void)lnScale; (void)lnOffset; (void)W1f8; (void)invS; (void)gated; (void)rows; (void)I;
#endif
}

// ---- 4) Unit-scale MXFP8 ef2Trans1PE8_64_8WMxuK (exact match to ef2tr12::ef2Trans1PE8_64_8WK, 6B ESMFold2-Fast) ----
__global__ void __launch_bounds__(256, 2)
ef2Trans1PE8_64_8WMxuK(const __grid_constant__ CUtensorMap tmW1, const __grid_constant__ CUtensorMap tmW2,
                       float invS1, float invS2,
                       __nv_bfloat16* pair, const float* lnScale, const float* lnOffset,
                       size_t rows, int I, unsigned* ovf) {
#if LF_EF2_MX8_DEV
  using B16 = __nv_bfloat16;
  using B162 = __nv_bfloat162;
  constexpr int C = C256, BM = TR12_BM, KC = TR12_KC, NST = TR12_NST, NW = TR12_NW, RM = TR12_RM;
  constexpr int W2_TILE_N = TR12_W2_TILE_N, W2_NTILES = TR12_W2_NTILES, W2_WN = TR12_W2_WN, NT_W2 = TR12_NT_W2, W_STG = TR12_W_STG;
  constexpr int TILES_PER_CH = KC + W2_NTILES;

  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw), pad = (512u - (s0 & 511u)) & 511u, sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t sW_u = sbase + (uint32_t)TR12_OFF_W;
  const uint32_t sX_u = sbase + (uint32_t)TR12_OFF_SX;
  const uint32_t sH_u = sbase + (uint32_t)TR12_OFF_SH;
  const uint32_t bars = sbase + (uint32_t)TR12_OFF_BAR;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const size_t row0 = (size_t)blockIdx.x * BM;
  const int nch = I / 64, totalTiles = nch * TILES_PER_CH;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (NST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issueTile = [&](int tileIdx, int s) {
    const int j = tileIdx / TILES_PER_CH, sub = tileIdx - j * TILES_PER_CH;
    const uint32_t d = sW_u + (uint32_t)(s * W_STG), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, (uint32_t)W_STG);
    if (sub < KC) tma2(d, &tmW1, fb, sub * 64, j * 128);
    else          tma2(d, &tmW2, fb, j * 64, (sub - KC) * W2_TILE_N);
  };
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) { if (s < totalTiles) issueTile(s, s); }
  }

  bool bad = false;
  {
    constexpr int RPW = BM / NW;
    const float4 scA = __ldg(reinterpret_cast<const float4*>(lnScale  + lane * 8));
    const float4 scB = __ldg(reinterpret_cast<const float4*>(lnScale  + lane * 8 + 4));
    const float4 ofA = __ldg(reinterpret_cast<const float4*>(lnOffset + lane * 8));
    const float4 ofB = __ldg(reinterpret_cast<const float4*>(lnOffset + lane * 8 + 4));
    const float sc[8] = { scA.x, scA.y, scA.z, scA.w, scB.x, scB.y, scB.z, scB.w };
    const float of[8] = { ofA.x, ofA.y, ofA.z, ofA.w, ofB.x, ofB.y, ofB.z, ofB.w };
    const int kc = lane >> 3, sub8 = lane & 7, ch16 = sub8 >> 1;
#pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
      const int rl = warp * RPW + r;
      const size_t gr = row0 + (size_t)rl;
      const bool liveRow = (gr < rows);
      float v[8], sum = 0.f;
      bool nfIn = false;
      if (liveRow) {
        const uint4 u = reinterpret_cast<const uint4*>(pair + gr * (size_t)C)[lane];
        const uint32_t w[4] = { u.x, u.y, u.z, u.w };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f = __bfloat1622float2(*reinterpret_cast<const B162*>(&w[i]));
          v[2 * i] = f.x; v[2 * i + 1] = f.y;
          nfIn |= !(isfinite(f.x) && isfinite(f.y));
          sum += f.x + f.y;
        }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = 0.f;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum * (1.f / 256.f);
      float qd = 0.f;
      if (liveRow) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { const float d = v[i] - mean; qd = fmaf(d, d, qd); }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
      const bool badStat = liveRow && (nfIn || !isfinite(mean) || !isfinite(qd));
      const float inv = rsqrtf(qd * (1.f / 256.f) + 1e-5f);
      float y[8];
      bool nfY = badStat;
      if (liveRow) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { y[i] = fmaf((v[i] - mean) * inv, sc[i], of[i]); nfY |= !isfinite(y[i]); }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) y[i] = 0.f;
      }
      if (__any_sync(~0u, nfY)) { if (lane == 0 && ovf) atomicExch(ovf, 1u); }
      const uint32_t qlo = liveRow ? e4x4(y[0], y[1], y[2], y[3]) : 0u;
      const uint32_t qhi = liveRow ? e4x4(y[4], y[5], y[6], y[7]) : 0u;
      const int sw = ((ch16 ^ ((rl >> 1) & 3)) << 4) + ((sub8 & 1) << 3);
      *reinterpret_cast<uint2*>(sg + TR12_OFF_SX + (size_t)kc * BM * 64 + rl * 64 + sw) = make_uint2(qlo, qhi);
    }
  }
  __syncthreads();

  float acc[NT_W2][4] = {};
  auto offA = [&](int kk) -> uint32_t {
    const int row = wm * RM + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int rowBase, int kk) -> uint32_t {
    const int row = rowBase + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  const int colOff0 = ((t & 1) << 3) | ((t & 2) << 1);
  int tileIdx = 0;
  auto stepWaitPrefetch = [&](int& sOut, uint32_t& phOut) {
    if (tid == 0 && tileIdx >= 1 && tileIdx - 1 + NST < totalTiles) {
      const int ps = (tileIdx - 1) % NST;
      mb_wait(bars + 8 * (NST + ps), (uint32_t)(((tileIdx - 1) / NST) & 1));
      issueTile(tileIdx - 1 + NST, ps);
    }
    __syncwarp();
    sOut = tileIdx % NST;
    phOut = (uint32_t)((tileIdx / NST) & 1);
    mb_wait(bars + 8 * sOut, phOut);
  };
  auto stepRelease = [&](int s) {
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (NST + s));
    ++tileIdx;
  };

  for (int j = 0; j < nch; ++j) {
    float ha[4][4] = {}, hb[4][4] = {};
    for (int kc = 0; kc < KC; ++kc) {
      int s; uint32_t ph;
      stepWaitPrefetch(s, ph);
      const uint32_t wT = sW_u + (uint32_t)(s * W_STG);
      const uint32_t xT = sX_u + (uint32_t)(kc * BM * 64);
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t aReg[4], b0[4], b1[4];
        ldsm4(aReg, xT + offA(kk));
        ldsm4(b0, wT + offB(wn * 64 + 0,  kk));
        ldsm4(b1, wT + offB(wn * 64 + 16, kk));
        mx8UnitImm(ha[0], aReg, b0[0], b0[1]);
        mx8UnitImm(ha[1], aReg, b0[2], b0[3]);
        mx8UnitImm(ha[2], aReg, b1[0], b1[1]);
        mx8UnitImm(ha[3], aReg, b1[2], b1[3]);
        ldsm4(b0, wT + offB(wn * 64 + 32, kk));
        ldsm4(b1, wT + offB(wn * 64 + 48, kk));
        mx8UnitImm(hb[0], aReg, b0[0], b0[1]);
        mx8UnitImm(hb[1], aReg, b0[2], b0[3]);
        mx8UnitImm(hb[2], aReg, b1[0], b1[1]);
        mx8UnitImm(hb[3], aReg, b1[2], b1[3]);
      }
      stepRelease(s);
    }
    {
      const int rl0 = wm * RM + g, rl1 = rl0 + 8;
      const size_t gr0 = row0 + (size_t)rl0, gr1 = row0 + (size_t)rl1;
      bool nfLo = false, nfHi = false;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float v0 = siluT(ha[k][0] * invS1) * (hb[k][0] * invS1);
        const float v1 = siluT(ha[k][1] * invS1) * (hb[k][1] * invS1);
        const float v2 = siluT(ha[k][2] * invS1) * (hb[k][2] * invS1);
        const float v3 = siluT(ha[k][3] * invS1) * (hb[k][3] * invS1);
        ha[k][0] = v0; ha[k][1] = v1; ha[k][2] = v2; ha[k][3] = v3;
        nfLo |= !(isfinite(v0) && isfinite(v1));
        nfHi |= !(isfinite(v2) && isfinite(v3));
      }
      if (__any_sync(~0u, ((gr0 < rows) && nfLo) || ((gr1 < rows) && nfHi))) { if (lane == 0 && ovf) atomicExch(ovf, 1u); }
      auto storeHRow = [&](int rl, int sub) {
        const uint32_t q0 = e4x2(ha[0][sub], ha[0][sub + 1]);
        const uint32_t q1 = e4x2(ha[1][sub], ha[1][sub + 1]);
        const uint32_t q2 = e4x2(ha[2][sub], ha[2][sub + 1]);
        const uint32_t q3 = e4x2(ha[3][sub], ha[3][sub + 1]);
        const uint32_t p01 = __shfl_xor_sync(~0u, (t & 1) ? q0 : q1, 1);
        const uint32_t p23 = __shfl_xor_sync(~0u, (t & 1) ? q2 : q3, 1);
        const uint32_t w0 = (t & 1) ? (p01 | (q1 << 16)) : (q0 | (p01 << 16));
        const uint32_t w1 = (t & 1) ? (p23 | (q3 << 16)) : (q2 | (p23 << 16));
        const int sw0 = ((wn * 2)     ^ ((rl >> 1) & 3)) << 4;
        const int sw1 = ((wn * 2 + 1) ^ ((rl >> 1) & 3)) << 4;
        *reinterpret_cast<uint32_t*>(sg + TR12_OFF_SH + rl * 64 + sw0 + colOff0) = w0;
        *reinterpret_cast<uint32_t*>(sg + TR12_OFF_SH + rl * 64 + sw1 + colOff0) = w1;
      };
      storeHRow(rl0, 0);
      storeHRow(rl1, 2);
    }
    auto pairBar = [&]() {
      if (wm == 0)      asm volatile("barrier.cta.sync 1, 64;\n" ::: "memory");
      else if (wm == 1) asm volatile("barrier.cta.sync 2, 64;\n" ::: "memory");
      else if (wm == 2) asm volatile("barrier.cta.sync 3, 64;\n" ::: "memory");
      else              asm volatile("barrier.cta.sync 4, 64;\n" ::: "memory");
    };
    pairBar();
    uint32_t hReg[2][4];
    ldsm4(hReg[0], sH_u + offA(0));
    ldsm4(hReg[1], sH_u + offA(1));
    pairBar();

    constexpr int W2_N8 = W2_WN / 8, W2_NP = W2_WN / 16;
    for (int wt = 0; wt < W2_NTILES; ++wt) {
      int s; uint32_t ph;
      stepWaitPrefetch(s, ph);
      const uint32_t wT = sW_u + (uint32_t)(s * W_STG);
#pragma unroll
      for (int p = 0; p < W2_NP; ++p) {
        const int nt0 = wt * W2_N8 + 2 * p;
        uint32_t b0[4];
        ldsm4(b0, wT + offB(wn * W2_WN + p * 16, 0));
        mx8UnitImm(acc[nt0],     hReg[0], b0[0], b0[1]);
        mx8UnitImm(acc[nt0 + 1], hReg[0], b0[2], b0[3]);
        ldsm4(b0, wT + offB(wn * W2_WN + p * 16, 1));
        mx8UnitImm(acc[nt0],     hReg[1], b0[0], b0[1]);
        mx8UnitImm(acc[nt0 + 1], hReg[1], b0[2], b0[3]);
      }
      stepRelease(s);
    }
  }
  __syncthreads();
  float* Ys = reinterpret_cast<float*>(sg) + warp * 16 * 32;
  constexpr int W2_N8 = W2_WN / 8, W2_Q32 = W2_WN / 32;
#pragma unroll
  for (int wt = 0; wt < W2_NTILES; ++wt) {
#pragma unroll
    for (int q = 0; q < W2_Q32; ++q) {
      const int ntBase = wt * W2_N8 + q * 4, colBase = wt * W2_TILE_N + wn * W2_WN + q * 32;
#pragma unroll
      for (int e8 = 0; e8 < 4; ++e8) {
        const int c = (e8 * 8 + 2 * t) ^ ((g & 3) << 3);
        *reinterpret_cast<float2*>(Ys + g * 32 + c)       = make_float2(acc[ntBase + e8][0] * invS2, acc[ntBase + e8][1] * invS2);
        *reinterpret_cast<float2*>(Ys + (g + 8) * 32 + c) = make_float2(acc[ntBase + e8][2] * invS2, acc[ntBase + e8][3] * invS2);
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int rl = i * 4 + (lane >> 3), cl = (lane & 7) * 4, clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
        const size_t row = row0 + (size_t)(wm * RM + rl);
        if (row < rows) {
          const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * 32 + clSw);
          uint2* dp = reinterpret_cast<uint2*>(pair + row * (size_t)C + colBase + cl);
          const uint2 cur = *dp;
          const float2 f0 = __bfloat1622float2(*reinterpret_cast<const B162*>(&cur.x));
          const float2 f1 = __bfloat1622float2(*reinterpret_cast<const B162*>(&cur.y));
          const float v0 = f0.x + a4.x, v1 = f0.y + a4.y, v2 = f1.x + a4.z, v3 = f1.y + a4.w;
          bad |= !(isfinite(v0) && isfinite(v1) && isfinite(v2) && isfinite(v3));
          const B162 o0 = __floats2bfloat162_rn(v0, v1), o1 = __floats2bfloat162_rn(v2, v3);
          uint2 out2; memcpy(&out2.x, &o0, 4); memcpy(&out2.y, &o1, 4);
          *dp = out2;
          bad |= (((((out2.x & 0x7f807f80u) + 0x00800080u) | ((out2.y & 0x7f807f80u) + 0x00800080u)) & 0x80008000u) != 0);
        }
      }
      __syncwarp();
    }
  }
  if (__any_sync(~0u, bad)) { if (lane == 0 && ovf) atomicExch(ovf, 1u); }
#else
  (void)tmW1; (void)tmW2; (void)invS1; (void)invS2;
  (void)pair; (void)lnScale; (void)lnOffset; (void)rows; (void)I; (void)ovf;
#endif
}

static std::atomic<int8_t> sGeForceCache[64]{};
static std::atomic<int> sMaskCache[64]{};
static std::mutex sInitMu;

int getMask(cudaStream_t stream) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void)cudaGetLastError(); return 0; }
  int mask = sMaskCache[dev].load(std::memory_order_acquire);
  if (mask == 0) {
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
      (void)cudaGetLastError();
      return 0;
    }
    const int init = initMask(stream);
    mask = init ? init : -1;
  }
  return mask > 0 ? mask : 0;
}

}  // namespace

bool geforce12() {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void)cudaGetLastError(); return false; }
  int8_t cached = sGeForceCache[dev].load(std::memory_order_acquire);
  if (cached == 0) {
    cudaDeviceProp p{};
    if (cudaGetDeviceProperties(&p, dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    const bool ok = (p.major == 12 && p.minor == 0 && p.multiProcessorCount == 170 &&
                     p.name[0] != '\0' && std::strstr(p.name, "GeForce") != nullptr);
    cached = ok ? 1 : -1;
    sGeForceCache[dev].store(cached, std::memory_order_release);
  }
  return cached > 0;
}

int initMask(cudaStream_t stream) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void)cudaGetLastError(); return 0; }
  int cached = sMaskCache[dev].load(std::memory_order_acquire);
  if (cached != 0) return cached > 0 ? cached : 0;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
    (void)cudaGetLastError();
    return 0;
  }
  std::lock_guard<std::mutex> lock(sInitMu);
  cached = sMaskCache[dev].load(std::memory_order_acquire);
  if (cached != 0) return cached > 0 ? cached : 0;
  if (!geforce12()) { sMaskCache[dev].store(-1, std::memory_order_release); return 0; }
  cudaFuncAttributes pa{};
  if (cudaFuncGetAttributes(&pa, ef2Mx8ProbeK) != cudaSuccess) {
    (void)cudaGetLastError();
    sMaskCache[dev].store(-1, std::memory_order_release);
    return 0;
  }
  if (pa.sharedSizeBytes < 2048 || pa.numRegs <= 4 || pa.ptxVersion != 120) {
    sMaskCache[dev].store(-1, std::memory_order_release);
    return 0;
  }
  int optin = 0;
  if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    sMaskCache[dev].store(-1, std::memory_order_release);
    return 0;
  }
  int mask = 0;
  if (optin >= SMEM_48K) {
    if (cudaFuncSetAttribute(mx8Tri12K<64, 128, 2, 2, 3, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_36K) == cudaSuccess &&
        cudaFuncSetAttribute(mx8Tri12K<128, 128, 4, 2, 3, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_48K) == cudaSuccess) {
      mask |= READY_48K;
    } else {
      (void)cudaGetLastError();
    }
  }
  if (optin >= SMEM_72K) {
    if (cudaFuncSetAttribute(mx8Tri12K<128, 256, 2, 4, 3, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_72K) == cudaSuccess) {
      mask |= READY_72K;
    } else {
      (void)cudaGetLastError();
    }
  }
  size_t rTiB = 0, rTiF = 0, rTr = 0;
  if (optin >= (int)TI_SMEM) {
    if (lf_fp8::smemOnce(triIn8K256MxuK<__nv_bfloat16>, rTiB, TI_SMEM) == cudaSuccess &&
        lf_fp8::smemOnce(triIn8K256MxuK<float>, rTiF, TI_SMEM) == cudaSuccess) {
      mask |= READY_TRIIN;
    } else {
      (void)cudaGetLastError();
    }
  }
  if (optin >= (int)TR_SMEM) {
    if (lf_fp8::smemOnce(transitionUpF8MxuK, rTr, TR_SMEM) == cudaSuccess) {
      mask |= READY_TRANS;
    } else {
      (void)cudaGetLastError();
    }
  }
  if (optin >= (int)TR12_SMEM) {
    if (cudaFuncSetAttribute(ef2Trans1PE8_64_8WMxuK, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)TR12_SMEM) == cudaSuccess) {
      mask |= READY_EF2TR12;
    } else {
      (void)cudaGetLastError();
    }
  }
  sMaskCache[dev].store(mask ? mask : -1, std::memory_order_release);
  return mask;
}

void warm(cudaStream_t stream) {
  (void)initMask(stream);
}

int triPadLp(int L, cudaStream_t stream) {
  const int base = (L + 15) / 16 * 16;
  if (L >= 640 && L <= 65472 && (getMask(stream) & READY_48K)) return (L + 63) / 64 * 64;
  return base;
}

bool launchTriContract(int np, int ldA, size_t csA, int ldC, size_t csC, int C, float alpha,
                       const void* a, const void* b, __nv_bfloat16* p, cudaStream_t stream) {
  const int mask = getMask(stream);
  if (!mask || np <= 512 || C <= 0 || C > 65535 || ldA < np || ldC < np) return false;
  if ((np & 15) || (ldA & 15) || (ldC & 7) || (csA & 15) || (csC & 7)) return false;
  if (((uintptr_t)a | (uintptr_t)b | (uintptr_t)p) & 15) return false;
  const uint32_t unit = 0x7F7F7F7Fu;
  const auto* A = reinterpret_cast<const uint8_t*>(a);
  const auto* B = reinterpret_cast<const uint8_t*>(b);
  // At 64-aligned ldA (576..1024+), 128x128 (2 CTAs/SM) beats 128x256 (1 CTA/SM) on RTX 5090.
  if (np > 640 && (ldA & 63) != 0 && (mask & READY_72K)) {
    const int gridX = ((np + 127) / 128) * ((np + 255) / 256);
    mx8Tri12K<128, 256, 2, 4, 3, 1><<<dim3((unsigned)gridX, 1, (unsigned)C), 256, SMEM_72K, stream>>>(
        A, B, p, np, ldA, ldC, csA, csC, alpha, unit);
    return true;
  }
  if (!(mask & READY_48K)) return false;
#if LF_EF2_MX8TRI12_TAIL
  if (np <= 640) {
    const int tilesA = ((np + 127) / 128) * ((np + 127) / 128) * C;
    const int rem = tilesA % 340;
    if (tilesA < 170 || (rem > 0 && rem < 170)) {
      const int gridX = ((np + 63) / 64) * ((np + 127) / 128);
      mx8Tri12K<64, 128, 2, 2, 3, 2><<<dim3((unsigned)gridX, 1, (unsigned)C), 128, SMEM_36K, stream>>>(
          A, B, p, np, ldA, ldC, csA, csC, alpha, unit);
      return true;
    }
  }
#endif
  const int gridX = ((np + 127) / 128) * ((np + 127) / 128);
  mx8Tri12K<128, 128, 4, 2, 3, 2><<<dim3((unsigned)gridX, 1, (unsigned)C), 256, SMEM_48K, stream>>>(
      A, B, p, np, ldA, ldC, csA, csC, alpha, unit);
  return true;
}

bool launchTriIn8_256(bool pairBf16, const float* pair, const float* maskPtr,
                      const float* lnScale, const float* lnOffset,
                      const F8* Wt8, float alpha, F8* a, F8* b, F8* t2,
                      int n, int np, size_t cs,
                      int ri0, int rJ, int rj0, size_t rsize, bool rT, int rab0, int rab1,
                      cudaStream_t stream) {
  if (!(getMask(stream) & READY_TRIIN) || cs == 0) return false;
  const RectP rm{ri0, rJ, rj0, rsize, rT, rab0, rab1};
  const unsigned grid = (unsigned)((cs + TI_R - 1) / TI_R);
  if (pairBf16)
    triIn8K256MxuK<__nv_bfloat16><<<grid, TI_NTH, TI_SMEM, stream>>>(
        pair, maskPtr, lnScale, lnOffset, Wt8, alpha, a, b, t2, n, np, cs, rm);
  else
    triIn8K256MxuK<float><<<grid, TI_NTH, TI_SMEM, stream>>>(
        pair, maskPtr, lnScale, lnOffset, Wt8, alpha, a, b, t2, n, np, cs, rm);
  return true;
}

bool launchTransitionUpF8(const float* x, const float* lnScale, const float* lnOffset,
                          const F8* W1f8, float invS, F8* gated, size_t rows, int I,
                          cudaStream_t stream) {
  if (!(getMask(stream) & READY_TRANS) || rows == 0) return false;
  if (I <= 0 || (I % TR_NC) != 0) return false;
  const unsigned grid = (unsigned)((rows + TR_R - 1) / TR_R);
  transitionUpF8MxuK<<<grid, TR_WARPS * 32, TR_SMEM, stream>>>(
      x, lnScale, lnOffset, W1f8, invS, gated, rows, I);
  return true;
}

bool launchEf2Trans1P(const CUtensorMap& tmW1, const CUtensorMap& tmW2,
                      float invS1, float invS2,
                      __nv_bfloat16* pair, const float* lnScale, const float* lnOffset,
                      size_t rows, int I, unsigned* ovf, cudaStream_t stream) {
  if (!(getMask(stream) & READY_EF2TR12) || !pair || !lnScale || !lnOffset || rows == 0 || I < 64 || (I & 63) != 0) return false;
  const unsigned grid = (unsigned)((rows + TR12_BM - 1) / TR12_BM);
  ef2Trans1PE8_64_8WMxuK<<<grid, 256, TR12_SMEM, stream>>>(
      tmW1, tmW2, invS1, invS2, pair, lnScale, lnOffset, rows, I, ovf);
  return true;
}

}  // namespace ef2mx8
#endif
