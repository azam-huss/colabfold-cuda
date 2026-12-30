// af2_msa_ada_tu.cu - Separate TU for Ada Lovelace (sm_89) Main MSA16 (C=256, H=8, D=32, I=1024) E4M3 engine.
//
// Native on sm_89 and optionally sm_120a / sm_121a. Other targets get stubs. LF_AF2_MSA_ADA=0 empties the TU.
//   1. qkvgAdaK<false>        : Row QKVG (BM=64, 2 CTA/SM, 48 KB SMEM) -> Q8, K8, G8, direct V8T (no fp8VtK).
//   2. rowFlashAdaK           : RR=4 bias-sharing E4M3 Row Attention (2 CTA/SM, 48 KB SMEM) + fused G8 -> O8.
//   3. outLnAdaK              : E4M3 O8*Wo8 + bias + BF16 msa -> exact 2-pass LN -> xn2 (+ optional [N,L]->[L,N]).
//   4. qkvgAdaK<true>         : Col QKVG Pack from contiguous [L,N,256] -> per-(l,h) packed [Q8, K8, V8T, G8].
//   5. colFlashAdaK           : Resident-KV E4M3 Col Attention (N<=704, 2 CTA/SM, 1 barrier total) -> O8 [N,L,256].
//   6. msaTransAdaK<FUSE_COL_OUT> : BM=128, 16 warps/SM, NC=64, 3-stage 96 KB SMEM fused ColOut+Transition & standalone.
//
// Zero __restrict__, zero -lcuda, <= 128 regs, 0 B stack/spills, used 1 barriers, CUDA 12.4 & 12.8 compatible.
#include "af2_msa_ada.h"
#if LF_AF2_MSA_ADA
#include <cmath>
#include <cstring>

namespace af2_msa_ada {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890
#define AF2_MSA_ADA_DEV 1
static __global__ void __launch_bounds__(32) probeSm89K() {}
#elif LF_AF2_MSA_ADA_SM12 && defined(__CUDA_ARCH__) && \
      ((__CUDA_ARCH__ == 1200 && defined(__CUDA_ARCH_FEAT_SM120_ALL)) || \
       (__CUDA_ARCH__ == 1210 && defined(__CUDA_ARCH_FEAT_SM121_ALL)))
// Keep generic compute_120 PTX empty even when it accompanies sm_120a in a fat binary.
#define AF2_MSA_ADA_DEV 1
static __global__ void probeSm89K() {}
#else
#define AF2_MSA_ADA_DEV 0
static __global__ void probeSm89K() {}
#endif

#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#define AF2_MSA_ADA_MMA8H 1
#else
#define AF2_MSA_ADA_MMA8H 0
#endif

using B16  = __nv_bfloat16;
using B162 = __nv_bfloat162;
using F8   = __nv_fp8_e4m3;

struct RelaxedCaptureGuard {
  cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
  bool active = false;
  RelaxedCaptureGuard() {
    if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) active = true;
    else (void)cudaGetLastError();
  }
  ~RelaxedCaptureGuard() {
    if (active) {
      if (cudaThreadExchangeStreamCaptureMode(&mode) != cudaSuccess) (void)cudaGetLastError();
    }
  }
};

#if AF2_MSA_ADA_DEV
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cpAsync16u(uint32_t dstOff, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dstOff), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4u(uint32_t* r, uint32_t off) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(off) : "memory");
}
__device__ __forceinline__ uint32_t lds32u(uint32_t off) {
  uint32_t v;
  asm volatile("ld.shared.u32 %0, [%1];\n" : "=r"(v) : "r"(off));
  return v;
}
__device__ __forceinline__ void mma8f(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma8f_lsum(float& d0, float& d2, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float t0, t1;
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000};\n"
               : "+f"(d0), "=f"(t0), "+f"(d2), "=f"(t1)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  asm volatile("" :: "f"(t0), "f"(t1));
}
#if AF2_MSA_ADA_MMA8H
__device__ __forceinline__ void mma8h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif
__device__ __forceinline__ uint32_t ex2h2(uint32_t u) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(u));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x2_h(uint32_t h2) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2));
  return r;
}
__device__ __forceinline__ uint32_t hmax2u(uint32_t a, uint32_t b) {
  const __half2 r = __hmax2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
  return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint16_t e4x2Checked(float a, float b, bool live, bool& bad) {
  if (live && (!(fabsf(a) <= 448.f) || !(fabsf(b) <= 448.f))) bad = true;
  return live ? (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3) : (uint16_t)0;
}
__device__ __forceinline__ uint16_t e4x2GateChecked(float a, float b, bool live, bool& bad) {
  if (live && (!isfinite(a) || !isfinite(b))) bad = true;
  if (!live) return 0;
  const float ca = fminf(fmaxf(a, -16.f), 16.f) * G_E8_SCALE;
  const float cb = fminf(fmaxf(b, -16.f), 16.f) * G_E8_SCALE;
  return (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(ca, cb), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ bool bf16x2NonFinite(uint32_t u) {
  return (((u & 0x7f807f80u) + 0x00800080u) & 0x80008000u) != 0u;
}
__device__ __forceinline__ float2 ldBf16x2(const void* p) {
  return __bfloat1622float2(*reinterpret_cast<const B162*>(p));
}
__device__ __forceinline__ float e4ToFloat(uint8_t b) {
  return __half2float(__nv_cvt_fp8_to_halfraw(b, __NV_E4M3));
}
__device__ __forceinline__ float sigmF(float x) {
  return 1.f / (1.f + expf(-x));
}
__device__ __forceinline__ uint32_t sw64(int r, int c16) {
  return (uint32_t)(r * 64 + ((c16 ^ ((r >> 1) & 3)) << 4));
}
__device__ __forceinline__ uint32_t kOff(int r, int c) {
  return (uint32_t)(r * 32 + ((c ^ ((r >> 2) & 1)) << 4));
}
__device__ __forceinline__ uint32_t vOff(int r, int c) {
  return (uint32_t)(r * 64 + ((c ^ ((r >> 1) & 3)) << 4));
}
__device__ __forceinline__ uint32_t bSwz(int r, int c8) {
  return (uint32_t)(r * 128 + ((c8 ^ (r & 7)) << 4));
}
__device__ __forceinline__ int perm64(int lk) {
  const int g = lk & 31;
  return (lk & 32) + (g & 16) + ((g & 15) < 8 ? ((g & 7) >> 1) * 4 + (g & 1) : ((g & 7) >> 1) * 4 + 2 + (g & 1));
}
#endif

// =================================================================================================
// Kernels 1 & 4: qkvgAdaK<COL_PACK> (BM=64, C=256, out=1024, 2 CTAs/SM, 48 KB SMEM, <=128 regs)
//   - COL_PACK=false: xn8 [N, L, 256] -> Q8 [N,L,256], K8 [N,L,256], G8 [N,L,256], V8T [N,8,32,NK]
//   - COL_PACK=true : xn8 [L, N, 256] -> colPack [L*8, 4*KT_N*2048] contiguous per-(l, h) items
// =================================================================================================
template <bool COL_PACK>
static __global__ void __launch_bounds__(256, 2)
qkvgAdaK(const F8* xn8, const F8* wq8, const float* gateBias,
         uint8_t* out0, uint8_t* out1, uint8_t* out2, uint8_t* out3,
         int batchN, int seqLen, float sQ, float sK, float sV, float sGbase, unsigned* ovf) {
#if AF2_MSA_ADA_DEV
  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t smemBase = su(smem);
  const uint32_t sX = smemBase;
  const uint32_t sW = smemBase + 16384u;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3, wm = warp >> 1, wn = warp & 1;
  const int tileIdx = (int)blockIdx.x, batchIdx = (int)blockIdx.y;
  const int pos0 = tileIdx * 64;
  const int kt = (seqLen + 63) / 64;
  const int nk = kt * 64;
  const int secBytes = kt * 2048;
  const int itemBytes = 4 * secBytes;
  (void)batchN;

  // Load Xs [4 k-slabs][64 rows][64 bytes] once (16 KB)
  const uint8_t* xBase = reinterpret_cast<const uint8_t*>(xn8) + (size_t)batchIdx * (size_t)seqLen * 256u;
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int u = it * 256 + tid;
    const int r = u >> 4, c16 = u & 15, kc = c16 >> 2, sub = c16 & 3;
    const bool ok = (pos0 + r) < seqLen;
    cpAsync16u(sX + (uint32_t)(kc * 4096) + sw64(r, sub),
               xBase + (size_t)(ok ? (pos0 + r) : 0) * 256u + c16 * 16, ok);
  }

  const uint8_t* wBase = reinterpret_cast<const uint8_t*>(wq8);
  auto issueW = [&](int grp, int kc, int st) {
    const uint32_t dst = sW + (uint32_t)(st * 16384);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int u = it * 256 + tid;
      const int n = u >> 2, sub = u & 3;
      cpAsync16u(dst + sw64(n, sub),
                 wBase + (size_t)(grp * 256 + n) * 256u + kc * 64 + sub * 16, true);
    }
    cpCommit();
  };

  auto offA = [&](int kk) -> uint32_t {
    const int row = wm * 16 + (lane & 15);
    const int sub = kk * 2 + (lane >> 4);
    return sw64(row, sub);
  };
  auto offB = [&](int nBase, int kk) -> uint32_t {
    const int n = nBase + (lane >> 4) * 8 + (lane & 7);
    const int sub = kk * 2 + ((lane >> 3) & 1);
    return sw64(n, sub);
  };

  bool bad = false;
  for (int grp = 0; grp < 4; ++grp) {
    issueW(grp, 0, 0);
    float acc[16][4] = {};
    for (int kc = 0; kc < 4; ++kc) {
      const int st = kc & 1;
      if (kc < 3) {
        issueW(grp, kc + 1, st ^ 1);
        cpWait<1>();
      } else {
        cpWait<0>();
      }
      __syncthreads();
      const uint32_t xT = sX + (uint32_t)(kc * 4096);
      const uint32_t wT = sW + (uint32_t)(st * 16384);
      uint32_t a0[4], a1[4];
      ldsm4u(a0, xT + offA(0));
      ldsm4u(a1, xT + offA(1));
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        uint32_t b0[4], b1[4];
        ldsm4u(b0, wT + offB(wn * 128 + p * 16, 0));
        mma8f(acc[2 * p],     a0, b0[0], b0[1]);
        mma8f(acc[2 * p + 1], a0, b0[2], b0[3]);
        ldsm4u(b1, wT + offB(wn * 128 + p * 16, 1));
        mma8f(acc[2 * p],     a1, b1[0], b1[1]);
        mma8f(acc[2 * p + 1], a1, b1[2], b1[3]);
      }
      if (kc < 3) __syncthreads();
    }

    if (grp == 2) {
      // V -> transposed & permuted V8T in Ws (32 KB free after __syncthreads())
      __syncthreads();
      uint8_t* vt = smem + 16384;   // [256][65] = 16,640 B <= 32,768 B
      const int r0 = wm * 16 + g, r1 = r0 + 8;
      const bool ok0 = (pos0 + r0) < seqLen, ok1 = (pos0 + r1) < seqLen;
      const int p0 = perm64(r0), p1 = perm64(r1);
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        const int col = wn * 128 + nt * 8 + tig * 2;
        const uint16_t q0 = e4x2Checked(acc[nt][0] * sV, acc[nt][1] * sV, ok0, bad);
        const uint16_t q1 = e4x2Checked(acc[nt][2] * sV, acc[nt][3] * sV, ok1, bad);
        vt[col * 65 + p0]       = (uint8_t)(q0 & 0xFFu);
        vt[(col + 1) * 65 + p0] = (uint8_t)(q0 >> 8);
        vt[col * 65 + p1]       = (uint8_t)(q1 & 0xFFu);
        vt[(col + 1) * 65 + p1] = (uint8_t)(q1 >> 8);
      }
      __syncthreads();
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int u = it * 256 + tid;
        const int hd = u >> 2, po = (u & 3) * 16;
        uint32_t w[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          uint32_t x = 0;
#pragma unroll
          for (int b = 0; b < 4; ++b) x |= (uint32_t)vt[hd * 65 + po + q * 4 + b] << (8 * b);
          w[q] = x;
        }
        const uint4 v4 = make_uint4(w[0], w[1], w[2], w[3]);
        if constexpr (!COL_PACK) {
          *reinterpret_cast<uint4*>(out2 + ((size_t)batchIdx * 256u + (size_t)hd) * (size_t)nk + (size_t)tileIdx * 64u + po) = v4;
        } else {
          const int h = hd >> 5, d = hd & 31;
          *reinterpret_cast<uint4*>(out0 + ((size_t)batchIdx * 8u + (size_t)h) * (size_t)itemBytes +
                                    (size_t)(2 * secBytes + tileIdx * 2048 + d * 64 + po)) = v4;
        }
      }
      __syncthreads();
    } else {
      // Q, K, or G: stage in idle Ws[0] (16,384 B = 8 warps * 2,048 B), then coalesced uint4 store.
      uint8_t* dstTile = smem + 16384 + warp * 2048;
      const int r0 = wm * 16 + g, r1 = r0 + 8;
      const bool ok0 = (pos0 + r0) < seqLen, ok1 = (pos0 + r1) < seqLen;
      const float sc = (grp == 0) ? sQ : ((grp == 1) ? sK : sGbase);
#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        const int col = wn * 128 + nt * 8 + tig * 2;
        uint16_t q0, q1;
        if (grp == 3) {
          const float2 gb = __ldg(reinterpret_cast<const float2*>(gateBias + col));
          q0 = e4x2GateChecked(fmaf(acc[nt][0], sc, gb.x), fmaf(acc[nt][1], sc, gb.y), ok0, bad);
          q1 = e4x2GateChecked(fmaf(acc[nt][2], sc, gb.x), fmaf(acc[nt][3], sc, gb.y), ok1, bad);
        } else {
          q0 = e4x2Checked(acc[nt][0] * sc, acc[nt][1] * sc, ok0, bad);
          q1 = e4x2Checked(acc[nt][2] * sc, acc[nt][3] * sc, ok1, bad);
        }
        *reinterpret_cast<uint16_t*>(dstTile + g * 128 + nt * 8 + tig * 2)       = q0;
        *reinterpret_cast<uint16_t*>(dstTile + (g + 8) * 128 + nt * 8 + tig * 2) = q1;
      }
      __syncwarp();
      if constexpr (!COL_PACK) {
        uint8_t* outPlane = (grp == 0) ? out0 : ((grp == 1) ? out1 : out3);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int u = i * 32 + lane;
          const int r = u >> 3, c16 = u & 7;
          const int pos = pos0 + wm * 16 + r;
          if (pos < seqLen) {
            *reinterpret_cast<uint4*>(outPlane + ((size_t)batchIdx * (size_t)seqLen + (size_t)pos) * 256u +
                                      (size_t)(wn * 128 + c16 * 16)) =
                *reinterpret_cast<const uint4*>(dstTile + r * 128 + c16 * 16);
          }
        }
      } else {
        const int secOff = (grp == 0) ? 0 : ((grp == 1) ? secBytes : 3 * secBytes);
        const int r = lane >> 1, c16 = (lane & 1) * 16;
#pragma unroll
        for (int hl = 0; hl < 4; ++hl) {
          const int h = wn * 4 + hl;
          *reinterpret_cast<uint4*>(out0 + ((size_t)batchIdx * 8u + (size_t)h) * (size_t)itemBytes +
                                    (size_t)(secOff + (pos0 + wm * 16 + r) * 32 + c16)) =
              *reinterpret_cast<const uint4*>(dstTile + r * 128 + hl * 32 + c16);
        }
      }
      __syncthreads();
    }
  }
  if (__any_sync(~0u, bad)) { if (lane == 0 && ovf) atomicExch(ovf, 1u); }
#else
  (void)xn8; (void)wq8; (void)gateBias; (void)out0; (void)out1; (void)out2; (void)out3;
  (void)batchN; (void)seqLen; (void)sQ; (void)sK; (void)sV; (void)sGbase; (void)ovf;
#endif
}

// =================================================================================================
// Kernel 2: rowFlashAdaK (RR=4 bias sharing, BQ=64, BK=64, D=32, H=8, 2 CTA/SM, 48 KB SMEM)
// =================================================================================================
static __global__ void __launch_bounds__(256, 2)
rowFlashAdaK(const uint8_t* Q8, const uint8_t* K8, const uint8_t* Vt8, const uint8_t* G8,
             const half* bias, int biasStride, uint8_t* O8,
             int n, int NK, int rows, unsigned* ovf) {
#if AF2_MSA_ADA_DEV
  constexpr int MT = 2, RR = 4, BQ = 64, BK = 64, D = 32, W = HEADS * D;
  constexpr int KT = BK * D, VT = D * BK, BSZ = BQ * BK * 2;
  constexpr int STAGE = BSZ + RR * (KT + VT);
  static_assert((size_t)2 * STAGE == SMEM_ROWFL, "49,152 B SMEM");

  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t smemBase = su(smem);
  const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
  const int rg = warp >> 1, wq = warp & 1, tr = tid & 63;

  const uint32_t perHead = (uint32_t)((rows + RR - 1) / RR);
  const uint32_t b = blockIdx.y, qt = blockIdx.x;
  const int h = (int)(b / perHead), q0 = (int)qt * BQ;
  const uint32_t rowIdx = (b % perHead) * (uint32_t)RR + (uint32_t)rg;
  const bool live = (int)rowIdx < rows;
  const uint32_t rl = live ? rowIdx : (uint32_t)(rows - 1);

  auto issue = [&](int j0, uint32_t sOff, bool isTail) {
    const int bQi0 = tid >> 3, bC8 = tid & 7;
    const uint32_t bDst0 = sOff + bSwz(bQi0, bC8);
    const bool bCok = !isTail || (j0 + bC8 * 8 < n);
    const bool ok0 = ((q0 + bQi0) < n) && bCok;
    const bool ok1 = ((q0 + bQi0 + 32) < n) && bCok;
    const half* bBase = bias + ((size_t)h * (size_t)n + (size_t)(ok0 ? (q0 + bQi0) : 0)) * (size_t)biasStride + bC8 * 8 + j0;
    cpAsync16u(bDst0,        ok0 ? bBase : bias,                                     ok0);
    cpAsync16u(bDst0 + 4096, ok1 ? (bBase + (size_t)32 * (size_t)biasStride) : bias, ok1);

    const int kR0 = tr >> 1;
    const uint32_t kDst0 = sOff + (uint32_t)(BSZ + rg * (KT + VT)) + kOff(kR0, tr & 1);
    const uint8_t* ks = K8 + (((size_t)rl * (size_t)n + (size_t)(j0 + kR0)) * (size_t)W) + h * D + (tr & 1) * 16;
    const bool kOk0 = !isTail || (j0 + kR0 < n);
    const bool kOk1 = !isTail || (j0 + kR0 + 32 < n);
    cpAsync16u(kDst0,        kOk0 ? ks : K8,            kOk0);
    cpAsync16u(kDst0 + 1024, kOk1 ? (ks + 32 * W) : K8, kOk1);

    const uint32_t vDst0 = sOff + (uint32_t)(BSZ + rg * (KT + VT) + KT) + vOff(tr >> 2, tr & 3);
    const uint8_t* vs = Vt8 + ((((size_t)rl * HEADS + (size_t)h) * (size_t)D + (size_t)(tr >> 2)) * (size_t)NK) + j0 + (tr & 3) * 16;
    cpAsync16u(vDst0,        vs,                           true);
    cpAsync16u(vDst0 + 1024, vs + (size_t)16 * (size_t)NK, true);
    cpCommit();
  };

  const int tiles = (n + BK - 1) / BK;
  issue(0, smemBase, tiles == 1);

  uint32_t qa[MT][4];
  {
    const uint8_t* qBase = Q8 + ((size_t)rl * (size_t)n) * (size_t)W + h * D;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + (wq * MT + mt) * 16 + g, i1 = i0 + 8;
      qa[mt][0] = (i0 < n) ? *reinterpret_cast<const uint32_t*>(qBase + (size_t)i0 * W + 4 * tig) : 0u;
      qa[mt][1] = (i1 < n) ? *reinterpret_cast<const uint32_t*>(qBase + (size_t)i1 * W + 4 * tig) : 0u;
      qa[mt][2] = (i0 < n) ? *reinterpret_cast<const uint32_t*>(qBase + (size_t)i0 * W + 16 + 4 * tig) : 0u;
      qa[mt][3] = (i1 < n) ? *reinterpret_cast<const uint32_t*>(qBase + (size_t)i1 * W + 16 + 4 * tig) : 0u;
    }
  }

  float o[MT][4][4] = {}, lsum[MT][2] = {};
  float mx[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;

  const int qm = lane >> 3, l7 = lane & 7;
  bool bad = false;
  for (int tile = 0; tile < tiles; ++tile) {
    const int st = tile & 1;
    const bool isLast = (tile == tiles - 1);
    cpWait<0>();
    __syncthreads();
    if (!isLast) {
      issue((tile + 1) * BK, smemBase + (uint32_t)((st ^ 1) * STAGE), tile + 2 >= tiles);
    }
    const uint32_t sOff  = smemBase + (uint32_t)(st * STAGE);
    const uint32_t ksOff = sOff + (uint32_t)(BSZ + rg * (KT + VT));
    const uint32_t vsOff = ksOff + (uint32_t)KT;

    uint32_t sh[MT][8][2];
#pragma unroll
    for (int nt = 0; nt < 8; nt += 2) {
      uint32_t kb[4];
      const int key = nt * 8 + (qm >> 1) * 8 + l7;
      ldsm4u(kb, ksOff + kOff(key, qm & 1));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const uint32_t bp = sOff + (uint32_t)((wq * MT + mt) * 16 * 128 + tig * 4);
        const uint32_t c0 = (uint32_t)((nt ^ g) << 4), c1 = (uint32_t)(((nt + 1) ^ g) << 4);
#if AF2_MSA_ADA_MMA8H
        sh[mt][nt][0]     = lds32u(bp + (uint32_t)(g * 128) + c0);
        sh[mt][nt][1]     = lds32u(bp + (uint32_t)((g + 8) * 128) + c0);
        sh[mt][nt + 1][0] = lds32u(bp + (uint32_t)(g * 128) + c1);
        sh[mt][nt + 1][1] = lds32u(bp + (uint32_t)((g + 8) * 128) + c1);
        mma8h(sh[mt][nt],     qa[mt], kb[0], kb[1]);
        mma8h(sh[mt][nt + 1], qa[mt], kb[2], kb[3]);
#else
        uint32_t b00 = lds32u(bp + (uint32_t)(g * 128) + c0);
        uint32_t b01 = lds32u(bp + (uint32_t)((g + 8) * 128) + c0);
        uint32_t b10 = lds32u(bp + (uint32_t)(g * 128) + c1);
        uint32_t b11 = lds32u(bp + (uint32_t)((g + 8) * 128) + c1);
        float2 f00 = __half22float2(*reinterpret_cast<const __half2*>(&b00));
        float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&b01));
        float2 f10 = __half22float2(*reinterpret_cast<const __half2*>(&b10));
        float2 f11 = __half22float2(*reinterpret_cast<const __half2*>(&b11));
        float sf0[4] = { f00.x, f00.y, f01.x, f01.y };
        float sf1[4] = { f10.x, f10.y, f11.x, f11.y };
        mma8f(sf0, qa[mt], kb[0], kb[1]);
        mma8f(sf1, qa[mt], kb[2], kb[3]);
        __half2 h00 = __floats2half2_rn(sf0[0], sf0[1]), h01 = __floats2half2_rn(sf0[2], sf0[3]);
        __half2 h10 = __floats2half2_rn(sf1[0], sf1[1]), h11 = __floats2half2_rn(sf1[2], sf1[3]);
        sh[mt][nt][0]     = *reinterpret_cast<const uint32_t*>(&h00);
        sh[mt][nt][1]     = *reinterpret_cast<const uint32_t*>(&h01);
        sh[mt][nt + 1][0] = *reinterpret_cast<const uint32_t*>(&h10);
        sh[mt][nt + 1][1] = *reinterpret_cast<const uint32_t*>(&h11);
#endif
      }
    }
    if (__builtin_expect(isLast, 0)) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int jg = tile * BK + nt * 8 + tig * 2;
        if (jg >= n) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u;
            sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u;
          }
        }
        if (jg + 1 >= n) {
#pragma unroll
          for (int mt = 0; mt < MT; ++mt) {
            sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u;
            sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u;
          }
        }
      }
    }

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      uint32_t x0 = sh[mt][0][0], x1 = sh[mt][0][1];
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) { x0 = hmax2u(x0, sh[mt][nt][0]); x1 = hmax2u(x1, sh[mt][nt][1]); }
      const __half2 h0 = *reinterpret_cast<const __half2*>(&x0);
      const __half2 h1 = *reinterpret_cast<const __half2*>(&x1);
      float t0 = fmaxf(__low2float(h0), __high2float(h0));
      float t1 = fmaxf(__low2float(h1), __high2float(h1));
      if (live) {
        const int qBase = q0 + (wq * MT + mt) * 16;
        if ((qBase + g < n && !(t0 < 65000.f)) || (qBase + g + 8 < n && !(t1 < 65000.f))) bad = true;
      }
      t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
      t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
      const float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0)));
      const float n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
      const float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
      mx[mt][0] = n0; mx[mt][1] = n1;
#pragma unroll
      for (int et = 0; et < 4; ++et) { o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1; }
      lsum[mt][0] *= c0; lsum[mt][1] *= c1;
    }

#pragma unroll
    for (int t = 0; t < 2; ++t) {
      uint32_t pa[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        // (the maximum taken off first, then the 8: half(mx - 8) loses the 8, or doubles it, once half steps by 16: a weight then came out 2^16, not 2^8)
        const __half2 h8 = __float2half2_rn(8.f), hn0 = __float2half2_rn(mx[mt][0]), hn1 = __float2half2_rn(mx[mt][1]);
        auto e = [&](int nt, int hr) {
          __half2 d = __hadd2(__hsub2(*reinterpret_cast<__half2*>(&sh[mt][nt][hr]), hr ? hn1 : hn0), h8);
          return e4m3x2_h(ex2h2(*reinterpret_cast<uint32_t*>(&d)));
        };
        pa[mt][0] = e(4 * t, 0)     | (e(4 * t + 1, 0) << 16);
        pa[mt][1] = e(4 * t, 1)     | (e(4 * t + 1, 1) << 16);
        pa[mt][2] = e(4 * t + 2, 0) | (e(4 * t + 3, 0) << 16);
        pa[mt][3] = e(4 * t + 2, 1) | (e(4 * t + 3, 1) << 16);
        mma8f_lsum(lsum[mt][0], lsum[mt][1], pa[mt], 0x38383838u, 0x38383838u);
      }
#pragma unroll
      for (int et = 0; et < 4; et += 2) {
        uint32_t vb[4];
        const int dim = et * 8 + (qm >> 1) * 8 + l7;
        ldsm4u(vb, vsOff + vOff(dim, t * 2 + (qm & 1)));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma8f(o[mt][et],     pa[mt], vb[0], vb[1]);
          mma8f(o[mt][et + 1], pa[mt], vb[2], vb[3]);
        }
      }
    }
  }

  __syncthreads();
  if (live) {
    uint8_t* Gs = smem + (size_t)warp * 512u;
    const int rG = lane >> 1, c16G = (lane & 1) * 16;
    constexpr float outScaleOverV = OUT_E8_SCALE / V_E8_SCALE;
    constexpr float invG = 1.f / G_E8_SCALE;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qBase = q0 + (wq * MT + mt) * 16;
      const int iG = qBase + rG;
      *reinterpret_cast<uint4*>(Gs + rG * 32 + c16G) =
          (iG < n) ? *reinterpret_cast<const uint4*>(G8 + ((size_t)rl * (size_t)n + (size_t)iG) * (size_t)W + h * D + c16G)
                   : make_uint4(0u, 0u, 0u, 0u);
      __syncwarp();
      uint16_t gLo[4], gHi[4];
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        gLo[et] = *reinterpret_cast<const uint16_t*>(Gs + g * 32 + et * 8 + tig * 2);
        gHi[et] = *reinterpret_cast<const uint16_t*>(Gs + (g + 8) * 32 + et * 8 + tig * 2);
      }
      __syncwarp();
      const bool ok0 = (qBase + g) < n, ok1 = (qBase + g + 8) < n;
      const float l0 = lsum[mt][0], l1 = lsum[mt][1];
      if ((ok0 && !(l0 > 0.f && isfinite(l0))) || (ok1 && !(l1 > 0.f && isfinite(l1)))) bad = true;
      const float s0 = (l0 > 0.f) ? (outScaleOverV / l0) : 0.f;
      const float s1 = (l1 > 0.f) ? (outScaleOverV / l1) : 0.f;
#pragma unroll
      for (int et = 0; et < 4; ++et) {
        const float sg00 = sigmF(e4ToFloat((uint8_t)(gLo[et] & 0xFFu)) * invG);
        const float sg01 = sigmF(e4ToFloat((uint8_t)(gLo[et] >> 8))    * invG);
        const float sg10 = sigmF(e4ToFloat((uint8_t)(gHi[et] & 0xFFu)) * invG);
        const float sg11 = sigmF(e4ToFloat((uint8_t)(gHi[et] >> 8))    * invG);
        const uint16_t qLo = e4x2Checked(o[mt][et][0] * s0 * sg00, o[mt][et][1] * s0 * sg01, ok0, bad);
        const uint16_t qHi = e4x2Checked(o[mt][et][2] * s1 * sg10, o[mt][et][3] * s1 * sg11, ok1, bad);
        *reinterpret_cast<uint16_t*>(Gs + g * 32 + et * 8 + tig * 2)       = qLo;
        *reinterpret_cast<uint16_t*>(Gs + (g + 8) * 32 + et * 8 + tig * 2) = qHi;
      }
      __syncwarp();
      if (iG < n) {
        *reinterpret_cast<uint4*>(O8 + ((size_t)rl * (size_t)n + (size_t)iG) * (size_t)W + h * D + c16G) =
            *reinterpret_cast<const uint4*>(Gs + rG * 32 + c16G);
      }
      __syncwarp();
    }
  }
  if (__any_sync(~0u, bad)) { if (lane == 0 && ovf) atomicExch(ovf, 1u); }
#else
  (void)Q8; (void)K8; (void)Vt8; (void)G8; (void)bias; (void)biasStride; (void)O8;
  (void)n; (void)NK; (void)rows; (void)ovf;
#endif
}

// =================================================================================================
// Kernel 3: outLnAdaK (BM=64, C=256, 2 CTAs/SM, 40 KB SMEM, <=128 regs)
//   E4M3 O8 @ Wo8^T + bias + BF16 msa -> exact 2-pass FP32 LN -> xn2 (+ optional [N,L]->[L,N]).
// =================================================================================================
static __global__ void __launch_bounds__(256, 2)
outLnAdaK(const uint8_t* O8, const F8* wo8, const float* bias, B16* msa,
          const float* lnS, const float* lnO, F8* xn2,
          float outScale, int N, int L, int transCol, unsigned* ovf) {
#if AF2_MSA_ADA_DEV
  constexpr int R = 64, C = 256, LDV = 264;
  constexpr size_t STG = 4096u + 16384u;   // O8[64,64] + Wo8[256,64] = 20,480 B
  static_assert(2u * STG == SMEM_OUTLN && (size_t)R * LDV * 2u <= SMEM_OUTLN, "40 KB SMEM");

  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t smemBase = su(smem);
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3, wm = warp >> 1, wn = warp & 1;
  const size_t rows = (size_t)N * (size_t)L;
  const size_t row0 = (size_t)blockIdx.x * (size_t)R;

  const uint8_t* wBase = reinterpret_cast<const uint8_t*>(wo8);
  auto issue = [&](int kc, int s) {
    const uint32_t aOff = smemBase + (uint32_t)(s * STG);
    const uint32_t wOff = aOff + 4096u;
    const int r = tid >> 2, sub = tid & 3;
    const size_t gr = row0 + (size_t)r;
    cpAsync16u(aOff + sw64(r, sub), O8 + (gr < rows ? gr : 0u) * (size_t)C + kc * 64 + sub * 16, gr < rows);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int u = it * 256 + tid;
      const int n = u >> 2, c = u & 3;
      cpAsync16u(wOff + sw64(n, c), wBase + (size_t)n * (size_t)C + kc * 64 + c * 16, true);
    }
    cpCommit();
  };

  auto offA = [&](int kk) -> uint32_t {
    return sw64(wm * 16 + (lane & 15), kk * 2 + (lane >> 4));
  };
  auto offB = [&](int nBase, int kk) -> uint32_t {
    return sw64(nBase + (lane >> 4) * 8 + (lane & 7), kk * 2 + ((lane >> 3) & 1));
  };

  issue(0, 0);
  float acc[16][4] = {};
  for (int kc = 0; kc < 4; ++kc) {
    const int st = kc & 1;
    if (kc < 3) { issue(kc + 1, st ^ 1); cpWait<1>(); }
    else cpWait<0>();
    __syncthreads();
    const uint32_t aT = smemBase + (uint32_t)(st * STG);
    const uint32_t wT = aT + 4096u;
    uint32_t a0[4], a1[4];
    ldsm4u(a0, aT + offA(0));
    ldsm4u(a1, aT + offA(1));
#pragma unroll
    for (int p = 0; p < 8; ++p) {
      uint32_t b0[4], b1[4];
      ldsm4u(b0, wT + offB(wn * 128 + p * 16, 0));
      mma8f(acc[2 * p],     a0, b0[0], b0[1]);
      mma8f(acc[2 * p + 1], a0, b0[2], b0[3]);
      ldsm4u(b1, wT + offB(wn * 128 + p * 16, 1));
      mma8f(acc[2 * p],     a1, b1[0], b1[1]);
      mma8f(acc[2 * p + 1], a1, b1[2], b1[3]);
    }
    __syncthreads();
  }

  // Load msa [64, 256] BF16 into V [64, 264]
  B16* V = reinterpret_cast<B16*>(smem);
  const uint32_t vBase = smemBase;
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int u = it * 256 + tid;
    const int r = u >> 5, c8 = (u & 31) * 8;
    const size_t gr = row0 + (size_t)r;
    cpAsync16u(vBase + (uint32_t)((r * LDV + c8) * 2),
               msa + (gr < rows ? gr : 0u) * (size_t)C + c8, gr < rows);
  }
  cpCommit();

  const int c0 = lane * 8;
  float sc[8], of[8];
  *reinterpret_cast<float4*>(sc)     = __ldg(reinterpret_cast<const float4*>(lnS + c0));
  *reinterpret_cast<float4*>(sc + 4) = __ldg(reinterpret_cast<const float4*>(lnS + c0 + 4));
  *reinterpret_cast<float4*>(of)     = __ldg(reinterpret_cast<const float4*>(lnO + c0));
  *reinterpret_cast<float4*>(of + 4) = __ldg(reinterpret_cast<const float4*>(lnO + c0 + 4));
  cpWait<0>();
  __syncthreads();

  bool bad = false;
#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const int col = wn * 128 + nt * 8 + tig * 2;
    const float2 bf = __ldg(reinterpret_cast<const float2*>(bias + col));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int rl = wm * 16 + g + 8 * h;
      const bool ok = (row0 + (size_t)rl) < rows;
      uint32_t* p = reinterpret_cast<uint32_t*>(V + rl * LDV + col);
      const float2 rf = ldBf16x2(p);
      const float a = rf.x + fmaf(acc[nt][2 * h],     outScale, bf.x);
      const float b = rf.y + fmaf(acc[nt][2 * h + 1], outScale, bf.y);
      if (ok && !(isfinite(a) && isfinite(b))) bad = true;
      const B162 o2 = __floats2bfloat162_rn(a, b);
      uint32_t raw;
      memcpy(&raw, &o2, 4);
      if (ok && bf16x2NonFinite(raw)) bad = true;
      *p = raw;
    }
  }
  __syncthreads();

  uint8_t* xnBytes = reinterpret_cast<uint8_t*>(xn2);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r = warp + i * 8;
    const size_t row = row0 + (size_t)r;
    if (row >= rows) break;
    const uint4 ob = *reinterpret_cast<const uint4*>(V + r * LDV + c0);
    *reinterpret_cast<uint4*>(msa + row * (size_t)C + c0) = ob;
    const uint32_t w4[4] = { ob.x, ob.y, ob.z, ob.w };
    float v[8], sum = 0.f;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float2 f = ldBf16x2(&w4[e]);
      v[2 * e] = f.x; v[2 * e + 1] = f.y;
      if (!(isfinite(f.x) && isfinite(f.y))) bad = true;
      sum += f.x; sum += f.y;
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
    const float mean = sum * (1.f / 256.f);
    float qd = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { const float d = v[e] - mean; qd = fmaf(d, d, qd); }
#pragma unroll
    for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
    if (!isfinite(mean) || !isfinite(qd)) bad = true;
    const float inv = rsqrtf(qd * (1.f / 256.f) + 1e-5f);
    uint16_t q4[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float ya = fmaf((v[2 * e]     - mean) * inv, sc[2 * e],     of[2 * e])     * XN_SCALE;
      const float yb = fmaf((v[2 * e + 1] - mean) * inv, sc[2 * e + 1], of[2 * e + 1]) * XN_SCALE;
      q4[e] = e4x2Checked(ya, yb, true, bad);
    }
    const size_t dstRow = transCol ? ((row % (size_t)L) * (size_t)N + (row / (size_t)L)) : row;
    uint2 out2;
    out2.x = (uint32_t)q4[0] | ((uint32_t)q4[1] << 16);
    out2.y = (uint32_t)q4[2] | ((uint32_t)q4[3] << 16);
    *reinterpret_cast<uint2*>(xnBytes + dstRow * (size_t)C + c0) = out2;
  }
  if (__any_sync(~0u, bad)) { if (lane == 0 && ovf) atomicExch(ovf, 1u); }
#else
  (void)O8; (void)wo8; (void)bias; (void)msa; (void)lnS; (void)lnO; (void)xn2;
  (void)outScale; (void)N; (void)L; (void)transCol; (void)ovf;
#endif
}

// =================================================================================================
// Kernel 5: colFlashAdaK (Resident-KV E4M3 Column Attention, N <= MAX_COL_N=704, 2 CTA/SM, 1 barrier!)
// =================================================================================================
static __global__ void __launch_bounds__(256, 2)
colFlashAdaK(const uint8_t* colPack, uint8_t* O8, int L, int N, unsigned* ovf) {
#if AF2_MSA_ADA_DEV
  const int item = (int)blockIdx.x;
  const int l = item >> 3, h = item & 7;
  const int ktN = (N + 63) / 64;
  const int secBytes = ktN * 2048;
  const int itemBytes = 4 * secBytes;
  const uint8_t* base = colPack + (size_t)item * (size_t)itemBytes;
  const uint8_t* itemQ = base;
  const uint8_t* itemK = base + secBytes;
  const uint8_t* itemV = base + 2 * secBytes;
  const uint8_t* itemG = base + 3 * secBytes;

  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t smemBase = su(smem);
  const uint32_t smemK = smemBase;
  const uint32_t smemV = smemBase + (uint32_t)secBytes;
  uint8_t* smemOs = smem + 2 * secBytes;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3, qm = lane >> 3, l7 = lane & 7;

  // 1) Load entire K8 and V8T for this (l, h) item into SMEM ONCE
  const int total16 = ktN * 128;
  for (int u = tid; u < total16; u += 256) {
    const int kt = u >> 7, loc = u & 127;
    const int kr = loc >> 1, kc = loc & 1;
    cpAsync16u(smemK + (uint32_t)(kt * 2048) + kOff(kr, kc), itemK + kt * 2048 + kr * 32 + kc * 16, true);
    const int vd = loc >> 2, vc = loc & 3;
    cpAsync16u(smemV + (uint32_t)(kt * 2048) + vOff(vd, vc), itemV + kt * 2048 + vd * 64 + vc * 16, true);
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();   // ONLY CTA barrier in the entire kernel!

  uint8_t* Os = smemOs + warp * 512;
  const int rG = lane >> 1, c16G = (lane & 1) * 16;
  constexpr float outScaleOverV = OUT_E8_SCALE / V_E8_SCALE;
  constexpr float invG = 1.f / G_E8_SCALE;
  bool bad = false;

  // 2) Zero-barrier Q-tile loop: 8 warps * 16 rows = 128 Q-rows per pass
  for (int qBase = 0; qBase < N; qBase += 128) {
    const int q0 = qBase + warp * 16;
    if (q0 >= N) break;

    const int i0 = q0 + g, i1 = i0 + 8;
    uint32_t qa[4];
    qa[0] = (i0 < N) ? *reinterpret_cast<const uint32_t*>(itemQ + i0 * 32 + 4 * tig)      : 0u;
    qa[1] = (i1 < N) ? *reinterpret_cast<const uint32_t*>(itemQ + i1 * 32 + 4 * tig)      : 0u;
    qa[2] = (i0 < N) ? *reinterpret_cast<const uint32_t*>(itemQ + i0 * 32 + 16 + 4 * tig) : 0u;
    qa[3] = (i1 < N) ? *reinterpret_cast<const uint32_t*>(itemQ + i1 * 32 + 16 + 4 * tig) : 0u;

    float o[4][4] = {};
    float lsum0 = 0.f, lsum1 = 0.f;
    float mx0 = -INFINITY, mx1 = -INFINITY;

    for (int kt = 0; kt < ktN; ++kt) {
      const uint32_t ksOff = smemK + (uint32_t)(kt * 2048);
      const uint32_t vsOff = smemV + (uint32_t)(kt * 2048);
      const bool isLast = (kt == ktN - 1);

      uint32_t sh[8][2];
#pragma unroll
      for (int nt = 0; nt < 8; nt += 2) {
        uint32_t kb[4];
        const int key = nt * 8 + (qm >> 1) * 8 + l7;
        ldsm4u(kb, ksOff + kOff(key, qm & 1));
#if AF2_MSA_ADA_MMA8H
        sh[nt][0] = 0u; sh[nt][1] = 0u;
        sh[nt + 1][0] = 0u; sh[nt + 1][1] = 0u;
        mma8h(sh[nt],     qa, kb[0], kb[1]);
        mma8h(sh[nt + 1], qa, kb[2], kb[3]);
#else
        float sf0[4] = {}, sf1[4] = {};
        mma8f(sf0, qa, kb[0], kb[1]);
        mma8f(sf1, qa, kb[2], kb[3]);
        __half2 h00 = __floats2half2_rn(sf0[0], sf0[1]), h01 = __floats2half2_rn(sf0[2], sf0[3]);
        __half2 h10 = __floats2half2_rn(sf1[0], sf1[1]), h11 = __floats2half2_rn(sf1[2], sf1[3]);
        sh[nt][0]     = *reinterpret_cast<const uint32_t*>(&h00);
        sh[nt][1]     = *reinterpret_cast<const uint32_t*>(&h01);
        sh[nt + 1][0] = *reinterpret_cast<const uint32_t*>(&h10);
        sh[nt + 1][1] = *reinterpret_cast<const uint32_t*>(&h11);
#endif
      }
      if (__builtin_expect(isLast, 0)) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int jg = kt * 64 + nt * 8 + tig * 2;
          if (jg >= N) {
            sh[nt][0] = (sh[nt][0] & 0xFFFF0000u) | 0xFC00u;
            sh[nt][1] = (sh[nt][1] & 0xFFFF0000u) | 0xFC00u;
          }
          if (jg + 1 >= N) {
            sh[nt][0] = (sh[nt][0] & 0xFFFFu) | 0xFC000000u;
            sh[nt][1] = (sh[nt][1] & 0xFFFFu) | 0xFC000000u;
          }
        }
      }

      uint32_t x0 = sh[0][0], x1 = sh[0][1];
#pragma unroll
      for (int nt = 1; nt < 8; ++nt) { x0 = hmax2u(x0, sh[nt][0]); x1 = hmax2u(x1, sh[nt][1]); }
      const __half2 h0 = *reinterpret_cast<const __half2*>(&x0);
      const __half2 h1 = *reinterpret_cast<const __half2*>(&x1);
      float t0 = fmaxf(__low2float(h0), __high2float(h0));
      float t1 = fmaxf(__low2float(h1), __high2float(h1));
      if ((i0 < N && !(t0 < 65000.f)) || (i1 < N && !(t1 < 65000.f))) bad = true;
      t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
      t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
      const float n0 = __half2float(__float2half(fmaxf(mx0, t0)));
      const float n1 = __half2float(__float2half(fmaxf(mx1, t1)));
      const float c0 = exp2f(mx0 - n0), c1 = exp2f(mx1 - n1);
      mx0 = n0; mx1 = n1;
#pragma unroll
      for (int et = 0; et < 4; ++et) { o[et][0] *= c0; o[et][1] *= c0; o[et][2] *= c1; o[et][3] *= c1; }
      lsum0 *= c0; lsum1 *= c1;

      const __half2 h8 = __float2half2_rn(8.f), hn0 = __float2half2_rn(mx0), hn1 = __float2half2_rn(mx1);     // (as the row attention's)
#pragma unroll
      for (int t = 0; t < 2; ++t) {
        auto e = [&](int nt, int hr) {
          __half2 d = __hadd2(__hsub2(*reinterpret_cast<__half2*>(&sh[nt][hr]), hr ? hn1 : hn0), h8);
          return e4m3x2_h(ex2h2(*reinterpret_cast<uint32_t*>(&d)));
        };
        uint32_t pa[4];
        pa[0] = e(4 * t, 0)     | (e(4 * t + 1, 0) << 16);
        pa[1] = e(4 * t, 1)     | (e(4 * t + 1, 1) << 16);
        pa[2] = e(4 * t + 2, 0) | (e(4 * t + 3, 0) << 16);
        pa[3] = e(4 * t + 2, 1) | (e(4 * t + 3, 1) << 16);
        mma8f_lsum(lsum0, lsum1, pa, 0x38383838u, 0x38383838u);
#pragma unroll
        for (int et = 0; et < 4; et += 2) {
          uint32_t vb[4];
          const int dim = et * 8 + (qm >> 1) * 8 + l7;
          ldsm4u(vb, vsOff + vOff(dim, t * 2 + (qm & 1)));
          mma8f(o[et],     pa, vb[0], vb[1]);
          mma8f(o[et + 1], pa, vb[2], vb[3]);
        }
      }
    }

    // Fused G8 gate + O8 store into [N, L, 256]
    const int rowG = q0 + rG;
    *reinterpret_cast<uint4*>(Os + rG * 32 + c16G) =
        (rowG < N) ? *reinterpret_cast<const uint4*>(itemG + rowG * 32 + c16G) : make_uint4(0u, 0u, 0u, 0u);
    __syncwarp();
    uint16_t gLo[4], gHi[4];
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      gLo[et] = *reinterpret_cast<const uint16_t*>(Os + g * 32 + et * 8 + tig * 2);
      gHi[et] = *reinterpret_cast<const uint16_t*>(Os + (g + 8) * 32 + et * 8 + tig * 2);
    }
    __syncwarp();
    const bool ok0 = (i0 < N), ok1 = (i1 < N);
    if ((ok0 && !(lsum0 > 0.f && isfinite(lsum0))) || (ok1 && !(lsum1 > 0.f && isfinite(lsum1)))) bad = true;
    const float s0 = (lsum0 > 0.f) ? (outScaleOverV / lsum0) : 0.f;
    const float s1 = (lsum1 > 0.f) ? (outScaleOverV / lsum1) : 0.f;
#pragma unroll
    for (int et = 0; et < 4; ++et) {
      const float sg00 = sigmF(e4ToFloat((uint8_t)(gLo[et] & 0xFFu)) * invG);
      const float sg01 = sigmF(e4ToFloat((uint8_t)(gLo[et] >> 8))    * invG);
      const float sg10 = sigmF(e4ToFloat((uint8_t)(gHi[et] & 0xFFu)) * invG);
      const float sg11 = sigmF(e4ToFloat((uint8_t)(gHi[et] >> 8))    * invG);
      const uint16_t qLo = e4x2Checked(o[et][0] * s0 * sg00, o[et][1] * s0 * sg01, ok0, bad);
      const uint16_t qHi = e4x2Checked(o[et][2] * s1 * sg10, o[et][3] * s1 * sg11, ok1, bad);
      *reinterpret_cast<uint16_t*>(Os + g * 32 + et * 8 + tig * 2)       = qLo;
      *reinterpret_cast<uint16_t*>(Os + (g + 8) * 32 + et * 8 + tig * 2) = qHi;
    }
    __syncwarp();
    if (rowG < N) {
      *reinterpret_cast<uint4*>(O8 + ((size_t)rowG * (size_t)L + (size_t)l) * 256u + (size_t)(h * 32 + c16G)) =
          *reinterpret_cast<const uint4*>(Os + rG * 32 + c16G);
    }
    __syncwarp();
  }
  if (__any_sync(~0u, bad)) { if (lane == 0 && ovf) atomicExch(ovf, 1u); }
#else
  (void)colPack; (void)O8; (void)L; (void)N; (void)ovf;
#endif
}

// =================================================================================================
// Kernel 6: msaTransAdaK<FUSE_COL_OUT> (BM=128, C=256, I=1024, NC=64, 16 warps/SM, 3-stage, 96 KB SMEM)
//   - Used 1 barriers, <= 128 regs, 0 B spills, halves L2 weight traffic vs f8m::transition8K<256,4>.
//   - FUSE_COL_OUT=true : O8*Wo8 + bO + BF16 msa -> exact 2-pass LN -> Xs[128,256] -> W1/ReLU/W2 -> msa.
//   - FUSE_COL_OUT=false: xn8 (or exact 2-pass LN(msa)) -> Xs[128,256] -> W1/ReLU/W2 -> msa.
// =================================================================================================
struct TransParams {
  const uint8_t* o8;
  const F8* wo8;
  const float* bO;
  float sO;
  const F8* xn8;
  B16* msa;
  const float* lnS;
  const float* lnO;
  const F8* w1t;
  const F8* w2t;
  const float* b1;
  const float* b2;
  float s1;
  float s2;
  size_t rows;
  unsigned* ovf;
};

template <bool FUSE_COL_OUT>
static __global__ void __launch_bounds__(512, 1)
msaTransAdaK(const __grid_constant__ TransParams p) {
#if AF2_MSA_ADA_DEV
  constexpr int BM = 128, C = 256, NC = 64, NCH = TRANS_I / NC;   // 16 chunks
  constexpr size_t OFF_W  = 0u;        // 3 * 16,384 = 49,152 B
  constexpr size_t OFF_SH = 49152u;    // 128 * 64   =  8,192 B (ends at 57,344 B)
  constexpr size_t OFF_SX = 65536u;    // 4 * 128 * 64 = 32,768 B (ends at 98,304 B)
  static_assert(OFF_SX + 32768u == SMEM_TRANS && SMEM_TRANS <= 101376u, "96 KB SMEM budget");

  extern __shared__ __align__(16) uint8_t smem[];
  const uint32_t smemBase = su(smem);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3, wm = warp >> 1, wn = warp & 1;   // wm: 0..7, wn: 0..1
  const size_t row0 = (size_t)blockIdx.x * (size_t)BM;

  auto offA = [&](int kk) -> uint32_t {
    return sw64(wm * 16 + (lane & 15), kk * 2 + (lane >> 4));
  };
  auto offB = [&](int nBase, int kk) -> uint32_t {
    return sw64(nBase + (lane >> 4) * 8 + (lane & 7), kk * 2 + ((lane >> 3) & 1));
  };

  bool bad = false;

  // ---- Prologue: build Xs [4 k-slabs][128 rows][64 bytes] at OFF_SX ----
  if constexpr (FUSE_COL_OUT) {
    // Phase A: O8[128, 256] @ Wo8[256, 256]^T (2 stages * 24,576 B = 49,152 B inside [0..65,536))
    constexpr size_t OSTG = 8192u + 16384u;
    const uint8_t* woBase = reinterpret_cast<const uint8_t*>(p.wo8);
    auto issueO = [&](int kc, int s) {
      const uint32_t aOff = smemBase + (uint32_t)(s * OSTG);
      const uint32_t wOff = aOff + 8192u;
      const int r = tid >> 2, sub = tid & 3;   // 512 threads = 128 rows * 4 chunks -> 1 load/thread!
      const size_t gr = row0 + (size_t)r;
      cpAsync16u(aOff + sw64(r, sub), p.o8 + (gr < p.rows ? gr : 0u) * (size_t)C + kc * 64 + sub * 16, gr < p.rows);
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int u = it * 512 + tid;
        const int n = u >> 2, c = u & 3;
        cpAsync16u(wOff + sw64(n, c), woBase + (size_t)n * (size_t)C + kc * 64 + c * 16, true);
      }
      cpCommit();
    };
    auto swBf = [](int r, int c8) -> int { return r * 256 + ((c8 ^ ((r >> 1) & 3)) << 3); };
    B16* V = reinterpret_cast<B16*>(smem);
    {
      issueO(0, 0);
      float oAcc[16][4] = {};
#pragma unroll 1
      for (int kc = 0; kc < 4; ++kc) {
        const int st = kc & 1;
        if (kc < 3) { issueO(kc + 1, st ^ 1); cpWait<1>(); }
        else cpWait<0>();
        __syncthreads();
        const uint32_t aT = smemBase + (uint32_t)(st * OSTG);
        const uint32_t wT = aT + 8192u;
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
          uint32_t aReg[4];
          ldsm4u(aReg, aT + offA(kk));
#pragma unroll
          for (int pIdx = 0; pIdx < 8; ++pIdx) {
            uint32_t b[4];
            ldsm4u(b, wT + offB(wn * 128 + pIdx * 16, kk));
            mma8f(oAcc[2 * pIdx],     aReg, b[0], b[1]);
            mma8f(oAcc[2 * pIdx + 1], aReg, b[2], b[3]);
          }
        }
        __syncthreads();
      }

      // Phase B: load msa[128, 256] BF16 into smem[0..65,536) XOR-swizzled, add oAcc*sO + bO
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int u = it * 512 + tid;
        const int r = u >> 5, c8 = u & 31;
        const size_t gr = row0 + (size_t)r;
        cpAsync16u(smemBase + (uint32_t)(swBf(r, c8) * 2),
                   p.msa + (gr < p.rows ? gr : 0u) * (size_t)C + c8 * 8, gr < p.rows);
      }
      cpCommit();
      cpWait<0>();
      __syncthreads();

#pragma unroll
      for (int nt = 0; nt < 16; ++nt) {
        const int col = wn * 128 + nt * 8 + tig * 2;
        const float2 bf = __ldg(reinterpret_cast<const float2*>(p.bO + col));
        const int c8 = col >> 3, sub = col & 7;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int rl = wm * 16 + g + 8 * h;
          const bool ok = (row0 + (size_t)rl) < p.rows;
          uint32_t* ptr = reinterpret_cast<uint32_t*>(V + swBf(rl, c8) + sub);
          const float2 rf = ldBf16x2(ptr);
          const float a = rf.x + fmaf(oAcc[nt][2 * h],     p.sO, bf.x);
          const float b = rf.y + fmaf(oAcc[nt][2 * h + 1], p.sO, bf.y);
          if (ok && !(isfinite(a) && isfinite(b))) bad = true;
          const B162 o2 = __floats2bfloat162_rn(a, b);
          uint32_t raw;
          memcpy(&raw, &o2, 4);
          if (ok && bf16x2NonFinite(raw)) bad = true;
          *ptr = raw;
        }
      }
      __syncthreads();
    }

    // oAcc is now completely dead -> load lnS/lnO, write L2-hot msa, compute exact 2-pass LN -> Xs
    const int c0 = lane * 8;
    float sc[8], of[8];
    *reinterpret_cast<float4*>(sc)     = __ldg(reinterpret_cast<const float4*>(p.lnS + c0));
    *reinterpret_cast<float4*>(sc + 4) = __ldg(reinterpret_cast<const float4*>(p.lnS + c0 + 4));
    *reinterpret_cast<float4*>(of)     = __ldg(reinterpret_cast<const float4*>(p.lnO + c0));
    *reinterpret_cast<float4*>(of + 4) = __ldg(reinterpret_cast<const float4*>(p.lnO + c0 + 4));

    const int kc = lane >> 3, sub8 = lane & 7, ch16 = sub8 >> 1;
#pragma unroll 1
    for (int i = 0; i < 8; ++i) {
      const int rl = warp * 8 + i;
      const size_t gr = row0 + (size_t)rl;
      const bool ok = gr < p.rows;
      uint4 ob = make_uint4(0u, 0u, 0u, 0u);
      if (ok) {
        ob = *reinterpret_cast<const uint4*>(V + swBf(rl, lane));
        *reinterpret_cast<uint4*>(p.msa + gr * (size_t)C + c0) = ob;   // stays L2-hot for final epilogue!
      }
      const uint32_t w4[4] = { ob.x, ob.y, ob.z, ob.w };
      float v[8], sum = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 f = ldBf16x2(&w4[e]);
        v[2 * e] = f.x; v[2 * e + 1] = f.y;
        if (ok && !(isfinite(f.x) && isfinite(f.y))) bad = true;
        sum += f.x; sum += f.y;
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum * (1.f / 256.f);
      float qd = 0.f;
      if (ok) {
#pragma unroll
        for (int e = 0; e < 8; ++e) { const float d = v[e] - mean; qd = fmaf(d, d, qd); }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
      if (ok && (!isfinite(mean) || !isfinite(qd))) bad = true;
      const float inv = rsqrtf(qd * (1.f / 256.f) + 1e-5f);
      uint16_t q4[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float ya = fmaf((v[2 * e]     - mean) * inv, sc[2 * e],     of[2 * e])     * XN_SCALE;
        const float yb = fmaf((v[2 * e + 1] - mean) * inv, sc[2 * e + 1], of[2 * e + 1]) * XN_SCALE;
        q4[e] = e4x2Checked(ya, yb, ok, bad);
      }
      const int sw = ((ch16 ^ ((rl >> 1) & 3)) << 4) + ((sub8 & 1) << 3);
      *reinterpret_cast<uint2*>(smem + OFF_SX + (size_t)kc * (size_t)BM * 64u + (size_t)rl * 64u + sw) =
          make_uint2((uint32_t)q4[0] | ((uint32_t)q4[1] << 16), (uint32_t)q4[2] | ((uint32_t)q4[3] << 16));
    }
    __syncthreads();
  } else {
    // Standalone: load xn8 directly OR compute fused 2-pass FP32 LN from msa BF16 into Xs
    const int kc = lane >> 3, sub8 = lane & 7, ch16 = sub8 >> 1;
    if (p.xn8) {
      const uint8_t* xBytes = reinterpret_cast<const uint8_t*>(p.xn8);
#pragma unroll 1
      for (int i = 0; i < 8; ++i) {
        const int rl = warp * 8 + i;
        const size_t gr = row0 + (size_t)rl;
        const uint2 u = (gr < p.rows) ? *reinterpret_cast<const uint2*>(xBytes + gr * (size_t)C + lane * 8)
                                      : make_uint2(0u, 0u);
        const int sw = ((ch16 ^ ((rl >> 1) & 3)) << 4) + ((sub8 & 1) << 3);
        *reinterpret_cast<uint2*>(smem + OFF_SX + (size_t)kc * (size_t)BM * 64u + (size_t)rl * 64u + sw) = u;
      }
    } else {
      const int c0 = lane * 8;
      float sc[8], of[8];
      *reinterpret_cast<float4*>(sc)     = __ldg(reinterpret_cast<const float4*>(p.lnS + c0));
      *reinterpret_cast<float4*>(sc + 4) = __ldg(reinterpret_cast<const float4*>(p.lnS + c0 + 4));
      *reinterpret_cast<float4*>(of)     = __ldg(reinterpret_cast<const float4*>(p.lnO + c0));
      *reinterpret_cast<float4*>(of + 4) = __ldg(reinterpret_cast<const float4*>(p.lnO + c0 + 4));
#pragma unroll 1
      for (int i = 0; i < 8; ++i) {
        const int rl = warp * 8 + i;
        const size_t gr = row0 + (size_t)rl;
        const bool ok = gr < p.rows;
        const uint4 ob = ok ? *reinterpret_cast<const uint4*>(p.msa + gr * (size_t)C + c0) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t w4[4] = { ob.x, ob.y, ob.z, ob.w };
        float v[8], sum = 0.f;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = ldBf16x2(&w4[e]);
          v[2 * e] = f.x; v[2 * e + 1] = f.y;
          if (ok && !(isfinite(f.x) && isfinite(f.y))) bad = true;
          sum += f.x; sum += f.y;
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
        const float mean = sum * (1.f / 256.f);
        float qd = 0.f;
        if (ok) {
#pragma unroll
          for (int e = 0; e < 8; ++e) { const float d = v[e] - mean; qd = fmaf(d, d, qd); }
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
        if (ok && (!isfinite(mean) || !isfinite(qd))) bad = true;
        const float inv = rsqrtf(qd * (1.f / 256.f) + 1e-5f);
        uint16_t q4[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float ya = fmaf((v[2 * e]     - mean) * inv, sc[2 * e],     of[2 * e])     * XN_SCALE;
          const float yb = fmaf((v[2 * e + 1] - mean) * inv, sc[2 * e + 1], of[2 * e + 1]) * XN_SCALE;
          q4[e] = e4x2Checked(ya, yb, ok, bad);
        }
        const int sw = ((ch16 ^ ((rl >> 1) & 3)) << 4) + ((sub8 & 1) << 3);
        *reinterpret_cast<uint2*>(smem + OFF_SX + (size_t)kc * (size_t)BM * 64u + (size_t)rl * 64u + sw) =
            make_uint2((uint32_t)q4[0] | ((uint32_t)q4[1] << 16), (uint32_t)q4[2] | ((uint32_t)q4[3] << 16));
      }
    }
    __syncthreads();
  }

  // ---- Main 3-Stage Pipelined Transition Loop (16 chunks of NC=64) ----
  const uint32_t sW_u = smemBase + (uint32_t)OFF_W;
  const uint32_t sH_u = smemBase + (uint32_t)OFF_SH;
  const uint32_t sX_u = smemBase + (uint32_t)OFF_SX;
  const uint8_t* w1Bytes = reinterpret_cast<const uint8_t*>(p.w1t);
  const uint8_t* w2Bytes = reinterpret_cast<const uint8_t*>(p.w2t);
  auto issueStage = [&](int stIdx) {
    const int j = stIdx >> 1;
    const int isW2 = stIdx & 1;
    const int slot = stIdx % 3;
    const uint32_t dst = sW_u + (uint32_t)(slot * 16384);
    if (!isW2) {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int u = it * 512 + tid;
        const int n = u >> 4, c16 = u & 15, kc = c16 >> 2, sub = c16 & 3;
        cpAsync16u(dst + (uint32_t)(kc * 4096) + sw64(n, sub),
                   w1Bytes + (size_t)(j * 64 + n) * 256u + c16 * 16, true);
      }
    } else {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int u = it * 512 + tid;
        const int n = u >> 2, sub = u & 3;
        cpAsync16u(dst + sw64(n, sub),
                   w2Bytes + (size_t)n * (size_t)TRANS_I + j * 64 + sub * 16, true);
      }
    }
    cpCommit();
  };

  issueStage(0);   // W1_0 -> slot 0
  issueStage(1);   // W2_0 -> slot 1

  float acc[16][4] = {};
#pragma unroll 1
  for (int j = 0; j < NCH; ++j) {
    // 1) W1_j
    const int stW1 = 2 * j;
    const int slot1 = stW1 % 3;
    cpWait<1>();
    __syncthreads();
    if (stW1 + 2 < 2 * NCH) issueStage(stW1 + 2);

    const uint32_t w1Base = sW_u + (uint32_t)(slot1 * 16384);
    float ha[4][4] = {};
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
      const uint32_t xT = sX_u + (uint32_t)(kc * BM * 64);
      const uint32_t wT = w1Base + (uint32_t)(kc * 4096);
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t aReg[4], b[4];
        ldsm4u(aReg, xT + offA(kk));
        ldsm4u(b, wT + offB(wn * 32 + 0,  kk));
        mma8f(ha[0], aReg, b[0], b[1]);
        mma8f(ha[1], aReg, b[2], b[3]);
        ldsm4u(b, wT + offB(wn * 32 + 16, kk));
        mma8f(ha[2], aReg, b[0], b[1]);
        mma8f(ha[3], aReg, b[2], b[3]);
      }
    }

    // Bias + pre-ReLU !isfinite + ReLU + MID_SCALE + <=448 check -> Hs [128, 64] (sw64)
    const int rl0 = wm * 16 + g, rl1 = rl0 + 8;
    const bool ok0 = (row0 + (size_t)rl0) < p.rows, ok1 = (row0 + (size_t)rl1) < p.rows;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int c = wn * 32 + k * 8 + 2 * tig;
      const float2 bf = __ldg(reinterpret_cast<const float2*>(p.b1 + j * 64 + c));
      const float u0 = fmaf(ha[k][0], p.s1, bf.x), u1 = fmaf(ha[k][1], p.s1, bf.y);
      const float u2 = fmaf(ha[k][2], p.s1, bf.x), u3 = fmaf(ha[k][3], p.s1, bf.y);
      if ((ok0 && !(isfinite(u0) && isfinite(u1))) || (ok1 && !(isfinite(u2) && isfinite(u3)))) bad = true;
      const uint16_t q0 = e4x2Checked(fmaxf(u0, 0.f) * MID_SCALE, fmaxf(u1, 0.f) * MID_SCALE, ok0, bad);
      const uint16_t q1 = e4x2Checked(fmaxf(u2, 0.f) * MID_SCALE, fmaxf(u3, 0.f) * MID_SCALE, ok1, bad);
      const int c16 = c >> 4, in16 = c & 15;
      *reinterpret_cast<uint16_t*>(smem + OFF_SH + sw64(rl0, c16) + in16) = q0;
      *reinterpret_cast<uint16_t*>(smem + OFF_SH + sw64(rl1, c16) + in16) = q1;
    }

    // 2) W2_j (single __syncthreads syncs BOTH Hs and W2_j!)
    const int stW2 = 2 * j + 1;
    const int slot2 = stW2 % 3;
    if (stW2 + 1 < 2 * NCH) cpWait<1>();
    else cpWait<0>();
    __syncthreads();
    if (stW2 + 2 < 2 * NCH) issueStage(stW2 + 2);

    const uint32_t w2Base = sW_u + (uint32_t)(slot2 * 16384);
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      uint32_t hReg[4];
      ldsm4u(hReg, sH_u + offA(kk));
#pragma unroll
      for (int pIdx = 0; pIdx < 8; ++pIdx) {
        uint32_t b[4];
        ldsm4u(b, w2Base + offB(wn * 128 + pIdx * 16, kk));
        mma8f(acc[2 * pIdx],     hReg, b[0], b[1]);
        mma8f(acc[2 * pIdx + 1], hReg, b[2], b[3]);
      }
    }
  }

  // ---- Final Epilogue: XOR-swizzled SMEM staging + b2 + BF16 residual RMW + finiteness ----
  __syncthreads();
  float* Ys = reinterpret_cast<float*>(smem) + warp * 16 * 32;   // 16 warps * 2,048 B = 32,768 B <= 98,304 B
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const int colBase = wn * 128 + q * 32;
    const float4 b2_4 = __ldg(reinterpret_cast<const float4*>(p.b2 + colBase + (lane & 7) * 4));
#pragma unroll
    for (int e8 = 0; e8 < 4; ++e8) {
      const int c = (e8 * 8 + 2 * tig) ^ ((g & 3) << 3);
      *reinterpret_cast<float2*>(Ys + g * 32 + c)       = make_float2(acc[q * 4 + e8][0], acc[q * 4 + e8][1]);
      *reinterpret_cast<float2*>(Ys + (g + 8) * 32 + c) = make_float2(acc[q * 4 + e8][2], acc[q * 4 + e8][3]);
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int rl = i * 4 + (lane >> 3), cl = (lane & 7) * 4;
      const int clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
      const size_t row = row0 + (size_t)(wm * 16 + rl);
      if (row < p.rows) {
        const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * 32 + clSw);
        uint2* dp = reinterpret_cast<uint2*>(p.msa + row * (size_t)C + colBase + cl);
        const uint2 cur = *dp;
        const float2 f0 = ldBf16x2(&cur.x), f1 = ldBf16x2(&cur.y);
        const float v0 = f0.x + fmaf(a4.x, p.s2, b2_4.x), v1 = f0.y + fmaf(a4.y, p.s2, b2_4.y);
        const float v2 = f1.x + fmaf(a4.z, p.s2, b2_4.z), v3 = f1.y + fmaf(a4.w, p.s2, b2_4.w);
        if (!(isfinite(v0) && isfinite(v1) && isfinite(v2) && isfinite(v3))) bad = true;
        const B162 o0 = __floats2bfloat162_rn(v0, v1), o1 = __floats2bfloat162_rn(v2, v3);
        uint2 out2;
        memcpy(&out2.x, &o0, 4); memcpy(&out2.y, &o1, 4);
        if (bf16x2NonFinite(out2.x) || bf16x2NonFinite(out2.y)) bad = true;
        *dp = out2;
      }
    }
    __syncwarp();
  }
  if (__any_sync(~0u, bad)) { if (lane == 0 && p.ovf) atomicExch(p.ovf, 1u); }
#else
  (void)p;
#endif
}

// =================================================================================================
// Host launch wrappers & capability probe
// =================================================================================================
#if LF_AF2_MSA_ADA_SM12
bool readySm12(int dev, int cc) {
  int major, minor, limit;
  if (cudaPeekAtLastError() != cudaSuccess || (cc != 120 && cc != 121) ||
      !probeOk(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev)) ||
      !probeOk(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev)) ||
      major * 10 + minor != cc ||
      !probeOk(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev)) ||
      limit < (int)SMEM_TRANS) return false;

  // The launch bounds alone also match the stubs. Check each loaded body and its opt-in size.
  auto check = [&](auto kernel, int threads, size_t bytes) {
    cudaFuncAttributes a{};
    return probeOk(cudaFuncGetAttributes(&a, kernel)) &&
           a.binaryVersion == cc && a.ptxVersion >= cc && a.numRegs > 4 &&
           a.maxThreadsPerBlock == threads && a.sharedSizeBytes + bytes <= (size_t)limit &&
           probeOk(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)bytes)) &&
           probeOk(cudaFuncGetAttributes(&a, kernel)) && a.maxDynamicSharedSizeBytes >= (int)bytes;
  };
  return check(qkvgAdaK<false>, 256, SMEM_QKVG) && check(qkvgAdaK<true>, 256, SMEM_QKVG) &&
         check(rowFlashAdaK, 256, SMEM_ROWFL) && check(outLnAdaK, 256, SMEM_OUTLN) &&
         check(colFlashAdaK, 256, colFlashSmem(MAX_COL_N)) &&
         check(msaTransAdaK<false>, 512, SMEM_TRANS) && check(msaTransAdaK<true>, 512, SMEM_TRANS);
}
#endif

bool ready() {
  RelaxedCaptureGuard guard;
  int dev = 0, major = 0, minor = 0, maxSmem = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxSmem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (major != 8 || minor != 9 || (size_t)maxSmem < SMEM_TRANS) return false;
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, probeSm89K) != cudaSuccess ||
      attr.maxThreadsPerBlock != 32 || attr.binaryVersion != 89 || attr.ptxVersion < 89) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(qkvgAdaK<false>,     cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_QKVG)  != cudaSuccess ||
      cudaFuncSetAttribute(qkvgAdaK<true>,      cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_QKVG)  != cudaSuccess ||
      cudaFuncSetAttribute(rowFlashAdaK,        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_ROWFL) != cudaSuccess ||
      cudaFuncSetAttribute(outLnAdaK,           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_OUTLN) != cudaSuccess ||
      cudaFuncSetAttribute(colFlashAdaK,        cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_ROWFL) != cudaSuccess ||
      cudaFuncSetAttribute(msaTransAdaK<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_TRANS) != cudaSuccess ||
      cudaFuncSetAttribute(msaTransAdaK<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_TRANS) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

void launchRowQkvg(const F8* xn8, const F8* wq8, const float* gateBias,
                   uint8_t* q8, uint8_t* k8, uint8_t* v8t, uint8_t* g8,
                   int N, int L, float baseScale, float attnScale, unsigned* ovf, cudaStream_t stream) {
  constexpr float kLog2E = 1.44269504088896340736f;
  const dim3 grid((unsigned)((L + 63) / 64), (unsigned)N);
  const float sQ = baseScale * (attnScale * kLog2E * 2.f);
  const float sK = baseScale * 0.5f;
  const float sV = baseScale * V_E8_SCALE;
  qkvgAdaK<false><<<grid, 256, SMEM_QKVG, stream>>>(
      xn8, wq8, gateBias, q8, k8, v8t, g8, N, L, sQ, sK, sV, baseScale, ovf);
}

void launchRowFlash(const uint8_t* q8, const uint8_t* k8, const uint8_t* v8t, const uint8_t* g8,
                    const half* bias, int biasStride, uint8_t* o8,
                    int N, int L, unsigned* ovf, cudaStream_t stream) {
  const int nk = ((L + 63) / 64) * 64;
  const dim3 grid((unsigned)((L + 63) / 64), (unsigned)(((N + 3) / 4) * HEADS));
  rowFlashAdaK<<<grid, 256, SMEM_ROWFL, stream>>>(q8, k8, v8t, g8, bias, biasStride, o8, L, nk, N, ovf);
}

void launchOutLn(const uint8_t* o8, const F8* wo8, const float* bias,
                 B16* msa, const float* lnS, const float* lnO, F8* xn2,
                 float outScale, int N, int L, bool transCol, unsigned* ovf, cudaStream_t stream) {
  const size_t rows = (size_t)N * (size_t)L;
  const unsigned grid = (unsigned)((rows + 63u) / 64u);
  outLnAdaK<<<grid, 256, SMEM_OUTLN, stream>>>(
      o8, wo8, bias, msa, lnS, lnO, xn2, outScale, N, L, transCol ? 1 : 0, ovf);
}

void launchColQkvgPack(const F8* xn8, const F8* wq8, const float* gateBias,
                       uint8_t* colPack, int L, int N, float baseScale, float attnScale,
                       unsigned* ovf, cudaStream_t stream) {
  constexpr float kLog2E = 1.44269504088896340736f;
  const dim3 grid((unsigned)((N + 63) / 64), (unsigned)L);
  const float sQ = baseScale * (attnScale * kLog2E * 2.f);
  const float sK = baseScale * 0.5f;
  const float sV = baseScale * V_E8_SCALE;
  qkvgAdaK<true><<<grid, 256, SMEM_QKVG, stream>>>(
      xn8, wq8, gateBias, colPack, nullptr, nullptr, nullptr, L, N, sQ, sK, sV, baseScale, ovf);
}

void launchColFlash(const uint8_t* colPack, uint8_t* o8, int L, int N, unsigned* ovf, cudaStream_t stream) {
  const unsigned grid = (unsigned)(L * HEADS);
  const size_t smem = colFlashSmem(N);
  colFlashAdaK<<<grid, 256, smem, stream>>>(colPack, o8, L, N, ovf);
}

void launchColOutTrans(const uint8_t* o8, const F8* wo8, const float* bO, float sO,
                       B16* msa, const float* lnS, const float* lnO,
                       const F8* w1t, const F8* w2t,
                       const float* b1, const float* b2, float s1, float s2,
                       size_t rows, unsigned* ovf, cudaStream_t stream) {
  const unsigned grid = (unsigned)((rows + 127u) / 128u);
  const TransParams tp{ o8, wo8, bO, sO, nullptr, msa, lnS, lnO, w1t, w2t, b1, b2, s1, s2, rows, ovf };
  msaTransAdaK<true><<<grid, 512, SMEM_TRANS, stream>>>(tp);
}

void launchMsaTrans(const F8* xn8, B16* msa,
                    const float* lnS, const float* lnO,
                    const F8* w1t, const F8* w2t,
                    const float* b1, const float* b2, float s1, float s2,
                    size_t rows, unsigned* ovf, cudaStream_t stream) {
  const unsigned grid = (unsigned)((rows + 127u) / 128u);
  const TransParams tp{ nullptr, nullptr, nullptr, 0.f, xn8, msa, lnS, lnO, w1t, w2t, b1, b2, s1, s2, rows, ovf };
  msaTransAdaK<false><<<grid, 512, SMEM_TRANS, stream>>>(tp);
}

}  // namespace af2_msa_ada
#endif
