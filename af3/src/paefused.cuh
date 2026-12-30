#pragma once
// Cross-arch (sm_80/89/90a/100a/120a), arbitrary-width (C % 32 == 0) one-pass fused PAE + pTM + chainTM
// (+ optional extra TM term for Chai-1 multi-chain / Nucleo RNA) and Boltz-2 intra/inter split PAE,
// using round-to-nearest-even TF32 mma.sync.m16n8k8 (matching cublasGemmEx CUBLAS_COMPUTE_32F_FAST_TF32).
// Also provides 0-ULP bit-exact direct pair initialization eliminating the D2D trunkPair copy for all C % 4 == 0.
#include <atomic>
#include <cuda_bf16.h>
#include <cstdint>

namespace paefused {

// Direct pair initialization for arbitrary C divisible by 4 (both P16 and float):
// 1 warp per (i, j) pair reading trunkPair once and writing dstPair once, eliminating the D2D memcpy.
// Exact same arithmetic order as confidencePairInitK (0-ULP bit-exact).
template <class PT>
__global__ void pairInitDirectK(float* __restrict__ dstPair, const float* __restrict__ srcPair,
                                const float* __restrict__ left, const float* __restrict__ right,
                                const int* __restrict__ binOf, const float* __restrict__ sqOf,
                                const float* __restrict__ pairMask, const float* __restrict__ Wd,
                                const float* __restrict__ Wdist, int n, int C, bool caBins, bool unmasked) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const size_t ij = ((size_t)blockIdx.x << 3) + (size_t)warp;
  if (ij >= (size_t)n * (size_t)n) return;
  const int i = (int)(ij / (size_t)n), j = (int)(ij - (size_t)i * (size_t)n);
  const int bin = __ldg(binOf + ij);
  const float m = (bin >= 0) ? (unmasked ? 1.f : __ldg(pairMask + ij)) : 0.f;
  const bool useDist = (!caBins && Wdist != nullptr);
  const float dist = useDist ? sqrtf(__ldg(sqOf + ij) + 1e-10f) : 0.f;
  const size_t rowOff = ij * (size_t)C;
  const float* lRow = left + (size_t)j * (size_t)C;
  const float* rRow = right + (size_t)i * (size_t)C;
  const float* wdRow = (bin >= 0) ? (Wd + (size_t)bin * (size_t)C) : nullptr;
  for (int c = lane << 2; c < C; c += 128) {
    const float4 l = __ldg(reinterpret_cast<const float4*>(lRow + c));
    const float4 r = __ldg(reinterpret_cast<const float4*>(rRow + c));
    float4 v = make_float4(l.x + r.x, l.y + r.y, l.z + r.z, l.w + r.w);
    if (wdRow) {
      const float4 wd = __ldg(reinterpret_cast<const float4*>(wdRow + c));
      v.x += wd.x * m; v.y += wd.y * m; v.z += wd.z * m; v.w += wd.w * m;
    }
    if (useDist) {
      const float4 wdi = __ldg(reinterpret_cast<const float4*>(Wdist + c));
      v.x += dist * wdi.x; v.y += dist * wdi.y; v.z += dist * wdi.z; v.w += dist * wdi.w;
    }
    const float4 p = pairLd4<PT>(srcPair, rowOff + (size_t)c);
    pairSt4<PT>(dstPair, rowOff + (size_t)c, make_float4(p.x + v.x, p.y + v.y, p.z + v.z, p.w + v.w));
  }
}

__device__ __forceinline__ float tf32Rn(float x) {
  const uint32_t u = __float_as_uint(x);
  if ((u & 0x7f800000u) == 0x7f800000u) return x;   // preserve Inf and every NaN payload
  return __uint_as_float((u + 0xfffu + ((u >> 13) & 1u)) & ~0x1fffu);
}

__device__ __forceinline__ uint32_t swz128(int row, int colByte) {
  return (uint32_t)(row * 128 + (colByte ^ ((row & 7) << 4)));
}

__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
#else
  r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

__device__ __forceinline__ void mmaTf32(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

template <class PT>
__device__ __forceinline__ void loadRow8(const void* pairBase, size_t row, int C, int c,
                                         float4& out0, float4& out1) {
  if constexpr (std::is_same_v<PT, float>) {
    const float* p = reinterpret_cast<const float*>(pairBase) + row * (size_t)C + c;
    out0 = *reinterpret_cast<const float4*>(p);
    out1 = *reinterpret_cast<const float4*>(p + 4);
  } else {
    const P16* p = reinterpret_cast<const P16*>(pairBase) + row * (size_t)C + c;
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    const float4 f0 = pairLd4<PT>(reinterpret_cast<const float*>(&v), 0);
    const float4 f1 = pairLd4<PT>(reinterpret_cast<const float*>(&v), 4);
    out0 = f0;
    out1 = f1;
  }
}

struct PaeTf32P {
  const void* pair;
  const float* wRowMajor;       // [C][64] row-major f32 (paeLogits)
  const float* bias;            // [64] optional bias (nullptr if none)
  const float* gm;              // [C] LayerNorm scale (nullptr if !HAS_LN)
  const float* bt;              // [C] LayerNorm offset (nullptr if !HAS_LN)
  const float* mask;            // [pairs] optional pairMask (nullptr if unmasked)
  const float* centres;         // [64] PAE bin centres
  const float* perBin;          // [64] global TM per-bin weights
  const int* chainOf;           // [n] dense chain id (-1 if padded)
  const float* tables;          // [nc][nc][64] interface TM tables
  float* paeOut;                // [pairs]
  float* tmOut;                 // [pairs]
  float* tmChainOut;            // [pairs]
  const int* extraChainOf;      // [n] optional second TM chain map (Chai-1 tmOthers / Nucleo tmRna)
  const float* extraTables;     // [extraNc][extraNc][64]
  float* extraOut;              // [pairs] optional
  size_t pairs;
  int n;
  int nc;
  int extraNc;
  int C;
};

// Cross-arch one-pass fused LayerNorm + TF32 GEMM ([pairs, C] x [C, 64]) + Softmax + PAE/pTM/chainTM (+ extraTM).
// 8 warps = 256 threads = 128 rows/CTA, BK = 32, SMEM = 8192 (sW) + 16384 (sX) + 512 (sC+sD) + 256 (sBias) = 25,344 B (<48 KB).
template <class PT, bool HAS_LN, bool HAS_EXTRA, int NW = 8>
__global__ void __launch_bounds__(NW * 32, 2)
paeFusedTf32K(const __grid_constant__ PaeTf32P p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BK = 32;
  extern __shared__ __align__(16) uint8_t sm[];
  uint8_t* sW = sm;                          // [64][128 B] swizzled = 8,192 B
  uint8_t* sXAll = sW + 8192;                // [NW][16][128 B] swizzled = NW * 2,048 B
  float* sC = reinterpret_cast<float*>(sXAll + NW * 2048);
  float* sD = sC + 64;
  float* sB = sD + 64;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, q = lane & 3;
  if (tid < 64) {
    sC[tid] = p.centres[tid];
    sD[tid] = p.perBin[tid];
    sB[tid] = p.bias ? p.bias[tid] : 0.f;
  }
  __syncthreads();

  uint8_t* sX = sXAll + warp * 2048;
  const int C = p.C;
  const size_t totalTiles = (p.pairs + (size_t)(NW * 16) - 1u) / (size_t)(NW * 16);
  for (size_t tile = (size_t)blockIdx.x; tile < totalTiles; tile += (size_t)gridDim.x) {
    const size_t r0 = (tile * (size_t)NW + (size_t)warp) * 16u;
    const size_t ra = r0 + (size_t)g, rb = r0 + 8u + (size_t)g;
    const size_t raSafe = (ra < p.pairs) ? ra : 0u;
    const size_t rbSafe = (rb < p.pairs) ? rb : 0u;

    float meanA = 0.f, invA = 1.f, meanB = 0.f, invB = 1.f;
    if constexpr (HAS_LN) {
      float sa = 0.f, ssa = 0.f, sb = 0.f, ssb = 0.f;
      for (int c = q * 8; c < C; c += 32) {
        float4 fa0, fa1, fb0, fb1;
        loadRow8<PT>(p.pair, raSafe, C, c, fa0, fa1);
        loadRow8<PT>(p.pair, rbSafe, C, c, fb0, fb1);
        sa  += (fa0.x + fa0.y) + (fa0.z + fa0.w) + (fa1.x + fa1.y) + (fa1.z + fa1.w);
        ssa = fmaf(fa0.x, fa0.x, fmaf(fa0.y, fa0.y, fmaf(fa0.z, fa0.z, fmaf(fa0.w, fa0.w,
              fmaf(fa1.x, fa1.x, fmaf(fa1.y, fa1.y, fmaf(fa1.z, fa1.z, fmaf(fa1.w, fa1.w, ssa))))))));
        sb  += (fb0.x + fb0.y) + (fb0.z + fb0.w) + (fb1.x + fb1.y) + (fb1.z + fb1.w);
        ssb = fmaf(fb0.x, fb0.x, fmaf(fb0.y, fb0.y, fmaf(fb0.z, fb0.z, fmaf(fb0.w, fb0.w,
              fmaf(fb1.x, fb1.x, fmaf(fb1.y, fb1.y, fmaf(fb1.z, fb1.z, fmaf(fb1.w, fb1.w, ssb))))))));
      }
      sa  += __shfl_xor_sync(0xffffffffu, sa, 1);  sa  += __shfl_xor_sync(0xffffffffu, sa, 2);
      ssa += __shfl_xor_sync(0xffffffffu, ssa, 1); ssa += __shfl_xor_sync(0xffffffffu, ssa, 2);
      sb  += __shfl_xor_sync(0xffffffffu, sb, 1);  sb  += __shfl_xor_sync(0xffffffffu, sb, 2);
      ssb += __shfl_xor_sync(0xffffffffu, ssb, 1); ssb += __shfl_xor_sync(0xffffffffu, ssb, 2);
      const float invC = 1.f / (float)C;
      meanA = sa * invC;
      const float va = ssa * invC - meanA * meanA;
      invA = rsqrtf(((va < 0.f) ? 0.f : va) + 1e-5f);
      meanB = sb * invC;
      const float vb = ssb * invC - meanB * meanB;
      invB = rsqrtf(((vb < 0.f) ? 0.f : vb) + 1e-5f);
    }

    float acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }

    for (int k0 = 0; k0 < C; k0 += BK) {
      // Collaborative load of W[k0..k0+31][0..63] transposed into XOR-swizzled sW[col][k]
      for (int idx = tid; idx < 512; idx += NW * 32) {
        const int kk = idx >> 4;
        const int n0 = (idx & 15) << 2;
        const float4 wv = *reinterpret_cast<const float4*>(p.wRowMajor + (size_t)(k0 + kk) * 64u + (size_t)n0);
        *reinterpret_cast<float*>(sW + swz128(n0 + 0, kk * 4)) = tf32Rn(wv.x);
        *reinterpret_cast<float*>(sW + swz128(n0 + 1, kk * 4)) = tf32Rn(wv.y);
        *reinterpret_cast<float*>(sW + swz128(n0 + 2, kk * 4)) = tf32Rn(wv.z);
        *reinterpret_cast<float*>(sW + swz128(n0 + 3, kk * 4)) = tf32Rn(wv.w);
      }
      // Each warp stages its normalized 16 x 32 TF32 chunk into XOR-swizzled sX
      {
        const int c = k0 + q * 8;
        float4 fa0, fa1, fb0, fb1;
        loadRow8<PT>(p.pair, raSafe, C, c, fa0, fa1);
        loadRow8<PT>(p.pair, rbSafe, C, c, fb0, fb1);
        if constexpr (HAS_LN) {
          const float4 gm0 = __ldg(reinterpret_cast<const float4*>(p.gm + c));
          const float4 gm1 = __ldg(reinterpret_cast<const float4*>(p.gm + c + 4));
          const float4 bt0 = __ldg(reinterpret_cast<const float4*>(p.bt + c));
          const float4 bt1 = __ldg(reinterpret_cast<const float4*>(p.bt + c + 4));
          auto nA = [&](float x, float sc, float of) { return tf32Rn((x - meanA) * invA * sc + of); };
          auto nB = [&](float x, float sc, float of) { return tf32Rn((x - meanB) * invB * sc + of); };
          fa0 = make_float4(nA(fa0.x, gm0.x, bt0.x), nA(fa0.y, gm0.y, bt0.y), nA(fa0.z, gm0.z, bt0.z), nA(fa0.w, gm0.w, bt0.w));
          fa1 = make_float4(nA(fa1.x, gm1.x, bt1.x), nA(fa1.y, gm1.y, bt1.y), nA(fa1.z, gm1.z, bt1.z), nA(fa1.w, gm1.w, bt1.w));
          fb0 = make_float4(nB(fb0.x, gm0.x, bt0.x), nB(fb0.y, gm0.y, bt0.y), nB(fb0.z, gm0.z, bt0.z), nB(fb0.w, gm0.w, bt0.w));
          fb1 = make_float4(nB(fb1.x, gm1.x, bt1.x), nB(fb1.y, gm1.y, bt1.y), nB(fb1.z, gm1.z, bt1.z), nB(fb1.w, gm1.w, bt1.w));
        } else {
          fa0 = make_float4(tf32Rn(fa0.x), tf32Rn(fa0.y), tf32Rn(fa0.z), tf32Rn(fa0.w));
          fa1 = make_float4(tf32Rn(fa1.x), tf32Rn(fa1.y), tf32Rn(fa1.z), tf32Rn(fa1.w));
          fb0 = make_float4(tf32Rn(fb0.x), tf32Rn(fb0.y), tf32Rn(fb0.z), tf32Rn(fb0.w));
          fb1 = make_float4(tf32Rn(fb1.x), tf32Rn(fb1.y), tf32Rn(fb1.z), tf32Rn(fb1.w));
        }
        *reinterpret_cast<float4*>(sX + swz128(g, q * 32))          = fa0;
        *reinterpret_cast<float4*>(sX + swz128(g, q * 32 + 16))     = fa1;
        *reinterpret_cast<float4*>(sX + swz128(8 + g, q * 32))      = fb0;
        *reinterpret_cast<float4*>(sX + swz128(8 + g, q * 32 + 16)) = fb1;
      }
      __syncthreads();
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        uint32_t a[4];
        ldsm4(a, sX + swz128(lane & 15, ks * 32 + (lane >> 4) * 16));
#pragma unroll
        for (int nt = 0; nt < 8; nt += 2) {
          uint32_t vb[4];
          ldsm4(vb, sW + swz128(nt * 8 + (lane >> 4) * 8 + (lane & 7), ks * 32 + ((lane >> 3) & 1) * 16));
          mmaTf32(acc[nt], a, vb[0], vb[1]);
          mmaTf32(acc[nt + 1], a, vb[2], vb[3]);
        }
      }
      __syncthreads();
    }

    auto reduceRow = [&](size_t row, int side) __attribute__((always_inline)) {
      if (p.bias) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int b0 = nt * 8 + 2 * q;
          acc[nt][2 * side]     += sB[b0];
          acc[nt][2 * side + 1] += sB[b0 + 1];
        }
      }
      float mx = -INFINITY;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        mx = fmaxf(mx, acc[nt][2 * side]);
        mx = fmaxf(mx, acc[nt][2 * side + 1]);
      }
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));

      const size_t safeR = (row < p.pairs) ? row : 0u;
      const int ri = (int)(safeR / (size_t)p.n), rj = (int)(safeR - (size_t)ri * (size_t)p.n);
      const int ca = p.chainOf ? p.chainOf[ri] : -1;
      const int cb = p.chainOf ? p.chainOf[rj] : -1;
      const bool hasChain = p.tables && (ca >= 0 && cb >= 0 && ca < p.nc && cb < p.nc);
      const float* ct = hasChain ? (p.tables + ((size_t)ca * (size_t)p.nc + (size_t)cb) * 64u) : nullptr;

      bool hasExtra = false;
      const float* et = nullptr;
      if constexpr (HAS_EXTRA) {
        const int ea = p.extraChainOf ? p.extraChainOf[ri] : -1;
        const int eb = p.extraChainOf ? p.extraChainOf[rj] : -1;
        hasExtra = p.extraTables && (ea >= 0 && eb >= 0 && ea < p.extraNc && eb < p.extraNc);
        et = hasExtra ? (p.extraTables + ((size_t)ea * (size_t)p.extraNc + (size_t)eb) * 64u) : nullptr;
      }

      float total = 0.f, wPae = 0.f, wTm = 0.f, wCh = 0.f, wEx = 0.f;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        const int b0 = nt * 8 + 2 * q;
        const float p0 = expf(acc[nt][2 * side]     - mx);
        const float p1 = expf(acc[nt][2 * side + 1] - mx);
        total += p0 + p1;
        wPae = fmaf(p0, sC[b0], fmaf(p1, sC[b0 + 1], wPae));
        wTm  = fmaf(p0, sD[b0], fmaf(p1, sD[b0 + 1], wTm));
        if (ct) {
          const float2 t2 = __ldg(reinterpret_cast<const float2*>(ct + b0));
          wCh = fmaf(p0, t2.x, fmaf(p1, t2.y, wCh));
        }
        if constexpr (HAS_EXTRA) {
          if (et) {
            const float2 e2 = __ldg(reinterpret_cast<const float2*>(et + b0));
            wEx = fmaf(p0, e2.x, fmaf(p1, e2.y, wEx));
          }
        }
      }
      total += __shfl_xor_sync(0xffffffffu, total, 1); total += __shfl_xor_sync(0xffffffffu, total, 2);
      wPae  += __shfl_xor_sync(0xffffffffu, wPae, 1);  wPae  += __shfl_xor_sync(0xffffffffu, wPae, 2);
      wTm   += __shfl_xor_sync(0xffffffffu, wTm, 1);   wTm   += __shfl_xor_sync(0xffffffffu, wTm, 2);
      wCh   += __shfl_xor_sync(0xffffffffu, wCh, 1);   wCh   += __shfl_xor_sync(0xffffffffu, wCh, 2);
      if constexpr (HAS_EXTRA) {
        wEx += __shfl_xor_sync(0xffffffffu, wEx, 1);   wEx += __shfl_xor_sync(0xffffffffu, wEx, 2);
      }

      if (q == 0 && row < p.pairs) {
        const float inv = 1.f / total;
        p.paeOut[row]     = wPae * inv * (p.mask ? p.mask[row] : 1.f);
        p.tmOut[row]      = wTm * inv;
        p.tmChainOut[row] = hasChain ? (wCh * inv) : 0.f;
        if constexpr (HAS_EXTRA) {
          p.extraOut[row] = hasExtra ? (wEx * inv) : 0.f;
        }
      }
    };
    reduceRow(ra, 0);
    reduceRow(rb, 1);
  }
#endif
}

struct PaeInterTf32P {
  const void* pair;
  const float* wIntra;          // [C][64] row-major f32 (paeLogits)
  const float* wInter;          // [C][64] row-major f32 (paeInterLogits)
  const float* mask;            // [pairs] optional pairMask
  const float* centres;         // [64] PAE bin centres
  const float* perBin;          // [64] global TM per-bin weights
  const int* asymOf;            // [n] batch.asymId: intra vs inter-chain selector
  const int* chainOf;           // [n] ct.chainOf: chain-TM table index
  const float* tables;          // [nc][nc][64] interface TM tables
  float* paeOut;                // [pairs]
  float* tmOut;                 // [pairs]
  float* tmChainOut;            // [pairs]
  size_t pairs;
  int n;
  int nc;
  int C;
};

// Cross-arch one-pass fused Boltz-2 split intra/inter PAE + pTM + chainTM (no LN, TF32 RN-even).
// SMEM = 8192 (sW) + NW*2048 (sX) + 512 (sC+sD) + 16 (sFlags) = 25,104 B (<48 KB).
template <class PT, int NW = 8>
__global__ void __launch_bounds__(NW * 32, 2)
paeInterFusedTf32K(const __grid_constant__ PaeInterTf32P p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int BK = 32;
  extern __shared__ __align__(16) uint8_t sm[];
  uint8_t* sW = sm;
  uint8_t* sXAll = sW + 8192;
  float* sC = reinterpret_cast<float*>(sXAll + NW * 2048);
  float* sD = sC + 64;
  uint32_t* sFlags = reinterpret_cast<uint32_t*>(sD + 64);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, q = lane & 3;
  if (tid < 64) {
    sC[tid] = p.centres[tid];
    sD[tid] = p.perBin[tid];
  }
  __syncthreads();

  uint8_t* sX = sXAll + warp * 2048;
  const int C = p.C;
  const size_t totalTiles = (p.pairs + (size_t)(NW * 16) - 1u) / (size_t)(NW * 16);
  for (size_t tile = (size_t)blockIdx.x; tile < totalTiles; tile += (size_t)gridDim.x) {
    const size_t r0 = (tile * (size_t)NW + (size_t)warp) * 16u;
    const size_t ra = r0 + (size_t)g, rb = r0 + 8u + (size_t)g;
    const size_t raSafe = (ra < p.pairs) ? ra : 0u;
    const size_t rbSafe = (rb < p.pairs) ? rb : 0u;

    // Classify tile pairs (intra vs inter) strictly via batch.asymId (p.asymOf)
    if (tid == 0) sFlags[0] = 0u;
    __syncthreads();
    {
      uint32_t fl = 0u;
      if (q == 0) {
        if (ra < p.pairs) {
          const int ri = (int)(ra / (size_t)p.n), rj = (int)(ra - (size_t)ri * (size_t)p.n);
          fl |= (p.asymOf[ri] != p.asymOf[rj]) ? 2u : 1u;
        }
        if (rb < p.pairs) {
          const int ri = (int)(rb / (size_t)p.n), rj = (int)(rb - (size_t)ri * (size_t)p.n);
          fl |= (p.asymOf[ri] != p.asymOf[rj]) ? 2u : 1u;
        }
      }
      fl |= __shfl_xor_sync(0xffffffffu, fl, 4);
      fl |= __shfl_xor_sync(0xffffffffu, fl, 8);
      fl |= __shfl_xor_sync(0xffffffffu, fl, 16);
      if (lane == 0 && fl) atomicOr(sFlags, fl);
    }
    __syncthreads();
    const uint32_t tileFl = sFlags[0];
    const bool anyIntra = (tileFl & 1u) != 0u;
    const bool anyInter = (tileFl & 2u) != 0u;

    auto runBranch = [&](const float* wRowMajor, bool wantInter) __attribute__((always_inline)) {
      float acc[8][4];
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
      for (int k0 = 0; k0 < C; k0 += BK) {
        for (int idx = tid; idx < 512; idx += NW * 32) {
          const int kk = idx >> 4;
          const int n0 = (idx & 15) << 2;
          const float4 wv = *reinterpret_cast<const float4*>(wRowMajor + (size_t)(k0 + kk) * 64u + (size_t)n0);
          *reinterpret_cast<float*>(sW + swz128(n0 + 0, kk * 4)) = tf32Rn(wv.x);
          *reinterpret_cast<float*>(sW + swz128(n0 + 1, kk * 4)) = tf32Rn(wv.y);
          *reinterpret_cast<float*>(sW + swz128(n0 + 2, kk * 4)) = tf32Rn(wv.z);
          *reinterpret_cast<float*>(sW + swz128(n0 + 3, kk * 4)) = tf32Rn(wv.w);
        }
        {
          const int c = k0 + q * 8;
          float4 fa0, fa1, fb0, fb1;
          loadRow8<PT>(p.pair, raSafe, C, c, fa0, fa1);
          loadRow8<PT>(p.pair, rbSafe, C, c, fb0, fb1);
          *reinterpret_cast<float4*>(sX + swz128(g, q * 32))          = make_float4(tf32Rn(fa0.x), tf32Rn(fa0.y), tf32Rn(fa0.z), tf32Rn(fa0.w));
          *reinterpret_cast<float4*>(sX + swz128(g, q * 32 + 16))     = make_float4(tf32Rn(fa1.x), tf32Rn(fa1.y), tf32Rn(fa1.z), tf32Rn(fa1.w));
          *reinterpret_cast<float4*>(sX + swz128(8 + g, q * 32))      = make_float4(tf32Rn(fb0.x), tf32Rn(fb0.y), tf32Rn(fb0.z), tf32Rn(fb0.w));
          *reinterpret_cast<float4*>(sX + swz128(8 + g, q * 32 + 16)) = make_float4(tf32Rn(fb1.x), tf32Rn(fb1.y), tf32Rn(fb1.z), tf32Rn(fb1.w));
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
          uint32_t a[4];
          ldsm4(a, sX + swz128(lane & 15, ks * 32 + (lane >> 4) * 16));
#pragma unroll
          for (int nt = 0; nt < 8; nt += 2) {
            uint32_t vb[4];
            ldsm4(vb, sW + swz128(nt * 8 + (lane >> 4) * 8 + (lane & 7), ks * 32 + ((lane >> 3) & 1) * 16));
            mmaTf32(acc[nt], a, vb[0], vb[1]);
            mmaTf32(acc[nt + 1], a, vb[2], vb[3]);
          }
        }
        __syncthreads();
      }
      auto reduceRow = [&](size_t row, int side) __attribute__((always_inline)) {
        const bool inBounds = (row < p.pairs);
        const size_t safeR = inBounds ? row : 0u;
        const int ri = (int)(safeR / (size_t)p.n), rj = (int)(safeR - (size_t)ri * (size_t)p.n);
        const bool isInter = inBounds && (p.asymOf[ri] != p.asymOf[rj]);
        const bool writeRow = inBounds && (isInter == wantInter);
        float mx = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          mx = fmaxf(mx, acc[nt][2 * side]);
          mx = fmaxf(mx, acc[nt][2 * side + 1]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const int ca = (writeRow && p.chainOf) ? p.chainOf[ri] : -1;
        const int cb = (writeRow && p.chainOf) ? p.chainOf[rj] : -1;
        const bool hasChain = writeRow && p.tables && (ca >= 0 && cb >= 0 && ca < p.nc && cb < p.nc);
        const float* ct = hasChain ? (p.tables + ((size_t)ca * (size_t)p.nc + (size_t)cb) * 64u) : nullptr;
        float total = 0.f, wPae = 0.f, wTm = 0.f, wCh = 0.f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          const int b0 = nt * 8 + 2 * q;
          const float p0 = expf(acc[nt][2 * side]     - mx);
          const float p1 = expf(acc[nt][2 * side + 1] - mx);
          total += p0 + p1;
          wPae = fmaf(p0, sC[b0], fmaf(p1, sC[b0 + 1], wPae));
          wTm  = fmaf(p0, sD[b0], fmaf(p1, sD[b0 + 1], wTm));
          if (ct) {
            const float2 t2 = __ldg(reinterpret_cast<const float2*>(ct + b0));
            wCh = fmaf(p0, t2.x, fmaf(p1, t2.y, wCh));
          }
        }
        total += __shfl_xor_sync(0xffffffffu, total, 1); total += __shfl_xor_sync(0xffffffffu, total, 2);
        wPae  += __shfl_xor_sync(0xffffffffu, wPae, 1);  wPae  += __shfl_xor_sync(0xffffffffu, wPae, 2);
        wTm   += __shfl_xor_sync(0xffffffffu, wTm, 1);   wTm   += __shfl_xor_sync(0xffffffffu, wTm, 2);
        wCh   += __shfl_xor_sync(0xffffffffu, wCh, 1);   wCh   += __shfl_xor_sync(0xffffffffu, wCh, 2);
        if (q == 0 && writeRow) {
          const float inv = 1.f / total;
          p.paeOut[row]     = wPae * inv * (p.mask ? p.mask[row] : 1.f);
          p.tmOut[row]      = wTm * inv;
          p.tmChainOut[row] = hasChain ? (wCh * inv) : 0.f;
        }
      };
      reduceRow(ra, 0);
      reduceRow(rb, 1);
    };
    if (anyIntra) runBranch(p.wIntra, false);
    if (anyInter) runBranch(p.wInter, true);
  }
#endif
}

template <class PT>
inline void launchPaeInterFusedTf32(const PaeInterTf32P& p, int sms, cudaStream_t stream) {
  if (p.pairs == 0 || p.n <= 0) return;
  constexpr size_t SMEM = 8192 + 8 * 2048 + 128 * sizeof(float) + 16;  // 25,104 B (< 48 KB)
  const unsigned grid = (unsigned)std::min<size_t>((p.pairs + 127u) >> 7, (size_t)sms * 4u);
  if (!grid) return;
  paeInterFusedTf32K<PT, 8><<<grid, 256, SMEM, stream>>>(p);
}

inline bool paeTf32Ready() {
  static std::atomic<int> cache[64]{};   // 0: unchecked, 1: ok, -1: unavailable (per device ID)
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (dev >= 0 && dev < 64) {
    int c = cache[dev].load(std::memory_order_relaxed);
    if (c != 0) return c > 0;
  }
  int maj = 0;
  cudaError_t err = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
  if (err != cudaSuccess || maj < 8) {
    if (err != cudaSuccess) (void)cudaGetLastError();
    if (dev >= 0 && dev < 64) cache[dev].store(-1, std::memory_order_relaxed);
    return false;
  }
  cudaFuncAttributes a{};
  err = cudaFuncGetAttributes(&a, paeFusedTf32K<P16, true, false, 8>);
  if (err != cudaSuccess || a.ptxVersion < 80) {
    if (err != cudaSuccess) (void)cudaGetLastError();
    if (dev >= 0 && dev < 64) cache[dev].store(-1, std::memory_order_relaxed);
    return false;
  }
  if (dev >= 0 && dev < 64) cache[dev].store(1, std::memory_order_relaxed);
  return true;
}

template <class PT>
inline void launchPaeFusedTf32(const PaeTf32P& p, bool hasLn, int sms, cudaStream_t stream) {
  if (p.pairs == 0 || p.n <= 0) return;
  constexpr size_t SMEM = 8192 + 8 * 2048 + 192 * sizeof(float);  // 25,344 B (< 48 KB)
  const unsigned grid = (unsigned)std::min<size_t>((p.pairs + 127u) >> 7, (size_t)sms * 4u);
  if (!grid) return;
  if (p.extraOut) {
    if (hasLn) paeFusedTf32K<PT, true, true, 8><<<grid, 256, SMEM, stream>>>(p);
    else       paeFusedTf32K<PT, false, true, 8><<<grid, 256, SMEM, stream>>>(p);
  } else {
    if (hasLn) paeFusedTf32K<PT, true, false, 8><<<grid, 256, SMEM, stream>>>(p);
    else       paeFusedTf32K<PT, false, false, 8><<<grid, 256, SMEM, stream>>>(p);
  }
}

}  // namespace paefused
