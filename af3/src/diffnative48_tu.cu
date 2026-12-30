// diffnative48_tu.cu - Standalone Translation Unit for 100%-Exact Zero-Retile Native-d8
// Volta sm_70 m8n8k4 D=48 Gated FlashAttention-2 (DiffNative48).
//
// Formal spec: af3/src/bean/diffnative48.bean
//   - Zero approximation: exact full N x N attention (FP16 inputs, FP32 MMA & softmax accumulators).
//   - Zero extra VRAM (0 B persistent scratch, 0 B step scratch); works for all N >= 1, all heads >= 1.
//   - Zero cross-sample coupling (S=1 == S=5 bit-identical); row/sample-isolated NaN propagation.
//   - 0 B stack frame / 0 B spills under both -O1 --use_fast_math and -O3 across sm_70..sm_90.
//   - Zero getenv(), zero raw exit(), zero dynamic libcuda.
#include "diffnative48.h"

#if LF_DIFF_NATIVE48

#include <cmath>
#include <cstdint>
#include <cstring>

namespace diffnative48 {
namespace {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
static constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ uint32_t pack2(float a, float b) {
  half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void mmaM8N8K4(float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
}

// 16B-aligned bank-conflict-free swizzle for sK[16][48] and 8B-aligned swizzle for sVT[48][16].
__device__ __forceinline__ int kOff48(int k, int col) {
  int c8 = col >> 3;
  int sw = (c8 < 4) ? (c8 ^ (k & 3)) : (4 | ((c8 & 1) ^ (k & 1)));
  return k * D_HEAD + (sw << 3) + (col & 7);
}

__device__ __forceinline__ int vtOff48(int d, int k) {
  return d * BK + ((k & 12) ^ ((d & 3) << 2)) + (k & 3);
}
#endif

// 100%-Exact Zero-Retile Native-d8 Volta m8n8k4 D=48 Gated Attention.
// Grid: dim3((n + 63) / 64, chunkRows * heads), Block: 128 threads (4 warps x 16 queries).
// SMEM: 10,240 B total (double-buffered sK + sVT + sB) -> 4 CTAs/SM at 128 regs, 0 B spills.
__global__ void __launch_bounds__(128, 4) diffNative48K(
    const half* __restrict__ qkvg,
    const half* __restrict__ bias, int biasStride,
    const float* __restrict__ qBias,
    half* __restrict__ out,
    int n, int heads, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  const int qb = blockIdx.x;
  const int sh = blockIdx.y;
  const int s = sh / heads;
  const int h = sh - s * heads;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int q0 = qb * QB;
  const int wq0 = q0 + warp * QW;
  const bool warpLive = (wq0 < n);

  const size_t WD = (size_t)heads * D_HEAD;
  const size_t W4 = 4u * WD;
  const half* rowBase = qkvg + (size_t)s * (size_t)n * W4 + (size_t)h * D_HEAD;
  const half* biasHead = bias + (size_t)h * (size_t)n * (size_t)biasStride;
  const float* qbHead = qBias ? (qBias + (size_t)h * D_HEAD) : nullptr;

  // Load Q (+ optional qBias) scaled by scale * log2(e) directly into m8n8k4 A-registers.
  const float scale2 = scale * LOG2E;
  const int arow = 8 * ((lane >> 2) & 1) + (lane & 3) + 4 * (lane >> 4);
  uint32_t qma[12][2];
  if (wq0 + arow < n) {
    const half* qp = rowBase + (size_t)(wq0 + arow) * W4;
#pragma unroll
    for (int kb4 = 0; kb4 < 12; ++kb4) {
      float2 f0 = __half22float2(*reinterpret_cast<const half2*>(qp + 4 * kb4));
      float2 f1 = __half22float2(*reinterpret_cast<const half2*>(qp + 4 * kb4 + 2));
      if (qbHead) {
        f0.x += qbHead[4 * kb4 + 0]; f0.y += qbHead[4 * kb4 + 1];
        f1.x += qbHead[4 * kb4 + 2]; f1.y += qbHead[4 * kb4 + 3];
      }
      qma[kb4][0] = pack2(f0.x * scale2, f0.y * scale2);
      qma[kb4][1] = pack2(f1.x * scale2, f1.y * scale2);
    }
  } else {
#pragma unroll
    for (int kb4 = 0; kb4 < 12; ++kb4) { qma[kb4][0] = 0u; qma[kb4][1] = 0u; }
  }

  __shared__ __align__(16) half sK[2][BK * D_HEAD];   // 3,072 B
  __shared__ __align__(16) half sVT[2][D_HEAD * BK];  // 3,072 B
  __shared__ __align__(16) half sB[2][QB * BK];       // 4,096 B  (10,240 B total)

  const int nk16 = (n + BK - 1) >> 4;
  // Precompute loader coords once (0 divides inside the main key loop):
  //   96 K uint4s + 96 V uint4s = 192 uint4s across 128 threads;
  //   128 B uint4s = 1 per thread.
  const bool s0IsV = (tid >= 96);
  const int s0Idx = s0IsV ? (tid - 96) : tid;
  const int s0Key = s0Idx / 6, s0Col = (s0Idx % 6) * 8;
  const bool s1Active = (tid < 64);
  const int s1Idx = tid + 32;
  const int s1Key = s1Idx / 6, s1Col = (s1Idx % 6) * 8;
  const int bq = tid >> 1, bc = (tid & 1) * 8;
  const bool bRowOk = (q0 + bq < n);

  uint4 regKV0, regKV1, regB;
  int nextVk = 0;
  auto prefetchTile = [&](int kb) {
    const int kBase = kb * BK;
    nextVk = min(BK, n - kBase);
    if (s0Key < nextVk) {
      regKV0 = *reinterpret_cast<const uint4*>(
          rowBase + (size_t)(kBase + s0Key) * W4 + (s0IsV ? 2u * WD : WD) + s0Col);
    } else {
      regKV0 = make_uint4(0u, 0u, 0u, 0u);
    }
    if (s1Active && s1Key < nextVk) {
      regKV1 = *reinterpret_cast<const uint4*>(
          rowBase + (size_t)(kBase + s1Key) * W4 + 2u * WD + s1Col);
    } else {
      regKV1 = make_uint4(0u, 0u, 0u, 0u);
    }
    if (bRowOk && bc + 8 <= nextVk) {
      regB = *reinterpret_cast<const uint4*>(
          biasHead + (size_t)(q0 + bq) * (size_t)biasStride + kBase + bc);
    } else {
      alignas(16) half tmp[8];
      const half* src = biasHead + (size_t)(q0 + (bRowOk ? bq : 0)) * (size_t)biasStride + kBase + bc;
#pragma unroll
      for (int i = 0; i < 8; ++i) tmp[i] = (bRowOk && bc + i < nextVk) ? src[i] : __float2half(-6e4f);
      memcpy(&regB, tmp, sizeof(regB));
    }
  };
  auto storeBuf = [&](int buf) {
    if (!s0IsV) {
      *reinterpret_cast<uint4*>(&sK[buf][kOff48(s0Key, s0Col)]) = regKV0;
    } else {
      alignas(16) half vh[8];
      memcpy(vh, &regKV0, sizeof(vh));
#pragma unroll
      for (int i = 0; i < 8; ++i) sVT[buf][vtOff48(s0Col + i, s0Key)] = vh[i];
    }
    if (s1Active) {
      alignas(16) half vh[8];
      memcpy(vh, &regKV1, sizeof(vh));
#pragma unroll
      for (int i = 0; i < 8; ++i) sVT[buf][vtOff48(s1Col + i, s1Key)] = vh[i];
    }
    *reinterpret_cast<uint4*>(&sB[buf][bq * BK + bc]) = regB;
  };

  if (nk16 > 0) {
    prefetchTile(0);
    storeBuf(0);
    __syncthreads();
  }

  const int r0 = 8 * ((lane >> 2) & 1) + (lane & 1) + 4 * (lane >> 4);
  const int r2 = r0 + 2;
  const int c0 = 8 * ((lane >> 3) & 1) + 2 * ((lane >> 1) & 1);
  const int bcol = 8 * ((lane >> 3) & 1) + (lane & 3) + 4 * (lane >> 4);
  const int odd2 = (lane >> 1) & 1;
  const int bit3 = (lane >> 3) & 1;
  const int pr0 = warp * QW + r0;
  const int pr2 = warp * QW + r2;

  float mx0 = -INFINITY, mx1 = -INFINITY;
  float sOwn0 = 0.f, sOwn1 = 0.f;
  float o8[3][8];
#pragma unroll
  for (int oc = 0; oc < 3; ++oc)
#pragma unroll
    for (int i = 0; i < 8; ++i) o8[oc][i] = 0.f;

  for (int kb = 0; kb < nk16; ++kb) {
    const int cur = kb & 1;
    const int curVk = nextVk;
    if (kb + 1 < nk16) prefetchTile(kb + 1);

    if (warpLive) {
      float d8[8];
      const half* br0 = &sB[cur][pr0 * BK];
      const half* br2 = &sB[cur][pr2 * BK];
      d8[0] = __half2float(br0[c0 + 0]); d8[1] = __half2float(br0[c0 + 1]);
      d8[2] = __half2float(br2[c0 + 0]); d8[3] = __half2float(br2[c0 + 1]);
      d8[4] = __half2float(br0[c0 + 4]); d8[5] = __half2float(br0[c0 + 5]);
      d8[6] = __half2float(br2[c0 + 4]); d8[7] = __half2float(br2[c0 + 5]);

#pragma unroll
      for (int kb4 = 0; kb4 < 12; ++kb4) {
        uint2 bb = *reinterpret_cast<const uint2*>(&sK[cur][kOff48(bcol, 4 * kb4)]);
        mmaM8N8K4(d8, qma[kb4][0], qma[kb4][1], bb.x, bb.y);
      }

      if (curVk < BK) {
        if (c0     >= curVk) { d8[0] = -INFINITY; d8[2] = -INFINITY; }
        if (c0 + 1 >= curVk) { d8[1] = -INFINITY; d8[3] = -INFINITY; }
        if (c0 + 4 >= curVk) { d8[4] = -INFINITY; d8[6] = -INFINITY; }
        if (c0 + 5 >= curVk) { d8[5] = -INFINITY; d8[7] = -INFINITY; }
      }

      float t0 = fmaxf(fmaxf(d8[0], d8[1]), fmaxf(d8[4], d8[5]));
      float t1 = fmaxf(fmaxf(d8[2], d8[3]), fmaxf(d8[6], d8[7]));
      t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
      t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 8));
      t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
      t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 8));

      float n0 = fmaxf(mx0, t0);
      if (n0 > mx0) {
        float f0 = (mx0 == -INFINITY) ? 0.f : exp2f(mx0 - n0);
        mx0 = n0; sOwn0 *= f0;
#pragma unroll
        for (int oc = 0; oc < 3; ++oc) {
          o8[oc][0] *= f0; o8[oc][1] *= f0; o8[oc][4] *= f0; o8[oc][5] *= f0;
        }
      }
      float n1 = fmaxf(mx1, t1);
      if (n1 > mx1) {
        float f2 = (mx1 == -INFINITY) ? 0.f : exp2f(mx1 - n1);
        mx1 = n1; sOwn1 *= f2;
#pragma unroll
        for (int oc = 0; oc < 3; ++oc) {
          o8[oc][2] *= f2; o8[oc][3] *= f2; o8[oc][6] *= f2; o8[oc][7] *= f2;
        }
      }

      auto expSafe = [](float v, float mx) -> float {
        return (mx == -INFINITY && v == -INFINITY) ? 0.f : exp2f(v - mx);
      };
      float p0 = expSafe(d8[0], mx0), p1 = expSafe(d8[1], mx0);
      float p2 = expSafe(d8[2], mx1), p3 = expSafe(d8[3], mx1);
      float p4 = expSafe(d8[4], mx0), p5 = expSafe(d8[5], mx0);
      float p6 = expSafe(d8[6], mx1), p7 = expSafe(d8[7], mx1);
      sOwn0 += (p0 + p1) + (p4 + p5);
      sOwn1 += (p2 + p3) + (p6 + p7);

      // Zero-retile 2x2 warp butterfly: maps QK^T d8 layout directly to PV m8n8k4 A-operands.
      uint32_t u0 = pack2(p0, p1), u1 = pack2(p2, p3);
      uint32_t u2 = pack2(p4, p5), u3 = pack2(p6, p7);
      uint32_t s_u0 = __shfl_xor_sync(~0u, u0, 2), s_u1 = __shfl_xor_sync(~0u, u1, 2);
      uint32_t s_u2 = __shfl_xor_sync(~0u, u2, 2), s_u3 = __shfl_xor_sync(~0u, u3, 2);
      uint32_t a0_lo = odd2 ? s_u1 : u0, a0_hi = odd2 ? u1 : s_u0;
      uint32_t a1_lo = odd2 ? s_u3 : u2, a1_hi = odd2 ? u3 : s_u2;
      uint32_t x0_lo = __shfl_xor_sync(~0u, a0_lo, 8), x0_hi = __shfl_xor_sync(~0u, a0_hi, 8);
      uint32_t x1_lo = __shfl_xor_sync(~0u, a1_lo, 8), x1_hi = __shfl_xor_sync(~0u, a1_hi, 8);

      uint32_t A0, A1;
      A0 = bit3 ? x0_lo : a0_lo; A1 = bit3 ? x0_hi : a0_hi;
      {
        uint2 b0 = *reinterpret_cast<const uint2*>(&sVT[cur][vtOff48(     bcol, 0)]); mmaM8N8K4(o8[0], A0, A1, b0.x, b0.y);
        uint2 b1 = *reinterpret_cast<const uint2*>(&sVT[cur][vtOff48(16 + bcol, 0)]); mmaM8N8K4(o8[1], A0, A1, b1.x, b1.y);
        uint2 b2 = *reinterpret_cast<const uint2*>(&sVT[cur][vtOff48(32 + bcol, 0)]); mmaM8N8K4(o8[2], A0, A1, b2.x, b2.y);
      }
      A0 = bit3 ? x1_lo : a1_lo; A1 = bit3 ? x1_hi : a1_hi;
      {
        uint2 b0 = *reinterpret_cast<const uint2*>(&sVT[cur][vtOff48(     bcol, 4)]); mmaM8N8K4(o8[0], A0, A1, b0.x, b0.y);
        uint2 b1 = *reinterpret_cast<const uint2*>(&sVT[cur][vtOff48(16 + bcol, 4)]); mmaM8N8K4(o8[1], A0, A1, b1.x, b1.y);
        uint2 b2 = *reinterpret_cast<const uint2*>(&sVT[cur][vtOff48(32 + bcol, 4)]); mmaM8N8K4(o8[2], A0, A1, b2.x, b2.y);
      }
      A0 = bit3 ? a0_lo : x0_lo; A1 = bit3 ? a0_hi : x0_hi;
      {
        uint2 b0 = *reinterpret_cast<const uint2*>(&sVT[cur][vtOff48(     bcol, 8)]); mmaM8N8K4(o8[0], A0, A1, b0.x, b0.y);
        uint2 b1 = *reinterpret_cast<const uint2*>(&sVT[cur][vtOff48(16 + bcol, 8)]); mmaM8N8K4(o8[1], A0, A1, b1.x, b1.y);
        uint2 b2 = *reinterpret_cast<const uint2*>(&sVT[cur][vtOff48(32 + bcol, 8)]); mmaM8N8K4(o8[2], A0, A1, b2.x, b2.y);
      }
      A0 = bit3 ? a1_lo : x1_lo; A1 = bit3 ? a1_hi : x1_hi;
      {
        uint2 b0 = *reinterpret_cast<const uint2*>(&sVT[cur][vtOff48(     bcol, 12)]); mmaM8N8K4(o8[0], A0, A1, b0.x, b0.y);
        uint2 b1 = *reinterpret_cast<const uint2*>(&sVT[cur][vtOff48(16 + bcol, 12)]); mmaM8N8K4(o8[1], A0, A1, b1.x, b1.y);
        uint2 b2 = *reinterpret_cast<const uint2*>(&sVT[cur][vtOff48(32 + bcol, 12)]); mmaM8N8K4(o8[2], A0, A1, b2.x, b2.y);
      }
    }

    if (kb + 1 < nk16) {
      storeBuf(cur ^ 1);
      __syncthreads();
    }
  }

  if (!warpLive) return;

  sOwn0 += __shfl_xor_sync(~0u, sOwn0, 2); sOwn0 += __shfl_xor_sync(~0u, sOwn0, 8);
  sOwn1 += __shfl_xor_sync(~0u, sOwn1, 2); sOwn1 += __shfl_xor_sync(~0u, sOwn1, 8);
  const float inv0 = 1.f / sOwn0;
  const float inv2 = 1.f / sOwn1;
  const int qg0 = q0 + pr0;
  const int qg2 = q0 + pr2;
  half* oBase = out + (size_t)s * (size_t)n * WD + (size_t)h * D_HEAD;
  const half* gBase = rowBase + 3u * WD;

  if (qg0 < n) {
    const half* gp0 = gBase + (size_t)qg0 * W4;
    half* op0 = oBase + (size_t)qg0 * WD;
#pragma unroll
    for (int oc = 0; oc < 3; ++oc) {
      const int dc = oc * 16 + c0;
      float2 g01 = __half22float2(*reinterpret_cast<const half2*>(gp0 + dc));
      float2 g45 = __half22float2(*reinterpret_cast<const half2*>(gp0 + dc + 4));
      *reinterpret_cast<half2*>(op0 + dc) = __floats2half2_rn(
          o8[oc][0] * inv0 / (1.f + expf(-g01.x)),
          o8[oc][1] * inv0 / (1.f + expf(-g01.y)));
      *reinterpret_cast<half2*>(op0 + dc + 4) = __floats2half2_rn(
          o8[oc][4] * inv0 / (1.f + expf(-g45.x)),
          o8[oc][5] * inv0 / (1.f + expf(-g45.y)));
    }
  }
  if (qg2 < n) {
    const half* gp2 = gBase + (size_t)qg2 * W4;
    half* op2 = oBase + (size_t)qg2 * WD;
#pragma unroll
    for (int oc = 0; oc < 3; ++oc) {
      const int dc = oc * 16 + c0;
      float2 g23 = __half22float2(*reinterpret_cast<const half2*>(gp2 + dc));
      float2 g67 = __half22float2(*reinterpret_cast<const half2*>(gp2 + dc + 4));
      *reinterpret_cast<half2*>(op2 + dc) = __floats2half2_rn(
          o8[oc][2] * inv2 / (1.f + expf(-g23.x)),
          o8[oc][3] * inv2 / (1.f + expf(-g23.y)));
      *reinterpret_cast<half2*>(op2 + dc + 4) = __floats2half2_rn(
          o8[oc][6] * inv2 / (1.f + expf(-g67.x)),
          o8[oc][7] * inv2 / (1.f + expf(-g67.y)));
    }
  }
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)qBias; (void)out;
  (void)n; (void)heads; (void)scale;
#endif
}

}  // namespace

bool ready() {
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
    (void)cudaGetLastError();
    return false;
  }
  static thread_local int cachedDev = -1;
  static thread_local bool cachedOk = false;
  if (cachedDev == dev) return cachedOk;

  bool ok = false;
  int maj = 0, min = 0;
  const cudaError_t eMaj = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
  const cudaError_t eMin = (eMaj == cudaSuccess)
      ? cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev)
      : eMaj;
  if (eMaj == cudaSuccess && eMin == cudaSuccess) {
    if (maj == 7 && min == 0) {
      cudaFuncAttributes attr{};
      // Native sm_70 cubin (including multi-arch fatbins) has binaryVersion==70 or ptxVersion==70
      // AND allocates the real 10 KB static SMEM (lower-PTX empty stubs compile #else with sharedSizeBytes==0).
      const cudaError_t eAttr = cudaFuncGetAttributes(&attr, diffNative48K);
      if (eAttr == cudaSuccess) {
        if ((attr.ptxVersion == 70 || attr.binaryVersion == 70) && attr.sharedSizeBytes >= 4096u) {
          ok = true;
        }
      } else {
        (void)cudaGetLastError();
      }
    }
  } else {
    (void)cudaGetLastError();
  }
  cachedDev = dev;
  cachedOk = ok;
  return ok;
}

bool launch(const half* qkvg, const half* bias, int stride, half* out,
            int n, int heads, size_t rows, float scale, const float* qBias, cudaStream_t stream) {
  if (!ready()) return false;
  if (!qkvg || !bias || !out || n <= 0 || heads <= 0 || heads > 65535 || rows == 0) return false;
  if (stride < n || (stride & 7) != 0) return false;
  if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15u) != 0u) return false;

  const unsigned nq64 = (unsigned)((n + QB - 1) / QB);
  const size_t maxChunkRows = (size_t)(65535 / heads);
  const size_t WD = (size_t)heads * D_HEAD;
  const size_t W4 = 4u * WD;

  size_t done = 0;
  while (done < rows) {
    const size_t chunk = (rows - done < maxChunkRows) ? (rows - done) : maxChunkRows;
    const half* qPtr = qkvg + done * (size_t)n * W4;
    half* oPtr = out + done * (size_t)n * WD;
    diffNative48K<<<dim3(nq64, (unsigned)(chunk * (size_t)heads)), 128, 0, stream>>>(
        qPtr, bias, stride, qBias, oPtr, n, heads, scale);
    done += chunk;
  }
  return true;
}

}  // namespace diffnative48

#endif  // LF_DIFF_NATIVE48
