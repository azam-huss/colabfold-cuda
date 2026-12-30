// Volta sm_70 m8n8k4 D=32 gated attention (#1408, CuBeans2).
// A block processes two rows and 64 queries with one double-buffered 64x16 bias tile.
// Full attention with half inputs, FP32 accumulators and half probability fragments.
// The bias is the initial MMA accumulator. Rounding can differ from the stock kernel.
// See af3/src/bean/trinative32.bean for the real-valued expression.
#include "trinative32.h"

#if LF_TRI_NATIVE32

#include <cmath>
#include <cstdint>
#include <cstring>

namespace trinative32 {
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

__device__ __forceinline__ float expSafe(float v, float mx) {
  return (mx == -INFINITY && v == -INFINITY) ? 0.f : exp2f(v - mx);
}

// 16B-aligned bank-conflict-free swizzle for sK[16][32] and 8B-aligned swizzle for sVT[32][16].
__device__ __forceinline__ int kOff32(int k, int col) {
  return k * D_HEAD + (((col >> 3) ^ (k & 3)) << 3) + (col & 7);
}

__device__ __forceinline__ int vtOff32(int d, int k) {
  return d * BK + ((k & 12) ^ ((d & 3) << 2)) + (k & 3);
}

__device__ __forceinline__ void nativeD8Step32(
    const uint32_t qma[8][2],
    const half* __restrict__ sK,
    const half* __restrict__ sVT,
    const half* __restrict__ sB_tile,
    int curVk, int lane, bool firstTile,
    float& mx0, float& mx1, float& sOwn0, float& sOwn1,
    float o8[2][8]) {
  const int mrb = (lane >> 2) & 1;
  const int hi  = lane >> 4;
  const int pr0 = 8 * mrb + (lane & 1) + 4 * hi;
  const int pr2 = pr0 + 2;
  const int c0  = 8 * ((lane >> 3) & 1) + (lane & 2);
  const int bcol = 8 * ((lane >> 3) & 1) + (lane & 3) + 4 * hi;
  const bool odd2 = (lane & 2) != 0;
  const bool bit3 = ((lane >> 3) & 1) != 0;

  float d8[8];
  const half* br0 = sB_tile + pr0 * BK;
  const half* br2 = sB_tile + pr2 * BK;
  d8[0] = __half2float(br0[c0 + 0]); d8[1] = __half2float(br0[c0 + 1]);
  d8[2] = __half2float(br2[c0 + 0]); d8[3] = __half2float(br2[c0 + 1]);
  d8[4] = __half2float(br0[c0 + 4]); d8[5] = __half2float(br0[c0 + 5]);
  d8[6] = __half2float(br2[c0 + 4]); d8[7] = __half2float(br2[c0 + 5]);

#pragma unroll
  for (int k4 = 0; k4 < 8; ++k4) {
    uint2 bb = *reinterpret_cast<const uint2*>(sK + kOff32(bcol, 4 * k4));
    mmaM8N8K4(d8, qma[k4][0], qma[k4][1], bb.x, bb.y);
  }

  if (curVk < BK) {
    if (c0     >= curVk) { d8[0] = -INFINITY; d8[2] = -INFINITY; }
    if (c0 + 1 >= curVk) { d8[1] = -INFINITY; d8[3] = -INFINITY; }
    if (c0 + 4 >= curVk) { d8[4] = -INFINITY; d8[6] = -INFINITY; }
    if (c0 + 5 >= curVk) { d8[5] = -INFINITY; d8[7] = -INFINITY; }
  }

  float t0 = fmaxf(fmaxf(d8[0], d8[1]), fmaxf(d8[4], d8[5]));
  float t1 = fmaxf(fmaxf(d8[2], d8[3]), fmaxf(d8[6], d8[7]));

  // FP32 speculative online softmax: skip rescale if all 16 rows stay within mx + 8.f
  bool doFull = firstTile;
  if (!firstTile) {
    bool over = !(t0 <= mx0 + 8.f) || !(t1 <= mx1 + 8.f);
    doFull = __any_sync(0xffffffffu, over);
  }
  if (doFull) {
    t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 2));
    t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 8));
    t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, 2));
    t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, 8));
    float n0 = fmaxf(mx0, t0);
    if (n0 > mx0) {
      float f0 = (mx0 == -INFINITY) ? 0.f : exp2f(mx0 - n0);
      mx0 = n0; sOwn0 *= f0;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        o8[e][0] *= f0; o8[e][1] *= f0; o8[e][4] *= f0; o8[e][5] *= f0;
      }
    }
    float n1 = fmaxf(mx1, t1);
    if (n1 > mx1) {
      float f2 = (mx1 == -INFINITY) ? 0.f : exp2f(mx1 - n1);
      mx1 = n1; sOwn1 *= f2;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        o8[e][2] *= f2; o8[e][3] *= f2; o8[e][6] *= f2; o8[e][7] *= f2;
      }
    }
  }

  float p0 = expSafe(d8[0], mx0), p1 = expSafe(d8[1], mx0);
  float p2 = expSafe(d8[2], mx1), p3 = expSafe(d8[3], mx1);
  float p4 = expSafe(d8[4], mx0), p5 = expSafe(d8[5], mx0);
  float p6 = expSafe(d8[6], mx1), p7 = expSafe(d8[7], mx1);
  sOwn0 += (p0 + p1) + (p4 + p5);
  sOwn1 += (p2 + p3) + (p6 + p7);

  // Zero-retile 2x2 warp butterfly: maps QK^T d8 layout directly to PV m8n8k4 A-operands.
  uint32_t u0 = pack2(p0, p1), u1 = pack2(p2, p3);
  uint32_t u2 = pack2(p4, p5), u3 = pack2(p6, p7);
  uint32_t s_u0 = __shfl_xor_sync(0xffffffffu, u0, 2), s_u1 = __shfl_xor_sync(0xffffffffu, u1, 2);
  uint32_t s_u2 = __shfl_xor_sync(0xffffffffu, u2, 2), s_u3 = __shfl_xor_sync(0xffffffffu, u3, 2);
  uint32_t a0_lo = odd2 ? s_u1 : u0, a0_hi = odd2 ? u1 : s_u0;
  uint32_t a1_lo = odd2 ? s_u3 : u2, a1_hi = odd2 ? u3 : s_u2;
  uint32_t x0_lo = __shfl_xor_sync(0xffffffffu, a0_lo, 8), x0_hi = __shfl_xor_sync(0xffffffffu, a0_hi, 8);
  uint32_t x1_lo = __shfl_xor_sync(0xffffffffu, a1_lo, 8), x1_hi = __shfl_xor_sync(0xffffffffu, a1_hi, 8);

  uint32_t A0, A1;
  A0 = bit3 ? x0_lo : a0_lo; A1 = bit3 ? x0_hi : a0_hi;
  {
    uint2 b0 = *reinterpret_cast<const uint2*>(sVT + vtOff32(     bcol, 0)); mmaM8N8K4(o8[0], A0, A1, b0.x, b0.y);
    uint2 b1 = *reinterpret_cast<const uint2*>(sVT + vtOff32(16 + bcol, 0)); mmaM8N8K4(o8[1], A0, A1, b1.x, b1.y);
  }
  A0 = bit3 ? x1_lo : a1_lo; A1 = bit3 ? x1_hi : a1_hi;
  {
    uint2 b0 = *reinterpret_cast<const uint2*>(sVT + vtOff32(     bcol, 4)); mmaM8N8K4(o8[0], A0, A1, b0.x, b0.y);
    uint2 b1 = *reinterpret_cast<const uint2*>(sVT + vtOff32(16 + bcol, 4)); mmaM8N8K4(o8[1], A0, A1, b1.x, b1.y);
  }
  A0 = bit3 ? a0_lo : x0_lo; A1 = bit3 ? a0_hi : x0_hi;
  {
    uint2 b0 = *reinterpret_cast<const uint2*>(sVT + vtOff32(     bcol, 8)); mmaM8N8K4(o8[0], A0, A1, b0.x, b0.y);
    uint2 b1 = *reinterpret_cast<const uint2*>(sVT + vtOff32(16 + bcol, 8)); mmaM8N8K4(o8[1], A0, A1, b1.x, b1.y);
  }
  A0 = bit3 ? a1_lo : x1_lo; A1 = bit3 ? a1_hi : x1_hi;
  {
    uint2 b0 = *reinterpret_cast<const uint2*>(sVT + vtOff32(     bcol, 12)); mmaM8N8K4(o8[0], A0, A1, b0.x, b0.y);
    uint2 b1 = *reinterpret_cast<const uint2*>(sVT + vtOff32(16 + bcol, 12)); mmaM8N8K4(o8[1], A0, A1, b1.x, b1.y);
  }
}

__device__ __forceinline__ void nativeD8Epilogue32(
    const half* __restrict__ rowBase, half* __restrict__ outRow,
    size_t WD, size_t W4, int q0, int n, int lane,
    float sOwn0, float sOwn1, const float o8[2][8]) {
  const int mrb = (lane >> 2) & 1;
  const int hi  = lane >> 4;
  const int pr0 = 8 * mrb + (lane & 1) + 4 * hi;
  const int c0  = 8 * ((lane >> 3) & 1) + (lane & 2);

  sOwn0 += __shfl_xor_sync(0xffffffffu, sOwn0, 2); sOwn0 += __shfl_xor_sync(0xffffffffu, sOwn0, 8);
  sOwn1 += __shfl_xor_sync(0xffffffffu, sOwn1, 2); sOwn1 += __shfl_xor_sync(0xffffffffu, sOwn1, 8);
  const float inv0 = 1.f / sOwn0, inv2 = 1.f / sOwn1;

  auto writeRow = [&](int qi, float inv, int idx0, int idx1, int idx4, int idx5) {
    if (qi >= n) return;
    const half* gp = rowBase + (size_t)qi * W4 + 3u * WD;
    half* op = outRow + (size_t)qi * WD;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const int dc = e * 16 + c0;
      float2 g0 = __half22float2(*reinterpret_cast<const half2*>(gp + dc));
      float2 g4 = __half22float2(*reinterpret_cast<const half2*>(gp + dc + 4));
      float sg0 = 1.f / (1.f + expf(-g0.x)), sg1 = 1.f / (1.f + expf(-g0.y));
      float sg4 = 1.f / (1.f + expf(-g4.x)), sg5 = 1.f / (1.f + expf(-g4.y));
      *reinterpret_cast<half2*>(op + dc)     = __floats2half2_rn(o8[e][idx0] * inv * sg0, o8[e][idx1] * inv * sg1);
      *reinterpret_cast<half2*>(op + dc + 4) = __floats2half2_rn(o8[e][idx4] * inv * sg4, o8[e][idx5] * inv * sg5);
    }
  };
  writeRow(q0 + pr0,     inv0, 0, 1, 4, 5);
  writeRow(q0 + pr0 + 2, inv2, 2, 3, 6, 7);
}
#endif

// Volta m8n8k4 D=32 Gated Attention (RR=2, MT=2).
// Grid: dim3((n + 63) / 64, ((chunkRows + 1) / 2) * heads), Block: 128 threads (4 warps).
// SMEM: 12,288 B total (double-buffered sK + sVT + shared sB) -> 4 CTAs/SM at 128 regs, 0 B spills.
__global__ void __launch_bounds__(128, 4) triNative32K(
    const half* __restrict__ qkvg,
    const half* __restrict__ bias, int biasStride,
    const float* __restrict__ qBias,
    half* __restrict__ out,
    int n, int heads, int chunkRows, float scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
  const int qb = blockIdx.x;
  const int rh = blockIdx.y;
  const int rp = rh / heads;
  const int h  = rh - rp * heads;
  const int rBase = rp * RR;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int rg = warp >> 1;
  const int wq = warp & 1;
  const int myRow = rBase + rg;
  const bool rowOk = (myRow < chunkRows);
  const int q0 = qb * QB;
  const int wq0 = q0 + wq * QW;

  const size_t WD = (size_t)heads * D_HEAD;
  const size_t W4 = 4u * WD;
  const half* rowPtr0 = qkvg + (size_t)rBase * (size_t)n * W4 + (size_t)h * D_HEAD;
  const half* rowPtr1 = (rBase + 1 < chunkRows) ? (rowPtr0 + (size_t)n * W4) : rowPtr0;
  const half* myRowPtr = rg ? rowPtr1 : rowPtr0;
  const half* biasHead = bias + (size_t)h * (size_t)n * (size_t)biasStride;
  const float* qbHead = qBias ? (qBias + (size_t)h * D_HEAD) : nullptr;

  const float scale2 = scale * LOG2E;
  const int arow = 8 * ((lane >> 2) & 1) + (lane & 3) + 4 * (lane >> 4);
  uint32_t qma[2][8][2];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt) {
    const int qi = wq0 + mt * 16 + arow;
    if (rowOk && qi < n) {
      const half* qp = myRowPtr + (size_t)qi * W4;
#pragma unroll
      for (int k8 = 0; k8 < 4; ++k8) {
        uint4 qv = *reinterpret_cast<const uint4*>(qp + 8 * k8);
        alignas(16) half qh[8];
        memcpy(qh, &qv, sizeof(qh));
        float qf[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          qf[i] = __half2float(qh[i]);
          if (qbHead) qf[i] += qbHead[8 * k8 + i];
        }
        qma[mt][2 * k8 + 0][0] = pack2(qf[0] * scale2, qf[1] * scale2);
        qma[mt][2 * k8 + 0][1] = pack2(qf[2] * scale2, qf[3] * scale2);
        qma[mt][2 * k8 + 1][0] = pack2(qf[4] * scale2, qf[5] * scale2);
        qma[mt][2 * k8 + 1][1] = pack2(qf[6] * scale2, qf[7] * scale2);
      }
    } else {
#pragma unroll
      for (int k4 = 0; k4 < 8; ++k4) { qma[mt][k4][0] = 0u; qma[mt][k4][1] = 0u; }
    }
  }

  __shared__ __align__(16) half sK[2][RR][BK * D_HEAD];   // 4,096 B
  __shared__ __align__(16) half sVT[2][RR][D_HEAD * BK];  // 4,096 B
  __shared__ __align__(16) half sB[2][QB * BK];           // 4,096 B (12,288 B total)

  const int nk16 = 1 + (n - 1) / BK;
  // Cooperative 128-thread loader: 1 uint4 each of K, V, and shared B per thread.
  const int kvRow = tid >> 6;
  const int kvIdx = tid & 63;
  const int kvKey = kvIdx >> 2;
  const int kvCol = (kvIdx & 3) << 3;
  const int bq = tid >> 1;
  const int bc = (tid & 1) << 3;
  const bool bRowOk = (q0 + bq < n);
  const half* kvBasePtr = kvRow ? rowPtr1 : rowPtr0;

  uint4 regK, regV, regB;
  int nextVk = 0;
  auto prefetchTile = [&](int kb) {
    const int kBase = kb * BK;
    nextVk = min(BK, n - kBase);
    if (kvKey < nextVk) {
      const half* kp = kvBasePtr + (size_t)(kBase + kvKey) * W4 + WD + kvCol;
      regK = *reinterpret_cast<const uint4*>(kp);
      regV = *reinterpret_cast<const uint4*>(kp + WD);
    } else {
      regK = make_uint4(0u, 0u, 0u, 0u);
      regV = make_uint4(0u, 0u, 0u, 0u);
    }
    if (bRowOk && bc + 8 <= nextVk) {
      regB = *reinterpret_cast<const uint4*>(biasHead + (size_t)(q0 + bq) * (size_t)biasStride + kBase + bc);
    } else if (bRowOk && bc < nextVk) {
      alignas(16) half tmp[8];
      const half* bp = biasHead + (size_t)(q0 + bq) * (size_t)biasStride + kBase + bc;
#pragma unroll
      for (int i = 0; i < 8; ++i) tmp[i] = (bc + i < nextVk) ? bp[i] : __float2half(-INFINITY);
      memcpy(&regB, tmp, sizeof(regB));
    } else {
      // No valid element in this vector. Avoid forming a pointer past the last bias row.
      constexpr uint32_t negInf2 = 0xfc00fc00u;
      regB = make_uint4(negInf2, negInf2, negInf2, negInf2);
    }
  };
  auto storeBuf = [&](int buf) {
    *reinterpret_cast<uint4*>(&sK[buf][kvRow][kOff32(kvKey, kvCol)]) = regK;
    alignas(16) half vh[8];
    memcpy(vh, &regV, sizeof(vh));
#pragma unroll
    for (int i = 0; i < 8; ++i) sVT[buf][kvRow][vtOff32(kvCol + i, kvKey)] = vh[i];
    *reinterpret_cast<uint4*>(&sB[buf][bq * BK + bc]) = regB;
  };

  if (nk16 > 0) { prefetchTile(0); storeBuf(0); }
  __syncthreads();

  float mx0_0 = -INFINITY, mx1_0 = -INFINITY, s0_0 = 0.f, s1_0 = 0.f;
  float mx0_1 = -INFINITY, mx1_1 = -INFINITY, s0_1 = 0.f, s1_1 = 0.f;
  float o8_0[2][8], o8_1[2][8];
#pragma unroll
  for (int e = 0; e < 2; ++e)
#pragma unroll
    for (int i = 0; i < 8; ++i) { o8_0[e][i] = 0.f; o8_1[e][i] = 0.f; }

  for (int kb = 0; kb < nk16; ++kb) {
    const int cur = kb & 1;
    const int curVk = nextVk;
    if (kb + 1 < nk16) prefetchTile(kb + 1);

    if (rowOk) {
      if (wq0 < n) {
        nativeD8Step32(qma[0], sK[cur][rg], sVT[cur][rg], sB[cur] + (wq * QW) * BK,
                       curVk, lane, kb == 0, mx0_0, mx1_0, s0_0, s1_0, o8_0);
      }
      if (wq0 + 16 < n) {
        nativeD8Step32(qma[1], sK[cur][rg], sVT[cur][rg], sB[cur] + (wq * QW + 16) * BK,
                       curVk, lane, kb == 0, mx0_1, mx1_1, s0_1, s1_1, o8_1);
      }
    }

    if (kb + 1 < nk16) {
      storeBuf(cur ^ 1);
      __syncthreads();
    }
  }

  if (!rowOk) return;
  half* outRow = out + (size_t)myRow * (size_t)n * WD + (size_t)h * D_HEAD;
  if (wq0 < n)      nativeD8Epilogue32(myRowPtr, outRow, WD, W4, wq0,      n, lane, s0_0, s1_0, o8_0);
  if (wq0 + 16 < n) nativeD8Epilogue32(myRowPtr, outRow, WD, W4, wq0 + 16, n, lane, s0_1, s1_1, o8_1);
#else
  (void)qkvg; (void)bias; (void)biasStride; (void)qBias; (void)out;
  (void)n; (void)heads; (void)chunkRows; (void)scale;
#endif
}

}  // namespace

bool ready() {
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
    (void)cudaGetLastError();
    return false;
  }
  static constexpr int MAX_DEVS = 32;
  static thread_local int cached[MAX_DEVS] = {};
  if (dev < MAX_DEVS && cached[dev] != 0) return cached[dev] > 0;

  int maj = 0, min = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    if (dev < MAX_DEVS) cached[dev] = -1;
    return false;
  }
  if (maj != 7 || min != 0) {
    if (dev < MAX_DEVS) cached[dev] = -1;
    return false;
  }
  cudaFuncAttributes attr{};
  const cudaError_t ae = cudaFuncGetAttributes(&attr, triNative32K);
  if (ae != cudaSuccess) {
    (void)cudaGetLastError();
    if (dev < MAX_DEVS) cached[dev] = -1;
    return false;
  }
  const bool ok = ((attr.ptxVersion == 70 || attr.binaryVersion == 70) && attr.sharedSizeBytes >= 8192u);
  if (dev < MAX_DEVS) cached[dev] = ok ? 1 : -1;
  return ok;
}

bool launch(const half* qkvg, const half* bias, int stride, half* out,
            int n, int heads, size_t rows, float scale, const float* qBias, cudaStream_t stream) {
  if (!ready()) return false;
  if (!qkvg || !bias || !out) return false;
  if (n <= 0 || heads <= 0 || rows == 0 || stride < n || (stride & 7) != 0) return false;
  if ((((uintptr_t)qkvg | (uintptr_t)bias | (uintptr_t)out) & 15u) != 0u) return false;
  if (qBias && (((uintptr_t)qBias) & 3u) != 0u) return false;

  const size_t maxPairsPerChunk = (size_t)65535u / (size_t)heads;
  if (maxPairsPerChunk == 0) return false;
  const size_t maxRowsPerChunk = maxPairsPerChunk * (size_t)RR;

  const size_t WD = (size_t)heads * D_HEAD;
  const size_t qRowElems = (size_t)n * 4u * WD;
  const size_t oRowElems = (size_t)n * WD;
  const unsigned gridX = 1u + (unsigned)(n - 1) / QB;

  for (size_t rOff = 0; rOff < rows; rOff += maxRowsPerChunk) {
    const size_t chunk = (rows - rOff < maxRowsPerChunk) ? (rows - rOff) : maxRowsPerChunk;
    const size_t pairs = (chunk + (size_t)RR - 1u) / (size_t)RR;
    const dim3 grid(gridX, (unsigned)(pairs * (size_t)heads));
    triNative32K<<<grid, 128, 0, stream>>>(
        qkvg + rOff * qRowElems, bias, stride, qBias, out + rOff * oRowElems,
        n, heads, (int)chunk, scale);
  }
  return true;
}

}  // namespace trinative32

#endif  // LF_TRI_NATIVE32
