// af2_msa_sm8x_tu.cu - Dedicated TU for Main MSA (C=256, H=8, D=32) Attention Projections & Transpose:
//   - outLnColTK (sm_80 & sm_89, LF_AF2_MSA_SM8X): BF16 outLn with zero-cost [N,L]<->[L,N] warp-coalesced transpose
//   - outLn8K & msaQkvg8K (sm_89, LF_AF2_ATTN89=1 --approx only): exact FP32-accum mma8f FP8 MSA projections & transpose
// Opt-out: -DLF_AF2_SM8X=0 / -DLF_AF2_MSA_SM8X=0 (with default LF_AF2_ATTN89=0, emits empty TU).
// Adapted from af2/src/outln.cuh and af2/src/fp8msa.cuh (THE BEER-WARE LICENSE, Revision 42).
#define LF_TLS thread_local
#define LF_MSA8X_TU 1
#include "af2_msa_sm8x.h"

#if LF_AF2_MSA_SM8X || LF_AF2_ATTN89
#include <cstdint>
#include <type_traits>

namespace msa8x {

namespace {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 890)
#define LF_MSA16_DEV 1
#else
#define LF_MSA16_DEV 0
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 890 && defined(CUDART_VERSION) && (CUDART_VERSION >= 12040) && \
    defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1204)
#define LF_MSA8_DEV 1
#else
#define LF_MSA8_DEV 0
#endif

#if LF_MSA16_DEV
__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool valid) {
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() {
  asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
#if LF_AF2_MSA_SM8X
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816bf(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif
#endif

#if LF_MSA8_DEV && LF_AF2_ATTN89
__device__ __forceinline__ void mma8f(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint8_t sigmU8(float x) {
  return (uint8_t)__float2uint_rn(255.f / (1.f + __expf(-x)));
}
#endif

constexpr int OL_C = 256, OL_R = 64, OL_KC = 32, OL_LDV = 256 + 8, OL_NTH = 256;
constexpr size_t OL_STG = (size_t)OL_R * OL_KC * 2 + (size_t)OL_KC * OL_C * 2;
constexpr size_t OL_SMEM = 2 * OL_STG > (size_t)OL_R * OL_LDV * 2 ? 2 * OL_STG : (size_t)OL_R * OL_LDV * 2;
#if LF_MSA16_DEV && LF_AF2_MSA_SM8X
__device__ __forceinline__ int swA16(int r, int c) { return r * OL_KC + (c ^ (((r >> 1) & 3) << 3)); }
__device__ __forceinline__ int swW16(int k, int c) { return k * OL_C + (c ^ ((k & 7) << 3)); }
#endif

#if LF_AF2_ATTN89
constexpr int OL8_KC = 64;
constexpr size_t OL8_STG = (size_t)OL_R * OL8_KC + (size_t)OL_C * OL8_KC;
constexpr size_t OL8_SMEM = 2 * OL8_STG;
constexpr size_t MQ8_SMEM = 49152;
#if LF_MSA8_DEV
__device__ __forceinline__ int swA8(int r, int c) { return r * OL8_KC + ((((c >> 4) ^ (r >> 1)) & 3) << 4) + (c & 15); }
__device__ __forceinline__ int swW8(int n, int k) { return n * OL8_KC + ((((k >> 4) ^ (n >> 1)) & 3) << 4) + (k & 15); }
__device__ __forceinline__ int swX256(int r, int c) { return r * 256 + ((((c >> 4) ^ r) & 15) << 4) + (c & 15); }
__device__ __forceinline__ int vtPerm16(int lk) {
  return lk < 8 ? ((lk >> 1) * 4 + (lk & 1)) : (((lk & 7) >> 1) * 4 + 2 + (lk & 1));
}
#endif
#endif

}  // namespace

#if LF_AF2_MSA_SM8X
// =================================================================================================
// 1. outLnColTK<TO, TRANS_MODE>: BF16 outLn (sm_80 & sm_89) with zero-cost [N,L]<->[L,N] transpose!
// =================================================================================================
template <class TO, int TRANS_MODE>
__global__ void __launch_bounds__(OL_NTH, 2)
outLnColTK(const __nv_bfloat16* __restrict__ O, const __nv_bfloat16* __restrict__ W,
           const float* __restrict__ bias, __nv_bfloat16* __restrict__ msa,
           const float* __restrict__ lnS, const float* __restrict__ lnO,
           TO* __restrict__ xn, int N, int L, size_t live, float xnScale = 1.f) {
#if LF_MSA16_DEV
  if constexpr (std::is_same_v<TO, __nv_fp8_e4m3> && !LF_MSA8_DEV) {
    if (threadIdx.x == 0) __trap();
    return;
  } else {
  extern __shared__ __align__(16) unsigned char smem[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3, rg = warp & 3, chh = warp >> 2;
  const size_t rows = (size_t)N * L;
  const size_t row0 = (size_t)blockIdx.x * OL_R;
  auto As = [&](int s) { return (__nv_bfloat16*)(smem + s * OL_STG); };
  auto Ws = [&](int s) { return (__nv_bfloat16*)(smem + s * OL_STG) + OL_R * OL_KC; };
  __nv_bfloat16* V = (__nv_bfloat16*)smem;

  auto msaRowOf = [&](size_t row) -> size_t {
    if constexpr (TRANS_MODE == 2) {
      const size_t i = row / (size_t)N, s = row - i * (size_t)N;
      return s * (size_t)L + i;
    } else {
      return row;
    }
  };

  auto issue = [&](int kc, int s) {
    const int r = threadIdx.x >> 2, c = (threadIdx.x & 3) * 8;
    const size_t row = row0 + r;
    const bool rowOk = row < rows;
    cpAsync16(As(s) + swA16(r, c), rowOk ? (O + row * OL_C + kc * OL_KC + c) : O, rowOk);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int u = i * OL_NTH + threadIdx.x, k = u / 32, cc = (u % 32) * 8;
      cpAsync16(Ws(s) + swW16(k, cc), W + (size_t)(kc * OL_KC + k) * OL_C + cc, true);
    }
    cpCommit();
  };
  issue(0, 0);
  float acc[16][4] = {};
#pragma unroll 1
  for (int kc = 0; kc < 8; ++kc) {
    const int st = kc & 1;
    if (kc + 1 < 8) { issue(kc + 1, st ^ 1); cpWait<1>(); }
    else {
      cpWait<0>();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int u = i * OL_NTH + threadIdx.x, r = u / 32, c = (u % 32) * 8;
        const size_t row = row0 + r;
        const size_t mr = row < rows ? msaRowOf(row) : 0;
        const bool ok = row < rows && mr < live;
        cpAsync16(V + r * OL_LDV + c, ok ? (msa + mr * OL_C + c) : msa, ok);
      }
      cpCommit();
    }
    __syncthreads();
    const __nv_bfloat16* A = As(st); const __nv_bfloat16* Wt = Ws(st);
    uint32_t a[2][4];
    ldsm4(a[0], A + swA16(rg * 16 + (lane & 15), (lane >> 4) * 8));
    ldsm4(a[1], A + swA16(rg * 16 + (lane & 15), 16 + (lane >> 4) * 8));
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t f[2][4];
      const int kl = ks * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), cl = chh * 128 + (lane >> 4) * 8;
      ldsm4t(f[0], Wt + swW16(kl, cl));
#pragma unroll
      for (int n2 = 0; n2 < 8; ++n2) {
        const int cur = n2 & 1;
        if (n2 + 1 < 8) ldsm4t(f[cur ^ 1], Wt + swW16(kl, cl + (n2 + 1) * 16));
        mma16816bf(acc[2 * n2], a[ks], f[cur][0], f[cur][1]);
        mma16816bf(acc[2 * n2 + 1], a[ks], f[cur][2], f[cur][3]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 4; i < 8; ++i) {
    const int u = i * OL_NTH + threadIdx.x, r = u / 32, c = (u % 32) * 8;
    const size_t row = row0 + r;
    const size_t mr = row < rows ? msaRowOf(row) : 0;
    const bool ok = row < rows && mr < live;
    cpAsync16(V + r * OL_LDV + c, ok ? (msa + mr * OL_C + c) : msa, ok);
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();

#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const int col = chh * 128 + nt * 8 + tig * 2;
    const float2 bf = __ldg(reinterpret_cast<const float2*>(bias + col));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(V + (rg * 16 + g + 8 * h) * OL_LDV + col);
      const float2 rf = __bfloat1622float2(*p);
      *p = __floats2bfloat162_rn(acc[nt][2 * h] + bf.x + rf.x, acc[nt][2 * h + 1] + bf.y + rf.y);
    }
  }
  __syncthreads();

  const int c0 = lane * 8;
  float sc[8], of[8];
  *reinterpret_cast<float4*>(sc)     = __ldg(reinterpret_cast<const float4*>(lnS + c0));
  *reinterpret_cast<float4*>(sc + 4) = __ldg(reinterpret_cast<const float4*>(lnS + c0 + 4));
  *reinterpret_cast<float4*>(of)     = __ldg(reinterpret_cast<const float4*>(lnO + c0));
  *reinterpret_cast<float4*>(of + 4) = __ldg(reinterpret_cast<const float4*>(lnO + c0 + 4));

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r = warp + i * 8;
    const size_t row = row0 + r;
    if (row >= rows) break;
    const size_t mr = msaRowOf(row);
    if (mr >= live) continue;
    const uint4 ob = *reinterpret_cast<const uint4*>(V + r * OL_LDV + c0);
    *reinterpret_cast<uint4*>(msa + mr * OL_C + c0) = ob;
    float v[8];
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&ob);
#pragma unroll
    for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(bp[e]); v[2 * e] = f.x; v[2 * e + 1] = f.y; }
    float s = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { s += v[e]; }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    const float mean = s * (1.f / 256.f);
    float q = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { const float d = v[e] - mean; q += d * d; }
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
    const float inv = rsqrtf(fmaxf(q * (1.f / 256.f), 0.f) + 1e-5f);
    size_t dstRow = mr;
    if constexpr (TRANS_MODE == 1) {
      const size_t sr = row / (size_t)L, ir = row - sr * (size_t)L;
      dstRow = ir * (size_t)N + sr;
    }
    if constexpr (std::is_same_v<TO, __nv_fp8_e4m3>) {
#if LF_MSA8_DEV
      uint2 xo;
      uint16_t* xp = reinterpret_cast<uint16_t*>(&xo);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float a = ((v[2 * e] - mean) * inv * sc[2 * e] + of[2 * e]) * xnScale;
        const float b = ((v[2 * e + 1] - mean) * inv * sc[2 * e + 1] + of[2 * e + 1]) * xnScale;
        xp[e] = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
      }
      *reinterpret_cast<uint2*>(xn + dstRow * OL_C + c0) = xo;
#endif
    } else {
      uint4 xo;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float a = (v[2 * e] - mean) * inv * sc[2 * e] + of[2 * e];
        const float b = (v[2 * e + 1] - mean) * inv * sc[2 * e + 1] + of[2 * e + 1];
        if constexpr (std::is_same_v<TO, half>) { reinterpret_cast<half2*>(&xo)[e] = __floats2half2_rn(a, b); }
        else { reinterpret_cast<__nv_bfloat162*>(&xo)[e] = __floats2bfloat162_rn(a, b); }
      }
      *reinterpret_cast<uint4*>(xn + dstRow * OL_C + c0) = xo;
    }
  }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

bool tu_ready() {
  cudaFuncAttributes attr{};
  cudaError_t err = cudaFuncGetAttributes(&attr, outLnColTK<half, 1>);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (attr.ptxVersion != 80 && attr.ptxVersion != 89) return false;
  auto setAttr = [](auto k) -> bool {
    cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)OL_SMEM);
    if (e != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    return true;
  };
  return setAttr(outLnColTK<half, 1>) && setAttr(outLnColTK<__nv_bfloat16, 1>) &&
         setAttr(outLnColTK<half, 2>) && setAttr(outLnColTK<__nv_bfloat16, 2>);
}

bool tu_readyF8() {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1204)
  auto checkF8 = [](auto k) -> bool {
    cudaFuncAttributes attr{};
    cudaError_t err = cudaFuncGetAttributes(&attr, k);
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    if (attr.ptxVersion != 89) return false;
    err = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)OL_SMEM);
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    return true;
  };
  return checkF8(outLnColTK<__nv_fp8_e4m3, 1>) && checkF8(outLnColTK<__nv_fp8_e4m3, 2>);
#else
  return false;
#endif
}

void tu_outLnColT16(int transMode, bool toHalf,
                    const __nv_bfloat16* O, const __nv_bfloat16* W, const float* bias,
                    __nv_bfloat16* msa, const float* lnS, const float* lnO,
                    void* xn, int N, int L, size_t live, cudaStream_t stream) {
  const size_t rows = (size_t)N * L;
  const unsigned blocks = (unsigned)((rows + OL_R - 1) / OL_R);
  if (transMode == 1) {
    if (toHalf) outLnColTK<half, 1><<<blocks, OL_NTH, OL_SMEM, stream>>>(O, W, bias, msa, lnS, lnO, (half*)xn, N, L, live);
    else        outLnColTK<__nv_bfloat16, 1><<<blocks, OL_NTH, OL_SMEM, stream>>>(O, W, bias, msa, lnS, lnO, (__nv_bfloat16*)xn, N, L, live);
  } else {
    if (toHalf) outLnColTK<half, 2><<<blocks, OL_NTH, OL_SMEM, stream>>>(O, W, bias, msa, lnS, lnO, (half*)xn, N, L, live);
    else        outLnColTK<__nv_bfloat16, 2><<<blocks, OL_NTH, OL_SMEM, stream>>>(O, W, bias, msa, lnS, lnO, (__nv_bfloat16*)xn, N, L, live);
  }
}

void tu_outLnColT16F8(int transMode,
                      const __nv_bfloat16* O, const __nv_bfloat16* W, const float* bias,
                      __nv_bfloat16* msa, const float* lnS, const float* lnO,
                      __nv_fp8_e4m3* xn8, float xnScale, int N, int L, size_t live, cudaStream_t stream) {
  const size_t rows = (size_t)N * L;
  const unsigned blocks = (unsigned)((rows + OL_R - 1) / OL_R);
  if (transMode == 1)
    outLnColTK<__nv_fp8_e4m3, 1><<<blocks, OL_NTH, OL_SMEM, stream>>>(O, W, bias, msa, lnS, lnO, xn8, N, L, live, xnScale);
  else
    outLnColTK<__nv_fp8_e4m3, 2><<<blocks, OL_NTH, OL_SMEM, stream>>>(O, W, bias, msa, lnS, lnO, xn8, N, L, live, xnScale);
}
#endif  // LF_AF2_MSA_SM8X

#if LF_AF2_ATTN89
// =================================================================================================
// 2. outLn8K<TRANS_MODE>: exact FP32-accum mma8f outLn + [N,L]<->[L,N] transpose (sm_89 --approx).
// =================================================================================================
template <int TRANS_MODE>
__global__ void __launch_bounds__(OL_NTH, 2)
outLn8K(const uint8_t* __restrict__ O8, const __nv_fp8_e4m3* __restrict__ W8, float alpha,
        const float* __restrict__ bias, __nv_bfloat16* __restrict__ msa,
        const float* __restrict__ lnS, const float* __restrict__ lnO,
        __nv_fp8_e4m3* __restrict__ xn8, float xnScale, int N, int L, size_t live) {
#if LF_MSA8_DEV
  extern __shared__ __align__(16) uint8_t smem[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3, rg = warp & 3, chh = warp >> 2;
  const size_t rows = (size_t)N * L;
  const size_t row0 = (size_t)blockIdx.x * OL_R;
  auto As = [&](int s) { return smem + s * OL8_STG; };
  auto Ws = [&](int s) { return smem + s * OL8_STG + OL_R * OL8_KC; };
  __nv_bfloat16* V = reinterpret_cast<__nv_bfloat16*>(smem);

  auto msaRowOf = [&](size_t row) -> size_t {
    if constexpr (TRANS_MODE == 2) {
      const size_t i = row / (size_t)N, s = row - i * (size_t)N;
      return s * (size_t)L + i;
    } else {
      return row;
    }
  };

  auto issue = [&](int kc, int s) {
    {
      const int r = tid >> 2, c = (tid & 3) * 16;
      const size_t row = row0 + r;
      const bool rowOk = row < rows;
      cpAsync16(As(s) + swA8(r, c), rowOk ? (O8 + row * OL_C + kc * OL8_KC + c) : O8, rowOk);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int u = i * OL_NTH + tid, nn = u >> 2, k = (u & 3) * 16;
      cpAsync16(Ws(s) + swW8(nn, k), W8 + (size_t)nn * OL_C + kc * OL8_KC + k, true);
    }
    cpCommit();
  };
  issue(0, 0);
  float acc[16][4] = {};
#pragma unroll 1
  for (int kc = 0; kc < 4; ++kc) {
    const int st = kc & 1;
    if (kc + 1 < 4) { issue(kc + 1, st ^ 1); cpWait<1>(); }
    else {
      cpWait<0>();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int u = i * OL_NTH + tid, r = u / 32, c = (u % 32) * 8;
        const size_t row = row0 + r;
        const size_t mr = row < rows ? msaRowOf(row) : 0;
        const bool ok = row < rows && mr < live;
        cpAsync16(V + r * OL_LDV + c, ok ? (msa + mr * OL_C + c) : msa, ok);
      }
      cpCommit();
    }
    __syncthreads();
    const uint8_t* A = As(st); const uint8_t* Wt = Ws(st);
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a[4];
      ldsm4(a, A + swA8(rg * 16 + (lane & 15), ks * 32 + (lane >> 4) * 16));
      const int kk = ks * 32 + ((lane >> 3) & 1) * 16;
#pragma unroll
      for (int n2 = 0; n2 < 8; ++n2) {
        uint32_t fb[4];
        const int nn = chh * 128 + n2 * 16 + (lane & 7) + ((lane >> 4) << 3);
        ldsm4(fb, Wt + swW8(nn, kk));
        mma8f(acc[2 * n2],     a, fb[0], fb[1]);
        mma8f(acc[2 * n2 + 1], a, fb[2], fb[3]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 4; i < 8; ++i) {
    const int u = i * OL_NTH + tid, r = u / 32, c = (u % 32) * 8;
    const size_t row = row0 + r;
    const size_t mr = row < rows ? msaRowOf(row) : 0;
    const bool ok = row < rows && mr < live;
    cpAsync16(V + r * OL_LDV + c, ok ? (msa + mr * OL_C + c) : msa, ok);
  }
  cpCommit();
  cpWait<0>();
  __syncthreads();

#pragma unroll
  for (int nt = 0; nt < 16; ++nt) {
    const int col = chh * 128 + nt * 8 + tig * 2;
    const float2 bf = __ldg(reinterpret_cast<const float2*>(bias + col));
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(V + (rg * 16 + g + 8 * h) * OL_LDV + col);
      const float2 rf = __bfloat1622float2(*p);
      *p = __floats2bfloat162_rn(acc[nt][2 * h] * alpha + bf.x + rf.x,
                                 acc[nt][2 * h + 1] * alpha + bf.y + rf.y);
    }
  }
  __syncthreads();

  const int c0 = lane * 8;
  float sc[8], of[8];
  *reinterpret_cast<float4*>(sc)     = __ldg(reinterpret_cast<const float4*>(lnS + c0));
  *reinterpret_cast<float4*>(sc + 4) = __ldg(reinterpret_cast<const float4*>(lnS + c0 + 4));
  *reinterpret_cast<float4*>(of)     = __ldg(reinterpret_cast<const float4*>(lnO + c0));
  *reinterpret_cast<float4*>(of + 4) = __ldg(reinterpret_cast<const float4*>(lnO + c0 + 4));

#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int r = warp + i * 8;
    const size_t row = row0 + r;
    if (row >= rows) break;
    const size_t mr = msaRowOf(row);
    if (mr >= live) continue;
    const uint4 ob = *reinterpret_cast<const uint4*>(V + r * OL_LDV + c0);
    *reinterpret_cast<uint4*>(msa + mr * OL_C + c0) = ob;
    float v[8];
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&ob);
#pragma unroll
    for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(bp[e]); v[2 * e] = f.x; v[2 * e + 1] = f.y; }
    float s = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { s += v[e]; }
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    const float mean = s * (1.f / 256.f);
    float q = 0.f;
#pragma unroll
    for (int e = 0; e < 8; ++e) { const float d = v[e] - mean; q += d * d; }
    for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
    const float inv = rsqrtf(fmaxf(q * (1.f / 256.f), 0.f) + 1e-5f);
    uint2 xo;
    uint16_t* xp = reinterpret_cast<uint16_t*>(&xo);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const float a = ((v[2 * e] - mean) * inv * sc[2 * e] + of[2 * e]) * xnScale;
      const float b = ((v[2 * e + 1] - mean) * inv * sc[2 * e + 1] + of[2 * e + 1]) * xnScale;
      xp[e] = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    }
    size_t dstRow = mr;
    if constexpr (TRANS_MODE == 1) {
      const size_t sr = row / (size_t)L, ir = row - sr * (size_t)L;
      dstRow = ir * (size_t)N + sr;
    }
    *reinterpret_cast<uint2*>(xn8 + dstRow * OL_C + c0) = xo;
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

// =================================================================================================
// 3. msaQkvg8K<FUSE_LN>: exact FP32-accum mma8f fused LN + QKVG -> Q8, K8, coalesced Vt8, compact G8!
// =================================================================================================
template <bool FUSE_LN>
__global__ void __launch_bounds__(256, 2)
msaQkvg8K(const __nv_bfloat16* __restrict__ msa, const __nv_fp8_e4m3* __restrict__ xn8,
          const float* __restrict__ lnS, const float* __restrict__ lnO, float xnScale,
          const __nv_fp8_e4m3* __restrict__ W8, const float* __restrict__ qb,
          float alphaQ, float alphaK, float alphaV, float alphaG,
          uint8_t* __restrict__ Q8, uint8_t* __restrict__ K8,
          uint8_t* __restrict__ Vt8, uint8_t* __restrict__ G8,
          int batch, int n, int NK) {
#if LF_MSA8_DEV
  constexpr int WARPS = 8, R = 128, NC = 32, C = 256, NTH = 256, KS = 8;
  extern __shared__ __align__(16) uint8_t smem[];
  uint8_t* Xs  = smem;
  uint8_t* Wst = smem + 32768;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int pos0 = (int)blockIdx.x * R;
  const size_t rb = (size_t)blockIdx.y;

  auto issueW = [&](int j, int st) {
    uint8_t* w = Wst + st * (NC * C);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int u = it * NTH + tid, nn = u >> 4, c = (u & 15) * 16;
      cpAsync16(w + swX256(nn, c), W8 + ((size_t)j * NC + nn) * C + c, true);
    }
    cpCommit();
  };
  issueW(0, 0);

  if constexpr (FUSE_LN) {
    const int c0 = lane * 8;
    float sc[8], of[8];
    *reinterpret_cast<float4*>(sc)     = __ldg(reinterpret_cast<const float4*>(lnS + c0));
    *reinterpret_cast<float4*>(sc + 4) = __ldg(reinterpret_cast<const float4*>(lnS + c0 + 4));
    *reinterpret_cast<float4*>(of)     = __ldg(reinterpret_cast<const float4*>(lnO + c0));
    *reinterpret_cast<float4*>(of + 4) = __ldg(reinterpret_cast<const float4*>(lnO + c0 + 4));
    for (int r = warp; r < R; r += WARPS) {
      const int pos = pos0 + r;
      float v[8];
      if (pos < n) {
        const uint4 u = *reinterpret_cast<const uint4*>(msa + (rb * n + pos) * C + c0);
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&u);
#pragma unroll
        for (int e = 0; e < 4; ++e) { const float2 f = __bfloat1622float2(bp[e]); v[2 * e] = f.x; v[2 * e + 1] = f.y; }
      } else {
#pragma unroll
        for (int e = 0; e < 8; ++e) { v[e] = 0.f; }
      }
      float s = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { s += v[e]; }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      const float mean = s * (1.f / 256.f);
      float q = 0.f;
#pragma unroll
      for (int e = 0; e < 8; ++e) { const float d = v[e] - mean; q += d * d; }
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
      const float inv = rsqrtf(fmaxf(q * (1.f / 256.f), 0.f) + 1e-5f);
      uint2 o2;
      uint16_t* op = reinterpret_cast<uint16_t*>(&o2);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float a = ((v[2 * e] - mean) * inv * sc[2 * e] + of[2 * e]) * xnScale;
        const float b = ((v[2 * e + 1] - mean) * inv * sc[2 * e + 1] + of[2 * e + 1]) * xnScale;
        op[e] = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
      }
      *reinterpret_cast<uint2*>(Xs + swX256(r, c0)) = o2;
    }
  } else {
    const int c0 = lane * 8;
    for (int r = warp; r < R; r += WARPS) {
      const int pos = pos0 + r;
      const uint2 v = pos < n ? *reinterpret_cast<const uint2*>(xn8 + (rb * n + pos) * C + c0) : make_uint2(0u, 0u);
      *reinterpret_cast<uint2*>(Xs + swX256(r, c0)) = v;
    }
  }
  cpWait<0>();
  __syncthreads();

  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    ldsm4(xa[ks], Xs + swX256(warp * 16 + (lane & 15), ks * 32 + (lane >> 4) * 16));
  }
  __syncthreads();

  const int posW = pos0 + warp * 16;
  uint8_t* Yb = smem + warp * 1024;

  issueW(1, 1);
  for (int j = 0; j < 32; ++j) {
    const int st = j & 1;
    if (j > 0) {
      cpWait<0>();
      __syncthreads();
      if (j + 1 < 32) issueW(j + 1, st ^ 1);
    }
    const uint8_t* w = Wst + st * (NC * C);
    float acc[4][4] = {};
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
#pragma unroll
      for (int n2 = 0; n2 < 2; ++n2) {
        uint32_t fb[4];
        const int nn = n2 * 16 + (lane & 7) + ((lane >> 4) << 3);
        ldsm4(fb, w + swX256(nn, ks * 32 + ((lane >> 3) & 1) * 16));
        mma8f(acc[2 * n2],     xa[ks], fb[0], fb[1]);
        mma8f(acc[2 * n2 + 1], xa[ks], fb[2], fb[3]);
      }
    }

    const int role = j >> 3;
    const int cBase = (j & 7) * 32;
    if (role < 2) {
      const float sc = (role == 0) ? alphaQ : alphaK;
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col = nt * 8 + tig * 2;
        *reinterpret_cast<uint16_t*>(Yb + g * 32 + col)       = __nv_cvt_float2_to_fp8x2(make_float2(acc[nt][0] * sc, acc[nt][1] * sc), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<uint16_t*>(Yb + (g + 8) * 32 + col) = __nv_cvt_float2_to_fp8x2(make_float2(acc[nt][2] * sc, acc[nt][3] * sc), __NV_SATFINITE, __NV_E4M3);
      }
      __syncwarp();
      const int r = lane >> 1, c16 = (lane & 1) * 16;
      const int pos = posW + r;
      if (pos < n) {
        uint8_t* dst = (role == 0) ? Q8 : K8;
        *reinterpret_cast<uint4*>(dst + (rb * n + pos) * C + cBase + c16) =
            *reinterpret_cast<const uint4*>(Yb + r * 32 + c16);
      }
      __syncwarp();
    } else if (role == 2) {
      if (posW < NK) {
        const int p0 = vtPerm16(g), p1 = vtPerm16(g + 8);
        const bool ok0 = (posW + g) < n, ok1 = (posW + g + 8) < n;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
          const int col = nt * 8 + tig * 2;
          const uint16_t v0 = ok0 ? __nv_cvt_float2_to_fp8x2(make_float2(acc[nt][0] * alphaV, acc[nt][1] * alphaV), __NV_SATFINITE, __NV_E4M3) : 0u;
          const uint16_t v1 = ok1 ? __nv_cvt_float2_to_fp8x2(make_float2(acc[nt][2] * alphaV, acc[nt][3] * alphaV), __NV_SATFINITE, __NV_E4M3) : 0u;
          Yb[col * 16 + p0]       = (uint8_t)(v0 & 0xFFu);
          Yb[(col + 1) * 16 + p0] = (uint8_t)(v0 >> 8);
          Yb[col * 16 + p1]       = (uint8_t)(v1 & 0xFFu);
          Yb[(col + 1) * 16 + p1] = (uint8_t)(v1 >> 8);
        }
        __syncwarp();
        *reinterpret_cast<uint4*>(Vt8 + ((rb * C + cBase + lane) * (size_t)NK) + posW) =
            *reinterpret_cast<const uint4*>(Yb + lane * 16);
        __syncwarp();
      }
    } else {
#pragma unroll
      for (int nt = 0; nt < 4; ++nt) {
        const int col = nt * 8 + tig * 2;
        const float2 b2 = qb ? __ldg(reinterpret_cast<const float2*>(qb + 3 * C + cBase + col)) : make_float2(0.f, 0.f);
        Yb[g * 32 + col]           = sigmU8(acc[nt][0] * alphaG + b2.x);
        Yb[g * 32 + col + 1]       = sigmU8(acc[nt][1] * alphaG + b2.y);
        Yb[(g + 8) * 32 + col]     = sigmU8(acc[nt][2] * alphaG + b2.x);
        Yb[(g + 8) * 32 + col + 1] = sigmU8(acc[nt][3] * alphaG + b2.y);
      }
      __syncwarp();
      const int r = lane >> 1, c16 = (lane & 1) * 16;
      const int pos = posW + r;
      if (pos < n) {
        *reinterpret_cast<uint4*>(G8 + (rb * n + pos) * C + cBase + c16) =
            *reinterpret_cast<const uint4*>(Yb + r * 32 + c16);
      }
      __syncwarp();
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

bool tu_ready8() {
#if defined(CUDART_VERSION) && (CUDART_VERSION >= 12040) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1204)
  cudaFuncAttributes attr{};
  cudaError_t err = cudaFuncGetAttributes(&attr, msaQkvg8K<true>);
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (attr.ptxVersion != 89) return false;
  auto setAttr = [](auto k, int bytes) -> bool {
    cudaError_t e = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    if (e != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    return true;
  };
  return setAttr(outLn8K<0>, (int)OL8_SMEM) && setAttr(outLn8K<1>, (int)OL8_SMEM) &&
         setAttr(outLn8K<2>, (int)OL8_SMEM) && setAttr(msaQkvg8K<true>, (int)MQ8_SMEM) &&
         setAttr(msaQkvg8K<false>, (int)MQ8_SMEM);
#else
  return false;
#endif
}

void tu_outLn8(int transMode,
               const uint8_t* O8, const __nv_fp8_e4m3* Wout8, float alpha,
               const float* bias, __nv_bfloat16* msa,
               const float* lnS, const float* lnO, __nv_fp8_e4m3* xn8, float xnScale,
               int N, int L, size_t live, cudaStream_t stream) {
  const size_t rows = (size_t)N * L;
  const unsigned blocks = (unsigned)((rows + OL_R - 1) / OL_R);
  if (transMode == 1)      outLn8K<1><<<blocks, OL_NTH, OL8_SMEM, stream>>>(O8, Wout8, alpha, bias, msa, lnS, lnO, xn8, xnScale, N, L, live);
  else if (transMode == 2) outLn8K<2><<<blocks, OL_NTH, OL8_SMEM, stream>>>(O8, Wout8, alpha, bias, msa, lnS, lnO, xn8, xnScale, N, L, live);
  else                     outLn8K<0><<<blocks, OL_NTH, OL8_SMEM, stream>>>(O8, Wout8, alpha, bias, msa, lnS, lnO, xn8, xnScale, N, L, live);
}

void tu_msaQkvg8(bool fuseLn,
                 const __nv_bfloat16* msa, const __nv_fp8_e4m3* xn8,
                 const float* lnS, const float* lnO, float xnScale,
                 const __nv_fp8_e4m3* W8, const float* qkvgBias,
                 float alphaQ, float alphaK, float alphaV, float alphaG,
                 uint8_t* Q8, uint8_t* K8, uint8_t* Vt8, uint8_t* G8,
                 int batch, int n, int NK, cudaStream_t stream) {
  if (batch <= 0 || n <= 0 || NK <= 0) return;
  constexpr int C = 256;
  constexpr int MAX_GY = 65535;
  const unsigned gx = (unsigned)((NK + 127) / 128);
  const size_t rowStride = (size_t)n * C;
  const size_t vtStride  = (size_t)C * NK;
  for (int b0 = 0; b0 < batch; b0 += MAX_GY) {
    const int bc = (batch - b0 < MAX_GY) ? (batch - b0) : MAX_GY;
    const dim3 grid(gx, (unsigned)bc);
    const size_t off = (size_t)b0 * rowStride;
    const size_t vtOff = (size_t)b0 * vtStride;
    if (fuseLn) {
      msaQkvg8K<true><<<grid, 256, MQ8_SMEM, stream>>>(
          msa + off, nullptr, lnS, lnO, xnScale, W8, qkvgBias, alphaQ, alphaK, alphaV, alphaG,
          Q8 + off, K8 + off, Vt8 + vtOff, G8 + off, bc, n, NK);
    } else {
      msaQkvg8K<false><<<grid, 256, MQ8_SMEM, stream>>>(
          nullptr, xn8 + off, nullptr, nullptr, xnScale, W8, qkvgBias, alphaQ, alphaK, alphaV, alphaG,
          Q8 + off, K8 + off, Vt8 + vtOff, G8 + off, bc, n, NK);
    }
  }
}
#endif  // LF_AF2_ATTN89

}  // namespace msa8x
#endif  // LF_AF2_MSA_SM8X || LF_AF2_ATTN89
