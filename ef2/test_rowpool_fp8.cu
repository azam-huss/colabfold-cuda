// Parity, bit-exactness, end-to-end transition256 cache/FORGET_HOOKS, leak-free memcheck, and benchmark test
// for EF2 rowPoolK and GPU-side FP8 transition weight quantization (w8Cache / w1qCache).
// Build: nvcc -O2 -std=c++17 -arch=sm_<cc> --default-stream per-thread -I. ef2/test_rowpool_fp8.cu -lcublas -lcublasLt -o /tmp/test_ef2_rp_fp8
#include <cstdio>
#include <cmath>
#include <cstring>
#include <chrono>
#include <vector>
#include <random>
#include <algorithm>
#include "ef2/src/shim.cuh"
#include "ef2/src/trunk.cuh"
#include "ef2/src/atoms.cuh"
#include "ef2/src/msa.cuh"
#include "ef2/src/sampler.cuh"
#include "ef2/src/confidence.cuh"

// Reference pre-PR rowPoolK (serial thread-0 softmax + uncached C*T expf for T > 2048)
__global__ void rowPoolRefK(const float* __restrict__ z, const float* __restrict__ score, float* __restrict__ pooled, int T, int C) {
  int i = blockIdx.x;
  __shared__ float m, s;
  __shared__ float sw[2048];
  const float* sc = score + (size_t)i * T;
  if (threadIdx.x == 0) {
    float mx = -INFINITY;
    for (int j = 0; j < T; ++j) mx = fmaxf(mx, sc[j]);
    float sum = 0;
    for (int j = 0; j < T; ++j) sum += expf(sc[j] - mx);
    m = mx; s = sum;
  }
  __syncthreads();
  float mx = m, sum = s;
  if (T <= 2048) {
    for (int j = threadIdx.x; j < T; j += blockDim.x) sw[j] = expf(sc[j] - mx) / sum;
    __syncthreads();
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
      float acc = 0;
      const float* zr = z + (size_t)i * T * C + c;
      for (int j = 0; j < T; ++j) acc += sw[j] * zr[(size_t)j * C];
      pooled[(size_t)i * C + c] = acc;
    }
    return;
  }
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    float acc = 0;
    for (int j = 0; j < T; ++j) acc += expf(sc[j] - mx) / sum * z[((size_t)i * T + j) * C + c];
    pooled[(size_t)i * C + c] = acc;
  }
}

static std::vector<float> rowPoolCpuF64(const std::vector<float>& z, const std::vector<float>& sc, int rows, int T, int C) {
  std::vector<float> out((size_t)rows * C, 0.f);
  if (T <= 0) return out;
  for (int i = 0; i < rows; ++i) {
    double mx = -INFINITY;
    for (int j = 0; j < T; ++j) mx = std::fmax(mx, (double)sc[(size_t)i * T + j]);
    std::vector<double> w(T);
    double sum = 0.0;
    for (int j = 0; j < T; ++j) { w[j] = std::exp((double)sc[(size_t)i * T + j] - mx); sum += w[j]; }
    double inv = 1.0 / sum;
    for (int c = 0; c < C; ++c) {
      double acc = 0.0;
      for (int j = 0; j < T; ++j) acc += (w[j] * inv) * (double)z[((size_t)i * T + j) * C + c];
      out[(size_t)i * C + c] = (float)acc;
    }
  }
  return out;
}

static double relRmsVec(const std::vector<float>& a, const std::vector<float>& b, float& maxAbs, bool& allFin) {
  maxAbs = 0.f; allFin = true;
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || !std::isfinite(b[i])) allFin = false;
    double d = (double)a[i] - (double)b[i];
    maxAbs = fmaxf(maxAbs, (float)fabs(d));
    num += d * d;
    den += (double)a[i] * (double)a[i];
  }
  return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

static bool fp8BufEq(const __nv_fp8_e4m3* a, const __nv_fp8_e4m3* b, size_t n, bool allowSignedNan) {
  if (!allowSignedNan) return memcmp(a, b, n) == 0;
  for (size_t i = 0; i < n; ++i) {
    unsigned char x = a[i].__x, y = b[i].__x;
    if (x == y) continue;
    if (((x & 0x7fu) == 0x7fu) && ((y & 0x7fu) == 0x7fu)) continue;  // both E4M3 NaN (0x7f / 0xff)
    return false;
  }
  return true;
}

template <class Fn>
static float timeMs(Fn fn, int warmup, int iters) {
  for (int i = 0; i < warmup; ++i) fn();
  CK(cudaGetLastError());
  CK(cudaStreamSynchronize(STREAM));
  cudaEvent_t t0, t1;
  CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
  CK(cudaEventRecord(t0, STREAM));
  for (int i = 0; i < iters; ++i) fn();
  CK(cudaGetLastError());
  CK(cudaEventRecord(t1, STREAM));
  CK(cudaEventSynchronize(t1));
  float ms = 0.f;
  CK(cudaEventElapsedTime(&ms, t0, t1));
  CK(cudaEventDestroy(t0)); CK(cudaEventDestroy(t1));
  return ms / (float)iters;
}

int main() {
  CB(cublasCreate(&H));
  CB(cublasSetStream(H, STREAM));
  bool ok = true;
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-2.f, 2.f);
  printf("GPU cc=%d.%d fp8Tensor=%d\n", ccOf() / 10, ccOf() % 10, fp8Tensor() ? 1 : 0);

  // 1. rowPoolK parity (against FP64 ground truth + pre-PR ref), edge cases, blockDim variations, & RTX 4090 speedup
  {
    struct Case { int rows; int T; int C; int bdim; float scoreBias; bool bench; };
    Case cases[] = {
      {16,    0, 256, 256,    0.f, false},
      {16,    1, 256, 256,    0.f, false},
      {16,   17, 128,  64, -500.f, false},  // blockDim=64, C > blockDim
      {32,  256, 384, 256,  500.f, false},  // T <= 2048, C > blockDim
      {32,  512, 256, 128,    0.f, false},  // blockDim=128
      {32,  512, 256, 512,    0.f, false},  // blockDim=512
      {64, 2048, 256, 256,    0.f, true},
      {32, 2049, 128, 256,    0.f, false},  // T > 2048, C < blockDim (inactive tid >= C in tiled loop)
      {32, 2049, 256, 256,    0.f, false},  // T > 2048, C == blockDim
      {32, 2500, 384, 256,    0.f, false},  // T > 2048, C > blockDim multi-pass
      {64, 4096, 256, 256,    0.f, true},
    };
    for (const auto& tc : cases) {
      const size_t zN = std::max<size_t>(1, (size_t)tc.rows * tc.T * tc.C);
      const size_t sN = std::max<size_t>(1, (size_t)tc.rows * tc.T);
      const size_t pN = (size_t)tc.rows * tc.C;
      std::vector<float> hZ(zN), hS(sN);
      for (auto& v : hZ) v = dist(rng);
      for (auto& v : hS) v = dist(rng) * 3.f + tc.scoreBias;
      float* dZ = upload(hZ.data(), zN);
      float* dS = upload(hS.data(), sN);
      float* dRef = dalloc(pN);
      float* dOpt = dalloc(pN);
      CK(cudaMemsetAsync(dRef, 0x5A, pN * 4, STREAM));
      CK(cudaMemsetAsync(dOpt, 0x5A, pN * 4, STREAM));
      if (tc.T > 0) rowPoolRefK<<<tc.rows, tc.bdim, 0, STREAM>>>(dZ, dS, dRef, tc.T, tc.C);
      else CK(cudaMemsetAsync(dRef, 0, pN * 4, STREAM));
      CK(cudaGetLastError());
      rowPoolK<<<tc.rows, tc.bdim, 0, STREAM>>>(dZ, dS, dOpt, tc.T, tc.C);
      CK(cudaGetLastError());
      CK(cudaStreamSynchronize(STREAM));
      auto refF32 = download(dRef, pN);
      auto optF32 = download(dOpt, pN);
      auto refF64 = rowPoolCpuF64(hZ, hS, tc.rows, tc.T, tc.C);
      float mx64 = 0.f, mx32 = 0.f, mxRef64 = 0.f; bool fin64 = true, fin32 = true, finRef64 = true;
      double r64 = relRmsVec(refF64, optF32, mx64, fin64);
      double rRef64 = relRmsVec(refF64, refF32, mxRef64, finRef64);
      double r32 = relRmsVec(refF32, optF32, mx32, fin32);
      bool pass = fin64 && fin32 && finRef64 && r64 < 2e-6 && r32 < 2e-6 && r64 <= std::max(rRef64 * 2.0, 1e-6);
      if (tc.bench) {
        float tOld = timeMs([&] { rowPoolRefK<<<tc.rows, tc.bdim, 0, STREAM>>>(dZ, dS, dRef, tc.T, tc.C); }, 3, 20);
        float tNew = timeMs([&] { rowPoolK<<<tc.rows, tc.bdim, 0, STREAM>>>(dZ, dS, dOpt, tc.T, tc.C); }, 3, 20);
        printf("rowPoolK R=%-2d T=%-4d C=%-3d b=%-3d r64=%.2e r32=%.2e ok=%d  %.3f -> %.3f ms (%.2fx)\n",
               tc.rows, tc.T, tc.C, tc.bdim, r64, r32, pass ? 1 : 0, tOld, tNew, tOld / tNew);
      } else {
        printf("rowPoolK R=%-2d T=%-4d C=%-3d b=%-3d r64=%.2e r32=%.2e ok=%d\n",
               tc.rows, tc.T, tc.C, tc.bdim, r64, r32, pass ? 1 : 0);
      }
      ok &= pass;
      CK(cudaFree(dZ)); CK(cudaFree(dS)); CK(cudaFree(dRef)); CK(cudaFree(dOpt));
    }

    // Special score semantics: partial -INFINITY, all -INFINITY, and NaN
    {
      const int rows = 3, T = 64, C = 128;
      std::vector<float> hZ((size_t)rows * T * C), hS((size_t)rows * T);
      for (auto& v : hZ) v = dist(rng);
      for (int j = 0; j < T; ++j) {
        hS[0 * T + j] = (j % 3 == 0) ? -INFINITY : dist(rng);  // partial -Inf
        hS[1 * T + j] = -INFINITY;                             // all -Inf -> NaN
        hS[2 * T + j] = (j == 7) ? NAN : dist(rng);            // NaN -> NaN
      }
      float *dZ = upload(hZ.data(), hZ.size()), *dS = upload(hS.data(), hS.size());
      float *dRef = dalloc((size_t)rows * C), *dOpt = dalloc((size_t)rows * C);
      rowPoolRefK<<<rows, 256, 0, STREAM>>>(dZ, dS, dRef, T, C);
      rowPoolK<<<rows, 256, 0, STREAM>>>(dZ, dS, dOpt, T, C);
      CK(cudaGetLastError());
      CK(cudaStreamSynchronize(STREAM));
      auto r = download(dRef, (size_t)rows * C), o = download(dOpt, (size_t)rows * C);
      bool spOk = true;
      for (int c = 0; c < C; ++c) {
        if (!std::isfinite(o[c]) || fabs(r[c] - o[c]) > 1e-5f) spOk = false;
        if (std::isnan(r[C + c]) != std::isnan(o[C + c])) spOk = false;
        if (std::isnan(r[2 * C + c]) != std::isnan(o[2 * C + c])) spOk = false;
      }
      printf("rowPoolK special(-Inf/NaN)   ok=%d\n", spOk ? 1 : 0);
      ok &= spOk;
      CK(cudaFree(dZ)); CK(cudaFree(dS)); CK(cudaFree(dRef)); CK(cudaFree(dOpt));
    }
  }

  // 2. GPU FP8 weight quantization kernels bit-exactness vs CPU across edge cases + 48-block cold speedup
  {
    using F8 = __nv_fp8_e4m3;
    enum Mode { NORMAL = 0, ZERO, NEG_ZERO, ALL_NEG, MIX_NAN, ALL_NAN, MIX_INF };
    struct QCase { int I; int C; int off; int gridCap; int bdim; Mode mode; const char* tag; };
    QCase w8Cases[] = {
      {1024, 256, 0, 1024, 256, NORMAL,   "w8 prod 1024x256"},
      {  64,  64, 1, 1024, 256, NORMAL,   "w8 div4+misalign"},
      {  33,  19, 1, 1024, 256, NORMAL,   "w8 odd+misalign"},
      {1024, 256, 0,    4, 256, NORMAL,   "w8 grid-stride>1"},
      { 128,  64, 0, 1024,  64, NORMAL,   "w8 bdim=64"},
      { 128,  64, 0, 1024, 512, NORMAL,   "w8 bdim=512"},
      {  64,  64, 0, 1024, 256, ZERO,     "w8 all-zero"},
      {  64,  64, 0, 1024, 256, NEG_ZERO, "w8 neg-zero"},
      {  64,  64, 0, 1024, 256, ALL_NEG,  "w8 all-negative"},
      { 128,  64, 0, 1024, 256, MIX_NAN,  "w8 mixed NaN"},
      {  64,  64, 0, 1024, 256, ALL_NAN,  "w8 all-NaN"},
      {  64,  64, 0, 1024, 256, MIX_INF,  "w8 +/-Inf"},
    };
    for (const auto& tc : w8Cases) {
      const size_t n = (size_t)tc.I * tc.C;
      std::vector<float> hW2(n + tc.off, 0.f);
      for (size_t i = 0; i < n; ++i) {
        float v = dist(rng) * 0.05f;
        if (tc.mode == ZERO) v = 0.f;
        else if (tc.mode == NEG_ZERO) v = -0.f;
        else if (tc.mode == ALL_NEG) v = -fabsf(v) - 1e-4f;
        else if (tc.mode == ALL_NAN) v = NAN;
        hW2[tc.off + i] = v;
      }
      if (tc.mode == MIX_NAN) hW2[tc.off + 7] = NAN;
      if (tc.mode == MIX_INF) { hW2[tc.off + 3] = INFINITY; hW2[tc.off + 11] = -INFINITY; }
      float amaxRef = 0.f;
      for (size_t i = 0; i < n; ++i) amaxRef = std::max(amaxRef, std::fabs(hW2[tc.off + i]));
      const float scRef = amaxRef > 0.f ? 448.f / amaxRef : 1.f;
      std::vector<F8> tRef(n);
      for (int i = 0; i < tc.I; ++i)
        for (int c = 0; c < tc.C; ++c)
          tRef[(size_t)c * tc.I + i] = F8(hW2[tc.off + (size_t)i * tc.C + c] * scRef);

      float* dW2Base = upload(hW2.data(), hW2.size());
      const float* dW2 = dW2Base + tc.off;
      unsigned* dAmax = dallocT<unsigned>(1);
      F8* dT = dallocT<F8>(n);
      CK(cudaMemsetAsync(dAmax, 0, 4, STREAM));
      const size_t nt = ((n & 3) == 0 && (((uintptr_t)dW2 & 15) == 0)) ? (n >> 2) : n;
      const unsigned grid = std::max(1u, std::min<unsigned>((unsigned)((nt + tc.bdim - 1) / tc.bdim), (unsigned)tc.gridCap));
      ef2AbsMaxF32K<<<grid, tc.bdim, 0, STREAM>>>(dW2, n, dAmax);
      CK(cudaGetLastError());
      unsigned hBits = 0;
      CK(cudaMemcpyAsync(&hBits, dAmax, 4, cudaMemcpyDeviceToHost, STREAM));
      CK(cudaStreamSynchronize(STREAM));
      float amaxGpu = 0.f; memcpy(&amaxGpu, &hBits, 4);
      const float scGpu = amaxGpu > 0.f ? 448.f / amaxGpu : 1.f;
      ef2QuantTransposeF32ToF8K<<<dim3((unsigned)((tc.C + 31) / 32), (unsigned)((tc.I + 31) / 32)), dim3(32, 8), 0, STREAM>>>(
          dW2, dT, tc.I, tc.C, scGpu);
      CK(cudaGetLastError());
      CK(cudaStreamSynchronize(STREAM));
      std::vector<F8> tGpu(n);
      CK(cudaMemcpy(tGpu.data(), dT, n, cudaMemcpyDeviceToHost));
      bool exact = (amaxGpu == amaxRef) && (scGpu == scRef) && fp8BufEq(tGpu.data(), tRef.data(), n, tc.mode == MIX_INF);
      printf("%-24s     bitExact=%d\n", tc.tag, exact ? 1 : 0);
      ok &= exact;
      CK(cudaFree(dW2Base)); CK(cudaFree(dAmax)); CK(cudaFree(dT));
    }

    QCase w1Cases[] = {
      {1024, 256, 0, 1024, 256, NORMAL,   "w1q prod 256x2048"},
      {  64,  64, 1, 1024, 256, NORMAL,   "w1q div8+misalign"},
      {  96, 131, 1, 1024, 256, NORMAL,   "w1q oddC+misalign"},
      {1024, 256, 0,    4, 256, NORMAL,   "w1q grid-stride>1"},
      {  64,  64, 0, 1024,  64, NORMAL,   "w1q bdim=64"},
      {  64,  64, 0, 1024, 512, NORMAL,   "w1q bdim=512"},
      {  64,  64, 0, 1024, 256, ZERO,     "w1q all-zero"},
      {  64,  64, 0, 1024, 256, NEG_ZERO, "w1q neg-zero"},
      {  64,  64, 0, 1024, 256, ALL_NEG,  "w1q all-negative"},
      {  64,  64, 0, 1024, 256, MIX_NAN,  "w1q mixed NaN"},
      {  64,  64, 0, 1024, 256, ALL_NAN,  "w1q all-NaN"},
      {  64,  64, 0, 1024, 256, MIX_INF,  "w1q +/-Inf"},
    };
    for (const auto& tc : w1Cases) {
      const size_t n = (size_t)tc.C * 2 * tc.I;
      std::vector<half> hW1(n + tc.off, __float2half(0.f));
      for (size_t i = 0; i < n; ++i) {
        float v = dist(rng) * 0.05f;
        if (tc.mode == ZERO) v = 0.f;
        else if (tc.mode == NEG_ZERO) v = -0.f;
        else if (tc.mode == ALL_NEG) v = -fabsf(v) - 1e-3f;
        else if (tc.mode == ALL_NAN) v = NAN;
        hW1[tc.off + i] = __float2half(v);
      }
      if (tc.mode == MIX_NAN) hW1[tc.off + 11] = __float2half(NAN);
      if (tc.mode == MIX_INF) { hW1[tc.off + 5] = __float2half(INFINITY); hW1[tc.off + 19] = __float2half(-INFINITY); }
      float amaxRef = 0.f;
      for (size_t i = 0; i < n; ++i) amaxRef = std::max(amaxRef, std::fabs(__half2float(hW1[tc.off + i])));
      const float scRef = amaxRef > 0.f ? 448.f / amaxRef : 1.f;
      std::vector<F8> qRef(n);
      for (int j = 0; j < tc.I / tf8::NC; ++j)
        for (int h = 0; h < 2; ++h)
          for (int nn = 0; nn < tf8::NC; ++nn)
            for (int k = 0; k < tc.C; ++k)
              qRef[(((size_t)j * 2 + h) * tf8::NC + nn) * tc.C + k] =
                  F8(__half2float(hW1[tc.off + (size_t)k * 2 * tc.I + (size_t)h * tc.I + (size_t)j * tf8::NC + nn]) * scRef);

      half* dW1Base = upload(hW1.data(), hW1.size());
      const half* dW1 = dW1Base + tc.off;
      unsigned* dAmax = dallocT<unsigned>(1);
      F8* dQ = dallocT<F8>(n);
      CK(cudaMemsetAsync(dAmax, 0, 4, STREAM));
      const size_t nt = ((n & 7) == 0 && (((uintptr_t)dW1 & 15) == 0)) ? (n >> 3) : n;
      const unsigned grid = std::max(1u, std::min<unsigned>((unsigned)((nt + tc.bdim - 1) / tc.bdim), (unsigned)tc.gridCap));
      ef2AbsMaxHalfK<<<grid, tc.bdim, 0, STREAM>>>(dW1, n, dAmax);
      CK(cudaGetLastError());
      unsigned hBits = 0;
      CK(cudaMemcpyAsync(&hBits, dAmax, 4, cudaMemcpyDeviceToHost, STREAM));
      CK(cudaStreamSynchronize(STREAM));
      float amaxGpu = 0.f; memcpy(&amaxGpu, &hBits, 4);
      const float scGpu = amaxGpu > 0.f ? 448.f / amaxGpu : 1.f;
      ef2QuantPackW1ToF8K<<<dim3((unsigned)((tc.I / tf8::NC) * 2), (unsigned)((tc.C + 31) / 32)), dim3(32, 8), 0, STREAM>>>(
          dW1, dQ, tc.C, tc.I, scGpu);
      CK(cudaGetLastError());
      CK(cudaStreamSynchronize(STREAM));
      std::vector<F8> qGpu(n);
      CK(cudaMemcpy(qGpu.data(), dQ, n, cudaMemcpyDeviceToHost));
      bool exact = (amaxGpu == amaxRef) && (scGpu == scRef) && fp8BufEq(qGpu.data(), qRef.data(), n, tc.mode == MIX_INF);
      printf("%-24s     bitExact=%d\n", tc.tag, exact ? 1 : 0);
      ok &= exact;
      CK(cudaFree(dW1Base)); CK(cudaFree(dAmax)); CK(cudaFree(dQ));
    }

    // 3. End-to-end transition256 host integration test (PAIR16=true -> mid && fp8Tensor() on RTX 4090):
    // verifies cold cache miss (w8Cache + w1qCache + ftr.wamax + wpool<F8>), warm cache hit,
    // FORGET_HOOKS clear + re-quantization, and parity against exact FP32 reference!
    if (fp8Tensor()) {
      const int C = 256, I = 1024;
      const size_t P = 512;
      const std::string Tn = "test/b0/pairTransition/";
      const size_t lnN = C, w1N = (size_t)C * 2 * I, w2N = (size_t)I * C;
      std::vector<float> hW(lnN * 2 + w1N + w2N);
      size_t offS = 0, offO = lnN, offW1 = 2 * lnN, offW2 = 2 * lnN + w1N;
      for (size_t i = 0; i < lnN; ++i) { hW[offS + i] = 0.8f + 0.2f * dist(rng); hW[offO + i] = 0.05f * dist(rng); }
      for (size_t i = 0; i < w1N; ++i) hW[offW1 + i] = 0.04f * dist(rng);
      for (size_t i = 0; i < w2N; ++i) hW[offW2 + i] = 0.04f * dist(rng);
      Segment seg{};
      seg.deviceBytes = hW.size() * sizeof(float);
      seg.device = upload(hW.data(), hW.size());
      const int segId = (int)M.segs.size();
      M.segs.push_back(std::move(seg));
      M.index["f/" + Tn + "inputLayerNormScale"]  = Entry{'t', offS,  lnN, 0.0, segId, offS,  -1};
      M.index["f/" + Tn + "inputLayerNormOffset"] = Entry{'t', offO,  lnN, 0.0, segId, offO,  -1};
      M.index["f/" + Tn + "transition1"]          = Entry{'t', offW1, w1N, 0.0, segId, offW1, -1};
      M.index["f/" + Tn + "transition2"]          = Entry{'t', offW2, w2N, 0.0, segId, offW2, -1};
      M.index["f/" + Tn + "transition2#0"]        = Entry{'m', 0, 0, (double)I, segId, 0, -1};

      std::vector<float> hInF32(P * C);
      std::vector<__nv_bfloat16> hInBf(P * C);
      for (size_t i = 0; i < P * C; ++i) {
        hInBf[i] = __float2bfloat16(dist(rng) * 0.5f);
        hInF32[i] = __bfloat162float(hInBf[i]);
      }
      // Exact FP32 reference transition (PAIR16=false)
      float* dRef = upload(hInF32.data(), P * C);
      PAIR16 = false;
      {
        float* xn = dalloc(P * C);
        float* h12 = dalloc(P * 2 * I);
        float* g = dalloc(P * I);
        layerNorm(dRef, xn, P, C, F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"));
        gemm(xn, F(Tn + "transition1"), h12, P, C, 2 * I);
        swigluK<float><<<blocks(P * (I >> 2)), 256, 0, STREAM>>>(h12, g, P, I);
        gemm(g, F(Tn + "transition2"), dRef, P, I, C, 1.f);
        CK(cudaStreamSynchronize(STREAM));
        CK(cudaFree(xn)); CK(cudaFree(h12)); CK(cudaFree(g));
      }
      auto refOut = download(dRef, P * C);
      CK(cudaFree(dRef));

      auto runTransBf16 = [&]() {
        __nv_bfloat16* dP = upload(hInBf.data(), P * C);
        PAIR16 = true;
        transition256(reinterpret_cast<float*>(dP), P, C, Tn);
        PAIR16 = false;
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(STREAM));
        std::vector<__nv_bfloat16> hOut(P * C);
        CK(cudaMemcpy(hOut.data(), dP, P * C * 2, cudaMemcpyDeviceToHost));
        CK(cudaFree(dP));
        return hOut;
      };
      auto coldOut = runTransBf16();     // cold cache miss: GPU amax + quant
      auto warmOut = runTransBf16();     // warm cache hit
      forgetDerivedWeights();
      releaseScratch({ "ftr." });
      auto requantOut = runTransBf16();  // post-FORGET_HOOKS re-quantization

      bool coldWarmEq = (memcmp(coldOut.data(), warmOut.data(), P * C * 2) == 0);
      bool coldRequantEq = (memcmp(coldOut.data(), requantOut.data(), P * C * 2) == 0);
      std::vector<float> coldF32(P * C);
      for (size_t i = 0; i < P * C; ++i) coldF32[i] = __bfloat162float(coldOut[i]);
      float mx = 0.f; bool fin = true;
      double rrms = relRmsVec(refOut, coldF32, mx, fin);
      bool tOk = fin && coldWarmEq && coldRequantEq && rrms < 5e-2;
      printf("transition256 e2e FP8        rrms=%.3e warmEq=%d reqEq=%d ok=%d\n",
             rrms, coldWarmEq ? 1 : 0, coldRequantEq ? 1 : 0, tOk ? 1 : 0);
      ok &= tOk;

      forgetDerivedWeights();
      releaseScratch();
      for (auto& s : M.segs) { if (s.device) { CK(lfFree(s.device)); s.device = nullptr; } }
      M.segs.clear(); M.index.clear(); WF.clear(); WH.clear();
    }

    // 4. 48-block cold quantization timing benchmark (CPU D2H/quant/H2D vs GPU batched amax+quant)
    const int I = 1024, C = 256;
    const size_t n2 = (size_t)I * C, n1 = (size_t)C * 2 * I;
    std::vector<float> hW2(n2); for (auto& v : hW2) v = dist(rng) * 0.05f;
    std::vector<half> hW1(n1); for (auto& v : hW1) v = __float2half(dist(rng) * 0.05f);
    float* dW2 = upload(hW2.data(), n2);
    half* dW1 = upload(hW1.data(), n1);
    F8* dT = dallocT<F8>(n2);
    F8* dQ = dallocT<F8>(n1);
    unsigned* dAmax = dallocT<unsigned>(2);

    auto runCpu48 = [&] {
      for (int blk = 0; blk < 48; ++blk) {
        std::vector<float> w2(n2);
        CK(cudaMemcpy(w2.data(), dW2, n2 * 4, cudaMemcpyDeviceToHost));
        float amax2 = 0.f; for (float v : w2) amax2 = std::max(amax2, std::fabs(v));
        float sc2 = amax2 > 0.f ? 448.f / amax2 : 1.f;
        std::vector<F8> t(n2);
        for (int i = 0; i < I; ++i) for (int c = 0; c < C; ++c) t[(size_t)c * I + i] = F8(w2[(size_t)i * C + c] * sc2);
        CK(cudaMemcpy(dT, t.data(), n2, cudaMemcpyHostToDevice));

        std::vector<half> w1h(n1);
        CK(cudaMemcpy(w1h.data(), dW1, n1 * 2, cudaMemcpyDeviceToHost));
        float amax1 = 0.f; for (half v : w1h) amax1 = std::max(amax1, std::fabs(__half2float(v)));
        float sc1 = amax1 > 0.f ? 448.f / amax1 : 1.f;
        std::vector<F8> q(n1);
        for (int j = 0; j < I / tf8::NC; ++j)
          for (int h = 0; h < 2; ++h)
            for (int nn = 0; nn < tf8::NC; ++nn)
              for (int k = 0; k < C; ++k)
                q[(((size_t)j * 2 + h) * tf8::NC + nn) * C + k] =
                    F8(__half2float(w1h[(size_t)k * 2 * I + (size_t)h * I + (size_t)j * tf8::NC + nn]) * sc1);
        CK(cudaMemcpy(dQ, q.data(), n1, cudaMemcpyHostToDevice));
      }
    };
    auto runGpu48 = [&] {
      for (int blk = 0; blk < 48; ++blk) {
        CK(cudaMemsetAsync(dAmax, 0, 2 * sizeof(unsigned), STREAM));
        ef2AbsMaxF32K<<<std::min<unsigned>(blocks(n2 >> 2), 1024u), 256, 0, STREAM>>>(dW2, n2, dAmax);
        ef2AbsMaxHalfK<<<std::min<unsigned>(blocks(n1 >> 3), 1024u), 256, 0, STREAM>>>(dW1, n1, dAmax + 1);
        unsigned hBits[2] = {0, 0};
        CK(cudaMemcpyAsync(hBits, dAmax, 2 * sizeof(unsigned), cudaMemcpyDeviceToHost, STREAM));
        CK(cudaStreamSynchronize(STREAM));
        float amax2 = 0.f, amax1 = 0.f;
        memcpy(&amax2, &hBits[0], 4); memcpy(&amax1, &hBits[1], 4);
        float sc2 = amax2 > 0.f ? 448.f / amax2 : 1.f;
        float sc1 = amax1 > 0.f ? 448.f / amax1 : 1.f;
        ef2QuantTransposeF32ToF8K<<<dim3((unsigned)((C + 31) / 32), (unsigned)((I + 31) / 32)), dim3(32, 8), 0, STREAM>>>(
            dW2, dT, I, C, sc2);
        ef2QuantPackW1ToF8K<<<dim3((unsigned)((I / tf8::NC) * 2), (unsigned)((C + 31) / 32)), dim3(32, 8), 0, STREAM>>>(
            dW1, dQ, C, I, sc1);
      }
      CK(cudaGetLastError());
      CK(cudaStreamSynchronize(STREAM));
    };
    runCpu48();
    runGpu48();
    auto t0 = std::chrono::steady_clock::now();
    runCpu48();
    double cpuMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    auto t1 = std::chrono::steady_clock::now();
    runGpu48();
    double gpuMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
    printf("48-block cold FP8 quant      %.2f -> %.2f ms (%.1fx)\n", cpuMs, gpuMs, cpuMs / gpuMs);
    CK(cudaFree(dW2)); CK(cudaFree(dW1)); CK(cudaFree(dT)); CK(cudaFree(dQ)); CK(cudaFree(dAmax));
  }

  releaseScratch();
  trimPool();
  CB(cublasDestroy(H));
  printf("ALL_TESTS_OK=%d\n", ok ? 1 : 0);
  return ok ? 0 : 1;
}
