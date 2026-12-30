// Parity, leak-free memcheck, and benchmark test for PLM ESM3 BF16/FlashAttention/geometry/nearestCode.
// Build: nvcc -O2 -std=c++17 -arch=sm_<cc> --default-stream per-thread -I. plm/test_esm3_fast.cu -lcublas -lcublasLt -o /tmp/test_esm3_fast
#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>
#include "plm/esm3_encoder.cuh"

static double relRmsVec(const std::vector<float>& a, const std::vector<float>& b, float& maxAbs, bool& allFin) {
  maxAbs = 0.f;
  allFin = true;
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

static std::vector<float> downloadBf16AsFloat(const __nv_bfloat16* d, size_t n) {
  std::vector<__nv_bfloat16> h(n);
  CK(cudaMemcpy(h.data(), d, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i) out[i] = __bfloat162float(h[i]);
  return out;
}

static std::vector<int> downloadInt(const int* d, size_t n) {
  std::vector<int> h(n);
  CK(cudaMemcpy(h.data(), d, n * sizeof(int), cudaMemcpyDeviceToHost));
  return h;
}

// Reference old nearestCode (unoptimized, reads z from global memory every iteration)
__global__ void nearestCodeRefK(const float* z, const float* book, int* ids) {
  __shared__ float errors[256];
  __shared__ int best[256];
  int tx = threadIdx.x;
  float err = INFINITY;
  int id = 0;
  for (int i = tx; i < 4096; i += blockDim.x) {
    float sum = 0.f;
    for (int d = 0; d < 128; ++d) {
      float diff = z[(size_t)blockIdx.x * 128 + d] - book[(size_t)i * 128 + d];
      sum += diff * diff;
    }
    if (sum < err) { err = sum; id = i; }
  }
  errors[tx] = err;
  best[tx] = id;
  __syncthreads();
  for (int offset = 128; offset; offset /= 2) {
    if (tx < offset) {
      int other = tx + offset;
      if (errors[other] < errors[tx] || (errors[other] == errors[tx] && best[other] < best[tx])) {
        errors[tx] = errors[other];
        best[tx] = best[other];
      }
    }
    __syncthreads();
  }
  if (!tx) ids[blockIdx.x] = best[0];
}

// Reference pre-PR BF16 esmcBlock (FP32 LN + toBf16 + unfused QK norm/RoPE + SGEMM attention + FP32 SwiGLU + toBf16)
static void esmcBlockBf16Baseline(const Esmc& e, float* x, const int* seq, int layer) {
  std::string B = "blocks/" + std::to_string(layer) + "/";
  size_t R = e.rows; int C = e.model;
  float* qkv = scratch<float>("ref.qkv", R * 3 * C);
  float* xn = scratch<float>("ref.xn", R * C);
  layerNorm<float>(x, xn, R, C, Cw(B + "attn_norm/scale"), Cw(B + "attn_norm/offset"));
  towerGemm(xn, B + "qkv/weights", qkv, R, C, 3 * C, 0.f, 1.f, true);
  float* q = scratch<float>("ref.q", R * C);
  float* k = scratch<float>("ref.k", R * C);
  layerNorm(qkv, q, R, C, Cw(B + "q_norm/scale"), nullptr, 1e-5f, 3 * C, C);
  layerNorm(qkv + C, k, R, C, Cw(B + "k_norm/scale"), nullptr, 1e-5f, 3 * C, C);
  ropeK<<<blocks((size_t)R * e.heads * 32), 256, 0, STREAM>>>(q, (int)R, e.heads, C);
  ropeK<<<blocks((size_t)R * e.heads * 32), 256, 0, STREAM>>>(k, (int)R, e.heads, C);
  float* ctx = scratch<float>("ref.ctx", R * C);
  float* S = scratch<float>("ref.scores", (size_t)e.heads * R * R);
  const float one = 1.f, zero = 0.f;
  CB(cublasSgemmStridedBatched(H, CUBLAS_OP_T, CUBLAS_OP_N, (int)R, (int)R, 64, &one, k, C, 64, q, C, 64, &zero,
                               S, (int)R, (long long)R * R, e.heads));
  softmaxSeq(S, seq, (int)R, (int)(e.heads * R), 0.125f);
  CB(cublasSgemmStridedBatched(H, CUBLAS_OP_N, CUBLAS_OP_N, 64, (int)R, (int)R, &one, qkv + 2 * C, 3 * C, 64, S,
                               (int)R, (long long)R * R, &zero, ctx, C, 64, e.heads));
  towerGemm(ctx, B + "attn_out/weights", x, R, C, C, 1.f, 1.f / e.residualScale, true);
  float* h = scratch<float>("ref.h", R * 2 * e.ffn);
  float* g = scratch<float>("ref.g", R * e.ffn);
  layerNorm<float>(x, xn, R, C, Cw(B + "ffn_norm/scale"), Cw(B + "ffn_norm/offset"));
  towerGemm(xn, B + "fc1/weights", h, R, C, 2 * e.ffn, 0.f, 1.f, true);
  swigluK<float><<<blocks((e.ffn & 3) == 0 ? R * (size_t)(e.ffn >> 2) : R * e.ffn), 256, 0, STREAM>>>(h, g, R, e.ffn);
  towerGemm(g, B + "fc2/weights", x, R, e.ffn, C, 1.f, 1.f / e.residualScale, true);
}

template <class Fn>
static float timeMs(Fn fn, int warmup, int iters) {
  for (int i = 0; i < warmup; ++i) fn();
  CK(cudaStreamSynchronize(STREAM));
  cudaEvent_t t0, t1;
  CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
  CK(cudaEventRecord(t0, STREAM));
  for (int i = 0; i < iters; ++i) fn();
  CK(cudaEventRecord(t1, STREAM));
  CK(cudaEventSynchronize(t1));
  float ms = 0.f;
  CK(cudaEventElapsedTime(&ms, t0, t1));
  CK(cudaEventDestroy(t0)); CK(cudaEventDestroy(t1));
  return ms / (float)iters;
}

static void makeOrthoRot(float rot[9], float a, float b, float c) {
  float ca = cosf(a), sa = sinf(a), cb = cosf(b), sb = sinf(b), cc = cosf(c), sc = sinf(c);
  rot[0] = ca * cb; rot[1] = ca * sb * sc - sa * cc; rot[2] = ca * sb * cc + sa * sc;
  rot[3] = sa * cb; rot[4] = sa * sb * sc + ca * cc; rot[5] = sa * sb * cc - ca * sc;
  rot[6] = -sb;     rot[7] = cb * sc;                rot[8] = cb * cc;
}

int main() {
  CB(cublasCreate(&H));
  CB(cublasSetStream(H, STREAM));
  void* ws = nullptr;
  CK(devMalloc(&ws, (size_t)64 << 20));
  CB(cublasSetWorkspace(H, ws, (size_t)64 << 20));
  bool ok = true;
  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);

  printf("GPU cc=%d.%d bf16Kernels=%d esmcFlash2R=%d\n",
         ccMajor(), ccOf() % 10, bf16Kernels() ? 1 : 0, esmcFlash2R() ? 1 : 0);

  // 1. layerNorm<__nv_bfloat16>: reg-exact (128), reg-nonexact (300), wide V=3 (1536, with & without offset, misaligned),
  // wide V=5 (2560), generic (1700), plus layerNormDual<__nv_bfloat16> (960, 1536, 2560)
  for (int C : {128, 300, 1536, 2560, 1700}) {
    for (int mode = 0; mode < (C == 1536 ? 3 : 1); ++mode) {
      const bool noOffset = (mode == 1);
      const bool misalignY = (mode == 2);
      const int R = 64;
      std::vector<float> hX((size_t)R * C), hSc(C), hOf(C);
      for (auto& v : hX) v = dist(rng);
      for (auto& v : hSc) v = 0.5f + dist(rng) * 0.5f;
      for (auto& v : hOf) v = dist(rng) * 0.25f;
      float *dX = upload(hX.data(), hX.size()), *dSc = upload(hSc.data(), C), *dOf = upload(hOf.data(), C);
      float* dRef = dalloc((size_t)R * C);
      __nv_bfloat16* dBf = dallocT<__nv_bfloat16>((size_t)R * C + 4);
      __nv_bfloat16* dOut = misalignY ? (dBf + 1) : dBf;
      layerNorm<float>(dX, dRef, R, C, dSc, noOffset ? nullptr : dOf);
      layerNorm<__nv_bfloat16>(dX, dOut, R, C, dSc, noOffset ? nullptr : dOf);
      CK(cudaStreamSynchronize(STREAM));
      auto ref = download(dRef, (size_t)R * C);
      auto got = downloadBf16AsFloat(dOut, (size_t)R * C);
      float mx = 0.f; bool fin = true;
      double rrms = relRmsVec(ref, got, mx, fin);
      bool pass = fin && rrms < 3e-3;
      printf("layerNorm<bf16> C=%-4d m=%d   rrms=%.3e max=%.3e ok=%d\n", C, mode, rrms, mx, pass ? 1 : 0);
      ok &= pass;
      CK(cudaFree(dX)); CK(cudaFree(dSc)); CK(cudaFree(dOf)); CK(cudaFree(dRef)); CK(cudaFree(dBf));
    }
  }
  for (int C : {960, 1536, 2560}) {
    const int R = 32;
    std::vector<float> hX((size_t)R * C), hS1(C), hO1(C), hS2(C), hO2(C);
    for (auto& v : hX) v = dist(rng);
    for (auto& v : hS1) v = 0.5f + dist(rng) * 0.5f;
    for (auto& v : hO1) v = dist(rng) * 0.2f;
    for (auto& v : hS2) v = 0.5f + dist(rng) * 0.5f;
    for (auto& v : hO2) v = dist(rng) * 0.2f;
    float *dX = upload(hX.data(), hX.size()), *dS1 = upload(hS1.data(), C), *dO1 = upload(hO1.data(), C);
    float *dS2 = upload(hS2.data(), C), *dO2 = upload(hO2.data(), C);
    float *dY1 = dalloc((size_t)R * C), *dRef1 = dalloc((size_t)R * C), *dRef2 = dalloc((size_t)R * C);
    __nv_bfloat16* dY2 = dallocT<__nv_bfloat16>((size_t)R * C);
    layerNorm<float>(dX, dRef1, R, C, dS1, dO1);
    layerNorm<float>(dX, dRef2, R, C, dS2, dO2);
    layerNormDual<__nv_bfloat16>(dX, dY1, dY2, R, C, dS1, dO1, dS2, dO2);
    CK(cudaStreamSynchronize(STREAM));
    float mx1 = 0.f, mx2 = 0.f; bool f1 = true, f2 = true;
    double r1 = relRmsVec(download(dRef1, (size_t)R * C), download(dY1, (size_t)R * C), mx1, f1);
    double r2 = relRmsVec(download(dRef2, (size_t)R * C), downloadBf16AsFloat(dY2, (size_t)R * C), mx2, f2);
    bool pass = f1 && f2 && r1 < 1e-6 && r2 < 3e-3;
    printf("layerNormDual<bf16> C=%-4d   r1=%.2e r2=%.2e ok=%d\n", C, r1, r2, pass ? 1 : 0);
    ok &= pass;
    CK(cudaFree(dX)); CK(cudaFree(dS1)); CK(cudaFree(dO1)); CK(cudaFree(dS2)); CK(cudaFree(dO2));
    CK(cudaFree(dY1)); CK(cudaFree(dRef1)); CK(cudaFree(dRef2)); CK(cudaFree(dY2));
  }

  // 2. swigluK<__nv_bfloat16>: power-of-2 (4096), non-pow2 f4 (3072, 2560, 1920, 100), odd (103),
  // plus 8B-aligned-not-16B-aligned (gAlign=7 check: +4 bf16) and misaligned quarter-grid fallback (+1 bf16 / +1 float)
  {
    struct SwiCase { int F; int hOff; int gOff; const char* tag; };
    SwiCase scases[] = {
      {4096, 0, 0, "F=4096 aligned"},
      {3072, 0, 0, "F=3072 f4=768"},
      {2560, 0, 0, "F=2560 f4=640"},
      {1920, 0, 0, "F=1920 f4=480"},
      {100,  0, 0, "F=100  f4=25"},
      {103,  0, 0, "F=103  odd"},
      {256,  0, 4, "F=256  g+4 (8B)"},
      {256,  0, 1, "F=256  g+1 (2B)"},
      {256,  1, 0, "F=256  h+1 (4B)"},
    };
    for (const auto& tc : scases) {
      const int R = 32, F = tc.F;
      std::vector<float> hH((size_t)R * 2 * F + tc.hOff, 0.f);
      for (size_t i = tc.hOff; i < hH.size(); ++i) hH[i] = dist(rng) * 2.f;
      float* dHBase = upload(hH.data(), hH.size());
      float* dH = dHBase + tc.hOff;
      float* dRef = dalloc((size_t)R * F);
      __nv_bfloat16* dBfBase = dallocT<__nv_bfloat16>((size_t)R * F + tc.gOff);
      __nv_bfloat16* dBf = dBfBase + tc.gOff;
      const size_t nt = (F & 3) == 0 ? (size_t)R * (F >> 2) : (size_t)R * F;
      swigluK<float><<<blocks(nt), 256, 0, STREAM>>>(dH, dRef, R, F);
      swigluK<__nv_bfloat16><<<blocks(nt), 256, 0, STREAM>>>(dH, dBf, R, F);
      CK(cudaStreamSynchronize(STREAM));
      float mx = 0.f; bool fin = true;
      double rrms = relRmsVec(download(dRef, (size_t)R * F), downloadBf16AsFloat(dBf, (size_t)R * F), mx, fin);
      bool pass = fin && rrms < 3e-3;
      printf("swigluK<bf16> %-16s rrms=%.3e max=%.3e ok=%d\n", tc.tag, rrms, mx, pass ? 1 : 0);
      ok &= pass;
      CK(cudaFree(dHBase)); CK(cudaFree(dRef)); CK(cudaFree(dBfBase));
    }
  }

  // 3. esmcHalfToBf16K (aligned, odd length, misaligned quarter-grid) + satFloat2Half outlier clamping in qkNormRopeK/esmcPackQkvgK
  {
    struct ConvCase { size_t n; int outOff; const char* tag; };
    ConvCase ccases[] = {
      {(size_t)1536 * 64, 0, "98304 aligned"},
      {(size_t)103,       0, "103 odd"},
      {(size_t)256,       1, "256 dst+1 qtr"},
    };
    for (const auto& tc : ccases) {
      std::vector<half> hIn(tc.n);
      std::vector<float> ref(tc.n);
      for (size_t i = 0; i < tc.n; ++i) {
        hIn[i] = __float2half(dist(rng) * 10.f);
        ref[i] = __bfloat162float(__float2bfloat16(__half2float(hIn[i])));
      }
      half* dIn = upload(hIn.data(), tc.n);
      __nv_bfloat16* dOutBase = dallocT<__nv_bfloat16>(tc.n + tc.outOff);
      __nv_bfloat16* dOut = dOutBase + tc.outOff;
      size_t nt = (tc.n & 3) == 0 ? (tc.n >> 2) : tc.n;
      esmcHalfToBf16K<<<blocks(nt), 256, 0, STREAM>>>(dIn, dOut, tc.n);
      CK(cudaStreamSynchronize(STREAM));
      auto got = downloadBf16AsFloat(dOut, tc.n);
      bool exact = (got == ref);
      printf("esmcHalfToBf16K %-14s exact=%d\n", tc.tag, exact ? 1 : 0);
      ok &= exact;
      CK(cudaFree(dIn)); CK(cudaFree(dOutBase));
    }
    // Verify finite outlier saturation (> 65504 -> +-65504, NaN -> NaN) in esmcPackQkvgK
    std::vector<float> hQ(64, 1e5f), hK(64, -1e5f), hQKV(3 * 64, 0.f);
    hQ[0] = NAN; hQKV[2 * 64 + 0] = 2e5f; hQKV[2 * 64 + 1] = -2e5f;
    float *dQ = upload(hQ.data(), 64), *dK = upload(hK.data(), 64), *dQKV = upload(hQKV.data(), 3 * 64);
    half* dPack = dallocT<half>(4 * 64);
    esmcPackQkvgK<<<blocks(64), 256, 0, STREAM>>>(dQ, dK, dQKV, dPack, 1, 64);
    CK(cudaStreamSynchronize(STREAM));
    std::vector<half> hPack(4 * 64);
    CK(cudaMemcpy(hPack.data(), dPack, hPack.size() * 2, cudaMemcpyDeviceToHost));
    bool satOk = std::isnan(__half2float(hPack[0])) && __half2float(hPack[1]) == 65504.f &&
                 __half2float(hPack[64]) == -65504.f && __half2float(hPack[128]) == 65504.f &&
                 __half2float(hPack[129]) == -65504.f && __half2float(hPack[192]) == 65504.f;
    printf("satFloat2Half pack outlier   ok=%d\n", satOk ? 1 : 0);
    ok &= satOk;
    CK(cudaFree(dQ)); CK(cudaFree(dK)); CK(cudaFree(dQKV)); CK(cudaFree(dPack));
  }

  // 3b. Direct FP32 parity for qkNormRopeK<48, false, false> (C=1536, heads=24) vs layerNorm + ropeK
  {
    const int R = 65, C = 1536, heads = 24;
    std::vector<float> hQkv((size_t)R * 3 * C), hQs(C), hKs(C);
    for (auto& v : hQkv) v = dist(rng);
    for (auto& v : hQs) v = 0.5f + 0.5f * dist(rng);
    for (auto& v : hKs) v = 0.5f + 0.5f * dist(rng);
    float *dQkv = upload(hQkv.data(), hQkv.size()), *dQs = upload(hQs.data(), C), *dKs = upload(hKs.data(), C);
    float *dQRef = dalloc((size_t)R * C), *dKRef = dalloc((size_t)R * C);
    float *dQOpt = dalloc((size_t)R * C), *dKOpt = dalloc((size_t)R * C);
    auto* dRope = dallocT<float2>((size_t)R * 32);
    esmcRopeTableK<<<blocks((size_t)R * 32), 256, 0, STREAM>>>(dRope, R);
    layerNorm(dQkv, dQRef, R, C, dQs, nullptr, 1e-5f, 3 * C, C);
    layerNorm(dQkv + C, dKRef, R, C, dKs, nullptr, 1e-5f, 3 * C, C);
    ropeK<<<blocks((size_t)R * heads * 32), 256, 0, STREAM>>>(dQRef, R, heads, C);
    ropeK<<<blocks((size_t)R * heads * 32), 256, 0, STREAM>>>(dKRef, R, heads, C);
    qkNormRopeK<48, false, false><<<dim3((unsigned)((R + 7) / 8), 2), 256, 0, STREAM>>>(
        dQkv, dQOpt, dKOpt, R, dQs, dKs, dRope, 1e-5f);
    CK(cudaStreamSynchronize(STREAM));
    float mxQ = 0.f, mxK = 0.f; bool finQ = true, finK = true;
    double rQ = relRmsVec(download(dQRef, (size_t)R * C), download(dQOpt, (size_t)R * C), mxQ, finQ);
    double rK = relRmsVec(download(dKRef, (size_t)R * C), download(dKOpt, (size_t)R * C), mxK, finK);
    bool pass = finQ && finK && rQ < 5e-6 && rK < 5e-6;
    printf("qkNormRopeK<48,0,0> R=65     rQ=%.2e rK=%.2e ok=%d\n", rQ, rK, pass ? 1 : 0);
    ok &= pass;
    CK(cudaFree(dQkv)); CK(cudaFree(dQs)); CK(cudaFree(dKs));
    CK(cudaFree(dQRef)); CK(cudaFree(dKRef)); CK(cudaFree(dQOpt)); CK(cudaFree(dKOpt));
    CK(cudaFree(dRope));
  }

  // 4. nearestCode bit-exactness (aligned + unaligned + exact ties) and RTX 4090 speedup
  {
    const int Q = 256;
    std::vector<float> hZ((size_t)Q * 128), hBook((size_t)4096 * 128 + 1);
    for (auto& v : hZ) v = dist(rng);
    for (auto& v : hBook) v = dist(rng);
    for (int d = 0; d < 128; ++d) {
      hBook[17 * 128 + d] = hZ[5 * 128 + d];
      hBook[3000 * 128 + d] = hZ[5 * 128 + d];
    }
    float *dZ = upload(hZ.data(), hZ.size()), *dBook = upload(hBook.data(), hBook.size());
    int *dRef = dallocT<int>(Q), *dFast = dallocT<int>(Q), *dRefUnal = dallocT<int>(Q), *dUnal = dallocT<int>(Q);
    nearestCodeRefK<<<Q, 256, 0, STREAM>>>(dZ, dBook, dRef);
    esm3forward::nearestCode<<<Q, 256, 0, STREAM>>>(dZ, dBook, dFast);
    nearestCodeRefK<<<Q, 256, 0, STREAM>>>(dZ, dBook + 1, dRefUnal);
    esm3forward::nearestCode<<<Q, 256, 0, STREAM>>>(dZ, dBook + 1, dUnal);
    CK(cudaStreamSynchronize(STREAM));
    auto r1 = downloadInt(dRef, Q), f1 = downloadInt(dFast, Q);
    auto r2 = downloadInt(dRefUnal, Q), f2 = downloadInt(dUnal, Q);
    bool match1 = (r1 == f1 && f1[5] == 17);
    bool match2 = (r2 == f2);
    float tOld = timeMs([&] { nearestCodeRefK<<<Q, 256, 0, STREAM>>>(dZ, dBook, dRef); }, 5, 30);
    float tNew = timeMs([&] { esm3forward::nearestCode<<<Q, 256, 0, STREAM>>>(dZ, dBook, dFast); }, 5, 30);
    printf("nearestCode Q=256            exact=%d unalExact=%d tie=%d  %.3f -> %.3f ms (%.2fx)\n",
           match1 ? 1 : 0, match2 ? 1 : 0, f1[5], tOld, tNew, tOld / tNew);
    ok &= match1 && match2;
    CK(cudaFree(dZ)); CK(cudaFree(dBook)); CK(cudaFree(dRef)); CK(cudaFree(dFast));
    CK(cudaFree(dRefUnal)); CK(cudaFree(dUnal));
  }

  // 5. geometry<256>: non-identity orthogonal rotations, pre-poisoned output (zeroing unframed rows),
  // full (dense), 10% sparse (compacted), sub-warp 7 valid, and nValid==0 edge case
  {
    struct GeoCase { const char* name; int n; int strideValid; bool forceZeroValid; };
    GeoCase cases[] = {
      {"geometry full 512 (510 val)", 512, 1, false},
      {"geometry 10% 1024 (102 val)", 1024, 10, false},
      {"geometry subwarp 64 (7 val)", 64, 9, false},
      {"geometry zero valid (n=32)",  32, 1, true},
    };
    for (const auto& tc : cases) {
      const int n = tc.n, Hh = esm3forward::Heads;
      std::vector<esm3forward::Row> hRows(n);
      std::vector<int> hValid;
      for (int i = 0; i < n; ++i) {
        hRows[i] = {};
        bool v = !tc.forceZeroValid && (i > 0 && i < n - 1 && (i % tc.strideValid == 0));
        hRows[i].valid = v ? 1 : 0;
        makeOrthoRot(hRows[i].rotation, dist(rng) * 3.14f, dist(rng) * 3.14f, dist(rng) * 3.14f);
        if (v) hValid.push_back(i);
      }
      std::vector<float3> hVec((size_t)n * 5 * Hh);
      for (auto& v : hVec) v = make_float3(dist(rng), dist(rng), dist(rng));
      std::vector<float> hRs(Hh), hDs(Hh);
      for (int h = 0; h < Hh; ++h) { hRs[h] = dist(rng) * 0.5f; hDs[h] = dist(rng) * 0.5f; }
      auto* dRows = upload(hRows.data(), hRows.size());
      auto* dVec = upload(hVec.data(), hVec.size());
      auto* dRs = upload(hRs.data(), Hh);
      auto* dDs = upload(hDs.data(), Hh);
      int* dValid = hValid.empty() ? dallocT<int>(1) : upload(hValid.data(), hValid.size());
      const size_t outN = (size_t)n * Hh * 3;
      std::vector<float> hPoison(outN, 123.456f);
      float *dRef = upload(hPoison.data(), outN), *dOpt = upload(hPoison.data(), outN);
      esm3forward::geometry<esm3forward::Heads><<<blocks((size_t)n * Hh * 32), 256, 0, STREAM>>>(
          dRows, dVec, dRef, n, n, dRs, dDs);
      CK(cudaMemsetAsync(dOpt, 0, outN * sizeof(float), STREAM));
      if (!hValid.empty()) {
        esm3forward::geometry<esm3forward::Heads><<<blocks((size_t)hValid.size() * Hh * 32), 256, 0, STREAM>>>(
            dRows, dVec, dOpt, n, n, dRs, dDs, dValid, (int)hValid.size());
      }
      CK(cudaStreamSynchronize(STREAM));
      auto ref = download(dRef, outN), opt = download(dOpt, outN);
      float mx = 0.f; bool fin = true;
      double rrms = relRmsVec(ref, opt, mx, fin);
      bool unframedZero = true;
      for (int i = 0; i < n; ++i) {
        if (hRows[i].valid) continue;
        for (int k = 0; k < Hh * 3; ++k) if (opt[(size_t)i * Hh * 3 + k] != 0.f) unframedZero = false;
      }
      float tOld = timeMs([&] {
        esm3forward::geometry<esm3forward::Heads><<<blocks((size_t)n * Hh * 32), 256, 0, STREAM>>>(
            dRows, dVec, dRef, n, n, dRs, dDs);
      }, 3, 15);
      const bool useCompact = !hValid.empty() && hValid.size() * 4 < (size_t)n * 3;
      float tNew = timeMs([&] {
        if (useCompact) {
          CK(cudaMemsetAsync(dOpt, 0, outN * sizeof(float), STREAM));
          esm3forward::geometry<esm3forward::Heads><<<blocks((size_t)hValid.size() * Hh * 32), 256, 0, STREAM>>>(
              dRows, dVec, dOpt, n, n, dRs, dDs, dValid, (int)hValid.size());
        } else {
          esm3forward::geometry<esm3forward::Heads><<<blocks((size_t)n * Hh * 32), 256, 0, STREAM>>>(
              dRows, dVec, dOpt, n, n, dRs, dDs);
        }
      }, 3, 15);
      bool pass = fin && unframedZero && rrms < 1e-6;
      printf("%-28s rrms=%.3e z=%d ok=%d  %.3f -> %.3f ms (%.2fx)\n",
             tc.name, rrms, unframedZero ? 1 : 0, pass ? 1 : 0, tOld, tNew, tOld / tNew);
      ok &= pass;
      CK(cudaFree(dRows)); CK(cudaFree(dVec)); CK(cudaFree(dRs)); CK(cudaFree(dDs));
      CK(cudaFree(dValid)); CK(cudaFree(dRef)); CK(cudaFree(dOpt));
    }
    // Windowed precondition guard: validIdx must be ignored when window < n (no cross-window leakage)
    {
      const int n = 64, win = 16, Hh = esm3forward::Heads;
      std::vector<esm3forward::Row> hRows(n);
      std::vector<int> hValid;
      for (int i = 0; i < n; ++i) {
        hRows[i] = {};
        bool v = (i % 3 != 0);
        hRows[i].valid = v ? 1 : 0;
        makeOrthoRot(hRows[i].rotation, dist(rng) * 3.14f, dist(rng) * 3.14f, dist(rng) * 3.14f);
        if (v) hValid.push_back(i);
      }
      std::vector<float3> hVec((size_t)n * 5 * Hh);
      for (auto& v : hVec) v = make_float3(dist(rng), dist(rng), dist(rng));
      std::vector<float> hRs(Hh), hDs(Hh);
      for (int h = 0; h < Hh; ++h) { hRs[h] = dist(rng) * 0.5f; hDs[h] = dist(rng) * 0.5f; }
      auto* dRows = upload(hRows.data(), hRows.size());
      auto* dVec = upload(hVec.data(), hVec.size());
      auto* dRs = upload(hRs.data(), Hh);
      auto* dDs = upload(hDs.data(), Hh);
      int* dValid = upload(hValid.data(), hValid.size());
      const size_t outN = (size_t)n * Hh * 3;
      std::vector<float> hPoison(outN, 77.5f);
      float *dRef = upload(hPoison.data(), outN), *dGuarded = upload(hPoison.data(), outN);
      esm3forward::geometry<esm3forward::Heads><<<blocks((size_t)n * Hh * 32), 256, 0, STREAM>>>(
          dRows, dVec, dRef, n, win, dRs, dDs);
      esm3forward::geometry<esm3forward::Heads><<<blocks((size_t)n * Hh * 32), 256, 0, STREAM>>>(
          dRows, dVec, dGuarded, n, win, dRs, dDs, dValid, (int)hValid.size());
      CK(cudaStreamSynchronize(STREAM));
      float mx = 0.f; bool fin = true;
      double rrms = relRmsVec(download(dRef, outN), download(dGuarded, outN), mx, fin);
      bool pass = fin && rrms == 0.0 && mx == 0.f;
      printf("geometry windowed guard      rrms=%.3e max=%.3e ok=%d\n", rrms, mx, pass ? 1 : 0);
      ok &= pass;
      CK(cudaFree(dRows)); CK(cudaFree(dVec)); CK(cudaFree(dRs)); CK(cudaFree(dDs));
      CK(cudaFree(dValid)); CK(cudaFree(dRef)); CK(cudaFree(dGuarded));
    }
  }

  // 6. Full ESM3 esmcBlock + geometricBlock with DROPPED FP32 projection weights (compactWeights simulation):
  // verify parity vs FP32 exact reference and pre-PR BF16 baseline (PEDANTIC vs TF32+Flash+fused),
  // verify FAST=true && bf16=true, R==0, odd L (1, 17, 63, 65), ESMC_ONE_CHAIN=false, cosSin==nullptr,
  // and geometricBlock(bf16=true) with dropped geom/proj & geom/out_proj.
  if (bf16Kernels()) {
    constexpr int C = 1536, F = 4096;
    struct Spec { const char* name; size_t len; bool drop; };
    Spec specs[] = {
      {"c/blocks/0/attn_norm/scale",       C, false},
      {"c/blocks/0/attn_norm/offset",      C, false},
      {"c/blocks/0/q_norm/scale",          C, false},
      {"c/blocks/0/k_norm/scale",          C, false},
      {"c/blocks/0/ffn_norm/scale",        C, false},
      {"c/blocks/0/ffn_norm/offset",       C, false},
      {"c/blocks/0/qkv/weights",           (size_t)C * 3 * C, true},
      {"c/blocks/0/attn_out/weights",      (size_t)C * C, true},
      {"c/blocks/0/fc1/weights",           (size_t)C * 2 * F, true},
      {"c/blocks/0/fc2/weights",           (size_t)F * C, true},
      {"c/geom/s_norm",                    C, false},
      {"c/geom/rotation_scale_per_head",   esm3forward::Heads, false},
      {"c/geom/distance_scale_per_head",   esm3forward::Heads, false},
      {"c/geom/proj",                      (size_t)C * 3840, true},
      {"c/geom/out_proj",                  (size_t)768 * C, true},
    };
    size_t totalW = 0;
    for (auto& s : specs) totalW += (s.len + 3) / 4 * 4;
    std::vector<float> hW(totalW, 0.f);
    size_t off = 0;
    Segment seg{};
    seg.deviceBytes = totalW * sizeof(float);
    for (auto& s : specs) {
      const bool isOff = strstr(s.name, "offset") != nullptr;
      const bool isScaleHead = strstr(s.name, "scale_per_head") != nullptr;
      for (size_t i = 0; i < s.len; ++i) {
        if (s.drop) hW[off + i] = dist(rng) * 0.02f;
        else if (isOff) hW[off + i] = dist(rng) * 0.05f;
        else if (isScaleHead) hW[off + i] = dist(rng) * 0.5f;
        else hW[off + i] = 0.8f + 0.4f * dist(rng);
      }
      M.index[s.name] = Entry{'t', off, s.len, 0.0, 0, off, -1};
      off += (s.len + 3) / 4 * 4;
    }
    seg.device = upload(hW.data(), hW.size());
    M.segs.push_back(std::move(seg));

    // Precompute exact FP32 reference outputs BEFORE dropping FP32 projection weights
    const int Ls[] = {1, 17, 63, 65, 128, 512, 1024};
    constexpr int nL = (int)(sizeof(Ls) / sizeof(Ls[0]));
    std::vector<std::vector<float>> hInputs(nL), hFp32Ref(nL);
    for (int ci = 0; ci < nL; ++ci) {
      int L = Ls[ci];
      hInputs[ci].resize((size_t)L * C);
      for (auto& v : hInputs[ci]) v = dist(rng);
      float* dX = upload(hInputs[ci].data(), hInputs[ci].size());
      int* dSeq = dallocT<int>(L);
      CK(cudaMemsetAsync(dSeq, 0, L * sizeof(int), STREAM));
      Esmc e{L, C, 24, F, 48, 0, float(sqrt(48.0 / 36.0))};
      FAST = false; ESMC_ONE_CHAIN = true;
      CB(cublasSetMathMode(H, CUBLAS_PEDANTIC_MATH));
      esmcBlock(e, dX, dSeq, 0, nullptr, false, {}, false);
      CK(cudaStreamSynchronize(STREAM));
      hFp32Ref[ci] = download(dX, (size_t)L * C);
      // Verify --f32 / FP32 fallback stays bit-identical even if a non-null cosSin table is passed
      if (L == 65) {
        float* dXRope = upload(hInputs[ci].data(), hInputs[ci].size());
        auto* dRope = dallocT<float2>((size_t)L * 32);
        esmcRopeTableK<<<blocks((size_t)L * 32), 256, 0, STREAM>>>(dRope, L);
        esmcBlock(e, dXRope, dSeq, 0, dRope, false, {}, false);
        CK(cudaStreamSynchronize(STREAM));
        float mx = 0.f; bool fin = true;
        double r = relRmsVec(hFp32Ref[ci], download(dXRope, (size_t)L * C), mx, fin);
        bool pass = fin && r == 0.0 && mx == 0.f;
        printf("ESM3 fp32 + cosSin exact     rrms=%.3e max=%.3e ok=%d\n", r, mx, pass ? 1 : 0);
        ok &= pass;
        CK(cudaFree(dXRope)); CK(cudaFree(dRope));
      }
      CK(cudaFree(dX)); CK(cudaFree(dSeq));
      releaseScratch();
    }
    // Precompute FP32 geometricBlock reference (n=64, 16 valid -> compactValid path)
    const int gN = 64;
    std::vector<float> hGeoIn((size_t)gN * C);
    for (auto& v : hGeoIn) v = dist(rng);
    std::vector<esm3forward::Row> hGeoRows(gN);
    std::vector<int> hGeoValid;
    for (int i = 0; i < gN; ++i) {
      hGeoRows[i] = {};
      bool v = (i > 0 && i < gN - 1 && (i % 4 == 0));
      hGeoRows[i].valid = v ? 1 : 0;
      makeOrthoRot(hGeoRows[i].rotation, dist(rng), dist(rng), dist(rng));
      if (v) hGeoValid.push_back(i);
    }
    std::vector<float> hGeoRef;
    {
      float* dGX = upload(hGeoIn.data(), hGeoIn.size());
      auto* dGRows = upload(hGeoRows.data(), hGeoRows.size());
      Esmc eG{gN, C, 24, F, 48, 0, float(sqrt(48.0 / 36.0))};
      CB(cublasSetMathMode(H, CUBLAS_PEDANTIC_MATH));
      esm3forward::geometricBlock(dGX, dGRows, eG, false);
      CK(cudaStreamSynchronize(STREAM));
      hGeoRef = download(dGX, hGeoIn.size());
      CK(cudaFree(dGX)); CK(cudaFree(dGRows));
      releaseScratch();
    }

    // Build BF16 mirrors and DROP FP32 projection weights exactly like plm/esm3_input.cuh
    for (auto& s : specs) if (s.drop) Wbf(s.name);
    for (auto& s : specs) if (s.drop) M.index[s.name].devOffset = Model::DROPPED;
    WF.clear();

    // R == 0 no-op guard
    {
      Esmc e0{0, C, 24, F, 48, 0, 1.f};
      esmcBlock(e0, nullptr, nullptr, 0, nullptr, false, {}, true);
    }

    // geometricBlock(bf16=true) with dropped geom/proj & geom/out_proj + compacted validIdx
    {
      float* dGX = upload(hGeoIn.data(), hGeoIn.size());
      auto* dGRows = upload(hGeoRows.data(), hGeoRows.size());
      int* dGValid = upload(hGeoValid.data(), hGeoValid.size());
      Esmc eG{gN, C, 24, F, 48, 0, float(sqrt(48.0 / 36.0))};
      CB(cublasSetMathMode(H, CUBLAS_TF32_TENSOR_OP_MATH));
      esm3forward::geometricBlock(dGX, dGRows, eG, true, dGValid, (int)hGeoValid.size());
      CK(cudaStreamSynchronize(STREAM));
      float mx = 0.f; bool fin = true;
      double rrms = relRmsVec(hGeoRef, download(dGX, hGeoIn.size()), mx, fin);
      bool pass = fin && rrms < 2e-3;
      printf("geometricBlock bf16 dropped  rrms=%.3e max=%.3e ok=%d\n", rrms, mx, pass ? 1 : 0);
      ok &= pass;
      CK(cudaFree(dGX)); CK(cudaFree(dGRows)); CK(cudaFree(dGValid));
      releaseScratch();
    }

    for (int ci = 0; ci < nL; ++ci) {
      int L = Ls[ci];
      Esmc e{L, C, 24, F, 48, 0, float(sqrt(48.0 / 36.0))};
      float *dXBase = upload(hInputs[ci].data(), hInputs[ci].size());
      float *dXFast = upload(hInputs[ci].data(), hInputs[ci].size());
      float *dXFastF = upload(hInputs[ci].data(), hInputs[ci].size());
      float *dXNoFlash = upload(hInputs[ci].data(), hInputs[ci].size());
      float *dXNoRope = upload(hInputs[ci].data(), hInputs[ci].size());
      int* dSeq = dallocT<int>(L);
      CK(cudaMemsetAsync(dSeq, 0, L * sizeof(int), STREAM));
      auto* dRope = dallocT<float2>((size_t)L * 32);
      esmcRopeTableK<<<blocks((size_t)L * 32), 256, 0, STREAM>>>(dRope, L);

      // True pre-PR baseline: CUBLAS_PEDANTIC_MATH (esm3_input.cuh never set TF32)
      CB(cublasSetMathMode(H, CUBLAS_PEDANTIC_MATH));
      ESMC_ONE_CHAIN = true;
      FAST = false;
      esmcBlockBf16Baseline(e, dXBase, dSeq, 0);

      // Optimized BF16 path under CUBLAS_TF32_TENSOR_OP_MATH
      CB(cublasSetMathMode(H, CUBLAS_TF32_TENSOR_OP_MATH));
      esmcBlock(e, dXFast, dSeq, 0, dRope, false, {}, true);
      // Verify FAST=true && bf16=true never touches dropped FP32/FP16 weights and matches bit-for-bit
      FAST = true;
      esmcBlock(e, dXFastF, dSeq, 0, dRope, false, {}, true);
      FAST = false;
      // Verify !flashHere fallback (ESMC_ONE_CHAIN=false) with dropped weights
      ESMC_ONE_CHAIN = false;
      esmcBlock(e, dXNoFlash, dSeq, 0, dRope, false, {}, true);
      // Verify cosSin==nullptr (esmcPackQkvgK) path with bf16=true
      ESMC_ONE_CHAIN = true;
      esmcBlock(e, dXNoRope, dSeq, 0, nullptr, false, {}, true);
      CK(cudaStreamSynchronize(STREAM));

      auto baseOut = download(dXBase, (size_t)L * C);
      auto fastOut = download(dXFast, (size_t)L * C);
      auto fastFOut = download(dXFastF, (size_t)L * C);
      auto noFlOut = download(dXNoFlash, (size_t)L * C);
      auto noRpOut = download(dXNoRope, (size_t)L * C);
      float mx1 = 0.f, mx2 = 0.f, mx3 = 0.f, mx4 = 0.f, mx5 = 0.f;
      bool fin1 = true, fin2 = true, fin3 = true, fin4 = true, fin5 = true;
      double rVsFp32 = relRmsVec(hFp32Ref[ci], fastOut, mx1, fin1);
      double rVsBase = relRmsVec(baseOut, fastOut, mx2, fin2);
      double rFastFlag = relRmsVec(fastOut, fastFOut, mx3, fin3);
      double rNoFl = relRmsVec(hFp32Ref[ci], noFlOut, mx4, fin4);
      double rNoRp = relRmsVec(fastOut, noRpOut, mx5, fin5);
      bool pass = fin1 && fin2 && fin3 && fin4 && fin5 &&
                  rVsFp32 < 2e-3 && rVsBase < 2e-3 && rFastFlag == 0.0 && mx3 == 0.f &&
                  rNoFl < 2e-3 && rNoRp < 2e-4;
      if (L >= 128) {
        CB(cublasSetMathMode(H, CUBLAS_PEDANTIC_MATH));
        float tOld = timeMs([&] {
          CK(cudaMemcpyAsync(dXBase, dXFastF, (size_t)L * C * 4, cudaMemcpyDeviceToDevice, STREAM));
          esmcBlockBf16Baseline(e, dXBase, dSeq, 0);
        }, 3, 20);
        CB(cublasSetMathMode(H, CUBLAS_TF32_TENSOR_OP_MATH));
        float tNew = timeMs([&] {
          CK(cudaMemcpyAsync(dXFast, dXFastF, (size_t)L * C * 4, cudaMemcpyDeviceToDevice, STREAM));
          esmcBlock(e, dXFast, dSeq, 0, dRope, false, {}, true);
        }, 3, 20);
        printf("ESM3 bf16 block L=%-4d       vsF32=%.2e vsBase=%.2e noFl=%.2e ok=%d  %.3f -> %.3f ms (%.2fx)\n",
               L, rVsFp32, rVsBase, rNoFl, pass ? 1 : 0, tOld, tNew, tOld / tNew);
      } else {
        printf("ESM3 bf16 block L=%-4d       vsF32=%.2e vsBase=%.2e noFl=%.2e noRp=%.2e ok=%d\n",
               L, rVsFp32, rVsBase, rNoFl, rNoRp, pass ? 1 : 0);
      }
      ok &= pass;
      CK(cudaFree(dXBase)); CK(cudaFree(dXFast)); CK(cudaFree(dXFastF));
      CK(cudaFree(dXNoFlash)); CK(cudaFree(dXNoRope));
      CK(cudaFree(dSeq)); CK(cudaFree(dRope));
      releaseScratch();
    }

    // Free all synthetic model weights and BF16 mirrors cleanly (zero leaks under --leak-check full)
    forgetDerivedWeights();
    for (auto& s : M.segs) {
      if (s.device) { CK(lfFree(s.device)); s.device = nullptr; }
    }
    M.segs.clear();
    M.index.clear();
    WF.clear();
  }

  releaseScratch();
  CB(cublasSetWorkspace(H, nullptr, 0));
  CB(cublasDestroy(H));
  CK(lfFree(ws));
  printf("ALL_TESTS_OK=%d\n", ok ? 1 : 0);
  return ok ? 0 : 1;
}
