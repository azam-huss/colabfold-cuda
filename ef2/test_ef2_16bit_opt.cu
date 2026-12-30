// Standalone correctness, edge-case, occupancy, capture, OOM, and timing test for
// ef2 16-bit 100 KB SMEM optimizations:
//   1. triIn256Form<4, __nv_bfloat16, 2, 2, half> (2-round MT=2, 2 blocks/SM)
//   2. ef2Glu256::run (glu256_80 single-kernel exact FP32-accum C=256 SwiGLU)
//
// Compile on sm_89:
//   nvcc -O1 -std=c++17 -arch=sm_89 --default-stream per-thread -I. \
//     ef2/test_ef2_16bit_opt.cu af3/src/glu256_80_tu.cu -lcublas -lcublasLt -ldl -o /tmp/test_ef2_16bit_opt
// Cold pending-error regression with TC5 readiness probe enabled (assert exit != 0 & stderr hits trunk.cuh):
//   nvcc -O1 -std=c++17 -arch=sm_89 --default-stream per-thread -I. -DLF_TC5_EF2_TRANS=1 \
//     ef2/test_ef2_16bit_opt.cu af3/src/glu256_80_tu.cu ef2/src/tc5ef2tr_tu.cu -lcublas -lcublasLt -ldl -o /tmp/test_ef2_16bit_opt_tc5
//   /tmp/test_ef2_16bit_opt_tc5 --test-pending-cold
#define LF_EF2_MAIN_TU 1
#define LF_EF2_TEST_COUNTERS 1
#ifndef LF_EF2_TRANS12
#define LF_EF2_TRANS12 0
#endif
#ifndef LF_TC5_EF2_TRANS
#define LF_TC5_EF2_TRANS 0
#endif
#ifndef LF_TC5_EF2_TRI
#define LF_TC5_EF2_TRI 0
#endif
#ifndef LF_EF2_OUTIN16
#define LF_EF2_OUTIN16 0
#endif
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>
#include "ef2/src/inference.cuh"
#include "ef2/src/shim.cuh"
#include "ef2/src/trunk.cuh"

static std::map<std::string, std::vector<float>> HOST_W;

static void addDevWeight(const std::string& key, const std::vector<float>& vals) {
  HOST_W[key] = vals;
  float* d = nullptr;
  CK(cudaMalloc(&d, vals.size() * sizeof(float)));
  CK(cudaMemcpy(d, vals.data(), vals.size() * sizeof(float), cudaMemcpyHostToDevice));
  deviceWeight(key, d, vals.size());
}

// Register a deliberately misaligned (+1 float = +4 byte) view into a fresh device buffer.
// Caller tracks base pointer in extraAllocs so it is freed cleanly (WF_VIEW prevents double-free in forgetDerivedWeights).
static void addMisalignedWeightView(const std::string& key, const std::vector<float>& vals, std::vector<void*>& extraAllocs) {
  HOST_W[key] = vals;
  float* base = nullptr;
  CK(cudaMalloc(&base, (vals.size() + 4) * sizeof(float)));
  CK(cudaMemcpy(base + 1, vals.data(), vals.size() * sizeof(float), cudaMemcpyHostToDevice));
  extraAllocs.push_back(base);
  WF[key] = base + 1;
  WLEN[key] = vals.size();
  WF_VIEW.insert(key);
}

static void relStats(const std::vector<float>& a, const std::vector<float>& b, double& maxAbs, double& relRms) {
  double s2 = 0.0, d2 = 0.0;
  maxAbs = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    double da = a[i], db = b[i], diff = std::fabs(da - db);
    if (diff > maxAbs) maxAbs = diff;
    s2 += da * da;
    d2 += diff * diff;
  }
  relRms = (s2 > 0.0) ? std::sqrt(d2 / s2) : std::sqrt(d2);
}

static std::vector<float> d2hBf16(const __nv_bfloat16* d, size_t n) {
  std::vector<__nv_bfloat16> h(n);
  CK(cudaMemcpy(h.data(), d, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i) out[i] = __bfloat162float(h[i]);
  return out;
}

static std::vector<float> d2hHalf(const half* d, size_t n) {
  std::vector<half> h(n);
  CK(cudaMemcpy(h.data(), d, n * sizeof(half), cudaMemcpyDeviceToHost));
  std::vector<float> out(n);
  for (size_t i = 0; i < n; ++i) out[i] = __half2float(h[i]);
  return out;
}

static bool triInMt2ExpectedHere() {
#if LF_EF2_TRIIN_MT2
  int perSm = 0;
  CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0));
  constexpr size_t smem2r = triIn256Smem<__nv_bfloat16>(256, 4, 2, 2);
  const bool twoTiles = (size_t)perSm >= 2 * (TRI_IN256_SMEM + 1024);
  return fused256Big() && !twoTiles && bf16Kernels() && fitsSmem(smem2r) && (size_t)perSm >= 2 * (smem2r + 1024);
#else
  return false;
#endif
}

static const half* tiledTriInWeights(const std::string& Tn) {
  static std::map<std::string, half*> wtCache;
  static bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { wtCache.clear(); });
    hooked = true;
  }
  auto it = wtCache.find(Tn);
  if (it != wtCache.end()) return it->second;
  const std::string pg = concatColumns("f/" + Tn + "projectionGate~", 256,
      {{"f/" + Tn + "projection", 512, false}, {"f/" + Tn + "gate", 512, false}});
  half* wt = wpool<half>(triInTileHalves(256));
  tileTriIn(Wh(pg), Fh(Tn + "gatingLinear"), 256, 16, wt);
  wtCache[Tn] = wt;
  return wt;
}

template <int WARPS, int XROUNDS, int MT, int MB>
static void launchTriInRef(const float* pair, const float* mask, const std::string& Tn,
                           __nv_bfloat16* a, __nv_bfloat16* b, half* t2, int n, int np, size_t cs, RectMap rm) {
  constexpr int C = 256, R = 16 * WARPS * MT;
  const size_t pp = rm.J ? rm.size : (size_t)np * np;
  const size_t smem = XROUNDS == 1 ? std::max((size_t)R * (C + 8) * 2, triIn256Smem<__nv_bfloat16>(C, WARPS * MT))
                                   : triIn256Smem<__nv_bfloat16>(C, WARPS, XROUNDS, MT);
  const half* wt = tiledTriInWeights(Tn);
  WITH_PAIR_T(
    smemAttr((triIn256K<C, WARPS, __nv_bfloat16, XROUNDS, false, PT, MT, MB, half>), (int)smem);
    triIn256K<C, WARPS, __nv_bfloat16, XROUNDS, false, PT, MT, MB, half><<<(unsigned)((pp + R - 1) / R), 32 * WARPS, smem, STREAM>>>(
        pair, mask, F(Tn + "leftNormInputScale"), F(Tn + "leftNormInputOffset"), wt, a, b, t2, n, np, cs, nullptr, rm));
  CK(cudaGetLastError());
}

static bool testTriIn(int L, bool pair16, bool transposed, bool rectMode, bool nullT2, bool nullA, bool nullB,
                      int ab0 = 0, int ab1 = -1) {
  constexpr int C = 256;
  const int Lp = (L + 7) / 8 * 8;
  RectMap rm{};
  rm.T = transposed;
  rm.ab0 = ab0;
  rm.ab1 = ab1;
  size_t plane = (size_t)Lp * Lp;
  if (rectMode) {
    rm.i0 = 3;
    rm.j0 = 5;
    rm.J = std::max(8, ((L - rm.j0) / 2) & ~7);
    int rowsI = std::max(8, ((L - rm.i0) / 2) & ~7);
    rm.size = (size_t)rowsI * rm.J;
    plane = rm.size;
  }
  const size_t P = (size_t)L * L;

  std::mt19937 rng(1234 + L + (pair16 ? 17 : 0) + (transposed ? 31 : 0) + (rectMode ? 53 : 0));
  std::normal_distribution<float> nd(0.f, 0.35f);
  std::vector<float> hPairF(P * C), hMask(P, 1.f);
  for (float& v : hPairF) v = nd(rng);
  for (size_t i = 0; i < P; ++i) if ((i % 13) == 0) hMask[i] = 0.f;

  void* dPair = nullptr;
  if (pair16) {
    // Match P16 element type (BF16 when LF_PAIR_FP16=0, FP16 when LF_PAIR_FP16=1).
    std::vector<P16> hPair16(P * C);
    for (size_t i = 0; i < P * C; ++i) hPair16[i] = f1p(hPairF[i]);
    CK(cudaMalloc(&dPair, P * C * sizeof(P16)));
    CK(cudaMemcpy(dPair, hPair16.data(), P * C * sizeof(P16), cudaMemcpyHostToDevice));
  } else {
    CK(cudaMalloc(&dPair, P * C * sizeof(float)));
    CK(cudaMemcpy(dPair, hPairF.data(), P * C * sizeof(float), cudaMemcpyHostToDevice));
  }
  float* dMask = nullptr;
  CK(cudaMalloc(&dMask, P * sizeof(float)));
  CK(cudaMemcpy(dMask, hMask.data(), P * sizeof(float), cudaMemcpyHostToDevice));

  const size_t abElems = plane * C;
  __nv_bfloat16 *aRef = nullptr, *bRef = nullptr, *aNew = nullptr, *bNew = nullptr;
  half *t2Ref = nullptr, *t2New = nullptr;
  CK(cudaMalloc(&aRef, abElems * sizeof(__nv_bfloat16)));
  CK(cudaMalloc(&bRef, abElems * sizeof(__nv_bfloat16)));
  CK(cudaMalloc(&aNew, abElems * sizeof(__nv_bfloat16)));
  CK(cudaMalloc(&bNew, abElems * sizeof(__nv_bfloat16)));
  CK(cudaMalloc(&t2Ref, abElems * sizeof(half)));
  CK(cudaMalloc(&t2New, abElems * sizeof(half)));
  CK(cudaMemset(aRef, 0x5a, abElems * sizeof(__nv_bfloat16)));
  CK(cudaMemset(bRef, 0x5a, abElems * sizeof(__nv_bfloat16)));
  CK(cudaMemset(aNew, 0x5a, abElems * sizeof(__nv_bfloat16)));
  CK(cudaMemset(bNew, 0x5a, abElems * sizeof(__nv_bfloat16)));
  CK(cudaMemset(t2Ref, 0x5a, abElems * sizeof(half)));
  CK(cudaMemset(t2New, 0x5a, abElems * sizeof(half)));

  const std::string Tn = "testTri/";
  PAIR16 = pair16;

  // Test production dispatch triIn256() and verify expected dispatch counter!
  const size_t mt2Before = gTriInMt2Count;
  triIn256<__nv_bfloat16, half>(
      reinterpret_cast<const float*>(dPair), dMask, Tn,
      nullA ? nullptr : aNew, nullB ? nullptr : bNew, nullT2 ? nullptr : t2New, L, Lp, plane, rm);
  CK(cudaStreamSynchronize(STREAM));
  const bool mt2Ran = (gTriInMt2Count == mt2Before + 1);
  const bool dispatchOk = (mt2Ran == triInMt2ExpectedHere());

  // Compare against direct triIn256K references (never diverted to triInSK / tri8::run):
  // 4w1r (bit-exact when vectorized MT=2 ran) and 16w8r (bit-exact when scalar 16w8r ran;
  // otherwise absolute + relative tolerance over WRITTEN channels only, plus untouched sentinel check).
  const int chLo = ab0 * 8;
  const int chHi = (ab1 < 0 ? 32 : ab1) * 8;
  auto sliceWritten = [&](const std::vector<float>& v) {
    std::vector<float> out;
    out.reserve((size_t)(chHi - chLo) * plane);
    for (int ch = chLo; ch < chHi; ++ch) {
      const size_t base = (size_t)ch * plane;
      out.insert(out.end(), v.begin() + base, v.begin() + base + plane);
    }
    return out;
  };
  auto checkSentinels = [&](const std::vector<__nv_bfloat16>& raw) {
    uint16_t exp = 0x5a5au;
    for (int ch = 0; ch < C; ++ch) {
      if (ch >= chLo && ch < chHi) continue;
      const size_t base = (size_t)ch * plane;
      for (size_t p = 0; p < plane; ++p) {
        uint16_t u = 0;
        std::memcpy(&u, &raw[base + p], 2);
        if (u != exp) return false;
      }
    }
    return true;
  };

  bool bitEq4w1r = true;
  const bool vecExpected = triInMt2ExpectedHere() ||
      (fused256Big() && [&] { int p = 0; CK(cudaDeviceGetAttribute(&p, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0)); return (size_t)p >= 2 * (TRI_IN256_SMEM + 1024); }());
  if (vecExpected && fitsSmem(triIn256Smem<__nv_bfloat16>(256, 4, 1, 2)) && bf16Kernels()) {
    launchTriInRef<4, 1, 2, 1>(
        reinterpret_cast<const float*>(dPair), dMask, Tn,
        nullA ? nullptr : aRef, nullB ? nullptr : bRef, nullT2 ? nullptr : t2Ref, L, Lp, plane, rm);
    CK(cudaStreamSynchronize(STREAM));
    std::vector<__nv_bfloat16> haRef(abElems), haNew(abElems), hbRef(abElems), hbNew(abElems);
    std::vector<half> htRef(abElems), htNew(abElems);
    CK(cudaMemcpy(haRef.data(), aRef, abElems * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(haNew.data(), aNew, abElems * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hbRef.data(), bRef, abElems * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hbNew.data(), bNew, abElems * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(htRef.data(), t2Ref, abElems * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(htNew.data(), t2New, abElems * 2, cudaMemcpyDeviceToHost));
    bitEq4w1r = (std::memcmp(haRef.data(), haNew.data(), abElems * 2) == 0) &&
                (std::memcmp(hbRef.data(), hbNew.data(), abElems * 2) == 0) &&
                (std::memcmp(htRef.data(), htNew.data(), abElems * 2) == 0);
  }

  CK(cudaMemset(aRef, 0x5a, abElems * 2));
  CK(cudaMemset(bRef, 0x5a, abElems * 2));
  CK(cudaMemset(t2Ref, 0x5a, abElems * 2));
  launchTriInRef<16, 8, 1, 1>(
      reinterpret_cast<const float*>(dPair), dMask, Tn,
      nullA ? nullptr : aRef, nullB ? nullptr : bRef, nullT2 ? nullptr : t2Ref, L, Lp, plane, rm);
  CK(cudaStreamSynchronize(STREAM));

  std::vector<__nv_bfloat16> haRef(abElems), haNew(abElems), hbRef(abElems), hbNew(abElems);
  std::vector<half> htRef(abElems), htNew(abElems);
  CK(cudaMemcpy(haRef.data(), aRef, abElems * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(haNew.data(), aNew, abElems * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hbRef.data(), bRef, abElems * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hbNew.data(), bNew, abElems * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(htRef.data(), t2Ref, abElems * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(htNew.data(), t2New, abElems * 2, cudaMemcpyDeviceToHost));
  const bool bitEq16w = (std::memcmp(haRef.data(), haNew.data(), abElems * 2) == 0) &&
                        (std::memcmp(hbRef.data(), hbNew.data(), abElems * 2) == 0) &&
                        (std::memcmp(htRef.data(), htNew.data(), abElems * 2) == 0);
  const bool sentOk = (nullA || checkSentinels(haNew)) && (nullB || checkSentinels(hbNew));
  double mA = 0, rA = 0, mB = 0, rB = 0, mT = 0, rT = 0;
  if (!nullA) relStats(sliceWritten(d2hBf16(aRef, abElems)), sliceWritten(d2hBf16(aNew, abElems)), mA, rA);
  if (!nullB) relStats(sliceWritten(d2hBf16(bRef, abElems)), sliceWritten(d2hBf16(bNew, abElems)), mB, rB);
  if (!nullT2) relStats(d2hHalf(t2Ref, abElems), d2hHalf(t2New, abElems), mT, rT);

  PAIR16 = false;
  CK(cudaFree(dPair)); CK(cudaFree(dMask));
  CK(cudaFree(aRef)); CK(cudaFree(bRef)); CK(cudaFree(aNew)); CK(cudaFree(bNew));
  CK(cudaFree(t2Ref)); CK(cudaFree(t2New));

  const bool scalarOk = vecExpected ? (rA < 5e-4 && rB < 5e-4 && rT < 5e-4 && mA < 2e-2 && mB < 2e-2 && mT < 2e-2) : bitEq16w;
  const bool ok = dispatchOk && bitEq4w1r && scalarOk && sentOk;
  printf("triIn L=%-3d p16=%d T=%d rect=%d null(a=%d,b=%d,t2=%d) ab=[%d,%d): mt2=%d bitEq4w1r=%d bitEq16w=%d sent=%d maxA=%.2e rA=%.2e %s\n",
         L, (int)pair16, (int)transposed, (int)rectMode, (int)nullA, (int)nullB, (int)nullT2, ab0, ab1,
         (int)mt2Ran, (int)bitEq4w1r, (int)bitEq16w, (int)sentOk, mA, rA, ok ? "PASS" : "FAIL");
  return ok;
}

#if LF_GLU256_80 && LF_EF2_GLU256_80 && defined(LF_EF2_MAIN_TU) && !LF_PAIR_FP16
static std::vector<float> cpuGlu256Rows(const std::vector<__nv_bfloat16>& hX, const std::string& Tn, int I, size_t nRows,
                                        bool fp16Mid = false) {
  constexpr int C = 256;
  const auto& sc = HOST_W["f/" + Tn + "inputLayerNormScale"];
  const auto& of = HOST_W["f/" + Tn + "inputLayerNormOffset"];
  const auto& w1 = HOST_W["f/" + Tn + "transition1"];
  const auto& w2 = HOST_W["f/" + Tn + "transition2"];
  std::vector<float> out(nRows * C);
  std::vector<double> xn(C), g(I);
  for (size_t r = 0; r < nRows; ++r) {
    double sum = 0.0;
    for (int c = 0; c < C; ++c) sum += (double)__bfloat162float(hX[r * C + c]);
    double mean = sum / C, var = 0.0;
    for (int c = 0; c < C; ++c) {
      double d = (double)__bfloat162float(hX[r * C + c]) - mean;
      var += d * d;
    }
    double inv = 1.0 / std::sqrt(var / C + 1e-5);
    for (int c = 0; c < C; ++c) {
      double y = ((double)__bfloat162float(hX[r * C + c]) - mean) * inv * sc[c] + of[c];
      xn[c] = (double)__half2float(__float2half((float)y));
    }
    for (int j = 0; j < I; ++j) {
      double a = 0.0, b = 0.0;
      for (int c = 0; c < C; ++c) {
        a += xn[c] * (double)__half2float(__float2half(w1[(size_t)c * 2 * I + j]));
        b += xn[c] * (double)__half2float(__float2half(w1[(size_t)c * 2 * I + I + j]));
      }
      double silu = a / (1.0 + std::exp(-a));
      g[j] = fp16Mid ? (double)__half2float(__float2half((float)(silu * b)))
                     : (double)__bfloat162float(__float2bfloat16((float)(silu * b)));
    }
    for (int c = 0; c < C; ++c) {
      double acc = 0.0;
      for (int j = 0; j < I; ++j) {
        double w2v = fp16Mid ? (double)__half2float(__float2half(w2[(size_t)j * C + c]))
                             : (double)__bfloat162float(__float2bfloat16(w2[(size_t)j * C + c]));
        acc += g[j] * w2v;
      }
      out[r * C + c] = __bfloat162float(__float2bfloat16((float)((double)__bfloat162float(hX[r * C + c]) + acc)));
    }
  }
  return out;
}

static bool gluExpectedHere() {
  const int la = loadedArch();
  // Mirror production's exact guards: glu256_80_tu.cu compiled image + ccOf() != 80 + bf16Kernels && !hopper && !fp8.
  const bool imgHasGlu = (la >= 80 && la != 90 && la != 100);
  return imgHasGlu && ccOf() != 80 && bf16Kernels() && !hopperKernels() && !fp8Tensor();
}

// Production transition256() dispatches ef2Glu256::run only inside the 100 KB SMEM `mid` branch
// (excludes sm_87 which has 164 KB/SM and takes the non-mid large-SMEM path).
static bool isMidSmemHere() {
  int perSm = 0;
  CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0));
  return fused256Big() && (size_t)perSm < 2 * (transitionUpSmem<256, 8>() + 1024);
}

static bool gluProdExpectedHere() {
  return gluExpectedHere() && isMidSmemHere();
}

static bool testGlu256(size_t P, int I) {
  constexpr int C = 256;
  const std::string Tn = (I == 1024) ? "testTr1024/" : "testTr512/";
  std::mt19937 rng(7777 + (unsigned)P + (unsigned)I);
  std::normal_distribution<float> nd(0.f, 0.4f);
  std::vector<__nv_bfloat16> hX(P * C);
  for (auto& v : hX) v = __float2bfloat16(nd(rng));

  __nv_bfloat16* dNew = nullptr;
  CK(cudaMalloc(&dNew, P * C * 2));
  CK(cudaMemcpy(dNew, hX.data(), P * C * 2, cudaMemcpyHostToDevice));

  PAIR16 = true;
  const bool ran = ef2Glu256::run(reinterpret_cast<float*>(dNew), P, C, I, Tn);
  PAIR16 = false;
  CK(cudaStreamSynchronize(STREAM));

  double maxGpu = 0, rmsGpu = 0, maxCpu = 0, rmsCpu = 0;
  if (ran) {
    const size_t checkRows = std::min<size_t>(P, 32);
    auto cpuRef = cpuGlu256Rows(hX, Tn, I, checkRows);
    auto gpuNewAll = d2hBf16(dNew, P * C);
    std::vector<float> gpuNewHead(gpuNewAll.begin(), gpuNewAll.begin() + checkRows * C);
    relStats(cpuRef, gpuNewHead, maxCpu, rmsCpu);

    // Run BF16 cuBLAS reference only on GPUs with native BF16 tensor-core support (excludes sm_75).
    if (bf16Kernels() && fused256Big()) {
      __nv_bfloat16* dRef = nullptr;
      CK(cudaMalloc(&dRef, P * C * 2));
      CK(cudaMemcpy(dRef, hX.data(), P * C * 2, cudaMemcpyHostToDevice));
      half* w1t = nullptr;
      CK(cudaMalloc(&w1t, (size_t)2 * C * I * sizeof(half)));
      tileTransitionUp(Fh(Tn + "transition1"), C, I, w1t);
      __nv_bfloat16* g = nullptr;
      CK(cudaMalloc(&g, P * I * sizeof(__nv_bfloat16)));
      constexpr size_t smemM = transitionUpSmem<256, 8, 16, 4>();
      smemAttr((transitionUpK<256, 8, 16, 4, __nv_bfloat16, __nv_bfloat16, 2>), (int)smemM);
      transitionUpK<256, 8, 16, 4, __nv_bfloat16, __nv_bfloat16, 2><<<(unsigned)((P + 127) / 128), 256, smemM, STREAM>>>(
          reinterpret_cast<const float*>(dRef), F(Tn + "inputLayerNormScale"), F(Tn + "inputLayerNormOffset"), w1t, g, P, I);
      const float one = 1.f;
      CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, C, (int)P, I, &one,
                      Wbf("f/" + Tn + "transition2"), CUDA_R_16BF, C,
                      g, CUDA_R_16BF, I, &one, dRef, CUDA_R_16BF, C,
                      CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
      CK(cudaStreamSynchronize(STREAM));
      relStats(d2hBf16(dRef, P * C), gpuNewAll, maxGpu, rmsGpu);
      CK(cudaFree(dRef)); CK(cudaFree(w1t)); CK(cudaFree(g));
    }
  }
  CK(cudaFree(dNew));

  const bool expectRun = (P >= 1024u) && gluExpectedHere();
  const bool ok = (ran == expectRun) && (!ran || (rmsCpu < 5e-4 && rmsGpu < 3e-3 && maxCpu < 2e-2));
  printf("glu256 P=%-7zu I=%-4d ran=%d (expect=%d) vsFP64=(rms %.2e, max %.2e) vsCuBLAS=(rms %.2e) %s\n",
         P, I, (int)ran, (int)expectRun, rmsCpu, maxCpu, rmsGpu, ok ? "PASS" : "FAIL");
  return ok;
}
#endif

int main(int argc, char** argv) {
  CK(cudaSetDevice(0));
  const bool modePendingErr = (argc > 1 && std::strcmp(argv[1], "--test-pending-err") == 0);
  const bool modePendingCold = (argc > 1 && std::strcmp(argv[1], "--test-pending-cold") == 0);
  const bool modeInt8Mis = (argc > 1 && std::strcmp(argv[1], "--test-int8-mis") == 0);
  if (modeInt8Mis) {
    processSettingsHeld().noFp8 = false;
    processSettingsHeld().fp8Asked = true;
  } else {
    processSettingsHeld().noFp8 = true;  // test 16-bit (--no-fp8) path
  }
  CB(cublasCreate(&H));
  CB(cublasSetStream(H, STREAM));
  FAST = true;

  bool ok = true;
  std::vector<void*> extraAllocs;

  // Sub-mode: verify cold production transition256() surfaces a pending launch error BEFORE any optional probe
  // (including tc5ef2tr::run when compiled with -DLF_TC5_EF2_TRANS=1).
  if (modePendingCold) {
    fprintf(stderr, "pending-cold mode: LF_TC5_EF2_TRANS=%d\n", (int)LF_TC5_EF2_TRANS);
    std::vector<float> v256(256, 1.f), vw1(256 * 2 * 1024, 0.01f), vw2(1024 * 256, 0.01f);
    addDevWeight("f/pendCold/inputLayerNormScale", v256);
    addDevWeight("f/pendCold/inputLayerNormOffset", v256);
    addDevWeight("f/pendCold/transition1", vw1);
    addDevWeight("f/pendCold/transition2", vw2);
    Entry em{}; em.kind = 'm'; em.value = 1024.0;
    M.index["f/pendCold/transition2#0"] = em;
    __nv_bfloat16* d = nullptr;
    CK(cudaMalloc(&d, 1024 * 256 * 2));
    CK(cudaMemset(d, 0, 1024 * 256 * 2));
    fillK<<<0, 0, 0, STREAM>>>(nullptr, 0.f, 0);
    PAIR16 = true;
    transition256(reinterpret_cast<float*>(d), 1024, 256, "pendCold/");
    return 0;  // reaching here means the pending error was swallowed!
  }

  // Sub-mode: verify pending launch error is NOT swallowed by forced OOM (must fail via CK -> exit != 0)
  if (modePendingErr) {
    std::vector<float> v256(256, 1.f), vw1(256 * 2 * 1024, 0.01f), vw2(1024 * 256, 0.01f);
    addDevWeight("f/pendOom/inputLayerNormScale", v256);
    addDevWeight("f/pendOom/inputLayerNormOffset", v256);
    addDevWeight("f/pendOom/transition1", vw1);
    addDevWeight("f/pendOom/transition2", vw2);
#if LF_GLU256_80 && LF_EF2_GLU256_80 && defined(LF_EF2_MAIN_TU) && !LF_PAIR_FP16
    if (gluExpectedHere()) {
      __nv_bfloat16* d = nullptr;
      CK(cudaMalloc(&d, 1024 * 256 * 2));
      CK(cudaMemset(d, 0, 1024 * 256 * 2));
      // Warm readiness first so pending error reaches packed()
      (void)ef2Glu256::ensureReady();
      // Inject an invalid-configuration pending launch error
      fillK<<<0, 0, 0, STREAM>>>(nullptr, 0.f, 0);
      PAIR16 = true;
      ef2Glu256::gGluForceOom = true;
      (void)ef2Glu256::run(reinterpret_cast<float*>(d), 1024, 256, 1024, "pendOom/");
      // Reaching here means the pending error was swallowed -> return 0 so caller detects regression!
      return 0;
    }
#endif
    return 2;  // unsupported arch for GLU pending-err test
  }

  // Sub-mode: verify INT8-eligible Ampere mode (--fp8, no MSA) takes INT8 on aligned t2==nullptr positive control
  // and routes misaligned inputs to scalar 16w8r; explicitly reports skip on non-INT8-eligible hardware.
  if (modeInt8Mis) {
    constexpr int C = 256;
    int perSm = 0;
    CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0));
    const bool i8Eligible = int8Fast() && ((size_t)perSm >= 4 * (tri8::smem() + 1024));
    std::mt19937 r0(42); std::normal_distribution<float> nw(0.f, 0.05f);
    auto mk0 = [&](size_t n) { std::vector<float> v(n); for (float& x : v) x = nw(r0); return v; };
    addDevWeight("f/i8Mis/leftNormInputScale", mk0(C));
    addDevWeight("f/i8Mis/leftNormInputOffset", mk0(C));
    addDevWeight("f/i8Mis/projection", mk0((size_t)C * 2 * C));
    addDevWeight("f/i8Mis/gate", mk0((size_t)C * 2 * C));
    addDevWeight("f/i8Mis/gatingLinear", mk0((size_t)C * C));
    const int L = 32, Lp = 32;
    const size_t P = (size_t)L * L, plane = (size_t)Lp * Lp;
    P16* dPair = nullptr; __nv_bfloat16 *dA = nullptr, *dB = nullptr;
    CK(cudaMalloc(&dPair, (P * C + 8) * sizeof(P16))); CK(cudaMemset(dPair, 0, (P * C + 8) * sizeof(P16)));
    CK(cudaMalloc(&dA, plane * C * 2)); CK(cudaMalloc(&dB, plane * C * 2));
    PAIR16 = true;
    // Aligned positive control with t2 == nullptr (bypasses triInSK)
    const size_t i8Ctrl0 = gTriInI8Count;
    triIn256<__nv_bfloat16, half>(reinterpret_cast<const float*>(dPair), nullptr, "i8Mis/", dA, dB, nullptr, L, Lp, plane);
    const size_t i8CtrlDelta = gTriInI8Count - i8Ctrl0;
    // Misaligned negative test (must take scalar 16w8r)
    const size_t w16Before = gTriIn16wCount, i8Before = gTriInI8Count, skBefore = gTriInSkCount;
    triIn256<__nv_bfloat16, half>(reinterpret_cast<const float*>(dPair + 1), nullptr, "i8Mis/", dA, dB, nullptr, L, Lp, plane);
    PAIR16 = false;
    CK(cudaStreamSynchronize(STREAM));
    const bool ctrlOk = !i8Eligible || (i8CtrlDelta == 1);
    const bool i8MisOk = ctrlOk && (gTriIn16wCount == w16Before + 1) && (gTriInI8Count == i8Before) && (gTriInSkCount == skBefore);
    CK(cudaFree(dPair)); CK(cudaFree(dA)); CK(cudaFree(dB));
    forgetDerivedWeights(); releaseScratch(); trimPool(); CB(cublasDestroy(H));
    printf("triIn256 int8-mode misaligned test: i8Eligible=%d (%s) ctrlI8=%zu mis(w16=%zu,i8=%zu,sk=%zu) %s\n",
           (int)i8Eligible, i8Eligible ? "active" : "INT8 positive control SKIPPED on this GPU",
           i8CtrlDelta, gTriIn16wCount - w16Before, gTriInI8Count - i8Before, gTriInSkCount - skBefore,
           i8MisOk ? "PASS" : "FAIL");
    return i8MisOk ? 0 : 1;
  }

  // 1. Occupancy + zero-spill assertion for triIn256K<4,2,2> on 100 KB+ SMEM BF16 cards
  {
    int perSm = 0;
    CK(cudaDeviceGetAttribute(&perSm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0));
    constexpr size_t s = triIn256Smem<__nv_bfloat16>(256, 4, 2, 2);
    if (bf16Kernels() && fitsSmem(s)) {
      auto kb = triIn256K<256, 4, __nv_bfloat16, 2, false, P16, 2, 2, half>;
      auto kf = triIn256K<256, 4, __nv_bfloat16, 2, false, float, 2, 2, half>;
      smemAttr(kb, (int)s);
      smemAttr(kf, (int)s);
      int bb = 0, bf = 0;
      cudaFuncAttributes ab{}, af{};
      CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bb, kb, 128, s));
      CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bf, kf, 128, s));
      CK(cudaFuncGetAttributes(&ab, kb));
      CK(cudaFuncGetAttributes(&af, kf));
      const bool expect2 = (size_t)perSm >= 2 * (s + 1024);
      const bool occOk = (!expect2 || (bb >= 2 && bf >= 2)) && ab.localSizeBytes == 0 && af.localSizeBytes == 0;
      ok &= occOk;
      printf("occ triIn256K<4,2,2,p16>: smem=%zu regs=%d local=%zu activeBlks=%d\n", s, ab.numRegs, ab.localSizeBytes, bb);
      printf("occ triIn256K<4,2,2,f32>: smem=%zu regs=%d local=%zu activeBlks=%d %s\n",
             s, af.numRegs, af.localSizeBytes, bf, occOk ? "PASS" : "FAIL");
    }
  }

  // Register synthetic weights for triangle + transitions
  std::mt19937 rng(42);
  std::normal_distribution<float> nw(0.f, 0.05f);
  std::uniform_real_distribution<float> us(0.8f, 1.2f);
  auto mk = [&](size_t n, bool scale) {
    std::vector<float> v(n);
    for (float& x : v) x = scale ? us(rng) : nw(rng);
    return v;
  };
  constexpr int C = 256;
  addDevWeight("f/testTri/leftNormInputScale", mk(C, true));
  addDevWeight("f/testTri/leftNormInputOffset", mk(C, false));
  addDevWeight("f/testTri/projection", mk((size_t)C * 2 * C, false));
  addDevWeight("f/testTri/gate", mk((size_t)C * 2 * C, false));
  addDevWeight("f/testTri/gatingLinear", mk((size_t)C * C, false));

  // Separate misaligned-scale and misaligned-offset triangle weight keys
  addMisalignedWeightView("f/testTriMisSc/leftNormInputScale", mk(C, true), extraAllocs);
  addDevWeight("f/testTriMisSc/leftNormInputOffset", mk(C, false));
  addDevWeight("f/testTriMisSc/projection", mk((size_t)C * 2 * C, false));
  addDevWeight("f/testTriMisSc/gate", mk((size_t)C * 2 * C, false));
  addDevWeight("f/testTriMisSc/gatingLinear", mk((size_t)C * C, false));

  addDevWeight("f/testTriMisOf/leftNormInputScale", mk(C, true));
  addMisalignedWeightView("f/testTriMisOf/leftNormInputOffset", mk(C, false), extraAllocs);
  addDevWeight("f/testTriMisOf/projection", mk((size_t)C * 2 * C, false));
  addDevWeight("f/testTriMisOf/gate", mk((size_t)C * 2 * C, false));
  addDevWeight("f/testTriMisOf/gatingLinear", mk((size_t)C * C, false));

  for (int I : {512, 1024}) {
    const std::string Tn = (I == 1024) ? "testTr1024/" : "testTr512/";
    addDevWeight("f/" + Tn + "inputLayerNormScale", mk(C, true));
    addDevWeight("f/" + Tn + "inputLayerNormOffset", mk(C, false));
    addDevWeight("f/" + Tn + "transition1", mk((size_t)C * 2 * I, false));
    addDevWeight("f/" + Tn + "transition2", mk((size_t)I * C, false));
  }

  // 2. triIn256 production dispatch & exhaustive edge cases
  ok &= testTriIn(19, true,  false, false, false, false, false);
  ok &= testTriIn(65, true,  false, false, false, false, false);
  ok &= testTriIn(65, true,  true,  false, false, false, false);
  ok &= testTriIn(65, false, false, false, false, false, false);
  ok &= testTriIn(65, false, true,  false, false, false, false);
  ok &= testTriIn(73, true,  false, true,  false, false, false);
  ok &= testTriIn(73, true,  true,  true,  false, false, false);
  ok &= testTriIn(65, true,  false, false, true,  false, false);
  ok &= testTriIn(65, true,  false, false, false, true,  false);
  ok &= testTriIn(65, true,  false, false, false, false, true);
  ok &= testTriIn(65, true,  false, false, true,  false, false, 4, 12);

  // 3. Misaligned pair, scale, and offset fallbacks for triIn256 (must ALL take scalar 16w8r cleanly)
  {
    const int L = 32, Lp = 32;
    const size_t P = (size_t)L * L, plane = (size_t)Lp * Lp;
    P16* dPair = nullptr;
    __nv_bfloat16 *dA = nullptr, *dB = nullptr;
    half* dT2 = nullptr;
    CK(cudaMalloc(&dPair, (P * C + 8) * sizeof(P16)));
    CK(cudaMemset(dPair, 0, (P * C + 8) * sizeof(P16)));
    CK(cudaMalloc(&dA, plane * C * 2));
    CK(cudaMalloc(&dB, plane * C * 2));
    CK(cudaMalloc(&dT2, plane * C * 2));
    PAIR16 = true;
    const size_t mt2Before = gTriInMt2Count, w16Before = gTriIn16wCount, skBefore = gTriInSkCount, i8Before = gTriInI8Count;
    triIn256<__nv_bfloat16, half>(reinterpret_cast<const float*>(dPair + 1), nullptr, "testTri/", dA, dB, dT2, L, Lp, plane);
    triIn256<__nv_bfloat16, half>(reinterpret_cast<const float*>(dPair),     nullptr, "testTriMisSc/", dA, dB, dT2, L, Lp, plane);
    triIn256<__nv_bfloat16, half>(reinterpret_cast<const float*>(dPair),     nullptr, "testTriMisOf/", dA, dB, dT2, L, Lp, plane);
    PAIR16 = false;
    CK(cudaStreamSynchronize(STREAM));
    const bool misOk = (gTriInMt2Count == mt2Before) && (gTriInSkCount == skBefore) &&
                       (gTriInI8Count == i8Before) && (gTriIn16wCount == w16Before + 3);
    ok &= misOk;
    CK(cudaFree(dPair)); CK(cudaFree(dA)); CK(cudaFree(dB)); CK(cudaFree(dT2));
    printf("triIn256 misaligned (pair/scale/offset) scalar fallback: mt2=%zu sk=%zu i8=%zu w16=%zu %s\n",
           gTriInMt2Count - mt2Before, gTriInSkCount - skBefore, gTriInI8Count - i8Before,
           gTriIn16wCount - w16Before, misOk ? "PASS" : "FAIL");
  }

  // 4. Independent triIn256 microbenchmark (runs even when GLU is disabled)
  if (triInMt2ExpectedHere()) {
    const int L = 400, Lp = 400;
    const size_t P = (size_t)L * L;
    P16* dPair = nullptr;
    __nv_bfloat16 *dA = nullptr, *dB = nullptr;
    half* dT2 = nullptr;
    CK(cudaMalloc(&dPair, P * C * sizeof(P16)));
    CK(cudaMalloc(&dA, P * C * 2));
    CK(cudaMalloc(&dB, P * C * 2));
    CK(cudaMalloc(&dT2, P * C * 2));
    CK(cudaMemset(dPair, 0, P * C * sizeof(P16)));
    auto bench = [&](auto&& fn) {
      fn();
      CK(cudaStreamSynchronize(STREAM));
      cudaEvent_t e0, e1;
      CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
      CK(cudaEventRecord(e0, STREAM));
      for (int it = 0; it < 5; ++it) fn();
      CK(cudaEventRecord(e1, STREAM));
      CK(cudaEventSynchronize(e1));
      float ms = 0.f;
      CK(cudaEventElapsedTime(&ms, e0, e1));
      CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
      return ms / 5.f;
    };
    PAIR16 = true;
    const size_t bBefore = gTriInMt2Count;
    float tTriOld = bench([&] {
      triIn256Form<16, __nv_bfloat16, 8, 1, half>(reinterpret_cast<const float*>(dPair), nullptr, "testTri/", dA, dB, dT2, L, Lp, P);
    });
    float tTriNew = bench([&] {
      triIn256<__nv_bfloat16, half>(reinterpret_cast<const float*>(dPair), nullptr, "testTri/", dA, dB, dT2, L, Lp, P);
    });
    PAIR16 = false;
    const bool benchMt2Ok = (gTriInMt2Count == bBefore + 6);
    ok &= benchMt2Ok;
    printf("bench L=400 triIn256: %.3f -> %.3f ms (%.3fx) mt2Calls=%zu %s\n",
           tTriOld, tTriNew, tTriOld / tTriNew, gTriInMt2Count - bBefore, benchMt2Ok ? "PASS" : "FAIL");
    CK(cudaFree(dPair)); CK(cudaFree(dA)); CK(cudaFree(dB)); CK(cudaFree(dT2));
  }

#if LF_GLU256_80 && LF_EF2_GLU256_80 && defined(LF_EF2_MAIN_TU) && !LF_PAIR_FP16
  // 5. ef2Glu256::run edge cases (small P, split-K P=1024, odd P, I=512, large P)
  ok &= testGlu256(512, 1024);
  ok &= testGlu256(1024, 1024);
  ok &= testGlu256(1337, 1024);
  ok &= testGlu256(4099, 512);
  ok &= testGlu256(160000, 1024);

  // 6. Fresh-key misalignment checks (pair, scale, offset independently) proving ZERO allocation before rejection
  {
    addDevWeight("f/freshMisPair/inputLayerNormScale", mk(C, true));
    addDevWeight("f/freshMisPair/inputLayerNormOffset", mk(C, false));
    addDevWeight("f/freshMisPair/transition1", mk((size_t)C * 2 * 1024, false));
    addDevWeight("f/freshMisPair/transition2", mk((size_t)1024 * C, false));

    addMisalignedWeightView("f/freshMisSc/inputLayerNormScale", mk(C, true), extraAllocs);
    addDevWeight("f/freshMisSc/inputLayerNormOffset", mk(C, false));
    addDevWeight("f/freshMisSc/transition1", mk((size_t)C * 2 * 1024, false));
    addDevWeight("f/freshMisSc/transition2", mk((size_t)1024 * C, false));

    addDevWeight("f/freshMisOf/inputLayerNormScale", mk(C, true));
    addMisalignedWeightView("f/freshMisOf/inputLayerNormOffset", mk(C, false), extraAllocs);
    addDevWeight("f/freshMisOf/transition1", mk((size_t)C * 2 * 1024, false));
    addDevWeight("f/freshMisOf/transition2", mk((size_t)1024 * C, false));

    __nv_bfloat16* d = nullptr;
    CK(cudaMalloc(&d, (1024 * C + 4) * 2));
    CK(cudaMemset(d, 0, (1024 * C + 4) * 2));
    const size_t allocBefore = ef2Glu256::gGluPackAllocCount;
    PAIR16 = true;
    const bool rPair = ef2Glu256::run(reinterpret_cast<float*>(d + 1), 1024, C, 1024, "freshMisPair/");
    const bool rSc   = ef2Glu256::run(reinterpret_cast<float*>(d),     1024, C, 1024, "freshMisSc/");
    const bool rOf   = ef2Glu256::run(reinterpret_cast<float*>(d),     1024, C, 1024, "freshMisOf/");
    PAIR16 = false;
    const bool misOk = !rPair && !rSc && !rOf && (ef2Glu256::gGluPackAllocCount == allocBefore);
    ok &= misOk;
    printf("glu256 fresh-key misaligned (pair/scale/offset): ran=(%d,%d,%d) allocDelta=%zu %s\n",
           (int)rPair, (int)rSc, (int)rOf, ef2Glu256::gGluPackAllocCount - allocBefore, misOk ? "PASS" : "FAIL");

    // Also exercise all three misaligned cases through production transition256() on mid-SMEM GPUs
    // with independent nonzero inputs, verifying output parity against CPU FP64 ground truth + boundary sentinels
    // on EVERY case (preserving 16-byte alignment for unshifted inputs via 8-element = 16-byte prefix guard)
    // + a multi-chunk misaligned pair spanning > 1 chunkM!
    if (gluProdExpectedHere()) {
      Entry em{}; em.kind = 'm'; em.value = 1024.0;
      M.index["f/freshMisPair/transition2#0"] = em;
      M.index["f/freshMisSc/transition2#0"] = em;
      M.index["f/freshMisOf/transition2#0"] = em;

      auto verifyProdMis = [&](const std::string& key, size_t Pchk, bool shiftPair, unsigned seed) {
        std::mt19937 rm0(seed);
        std::normal_distribution<float> nd(0.f, 0.35f);
        std::vector<__nv_bfloat16> hIn(Pchk * C);
        for (auto& v : hIn) v = __float2bfloat16(nd(rm0));
        // Always guard both ends: off=8 (16-byte aligned) when !shiftPair, off=9 (misaligned) when shiftPair.
        const size_t pad = 16;
        const size_t off = shiftPair ? 9 : 8;
        const size_t tailGuard = pad - off;
        const __nv_bfloat16 sent = __float2bfloat16(123.5f);
        std::vector<__nv_bfloat16> hPre(off, sent), hPost(tailGuard, sent);
        __nv_bfloat16* buf = nullptr;
        CK(cudaMalloc(&buf, (Pchk * C + pad) * 2));
        CK(cudaMemcpy(buf, hPre.data(), off * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(buf + off, hIn.data(), Pchk * C * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(buf + off + Pchk * C, hPost.data(), tailGuard * 2, cudaMemcpyHostToDevice));
        const size_t g0 = ef2Glu256::gGluLaunchCount, a0 = ef2Glu256::gGluPackAllocCount;
        PAIR16 = true;
        transition256(reinterpret_cast<float*>(buf + off), Pchk, C, key);
        PAIR16 = false;
        CK(cudaStreamSynchronize(STREAM));

        // Also run the aligned mid fallback on the exact same input & exact production chunk size (gTransMidLastChunkM)
        // to verify BIT-EXACT parity of the misaligned D2D staging path (even with cuBLAS split-K tail chunks).
        const size_t chRef = ef2Glu256::gTransMidLastChunkM ? ef2Glu256::gTransMidLastChunkM : Pchk;
        __nv_bfloat16* dRef = nullptr;
        CK(cudaMalloc(&dRef, Pchk * C * 2));
        CK(cudaMemcpy(dRef, hIn.data(), Pchk * C * 2, cudaMemcpyHostToDevice));
        half* w1t = nullptr;
        CK(cudaMalloc(&w1t, (size_t)2 * C * 1024 * sizeof(half)));
        tileTransitionUp(Fh(key + "transition1"), C, 1024, w1t);
        constexpr size_t smemM = transitionUpSmem<256, 8, 16, 4>();
        __nv_bfloat16* gRef = nullptr;
        CK(cudaMalloc(&gRef, std::min(Pchk, chRef) * 1024 * sizeof(__nv_bfloat16)));
        float *scAligned = nullptr, *ofAligned = nullptr;
        CK(cudaMalloc(&scAligned, C * sizeof(float)));
        CK(cudaMalloc(&ofAligned, C * sizeof(float)));
        CK(cudaMemcpyAsync(scAligned, F(key + "inputLayerNormScale"), C * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
        CK(cudaMemcpyAsync(ofAligned, F(key + "inputLayerNormOffset"), C * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
        smemAttr((transitionUpK<256, 8, 16, 4, __nv_bfloat16, __nv_bfloat16, 2>), (int)smemM);
        const float oneRef = 1.f;
        for (size_t r0c = 0; r0c < Pchk; r0c += chRef) {
          const size_t rc = std::min(chRef, Pchk - r0c);
          __nv_bfloat16* rows = dRef + r0c * C;
          transitionUpK<256, 8, 16, 4, __nv_bfloat16, __nv_bfloat16, 2><<<(unsigned)((rc + 127) / 128), 256, smemM, STREAM>>>(
              reinterpret_cast<const float*>(rows), scAligned, ofAligned, w1t, gRef, rc, 1024);
          CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, C, (int)rc, 1024, &oneRef,
                          Wbf("f/" + key + "transition2"), CUDA_R_16BF, C,
                          gRef, CUDA_R_16BF, 1024, &oneRef, rows, CUDA_R_16BF, C,
                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        }
        CK(cudaStreamSynchronize(STREAM));
        std::vector<__nv_bfloat16> rawMis(Pchk * C), rawRef(Pchk * C);
        CK(cudaMemcpy(rawMis.data(), buf + off, Pchk * C * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rawRef.data(), dRef, Pchk * C * 2, cudaMemcpyDeviceToHost));
        const bool bitEqAligned = (std::memcmp(rawMis.data(), rawRef.data(), Pchk * C * 2) == 0);
        CK(cudaFree(dRef)); CK(cudaFree(w1t)); CK(cudaFree(gRef)); CK(cudaFree(scAligned)); CK(cudaFree(ofAligned));

        // Verify head and tail rows against CPU FP64 ground truth (allow 3e-3 on tail chunk for cuBLAS split-K)
        auto gpuAll = d2hBf16(buf + off, Pchk * C);
        auto cpuHead = cpuGlu256Rows(hIn, key, 1024, 16);
        std::vector<float> gpuHead(gpuAll.begin(), gpuAll.begin() + 16 * C);
        double m0 = 0, r0 = 0, m1 = 0, r1 = 0;
        relStats(cpuHead, gpuHead, m0, r0);
        std::vector<__nv_bfloat16> hTail(hIn.begin() + (Pchk - 16) * C, hIn.end());
        auto cpuTail = cpuGlu256Rows(hTail, key, 1024, 16);
        std::vector<float> gpuTail(gpuAll.begin() + (Pchk - 16) * C, gpuAll.end());
        relStats(cpuTail, gpuTail, m1, r1);
        std::vector<__nv_bfloat16> chkPre(off), chkPost(tailGuard);
        CK(cudaMemcpy(chkPre.data(), buf, off * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(chkPost.data(), buf + off + Pchk * C, tailGuard * 2, cudaMemcpyDeviceToHost));
        bool sentOk = true;
        for (auto v : chkPre) if (__bfloat162float(v) != 123.5f) sentOk = false;
        for (auto v : chkPost) if (__bfloat162float(v) != 123.5f) sentOk = false;
        CK(cudaFree(buf));
        const bool pass = (ef2Glu256::gGluLaunchCount == g0) && (ef2Glu256::gGluPackAllocCount == a0) &&
                          bitEqAligned && sentOk && r0 < 5e-4 && m0 < 2e-2 && r1 < 3e-3 && m1 < 2e-2;
        printf("transition256 misaligned %-14s P=%-6zu shift=%d: glu=%zu alloc=%zu bitEqRef=%d sent=%d headRms=%.2e tailRms=%.2e %s\n",
               key.c_str(), Pchk, (int)shiftPair, ef2Glu256::gGluLaunchCount - g0,
               ef2Glu256::gGluPackAllocCount - a0, (int)bitEqAligned, (int)sentOk, r0, r1, pass ? "PASS" : "FAIL");
        return pass;
      };

      ok &= verifyProdMis("freshMisPair/", 2048, true,  901);
      ok &= verifyProdMis("freshMisSc/",   2048, false, 902);
      ok &= verifyProdMis("freshMisOf/",   2048, false, 903);
      // Multi-chunk misaligned pair check (> chunkM rows), accounting for buf + dRef + alignedRows + both gated buffers.
      const size_t budget = roomFor((size_t)1 << 30, {"ftr.g", "ftr.gbf"}) ? ((size_t)1 << 30) : ((size_t)64 << 20);
      const size_t chunkM = transitionUpChunkRows<256, 8, 16, 4>(transitionUpSmem<256, 8, 16, 4>(), budget / (2 * 1024));
      const size_t multiP = chunkM + 137;
      const size_t multiNeed = multiP * C * 4 + chunkM * C * 2 + chunkM * 1024 * 4 + ((size_t)128 << 20);
      if (roomFor(multiNeed)) {
        ok &= verifyProdMis("freshMisPair/", multiP, true, 904);
      } else {
        printf("transition256 misaligned multi-chunk: SKIPPED (insufficient VRAM for P=%zu)\n", multiP);
      }

      M.index.erase("f/freshMisPair/transition2#0");
      M.index.erase("f/freshMisSc/transition2#0");
      M.index.erase("f/freshMisOf/transition2#0");
    }
    CK(cudaFree(d));
  }

  // 7. Forced OOM regression test: persistent miss across passes until FORGET_HOOKS clears caches
  if (gluExpectedHere()) {
    addDevWeight("f/freshOom/inputLayerNormScale", mk(C, true));
    addDevWeight("f/freshOom/inputLayerNormOffset", mk(C, false));
    addDevWeight("f/freshOom/transition1", mk((size_t)C * 2 * 1024, false));
    addDevWeight("f/freshOom/transition2", mk((size_t)1024 * C, false));
    __nv_bfloat16* d = nullptr;
    CK(cudaMalloc(&d, 1024 * C * 2));
    CK(cudaMemset(d, 0, 1024 * C * 2));
    const size_t a0 = ef2Glu256::gGluPackAllocCount;
    PAIR16 = true;
    ef2Glu256::gGluForceOom = true;
    const bool r1 = ef2Glu256::run(reinterpret_cast<float*>(d), 1024, C, 1024, "freshOom/");
    const size_t a1 = ef2Glu256::gGluPackAllocCount;
    // Pass 2 with OOM lifted: must remain cached miss (0 extra alloc attempts, r2 == false)
    ef2Glu256::gGluForceOom = false;
    const bool r2 = ef2Glu256::run(reinterpret_cast<float*>(d), 1024, C, 1024, "freshOom/");
    const size_t a2 = ef2Glu256::gGluPackAllocCount;
    PAIR16 = false;
    // After FORGET_HOOKS: must allocate and succeed
    for (auto& fn : FORGET_HOOKS) fn();
    PAIR16 = true;
    const bool r3 = ef2Glu256::run(reinterpret_cast<float*>(d), 1024, C, 1024, "freshOom/");
    const size_t a3 = ef2Glu256::gGluPackAllocCount;
    PAIR16 = false;
    CK(cudaStreamSynchronize(STREAM));
    CK(cudaFree(d));
    const bool oomOk = !r1 && !r2 && r3 && (a1 == a0 + 1) && (a2 == a1) && (a3 == a2 + 1);
    ok &= oomOk;
    printf("glu256 forced-OOM persistent miss + forget recovery: ran=(%d,%d,%d) allocs=(%zu,%zu,%zu) %s\n",
           (int)r1, (int)r2, (int)r3, a1 - a0, a2 - a1, a3 - a2, oomOk ? "PASS" : "FAIL");
  }

  // 8. Alternate non-default stream + CUDA Graph capture/replay on warm cache (explicit stream-ordered input copy)
  {
    const size_t P = 2048;
    std::mt19937 r3(99);
    std::normal_distribution<float> nd(0.f, 0.3f);
    std::vector<__nv_bfloat16> hX(P * C);
    for (auto& v : hX) v = __float2bfloat16(nd(r3));
    __nv_bfloat16 *dEager = nullptr, *dGraph = nullptr;
    CK(cudaMalloc(&dEager, P * C * 2));
    CK(cudaMalloc(&dGraph, P * C * 2));

    cudaStream_t alt = nullptr;
    CK(cudaStreamCreateWithFlags(&alt, cudaStreamNonBlocking));
    CK(cudaMemcpyAsync(dEager, hX.data(), P * C * 2, cudaMemcpyHostToDevice, alt));
    CK(cudaMemcpyAsync(dGraph, hX.data(), P * C * 2, cudaMemcpyHostToDevice, alt));
    // Synchronize host copies on alt before switching stream / starting capture.
    CK(cudaStreamSynchronize(alt));

    cudaStream_t savedStream = STREAM;
    STREAM = alt;
    CB(cublasSetStream(H, STREAM));
    // Warm eager call on alt stream
    PAIR16 = true;
    bool ranWarm = ef2Glu256::run(reinterpret_cast<float*>(dEager), P, C, 1024, "testTr1024/");
    PAIR16 = false;
    CK(cudaStreamSynchronize(alt));

    // Capture & replay on alt stream
    cudaGraph_t gr = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(alt, cudaStreamCaptureModeThreadLocal));
    PAIR16 = true;
    bool ranCap = ef2Glu256::run(reinterpret_cast<float*>(dGraph), P, C, 1024, "testTr1024/");
    PAIR16 = false;
    CK(cudaStreamEndCapture(alt, &gr));
    CK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
    CK(cudaGraphLaunch(exec, alt));
    CK(cudaStreamSynchronize(alt));
    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(gr));

    STREAM = savedStream;
    CB(cublasSetStream(H, STREAM));
    CK(cudaStreamDestroy(alt));

    std::vector<__nv_bfloat16> he(P * C), hg(P * C);
    CK(cudaMemcpy(he.data(), dEager, P * C * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hg.data(), dGraph, P * C * 2, cudaMemcpyDeviceToHost));
    const bool capOk = (ranWarm == gluExpectedHere()) && (ranCap == ranWarm) &&
                       (std::memcmp(he.data(), hg.data(), P * C * 2) == 0);
    ok &= capOk;
    CK(cudaFree(dEager)); CK(cudaFree(dGraph));
    printf("glu256 alt-stream + graph capture/replay: warm=%d cap=%d bitEq=%d %s\n",
           (int)ranWarm, (int)ranCap, (int)capOk, capOk ? "PASS" : "FAIL");
  }

  // 9. Production transition256() dispatch test (verifies ef2Glu256 actually ran!) + FORGET_HOOKS re-run
  {
    Entry e{};
    e.kind = 'm';
    e.value = 1024.0;
    M.index["f/testTr1024/transition2#0"] = e;
    const size_t P = 2048;
    std::mt19937 r4(31415);
    std::normal_distribution<float> nd(0.f, 0.35f);
    std::vector<__nv_bfloat16> hX(P * C);
    for (auto& v : hX) v = __float2bfloat16(nd(r4));
    __nv_bfloat16* dProd = nullptr;
    CK(cudaMalloc(&dProd, P * C * 2));
    CK(cudaMemcpy(dProd, hX.data(), P * C * 2, cudaMemcpyHostToDevice));
    const size_t launchBefore = ef2Glu256::gGluLaunchCount;
    PAIR16 = true;
    transition256(reinterpret_cast<float*>(dProd), P, C, "testTr1024/");
    PAIR16 = false;
    CK(cudaStreamSynchronize(STREAM));
    const bool gluDispatched = (ef2Glu256::gGluLaunchCount == launchBefore + 1);
    const bool t4Fp16Mid = !fused256Big();
    auto cpuRef = cpuGlu256Rows(hX, "testTr1024/", 1024, 32, t4Fp16Mid);
    auto gpuAll = d2hBf16(dProd, P * C);
    std::vector<float> gpuHead(gpuAll.begin(), gpuAll.begin() + 32 * C);
    double mx = 0.0, rms = 0.0;
    relStats(cpuRef, gpuHead, mx, rms);
    const bool prodOk = (gluDispatched == gluProdExpectedHere()) && (rms < 5e-4 && mx < 2e-2);
    ok &= prodOk;
    CK(cudaFree(dProd));
    M.index.erase("f/testTr1024/transition2#0");
    printf("transition256 production dispatch P=%zu: gluRan=%d (expect=%d) vsFP64=(rms %.2e, max %.2e) %s\n",
           P, (int)gluDispatched, (int)gluProdExpectedHere(), rms, mx, prodOk ? "PASS" : "FAIL");
  }
  for (auto& fn : FORGET_HOOKS) fn();
  ok &= testGlu256(1500, 1024);

  // 10. GLU microbenchmark (L=400, P=160000), asserting every timed call actually executes glu256_80
  if (gluExpectedHere()) {
    const size_t P = 160000;
    const int I = 1024;
    __nv_bfloat16 *dPair = nullptr, *dG = nullptr;
    half* w1t = nullptr;
    CK(cudaMalloc(&dPair, P * C * 2));
    CK(cudaMalloc(&dG, P * I * 2));
    CK(cudaMalloc(&w1t, (size_t)2 * C * I * 2));
    CK(cudaMemset(dPair, 0, P * C * 2));
    tileTransitionUp(Fh("testTr1024/transition1"), C, I, w1t);
    auto bench = [&](auto&& fn) {
      fn();
      CK(cudaStreamSynchronize(STREAM));
      cudaEvent_t e0, e1;
      CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
      CK(cudaEventRecord(e0, STREAM));
      for (int it = 0; it < 5; ++it) fn();
      CK(cudaEventRecord(e1, STREAM));
      CK(cudaEventSynchronize(e1));
      float ms = 0.f;
      CK(cudaEventElapsedTime(&ms, e0, e1));
      CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
      return ms / 5.f;
    };
    constexpr size_t smemM = transitionUpSmem<256, 8, 16, 4>();
    smemAttr((transitionUpK<256, 8, 16, 4, __nv_bfloat16, __nv_bfloat16, 2>), (int)smemM);
    const float one = 1.f;
    PAIR16 = true;
    float tGluOld = bench([&] {
      transitionUpK<256, 8, 16, 4, __nv_bfloat16, __nv_bfloat16, 2><<<(unsigned)((P + 127) / 128), 256, smemM, STREAM>>>(
          reinterpret_cast<const float*>(dPair), F("testTr1024/inputLayerNormScale"), F("testTr1024/inputLayerNormOffset"), w1t, dG, P, I);
      CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, C, (int)P, I, &one, Wbf("f/testTr1024/transition2"), CUDA_R_16BF, C,
                      dG, CUDA_R_16BF, I, &one, dPair, CUDA_R_16BF, C, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    });
    bool allRan = true;
    float tGluNew = bench([&] {
      allRan &= ef2Glu256::run(reinterpret_cast<float*>(dPair), P, C, I, "testTr1024/");
    });
    PAIR16 = false;
    ok &= allRan;
    printf("bench L=400 trans256: %.3f -> %.3f ms (%.3fx) allRan=%d %s\n",
           tGluOld, tGluNew, tGluOld / tGluNew, (int)allRan, allRan ? "PASS" : "FAIL");
    CK(cudaFree(dPair)); CK(cudaFree(dG)); CK(cudaFree(w1t));
  }
#endif

  // Clean up all caches, misaligned base allocations, and scratch before exit for leak-check=full
  forgetDerivedWeights();
  releaseScratch();
  for (void* p : extraAllocs) if (p) CK(cudaFree(p));
  extraAllocs.clear();
  for (void* p : CONCAT_FREE) if (p) CK(cudaFree(p));
  CONCAT_FREE.clear();
  trimPool();
  CB(cublasDestroy(H));
  CK(cudaDeviceSynchronize());
  printf("ALL_TESTS: %s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
