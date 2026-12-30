// Parity, edge-case, leak-free memcheck, and single/multi-GPU benchmark test for af3/src/sharded.cuh optimizations:
//   1. In-place 1-byte FP8 plane transpose (launchTransposePlanesF8Inplace) + direct sh::triangleOn<F8>(incoming=true)
//   2. Overlapped sh::columnAttentionRing (side-stream chunk prefetch xS + finished sub-chunk push pushS)
// Build: nvcc -O2 -std=c++17 --default-stream per-thread -arch=sm_<cc> -I. af3/test_sharded_opt.cu af3/src/fp8pair.cu af3/src/glu90_wide.cu -lcublas -lcublasLt -o /tmp/test_af3_sharded
// Run single-GPU (default): /tmp/test_af3_sharded
// Run multi-GPU (e.g. WORLD=2): /tmp/test_af3_sharded --gpus=2
#include <cstdio>
#include <cmath>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>
#include <string>
#include "af3/src/sharded.cuh"

// Reference pre-PR serial columnAttentionRing (exact pre-change loop on STREAM, 2*XC + 1 fences)
static void columnAttentionRingSerialRef(const mg::Shared& z, const float* mask, int n, int C, int heads, int D,
                                         const std::string& pre, bool swap, const std::string& transitionPre,
                                         int transitionFactor) {
  const int Wd = heads * D;
  int lo, hi; sh::rowsOf(n, mg::RANK, lo, hi);
  const int rowsHere = sh::storedRows(n, mg::RANK);
  const int stride = (n + 7) / 8 * 8;
  mg::Shared& biasS = mg::shared("sh.refbias" + std::to_string(heads), (size_t)heads * n * stride * 2);
  half* bias = (half*)biasS.local;
  std::string qkvg = qkvgWeight(pre, C, Wd, true);
  std::string wb = paddedColumns(pre + ".pairBiasProjection", C, heads, 16);
  const float scale = 1.f / sqrtf((float)D);
  CK(cudaMemsetAsync(bias, 0, (size_t)heads * n * stride * 2, STREAM));
  const size_t pairsHere = (size_t)rowsHere * n;
  const bool f8 = (MASK_ALL_ONES || !mask) && fp8Attn();
  {
    size_t per = std::max<size_t>(1, std::min(pairsHere, CHUNK / 16));
    float* raw = scratch<float>("grid.raw16", per * 16);
    for (size_t q0 = 0; q0 < pairsHere; q0 += per) {
      size_t r = std::min(per, pairsHere - q0);
      lnHeads128<16>(pairRow((float*)z.local, q0, C), pre + ".actNormScale", pre + ".actNormOffset", wb, raw, r);
      biasFromRawRowsK<half><<<blocks((size_t)heads * r), 256, 0, STREAM>>>(raw, bias, (size_t)lo * n + q0, r, n, stride,
                                                                             heads, !swap, LOG2E);
    }
  }
  mg::fence();
  const sh::PeerPlanes bp = sh::peerPlanes(biasS, nullptr, n);
  if (mg::WORLD > 1) sh::copyBias(bp, bias, heads, n, stride, !swap, STREAM);
  const int vecs = (int)((size_t)C * sh::elem() / 16);
  const int XC = 8, Pmax = (sh::maxStored(n) + XC - 1) / XC, P = (rowsHere + XC - 1) / XC;
  mg::Shared* slot[2] = { &mg::shared("sh.refzTc0", std::max<size_t>((size_t)Pmax * n * C * sh::elem(), 1)),
                          &mg::shared("sh.refzTc1", std::max<size_t>((size_t)Pmax * n * C * sh::elem(), 1)) };
  const sh::PeerSlabs back = sh::peerSlabs(z, n);
  size_t R = std::max<size_t>(1, std::min<size_t>(std::max(P, 1), CHUNK / ((size_t)n * 4 * Wd)));
  for (int k = 0; k < XC; ++k) {
    const mg::Shared& sl = *slot[k % 2];
    mg::fence();
    if (rowsHere) sh::pushTransposeChunkK<<<blocks((size_t)mg::WORLD * Pmax * rowsHere * vecs), 256, 0, STREAM>>>(
      sh::peerSlabs(sl, n), (const uint4*)z.local, n, lo, rowsHere, vecs, k, XC, Pmax, mg::RANK, true);
    mg::fence();
    const int j0 = k * P, cols = std::max(0, std::min(P, rowsHere - j0));
    float* sbase = sh::baseOf(sl.local, lo + j0, n, C);
    for (int c0 = 0; c0 < cols; c0 += (int)R) {
      const size_t r0 = (size_t)(lo + j0 + c0), rows = std::min<size_t>(R, cols - c0), prs = rows * n;
      half* qkvgOut = scratch<half>("grid.qkvg", (R * n + 128) * 4 * Wd);
      uint8_t* kv8 = f8 ? scratch<uint8_t>("grid.kv8", R * n * 2 * Wd) : nullptr;
      gridIn128(sbase, pre, qkvg, qkvgOut, n, r0 * n, prs, false, nullptr, nullptr, 0, 0, false, kv8);
      half* gathered = scratch<half>("grid.gathered", R * n * Wd);
      if (f8) flash8Run(qkvgOut, kv8, kv8 + prs * Wd, bias, stride, gathered, n, heads, rows, scale, nullptr);
      else flashGrid<half>(qkvgOut, bias, stride, MASK_ALL_ONES ? nullptr : mask, gathered, n, heads, D, r0, rows, false, scale);
      gridOut128(gathered, pre + ".outputProjection", into(sbase), n, r0 * n, prs, false);
      transition<half>(pairRow((float*)sl.local, (size_t)c0 * n, C), prs, C, transitionFactor, transitionPre);
      sh::pushTransposeK<<<blocks((size_t)n * rows * vecs), 256, 0, STREAM>>>(
        back, (const uint4*)sl.local + (size_t)c0 * n * vecs, n, (int)r0, (int)rows, vecs);
    }
  }
  mg::fence();
}

static double relRmsP16(const std::vector<P16>& a, const std::vector<P16>& b, float& maxAbs, bool& allFin) {
  maxAbs = 0.f; allFin = true;
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    float fa = p1f(a[i]), fb = p1f(b[i]);
    if (!std::isfinite(fa) || !std::isfinite(fb)) allFin = false;
    double d = (double)fa - (double)fb;
    maxAbs = fmaxf(maxAbs, (float)fabs(d));
    num += d * d;
    den += (double)fa * (double)fa;
  }
  return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

template <class Fn>
static float timeMs(Fn&& fn, int warm = 3, int iters = 10) {
  for (int i = 0; i < warm; ++i) fn();
  CK(cudaStreamSynchronize(STREAM));
  mg::barrier();
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  CK(cudaEventRecord(a, STREAM));
  for (int i = 0; i < iters; ++i) fn();
  CK(cudaEventRecord(b, STREAM));
  CK(cudaEventSynchronize(b));
  mg::barrier();
  float ms = 0.f;
  CK(cudaEventElapsedTime(&ms, a, b));
  CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
  return ms / iters;
}

static void addWeight(std::vector<float>& blob, std::vector<std::pair<std::string, std::pair<size_t, size_t>>>& entries,
                      const std::string& name, size_t n, std::mt19937& rng, float scale, float bias = 0.f) {
  std::normal_distribution<float> dist(0.f, 1.f);
  size_t off = blob.size();
  blob.resize(off + n);
  for (size_t i = 0; i < n; ++i) blob[off + i] = dist(rng) * scale + bias;
  entries.push_back({name, {off, n}});
}

static void commitSegment(const std::vector<float>& blob,
                          const std::vector<std::pair<std::string, std::pair<size_t, size_t>>>& entries) {
  Segment seg{};
  seg.deviceBytes = blob.size() * sizeof(float);
  CK(devMalloc(&seg.device, seg.deviceBytes));
  CK(cudaMemcpy(seg.device, blob.data(), seg.deviceBytes, cudaMemcpyHostToDevice));
  int segId = (int)M.segs.size();
  M.segs.push_back(std::move(seg));
  for (const auto& [name, span] : entries) {
    M.index[name] = Entry{'t', span.first, span.second, 0.0, segId, span.first, -1};
  }
}

static void resetModelState() {
  mg::release({ "sh." }, mg::FREE);
  forgetDerivedWeights();
  releaseScratch();
  for (auto& s : M.segs) { if (s.device) { CK(lfFree(s.device)); s.device = nullptr; } }
  M.segs.clear(); M.index.clear(); WF.clear(); WH.clear(); CONCAT.clear(); WLEN.clear();
}

int main(int argc, char** argv) {
  const int world = mg::gpusArg(argc, argv);
  if (world > 1) mg::launch(world);
  CB(cublasCreate(&H));
  CB(cublasSetStream(H, STREAM));
  printf("GPU world=%d cc=%d.%d fp8Tensor=%d\n", mg::WORLD, ccOf() / 10, ccOf() % 10, fp8Tensor() ? 1 : 0);

  std::mt19937 rng(2026);
  bool ok = true;

  // 1. In-place 1-byte FP8 plane transpose bit-exactness across edge cases (aligned4, scalar fallback,
  //    unaligned pointer, gc=0, gridDim.z > 65535 grid-stride loop) + single-GPU timing
  if (mg::WORLD == 1) {
    struct Case { int np; int gc; bool dual; int byteOff; };
    Case cases[] = {
      {0, 4, true, 0}, {1, 4, true, 0}, {16, 0, true, 0},
      {15, 3, false, 0}, {16, 4, true, 0}, {31, 5, true, 0},
      {32, 4, true, 0}, {32, 4, true, 1}, {33, 3, false, 0},
      {48, 7, true, 0}, {64, 4, true, 0}, {80, 9, true, 0},
      {96, 5, false, 0}, {128, 8, true, 0}, {256, 16, true, 0},
      {512, 16, true, 0}, {1040, 8, true, 0},
      {4, 40000, true, 0},  // totalPlanes=80000 > 65535: exercises grid-stride pid loop + trailing __syncthreads()
    };
    for (const auto& tc : cases) {
      const size_t plane = (size_t)tc.np * tc.np;
      const size_t total = std::max<size_t>(1, plane * tc.gc);
      const size_t allocBytes = total + (size_t)tc.byteOff;
      std::vector<uint8_t> hA(total), hB(total);
      for (size_t i = 0; i < total; ++i) {
        hA[i] = (uint8_t)((i * 131u + 17u) & 0xffu);
        hB[i] = (uint8_t)((i * 73u + 91u) & 0xffu);
      }
      uint8_t* rawA = dallocT<uint8_t>(allocBytes);
      uint8_t* rawB = tc.dual ? dallocT<uint8_t>(allocBytes) : nullptr;
      uint8_t* dA = rawA + tc.byteOff;
      uint8_t* dB = tc.dual ? (rawB + tc.byteOff) : nullptr;
      CK(cudaMemcpy(dA, hA.data(), total, cudaMemcpyHostToDevice));
      if (tc.dual) CK(cudaMemcpy(dB, hB.data(), total, cudaMemcpyHostToDevice));
      sh::launchTransposePlanesF8Inplace(dA, dB, tc.np, tc.gc);
      CK(cudaGetLastError());
      CK(cudaStreamSynchronize(STREAM));
      std::vector<uint8_t> oA(total), oB(total);
      CK(cudaMemcpy(oA.data(), dA, total, cudaMemcpyDeviceToHost));
      if (tc.dual) CK(cudaMemcpy(oB.data(), dB, total, cudaMemcpyDeviceToHost));
      bool eq = true;
      if (tc.gc == 0 || tc.np == 0) {
        eq = (oA == hA) && (!tc.dual || oB == hB);
      } else {
        for (int c = 0; c < tc.gc && eq; ++c) {
          for (int i = 0; i < tc.np && eq; ++i) {
            for (int j = 0; j < tc.np; ++j) {
              if (oA[(size_t)c * plane + (size_t)i * tc.np + j] != hA[(size_t)c * plane + (size_t)j * tc.np + i]) { eq = false; break; }
              if (tc.dual && oB[(size_t)c * plane + (size_t)i * tc.np + j] != hB[(size_t)c * plane + (size_t)j * tc.np + i]) { eq = false; break; }
            }
          }
        }
      }
      printf("transposePlanesF8 np=%-4d gc=%-5d dual=%d off=%d bitExact=%d\n",
             tc.np, tc.gc, tc.dual ? 1 : 0, tc.byteOff, eq ? 1 : 0);
      ok &= eq;
      CK(cudaFree(rawA));
      if (rawB) CK(cudaFree(rawB));
    }
    // Benchmark: vectorized 1-byte in-place transpose vs 2x full BF16 pair pushTransposeK (np=1024, C=128)
    {
      const int n = 1024, C = 128, gc = 128;
      const size_t planeBytes = (size_t)gc * n * n;
      uint8_t* dA = dallocT<uint8_t>(planeBytes);
      uint8_t* dB = dallocT<uint8_t>(planeBytes);
      CK(cudaMemset(dA, 1, planeBytes)); CK(cudaMemset(dB, 2, planeBytes));
      PAIR16 = true;
      mg::Shared& zA = mg::shared("sh.benchZ", (size_t)n * n * C * 2);
      mg::Shared& zT = mg::shared("sh.benchZT", (size_t)n * n * C * 2);
      float tF8Tr = timeMs([&] { sh::launchTransposePlanesF8Inplace(dA, dB, n, gc); }, 3, 20);
      float tPair2Tr = timeMs([&] {
        sh::transpose(zA, zT, n, C);
        sh::transpose(zT, zA, n, C);
      }, 3, 20);
      printf("transpose bench (n=1024, C=128): 2x pair z<->zT %.3f ms -> in-place F8 planes %.3f ms (%.2fx)\n",
             tPair2Tr, tF8Tr, tPair2Tr / tF8Tr);
      PAIR16 = false;
      CK(cudaFree(dA)); CK(cudaFree(dB));
      mg::release({ "sh.bench" }, mg::FREE);
    }
  }

  // 2. End-to-end sh::triangleOn<__nv_fp8_e4m3>(incoming=true) vs transpose -> outgoing -> transpose AND BF16 incoming
  if (mg::minOverRanks(fp8Tensor() ? 1 : 0) == 1) {
    std::normal_distribution<float> dist(0.f, 1.f);
    struct TriCase { int n; int C; bool divide; bool useMask; bool bench; };
    std::vector<TriCase> tcases;
    if (mg::WORLD == 1) {
      tcases = {
        {128, 128, false, false, false},
        {144, 128, true,  true,  false},  // non-multiple of 32 + partial symmetric pair mask
        {140, 128, false, false, false},  // n < np (padded rows/cols)
        {512, 128, false, false, true},
        {144, 256, true,  true,  false},
        {512, 256, false, false, true},
      };
    } else {
      tcases = {
        {512,  128, false, false, true},
        {1025, 128, false, false, true},
        {1441, 128, true,  true,  true},  // unequal 16-row rank split (WORLD=2: 736/705) + mask
        {512,  256, false, false, true},
      };
    }
    for (const auto& tc : tcases) {
      const int n = tc.n, C = tc.C;
      const std::string pre = "tri_c" + std::to_string(C) + "_n" + std::to_string(n);
      std::vector<float> blob;
      std::vector<std::pair<std::string, std::pair<size_t, size_t>>> entries;
      const float ws = 1.f / sqrtf((float)C);
      addWeight(blob, entries, pre + ".projection",          (size_t)C * 2 * C, rng, ws);
      addWeight(blob, entries, pre + ".gate",                (size_t)C * 2 * C, rng, ws);
      addWeight(blob, entries, pre + ".gatingLinear",        (size_t)C * C,     rng, ws);
      addWeight(blob, entries, pre + ".leftNormInputScale",  C,                 rng, 0.1f, 1.f);
      addWeight(blob, entries, pre + ".leftNormInputOffset", C,                 rng, 0.05f, 0.f);
      addWeight(blob, entries, pre + ".centerNormScale",     C,                 rng, 0.1f, 1.f);
      addWeight(blob, entries, pre + ".centerNormOffset",    C,                 rng, 0.05f, 0.f);
      addWeight(blob, entries, pre + ".outputProjection",    (size_t)C * C,     rng, ws);
      commitSegment(blob, entries);

      int lo, hi; sh::rowsOf(n, mg::RANK, lo, hi);
      const int rowsHere = sh::storedRows(n, mg::RANK);
      const size_t maxElems = (size_t)sh::maxStored(n) * n * C;
      const size_t localElems = (size_t)rowsHere * n * C;
      std::vector<P16> hZ((size_t)n * n * C);
      for (size_t i = 0; i < hZ.size(); ++i) hZ[i] = f1p(dist(rng) * 0.5f);
      const P16* hSlice = localElems ? (hZ.data() + (size_t)lo * n * C) : nullptr;

      float* dMask = nullptr;
      if (tc.useMask) {
        std::vector<float> hTok(n, 1.f);
        for (int i = n - 12; i < n; ++i) hTok[i] = 0.f;
        std::vector<float> hM((size_t)n * n);
        for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) hM[(size_t)i * n + j] = hTok[i] * hTok[j];
        dMask = upload(hM.data(), (size_t)n * n);
      }

      PAIR16 = true;
      mg::Shared& zDirect = mg::shared("sh.td", maxElems * 2);
      mg::Shared& zRef    = mg::shared("sh.tr", maxElems * 2);
      mg::Shared& zT      = mg::shared("sh.tzT", maxElems * 2);
      mg::Shared& zBf16   = mg::shared("sh.tbf", maxElems * 2);
      CK(cudaMemset(zDirect.local, 0, maxElems * 2));
      CK(cudaMemset(zRef.local,    0, maxElems * 2));
      CK(cudaMemset(zBf16.local,   0, maxElems * 2));
      if (localElems) {
        CK(cudaMemcpy(zDirect.local, hSlice, localElems * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(zRef.local,    hSlice, localElems * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(zBf16.local,   hSlice, localElems * 2, cudaMemcpyHostToDevice));
      }
      mg::barrier();

      // Direct FP8 incoming (no z^T transpose)
      sh::triangleOn<__nv_fp8_e4m3>(zDirect, dMask, n, C, pre, tc.divide, /*incoming=*/true);
      CK(cudaGetLastError());
      // Pre-PR fallback: transpose -> FP8 outgoing -> transpose
      sh::transpose(zRef, zT, n, C);
      sh::triangleOn<__nv_fp8_e4m3>(zT, dMask, n, C, pre, tc.divide, /*incoming=*/false);
      sh::transpose(zT, zRef, n, C);
      CK(cudaGetLastError());
      // Direct BF16 incoming ground truth
      sh::triangleOn<__nv_bfloat16>(zBf16, dMask, n, C, pre, tc.divide, /*incoming=*/true);
      CK(cudaGetLastError());
      CK(cudaStreamSynchronize(STREAM));

      std::vector<P16> oDirect(localElems), oRef(localElems), oBf16(localElems);
      if (localElems) {
        CK(cudaMemcpy(oDirect.data(), zDirect.local, localElems * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(oRef.data(),    zRef.local,    localElems * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(oBf16.data(),   zBf16.local,   localElems * 2, cudaMemcpyDeviceToHost));
      }

      float mxRef = 0.f, mxBf = 0.f; bool finRef = true, finBf = true;
      double rVsOldF8 = localElems ? relRmsP16(oRef, oDirect, mxRef, finRef) : 0.0;
      double rVsBf16  = localElems ? relRmsP16(oBf16, oDirect, mxBf, finBf) : 0.0;
      bool passLocal = finRef && finBf && rVsOldF8 < 2e-3 && rVsBf16 < 3e-2;
      if (!passLocal) {
        fprintf(stderr, "rank %d triangleOn<F8> FAIL n=%d C=%d finRef=%d finBf=%d rOld=%.2e rBf16=%.2e\n",
                mg::RANK, n, C, finRef ? 1 : 0, finBf ? 1 : 0, rVsOldF8, rVsBf16);
      }
      bool pass = (mg::minOverRanks(passLocal ? 1 : 0) == 1);
      if (tc.bench) {
        float tOld = timeMs([&] {
          sh::transpose(zRef, zT, n, C);
          sh::triangleOn<__nv_fp8_e4m3>(zT, dMask, n, C, pre, tc.divide, false);
          sh::transpose(zT, zRef, n, C);
        }, 3, 15);
        float tNew = timeMs([&] {
          sh::triangleOn<__nv_fp8_e4m3>(zDirect, dMask, n, C, pre, tc.divide, true);
        }, 3, 15);
        printf("triangleOn<F8> in world=%d n=%-4d C=%-3d div=%d m=%d rOld=%.2e rBf16=%.2e ok=%d  %.3f -> %.3f ms (%.2fx)\n",
               mg::WORLD, n, C, tc.divide ? 1 : 0, tc.useMask ? 1 : 0, rVsOldF8, rVsBf16, pass ? 1 : 0, tOld, tNew, tOld / tNew);
      } else {
        printf("triangleOn<F8> in world=%d n=%-4d C=%-3d div=%d m=%d rOld=%.2e rBf16=%.2e ok=%d\n",
               mg::WORLD, n, C, tc.divide ? 1 : 0, tc.useMask ? 1 : 0, rVsOldF8, rVsBf16, pass ? 1 : 0);
      }
      ok &= pass;

      PAIR16 = false;
      if (dMask) CK(cudaFree(dMask));
      resetModelState();
    }
  }

  // 3. End-to-end overlapped sh::columnAttentionRing vs serial reference (strict bitEq, n < XC empty chunks,
  //    masked flashGrid<half> path, back-to-back multi-call parity, multi-subchunk ev(1) pushS overlap, and
  //    WORLD=2 unequal rank event counts at common mg::fence())
  {
    std::normal_distribution<float> dist(0.f, 1.f);
    struct RingCase { int n; bool swap; bool useMask; int calls; bool bench; };
    std::vector<RingCase> rcases;
    if (mg::WORLD == 1) {
      rcases = {
        {5,    false, false, 2, false},  // n < XC=8: cols==0 / pushes==0 chunks + back-to-back calls
        {64,   false, true,  2, false},  // MASK_ALL_ONES=false + non-null mask (flashGrid<half> path) + back-to-back calls
        {137,  true,  false, 2, false},  // non-multiple of 8/16, unequal XC chunks + back-to-back calls
        {512,  false, false, 1, true},
        {1025, true,  false, 2, true},   // P=129 > R=127 (CHUNK in elems): pushes=[2,2,2,2,2,2,2,1] -> ev(1) + pushS overlap + 1-push tail
      };
    } else {
      rcases = {
        {137,  true,  false, 2, false},  // odd n, unequal chunks, back-to-back
        {1025, true,  false, 2, true},   // multi-GPU back-to-back + timing
        {1441, true,  false, 2, true},   // WORLD=2: 736/705 split -> rank 0 P=92 (90+2, 2 pushes), rank 1 P=89 (1 push) -> unequal events at common fence
      };
    }
    const int C = 128, heads = 4, D = 32, Wd = heads * D, factor = 4, I = C * factor;
    for (const auto& tc : rcases) {
      const int n = tc.n;
      const std::string pre = "pa2_n" + std::to_string(n) + (tc.swap ? "_s1" : "_s0") + (tc.useMask ? "_m1" : "_m0");
      const std::string tpre = "pt_n" + std::to_string(n) + (tc.swap ? "_s1" : "_s0") + (tc.useMask ? "_m1" : "_m0");
      std::vector<float> blob;
      std::vector<std::pair<std::string, std::pair<size_t, size_t>>> entries;
      const float ws = 1.f / sqrtf((float)C);
      addWeight(blob, entries, pre + ".actNormScale",        C,               rng, 0.1f, 1.f);
      addWeight(blob, entries, pre + ".actNormOffset",       C,               rng, 0.05f, 0.f);
      addWeight(blob, entries, pre + ".pairBiasProjection",  (size_t)C * heads, rng, ws);
      addWeight(blob, entries, pre + ".qProjection",         (size_t)C * Wd,  rng, ws);
      addWeight(blob, entries, pre + ".kProjection",         (size_t)C * Wd,  rng, ws);
      addWeight(blob, entries, pre + ".vProjection",         (size_t)C * Wd,  rng, ws);
      addWeight(blob, entries, pre + ".gatingQuery",         (size_t)C * Wd,  rng, ws);
      addWeight(blob, entries, pre + ".outputProjection",    (size_t)Wd * C,  rng, ws);
      addWeight(blob, entries, tpre + ".inputLayerNormScale",  C,               rng, 0.1f, 1.f);
      addWeight(blob, entries, tpre + ".inputLayerNormOffset", C,               rng, 0.05f, 0.f);
      addWeight(blob, entries, tpre + ".transition1",          (size_t)C * 2 * I, rng, ws);
      addWeight(blob, entries, tpre + ".transition2",          (size_t)I * C,     rng, 1.f / sqrtf((float)I));
      commitSegment(blob, entries);

      int lo, hi; sh::rowsOf(n, mg::RANK, lo, hi);
      const int rowsHere = sh::storedRows(n, mg::RANK);
      const int XC = 8;
      const int P = (rowsHere + XC - 1) / XC;
      const size_t R = std::max<size_t>(1, std::min<size_t>(std::max(P, 1), CHUNK / ((size_t)n * 4 * Wd)));
      bool schedOk = true;
      if (mg::WORLD == 1 && n == 1025) schedOk = (P == 129 && R == 127);
      if (mg::WORLD == 2 && n == 1441) {
        if (mg::RANK == 0) schedOk = (rowsHere == 736 && P == 92 && R == 90);
        if (mg::RANK == 1) schedOk = (rowsHere == 705 && P == 89 && R == 89);
      }

      const size_t maxElems = (size_t)sh::maxStored(n) * n * C;
      const size_t localElems = (size_t)rowsHere * n * C;
      std::vector<P16> hZ((size_t)n * n * C);
      for (size_t i = 0; i < hZ.size(); ++i) hZ[i] = f1p(dist(rng) * 0.5f);
      const P16* hSlice = localElems ? (hZ.data() + (size_t)lo * n * C) : nullptr;

      float* dMask = nullptr;
      if (tc.useMask) {
        std::vector<float> hM((size_t)n * n, 1.f);
        for (int i = 0; i < n; ++i) for (int j = std::max(0, n - 7); j < n; ++j) hM[(size_t)i * n + j] = 0.f;
        dMask = upload(hM.data(), (size_t)n * n);
      }

      PAIR16 = true;
      MASK_ALL_ONES = !tc.useMask;
      mg::Shared& zOpt = mg::shared("sh.ropt", maxElems * 2);
      mg::Shared& zRef = mg::shared("sh.rref", maxElems * 2);
      CK(cudaMemset(zOpt.local, 0, maxElems * 2));
      CK(cudaMemset(zRef.local, 0, maxElems * 2));
      if (localElems) {
        CK(cudaMemcpy(zOpt.local, hSlice, localElems * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(zRef.local, hSlice, localElems * 2, cudaMemcpyHostToDevice));
      }
      mg::barrier();

      // Run all tc.calls truly back-to-back on zOpt first (no interleaved serial ref or barriers between calls),
      // then run tc.calls on the pre-PR serial reference zRef.
      for (int c = 0; c < tc.calls; ++c) {
        sh::columnAttentionRing(zOpt, dMask, n, C, heads, D, pre, tc.swap, tpre, factor);
        CK(cudaGetLastError());
      }
      for (int c = 0; c < tc.calls; ++c) {
        columnAttentionRingSerialRef(zRef, dMask, n, C, heads, D, pre, tc.swap, tpre, factor);
        CK(cudaGetLastError());
      }
      CK(cudaStreamSynchronize(STREAM));

      std::vector<P16> oOpt(localElems), oRef(localElems);
      if (localElems) {
        CK(cudaMemcpy(oOpt.data(), zOpt.local, localElems * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(oRef.data(), zRef.local, localElems * 2, cudaMemcpyDeviceToHost));
      }
      bool bitEqLocal = (localElems == 0) || (memcmp(oOpt.data(), oRef.data(), localElems * 2) == 0);
      float mx = 0.f; bool finLocal = true;
      double rrms = localElems ? relRmsP16(oRef, oOpt, mx, finLocal) : 0.0;
      bool passLocal = schedOk && finLocal && bitEqLocal;
      if (!passLocal) {
        fprintf(stderr, "rank %d columnAttentionRing FAIL n=%d rows=%d P=%d R=%zu schedOk=%d fin=%d bitEq=%d rrms=%.2e\n",
                mg::RANK, n, rowsHere, P, R, schedOk ? 1 : 0, finLocal ? 1 : 0, bitEqLocal ? 1 : 0, rrms);
      }
      bool schedAll = (mg::minOverRanks(schedOk ? 1 : 0) == 1);
      bool bitEq = (mg::minOverRanks(bitEqLocal ? 1 : 0) == 1);
      bool pass = (mg::minOverRanks(passLocal ? 1 : 0) == 1);
      if (tc.bench) {
        float tOld = timeMs([&] { columnAttentionRingSerialRef(zRef, dMask, n, C, heads, D, pre, tc.swap, tpre, factor); }, 2, 8);
        float tNew = timeMs([&] { sh::columnAttentionRing(zOpt, dMask, n, C, heads, D, pre, tc.swap, tpre, factor); }, 2, 8);
        printf("columnAttentionRing world=%d n=%-4d P=%d R=%zu swap=%d m=%d calls=%d sched=%d bitEq=%d rrms=%.2e ok=%d  %.3f -> %.3f ms (%.2fx)\n",
               mg::WORLD, n, P, R, tc.swap ? 1 : 0, tc.useMask ? 1 : 0, tc.calls, schedAll ? 1 : 0, bitEq ? 1 : 0, rrms, pass ? 1 : 0, tOld, tNew, tOld / tNew);
      } else {
        printf("columnAttentionRing world=%d n=%-4d P=%d R=%zu swap=%d m=%d calls=%d sched=%d bitEq=%d rrms=%.2e ok=%d\n",
               mg::WORLD, n, P, R, tc.swap ? 1 : 0, tc.useMask ? 1 : 0, tc.calls, schedAll ? 1 : 0, bitEq ? 1 : 0, rrms, pass ? 1 : 0);
      }
      ok &= pass;

      PAIR16 = false;
      MASK_ALL_ONES = false;
      if (dMask) CK(cudaFree(dMask));
      resetModelState();
    }
  }

  // Clean teardown for --leak-check full (and clean multi-GPU IPC/segment teardown)
  resetModelState();
  const bool allOk = (mg::minOverRanks(ok ? 1 : 0) == 1);
  if (mg::WORLD > 1) {
    // Release all remaining shared buffers (including "mg.flags" pinning sg[0]), closing peer IPC handles
    // and freeing every rank's shared segments after no further mg::fence() will run.
    mg::release({ "" }, mg::FREE);
  }
  trimPool();
  CB(cublasDestroy(H));
  H = nullptr;
  if (mg::WORLD > 1) {
    mg::barrier();
    if (mg::RANK != 0) mg::leave();
    mg::finish();
  }
  printf("ALL_TESTS_OK=%d\n", allOk ? 1 : 0);
  return allOk ? 0 : 1;
}
