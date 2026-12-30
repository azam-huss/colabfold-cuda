// mx8grid12host.cuh - host dispatcher, capture-safe per-weight cache, and L2-aware scratch management for mx8grid12_tu.cu.
// Included inside pairtrack.cuh ONLY when LF_MXFP8_GRID_SM12 != 0 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "mx8grid12.h"
#if LF_MXFP8_GRID_SM12 && defined(LF_AF3_MAIN_TU)
namespace mx8g12 {

struct Packed {
  uint8_t* w8 = nullptr;
  uint16_t* sfW = nullptr;
  CUtensorMap tmW{};
#if LF_MXFP8_GRID_1P256_SM12 || LF_MXFP8_GRID_1PWIDE_SM12
  CUtensorMap tmW64{};
  bool hasTmW64 = false;
#endif
  const half* wSrc = nullptr;
  int K = 0, N = 0;
};

inline bool supportedK(int K) {
  return K == 256 || K == 320 || K == 384 || K == 448 || K == 512;
}

inline bool isConfPrefix(const std::string& pre) {
  return pre.compare(0, 11, "confidence.") == 0 || pre.compare(0, 14, "ddeConfidence.") == 0;
}

inline bool ensureReady(unsigned*& ovfOut) {
  static LF_TLS int state = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (state < 0) {
    if (capturingNow()) return false;
    state = ready() ? 1 : 0;
    if (state) { ovf = fl90::pvOvfDev(); if (!ovf) state = 0; }
  }
  if (!state || !ovf) return false;
  ovfOut = ovf;
  return true;
}

inline const Packed* packedWeights(const std::string& key, const half* W, int K, int N, unsigned* ovf) {
  static LF_TLS std::map<std::string, Packed> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, v] : cache) {
        if (v.w8) CK(cudaFree(v.w8));
        if (v.sfW) CK(cudaFree(v.sfW));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end() && it->second.wSrc == W && it->second.K == K && it->second.N == N)
    return &it->second;
  if (it != cache.end()) {
    CaptureRelaxed scope;
    if (it->second.w8) CK(cudaFree(it->second.w8));
    if (it->second.sfW) CK(cudaFree(it->second.sfW));
    cache.erase(it);
  }
  const int nT = (N + 127) >> 7;
  const int nk64 = K >> 6;
  Packed p{};
  p.wSrc = W; p.K = K; p.N = N;
  CK(keptMalloc(&p.w8, (size_t)nT * 128 * (size_t)K));
  CK(keptMalloc(&p.sfW, (size_t)nT * (size_t)nk64 * 128 * sizeof(uint16_t)));
  if (!encodeWeightMap(&p.tmW, p.w8, K, N)) {
    CaptureRelaxed scope;
    CK(cudaFree(p.w8));
    CK(cudaFree(p.sfW));
    return nullptr;
  }
#if LF_MXFP8_GRID_1P256_SM12 || LF_MXFP8_GRID_1PWIDE_SM12
  const bool want1P =
#if LF_MXFP8_GRID_1P256_SM12
      (K == 256) ||
#endif
#if LF_MXFP8_GRID_1PWIDE_SM12
      (K == 320 || K == 384) ||
#endif
      false;
  if (want1P) p.hasTmW64 = encodeWeightMap64(&p.tmW64, p.w8, K, N);
#endif
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    packWeights(W, p.w8, p.sfW, K, N, ovf, STREAM);
    CK(cudaGetLastError());
    pdlMarkPack();
  } else {
    CaptureRelaxed scope;
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    packWeights(W, p.w8, p.sfW, K, N, ovf, side);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(side));
  }
  return &(cache[key] = p);
}

inline int chunkRows(size_t prs, int K, int N, bool isOut) {
  static LF_TLS int sms = 0;
  static LF_TLS size_t l2Bytes = 0;
  if (!sms) {
    int dev = 0, s = 0, l2 = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev));
    sms = s > 0 ? s : 64;
    l2Bytes = l2 > 0 ? (size_t)l2 : (size_t)(24u * 1024u * 1024u);
  }
  const size_t budget = std::max<size_t>(4ull * 1024 * 1024, isOut ? l2Bytes / 6u : l2Bytes / 3u);
  const size_t nT = (size_t)((N + 127) / 128);
  const size_t waveTiles = std::max<size_t>(1, ((size_t)2 * (size_t)sms + nT - 1) / nT);
  const size_t maxTiles = std::max<size_t>(1, (budget / (size_t)K) / 128u);
  const size_t chunkTiles = (maxTiles >= waveTiles) ? (maxTiles / waveTiles) * waveTiles : maxTiles;
  const size_t ch = std::min<size_t>(std::max<size_t>(128, chunkTiles * 128u), 65536u);
  return (int)std::min<size_t>(prs, ch);
}

#if LF_MXFP8_GRID_1P256_SM12
// Require >= 1.5 full 2-CTA/SM waves so small grids (e.g. n=256 on 188 SMs) avoid a 2nd-wave tail vs 2-pass.
inline bool can1P256(size_t prs) {
  const int sms = gemm16Sms();
  return sms > 0 && ((prs + 127u) >> 7) >= (size_t)sms * 3u && fitsSmem(SMEM_1P256);
}
#endif
#if LF_MXFP8_GRID_1PBIG_SM12
// 1-CTA/SM BN=128 single-pass wide gridIn for sm_120 (C in {320, 384, 512}, plus C=448 & sm_121 under 1PBIG_EXT):
// Require >= 3 full 1-CTA/SM waves so short 2-wave grids stay on 2-pass:
//   C=320, 384 (BM=192): n >= 329 on 188 SMs (ceil(329^2/192) = 564 == 3*188).
//   C=448, 512 (BM=128): n >= 269 on 188 SMs (ceil(269^2/128) = 566 >= 3*188).
inline bool can1PBig(size_t prs, int C) {
#if LF_MXFP8_GRID_1PBIG_EXT_SM12
  if (ccOf() != 120 && ccOf() != 121) return false;
  if (C != 320 && C != 384 && C != 448 && C != 512) return false;
#else
  if (ccOf() != 120) return false;
  if (C != 320 && C != 384 && C != 512) return false;
#endif
  const int sms = gemm16Sms();
  if (sms <= 0 || !fitsSmem(smem1PBig(C))) return false;
  const size_t bm = (C == 448 || C == 512) ? 128u : 192u;
  return ((prs + bm - 1u) / bm) >= (size_t)sms * 3u;
}
#endif
#if LF_MXFP8_GRID_1PWIDE_SM12
// Require >= 2.5 full 2-CTA/SM waves (N <= 512, n >= 301 on 188 SMs) or >= 3.5 full waves (N > 512, n >= 356 on 188 SMs)
// so short grids stay on 2-pass (which splits across nT weight tiles) while medium/long grids take 0-scratch 1-pass.
inline bool can1PWide(size_t prs, int C, int N) {
  const int sms = gemm16Sms();
  const size_t minCtas = (size_t)sms * (N <= 512 ? 5u : 7u);
  return sms > 0 && ((prs + 95u) / 96u) >= minCtas && fitsSmem(smem1PWide(C));
}
#endif

inline bool canPairIn(const std::string& pre, const float* pair, int n, int C, int Wd, int heads, size_t pairs) {
  if (!PAIR16 || !MXFP8_WIDE_MODEL || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || isConfPrefix(pre)) return false;
  if (C < LF_MXFP8_GRID_MIN_C || !supportedK(C) || Wd <= 0 || (4 * Wd) % 64 != 0) return false;
  if (heads <= 0 || heads > 16 || n <= 0 || pairs < 16384 || pairs > (size_t)UINT32_MAX) return false;
  if (!pair || (((uintptr_t)pair) & 15u) != 0 || !fitsSmem(SMEM)) return false;
  if ((((uintptr_t)W(pre + ".actNormScale") | (uintptr_t)W(pre + ".actNormOffset")) & 7u) != 0) return false;
  if (hasW(pre + ".gatingQueryBias") && (((uintptr_t)W(pre + ".gatingQueryBias")) & 7u) != 0) return false;
  const std::string qk = qkvgWeight(pre, C, Wd, true);
  if (lenW(qk) != (size_t)C * (size_t)(4 * Wd)) return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  return packedWeights(pre + ".mx8gi12", Wh(qk), C, 4 * Wd, ovf) != nullptr;
}

inline bool runGridInPair(const std::string& pre, const float* pair,
                          const float* lnScale, const float* lnOffset,
                          const half* Wqkvg, const float* gateBias, half* qkvgOut,
                          int n, size_t r0, size_t rows, int C, int Wd, bool tr) {
  const size_t prs = rows * (size_t)n;
  if (!PAIR16 || !MXFP8_WIDE_MODEL || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || isConfPrefix(pre)) return false;
  if (C < LF_MXFP8_GRID_MIN_C || !supportedK(C) || Wd <= 0 || (4 * Wd) % 64 != 0) return false;
  if (!pair || !lnScale || !lnOffset || !Wqkvg || !qkvgOut || prs == 0 || prs > (size_t)UINT32_MAX) return false;
  if ((((uintptr_t)pair | (uintptr_t)qkvgOut) & 15u) != 0) return false;
  if ((((uintptr_t)lnScale | (uintptr_t)lnOffset) & 7u) != 0) return false;
  if (gateBias && (((uintptr_t)gateBias) & 7u) != 0) return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const Packed* p = packedWeights(pre + ".mx8gi12", Wqkvg, C, 4 * Wd, ovf);
  if (!p) return false;

  const int N = 4 * Wd;
#if LF_MXFP8_GRID_1P256_SM12
  if (C == 256 && p->hasTmW64 && can1P256(prs)) {
    if (launchGridInPair1P256(tr, pair, lnScale, lnOffset, &p->tmW64, p->sfW, gateBias, qkvgOut,
                              n, r0, rows, N, Wd, ovf, STREAM)) {
      fl90::PV_HACC_USED = true;
      return true;
    }
  }
#endif
#if LF_MXFP8_GRID_1PBIG_SM12
#if LF_MXFP8_GRID_1PBIG_EXT_SM12
  if ((C == 320 || C == 384 || C == 448 || C == 512) && can1PBig(prs, C)) {
#else
  if ((C == 320 || C == 384 || C == 512) && can1PBig(prs, C)) {
#endif
    CK(cudaGetLastError());
    if (launchGridInPair1PBig(C, tr, pair, lnScale, lnOffset, &p->tmW, p->sfW, gateBias, qkvgOut,
                              n, r0, rows, N, Wd, ovf, STREAM)) {
      fl90::PV_HACC_USED = true;
      return true;
    }
    CK(cudaGetLastError());
  }
#endif
#if LF_MXFP8_GRID_1PWIDE_SM12
  if ((C == 320 || C == 384) && p->hasTmW64 && can1PWide(prs, C, N)) {
    CK(cudaGetLastError());
    if (launchGridInPair1PWide(C, tr, pair, lnScale, lnOffset, &p->tmW64, p->sfW, gateBias, qkvgOut,
                               n, r0, rows, N, Wd, ovf, STREAM)) {
      fl90::PV_HACC_USED = true;
      return true;
    }
    CK(cudaGetLastError());
  }
#endif
  const int rChunk = chunkRows(prs, C, N, false);
  const int allocPad = (rChunk + 127) & ~127;
  uint8_t* x8 = scratch<uint8_t>("grid.mx8x", (size_t)allocPad * (size_t)C);
  uint16_t* sfX = scratch<uint16_t>("grid.mx8sfx", (size_t)(C >> 6) * (size_t)allocPad);
  if ((((uintptr_t)x8) & 15u) != 0) return false;

  const bool ok = launchGridInPair(C, tr, pair, lnScale, lnOffset, &p->tmW, p->sfW, gateBias, qkvgOut,
                                   x8, sfX, n, r0, rows, N, Wd, rChunk, ovf, STREAM);
  if (ok) fl90::PV_HACC_USED = true;
  return ok;
}

inline bool runGridInAct(const std::string& pre, const half* act, const half* Wqkvg,
                         const float* gateBias, half* qkvgOut, size_t prs, int C, int Wd) {
  if (!MXFP8_WIDE_MODEL || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
  if (ccOf() == 121 && C < 320) return false;  // Gate-0 GB10: ACT C=256 is 0.93x (PairIn still wins 1.5x!)
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || isConfPrefix(pre)) return false;
  if (C < LF_MXFP8_GRID_MIN_C || !supportedK(C) || Wd <= 0 || (4 * Wd) % 64 != 0) return false;
  if (!act || !Wqkvg || !qkvgOut || prs < 16384 || !fitsSmem(SMEM)) return false;
  if ((((uintptr_t)act | (uintptr_t)qkvgOut) & 15u) != 0) return false;
  if (gateBias && (((uintptr_t)gateBias) & 7u) != 0) return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const Packed* p = packedWeights(pre + ".mx8gi12", Wqkvg, C, 4 * Wd, ovf);
  if (!p) return false;

  const int N = 4 * Wd;
  const int rChunk = chunkRows(prs, C, N, false);
  const int allocPad = (rChunk + 127) & ~127;
  uint8_t* x8 = scratch<uint8_t>("grid.mx8x", (size_t)allocPad * (size_t)C);
  uint16_t* sfX = scratch<uint16_t>("grid.mx8sfx", (size_t)(C >> 6) * (size_t)allocPad);
  if ((((uintptr_t)x8) & 15u) != 0) return false;

  const bool ok = launchGridInAct(C, act, &p->tmW, p->sfW, gateBias, qkvgOut,
                                  x8, sfX, prs, N, Wd, rChunk, ovf, STREAM);
  if (ok) fl90::PV_HACC_USED = true;
  return ok;
}

inline bool runGridOutTrChunk(const std::string& pre, const P16* g16, const half* Wout,
                              float* pairRaw, int C, int Wd, int n, size_t r0, size_t rows) {
  const size_t prs = rows * (size_t)n;
  if (!PAIR16 || !MXFP8_WIDE_MODEL || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || isConfPrefix(pre)) return false;
  if (C < LF_MXFP8_GRID_MIN_C || C <= 0 || (C % 64) != 0 || !supportedK(Wd)) return false;
  if (!g16 || !Wout || !pairRaw || n <= 0 || rows == 0 || rows >= (size_t)n) return false;
  if (prs < 16384 || prs > (size_t)INT32_MAX || !fitsSmem(SMEM)) return false;
  if (lenW(pre + ".outputProjection") != (size_t)Wd * (size_t)C) return false;
  if ((((uintptr_t)g16 | (uintptr_t)pairRaw) & 15u) != 0) return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const Packed* p = packedWeights(pre + ".mx8go12", Wout, Wd, C, ovf);
  if (!p) return false;

  const int rChunk = chunkRows(prs, Wd, C, true);
  const int allocPad = (rChunk + 127) & ~127;
  uint8_t* x8 = scratch<uint8_t>("grid.mx8x", (size_t)allocPad * (size_t)Wd);
  uint16_t* sfX = scratch<uint16_t>("grid.mx8sfx", (size_t)(Wd >> 6) * (size_t)allocPad);
  if ((((uintptr_t)x8) & 15u) != 0) return false;

  const bool ok = launchGridOutTrChunk(Wd, g16, &p->tmW, p->sfW, pairRaw, x8, sfX,
                                       C, n, r0, rows, rChunk, ovf, STREAM);
  if (ok) fl90::PV_HACC_USED = true;
  return ok;
}

#if LF_MXFP8_GRID_BIAS_SM12
struct PackedBias {
  half* wbT = nullptr;
  const half* wSrc = nullptr;
  int C = 0, heads = 0, hPad = 0;
};

inline const PackedBias* packedBiasWeights(const std::string& key, const half* Wb, int C, int heads, unsigned* ovf) {
  static LF_TLS std::map<std::string, PackedBias> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, v] : cache) {
        if (v.wbT) CK(cudaFree(v.wbT));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end() && it->second.wSrc == Wb && it->second.C == C && it->second.heads == heads)
    return &it->second;
  if (it != cache.end()) {
    CaptureRelaxed scope;
    if (it->second.wbT) CK(cudaFree(it->second.wbT));
    cache.erase(it);
  }
  const int hPad = heads <= 4 ? 4 : (heads <= 8 ? 8 : (heads <= 12 ? 12 : 16));
  PackedBias p{};
  p.wSrc = Wb; p.C = C; p.heads = heads; p.hPad = hPad;
  CK(keptMalloc(&p.wbT, (size_t)hPad * (size_t)C * sizeof(half)));
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    packBiasWeights(Wb, p.wbT, C, heads, hPad, ovf, STREAM);
    CK(cudaGetLastError());
    pdlMarkPack();
  } else {
    CaptureRelaxed scope;
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    packBiasWeights(Wb, p.wbT, C, heads, hPad, ovf, side);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(side));
  }
  return &(cache[key] = p);
}

inline bool canFuseBias(const std::string& pre, int C, int heads, int n, int stride, const half* bias) {
  if (!PAIR16 || !MXFP8_WIDE_MODEL || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || isConfPrefix(pre)) return false;
  if (C < LF_MXFP8_GRID_MIN_C || !supportedK(C) || heads <= 0 || heads > 16) return false;
  if (n <= 0 || stride < n || (stride & 7) != 0 || !bias || (((uintptr_t)bias) & 15u) != 0) return false;
  const std::string bp = pre + ".pairBiasProjection";
  if (!hasW(bp) || lenW(bp) != (size_t)C * (size_t)heads) return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  return packedBiasWeights(pre + ".mx8gb12", Wh(bp), C, heads, ovf) != nullptr;
}

inline bool runGridInPairBias(const std::string& pre, const float* pair,
                              const float* lnScale, const float* lnOffset,
                              const half* Wqkvg, const float* gateBias, half* qkvgOut,
                              const half* Wb, half* biasOut, int heads, int biasStride, bool biasSwap, float biasScale,
                              int n, size_t rows, int C, int Wd, bool tr) {
  const size_t prs = rows * (size_t)n;
  if (!PAIR16 || !MXFP8_WIDE_MODEL || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || isConfPrefix(pre)) return false;
  if (C < LF_MXFP8_GRID_MIN_C || !supportedK(C) || Wd <= 0 || (4 * Wd) % 64 != 0) return false;
  if (!pair || !lnScale || !lnOffset || !Wqkvg || !qkvgOut || !Wb || !biasOut) return false;
  if (heads <= 0 || heads > 16 || n <= 0 || biasStride < n || (biasStride & 7) != 0) return false;
  if (rows != (size_t)n || prs > (size_t)UINT32_MAX) return false;
  if ((((uintptr_t)pair | (uintptr_t)qkvgOut | (uintptr_t)biasOut) & 15u) != 0) return false;
  if ((((uintptr_t)lnScale | (uintptr_t)lnOffset) & 7u) != 0) return false;
  if (gateBias && (((uintptr_t)gateBias) & 7u) != 0) return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const Packed* p = packedWeights(pre + ".mx8gi12", Wqkvg, C, 4 * Wd, ovf);
  const PackedBias* pb = packedBiasWeights(pre + ".mx8gb12", Wb, C, heads, ovf);
  if (!p || !pb) return false;

  const int N = 4 * Wd;
#if LF_MXFP8_GRID_1P256_SM12
  if (C == 256 && heads <= 8 && p->hasTmW64 && can1P256(prs)) {
    if (launchGridInPairBias1P256(tr, pair, lnScale, lnOffset, &p->tmW64, p->sfW, gateBias, qkvgOut,
                                  pb->wbT, biasOut, heads, biasStride, biasSwap, biasScale,
                                  n, N, Wd, ovf, STREAM)) {
      fl90::PV_HACC_USED = true;
      return true;
    }
  }
#endif
#if LF_MXFP8_GRID_1PBIG_SM12
#if LF_MXFP8_GRID_1PBIG_EXT_SM12
  const bool extHeadOk = (C == 384) ? (heads <= 12) : (heads <= 16);
  const bool extLenOk = (heads <= 8) || (C == 448 || C == 512) || (n >= LF_MXFP8_GRID_1PBIG_H12_MIN_N);
  if ((C == 320 || C == 384 || C == 448 || C == 512) && extHeadOk && extLenOk && can1PBig(prs, C)) {
#else
  if ((C == 320 || C == 384 || C == 512) && heads <= 8 && can1PBig(prs, C)) {
#endif
    CK(cudaGetLastError());
    if (launchGridInPairBias1PBig(C, tr, pair, lnScale, lnOffset, &p->tmW, p->sfW, gateBias, qkvgOut,
                                  pb->wbT, biasOut, heads, biasStride, biasSwap, biasScale,
                                  n, N, Wd, ovf, STREAM)) {
      fl90::PV_HACC_USED = true;
      return true;
    }
    CK(cudaGetLastError());
  }
#endif
#if LF_MXFP8_GRID_1PWIDE_SM12
  if ((C == 320 || C == 384) && heads <= 8 && p->hasTmW64 && can1PWide(prs, C, N)) {
    CK(cudaGetLastError());
    if (launchGridInPairBias1PWide(C, tr, pair, lnScale, lnOffset, &p->tmW64, p->sfW, gateBias, qkvgOut,
                                   pb->wbT, biasOut, heads, biasStride, biasSwap, biasScale,
                                   n, N, Wd, ovf, STREAM)) {
      fl90::PV_HACC_USED = true;
      return true;
    }
    CK(cudaGetLastError());
  }
#endif
  const int rChunk = chunkRows(prs, C, N, false);
  const int allocPad = (rChunk + 127) & ~127;
  uint8_t* x8 = scratch<uint8_t>("grid.mx8x", (size_t)allocPad * (size_t)C);
  uint16_t* sfX = scratch<uint16_t>("grid.mx8sfx", (size_t)(C >> 6) * (size_t)allocPad);
  if ((((uintptr_t)x8) & 15u) != 0) return false;

  const bool ok = launchGridInPairBias(C, tr, pair, lnScale, lnOffset, &p->tmW, p->sfW, gateBias, qkvgOut,
                                       pb->wbT, biasOut, heads, biasStride, biasSwap, biasScale,
                                       x8, sfX, n, N, Wd, rChunk, ovf, STREAM);
  if (ok) fl90::PV_HACC_USED = true;
  return ok;
}
#endif

}  // namespace mx8g12
#endif
