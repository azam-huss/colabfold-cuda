// af2_msa_ada_host.cuh - Host dispatcher & unit-testable eligibility guards for af2_msa_ada_tu.cu.
// Included inside af2/src/evoformer.cuh ONLY when LF_AF2_MSA_ADA && defined(LF_FLASH90_LINKED).
#pragma once
#include "af2_msa_ada.h"
#if LF_AF2_MSA_ADA && defined(LF_FLASH90_LINKED)
#include <climits>
#if LF_AF2_MSA_ADA_SM12
#include <map>
#endif
#include <string>

namespace af2_msa_ada {

inline bool sm12Enabled(int cc) {
  return LF_AF2_MSA_ADA_SM12 && (cc == 120 || cc == 121);
}

// Pure host eligibility predicate (unit-testable without GPU allocations).
inline bool eligibleBase(int cc, bool fp8Ok, bool f8mOn, bool emul, bool pvOff, bool pvHold,
                         bool smemOk, bool hasKeep, bool msaOnes, int C, int H, int D, size_t rows) {
  if ((cc != 89 && !sm12Enabled(cc)) || !fp8Ok || !f8mOn || emul || pvOff || pvHold || !smemOk) return false;
  if (hasKeep || !msaOnes || C != C_WIDTH || H != HEADS || D != HEAD_DIM || rows <= 2048u) return false;
  return rows <= (size_t)INT_MAX;
}

inline bool eligibleTransBase(int cc, bool fp8Ok, bool f8mOn, bool emul, bool pvOff, bool pvHold,
                              bool smemOk, int C, int I, size_t rows) {
  if ((cc != 89 && !sm12Enabled(cc)) || !fp8Ok || !f8mOn || emul || pvOff || pvHold || !smemOk) return false;
  // BM=128 (1 CTA/SM) needs >= 512 CTAs (rows >= 65536) to amortize wave tails on 142-SM Ada.
  if (C != C_WIDTH || I != TRANS_I || rows < 65536u || rows > (size_t)INT_MAX) return false;
  return true;
}

#if LF_AF2_MSA_ADA_SM12
// warm() primes the main stack in eager pass 0. A cold SM12 capture must leave the probe retryable.
inline bool ensureReadySm12(int cc, unsigned*& ovfOut) {
  if (LF_AF2_MSA_ADA_SM12 < 2 && lfmath::allowApprox()) return false;
  if (LF_FP8_EMULATE || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (cudaPeekAtLastError() != cudaSuccess) return false;

  // ccOf() is process-wide. Never reuse an image probe or an overflow word across devices.
  struct State { int cc; unsigned* ovf; };
  static LF_TLS std::map<int, State> devices;
  int dev;
  if (!probeOk(cudaGetDevice(&dev))) return false;
  auto it = devices.find(dev);
  if (it == devices.end()) {
    cudaStreamCaptureStatus capture;
    if (!probeOk(cudaStreamIsCapturing(STREAM, &capture)) || capture != cudaStreamCaptureStatusNone) return false;
  }
  if (!fp8Tensor() || !f8m::on()) return false;
  if (it == devices.end()) {
    const bool ok = readySm12(dev, cc);
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    unsigned* word = ok ? fl90::pvOvfDev() : nullptr;
    if (ok) {
      // fl90 owns one slot per thread. A different ordinal can still see the previous slot.
      cudaPointerAttributes attr{};
      if (!word || !probeOk(cudaPointerGetAttributes(&attr, word)) ||
          attr.type != cudaMemoryTypeDevice || attr.device != dev) return false;
    }
    it = devices.emplace(dev, State{cc, word}).first;
  }
  const State& state = it->second;
  if (state.cc != cc || !state.ovf || state.ovf != fl90::pvOvfSlot()) return false;
  ovfOut = state.ovf;
  return true;
}
#endif

inline bool ensureReady(unsigned*& ovfOut) {
#if LF_AF2_MSA_ADA_SM12
  // Dispatch on the cached process CC before any SM12 error or device query.
  const int cc = ccOf();
  if (sm12Enabled(cc)) return ensureReadySm12(cc, ovfOut);
#endif
  if (LF_AF2_MSA_ADA < 2 && lfmath::allowApprox()) return false;     // (a flag of the process: af2_msa_ada.h)
  static LF_TLS int st = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (st < 0) {
    st = ready() ? 1 : 0;
    if (st && !ovf) {
      ovf = fl90::pvOvfDev();
      if (!ovf) st = 0;
    }
  }
  if (!st || !ovf) return false;
  ovfOut = ovf;
  return true;
}

inline void warm() {
  unsigned* ovf = nullptr;
  (void)ensureReady(ovf);
}

inline bool wantColTrans(int rowsN, int L, size_t rows, size_t msaLive) {
  if (rowsN < 64 || rowsN > MAX_COL_N || L < 1 || (msaLive && msaLive < rows)) return false;
  unsigned* ovf = nullptr;
  return ensureReady(ovf) && fitsSmem(colFlashSmem(rowsN));
}

// 1) Main MSA16 Row Attention (QKVg -> RowFlash -> OutLn + optional [N,L]->[L,N] transpose).
inline bool runRowAttn(const f8m::F8* xn8, const half* bias, int stride,
                       const std::string& R, int blk, const AttnW& w,
                       const float* outBias, __nv_bfloat16* msa,
                       const float* colLnS, const float* colLnO,
                       f8m::F8* xn2, int L, int rowsN, size_t rows, size_t msaLive,
                       bool msaOnes, bool hasKeep, bool& didTransOut) {
  if (!eligibleBase(ccOf(), fp8Tensor(), f8m::on(), LF_FP8_EMULATE != 0,
                    fl90::PV_HACC_OFF, fl90::PV_HACC_HOLD, fitsSmem(SMEM_QKVG),
                    hasKeep, msaOnes, C_WIDTH, w.H, w.D, rows))
    return false;
  if (L < 64 || rowsN < 4 || stride < L || (stride & 7) != 0) return false;
  const size_t perHead = ((size_t)rowsN + 3u) / 4u;
  if (perHead * (size_t)HEADS > 65535u || ((size_t)(L + 63) / 64u) > 65535u || (size_t)rowsN > 65535u)
    return false;
  if (!xn8 || !bias || !outBias || !msa || !colLnS || !colLnO || !xn2) return false;
  if ((((uintptr_t)xn8 | (uintptr_t)bias | (uintptr_t)msa | (uintptr_t)xn2 |
        (uintptr_t)colLnS | (uintptr_t)colLnO) & 15u) != 0)
    return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;

  const f8m::W& wq8 = f8m::weight(R + "#" + std::to_string(blk) + "/qkvg", w.qkvg, C_WIDTH, 4 * C_WIDTH);
  const f8m::W& wo8 = f8m::weight(R + "#" + std::to_string(blk) + "/out",  w.out,  C_WIDTH, C_WIDTH);
  if (!wq8.wt || !wo8.wt || (((uintptr_t)wq8.wt | (uintptr_t)wo8.wt) & 15u) != 0) return false;

  // Reuse fatt.qkvg & fatt.o16 scratch (rowPackBytes is ~50% of FP16 fatt.qkvg -> zero extra VRAM).
  const size_t nk = (size_t)((L + 63) / 64) * 64u;
  const size_t plane = rows * (size_t)C_WIDTH;
  const size_t vBytes = (size_t)rowsN * (size_t)C_WIDTH * nk;
  const size_t packBytes = 3u * plane + vBytes;
  uint8_t* pack = scratch<uint8_t>("fatt.qkvg", packBytes);
  uint8_t* o8   = scratch<uint8_t>("fatt.o16", plane);
  uint8_t* q8   = pack;
  uint8_t* k8   = pack + plane;
  uint8_t* g8   = pack + 2u * plane;
  uint8_t* v8t  = pack + 3u * plane;
  if ((((uintptr_t)q8 | (uintptr_t)k8 | (uintptr_t)g8 | (uintptr_t)v8t | (uintptr_t)o8) & 15u) != 0)
    return false;

  fl90::PV_HACC_USED = true;
  const float attnScale = 1.f / sqrtf((float)w.D);
  launchRowQkvg(xn8, wq8.wt, w.qkvgBias + 3 * C_WIDTH, q8, k8, v8t, g8,
                rowsN, L, wq8.inv / XN_SCALE, attnScale, ovf, STREAM);
  launchRowFlash(q8, k8, v8t, g8, bias, stride, o8, rowsN, L, ovf, STREAM);

  const bool transCol = wantColTrans(rowsN, L, rows, msaLive);
  launchOutLn(o8, wo8.wt, outBias, msa, colLnS, colLnO, xn2,
              wo8.inv / OUT_E8_SCALE, rowsN, L, transCol, ovf, STREAM);
  didTransOut = transCol;
  return true;
}

enum class ColOutPath : int { None = 0, FusedTrans = 1, UnfusedEmit = 2 };

// Pure host path selector for Column Attention output (unit-testable without GPU):
//   - Fused ColOut+Transition skips F8_TR_LN completely, so it is NEVER gated on `emit` (`roomFor(F8_TR_LN)`).
//   - Unfused OutLn materializes F8_TR_LN, so it strictly requires `emit`.
inline ColOutPath selectColOutPath(bool baseOk, bool xnTrans, bool fullLive, int rowsN, int L,
                                   bool colSmemOk, bool fusedReady, bool emit) {
  if (!baseOk || !xnTrans || !fullLive || rowsN < 64 || rowsN > MAX_COL_N || L < 1 || !colSmemOk)
    return ColOutPath::None;
  if (fusedReady) return ColOutPath::FusedTrans;
  return emit ? ColOutPath::UnfusedEmit : ColOutPath::None;
}

// 2) Main MSA16 Column Attention (Packed QKVg -> Resident-KV ColFlash -> Fused ColOut+Transition or OutLn).
inline bool runColAttn(const f8m::F8* xn8, bool xnTrans,
                       const std::string& A, const std::string& T, int blk, const AttnW& w,
                       const float* outBias, __nv_bfloat16* msa,
                       const float* trLnS, const float* trLnO,
                       int L, int rowsN, size_t rows, size_t live, bool msaOnes, bool emit,
                       bool& transitionDoneOut, f8m::F8*& emittedXtOut) {
  transitionDoneOut = false;
  emittedXtOut = nullptr;
  const bool baseOk = eligibleBase(ccOf(), fp8Tensor(), f8m::on(), LF_FP8_EMULATE != 0,
                                   fl90::PV_HACC_OFF, fl90::PV_HACC_HOLD, fitsSmem(SMEM_QKVG),
                                   false, msaOnes, C_WIDTH, w.H, w.D, rows);
  if (!baseOk || !xnTrans || live != rows || rowsN < 64 || rowsN > MAX_COL_N || L < 1) return false;
  const bool colSmemOk = fitsSmem(colFlashSmem(rowsN));
  if (!colSmemOk || (size_t)L * (size_t)HEADS > 65535u ||
      (size_t)L > 65535u || (size_t)((rowsN + 63) / 64) > 65535u)
    return false;
  if (!xn8 || !outBias || !msa || !trLnS || !trLnO) return false;
  if ((((uintptr_t)xn8 | (uintptr_t)msa | (uintptr_t)trLnS | (uintptr_t)trLnO) & 15u) != 0) return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;

  // Check fused ColOut + MSA Transition eligibility separately from `emit` (the fused path skips F8_TR_LN).
  const int transI = (int)dimW(T + "/transition1/weights", 2);
  const float* b1 = nullptr;
  const float* b2 = nullptr;
  const f8m::W* w1 = nullptr;
  const f8m::W* w2 = nullptr;
  bool fusedReady = false;
  if (transI == TRANS_I && fitsSmem(SMEM_TRANS)) {
    b1 = P(T + "/transition1/bias", blk);
    b2 = P(T + "/transition2/bias", blk);
    if (b1 && b2 && ((((uintptr_t)b1 | (uintptr_t)b2) & 15u) == 0)) {
      w1 = &f8m::weight(T + "#" + std::to_string(blk) + "/w1", PH(T + "/transition1/weights", blk), C_WIDTH, TRANS_I);
      w2 = &f8m::weight(T + "#" + std::to_string(blk) + "/w2", PH(T + "/transition2/weights", blk), TRANS_I, C_WIDTH);
      if (w1->wt && w2->wt && ((((uintptr_t)w1->wt | (uintptr_t)w2->wt) & 15u) == 0))
        fusedReady = true;
    }
  }
  const ColOutPath path = selectColOutPath(baseOk, xnTrans, live == rows, rowsN, L, colSmemOk, fusedReady, emit);
  if (path == ColOutPath::None) return false;

  const f8m::W& wq8 = f8m::weight(A + "#" + std::to_string(blk) + "/qkvg", w.qkvg, C_WIDTH, 4 * C_WIDTH);
  const f8m::W& wo8 = f8m::weight(A + "#" + std::to_string(blk) + "/out",  w.out,  C_WIDTH, C_WIDTH);
  if (!wq8.wt || !wo8.wt || (((uintptr_t)wq8.wt | (uintptr_t)wo8.wt) & 15u) != 0) return false;

  uint8_t* colPack = scratch<uint8_t>("fatt.qkvg", colPackBytes(L, rowsN));
  uint8_t* o8      = scratch<uint8_t>("fatt.o16", rows * (size_t)C_WIDTH);
  if ((((uintptr_t)colPack | (uintptr_t)o8) & 15u) != 0) return false;

  f8m::F8* xt = nullptr;
  if (path == ColOutPath::UnfusedEmit) {
    xt = scratch<f8m::F8>(F8_TR_LN, rows * (size_t)C_WIDTH);
    if (((uintptr_t)xt & 15u) != 0) return false;
  }

  fl90::PV_HACC_USED = true;
  const float attnScale = 1.f / sqrtf((float)w.D);
  launchColQkvgPack(xn8, wq8.wt, w.qkvgBias + 3 * C_WIDTH, colPack, L, rowsN,
                    wq8.inv / XN_SCALE, attnScale, ovf, STREAM);
  launchColFlash(colPack, o8, L, rowsN, ovf, STREAM);

  if (path == ColOutPath::FusedTrans) {
    launchColOutTrans(o8, wo8.wt, outBias, wo8.inv / OUT_E8_SCALE,
                      msa, trLnS, trLnO, w1->wt, w2->wt, b1, b2,
                      w1->inv / XN_SCALE, w2->inv / MID_SCALE, rows, ovf, STREAM);
    transitionDoneOut = true;
    return true;
  }

  launchOutLn(o8, wo8.wt, outBias, msa, trLnS, trLnO, xt,
              wo8.inv / OUT_E8_SCALE, rowsN, L, false, ovf, STREAM);
  emittedXtOut = xt;
  return true;
}

// 3) Standalone Fast MSA Transition (BM=128, 16 warps/SM, NC=64, 3-stage) — replaces f8m::transition8K<256, 4>.
inline bool runTransition(const std::string& key, float* x, const f8m::F8* xn8, size_t rows, int I,
                          const float* lnS, const float* lnO,
                          const half* W1, const half* W2,
                          const float* b1, const float* b2) {
  if (!eligibleTransBase(ccOf(), fp8Tensor(), f8m::on(), LF_FP8_EMULATE != 0,
                         fl90::PV_HACC_OFF, fl90::PV_HACC_HOLD, fitsSmem(SMEM_TRANS),
                         C_WIDTH, I, rows))
    return false;
  if (!x || !b1 || !b2 || (((uintptr_t)x | (uintptr_t)b1 | (uintptr_t)b2) & 15u) != 0) return false;
  if (xn8) {
    if (((uintptr_t)xn8 & 15u) != 0) return false;
  } else {
    if (!lnS || !lnO || (((uintptr_t)lnS | (uintptr_t)lnO) & 15u) != 0) return false;
  }
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;

  const f8m::W& w1 = f8m::weight(key + "/w1", W1, C_WIDTH, I);
  const f8m::W& w2 = f8m::weight(key + "/w2", W2, I, C_WIDTH);
  if (!w1.wt || !w2.wt || (((uintptr_t)w1.wt | (uintptr_t)w2.wt) & 15u) != 0) return false;

  fl90::PV_HACC_USED = true;
  launchMsaTrans(xn8, reinterpret_cast<__nv_bfloat16*>(x), lnS, lnO,
                 w1.wt, w2.wt, b1, b2, w1.inv / XN_SCALE, w2.inv / MID_SCALE, rows, ovf, STREAM);
  return true;
}

}  // namespace af2_msa_ada
#endif
