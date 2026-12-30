// pairh16_sm86_host.cuh - Host weight caches & capture-safe dispatchers for pairh16_sm86_tu.cu.
// Included inside pairfuse80.cuh only when LF_PAIRH16_SM86 != 0 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "pairh16_sm86.h"
#if LF_PAIRH16_SM86 && defined(LF_AF3_MAIN_TU)

namespace pairh16_sm86_host {

inline LF_TLS bool CONF_GUARD = false;
struct Conf16Scope {
  bool prev;
  Conf16Scope() : prev(CONF_GUARD) { CONF_GUARD = true; }
  ~Conf16Scope() { CONF_GUARD = prev; }
};

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

// Non-fatal lazy weight slab allocator in heldPool() (no per-layer stream sync, no MODEL_SLAB_HELD_BYTES bump
// so RESIDENT_CACHE_BYTES = (held - initialHeld) + DIRECT_DEN_W8_BYTES stays symmetric across --serve / batch jobs).
struct LazySlab {
  uint8_t* ptr = nullptr;
  bool     fromPool = false;
  size_t   directBytes = 0;
};

inline bool allocLazySlab(LazySlab& out, size_t bytes) {
  out = {};
  if (!bytes) return true;
  if (capturingNow()) return false;
  ++MEM_GEN;
  cudaError_t e = cudaMallocFromPoolAsync(&out.ptr, bytes, heldPool(), STREAM);
  if (e == cudaErrorMemoryAllocation) {
    (void)cudaGetLastError();
    trimPool();
    pages::trim();
    e = cudaMallocFromPoolAsync(&out.ptr, bytes, heldPool(), STREAM);
  }
  if (e == cudaSuccess) {
    if ((((uintptr_t)out.ptr) & 255u) != 0) {
      CK(cudaFreeAsync(out.ptr, STREAM));
      out = {};
      return false;
    }
    out.fromPool = true;
    out.directBytes = 0;
    return true;
  }
  if (e != cudaErrorMemoryAllocation) CK(e);
  (void)cudaGetLastError();
  e = keptMalloc(&out.ptr, bytes);
  if (e == cudaSuccess) {
    if ((((uintptr_t)out.ptr) & 255u) != 0) {
      CK(lfDeviceSynchronize());
      CK(lfFree(out.ptr));
      out = {};
      return false;
    }
    out.fromPool = false;
    out.directBytes = bytes;
    DIRECT_DEN_W8_BYTES += bytes;
    return true;
  }
  if (e != cudaErrorMemoryAllocation) CK(e);
  (void)cudaGetLastError();
  out = {};
  return false;
}

inline void freeLazySlabOne(LazySlab& s) {
  if (!s.ptr) return;
  if (capturingNow()) CK(cudaErrorStreamCaptureUnsupported);
  if (s.fromPool) {
    CK(cudaFreeAsync(s.ptr, STREAM));
  } else {
    CK(lfDeviceSynchronize());
    CK(lfFree(s.ptr));
    DIRECT_DEN_W8_BYTES = DIRECT_DEN_W8_BYTES > s.directBytes ? DIRECT_DEN_W8_BYTES - s.directBytes : 0;
  }
  s = {};
  ++MEM_GEN;
}

template <class VisitFn>
inline void freeLazySlabs(VisitFn&& visit) {
  if (capturingNow()) CK(cudaErrorStreamCaptureUnsupported);
  bool anyPool = false, anyDirect = false;
  visit([&](LazySlab& s) {
    if (!s.ptr) return;
    if (s.fromPool) {
      CK(cudaFreeAsync(s.ptr, STREAM));
      s = {};
      anyPool = true;
    } else {
      anyDirect = true;
    }
  });
  if (anyDirect) {
    CK(lfDeviceSynchronize());
    visit([&](LazySlab& s) {
      if (s.ptr && !s.fromPool) {
        CK(lfFree(s.ptr));
        DIRECT_DEN_W8_BYTES = DIRECT_DEN_W8_BYTES > s.directBytes ? DIRECT_DEN_W8_BYTES - s.directBytes : 0;
        s = {};
      }
    });
  }
  if (anyPool || anyDirect) ++MEM_GEN;
}

struct TriInPack {
  LazySlab slab;
  half* wtSc = nullptr;
  float* colUnsc = nullptr;
  const half *wp = nullptr, *wgate = nullptr, *wg = nullptr;
  const float *lnS = nullptr, *lnO = nullptr;
};

struct WoutPack {
  LazySlab slab;
  half* woutSc = nullptr;
  float* colUnsc = nullptr;
  const half* wout = nullptr;
  const float *cnS = nullptr, *cnO = nullptr;
};

struct WqPack {
  LazySlab slab;
  half* wqSc = nullptr;
  float* colUnsc = nullptr;
  const half* wq = nullptr;
  const float *lnS = nullptr, *lnO = nullptr;
};

struct Cache {
  std::map<const half*, TriInPack> triIn;
  std::map<const half*, WoutPack> wout;
  std::map<const half*, WqPack> wq;
  bool hooked = false;

  void ensureHook() {
    if (hooked) return;
    FORGET_HOOKS.push_back([this] {
      freeLazySlabs([&](auto&& fn) {
        for (auto& [k, p] : triIn) fn(p.slab);
        for (auto& [k, p] : wout) fn(p.slab);
        for (auto& [k, p] : wq) fn(p.slab);
      });
      triIn.clear();
      wout.clear();
      wq.clear();
    });
    hooked = true;
  }
};

inline LF_TLS Cache CACHE;

inline void warm() {
  if (capturingNow()) return;
  const int cc = ccOf();
  if (pairh16_sm86::ready(cc, false)) {
    (void)fl90::pvOvfDev();
  }
}

inline unsigned* acquire(bool needGoutGin = false) {
  if (CONF_GUARD) return nullptr;
  if (!lfmath::allowApprox() || !haccAllowed()) return nullptr;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return nullptr;
  const bool cap = capturingNow();
  if (cap && !fl90::pvOvfSlot()) return nullptr;
  const int cc = ccOf();
  const bool ok = needGoutGin
      ? pairh16_sm86::readyGoutGin(cc, cap)
      : pairh16_sm86::ready(cc, cap);
  if (!ok) return nullptr;
  return fl90::pvOvfDev();
}

inline const TriInPack* getTriIn(const half* Wp, const half* Wgate, const half* Wg,
                                 const float* lnS, const float* lnO) {
  if (!Wp || !Wgate || !Wg || !lnS || !lnO) return nullptr;
  CACHE.ensureHook();
  auto it = CACHE.triIn.find(Wp);
  if (it != CACHE.triIn.end() && it->second.wp == Wp && it->second.wgate == Wgate &&
      it->second.wg == Wg && it->second.lnS == lnS && it->second.lnO == lnO) {
    return &it->second;
  }
  if (capturingNow()) return nullptr;
  if (it != CACHE.triIn.end()) {
    freeLazySlabOne(it->second.slab);
    CACHE.triIn.erase(it);
  }
  const size_t wtB = align256(pairh16_sm86::TRIIN_WT_ELEMS * sizeof(half));
  const size_t totB = wtB + align256(pairh16_sm86::TRIIN_SC_ELEMS * sizeof(float));
  LazySlab slab;
  if (!allocLazySlab(slab, totB)) return nullptr;
  half* wtSc = reinterpret_cast<half*>(slab.ptr);
  float* colUnsc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(slab.ptr) + wtB);
  pairh16_sm86::packTriIn(Wp, Wgate, Wg, lnS, lnO, wtSc, colUnsc, STREAM);
  pdlMarkPack();
  TriInPack p{ slab, wtSc, colUnsc, Wp, Wgate, Wg, lnS, lnO };
  return &(CACHE.triIn[Wp] = p);
}

inline const WoutPack* getWout(const half* Wout, const float* cnS, const float* cnO) {
  if (!Wout || !cnS || !cnO) return nullptr;
  CACHE.ensureHook();
  auto it = CACHE.wout.find(Wout);
  if (it != CACHE.wout.end() && it->second.wout == Wout &&
      it->second.cnS == cnS && it->second.cnO == cnO) {
    return &it->second;
  }
  if (capturingNow()) return nullptr;
  if (it != CACHE.wout.end()) {
    freeLazySlabOne(it->second.slab);
    CACHE.wout.erase(it);
  }
  const size_t wtB = align256(pairh16_sm86::WOUT_WT_ELEMS * sizeof(half));
  const size_t totB = wtB + align256(pairh16_sm86::WOUT_SC_ELEMS * sizeof(float));
  LazySlab slab;
  if (!allocLazySlab(slab, totB)) return nullptr;
  half* woutSc = reinterpret_cast<half*>(slab.ptr);
  float* colUnsc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(slab.ptr) + wtB);
  pairh16_sm86::packWout(Wout, cnS, cnO, woutSc, colUnsc, STREAM);
  pdlMarkPack();
  WoutPack p{ slab, woutSc, colUnsc, Wout, cnS, cnO };
  return &(CACHE.wout[Wout] = p);
}

inline const WqPack* getWq(const half* Wq, const float* lnS, const float* lnO) {
  if (!Wq || !lnS || !lnO) return nullptr;
  CACHE.ensureHook();
  auto it = CACHE.wq.find(Wq);
  if (it != CACHE.wq.end() && it->second.wq == Wq &&
      it->second.lnS == lnS && it->second.lnO == lnO) {
    return &it->second;
  }
  if (capturingNow()) return nullptr;
  if (it != CACHE.wq.end()) {
    freeLazySlabOne(it->second.slab);
    CACHE.wq.erase(it);
  }
  const size_t wtB = align256(pairh16_sm86::WQ_WT_ELEMS * sizeof(half));
  const size_t totB = wtB + align256(pairh16_sm86::WQ_SC_ELEMS * sizeof(float));
  LazySlab slab;
  if (!allocLazySlab(slab, totB)) return nullptr;
  half* wqSc = reinterpret_cast<half*>(slab.ptr);
  float* colUnsc = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(slab.ptr) + wtB);
  pairh16_sm86::packWq(Wq, lnS, lnO, wqSc, colUnsc, STREAM);
  pdlMarkPack();
  WqPack p{ slab, wqSc, colUnsc, Wq, lnS, lnO };
  return &(CACHE.wq[Wq] = p);
}

inline bool tryRunTriIn(const float* pair, const float* mask,
                        const float* lnS, const float* lnO,
                        const half* Wp, const half* Wgate, const half* Wg,
                        __nv_bfloat16* a, __nv_bfloat16* b, half* t2,
                        int n, int np, size_t cs, int products) {
  if (!pair || !a || !b || !t2) return false;
  if (n <= 0 || np <= 0 || np > 65535 || (np & 7) != 0 || cs != (size_t)np * np) return false;
  if (products <= 0 || products > 128 || (products & 7) != 0) return false;
  if (((uintptr_t)pair & (PAIR16 ? 7 : 15)) != 0 || (((uintptr_t)a | (uintptr_t)b | (uintptr_t)t2) & 15) != 0) return false;
  unsigned* ovf = acquire(false);
  if (!ovf) return false;
  const TriInPack* p = getTriIn(Wp, Wgate, Wg, lnS, lnO);
  if (!p) return false;
  fl90::PV_HACC_USED = true;
  pairh16_sm86::launchTriInBf16(PAIR16, pair, mask, lnS, lnO, p->wtSc, p->colUnsc,
                                a, b, t2, n, np, cs, products / 8, ovf, STREAM);
  return true;
}

inline bool tryRunToutTin(const __nv_bfloat16* prod, const float* cnS, const float* cnO,
                          const half* Wout, half* t2, float* pair, const float* mask,
                          const float* inLnS, const float* inLnO,
                          const half* WpIn, const half* WgateIn, const half* WgIn,
                          __nv_bfloat16* aIn, __nv_bfloat16* bIn,
                          int n, int np, size_t cs, int abLim, int Kout) {
  if (!PAIR16 || !prod || !t2 || !pair || !aIn || !bIn) return false;
  if (n <= 0 || np <= 0 || np > 65535 || (np & 7) != 0 || cs != (size_t)np * np) return false;
  if (abLim <= 0 || abLim > 16 || Kout <= 0 || Kout > 128) return false;
  unsigned* ovf = acquire(false);
  if (!ovf) return false;
  const WoutPack* wo = getWout(Wout, cnS, cnO);
  const TriInPack* ti = getTriIn(WpIn, WgateIn, WgIn, inLnS, inLnO);
  if (!wo || !ti) return false;
  if (Kout < 128) toutw90::zeroPlanes(const_cast<__nv_bfloat16*>(prod), cs, Kout, 128);
  fl90::PV_HACC_USED = true;
  pairh16_sm86::launchToutTin(prod, cnS, cnO, wo->woutSc, wo->colUnsc, t2, pair, mask,
                              inLnS, inLnO, ti->wtSc, ti->colUnsc, aIn, bIn,
                              n, np, cs, abLim, ovf, STREAM);
  return true;
}

inline bool tryRunToutGin(const __nv_bfloat16* prod, const float* cnS, const float* cnO,
                          const half* Wout, const half* t2In, float* pair,
                          const float* gLnS, const float* gLnO,
                          const half* Wq, const half* Wb, const float* qb,
                          half* qkvgOut, half* biasOut,
                          int n, int np, size_t cs, int heads, int biasStride, int Kout) {
  if (!PAIR16 || !prod || !t2In || !pair || !Wb || !qkvgOut || !biasOut) return false;
  if (n <= 0 || np <= 0 || np > 65535 || (np & 7) != 0 || cs != (size_t)np * np) return false;
  if (heads <= 0 || heads > 16 || biasStride < n || Kout <= 0 || Kout > 128) return false;
  unsigned* ovf = acquire(false);
  if (!ovf) return false;
  const WoutPack* wo = getWout(Wout, cnS, cnO);
  const WqPack* wq = getWq(Wq, gLnS, gLnO);
  if (!wo || !wq) return false;
  if (Kout < 128) toutw90::zeroPlanes(const_cast<__nv_bfloat16*>(prod), cs, Kout, 128);
  fl90::PV_HACC_USED = true;
  pairh16_sm86::launchToutGin(prod, cnS, cnO, wo->woutSc, wo->colUnsc, t2In, pair,
                              gLnS, gLnO, wq->wqSc, wq->colUnsc, Wb, qb,
                              qkvgOut, biasOut, n, np, cs, heads, biasStride, ovf, STREAM);
  return true;
}

inline bool tryRunGoutGin(const half* gatheredRow, const half* WoutRow, const float* obRow,
                          float* pair,
                          const float* gLnS, const float* gLnO,
                          const half* WqCol, const half* WbCol, const float* qbCol,
                          half* qkvgCol, half* biasCol,
                          int n, int heads, int biasStride, bool swapBias) {
  if (!PAIR16 || !gatheredRow || !WoutRow || !pair || !WbCol || !qkvgCol || !biasCol) return false;
  if (n <= 0 || heads <= 0 || heads > 16 || biasStride < n) return false;
  unsigned* ovf = acquire(true);
  if (!ovf) return false;
  const WqPack* wq = getWq(WqCol, gLnS, gLnO);
  if (!wq) return false;
  fl90::PV_HACC_USED = true;
  pairh16_sm86::launchGoutGin(gatheredRow, WoutRow, obRow, pair,
                              gLnS, gLnO, wq->wqSc, wq->colUnsc, WbCol, qbCol,
                              qkvgCol, biasCol, n, heads, biasStride, swapBias, ovf, STREAM);
  return true;
}

}  // namespace pairh16_sm86_host
#endif
