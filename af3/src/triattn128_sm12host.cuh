// triattn128_sm12host.cuh - Host dispatcher & capture-safe weight cache for triattn128_sm12_tu.cu (sm_120a / sm_121a).
// Included inside pairtrack.cuh ONLY when LF_TRIATTN128_SM12 != 0 && defined(LF_AF3_MAIN_TU).
// Attribution (Beer-Ware Rev. 42): colabfold-cuda (Sergey Ovchinnikov, Milot Mirdita, Martin Steinegger et al.);
// triattn256_tma.cuh (Milot Mirdita); mx8trans12_tu.cu / mx8grid12host.cuh (Ramith Hettiarachchi).
#pragma once
#include "triattn128_sm12.h"
#if LF_TRIATTN128_SM12 && defined(LF_AF3_MAIN_TU)
#include <map>
#include <string>

namespace triattn128sm12 {

static bool MODEL = false;   // (the job's model is in LF_TRIATTN128_SM12; af3.cu sets it by the model's own name)

inline bool isExcludedPrefix(const std::string& pre) {
  return pre.compare(0, 11, "confidence.") == 0 ||
         pre.compare(0, 14, "ddeConfidence.") == 0 ||
         pre.compare(0, 9,  "affinity.") == 0;
}

inline bool ensureFusedReady(unsigned*& ovfOut) {
  static LF_TLS int state = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (state < 0) {
    if (capturingNow()) return false;
    state = readyFused() ? 1 : 0;
    if (state) {
      ovf = fl90::pvOvfDev();
      if (!ovf) state = 0;
    }
  }
  if (!state || !ovf) return false;
  ovfOut = ovf;
  return true;
}

struct Packed {
  uint8_t* woImg  = nullptr;
  uint8_t* kvbImg = nullptr;
  uint8_t* qgImg  = nullptr;
  const half* wqKey = nullptr;
  const half* wkKey = nullptr;
  const half* wvKey = nullptr;
  const half* wgKey = nullptr;
  const half* wbKey = nullptr;
  const half* woKey = nullptr;
  // A cached image outlives the job's overflow word. Keep the three packers'
  // shared status after the last K/V/bias slab for every replay to inspect.
  unsigned* packOvf() const { return reinterpret_cast<unsigned*>(kvbImg + kvbPackedBytes()); }
};

inline const Packed* getPacked(
    const std::string& key,
    const half* wq, const half* wk, const half* wv, const half* wg, const half* wb, const half* wo) {
  static LF_TLS std::map<std::string, Packed> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) {
        if (kv.second.woImg)  CK(lfFree(kv.second.woImg));
        if (kv.second.kvbImg) CK(lfFree(kv.second.kvbImg));
        if (kv.second.qgImg)  CK(lfFree(kv.second.qgImg));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end() &&
      it->second.wqKey == wq && it->second.wkKey == wk && it->second.wvKey == wv &&
      it->second.wgKey == wg && it->second.wbKey == wb && it->second.woKey == wo)
    return &it->second;
  // Never allocate/free or pack weights during CUDA Graph capture (pass 0 is eager).
  if (capturingNow()) return nullptr;
  if (it != cache.end()) {
    if (it->second.woImg)  CK(lfFree(it->second.woImg));
    if (it->second.kvbImg) CK(lfFree(it->second.kvbImg));
    if (it->second.qgImg)  CK(lfFree(it->second.qgImg));
    cache.erase(it);
  }
  Packed pk{};
  pk.wqKey = wq; pk.wkKey = wk; pk.wvKey = wv; pk.wgKey = wg; pk.wbKey = wb; pk.woKey = wo;
  CK(keptMalloc(&pk.woImg,  woPackedBytes()));
  CK(keptMalloc(&pk.qgImg,  qgPackedBytes()));
  static_assert(kvbPackedBytes() % alignof(unsigned) == 0, "packed status alignment");
  CK(keptMalloc(&pk.kvbImg, kvbPackedBytes() + sizeof(unsigned)));
  CK(cudaMemsetAsync(pk.packOvf(), 0, sizeof(unsigned), STREAM));
  packWoMx8(wo, pk.woImg, pk.packOvf(), STREAM);
  packQgMx8(wq, wg, pk.qgImg, pk.packOvf(), STREAM);
  packKvBiasMx8(wk, wv, wb, pk.kvbImg, pk.packOvf(), STREAM);
  pdlMarkPack();
  return &(cache[key] = pk);
}

// Run before evaluating Wh arguments, which can allocate or convert weights on a miss.
// Planning runs before runTrunk installs the active PAIR16 value.
inline bool canTryFused(const std::string& pre, int n, bool pair16 = PAIR16) {
  if (!pair16 || LF_PAIR_FP16 || n < 256 || n > 16383 || (ccOf() != 120 && ccOf() != 121)) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || !fp8Tensor() || !fp8Attn()) return false;
  return MODEL && fusedAllowed(lfmath::allowApprox(), MXFP8_MODEL) && !isExcludedPrefix(pre) && fitsSmem(SMEM_ATTN);
}

inline bool runFused(
    const std::string& pre,
    const void* pair_in, void* pair_out,
    const float* ln_s, const float* ln_o,
    const half* wq, const half* wk, const half* wv, const half* wg, const float* gb,
    const half* wb, const half* wo, const float* ob,
    int n, bool tr, bool outTr, bool swapBias) {
  // The normal in-place update must preserve the input orientation.
  if (pair_in == pair_out && tr != outTr) return false;
  if (!pair_in || !pair_out || !ln_s || !ln_o || !wq || !wk || !wv || !wg || !wb || !wo) return false;
  if ((((uintptr_t)pair_in | (uintptr_t)pair_out) & 15u) != 0) return false;
  if ((((uintptr_t)ln_s | (uintptr_t)ln_o) & 15u) != 0) return false;
  if (gb && (((uintptr_t)gb) & 7u) != 0) return false;
  if (ob && (((uintptr_t)ob) & 7u) != 0) return false;

  const int n_pad  = (n + 63) / 64 * 64;
  const int stride = n_pad;
  const size_t bBytes  = (size_t)H * n * stride * sizeof(half);
  const size_t kvBytes = (size_t)n * H * n_pad * 32;
  if (!roomFor(bBytes + 2 * kvBytes, {"grid.ta128.b", "grid.ta128.k8", "grid.ta128.v8"})) return false;

  unsigned* ovf = nullptr;
  if (!ensureFusedReady(ovf)) return false;
  const Packed* pk = getPacked(pre + ".ta128", wq, wk, wv, wg, wb, wo);
  if (!pk || !pk->qgImg || !pk->woImg || !pk->kvbImg) return false;

  half* B_buf    = scratch<half>("grid.ta128.b", (size_t)H * n * stride);
  uint8_t* K_buf = scratch<uint8_t>("grid.ta128.k8", kvBytes);
  uint8_t* V_buf = scratch<uint8_t>("grid.ta128.v8", kvBytes);
  if ((((uintptr_t)B_buf | (uintptr_t)K_buf | (uintptr_t)V_buf) & 15u) != 0) return false;

  const bool ok = launchFusedAttn(pair_in, pair_out, ln_s, ln_o, pk->qgImg, gb, pk->woImg, ob,
                                  pk->kvbImg, pk->packOvf(), K_buf, V_buf, B_buf,
                                  n, n_pad, stride, tr, outTr, tr && swapBias, ovf, STREAM);
  if (ok) fl90::PV_HACC_USED = true;
  return ok;
}

}  // namespace triattn128sm12
#endif
