// opmfused12host.cuh - host dispatcher, weight cache, and scratch management for Single-Kernel Fused OPM (opmfused12_tu.cu).
// Included inside trunk.cuh when LF_OPM_FUSED_SM12 != 0 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "opmfused12.h"
#if LF_OPM_FUSED_SM12 && defined(LF_AF3_MAIN_TU)
#if LF_OPM_FUSED_WIDE_SM12
#include <tuple>
#endif
namespace opm12 {
struct WOutMx8 { uint8_t* w8 = nullptr; uint32_t* sfW = nullptr; };

inline const WOutMx8* packedWOutMx8(const half* wOut) {
  static LF_TLS std::map<const half*, WOutMx8> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, v] : cache) {
        if (v.w8) CK(cudaFreeAsync(v.w8, STREAM));
        if (v.sfW) CK(cudaFreeAsync(v.sfW, STREAM));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(wOut);
  if (it != cache.end()) return &it->second;
  if (capturingNow()) return nullptr;
  WOutMx8 e;
  e.w8 = poolAllocT<uint8_t>((size_t)128 * 1024);
  e.sfW = poolAllocT<uint32_t>((size_t)8 * 128);
  packWOutMx8(wOut, e.w8, e.sfW, STREAM, fl90::pvOvfSlot());
  pdlMarkPack();
  return &(cache[wOut] = e);
}

inline const half* packedWOutH16(const half* wOut) {
  static LF_TLS std::map<const half*, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, p] : cache) if (p) CK(cudaFreeAsync(p, STREAM));
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(wOut);
  if (it != cache.end()) return it->second;
  if (capturingNow()) return nullptr;
  half* w16 = poolAllocT<half>((size_t)128 * 1024);
  packWOutH16(wOut, w16, STREAM);
  pdlMarkPack();
  cache[wOut] = w16;
  return w16;
}

inline bool ensureReady(bool mx8, unsigned*& ovfOut) {
  static LF_TLS int stMx8 = -1, stH16 = -1;
  static LF_TLS unsigned* ovf = nullptr;
  int& st = mx8 ? stMx8 : stH16;
  if (st < 0) {
    if (capturingNow()) return false;
    st = (mx8 ? readyMx8() : readyH16()) ? 1 : 0;
    if (st && !ovf) { ovf = fl90::pvOvfDev(); if (!ovf) st = 0; }
  }
  if (!st || !ovf) return false;
  ovfOut = ovf;
  return true;
}

#if LF_OPM_FUSED_WIDE_SM12
static_assert(OPM12_MX_WIDE_SMEM == MX_WIDE_SMEM, "OPM12_MX_WIDE_SMEM drift");
inline bool isWideC(int C) {
  return C == 256 || C == 320 || C == 384 || C == 448 || C == 512;
}

struct WOutWideMx8 {
  uint8_t* w8 = nullptr;
  uint32_t* sfW = nullptr;
  size_t directBytes = 0;
  bool fromPool = false;
};

inline const WOutWideMx8* packedWOutWideMx8(const half* wOut, int C) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
  static LF_TLS std::map<std::tuple<int, const half*, int>, WOutWideMx8> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      if (cache.empty()) return;
      // The device is the leading map key. Select it once per run, even
      // when returning to the original device after a lower-numbered GPU.
      int savedDev = -1;
      CK(cudaGetDevice(&savedDev));
      int currentDev = savedDev;
      for (auto it = cache.begin(); it != cache.end();) {
        const int d = std::get<0>(it->first);
        if (currentDev != d) {
          CK(cudaSetDevice(d));
          currentDev = d;
        }
        // Only the original device can rely on ordering in STREAM.
        // Foreign pool entries and direct allocations need a drain first.
        const bool local = d == savedDev;
        bool drained = false, waitPool = false;
        do {
          auto& v = (it++)->second;
          if (!v.w8) continue;
          if (!drained && (!local || !v.fromPool)) {
            CK(lfDeviceSynchronize());
            drained = true;
          }
          if (v.fromPool) {
            CK(cudaFreeAsync(v.w8, local ? STREAM : nullptr));
            waitPool = !local;
          } else {
            CK(lfFree(v.w8));
            DIRECT_DEN_W8_BYTES = DIRECT_DEN_W8_BYTES > v.directBytes ? DIRECT_DEN_W8_BYTES - v.directBytes : 0;
          }
        } while (it != cache.end() && std::get<0>(it->first) == d);
        if (waitPool) CK(cudaStreamSynchronize(nullptr));
      }
      if (currentDev != savedDev) CK(cudaSetDevice(savedDev));
      cache.clear();
      ++MEM_GEN;
    });
    hooked = true;
  }
  const auto key = std::make_tuple(dev, wOut, C);
  auto it = cache.find(key);
  if (it != cache.end()) return &it->second;
  if (capturingNow()) return nullptr;
  const int Cpad = (C + 127) & ~127;
  const size_t wBytes = (size_t)Cpad * 1024u;
  const size_t sfBytes = (size_t)8u * (size_t)Cpad * sizeof(uint32_t);
  const size_t totalBytes = wBytes + sfBytes;

  uint8_t* raw = nullptr;
  bool fromPool = false;
  size_t directBytes = 0;
  ++MEM_GEN;
  cudaError_t e = cudaMallocFromPoolAsync(&raw, totalBytes, heldPool(), STREAM);
  if (e == cudaErrorMemoryAllocation) {
    (void)cudaGetLastError();
    trimPool();
    pages::trim();
    e = cudaMallocFromPoolAsync(&raw, totalBytes, heldPool(), STREAM);
  }
  if (e == cudaSuccess) {
    cudaPointerAttributes pat{};
    const cudaError_t pe = cudaPointerGetAttributes(&pat, raw);
    if (pe != cudaSuccess) (void)cudaGetLastError();
    if (pe == cudaSuccess && pat.device == dev && (((uintptr_t)raw) & 15u) == 0) {
      fromPool = true;
    } else {
      if (cudaFreeAsync(raw, STREAM) != cudaSuccess) (void)cudaGetLastError();
      raw = nullptr;
    }
  } else if (e == cudaErrorMemoryAllocation || e == cudaErrorInvalidDevice || e == cudaErrorNotSupported) {
    (void)cudaGetLastError();
  } else {
    CK(e);
  }
  if (!raw) {
    e = keptMalloc(&raw, totalBytes);
    if (e == cudaSuccess) {
      if ((((uintptr_t)raw) & 15u) != 0) {
        CK(lfDeviceSynchronize());
        CK(lfFree(raw));
        return nullptr;
      }
      directBytes = totalBytes;
      DIRECT_DEN_W8_BYTES += totalBytes;
    } else if (e == cudaErrorMemoryAllocation) {
      (void)cudaGetLastError();
      return nullptr;
    } else {
      CK(e);
    }
  }
  WOutWideMx8 entry;
  entry.w8 = raw;
  entry.sfW = reinterpret_cast<uint32_t*>(raw + wBytes);
  entry.directBytes = directBytes;
  entry.fromPool = fromPool;
  packWOutWideMx8(wOut, entry.w8, entry.sfW, C, STREAM, fl90::pvOvfSlot());
  pdlMarkPack();
  return &(cache[key] = entry);
}

inline bool ensureReadyWide(unsigned*& ovfOut) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  static LF_TLS int devCached = -1;
  static LF_TLS int st = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (dev != devCached || st < 0) {
    if (capturingNow()) return false;
    st = readyWideMx8() ? 1 : 0;
    ovf = st ? fl90::pvOvfDev() : nullptr;
    if (!ovf) st = 0;
    devCached = dev;
  }
  if (!st || !ovf) return false;
  ovfOut = ovf;
  return true;
}

inline bool wideCandidate(Trunk& t, int O) {
  const int n = t.n, S = t.S, C = t.C;
  const int cc = ccOf();
  if ((cc != 120 && cc != 121) || sharded(t) || O != 32 || !isWideC(C) || S <= OPM_SHALLOW || n < 1) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (!fp8Tensor() || !(MXFP8_WIDE_MODEL || LF_OPM_FUSED_WIDE_SM12 == 2)) return false;
  return LF_OPM_FUSED_SM12 == 1 || lfmath::allowApprox();
}

inline bool runWide(Trunk& t, const std::string& pre, const half* L, const half* R,
                    const float* norm, bool after, bool keep0, int O) {
  const int n = t.n, S = t.S, C = t.C;
  if (!wideCandidate(t, O)) return false;
  if (!L || !R || !norm || !pairBase(t)) return false;
  if ((((uintptr_t)L | (uintptr_t)R) & 15u) != 0) return false;
  if (((uintptr_t)pairBase(t) & (t.p16 ? 7u : 15u)) != 0) return false;
  const std::string wName = pre + ".outputW", bName = pre + ".outputB";
  if (lenW(wName) != (size_t)32 * 32 * (size_t)C || lenW(bName) != (size_t)C) return false;
  const half* wOut = Wh(wName);
  const float* bias = W(bName);
  if (!wOut || !bias || (((uintptr_t)bias) & 15u) != 0) return false;
  if (!fitsSmem(MX_WIDE_SMEM)) return false;

  const int nI = (n + 15) / 16, nJ = (n + 3) / 4;
  const int Sp = (S + 127) & ~127;
  if (nI > 65535 || nJ > 65535 || (size_t)nI * (size_t)nJ > 0x7FFFFFFFull || (size_t)(Sp >> 7) > 65535u) return false;
  const auto pack = wideOpmScratch(n, S);

  unsigned* ovf = nullptr;
  if (!ensureReadyWide(ovf)) return false;

  float* keep = keep0 ? opm0::plane(t) : nullptr;
  if (keep && ((((uintptr_t)keep) & 15u) != 0 || (void*)keep == (void*)pairBase(t))) return false;

  const WOutWideMx8* we = packedWOutWideMx8(wOut, C);
  if (!we || !we->w8 || !we->sfW) return false;

  releaseScratch({"opm.Pt", "opm.Pp", "opm.X"});
  uint8_t* lrBuf = scratch<uint8_t>("opm.lr12", pack.lrBytes);
  uint32_t* sfBuf = scratch<uint32_t>("opm.sf12", pack.sfElems);
  if (!runWideMx8(C, t.p16, L, R, lrBuf, sfBuf, we->w8, we->sfW, bias, norm, pairBase(t), keep, n, S, after, ovf, STREAM)) {
    // A tensor map may still fail before launch. Give the buffers back before the fallback.
    releaseScratch({"opm.lr12", "opm.sf12"});
    return false;
  }
  fl90::PV_HACC_USED = true;
  if (keep) opm0::kept(t, true);
  return true;
}
#endif

inline bool run(Trunk& t, const std::string& pre, const half* L, const half* R,
                const float* norm, bool after, bool keep0, int O) {
  // Active on sm_120 (RTX 5090 / RTX PRO 6000) for O=32, C=128, S > OPM_SHALLOW, unsharded.
  //   LF_OPM_FUSED_SM12==1: MXFP8 in `default` & `--fp8 --approx`; HMMA.F16 in `--no-fp8 --approx`.
  //   LF_OPM_FUSED_SM12==2: `--approx` only (MXFP8 in `--fp8 --approx`, HMMA.F16 in `--no-fp8 --approx`).
  // Leaves `--no-fp8`, `--f32`, and Chai-1 grouped OPM 100% untouched!
#if LF_OPM_FUSED_WIDE_SM12
  if (t.C != 128) return runWide(t, pre, L, R, norm, after, keep0, O);
#endif
  const int n = t.n, S = t.S, C = t.C;
  if (ccOf() != 120 || sharded(t) || O != 32 || C != 128 || S <= OPM_SHALLOW || n < 1) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  const bool wantMx8 = MXFP8_MODEL && fp8Tensor() && (LF_OPM_FUSED_SM12 == 1 || lfmath::allowApprox());
  // (the 16-bit form is behind: --no-fp8 --approx, RTX PRO 6000, 1,000 and 1,400 tokens: OpenBind-0, Boltz-2 and RosettaFold3 folds
  // 0.9 to 1.4% longer with it. R, who wrote it, agrees)
  const bool wantH16 = LF_OPM_H16_SM12 && !fp8Tensor() && lfmath::allowApprox();
  if (!wantMx8 && !wantH16) return false;
  if (!L || !R || !norm || !pairBase(t)) return false;
  if ((((uintptr_t)L | (uintptr_t)R) & 15) != 0) return false;
  if (((uintptr_t)pairBase(t) & (t.p16 ? 7 : 15)) != 0) return false;
  const std::string wName = pre + ".outputW", bName = pre + ".outputB";
  if (lenW(wName) != (size_t)32 * 32 * 128 || lenW(bName) != 128) return false;
  if (!fitsSmem(wantMx8 ? MX_SMEM : H16_SMEM)) return false;

  unsigned* ovf = nullptr;
  if (!ensureReady(wantMx8, ovf)) return false;

  const int nI = (n + 15) / 16, nJ = (n + 3) / 4;
  const size_t nRows = (size_t)nI * 512 + (size_t)nJ * 128;
  const half* wOut = Wh(wName);
  const float* bias = W(bName);

  if (wantMx8) {
    const int Sp = (S + 127) & ~127;
    const size_t lrBytes = nRows * (size_t)Sp;
    const size_t sfElems = (size_t)(Sp >> 7) * nRows;
    const size_t needBytes = lrBytes + sfElems * sizeof(uint32_t);
    if (!roomFor(needBytes, {"opm.lr12", "opm.sf12", "opm.Pt", "opm.Pp", "opm.X"})) return false;
    const WOutMx8* we = packedWOutMx8(wOut);
    if (!we) return false;
    releaseScratch({"opm.Pt", "opm.Pp", "opm.X"});
    uint8_t* lrBuf = scratch<uint8_t>("opm.lr12", lrBytes);
    uint32_t* sfBuf = scratch<uint32_t>("opm.sf12", sfElems);
    float* keep = keep0 ? opm0::plane(t) : nullptr;
    fl90::PV_HACC_USED = true;
    runMx8(t.p16, L, R, lrBuf, sfBuf, we->w8, we->sfW, bias, norm, pairBase(t), keep, n, S, after, ovf, STREAM);
    if (keep) opm0::kept(t, true);
    return true;
  } else {
    const int Sp16 = (S + 31) & ~31;
    const size_t lrElems = nRows * (size_t)Sp16;
    const size_t needBytes = lrElems * sizeof(half);
    if (!roomFor(needBytes, {"opm.lr12", "opm.Pt", "opm.Pp", "opm.X"})) return false;
    const half* w16 = packedWOutH16(wOut);
    if (!w16) return false;
    releaseScratch({"opm.Pt", "opm.Pp", "opm.X"});
    half* lrBuf = scratch<half>("opm.lr12", lrElems);
    const int shift = (S > 32) ? (int)std::ceil(std::log2((double)S / 32)) : 0;
    const int shL = shift / 2, shR = shift - shL;
    const float scL = std::ldexp(1.f, -shL), scR = std::ldexp(1.f, -shR), up = std::ldexp(1.f, shift);
    float* keep = keep0 ? opm0::plane(t) : nullptr;
    fl90::PV_HACC_USED = true;
    runH16(t.p16, L, R, lrBuf, w16, bias, norm, pairBase(t), keep, n, S, scL, scR, up, after, ovf, STREAM);
    if (keep) opm0::kept(t, true);
    return true;
  }
}
}  // namespace opm12
#endif
