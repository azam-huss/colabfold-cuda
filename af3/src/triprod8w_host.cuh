// triprod8w_host.cuh — Cycle 020 AF3-only host glue for triprod8w12_tu.cu.
// Included inside tricontract.cuh ONLY when LF_TRIPROD8_WIDE != 0 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "triprod8w.h"
#if LF_TRIPROD8_WIDE && defined(LF_AF3_MAIN_TU)

namespace triprod8w {

inline bool tryLaunchBf16(int np, int ldA, size_t csA, int ldC, size_t csC, int D, int L, int B_live, int B_round,
                          float alpha, const void* a, const void* b, void* p, cudaStream_t stream) {
  if (ccOf() != 120 && ccOf() != 121) return false;
  if (B_live <= 0 || np <= 0 || D <= 0) return false;
  Shape s{};
  s.np = np; s.ldA = ldA; s.ldC = ldC; s.D = D;
  s.L = (L > 0) ? L : np;
  s.B_live = B_live;
  s.B_round = (B_round > 0) ? B_round : B_live;
  s.csA = csA;
  s.csC = csC;
  s.outE4 = false;
  return launch12(s, alpha, a, b, p, stream);
}

inline bool tryLaunchE4(int np, int ldA, size_t csA, int ldC, size_t csC, int D, int L, int B_live, int B_round,
                        float alpha, const void* a, const void* b, void* p, cudaStream_t stream) {
  if (ccOf() != 120 && ccOf() != 121) return false;
  if (B_live <= 0 || np <= 0 || D <= 0) return false;
  Shape s{};
  s.np = np; s.ldA = ldA; s.ldC = ldC; s.D = D;
  s.L = (L > 0) ? L : np;
  s.B_live = B_live;
  s.B_round = (B_round > 0) ? B_round : B_live;
  s.csA = csA;
  s.csC = csC;
  s.outE4 = true;
  return launch12(s, alpha, a, b, p, stream);
}

}  // namespace triprod8w
#endif
