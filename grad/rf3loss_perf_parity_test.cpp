// Differential 0-ULP parity, adversarial edge-case, and performance benchmark suite for grad/rf3loss.h.
#include "rf3loss.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

// Verbatim baseline rf3::{distogramLoss, noiseStart, binOfF, binOf, capAtoms, framePriority, atomFrames, frames, plddtLoss, resolvedLoss, pdeLoss, paeLoss}
// from origin/faster (87a8f991) for exact 0-ULP bit-for-bit verification.
namespace ref_rf3 {

using rf3::Frames;
using rf3::rigidFrom3;
namespace py312 = rf3::py312;

template <class R> inline double distogramLoss(const of3::Layout& L, const std::vector<double>& xt, const std::vector<double>& gm,
                                               const R* logits, int K, double scale, double* g) {
  std::vector<int> ri; std::vector<char> ok; of3::reps(L, gm, ri, ok);
  double cnt = 0;
  for (int i = 0; i < L.n; ++i) for (int j = 0; j < L.n; ++j) cnt += ok[i] && ok[j];
  const double den = cnt + 1e-4;
  double sum = 0;
  for (int i = 0; i < L.n; ++i) for (int j = 0; j < L.n; ++j) {
    if (!ok[i] || !ok[j]) continue;
    double d2 = 0; for (int p = 0; p < 3; ++p) { const double e = xt[ri[i] * 3 + p] - xt[ri[j] * 3 + p]; d2 += e * e; }
    const double d = std::sqrt(d2);
    int bin = 0; for (int k = 0; k < 64; ++k) bin += 2.0 + 20.0 * k / 63 < d;
    const size_t ij = (size_t)i * L.n + j;
    sum += of3::crossEntropy(logits + ij * K, K, bin, scale / den, g ? g + ij * K : nullptr);
  }
  return sum / den;
}

inline std::vector<double> noiseStart(const of3::Layout& L, const std::vector<int>& asym, const std::vector<double>& xt,
                                      const std::vector<double>& gm) {
  const size_t A = L.atoms();
  std::vector<double> rf3Start;
  const double NaN = std::nan("");
  rf3Start.assign(A * 3, NaN);
  for (size_t i = 0; i < A; ++i) if (gm[i] > 0) for (int q = 0; q < 3; ++q) rf3Start[i * 3 + q] = xt[i * 3 + q];
  for (int t = 0; t < L.n; ++t) {
    if (L.atomized[t]) continue;
    bool any = false;
    for (int k = 0; k < L.dense; ++k) { const size_t i = (size_t)t * L.dense + k; any = any || (L.exists[i] && !(gm[i] > 0)); }
    if (!any) continue;
    const int rep = L.rep[t], cen = L.lddtRep[t];
    const int at = rep >= 0 && gm[rep] > 0 ? rep : cen;
    for (int k = 0; k < L.dense; ++k) {
      const size_t i = (size_t)t * L.dense + k;
      if (L.exists[i] && !(gm[i] > 0)) for (int q = 0; q < 3; ++q) rf3Start[i * 3 + q] = at >= 0 ? rf3Start[(size_t)at * 3 + q] : NaN;
    }
  }
  std::map<int, std::vector<int>> chains;
  for (int t = 0; t < L.n; ++t) chains[asym[t]].push_back(t);
  for (auto& [c, toks] : chains) {
    std::vector<char> res(toks.size(), 0);
    for (size_t u = 0; u < toks.size(); ++u)
      for (int k = 0; k < L.dense; ++k) { const size_t i = (size_t)toks[u] * L.dense + k; res[u] = res[u] || (L.exists[i] && gm[i] > 0); }
    std::vector<size_t> yes; for (size_t u = 0; u < toks.size(); ++u) if (res[u]) yes.push_back(u);
    if (yes.size() == toks.size() || yes.empty()) continue;
    for (size_t u = 0; u < toks.size(); ++u) {
      if (res[u]) continue;
      size_t best = yes[0];
      for (size_t y : yes) if ((y > u ? y - u : u - y) < (best > u ? best - u : u - best)) best = y;
      const int src = L.rep[toks[best]];
      for (int k = 0; k < L.dense; ++k) {
        const size_t i = (size_t)toks[u] * L.dense + k;
        if (L.exists[i]) for (int q = 0; q < 3; ++q) rf3Start[i * 3 + q] = src >= 0 ? rf3Start[(size_t)src * 3 + q] : NaN;
      }
    }
  }
  for (double& v : rf3Start) if (std::isnan(v)) v = 0;
  return rf3Start;
}

inline int refFramePriority(int z) {
  static const char* SYM[] = {"H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc",
    "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
    "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr",
    "Ra", "Ac", "Th", "Pa", "U"};
  static const std::vector<std::string> PRIORITY = {"F", "Cl", "Br", "I", "O", "S", "Se", "Te", "N", "P", "As", "Sb", "C", "Si", "Sn",
    "Pb", "B", "Al", "Zn", "Hg", "Cu", "Au", "Ni", "Pd", "Pt", "Co", "Rh", "Ir", "Pr", "Fe", "Ru", "Os", "Mn", "Re", "Cr", "Mo", "W", "V",
    "U", "Tb", "Y", "Be", "Mg", "Ca", "Li", "K", "ATM"};
  const std::string s = z >= 1 && z <= 92 ? SYM[z - 1] : "ATM";
  for (size_t k = 0; k < PRIORITY.size(); ++k) if (PRIORITY[k] == s) return (int)k;
  return (int)PRIORITY.size() - 1;
}

inline std::vector<std::array<int, 4>> atomFrames(int n, int dense, const float* predMask, const int* element, const int* asym,
                                                  const int* isLigand, const int* isMod, const float* bonds) {
  std::vector<std::array<int, 4>> out;
  std::vector<int> chains;
  for (int t = 0; t < n; ++t) if (isLigand[t] || isMod[t]) chains.push_back(asym[t]);
  std::sort(chains.begin(), chains.end()); chains.erase(std::unique(chains.begin(), chains.end()), chains.end());
  for (int c : chains) {
    std::vector<int> toks; for (int t = 0; t < n; ++t) if (asym[t] == c && (isLigand[t] || isMod[t])) toks.push_back(t);
    const int m = (int)toks.size();
    std::vector<int> pri(m);
    for (int a = 0; a < m; ++a) {
      int live = -1;
      for (int k = 0; k < dense; ++k) if (predMask[(size_t)toks[a] * dense + k] > 0) live = k;
      pri[a] = refFramePriority(element[(size_t)toks[a] * dense + live]);
    }
    std::vector<int> nodes; std::vector<std::vector<int>> adj(m); std::vector<char> seen(m, 0);
    for (int a = 0; a < m; ++a) for (int b = a + 1; b < m; ++b) {
      if (!bonds || !(bonds[(size_t)toks[a] * n + toks[b]] > 0)) continue;
      if (!seen[a]) { seen[a] = 1; nodes.push_back(a); }
      if (!seen[b]) { seen[b] = 1; nodes.push_back(b); }
      adj[a].push_back(b); adj[b].push_back(a);
    }
    std::vector<std::array<int, 3>> paths;
    for (int u : nodes) for (int v : adj[u]) for (int w : adj[v]) {
      if (w == u) continue;
      paths.push_back(u < w ? std::array<int, 3>{u, v, w} : std::array<int, 3>{w, v, u});
    }
    const auto frames = py312::setOrder(paths);
    for (int a = 0; a < m; ++a) {
      std::vector<std::array<int, 3>> with;
      for (const auto& f : frames) if (f[1] == a) with.push_back(f);
      if (with.empty()) for (const auto& f : frames) if (f[0] == a || f[1] == a || f[2] == a) with.push_back(f);
      if (with.empty()) continue;
      std::vector<std::vector<int>> key;
      for (const auto& f : with) {
        std::vector<int> p; for (int x : f) if (x != a) p.push_back(pri[x]);
        std::sort(p.begin(), p.end()); key.push_back(p);
      }
      std::vector<size_t> order(with.size()); for (size_t i = 0; i < order.size(); ++i) order[i] = i;
      std::stable_sort(order.begin(), order.end(), [&](size_t x, size_t y) { return key[x] < key[y]; });
      const auto& f = with[order[0]];
      out.push_back({toks[a], toks[f[0]], toks[f[1]], toks[f[2]]});
    }
  }
  return out;
}

inline Frames frames(const of3::Layout& L, const int* names, const std::vector<std::array<int, 4>>& lig) {
  const int n = L.n, D = L.dense;
  Frames F; F.f.assign(n, {-1, -1, -1}); F.has.assign(n, 0); F.ca.assign(n, -1);
  for (int t = 0; t < n; ++t) {
    if (L.atomized[t]) { F.ca[t] = L.start[t]; continue; }
    auto slot = [&](const char* want) {
      for (int k = 0; k < D; ++k) {
        const size_t i = (size_t)t * D + k;
        if (!L.exists[i]) continue;
        std::string nm; for (int q = 0; q < 4; ++q) { const int ch = names[i * 4 + q]; if (ch > 0) nm += (char)(ch + 32); }
        if (nm == want) return (int)i;
      }
      return -1;
    };
    const bool prot = L.protein[t];
    F.ca[t] = slot(prot ? "CA" : "C1'");
    const std::array<int, 3> fr = prot ? std::array<int, 3>{slot("N"), slot("CA"), slot("C")} : std::array<int, 3>{slot("O4'"), slot("C1'"), slot("C2'")};
    if (fr[0] >= 0 && fr[1] >= 0 && fr[2] >= 0) { F.f[t] = fr; F.has[t] = 1; }
  }
  for (const auto& q : lig) {
    if (q[0] < 0 || q[0] >= n || q[1] < 0 || q[1] >= n || q[2] < 0 || q[2] >= n || q[3] < 0 || q[3] >= n) continue;
    const std::array<int, 3> fr = {L.start[q[1]], L.start[q[2]], L.start[q[3]]};
    if (fr[0] >= 0 && fr[1] >= 0 && fr[2] >= 0) { F.f[q[0]] = fr; F.has[q[0]] = 1; }
  }
  return F;
}

template <class R> inline double plddtLoss(const of3::Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                                           const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  const size_t A = L.atoms();
  std::vector<size_t> live; for (size_t i = 0; i < A; ++i) if (L.exists[i] && gm[i] > 0) live.push_back(i);
  const double den = (double)live.size() + 1e-6;
  return of3::rowsInParallel(live.size(), [&](size_t a0, size_t a1) {
    double part = 0;
    for (size_t a = a0; a < a1; ++a) {
      const size_t l = live[a];
      double num = 0, cnt = 0;
      for (size_t m : live) {
        if (l / L.dense == m / L.dense) continue;
        float g2 = 0, p2 = 0;
        for (int q = 0; q < 3; ++q) {
          const float e = (float)xt[l * 3 + q] - (float)xt[m * 3 + q], f = (float)x[l * 3 + q] - (float)x[m * 3 + q];
          g2 += e * e; p2 += f * f;
        }
        const float dg = std::sqrt(g2);
        if (!(dg < 15.0f)) continue;
        const float del = std::fabs(dg - std::sqrt(p2));
        num += 0.25 * ((del < 4.0f) + (del < 2.0f) + (del < 1.0f) + (del < 0.5f)); cnt += 1;
      }
      const int bin = rf3::binOfF((float)num / ((float)cnt + 1e-6f), 1.0, K);
      part += of3::crossEntropy(logits + L.headRow(l) * K, K, bin, scale / den, g ? g + L.headRow(l) * K : nullptr);
    }
    return part;
  }) / den;
}

template <class R> inline double pdeLoss(const of3::Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                                         const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  std::vector<int> ri; std::vector<char> ok; of3::reps(L, gm, ri, ok);
  double cnt = 0; for (int i = 0; i < L.n; ++i) for (int j = 0; j < L.n; ++j) cnt += ok[i] && ok[j];
  const double den = cnt + 1e-6;
  double sum = 0;
  for (int i = 0; i < L.n; ++i) for (int j = 0; j < L.n; ++j) {
    if (!ok[i] || !ok[j]) continue;
    double g2 = 0, p2 = 0;
    for (int q = 0; q < 3; ++q) { const double e = xt[ri[i] * 3 + q] - xt[ri[j] * 3 + q], f = x[ri[i] * 3 + q] - x[ri[j] * 3 + q]; g2 += e * e; p2 += f * f; }
    const size_t ij = (size_t)i * L.n + j;
    sum += of3::crossEntropy(logits + ij * K, K, rf3::binOf(std::fabs(std::sqrt(g2) - std::sqrt(p2)), 32.0, K), scale / den, g ? g + ij * K : nullptr);
  }
  return sum / den;
}

template <class R> inline double paeLoss(const Frames& F, int n, const std::vector<double>& x, const std::vector<double>& xt,
                                         const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  std::vector<char> fi(n, 0), tj(n, 0);
  auto usable = [&](int a) { return rf3::detail::resolvedXYZ(a, gm, xt) && rf3::detail::finiteXYZ(x, (size_t)a); };
  for (int t = 0; t < n; ++t) {
    fi[t] = (size_t)t < F.has.size() && (size_t)t < F.f.size() && F.has[t] && usable(F.f[t][0]) && usable(F.f[t][1]) && usable(F.f[t][2]);
    tj[t] = (size_t)t < F.ca.size() && usable(F.ca[t]);
  }
  double cnt = 0; for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) cnt += fi[i] && tj[j];
  const double den = cnt + 1e-6;
  double sum = 0;
  for (int i = 0; i < n; ++i) {
    if (!fi[i]) continue;
    double Rp[3][3], Rt[3][3];
    rigidFrom3(&x[(size_t)F.f[i][0] * 3], &x[(size_t)F.f[i][1] * 3], &x[(size_t)F.f[i][2] * 3], Rp);
    rigidFrom3(&xt[(size_t)F.f[i][0] * 3], &xt[(size_t)F.f[i][1] * 3], &xt[(size_t)F.f[i][2] * 3], Rt);
    const size_t o = (size_t)F.f[i][1] * 3;
    for (int j = 0; j < n; ++j) {
      if (!tj[j]) continue;
      const size_t c = (size_t)F.ca[j] * 3;
      double e2 = 0;
      for (int k = 0; k < 3; ++k) {
        double a = 0, b = 0;
        for (int q = 0; q < 3; ++q) { a += Rp[q][k] * (x[c + q] - x[o + q]); b += Rt[q][k] * (xt[c + q] - xt[o + q]); }
        e2 += (a - b) * (a - b);
      }
      const size_t ij = (size_t)i * n + j;
      sum += of3::crossEntropy(logits + ij * K, K, rf3::binOf(std::sqrt(e2 + 1e-4), 32.0, K), scale / den, g ? g + ij * K : nullptr);
    }
  }
  return sum / den;
}

}  // namespace ref_rf3

static void assertBitDouble(double got, double want, const char* label) {
  if (std::memcmp(&got, &want, sizeof(double)) != 0) {
    if (std::isnan(got) && std::isnan(want)) return;
    std::fprintf(stderr, "FAIL %s: scalar %.17g (%llx) != %.17g (%llx)\n",
                 label, got, *(unsigned long long*)&got, want, *(unsigned long long*)&want);
    std::exit(1);
  }
}

static void assertBitVec(const std::vector<double>& got, const std::vector<double>& want, const char* label) {
  if (got.size() != want.size()) {
    std::fprintf(stderr, "FAIL %s: size %zu != %zu\n", label, got.size(), want.size());
    std::exit(1);
  }
  for (size_t i = 0; i < got.size(); ++i) {
    if (std::memcmp(&got[i], &want[i], sizeof(double)) != 0) {
      if (std::isnan(got[i]) && std::isnan(want[i])) continue;
      std::fprintf(stderr, "FAIL %s[%zu]: %.17g != %.17g\n", label, i, got[i], want[i]);
      std::exit(1);
    }
  }
}

static void setSlotName(std::vector<int>& names, size_t sl, const char* s) {
  for (int q = 0; q < 4 && s[q]; ++q) names[sl * 4 + q] = (int)s[q] - 32;
}

struct RF3LossCase {
  of3::Layout L;
  std::vector<float> existsF, bonds;
  std::vector<int> names, element, asym, isDna, isRna, isLig, isMod;
  std::vector<double> xt, x, gm;
};

static RF3LossCase buildRF3LossCase(uint64_t seed, int nChains, int resPerChain, int nLigands, int ligAtoms, int dense = 8) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> N(0.0, 1.0);
  std::uniform_real_distribution<double> U(0.0, 1.0);

  RF3LossCase C;
  const int nTok = nChains * resPerChain + nLigands * ligAtoms;
  C.existsF.assign((size_t)nTok * dense, 0.0f);
  C.names.assign((size_t)nTok * dense * 4, 0);
  C.element.assign((size_t)nTok * dense, 6);
  C.asym.resize((size_t)nTok);
  C.isDna.assign((size_t)nTok, 0);
  C.isRna.assign((size_t)nTok, 0);
  C.isLig.assign((size_t)nTok, 0);
  C.isMod.assign((size_t)nTok, 0);
  C.bonds.assign((size_t)nTok * nTok, 0.0f);
  C.xt.assign((size_t)nTok * dense * 3, 0.0);
  C.x.assign((size_t)nTok * dense * 3, 0.0);
  C.gm.assign((size_t)nTok * dense, 0.0);

  int t = 0;
  for (int c = 0; c < nChains; ++c) {
    const bool nuc = (c % 3 == 2);
    const double cx = (c % 3) * 14.0, cy = (c / 3) * 14.0;
    for (int r = 0; r < resPerChain; ++r, ++t) {
      C.asym[(size_t)t] = c * 5 + 1;
      C.isRna[(size_t)t] = nuc ? 1 : 0;
      const double bx = cx + 8.0 * std::cos(0.37 * r);
      const double by = cy + 8.0 * std::sin(0.37 * r);
      const double bz = 0.45 * r;
      const bool resTok = U(rng) > 0.08;
      if (!nuc) {
        const char* pNames[5] = {"N", "CA", "C", "O", "CB"};
        const int nAt = (r % 9 == 0) ? 4 : 5;
        for (int s = 0; s < nAt; ++s) {
          const size_t sl = (size_t)t * dense + (size_t)s;
          C.existsF[sl] = 1.0f;
          setSlotName(C.names, sl, pNames[s]);
          C.element[sl] = (s == 0) ? 7 : ((s == 3) ? 8 : 6);
          C.xt[sl * 3 + 0] = bx + 1.3 * std::cos(s * 1.1);
          C.xt[sl * 3 + 1] = by + 1.3 * std::sin(s * 1.1);
          C.xt[sl * 3 + 2] = bz + 0.4 * s;
          C.x[sl * 3 + 0] = C.xt[sl * 3 + 0] + 0.35 * N(rng);
          C.x[sl * 3 + 1] = C.xt[sl * 3 + 1] + 0.35 * N(rng);
          C.x[sl * 3 + 2] = C.xt[sl * 3 + 2] + 0.35 * N(rng);
          C.gm[sl] = (resTok && U(rng) > 0.03) ? 1.0 : 0.0;
        }
      } else {
        const char* rNames[5] = {"O4'", "C1'", "C2'", "C4", "N9"};
        for (int s = 0; s < 5; ++s) {
          const size_t sl = (size_t)t * dense + (size_t)s;
          C.existsF[sl] = 1.0f;
          setSlotName(C.names, sl, rNames[s]);
          C.element[sl] = (s == 0) ? 8 : ((s == 4) ? 7 : 6);
          C.xt[sl * 3 + 0] = bx + 1.4 * std::cos(s * 1.2);
          C.xt[sl * 3 + 1] = by + 1.4 * std::sin(s * 1.2);
          C.xt[sl * 3 + 2] = bz + 0.45 * s;
          C.x[sl * 3 + 0] = C.xt[sl * 3 + 0] + 0.4 * N(rng);
          C.x[sl * 3 + 1] = C.xt[sl * 3 + 1] + 0.4 * N(rng);
          C.x[sl * 3 + 2] = C.xt[sl * 3 + 2] + 0.4 * N(rng);
          C.gm[sl] = resTok ? 1.0 : 0.0;
        }
      }
    }
  }
  const int elems[8] = {6, 7, 8, 9, 15, 16, 17, 30};
  for (int l = 0; l < nLigands; ++l) {
    const int baseTok = t;
    for (int a = 0; a < ligAtoms; ++a, ++t) {
      C.asym[(size_t)t] = 500 + l;
      C.isLig[(size_t)t] = 1;
      const size_t sl = (size_t)t * dense;
      C.existsF[sl] = 1.0f;
      setSlotName(C.names, sl, "C1");
      C.element[sl] = elems[(a + l) & 7];
      C.xt[sl * 3 + 0] = 6.0 * l + 1.8 * std::cos(a * 0.7);
      C.xt[sl * 3 + 1] = 4.0 + 1.8 * std::sin(a * 0.7);
      C.xt[sl * 3 + 2] = 3.0 + 0.3 * a;
      C.x[sl * 3 + 0] = C.xt[sl * 3 + 0] + 0.3 * N(rng);
      C.x[sl * 3 + 1] = C.xt[sl * 3 + 1] + 0.3 * N(rng);
      C.x[sl * 3 + 2] = C.xt[sl * 3 + 2] + 0.3 * N(rng);
      C.gm[sl] = U(rng) > 0.05 ? 1.0 : 0.0;
      if (a > 0) {
        C.bonds[(size_t)(baseTok + a - 1) * nTok + (baseTok + a)] = 1.0f;
        C.bonds[(size_t)(baseTok + a) * nTok + (baseTok + a - 1)] = 1.0f;
      }
      if (a >= 3 && (a % 4 == 0)) {
        C.bonds[(size_t)(baseTok + a - 3) * nTok + (baseTok + a)] = 1.0f;
        C.bonds[(size_t)(baseTok + a) * nTok + (baseTok + a - 3)] = 1.0f;
      }
    }
  }
  C.L = of3::makeLayout(nTok, dense, C.existsF.data(), C.names.data(), C.isDna.data(), C.isRna.data(),
                        C.isLig.data(), C.isMod.data(), C.asym.data(), nullptr);
  return C;
}

static void assertFullRF3LossParity(const char* label, const RF3LossCase& C, uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<float> U(-1.5f, 1.5f);

  const auto nsRef = ref_rf3::noiseStart(C.L, C.asym, C.xt, C.gm);
  const auto nsNew = rf3::noiseStart(C.L, C.asym, C.xt, C.gm);
  assertBitVec(nsNew, nsRef, "noiseStart");

  const auto afRef = ref_rf3::atomFrames(C.L.n, C.L.dense, C.existsF.data(), C.element.data(), C.asym.data(),
                                         C.isLig.data(), C.isMod.data(), C.bonds.data());
  const auto afNew = rf3::atomFrames(C.L.n, C.L.dense, C.existsF.data(), C.element.data(), C.asym.data(),
                                     C.isLig.data(), C.isMod.data(), C.bonds.data());
  assert(afRef == afNew);

  const auto frRef = ref_rf3::frames(C.L, C.names.data(), afRef);
  const auto frNew = rf3::frames(C.L, C.names.data(), afNew);
  assert(frRef.f == frNew.f && frRef.has == frNew.has && frRef.ca == frNew.ca);

  const size_t n2 = (size_t)C.L.n * C.L.n;
  std::vector<float> lgDist(n2 * 65), lgPde(n2 * 64), lgPae(n2 * 64), lgPlddt(C.L.atoms() * 50);
  for (float& v : lgDist) v = U(rng);
  for (float& v : lgPde) v = U(rng);
  for (float& v : lgPae) v = U(rng);
  for (float& v : lgPlddt) v = U(rng);

  {
    std::vector<double> gRef(lgDist.size(), 0.0), gNew(lgDist.size(), 0.0);
    const double lRef = ref_rf3::distogramLoss(C.L, C.xt, C.gm, lgDist.data(), 65, 0.75, gRef.data());
    const double lNew = rf3::distogramLoss(C.L, C.xt, C.gm, lgDist.data(), 65, 0.75, gNew.data());
    assertBitDouble(lNew, lRef, label);
    assertBitVec(gNew, gRef, "distogramGrad");
  }
  {
    std::vector<double> gRef(lgPlddt.size(), 0.0), gNew(lgPlddt.size(), 0.0);
    const double lRef = ref_rf3::plddtLoss(C.L, C.x, C.xt, C.gm, lgPlddt.data(), 50, 1.25, gRef.data());
    const double lNew = rf3::plddtLoss(C.L, C.x, C.xt, C.gm, lgPlddt.data(), 50, 1.25, gNew.data());
    assertBitDouble(lNew, lRef, "plddtLoss");
    assertBitVec(gNew, gRef, "plddtGrad");
  }
  {
    std::vector<double> gRef(lgPde.size(), 0.0), gNew(lgPde.size(), 0.0);
    const double lRef = ref_rf3::pdeLoss(C.L, C.x, C.xt, C.gm, lgPde.data(), 64, 0.9, gRef.data());
    const double lNew = rf3::pdeLoss(C.L, C.x, C.xt, C.gm, lgPde.data(), 64, 0.9, gNew.data());
    assertBitDouble(lNew, lRef, "pdeLoss");
    assertBitVec(gNew, gRef, "pdeGrad");
  }
  {
    std::vector<double> gRef(lgPae.size(), 0.0), gNew(lgPae.size(), 0.0);
    const double lRef = ref_rf3::paeLoss(frRef, C.L.n, C.x, C.xt, C.gm, lgPae.data(), 64, 1.1, gRef.data());
    const double lNew = rf3::paeLoss(frNew, C.L.n, C.x, C.xt, C.gm, lgPae.data(), 64, 1.1, gNew.data());
    assertBitDouble(lNew, lRef, "paeLoss");
    assertBitVec(gNew, gRef, "paeGrad");
  }
}

static void checkCutoffsAndTies() {
  for (int n : {0, 1, 63, 64}) {
    of3::Layout L;
    L.n = n; L.dense = 1; L.exists.assign(n, 1);
    std::vector<double> xyz(3 * n), gm(n, 1.0);
    for (int i = 0; i < n; ++i) xyz[3 * i + 1] = 100.0 * i;
    // Three isolated pairs straddle a cell boundary. Only the first is inside.
    const float d[] = {std::nextafter(15.f, 0.f), 15.f, std::nextafter(15.f, 16.f)};
    for (int p = 0; p < 3 && 2 * p + 1 < n; ++p) {
      xyz[6 * p] = -0.03125;
      xyz[6 * p + 3] = d[p] - 0.03125;
      xyz[6 * p + 4] = xyz[6 * p + 1];
    }
    std::vector<float> logits(50 * n, 0.0f);
    std::vector<double> a(logits.size(), 0.125), b = a;
    const double ref = ref_rf3::plddtLoss(L, xyz, xyz, gm, logits.data(), 50, 1., a.data());
    const double got = rf3::plddtLoss(L, xyz, xyz, gm, logits.data(), 50, 1., b.data());
    assertBitDouble(got, ref, "pLDDT cutoff");
    assertBitVec(b, a, "pLDDT cutoff gradient");
  }
  of3::Layout L;
  L.n = 3; L.dense = 1; L.exists.assign(3, 1); L.atomized.assign(3, 1);
  L.rep = L.lddtRep = L.start = {0, 1, 2};
  const std::vector<double> xyz{1, 0, 0, 0, 0, 0, 2, 0, 0};
  const auto filled = rf3::noiseStart(L, {-7, -7, -7}, xyz, {1, 0, 1});
  assertBitDouble(filled[3], 1.0, "leftmost fill tie");
  const auto kept = rf3::capAtoms(L, {2, 0}, 1, {1, 0, 0, 0, 0, 0, -1, 0, 0}, {1, 1, 1}, 1);
  if (kept != std::vector<int>{2}) std::abort();
}

int main(int argc, char** argv) {
  checkCutoffsAndTies();
  std::printf("Verifying framePriority LUT across z in [-10..120] and BinTable exactness across all bin edges...\n");
  for (int z = -10; z <= 120; ++z) {
    if (rf3::framePriority(z) != ref_rf3::refFramePriority(z)) {
      std::fprintf(stderr, "FAIL framePriority(%d): got %d want %d\n",
                   z, rf3::framePriority(z), ref_rf3::refFramePriority(z));
      return 1;
    }
  }
  {
    rf3::detail::BinTableF tf(1.0, 50);
    for (int k = 0; k <= 200; ++k) {
      const float v = (float)k * 0.005f;
      for (float x : {std::nextafter(v, -1.f), v, std::nextafter(v, 2.f)}) {
        assert(tf(x) == rf3::binOfF(x, 1.0, 50));
      }
    }
    assert(tf(std::numeric_limits<float>::quiet_NaN()) == rf3::binOfF(std::numeric_limits<float>::quiet_NaN(), 1.0, 50));
    rf3::detail::BinTableD td(32.0, 64);
    for (int k = 0; k <= 128; ++k) {
      const double v = k * 0.25;
      for (double x : {std::nextafter(v, -1.0), v, std::nextafter(v, 64.0)}) {
        assert(td(x) == rf3::binOf(x, 32.0, 64));
      }
    }
    assert(td(std::numeric_limits<double>::quiet_NaN()) == rf3::binOf(std::numeric_limits<double>::quiet_NaN(), 32.0, 64));
  }

  // Adversarial crossEntropyFast 0-ULP checks (float + double, g + nullptr, NaN/Inf/-0.0/underflow across K).
  {
    std::mt19937_64 rng(4242);
    std::uniform_real_distribution<double> UD(-8.0, 8.0);
    const double NaN = std::numeric_limits<double>::quiet_NaN();
    const double Inf = std::numeric_limits<double>::infinity();
    for (int K : {1, 2, 3, 7, 8, 15, 16, 50, 64, 65, 128, 129}) {
      std::vector<double> ld(K);
      std::vector<float> lf(K);
      for (int mode = 0; mode < 8; ++mode) {
        for (int k = 0; k < K; ++k) {
          double v = UD(rng);
          if (mode == 1) v = -800.0 + k;
          else if (mode == 2) v = 0.0;
          else if (mode == 3) v = (k == 0) ? -0.0 : +0.0;
          else if (mode == 4) v = (k == 0) ? NaN : v;
          else if (mode == 5) v = (k == K / 2) ? NaN : v;
          else if (mode == 6) v = (k == 0) ? Inf : ((k == K - 1) ? -Inf : v);
          else if (mode == 7) v = -708.3964185322641 + (k - K / 2) * 0.5;
          ld[k] = v; lf[k] = (float)v;
        }
        const int bin = K / 2;
        std::vector<double> gRefD(K, 0.125), gOptD = gRefD, gRefF(K, 0.125), gOptF = gRefF;
        assertBitDouble(rf3::detail::crossEntropyFast(ld.data(), K, bin, 0.42, gOptD.data()),
                        of3::crossEntropy(ld.data(), K, bin, 0.42, gRefD.data()), "ceFastD");
        assertBitVec(gOptD, gRefD, "ceFastD_grad");
        assertBitDouble(rf3::detail::crossEntropyFast(ld.data(), K, bin, 0.42, nullptr),
                        of3::crossEntropy(ld.data(), K, bin, 0.42, nullptr), "ceFastD_nog");
        assertBitDouble(rf3::detail::crossEntropyFast(lf.data(), K, bin, 0.42, gOptF.data()),
                        of3::crossEntropy(lf.data(), K, bin, 0.42, gRefF.data()), "ceFastF");
        assertBitVec(gOptF, gRefF, "ceFastF_grad");
        assertBitDouble(rf3::detail::crossEntropyFast(lf.data(), K, bin, 0.42, nullptr),
                        of3::crossEntropy(lf.data(), K, bin, 0.42, nullptr), "ceFastF_nog");
      }
    }
  }

  // Directed rounding mode parity for crossEntropyFast at K in {50, 64, 65}.
  {
    const int prevRound = std::fegetround();
    const int modes[] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
    const int ks[] = {50, 64, 65};
    std::mt19937 rng(20261229u);
    std::uniform_real_distribution<double> udist(-12.0, 12.0);
    for (int rm : modes) {
      if (std::fesetround(rm) != 0) continue;
      for (int K : ks) {
        std::vector<double> ld(K);
        std::vector<float> lf(K);
        for (int k = 0; k < K; ++k) {
          ld[k] = udist(rng);
          lf[k] = (float)ld[k];
        }
        const int bin = K / 2;
        std::vector<double> gRefD(K, 0.125), gOptD = gRefD, gRefF(K, 0.125), gOptF = gRefF;
        assertBitDouble(rf3::detail::crossEntropyFast(ld.data(), K, bin, 0.42, gOptD.data()),
                        of3::crossEntropy(ld.data(), K, bin, 0.42, gRefD.data()), "ceFastD_rm");
        assertBitVec(gOptD, gRefD, "ceFastD_rm_grad");
        assertBitDouble(rf3::detail::crossEntropyFast(lf.data(), K, bin, 0.42, gOptF.data()),
                        of3::crossEntropy(lf.data(), K, bin, 0.42, gRefF.data()), "ceFastF_rm");
        assertBitVec(gOptF, gRefF, "ceFastF_rm_grad");
      }
    }
    std::fesetround(prevRound);
  }

  // Spurious FE_UNDERFLOW regression witnesses for crossEntropyFast.
  {
    const int prevRound = std::fegetround();
    std::fesetround(FE_TONEAREST);
    const double cases[][4] = {
        {0.0, -1e-200, 0.0, 0.0},
        {0.0, -1e-320, 0.0, 0.0},
        {0.0, -std::log(2.0) - 1e-200, 0.0, 0.0},
        {0.0, -1e-200, -1e-250, 0.0},
    };
    for (const auto& lg4 : cases) {
      for (int K : {4, 8, 50, 64, 65}) {
        std::vector<double> ld(K, 0.0);
        for (int i = 0; i < 4; ++i) ld[i] = lg4[i];
        std::vector<double> gRef(K, 0.0), gOpt(K, 0.0);
        std::feclearexcept(FE_ALL_EXCEPT);
        const double got = rf3::detail::crossEntropyFast(ld.data(), K, 0, 1.0, gOpt.data());
        const int uflow = std::fetestexcept(FE_UNDERFLOW);
        if (uflow != 0) {
          std::fprintf(stderr, "FAIL spurious FE_UNDERFLOW in crossEntropyFast (K=%d, lg1=%g)\n", K, lg4[1]);
          std::exit(1);
        }
        const double ref = of3::crossEntropy(ld.data(), K, 0, 1.0, gRef.data());
        assertBitDouble(got, ref, "ceFast_no_uflow");
        assertBitVec(gOpt, gRef, "ceFast_no_uflow_grad");
      }
    }
    std::fesetround(prevRound);
  }

  // plddtLoss 15.0f cutoff under FE_UPWARD / FE_DOWNWARD around g2 = nextafterf(225.0f, 0.0f).
  {
    const int prevRound = std::fegetround();
    auto C = buildRF3LossCase(4242, 2, 10, 0, 0, 4);
    const float near15 = std::nextafter(15.0f, 0.0f);
    // Zero all ground-truth coords except token 0 atom 0 and token 1 atom 0 at (near15, 0, 0),
    // and ensure remaining atoms sit far apart (> 100 A) so pair (0, 1) cleanly isolates the cutoff.
    const int nAt = C.L.atoms();
    for (int a = 0; a < nAt; ++a) {
      C.xt[(size_t)a * 3 + 0] = 1000.0 * (double)a;
      C.xt[(size_t)a * 3 + 1] = 0.0;
      C.xt[(size_t)a * 3 + 2] = 0.0;
      C.x[(size_t)a * 3 + 0] = 1000.0 * (double)a;
      C.x[(size_t)a * 3 + 1] = 0.0;
      C.x[(size_t)a * 3 + 2] = 0.0;
    }
    C.xt[0] = 0.0; C.xt[1] = 0.0; C.xt[2] = 0.0;
    const int a1 = C.L.dense;
    C.L.exists[0] = 1; C.L.exists[(size_t)a1] = 1;
    C.gm[0] = 1.0; C.gm[(size_t)a1] = 1.0;
    C.xt[(size_t)a1 * 3 + 0] = (double)near15; C.xt[(size_t)a1 * 3 + 1] = 0.0; C.xt[(size_t)a1 * 3 + 2] = 0.0;
    C.x[0] = 0.0; C.x[1] = 0.0; C.x[2] = 0.0;
    C.x[(size_t)a1 * 3 + 0] = (double)near15; C.x[(size_t)a1 * 3 + 1] = 0.0; C.x[(size_t)a1 * 3 + 2] = 0.0;
    std::vector<float> lg50((size_t)nAt * 50, 0.05f);
    auto singleThreadPlddtRef = [&](int K, double scale, std::vector<double>& gOut) {
      const size_t A = C.L.atoms();
      std::vector<size_t> live;
      for (size_t i = 0; i < A; ++i) if (C.L.exists[i] && C.gm[i] > 0) live.push_back(i);
      const size_t M = live.size();
      const double den = (double)M + 1e-6;
      std::vector<int> bins(M, 0);
      for (size_t a = 0; a < M; ++a) {
        const size_t l = live[a];
        double num = 0, cnt = 0;
        for (size_t m : live) {
          if (l / C.L.dense == m / C.L.dense) continue;
          float g2 = 0, p2 = 0;
          for (int q = 0; q < 3; ++q) {
            const float e = (float)C.xt[l * 3 + q] - (float)C.xt[m * 3 + q];
            const float f = (float)C.x[l * 3 + q] - (float)C.x[m * 3 + q];
            g2 += e * e; p2 += f * f;
          }
          const float dg = std::sqrt(g2);
          if (!(dg < 15.0f)) continue;
          const float del = std::fabs(dg - std::sqrt(p2));
          num += 0.25 * ((del < 4.0f) + (del < 2.0f) + (del < 1.0f) + (del < 0.5f));
          cnt += 1;
        }
        bins[a] = rf3::binOfF((float)num / ((float)cnt + 1e-6f), 1.0, K);
      }
      if (std::fegetround() == FE_UPWARD) assert(bins[0] == 0);
      const int T = (int)std::min<size_t>(of3::LOSS_THREADS, std::max<size_t>(M, 1));
      double sum = 0;
      for (int t = 0; t < T; ++t) {
        const size_t a0 = M * (size_t)t / (size_t)T;
        const size_t a1 = M * (size_t)(t + 1) / (size_t)T;
        double part = 0;
        for (size_t a = a0; a < a1; ++a) {
          const size_t hr = C.L.headRow(live[a]);
          part += of3::crossEntropy(lg50.data() + hr * K, K, bins[a], scale / den, gOut.data() + hr * K);
        }
        sum += part;
      }
      return sum / den;
    };
    for (int rm : {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
      if (std::fesetround(rm) != 0) continue;
      if (rm == FE_UPWARD) {
        const volatile float ex = (float)C.xt[0] - (float)C.xt[(size_t)a1 * 3 + 0];
        const volatile float g2 = ex * ex;
        const volatile float dg = std::sqrt((float)g2);
        assert((float)g2 == std::nextafter(225.0f, 0.0f));
        assert(!((float)dg < 15.0f));
      }
      std::vector<double> gRef((size_t)nAt * 50, 0.0), gOpt((size_t)nAt * 50, 0.0);
      const double ref = singleThreadPlddtRef(50, 1.0, gRef);
      const double got = rf3::plddtLoss(C.L, C.x, C.xt, C.gm, lg50.data(), 50, 1.0, gOpt.data());
      assertBitDouble(got, ref, "plddt_rm_cutoff");
      assertBitVec(gOpt, gRef, "plddt_rm_cutoff_grad");
    }
    std::fesetround(prevRound);
  }

  // Nonfinite inputs in the full comparison.
  {
    auto C = buildRF3LossCase(99, 2, 18, 2, 10, 8);
    C.xt[0] = std::numeric_limits<double>::quiet_NaN();
    C.x[24] = std::numeric_limits<double>::infinity();
    assertFullRF3LossParity("nan_inf_rf3loss", C, 555);
  }

  std::printf("Running 60 randomized full-pipeline 0-ULP differential tests for rf3loss.h...\n");
  for (int i = 0; i < 60; ++i) {
    const int nCh = 1 + (i % 4);
    const int res = 10 + (i % 35);
    const int nLig = i % 3;
    auto C = buildRF3LossCase(3000 + (uint64_t)i, nCh, res, nLig, 12, 8);
    assertFullRF3LossParity("fuzz_rf3loss", C, 9000 + (uint64_t)i);
  }

  std::printf("\nAll 0-ULP differential parity tests PASSED!\n\n");
  if (argc > 1 && std::strcmp(argv[1], "--skip-bench") == 0) return 0;

  auto C = buildRF3LossCase(7777, 4, 128, 4, 16, 8);  // 576 tokens (~2,600 live atoms)
  const auto af = rf3::atomFrames(C.L.n, C.L.dense, C.existsF.data(), C.element.data(), C.asym.data(),
                                  C.isLig.data(), C.isMod.data(), C.bonds.data());
  const auto fr = rf3::frames(C.L, C.names.data(), af);
  const size_t n2 = (size_t)C.L.n * C.L.n;
  std::vector<float> lg65(n2 * 65, 0.1f), lg64(n2 * 64, 0.1f), lg50(C.L.atoms() * 50, 0.1f);
  std::vector<double> g65(lg65.size()), g64(lg64.size()), g50(lg50.size());

  auto bench = [](const char* name, int reps, auto refFn, auto optFn) {
    double bestRef = 1e18, bestOpt = 1e18;
    double sink = 0;
    for (int tr = 0; tr < 3; ++tr) {
      const auto t0 = std::chrono::steady_clock::now();
      for (int r = 0; r < reps; ++r) sink += refFn();
      bestRef = std::min(bestRef, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps);
      const auto t1 = std::chrono::steady_clock::now();
      for (int r = 0; r < reps; ++r) sink += optFn();
      bestOpt = std::min(bestOpt, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count() / reps);
    }
    if (sink == 1e99) std::puts("");
    std::printf("%-48s | %10.3f | %10.3f | %7.2fx\n", name, bestRef, bestOpt, bestRef / bestOpt);
  };

  std::printf("=== RoseTTAFold3 Loss Suite Benchmark (576t tetramer + 4 ligands) ===\n");
  std::printf("%-48s | %10s | %10s | %8s\n", "Function", "Ref (ms)", "Opt (ms)", "Speedup");
  std::printf("-------------------------------------------------+------------+------------+---------\n");
  bench("rf3::distogramLoss (576x576 x 65)", 3,
        [&] { return ref_rf3::distogramLoss(C.L, C.xt, C.gm, lg65.data(), 65, 1.0, g65.data()); },
        [&] { return rf3::distogramLoss(C.L, C.xt, C.gm, lg65.data(), 65, 1.0, g65.data()); });
  bench("rf3::plddtLoss (~2.6k atoms, 15 A all-atom)", 4,
        [&] { return ref_rf3::plddtLoss(C.L, C.x, C.xt, C.gm, lg50.data(), 50, 1.0, g50.data()); },
        [&] { return rf3::plddtLoss(C.L, C.x, C.xt, C.gm, lg50.data(), 50, 1.0, g50.data()); });
  bench("rf3::pdeLoss (576x576 x 64)", 3,
        [&] { return ref_rf3::pdeLoss(C.L, C.x, C.xt, C.gm, lg64.data(), 64, 1.0, g64.data()); },
        [&] { return rf3::pdeLoss(C.L, C.x, C.xt, C.gm, lg64.data(), 64, 1.0, g64.data()); });
  bench("rf3::paeLoss (576x576 x 64)", 3,
        [&] { return ref_rf3::paeLoss(fr, C.L.n, C.x, C.xt, C.gm, lg64.data(), 64, 1.0, g64.data()); },
        [&] { return rf3::paeLoss(fr, C.L.n, C.x, C.xt, C.gm, lg64.data(), 64, 1.0, g64.data()); });
  bench("rf3::atomFrames + rf3::frames", 50,
        [&] { auto a = ref_rf3::atomFrames(C.L.n, C.L.dense, C.existsF.data(), C.element.data(), C.asym.data(), C.isLig.data(), C.isMod.data(), C.bonds.data()); return (double)ref_rf3::frames(C.L, C.names.data(), a).ca.size(); },
        [&] { auto a = rf3::atomFrames(C.L.n, C.L.dense, C.existsF.data(), C.element.data(), C.asym.data(), C.isLig.data(), C.isMod.data(), C.bonds.data()); return (double)rf3::frames(C.L, C.names.data(), a).ca.size(); });
  return 0;
}
