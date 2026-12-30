// 0-ULP bit-exact parity and throughput benchmark for grad/protenixperm.h.
// c++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -I. grad/protenixperm_perf_parity_test.cpp -o /tmp/pxperm_perf && /tmp/pxperm_perf
#include "grad/protenixperm.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

// Unmodified reference implementation from origin/faster (2afc7bb8) for 0-ULP differential testing.
namespace ref_pxperm {

using V3 = std::array<double, 3>;

struct Rigid { double R[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, t[3] = {0, 0, 0}; };
inline Rigid kabsch(const std::vector<V3>& a, const std::vector<V3>& b, const std::vector<double>& w) {
  Rigid r;
  double ca[3] = {0, 0, 0}, cb[3] = {0, 0, 0}, sw = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!(w[i] > 0)) continue;
    sw += w[i]; for (int c = 0; c < 3; ++c) { ca[c] += w[i] * a[i][c]; cb[c] += w[i] * b[i][c]; }
  }
  if (!(sw > 0)) return r;
  for (int c = 0; c < 3; ++c) { ca[c] /= sw; cb[c] /= sw; }
  double S[3][3] = {{0}};
  for (size_t i = 0; i < a.size(); ++i) {
    if (!(w[i] > 0)) continue;
    for (int p = 0; p < 3; ++p) for (int q = 0; q < 3; ++q) S[p][q] += w[i] * (a[i][p] - ca[p]) * (b[i][q] - cb[q]);
  }
  double A[4][4] = {{S[0][0] + S[1][1] + S[2][2], S[1][2] - S[2][1], S[2][0] - S[0][2], S[0][1] - S[1][0]},
                    {S[1][2] - S[2][1], S[0][0] - S[1][1] - S[2][2], S[0][1] + S[1][0], S[2][0] + S[0][2]},
                    {S[2][0] - S[0][2], S[0][1] + S[1][0], -S[0][0] + S[1][1] - S[2][2], S[1][2] + S[2][1]},
                    {S[0][1] - S[1][0], S[2][0] + S[0][2], S[1][2] + S[2][1], -S[0][0] - S[1][1] + S[2][2]}}, V[4][4];
  for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) V[i][j] = i == j;
  for (int sweep = 0; sweep < 100; ++sweep) {
    double off = 0; for (int i = 0; i < 4; ++i) for (int j = i + 1; j < 4; ++j) off += A[i][j] * A[i][j];
    if (off < 1e-300) break;
    for (int p = 0; p < 4; ++p) for (int q = p + 1; q < 4; ++q) {
      if (std::fabs(A[p][q]) < 1e-300) continue;
      const double th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
      const double tt = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::sqrt(th * th + 1)), c = 1 / std::sqrt(tt * tt + 1), s = tt * c;
      for (int k = 0; k < 4; ++k) { const double x = A[k][p], y = A[k][q]; A[k][p] = c * x - s * y; A[k][q] = s * x + c * y; }
      for (int k = 0; k < 4; ++k) { const double x = A[p][k], y = A[q][k]; A[p][k] = c * x - s * y; A[q][k] = s * x + c * y; }
      for (int k = 0; k < 4; ++k) { const double x = V[k][p], y = V[k][q]; V[k][p] = c * x - s * y; V[k][q] = s * x + c * y; }
    }
  }
  int best = 0; for (int i = 1; i < 4; ++i) if (A[i][i] > A[best][best]) best = i;
  const double q0 = V[0][best], q1 = V[1][best], q2 = V[2][best], q3 = V[3][best];
  const double Rm[3][3] = {{q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)},
                           {2 * (q1 * q2 + q0 * q3), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2 * (q2 * q3 - q0 * q1)},
                           {2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3}};
  for (int p = 0; p < 3; ++p) for (int q = 0; q < 3; ++q) r.R[p][q] = Rm[p][q];
  for (int p = 0; p < 3; ++p) { r.t[p] = cb[p]; for (int q = 0; q < 3; ++q) r.t[p] -= r.R[p][q] * ca[q]; }
  return r;
}
inline V3 applyRigid(const Rigid& r, const V3& p) {
  V3 o; for (int q = 0; q < 3; ++q) { o[q] = r.t[q]; for (int c = 0; c < 3; ++c) o[q] += r.R[q][c] * p[c]; } return o;
}
inline double d2(const V3& a, const V3& b) { double s = 0; for (int q = 0; q < 3; ++q) s += (a[q] - b[q]) * (a[q] - b[q]); return s; }
inline double alignedRmsd(const std::vector<V3>& pd, const std::vector<V3>& gt, const std::vector<double>& mask, double eps) {
  double sw = 0; for (double v : mask) sw += v;
  if (!(sw > 0)) return std::numeric_limits<double>::quiet_NaN();
  const Rigid r = ref_pxperm::kabsch(pd, gt, mask);
  double s = 0; for (size_t i = 0; i < pd.size(); ++i) if (mask[i] > 0) s += mask[i] * ref_pxperm::d2(ref_pxperm::applyRigid(r, pd[i]), gt[i]);
  return std::sqrt(s / sw + eps);
}

struct BondGraph {
  using Site = std::tuple<int, int, int, int, std::string>;
  using Links = std::set<std::pair<Site, Site>>;
  std::map<int, std::map<int, Links>> adj;
  std::map<int, std::multiset<Links>> signature;
  std::set<int> pinned;

  explicit BondGraph(const of3::PermInput& P) {
    auto site = [&](int i) {
      const int t = i / P.dense;
      return Site{P.ent[t], P.molTok[t], P.ri[t], i % P.dense, P.name[i]};
    };
    for (auto [i, j] : P.bonds) {
      if (P.dense <= 0 || i < 0 || j < 0 || (size_t)i >= P.name.size() || (size_t)j >= P.name.size() ||
          P.name[i].empty() || P.name[j].empty()) throw std::invalid_argument("invalid covalent bond endpoint");
      pinned.insert(i); pinned.insert(j);
      const int a = P.asym[i / P.dense], b = P.asym[j / P.dense];
      adj[a][b].insert({site(i), site(j)});
      adj[b][a].insert({site(j), site(i)});
    }
    for (const auto& [a, neighbours] : adj)
      for (const auto& edge : neighbours) signature[a].insert(edge.second);
  }

  bool compatible(int a, int g, const std::map<int, int>& matched) const {
    const auto src = adj.find(a), dst = adj.find(g);
    if (src == adj.end()) return dst == adj.end();
    if (dst == adj.end() || signature.at(a) != signature.at(g)) return false;
    auto sameLinks = [&](int b, int h) {
      const auto x = src->second.find(b), y = dst->second.find(h);
      if (x == src->second.end()) return y == dst->second.end();
      return y != dst->second.end() && x->second == y->second;
    };
    if (!sameLinks(a, g)) return false;
    for (const auto& [b, h] : matched) if (!sameLinks(b, h)) return false;
    return true;
  }

  bool preserves(std::map<int, int> matched) const {
    std::set<int> used;
    std::vector<int> todo;
    for (auto [a, g] : matched) {
      if (!used.insert(g).second || !compatible(a, g, matched)) return false;
      if (adj.count(a)) todo.push_back(a);
    }
    for (size_t i = 0; i < todo.size(); ++i) {
      const int a = todo[i], g = matched.at(a);
      for (const auto& [b, links] : adj.at(a)) {
        if (matched.count(b)) continue;
        for (const auto& [h, other] : adj.at(g)) {
          if (used.count(h) || links != other || !compatible(b, h, matched)) continue;
          matched[b] = h; used.insert(h); todo.push_back(b); break;
        }
        if (!matched.count(b)) return false;
      }
    }
    return true;
  }
};

inline pxperm::Report permuteTruth(const of3::PermInput& P, const std::vector<int>& keep, const std::vector<double>& xp,
                                   std::vector<double>& xtOut, std::vector<double>& gmOut, const std::function<int(int)>& choice,
                                   bool spatial, std::string* reportText = nullptr) {
  pxperm::Report R;
  const BondGraph bonds(P);
  const int m = (int)keep.size(), D = P.dense;
  auto gtAt = [&](int t, int s) { const size_t i = (size_t)t * D + s; return V3{P.xt[i * 3], P.xt[i * 3 + 1], P.xt[i * 3 + 2]}; };
  auto pdAt = [&](int k, int s) { const size_t i = (size_t)k * D + s; return V3{xp[i * 3], xp[i * 3 + 1], xp[i * 3 + 2]}; };
  auto hasCentre = [&](int t) {
    return D > 0 && t >= 0 && (size_t)t < P.centre.size() && P.centre[t] >= 0 &&
           P.centre[t] / D == t && (size_t)P.centre[t] < P.gm.size() &&
           (size_t)P.centre[t] < P.xt.size() / 3;
  };
  auto centreSlot = [&](int t) { return hasCentre(t) ? P.centre[t] - t * D : -1; };
  auto gtResolved = [&](int t) { return hasCentre(t) && P.gm[P.centre[t]] > 0; };
  std::vector<int> ent(P.n > 0 ? P.n : 0);
  {
    using Tokens = std::vector<int>;
    std::map<std::pair<int, int>, Tokens> copies;
    for (int t = 0; t < P.n; ++t) copies[{P.ent[t], P.asym[t]}].push_back(t);
    const size_t namedTokens = D > 0 ? P.name.size() / D : 0;
    auto tokenLess = [&](int t, int u) {
      const auto a = std::tie(P.ent[t], P.molTok[t], P.ri[t]);
      const auto b = std::tie(P.ent[u], P.molTok[u], P.ri[u]);
      if (a != b) return a < b;
      if ((size_t)std::max(t, u) >= namedTokens) return t < u;
      const auto x = P.name.begin() + (size_t)t * D, y = P.name.begin() + (size_t)u * D;
      return std::lexicographical_compare(x, x + D, y, y + D);
    };
    auto copyLess = [&](const Tokens& a, const Tokens& b) {
      return std::lexicographical_compare(a.begin(), a.end(), b.begin(), b.end(), tokenLess);
    };
    std::map<Tokens, int, decltype(copyLess)> kinds(copyLess);
    for (const auto& [copy, toks] : copies) {
      const int kind = kinds.try_emplace(toks, (int)kinds.size() + 1).first->second;
      for (int t : toks) ent[t] = kind;
    }
  }
  std::set<int> cropAsym;
  std::map<int, std::set<int>> posOf;
  for (int k = 0; k < m; ++k) { const int t = keep[k]; cropAsym.insert(P.asym[t]); posOf[ent[t]].insert(P.molTok[t]); }
  std::vector<char> inLabel(P.n > 0 ? P.n : 0, 0);
  for (int t = 0; t < P.n; ++t) {
    auto it = posOf.find(ent[t]);
    if (it == posOf.end() || !it->second.count(P.molTok[t])) continue;
    if (spatial && !cropAsym.count(P.asym[t])) continue;
    inLabel[t] = 1;
  }
  std::map<int, int> entOfAsym;
  std::map<int, std::vector<int>> labelEntAsyms;
  for (int t = 0; t < P.n; ++t) if (inLabel[t]) entOfAsym[P.asym[t]] = ent[t];
  for (auto& [a, e] : entOfAsym) labelEntAsyms[e].push_back(a);
  std::map<std::pair<int, int>, int> labelTok;
  for (int t = 0; t < P.n; ++t) if (inLabel[t]) labelTok[{P.asym[t], P.molTok[t]}] = t;
  std::map<int, std::vector<int>> pdRep;
  std::map<int, int> pdEntOf;
  std::map<int, std::vector<int>> pdEntAsyms;
  for (int k = 0; k < m; ++k) {
    const int t = keep[k];
    pdEntOf[P.asym[t]] = ent[t];
    const int cs = centreSlot(t);
    if (cs >= 0 && (size_t)k * D + cs < xp.size() / 3) pdRep[P.asym[t]].push_back(k);
  }
  for (auto& [a, e] : pdEntOf) pdEntAsyms[e].push_back(a);
  std::map<int, int> identity; for (auto& [a, e] : pdEntOf) identity[a] = a;
  std::map<int, int> best = identity;
  R.symmetric = labelEntAsyms.size() != entOfAsym.size();
  if (R.symmetric) {
    auto sel = [&](int g, int a) {
      std::vector<int> out;
      for (int k : pdRep[a]) out.push_back(labelTok.at({g, P.molTok[keep[k]]}));
      return out;
    };
    try {
      std::set<int> validAsym; for (auto& [a, ks] : pdRep) if (ks.size() >= 4) validAsym.insert(a);
      std::vector<int> validEnt;
      for (auto& [e, gs] : labelEntAsyms) {
        bool ok = false;
        for (int g : gs) {
          int r = 0; for (int t = 0; t < P.n; ++t) if (inLabel[t] && P.asym[t] == g && gtResolved(t)) ++r;
          if (r >= 4) ok = true;
        }
        if (ok) validEnt.push_back(e);
      }
      std::vector<std::pair<int, int>> validEA;
      for (int e : validEnt) for (int a : pdEntAsyms.at(e)) if (validAsym.count(a)) validEA.push_back({e, a});
      std::set<int> candEnt; for (auto& [e, a] : validEA) candEnt.insert(e);
      std::set<int> poly;
      for (int e : candEnt) {
        int cnt = 0, lig = 0;
        for (auto& [a, ks] : pdRep) if (pdEntOf[a] == e) for (int k : ks) { ++cnt; lig += P.ligand[keep[k]] != 0; }
        if (lig <= cnt / 2.0 && cnt >= 12) poly.insert(e);
      }
      if (!poly.empty()) candEnt = poly;
      if (candEnt.empty()) throw std::runtime_error("no anchor");
      size_t minCount = std::numeric_limits<size_t>::max();
      for (int e : candEnt) minCount = std::min(minCount, labelEntAsyms.at(e).size());
      std::vector<int> candAsym;
      for (auto& [e, a] : validEA) if (candEnt.count(e) && labelEntAsyms.at(e).size() == minCount) candAsym.push_back(a);
      size_t maxLen = 0; for (int a : candAsym) maxLen = std::max(maxLen, pdRep[a].size());
      std::vector<int> longest; for (int a : candAsym) if (pdRep[a].size() == maxLen) longest.push_back(a);
      R.anchorCandidates = longest;
      const int pa = longest[choice((int)longest.size())];
      R.anchorPred = pa;
      const int anchorEnt = pdEntOf[pa];
      double bestRmsd = std::numeric_limits<double>::infinity(); bool have = false;
      std::map<int, V3> aligned;
      for (int ga : labelEntAsyms.at(anchorEnt)) {
        if (!bonds.compatible(pa, ga, {})) continue;
        const auto gt = sel(ga, pa);
        std::vector<V3> a, b; std::vector<double> w;
        for (size_t i = 0; i < gt.size(); ++i) if (gtResolved(gt[i])) {
          a.push_back(gtAt(gt[i], centreSlot(gt[i]))); b.push_back(pdAt(pdRep[pa][i], centreSlot(keep[pdRep[pa][i]]))); w.push_back(1);
        }
        if (a.empty()) continue;
        const Rigid T = ref_pxperm::kabsch(a, b, w);
        aligned.clear();
        for (int t = 0; t < P.n; ++t) if (inLabel[t] && hasCentre(t)) aligned[t] = ref_pxperm::applyRigid(T, gtAt(t, centreSlot(t)));
        std::map<int, int> matched{{pa, ga}};
        std::vector<int> todo; for (auto& [a2, e] : pdEntOf) if (a2 != pa) todo.push_back(a2);
        std::stable_sort(todo.begin(), todo.end(), [&](int x, int y) { return pdRep[x].size() > pdRep[y].size(); });
        std::vector<int> free; for (auto& [g, e] : entOfAsym) if (g != ga) free.push_back(g);
        for (int a2 : todo) {
          std::vector<int> cands;
          for (int g : labelEntAsyms.at(pdEntOf[a2]))
            if (std::count(free.begin(), free.end(), g) && bonds.compatible(a2, g, matched)) cands.push_back(g);
          if (cands.empty()) break;
          double bestErr = std::numeric_limits<double>::infinity(); int bg = -1;
          for (int g : cands) {
            const auto gt = sel(g, a2);
            double gc[3] = {0, 0, 0}, pc[3] = {0, 0, 0}; int c = 0;
            for (size_t i = 0; i < gt.size(); ++i) if (gtResolved(gt[i])) {
              const V3 x = aligned.at(gt[i]), y = pdAt(pdRep[a2][i], centreSlot(keep[pdRep[a2][i]]));
              for (int q = 0; q < 3; ++q) { gc[q] += x[q]; pc[q] += y[q]; }
              ++c;
            }
            if (c == 0) continue;
            double s = 0; for (int q = 0; q < 3; ++q) { const double v = gc[q] / c - pc[q] / c; s += v * v; }
            const double delta = std::sqrt(s);
            if (delta < bestErr) { bestErr = delta; bg = g; }
          }
          if (bg < 0) bg = cands[0];
          matched[a2] = bg; free.erase(std::find(free.begin(), free.end(), bg));
        }
        if (matched.size() != pdEntOf.size() || (!P.bonds.empty() && !bonds.preserves(matched))) continue;
        bool tokensCovered = true;
        for (int k = 0; k < m && tokensCovered; ++k) {
          const int t = keep[k], g = matched.at(P.asym[t]);
          if (g != P.asym[t] && !labelTok.count({g, P.molTok[t]})) tokensCovered = false;
        }
        if (!tokensCovered) continue;
        double total = 0;
        for (auto& [a2, g] : matched) {
          const auto gt = sel(g, a2);
          double s = 0; int c = 0;
          for (size_t i = 0; i < gt.size(); ++i) if (gtResolved(gt[i])) { s += ref_pxperm::d2(pdAt(pdRep[a2][i], centreSlot(keep[pdRep[a2][i]])), aligned.at(gt[i])); ++c; }
          total += c ? std::sqrt(s / c) : 0.0;
        }
        total /= matched.size();
        if (total < bestRmsd) { bestRmsd = total; best = matched; have = true; }
      }
      if (!have) throw std::runtime_error("no candidate");
    } catch (const std::exception&) { R.failed = true; best = identity; }
  }
  struct Atom { int k, s; };
  std::vector<Atom> atoms;
  for (int k = 0; k < m; ++k) for (int s = 0; s < D; ++s) if (!P.name[(size_t)keep[k] * D + s].empty()) atoms.push_back({k, s});
  const size_t A = atoms.size();
  auto truthOf = [&](const std::map<int, int>& mt, std::vector<V3>& x, std::vector<double>& g) {
    x.resize(A); g.resize(A);
    for (size_t i = 0; i < A; ++i) {
      const int t = keep[atoms[i].k];
      const int u = mt.at(P.asym[t]) == P.asym[t] ? t : labelTok.at({mt.at(P.asym[t]), P.molTok[t]});
      x[i] = gtAt(u, atoms[i].s); g[i] = P.gm[(size_t)u * D + atoms[i].s];
    }
  };
  std::vector<V3> pd(A); for (size_t i = 0; i < A; ++i) pd[i] = pdAt(atoms[i].k, atoms[i].s);
  std::vector<V3> xt; std::vector<double> gm;
  truthOf(best, xt, gm);
  if (best != identity) {
    std::vector<V3> xu; std::vector<double> gu; truthOf(identity, xu, gu);
    R.permutedRmsd = ref_pxperm::alignedRmsd(pd, xt, gm, 1e-8); R.unpermutedRmsd = ref_pxperm::alignedRmsd(pd, xu, gu, 1e-8);
    if (!(R.unpermutedRmsd - R.permutedRmsd >= 1e-12)) { R.reverted = true; best = identity; xt = xu; gm = gu; }
    else R.permuted = true;
  }
  R.match = best;
  const auto& chainKey = P.keyAsym.size() == (size_t)P.n ? P.keyAsym : P.asym;
  auto component = [&](int t) { return std::make_pair(chainKey[t], P.ri[t]); };
  auto matchedTok = [&](int t) {
    const int g = best.at(P.asym[t]);
    return g == P.asym[t] ? t : labelTok.at({g, P.molTok[t]});
  };
  std::vector<std::pair<size_t, size_t>> res;
  for (size_t i = 0; i < A; ++i) {
    const int t = keep[atoms[i].k];
    if (i == 0 || component(t) != component(keep[atoms[i - 1].k])) res.push_back({i, i + 1});
    else res.back().second = i + 1;
  }
  struct Sym { size_t lo, hi; std::vector<std::vector<int>> perms; };
  std::vector<Sym> syms;
  for (auto [lo, hi] : res) {
    const int n = (int)(hi - lo);
    int resolved = 0; for (size_t i = lo; i < hi; ++i) resolved += gm[i] > 0;
    if (resolved < 3) continue;
    const int t0 = matchedTok(keep[atoms[lo].k]);
    auto pit = P.perms.find(component(t0));
    if (pit == P.perms.end() || pit->second.empty()) continue;
    std::map<std::string, int> idx;
    for (size_t i = lo; i < hi; ++i) idx[P.name[(size_t)keep[atoms[i].k] * D + atoms[i].s]] = (int)(i - lo);
    std::set<std::vector<int>> uniq;
    const auto& base = pit->second[0];
    std::map<std::string, size_t> seen;
    for (const auto& name : base) seen.emplace(name, 0);
    if (seen.size() == base.size()) {
      for (size_t row = 1; row < pit->second.size(); ++row) {
        const auto& nm = pit->second[row];
        if (nm.size() != base.size()) continue;
        std::vector<int> p(n); for (int i = 0; i < n; ++i) p[i] = i;
        bool ok = true;
        for (size_t q = 0; q < base.size() && ok; ++q) {
          auto target = seen.find(nm[q]);
          if (target == seen.end() || target->second == row) { ok = false; break; }
          target->second = row;
          auto a = idx.find(base[q]);
          if (a == idx.end()) continue;
          auto b = idx.find(nm[q]);
          if (b == idx.end()) { ok = false; break; }
          const Atom& atom = atoms[lo + a->second];
          if (a->second != b->second && bonds.pinned.count(matchedTok(keep[atom.k]) * D + atom.s)) { ok = false; break; }
          p[a->second] = b->second;
        }
        if (!ok) continue;
        std::vector<char> hit(n, 0); for (int v : p) hit[v] = 1;
        if (std::count(hit.begin(), hit.end(), 1) != n) continue;
        uniq.insert(p);
      }
    }
    Sym S{lo, hi, {}};
    std::vector<int> id(n); for (int i = 0; i < n; ++i) id[i] = i;
    S.perms.push_back(id);
    for (const auto& p : uniq) {
      bool valid = false; for (int i = 0; i < n; ++i) if (p[i] != i && gm[lo + i] > 0) valid = true;
      if (valid) S.perms.push_back(p);
    }
    if (S.perms.size() > 1) syms.push_back(S);
  }
  R.residuesWithSymmetry = (int)syms.size();
  double sw = 0; for (double v : gm) sw += v;
  std::vector<V3> xo = xt; std::vector<double> go = gm;
  if (!syms.empty() && sw >= 3) {
    const Rigid T = ref_pxperm::kabsch(pd, xt, gm);
    for (const Sym& S : syms) {
      const int n = (int)(S.hi - S.lo);
      size_t pick = 0; double bestR = std::numeric_limits<double>::infinity();
      for (size_t q = 0; q < S.perms.size(); ++q) {
        double s = 0, c = 0;
        for (int i = 0; i < n; ++i) {
          const size_t j = S.lo + S.perms[q][i];
          if (!(gm[j] > 0)) continue;
          s += ref_pxperm::d2(ref_pxperm::applyRigid(T, pd[S.lo + i]), xt[j]) * gm[j]; c += gm[j];
        }
        const double r = std::sqrt(s / c + 1e-8);
        if (r < bestR) { bestR = r; pick = q; }
      }
      if (pick > 0) ++R.residuesPermuted;
      for (int i = 0; i < n; ++i) { const size_t j = S.lo + S.perms[pick][i]; xo[S.lo + i] = xt[j]; go[S.lo + i] = gm[j]; }
    }
  }
  xtOut.assign((size_t)m * D * 3, 0); gmOut.assign((size_t)m * D, 0);
  for (size_t i = 0; i < A; ++i) {
    const size_t o = (size_t)atoms[i].k * D + atoms[i].s;
    for (int q = 0; q < 3; ++q) xtOut[o * 3 + q] = xo[i][q];
    gmOut[o] = go[i];
  }
  std::string& s = R.text;
  if (!R.symmetric) s = "chains: no symmetric copies";
  else if (R.failed) s = "chains: no anchor or candidate, the truth as cropped";
  else {
    s = "chains: anchor " + std::to_string(R.anchorPred) + " of " + std::to_string(R.anchorCandidates.size());
    for (auto& [a, g] : R.match) if (a != g) s += " " + std::to_string(a) + "->" + std::to_string(g);
    if (R.reverted) s += " (reverted: aligned RMSD " + std::to_string(R.permutedRmsd) + " not below " + std::to_string(R.unpermutedRmsd) + ")";
    else if (!R.permuted) s += " (the identity)";
  }
  s += "; atoms: " + std::to_string(R.residuesPermuted) + " of " + std::to_string(R.residuesWithSymmetry) + " symmetric components renamed";
  if (reportText) *reportText = s;
  return R;
}

}  // namespace ref_pxperm

static bool sameDoubleBits(double a, double b) {
  if (std::isnan(a) && std::isnan(b)) return true;
  return std::memcmp(&a, &b, sizeof(double)) == 0;
}

static bool sameVecBits(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return false;
  for (size_t i = 0; i < a.size(); ++i) {
    if (!sameDoubleBits(a[i], b[i])) return false;
  }
  return true;
}

static void assertExactParity(const char* tag, const of3::PermInput& P, const std::vector<int>& keep,
                              const std::vector<double>& xp, uint64_t seed, bool spatial) {
  std::mt19937_64 gRef(seed), gOpt(seed);
  std::vector<double> xtRef, gmRef, xtOpt, gmOpt;
  std::string txtRef, txtOpt;
  const auto rRef = ref_pxperm::permuteTruth(
      P, keep, xp, xtRef, gmRef,
      [&](int n) { return std::uniform_int_distribution<int>(0, n - 1)(gRef); }, spatial, &txtRef);
  const auto rOpt = pxperm::permuteTruth(P, keep, xp, xtOpt, gmOpt, gOpt, spatial, &txtOpt);

  if (!sameVecBits(xtRef, xtOpt) || !sameVecBits(gmRef, gmOpt) ||
      rRef.symmetric != rOpt.symmetric || rRef.failed != rOpt.failed ||
      rRef.permuted != rOpt.permuted || rRef.reverted != rOpt.reverted ||
      rRef.anchorPred != rOpt.anchorPred || rRef.anchorCandidates != rOpt.anchorCandidates ||
      rRef.match != rOpt.match || !sameDoubleBits(rRef.permutedRmsd, rOpt.permutedRmsd) ||
      !sameDoubleBits(rRef.unpermutedRmsd, rOpt.unpermutedRmsd) ||
      rRef.residuesWithSymmetry != rOpt.residuesWithSymmetry ||
      rRef.residuesPermuted != rOpt.residuesPermuted ||
      rRef.text != rOpt.text || txtRef != txtOpt) {
    std::fprintf(stderr, "FAIL 0-ULP parity on %s (spatial=%d)\n  ref: %s\n  opt: %s\n",
                 tag, (int)spatial, txtRef.c_str(), txtOpt.c_str());
    std::exit(1);
  }
}

struct ComplexSpec {
  struct Group { int copies, len, atomsPerTok; bool ligand; };
  std::vector<Group> groups;
  int cropSize;
  bool spatial;
  bool addBonds;
};

static void buildComplex(const ComplexSpec& spec, uint64_t seed, of3::PermInput& P,
                         std::vector<int>& keep, std::vector<double>& xp) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> N(0.0, 1.0);
  std::uniform_real_distribution<double> U(0.0, 1.0);

  const int D = 14;
  int totalToks = 0;
  for (const auto& g : spec.groups) totalToks += g.copies * g.len;
  P = of3::PermInput{};
  P.n = totalToks;
  P.dense = D;
  P.ent.resize(totalToks);
  P.sym.resize(totalToks);
  P.asym.resize(totalToks);
  P.keyAsym.resize(totalToks);
  P.molTok.resize(totalToks);
  P.ri.resize(totalToks);
  P.ligand.resize(totalToks);
  P.centre.resize(totalToks, -1);
  P.name.assign((size_t)totalToks * D, "");
  P.xt.assign((size_t)totalToks * D * 3, 0.0);
  P.gm.assign((size_t)totalToks * D, 0.0);

  int tok = 0;
  int asymId = (seed & 1) ? -50 : 1;
  std::vector<std::vector<int>> groupCopyStarts(spec.groups.size());

  for (size_t gi = 0; gi < spec.groups.size(); ++gi) {
    const auto& g = spec.groups[gi];
    // Generate canonical chain shape
    std::vector<std::array<double, 3>> baseWalk(g.len);
    double cx = 0, cy = 0, cz = 0;
    for (int r = 0; r < g.len; ++r) {
      cx += 3.8 * N(rng); cy += 3.8 * N(rng); cz += 3.8 * N(rng);
      baseWalk[r] = {cx, cy, cz};
    }
    for (int c = 0; c < g.copies; ++c) {
      groupCopyStarts[gi].push_back(tok);
      const int curAsym = asymId;
      const int curKeyAsym = curAsym + 1000;
      asymId += 1 + (int)(rng() % 3);
      const double ang = 0.61 * (c + 1) + 0.37 * gi;
      const double ca = std::cos(ang), sa = std::sin(ang);
      const double ox = 35.0 * (c % 8) + 17.0 * gi, oy = 35.0 * (c / 8), oz = 19.0 * (c % 5);

      for (int r = 0; r < g.len; ++r) {
        const int t = tok++;
        P.ent[t] = (int)gi * 3 - 2;
        P.sym[t] = c;
        P.asym[t] = curAsym;
        P.keyAsym[t] = curKeyAsym;
        P.molTok[t] = r;
        P.ri[t] = r + 1;
        P.ligand[t] = g.ligand ? 1 : 0;
        P.centre[t] = t * D;

        const double bx = baseWalk[r][0], by = baseWalk[r][1], bz = baseWalk[r][2];
        const double tx = ca * bx - sa * by + ox;
        const double ty = sa * bx + ca * by + oy;
        const double tz = bz + oz;

        static const char* ANAMES[14] = {"N", "CA", "C", "O", "CB", "CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH", "OD1", "OD2"};
        const int na = std::min(D, std::max(4, g.atomsPerTok));
        for (int s = 0; s < na; ++s) {
          const size_t slot = (size_t)t * D + s;
          P.name[slot] = ANAMES[s];
          P.xt[slot * 3 + 0] = tx + 1.2 * (s - 2) + 0.15 * std::sin(r + s);
          P.xt[slot * 3 + 1] = ty + 0.9 * ((s * 3) % 5) - 1.1;
          P.xt[slot * 3 + 2] = tz + 0.8 * ((s * 7) % 4) - 0.7;
          P.gm[slot] = (U(rng) > 0.04 || s == 0) ? 1.0 : 0.0;
        }
        if (na >= 10 && (r % 3 == 0)) {
          P.perms[{curKeyAsym, r + 1}] = {
              {"CD1", "CD2", "CE1", "CE2"},
              {"CD2", "CD1", "CE2", "CE1"},
          };
        } else if (na >= 14 && (r % 4 == 1)) {
          P.perms[{curKeyAsym, r + 1}] = {
              {"OD1", "OD2"},
              {"OD2", "OD1"},
          };
        }
      }
    }
  }

  // Optional covalent bonds linking group 0 copy c -> group 1 copy c (when sizes match)
  if (spec.addBonds && spec.groups.size() >= 2 && spec.groups[0].copies == spec.groups[1].copies) {
    for (int c = 0; c < spec.groups[0].copies; ++c) {
      const int t0 = groupCopyStarts[0][c];
      const int t1 = groupCopyStarts[1][c];
      P.bonds.push_back({t0 * D + 0, t1 * D + 0});
    }
  }

  // Select crop tokens (ascending)
  const int m = std::min(totalToks, spec.cropSize);
  if (m == totalToks) {
    keep.resize(totalToks);
    for (int i = 0; i < totalToks; ++i) keep[i] = i;
  } else if (spec.spatial) {
    const int anchor = (int)(rng() % totalToks);
    const double ax = P.xt[(size_t)anchor * D * 3 + 0];
    const double ay = P.xt[(size_t)anchor * D * 3 + 1];
    const double az = P.xt[(size_t)anchor * D * 3 + 2];
    std::vector<std::pair<double, int>> dists(totalToks);
    for (int t = 0; t < totalToks; ++t) {
      const double dx = P.xt[(size_t)t * D * 3 + 0] - ax;
      const double dy = P.xt[(size_t)t * D * 3 + 1] - ay;
      const double dz = P.xt[(size_t)t * D * 3 + 2] - az;
      dists[t] = {dx * dx + dy * dy + dz * dz, t};
    }
    std::nth_element(dists.begin(), dists.begin() + m, dists.end());
    keep.resize(m);
    for (int i = 0; i < m; ++i) keep[i] = dists[i].second;
    std::sort(keep.begin(), keep.end());
  } else {
    std::vector<int> all(totalToks);
    for (int i = 0; i < totalToks; ++i) all[i] = i;
    std::shuffle(all.begin(), all.end(), rng);
    keep.assign(all.begin(), all.begin() + m);
    std::sort(keep.begin(), keep.end());
  }

  // Build prediction xp from a random permutation of copies within each group + rigid motion + sidechain flips + noise
  std::map<int, int> copyPermTokDelta;
  for (size_t gi = 0; gi < spec.groups.size(); ++gi) {
    const int C = spec.groups[gi].copies;
    std::vector<int> perm(C);
    for (int c = 0; c < C; ++c) perm[c] = c;
    if (!spec.addBonds || gi == 0) std::shuffle(perm.begin(), perm.end(), rng);
    else if (gi == 1 && spec.groups[0].copies == C) {
      // Preserve bonded partner permutation so covalent bond graph has valid solutions
      for (int c = 0; c < C; ++c) {
        const int src0 = groupCopyStarts[0][c];
        const int dst0 = src0 + copyPermTokDelta[P.asym[src0]];
        int dstCopy = 0;
        for (int q = 0; q < C; ++q) if (groupCopyStarts[0][q] == dst0) dstCopy = q;
        perm[c] = dstCopy;
      }
    }
    for (int c = 0; c < C; ++c) {
      const int srcStart = groupCopyStarts[gi][c];
      const int dstStart = groupCopyStarts[gi][perm[c]];
      copyPermTokDelta[P.asym[srcStart]] = dstStart - srcStart;
    }
  }

  const double noise = (seed % 7 == 0) ? 12.0 : 0.35;
  const double th = 0.93, ct = std::cos(th), st = std::sin(th);
  xp.assign((size_t)m * D * 3, 0.0);
  for (int k = 0; k < m; ++k) {
    const int t = keep[k];
    const int ts = t + copyPermTokDelta[P.asym[t]];
    const bool flipSym = ((k + seed) & 1) != 0;
    for (int s = 0; s < D; ++s) {
      const size_t slot = (size_t)t * D + s;
      if (P.name[slot].empty()) continue;
      int ss = s;
      if (flipSym) {
        if (s == 6 && !P.name[(size_t)ts * D + 7].empty()) ss = 7;
        else if (s == 7) ss = 6;
        else if (s == 8 && !P.name[(size_t)ts * D + 9].empty()) ss = 9;
        else if (s == 9) ss = 8;
      }
      const size_t srcSlot = (size_t)ts * D + ss;
      const double vx = P.xt[srcSlot * 3 + 0] + noise * N(rng);
      const double vy = P.xt[srcSlot * 3 + 1] + noise * N(rng);
      const double vz = P.xt[srcSlot * 3 + 2] + noise * N(rng);
      xp[((size_t)k * D + s) * 3 + 0] = ct * vx - st * vy + 11.0;
      xp[((size_t)k * D + s) * 3 + 1] = st * vx + ct * vy - 7.0;
      xp[((size_t)k * D + s) * 3 + 2] = vz + 4.5;
    }
  }
}

int main(int argc, char** argv) {
  const bool quick = (argc > 1 && std::strcmp(argv[1], "--quick") == 0);

  // 1. Degenerate & adversarial edge cases (empty, NaN/Inf, duplicate names, covalent bonds, 68 copies)
  {
    of3::PermInput emptyP;
    emptyP.n = 0; emptyP.dense = 4;
    assertExactParity("empty_entry", emptyP, {}, {}, 1, false);
    assertExactParity("empty_entry_spatial", emptyP, {}, {}, 1, true);

    // 68-copy homo-oligomer + 68 bonded ligands (testing PLUMB's 60-71 copy regime & covalent BondGraph)
    of3::PermInput p68;
    std::vector<int> k68;
    std::vector<double> x68;
    buildComplex({{{68, 24, 10, false}, {68, 1, 6, true}}, 384, false, true}, 777, p68, k68, x68);
    assertExactParity("bonded_68copy_contig", p68, k68, x68, 777, false);
    assertExactParity("bonded_68copy_spatial", p68, k68, x68, 778, true);

    // Duplicate atom names inside a residue + masked NaN + 5e153 coordinates
    of3::PermInput pEdge;
    std::vector<int> kEdge;
    std::vector<double> xEdge;
    buildComplex({{{4, 16, 12, false}}, 48, false, false}, 999, pEdge, kEdge, xEdge);
    pEdge.name[0 * pEdge.dense + 6] = "CD1";
    pEdge.name[0 * pEdge.dense + 7] = "CD1";  // duplicate atom name in residue
    pEdge.gm[0 * pEdge.dense + 5] = 0.0;
    pEdge.xt[(0 * pEdge.dense + 5) * 3 + 0] = std::numeric_limits<double>::quiet_NaN();
    assertExactParity("dup_name_and_masked_nan", pEdge, kEdge, xEdge, 999, false);

    xEdge[0] = 5e153;
    assertExactParity("overflow_5e153", pEdge, kEdge, xEdge, 1000, false);

    // Out-of-crop truncated P.name (`namedTokens < P.n`, missing donor rows) differential parity
    {
      of3::PermInput pTrunc;
      std::vector<int> kTrunc;
      std::vector<double> xTrunc;
      buildComplex({{{4, 12, 10, false}}, 48, false, false}, 1111, pTrunc, kTrunc, xTrunc);
      // Crop keeps only copies 0 and 1 (tokens 0..23), while P.name is truncated to 30 tokens (copy 2 partial, copy 3 missing)
      std::vector<int> keep24(24);
      for (int i = 0; i < 24; ++i) keep24[i] = i;
      std::vector<double> xp24(xTrunc.begin(), xTrunc.begin() + 24 * pTrunc.dense * 3);
      pTrunc.name.resize(30 * (size_t)pTrunc.dense);
      assertExactParity("truncated_namedTokens_contig", pTrunc, keep24, xp24, 1111, false);
      assertExactParity("truncated_namedTokens_spatial", pTrunc, keep24, xp24, 1112, true);
    }

    // Pathological mixed-entity asym (single asym ID spanning two entities, cropped vs uncropped)
    {
      of3::PermInput pMix;
      std::vector<int> kMix;
      std::vector<double> xMix;
      buildComplex({{{2, 8, 8, false}, {2, 8, 8, false}}, 32, false, false}, 2222, pMix, kMix, xMix);
      // Merge asym of token 16 (second entity) into copy 0's asym, then crop without token 16
      pMix.asym[16] = pMix.asym[0];
      std::vector<int> keepSub;
      std::vector<double> xpSub;
      for (int k = 0; k < (int)kMix.size(); ++k) {
        if (kMix[k] == 16) continue;
        keepSub.push_back(kMix[k]);
        const size_t base = (size_t)k * pMix.dense * 3;
        xpSub.insert(xpSub.end(), xMix.begin() + base, xMix.begin() + base + pMix.dense * 3);
      }
      assertExactParity("mixed_entity_asym_contig", pMix, keepSub, xpSub, 2222, false);
      assertExactParity("mixed_entity_asym_spatial", pMix, keepSub, xpSub, 2223, true);
    }

    // Exact centroid ties, 1e-11 near-ties (certified bound fallback), and negative-asym ties
    {
      of3::PermInput pTie;
      std::vector<int> kTie;
      std::vector<double> xTie;
      buildComplex({{{8, 12, 10, false}}, 96, false, false}, 31415, pTie, kTie, xTie);
      const int D = pTie.dense;
      for (int r = 0; r < 12; ++r) {
        for (int s = 0; s < D; ++s) {
          for (int q = 0; q < 3; ++q) {
            pTie.xt[((3 * 12 + r) * D + s) * 3 + q] = pTie.xt[((2 * 12 + r) * D + s) * 3 + q];
            pTie.xt[((5 * 12 + r) * D + s) * 3 + q] = pTie.xt[((4 * 12 + r) * D + s) * 3 + q] + (q == 0 ? 1e-11 : 0.0);
          }
        }
      }
      assertExactParity("exact_and_near_tie_8copy", pTie, kTie, xTie, 31415, false);
      for (int& a : pTie.asym) a = -100 - a;
      assertExactParity("neg_asym_tie_8copy", pTie, kTie, xTie, 31416, false);
    }

    // Large 40-atom symmetric ligand (>32 atoms, long atom names >8 chars)
    {
      of3::PermInput pLig;
      const int D = 4;
      pLig.n = 48;
      pLig.dense = D;
      pLig.ent.resize(pLig.n);
      pLig.sym.assign(pLig.n, 0);
      pLig.asym.resize(pLig.n);
      pLig.keyAsym.resize(pLig.n);
      pLig.molTok.resize(pLig.n);
      pLig.ri.resize(pLig.n);
      pLig.ligand.resize(pLig.n);
      pLig.centre.resize(pLig.n);
      pLig.name.assign((size_t)pLig.n * D, "");
      pLig.xt.assign((size_t)pLig.n * D * 3, 0.0);
      pLig.gm.assign((size_t)pLig.n * D, 0.0);
      std::vector<double> xLig((size_t)pLig.n * D * 3, 0.0);
      std::mt19937_64 rng(9876);
      std::normal_distribution<double> N(0, 1);
      for (int t = 0; t < 8; ++t) {
        pLig.ent[t] = 0; pLig.asym[t] = 1; pLig.keyAsym[t] = 1; pLig.molTok[t] = t; pLig.ri[t] = t + 1;
        pLig.ligand[t] = 0; pLig.centre[t] = t * D; pLig.name[t * D] = "CA"; pLig.gm[t * D] = 1.0;
        for (int q = 0; q < 3; ++q) {
          pLig.xt[t * D * 3 + q] = (t + 1) * (q + 2) + N(rng);
          xLig[t * D * 3 + q] = pLig.xt[t * D * 3 + q];
        }
      }
      std::vector<std::string> baseNames(40);
      for (int i = 0; i < 40; ++i) {
        const int t = 8 + i;
        pLig.ent[t] = 1; pLig.asym[t] = 2; pLig.keyAsym[t] = 2; pLig.molTok[t] = i; pLig.ri[t] = 1;
        pLig.ligand[t] = 1; pLig.centre[t] = t * D;
        baseNames[i] = "ATOM_LONG_" + std::to_string(i);
        pLig.name[t * D] = baseNames[i];
        pLig.gm[t * D] = 1.0;
        pLig.xt[t * D * 3 + 0] = 20.0 + 3.0 * std::cos(i * 0.3);
        pLig.xt[t * D * 3 + 1] = 3.0 * std::sin(i * 0.3);
        pLig.xt[t * D * 3 + 2] = 0.5 * (i % 5);
      }
      std::vector<std::vector<std::string>> rows;
      rows.push_back(baseNames);
      for (int rot = 1; rot <= 11; ++rot) {
        std::vector<std::string> r = baseNames;
        std::rotate(r.begin(), r.begin() + rot, r.end());
        rows.push_back(std::move(r));
      }
      pLig.perms[{2, 1}] = std::move(rows);
      for (int i = 0; i < 40; ++i) {
        const int t = 8 + i, ts = 8 + ((i + 5) % 40);
        for (int q = 0; q < 3; ++q) xLig[t * D * 3 + q] = pLig.xt[ts * D * 3 + q] + 0.05 * N(rng);
      }
      std::vector<int> kLig(pLig.n);
      for (int i = 0; i < pLig.n; ++i) kLig[i] = i;
      assertExactParity("large_40atom_ligand", pLig, kLig, xLig, 9876, false);
    }

    // Spatial crop where uncropped copy 0 shares layout with cropped copy 2 (differing from cropped copy 1)
    {
      of3::PermInput pSp;
      std::vector<int> kSp;
      std::vector<double> xSp;
      buildComplex({{{3, 12, 10, false}}, 36, false, false}, 5555, pSp, kSp, xSp);
      pSp.name[(1 * 12 + 0) * pSp.dense + 9] = "ALT";
      std::vector<int> keep12;
      std::vector<double> xp12;
      for (int k = 12; k < 36; ++k) {
        keep12.push_back(k);
        xp12.insert(xp12.end(), xSp.begin() + (size_t)k * pSp.dense * 3, xSp.begin() + (size_t)(k + 1) * pSp.dense * 3);
      }
      assertExactParity("spatial_uncropped_kind_ord", pSp, keep12, xp12, 5555, true);
    }

    // 50%-unresolved bonded 16-copy protein+ligand complex (partial-mask fallback + O(deg) bond matching)
    {
      of3::PermInput pHalf;
      std::vector<int> kHalf;
      std::vector<double> xHalf;
      buildComplex({{{16, 10, 10, false}, {16, 1, 4, true}}, 176, false, true}, 8888, pHalf, kHalf, xHalf);
      std::mt19937_64 rng(8888);
      for (size_t i = 0; i < pHalf.gm.size(); ++i) if (rng() % 2 == 0) pHalf.gm[i] = 0.0;
      assertExactParity("half_unresolved_bonded_16", pHalf, kHalf, xHalf, 8888, false);
      assertExactParity("half_unresolved_bonded_16_sp", pHalf, kHalf, xHalf, 8889, true);
    }
  }

  // 2. Randomized 0-ULP fuzzing across contiguous and spatial multi-chain complexes
  const int nRand = quick ? 30 : 150;
  for (int i = 0; i < nRand; ++i) {
    std::mt19937_64 r(10000 + i);
    const int nGroups = 1 + (int)(r() % 4);
    ComplexSpec spec;
    for (int g = 0; g < nGroups; ++g) {
      const bool lig = (g == nGroups - 1) && (r() % 2 == 0);
      const int copies = 1 + (int)(r() % (lig ? 12 : 8));
      const int len = lig ? (1 + (int)(r() % 4)) : (6 + (int)(r() % 40));
      const int atoms = lig ? 6 : (8 + (int)(r() % 7));
      spec.groups.push_back({copies, len, atoms, lig});
    }
    if (spec.groups.size() >= 2 && (i % 4 == 0)) {
      spec.groups[1].copies = spec.groups[0].copies;
      spec.addBonds = true;
    } else {
      spec.addBonds = false;
    }
    spec.cropSize = 32 + (int)(r() % 256);
    for (bool spatial : {false, true}) {
      spec.spatial = spatial;
      of3::PermInput P;
      std::vector<int> keep;
      std::vector<double> xp;
      buildComplex(spec, 50000 + i * 2 + (int)spatial, P, keep, xp);
      char tag[64];
      std::snprintf(tag, sizeof(tag), "rand_%d_%s", i, spatial ? "spatial" : "contig");
      assertExactParity(tag, P, keep, xp, 90000 + i, spatial);
    }
  }

  // 3. Throughput benchmark suites
  struct BenchCase {
    const char* name;
    ComplexSpec spec;
  };
  const std::vector<BenchCase> benches = {
      {"homotetramer_1200_crop384", {{{4, 300, 10, false}}, 384, false, false}},
      {"hetero_12mer_3000_crop384", {{{6, 320, 10, false}, {6, 180, 10, false}}, 384, false, false}},
      {"proteasome_24mer_5400_crop640", {{{12, 240, 10, false}, {12, 210, 10, false}}, 640, true, false}},
      {"capsid_64copy_5120_crop512", {{{64, 80, 10, false}}, 512, false, false}},
  };

  const int sweeps = quick ? 1 : 5;
  const int reps = quick ? 2 : 8;
  std::printf("PASS protenixperm_perf_parity_test (%d randomized x 2 modes + edge cases 0-ULP exact)\n", nRand);
  for (const auto& bc : benches) {
    of3::PermInput P;
    std::vector<int> keep;
    std::vector<double> xp;
    buildComplex(bc.spec, 424242, P, keep, xp);
    assertExactParity(bc.name, P, keep, xp, 12345, bc.spec.spatial);

    std::vector<double> refMs, optMs;
    for (int s = 0; s < sweeps; ++s) {
      std::vector<double> xt, gm;
      auto t0 = std::chrono::steady_clock::now();
      for (int r = 0; r < reps; ++r) {
        std::mt19937_64 g(12345 + r);
        (void)ref_pxperm::permuteTruth(
            P, keep, xp, xt, gm,
            [&](int n) { return std::uniform_int_distribution<int>(0, n - 1)(g); }, bc.spec.spatial);
      }
      auto t1 = std::chrono::steady_clock::now();
      for (int r = 0; r < reps; ++r) {
        std::mt19937_64 g(12345 + r);
        (void)pxperm::permuteTruth(P, keep, xp, xt, gm, g, bc.spec.spatial);
      }
      auto t2 = std::chrono::steady_clock::now();
      refMs.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count() / reps);
      optMs.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count() / reps);
    }
    std::sort(refMs.begin(), refMs.end());
    std::sort(optMs.begin(), optMs.end());
    const double rm = refMs[refMs.size() / 2];
    const double om = optMs[optMs.size() / 2];
    std::printf("  %-32s ref %7.3f ms -> opt %7.3f ms (%5.2fx)\n", bc.name, rm, om, rm / om);
  }
  return 0;
}
