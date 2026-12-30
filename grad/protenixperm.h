// Protenix's training-time truth permutation (bytedance/Protenix: protenix/utils/permutation/permutation.py,
// SymmetricPermutation.permute_label_to_match_mini_rollout, with configs_base.py's perm_configs) - the ground truth
// renamed to match the mini-rollout's prediction before every loss of the step. On the host, in float64 (Protenix
// aligns and scores in float32). Two stages, as there:
//
//   chains (chain_permutation/heuristic.py, MultiChainPermutation; use_center_rmsd, find_gt_anchor_first and
//   accept_it_as_it_is all off; max_num_chains -1 from chain_permutation.run, so no cap)
//     the label       the whole entry restricted as get_gt_full_complex_features restricts it: the atoms of every
//                     crop entity at the positions the crop holds in ANY of its copies, and - for a spatial crop
//                     (get_cropped_asym_only) - only the molecules the crop holds
//     no symmetry     as many label entities as molecules: the truth as it is
//     the anchor      the predicted molecule (at least 4 centre tokens) of an entity some label copy of which has at
//                     least 4 resolved centres at those positions; polymer entities first (the crop's tokens of it
//                     at least 12, at most half ligand), then the fewest label copies, then the longest, a random one
//                     among those left (random.choice: `choice`)
//     candidates      each label copy of the anchor's entity aligned onto the predicted anchor (its resolved centres
//                     at the anchor's positions; skipped when none); then every other predicted molecule, longest
//                     first, to the unused label copy of its entity whose resolved centres' centroid is nearest the
//                     prediction's over the same tokens (the first copy when none is resolved); the candidate with the
//                     smallest mean per-molecule centre RMSD (no re-alignment) wins
//     revert          unless the winner's all-atom aligned RMSD (self_aligned_rmsd, eps 1e-8) beats the identity's by
//                     1e-12, the identity; on any failure (no anchor, no candidate) the identity too, as
//                     chain_permutation.run's except clause leaves the cropped label as it was
//   atoms (atom_permutation.py, AtomPermutation; global_align_wo_symmetric_atom off)
//     the prediction aligned onto the chain-permuted truth over its resolved atoms; then within each component (a
//     reference space: (asym, residue)) with at least 3 resolved atoms, the identity and every distinct naming that
//     moves a resolved atom, the one with the smallest RMSD (sqrt(mean + 1e-8), the permuted truth's mask) - the first
//     on a tie, the namings in torch.unique's (lexicographic) order
//
// Score by chain (asym), but require the match to preserve whole covalently linked components. Pin externally
// bonded atoms in the naming step too, including for old perms.txt files and partners lost to the token crop.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <memory>
#include <vector>
#if (defined(__AVX512F__) || defined(__AVX2__)) && !defined(__CUDACC__)
#include <immintrin.h>
#elif defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
#include <arm_neon.h>
#endif
#include "of3perm.h"

namespace pxperm {

using V3 = std::array<double, 3>;

namespace detail {

inline uint64_t packPairKey(int a, int b) {
  return (uint64_t(uint32_t(a)) << 32) | uint64_t(uint32_t(b));
}

inline uint64_t mix64(uint64_t h) {
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  h *= 0xc4ceb9fe1a85ec53ULL;
  h ^= h >> 33;
  return h;
}

struct FlatKeyTable {
  std::vector<uint64_t> keys;
  std::vector<int> vals;
  std::vector<uint8_t> used;
  size_t mask = 0;

  void init(size_t expected) {
    size_t cap = 16;
    while (cap < expected * 2 + 8) cap <<= 1;
    keys.assign(cap, 0);
    vals.assign(cap, 0);
    used.assign(cap, 0);
    mask = cap - 1;
  }

  // Insert if absent; returns existing value or newly inserted val.
  int putIfAbsent(uint64_t key, int val) {
    size_t s = (size_t)mix64(key) & mask;
    while (used[s]) {
      if (keys[s] == key) return vals[s];
      s = (s + 1) & mask;
    }
    used[s] = 1;
    keys[s] = key;
    vals[s] = val;
    return val;
  }

  // Insert or overwrite value for key (matching std::map::operator[]).
  void putOverwrite(uint64_t key, int val) {
    size_t s = (size_t)mix64(key) & mask;
    while (used[s]) {
      if (keys[s] == key) {
        vals[s] = val;
        return;
      }
      s = (s + 1) & mask;
    }
    used[s] = 1;
    keys[s] = key;
    vals[s] = val;
  }

  bool find(uint64_t key, int& out) const {
    if (used.empty()) return false;
    size_t s = (size_t)mix64(key) & mask;
    while (used[s]) {
      if (keys[s] == key) {
        out = vals[s];
        return true;
      }
      s = (s + 1) & mask;
    }
    return false;
  }

  int get(uint64_t key) const {
    int out = -1;
    return find(key, out) ? out : -1;
  }
};

inline uint64_t hashStr64(std::string_view sv) {
  const size_t len = sv.size();
  const char* p = sv.data();
  uint64_t h = 0x9e3779b97f4a7c15ULL ^ (uint64_t)len;
  size_t i = 0;
  for (; i + 8 <= len; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    h = (h ^ w) * 0xff51afd7ed558ccdULL;
  }
  if (i < len) {
    uint64_t tail = 0;
    std::memcpy(&tail, p + i, len - i);
    h = (h ^ tail) * 0xff51afd7ed558ccdULL;
  }
  return h ^ (h >> 33);
}

inline bool strEqFast(const std::string& a, const std::string& b) {
  const size_t n = a.size();
  if (n != b.size()) return false;
  if (n == 0) return true;
  const char* pa = a.data();
  const char* pb = b.data();
  if (pa[0] != pb[0]) return false;
  if (n <= 4) {
    for (size_t i = 1; i < n; ++i) if (pa[i] != pb[i]) return false;
    return true;
  }
  return std::memcmp(pa + 1, pb + 1, n - 1) == 0;
}

inline uint64_t packSmallName8(std::string_view sv) {
  uint64_t v = 0;
  if (!sv.empty()) std::memcpy(&v, sv.data(), sv.size());
  return v;
}

}  // namespace detail

// R, t minimising sum w |R a_i + t - b_i|^2, a proper rotation (align_pred_to_true without reflection: a, the pose
// moved; b, the target) - Horn's quaternion, no epsilon in the centroids
struct Rigid { double R[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}, t[3] = {0, 0, 0}; };
inline Rigid kabschPtr(const V3* __restrict__ ap, const V3* __restrict__ bp, const double* __restrict__ wp, size_t n) {
  Rigid r;
  double ca0 = 0, ca1 = 0, ca2 = 0, cb0 = 0, cb1 = 0, cb2 = 0, sw = 0;
  for (size_t i = 0; i < n; ++i) {
    const double wi = wp[i];
    if (!(wi > 0)) continue;
    sw += wi;
    ca0 += wi * ap[i][0]; ca1 += wi * ap[i][1]; ca2 += wi * ap[i][2];
    cb0 += wi * bp[i][0]; cb1 += wi * bp[i][1]; cb2 += wi * bp[i][2];
  }
  if (!(sw > 0)) return r;
  ca0 /= sw; ca1 /= sw; ca2 /= sw;
  cb0 /= sw; cb1 /= sw; cb2 /= sw;
  double s00 = 0, s01 = 0, s02 = 0, s10 = 0, s11 = 0, s12 = 0, s20 = 0, s21 = 0, s22 = 0;
  for (size_t i = 0; i < n; ++i) {
    const double wi = wp[i];
    if (!(wi > 0)) continue;
    const double wa0 = wi * (ap[i][0] - ca0), wa1 = wi * (ap[i][1] - ca1), wa2 = wi * (ap[i][2] - ca2);
    const double db0 = bp[i][0] - cb0, db1 = bp[i][1] - cb1, db2 = bp[i][2] - cb2;
    s00 += wa0 * db0; s01 += wa0 * db1; s02 += wa0 * db2;
    s10 += wa1 * db0; s11 += wa1 * db1; s12 += wa1 * db2;
    s20 += wa2 * db0; s21 += wa2 * db1; s22 += wa2 * db2;
  }
  double A[4][4] = {{s00 + s11 + s22, s12 - s21, s20 - s02, s01 - s10},
                    {s12 - s21, s00 - s11 - s22, s01 + s10, s20 + s02},
                    {s20 - s02, s01 + s10, -s00 + s11 - s22, s12 + s21},
                    {s01 - s10, s20 + s02, s12 + s21, -s00 - s11 + s22}}, V[4][4];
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
  const double ca[3] = {ca0, ca1, ca2}, cb[3] = {cb0, cb1, cb2};
  for (int p = 0; p < 3; ++p) for (int q = 0; q < 3; ++q) r.R[p][q] = Rm[p][q];
  for (int p = 0; p < 3; ++p) { r.t[p] = cb[p]; for (int q = 0; q < 3; ++q) r.t[p] -= r.R[p][q] * ca[q]; }
  return r;
}
inline Rigid kabsch(const std::vector<V3>& a, const std::vector<V3>& b, const std::vector<double>& w) {
  return kabschPtr(a.data(), b.data(), w.data(), a.size());
}
inline V3 applyRigid(const Rigid& r, const V3& p) {
  V3 o;
  for (int q = 0; q < 3; ++q) {
    double v = r.t[q];
    v += r.R[q][0] * p[0];
    v += r.R[q][1] * p[1];
    v += r.R[q][2] * p[2];
    o[q] = v;
  }
  return o;
}
inline double d2(const V3& a, const V3& b) {
  const double d0 = a[0] - b[0], d1 = a[1] - b[1], d2v = a[2] - b[2];
  double s = 0;
  s += d0 * d0;
  s += d1 * d1;
  s += d2v * d2v;
  return s;
}

// self_aligned_rmsd: the prediction aligned onto the truth over the mask, sqrt(sum mask |.|^2 / sum mask + eps)
inline double alignedRmsdPtr(const V3* __restrict__ ap, const V3* __restrict__ bp, const double* __restrict__ mp,
                             size_t n, double eps, Rigid& outRigid) {
  double sw = 0, swPos = 0, ca0 = 0, ca1 = 0, ca2 = 0, cb0 = 0, cb1 = 0, cb2 = 0;
  for (size_t i = 0; i < n; ++i) {
    const double mi = mp[i];
    sw += mi;
    if (!(mi > 0)) continue;
    swPos += mi;
    ca0 += mi * ap[i][0]; ca1 += mi * ap[i][1]; ca2 += mi * ap[i][2];
    cb0 += mi * bp[i][0]; cb1 += mi * bp[i][1]; cb2 += mi * bp[i][2];
  }
  if (!(sw > 0)) { outRigid = Rigid{}; return std::numeric_limits<double>::quiet_NaN(); }
  if (!(swPos > 0)) {
    outRigid = Rigid{};
  } else {
    ca0 /= swPos; ca1 /= swPos; ca2 /= swPos;
    cb0 /= swPos; cb1 /= swPos; cb2 /= swPos;
    double s00 = 0, s01 = 0, s02 = 0, s10 = 0, s11 = 0, s12 = 0, s20 = 0, s21 = 0, s22 = 0;
    for (size_t i = 0; i < n; ++i) {
      const double wi = mp[i];
      if (!(wi > 0)) continue;
      const double wa0 = wi * (ap[i][0] - ca0), wa1 = wi * (ap[i][1] - ca1), wa2 = wi * (ap[i][2] - ca2);
      const double db0 = bp[i][0] - cb0, db1 = bp[i][1] - cb1, db2 = bp[i][2] - cb2;
      s00 += wa0 * db0; s01 += wa0 * db1; s02 += wa0 * db2;
      s10 += wa1 * db0; s11 += wa1 * db1; s12 += wa1 * db2;
      s20 += wa2 * db0; s21 += wa2 * db1; s22 += wa2 * db2;
    }
    double A[4][4] = {{s00 + s11 + s22, s12 - s21, s20 - s02, s01 - s10},
                      {s12 - s21, s00 - s11 - s22, s01 + s10, s20 + s02},
                      {s20 - s02, s01 + s10, -s00 + s11 - s22, s12 + s21},
                      {s01 - s10, s20 + s02, s12 + s21, -s00 - s11 + s22}}, V[4][4];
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
    const double ca[3] = {ca0, ca1, ca2}, cb[3] = {cb0, cb1, cb2};
    for (int p = 0; p < 3; ++p) for (int q = 0; q < 3; ++q) outRigid.R[p][q] = Rm[p][q];
    for (int p = 0; p < 3; ++p) { outRigid.t[p] = cb[p]; for (int q = 0; q < 3; ++q) outRigid.t[p] -= outRigid.R[p][q] * ca[q]; }
  }
  const Rigid& r = outRigid;
  const double r00 = r.R[0][0], r01 = r.R[0][1], r02 = r.R[0][2], t0 = r.t[0];
  const double r10 = r.R[1][0], r11 = r.R[1][1], r12 = r.R[1][2], t1 = r.t[1];
  const double r20 = r.R[2][0], r21 = r.R[2][1], r22 = r.R[2][2], t2 = r.t[2];
  double s = 0;
  for (size_t i = 0; i < n; ++i) {
    const double mi = mp[i];
    if (!(mi > 0)) continue;
    const double px = ap[i][0], py = ap[i][1], pz = ap[i][2];
    double ox = t0; ox += r00 * px; ox += r01 * py; ox += r02 * pz;
    double oy = t1; oy += r10 * px; oy += r11 * py; oy += r12 * pz;
    double oz = t2; oz += r20 * px; oz += r21 * py; oz += r22 * pz;
    const double dx = ox - bp[i][0], dy = oy - bp[i][1], dz = oz - bp[i][2];
    double dd = 0; dd += dx * dx; dd += dy * dy; dd += dz * dz;
    s += mi * dd;
  }
  return std::sqrt(s / sw + eps);
}
inline double alignedRmsd(const std::vector<V3>& pd, const std::vector<V3>& gt, const std::vector<double>& mask, double eps) {
  Rigid r;
  return alignedRmsdPtr(pd.data(), gt.data(), mask.data(), pd.size(), eps, r);
}

// Chain matching copies slot s at position molTok. Both ends must agree at those exact slots, including the
// residue and atom names, even for masked atoms or positions outside the crop. Chain ids themselves can change.
struct BondGraph {
  using Site = std::tuple<int, int, int, int, std::string>;  // entity, position, residue, slot, name
  using Links = std::set<std::pair<Site, Site>>;            // all directed links to one partner
  std::vector<int> pinnedVec;
  detail::FlatKeyTable asymToNode;
  std::vector<int> sigId;
  std::vector<int> selfLink;
  std::vector<std::vector<std::pair<int, int>>> nbrs;       // per bonded node: sorted (partnerNode, linkId)
  int numNodes = 0;

  explicit BondGraph(const of3::PermInput& P) {
    if (P.bonds.empty()) return;
    auto site = [&](int i) {
      const int t = i / P.dense;
      return Site{P.ent[t], P.molTok[t], P.ri[t], i % P.dense, P.name[i]};
    };
    std::map<int, std::map<int, Links>> adj;
    pinnedVec.reserve(P.bonds.size() * 2);
    for (auto [i, j] : P.bonds) {
      if (P.dense <= 0 || i < 0 || j < 0 || (size_t)i >= P.name.size() || (size_t)j >= P.name.size() ||
          P.name[i].empty() || P.name[j].empty()) throw std::invalid_argument("invalid covalent bond endpoint");
      pinnedVec.push_back(i);
      pinnedVec.push_back(j);
      const int a = P.asym[i / P.dense], b = P.asym[j / P.dense];
      adj[a][b].insert({site(i), site(j)});
      adj[b][a].insert({site(j), site(i)});
    }
    std::sort(pinnedVec.begin(), pinnedVec.end());
    pinnedVec.erase(std::unique(pinnedVec.begin(), pinnedVec.end()), pinnedVec.end());

    numNodes = (int)adj.size();
    asymToNode.init((size_t)numNodes);
    int idx = 0;
    for (const auto& [a, _] : adj) asymToNode.putOverwrite(detail::packPairKey(a, 0), idx++);

    std::map<Links, int> linkIntern;
    std::map<std::vector<int>, int> sigIntern;
    sigId.resize((size_t)numNodes, 0);
    selfLink.resize((size_t)numNodes, 0);
    nbrs.resize((size_t)numNodes);

    std::vector<int> sigTmp;
    int u = 0;
    for (const auto& [a, neighbours] : adj) {
      nbrs[u].reserve(neighbours.size());
      sigTmp.clear();
      sigTmp.reserve(neighbours.size());
      for (const auto& [b, links] : neighbours) {
        auto [it, inserted] = linkIntern.emplace(links, (int)linkIntern.size() + 1);
        const int lid = it->second;
        const int v = asymToNode.get(detail::packPairKey(b, 0));
        nbrs[u].push_back({v, lid});
        if (v == u) selfLink[u] = lid;
        sigTmp.push_back(lid);
      }
      std::sort(sigTmp.begin(), sigTmp.end());
      auto [sit, sinserted] = sigIntern.emplace(sigTmp, (int)sigIntern.size() + 1);
      sigId[u] = sit->second;
      ++u;
    }
  }

  bool empty() const { return numNodes == 0; }

  int nodeOf(int asym) const {
    return numNodes == 0 ? -1 : asymToNode.get(detail::packPairKey(asym, 0));
  }

  int linkBetween(int u, int v) const {
    const auto& nb = nbrs[u];
    const size_t sz = nb.size();
    if (sz <= 8) {
      for (size_t i = 0; i < sz; ++i) {
        if (nb[i].first == v) return nb[i].second;
      }
      return 0;
    }
    auto it = std::lower_bound(nb.begin(), nb.end(), v,
                               [](const std::pair<int, int>& e, int target) { return e.first < target; });
    return (it != nb.end() && it->first == v) ? it->second : 0;
  }

  bool isPinned(int slot) const {
    return !pinnedVec.empty() && std::binary_search(pinnedVec.begin(), pinnedVec.end(), slot);
  }

  // O(deg) compatibility check using pre-resolved bonded node indices.
  bool compatibleNodes(int na, int ng, const int* mTo, const int* mFrom) const {
    if (numNodes == 0) return true;
    if (na < 0) return ng < 0;
    if (ng < 0 || sigId[na] != sigId[ng] || selfLink[na] != selfLink[ng]) return false;
    if (!mTo) return true;
    for (const auto& [nb, lid] : nbrs[na]) {
      const int h = mTo[nb];
      if (h == -1) continue;
      if (h < 0 || linkBetween(ng, h) != lid) return false;
    }
    for (const auto& [nh, lid] : nbrs[ng]) {
      const int b = mFrom[nh];
      if (b == -1) continue;
      if (b < 0 || linkBetween(na, b) != lid) return false;
    }
    return true;
  }

  bool compatibleFast(int a, int g, const int* mTo, const int* mFrom) const {
    if (numNodes == 0) return true;
    return compatibleNodes(nodeOf(a), nodeOf(g), mTo, mFrom);
  }

  // Complete only the touched components, including chains missing from the crop.
  bool preservesFast(const std::vector<int>& predAsyms, const std::vector<int>& matchedTruth,
                     std::vector<int>& mTo, std::vector<int>& mFrom, std::vector<int>& todo) const {
    if (numNodes == 0) return true;
    mTo.assign((size_t)numNodes, -1);
    mFrom.assign((size_t)numNodes, -1);
    todo.clear();
    const size_t np = predAsyms.size();
    for (size_t i = 0; i < np; ++i) {
      const int na = nodeOf(predAsyms[i]);
      const int ng = nodeOf(matchedTruth[i]);
      if (na >= 0) {
        if (ng < 0) return false;
        if (mFrom[ng] != -1) return false;
        mTo[na] = ng;
        mFrom[ng] = na;
        todo.push_back(na);
      } else if (ng >= 0) {
        return false;
      }
    }
    for (int na : todo) {
      const int ng = mTo[na];
      if (sigId[na] != sigId[ng] || selfLink[na] != selfLink[ng]) return false;
      for (const auto& [nb, lid] : nbrs[na]) {
        const int h = mTo[nb];
        if (h != -1 && (h < 0 || linkBetween(ng, h) != lid)) return false;
      }
      for (const auto& [nh, lid] : nbrs[ng]) {
        const int b = mFrom[nh];
        if (b != -1 && (b < 0 || linkBetween(na, b) != lid)) return false;
      }
    }
    for (size_t i = 0; i < todo.size(); ++i) {
      const int na = todo[i], ng = mTo[na];
      for (const auto& [nb, lid] : nbrs[na]) {
        if (mTo[nb] != -1) continue;
        int picked = -1;
        for (const auto& [nh, otherLid] : nbrs[ng]) {
          if (mFrom[nh] != -1 || lid != otherLid) continue;
          if (sigId[nb] != sigId[nh] || selfLink[nb] != selfLink[nh]) continue;
          bool ok = true;
          for (const auto& [nb2, lid2] : nbrs[nb]) {
            const int h2 = mTo[nb2];
            if (h2 != -1 && (h2 < 0 || linkBetween(nh, h2) != lid2)) { ok = false; break; }
          }
          if (!ok) continue;
          for (const auto& [nh2, lid2] : nbrs[nh]) {
            const int b2 = mFrom[nh2];
            if (b2 != -1 && (b2 < 0 || linkBetween(nb, b2) != lid2)) { ok = false; break; }
          }
          if (!ok) continue;
          picked = nh;
          break;
        }
        if (picked < 0) return false;
        mTo[nb] = picked;
        mFrom[picked] = nb;
        todo.push_back(nb);
      }
    }
    return true;
  }
};

struct Report {
  bool symmetric = false, failed = false, permuted = false, reverted = false;
  int anchorPred = -1;                 // the predicted anchor molecule (asym)
  std::vector<int> anchorCandidates;   // the molecules random.choice chose among, in Protenix's order
  std::map<int, int> match;            // predicted asym -> truth asym (as applied)
  double permutedRmsd = NAN, unpermutedRmsd = NAN;
  int residuesWithSymmetry = 0, residuesPermuted = 0;
  std::string text;
};

// The permuted truth for a prediction over tokens `keep` (indices into the whole entry P, ascending) at positions xp
// (the crop's dense layout, [keep.size() * dense * 3]): xtOut/gmOut in that layout. `spatial`: the crop was spatial
// (Protenix's "spatial" in crop_method - SpatialCropping or SpatialInterfaceCropping), so the truth holds only the
// crop's molecules. `choice(n)` is random.choice's index in [0, n).
inline Report permuteTruth(const of3::PermInput& P, const std::vector<int>& keep, const std::vector<double>& xp,
                           std::vector<double>& xtOut, std::vector<double>& gmOut, const std::function<int(int)>& choice,
                           bool spatial, std::string* reportText = nullptr) {
  Report R;
  const BondGraph bonds(P);
  const int m = (int)keep.size(), D = P.dense;
  const int N = P.n > 0 ? P.n : 0;

  // ---- the crop's atoms (crop slot), each with its truth token's slot offset; tokens by centre
  auto pdAt = [&](int k, int s) { const size_t i = (size_t)k * D + s; return V3{xp[i * 3], xp[i * 3 + 1], xp[i * 3 + 2]}; };
  auto hasCentre = [&](int t) {
    return D > 0 && t >= 0 && (size_t)t < P.centre.size() && P.centre[t] >= 0 &&
           P.centre[t] / D == t && (size_t)P.centre[t] < P.gm.size() &&
           (size_t)P.centre[t] < P.xt.size() / 3;
  };
  auto centreSlot = [&](int t) { return hasCentre(t) ? P.centre[t] - t * D : -1; };
  auto gtResolved = [&](int t) { return hasCentre(t) && P.gm[P.centre[t]] > 0; };

  // truthOf copies by slot. Require the same token positions and atom names
  // (including padding), but let the resolved masks differ between copies.
  // Flat sort-and-hash equivalence class assignment in exact ascending (ent, asym) first-appearance order.
  detail::FlatKeyTable cropAsymTab;
  detail::FlatKeyTable cropRawEntTab;
  cropAsymTab.init((size_t)m);
  cropRawEntTab.init((size_t)m);
  for (int k = 0; k < m; ++k) {
    const int t = keep[k];
    cropAsymTab.putIfAbsent(detail::packPairKey(P.asym[t], 0), 1);
    cropRawEntTab.putIfAbsent(detail::packPairKey(P.ent[t], 0), 1);
  }

  std::vector<int> ent(N, 0);
  int numKinds = 0;
  if (N > 0 && m > 0) {
    struct TokOrd { int e, a, t; };
    std::vector<TokOrd> ord;
    ord.reserve((size_t)N);
    bool sorted = true;
    for (int t = 0; t < N; ++t) {
      const int pe = P.ent[t];
      if (cropRawEntTab.get(detail::packPairKey(pe, 0)) < 0) continue;
      const int pa = P.asym[t];
      if (!ord.empty()) {
        const auto& prev = ord.back();
        if (pe < prev.e || (pe == prev.e && pa < prev.a)) sorted = false;
      }
      ord.push_back({pe, pa, t});
    }
    if (!sorted) {
      std::sort(ord.begin(), ord.end(), [](const TokOrd& x, const TokOrd& y) {
        if (x.e != y.e) return x.e < y.e;
        if (x.a != y.a) return x.a < y.a;
        return x.t < y.t;
      });
    }

    const int nOrd = (int)ord.size();
    std::vector<int> copyToks(nOrd);
    std::vector<int> copyOff;
    std::vector<int> copyRawEnt;
    std::vector<int> copyAsym;
    copyOff.reserve(64);
    copyRawEnt.reserve(64);
    copyAsym.reserve(64);
    copyOff.push_back(0);
    for (int i = 0; i < nOrd; ++i) {
      copyToks[i] = ord[i].t;
      if (i + 1 == nOrd || ord[i + 1].e != ord[i].e || ord[i + 1].a != ord[i].a) {
        copyRawEnt.push_back(ord[i].e);
        copyAsym.push_back(ord[i].a);
        copyOff.push_back(i + 1);
      }
    }
    const int numCopies = (int)copyRawEnt.size();
    const size_t namedTokens = D > 0 ? P.name.size() / D : 0;
    const std::string* namePtr = P.name.data();
    const int* molTokPtr = P.molTok.data();
    const int* riPtr = P.ri.data();

    // Detect contiguous copies with all tokens < namedTokens for fast memcmp + flat string loop.
    std::vector<uint8_t> copyContig((size_t)numCopies, 0);
    for (int c = 0; c < numCopies; ++c) {
      const int b = copyOff[c], e = copyOff[c + 1];
      if (b < e) {
        const int t0 = copyToks[b];
        if ((size_t)(t0 + (e - b)) <= namedTokens && copyToks[e - 1] == t0 + (e - b - 1)) {
          copyContig[c] = 1;
        }
      }
    }

    auto copyEq = [&](int c1, int c2) -> bool {
      const int b1 = copyOff[c1], e1 = copyOff[c1 + 1];
      const int b2 = copyOff[c2], e2 = copyOff[c2 + 1];
      if (e1 - b1 != e2 - b2) return false;
      const int len = e1 - b1;
      if (copyContig[c1] && copyContig[c2]) {
        const int t0 = copyToks[b1], u0 = copyToks[b2];
        if (std::memcmp(molTokPtr + t0, molTokPtr + u0, (size_t)len * sizeof(int)) != 0) return false;
        if (std::memcmp(riPtr + t0, riPtr + u0, (size_t)len * sizeof(int)) != 0) return false;
        const std::string* nt = namePtr + (size_t)t0 * D;
        const std::string* nu = namePtr + (size_t)u0 * D;
        const size_t nStr = (size_t)len * (size_t)D;
        for (size_t i = 0; i < nStr; ++i) {
          if (!detail::strEqFast(nt[i], nu[i])) return false;
        }
        return true;
      }
      for (int j = 0; j < len; ++j) {
        const int t = copyToks[b1 + j], u = copyToks[b2 + j];
        if (molTokPtr[t] != molTokPtr[u] || riPtr[t] != riPtr[u]) return false;
        if ((size_t)t >= namedTokens || (size_t)u >= namedTokens) {
          if (t != u) return false;
          continue;
        }
        const std::string* nt = namePtr + (size_t)t * D;
        const std::string* nu = namePtr + (size_t)u * D;
        for (int s = 0; s < D; ++s) {
          if (!detail::strEqFast(nt[s], nu[s])) return false;
        }
      }
      return true;
    };
    auto hashCopy = [&](int c) -> uint64_t {
      const int b = copyOff[c], e = copyOff[c + 1];
      uint64_t h = 14695981039346656037ULL ^ (uint64_t)(e - b);
      for (int j = b; j < e; ++j) {
        const int t = copyToks[j];
        const uint64_t hdr = detail::packPairKey(molTokPtr[t], riPtr[t]);
        h = (h ^ hdr) * 0xff51afd7ed558ccdULL;
        if ((size_t)t >= namedTokens) {
          h = (h ^ (0x9e3779b97f4a7c15ULL ^ (uint64_t)(uint32_t)t)) * 0xc4ceb9fe1a85ec53ULL;
        } else {
          const std::string* nt = namePtr + (size_t)t * D;
          uint64_t occ = 0;
          for (int s = 0; s < D; ++s) {
            if (!nt[s].empty()) {
              if (s < 64) occ |= (1ULL << s);
              else h = (h ^ (uint64_t)s) * 0xff51afd7ed558ccdULL;
              h = (h ^ detail::hashStr64(nt[s])) * 0xc4ceb9fe1a85ec53ULL;
            }
          }
          h = (h ^ occ) * 0xff51afd7ed558ccdULL;
        }
      }
      return detail::mix64(h);
    };

    std::vector<uint64_t> slotHash;
    std::vector<int> slotRep;
    std::vector<int> slotKind;
    std::vector<int> croppedCopies;

    // Process each raw entity group independently (copies with different P.ent can never share a kind).
    for (int gBegin = 0; gBegin < numCopies;) {
      int gEnd = gBegin + 1;
      while (gEnd < numCopies && copyRawEnt[gEnd] == copyRawEnt[gBegin]) ++gEnd;
      const int gCount = gEnd - gBegin;

      if (gCount == 1) {
        const int kind = ++numKinds;
        for (int j = copyOff[gBegin]; j < copyOff[gBegin + 1]; ++j) ent[copyToks[j]] = kind;
        gBegin = gEnd;
        continue;
      }

      // For spatial crops, uncropped copies cannot enter inLabel. If all cropped copies of this raw entity
      // share one layout (the common case), skip hashing/comparing uncropped copies while preserving exact kind order.
      if (spatial) {
        croppedCopies.clear();
        for (int c = gBegin; c < gEnd; ++c) {
          if (cropAsymTab.get(detail::packPairKey(copyAsym[c], 0)) >= 0) croppedCopies.push_back(c);
        }
        if (croppedCopies.empty()) {
          gBegin = gEnd;
          continue;
        }
        if (croppedCopies.size() == 1) {
          const int c = croppedCopies[0];
          const int kind = ++numKinds;
          for (int j = copyOff[c]; j < copyOff[c + 1]; ++j) ent[copyToks[j]] = kind;
          gBegin = gEnd;
          continue;
        }
        bool allSame = true;
        for (size_t i = 1; i < croppedCopies.size(); ++i) {
          if (!copyEq(croppedCopies[0], croppedCopies[i])) { allSame = false; break; }
        }
        if (allSame) {
          const int kind = ++numKinds;
          for (int c : croppedCopies) {
            for (int j = copyOff[c]; j < copyOff[c + 1]; ++j) ent[copyToks[j]] = kind;
          }
          gBegin = gEnd;
          continue;
        }
      }

      // Common fast path: compare copies directly against gBegin without hashing until a differing copy appears.
      const int kind0 = ++numKinds;
      for (int j = copyOff[gBegin]; j < copyOff[gBegin + 1]; ++j) ent[copyToks[j]] = kind0;
      int firstDiff = gEnd;
      for (int c = gBegin + 1; c < gEnd; ++c) {
        if (copyEq(gBegin, c)) {
          for (int j = copyOff[c]; j < copyOff[c + 1]; ++j) ent[copyToks[j]] = kind0;
        } else {
          firstDiff = c;
          break;
        }
      }
      if (firstDiff == gEnd) {
        gBegin = gEnd;
        continue;
      }

      size_t cap = 16;
      while (cap < (size_t)gCount * 2 + 8) cap <<= 1;
      const size_t mask = cap - 1;
      slotHash.assign(cap, 0);
      slotRep.assign(cap, -1);
      slotKind.assign(cap, 0);
      {
        const uint64_t h0 = hashCopy(gBegin);
        const size_t s0 = (size_t)h0 & mask;
        slotHash[s0] = h0;
        slotRep[s0] = gBegin;
        slotKind[s0] = kind0;
      }

      for (int c = firstDiff; c < gEnd; ++c) {
        const uint64_t h = hashCopy(c);
        size_t s = (size_t)h & mask;
        int kind = 0;
        while (slotRep[s] >= 0) {
          if (slotHash[s] == h && copyEq(slotRep[s], c)) {
            kind = slotKind[s];
            break;
          }
          s = (s + 1) & mask;
        }
        if (kind == 0) {
          kind = ++numKinds;
          slotHash[s] = h;
          slotRep[s] = c;
          slotKind[s] = kind;
        }
        for (int j = copyOff[c]; j < copyOff[c + 1]; ++j) ent[copyToks[j]] = kind;
      }
      gBegin = gEnd;
    }
  }

  // ---- the label (get_gt_full_complex_features): the crop's entities at the positions any copy holds
  detail::FlatKeyTable posOfTab;
  posOfTab.init((size_t)m);
  for (int k = 0; k < m; ++k) {
    const int t = keep[k];
    posOfTab.putIfAbsent(detail::packPairKey(ent[t], P.molTok[t]), 1);
  }

  std::vector<char> inLabel(N, 0);
  int labelTokCount = 0;
  for (int t = 0; t < N; ++t) {
    if (ent[t] == 0) continue;
    if (posOfTab.get(detail::packPairKey(ent[t], P.molTok[t])) < 0) continue;
    if (spatial && cropAsymTab.get(detail::packPairKey(P.asym[t], 0)) < 0) continue;
    inLabel[t] = 1;
    ++labelTokCount;
  }

  detail::FlatKeyTable labelTokTab;
  labelTokTab.init((size_t)labelTokCount);

  detail::FlatKeyTable rawLabelAsymTab;
  rawLabelAsymTab.init((size_t)labelTokCount);
  struct LabelMolInfo { int asym, ent, resolvedCount; };
  std::vector<LabelMolInfo> labelMols;

  for (int t = 0; t < N; ++t) {
    if (!inLabel[t]) continue;
    labelTokTab.putOverwrite(detail::packPairKey(P.asym[t], P.molTok[t]), t);
    const uint64_t ak = detail::packPairKey(P.asym[t], 0);
    int idx = rawLabelAsymTab.get(ak);
    if (idx < 0) {
      idx = (int)labelMols.size();
      rawLabelAsymTab.putOverwrite(ak, idx);
      labelMols.push_back({P.asym[t], ent[t], 0});
    } else {
      labelMols[idx].ent = ent[t];  // match entOfAsym[P.asym[t]] = ent[t]
    }
    if (hasCentre(t) && P.gm[P.centre[t]] > 0) ++labelMols[idx].resolvedCount;
  }
  std::sort(labelMols.begin(), labelMols.end(), [](const LabelMolInfo& x, const LabelMolInfo& y) {
    return x.asym < y.asym;
  });
  const int numLabelMols = (int)labelMols.size();
  std::vector<std::vector<int>> labelEntAsyms((size_t)numKinds + 1);
  std::vector<std::vector<int>> labelEntGi((size_t)numKinds + 1);
  std::vector<char> labelEntHas4Resolved((size_t)numKinds + 1, 0);
  int numNonEmptyLabelEnts = 0;
  for (int gi = 0; gi < numLabelMols; ++gi) {
    const int e = labelMols[gi].ent;
    if (labelEntAsyms[e].empty()) ++numNonEmptyLabelEnts;
    labelEntAsyms[e].push_back(labelMols[gi].asym);
    labelEntGi[e].push_back(gi);
    if (labelMols[gi].resolvedCount >= 4) labelEntHas4Resolved[e] = 1;
  }

  // ---- the predicted molecules: their centre tokens in order
  struct PredMolInfo {
    int asym = 0;
    int ent = 0;
    std::vector<int> repK;
    std::vector<int> molToks;
    std::vector<int> allMolToks;
    std::vector<V3> centres;
    int ligCount = 0;
  };
  detail::FlatKeyTable rawPredAsymTab;
  rawPredAsymTab.init((size_t)m);
  std::vector<PredMolInfo> predMols;
  const size_t xpAtoms = xp.size() / 3;
  for (int k = 0; k < m; ++k) {
    const int t = keep[k];
    const uint64_t ak = detail::packPairKey(P.asym[t], 0);
    int pi = rawPredAsymTab.get(ak);
    if (pi < 0) {
      pi = (int)predMols.size();
      rawPredAsymTab.putOverwrite(ak, pi);
      PredMolInfo pm;
      pm.asym = P.asym[t];
      pm.ent = ent[t];
      predMols.push_back(std::move(pm));
    } else {
      predMols[pi].ent = ent[t];  // match pdEntOf[P.asym[t]] = ent[t]
    }
    predMols[pi].allMolToks.push_back(P.molTok[t]);
    const int cs = centreSlot(t);
    if (cs >= 0 && (size_t)k * D + cs < xpAtoms) {
      predMols[pi].repK.push_back(k);
      predMols[pi].molToks.push_back(P.molTok[t]);
      predMols[pi].centres.push_back(pdAt(k, cs));
      predMols[pi].ligCount += (P.ligand[t] != 0);
    }
  }
  std::sort(predMols.begin(), predMols.end(), [](const PredMolInfo& x, const PredMolInfo& y) {
    return x.asym < y.asym;
  });
  const int numPredMols = (int)predMols.size();
  std::vector<int> predAsyms((size_t)numPredMols);
  std::vector<std::vector<int>> pdEntMolIdx((size_t)numKinds + 1);
  for (int pi = 0; pi < numPredMols; ++pi) {
    predAsyms[pi] = predMols[pi].asym;
    pdEntMolIdx[predMols[pi].ent].push_back(pi);
  }

  std::vector<int> bestTruth((size_t)numPredMols);
  for (int pi = 0; pi < numPredMols; ++pi) bestTruth[pi] = predMols[pi].asym;
  bool bestIsIdentity = true;

  R.symmetric = numNonEmptyLabelEnts != numLabelMols;
  if (R.symmetric) {
    try {
      // ---- the anchor (find_anchor_asym_chain_in_predictions)
      std::vector<std::pair<int, int>> validEA;  // (entity, predMolIdx)
      std::vector<int> candEntList;
      std::vector<char> inCandEnt((size_t)numKinds + 1, 0);
      for (int e = 1; e <= numKinds; ++e) {
        if (labelEntAsyms[e].empty() || !labelEntHas4Resolved[e]) continue;
        if (pdEntMolIdx[e].empty()) throw std::out_of_range("pdEntAsyms");
        for (int pi : pdEntMolIdx[e]) {
          if (predMols[pi].repK.size() >= 4) {
            validEA.push_back({e, pi});
            if (!inCandEnt[e]) {
              inCandEnt[e] = 1;
              candEntList.push_back(e);
            }
          }
        }
      }
      std::vector<int> polyList;
      for (int e : candEntList) {
        int cnt = 0, lig = 0;
        for (int pi : pdEntMolIdx[e]) {
          cnt += (int)predMols[pi].repK.size();
          lig += predMols[pi].ligCount;
        }
        if (lig <= cnt / 2.0 && cnt >= 12) polyList.push_back(e);
      }
      if (!polyList.empty()) {
        std::fill(inCandEnt.begin(), inCandEnt.end(), 0);
        for (int e : polyList) inCandEnt[e] = 1;
        candEntList = std::move(polyList);
      }
      if (candEntList.empty()) throw std::runtime_error("no anchor");

      size_t minCount = std::numeric_limits<size_t>::max();
      for (int e : candEntList) minCount = std::min(minCount, labelEntAsyms[e].size());

      std::vector<int> candPi;
      size_t maxLen = 0;
      for (auto [e, pi] : validEA) {
        if (inCandEnt[e] && labelEntAsyms[e].size() == minCount) {
          candPi.push_back(pi);
          maxLen = std::max(maxLen, predMols[pi].repK.size());
        }
      }
      std::vector<int> longestPi;
      R.anchorCandidates.clear();
      for (int pi : candPi) {
        if (predMols[pi].repK.size() == maxLen) {
          longestPi.push_back(pi);
          R.anchorCandidates.push_back(predMols[pi].asym);
        }
      }
      const int chosenIdx = choice((int)longestPi.size());
      const int paPi = longestPi[chosenIdx];
      const int pa = predMols[paPi].asym;
      R.anchorPred = pa;
      const int anchorEnt = predMols[paPi].ent;

      // Precompute todo order (longest first, ties broken by ascending asym order) once across anchor candidates.
      std::vector<int> todoPi;
      todoPi.reserve(numPredMols > 0 ? (size_t)numPredMols - 1 : 0);
      for (int pi = 0; pi < numPredMols; ++pi) if (pi != paPi) todoPi.push_back(pi);
      std::stable_sort(todoPi.begin(), todoPi.end(), [&](int x, int y) {
        return predMols[x].repK.size() > predMols[y].repK.size();
      });

      // Build dense per-labelMol O(1) molTok -> encoded token table:
      //   -1      : missing
      //   u >= 0  : token u exists AND gtResolved(u) == true
      //   <= -2   : token u = -enc - 2 exists AND gtResolved(u) == false
      struct LabelDense {
        int minMt = 0;
        int span = 0;
        uint32_t off = 0;
        bool dense = false;
      };
      std::vector<LabelDense> lblDense((size_t)numLabelMols);
      std::vector<int> lblDenseToks;
      {
        detail::FlatKeyTable lblIdxTab;
        lblIdxTab.init((size_t)numLabelMols);
        for (int gi = 0; gi < numLabelMols; ++gi) lblIdxTab.putOverwrite(detail::packPairKey(labelMols[gi].asym, 0), gi);
        std::vector<int> minMt((size_t)numLabelMols, std::numeric_limits<int>::max());
        std::vector<int> maxMt((size_t)numLabelMols, std::numeric_limits<int>::min());
        std::vector<int> cntMt((size_t)numLabelMols, 0);
        for (int t = 0; t < N; ++t) {
          if (!inLabel[t]) continue;
          const int gi = lblIdxTab.get(detail::packPairKey(P.asym[t], 0));
          const int mt = P.molTok[t];
          if (mt < minMt[gi]) minMt[gi] = mt;
          if (mt > maxMt[gi]) maxMt[gi] = mt;
          ++cntMt[gi];
        }
        size_t totalDense = 0;
        for (int gi = 0; gi < numLabelMols; ++gi) {
          if (cntMt[gi] > 0) {
            const int64_t span = (int64_t)maxMt[gi] - (int64_t)minMt[gi] + 1;
            if (span > 0 && span <= (int64_t)cntMt[gi] * 4 + 64 && totalDense + (size_t)span <= (size_t)N * 4 + 4096) {
              lblDense[gi] = {minMt[gi], (int)span, (uint32_t)totalDense, true};
              totalDense += (size_t)span;
            }
          }
        }
        lblDenseToks.assign(totalDense, -1);
        for (int t = 0; t < N; ++t) {
          if (!inLabel[t]) continue;
          const int gi = lblIdxTab.get(detail::packPairKey(P.asym[t], 0));
          if (lblDense[gi].dense) {
            const int enc = gtResolved(t) ? t : (-t - 2);
            lblDenseToks[lblDense[gi].off + (uint32_t)(P.molTok[t] - lblDense[gi].minMt)] = enc;
          }
        }
      }
      auto lookupLabelEnc = [&](int gi, int g, int mt) -> int {
        const LabelDense& ld = lblDense[gi];
        if (ld.dense) {
          const int64_t d = (int64_t)mt - (int64_t)ld.minMt;
          return (d >= 0 && d < (int64_t)ld.span) ? lblDenseToks[ld.off + (uint32_t)d] : -1;
        }
        const int u = labelTokTab.get(detail::packPairKey(g, mt));
        if (u < 0) return -1;
        return gtResolved(u) ? u : (-u - 2);
      };

      // Pre-resolve BondGraph node indices for pred and label molecules (zero hash lookups inside ga loop).
      std::vector<int> predBondNode((size_t)numPredMols, -1);
      std::vector<int> labelBondNode((size_t)numLabelMols, -1);
      std::vector<int> bondNodeToLabelGi;
      std::vector<int> bondNodeToCopyIdx;
      if (!bonds.empty()) {
        for (int pi = 0; pi < numPredMols; ++pi) predBondNode[pi] = bonds.nodeOf(predMols[pi].asym);
        bondNodeToLabelGi.assign((size_t)bonds.numNodes, -1);
        bondNodeToCopyIdx.assign((size_t)bonds.numNodes, -1);
        for (int gi = 0; gi < numLabelMols; ++gi) {
          const int bn = bonds.nodeOf(labelMols[gi].asym);
          labelBondNode[gi] = bn;
          if (bn >= 0) bondNodeToLabelGi[bn] = gi;
        }
        for (int e = 1; e <= numKinds; ++e) {
          const auto& gis = labelEntGi[e];
          for (size_t c = 0; c < gis.size(); ++c) {
            const int bn = labelBondNode[gis[c]];
            if (bn >= 0) bondNodeToCopyIdx[bn] = (int)c;
          }
        }
      }
      // Check if labelEntGi[e] is a contiguous range [gi0, gi0 + nEntC) for direct SIMD copyUsedInf loads.
      std::vector<uint8_t> entGiContig((size_t)numKinds + 1, 0);
      for (int e = 1; e <= numKinds; ++e) {
        const auto& gis = labelEntGi[e];
        if (!gis.empty()) {
          bool ok = true;
          const int g0 = gis[0];
          for (size_t c = 1; c < gis.size(); ++c) {
            if (gis[c] != g0 + (int)c) { ok = false; break; }
          }
          entGiContig[e] = ok ? 1 : 0;
        }
      }
      // For each predMol, check if every copy of its entity shares its static bond signature & self-link.
      std::vector<uint8_t> piUniformBondSig((size_t)numPredMols, 1);
      if (!bonds.empty()) {
        for (int pi = 0; pi < numPredMols; ++pi) {
          const int na = predBondNode[pi];
          const auto& gis = labelEntGi[predMols[pi].ent];
          bool ok = true;
          for (int gi : gis) {
            if (!bonds.compatibleNodes(na, labelBondNode[gi], nullptr, nullptr)) { ok = false; break; }
          }
          piUniformBondSig[pi] = ok ? 1 : 0;
        }
      }

      // Precompute all-centres mean per predicted molecule (reused when all crop tokens of pi are resolved in g).
      std::vector<V3> predAllMean((size_t)numPredMols, {0, 0, 0});
      std::vector<double> predAllMaxAbs((size_t)numPredMols, 0.0);
      std::vector<uint8_t> predAllBad((size_t)numPredMols, 0);
      for (int pi = 0; pi < numPredMols; ++pi) {
        const auto& pdC = predMols[pi].centres;
        const size_t L = pdC.size();
        if (L == 0) continue;
        double s0 = 0, s1 = 0, s2 = 0;
        bool bad = false;
        for (size_t i = 0; i < L; ++i) {
          const double x = pdC[i][0], y = pdC[i][1], z = pdC[i][2];
          s0 += x; s1 += y; s2 += z;
          const double a = std::max(std::fabs(x), std::max(std::fabs(y), std::fabs(z)));
          if (!(a <= 1e140)) bad = true;
        }
        predAllMean[pi] = {s0 / (double)L, s1 / (double)L, s2 / (double)L};
        const double ma = std::max(std::fabs(predAllMean[pi][0]),
                                   std::max(std::fabs(predAllMean[pi][1]), std::fabs(predAllMean[pi][2])));
        if (!(ma <= 1e140)) bad = true;
        predAllMaxAbs[pi] = ma;
        predAllBad[pi] = bad ? 1 : 0;
      }

      // SoA lazy memoized (predMolIdx, entityCopyIdx) -> raw GT centroid (L1-resident contiguous arrays).
      struct PairMeta {
        V3 pcMean = {0, 0, 0};
        int32_t resolvedCount = 0;
        float errA = 0.0f;
        float errB = 0.0f;
        uint8_t exactOnly = 0;
        uint8_t coveredState = 0;
      };
      std::vector<uint32_t> pairOff((size_t)numPredMols + 1, 0);
      for (int pi = 0; pi < numPredMols; ++pi) {
        pairOff[pi + 1] = pairOff[pi] + (uint32_t)labelEntAsyms[predMols[pi].ent].size();
      }
      const size_t totPairs = pairOff[numPredMols];
      // state: 0=uninit, 1=all-resolved & finite (uses predAllMean[pi]), 2=missing labelTok, 3=partial or exactOnly
      std::vector<uint8_t> pairState(totPairs, 0);
      std::vector<double> pairGx(totPairs, 0.0);
      std::vector<double> pairGy(totPairs, 0.0);
      std::vector<double> pairGz(totPairs, 0.0);
      std::vector<PairMeta> pairMeta(totPairs);
      // Fast per-pi summary once every copy of predMols[pi].ent is initialized in state 1.
      std::vector<uint8_t> piFastReady((size_t)numPredMols, 0);  // 0=unknown, 1=all copies state==1, 2=mixed
      std::vector<float> piMaxErrA((size_t)numPredMols, 0.0f);
      std::vector<float> piMaxErrB((size_t)numPredMols, 0.0f);
      const double* pxtPtr0 = P.xt.data();
      const int* pCentrePtr = P.centre.data();

      auto initPairNoThrow = [&](int pi, int copyIdx) -> uint8_t {
        const uint32_t idx = pairOff[pi] + (uint32_t)copyIdx;
        uint8_t st = pairState[idx];
        if (st != 0) return st;
        const int e = predMols[pi].ent;
        const int g = labelEntAsyms[e][copyIdx];
        const int gi = labelEntGi[e][copyIdx];
        const auto& mts = predMols[pi].molToks;
        const auto& pdC = predMols[pi].centres;
        const size_t nMts = mts.size();
        const int* mtsP = mts.data();
        double rawGc0 = 0, rawGc1 = 0, rawGc2 = 0;
        double maxGt = 0.0;
        bool bad = false;
        int cnt = 0;
        const LabelDense& ld = lblDense[gi];
        bool allRes = true;
        if (ld.dense) {
          const int minMt = ld.minMt, span = ld.span;
          const int* dToks = lblDenseToks.data() + ld.off;
          for (size_t i = 0; i < nMts; ++i) {
            const int64_t d = (int64_t)mtsP[i] - (int64_t)minMt;
            const int enc = (d >= 0 && d < (int64_t)span) ? dToks[(size_t)d] : -1;
            if (enc == -1) { pairState[idx] = 2; return 2; }
            if (enc >= 0) {
              const size_t slot = (size_t)pCentrePtr[enc];
              const double gx0 = pxtPtr0[slot * 3 + 0];
              const double gx1 = pxtPtr0[slot * 3 + 1];
              const double gx2 = pxtPtr0[slot * 3 + 2];
              rawGc0 += gx0; rawGc1 += gx1; rawGc2 += gx2;
              const double ag = std::max(std::fabs(gx0), std::max(std::fabs(gx1), std::fabs(gx2)));
              if (!(ag <= 1e140)) bad = true;
              if (ag > maxGt) maxGt = ag;
              ++cnt;
            } else {
              allRes = false;
            }
          }
        } else {
          for (size_t i = 0; i < nMts; ++i) {
            const int enc = lookupLabelEnc(gi, g, mtsP[i]);
            if (enc == -1) { pairState[idx] = 2; return 2; }
            if (enc >= 0) {
              const size_t slot = (size_t)pCentrePtr[enc];
              const double gx0 = pxtPtr0[slot * 3 + 0];
              const double gx1 = pxtPtr0[slot * 3 + 1];
              const double gx2 = pxtPtr0[slot * 3 + 2];
              rawGc0 += gx0; rawGc1 += gx1; rawGc2 += gx2;
              const double ag = std::max(std::fabs(gx0), std::max(std::fabs(gx1), std::fabs(gx2)));
              if (!(ag <= 1e140)) bad = true;
              if (ag > maxGt) maxGt = ag;
              ++cnt;
            } else {
              allRes = false;
            }
          }
        }
        PairMeta& pm = pairMeta[idx];
        pm.resolvedCount = cnt;
        if (cnt > 0) {
          const double invC = 1.0 / (double)cnt;
          const double gxm = rawGc0 * invC, gym = rawGc1 * invC, gzm = rawGc2 * invC;
          pairGx[idx] = gxm; pairGy[idx] = gym; pairGz[idx] = gzm;
          double maxPc = 0.0;
          if (allRes) {
            pm.pcMean = predAllMean[pi];
            maxPc = predAllMaxAbs[pi];
            if (predAllBad[pi]) bad = true;
          } else {
            double pc0 = 0, pc1 = 0, pc2 = 0;
            for (size_t i = 0; i < nMts; ++i) {
              if (lookupLabelEnc(gi, g, mtsP[i]) >= 0) {
                const double py0 = pdC[i][0], py1 = pdC[i][1], py2 = pdC[i][2];
                pc0 += py0; pc1 += py1; pc2 += py2;
                const double ap = std::max(std::fabs(py0), std::max(std::fabs(py1), std::fabs(py2)));
                if (!(ap <= 1e140)) bad = true;
              }
            }
            pm.pcMean = {pc0 / cnt, pc1 / cnt, pc2 / cnt};
            maxPc = std::max(std::fabs(pm.pcMean[0]), std::max(std::fabs(pm.pcMean[1]), std::fabs(pm.pcMean[2])));
          }
          const double maxRg = std::max(std::fabs(gxm), std::max(std::fabs(gym), std::fabs(gzm)));
          if (!(maxPc <= 1e140) || !(maxRg <= 1e140)) bad = true;
          const double ea = (4.0 * cnt + 32.0) * 1e-15 * 1.05;
          const double eb = ea * (3.0 * maxGt + maxPc + 1.0) * 1.05;
          if (!(ea <= 1e30) || !(eb <= 1e30)) bad = true;
          else {
            pm.errA = (float)ea;
            pm.errB = (float)eb;
          }
        }
        pm.exactOnly = bad ? 1 : 0;
        st = (allRes && cnt > 0 && !bad) ? 1 : 3;
        pairState[idx] = st;
        return st;
      };

      auto initPair = [&](int pi, int copyIdx) -> uint8_t {
        const uint8_t st = initPairNoThrow(pi, copyIdx);
        if (st == 2) throw std::out_of_range("labelTok");
        return st;
      };

      auto tryPromotePi = [&](int pi) {
        if (piFastReady[pi] != 0) return;
        const int e = predMols[pi].ent;
        const int nEntC = (int)labelEntAsyms[e].size();
        const uint32_t pOff = pairOff[pi];
        bool all1 = true;
        float mea = 0.0f, meb = 0.0f;
        for (int c = 0; c < nEntC; ++c) {
          const uint8_t st = initPairNoThrow(pi, c);
          if (st != 1) { all1 = false; break; }
          const PairMeta& pm = pairMeta[pOff + (uint32_t)c];
          if (pm.errA > mea) mea = pm.errA;
          if (pm.errB > meb) meb = pm.errB;
        }
        if (all1) {
          piFastReady[pi] = 1;
          piMaxErrA[pi] = mea;
          piMaxErrB[pi] = meb;
        } else {
          piFastReady[pi] = 2;
        }
      };

      auto isPairCovered = [&](int pi, int copyIdx) -> bool {
        PairMeta& pm = pairMeta[pairOff[pi] + (uint32_t)copyIdx];
        if (pm.coveredState != 0) return pm.coveredState == 1;
        const int e = predMols[pi].ent;
        const int g = labelEntAsyms[e][copyIdx];
        if (g == predMols[pi].asym) { pm.coveredState = 1; return true; }
        const int gi = labelEntGi[e][copyIdx];
        for (int mt : predMols[pi].allMolToks) {
          if (lookupLabelEnc(gi, g, mt) == -1) { pm.coveredState = 2; return false; }
        }
        pm.coveredState = 1;
        return true;
      };

      // ---- every label copy of the anchor's entity (compute_best_match_heuristic)
      double bestRmsd = std::numeric_limits<double>::infinity();
      bool have = false;
      std::vector<V3> kabA, kabB;
      std::vector<double> kabW;
      std::vector<uint8_t> isFree((size_t)numLabelMols, 1);
      std::vector<double> copyUsedInf((size_t)numLabelMols, 0.0);
      std::vector<double> copyUsedBuf;
      std::vector<int> matchedTruth((size_t)numPredMols);
      std::vector<int> matchedCopy((size_t)numPredMols);
      std::vector<double> matchedCentLb((size_t)numPredMols, 0.0);
      std::vector<int> candCopies;
      std::vector<int> mTo, mFrom, presTo, presFrom, presTodo;
      std::vector<int> predNbrMatched, truthNbrMatched;
      if (!bonds.empty()) {
        mTo.resize((size_t)bonds.numNodes, -1);
        mFrom.resize((size_t)bonds.numNodes, -1);
        predNbrMatched.resize((size_t)bonds.numNodes, 0);
        truthNbrMatched.resize((size_t)bonds.numNodes, 0);
      }

      const int numAnchorCopies = (int)labelEntAsyms[anchorEnt].size();
      const int paBondNode = predBondNode[paPi];
      const double kInf = std::numeric_limits<double>::infinity();

      for (int gaCopy = 0; gaCopy < numAnchorCopies; ++gaCopy) {
        const int ga = labelEntAsyms[anchorEnt][gaCopy];
        const int gaGi = labelEntGi[anchorEnt][gaCopy];
        const int gaBondNode = labelBondNode[gaGi];
        if (!bonds.compatibleNodes(paBondNode, gaBondNode, nullptr, nullptr)) continue;

        initPair(paPi, gaCopy);
        const PairMeta& pmA = pairMeta[pairOff[paPi] + (uint32_t)gaCopy];
        if (pmA.resolvedCount == 0) continue;
        kabA.clear(); kabB.clear(); kabW.clear();
        {
          const auto& mts = predMols[paPi].molToks;
          const auto& pdC = predMols[paPi].centres;
          kabA.reserve((size_t)pmA.resolvedCount);
          kabB.reserve((size_t)pmA.resolvedCount);
          kabW.reserve((size_t)pmA.resolvedCount);
          for (size_t i = 0; i < mts.size(); ++i) {
            const int enc = lookupLabelEnc(gaGi, ga, mts[i]);
            if (enc >= 0) {
              const size_t slot = (size_t)pCentrePtr[enc];
              kabA.push_back({pxtPtr0[slot * 3], pxtPtr0[slot * 3 + 1], pxtPtr0[slot * 3 + 2]});
              kabB.push_back(pdC[i]);
              kabW.push_back(1.0);
            }
          }
        }
        const Rigid T = kabschPtr(kabA.data(), kabB.data(), kabW.data(), kabA.size());

        const double r00 = T.R[0][0], r01 = T.R[0][1], r02 = T.R[0][2], t0 = T.t[0];
        const double r10 = T.R[1][0], r11 = T.R[1][1], r12 = T.R[1][2], t1 = T.t[1];
        const double r20 = T.R[2][0], r21 = T.R[2][1], r22 = T.R[2][2], t2 = T.t[2];
        const double tAbsMax = std::max(std::fabs(t0), std::max(std::fabs(t1), std::fabs(t2)));
        // Verify orthogonality of R so ||R*g + t - p|| == ||g - R^T*(p - t)|| holds to <= 1e-10.
        const double g00 = std::fabs((r00 * r00 + r01 * r01 + r02 * r02) - 1.0);
        const double g11 = std::fabs((r10 * r10 + r11 * r11 + r12 * r12) - 1.0);
        const double g22 = std::fabs((r20 * r20 + r21 * r21 + r22 * r22) - 1.0);
        const double g01 = std::fabs(r00 * r10 + r01 * r11 + r02 * r12);
        const double g02 = std::fabs(r00 * r20 + r01 * r21 + r02 * r22);
        const double g12 = std::fabs(r10 * r20 + r11 * r21 + r12 * r22);
        const double orthoErr = std::max(std::max(g00, std::max(g11, g22)), std::max(g01, std::max(g02, g12)));
        const bool tValid = std::isfinite(orthoErr) && (orthoErr <= 1e-10) && (tAbsMax <= 1e140);

        std::fill(isFree.begin(), isFree.end(), (uint8_t)1);
        std::fill(copyUsedInf.begin(), copyUsedInf.end(), 0.0);
        isFree[gaGi] = 0;
        copyUsedInf[gaGi] = kInf;
        matchedTruth[paPi] = ga;
        matchedCopy[paPi] = gaCopy;
        matchedCentLb[paPi] = 0.0;
        int matchedCount = 1;
        const bool hasB = !bonds.empty();
        if (hasB) {
          std::fill(mTo.begin(), mTo.end(), -1);
          std::fill(mFrom.begin(), mFrom.end(), -1);
          std::fill(predNbrMatched.begin(), predNbrMatched.end(), 0);
          std::fill(truthNbrMatched.begin(), truthNbrMatched.end(), 0);
          if (paBondNode >= 0) {
            mTo[paBondNode] = (gaBondNode >= 0) ? gaBondNode : -2;
            for (const auto& [nb, _] : bonds.nbrs[paBondNode]) {
              if (nb != paBondNode) ++predNbrMatched[nb];
            }
          }
          if (gaBondNode >= 0) {
            mFrom[gaBondNode] = (paBondNode >= 0) ? paBondNode : -2;
            for (const auto& [nh, _] : bonds.nbrs[gaBondNode]) {
              if (nh != gaBondNode) {
                ++truthNbrMatched[nh];
                const int nhGi = bondNodeToLabelGi[nh];
                if (nhGi >= 0) copyUsedInf[nhGi] = kInf;
              }
            }
          }
        }

        const int* mToP = hasB ? mTo.data() : nullptr;
        const int* mFromP = hasB ? mFrom.data() : nullptr;
        const uint8_t* isFreeP = isFree.data();

        for (int pi2 : todoPi) {
          const int e2 = predMols[pi2].ent;
          const auto& entAsyms = labelEntAsyms[e2];
          if (entAsyms.empty()) throw std::out_of_range("labelEntAsyms");
          const auto& entGis = labelEntGi[e2];
          const int nEntC = (int)entAsyms.size();
          const int na2 = predBondNode[pi2];
          const uint32_t pOff = pairOff[pi2];
          const double* __restrict__ gxArr = pairGx.data() + pOff;
          const double* __restrict__ gyArr = pairGy.data() + pOff;
          const double* __restrict__ gzArr = pairGz.data() + pOff;
          const uint8_t* __restrict__ stArr = pairState.data() + pOff;

          // Promote pi2 to branchless SIMD fast path on its first multi-anchor evaluation when eligible.
          if (piFastReady[pi2] == 0 && numAnchorCopies >= 4 && nEntC >= 4 &&
              (!hasB || (piUniformBondSig[pi2] && (na2 < 0 || predNbrMatched[na2] == 0)))) {
            tryPromotePi(pi2);
          }

          // Branchless SIMD fast path: all copies in state 1, uniform bond signature, and no matched bond neighbor.
          const bool canSimdFast = (piFastReady[pi2] == 1 && tValid &&
                                    (!hasB || (piUniformBondSig[pi2] && (na2 < 0 || predNbrMatched[na2] == 0))));
          if (canSimdFast) {
            const double pm0 = predAllMean[pi2][0] - t0;
            const double pm1 = predAllMean[pi2][1] - t1;
            const double pm2 = predAllMean[pi2][2] - t2;
            const double qx = r00 * pm0 + r10 * pm1 + r20 * pm2;
            const double qy = r01 * pm0 + r11 * pm1 + r21 * pm2;
            const double qz = r02 * pm0 + r12 * pm1 + r22 * pm2;
            const int* __restrict__ gisP = entGis.data();

            const double* __restrict__ usedP;
            if (entGiContig[e2]) {
              usedP = copyUsedInf.data() + gisP[0];
            } else {
              copyUsedBuf.resize((size_t)nEntC);
              double* __restrict__ ub = copyUsedBuf.data();
              const double* __restrict__ cu = copyUsedInf.data();
              for (int c = 0; c < nEntC; ++c) ub[c] = cu[gisP[c]];
              usedP = ub;
            }

            double bestD2 = kInf;
            double secondD2 = kInf;
            int bestCopy = -1;
            int c = 0;
#if defined(__AVX512F__) && !defined(__CUDACC__)
            if (nEntC >= 8) {
              const __m512d vqx = _mm512_set1_pd(qx), vqy = _mm512_set1_pd(qy), vqz = _mm512_set1_pd(qz);
              __m512d vBest = _mm512_set1_pd(kInf);
              __m512d vSecond = _mm512_set1_pd(kInf);
              __m512d vIdx = _mm512_set1_pd(-1.0);
              __m512d vCur = _mm512_setr_pd(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
              const __m512d vEight = _mm512_set1_pd(8.0);
              for (; c + 8 <= nEntC; c += 8) {
                const __m512d dx = _mm512_sub_pd(_mm512_loadu_pd(gxArr + c), vqx);
                const __m512d dy = _mm512_sub_pd(_mm512_loadu_pd(gyArr + c), vqy);
                const __m512d dz = _mm512_sub_pd(_mm512_loadu_pd(gzArr + c), vqz);
                const __m512d vd2 = _mm512_add_pd(
                    _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz)),
                    _mm512_loadu_pd(usedP + c));
                const __mmask8 lt = _mm512_cmp_pd_mask(vd2, vBest, _CMP_LT_OQ);
                vSecond = _mm512_mask_mov_pd(_mm512_min_pd(vSecond, vd2), lt, vBest);
                vBest = _mm512_mask_mov_pd(vBest, lt, vd2);
                vIdx = _mm512_mask_mov_pd(vIdx, lt, vCur);
                vCur = _mm512_add_pd(vCur, vEight);
              }
              alignas(64) double bArr[8], sArr[8], iArr[8];
              _mm512_store_pd(bArr, vBest);
              _mm512_store_pd(sArr, vSecond);
              _mm512_store_pd(iArr, vIdx);
              for (int k = 0; k < 8; ++k) {
                const double lb = bArr[k];
                if (lb < bestD2) { secondD2 = bestD2; bestD2 = lb; bestCopy = (int)iArr[k]; }
                else if (lb < secondD2) { secondD2 = lb; }
                if (sArr[k] < secondD2) secondD2 = sArr[k];
              }
            }
#elif defined(__AVX2__) && !defined(__CUDACC__)
            if (nEntC >= 4) {
              const __m256d vqx = _mm256_set1_pd(qx), vqy = _mm256_set1_pd(qy), vqz = _mm256_set1_pd(qz);
              __m256d vBest = _mm256_set1_pd(kInf);
              __m256d vSecond = _mm256_set1_pd(kInf);
              __m256d vIdx = _mm256_set1_pd(-1.0);
              __m256d vCur = _mm256_setr_pd(0.0, 1.0, 2.0, 3.0);
              const __m256d vFour = _mm256_set1_pd(4.0);
              for (; c + 4 <= nEntC; c += 4) {
                const __m256d dx = _mm256_sub_pd(_mm256_loadu_pd(gxArr + c), vqx);
                const __m256d dy = _mm256_sub_pd(_mm256_loadu_pd(gyArr + c), vqy);
                const __m256d dz = _mm256_sub_pd(_mm256_loadu_pd(gzArr + c), vqz);
                const __m256d vd2 = _mm256_add_pd(
                    _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)), _mm256_mul_pd(dz, dz)),
                    _mm256_loadu_pd(usedP + c));
                const __m256d lt = _mm256_cmp_pd(vd2, vBest, _CMP_LT_OQ);
                vSecond = _mm256_blendv_pd(_mm256_min_pd(vSecond, vd2), vBest, lt);
                vBest = _mm256_blendv_pd(vBest, vd2, lt);
                vIdx = _mm256_blendv_pd(vIdx, vCur, lt);
                vCur = _mm256_add_pd(vCur, vFour);
              }
              alignas(32) double bArr[4], sArr[4], iArr[4];
              _mm256_store_pd(bArr, vBest);
              _mm256_store_pd(sArr, vSecond);
              _mm256_store_pd(iArr, vIdx);
              for (int k = 0; k < 4; ++k) {
                const double lb = bArr[k];
                if (lb < bestD2) { secondD2 = bestD2; bestD2 = lb; bestCopy = (int)iArr[k]; }
                else if (lb < secondD2) { secondD2 = lb; }
                if (sArr[k] < secondD2) secondD2 = sArr[k];
              }
            }
#elif defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
            if (nEntC >= 2) {
              const float64x2_t vqx = vdupq_n_f64(qx), vqy = vdupq_n_f64(qy), vqz = vdupq_n_f64(qz);
              float64x2_t vBest = vdupq_n_f64(kInf);
              float64x2_t vSecond = vdupq_n_f64(kInf);
              int64x2_t vIdx = vdupq_n_s64(-1);
              const int64_t initI[2] = {0, 1};
              int64x2_t vCur = vld1q_s64(initI);
              const int64x2_t vTwo = vdupq_n_s64(2);
              for (; c + 2 <= nEntC; c += 2) {
                const float64x2_t dx = vsubq_f64(vld1q_f64(gxArr + c), vqx);
                const float64x2_t dy = vsubq_f64(vld1q_f64(gyArr + c), vqy);
                const float64x2_t dz = vsubq_f64(vld1q_f64(gzArr + c), vqz);
                const float64x2_t vd2 = vaddq_f64(
                    vaddq_f64(vaddq_f64(vmulq_f64(dx, dx), vmulq_f64(dy, dy)), vmulq_f64(dz, dz)),
                    vld1q_f64(usedP + c));
                const uint64x2_t lt = vcltq_f64(vd2, vBest);
                vSecond = vbslq_f64(lt, vBest, vminq_f64(vSecond, vd2));
                vBest = vbslq_f64(lt, vd2, vBest);
                vIdx = vbslq_s64(lt, vCur, vIdx);
                vCur = vaddq_s64(vCur, vTwo);
              }
              const double b0 = vgetq_lane_f64(vBest, 0), b1 = vgetq_lane_f64(vBest, 1);
              const double s0 = vgetq_lane_f64(vSecond, 0), s1 = vgetq_lane_f64(vSecond, 1);
              const int i0 = (int)vgetq_lane_s64(vIdx, 0), i1 = (int)vgetq_lane_s64(vIdx, 1);
              if (b0 < bestD2) { secondD2 = bestD2; bestD2 = b0; bestCopy = i0; }
              else if (b0 < secondD2) { secondD2 = b0; }
              if (s0 < secondD2) secondD2 = s0;
              if (b1 < bestD2) { secondD2 = bestD2; bestD2 = b1; bestCopy = i1; }
              else if (b1 < secondD2) { secondD2 = b1; }
              if (s1 < secondD2) secondD2 = s1;
            }
#endif
            for (; c < nEntC; ++c) {
              const double vx = gxArr[c] - qx, vy = gyArr[c] - qy, vz = gzArr[c] - qz;
              const double d2v = (vx * vx + vy * vy + vz * vz) + usedP[c];
              if (d2v < bestD2) { secondD2 = bestD2; bestD2 = d2v; bestCopy = c; }
              else if (d2v < secondD2) { secondD2 = d2v; }
            }

            if (bestCopy < 0) break;  // 0 free compatible copies
            const bool singleCand = (secondD2 == kInf);
            const double bestD = std::sqrt(bestD2);
            const double secondD = singleCand ? kInf : std::sqrt(secondD2);
            const double ebMax = 2.0 * ((double)piMaxErrA[pi2] * tAbsMax + (double)piMaxErrB[pi2]) +
                                 1e-9 * (predAllMaxAbs[pi2] + tAbsMax + (singleCand ? bestD : secondD) + 1.0);
            if (singleCand || (std::isfinite(bestD) && std::isfinite(secondD) && std::isfinite(ebMax) &&
                               (secondD - bestD > 2.0 * ebMax))) {
              int bgCopy = bestCopy;
              double bgLb = 0.0;
              if (!singleCand && entAsyms[bgCopy] < 0) {
                for (int fc = 0; fc < nEntC; ++fc) {
                  if (usedP[fc] == 0.0) { bgCopy = fc; break; }
                }
              } else {
                const double lb = bestD - ebMax - 1e-12 * (bestD + 1.0);
                if (std::isfinite(lb) && lb > 0.0) bgLb = lb;
              }
              const int bg = entAsyms[bgCopy];
              const int bgi = entGis[bgCopy];
              matchedTruth[pi2] = bg;
              matchedCopy[pi2] = bgCopy;
              matchedCentLb[pi2] = bgLb;
              isFree[bgi] = 0;
              copyUsedInf[bgi] = kInf;
              ++matchedCount;
              if (hasB) {
                const int nbg = labelBondNode[bgi];
                if (na2 >= 0) {
                  mTo[na2] = (nbg >= 0) ? nbg : -2;
                  for (const auto& [nb, _] : bonds.nbrs[na2]) {
                    if (nb != na2) ++predNbrMatched[nb];
                  }
                }
                if (nbg >= 0) {
                  mFrom[nbg] = (na2 >= 0) ? na2 : -2;
                  for (const auto& [nh, _] : bonds.nbrs[nbg]) {
                    if (nh != nbg) {
                      ++truthNbrMatched[nh];
                      const int nhGi = bondNodeToLabelGi[nh];
                      if (nhGi >= 0) copyUsedInf[nhGi] = kInf;
                    }
                  }
                }
              }
              continue;
            }
            // Fall through to exact evaluation below on near-tie.
          }

          candCopies.clear();
          if (hasB && na2 >= 0 && predNbrMatched[na2] > 0) {
            // Bonded chain with an already-matched neighbor: only neighbors of mTo[nb] can be compatible (O(deg)!).
            int anchorH = -1;
            bool impossible = false;
            for (const auto& [nb, lid] : bonds.nbrs[na2]) {
              (void)lid;
              if (nb == na2) continue;
              const int h = mToP[nb];
              if (h == -1) continue;
              if (h < 0) { impossible = true; break; }
              anchorH = h;
              break;
            }
            if (!impossible && anchorH >= 0) {
              // bonds.nbrs[anchorH] is already sorted in ascending truth asym order.
              for (const auto& [nh, _] : bonds.nbrs[anchorH]) {
                const int gi = bondNodeToLabelGi[nh];
                if (gi < 0 || !isFreeP[gi] || labelMols[gi].ent != e2) continue;
                if (bonds.compatibleNodes(na2, nh, mToP, mFromP)) {
                  candCopies.push_back(bondNodeToCopyIdx[nh]);
                }
              }
            }
          } else {
            for (int cIdx = 0; cIdx < nEntC; ++cIdx) {
              const int gi = entGis[cIdx];
              if (isFreeP[gi] && (!hasB || bonds.compatibleNodes(na2, labelBondNode[gi], mToP, mFromP))) {
                candCopies.push_back(cIdx);
              }
            }
          }
          if (candCopies.empty()) break;

          int bgCopy = -1;
          double bgLb = 0.0;
          if (candCopies.size() == 1) {
            const int c0 = candCopies[0];
            const uint8_t st = initPair(pi2, c0);
            const PairMeta& pm = pairMeta[pOff + (uint32_t)c0];
            bgCopy = c0;
            if (tValid && st != 2 && !pm.exactOnly && pm.resolvedCount > 0) {
              const double gx = t0 + r00 * gxArr[c0] + r01 * gyArr[c0] + r02 * gzArr[c0];
              const double gy = t1 + r10 * gxArr[c0] + r11 * gyArr[c0] + r12 * gzArr[c0];
              const double gz = t2 + r20 * gxArr[c0] + r21 * gyArr[c0] + r22 * gzArr[c0];
              const double vx = gx - pm.pcMean[0], vy = gy - pm.pcMean[1], vz = gz - pm.pcMean[2];
              const double d = std::sqrt(vx * vx + vy * vy + vz * vz);
              const double epsC = (double)pm.errA * tAbsMax + (double)pm.errB;
              const double lb = d - (2.0 * epsC + 1e-12 * (d + 1.0));
              if (std::isfinite(lb) && lb > 0.0) bgLb = lb;
            }
          } else {
            const size_t nc = candCopies.size();
            const double pm0 = predAllMean[pi2][0] - t0;
            const double pm1 = predAllMean[pi2][1] - t1;
            const double pm2 = predAllMean[pi2][2] - t2;
            const double qx = r00 * pm0 + r10 * pm1 + r20 * pm2;
            const double qy = r01 * pm0 + r11 * pm1 + r21 * pm2;
            const double qz = r02 * pm0 + r12 * pm1 + r22 * pm2;

            double bestD2 = kInf;
            double secondD2 = kInf;
            int bestJ = -1;
            float maxErrA = 0.0f, maxErrB = 0.0f;
            bool needExact = !tValid;

            if (!needExact) {
              for (size_t j = 0; j < nc; ++j) {
                const int cIdx = candCopies[j];
                const uint8_t st = (stArr[cIdx] == 1) ? 1 : initPair(pi2, cIdx);
                if (st == 1) {
                  const double vx = gxArr[cIdx] - qx, vy = gyArr[cIdx] - qy, vz = gzArr[cIdx] - qz;
                  const double d2v = vx * vx + vy * vy + vz * vz;
                  const PairMeta& pm = pairMeta[pOff + (uint32_t)cIdx];
                  if (pm.errA > maxErrA) maxErrA = pm.errA;
                  if (pm.errB > maxErrB) maxErrB = pm.errB;
                  if (d2v < bestD2) { secondD2 = bestD2; bestD2 = d2v; bestJ = (int)j; }
                  else if (d2v < secondD2) { secondD2 = d2v; }
                } else {
                  const PairMeta& pm = pairMeta[pOff + (uint32_t)cIdx];
                  if (pm.resolvedCount == 0) continue;
                  if (pm.exactOnly) { needExact = true; break; }
                  const double gx = t0 + r00 * gxArr[cIdx] + r01 * gyArr[cIdx] + r02 * gzArr[cIdx];
                  const double gy = t1 + r10 * gxArr[cIdx] + r11 * gyArr[cIdx] + r12 * gzArr[cIdx];
                  const double gz = t2 + r20 * gxArr[cIdx] + r21 * gyArr[cIdx] + r22 * gzArr[cIdx];
                  const double vx = gx - pm.pcMean[0], vy = gy - pm.pcMean[1], vz = gz - pm.pcMean[2];
                  const double d2v = vx * vx + vy * vy + vz * vz;
                  if (pm.errA > maxErrA) maxErrA = pm.errA;
                  if (pm.errB > maxErrB) maxErrB = pm.errB;
                  if (d2v < bestD2) { secondD2 = bestD2; bestD2 = d2v; bestJ = (int)j; }
                  else if (d2v < secondD2) { secondD2 = d2v; }
                }
              }
            }

            if (!needExact) {
              if (bestJ < 0) {
                bgCopy = candCopies[0];
              } else if (secondD2 == kInf) {
                bgCopy = candCopies[bestJ];
                const double bestD = std::sqrt(bestD2);
                const double ebMax = 2.0 * ((double)maxErrA * tAbsMax + (double)maxErrB) +
                                     1e-9 * (predAllMaxAbs[pi2] + tAbsMax + bestD + 1.0);
                if (!std::isfinite(bestD) || !std::isfinite(ebMax)) {
                  needExact = true;
                } else if (entAsyms[bgCopy] < 0) {
                  bgCopy = candCopies[0];
                } else {
                  const double lb = bestD - ebMax - 1e-12 * (bestD + 1.0);
                  if (std::isfinite(lb) && lb > 0.0) bgLb = lb;
                }
              } else {
                const double bestD = std::sqrt(bestD2);
                const double secondD = std::sqrt(secondD2);
                const double ebMax = 2.0 * ((double)maxErrA * tAbsMax + (double)maxErrB) +
                                     1e-9 * (predAllMaxAbs[pi2] + tAbsMax + secondD + 1.0);
                if (std::isfinite(bestD) && std::isfinite(secondD) && std::isfinite(ebMax) &&
                    (secondD - bestD > 2.0 * ebMax)) {
                  bgCopy = candCopies[bestJ];
                  if (entAsyms[bgCopy] < 0) {
                    bgCopy = candCopies[0];
                  } else {
                    const double lb = bestD - ebMax - 1e-12 * (bestD + 1.0);
                    if (std::isfinite(lb) && lb > 0.0) bgLb = lb;
                  }
                } else {
                  needExact = true;
                }
              }
            }

            if (needExact) {
              // Exact 0-ULP evaluation on ties, near-ties, or non-finite/huge coordinates.
              double bestErr = kInf;
              int bgAsym = -1;
              int bgIdx = -1;
              const auto& mts = predMols[pi2].molToks;
              const auto& pdC = predMols[pi2].centres;
              const size_t nMts = mts.size();
              for (size_t j = 0; j < nc; ++j) {
                const int cIdx = candCopies[j];
                initPair(pi2, cIdx);
                const PairMeta& pm = pairMeta[pOff + (uint32_t)cIdx];
                if (pm.resolvedCount == 0) continue;
                const int g = entAsyms[cIdx];
                const int gi = entGis[cIdx];
                double gc0 = 0, gc1 = 0, gc2 = 0, pc0 = 0, pc1 = 0, pc2 = 0;
                int c = 0;
                for (size_t i = 0; i < nMts; ++i) {
                  const int enc = lookupLabelEnc(gi, g, mts[i]);
                  if (enc >= 0) {
                    const size_t slot = (size_t)pCentrePtr[enc];
                    const double px = pxtPtr0[slot * 3 + 0];
                    const double py = pxtPtr0[slot * 3 + 1];
                    const double pz = pxtPtr0[slot * 3 + 2];
                    gc0 += ((t0 + r00 * px) + r01 * py) + r02 * pz;
                    gc1 += ((t1 + r10 * px) + r11 * py) + r12 * pz;
                    gc2 += ((t2 + r20 * px) + r21 * py) + r22 * pz;
                    pc0 += pdC[i][0]; pc1 += pdC[i][1]; pc2 += pdC[i][2];
                    ++c;
                  }
                }
                if (c == 0) continue;
                const double v0 = gc0 / c - pc0 / c;
                const double v1 = gc1 / c - pc1 / c;
                const double v2 = gc2 / c - pc2 / c;
                const double delta = std::sqrt((v0 * v0 + v1 * v1) + v2 * v2);
                if (delta < bestErr) { bestErr = delta; bgAsym = g; bgIdx = cIdx; }
              }
              bgCopy = (bgAsym < 0) ? candCopies[0] : bgIdx;
            }
          }

          const int bg = entAsyms[bgCopy];
          const int bgi = entGis[bgCopy];
          matchedTruth[pi2] = bg;
          matchedCopy[pi2] = bgCopy;
          matchedCentLb[pi2] = bgLb;
          isFree[bgi] = 0;
          copyUsedInf[bgi] = kInf;
          ++matchedCount;
          if (hasB) {
            const int nbg = labelBondNode[bgi];
            if (na2 >= 0) {
              mTo[na2] = (nbg >= 0) ? nbg : -2;
              for (const auto& [nb, _] : bonds.nbrs[na2]) {
                if (nb != na2) ++predNbrMatched[nb];
              }
            }
            if (nbg >= 0) {
              mFrom[nbg] = (na2 >= 0) ? na2 : -2;
              for (const auto& [nh, _] : bonds.nbrs[nbg]) {
                if (nh != nbg) {
                  ++truthNbrMatched[nh];
                  const int nhGi = bondNodeToLabelGi[nh];
                  if (nhGi >= 0) copyUsedInf[nhGi] = kInf;
                }
              }
            }
          }
        }

        if (matchedCount != numPredMols || (hasB && !bonds.preservesFast(predAsyms, matchedTruth, presTo, presFrom, presTodo))) continue;

        bool tokensCovered = true;
        for (int pi = 0; pi < numPredMols && tokensCovered; ++pi) {
          if (!isPairCovered(pi, matchedCopy[pi])) tokensCovered = false;
        }
        if (!tokensCovered) continue;

        // Check if Jensen centroid lower bound already proves this anchor cannot beat bestRmsd.
        bool anyExactOnly = !tValid;
        double lbSum = 0.0;
        for (int pi2 = 0; pi2 < numPredMols; ++pi2) {
          const int cIdx = matchedCopy[pi2];
          initPair(pi2, cIdx);
          const PairMeta& pm = pairMeta[pairOff[pi2] + (uint32_t)cIdx];
          if (pm.exactOnly) anyExactOnly = true;
          lbSum += matchedCentLb[pi2];
        }
        const bool canPrune = have && !anyExactOnly && std::isfinite(bestRmsd) && bestRmsd < 1e140;
        const double pruneLimit = canPrune ? (bestRmsd * (double)numPredMols * (1.0 + 1e-12) + 1e-15)
                                           : std::numeric_limits<double>::infinity();
        if (canPrune && lbSum > pruneLimit) continue;

        // Accumulate total in exact ascending predicted asym order.
        double total = 0;
        bool pruned = false;
        for (int pi2 = 0; pi2 < numPredMols; ++pi2) {
          const int cIdx = matchedCopy[pi2];
          const PairMeta& pm = pairMeta[pairOff[pi2] + (uint32_t)cIdx];
          if (pm.resolvedCount > 0) {
            const int e2 = predMols[pi2].ent;
            const int g = labelEntAsyms[e2][cIdx];
            const int gi = labelEntGi[e2][cIdx];
            const auto& mts = predMols[pi2].molToks;
            const auto& pdC = predMols[pi2].centres;
            double s = 0;
            int c = 0;
            for (size_t i = 0; i < mts.size(); ++i) {
              const int enc = lookupLabelEnc(gi, g, mts[i]);
              if (enc >= 0) {
                const size_t slot = (size_t)pCentrePtr[enc];
                const double gx = pxtPtr0[slot * 3 + 0];
                const double gy = pxtPtr0[slot * 3 + 1];
                const double gz = pxtPtr0[slot * 3 + 2];
                const double ax = ((t0 + r00 * gx) + r01 * gy) + r02 * gz;
                const double ay = ((t1 + r10 * gx) + r11 * gy) + r12 * gz;
                const double az = ((t2 + r20 * gx) + r21 * gy) + r22 * gz;
                const double dx = pdC[i][0] - ax, dy = pdC[i][1] - ay, dz = pdC[i][2] - az;
                s += (dx * dx + dy * dy) + dz * dz;
                ++c;
              }
            }
            if (c > 0) total += std::sqrt(s / c);
          }
          if (canPrune && total > pruneLimit) { pruned = true; break; }
        }
        if (pruned) continue;
        total /= (double)numPredMols;
        if (total < bestRmsd) {
          bestRmsd = total;
          bestTruth = matchedTruth;
          have = true;
        }
      }
      if (!have) throw std::runtime_error("no candidate");
      bestIsIdentity = true;
      for (int pi = 0; pi < numPredMols; ++pi) {
        if (bestTruth[pi] != predAsyms[pi]) { bestIsIdentity = false; break; }
      }
    } catch (const std::exception&) {
      R.failed = true;
      for (int pi = 0; pi < numPredMols; ++pi) bestTruth[pi] = predAsyms[pi];
      bestIsIdentity = true;
    }
  }

  // Fast table predAsym -> matched truth asym + per-crop-token matched truth token (O(m) instead of O(A)).
  detail::FlatKeyTable bestMapTab;
  bestMapTab.init((size_t)numPredMols);
  for (int pi = 0; pi < numPredMols; ++pi) bestMapTab.putOverwrite(detail::packPairKey(predAsyms[pi], 0), bestTruth[pi]);

  std::vector<int> tokMatched((size_t)m);
  for (int k = 0; k < m; ++k) {
    const int t = keep[k];
    int u = t;
    if (!bestIsIdentity) {
      int ga = P.asym[t];
      if (!bestMapTab.find(detail::packPairKey(P.asym[t], 0), ga)) throw std::out_of_range("best");
      if (ga != P.asym[t]) {
        u = labelTokTab.get(detail::packPairKey(ga, P.molTok[t]));
        if (u < 0) throw std::out_of_range("labelTok");
      }
    }
    tokMatched[k] = u;
  }

  // ---- the crop's atoms in the matched copies (single pass over k, s; zero per-atom hash lookups)
  const auto& chainKey = P.keyAsym.size() == (size_t)P.n ? P.keyAsym : P.asym;
  auto component = [&](int t) { return std::make_pair(chainKey[t], P.ri[t]); };

  struct Atom { int k, s; };
  const size_t maxA = D > 0 ? (size_t)m * (size_t)D : 0;
  std::unique_ptr<Atom[]> atoms(maxA ? new Atom[maxA] : nullptr);
  std::unique_ptr<V3[]> pd(maxA ? new V3[maxA] : nullptr);
  std::unique_ptr<V3[]> xt(maxA ? new V3[maxA] : nullptr);
  std::unique_ptr<double[]> gm(maxA ? new double[maxA] : nullptr);
  std::unique_ptr<V3[]> xu(!bestIsIdentity && maxA ? new V3[maxA] : nullptr);
  std::unique_ptr<double[]> gu(!bestIsIdentity && maxA ? new double[maxA] : nullptr);
  std::vector<std::pair<size_t, size_t>> res;
  if (!P.perms.empty() && maxA > 0) res.reserve((size_t)m);

  const std::string* namePtr = P.name.data();
  const double* pxtPtr = P.xt.data();
  const double* pgmPtr = P.gm.data();
  const double* xpPtr = xp.data();
  Atom* atomW = atoms.get();
  V3* pdW = pd.get();
  V3* xtW = xt.get();
  double* gmW = gm.get();
  V3* xuW = xu.get();
  double* guW = gu.get();
  size_t A = 0;
  std::pair<int, int> prevComp = {0, 0};
  const bool trackRes = !P.perms.empty();
  for (int k = 0; k < m; ++k) {
    const int t = keep[k];
    const int u = tokMatched[k];
    const size_t tBase = (size_t)t * D;
    const size_t uBase = (size_t)u * D;
    const size_t kBase = (size_t)k * D;
    const size_t aStart = A;
    if (bestIsIdentity) {
      for (int s = 0; s < D; ++s) {
        if (namePtr[tBase + s].empty()) continue;
        atomW[A] = {k, s};
        const size_t pIdx = (kBase + s) * 3;
        pdW[A] = {xpPtr[pIdx], xpPtr[pIdx + 1], xpPtr[pIdx + 2]};
        const size_t uSlot = uBase + s;
        xtW[A] = {pxtPtr[uSlot * 3], pxtPtr[uSlot * 3 + 1], pxtPtr[uSlot * 3 + 2]};
        gmW[A] = pgmPtr[uSlot];
        ++A;
      }
    } else {
      for (int s = 0; s < D; ++s) {
        if (namePtr[tBase + s].empty()) continue;
        atomW[A] = {k, s};
        const size_t pIdx = (kBase + s) * 3;
        pdW[A] = {xpPtr[pIdx], xpPtr[pIdx + 1], xpPtr[pIdx + 2]};
        const size_t uSlot = uBase + s;
        xtW[A] = {pxtPtr[uSlot * 3], pxtPtr[uSlot * 3 + 1], pxtPtr[uSlot * 3 + 2]};
        gmW[A] = pgmPtr[uSlot];
        const size_t tSlot = tBase + s;
        xuW[A] = {pxtPtr[tSlot * 3], pxtPtr[tSlot * 3 + 1], pxtPtr[tSlot * 3 + 2]};
        guW[A] = pgmPtr[tSlot];
        ++A;
      }
    }
    if (trackRes && A > aStart) {
      const auto comp = component(t);
      if (res.empty() || comp != prevComp) {
        res.push_back({aStart, A});
        prevComp = comp;
      } else {
        res.back().second = A;
      }
    }
  }

  bool haveCachedRigid = false;
  Rigid cachedRigid;
  if (!bestIsIdentity) {
    Rigid rPerm, rUnperm;
    R.permutedRmsd = alignedRmsdPtr(pdW, xtW, gmW, A, 1e-8, rPerm);
    R.unpermutedRmsd = alignedRmsdPtr(pdW, xuW, guW, A, 1e-8, rUnperm);
    if (!(R.unpermutedRmsd - R.permutedRmsd >= 1e-12)) {
      R.reverted = true;
      for (int pi = 0; pi < numPredMols; ++pi) bestTruth[pi] = predAsyms[pi];
      for (int k = 0; k < m; ++k) tokMatched[k] = keep[k];
      xt = std::move(xu);
      gm = std::move(gu);
      xtW = xt.get();
      gmW = gm.get();
      cachedRigid = rUnperm;
      haveCachedRigid = true;
    } else {
      R.permuted = true;
      cachedRigid = rPerm;
      haveCachedRigid = true;
    }
  }
  for (int pi = 0; pi < numPredMols; ++pi) R.match.emplace_hint(R.match.end(), predAsyms[pi], bestTruth[pi]);

  // ---- the atoms (AtomPermutation): residues by reference space, in the crop's order
  // The featuriser can move a residue to another chain. Truth atoms and perms.txt use its original chain.
  struct SymSpan { size_t lo, hi, permOff, nNonIdPerms; };  // identity is implicit (q == 0)
  std::vector<SymSpan> syms;
  std::vector<int> permPool;
  if (!P.perms.empty() && A > 0) {

    struct NameSlot { std::string_view name; int slot; };
    struct BaseSeen { std::string_view name; size_t seenRow; int basePos; };
    std::vector<NameSlot> idxVec;
    std::vector<BaseSeen> seenVec;
    std::vector<int> baseToSlot;
    std::vector<int> rowPerm;
    std::vector<int> candPermsFlat;
    std::vector<int> permOrder;
    std::vector<char> hit;
    std::string_view smallNames[32];
    uint64_t smallPack[32];
    uint64_t basePack[16];
    std::string_view baseViews[16];

    auto pitCursor = P.perms.end();
    auto findPerms = [&](const std::pair<int, int>& key) -> decltype(P.perms.end()) {
      if (pitCursor != P.perms.end()) {
        if (pitCursor->first == key) return pitCursor;
        if (pitCursor->first < key) {
          auto nxt = std::next(pitCursor);
          if (nxt == P.perms.end()) { pitCursor = nxt; return pitCursor; }
          if (nxt->first == key) { pitCursor = nxt; return pitCursor; }
          if (nxt->first > key) return P.perms.end();
          auto nxt2 = std::next(nxt);
          if (nxt2 == P.perms.end()) { pitCursor = nxt2; return pitCursor; }
          if (nxt2->first == key) { pitCursor = nxt2; return pitCursor; }
          if (nxt2->first > key) { pitCursor = nxt; return P.perms.end(); }
        } else {
          if (pitCursor == P.perms.begin()) return P.perms.end();
          auto prv = std::prev(pitCursor);
          if (prv->first < key) return P.perms.end();
        }
      }
      pitCursor = P.perms.lower_bound(key);
      return (pitCursor != P.perms.end() && pitCursor->first == key) ? pitCursor : P.perms.end();
    };

    for (auto [lo, hi] : res) {
      const int n = (int)(hi - lo);
      int resolved = 0;
      for (size_t i = lo; i < hi; ++i) resolved += gmW[i] > 0;
      if (resolved < 3) continue;
      const int t0 = tokMatched[atomW[lo].k];
      auto pit = findPerms(component(t0));
      if (pit == P.perms.end() || pit->second.size() <= 1) continue;

      const auto& rows = pit->second;
      const auto& base = rows[0];
      const size_t B = base.size();
      const bool smallPath = (n <= 32 && B <= 16);

      bool baseUnique = true;
      bool allPack8 = smallPath;
      baseToSlot.resize(B);

      if (smallPath) {
        for (int i = 0; i < n; ++i) {
          const Atom& at = atomW[lo + (size_t)i];
          const std::string_view sv = namePtr[(size_t)keep[at.k] * D + at.s];
          smallNames[i] = sv;
          if (sv.size() <= 8) smallPack[i] = detail::packSmallName8(sv);
          else allPack8 = false;
        }
        for (size_t q = 0; q < B; ++q) {
          const std::string_view bq = base[q];
          baseViews[q] = bq;
          if (bq.size() <= 8) basePack[q] = detail::packSmallName8(bq);
          else allPack8 = false;
        }
        if (allPack8) {
          for (size_t q = 0; q < B && baseUnique; ++q) {
            const uint64_t pq = basePack[q];
            const size_t lq = baseViews[q].size();
            for (size_t r = 0; r < q; ++r) {
              if (basePack[r] == pq && baseViews[r].size() == lq) { baseUnique = false; break; }
            }
          }
          if (baseUnique) {
            for (size_t q = 0; q < B; ++q) {
              const uint64_t pq = basePack[q];
              const size_t lq = baseViews[q].size();
              int slot = -1;
              for (int i = n; i-- > 0;) {
                if (smallPack[i] == pq && smallNames[i].size() == lq) { slot = i; break; }
              }
              baseToSlot[q] = slot;
            }
          }
        } else {
          for (size_t q = 0; q < B && baseUnique; ++q) {
            const std::string_view bq = baseViews[q];
            for (size_t r = 0; r < q; ++r) {
              if (baseViews[r] == bq) { baseUnique = false; break; }
            }
          }
          if (baseUnique) {
            for (size_t q = 0; q < B; ++q) {
              const std::string_view bq = baseViews[q];
              int slot = -1;
              for (int i = n; i-- > 0;) {
                if (smallNames[i] == bq) { slot = i; break; }
              }
              baseToSlot[q] = slot;
            }
          }
        }
      } else {
        idxVec.clear();
        idxVec.reserve((size_t)n);
        for (int i = 0; i < n; ++i) {
          const Atom& at = atomW[lo + (size_t)i];
          idxVec.push_back({namePtr[(size_t)keep[at.k] * D + at.s], i});
        }
        std::stable_sort(idxVec.begin(), idxVec.end(), [](const NameSlot& x, const NameSlot& y) {
          return x.name < y.name;
        });
        size_t idxWrite = 0;
        for (size_t i = 0; i < idxVec.size(); ++i) {
          if (idxWrite > 0 && idxVec[idxWrite - 1].name == idxVec[i].name) idxVec[idxWrite - 1].slot = idxVec[i].slot;
          else idxVec[idxWrite++] = idxVec[i];
        }
        idxVec.resize(idxWrite);

        auto findIdx = [&](std::string_view nm) -> int {
          auto it = std::lower_bound(idxVec.begin(), idxVec.end(), nm, [](const NameSlot& x, std::string_view v) {
            return x.name < v;
          });
          return (it != idxVec.end() && it->name == nm) ? it->slot : -1;
        };

        seenVec.clear();
        seenVec.reserve(B);
        for (size_t q = 0; q < B; ++q) seenVec.push_back({base[q], 0, (int)q});
        std::sort(seenVec.begin(), seenVec.end(), [](const BaseSeen& x, const BaseSeen& y) {
          return x.name < y.name;
        });
        for (size_t i = 1; i < B; ++i) {
          if (seenVec[i].name == seenVec[i - 1].name) { baseUnique = false; break; }
        }
        if (baseUnique) {
          for (size_t q = 0; q < B; ++q) baseToSlot[q] = findIdx(base[q]);
        }
      }

      if (!baseUnique) continue;

      candPermsFlat.clear();
      int nCand = 0;
      rowPerm.resize((size_t)n);
      const bool hasBonds = !bonds.pinnedVec.empty();

      for (size_t row = 1; row < rows.size(); ++row) {
        const auto& nm = rows[row];
        if (nm.size() != B) continue;
        for (int i = 0; i < n; ++i) rowPerm[i] = i;
        bool ok = true;
        if (allPack8) {
          uint32_t seenMask = 0;
          for (size_t q = 0; q < B; ++q) {
            const std::string_view nmv = nm[q];
            if (nmv.size() > 8) { ok = false; break; }
            const uint64_t np = detail::packSmallName8(nmv);
            const size_t nl = nmv.size();
            int bi = -1;
            for (size_t r = 0; r < B; ++r) {
              if (basePack[r] == np && baseViews[r].size() == nl) { bi = (int)r; break; }
            }
            if (bi < 0 || (seenMask & (1u << bi))) { ok = false; break; }
            seenMask |= (1u << bi);
            const int aSlot = baseToSlot[q];
            if (aSlot < 0) continue;
            const int bSlot = baseToSlot[bi];
            if (bSlot < 0) { ok = false; break; }
            if (hasBonds && aSlot != bSlot) {
              const Atom& atom = atomW[lo + (size_t)aSlot];
              if (bonds.isPinned(tokMatched[atom.k] * D + atom.s)) { ok = false; break; }
            }
            rowPerm[aSlot] = bSlot;
          }
        } else if (smallPath) {
          uint32_t seenMask = 0;
          for (size_t q = 0; q < B; ++q) {
            const std::string_view nmv = nm[q];
            int bi = -1;
            for (size_t r = 0; r < B; ++r) {
              if (baseViews[r] == nmv) { bi = (int)r; break; }
            }
            if (bi < 0 || (seenMask & (1u << bi))) { ok = false; break; }
            seenMask |= (1u << bi);
            const int aSlot = baseToSlot[q];
            if (aSlot < 0) continue;
            const int bSlot = baseToSlot[bi];
            if (bSlot < 0) { ok = false; break; }
            if (hasBonds && aSlot != bSlot) {
              const Atom& atom = atomW[lo + (size_t)aSlot];
              if (bonds.isPinned(tokMatched[atom.k] * D + atom.s)) { ok = false; break; }
            }
            rowPerm[aSlot] = bSlot;
          }
        } else {
          for (size_t q = 0; q < B; ++q) {
            const std::string_view nmv = nm[q];
            auto tit = std::lower_bound(seenVec.begin(), seenVec.end(), nmv, [](const BaseSeen& x, std::string_view v) {
              return x.name < v;
            });
            if (tit == seenVec.end() || tit->name != nmv || tit->seenRow == row) { ok = false; break; }
            tit->seenRow = row;
            const int aSlot = baseToSlot[q];
            if (aSlot < 0) continue;
            const int bSlot = baseToSlot[tit->basePos];
            if (bSlot < 0) { ok = false; break; }
            if (hasBonds && aSlot != bSlot) {
              const Atom& atom = atomW[lo + (size_t)aSlot];
              if (bonds.isPinned(tokMatched[atom.k] * D + atom.s)) { ok = false; break; }
            }
            rowPerm[aSlot] = bSlot;
          }
        }
        if (!ok) continue;
        if (smallPath) {
          uint32_t hitMask = 0;
          for (int i = 0; i < n; ++i) hitMask |= (1u << rowPerm[i]);
          const uint32_t wantMask = (n == 32) ? ~0u : ((1u << n) - 1u);
          if (hitMask != wantMask) continue;
        } else {
          hit.assign((size_t)n, 0);
          int hitCnt = 0;
          for (int i = 0; i < n; ++i) {
            const int v = rowPerm[i];
            if (!hit[v]) { hit[v] = 1; ++hitCnt; }
          }
          if (hitCnt != n) continue;
        }
        bool movesResolved = false;
        for (int i = 0; i < n; ++i) {
          if (rowPerm[i] != i && gmW[lo + (size_t)i] > 0) { movesResolved = true; break; }
        }
        if (!movesResolved) continue;
        candPermsFlat.insert(candPermsFlat.end(), rowPerm.begin(), rowPerm.end());
        ++nCand;
      }

      if (nCand == 0) continue;
      const size_t permOff = permPool.size();
      if (nCand == 1) {
        permPool.insert(permPool.end(), candPermsFlat.begin(), candPermsFlat.end());
        syms.push_back({lo, hi, permOff, 1});
      } else {
        permOrder.resize((size_t)nCand);
        for (int c = 0; c < nCand; ++c) permOrder[c] = c;
        const int* flatPtr = candPermsFlat.data();
        std::sort(permOrder.begin(), permOrder.end(), [&](int a, int b) {
          const int* pa = flatPtr + (size_t)a * n;
          const int* pb = flatPtr + (size_t)b * n;
          for (int i = 0; i < n; ++i) if (pa[i] != pb[i]) return pa[i] < pb[i];
          return false;
        });
        size_t nUniq = 0;
        int prev = -1;
        for (int idx : permOrder) {
          if (prev >= 0 && std::memcmp(flatPtr + (size_t)prev * n, flatPtr + (size_t)idx * n, (size_t)n * sizeof(int)) == 0) continue;
          permPool.insert(permPool.end(), flatPtr + (size_t)idx * n, flatPtr + (size_t)(idx + 1) * n);
          prev = idx;
          ++nUniq;
        }
        if (nUniq > 0) syms.push_back({lo, hi, permOff, nUniq});
      }
    }
  }

  R.residuesWithSymmetry = (int)syms.size();
  double sw = 0;
  for (size_t i = 0; i < A; ++i) sw += gmW[i];
  if (!syms.empty() && sw >= 3) {
    const Rigid T = haveCachedRigid ? cachedRigid : kabschPtr(pdW, xtW, gmW, A);
    const double r00 = T.R[0][0], r01 = T.R[0][1], r02 = T.R[0][2], t0 = T.t[0];
    const double r10 = T.R[1][0], r11 = T.R[1][1], r12 = T.R[1][2], t1 = T.t[1];
    const double r20 = T.R[2][0], r21 = T.R[2][1], r22 = T.R[2][2], t2 = T.t[2];
    std::vector<V3> tpd;
    std::vector<V3> tmpX;
    std::vector<double> tmpG;
    for (const SymSpan& S : syms) {
      const int n = (int)(S.hi - S.lo);
      tpd.resize((size_t)n);
      for (int i = 0; i < n; ++i) {
        const V3& p = pdW[S.lo + (size_t)i];
        tpd[i] = {((t0 + r00 * p[0]) + r01 * p[1]) + r02 * p[2],
                  ((t1 + r10 * p[0]) + r11 * p[1]) + r12 * p[2],
                  ((t2 + r20 * p[0]) + r21 * p[1]) + r22 * p[2]};
      }
      // q == 0: identity permutation
      double bestR = std::numeric_limits<double>::infinity();
      size_t pick = 0;
      {
        double s = 0, c = 0;
        for (int i = 0; i < n; ++i) {
          const size_t j = S.lo + (size_t)i;
          const double gj = gmW[j];
          if (!(gj > 0)) continue;
          s += d2(tpd[i], xtW[j]) * gj;
          c += gj;
        }
        const double r = std::sqrt(s / c + 1e-8);
        if (r < bestR) { bestR = r; pick = 0; }
      }
      for (size_t q = 0; q < S.nNonIdPerms; ++q) {
        double s = 0, c = 0;
        const int* pq = permPool.data() + S.permOff + q * (size_t)n;
        for (int i = 0; i < n; ++i) {
          const size_t j = S.lo + (size_t)pq[i];
          const double gj = gmW[j];
          if (!(gj > 0)) continue;
          s += d2(tpd[i], xtW[j]) * gj;
          c += gj;
        }
        const double r = std::sqrt(s / c + 1e-8);
        if (r < bestR) { bestR = r; pick = q + 1; }
      }
      if (pick > 0) {
        ++R.residuesPermuted;
        tmpX.assign(xtW + S.lo, xtW + S.hi);
        tmpG.assign(gmW + S.lo, gmW + S.hi);
        const int* pq = permPool.data() + S.permOff + (pick - 1) * (size_t)n;
        for (int i = 0; i < n; ++i) {
          const int src = pq[i];
          xtW[S.lo + (size_t)i] = tmpX[src];
          gmW[S.lo + (size_t)i] = tmpG[src];
        }
      }
    }
  }

  xtOut.assign((size_t)m * D * 3, 0);
  gmOut.assign((size_t)m * D, 0);
  double* xtOutPtr = xtOut.data();
  double* gmOutPtr = gmOut.data();
  for (size_t i = 0; i < A; ++i) {
    const size_t o = (size_t)atomW[i].k * D + atomW[i].s;
    xtOutPtr[o * 3 + 0] = xtW[i][0];
    xtOutPtr[o * 3 + 1] = xtW[i][1];
    xtOutPtr[o * 3 + 2] = xtW[i][2];
    gmOutPtr[o] = gmW[i];
  }

  // ---- the report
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

// the trainer's form: random.choice from the step's generator
inline Report permuteTruth(const of3::PermInput& P, const std::vector<int>& keep, const std::vector<double>& xp,
                           std::vector<double>& xtOut, std::vector<double>& gmOut, std::mt19937_64& gen, bool spatial,
                           std::string* reportText = nullptr) {
  return permuteTruth(P, keep, xp, xtOut, gmOut, [&](int n) { return std::uniform_int_distribution<int>(0, n - 1)(gen); },
                      spatial, reportText);
}

}  // namespace pxperm
