// OpenFold3's training losses (openfold3/core/loss: diffusion.py, distogram.py, confidence.py), on the host in float64:
// each one's value and its gradient - into the atom positions for the diffusion terms (the alignment and every
// target detached, as there), into the logits for the cross entropies. The layout is the trainer's dense one,
// [tokens][dense] slots, and an atom is a slot whose `exists` is set (the batch's predDenseAtomMask).
//
// What each follows, by OpenFold3 function:
//   mse_loss            AF3 eq. 3: the truth weighted-rigid-aligned onto the prediction (Algorithm 28, weights
//                       1 + 5 DNA + 5 RNA + 10 ligand), 1/3 sum w |x - x_gt|^2 over the resolved atoms / their COUNT
//   bond_loss           AF3 eq. 5: every atom pair of a token pair (ligand i, polymer j) the token bonds join, the
//                       squared difference of their distances, a mean over the pairs
//   smooth_lddt_loss    Algorithm 27: atom pairs l != m both resolved, cutoff 30 A where l is a nucleotide's, else 15
//   diffusion_loss      (t^2 + sd^2) / (t sd)^2 (w_mse mse + w_bond bond) + w_lddt smooth_lddt
//   distogram           64 bins over [2, 22] by nearest centre, representative atoms (CB, CA for glycine, C4 for a
//                       purine, C2 a pyrimidine, an atomised token's own atom), every pair of resolved ones
//   all_atom_plddt_loss each resolved atom's LDDT against the resolved CA / C1' of standard polymer tokens, l != m,
//                       cutoff by m's type (15 protein, 30 nucleotide); an atom with none reads 0; 50 bins on [0, 1]
//   pde_loss            |d - d_gt| of the representative atoms, pairs both resolved in the truth, 64 bins on [0, 32]
//   pae_loss            Algorithm 30 over the token frames (N CA C; C3' C1' C4'; an atomised token's two nearest
//                       same-chain atoms, the angle between 25 and 155 degrees), valid in both structures
//   experimentally_resolved  2 bins a slot, the truth's resolved flag, every existing atom
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace of3 {

constexpr double EPS = 1e-8;
// a count OpenFold3 sums in float32 (`torch.sum(mask, dtype=torch.float32) + eps`): there the eps is below the
// count's precision and vanishes - the bond loss over one bonded pair shows it at 1e-8
inline double den32(double count) { return (double)((float)count + 1e-8f); }
constexpr int LOSS_THREADS = 16;

// Keep the original part boundaries even if the host cannot start all helpers.
// A part may add directly to gradients, so never re-run a started part.
template <class F>
inline void runLossParts(int count, const F& fn) {
  if (count <= 1) { fn(0); return; }
  std::vector<std::exception_ptr> errors((size_t)count);
  std::vector<std::thread> th;
  th.reserve((size_t)(count - 1));
  auto run = [&](int t) noexcept {
    try { fn(t); }
    catch (...) { errors[(size_t)t] = std::current_exception(); }
  };
  int next = 1;
  for (; next < count; ++next) {
    // The catch covers thread construction only. Work errors propagate below.
    try { th.emplace_back(run, next); }
    catch (...) { break; }
  }
  run(0);
  for (; next < count; ++next) run(next);
  for (auto& h : th) h.join();
  for (const auto& e : errors) if (e) std::rethrow_exception(e);
}

// For disjoint writes with no per-part reduction, cap the team at hardware concurrency.
template <class F>
inline void parallelLossRows(size_t n, const F& fn) {
  const size_t hw = (size_t)std::max(1u, std::thread::hardware_concurrency());
  const int T = (int)std::min<size_t>(LOSS_THREADS, std::min(hw, std::max<size_t>(n, 1)));
  runLossParts(T, [&](int t) { fn(n * (size_t)t / T, n * (size_t)(t + 1) / T); });
}

// Fixed contiguous parts and reduction order keep the sum independent of the machine.
inline double rowsInParallel(size_t n, const std::function<double(size_t, size_t)>& f) {
  const int T = (int)std::min<size_t>(LOSS_THREADS, std::max<size_t>(n, 1));
  const size_t hw = (size_t)std::max(1u, std::thread::hardware_concurrency());
  const int W = (int)std::min<size_t>(T, hw);
  std::vector<double> part((size_t)T, 0.0);
  auto runWorker = [&](int w) {
    for (int t = w; t < T; t += W) {
      part[(size_t)t] = f(n * (size_t)t / (size_t)T, n * (size_t)(t + 1) / (size_t)T);
    }
  };
  runLossParts(W, runWorker);
  double sum = 0;
  for (double v : part) sum += v;
  return sum;
}

namespace detail {

static constexpr uint32_t packLit4(const char* s) noexcept {
  uint32_t u = 0;
  for (int q = 0; q < 4 && s[q] != '\0'; ++q) u |= (uint32_t)(uint8_t)s[q] << (q * 8);
  return u;
}

static inline uint32_t packSlotName4(const int* names4, int& lenOut) noexcept {
  uint32_t u = 0;
  int len = 0;
  for (int q = 0; q < 4; ++q) {
    const int ch = names4[q];
    if (ch > 0) {
      u |= (uint32_t)(uint8_t)(char)(ch + 32) << (len * 8);
      ++len;
    }
  }
  lenOut = len;
  return u;
}

static inline void evalLddt4(double del, double& eOut, double& deOut) noexcept {
  double e = 0.0, de = 0.0;
  for (double c : {0.5, 1.0, 2.0, 4.0}) {
    const double s = 1.0 / (1.0 + std::exp(-(c - del)));
    e += s / 4.0;
    de -= s * (1.0 - s) / 4.0;
  }
  eOut = e;
  deOut = de;
}

static inline uint64_t hashVoxel(int64_t x, int64_t y, int64_t z) noexcept {
  uint64_t h = (uint64_t)x * 0x9e3779b97f4a7c15ull;
  h ^= (uint64_t)y * 0xbf58476d1ce4e5b9ull;
  h ^= (uint64_t)z * 0x94d049bb133111ebull;
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ull;
  h ^= h >> 27;
  return h;
}

struct FlatIntMap {
  std::vector<uint64_t> slots;
  size_t mask = 0;

  static inline uint64_t mix32(uint32_t x) noexcept {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
  }

  void init(size_t expected) {
    size_t cap = 16;
    while (cap < expected * 2 + 8) cap <<= 1;
    slots.assign(cap, 0ull);
    mask = cap - 1;
  }

  inline int find(int key) const noexcept {
    if (slots.empty()) return -1;
    const uint32_t uk = (uint32_t)key;
    size_t pos = (size_t)mix32(uk) & mask;
    while (true) {
      const uint64_t s = slots[pos];
      if (s == 0ull) return -1;
      if ((uint32_t)(s >> 32) == uk) return (int)((uint32_t)s - 1u);
      pos = (pos + 1) & mask;
    }
  }

  inline int findOrInsert(int key, int newVal, bool& inserted) noexcept {
    const uint32_t uk = (uint32_t)key;
    size_t pos = (size_t)mix32(uk) & mask;
    while (true) {
      const uint64_t s = slots[pos];
      if (s == 0ull) {
        slots[pos] = ((uint64_t)uk << 32) | (uint64_t)(uint32_t)(newVal + 1);
        inserted = true;
        return newVal;
      }
      if ((uint32_t)(s >> 32) == uk) {
        inserted = false;
        return (int)((uint32_t)s - 1u);
      }
      pos = (pos + 1) & mask;
    }
  }
};

template <class F>
inline void parallelChunks(size_t n, int& outT, const F& fn) {
  const size_t hw = (size_t)std::max(1u, std::thread::hardware_concurrency());
  const int T = (int)std::min<size_t>((size_t)LOSS_THREADS, std::min(hw, std::max<size_t>(n, 1)));
  outT = T;
  runLossParts(T, [&](int t) {
    fn(t, n * (size_t)t / (size_t)T, n * (size_t)(t + 1) / (size_t)T);
  });
}

struct FrameBasis {
  double e1[3], e2[3], e3[3], o[3];

  static inline FrameBasis make(const std::vector<double>& x, const std::array<int, 3>& f) noexcept {
    FrameBasis B{};
    double w1[3], w2[3], n1 = EPS, n2 = EPS;
    for (int p = 0; p < 3; ++p) {
      B.o[p] = x[(size_t)f[1] * 3 + (size_t)p];
      w1[p] = x[(size_t)f[0] * 3 + (size_t)p] - B.o[p];
      w2[p] = x[(size_t)f[2] * 3 + (size_t)p] - B.o[p];
      n1 += w1[p] * w1[p];
      n2 += w2[p] * w2[p];
    }
    n1 = std::sqrt(n1);
    n2 = std::sqrt(n2);
    double a = EPS, b = EPS;
    for (int p = 0; p < 3; ++p) {
      w1[p] /= n1;
      w2[p] /= n2;
      B.e1[p] = w1[p] + w2[p];
      B.e2[p] = w2[p] - w1[p];
      a += B.e1[p] * B.e1[p];
      b += B.e2[p] * B.e2[p];
    }
    a = std::sqrt(a);
    b = std::sqrt(b);
    for (int p = 0; p < 3; ++p) {
      B.e1[p] /= a;
      B.e2[p] /= b;
    }
    B.e3[0] = B.e1[1] * B.e2[2] - B.e1[2] * B.e2[1];
    B.e3[1] = B.e1[2] * B.e2[0] - B.e1[0] * B.e2[2];
    B.e3[2] = B.e1[0] * B.e2[1] - B.e1[1] * B.e2[0];
    return B;
  }

  inline void apply(const double* pt, double out[3]) const noexcept {
    const double d0 = pt[0] - o[0], d1 = pt[1] - o[1], d2 = pt[2] - o[2];
    out[0] = e1[0] * d0 + e1[1] * d1 + e1[2] * d2;
    out[1] = e2[0] * d0 + e2[1] * d1 + e2[2] * d2;
    out[2] = e3[0] * d0 + e3[1] * d1 + e3[2] * d2;
  }
};

}  // namespace detail

struct Layout {
  int n = 0, dense = 0;
  std::vector<char> exists;                         // [n * dense]
  std::vector<char> protein, dna, rna, ligand, atomized;   // [n]
  std::vector<int> asym;                            // [n]
  std::vector<int> rep, lddtRep;                    // [n]: the representative and the LDDT reference slot, -1 none
  std::vector<std::array<int, 3>> frame;            // [n]: a polymer token's (a, b, c) slots; atomised: chosen per structure
  std::vector<int> start;                           // [n]: an atomised token's atom (its first existing slot)
  std::vector<double> bondTok;                      // [n * n]: the token bonds (token_bonds), 0/1; empty without any
  std::vector<int> headRows;                        // [n * dense]: a slot's row of the pLDDT and resolved logits; empty: its own
  size_t headRow(size_t i) const { return headRows.empty() ? i : headRows[i]; }
  size_t atoms() const { return n > 0 && dense > 0 ? (size_t)n * (size_t)dense : 0; }
  bool nucleotide(int t) const { return dna[t] || rna[t]; }
};

// the layout from the batch's per-slot atom names (four chars each, 32 subtracted, 0 for none) and its token types
inline Layout makeLayout(int n, int dense, const float* exists, const int* names, const int* isDna, const int* isRna,
                         const int* isLigand, const int* isModified, const int* asym, const float* bonds) {
  Layout L; L.n = n; L.dense = dense;
  if (n <= 0 || dense <= 0) return L;
  L.exists.assign((size_t)n * (size_t)dense, 0);
  for (size_t i = 0; i < L.exists.size(); ++i) L.exists[i] = exists[i] > 0;
  L.protein.assign((size_t)n, 0); L.dna.assign((size_t)n, 0); L.rna.assign((size_t)n, 0);
  L.ligand.assign((size_t)n, 0); L.atomized.assign((size_t)n, 0);
  L.asym.assign(asym, asym + n); L.rep.assign((size_t)n, -1); L.lddtRep.assign((size_t)n, -1); L.start.assign((size_t)n, -1);
  L.frame.assign((size_t)n, {-1, -1, -1});
  // (only with bonds to hold: n x n doubles is 580 MB at 8,500 tokens, ~300 ms of page faults for a layout whose
  // reader only wants the per-token fields)
  if (bonds) {
    L.bondTok.assign((size_t)n * (size_t)n, 0);
    for (size_t i = 0; i < (size_t)n * (size_t)n; ++i) L.bondTok[i] = bonds[i] > 0;
  }

  constexpr uint32_t kN   = detail::packLit4("N");
  constexpr uint32_t kCA  = detail::packLit4("CA");
  constexpr uint32_t kC   = detail::packLit4("C");
  constexpr uint32_t kCB  = detail::packLit4("CB");
  constexpr uint32_t kN9  = detail::packLit4("N9");
  constexpr uint32_t kC4  = detail::packLit4("C4");
  constexpr uint32_t kC2  = detail::packLit4("C2");
  constexpr uint32_t kC1p = detail::packLit4("C1'");
  constexpr uint32_t kC3p = detail::packLit4("C3'");
  constexpr uint32_t kC4p = detail::packLit4("C4'");

  for (int t = 0; t < n; ++t) {
    L.dna[t] = isDna && isDna[t] > 0; L.rna[t] = isRna && isRna[t] > 0; L.ligand[t] = isLigand && isLigand[t] > 0;
    L.protein[t] = !L.dna[t] && !L.rna[t] && !L.ligand[t];
    // an atomised token: a ligand's atom or a modified residue's (one atom a token)
    int count = 0;
    int nn = -1, ca = -1, cc = -1, cb = -1;
    int n9 = -1, c4 = -1, c2 = -1, c1p = -1, c3p = -1, c4p = -1;
    for (int k = 0; k < dense; ++k) {
      const size_t i = (size_t)t * (size_t)dense + (size_t)k;
      if (!L.exists[i]) continue;
      if (L.start[t] < 0) L.start[t] = (int)i;
      ++count;
      int len = 0;
      const uint32_t u = detail::packSlotName4(names + i * 4, len);
      if (len == 4) continue;
      if (L.protein[t]) {
        if (cb < 0 && u == kCB) cb = (int)i;
        if (ca < 0 && u == kCA) ca = (int)i;
        if (nn < 0 && u == kN) nn = (int)i;
        if (cc < 0 && u == kC) cc = (int)i;
      } else if (!L.ligand[t]) {
        if (n9 < 0 && u == kN9) n9 = (int)i;
        if (c4 < 0 && u == kC4) c4 = (int)i;
        if (c2 < 0 && u == kC2) c2 = (int)i;
        if (c1p < 0 && u == kC1p) c1p = (int)i;
        if (c3p < 0 && u == kC3p) c3p = (int)i;
        if (c4p < 0 && u == kC4p) c4p = (int)i;
      }
    }
    L.atomized[t] = L.ligand[t] || (isModified && isModified[t] > 0) || count == 1;
    if (L.atomized[t]) { L.rep[t] = L.start[t]; continue; }
    if (L.protein[t]) {
      L.rep[t] = cb >= 0 ? cb : ca;            // (glycine: CA)
      L.lddtRep[t] = ca;
      L.frame[t] = {nn, ca, cc};
    } else {
      const bool purine = n9 >= 0;
      L.rep[t] = purine ? c4 : c2;
      L.lddtRep[t] = c1p;
      L.frame[t] = {c3p, c1p, c4p};
    }
  }
  return L;
}

inline bool finiteXYZ(const std::vector<double>& xyz, int atom) {
  if (atom < 0 || (size_t)atom >= xyz.size() / 3) return false;
  const size_t i = (size_t)atom * 3;
  return std::isfinite(xyz[i]) && std::isfinite(xyz[i + 1]) && std::isfinite(xyz[i + 2]);
}

inline double dist(const std::vector<double>& x, size_t a, size_t b) {
  double d2 = 0; for (int p = 0; p < 3; ++p) { double e = x[a * 3 + p] - x[b * 3 + p]; d2 += e * e; } return std::sqrt(EPS + d2);
}
// Match dist()'s rolled 3-term sum so -O2 -mfma and -O3 -march=native agree bit-for-bit with dist().
inline double distSq3(double e0, double e1, double e2) {
  const double e[3] = {e0, e1, e2};
  double d2 = 0;
  for (int p = 0; p < 3; ++p) d2 += e[p] * e[p];
  return d2;
}

// Algorithm 28: the rotation R and translation t that map `a` onto `b` (weights w), by Horn's quaternion method
inline void weightedAlign(const std::vector<double>& a, const std::vector<double>& b, const std::vector<double>& w,
                          double R[3][3], double t[3]) {
  double ca[3] = {0, 0, 0}, cb[3] = {0, 0, 0}, sw = 0;
  const size_t n = w.size();
  for (size_t i = 0; i < n; ++i) {
    if (!(w[i] > 0) || !finiteXYZ(a, (int)i) || !finiteXYZ(b, (int)i)) continue;
    sw += w[i]; for (int c = 0; c < 3; ++c) { ca[c] += w[i] * a[i * 3 + c]; cb[c] += w[i] * b[i * 3 + c]; }
  }
  for (int c = 0; c < 3; ++c) { ca[c] /= sw + EPS; cb[c] /= sw + EPS; }
  double S[3][3] = {{0}};
  for (size_t i = 0; i < n; ++i) {
    if (!(w[i] > 0) || !finiteXYZ(a, (int)i) || !finiteXYZ(b, (int)i)) continue;
    for (int p = 0; p < 3; ++p) for (int q = 0; q < 3; ++q) S[p][q] += w[i] * (a[i * 3 + p] - ca[p]) * (b[i * 3 + q] - cb[q]);
  }
  const double N[4][4] = {{S[0][0] + S[1][1] + S[2][2], S[1][2] - S[2][1], S[2][0] - S[0][2], S[0][1] - S[1][0]},
                          {S[1][2] - S[2][1], S[0][0] - S[1][1] - S[2][2], S[0][1] + S[1][0], S[2][0] + S[0][2]},
                          {S[2][0] - S[0][2], S[0][1] + S[1][0], -S[0][0] + S[1][1] - S[2][2], S[1][2] + S[2][1]},
                          {S[0][1] - S[1][0], S[2][0] + S[0][2], S[1][2] + S[2][1], -S[0][0] - S[1][1] + S[2][2]}};
  // the largest eigenvector of N (Jacobi)
  double A[4][4], V[4][4];
  for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) { A[i][j] = N[i][j]; V[i][j] = i == j; }
  for (int sweep = 0; sweep < 60; ++sweep) {
    double off = 0; for (int i = 0; i < 4; ++i) for (int j = i + 1; j < 4; ++j) off += A[i][j] * A[i][j];
    if (off < 1e-30) break;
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
  for (int p = 0; p < 3; ++p) { for (int q = 0; q < 3; ++q) R[p][q] = Rm[p][q]; }
  for (int p = 0; p < 3; ++p) { t[p] = cb[p]; for (int q = 0; q < 3; ++q) t[p] -= R[p][q] * ca[q]; }
}

struct Diffusion { double mse = 0, bond = 0, lddt = 0, total = 0; };
struct DiffusionWeights { double mse = 4, bond = 0, lddt = 4, dna = 5, rna = 5, ligand = 10, sigmaData = 16; bool rf3Lddt = false; };   // (rf3Lddt: smooth LDDT's pairs as RF3 takes them, of3dev::lddtPair)

// one diffusion sample: x the denoised positions, xt/gm the truth and its resolved mask; dx += d total / d x * scale
// `smoothLddt` (null: the host's below) computes 1 - lddt and adds its scaled gradient - of3dev::SmoothLddt on the device
inline Diffusion diffusionLoss(const Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                               const std::vector<double>& gm, double t, const DiffusionWeights& W, std::vector<double>* dx,
                               double scale = 1,
                               const std::function<double(double, std::vector<double>*)>& smoothLddt = {},
                               const std::vector<double>* lossAtom = nullptr) {
  // (lossAtom: OpenFold3's loss_token_mask on atoms - the disordered set's protein-only diffusion terms; the alignment
  // still weighs every resolved atom)
  Diffusion D;
  const size_t A = L.atoms();
  if (A == 0) return D;
  const double wt = (t * t + W.sigmaData * W.sigmaData) / ((t * W.sigmaData) * (t * W.sigmaData));
  std::vector<double> w(A, 0), m(A, 0);
  std::vector<size_t> live;
  live.reserve(A);
  for (size_t i = 0; i < A && i < L.exists.size(); ++i) {
    if (!L.exists[i]) continue;
    const int tk = (int)(i / L.dense);
    w[i] = 1 + W.dna * L.dna[tk] + W.rna * L.rna[tk] + W.ligand * L.ligand[tk];
    m[i] = i < gm.size() && gm[i] > 0 && finiteXYZ(xt, (int)i) && finiteXYZ(x, (int)i);
    if (m[i] && (!lossAtom || (i < lossAtom->size() && (*lossAtom)[i] > 0))) live.push_back(i);
  }
  // mse: the truth aligned onto the prediction (detached)
  {
    std::vector<double> wa(A); for (size_t i = 0; i < A; ++i) wa[i] = w[i] * m[i];
    double R[3][3], tr[3];
    weightedAlign(xt, x, wa, R, tr);
    const double cnt = (double)live.size();
    for (size_t i : live) {
      for (int p = 0; p < 3; ++p) {
        double al = tr[p]; for (int c = 0; c < 3; ++c) al += R[p][c] * xt[i * 3 + c];
        const double e = x[i * 3 + p] - al;
        D.mse += e * e * w[i] / 3.0 / (cnt + EPS);
        if (dx) (*dx)[i * 3 + p] += scale * wt * W.mse * 2 * e * w[i] / 3.0 / (cnt + EPS);
      }
    }
  }
  // bond: atom pairs (l of a ligand token i, m of a polymer token j bonded to it), both resolved
  if (W.bond != 0 && !L.bondTok.empty()) {
    std::vector<std::pair<size_t, size_t>> pairs;
    for (int i = 0; i < L.n; ++i) {
      if (!L.ligand[i]) continue;
      for (int j = 0; j < L.n; ++j) {
        if (L.ligand[j] || !L.bondTok[(size_t)i * L.n + j]) continue;
        for (int a = 0; a < L.dense; ++a) for (int b = 0; b < L.dense; ++b) {
          const size_t l = (size_t)i * L.dense + a, mm = (size_t)j * L.dense + b;
          if (L.exists[l] && L.exists[mm] && m[l] && m[mm]) pairs.push_back({l, mm});
        }
      }
    }
    for (auto [l, mm] : pairs) {
      const double dp = dist(x, l, mm), dg = dist(xt, l, mm), e = dp - dg;
      D.bond += e * e / den32((double)pairs.size());
      if (dx) for (int p = 0; p < 3; ++p) {
        const double g = scale * wt * W.bond * 2 * e / den32((double)pairs.size()) * (x[l * 3 + p] - x[mm * 3 + p]) / dp;
        (*dx)[l * 3 + p] += g; (*dx)[mm * 3 + p] -= g;
      }
    }
  }
  // smooth LDDT
  if (smoothLddt) D.lddt = smoothLddt(scale * W.lddt, dx);
  else {
    const size_t M = live.size();
    bool gridSafe = (M >= 64);
    std::vector<int> tok(M);
    std::vector<uint8_t> isNuc(M, 0);
    int firstNucTok = std::numeric_limits<int>::max();
    for (size_t a = 0; a < M; ++a) {
      const size_t l = live[a];
      const int tl = (int)(l / (size_t)L.dense);
      tok[a] = tl;
      isNuc[a] = (uint8_t)L.nucleotide(tl);
      if (isNuc[a] && tl < firstNucTok) firstNucTok = tl;
      if (!(std::fabs(xt[l * 3]) < 1e13 && std::fabs(xt[l * 3 + 1]) < 1e13 && std::fabs(xt[l * 3 + 2]) < 1e13)) {
        gridSafe = false;
      }
    }

    struct LddtTerm { size_t l, m; double e, g; };
    const double sh = W.rf3Lddt ? 1e-6 : 0.0;
    auto evalPair = [&](size_t l, size_t mm, double dg, LddtTerm& out) {
      const double dp = dist(x, l, mm), del = std::fabs(dp - dg + sh);
      double e = 0, de = 0;
      detail::evalLddt4(del, e, de);
      out.l = l;
      out.m = mm;
      out.e = e;
      out.g = de * (dp - dg + sh > 0 ? 1 : -1) / dp;
    };

    if (!gridSafe) {
      double num = 0, den = 0;
      struct T { size_t l, m; double g; };
      std::vector<T> terms;
      for (size_t a = 0; a < M; ++a) {
        const size_t l = live[a];
        const int tl = tok[a];
        const bool nuc = isNuc[a] != 0;
        for (size_t b = 0; b < M; ++b) {
          if (a == b) continue;
          const size_t mm = live[b];
          const int tm = tok[b];
          const double cut = (W.rf3Lddt ? L.nucleotide(std::min(tl, tm)) : nuc) ? 30.0 : 15.0;
          if (W.rf3Lddt && tl == tm) continue;
          const double dg = dist(xt, l, mm);
          if (!(dg < cut)) continue;
          LddtTerm lt{};
          evalPair(l, mm, dg, lt);
          num += lt.e; den += 1;
          if (dx) terms.push_back({l, mm, lt.g});
        }
      }
      D.lddt = 1 - num / (den + EPS);
      if (dx) for (auto& T_ : terms)
        for (int p = 0; p < 3; ++p) {
          const double g = -scale * W.lddt * T_.g * (x[T_.l * 3 + p] - x[T_.m * 3 + p]) / (den + EPS);
          (*dx)[T_.l * 3 + p] += g; (*dx)[T_.m * 3 + p] -= g;
        }
    } else {
      // Exact 15.0625 A (241/16) CSR 3D voxel grid: +-1 cells cover 15.0 A and +-2 cells cover 30.125 > 30.0 A.
      constexpr double invCell = 16.0 / 241.0;
      struct Vox { int64_t cx, cy, cz; int start, count; };
      struct CellAtom { double x, y, z; uint32_t b; int tok; };
      size_t hcap = 64;
      while (hcap < M * 2u + 16u) hcap <<= 1;
      const size_t hmask = hcap - 1;
      std::vector<uint32_t> htab(hcap, 0u);
      std::vector<Vox> buckets;
      buckets.reserve(M / 4 + 16);
      std::vector<int> atomBid(M, -1);

      std::vector<double> xtL(M), ytL(M), ztL(M);
      for (size_t b = 0; b < M; ++b) {
        const size_t sl = live[b];
        const double bx = xt[sl * 3], by = xt[sl * 3 + 1], bz = xt[sl * 3 + 2];
        xtL[b] = bx; ytL[b] = by; ztL[b] = bz;
        const int64_t cx = (int64_t)std::floor(bx * invCell);
        const int64_t cy = (int64_t)std::floor(by * invCell);
        const int64_t cz = (int64_t)std::floor(bz * invCell);
        size_t pos = (size_t)detail::hashVoxel(cx, cy, cz) & hmask;
        while (true) {
          const uint32_t slot = htab[pos];
          if (slot == 0u) {
            const int bid = (int)buckets.size();
            htab[pos] = (uint32_t)(bid + 1);
            buckets.push_back({cx, cy, cz, 0, 1});
            atomBid[b] = bid;
            break;
          }
          auto& bk = buckets[(size_t)(slot - 1u)];
          if (bk.cx == cx && bk.cy == cy && bk.cz == cz) {
            ++bk.count;
            atomBid[b] = (int)(slot - 1u);
            break;
          }
          pos = (pos + 1) & hmask;
        }
      }
      int totalAtoms = 0;
      for (auto& bk : buckets) { bk.start = totalAtoms; totalAtoms += bk.count; bk.count = 0; }
      std::vector<CellAtom> cellAtoms((size_t)totalAtoms);
      for (size_t b = 0; b < M; ++b) {
        auto& bk = buckets[(size_t)atomBid[b]];
        cellAtoms[(size_t)(bk.start + bk.count++)] = {xtL[b], ytL[b], ztL[b], (uint32_t)b, tok[b]};
      }

      // Store compact grad records only when dx is requested and per-pair e so num sums in exact baseline order.
      struct LddtGrad { uint32_t a, b; double g; };
      std::vector<std::vector<double>> chunkEs((size_t)LOSS_THREADS);
      std::vector<std::vector<LddtGrad>> chunkGrads((size_t)LOSS_THREADS);
      int usedT = 0;
      const bool wantGrad = (dx != nullptr);
      detail::parallelChunks(M, usedT, [&](int tid, size_t a0, size_t a1) {
        auto& es = chunkEs[(size_t)tid];
        auto& out = chunkGrads[(size_t)tid];
        es.reserve((a1 - a0) * 48);
        if (wantGrad) out.reserve((a1 - a0) * 48);
        std::vector<std::pair<uint32_t, double>> hits;
        hits.reserve(256);
        for (size_t a = a0; a < a1; ++a) {
          const size_t l = live[a];
          const int tl = tok[a];
          const double ax = xtL[a], ay = ytL[a], az = ztL[a];
          const bool nucA = isNuc[a] != 0;
          const bool can30 = nucA || (W.rf3Lddt && firstNucTok < tl);
          const int64_t rad = can30 ? 2 : 1;
          const int64_t cx = buckets[(size_t)atomBid[a]].cx;
          const int64_t cy = buckets[(size_t)atomBid[a]].cy;
          const int64_t cz = buckets[(size_t)atomBid[a]].cz;
          hits.clear();
          for (int64_t dxi = -rad; dxi <= rad; ++dxi) {
            for (int64_t dyi = -rad; dyi <= rad; ++dyi) {
              for (int64_t dzi = -rad; dzi <= rad; ++dzi) {
                const int64_t qx = cx + dxi, qy = cy + dyi, qz = cz + dzi;
                size_t pos = (size_t)detail::hashVoxel(qx, qy, qz) & hmask;
                while (true) {
                  const uint32_t slot = htab[pos];
                  if (slot == 0u) break;
                  const auto& bk = buckets[(size_t)(slot - 1u)];
                  if (bk.cx == qx && bk.cy == qy && bk.cz == qz) {
                    const int end = bk.start + bk.count;
                    for (int p = bk.start; p < end; ++p) {
                      const CellAtom& ca = cellAtoms[(size_t)p];
                      if (ca.b == (uint32_t)a) continue;
                      if (W.rf3Lddt && tl == ca.tok) continue;
                      const double cut = (W.rf3Lddt ? L.nucleotide(std::min(tl, ca.tok)) : nucA) ? 30.0 : 15.0;
                      const double d2 = distSq3(ax - ca.x, ay - ca.y, az - ca.z);
                      const double g2 = EPS + d2;
                      if (!(g2 < cut * cut)) continue;
                      const double dg = std::sqrt(g2);
                      if (dg < cut) hits.push_back({ca.b, dg});
                    }
                    break;
                  }
                  pos = (pos + 1) & hmask;
                }
              }
            }
          }
          if (hits.empty()) continue;
          std::sort(hits.begin(), hits.end(), [](const auto& p, const auto& q) { return p.first < q.first; });
          const size_t base = es.size();
          es.resize(base + hits.size());
          if (wantGrad) out.resize(base + hits.size());
          for (size_t h = 0; h < hits.size(); ++h) {
            LddtTerm lt{};
            evalPair(l, live[hits[h].first], hits[h].second, lt);
            es[base + h] = lt.e;
            if (wantGrad) out[base + h] = {(uint32_t)a, hits[h].first, lt.g};
          }
        }
      });

      double num = 0, den = 0;
      for (int tid = 0; tid < usedT; ++tid) {
        for (double e : chunkEs[(size_t)tid]) { num += e; den += 1; }
      }
      const double denEps = den + EPS;
      D.lddt = 1 - num / denEps;
      if (dx) {
        for (int tid = 0; tid < usedT; ++tid) {
          for (const auto& lt : chunkGrads[(size_t)tid]) {
            const size_t ll = live[lt.a] * 3, mm = live[lt.b] * 3;
            for (int p = 0; p < 3; ++p) {
              const double g = -scale * W.lddt * lt.g * (x[ll + (size_t)p] - x[mm + (size_t)p]) / denEps;
              (*dx)[ll + (size_t)p] += g;
              (*dx)[mm + (size_t)p] -= g;
            }
          }
        }
      }
    }
  }
  D.total = wt * (W.mse * D.mse + W.bond * D.bond) + W.lddt * D.lddt;
  return D;
}

// lDDT (all atoms, as a validation metric): over resolved atom pairs l != m within 15 A in the truth (30 where m is a
// nucleotide's), the mean over thresholds 0.5, 1, 2, 4 of |d - d_true| below it, averaged over the pairs
inline double lddt(const Layout& L, const std::vector<double>& x, const std::vector<double>& xt, const std::vector<double>& gm) {
  const size_t A = L.atoms();
  std::vector<size_t> live;
  for (size_t i = 0; i < A && i < L.exists.size() && i < gm.size(); ++i)
    if (L.exists[i] && gm[i] > 0 && finiteXYZ(xt, (int)i) && finiteXYZ(x, (int)i)) live.push_back(i);
  const size_t M = live.size();
  if (M <= 1) return 0;

  bool gridSafe = (M >= 64);
  bool anyNuc = false;
  for (size_t b = 0; b < M; ++b) {
    const size_t m = live[b];
    if (L.nucleotide((int)(m / (size_t)L.dense))) anyNuc = true;
    if (!(std::fabs(xt[m * 3]) < 1e13 && std::fabs(xt[m * 3 + 1]) < 1e13 && std::fabs(xt[m * 3 + 2]) < 1e13)) gridSafe = false;
  }

  if (!gridSafe) {
    double num = 0, den = 0;
    for (size_t l : live) for (size_t m : live) {
      if (l == m) continue;
      const double dg = dist(xt, l, m);
      if (!(dg < (L.nucleotide((int)(m / L.dense)) ? 30 : 15))) continue;
      const double d = std::fabs(dist(x, l, m) - dg);
      num += 0.25 * ((d < 0.5) + (d < 1) + (d < 2) + (d < 4)); den += 1;
    }
    return den > 0 ? num / den : 0;
  }

  // Exact quarter-integer counts (k * 0.25) have zero rounding error in IEEE-754 double up to 2^51 pairs.
  // Separate 27-cell (+-1) CSR grids for 15 A non-nucleotide targets (15.0625 A = 241/16) and 30 A nucleotide targets
  // (30.125 A = 241/8) avoid scanning 125 (+-2) cells when mixed protein/nucleotide complexes are evaluated.
  struct SubGrid {
    double invCell = 1.0, cut = 15.0, cutSq = 225.0;
    size_t hmask = 0;
    struct Vox { int64_t cx, cy, cz; int start, count; };
    struct CellPt { double x, y, z; size_t idx; };
    std::vector<uint32_t> htab;
    std::vector<Vox> buckets;
    std::vector<CellPt> cellAtoms;

    void build(const std::vector<size_t>& src, const std::vector<double>& xt, double invC, double cutVal) {
      invCell = invC;
      cut = cutVal;
      cutSq = cutVal * cutVal;
      const size_t N = src.size();
      if (N == 0) return;
      size_t hcap = 64;
      while (hcap < N * 2u + 16u) hcap <<= 1;
      hmask = hcap - 1;
      htab.assign(hcap, 0u);
      buckets.clear();
      buckets.reserve(N / 3 + 16);
      std::vector<int> bid(N, -1);
      for (size_t i = 0; i < N; ++i) {
        const size_t m = src[i];
        const int64_t cx = (int64_t)std::floor(xt[m * 3] * invCell);
        const int64_t cy = (int64_t)std::floor(xt[m * 3 + 1] * invCell);
        const int64_t cz = (int64_t)std::floor(xt[m * 3 + 2] * invCell);
        size_t pos = (size_t)detail::hashVoxel(cx, cy, cz) & hmask;
        while (true) {
          const uint32_t slot = htab[pos];
          if (slot == 0u) {
            const int id = (int)buckets.size();
            htab[pos] = (uint32_t)(id + 1);
            buckets.push_back({cx, cy, cz, 0, 1});
            bid[i] = id;
            break;
          }
          auto& bk = buckets[(size_t)(slot - 1u)];
          if (bk.cx == cx && bk.cy == cy && bk.cz == cz) { ++bk.count; bid[i] = (int)(slot - 1u); break; }
          pos = (pos + 1) & hmask;
        }
      }
      int tot = 0;
      for (auto& bk : buckets) { bk.start = tot; tot += bk.count; bk.count = 0; }
      cellAtoms.resize((size_t)tot);
      for (size_t i = 0; i < N; ++i) {
        const size_t m = src[i];
        auto& bk = buckets[(size_t)bid[i]];
        cellAtoms[(size_t)(bk.start + bk.count++)] = {xt[m * 3], xt[m * 3 + 1], xt[m * 3 + 2], m};
      }
    }

    inline void query(size_t l, const std::vector<double>& x, const std::vector<double>& xt,
                      uint64_t& q4, uint64_t& cnt) const noexcept {
      if (cellAtoms.empty()) return;
      const double lx = xt[l * 3], ly = xt[l * 3 + 1], lz = xt[l * 3 + 2];
      const int64_t cx = (int64_t)std::floor(lx * invCell);
      const int64_t cy = (int64_t)std::floor(ly * invCell);
      const int64_t cz = (int64_t)std::floor(lz * invCell);
      for (int64_t dxi = -1; dxi <= 1; ++dxi) {
        for (int64_t dyi = -1; dyi <= 1; ++dyi) {
          for (int64_t dzi = -1; dzi <= 1; ++dzi) {
            const int64_t qx = cx + dxi, qy = cy + dyi, qz = cz + dzi;
            size_t pos = (size_t)detail::hashVoxel(qx, qy, qz) & hmask;
            while (true) {
              const uint32_t slot = htab[pos];
              if (slot == 0u) break;
              const auto& bk = buckets[(size_t)(slot - 1u)];
              if (bk.cx == qx && bk.cy == qy && bk.cz == qz) {
                const int end = bk.start + bk.count;
                for (int p = bk.start; p < end; ++p) {
                  const CellPt& cp = cellAtoms[(size_t)p];
                  if (cp.idx == l) continue;
                  const double d2 = distSq3(lx - cp.x, ly - cp.y, lz - cp.z);
                  const double g2 = EPS + d2;
                  if (!(g2 < cutSq)) continue;
                  const double dg = std::sqrt(g2);
                  if (!(dg < cut)) continue;
                  const double d = std::fabs(dist(x, l, cp.idx) - dg);
                  q4 += (uint64_t)((d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0));
                  ++cnt;
                }
                break;
              }
              pos = (pos + 1) & hmask;
            }
          }
        }
      }
    }
  };

  std::vector<size_t> live15, live30;
  live15.reserve(M);
  if (anyNuc) live30.reserve(M);
  for (size_t m : live) {
    if (L.nucleotide((int)(m / (size_t)L.dense))) live30.push_back(m);
    else live15.push_back(m);
  }
  SubGrid g15, g30;
  g15.build(live15, xt, 16.0 / 241.0, 15.0);
  g30.build(live30, xt, 8.0 / 241.0, 30.0);

  uint64_t chunkQ4[LOSS_THREADS] = {};
  uint64_t chunkDen[LOSS_THREADS] = {};
  int usedT = 0;
  detail::parallelChunks(M, usedT, [&](int tid, size_t a0, size_t a1) {
    uint64_t q4 = 0, cnt = 0;
    for (size_t a = a0; a < a1; ++a) {
      const size_t l = live[a];
      g15.query(l, x, xt, q4, cnt);
      g30.query(l, x, xt, q4, cnt);
    }
    chunkQ4[tid] = q4;
    chunkDen[tid] = cnt;
  });
  uint64_t totQ4 = 0, totDen = 0;
  for (int tid = 0; tid < usedT; ++tid) { totQ4 += chunkQ4[tid]; totDen += chunkDen[tid]; }
  return totDen > 0 ? (0.25 * (double)totQ4) / (double)totDen : 0;
}

// cross entropy against a one-hot bin; its gradient (softmax - onehot) * scale added into g
template <class R> inline double crossEntropy(const R* lg, int K, int bin, double scale, double* g) {
  if (K <= 0 || bin < 0 || bin >= K) return 0;
  double mx = (double)lg[0];
  for (int k = 1; k < K; ++k) mx = std::max(mx, (double)lg[k]);
  // Keep the other bins separate: when the target dominates, z can round to 1 and p_target - 1 to 0.
  if (K <= 128) {
    alignas(64) double ex[128];
    const double target = (double)lg[bin] - mx;
    double other = 0;
    for (int k = 0; k < bin; ++k) {
      ex[k] = std::exp((double)lg[k] - mx);
      other += ex[k];
    }
    for (int k = bin + 1; k < K; ++k) {
      ex[k] = std::exp((double)lg[k] - mx);
      other += ex[k];
    }
    if (target != 0) ex[bin] = std::exp(target);
    const double z = (target == 0 ? 1.0 : ex[bin]) + other;
    if (g) {
      // Store -other in ex[bin] before the branchless loop: preserves cancellation precision
      // and avoids compilers rewriting g[bin] + scale * (-other / z) to g[bin] - scale * (other / z) in RU/RD.
      ex[bin] = -other;
      for (int k = 0; k < K; ++k) g[k] += scale * (ex[k] / z);
    }
    return target == 0 ? std::log1p(other) : std::log(z) - target;
  }
  double other = 0;
  for (int k = 0; k < K; ++k) if (k != bin) other += std::exp((double)lg[k] - mx);
  const double target = (double)lg[bin] - mx, z = std::exp(target) + other;
  if (g) for (int k = 0; k < K; ++k)
    g[k] += scale * ((k == bin ? -other : std::exp((double)lg[k] - mx)) / z);
  return target == 0 ? std::log1p(other) : std::log(z) - target;
}
// the nearest of K bin centres lo + (k + 1/2) (hi - lo) / K (binned_one_hot)
inline int nearestBin(double v, double lo, double hi, int K) {
  if (K <= 0 || std::isnan(v)) return -1;
  if (K == 1) return 0;
  if (v >= hi) return K - 1;
  if (v <= lo) return 0;
  const double w = (hi - lo) / K;
  // For tiny bins on a large offset, multiple centres can round to the same
  // value. Keep the scan's first tie when rounding can span a bin.
  const double resolution = 16 * std::numeric_limits<double>::epsilon() * std::max(std::fabs(lo), std::fabs(hi));
  if (w >= std::numeric_limits<double>::min() && std::isfinite(w) && w > resolution) {
    const double q = std::floor((v - lo) / w);
    const int k0 = q <= 0 ? 0 : (q >= (double)(K - 1) ? K - 1 : (int)q);
    const int loK = std::max(0, k0 - 1), hiK = std::min(K - 1, k0 + 1);
    int best = loK;
    double bd = std::fabs(v - (lo + w / 2 + loK * w));
    for (int k = loK + 1; k <= hiK; ++k) {
      const double d = std::fabs(v - (lo + w / 2 + k * w));
      if (d < bd) { bd = d; best = k; }
    }
    return best;
  }
  int best = 0; double bd = std::numeric_limits<double>::infinity();
  for (int k = 0; k < K; ++k) { const double d = std::fabs(v - (lo + w / 2 + k * w)); if (d < bd) { bd = d; best = k; } }
  return best;
}

// the representative atoms' positions and masks under a structure's atom mask
inline void reps(const Layout& L, const std::vector<double>& am, std::vector<int>& idx, std::vector<char>& ok,
                 const std::vector<double>* xyz = nullptr) {
  const int n = std::max(0, L.n);
  idx.assign((size_t)n, -1); ok.assign((size_t)n, 0);
  for (int t = 0; t < n; ++t) {
    idx[t] = t < (int)L.rep.size() ? L.rep[t] : -1;
    ok[t] = idx[t] >= 0 && (size_t)idx[t] < am.size() && am[idx[t]] > 0 && (!xyz || finiteXYZ(*xyz, idx[t]));
  }
}

// distogram: logits [n * n * K] (K 64), gradient * scale into g [n * n * K]
template <class R> inline double distogramLoss(const Layout& L, const std::vector<double>& xt, const std::vector<double>& gm,
                                                const R* logits, int K, double scale, double* g) {
  if (K <= 0 || L.n <= 0) return 0;
  std::vector<int> ri; std::vector<char> ok; reps(L, gm, ri, ok, &xt);
  std::vector<int> okJ;
  okJ.reserve((size_t)L.n);
  for (int t = 0; t < L.n; ++t) if (ok[t]) okJ.push_back(t);
  const double cnt = (double)okJ.size() * (double)okJ.size();
  if (cnt == 0) return 0;
  const size_t nOk = okJ.size();
  std::vector<double> rxt0(nOk), rxt1(nOk), rxt2(nOk);
  for (size_t q = 0; q < nOk; ++q) {
    const size_t rjj = (size_t)ri[okJ[q]] * 3;
    rxt0[q] = xt[rjj]; rxt1[q] = xt[rjj + 1]; rxt2[q] = xt[rjj + 2];
  }
  const double sc = scale / den32(cnt);
  const double sum = rowsInParallel((size_t)L.n, [&](size_t i0, size_t i1) {
    double part = 0;
    for (int i = (int)i0; i < (int)i1; ++i) {
      if (!ok[i]) continue;
      const size_t rii = (size_t)ri[i] * 3;
      const double xi0 = xt[rii], xi1 = xt[rii + 1], xi2 = xt[rii + 2];
      const size_t rowBase = (size_t)i * (size_t)L.n;
      for (size_t q = 0; q < nOk; ++q) {
        const double e0 = xi0 - rxt0[q], e1 = xi1 - rxt1[q], e2 = xi2 - rxt2[q];
        const double d2 = e0 * e0 + e1 * e1 + e2 * e2;
        const int bin = nearestBin(std::sqrt(d2), 2, 22, K);
        if (bin < 0) continue;
        const size_t ij = rowBase + (size_t)okJ[q];
        part += crossEntropy(logits + ij * K, K, bin, sc, g ? g + ij * K : nullptr);
      }
    }
    return part;
  });
  return sum / den32(cnt);
}

// pLDDT: logits [atoms * K] (a slot's at its headRow, K 50)
template <class R> inline double plddtLoss(const Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                                            const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  if (K <= 0 || L.n <= 0) return 0;
  const size_t A = L.atoms();
  std::vector<size_t> live;
  for (size_t i = 0; i < A && i < L.exists.size() && i < gm.size(); ++i)
    if (L.exists[i] && gm[i] > 0 && finiteXYZ(xt, (int)i) && finiteXYZ(x, (int)i)) live.push_back(i);
  if (live.empty()) return 0;
  std::vector<std::pair<size_t, bool>> refs;    // the reference atoms m, and whether a nucleotide's
  bool anyNuc = false;
  bool gridSafe = true;
  for (int t = 0; t < L.n && t < (int)L.atomized.size() && t < (int)L.lddtRep.size(); ++t) {
    const int r = L.lddtRep[t];
    if (!L.atomized[t] && r >= 0 && (size_t)r < gm.size() && gm[r] > 0 && finiteXYZ(xt, r) && finiteXYZ(x, r)) {
      const bool nuc = L.nucleotide(t);
      if (nuc) anyNuc = true;
      refs.push_back({(size_t)r, nuc});
      if (!(std::fabs(xt[(size_t)r * 3]) < 1e13 && std::fabs(xt[(size_t)r * 3 + 1]) < 1e13 && std::fabs(xt[(size_t)r * 3 + 2]) < 1e13))
        gridSafe = false;
    }
  }
  if (refs.size() < 32 || live.size() < 32) gridSafe = false;
  for (size_t k = 0; k < live.size() && gridSafe; ++k) {
    const size_t l = live[k];
    if (!(std::fabs(xt[l * 3]) < 1e13 && std::fabs(xt[l * 3 + 1]) < 1e13 && std::fabs(xt[l * 3 + 2]) < 1e13))
      gridSafe = false;
  }

  const double denLive = den32((double)live.size());
  const double sc = scale / denLive;

  if (!gridSafe) {
    const double sum = rowsInParallel(live.size(), [&](size_t k0, size_t k1) {
      double part = 0;
      for (size_t k = k0; k < k1; ++k) {
        const size_t l = live[k];
        double acc = 0, cnt = 0;
        for (auto [mm, nuc] : refs) {
          if (mm == l) continue;
          const double dg = dist(xt, l, mm);
          if (!(dg < (nuc ? 30 : 15))) continue;
          const double d = std::fabs(dg - dist(x, l, mm));
          acc += 0.25 * ((d < 0.5) + (d < 1) + (d < 2) + (d < 4)); cnt += 1;
        }
        const double lddtVal = acc / den32(cnt);
        const int bin = nearestBin(lddtVal, 0, 1, K);
        if (bin < 0) continue;
        part += crossEntropy(logits + L.headRow(l) * K, K, bin, sc, g ? g + L.headRow(l) * K : nullptr);
      }
      return part;
    });
    return sum / denLive;
  }

  struct RefSubGrid {
    double invCell = 1.0, cut = 15.0, cutSq = 225.0;
    size_t hmask = 0;
    struct Vox { int64_t cx, cy, cz; int start, count; };
    struct CellPt { double x, y, z; size_t idx; };
    std::vector<uint32_t> htab;
    std::vector<Vox> buckets;
    std::vector<CellPt> cellRefs;

    void build(const std::vector<size_t>& src, const std::vector<double>& xt, double invC, double cutVal) {
      invCell = invC;
      cut = cutVal;
      cutSq = cutVal * cutVal;
      const size_t N = src.size();
      if (N == 0) return;
      size_t hcap = 64;
      while (hcap < N * 2u + 16u) hcap <<= 1;
      hmask = hcap - 1;
      htab.assign(hcap, 0u);
      buckets.clear();
      buckets.reserve(N / 2 + 16);
      std::vector<int> bid(N, -1);
      for (size_t i = 0; i < N; ++i) {
        const size_t mm = src[i];
        const int64_t cx = (int64_t)std::floor(xt[mm * 3] * invCell);
        const int64_t cy = (int64_t)std::floor(xt[mm * 3 + 1] * invCell);
        const int64_t cz = (int64_t)std::floor(xt[mm * 3 + 2] * invCell);
        size_t pos = (size_t)detail::hashVoxel(cx, cy, cz) & hmask;
        while (true) {
          const uint32_t slot = htab[pos];
          if (slot == 0u) {
            const int id = (int)buckets.size();
            htab[pos] = (uint32_t)(id + 1);
            buckets.push_back({cx, cy, cz, 0, 1});
            bid[i] = id;
            break;
          }
          auto& bk = buckets[(size_t)(slot - 1u)];
          if (bk.cx == cx && bk.cy == cy && bk.cz == cz) { ++bk.count; bid[i] = (int)(slot - 1u); break; }
          pos = (pos + 1) & hmask;
        }
      }
      int tot = 0;
      for (auto& bk : buckets) { bk.start = tot; tot += bk.count; bk.count = 0; }
      cellRefs.resize((size_t)tot);
      for (size_t i = 0; i < N; ++i) {
        const size_t mm = src[i];
        auto& bk = buckets[(size_t)bid[i]];
        cellRefs[(size_t)(bk.start + bk.count++)] = {xt[mm * 3], xt[mm * 3 + 1], xt[mm * 3 + 2], mm};
      }
    }

    inline void query(size_t l, const std::vector<double>& x, const std::vector<double>& xt,
                      uint64_t& q4, uint64_t& cnt) const noexcept {
      if (cellRefs.empty()) return;
      const double lx = xt[l * 3], ly = xt[l * 3 + 1], lz = xt[l * 3 + 2];
      const int64_t cx = (int64_t)std::floor(lx * invCell);
      const int64_t cy = (int64_t)std::floor(ly * invCell);
      const int64_t cz = (int64_t)std::floor(lz * invCell);
      for (int64_t dxi = -1; dxi <= 1; ++dxi) {
        for (int64_t dyi = -1; dyi <= 1; ++dyi) {
          for (int64_t dzi = -1; dzi <= 1; ++dzi) {
            const int64_t qx = cx + dxi, qy = cy + dyi, qz = cz + dzi;
            size_t pos = (size_t)detail::hashVoxel(qx, qy, qz) & hmask;
            while (true) {
              const uint32_t slot = htab[pos];
              if (slot == 0u) break;
              const auto& bk = buckets[(size_t)(slot - 1u)];
              if (bk.cx == qx && bk.cy == qy && bk.cz == qz) {
                const int end = bk.start + bk.count;
                for (int p = bk.start; p < end; ++p) {
                  const CellPt& cp = cellRefs[(size_t)p];
                  if (cp.idx == l) continue;
                  const double d2 = distSq3(lx - cp.x, ly - cp.y, lz - cp.z);
                  const double g2 = EPS + d2;
                  if (!(g2 < cutSq)) continue;
                  const double dg = std::sqrt(g2);
                  if (!(dg < cut)) continue;
                  const double d = std::fabs(dg - dist(x, l, cp.idx));
                  q4 += (uint64_t)((d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0));
                  ++cnt;
                }
                break;
              }
              pos = (pos + 1) & hmask;
            }
          }
        }
      }
    }
  };

  std::vector<size_t> protRefs, nucRefs;
  protRefs.reserve(refs.size());
  if (anyNuc) nucRefs.reserve(refs.size());
  for (const auto& [mm, nuc] : refs) {
    if (nuc) nucRefs.push_back(mm);
    else protRefs.push_back(mm);
  }
  RefSubGrid g15, g30;
  g15.build(protRefs, xt, 16.0 / 241.0, 15.0);
  g30.build(nucRefs, xt, 8.0 / 241.0, 30.0);

  const double sum = rowsInParallel(live.size(), [&](size_t k0, size_t k1) {
    double part = 0;
    for (size_t k = k0; k < k1; ++k) {
      const size_t l = live[k];
      uint64_t q4 = 0, cntI = 0;
      g15.query(l, x, xt, q4, cntI);
      g30.query(l, x, xt, q4, cntI);
      const double lddtVal = (0.25 * (double)q4) / den32((double)cntI);
      const int bin = nearestBin(lddtVal, 0, 1, K);
      if (bin < 0) continue;
      part += crossEntropy(logits + L.headRow(l) * K, K, bin, sc, g ? g + L.headRow(l) * K : nullptr);
    }
    return part;
  });
  return sum / denLive;
}

// PDE: logits [n * n * K]; the prediction's representatives under every existing atom
template <class R> inline double pdeLoss(const Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                                          const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  if (K <= 0 || L.n <= 0) return 0;
  std::vector<int> ri; std::vector<char> ok; reps(L, gm, ri, ok, &xt);
  std::vector<int> okJ;
  okJ.reserve((size_t)L.n);
  for (int t = 0; t < L.n; ++t) {
    ok[t] = ok[t] && finiteXYZ(x, ri[t]);
    if (ok[t]) okJ.push_back(t);
  }
  const double cnt = (double)okJ.size() * (double)okJ.size();
  if (cnt == 0) return 0;
  const size_t nOk = okJ.size();
  std::vector<double> rx0(nOk), rx1(nOk), rx2(nOk), rxt0(nOk), rxt1(nOk), rxt2(nOk);
  for (size_t q = 0; q < nOk; ++q) {
    const size_t rjj = (size_t)ri[okJ[q]] * 3;
    rx0[q] = x[rjj]; rx1[q] = x[rjj + 1]; rx2[q] = x[rjj + 2];
    rxt0[q] = xt[rjj]; rxt1[q] = xt[rjj + 1]; rxt2[q] = xt[rjj + 2];
  }
  const double sc = scale / den32(cnt);
  const double sum = rowsInParallel((size_t)L.n, [&](size_t i0, size_t i1) {
    double part = 0;
    for (int i = (int)i0; i < (int)i1; ++i) {
      if (!ok[i]) continue;
      const size_t rii = (size_t)ri[i] * 3;
      const double xi0 = x[rii], xi1 = x[rii + 1], xi2 = x[rii + 2];
      const double ti0 = xt[rii], ti1 = xt[rii + 1], ti2 = xt[rii + 2];
      const size_t rowBase = (size_t)i * (size_t)L.n;
      for (size_t q = 0; q < nOk; ++q) {
        const double px0 = xi0 - rx0[q], px1 = xi1 - rx1[q], px2 = xi2 - rx2[q];
        const double tx0 = ti0 - rxt0[q], tx1 = ti1 - rxt1[q], tx2 = ti2 - rxt2[q];
        const double pd2 = distSq3(px0, px1, px2);
        const double td2 = distSq3(tx0, tx1, tx2);
        const double dp = std::sqrt(EPS + pd2);
        const double dg = std::sqrt(EPS + td2);
        const int bin = nearestBin(std::fabs(dp - dg), 0, 32, K);
        if (bin < 0) continue;
        const size_t ij = rowBase + (size_t)okJ[q];
        part += crossEntropy(logits + ij * K, K, bin, sc, g ? g + ij * K : nullptr);
      }
    }
    return part;
  });
  return sum / den32(cnt);
}

// a structure's token frames (get_token_frame_atoms): (a, b, c) slots and validity
inline void frames(const Layout& L, const std::vector<double>& x, const std::vector<double>& am,
                   std::vector<std::array<int, 3>>& f, std::vector<char>& valid, double angle = 25) {
  const int n = std::max(0, L.n);
  f.assign((size_t)n, {-1, -1, -1}); valid.assign((size_t)n, 0);
  auto hasMask = [&](int a) { return a >= 0 && (size_t)a < am.size() && am[a] > 0; };
  const double cmax = std::cos(angle * M_PI / 180), cmin = std::cos((180 - angle) * M_PI / 180);
  const size_t A = std::min(L.atoms(), L.exists.size());

  bool anyAtomized = false;
  for (int t = 0; t < n; ++t) {
    if (t < (int)L.atomized.size() && L.atomized[t]) { anyAtomized = true; break; }
  }

  // Group valid resolved finite atoms by asym ID once in CSR layout so atomized tokens scan only their own chain.
  detail::FlatIntMap asymMap;
  std::vector<int> cStart, cCount, cAtoms;
  if (anyAtomized && A > 0 && L.dense > 0) {
    asymMap.init(32);
    int nChains = 0;
    std::vector<int> asymKeys;
    for (int t = 0; t < n && t < (int)L.asym.size(); ++t) {
      if (!(t < (int)L.atomized.size() && L.atomized[t])) continue;
      if (((size_t)nChains + 1) * 2 >= asymMap.slots.size()) {
        detail::FlatIntMap grown;
        grown.init(((size_t)nChains + 1) * 2);
        for (int c = 0; c < nChains; ++c) { bool ins = false; grown.findOrInsert(asymKeys[(size_t)c], c, ins); }
        asymMap = std::move(grown);
      }
      bool ins = false;
      asymMap.findOrInsert(L.asym[(size_t)t], nChains, ins);
      if (ins) { asymKeys.push_back(L.asym[(size_t)t]); ++nChains; }
    }
    cCount.assign((size_t)nChains, 0);
    for (size_t i = 0; i < A; ++i) {
      const size_t tk = i / (size_t)L.dense;
      if (tk >= L.asym.size() || !L.exists[i] || !hasMask((int)i) || !finiteXYZ(x, (int)i)) continue;
      const int cid = asymMap.find(L.asym[tk]);
      if (cid >= 0) ++cCount[(size_t)cid];
    }
    cStart.assign((size_t)nChains, 0);
    int total = 0;
    for (int c = 0; c < nChains; ++c) { cStart[(size_t)c] = total; total += cCount[(size_t)c]; cCount[(size_t)c] = 0; }
    cAtoms.resize((size_t)total);
    for (size_t i = 0; i < A; ++i) {
      const size_t tk = i / (size_t)L.dense;
      if (tk >= L.asym.size() || !L.exists[i] || !hasMask((int)i) || !finiteXYZ(x, (int)i)) continue;
      const int cid = asymMap.find(L.asym[tk]);
      if (cid >= 0) cAtoms[(size_t)(cStart[(size_t)cid] + cCount[(size_t)cid]++)] = (int)i;
    }
  }

  for (int t = 0; t < n; ++t) {
    std::array<int, 3> fr = t < (int)L.frame.size() ? L.frame[t] : std::array<int, 3>{-1, -1, -1};
    const bool isAtomized = t < (int)L.atomized.size() && L.atomized[t];
    if (isAtomized) {
      // the start atom's two nearest other same-chain atoms
      const int s = t < (int)L.start.size() ? L.start[t] : -1;
      if (!hasMask(s) || !finiteXYZ(x, s) || t >= (int)L.asym.size()) continue;
      const int cid = asymMap.find(L.asym[(size_t)t]);
      if (cid < 0 || cCount[(size_t)cid] < 3) continue;
      std::pair<double, int> best0{std::numeric_limits<double>::infinity(), -1}, best1 = best0;
      const int beg = cStart[(size_t)cid], end = beg + cCount[(size_t)cid];
      for (int pIdx = beg; pIdx < end; ++pIdx) {
        const int i = cAtoms[(size_t)pIdx];
        if (i == s) continue;
        double s2 = 0;
        for (int p = 0; p < 3; ++p) { double e = x[(size_t)s * 3 + p] - x[(size_t)i * 3 + p]; s2 += EPS + e * e; }
        const double distVal = std::sqrt(s2);
        if (!std::isfinite(distVal)) continue;
        const std::pair<double, int> cur{distVal, i};
        if (cur < best0) { best1 = best0; best0 = cur; }
        else if (cur < best1) { best1 = cur; }
      }
      if (best1.second < 0) continue;
      fr = {best0.second, s, best1.second};
    }
    if (!hasMask(fr[0]) || !hasMask(fr[1]) || !hasMask(fr[2])) continue;
    if (!finiteXYZ(x, fr[0]) || !finiteXYZ(x, fr[1]) || !finiteXYZ(x, fr[2])) continue;
    if (isAtomized) {
      double u[3], v[3], uv = 0, uu = EPS, vv = EPS;
      for (int p = 0; p < 3; ++p) { u[p] = x[(size_t)fr[0] * 3 + p] - x[(size_t)fr[1] * 3 + p]; v[p] = x[(size_t)fr[2] * 3 + p] - x[(size_t)fr[1] * 3 + p]; }
      for (int p = 0; p < 3; ++p) { uv += u[p] * v[p]; uu += u[p] * u[p]; vv += v[p] * v[p]; }
      if (uu - EPS <= 1e-16 || vv - EPS <= 1e-16) continue;
      const double c = uv / (std::sqrt(uu) * std::sqrt(vv));
      if (!(c < cmax && c > cmin)) continue;
    }
    f[t] = fr; valid[t] = 1;
  }
}
// Algorithm 29: point x_j expressed in frame (a, b, c)
inline void inFrame(const std::vector<double>& x, const std::array<int, 3>& f, const double* pt, double out[3]) {
  if (f[0] < 0 || f[1] < 0 || f[2] < 0) { out[0] = out[1] = out[2] = 0; return; }
  const auto B = detail::FrameBasis::make(x, f);
  B.apply(pt, out);
}
// PAE: logits [n * n * K], i the frame token
template <class R> inline double paeLoss(const Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                                          const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  if (K <= 0 || L.n <= 0) return 0;
  const size_t A = L.atoms();
  std::vector<double> all(A, 0); for (size_t i = 0; i < A && i < L.exists.size(); ++i) all[i] = L.exists[i];
  std::vector<std::array<int, 3>> fp, fg; std::vector<char> vp, vg;
  frames(L, x, all, fp, vp); frames(L, xt, gm, fg, vg);
  std::vector<int> rp, rg; std::vector<char> op, og; reps(L, all, rp, op, &x); reps(L, gm, rg, og, &xt);
  int nValidI = 0;
  std::vector<int> okJ;
  okJ.reserve((size_t)L.n);
  for (int t = 0; t < L.n; ++t) {
    if (vp[t] && vg[t]) ++nValidI;
    if (op[t] && og[t]) okJ.push_back(t);
  }
  const double cnt = (double)nValidI * (double)okJ.size();
  if (cnt == 0) return 0;
  const size_t nOk = okJ.size();
  std::vector<double> rpx0(nOk), rpx1(nOk), rpx2(nOk), rgx0(nOk), rgx1(nOk), rgx2(nOk);
  for (size_t q = 0; q < nOk; ++q) {
    const size_t pp = (size_t)rp[(size_t)okJ[q]] * 3, gg = (size_t)rg[(size_t)okJ[q]] * 3;
    rpx0[q] = x[pp]; rpx1[q] = x[pp + 1]; rpx2[q] = x[pp + 2];
    rgx0[q] = xt[gg]; rgx1[q] = xt[gg + 1]; rgx2[q] = xt[gg + 2];
  }
  const double sc = scale / (cnt + EPS);
  const double sum = rowsInParallel((size_t)L.n, [&](size_t i0, size_t i1) {
    double part = 0;
    for (int i = (int)i0; i < (int)i1; ++i) {
      if (!vp[i] || !vg[i]) continue;
      // Hoist frame i's orthonormal bases once per row instead of recomputing 4 sqrts + 12 divs per target j.
      const auto bp = detail::FrameBasis::make(x, fp[(size_t)i]);
      const auto bg = detail::FrameBasis::make(xt, fg[(size_t)i]);
      const size_t rowBase = (size_t)i * (size_t)L.n;
      for (size_t q = 0; q < nOk; ++q) {
        const double p[3] = {rpx0[q], rpx1[q], rpx2[q]};
        const double tpt[3] = {rgx0[q], rgx1[q], rgx2[q]};
        double a[3], b[3];
        bp.apply(p, a);
        bg.apply(tpt, b);
        const double e = std::sqrt(EPS + (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));
        const int bin = nearestBin(e, 0, 32, K);
        if (bin < 0) continue;
        const size_t ij = rowBase + (size_t)okJ[q];
        part += crossEntropy(logits + ij * K, K, bin, sc, g ? g + ij * K : nullptr);
      }
    }
    return part;
  });
  return sum / (cnt + EPS);
}

// experimentally resolved: logits [atoms * 2]
template <class R> inline double resolvedLoss(const Layout& L, const std::vector<double>& gm, const R* logits, double scale,
                                               double* g) {
  const size_t A = std::min(L.atoms(), std::min(L.exists.size(), gm.size()));
  double sum = 0, cnt = 0;
  for (size_t i = 0; i < A; ++i) cnt += L.exists[i] != 0;
  for (size_t i = 0; i < A; ++i)
    if (L.exists[i]) sum += crossEntropy(logits + L.headRow(i) * 2, 2, gm[i] > 0, scale / den32(cnt), g ? g + L.headRow(i) * 2 : nullptr);
  return sum / den32(cnt);
}

}  // namespace of3

#ifdef __CUDACC__
// ---- smooth LDDT on the device (diffusionLoss's quadratic part: at a 384-token crop ~3,000 atoms, 9 M pairs a
// sample, 48 samples a step). The same arithmetic in float64; held to the host's by test-of3loss.
namespace of3dev {
// pass 1: num = sum c e, den = sum c over pairs l != m, both resolved (`live`), the cutoff by l's type. With `tok` (each
// live atom's token: RF3's rule, af3_losses.py smoothed_lddt_loss) a token's own pairs are out, the cutoff is the
// LOWER token's type - its pairs unordered, the lower index's, which with a token's own pairs out is the lower token -
// and the difference is |d - d^ + 1e-6|; counted both ways, the ratio is the unordered one
__device__ __forceinline__ bool lddtPair(const int* tok, const char* nuc, int a, int b, double dg, double& shift) {
  if (!tok) { shift = 0; return dg < (nuc[a] ? 30.0 : 15.0); }
  shift = 1e-6;
  if (tok[a] == tok[b]) return false;
  return dg < (nuc[tok[a] < tok[b] ? a : b] ? 30.0 : 15.0);
}
__global__ void smoothLddtK(const double* __restrict__ x, const double* __restrict__ xt, const int* __restrict__ live,
                            const char* __restrict__ nuc, int L, double* __restrict__ sums, const int* __restrict__ tok = nullptr) {
  double num = 0, den = 0;
  for (size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; t < (size_t)L * L; t += (size_t)gridDim.x * blockDim.x) {
    const int a = (int)(t / L), b = (int)(t % L);
    if (a == b) continue;
    const int l = live[a], m = live[b];
    double g2 = of3::EPS, p2 = of3::EPS;
    for (int q = 0; q < 3; ++q) { const double e = xt[l * 3 + q] - xt[m * 3 + q], f = x[l * 3 + q] - x[m * 3 + q]; g2 += e * e; p2 += f * f; }
    const double dg = sqrt(g2);
    double sh;
    if (!lddtPair(tok, nuc, a, b, dg, sh)) continue;
    const double del = fabs(sqrt(p2) - dg + sh);
    double e = 0;
    for (double c : {0.5, 1.0, 2.0, 4.0}) e += 0.25 / (1 + exp(-(c - del)));
    num += e; den += 1;
  }
  for (int o = 16; o; o >>= 1) { num += __shfl_xor_sync(~0u, num, o); den += __shfl_xor_sync(~0u, den, o); }
  if ((threadIdx.x & 31) == 0) { atomicAdd(sums, num); atomicAdd(sums + 1, den); }
}
// pass 2: dx_l += -scale * de/dd (x_l - x_m) / d / den over m: a block a row l, its threads over m, reduced in the
// block (no atomics: l's own sum). A pair beyond both cutoffs is no term and skipped before its exponentials.
__global__ void smoothLddtGradK(const double* __restrict__ x, const double* __restrict__ xt, const int* __restrict__ live,
                                const char* __restrict__ nuc, int L, const double* __restrict__ sums, double scale,
                                double* __restrict__ dx, const int* __restrict__ tok = nullptr) {
  const int a = blockIdx.x;
  const int l = live[a];
  const double cut = nuc[a] ? 30.0 : 15.0;
  double xl[3], tl[3];
  for (int q = 0; q < 3; ++q) { xl[q] = x[l * 3 + q]; tl[q] = xt[l * 3 + q]; }
  double g[3] = {0, 0, 0};
  for (int b = threadIdx.x; b < L; b += blockDim.x) {
    if (a == b) continue;
    const int m = live[b];
    // (l, m) and (m, l) are both terms, each with its own cutoff by its first atom's type
    double dvec[3], g2 = of3::EPS;
    for (int q = 0; q < 3; ++q) { const double e = tl[q] - xt[m * 3 + q]; g2 += e * e; }
    const double dg = sqrt(g2);
    double sh = 0;
    const int terms = tok ? 2 * lddtPair(tok, nuc, a, b, dg, sh) : (dg < cut) + (dg < (nuc[b] ? 30.0 : 15.0));
    if (!terms) continue;
    double p2 = of3::EPS;
    for (int q = 0; q < 3; ++q) { dvec[q] = xl[q] - x[m * 3 + q]; p2 += dvec[q] * dvec[q]; }
    const double dp = sqrt(p2), del = fabs(dp - dg + sh);
    double de = 0;
    for (double c : {0.5, 1.0, 2.0, 4.0}) { const double s = 1 / (1 + exp(-(c - del))); de -= 0.25 * s * (1 - s); }
    const double k = de * (dp - dg + sh > 0 ? 1 : -1) / dp;
    for (int q = 0; q < 3; ++q) g[q] -= terms * k * dvec[q];
  }
  __shared__ double part[3][32];
  for (int q = 0; q < 3; ++q) {
    for (int o = 16; o; o >>= 1) g[q] += __shfl_xor_sync(~0u, g[q], o);
    if ((threadIdx.x & 31) == 0) part[q][threadIdx.x >> 5] = g[q];
  }
  __syncthreads();
  if (threadIdx.x < 3) {
    double t = 0;
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) t += part[threadIdx.x][w];
    dx[l * 3 + threadIdx.x] += scale / (sums[1] + of3::EPS) * t;
  }
}
// ---- the batched form (train-of3's): every sample of a diffusion chunk in one launch, each read where the denoiser
// left it (float), the pair terms in float and their sums in double - at 48 samples a 512-token step, the float64
// kernels a sample at a time were ~58 ms of the RTX PRO 6000's step (its float64 is a sliver of its float32), and 48
// round trips through the host. xs [S] device pointers; sums [S][2]; dx [S][A 3] (unscaled: 1/den folded in)
template <class T>
__global__ void smoothLddtBatchK(const T* const* __restrict__ xs, const float* __restrict__ xt, const int* __restrict__ live,
                                 const char* __restrict__ nuc, int L, double* __restrict__ sums, const int* __restrict__ tok) {
  const int k = blockIdx.y;
  const T* x = xs[k];
  float num = 0, den = 0;
  for (size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; t < (size_t)L * L; t += (size_t)gridDim.x * blockDim.x) {
    const int a = (int)(t / L), b = (int)(t % L);
    if (a == b) continue;
    const int l = live[a], m = live[b];
    float g2 = (float)of3::EPS, p2 = (float)of3::EPS;
    for (int q = 0; q < 3; ++q) { const float e = xt[l * 3 + q] - xt[m * 3 + q], f = (float)x[l * 3 + q] - (float)x[m * 3 + q]; g2 += e * e; p2 += f * f; }
    const float dg = sqrtf(g2);
    double sh;
    if (!lddtPair(tok, nuc, a, b, dg, sh)) continue;
    const float del = fabsf(sqrtf(p2) - dg + (float)sh);
    float e = 0;
    for (float c : {0.5f, 1.f, 2.f, 4.f}) e += 0.25f / (1 + __expf(-(c - del)));
    num += e; den += 1;
  }
  double dn = num, dd = den;
  for (int o = 16; o; o >>= 1) { dn += __shfl_xor_sync(~0u, dn, o); dd += __shfl_xor_sync(~0u, dd, o); }
  if ((threadIdx.x & 31) == 0) { atomicAdd(sums + 2 * k, dn); atomicAdd(sums + 2 * k + 1, dd); }
}
template <class T>
__global__ void smoothLddtGradBatchK(const T* const* __restrict__ xs, const float* __restrict__ xt, const int* __restrict__ live,
                                     const char* __restrict__ nuc, int L, size_t A, const double* __restrict__ sums,
                                     float* __restrict__ dxs, const int* __restrict__ tok) {
  const int a = blockIdx.x, k = blockIdx.y;
  const T* x = xs[k];
  const int l = live[a];
  const float cut = nuc[a] ? 30.f : 15.f;
  float xl[3], tl[3];
  for (int q = 0; q < 3; ++q) { xl[q] = (float)x[l * 3 + q]; tl[q] = xt[l * 3 + q]; }
  float g[3] = {0, 0, 0};
  for (int b = threadIdx.x; b < L; b += blockDim.x) {
    if (a == b) continue;
    const int m = live[b];
    float dvec[3], g2 = (float)of3::EPS;
    for (int q = 0; q < 3; ++q) { const float e = tl[q] - xt[m * 3 + q]; g2 += e * e; }
    const float dg = sqrtf(g2);
    double sh = 0;
    const int terms = tok ? 2 * lddtPair(tok, nuc, a, b, dg, sh) : (dg < cut) + (dg < (nuc[b] ? 30.f : 15.f));
    if (!terms) continue;
    float p2 = (float)of3::EPS;
    for (int q = 0; q < 3; ++q) { dvec[q] = xl[q] - (float)x[m * 3 + q]; p2 += dvec[q] * dvec[q]; }
    const float dp = sqrtf(p2), del = fabsf(dp - dg + (float)sh);
    float de = 0;
    for (float c : {0.5f, 1.f, 2.f, 4.f}) { const float sg = 1 / (1 + __expf(-(c - del))); de -= 0.25f * sg * (1 - sg); }
    const float kk = de * (dp - dg + (float)sh > 0 ? 1 : -1) / dp;
    for (int q = 0; q < 3; ++q) g[q] -= terms * kk * dvec[q];
  }
  __shared__ float part[3][32];
  for (int q = 0; q < 3; ++q) {
    for (int o = 16; o; o >>= 1) g[q] += __shfl_xor_sync(~0u, g[q], o);
    if ((threadIdx.x & 31) == 0) part[q][threadIdx.x >> 5] = g[q];
  }
  __syncthreads();
  if (threadIdx.x < 3) {
    float t = 0;
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) t += part[threadIdx.x][w];
    dxs[(size_t)k * A * 3 + l * 3 + threadIdx.x] = (float)(t / (sums[2 * k + 1] + of3::EPS));
  }
}
static inline void ck(cudaError_t e, const char* file, int line) {
  if (e != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e), file, line); std::exit(1); }
}
#define OF3_CK(x) of3dev::ck((x), __FILE__, __LINE__)
struct SmoothLddt {
  int L = 0; int* live = nullptr; char* nuc = nullptr; double *x = nullptr, *xt = nullptr, *dx = nullptr, *sums = nullptr; size_t A = 0;
  int* tok = nullptr;   // (RF3's pair rule: each live atom's token; null for AF3's)
  // the batched form's: the truth in float, the chunk's pointers, sums and gradients (device), and their host copies
  float* xtf = nullptr; const void** xsD = nullptr; double* sumsB = nullptr; float* dxB = nullptr; int capS = 0;
  std::vector<double> sumsH; std::vector<float> dxH;
  // once an example: its resolved atoms and their types, and the truth
  void init(const of3::Layout& Lay, const std::vector<double>& xtH, const std::vector<double>& gm, bool rf3 = false) {
    release();
    A = Lay.atoms();
    std::vector<int> lv, tk; std::vector<char> nc;
    for (size_t i = 0; i < A; ++i) if (Lay.exists[i] && gm[i] > 0) { lv.push_back((int)i); nc.push_back(Lay.nucleotide((int)(i / Lay.dense))); tk.push_back((int)(i / Lay.dense)); }
    L = (int)lv.size();
    if (rf3) { OF3_CK(cudaMalloc(&tok, std::max(1, L) * sizeof(int))); if (L) OF3_CK(cudaMemcpy(tok, tk.data(), L * sizeof(int), cudaMemcpyHostToDevice)); }
    OF3_CK(cudaMalloc(&live, std::max(1, L) * sizeof(int))); OF3_CK(cudaMalloc(&nuc, std::max(1, L)));
    OF3_CK(cudaMalloc(&x, A * 3 * 8)); OF3_CK(cudaMalloc(&xt, A * 3 * 8)); OF3_CK(cudaMalloc(&dx, A * 3 * 8)); OF3_CK(cudaMalloc(&sums, 16));
    if (L) { OF3_CK(cudaMemcpy(live, lv.data(), L * sizeof(int), cudaMemcpyHostToDevice)); OF3_CK(cudaMemcpy(nuc, nc.data(), L, cudaMemcpyHostToDevice)); }
    OF3_CK(cudaMemcpy(xt, xtH.data(), A * 3 * 8, cudaMemcpyHostToDevice));
    std::vector<float> xtF(xtH.begin(), xtH.end());
    OF3_CK(cudaMalloc(&xtf, A * 3 * 4)); OF3_CK(cudaMemcpy(xtf, xtF.data(), A * 3 * 4, cudaMemcpyHostToDevice));
  }
  // every sample of a chunk at once (xs: S device arrays of float positions [A][3]), the results copied back on s -
  // read by value(k) and addGrad(k, ...) once s is synchronised
  template <class T>
  void runBatch(const std::vector<const T*>& xs, bool grad, cudaStream_t s) {
    const int S = (int)xs.size();
    if (S <= 0) { sumsH.clear(); dxH.clear(); return; }
    if (S > capS) {
      for (void* p : {(void*)xsD, (void*)sumsB, (void*)dxB}) if (p) OF3_CK(cudaFree(p));
      OF3_CK(cudaMalloc(&xsD, S * sizeof(void*))); OF3_CK(cudaMalloc(&sumsB, S * 16)); OF3_CK(cudaMalloc(&dxB, (size_t)S * A * 3 * 4));
      capS = S;
    }
    OF3_CK(cudaMemcpyAsync(xsD, xs.data(), S * sizeof(void*), cudaMemcpyHostToDevice, s));
    const T* const* xp = reinterpret_cast<const T* const*>(xsD);
    OF3_CK(cudaMemsetAsync(sumsB, 0, S * 16, s));
    // (blocks a sample fixed, whatever S: a sample's float sums in the same order batched or alone - --check-batch)
    const unsigned bx = (unsigned)std::max<size_t>(1, std::min<size_t>(((size_t)L * L + 255) / 256, 1024));
    if (L) {
      smoothLddtBatchK<T><<<dim3(bx, S), 256, 0, s>>>(xp, xtf, live, nuc, L, sumsB, tok);
      OF3_CK(cudaGetLastError());
    }
    sumsH.resize(2 * S);
    OF3_CK(cudaMemcpyAsync(sumsH.data(), sumsB, S * 16, cudaMemcpyDeviceToHost, s));
    if (grad) {
      OF3_CK(cudaMemsetAsync(dxB, 0, (size_t)S * A * 3 * 4, s));
      if (L) {
        smoothLddtGradBatchK<T><<<dim3(L, S), 256, 0, s>>>(xp, xtf, live, nuc, L, A, sumsB, dxB, tok);
        OF3_CK(cudaGetLastError());
      }
      dxH.resize((size_t)S * A * 3);
      OF3_CK(cudaMemcpyAsync(dxH.data(), dxB, (size_t)S * A * 3 * 4, cudaMemcpyDeviceToHost, s));
    }
  }
  double value(int k) const { return 1 - sumsH[2 * k] / (sumsH[2 * k + 1] + of3::EPS); }
  void addGrad(int k, double scale, std::vector<double>& g) const {
    const float* d = dxH.data() + (size_t)k * A * 3;
    for (size_t i = 0; i < A * 3; ++i) g[i] += scale * d[i];
  }
  // 1 - lddt, and scale * d(1 - lddt)/dx added into dxH
  double run(const std::vector<double>& xH, double scale, std::vector<double>* dxH, cudaStream_t s) {
    OF3_CK(cudaMemcpyAsync(x, xH.data(), A * 3 * 8, cudaMemcpyHostToDevice, s));
    OF3_CK(cudaMemsetAsync(sums, 0, 16, s));
    if (L) {
      smoothLddtK<<<std::min<size_t>(((size_t)L * L + 255) / 256, 4096), 256, 0, s>>>(x, xt, live, nuc, L, sums, tok);
      OF3_CK(cudaGetLastError());
    }
    if (dxH) {
      OF3_CK(cudaMemsetAsync(dx, 0, A * 3 * 8, s));
      if (L) {
        smoothLddtGradK<<<L, 256, 0, s>>>(x, xt, live, nuc, L, sums, scale, dx, tok);
        OF3_CK(cudaGetLastError());
      }
      std::vector<double> h(A * 3);
      OF3_CK(cudaMemcpyAsync(h.data(), dx, A * 3 * 8, cudaMemcpyDeviceToHost, s));
      double sh[2]; OF3_CK(cudaMemcpyAsync(sh, sums, 16, cudaMemcpyDeviceToHost, s)); OF3_CK(cudaStreamSynchronize(s));
      for (size_t i = 0; i < A * 3; ++i) (*dxH)[i] += h[i];
      return 1 - sh[0] / (sh[1] + of3::EPS);
    }
    double sh[2]; OF3_CK(cudaMemcpyAsync(sh, sums, 16, cudaMemcpyDeviceToHost, s)); OF3_CK(cudaStreamSynchronize(s));
    return 1 - sh[0] / (sh[1] + of3::EPS);
  }
  void release() {
    for (void* p : {(void*)live, (void*)nuc, (void*)x, (void*)xt, (void*)dx, (void*)sums, (void*)xtf, (void*)xsD, (void*)sumsB, (void*)dxB, (void*)tok}) if (p) cudaFree(p);
    tok = nullptr; live = nullptr; nuc = nullptr; x = xt = dx = sums = nullptr; xtf = nullptr; xsD = nullptr; sumsB = nullptr; dxB = nullptr; capS = 0;
  }
};
#undef OF3_CK
}  // namespace of3dev
#endif
