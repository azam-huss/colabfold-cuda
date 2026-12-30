// Differential 0-ULP parity, adversarial boundary, and performance benchmark suite for grad/protenixcrop.h.
#include "protenixcrop.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Verbatim baseline pxcrop::{tokens, crop} from origin/faster (87a8f991) for exact differential verification.
namespace ref_pxcrop {

using pxcrop::Crop;
using pxcrop::Draws;
using pxcrop::Token;

inline std::vector<Token> tokens(int n, int dense, const int* asym, const std::vector<int>& centre, const std::vector<char>& exists,
                                 const int* uid, const std::vector<double>& xt, const std::vector<double>& gm) {
  std::map<int, int> chainOf; std::vector<Token> out;
  for (int t = 0; t < n; ++t) {
    if (!chainOf.count(asym[t])) { const int k = (int)chainOf.size(); chainOf[asym[t]] = k; }
    Token k{chainOf[asym[t]], {0, 0, 0}, false, -1, 0};
    const int c = centre[t];
    if (c >= 0) { for (int q = 0; q < 3; ++q) k.c[q] = (float)xt[(size_t)c * 3 + q]; k.resolved = gm[c] > 0; k.uid = uid[c]; }
    for (int s = 0; s < dense; ++s) if (exists[(size_t)t * dense + s]) { ++k.atoms; if (k.uid < 0) k.uid = uid[(size_t)t * dense + s]; }
    out.push_back(k);
  }
  return out;
}

inline Crop crop(const std::vector<Token>& tok, int cropSize, const std::vector<int>& refChains, Draws& D,
                 const std::vector<double>& weights = {0.2, 0.4, 0.4}) {
  const int n = (int)tok.size();
  static const char* names[3] = {"ContiguousCropping", "SpatialCropping", "SpatialInterfaceCropping"};
  Crop out; const int method = D.choice(weights);
  if (method < 0 || method >= 3) throw std::runtime_error("Invalid crop method index");
  out.method = names[method];
  std::map<int, int> uidAtoms; for (const auto& t : tok) uidAtoms[t.uid] += t.atoms;
  if (method == 0) {
    if (tok.empty()) throw std::runtime_error("No tokens to crop");
    std::vector<int> chains;
    for (const auto& t : tok) {
      if (t.chain < 0) throw std::runtime_error("Negative chain index");
      chains.push_back(t.chain);
    }
    std::vector<int> uniq(chains); std::sort(uniq.begin(), uniq.end()); uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    std::map<int, int> len; for (int c : chains) ++len[c];
    std::vector<int> offset; for (int c : uniq) offset.push_back((int)(std::find(chains.begin(), chains.end(), c) - chains.begin()));
    std::map<int, std::pair<int, int>> span; std::map<int, int> count;
    for (int t = 0; t < n; ++t) if (tok[t].uid >= 0) {
      auto it = span.find(tok[t].uid); if (it == span.end()) span[tok[t].uid] = {t, t}; else it->second.second = t; ++count[tok[t].uid];
    }
    std::vector<int> first(n), last(n); std::vector<char> metal(n, 0);
    for (int t = 0; t < n; ++t) {
      if (tok[t].uid >= 0) {
        first[t] = span[tok[t].uid].first; last[t] = span[tok[t].uid].second;
        if (count[tok[t].uid] == 1 && len[tok[t].chain] == 1) metal[t] = uidAtoms[tok[t].uid] == 1;
      } else {
        first[t] = t; last[t] = t;
      }
    }
    auto qualify = [&](int size, int minSize, int added) { return size >= minSize && size + added <= cropSize; };
    auto ends = [&](int s, int e, int minSize, int added) -> std::pair<int, int> {
      if (s == e) return {s, e};
      int ls = s, rs = s; bool sm = false;
      if (first[s] != s) { sm = true; ls = first[s]; rs = last[s] + 1; }
      int le = e, re = e; bool em = false;
      if (e > 0 && last[e - 1] != e - 1) { em = true; le = first[e - 1]; re = last[e - 1] + 1; }
      if (!sm && !em) return {s, e};
      if (sm && em) { sm = false; s = ls; }
      if (!sm && em) {
        const bool lok = qualify(le - s, minSize, added), rok = qualify(re - s, minSize, added);
        if (lok && rok) return {s, D.randint(0, 2) == 0 ? le : re};
        if (lok) return {s, le};
        if (rok) return {s, re};
        int ep = le;
        while (ep - s + added > cropSize) { if (ep > s) ep = first[ep - 1]; else break; }
        return {s, ep};
      }
      const bool lok = qualify(e - ls, minSize, added), rok = qualify(e - rs, minSize, added);
      if (lok && rok) return {D.randint(0, 2) == 0 ? ls : rs, e};
      if (lok) return {ls, e};
      if (rok) return {rs, e};
      return {rs, e};
    };
    const std::vector<int> order = D.randperm((int)uniq.size());
    int added = 0, remaining = n; for (int t = 0; t < n; ++t) remaining -= metal[t];
    std::vector<int> keep;
    for (int i : order) {
      if (added >= cropSize) break;
      if (metal[offset[i]]) continue;
      const int L = len[uniq[i]];
      remaining -= L;
      const int lo = std::min(L, std::max(0, cropSize - (added + remaining))), hi = std::min(cropSize - added, L);
      const int size0 = D.randint(lo, hi + 1);
      const int start0 = D.randint(0, L - size0 + 1);
      auto [s, e] = ends(offset[i] + start0, offset[i] + start0 + size0, lo, added);
      if (e < s) throw std::runtime_error("invalid crop indices");
      for (int t = s; t < e; ++t) keep.push_back(t);
      added += e - s;
    }
    std::sort(keep.begin(), keep.end());
    if ((int)keep.size() > cropSize) throw std::runtime_error("contiguous crop past its size");
    out.keep = keep; return out;
  }
  std::vector<int> ref;
  for (int t = 0; t < n; ++t) {
    if (tok[t].resolved) {
      for (float x : tok[t].c) if (!std::isfinite(x)) throw std::runtime_error("Non-finite resolved crop centre");
    }
    if (std::count(refChains.begin(), refChains.end(), tok[t].chain)) ref.push_back(t);
  }
  auto distance = [&](int a, int b) {
    double v = 0; for (int k = 0; k < 3; ++k) { const double e = (double)tok[a].c[k] - (double)tok[b].c[k]; v += e * e; }
    return (float)std::sqrt(v);
  };
  std::vector<int> rows;
  if (method == 2) {
    for (int r = 0; r < (int)ref.size(); ++r) {
      const int a = ref[r]; bool hit = false;
      if (tok[a].resolved) for (int b = 0; b < n && !hit; ++b) hit = tok[b].resolved && tok[b].chain != tok[a].chain && distance(a, b) < 15.0f;
      if (hit) rows.push_back(r);
    }
    if (rows.empty() && refChains.size() == 1) for (int r = 0; r < (int)ref.size(); ++r) if (tok[ref[r]].resolved) rows.push_back(r);
  } else
    for (int r = 0; r < (int)ref.size(); ++r) if (tok[ref[r]].resolved) rows.push_back(r);
  if (rows.empty()) throw std::runtime_error("No resolved atoms in reference tokens!");
  const int row = rows[D.randint(0, (int)rows.size())], a = ref[row];
  out.reference = a;
  std::vector<std::pair<float, int>> by(n);
  for (int b = 0; b < n; ++b) {
    const float d = tok[b].resolved ? distance(a, b) : std::numeric_limits<float>::infinity();
    by[b] = {d + (float)b * 1e-3f, b};
  }
  const int k = std::min(cropSize, n);
  std::stable_sort(by.begin(), by.end(), [](const auto& p, const auto& q) { return p.first < q.first; });
  std::vector<int> keep; for (int i = 0; i < k; ++i) keep.push_back(by[i].second);
  std::sort(keep.begin(), keep.end());
  std::vector<char> in(n, 0); for (int t : keep) in[t] = 1;
  std::set<int> outside; for (int t = 0; t < n; ++t) if (!in[t] && tok[t].uid >= 0) outside.insert(tok[t].uid);
  std::vector<int> kept; for (int t : keep) if (tok[t].uid < 0 || !outside.count(tok[t].uid)) kept.push_back(t);
  out.keep = kept; return out;
}

}  // namespace ref_pxcrop

struct LoggedDraws {
  std::mt19937_64 rng;
  int fixedMethod = -1;
  std::vector<uint64_t> trace;

  explicit LoggedDraws(uint64_t seed, int method = -1) : rng(seed), fixedMethod(method) {}

  pxcrop::Draws make() {
    pxcrop::Draws D;
    D.choice = [this](const std::vector<double>& w) -> int {
      trace.push_back(0xC0000000ull | (uint64_t)w.size());
      if (fixedMethod != -1) return fixedMethod;
      std::discrete_distribution<int> dist(w.begin(), w.end());
      return dist(rng);
    };
    D.randint = [this](int lo, int hi) -> int {
      trace.push_back(0xD0000000ull);
      trace.push_back(((uint64_t)(uint32_t)lo << 32) | (uint32_t)hi);
      if (hi <= lo) return lo;
      std::uniform_int_distribution<int> dist(lo, hi - 1);
      return dist(rng);
    };
    D.randperm = [this](int m) -> std::vector<int> {
      trace.push_back(0xA0000000ull | (uint64_t)(uint32_t)m);
      std::vector<int> p((size_t)std::max(0, m));
      for (int i = 0; i < m; ++i) p[(size_t)i] = i;
      std::shuffle(p.begin(), p.end(), rng);
      return p;
    };
    return D;
  }
};

static void assertCropParity(const char* label, const std::vector<pxcrop::Token>& tok, int cropSize,
                             const std::vector<int>& refChains, uint64_t seed, int method) {
  LoggedDraws logRef(seed, method), logNew(seed, method);
  auto dRef = logRef.make();
  auto dNew = logNew.make();

  bool threwRef = false, threwNew = false;
  std::string errRef, errNew;
  pxcrop::Crop cRef, cNew;
  try {
    cRef = ref_pxcrop::crop(tok, cropSize, refChains, dRef);
  } catch (const std::exception& e) {
    threwRef = true;
    errRef = e.what();
  }
  try {
    cNew = pxcrop::crop(tok, cropSize, refChains, dNew);
  } catch (const std::exception& e) {
    threwNew = true;
    errNew = e.what();
  }

  if (threwRef != threwNew) {
    std::fprintf(stderr, "FAIL %s (method=%d): throw mismatch ref=%d (%s) vs new=%d (%s)\n",
                 label, method, (int)threwRef, errRef.c_str(), (int)threwNew, errNew.c_str());
    std::exit(1);
  }
  if (logRef.trace != logNew.trace) {
    std::fprintf(stderr, "FAIL %s (method=%d): RNG draw call trace diverged (sizes %zu vs %zu)\n",
                 label, method, logRef.trace.size(), logNew.trace.size());
    std::exit(1);
  }
  if (threwRef) return;

  if (cRef.method != cNew.method || cRef.reference != cNew.reference || cRef.keep != cNew.keep) {
    std::fprintf(stderr, "FAIL %s (method=%d): output mismatch ref(ref=%d, keep=%zu) vs new(ref=%d, keep=%zu)\n",
                 label, method, cRef.reference, cRef.keep.size(), cNew.reference, cNew.keep.size());
    std::exit(1);
  }
}

static std::vector<pxcrop::Token> buildSyntheticEntry(uint64_t seed, int nChains, int resPerChain,
                                                      int nLigands, int ligAtoms, int nMetals) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> N(0.0, 1.0);
  std::uniform_real_distribution<double> U(0.0, 1.0);

  const int dense = 8;
  std::vector<int> asym, centre, uid;
  std::vector<char> exists;
  std::vector<double> xt, gm;
  int nextUid = 0;

  auto appendTok = [&](int ch, double x, double y, double z, bool res, int u, int nAt) {
    const int t = (int)asym.size();
    asym.push_back(ch);
    centre.push_back(nAt > 0 ? t * dense : -1);
    exists.resize((size_t)(t + 1) * dense, 0);
    uid.resize((size_t)(t + 1) * dense, -1);
    xt.resize((size_t)(t + 1) * dense * 3, 0.0);
    gm.resize((size_t)(t + 1) * dense, 0.0);
    for (int s = 0; s < std::min(nAt, dense); ++s) {
      const size_t sl = (size_t)t * dense + (size_t)s;
      exists[sl] = 1;
      uid[sl] = u;
      xt[sl * 3 + 0] = x + 0.5 * s;
      xt[sl * 3 + 1] = y - 0.3 * s;
      xt[sl * 3 + 2] = z + 0.2 * s;
      gm[sl] = res ? 1.0 : 0.0;
    }
  };

  for (int c = 0; c < nChains; ++c) {
    // Place chains along neighboring patches so realistic ~15 A inter-chain interfaces form.
    const double cx = (c % 3) * 14.0;
    const double cy = ((c / 3) % 3) * 14.0;
    const double cz = (c / 9) * 14.0;
    for (int r = 0; r < resPerChain; ++r) {
      const double ang = 0.35 * r;
      const double px = cx + 9.0 * std::cos(ang) + 0.5 * N(rng);
      const double py = cy + 9.0 * std::sin(ang) + 0.5 * N(rng);
      const double pz = cz + 0.45 * r + 0.5 * N(rng);
      const bool resolved = U(rng) > 0.06;
      // Occasionally emit multi-token modified residues sharing one uid or empty uid == -1 tokens.
      if (r % 29 == 0 && r + 2 < resPerChain) {
        const int sharedUid = nextUid++;
        for (int k = 0; k < 3; ++k) appendTok(c * 10 + 3, px + k * 1.4, py, pz, resolved, sharedUid, 1);
        r += 2;
      } else if (r % 47 == 0) {
        appendTok(c * 10 + 3, px, py, pz, false, -1, 0);
      } else {
        appendTok(c * 10 + 3, px, py, pz, resolved, nextUid++, 5 + (r % 4));
      }
    }
  }
  for (int l = 0; l < nLigands; ++l) {
    const int ch = 1000 + l;
    const int u = nextUid++;
    const double lx = (l % 3) * 12.0 + 3.0, ly = ((l / 3) % 3) * 12.0 + 3.0, lz = 6.0;
    for (int a = 0; a < ligAtoms; ++a) {
      appendTok(ch, lx + 1.3 * std::cos(a), ly + 1.3 * std::sin(a), lz + 0.3 * a, U(rng) > 0.05, u, 1);
    }
  }
  for (int m = 0; m < nMetals; ++m) {
    appendTok(2000 + m, 4.0 * m, 4.0, 4.0, true, nextUid++, 1);
  }

  const auto tRef = ref_pxcrop::tokens((int)asym.size(), dense, asym.data(), centre, exists, uid.data(), xt, gm);
  const auto tNew = pxcrop::tokens((int)asym.size(), dense, asym.data(), centre, exists, uid.data(), xt, gm);
  assert(tRef.size() == tNew.size());
  for (size_t i = 0; i < tRef.size(); ++i) {
    if (tRef[i].chain != tNew[i].chain || tRef[i].c != tNew[i].c || tRef[i].resolved != tNew[i].resolved ||
        tRef[i].uid != tNew[i].uid || tRef[i].atoms != tNew[i].atoms) {
      std::fprintf(stderr, "FAIL pxcrop::tokens mismatch at index %zu\n", i);
      std::exit(1);
    }
  }
  return tNew;
}

int main(int argc, char** argv) {
  {
    // Exercise tokens() as well as crop(). First-seen chain IDs must survive
    // growing the lookup table and revisiting earlier IDs out of order.
    constexpr int n = 134, dense = 2;
    std::vector<int> asym(n), centre(n), uid(n * dense, -1);
    std::vector<char> exists(n * dense, 1);
    std::vector<double> xyz(n * dense * 3, 0.), gm(n * dense, 1.);
    for (int i = 0; i < n; ++i) {
      asym[i] = INT_MAX - i;
      centre[i] = (i % 5) ? i * dense : -1;
      uid[i * dense + 1] = i;
      exists[i * dense] = (i % 5) != 0;
      gm[i * dense] = (i % 3) != 0;
      xyz[i * dense * 3 + 1] = i * 0.125;
    }
    asym[0] = asym[132] = INT_MIN;
    asym[131] = asym[133] = asym[130];
    const auto a = ref_pxcrop::tokens(n, dense, asym.data(), centre, exists, uid.data(), xyz, gm);
    const auto b = pxcrop::tokens(n, dense, asym.data(), centre, exists, uid.data(), xyz, gm);
    if (a.size() != b.size()) return 1;
    for (size_t i = 0; i < a.size(); ++i) {
      if (a[i].chain != b[i].chain || a[i].c != b[i].c || a[i].resolved != b[i].resolved ||
          a[i].uid != b[i].uid || a[i].atoms != b[i].atoms) {
        std::fprintf(stderr, "FAIL token construction at %zu\n", i);
        return 1;
      }
    }
    const std::vector<pxcrop::Token> one = {{0, {0.f, 0.f, 0.f}, true, 101, 1}};
    for (int m : {0, 1, 2}) {
      assertCropParity("empty", {}, 1, {0}, 401, m);
      assertCropParity("singleton", one, 1, {0}, 402, m);
    }
    assertCropParity("no_interface_multi_ref", one, 1, {0, 1}, 403, 2);
  }
  std::printf("Running adversarial & IEEE-754 15.0f boundary tests for protenixcrop.h...\n");

  // 1. Exact IEEE-754 float32 15.0f interface threshold & voxel cell boundary (15.0625 A) test.
  {
    const float below15 = std::nextafter(15.0f, 0.0f);
    const float exact15 = 15.0f;
    const float above15 = std::nextafter(15.0f, 16.0f);
    for (float off : {-30.125f, -15.0625f, -0.001f, 0.0f, 0.001f, 15.0624f, 15.0625f, 15.0626f}) {
      for (float d : {below15, exact15, above15, 14.999999f, 15.000001f}) {
        std::vector<pxcrop::Token> tok = {
            {0, {off, off, off}, true, 0, 4},
            {1, {off + d, off, off}, true, 1, 4},
            {0, {off + 50.0f, off, off}, true, 2, 4},
        };
        assertCropParity("ieee_15A_x", tok, 2, {0, 1}, 123, 2);
        // Diagonal 3D vector right around 15.0f across 3 voxel cell boundaries
        const float diag = d / std::sqrt(3.0f);
        std::vector<pxcrop::Token> tokDiag = {
            {0, {off, off, off}, true, 0, 4},
            {1, {off + diag, off - diag, off + diag}, true, 1, 4},
            {1, {off + 40.0f, off, off}, true, 2, 4},
        };
        assertCropParity("ieee_15A_diag", tokDiag, 2, {0, 1}, 456, 2);
      }
    }
  }

  // 2. Extreme coordinates (FLT_MAX fallback), INT_MAX / INT_MIN chain & uid, exact distance + 1e-3*b ties, cropSize >= n.
  {
    const float big = 1e20f;
    std::vector<pxcrop::Token> tok = {
        {INT_MAX, {big, 0.f, 0.f}, true, INT_MAX, 3},
        {0, {big + 10.f, 0.f, 0.f}, true, INT_MAX - 1, 3},
        {INT_MAX, {0.f, 0.f, 0.f}, false, -1, 0},
    };
    for (int m : {0, 1, 2}) {
      assertCropParity("extreme_intmax_flt", tok, 2, {INT_MAX, 0}, 789, m);
      assertCropParity("uncropped_k_eq_n", tok, 10, {INT_MAX, 0}, 790, m);
    }

    // Negative chain IDs in spatial/interface modes (allowed there) and rejected in contiguous mode.
    std::vector<pxcrop::Token> negChain = {
        {INT_MIN, {0.f, 0.f, 0.f}, true, 10, 2},
        {-5, {4.f, 0.f, 0.f}, true, 11, 2},
    };
    for (int m : {0, 1, 2}) assertCropParity("negative_chains", negChain, 1, {INT_MIN, -5}, 999, m);

    // Exact float32 key tie: token 0 at d=1.001f (key=1.001f) vs token 1 at d=1.000f (key=1.000f + 1e-3f = 1.001f).
    std::vector<pxcrop::Token> tieTok = {
        {0, {1.001f, 0.f, 0.f}, true, 0, 2},
        {0, {1.000f, 0.f, 0.f}, true, 1, 2},
        {0, {0.000f, 0.f, 0.f}, true, 2, 2},
    };
    for (int cs : {1, 2, 3}) assertCropParity("exact_float_key_tie", tieTok, cs, {0}, 321, 1);
    // Force the origin as anchor on every STL, with one slot left for the tied pair.
    tieTok[2].chain = 1;
    assertCropParity("forced_tie_at_limit", tieTok, 2, {1}, 322, 1);
    tieTok[0].resolved = tieTok[1].resolved = false;
    assertCropParity("unresolved_tie_at_limit", tieTok, 2, {1}, 323, 1);
  }

  // 3. Dense-grid float32 cell-rounding witnesses (negative ox + ref just below 16*k, and visitB boundary/sub-boundary).
  {
    const float w1 = std::nextafter(16.0f, 0.0f);
    const float w2 = -1e-7f;
    const float w3 = 15.99995f;
    const float w4 = -1e-30f;
    const float mins[] = {-1000.0f, -512.0f, -16.0f};
    const float refs[] = {w1, w2, w3, w4};
    for (float lo : mins) {
      for (float hi : refs) {
        for (int axis = 0; axis < 3; ++axis) {
          auto makePt = [&](float v, float other = 0.0f) {
            std::array<float, 3> c = {other, other, other};
            c[axis] = v;
            return c;
          };
          std::vector<pxcrop::Token> tok = {
              {0, makePt(lo), true, 0, 4},
              {0, makePt(hi), true, 1, 4},
              {1, makePt(hi + 0.5f), true, 2, 4},
              {1, makePt(hi - 14.5f), true, 3, 4},
              {1, makePt(lo - 14.5f), true, 4, 4},
              {1, makePt(lo - 16.5f), true, 5, 4},
              {1, makePt(hi + 16.5f), true, 6, 4},
              {1, makePt(std::nextafter(16.0f, 0.0f)), true, 7, 4},
              {1, makePt(16.0f), true, 8, 4},
              {1, makePt(-1e-7f), true, 9, 4},
          };
          assertCropParity("dense_grid_cell_rounding_witness", tok, 4, {0}, 654321, 2);
          // Also flip ref chains so the witness token is the query (visitB) while chain 0 is in refRes.
          assertCropParity("dense_grid_visitB_rounding_witness", tok, 4, {1}, 654322, 2);
        }
      }
    }
    // Exact spread [-1000.0f, 15.99995f] with ref at both extremes and partner within 15 A of 15.99995f.
    std::vector<pxcrop::Token> spread = {
        {0, {-1000.0f, -1000.0f, -1000.0f}, true, 0, 4},
        {0, {15.99995f, 15.99995f, 15.99995f}, true, 1, 4},
        {1, {16.0f, 15.99995f, 15.99995f}, true, 2, 4},
        {1, {std::nextafter(16.0f, 0.0f), 15.99995f, 15.99995f}, true, 3, 4},
        {1, {-1000.0f - 14.0f, -1000.0f, -1000.0f}, true, 4, 4},
    };
    assertCropParity("dense_grid_spread_neg1000_15_99995", spread, 3, {0}, 654323, 2);
  }

  std::printf("Running 600 randomized multi-chain + ligand + metal differential tests across all 3 methods...\n");
  for (int i = 0; i < 200; ++i) {
    const int nCh = 1 + (i % 8);
    const int resPerCh = 12 + ((i * 13) % 90);
    const int nLig = i % 5;
    const int ligAt = 6 + (i % 14);
    const int nMet = i % 4;
    auto tok = buildSyntheticEntry(10000 + (uint64_t)i, nCh, resPerCh, nLig, ligAt, nMet);
    std::vector<int> refCh;
    refCh.push_back(0);
    if (nCh >= 2 && (i % 2 == 0)) refCh.push_back(1);
    if (nCh >= 4 && (i % 5 == 0)) { refCh.push_back(2); refCh.push_back(3); }
    const int cs = (i % 7 == 0) ? ((int)tok.size() + 32) : std::max(1, (int)tok.size() / 3);
    for (int m : {0, 1, 2}) {
      assertCropParity("fuzz_pxcrop", tok, cs, refCh, 50000 + (uint64_t)(i * 3 + m), m);
    }
  }

  std::printf("\nAll 0-ULP differential parity tests PASSED!\n\n");
  if (argc > 1 && std::strcmp(argv[1], "--skip-bench") == 0) return 0;

  struct BenchCase {
    const char* label;
    int nChains;
    int resPerChain;
    int nLig;
    int cropSize;
    int method;
    int reps;
  };
  const BenchCase benches[] = {
      {"Interface crop: 4x384t tetramer + 4 ligands (1592t -> 384t)", 4, 384, 4, 384, 2, 200},
      {"Interface crop: 8x512t octamer + 6 ligands (4180t -> 384t)", 8, 512, 6, 384, 2, 60},
      {"Interface crop: 12x640t 12-mer + 8 ligands (7792t -> 640t)", 12, 640, 8, 640, 2, 25},
      {"Spatial crop: 8x512t octamer + 6 ligands (4180t -> 384t)", 8, 512, 6, 384, 1, 200},
      {"Contiguous crop: 16x256t 16-mer + 8 ligands + 6 metals (4214t -> 384t)", 16, 256, 8, 384, 0, 200},
  };

  std::printf("=== Protenix Crop Pipeline Benchmark (pxcrop::crop) ===\n");
  std::printf("%-70s | %10s | %10s | %8s\n", "Workload", "Ref (ms)", "Opt (ms)", "Speedup");
  std::printf("-----------------------------------------------------------------------+------------+------------+---------\n");
  for (const auto& b : benches) {
    auto tok = buildSyntheticEntry(9001, b.nChains, b.resPerChain, b.nLig, 14, 6);
    std::vector<int> refCh = {0, 1};
    assertCropParity(b.label, tok, b.cropSize, refCh, 777, b.method);

    double bestRef = 1e18, bestOpt = 1e18;
    size_t sink = 0;
    for (int trial = 0; trial < 3; ++trial) {
      {
        LoggedDraws ld(12345, b.method);
        auto d = ld.make();
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < b.reps; ++r) {
          auto c = ref_pxcrop::crop(tok, b.cropSize, refCh, d);
          sink += c.keep.size() + (size_t)(c.reference + 1);
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / b.reps;
        bestRef = std::min(bestRef, ms);
      }
      {
        LoggedDraws ld(12345, b.method);
        auto d = ld.make();
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < b.reps; ++r) {
          auto c = pxcrop::crop(tok, b.cropSize, refCh, d);
          sink += c.keep.size() + (size_t)(c.reference + 1);
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / b.reps;
        bestOpt = std::min(bestOpt, ms);
      }
    }
    if (sink == 123456789ull) std::puts("");
    std::printf("%-70s | %10.3f | %10.3f | %7.2fx\n", b.label, bestRef, bestOpt, bestRef / bestOpt);
  }
  return 0;
}
