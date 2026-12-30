// RoseTTAFold3's truth symmetry resolution on a rollout sample (foundry models/rf3/src/rf3/loss/af3_losses.py), run by
// its confidence stage only (RF3TrainerWithConfidence.training_step: subunit, then residue):
//   subunits   SubunitSymmetryResolution - the molecule instance with the most atoms in the crop is the source; its
//              prediction is Kabsch-aligned (SVD) onto each equivalent truth instance (more than 3 resolved atoms), each
//              alignment a candidate transform; every instance pair's centres - the truth's (instance i's atoms where
//              j is in the crop and i is resolved) moved by the transform, the prediction's (j's in the crop where i is
//              resolved) - give distances; per transform the instances are matched greedily within each entity (the
//              entities in rising order of their modelled atoms, the pair of least distance first, its row and column
//              then struck, each match costed by the distance times the k-th instance's modelled count - as written);
//              the cheapest transform's matching is the truth's relabelling
//   residues   ResidueSymmetryResolution - each automorphism group in turn: of its permutations the one whose
//              distances from the group's atoms to every other atom best match the prediction's (squared difference,
//              unresolved pairs 0, clamped at 15, meaned over every pair) relabels the truth, later groups seeing it
// A molecule is a chain here (asym; RF3 joins covalently bonded chains), its entity the chain's; the instances of one
// entity have the same atoms in the same order (the dense layout, as RF3 assumes its atom arrays are); the automorphisms
// are the example's perms (RDKit's symmetry classes - RF3's are networkx's graph automorphisms, the same here).
#pragma once
#include <algorithm>
#include <cerrno>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDA_ARCH__)
#include <emmintrin.h>
#if defined(__GNUC__) || defined(__clang__)
#include <immintrin.h>
#define RF3SYM_HAS_X86_AVX_DISPATCH 1
#endif
#endif
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDA_ARCH__)
#include <arm_neon.h>
#endif
#include "of3perm.h"

namespace rf3sym {

// a 3x3 SVD by scale-normalized one-sided Jacobi on C (C = U S V^T)
inline void svd3(const double input[3][3], double U[3][3], double S[3], double V[3][3]) {
  double scale = 0;
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
    if (!std::isfinite(input[i][j])) {
      const double nan = std::numeric_limits<double>::quiet_NaN();
      for (int a = 0; a < 3; ++a) { S[a] = nan; for (int b = 0; b < 3; ++b) U[a][b] = V[a][b] = nan; }
      return;
    }
    scale = std::max(scale, std::fabs(input[i][j]));
  }
  if (scale == 0.0) {
    for (int i = 0; i < 3; ++i) { S[i] = 0; for (int j = 0; j < 3; ++j) U[i][j] = V[i][j] = i == j ? 1.0 : 0.0; }
    return;
  }
  double W[3][3];
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) { W[i][j] = input[i][j] / scale; V[i][j] = i == j ? 1.0 : 0.0; }
  for (int sweep = 0; sweep < 60; ++sweep) {
    bool rotated = false;
    for (int p = 0; p < 3; ++p) for (int q = p + 1; q < 3; ++q) {
      double a = 0, b = 0, g = 0;
      for (int i = 0; i < 3; ++i) { a += W[i][p] * W[i][p]; b += W[i][q] * W[i][q]; g += W[i][p] * W[i][q]; }
      if (g * g <= 1e-30 * a * b) continue;
      rotated = true;
      const double th = (b - a) / (2 * g);
      const double t = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::hypot(th, 1.0));
      const double c = 1 / std::hypot(t, 1.0), s = t * c;
      for (int i = 0; i < 3; ++i) { const double wp = W[i][p], wq = W[i][q]; W[i][p] = c * wp - s * wq; W[i][q] = s * wp + c * wq; }
      for (int i = 0; i < 3; ++i) { const double vp = V[i][p], vq = V[i][q]; V[i][p] = c * vp - s * vq; V[i][q] = s * vp + c * vq; }
    }
    if (!rotated) break;
  }
  double colNorm2[3] = {0, 0, 0};
  for (int k = 0; k < 3; ++k) for (int i = 0; i < 3; ++i) colNorm2[k] += W[i][k] * W[i][k];
  int o[3] = {0, 1, 2};
  for (int i = 0; i < 3; ++i) for (int j = i + 1; j < 3; ++j) if (colNorm2[o[j]] > colNorm2[o[i]]) std::swap(o[i], o[j]);
  double Ws[3][3], Vs[3][3];
  for (int k = 0; k < 3; ++k) for (int i = 0; i < 3; ++i) { Ws[i][k] = W[i][o[k]]; Vs[i][k] = V[i][o[k]]; }
  for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) { V[i][k] = Vs[i][k]; U[i][k] = 0; }
  for (int k = 0; k < 3; ++k) {
    double u[3] = {Ws[0][k], Ws[1][k], Ws[2][k]};
    for (int pass = 0; pass < 2; ++pass) {
      for (int j = 0; j < k; ++j) {
        double dot = 0; for (int i = 0; i < 3; ++i) dot += u[i] * U[i][j];
        for (int i = 0; i < 3; ++i) u[i] -= dot * U[i][j];
      }
    }
    double nu = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    if (nu < 1e-14) {   // (a degenerate direction: complete an orthonormal basis from earlier columns)
      S[k] = 0;
      if (k == 0) {
        u[0] = 1; u[1] = 0; u[2] = 0; nu = 1;
      } else if (k == 1) {
        const double e[3] = {std::fabs(U[0][0]) < 0.9 ? 1.0 : 0.0, std::fabs(U[0][0]) < 0.9 ? 0.0 : 1.0, 0.0};
        u[0] = U[1][0] * e[2] - U[2][0] * e[1];
        u[1] = U[2][0] * e[0] - U[0][0] * e[2];
        u[2] = U[0][0] * e[1] - U[1][0] * e[0];
        nu = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
      } else {
        u[0] = U[1][0] * U[2][1] - U[2][0] * U[1][1];
        u[1] = U[2][0] * U[0][1] - U[0][0] * U[2][1];
        u[2] = U[0][0] * U[1][1] - U[1][0] * U[0][1];
        nu = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
      }
    } else {
      S[k] = nu * scale;
    }
    for (int i = 0; i < 3; ++i) U[i][k] = u[i] / nu;
  }
}

// _rms_align(fixed, moving): the moving's mean, R (row vectors times R: x' = (x - mean_moving) R + mean_fixed), the fixed's mean
inline void rmsAlign(const std::vector<std::array<double, 3>>& fixed, const std::vector<std::array<double, 3>>& moving,
                     double mm[3], double R[3][3], double mf[3]) {
  const size_t n = fixed.size();
  for (int q = 0; q < 3; ++q) { mm[q] = 0; mf[q] = 0; }
  if (n == 0) {
    for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) R[i][k] = i == k ? 1.0 : 0.0;
    return;
  }
  for (size_t i = 0; i < n; ++i) for (int q = 0; q < 3; ++q) { mm[q] += moving[i][q] / n; mf[q] += fixed[i][q] / n; }
  double C[3][3] = {{0}};
  for (size_t a = 0; a < n; ++a) for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) C[i][k] += (moving[a][i] - mm[i]) * (fixed[a][k] - mf[k]);
  double U[3][3], S[3], V[3][3];
  svd3(C, U, S, V);
  // (torch's svd returns Vh: R = U Vh = U V^T, its sign fixed by det)
  double Rr[3][3];
  for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) { Rr[i][k] = 0; for (int j = 0; j < 3; ++j) Rr[i][k] += U[i][j] * V[k][j]; }
  const double det = Rr[0][0] * (Rr[1][1] * Rr[2][2] - Rr[1][2] * Rr[2][1]) - Rr[0][1] * (Rr[1][0] * Rr[2][2] - Rr[1][2] * Rr[2][0]) +
                     Rr[0][2] * (Rr[1][0] * Rr[2][1] - Rr[1][1] * Rr[2][0]);
  const double f = det > 0 ? 1 : det < 0 ? -1 : 0;
  for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) R[i][k] = U[i][0] * V[k][0] + U[i][1] * V[k][1] + f * U[i][2] * V[k][2];
}

namespace detail {

// Open-addressed int -> int table safe for all signed int keys (including -1 and INT_MIN).
struct FlatIntMap {
  size_t mask = 0;
  std::vector<int> keys;
  std::vector<int> vals;
  std::vector<uint8_t> used;

  void init(size_t expected) {
    size_t cap = 16;
    while (cap < expected * 2) cap <<= 1;
    mask = cap - 1;
    keys.assign(cap, 0);
    vals.assign(cap, 0);
    used.assign(cap, 0);
  }

  static size_t hashInt(int k, size_t mask) {
    uint64_t x = (uint32_t)k;
    x = (x ^ (x >> 16)) * 0x45d9f3bULL;
    x = (x ^ (x >> 16));
    return (size_t)x & mask;
  }

  int findOrInsert(int k, int nextVal, bool& inserted) {
    size_t s = hashInt(k, mask);
    while (used[s]) {
      if (keys[s] == k) { inserted = false; return vals[s]; }
      s = (s + 1) & mask;
    }
    used[s] = 1;
    keys[s] = k;
    vals[s] = nextVal;
    inserted = true;
    return nextVal;
  }

  void setOverwrite(int k, int v) {
    size_t s = hashInt(k, mask);
    while (used[s]) {
      if (keys[s] == k) { vals[s] = v; return; }
      s = (s + 1) & mask;
    }
    used[s] = 1;
    keys[s] = k;
    vals[s] = v;
  }

  int find(int k) const {
    if (used.empty()) return -1;
    size_t s = hashInt(k, mask);
    while (used[s]) {
      if (keys[s] == k) return vals[s];
      s = (s + 1) & mask;
    }
    return -1;
  }
};

// Generation-stamped zero-copy string_view -> int open-addressed table (O(1) clear, zero string copies).
struct FlatStrViewMap {
  size_t mask = 0;
  uint32_t curStamp = 0;
  std::vector<std::string_view> keys;
  std::vector<int> vals;
  std::vector<uint32_t> stamps;

  void clearFor(size_t expected) {
    size_t need = 32;
    while (need < expected * 2 + 8) need <<= 1;
    if (stamps.size() < need || curStamp == std::numeric_limits<uint32_t>::max()) {
      keys.resize(need);
      vals.resize(need);
      stamps.assign(need, 0);
      mask = need - 1;
      curStamp = 1;
    } else {
      ++curStamp;
    }
  }

  static size_t hashSv(std::string_view sv, size_t mask) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : sv) { h ^= c; h *= 1099511628211ULL; }
    h ^= h >> 33;
    return (size_t)h & mask;
  }

  void setOverwrite(std::string_view k, int v) {
    size_t s = hashSv(k, mask);
    while (stamps[s] == curStamp) {
      if (keys[s] == k) { vals[s] = v; return; }
      s = (s + 1) & mask;
    }
    stamps[s] = curStamp;
    keys[s] = k;
    vals[s] = v;
  }

  bool insertUnique(std::string_view k, int v) {
    size_t s = hashSv(k, mask);
    while (stamps[s] == curStamp) {
      if (keys[s] == k) return false;
      s = (s + 1) & mask;
    }
    stamps[s] = curStamp;
    keys[s] = k;
    vals[s] = v;
    return true;
  }

  int find(std::string_view k) const noexcept {
    if (stamps.empty()) return -1;
    size_t s = hashSv(k, mask);
    while (stamps[s] == curStamp) {
      if (keys[s] == k) return vals[s];
      s = (s + 1) & mask;
    }
    return -1;
  }
};

struct PairSizeHash {
  size_t operator()(const std::pair<int, size_t>& p) const noexcept {
    uint64_t h = (uint64_t)(uint32_t)p.first * 0x9e3779b97f4a7c15ULL ^ (uint64_t)p.second;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return (size_t)h;
  }
};

inline double distPtr3(const double* a, const double* b) {
  double d2 = 0;
  for (int q = 0; q < 3; ++q) {
    const double e = a[q] - b[q];
    d2 += e * e;
  }
  return std::sqrt(d2);
}

inline int effectiveConcurrency() noexcept {
  const int hw = (int)std::max(1u, std::thread::hardware_concurrency());
#if defined(__linux__)
  cpu_set_t cs;
  CPU_ZERO(&cs);
  if (sched_getaffinity(0, sizeof(cs), &cs) == 0) {
    const int aff = CPU_COUNT(&cs);
    return aff > 0 ? std::min(hw, aff) : 1;
  }
#if defined(CPU_ALLOC) && defined(CPU_COUNT_S)
  // A large kernel CPU mask can overflow cpu_set_t even for a one-CPU job.
  int err = errno;
  for (int n = 2 * CPU_SETSIZE; err == EINVAL && n <= (1 << 20); n *= 2) {
    const size_t bytes = CPU_ALLOC_SIZE(n);
    cpu_set_t* set = CPU_ALLOC(n);
    if (!set) break;
    CPU_ZERO_S(bytes, set);
    const int rc = sched_getaffinity(0, bytes, set);
    err = errno;
    const int aff = rc == 0 ? CPU_COUNT_S(bytes, set) : 0;
    CPU_FREE(set);
    if (rc == 0) return aff > 0 ? std::min(hw, aff) : 1;
  }
#endif
  return 1;
#else
  return hw;
#endif
}

// Reusable spin-first worker team capped to effective CPU affinity to avoid OS scheduler preemption stalls.
// Every multi-thread dispatch acts as a full generation barrier across all T - 1 helpers so variable useT
// across consecutive batches can never straddle generations or race on fnPtr / caller stack state.
struct ResidueWorkerTeam {
  int T = 1;
  uint64_t curGen = 0;
  // Packed (gen << 16) | useT; useT == 0 with gen > 0 signals shutdown.
  std::atomic<uint64_t> state{0};
  std::atomic<int> doneCnt{0};
  const std::function<void(int, int)>* fnPtr = nullptr;
  std::vector<std::thread> workers;
  std::vector<std::exception_ptr> errors;

  static inline void cpuPause() noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
    asm volatile("pause" ::: "memory");
#endif
  }

  explicit ResidueWorkerTeam(int maxThreads, bool capToHw = true) {
    const int hw = effectiveConcurrency();
    T = std::max(1, capToHw ? std::min(maxThreads, hw) : maxThreads);
    if (T <= 1) return;
    errors.resize((size_t)T);
    workers.reserve((size_t)(T - 1));
    for (int t = 1; t < T; ++t) {
      auto worker = [this, t] {
        uint64_t seenGen = 0;
        while (true) {
          uint64_t s = state.load(std::memory_order_acquire);
          int spins = 0;
          while ((s >> 16) == seenGen) {
            if (++spins < 4096) cpuPause();
            else std::this_thread::yield();
            s = state.load(std::memory_order_acquire);
          }
          seenGen = (s >> 16);
          const int useT = (int)(s & 0xffffu);
          if (useT == 0) return;
          if (t < useT) {
            (*fnPtr)(t, useT);
          }
          doneCnt.fetch_add(1, std::memory_order_acq_rel);
        }
      };
      try { workers.emplace_back(worker); }
      catch (...) { T = t; break; }  // the caller plus the helpers that started
    }
  }

  ~ResidueWorkerTeam() {
    if (T <= 1) return;
    ++curGen;
    state.store(curGen << 16, std::memory_order_release);
    for (auto& w : workers) w.join();
  }

  template <class F>
  void run(int requestedT, const F& f) {
    const int useT = std::min(requestedT, T);
    if (useT <= 1) {
      f(0, 1);
      return;
    }
    // A worker cannot throw through std::thread. The caller must also
    // keep wrap and the batch alive until every helper has acknowledged it.
    std::function<void(int, int)> wrap = [&](int tid, int tot) noexcept {
      try { f(tid, tot); }
      catch (...) { errors[(size_t)tid] = std::current_exception(); }
    };
    fnPtr = &wrap;
    doneCnt.store(0, std::memory_order_relaxed);
    ++curGen;
    state.store((curGen << 16) | (uint64_t)(useT & 0xffff), std::memory_order_release);
    wrap(0, useT);
    int spins = 0;
    while (doneCnt.load(std::memory_order_acquire) < T - 1) {
      if (++spins < 4096) cpuPause();
      else std::this_thread::yield();
    }
    fnPtr = nullptr;
    for (int t = 0; t < useT; ++t) if (errors[(size_t)t]) {
      auto error = errors[(size_t)t];
      std::fill(errors.begin(), errors.end(), std::exception_ptr{});
      std::rethrow_exception(error);
    }
  }
};

// L1-cached SIMD kernels for bounded-finite residue symmetry distance & clamped error evaluation.
constexpr size_t RES_TILE = 256;

inline void accumSwap2Scalar(const double p0[3], const double p1[3], const double t0[3], const double t1[3],
                             const double* __restrict__ ax0, const double* __restrict__ ax1, const double* __restrict__ ax2,
                             const double* __restrict__ axt0, const double* __restrict__ axt1, const double* __restrict__ axt2,
                             size_t len, double& s0, double& s1) noexcept {
  double a0 = 0, b0 = 0, a1 = 0, b1 = 0;
  size_t i = 0;
  for (; i + 2 <= len; i += 2) {
    for (size_t k = 0; k < 2; ++k) {
      const size_t idx = i + k;
      const double rx = ax0[idx], ry = ax1[idx], rz = ax2[idx];
      const double tx = axt0[idx], ty = axt1[idx], tz = axt2[idx];
      const double dp0 = std::sqrt((p0[0] - rx) * (p0[0] - rx) + (p0[1] - ry) * (p0[1] - ry) + (p0[2] - rz) * (p0[2] - rz));
      const double dp1 = std::sqrt((p1[0] - rx) * (p1[0] - rx) + (p1[1] - ry) * (p1[1] - ry) + (p1[2] - rz) * (p1[2] - rz));
      const double dt0 = std::sqrt((t0[0] - tx) * (t0[0] - tx) + (t0[1] - ty) * (t0[1] - ty) + (t0[2] - tz) * (t0[2] - tz));
      const double dt1 = std::sqrt((t1[0] - tx) * (t1[0] - tx) + (t1[1] - ty) * (t1[1] - ty) + (t1[2] - tz) * (t1[2] - tz));
      const double v00 = (dp0 - dt0) * (dp0 - dt0), v11 = (dp1 - dt1) * (dp1 - dt1);
      const double v01 = (dp0 - dt1) * (dp0 - dt1), v10 = (dp1 - dt0) * (dp1 - dt0);
      const double c0 = (v00 > 15.0 ? 15.0 : v00) + (v11 > 15.0 ? 15.0 : v11);
      const double c1 = (v01 > 15.0 ? 15.0 : v01) + (v10 > 15.0 ? 15.0 : v10);
      if (k == 0) { a0 += c0; a1 += c1; } else { b0 += c0; b1 += c1; }
    }
  }
  for (; i < len; ++i) {
    const double rx = ax0[i], ry = ax1[i], rz = ax2[i];
    const double tx = axt0[i], ty = axt1[i], tz = axt2[i];
    const double dp0 = std::sqrt((p0[0] - rx) * (p0[0] - rx) + (p0[1] - ry) * (p0[1] - ry) + (p0[2] - rz) * (p0[2] - rz));
    const double dp1 = std::sqrt((p1[0] - rx) * (p1[0] - rx) + (p1[1] - ry) * (p1[1] - ry) + (p1[2] - rz) * (p1[2] - rz));
    const double dt0 = std::sqrt((t0[0] - tx) * (t0[0] - tx) + (t0[1] - ty) * (t0[1] - ty) + (t0[2] - tz) * (t0[2] - tz));
    const double dt1 = std::sqrt((t1[0] - tx) * (t1[0] - tx) + (t1[1] - ty) * (t1[1] - ty) + (t1[2] - tz) * (t1[2] - tz));
    const double v00 = (dp0 - dt0) * (dp0 - dt0), v11 = (dp1 - dt1) * (dp1 - dt1);
    const double v01 = (dp0 - dt1) * (dp0 - dt1), v10 = (dp1 - dt0) * (dp1 - dt0);
    a0 += (v00 > 15.0 ? 15.0 : v00) + (v11 > 15.0 ? 15.0 : v11);
    a1 += (v01 > 15.0 ? 15.0 : v01) + (v10 > 15.0 ? 15.0 : v10);
  }
  s0 += a0 + b0;
  s1 += a1 + b1;
}

#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDA_ARCH__)
inline void accumSwap2Neon(const double p0[3], const double p1[3], const double t0[3], const double t1[3],
                           const double* __restrict__ ax0, const double* __restrict__ ax1, const double* __restrict__ ax2,
                           const double* __restrict__ axt0, const double* __restrict__ axt1, const double* __restrict__ axt2,
                           size_t len, double& s0, double& s1) noexcept {
  const float64x2_t p0x = vdupq_n_f64(p0[0]), p0y = vdupq_n_f64(p0[1]), p0z = vdupq_n_f64(p0[2]);
  const float64x2_t p1x = vdupq_n_f64(p1[0]), p1y = vdupq_n_f64(p1[1]), p1z = vdupq_n_f64(p1[2]);
  const float64x2_t t0x = vdupq_n_f64(t0[0]), t0y = vdupq_n_f64(t0[1]), t0z = vdupq_n_f64(t0[2]);
  const float64x2_t t1x = vdupq_n_f64(t1[0]), t1y = vdupq_n_f64(t1[1]), t1z = vdupq_n_f64(t1[2]);
  const float64x2_t v15 = vdupq_n_f64(15.0);
  float64x2_t acc0A = vdupq_n_f64(0.0), acc0B = vdupq_n_f64(0.0);
  float64x2_t acc1A = vdupq_n_f64(0.0), acc1B = vdupq_n_f64(0.0);
  auto step2 = [&](size_t off, float64x2_t& a0, float64x2_t& a1) {
    const float64x2_t rx = vld1q_f64(ax0 + off), ry = vld1q_f64(ax1 + off), rz = vld1q_f64(ax2 + off);
    const float64x2_t tx = vld1q_f64(axt0 + off), ty = vld1q_f64(axt1 + off), tz = vld1q_f64(axt2 + off);
    const float64x2_t e0x = vsubq_f64(p0x, rx), e0y = vsubq_f64(p0y, ry), e0z = vsubq_f64(p0z, rz);
    const float64x2_t e1x = vsubq_f64(p1x, rx), e1y = vsubq_f64(p1y, ry), e1z = vsubq_f64(p1z, rz);
    const float64x2_t f0x = vsubq_f64(t0x, tx), f0y = vsubq_f64(t0y, ty), f0z = vsubq_f64(t0z, tz);
    const float64x2_t f1x = vsubq_f64(t1x, tx), f1y = vsubq_f64(t1y, ty), f1z = vsubq_f64(t1z, tz);
    const float64x2_t dp0 = vsqrtq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(e0x, e0x), e0y, e0y), e0z, e0z));
    const float64x2_t dp1 = vsqrtq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(e1x, e1x), e1y, e1y), e1z, e1z));
    const float64x2_t dt0 = vsqrtq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(f0x, f0x), f0y, f0y), f0z, f0z));
    const float64x2_t dt1 = vsqrtq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(f1x, f1x), f1y, f1y), f1z, f1z));
    const float64x2_t d00 = vsubq_f64(dp0, dt0), d11 = vsubq_f64(dp1, dt1);
    const float64x2_t d01 = vsubq_f64(dp0, dt1), d10 = vsubq_f64(dp1, dt0);
    a0 = vaddq_f64(a0, vaddq_f64(vminq_f64(vmulq_f64(d00, d00), v15), vminq_f64(vmulq_f64(d11, d11), v15)));
    a1 = vaddq_f64(a1, vaddq_f64(vminq_f64(vmulq_f64(d01, d01), v15), vminq_f64(vmulq_f64(d10, d10), v15)));
  };
  size_t i = 0;
  for (; i + 4 <= len; i += 4) { step2(i, acc0A, acc1A); step2(i + 2, acc0B, acc1B); }
  for (; i + 2 <= len; i += 2) { step2(i, acc0A, acc1A); }
  s0 += vaddvq_f64(vaddq_f64(acc0A, acc0B));
  s1 += vaddvq_f64(vaddq_f64(acc1A, acc1B));
  if (i < len) accumSwap2Scalar(p0, p1, t0, t1, ax0 + i, ax1 + i, ax2 + i, axt0 + i, axt1 + i, axt2 + i, len - i, s0, s1);
}

inline void distTileRowsNeon(const double (*pts)[3], size_t nRows, const double* __restrict__ ax0,
                             const double* __restrict__ ax1, const double* __restrict__ ax2, size_t len,
                             double* __restrict__ outTile) noexcept {
  size_t r = 0;
  for (; r + 4 <= nRows; r += 4) {
    const float64x2_t x0 = vdupq_n_f64(pts[r][0]), y0 = vdupq_n_f64(pts[r][1]), z0 = vdupq_n_f64(pts[r][2]);
    const float64x2_t x1 = vdupq_n_f64(pts[r + 1][0]), y1 = vdupq_n_f64(pts[r + 1][1]), z1 = vdupq_n_f64(pts[r + 1][2]);
    const float64x2_t x2 = vdupq_n_f64(pts[r + 2][0]), y2 = vdupq_n_f64(pts[r + 2][1]), z2 = vdupq_n_f64(pts[r + 2][2]);
    const float64x2_t x3 = vdupq_n_f64(pts[r + 3][0]), y3 = vdupq_n_f64(pts[r + 3][1]), z3 = vdupq_n_f64(pts[r + 3][2]);
    double *o0 = outTile + r * RES_TILE, *o1 = o0 + RES_TILE, *o2 = o1 + RES_TILE, *o3 = o2 + RES_TILE;
    size_t i = 0;
    for (; i + 2 <= len; i += 2) {
      const float64x2_t rx = vld1q_f64(ax0 + i), ry = vld1q_f64(ax1 + i), rz = vld1q_f64(ax2 + i);
      const float64x2_t dx0 = vsubq_f64(x0, rx), dy0 = vsubq_f64(y0, ry), dz0 = vsubq_f64(z0, rz);
      const float64x2_t dx1 = vsubq_f64(x1, rx), dy1 = vsubq_f64(y1, ry), dz1 = vsubq_f64(z1, rz);
      const float64x2_t dx2 = vsubq_f64(x2, rx), dy2 = vsubq_f64(y2, ry), dz2 = vsubq_f64(z2, rz);
      const float64x2_t dx3 = vsubq_f64(x3, rx), dy3 = vsubq_f64(y3, ry), dz3 = vsubq_f64(z3, rz);
      vst1q_f64(o0 + i, vsqrtq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(dx0, dx0), dy0, dy0), dz0, dz0)));
      vst1q_f64(o1 + i, vsqrtq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(dx1, dx1), dy1, dy1), dz1, dz1)));
      vst1q_f64(o2 + i, vsqrtq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(dx2, dx2), dy2, dy2), dz2, dz2)));
      vst1q_f64(o3 + i, vsqrtq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(dx3, dx3), dy3, dy3), dz3, dz3)));
    }
    for (; i < len; ++i) {
      for (size_t k = 0; k < 4; ++k) {
        const double ex = pts[r + k][0] - ax0[i], ey = pts[r + k][1] - ax1[i], ez = pts[r + k][2] - ax2[i];
        outTile[(r + k) * RES_TILE + i] = std::sqrt(ex * ex + ey * ey + ez * ez);
      }
    }
  }
  for (; r < nRows; ++r) {
    const float64x2_t x0 = vdupq_n_f64(pts[r][0]), y0 = vdupq_n_f64(pts[r][1]), z0 = vdupq_n_f64(pts[r][2]);
    double* o0 = outTile + r * RES_TILE;
    size_t i = 0;
    for (; i + 2 <= len; i += 2) {
      const float64x2_t rx = vld1q_f64(ax0 + i), ry = vld1q_f64(ax1 + i), rz = vld1q_f64(ax2 + i);
      const float64x2_t dx = vsubq_f64(x0, rx), dy = vsubq_f64(y0, ry), dz = vsubq_f64(z0, rz);
      vst1q_f64(o0 + i, vsqrtq_f64(vfmaq_f64(vfmaq_f64(vmulq_f64(dx, dx), dy, dy), dz, dz)));
    }
    for (; i < len; ++i) {
      const double ex = pts[r][0] - ax0[i], ey = pts[r][1] - ax1[i], ez = pts[r][2] - ax2[i];
      o0[i] = std::sqrt(ex * ex + ey * ey + ez * ez);
    }
  }
}

inline double accumPairTileNeon(const double* __restrict__ dp, const double* __restrict__ dt, size_t len) noexcept {
  const float64x2_t v15 = vdupq_n_f64(15.0);
  float64x2_t a = vdupq_n_f64(0.0), b = vdupq_n_f64(0.0);
  size_t i = 0;
  for (; i + 4 <= len; i += 4) {
    const float64x2_t d0 = vsubq_f64(vld1q_f64(dp + i), vld1q_f64(dt + i));
    const float64x2_t d1 = vsubq_f64(vld1q_f64(dp + i + 2), vld1q_f64(dt + i + 2));
    a = vaddq_f64(a, vminq_f64(vmulq_f64(d0, d0), v15));
    b = vaddq_f64(b, vminq_f64(vmulq_f64(d1, d1), v15));
  }
  for (; i + 2 <= len; i += 2) {
    const float64x2_t d0 = vsubq_f64(vld1q_f64(dp + i), vld1q_f64(dt + i));
    a = vaddq_f64(a, vminq_f64(vmulq_f64(d0, d0), v15));
  }
  double sum = vaddvq_f64(vaddq_f64(a, b));
  for (; i < len; ++i) {
    const double d = dp[i] - dt[i], v = d * d;
    sum += v > 15.0 ? 15.0 : v;
  }
  return sum;
}
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDA_ARCH__)
inline void accumSwap2Sse2(const double p0[3], const double p1[3], const double t0[3], const double t1[3],
                           const double* __restrict__ ax0, const double* __restrict__ ax1, const double* __restrict__ ax2,
                           const double* __restrict__ axt0, const double* __restrict__ axt1, const double* __restrict__ axt2,
                           size_t len, double& s0, double& s1) noexcept {
  const __m128d p0x = _mm_set1_pd(p0[0]), p0y = _mm_set1_pd(p0[1]), p0z = _mm_set1_pd(p0[2]);
  const __m128d p1x = _mm_set1_pd(p1[0]), p1y = _mm_set1_pd(p1[1]), p1z = _mm_set1_pd(p1[2]);
  const __m128d t0x = _mm_set1_pd(t0[0]), t0y = _mm_set1_pd(t0[1]), t0z = _mm_set1_pd(t0[2]);
  const __m128d t1x = _mm_set1_pd(t1[0]), t1y = _mm_set1_pd(t1[1]), t1z = _mm_set1_pd(t1[2]);
  const __m128d v15 = _mm_set1_pd(15.0);
  __m128d acc0 = _mm_setzero_pd(), acc1 = _mm_setzero_pd();
  size_t i = 0;
  for (; i + 2 <= len; i += 2) {
    const __m128d rx = _mm_loadu_pd(ax0 + i), ry = _mm_loadu_pd(ax1 + i), rz = _mm_loadu_pd(ax2 + i);
    const __m128d tx = _mm_loadu_pd(axt0 + i), ty = _mm_loadu_pd(axt1 + i), tz = _mm_loadu_pd(axt2 + i);
    const __m128d e0x = _mm_sub_pd(p0x, rx), e0y = _mm_sub_pd(p0y, ry), e0z = _mm_sub_pd(p0z, rz);
    const __m128d e1x = _mm_sub_pd(p1x, rx), e1y = _mm_sub_pd(p1y, ry), e1z = _mm_sub_pd(p1z, rz);
    const __m128d f0x = _mm_sub_pd(t0x, tx), f0y = _mm_sub_pd(t0y, ty), f0z = _mm_sub_pd(t0z, tz);
    const __m128d f1x = _mm_sub_pd(t1x, tx), f1y = _mm_sub_pd(t1y, ty), f1z = _mm_sub_pd(t1z, tz);
    const __m128d dp0 = _mm_sqrt_pd(_mm_add_pd(_mm_add_pd(_mm_mul_pd(e0x, e0x), _mm_mul_pd(e0y, e0y)), _mm_mul_pd(e0z, e0z)));
    const __m128d dp1 = _mm_sqrt_pd(_mm_add_pd(_mm_add_pd(_mm_mul_pd(e1x, e1x), _mm_mul_pd(e1y, e1y)), _mm_mul_pd(e1z, e1z)));
    const __m128d dt0 = _mm_sqrt_pd(_mm_add_pd(_mm_add_pd(_mm_mul_pd(f0x, f0x), _mm_mul_pd(f0y, f0y)), _mm_mul_pd(f0z, f0z)));
    const __m128d dt1 = _mm_sqrt_pd(_mm_add_pd(_mm_add_pd(_mm_mul_pd(f1x, f1x), _mm_mul_pd(f1y, f1y)), _mm_mul_pd(f1z, f1z)));
    const __m128d d00 = _mm_sub_pd(dp0, dt0), d11 = _mm_sub_pd(dp1, dt1);
    const __m128d d01 = _mm_sub_pd(dp0, dt1), d10 = _mm_sub_pd(dp1, dt0);
    acc0 = _mm_add_pd(acc0, _mm_add_pd(_mm_min_pd(_mm_mul_pd(d00, d00), v15), _mm_min_pd(_mm_mul_pd(d11, d11), v15)));
    acc1 = _mm_add_pd(acc1, _mm_add_pd(_mm_min_pd(_mm_mul_pd(d01, d01), v15), _mm_min_pd(_mm_mul_pd(d10, d10), v15)));
  }
  double o0[2], o1[2];
  _mm_storeu_pd(o0, acc0);
  _mm_storeu_pd(o1, acc1);
  s0 += o0[0] + o0[1];
  s1 += o1[0] + o1[1];
  if (i < len) accumSwap2Scalar(p0, p1, t0, t1, ax0 + i, ax1 + i, ax2 + i, axt0 + i, axt1 + i, axt2 + i, len - i, s0, s1);
}

inline void distTileRowsSse2(const double (*pts)[3], size_t nRows, const double* __restrict__ ax0,
                             const double* __restrict__ ax1, const double* __restrict__ ax2, size_t len,
                             double* __restrict__ outTile) noexcept {
  for (size_t r = 0; r < nRows; ++r) {
    const __m128d x0 = _mm_set1_pd(pts[r][0]), y0 = _mm_set1_pd(pts[r][1]), z0 = _mm_set1_pd(pts[r][2]);
    double* o0 = outTile + r * RES_TILE;
    size_t i = 0;
    for (; i + 2 <= len; i += 2) {
      const __m128d dx = _mm_sub_pd(x0, _mm_loadu_pd(ax0 + i));
      const __m128d dy = _mm_sub_pd(y0, _mm_loadu_pd(ax1 + i));
      const __m128d dz = _mm_sub_pd(z0, _mm_loadu_pd(ax2 + i));
      _mm_storeu_pd(o0 + i, _mm_sqrt_pd(_mm_add_pd(_mm_add_pd(_mm_mul_pd(dx, dx), _mm_mul_pd(dy, dy)), _mm_mul_pd(dz, dz))));
    }
    for (; i < len; ++i) {
      const double ex = pts[r][0] - ax0[i], ey = pts[r][1] - ax1[i], ez = pts[r][2] - ax2[i];
      o0[i] = std::sqrt(ex * ex + ey * ey + ez * ez);
    }
  }
}

inline double accumPairTileSse2(const double* __restrict__ dp, const double* __restrict__ dt, size_t len) noexcept {
  const __m128d v15 = _mm_set1_pd(15.0);
  __m128d a = _mm_setzero_pd(), b = _mm_setzero_pd();
  size_t i = 0;
  for (; i + 4 <= len; i += 4) {
    const __m128d d0 = _mm_sub_pd(_mm_loadu_pd(dp + i), _mm_loadu_pd(dt + i));
    const __m128d d1 = _mm_sub_pd(_mm_loadu_pd(dp + i + 2), _mm_loadu_pd(dt + i + 2));
    a = _mm_add_pd(a, _mm_min_pd(_mm_mul_pd(d0, d0), v15));
    b = _mm_add_pd(b, _mm_min_pd(_mm_mul_pd(d1, d1), v15));
  }
  for (; i + 2 <= len; i += 2) {
    const __m128d d0 = _mm_sub_pd(_mm_loadu_pd(dp + i), _mm_loadu_pd(dt + i));
    a = _mm_add_pd(a, _mm_min_pd(_mm_mul_pd(d0, d0), v15));
  }
  double out[2];
  _mm_storeu_pd(out, _mm_add_pd(a, b));
  double sum = out[0] + out[1];
  for (; i < len; ++i) {
    const double d = dp[i] - dt[i], v = d * d;
    sum += v > 15.0 ? 15.0 : v;
  }
  return sum;
}

#if defined(RF3SYM_HAS_X86_AVX_DISPATCH)
__attribute__((target("avx2,fma")))
inline void accumSwap2Avx2Step4(const __m256d& p0x, const __m256d& p0y, const __m256d& p0z,
                                const __m256d& p1x, const __m256d& p1y, const __m256d& p1z,
                                const __m256d& t0x, const __m256d& t0y, const __m256d& t0z,
                                const __m256d& t1x, const __m256d& t1y, const __m256d& t1z,
                                const __m256d& v15,
                                const double* __restrict__ ax0, const double* __restrict__ ax1, const double* __restrict__ ax2,
                                const double* __restrict__ axt0, const double* __restrict__ axt1, const double* __restrict__ axt2,
                                size_t off, __m256d& a0, __m256d& a1) noexcept {
  const __m256d rx = _mm256_loadu_pd(ax0 + off), ry = _mm256_loadu_pd(ax1 + off), rz = _mm256_loadu_pd(ax2 + off);
  const __m256d tx = _mm256_loadu_pd(axt0 + off), ty = _mm256_loadu_pd(axt1 + off), tz = _mm256_loadu_pd(axt2 + off);
  const __m256d e0x = _mm256_sub_pd(p0x, rx), e0y = _mm256_sub_pd(p0y, ry), e0z = _mm256_sub_pd(p0z, rz);
  const __m256d e1x = _mm256_sub_pd(p1x, rx), e1y = _mm256_sub_pd(p1y, ry), e1z = _mm256_sub_pd(p1z, rz);
  const __m256d f0x = _mm256_sub_pd(t0x, tx), f0y = _mm256_sub_pd(t0y, ty), f0z = _mm256_sub_pd(t0z, tz);
  const __m256d f1x = _mm256_sub_pd(t1x, tx), f1y = _mm256_sub_pd(t1y, ty), f1z = _mm256_sub_pd(t1z, tz);
  const __m256d dp0 = _mm256_sqrt_pd(_mm256_fmadd_pd(e0z, e0z, _mm256_fmadd_pd(e0y, e0y, _mm256_mul_pd(e0x, e0x))));
  const __m256d dp1 = _mm256_sqrt_pd(_mm256_fmadd_pd(e1z, e1z, _mm256_fmadd_pd(e1y, e1y, _mm256_mul_pd(e1x, e1x))));
  const __m256d dt0 = _mm256_sqrt_pd(_mm256_fmadd_pd(f0z, f0z, _mm256_fmadd_pd(f0y, f0y, _mm256_mul_pd(f0x, f0x))));
  const __m256d dt1 = _mm256_sqrt_pd(_mm256_fmadd_pd(f1z, f1z, _mm256_fmadd_pd(f1y, f1y, _mm256_mul_pd(f1x, f1x))));
  const __m256d d00 = _mm256_sub_pd(dp0, dt0), d11 = _mm256_sub_pd(dp1, dt1);
  const __m256d d01 = _mm256_sub_pd(dp0, dt1), d10 = _mm256_sub_pd(dp1, dt0);
  a0 = _mm256_add_pd(a0, _mm256_add_pd(_mm256_min_pd(_mm256_mul_pd(d00, d00), v15), _mm256_min_pd(_mm256_mul_pd(d11, d11), v15)));
  a1 = _mm256_add_pd(a1, _mm256_add_pd(_mm256_min_pd(_mm256_mul_pd(d01, d01), v15), _mm256_min_pd(_mm256_mul_pd(d10, d10), v15)));
}

__attribute__((target("avx2,fma")))
inline void accumSwap2Avx2(const double p0[3], const double p1[3], const double t0[3], const double t1[3],
                           const double* __restrict__ ax0, const double* __restrict__ ax1, const double* __restrict__ ax2,
                           const double* __restrict__ axt0, const double* __restrict__ axt1, const double* __restrict__ axt2,
                           size_t len, double& s0, double& s1) noexcept {
  const __m256d p0x = _mm256_set1_pd(p0[0]), p0y = _mm256_set1_pd(p0[1]), p0z = _mm256_set1_pd(p0[2]);
  const __m256d p1x = _mm256_set1_pd(p1[0]), p1y = _mm256_set1_pd(p1[1]), p1z = _mm256_set1_pd(p1[2]);
  const __m256d t0x = _mm256_set1_pd(t0[0]), t0y = _mm256_set1_pd(t0[1]), t0z = _mm256_set1_pd(t0[2]);
  const __m256d t1x = _mm256_set1_pd(t1[0]), t1y = _mm256_set1_pd(t1[1]), t1z = _mm256_set1_pd(t1[2]);
  const __m256d v15 = _mm256_set1_pd(15.0);
  __m256d acc0A = _mm256_setzero_pd(), acc0B = _mm256_setzero_pd();
  __m256d acc1A = _mm256_setzero_pd(), acc1B = _mm256_setzero_pd();
  size_t i = 0;
  for (; i + 8 <= len; i += 8) {
    accumSwap2Avx2Step4(p0x, p0y, p0z, p1x, p1y, p1z, t0x, t0y, t0z, t1x, t1y, t1z, v15, ax0, ax1, ax2, axt0, axt1, axt2, i, acc0A, acc1A);
    accumSwap2Avx2Step4(p0x, p0y, p0z, p1x, p1y, p1z, t0x, t0y, t0z, t1x, t1y, t1z, v15, ax0, ax1, ax2, axt0, axt1, axt2, i + 4, acc0B, acc1B);
  }
  for (; i + 4 <= len; i += 4) {
    accumSwap2Avx2Step4(p0x, p0y, p0z, p1x, p1y, p1z, t0x, t0y, t0z, t1x, t1y, t1z, v15, ax0, ax1, ax2, axt0, axt1, axt2, i, acc0A, acc1A);
  }
  double o0[4], o1[4];
  _mm256_storeu_pd(o0, _mm256_add_pd(acc0A, acc0B));
  _mm256_storeu_pd(o1, _mm256_add_pd(acc1A, acc1B));
  s0 += (o0[0] + o0[1]) + (o0[2] + o0[3]);
  s1 += (o1[0] + o1[1]) + (o1[2] + o1[3]);
  if (i < len) accumSwap2Scalar(p0, p1, t0, t1, ax0 + i, ax1 + i, ax2 + i, axt0 + i, axt1 + i, axt2 + i, len - i, s0, s1);
}

__attribute__((target("avx2,fma")))
inline void distTileRowsAvx2(const double (*pts)[3], size_t nRows, const double* __restrict__ ax0,
                             const double* __restrict__ ax1, const double* __restrict__ ax2, size_t len,
                             double* __restrict__ outTile) noexcept {
  size_t r = 0;
  for (; r + 4 <= nRows; r += 4) {
    const __m256d x0 = _mm256_set1_pd(pts[r][0]), y0 = _mm256_set1_pd(pts[r][1]), z0 = _mm256_set1_pd(pts[r][2]);
    const __m256d x1 = _mm256_set1_pd(pts[r + 1][0]), y1 = _mm256_set1_pd(pts[r + 1][1]), z1 = _mm256_set1_pd(pts[r + 1][2]);
    const __m256d x2 = _mm256_set1_pd(pts[r + 2][0]), y2 = _mm256_set1_pd(pts[r + 2][1]), z2 = _mm256_set1_pd(pts[r + 2][2]);
    const __m256d x3 = _mm256_set1_pd(pts[r + 3][0]), y3 = _mm256_set1_pd(pts[r + 3][1]), z3 = _mm256_set1_pd(pts[r + 3][2]);
    double *o0 = outTile + r * RES_TILE, *o1 = o0 + RES_TILE, *o2 = o1 + RES_TILE, *o3 = o2 + RES_TILE;
    size_t i = 0;
    for (; i + 4 <= len; i += 4) {
      const __m256d rx = _mm256_loadu_pd(ax0 + i), ry = _mm256_loadu_pd(ax1 + i), rz = _mm256_loadu_pd(ax2 + i);
      const __m256d dx0 = _mm256_sub_pd(x0, rx), dy0 = _mm256_sub_pd(y0, ry), dz0 = _mm256_sub_pd(z0, rz);
      const __m256d dx1 = _mm256_sub_pd(x1, rx), dy1 = _mm256_sub_pd(y1, ry), dz1 = _mm256_sub_pd(z1, rz);
      const __m256d dx2 = _mm256_sub_pd(x2, rx), dy2 = _mm256_sub_pd(y2, ry), dz2 = _mm256_sub_pd(z2, rz);
      const __m256d dx3 = _mm256_sub_pd(x3, rx), dy3 = _mm256_sub_pd(y3, ry), dz3 = _mm256_sub_pd(z3, rz);
      _mm256_storeu_pd(o0 + i, _mm256_sqrt_pd(_mm256_fmadd_pd(dz0, dz0, _mm256_fmadd_pd(dy0, dy0, _mm256_mul_pd(dx0, dx0)))));
      _mm256_storeu_pd(o1 + i, _mm256_sqrt_pd(_mm256_fmadd_pd(dz1, dz1, _mm256_fmadd_pd(dy1, dy1, _mm256_mul_pd(dx1, dx1)))));
      _mm256_storeu_pd(o2 + i, _mm256_sqrt_pd(_mm256_fmadd_pd(dz2, dz2, _mm256_fmadd_pd(dy2, dy2, _mm256_mul_pd(dx2, dx2)))));
      _mm256_storeu_pd(o3 + i, _mm256_sqrt_pd(_mm256_fmadd_pd(dz3, dz3, _mm256_fmadd_pd(dy3, dy3, _mm256_mul_pd(dx3, dx3)))));
    }
    for (; i < len; ++i) {
      for (size_t k = 0; k < 4; ++k) {
        const double ex = pts[r + k][0] - ax0[i], ey = pts[r + k][1] - ax1[i], ez = pts[r + k][2] - ax2[i];
        outTile[(r + k) * RES_TILE + i] = std::sqrt(ex * ex + ey * ey + ez * ez);
      }
    }
  }
  for (; r < nRows; ++r) {
    const __m256d x0 = _mm256_set1_pd(pts[r][0]), y0 = _mm256_set1_pd(pts[r][1]), z0 = _mm256_set1_pd(pts[r][2]);
    double* o0 = outTile + r * RES_TILE;
    size_t i = 0;
    for (; i + 4 <= len; i += 4) {
      const __m256d dx = _mm256_sub_pd(x0, _mm256_loadu_pd(ax0 + i));
      const __m256d dy = _mm256_sub_pd(y0, _mm256_loadu_pd(ax1 + i));
      const __m256d dz = _mm256_sub_pd(z0, _mm256_loadu_pd(ax2 + i));
      _mm256_storeu_pd(o0 + i, _mm256_sqrt_pd(_mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)))));
    }
    for (; i < len; ++i) {
      const double ex = pts[r][0] - ax0[i], ey = pts[r][1] - ax1[i], ez = pts[r][2] - ax2[i];
      o0[i] = std::sqrt(ex * ex + ey * ey + ez * ez);
    }
  }
}

__attribute__((target("avx2")))
inline double accumPairTileAvx2(const double* __restrict__ dp, const double* __restrict__ dt, size_t len) noexcept {
  const __m256d v15 = _mm256_set1_pd(15.0);
  __m256d a = _mm256_setzero_pd(), b = _mm256_setzero_pd();
  size_t i = 0;
  for (; i + 8 <= len; i += 8) {
    const __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(dp + i), _mm256_loadu_pd(dt + i));
    const __m256d d1 = _mm256_sub_pd(_mm256_loadu_pd(dp + i + 4), _mm256_loadu_pd(dt + i + 4));
    a = _mm256_add_pd(a, _mm256_min_pd(_mm256_mul_pd(d0, d0), v15));
    b = _mm256_add_pd(b, _mm256_min_pd(_mm256_mul_pd(d1, d1), v15));
  }
  for (; i + 4 <= len; i += 4) {
    const __m256d d0 = _mm256_sub_pd(_mm256_loadu_pd(dp + i), _mm256_loadu_pd(dt + i));
    a = _mm256_add_pd(a, _mm256_min_pd(_mm256_mul_pd(d0, d0), v15));
  }
  double out[4];
  _mm256_storeu_pd(out, _mm256_add_pd(a, b));
  double sum = (out[0] + out[1]) + (out[2] + out[3]);
  for (; i < len; ++i) {
    const double d = dp[i] - dt[i], v = d * d;
    sum += v > 15.0 ? 15.0 : v;
  }
  return sum;
}

__attribute__((target("avx512f,avx512vl")))
inline void accumSwap2Avx512Step8(const __m512d& p0x, const __m512d& p0y, const __m512d& p0z,
                                  const __m512d& p1x, const __m512d& p1y, const __m512d& p1z,
                                  const __m512d& t0x, const __m512d& t0y, const __m512d& t0z,
                                  const __m512d& t1x, const __m512d& t1y, const __m512d& t1z,
                                  const __m512d& v15,
                                  const double* __restrict__ ax0, const double* __restrict__ ax1, const double* __restrict__ ax2,
                                  const double* __restrict__ axt0, const double* __restrict__ axt1, const double* __restrict__ axt2,
                                  size_t off, __m512d& a0, __m512d& a1) noexcept {
  const __m512d rx = _mm512_loadu_pd(ax0 + off), ry = _mm512_loadu_pd(ax1 + off), rz = _mm512_loadu_pd(ax2 + off);
  const __m512d tx = _mm512_loadu_pd(axt0 + off), ty = _mm512_loadu_pd(axt1 + off), tz = _mm512_loadu_pd(axt2 + off);
  const __m512d e0x = _mm512_sub_pd(p0x, rx), e0y = _mm512_sub_pd(p0y, ry), e0z = _mm512_sub_pd(p0z, rz);
  const __m512d e1x = _mm512_sub_pd(p1x, rx), e1y = _mm512_sub_pd(p1y, ry), e1z = _mm512_sub_pd(p1z, rz);
  const __m512d f0x = _mm512_sub_pd(t0x, tx), f0y = _mm512_sub_pd(t0y, ty), f0z = _mm512_sub_pd(t0z, tz);
  const __m512d f1x = _mm512_sub_pd(t1x, tx), f1y = _mm512_sub_pd(t1y, ty), f1z = _mm512_sub_pd(t1z, tz);
  const __m512d dp0 = _mm512_sqrt_pd(_mm512_fmadd_pd(e0z, e0z, _mm512_fmadd_pd(e0y, e0y, _mm512_mul_pd(e0x, e0x))));
  const __m512d dp1 = _mm512_sqrt_pd(_mm512_fmadd_pd(e1z, e1z, _mm512_fmadd_pd(e1y, e1y, _mm512_mul_pd(e1x, e1x))));
  const __m512d dt0 = _mm512_sqrt_pd(_mm512_fmadd_pd(f0z, f0z, _mm512_fmadd_pd(f0y, f0y, _mm512_mul_pd(f0x, f0x))));
  const __m512d dt1 = _mm512_sqrt_pd(_mm512_fmadd_pd(f1z, f1z, _mm512_fmadd_pd(f1y, f1y, _mm512_mul_pd(f1x, f1x))));
  const __m512d d00 = _mm512_sub_pd(dp0, dt0), d11 = _mm512_sub_pd(dp1, dt1);
  const __m512d d01 = _mm512_sub_pd(dp0, dt1), d10 = _mm512_sub_pd(dp1, dt0);
  a0 = _mm512_add_pd(a0, _mm512_add_pd(_mm512_min_pd(_mm512_mul_pd(d00, d00), v15), _mm512_min_pd(_mm512_mul_pd(d11, d11), v15)));
  a1 = _mm512_add_pd(a1, _mm512_add_pd(_mm512_min_pd(_mm512_mul_pd(d01, d01), v15), _mm512_min_pd(_mm512_mul_pd(d10, d10), v15)));
}

__attribute__((target("avx512f,avx512vl")))
inline void accumSwap2Avx512(const double p0[3], const double p1[3], const double t0[3], const double t1[3],
                             const double* __restrict__ ax0, const double* __restrict__ ax1, const double* __restrict__ ax2,
                             const double* __restrict__ axt0, const double* __restrict__ axt1, const double* __restrict__ axt2,
                             size_t len, double& s0, double& s1) noexcept {
  const __m512d p0x = _mm512_set1_pd(p0[0]), p0y = _mm512_set1_pd(p0[1]), p0z = _mm512_set1_pd(p0[2]);
  const __m512d p1x = _mm512_set1_pd(p1[0]), p1y = _mm512_set1_pd(p1[1]), p1z = _mm512_set1_pd(p1[2]);
  const __m512d t0x = _mm512_set1_pd(t0[0]), t0y = _mm512_set1_pd(t0[1]), t0z = _mm512_set1_pd(t0[2]);
  const __m512d t1x = _mm512_set1_pd(t1[0]), t1y = _mm512_set1_pd(t1[1]), t1z = _mm512_set1_pd(t1[2]);
  const __m512d v15 = _mm512_set1_pd(15.0);
  __m512d acc0A = _mm512_setzero_pd(), acc0B = _mm512_setzero_pd();
  __m512d acc1A = _mm512_setzero_pd(), acc1B = _mm512_setzero_pd();
  size_t i = 0;
  for (; i + 16 <= len; i += 16) {
    accumSwap2Avx512Step8(p0x, p0y, p0z, p1x, p1y, p1z, t0x, t0y, t0z, t1x, t1y, t1z, v15, ax0, ax1, ax2, axt0, axt1, axt2, i, acc0A, acc1A);
    accumSwap2Avx512Step8(p0x, p0y, p0z, p1x, p1y, p1z, t0x, t0y, t0z, t1x, t1y, t1z, v15, ax0, ax1, ax2, axt0, axt1, axt2, i + 8, acc0B, acc1B);
  }
  for (; i + 8 <= len; i += 8) {
    accumSwap2Avx512Step8(p0x, p0y, p0z, p1x, p1y, p1z, t0x, t0y, t0z, t1x, t1y, t1z, v15, ax0, ax1, ax2, axt0, axt1, axt2, i, acc0A, acc1A);
  }
  s0 += _mm512_reduce_add_pd(_mm512_add_pd(acc0A, acc0B));
  s1 += _mm512_reduce_add_pd(_mm512_add_pd(acc1A, acc1B));
  if (i < len) accumSwap2Avx2(p0, p1, t0, t1, ax0 + i, ax1 + i, ax2 + i, axt0 + i, axt1 + i, axt2 + i, len - i, s0, s1);
}

__attribute__((target("avx512f,avx512vl")))
inline void distTileRowsAvx512(const double (*pts)[3], size_t nRows, const double* __restrict__ ax0,
                               const double* __restrict__ ax1, const double* __restrict__ ax2, size_t len,
                               double* __restrict__ outTile) noexcept {
  size_t r = 0;
  for (; r + 4 <= nRows; r += 4) {
    const __m512d x0 = _mm512_set1_pd(pts[r][0]), y0 = _mm512_set1_pd(pts[r][1]), z0 = _mm512_set1_pd(pts[r][2]);
    const __m512d x1 = _mm512_set1_pd(pts[r + 1][0]), y1 = _mm512_set1_pd(pts[r + 1][1]), z1 = _mm512_set1_pd(pts[r + 1][2]);
    const __m512d x2 = _mm512_set1_pd(pts[r + 2][0]), y2 = _mm512_set1_pd(pts[r + 2][1]), z2 = _mm512_set1_pd(pts[r + 2][2]);
    const __m512d x3 = _mm512_set1_pd(pts[r + 3][0]), y3 = _mm512_set1_pd(pts[r + 3][1]), z3 = _mm512_set1_pd(pts[r + 3][2]);
    double *o0 = outTile + r * RES_TILE, *o1 = o0 + RES_TILE, *o2 = o1 + RES_TILE, *o3 = o2 + RES_TILE;
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
      const __m512d rx = _mm512_loadu_pd(ax0 + i), ry = _mm512_loadu_pd(ax1 + i), rz = _mm512_loadu_pd(ax2 + i);
      const __m512d dx0 = _mm512_sub_pd(x0, rx), dy0 = _mm512_sub_pd(y0, ry), dz0 = _mm512_sub_pd(z0, rz);
      const __m512d dx1 = _mm512_sub_pd(x1, rx), dy1 = _mm512_sub_pd(y1, ry), dz1 = _mm512_sub_pd(z1, rz);
      const __m512d dx2 = _mm512_sub_pd(x2, rx), dy2 = _mm512_sub_pd(y2, ry), dz2 = _mm512_sub_pd(z2, rz);
      const __m512d dx3 = _mm512_sub_pd(x3, rx), dy3 = _mm512_sub_pd(y3, ry), dz3 = _mm512_sub_pd(z3, rz);
      _mm512_storeu_pd(o0 + i, _mm512_sqrt_pd(_mm512_fmadd_pd(dz0, dz0, _mm512_fmadd_pd(dy0, dy0, _mm512_mul_pd(dx0, dx0)))));
      _mm512_storeu_pd(o1 + i, _mm512_sqrt_pd(_mm512_fmadd_pd(dz1, dz1, _mm512_fmadd_pd(dy1, dy1, _mm512_mul_pd(dx1, dx1)))));
      _mm512_storeu_pd(o2 + i, _mm512_sqrt_pd(_mm512_fmadd_pd(dz2, dz2, _mm512_fmadd_pd(dy2, dy2, _mm512_mul_pd(dx2, dx2)))));
      _mm512_storeu_pd(o3 + i, _mm512_sqrt_pd(_mm512_fmadd_pd(dz3, dz3, _mm512_fmadd_pd(dy3, dy3, _mm512_mul_pd(dx3, dx3)))));
    }
    for (; i < len; ++i) {
      for (size_t k = 0; k < 4; ++k) {
        const double ex = pts[r + k][0] - ax0[i], ey = pts[r + k][1] - ax1[i], ez = pts[r + k][2] - ax2[i];
        outTile[(r + k) * RES_TILE + i] = std::sqrt(ex * ex + ey * ey + ez * ez);
      }
    }
  }
  for (; r < nRows; ++r) {
    const __m512d x0 = _mm512_set1_pd(pts[r][0]), y0 = _mm512_set1_pd(pts[r][1]), z0 = _mm512_set1_pd(pts[r][2]);
    double* o0 = outTile + r * RES_TILE;
    size_t i = 0;
    for (; i + 8 <= len; i += 8) {
      const __m512d dx = _mm512_sub_pd(x0, _mm512_loadu_pd(ax0 + i));
      const __m512d dy = _mm512_sub_pd(y0, _mm512_loadu_pd(ax1 + i));
      const __m512d dz = _mm512_sub_pd(z0, _mm512_loadu_pd(ax2 + i));
      _mm512_storeu_pd(o0 + i, _mm512_sqrt_pd(_mm512_fmadd_pd(dz, dz, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dx, dx)))));
    }
    for (; i < len; ++i) {
      const double ex = pts[r][0] - ax0[i], ey = pts[r][1] - ax1[i], ez = pts[r][2] - ax2[i];
      o0[i] = std::sqrt(ex * ex + ey * ey + ez * ez);
    }
  }
}

__attribute__((target("avx512f,avx512vl")))
inline double accumPairTileAvx512(const double* __restrict__ dp, const double* __restrict__ dt, size_t len) noexcept {
  const __m512d v15 = _mm512_set1_pd(15.0);
  __m512d a = _mm512_setzero_pd(), b = _mm512_setzero_pd();
  size_t i = 0;
  for (; i + 16 <= len; i += 16) {
    const __m512d d0 = _mm512_sub_pd(_mm512_loadu_pd(dp + i), _mm512_loadu_pd(dt + i));
    const __m512d d1 = _mm512_sub_pd(_mm512_loadu_pd(dp + i + 8), _mm512_loadu_pd(dt + i + 8));
    a = _mm512_add_pd(a, _mm512_min_pd(_mm512_mul_pd(d0, d0), v15));
    b = _mm512_add_pd(b, _mm512_min_pd(_mm512_mul_pd(d1, d1), v15));
  }
  for (; i + 8 <= len; i += 8) {
    const __m512d d0 = _mm512_sub_pd(_mm512_loadu_pd(dp + i), _mm512_loadu_pd(dt + i));
    a = _mm512_add_pd(a, _mm512_min_pd(_mm512_mul_pd(d0, d0), v15));
  }
  double sum = _mm512_reduce_add_pd(_mm512_add_pd(a, b));
  for (; i < len; ++i) {
    const double d = dp[i] - dt[i], v = d * d;
    sum += v > 15.0 ? 15.0 : v;
  }
  return sum;
}

inline int x86SimdLevel() noexcept {
  static const int lvl = []() noexcept {
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vl")) return 2;
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) return 1;
    return 0;
  }();
  return lvl;
}
#endif
#endif

inline void accumSwap2Range(const double p0[3], const double p1[3], const double t0[3], const double t1[3],
                            const double* __restrict__ ax0, const double* __restrict__ ax1, const double* __restrict__ ax2,
                            const double* __restrict__ axt0, const double* __restrict__ axt1, const double* __restrict__ axt2,
                            size_t len, double& s0, double& s1) noexcept {
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDA_ARCH__)
  accumSwap2Neon(p0, p1, t0, t1, ax0, ax1, ax2, axt0, axt1, axt2, len, s0, s1);
#elif (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDA_ARCH__)
#if defined(RF3SYM_HAS_X86_AVX_DISPATCH)
  const int lvl = x86SimdLevel();
  if (lvl == 2) { accumSwap2Avx512(p0, p1, t0, t1, ax0, ax1, ax2, axt0, axt1, axt2, len, s0, s1); return; }
  if (lvl == 1) { accumSwap2Avx2(p0, p1, t0, t1, ax0, ax1, ax2, axt0, axt1, axt2, len, s0, s1); return; }
#endif
  accumSwap2Sse2(p0, p1, t0, t1, ax0, ax1, ax2, axt0, axt1, axt2, len, s0, s1);
#else
  accumSwap2Scalar(p0, p1, t0, t1, ax0, ax1, ax2, axt0, axt1, axt2, len, s0, s1);
#endif
}

inline void distTileRows(const double (*pts)[3], size_t nRows, const double* __restrict__ ax0,
                         const double* __restrict__ ax1, const double* __restrict__ ax2, size_t len,
                         double* __restrict__ outTile) noexcept {
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDA_ARCH__)
  distTileRowsNeon(pts, nRows, ax0, ax1, ax2, len, outTile);
#elif (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDA_ARCH__)
#if defined(RF3SYM_HAS_X86_AVX_DISPATCH)
  const int lvl = x86SimdLevel();
  if (lvl == 2) { distTileRowsAvx512(pts, nRows, ax0, ax1, ax2, len, outTile); return; }
  if (lvl == 1) { distTileRowsAvx2(pts, nRows, ax0, ax1, ax2, len, outTile); return; }
#endif
  distTileRowsSse2(pts, nRows, ax0, ax1, ax2, len, outTile);
#else
  for (size_t r = 0; r < nRows; ++r) {
    double* o0 = outTile + r * RES_TILE;
    for (size_t i = 0; i < len; ++i) {
      const double ex = pts[r][0] - ax0[i], ey = pts[r][1] - ax1[i], ez = pts[r][2] - ax2[i];
      o0[i] = std::sqrt(ex * ex + ey * ey + ez * ez);
    }
  }
#endif
}

inline double accumPairTile(const double* __restrict__ dp, const double* __restrict__ dt, size_t len) noexcept {
#if (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDA_ARCH__)
  return accumPairTileNeon(dp, dt, len);
#elif (defined(__x86_64__) || defined(_M_X64)) && !defined(__CUDA_ARCH__)
#if defined(RF3SYM_HAS_X86_AVX_DISPATCH)
  const int lvl = x86SimdLevel();
  if (lvl == 2) return accumPairTileAvx512(dp, dt, len);
  if (lvl == 1) return accumPairTileAvx2(dp, dt, len);
#endif
  return accumPairTileSse2(dp, dt, len);
#else
  double sum = 0;
  for (size_t i = 0; i < len; ++i) {
    const double d = dp[i] - dt[i], v = d * d;
    sum += v > 15.0 ? 15.0 : v;
  }
  return sum;
#endif
}

}  // namespace detail

// the whole entry (P: its tokens' asym and entity, truth, mask and atom names), the crop (keep: whole-entry tokens),
// one sample's prediction over the crop's dense slots (x); writes the crop's truth and mask (xt, gm)
inline void subunits(const of3::PermInput& P, const std::vector<int>& keep, const std::vector<double>& x, std::vector<double>& xt,
                     std::vector<double>& gm, std::map<int, int>* assigned = nullptr) {
  if (assigned) assigned->clear();
  const int D = P.dense;
  if (P.n <= 0 || D <= 0) return;

  // each instance's atoms in order (token, slot), and where each sits in the crop (-1 out)
  std::vector<int> cropAt((size_t)P.n * D, -1);
  for (size_t a = 0; a < keep.size(); ++a) {
    const size_t base = (size_t)keep[a] * D;
    for (int k = 0; k < D; ++k) cropAt[base + k] = (int)(a * D + k);
  }

  // Group slots by asym in a single flat pass without per-atom std::map lookups.
  // Also fuse crop/resolved counting and flag packing per named atom.
  detail::FlatIntMap asymToRaw;
  asymToRaw.init((size_t)P.n);
  std::vector<int> rawAsym, rawFirstEnt;
  std::vector<std::vector<size_t>> rawAtoms;
  std::vector<std::vector<uint8_t>> rawInCrop, rawIsRes;
  std::vector<size_t> rawMc, rawRc;
  rawAsym.reserve(32);
  rawFirstEnt.reserve(32);
  rawAtoms.reserve(32);
  rawInCrop.reserve(32);
  rawIsRes.reserve(32);
  rawMc.reserve(32);
  rawRc.reserve(32);
  for (int t = 0; t < P.n; ++t) {
    const int a = P.asym[t];
    bool ins = false;
    const int rid = asymToRaw.findOrInsert(a, (int)rawAsym.size(), ins);
    if (ins) {
      rawAsym.push_back(a);
      rawFirstEnt.push_back(P.ent[t]);  // (a molecule's entity its first token's)
      rawAtoms.emplace_back();
      rawInCrop.emplace_back();
      rawIsRes.emplace_back();
      rawMc.push_back(0);
      rawRc.push_back(0);
    }
    const size_t base = (size_t)t * D;
    auto& dst = rawAtoms[rid];
    auto& icVec = rawInCrop[rid];
    auto& irVec = rawIsRes[rid];
    size_t mcAdd = 0, rcAdd = 0;
    for (int k = 0; k < D; ++k) {
      const size_t s = base + k;
      if (!P.name[s].empty()) {
        dst.push_back(s);
        const uint8_t ic = cropAt[s] >= 0 ? 1 : 0;
        const uint8_t ir = P.gm[s] > 0 ? 1 : 0;
        icVec.push_back(ic);
        irVec.push_back(ir);
        mcAdd += ic;
        rcAdd += ir;
      }
    }
    rawMc[rid] += mcAdd;
    rawRc[rid] += rcAdd;
  }

  // Only chains with >= 1 named atom enter atomsOf / iids, sorted ascending by asym id to match std::map order.
  std::vector<std::pair<int, int>> nonEmpty;
  nonEmpty.reserve(rawAsym.size());
  for (size_t r = 0; r < rawAsym.size(); ++r) {
    if (!rawAtoms[r].empty()) nonEmpty.push_back({rawAsym[r], (int)r});
  }
  if (nonEmpty.empty()) return;  // no source to align, as for an empty transform list
  std::sort(nonEmpty.begin(), nonEmpty.end(), [](const auto& a, const auto& b) { return a.first < b.first; });

  const int N = (int)nonEmpty.size();
  std::vector<int> iids(N), entOf(N);
  std::vector<std::vector<size_t>> atomsOf(N);
  std::vector<double> nmod(N, 0.0);
  std::vector<size_t> nResolved(N, 0);
  std::vector<std::vector<uint8_t>> isInCrop(N), isRes(N);
  for (int u = 0; u < N; ++u) {
    const int rid = nonEmpty[u].second;
    iids[u] = nonEmpty[u].first;
    entOf[u] = rawFirstEnt[rid];
    atomsOf[u] = std::move(rawAtoms[rid]);
    isInCrop[u] = std::move(rawInCrop[rid]);
    isRes[u] = std::move(rawIsRes[rid]);
    nmod[u] = (double)rawMc[rid];
    nResolved[u] = rawRc[rid];
  }

  // (an entity's instances must have the same atoms, as RF3's atom arrays do: one keyed by its first token's entity and
  // its atom count, so a chain whose atoms differ - a featuriser's chain id over two molecules - is its own)
  std::unordered_map<std::pair<int, size_t>, int, detail::PairSizeHash> keyMap;
  keyMap.reserve((size_t)N * 2);
  std::vector<std::vector<int>> byEnt;
  for (int u = 0; u < N; ++u) {
    auto k = std::make_pair(entOf[u], atomsOf[u].size());
    auto [it, ins] = keyMap.emplace(k, (int)byEnt.size());
    if (ins) byEnt.emplace_back();
    entOf[u] = it->second;
    byEnt[it->second].push_back(u);
  }
  const int nEnt = (int)byEnt.size();

  int srcU = 0;
  for (int u = 1; u < N; ++u) if (nmod[u] > nmod[srcU]) srcU = u;

  auto getT = [&](int u, size_t p) -> std::array<double, 3> {
    const size_t off = atomsOf[u][p] * 3;
    return {P.xt[off], P.xt[off + 1], P.xt[off + 2]};
  };
  auto getX = [&](int u, size_t p) -> std::array<double, 3> {
    const size_t off = (size_t)cropAt[atomsOf[u][p]] * 3;
    return {x[off], x[off + 1], x[off + 2]};
  };

  // the transforms: the source's prediction onto each equivalent truth instance
  struct Xf { double mm[3], R[3][3], mf[3]; };
  std::vector<Xf> xf;
  auto finite3 = [](const std::array<double, 3>& v) {
    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
  };
  auto finiteXf = [](const Xf& f) {
    for (int q = 0; q < 3; ++q) {
      if (!std::isfinite(f.mm[q]) || !std::isfinite(f.mf[q])) return false;
      for (int c = 0; c < 3; ++c) if (!std::isfinite(f.R[q][c])) return false;
    }
    return true;
  };
  std::vector<std::array<double, 3>> fixed, moving;
  const size_t srcLen = atomsOf[srcU].size();
  fixed.reserve(srcLen);
  moving.reserve(srcLen);
  for (int nnU : byEnt[entOf[srcU]]) {
    if (nResolved[nnU] <= 3 || nmod[srcU] <= 3) continue;
    fixed.clear();
    moving.clear();
    const size_t lim = std::min(srcLen, atomsOf[nnU].size());
    for (size_t p = 0; p < lim; ++p) {
      if (!isInCrop[srcU][p] || !isRes[nnU][p]) continue;
      const auto xv = getX(srcU, p), tv = getT(nnU, p);
      if (!finite3(xv) || !finite3(tv)) continue;
      fixed.push_back(xv);
      moving.push_back(tv);
    }
    if (fixed.size() > 3) {
      Xf f;
      rmsAlign(fixed, moving, f.mm, f.R, f.mf);
      if (finiteXf(f)) xf.push_back(f);
    }
  }
  if (xf.empty()) return;  // (nothing to align: the truth as it is)

  // Entities ordered in rising order of their modelled atoms; only entities with nRes > 0 participate in matching.
  std::vector<double> byEquiv(nEnt, 0.0);
  std::vector<int> entNRes(nEnt, 0);
  for (int e = 0; e < nEnt; ++e) {
    for (int u : byEnt[e]) {
      if (nmod[u] > 0) {
        byEquiv[e] += nmod[u];
        ++entNRes[e];
      }
    }
  }
  std::vector<int> order(nEnt);
  for (int e = 0; e < nEnt; ++e) order[e] = e;
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return byEquiv[a] < byEquiv[b]; });

  // Pre-pack per-instance coordinates & bitmasks once per entity so intra-entity centres reuse O(1) centroids when
  // masks cover each other and otherwise iterate only over the compact in-crop positions in exact ascending p order.
  struct EntCentres {
    int nI = 0;
    std::vector<std::array<double, 3>> natC, predC;
    std::vector<uint8_t> hasC;
  };
  std::vector<EntCentres> entC(nEnt);
  std::vector<double> tPack;
  std::vector<uint64_t> resBits, cropBits;
  std::vector<std::array<double, 3>> fullNatC, fullPredC;
  std::vector<std::vector<size_t>> cropPos;
  std::vector<std::vector<double>> xPack;

  for (int e : order) {
    if (entNRes[e] == 0) continue;
    const auto& in = byEnt[e];
    const int nI = (int)in.size();
    const size_t L = atomsOf[in[0]].size();
    const size_t nWords = (L + 63) >> 6;
    auto& ec = entC[e];
    ec.nI = nI;
    ec.natC.resize((size_t)nI * nI);
    ec.predC.resize((size_t)nI * nI);
    ec.hasC.assign((size_t)nI * nI, 0);

    tPack.resize((size_t)nI * L * 3);
    resBits.assign((size_t)nI * nWords, 0);
    cropBits.assign((size_t)nI * nWords, 0);
    fullNatC.resize(nI);
    fullPredC.resize(nI);
    cropPos.resize(nI);
    xPack.resize(nI);

    for (int a = 0; a < nI; ++a) {
      const int u = in[a];
      const auto& sU = atomsOf[u];
      const uint8_t* rU = isRes[u].data();
      const uint8_t* cU = isInCrop[u].data();
      double* tp = &tPack[(size_t)a * L * 3];
      uint64_t* rb = &resBits[(size_t)a * nWords];
      uint64_t* cb = &cropBits[(size_t)a * nWords];
      auto& cpVec = cropPos[a];
      auto& xpVec = xPack[a];
      cpVec.clear();
      xpVec.clear();

      if (nResolved[u] > 0) {
        double sn[3] = {0, 0, 0}, cn = 0;
        for (size_t p = 0; p < L; ++p) {
          const size_t offT = sU[p] * 3;
          tp[p * 3 + 0] = P.xt[offT + 0];
          tp[p * 3 + 1] = P.xt[offT + 1];
          tp[p * 3 + 2] = P.xt[offT + 2];
          if (rU[p]) {
            rb[p >> 6] |= (uint64_t(1) << (p & 63));
            sn[0] += tp[p * 3 + 0];
            sn[1] += tp[p * 3 + 1];
            sn[2] += tp[p * 3 + 2];
            cn += 1;
          }
        }
        if (cn > 0) fullNatC[a] = {sn[0] / cn, sn[1] / cn, sn[2] / cn};
      }

      if (nmod[u] > 0) {
        const size_t mc = (size_t)nmod[u];
        cpVec.reserve(mc);
        xpVec.reserve(mc * 3);
        double sp[3] = {0, 0, 0}, cp = 0;
        for (size_t p = 0; p < L; ++p) {
          if (!cU[p]) continue;
          cb[p >> 6] |= (uint64_t(1) << (p & 63));
          cpVec.push_back(p);
          const size_t offX = (size_t)cropAt[sU[p]] * 3;
          const double x0 = x[offX + 0], x1 = x[offX + 1], x2 = x[offX + 2];
          xpVec.push_back(x0);
          xpVec.push_back(x1);
          xpVec.push_back(x2);
          sp[0] += x0;
          sp[1] += x1;
          sp[2] += x2;
          cp += 1;
        }
        if (cp > 0) fullPredC[a] = {sp[0] / cp, sp[1] / cp, sp[2] / cp};
      }
    }

    for (int a = 0; a < nI; ++a) {
      const int u = in[a];
      if (nResolved[u] == 0) continue;
      const double* tp = &tPack[(size_t)a * L * 3];
      const uint8_t* rU = isRes[u].data();
      const uint64_t* rb = &resBits[(size_t)a * nWords];
      for (int b = 0; b < nI; ++b) {
        const int v = in[b];
        if (!(nmod[v] > 0)) continue;
        const auto& cpVec = cropPos[b];
        const size_t mc = cpVec.size();
        const double* xp = xPack[b].data();
        const uint64_t* cb = &cropBits[(size_t)b * nWords];
        const size_t pairIdx = (size_t)a * nI + b;

        bool allCropResolved = true;
        for (size_t w = 0; w < nWords; ++w) {
          if ((cb[w] & ~rb[w]) != 0) { allCropResolved = false; break; }
        }
        if (allCropResolved) {
          ec.hasC[pairIdx] = 1;
          ec.predC[pairIdx] = fullPredC[b];
          if (mc == L) {
            ec.natC[pairIdx] = fullNatC[a];
          } else {
            double sn[3] = {0, 0, 0};
            for (size_t k = 0; k < mc; ++k) {
              const size_t off = cpVec[k] * 3;
              sn[0] += tp[off + 0];
              sn[1] += tp[off + 1];
              sn[2] += tp[off + 2];
            }
            const double cn = (double)mc;
            ec.natC[pairIdx] = {sn[0] / cn, sn[1] / cn, sn[2] / cn};
          }
        } else if (mc == L) {
          ec.hasC[pairIdx] = 1;
          ec.natC[pairIdx] = fullNatC[a];
          double sp[3] = {0, 0, 0};
          for (size_t p = 0; p < L; ++p) {
            if (!rU[p]) continue;
            sp[0] += xp[p * 3 + 0];
            sp[1] += xp[p * 3 + 1];
            sp[2] += xp[p * 3 + 2];
          }
          const double cp = (double)nResolved[u];
          ec.predC[pairIdx] = {sp[0] / cp, sp[1] / cp, sp[2] / cp};
        } else {
          double sn[3] = {0, 0, 0}, sp[3] = {0, 0, 0}, cn = 0;
          for (size_t k = 0; k < mc; ++k) {
            const size_t p = cpVec[k];
            if (!rU[p]) continue;
            sn[0] += tp[p * 3 + 0];
            sn[1] += tp[p * 3 + 1];
            sn[2] += tp[p * 3 + 2];
            sp[0] += xp[k * 3 + 0];
            sp[1] += xp[k * 3 + 1];
            sp[2] += xp[k * 3 + 2];
            cn += 1;
          }
          if (cn > 0) {
            ec.hasC[pairIdx] = 1;
            ec.natC[pairIdx] = {sn[0] / cn, sn[1] / cn, sn[2] / cn};
            ec.predC[pairIdx] = {sp[0] / cn, sp[1] / cn, sp[2] / cn};
          }
        }
      }
    }
  }

  const int nT = (int)xf.size();
  const double unavailable = std::numeric_limits<double>::infinity();
  bool haveBest = false;
  double bestCost = unavailable;
  std::vector<int> bestSrcU(N, -1), asgU(N, -1);

  // Reusable scratch for O(nI^2) row-minimum greedy assignment (exact same tie-breaking as full O(nI^3) scan).
  std::vector<double> w, rowMinVal;
  std::vector<int> sourcePos, posOfNat, rowMinCol;
  std::vector<uint8_t> rowActive, colActive;

  for (int t = 0; t < nT; ++t) {
    double cost = 0;
    std::fill(asgU.begin(), asgU.end(), -1);
    const Xf& f = xf[t];
    const double mm0 = f.mm[0], mm1 = f.mm[1], mm2 = f.mm[2];
    const double mf0 = f.mf[0], mf1 = f.mf[1], mf2 = f.mf[2];
    const double r00 = f.R[0][0], r01 = f.R[0][1], r02 = f.R[0][2];
    const double r10 = f.R[1][0], r11 = f.R[1][1], r12 = f.R[1][2];
    const double r20 = f.R[2][0], r21 = f.R[2][1], r22 = f.R[2][2];
    for (int e : order) {
      const int nRes = entNRes[e];
      if (!nRes) continue;
      const auto& in = byEnt[e];
      const int nI = (int)in.size();
      const auto& ec = entC[e];
      w.resize((size_t)nI * nI);
      rowMinVal.resize(nI);
      rowMinCol.resize(nI);
      rowActive.assign(nI, 1);
      colActive.assign(nI, 1);

      for (int a = 0; a < nI; ++a) {
        double rBest = unavailable;
        int rCol = 0;
        const size_t rowBase = (size_t)a * nI;
        for (int b = 0; b < nI; ++b) {
          const size_t pairIdx = rowBase + b;
          if (!ec.hasC[pairIdx]) {
            w[pairIdx] = unavailable;
            continue;
          }
          const auto& nc = ec.natC[pairIdx];
          const auto& pc = ec.predC[pairIdx];
          const double d0 = nc[0] - mm0, d1 = nc[1] - mm1, d2 = nc[2] - mm2;
          // Preserve the individual updates from the original transform and distance loops.
          double m0 = mf0, m1 = mf1, m2 = mf2;
          m0 += d0 * r00; m0 += d1 * r10; m0 += d2 * r20;
          m1 += d0 * r01; m1 += d1 * r11; m1 += d2 * r21;
          m2 += d0 * r02; m2 += d1 * r12; m2 += d2 * r22;
          const double e0 = pc[0] - m0, e1 = pc[1] - m1, e2 = pc[2] - m2;
          double sum = 0;
          sum += e0 * e0;
          sum += e1 * e1;
          sum += e2 * e2;
          const double d = std::sqrt(sum);
          const double val = std::isfinite(d) ? d : unavailable;
          w[pairIdx] = val;
          if (val < rBest) { rBest = val; rCol = b; }
        }
        rowMinVal[a] = rBest;
        rowMinCol[a] = rCol;
      }

      // Swap sources in a full permutation with O(1) inverse index tracking.
      sourcePos.resize(nI);
      posOfNat.resize(nI);
      for (int a = 0; a < nI; ++a) { sourcePos[a] = a; posOfNat[a] = a; }

      for (int k = 0; k < nRes; ++k) {
        double bestW = unavailable;
        int iNat = -1, iPred = -1;
        for (int a = 0; a < nI; ++a) {
          if (!rowActive[a]) continue;
          if (rowMinVal[a] < bestW) {
            bestW = rowMinVal[a];
            iNat = a;
            iPred = rowMinCol[a];
          }
        }
        if (iNat < 0 || bestW == unavailable) break;
        cost += bestW * nmod[in[k]];

        const int owner = posOfNat[iNat];
        const int displaced = sourcePos[iPred];
        std::swap(sourcePos[iPred], sourcePos[owner]);
        posOfNat[iNat] = iPred;
        posOfNat[displaced] = owner;

        rowActive[iNat] = 0;
        colActive[iPred] = 0;
        for (int a = 0; a < nI; ++a) {
          if (!rowActive[a] || rowMinCol[a] != iPred) continue;
          double rBest = unavailable;
          int rCol = 0;
          const double* rowPtr = &w[(size_t)a * nI];
          for (int b = 0; b < nI; ++b) {
            if (colActive[b] && rowPtr[b] < rBest) { rBest = rowPtr[b]; rCol = b; }
          }
          rowMinVal[a] = rBest;
          rowMinCol[a] = rCol;
        }
      }
      for (int b = 0; b < nI; ++b) {
        if (nmod[in[b]] > 0) asgU[in[b]] = in[sourcePos[b]];
      }
    }
    if (!haveBest || cost < bestCost) {
      haveBest = true;
      bestCost = cost;
      bestSrcU.swap(asgU);
    }
  }

  if (assigned) {
    for (int u = 0; u < N; ++u) {
      if (bestSrcU[u] >= 0) (*assigned)[iids[u]] = iids[bestSrcU[u]];
    }
  }
  // the relabelled truth over the crop
  std::fill(xt.begin(), xt.end(), 0.0);
  std::fill(gm.begin(), gm.end(), 0.0);
  for (int u = 0; u < N; ++u) {
    const int su = bestSrcU[u];
    if (su < 0) continue;
    const auto& dstAtoms = atomsOf[u];
    const auto& srcAtoms = atomsOf[su];
    const uint8_t* cU = isInCrop[u].data();
    for (size_t p = 0; p < dstAtoms.size(); ++p) {
      if (!cU[p]) continue;
      const size_t c = (size_t)cropAt[dstAtoms[p]], s = srcAtoms[p];
      const bool res = P.gm[s] > 0;
      gm[c] = res;
      for (int q = 0; q < 3; ++q) xt[c * 3 + q] = res ? P.xt[s * 3 + q] : 0.0;
    }
  }
}

// the automorphism groups of the crop (each a list of permutations, each the crop slots in the identity's order), from
// P.perms by (asym, residue index): a component instance's atoms by name within its tokens of the crop.
// When `assigned` is provided (from subunits(), mapping predicted asym -> matched truth asym), P.perms is looked up
// under the matched truth copy's file chain (keyAsym when sized to P.n, else asym).
inline std::vector<std::vector<std::vector<int>>> groups(const of3::PermInput& P, const std::vector<int>& keep,
                                                         const std::map<int, int>* assigned = nullptr) {
  const int D = P.dense;
  if (D <= 0 || P.n <= 0 || keep.empty() || P.perms.empty()) return {};

  bool anyNonIdentity = false;
  if (assigned) {
    for (const auto& [pa, sa] : *assigned) {
      if (pa != sa) { anyNonIdentity = true; break; }
    }
  }

  detail::FlatIntMap asymToChain, paToMatchedChain;
  std::vector<std::vector<size_t>> atomsOfVec;
  std::vector<size_t> posInChain;
  if (anyNonIdentity) {
    asymToChain.init((size_t)P.n);
    posInChain.assign((size_t)P.n * D, 0);
    for (int t = 0; t < P.n; ++t) {
      bool ins = false;
      const int cid = asymToChain.findOrInsert(P.asym[t], (int)atomsOfVec.size(), ins);
      if (ins) atomsOfVec.emplace_back();
      auto& v = atomsOfVec[cid];
      const size_t base = (size_t)t * D;
      for (int k = 0; k < D; ++k) {
        const size_t s = base + k;
        if (!P.name[s].empty()) {
          posInChain[s] = v.size();
          v.push_back(s);
        }
      }
    }
    paToMatchedChain.init(assigned->size() + 4);
    for (const auto& [pa, sa] : *assigned) {
      if (pa == sa) continue;
      const int gcid = asymToChain.find(sa);
      if (gcid >= 0) paToMatchedChain.setOverwrite(pa, gcid);
    }
  }

  auto matchedSlot = [&](size_t s) -> size_t {
    if (!anyNonIdentity) return s;
    const int gcid = paToMatchedChain.find(P.asym[s / D]);
    if (gcid < 0 || posInChain[s] >= atomsOfVec[gcid].size()) return s;
    return atomsOfVec[gcid][posInChain[s]];
  };

  // Group crop indices by (ka[keep[a]], P.ri[keep[a]]) in sorted key order without per-key heap vectors.
  struct TokEntry { int ka, ri, a; };
  const auto& ka = P.keyAsym.size() == (size_t)P.n ? P.keyAsym : P.asym;
  std::vector<TokEntry> entries(keep.size());
  for (size_t a = 0; a < keep.size(); ++a) {
    const int t = keep[a];
    entries[a] = {ka[t], P.ri[t], (int)a};
  }
  std::sort(entries.begin(), entries.end(), [](const TokEntry& x, const TokEntry& y) {
    if (x.ka != y.ka) return x.ka < y.ka;
    if (x.ri != y.ri) return x.ri < y.ri;
    return x.a < y.a;
  });

  std::vector<std::vector<std::vector<int>>> out;
  detail::FlatStrViewMap slotMap, baseMap;
  std::vector<uint32_t> rowSeen, memberUsed;
  std::vector<size_t> cols, mappedIdx;
  std::vector<int> baseSlot, sortedSlots;
  uint32_t rowStamp = 0;

  size_t e0 = 0;
  while (e0 < entries.size()) {
    size_t e1 = e0 + 1;
    while (e1 < entries.size() && entries[e1].ka == entries[e0].ka && entries[e1].ri == entries[e0].ri) ++e1;

    int gtTok = -1;
    for (size_t ei = e0; ei < e1 && gtTok < 0; ++ei) {
      const size_t base = (size_t)keep[entries[ei].a] * D;
      for (int k = 0; k < D; ++k) {
        if (!P.name[base + k].empty()) {
          gtTok = (int)(matchedSlot(base + k) / D);
          break;
        }
      }
    }
    if (gtTok < 0) { e0 = e1; continue; }
    auto it = P.perms.find({ka[gtTok], P.ri[gtTok]});
    if (it == P.perms.end() || it->second.size() < 2) { e0 = e1; continue; }

    // Validate full-row bijectivity on the component naming before projecting onto crop slots.
    const auto& base = it->second.front();
    const size_t width = base.size();
    if (width == 0) { e0 = e1; continue; }
    baseMap.clearFor(width);
    bool baseUnique = true;
    for (size_t q = 0; q < width; ++q) {
      if (!baseMap.insertUnique(base[q], (int)q)) { baseUnique = false; break; }
    }
    if (!baseUnique) { e0 = e1; continue; }

    slotMap.clearFor((e1 - e0) * (size_t)D);
    for (size_t ei = e0; ei < e1; ++ei) {
      const int a = entries[ei].a;
      const size_t tBase = (size_t)keep[a] * D;
      for (int k = 0; k < D; ++k) {
        const size_t orig = tBase + k;
        if (P.name[orig].empty()) continue;
        const size_t src = matchedSlot(orig);
        slotMap.setOverwrite(P.name[src], a * D + k);
      }
    }
    e0 = e1;

    baseSlot.assign(width, -1);
    cols.clear();
    sortedSlots.clear();
    bool strictlyAsc = true;
    std::vector<std::vector<int>> g(1);
    g[0].reserve(width);
    for (size_t q = 0; q < width; ++q) {
      const int sl = slotMap.find(base[q]);
      if (sl < 0) continue;
      baseSlot[q] = sl;
      cols.push_back(q);
      g[0].push_back(sl);
      if (!sortedSlots.empty() && sl <= sortedSlots.back()) strictlyAsc = false;
      sortedSlots.push_back(sl);
    }
    if (cols.empty()) continue;
    if (!strictlyAsc) {
      std::sort(sortedSlots.begin(), sortedSlots.end());
      if (std::adjacent_find(sortedSlots.begin(), sortedSlots.end()) != sortedSlots.end()) continue;
    }

    mappedIdx.resize(width);
    if (rowSeen.size() < width || rowStamp >= std::numeric_limits<uint32_t>::max() - (uint32_t)it->second.size() - 4u) {
      rowSeen.assign(std::max(rowSeen.size(), width), 0u);
      memberUsed.assign(std::max(memberUsed.size(), width), 0u);
      rowStamp = 0u;
    }
    for (size_t j = 1; j < it->second.size(); ++j) {
      const auto& naming = it->second[j];
      if (naming.size() != width) continue;
      const uint32_t curStamp = ++rowStamp;
      bool bijective = true;
      for (size_t q = 0; q < width; ++q) {
        const int tIdx = baseMap.find(naming[q]);
        if (tIdx < 0 || rowSeen[(size_t)tIdx] == curStamp) { bijective = false; break; }
        rowSeen[(size_t)tIdx] = curStamp;
        mappedIdx[q] = (size_t)tIdx;
      }
      if (!bijective) continue;

      std::vector<int> row;
      row.reserve(cols.size());
      bool closed = true;
      for (size_t q : cols) {
        const size_t tIdx = mappedIdx[q];
        const int dstSl = baseSlot[tIdx];
        if (dstSl < 0 || memberUsed[tIdx] == curStamp) { closed = false; break; }
        memberUsed[tIdx] = curStamp;
        row.push_back(dstSl);
      }
      if (closed && row.size() == cols.size()) g.push_back(std::move(row));
    }
    if (g.size() > 1) out.push_back(std::move(g));
  }
  return out;
}

// ResidueSymmetryResolution on the crop's truth (xt, gm over dense slots; exists the crop's real atoms)
inline void residues(const std::vector<std::vector<std::vector<int>>>& gs, const std::vector<char>& exists, const std::vector<double>& x,
                     std::vector<double>& xt, std::vector<double>& gm) {
  if (gs.empty() || exists.empty()) return;
  const size_t nSlots = exists.size();
  std::vector<size_t> all;
  all.reserve(nSlots);
  std::vector<int> slotToAll(nSlots, -1);
  for (size_t i = 0; i < nSlots; ++i) {
    if (exists[i]) {
      slotToAll[i] = (int)all.size();
      all.push_back(i);
    }
  }
  const size_t A = all.size();
  if (A == 0) return;

  // Pack real crop atoms into SoA arrays (live truth for exact fallback) plus compact resolved-only SoA arrays for
  // branch-free SIMD evaluation over resolved rest segments.
  std::vector<double> allX0(A), allX1(A), allX2(A);
  std::vector<double> allXt0(A), allXt1(A), allXt2(A);
  std::vector<uint8_t> allGm(A, 0);
  bool coordsSafe = true;
  double maxAbsCoord = 0.0;
  auto scanCoord3 = [&](const double* p) {
    for (int q = 0; q < 3; ++q) {
      const double v = std::fabs(p[q]);
      if (!(v < 1e150)) { coordsSafe = false; return; }
      if (v > maxAbsCoord) maxAbsCoord = v;
    }
  };

  size_t totalResolvedAll = 0;
  for (size_t a = 0; a < A; ++a) {
    const size_t s = all[a];
    allX0[a] = x[s * 3 + 0];
    allX1[a] = x[s * 3 + 1];
    allX2[a] = x[s * 3 + 2];
    allXt0[a] = xt[s * 3 + 0];
    allXt1[a] = xt[s * 3 + 1];
    allXt2[a] = xt[s * 3 + 2];
    const uint8_t res = gm[s] > 0 ? 1 : 0;
    allGm[a] = res;
    totalResolvedAll += res;
    if (coordsSafe) {
      scanCoord3(&x[s * 3]);
      scanCoord3(&xt[s * 3]);
    }
  }

  std::vector<int> slotToRes(nSlots, -1);
  std::vector<double> resX0, resX1, resX2, resXt0, resXt1, resXt2;
  size_t R = 0;
  auto rebuildResolvedSoA = [&]() {
    const size_t padR = (totalResolvedAll + 15) & ~size_t(15);
    resX0.resize(padR); resX1.resize(padR); resX2.resize(padR);
    resXt0.resize(padR); resXt1.resize(padR); resXt2.resize(padR);
    std::fill(slotToRes.begin(), slotToRes.end(), -1);
    size_t wr = 0;
    for (size_t a = 0; a < A; ++a) {
      if (!allGm[a]) continue;
      slotToRes[all[a]] = (int)wr;
      resX0[wr] = allX0[a]; resX1[wr] = allX1[a]; resX2[wr] = allX2[a];
      resXt0[wr] = allXt0[a]; resXt1[wr] = allXt1[a]; resXt2[wr] = allXt2[a];
      ++wr;
    }
    if (wr < padR) {
      const size_t tail = padR - wr;
      std::memset(resX0.data() + wr, 0, tail * sizeof(double));
      std::memset(resX1.data() + wr, 0, tail * sizeof(double));
      std::memset(resX2.data() + wr, 0, tail * sizeof(double));
      std::memset(resXt0.data() + wr, 0, tail * sizeof(double));
      std::memset(resXt1.data() + wr, 0, tail * sizeof(double));
      std::memset(resXt2.data() + wr, 0, tail * sizeof(double));
    }
    R = wr;
  };
  rebuildResolvedSoA();
  constexpr size_t MAX_BATCH = 64;
  size_t totalWorkEst = 0, candidates = 0;
  for (const auto& g : gs) {
    if (g.size() < 2 || g[0].empty()) continue;
    totalWorkEst += g[0].size() * A;
    ++candidates;
  }
  // Inactive workers also participate in every generation barrier; keep normal crops single-threaded
  // so per-call std::thread spawn/join overhead never dwarfs sub-millisecond SIMD evaluation.
  const int teamThreads = totalWorkEst >= 8000000
      ? std::min(of3::LOSS_THREADS, (int)std::min(candidates, MAX_BATCH)) : 1;
  detail::ResidueWorkerTeam team(std::max(1, teamThreads));

  struct SwapCycle2 {
    double p0[3], p1[3], t0[3], t1[3];
  };
  struct BatchGroup {
    size_t gi = 0, K = 0, M = 0, firstMov = 0, restCount = 0;
    size_t K_mov = 0, S_mov = 0;
    bool active = false, useFast = false, use2Cycles = false;
    std::vector<int> touchedAllIdx;
    std::vector<size_t> exclRes;
    std::vector<std::pair<size_t, size_t>> validSegs;
    std::vector<SwapCycle2> cycles2;
    std::vector<std::array<double, 3>> movPx, movTx;
    std::vector<std::pair<uint16_t, uint16_t>> uniqPairs;
    std::vector<int> pairIdxByJM;
    std::vector<double> sMov;
  };
  struct ThreadScratch {
    std::vector<double> dpTile, dtTile, pairAcc;
  };
  std::vector<BatchGroup> batch(MAX_BATCH);
  std::vector<ThreadScratch> threadScratch((size_t)std::max(1, team.T));

  const size_t gmCap = std::max(nSlots, gm.size());
  std::vector<uint32_t> inStamp(nSlots, 0), batchSlotStamp(nSlots, 0);
  std::vector<uint32_t> localSrcSeen(gmCap, 0), dirtyAllStamp(A, 0);
  std::vector<int> localSrcIdx(gmCap, -1), dirtyListIdx(A, -1);
  uint32_t stamp = 0, bStamp = 0, localSrcStamp = 0, dStamp = 0;
  std::vector<int> pairLookup;
  std::vector<uint8_t> validMask = allGm;

  // Exact sequential evaluation matching ref_rf3sym bit-for-bit on ties, near-ties, or non-finite inputs.
  std::vector<double> exactDpRow, exactDtMat;
  std::vector<uint8_t> exactUNeeded;
  std::vector<size_t> exactUniqSrc;
  std::vector<int> exactSrcByJM;
  auto evalGroupExactLive = [&](const BatchGroup& bg) -> size_t {
    const auto& g = gs[bg.gi];
    const auto& id = g[0];
    const size_t K = bg.K, M = bg.M;
    exactUNeeded.assign(K, 0);
    exactUniqSrc.clear();
    exactSrcByJM.assign(M * K, -1);
    ++localSrcStamp;
    bool anyMovRes = false;
    for (size_t j = 0; j < M; ++j) {
      if (g[j].size() != K) continue;
      for (size_t u = 0; u < K; ++u) {
        if (j > 0 && u < bg.firstMov) {
          exactSrcByJM[j * K + u] = exactSrcByJM[u];
          continue;
        }
        const size_t src = (size_t)g[j][u];
        if (!(gm[src] > 0)) continue;
        if (u >= bg.firstMov) anyMovRes = true;
        exactUNeeded[u] = 1;
        int vIdx = -1;
        if (src < gmCap) {
          if (localSrcSeen[src] != localSrcStamp) {
            localSrcSeen[src] = localSrcStamp;
            localSrcIdx[src] = (int)exactUniqSrc.size();
            exactUniqSrc.push_back(src);
          }
          vIdx = localSrcIdx[src];
        } else {
          vIdx = (int)exactUniqSrc.size();
          exactUniqSrc.push_back(src);
        }
        exactSrcByJM[j * K + u] = vIdx;
      }
    }
    if (!anyMovRes) return 0;

    for (int ai : bg.touchedAllIdx) validMask[(size_t)ai] = 0;
    const uint8_t* pValid = validMask.data();
    const size_t S = exactUniqSrc.size();
    exactDpRow.resize(K * A);
    exactDtMat.resize(S * A);

    for (size_t u = 0; u < K; ++u) {
      if (!exactUNeeded[u]) continue;
      const double px0 = x[(size_t)id[u] * 3 + 0], px1 = x[(size_t)id[u] * 3 + 1], px2 = x[(size_t)id[u] * 3 + 2];
      double* row = &exactDpRow[u * A];
      for (size_t a = 0; a < A; ++a) {
        if (!pValid[a]) continue;
        const double e0 = px0 - allX0[a], e1 = px1 - allX1[a], e2 = px2 - allX2[a];
        double d2 = 0; d2 += e0 * e0; d2 += e1 * e1; d2 += e2 * e2;
        row[a] = std::sqrt(d2);
      }
    }
    for (size_t v = 0; v < S; ++v) {
      const size_t sl = exactUniqSrc[v];
      const double tx0 = xt[sl * 3 + 0], tx1 = xt[sl * 3 + 1], tx2 = xt[sl * 3 + 2];
      double* row = &exactDtMat[v * A];
      for (size_t a = 0; a < A; ++a) {
        if (!pValid[a]) continue;
        const double e0 = tx0 - allXt0[a], e1 = tx1 - allXt1[a], e2 = tx2 - allXt2[a];
        double d2 = 0; d2 += e0 * e0; d2 += e1 * e1; d2 += e2 * e2;
        row[a] = std::sqrt(d2);
      }
    }

    auto sumLive = [&](double& acc, const double* dpR, const double* dtR) {
      for (size_t a = 0; a < A; ++a) {
        if (!pValid[a]) continue;
        const double diff = dpR[a] - dtR[a];
        const double v = diff * diff;
        acc += v > 15.0 ? 15.0 : v;
      }
    };
    double sPrefix = 0;
    for (size_t u = 0; u < bg.firstMov; ++u) {
      const int vIdx = exactSrcByJM[u];
      if (vIdx >= 0) sumLive(sPrefix, &exactDpRow[u * A], &exactDtMat[(size_t)vIdx * A]);
    }
    const double denom = (double)std::max<size_t>(1, K * bg.restCount);
    size_t bestJ = 0;
    double bestRms = 0;
    for (size_t j = 0; j < M; ++j) {
      if (g[j].size() != K) continue;
      double s = sPrefix;
      for (size_t u = bg.firstMov; u < K; ++u) {
        const int vIdx = exactSrcByJM[j * K + u];
        if (vIdx >= 0) sumLive(s, &exactDpRow[u * A], &exactDtMat[(size_t)vIdx * A]);
      }
      const double rms = s / denom;
      if (j == 0 || rms < bestRms) { bestRms = rms; bestJ = j; }
    }
    for (int ai : bg.touchedAllIdx) validMask[(size_t)ai] = allGm[(size_t)ai];
    return bestJ;
  };

  struct DirtyAtom {
    size_t slot;
    uint8_t oldRes, curRes;
    double px[3], oldXt[3], curXt[3];
  };
  std::vector<DirtyAtom> dirtyAtoms;
  std::vector<double> dirtyDp, dirtyDtOld, dirtyDtNew, dirtyPairDelta;
  std::vector<size_t> movCols;
  std::vector<uint8_t> paired;
  std::vector<int> srcIdxByJM;
  std::vector<double> swapNx, swapNg;

  size_t gPos = 0;
  while (gPos < gs.size()) {
    // Form a batch of up to MAX_BATCH groups with mutually disjoint slots so gm[src] and xt[src] are batch-invariant.
    ++bStamp;
    size_t nb = 0;
    double batchMaxCoord = maxAbsCoord;

    while (gPos < gs.size() && nb < MAX_BATCH) {
      const auto& g = gs[gPos];
      if (!g.empty() && !g[0].empty()) {
        if (nb > 0) {
          bool overlaps = false;
          for (const auto& row : g) {
            for (int sl : row) {
              if (sl >= 0 && (size_t)sl < nSlots && batchSlotStamp[(size_t)sl] == bStamp) {
                overlaps = true;
                break;
              }
            }
            if (overlaps) break;
          }
          if (overlaps) break;
        }
        for (const auto& row : g) {
          for (int sl : row) {
            if (sl >= 0 && (size_t)sl < nSlots) batchSlotStamp[(size_t)sl] = bStamp;
          }
        }
      }

      BatchGroup& bg = batch[nb];
      bg.gi = gPos;
      bg.active = false;
      bg.useFast = false;
      bg.use2Cycles = false;
      bg.touchedAllIdx.clear();
      if (!g.empty() && !g[0].empty()) {
        const auto& id = g[0];
        const size_t K = id.size(), M = g.size();
        bg.K = K;
        bg.M = M;
        size_t firstMov = 0;
        while (firstMov < K) {
          const int s0 = g[0][firstMov];
          bool same = true;
          for (size_t j = 1; j < M; ++j) {
            if (g[j].size() != K) continue;
            if (g[j][firstMov] != s0) { same = false; break; }
          }
          if (!same) break;
          ++firstMov;
        }
        bg.firstMov = firstMov;
        if (firstMov < K) {
          ++stamp;
          size_t inAllCount = 0;
          bg.exclRes.clear();
          for (int sl : id) {
            if (sl >= 0 && (size_t)sl < nSlots && inStamp[(size_t)sl] != stamp) {
              inStamp[(size_t)sl] = stamp;
              const int ai = slotToAll[(size_t)sl];
              if (ai >= 0) {
                ++inAllCount;
                bg.touchedAllIdx.push_back(ai);
                const int ri = slotToRes[(size_t)sl];
                if (ri >= 0) bg.exclRes.push_back((size_t)ri);
              }
            }
          }
          bg.restCount = A - inAllCount;

          // Collect only columns u in [firstMov, K) that actually vary across j and have >= 1 resolved source.
          bg.movPx.clear();
          bg.movTx.clear();
          bg.uniqPairs.clear();
          bg.cycles2.clear();
          ++localSrcStamp;
          movCols.clear();
          for (size_t u = firstMov; u < K; ++u) {
            const int s0 = g[0][u];
            bool same = true;
            for (size_t j = 1; j < M; ++j) {
              if (g[j].size() != K) continue;
              if (g[j][u] != s0) { same = false; break; }
            }
            if (same) continue;
            bool anyColRes = false;
            for (size_t j = 0; j < M; ++j) {
              if (g[j].size() != K) continue;
              if (gm[(size_t)g[j][u]] > 0) { anyColRes = true; break; }
            }
            if (anyColRes) movCols.push_back(u);
          }

          const size_t K_mov = movCols.size();
          bg.K_mov = K_mov;
          if (K_mov > 0) {
            bg.active = true;
            bool bgSafe = coordsSafe;
            auto checkGroupPt = [&](const double* p) {
              for (int q = 0; q < 3; ++q) {
                const double v = std::fabs(p[q]);
                if (!(v < 1e150)) { bgSafe = false; return; }
                if (v > batchMaxCoord) batchMaxCoord = v;
              }
            };
            if (bgSafe) {
              for (size_t u = 0; u < K && bgSafe; ++u) {
                const size_t idSl = (size_t)id[u];
                if (idSl >= nSlots || slotToAll[idSl] < 0) checkGroupPt(&x[idSl * 3]);
                for (size_t j = 0; j < M && bgSafe; ++j) {
                  if (g[j].size() != K) continue;
                  const size_t src = (size_t)g[j][u];
                  if (gm[src] > 0 && (src >= nSlots || slotToAll[src] < 0)) checkGroupPt(&xt[src * 3]);
                }
              }
            }

            if (bgSafe && R > bg.exclRes.size()) {
              bg.useFast = true;
              bool exclSorted = true;
              for (size_t ei = 1; ei < bg.exclRes.size(); ++ei) {
                if (bg.exclRes[ei] < bg.exclRes[ei - 1]) { exclSorted = false; break; }
              }
              if (!exclSorted) std::sort(bg.exclRes.begin(), bg.exclRes.end());
              bg.validSegs.clear();
              size_t pos = 0;
              size_t ei = 0;
              while (ei < bg.exclRes.size()) {
                const size_t exLo = bg.exclRes[ei];
                size_t exHi = exLo + 1;
                while (ei + 1 < bg.exclRes.size() && bg.exclRes[ei + 1] == exHi) { ++ei; ++exHi; }
                if (pos < exLo) bg.validSegs.push_back({pos, exLo});
                pos = exHi;
                ++ei;
              }
              if (pos < R) bg.validSegs.push_back({pos, R});

              // Check whether M == 2 decomposes completely into resolved disjoint 2-cycles (ASP, GLU, VAL, LEU, PHE, TYR...).
              if (M == 2 && g[1].size() == K && (K_mov & 1u) == 0) {
                paired.assign(K_mov, 0);
                bool allPaired = true;
                for (size_t a = 0; a < K_mov; ++a) {
                  if (paired[a]) continue;
                  const size_t u1 = movCols[a];
                  const int sA = id[u1], sB = g[1][u1];
                  if (!(gm[(size_t)sA] > 0 && gm[(size_t)sB] > 0)) { allPaired = false; break; }
                  size_t found = K_mov;
                  for (size_t b = a + 1; b < K_mov; ++b) {
                    if (!paired[b] && id[movCols[b]] == sB && g[1][movCols[b]] == sA) { found = b; break; }
                  }
                  if (found == K_mov) { allPaired = false; break; }
                  paired[a] = paired[found] = 1;
                  SwapCycle2 cyc;
                  for (int q = 0; q < 3; ++q) {
                    cyc.p0[q] = x[(size_t)sA * 3 + q];
                    cyc.p1[q] = x[(size_t)sB * 3 + q];
                    cyc.t0[q] = xt[(size_t)sA * 3 + q];
                    cyc.t1[q] = xt[(size_t)sB * 3 + q];
                  }
                  bg.cycles2.push_back(cyc);
                }
                if (allPaired) bg.use2Cycles = true;
                else bg.cycles2.clear();
              }

              if (!bg.use2Cycles) {
                bg.movPx.resize(K_mov);
                for (size_t um = 0; um < K_mov; ++um) {
                  const size_t sl = (size_t)id[movCols[um]];
                  bg.movPx[um] = {x[sl * 3 + 0], x[sl * 3 + 1], x[sl * 3 + 2]};
                }
                srcIdxByJM.assign(M * K_mov, -1);
                for (size_t j = 0; j < M; ++j) {
                  if (g[j].size() != K) continue;
                  for (size_t um = 0; um < K_mov; ++um) {
                    const size_t src = (size_t)g[j][movCols[um]];
                    if (!(gm[src] > 0)) continue;
                    int vIdx = -1;
                    if (src < gmCap) {
                      if (localSrcSeen[src] != localSrcStamp) {
                        localSrcSeen[src] = localSrcStamp;
                        localSrcIdx[src] = (int)bg.movTx.size();
                        bg.movTx.push_back({xt[src * 3 + 0], xt[src * 3 + 1], xt[src * 3 + 2]});
                      }
                      vIdx = localSrcIdx[src];
                    } else {
                      vIdx = (int)bg.movTx.size();
                      bg.movTx.push_back({xt[src * 3 + 0], xt[src * 3 + 1], xt[src * 3 + 2]});
                    }
                    srcIdxByJM[j * K_mov + um] = vIdx;
                  }
                }
                bg.S_mov = bg.movTx.size();
                pairLookup.assign(K_mov * bg.S_mov, -1);
                bg.pairIdxByJM.assign(M * K_mov, -1);
                for (size_t j = 0; j < M; ++j) {
                  for (size_t um = 0; um < K_mov; ++um) {
                    const int vm = srcIdxByJM[j * K_mov + um];
                    if (vm < 0) continue;
                    int& pid = pairLookup[um * bg.S_mov + (size_t)vm];
                    if (pid < 0) {
                      pid = (int)bg.uniqPairs.size();
                      bg.uniqPairs.push_back({(uint16_t)um, (uint16_t)vm});
                    }
                    bg.pairIdxByJM[j * K_mov + um] = pid;
                  }
                }
              }
            }
          }
        }
      }
      ++nb;
      ++gPos;
    }

    // Parallel dynamic work-stealing evaluation of all fast-path active groups against the batch-start resolved snapshot.
    const double *pRx0 = resX0.data(), *pRx1 = resX1.data(), *pRx2 = resX2.data();
    const double *pRxt0 = resXt0.data(), *pRxt1 = resXt1.data(), *pRxt2 = resXt2.data();

    auto evalFastGroup = [&](BatchGroup& bg, ThreadScratch& scr) {
      if (bg.use2Cycles) {
        if (bg.sMov.size() < 2) bg.sMov.resize(2);
        double s0 = 0, s1 = 0;
        for (const auto& cyc : bg.cycles2) {
          for (const auto& [segLo, segHi] : bg.validSegs) {
            detail::accumSwap2Range(cyc.p0, cyc.p1, cyc.t0, cyc.t1,
                                    pRx0 + segLo, pRx1 + segLo, pRx2 + segLo,
                                    pRxt0 + segLo, pRxt1 + segLo, pRxt2 + segLo,
                                    segHi - segLo, s0, s1);
          }
        }
        bg.sMov[0] = s0;
        bg.sMov[1] = s1;
        return;
      }
      bg.sMov.assign(bg.M, 0.0);

      const size_t K_mov = bg.K_mov, S_mov = bg.S_mov, nPairs = bg.uniqPairs.size();
      if (scr.dpTile.size() < K_mov * detail::RES_TILE) scr.dpTile.resize(K_mov * detail::RES_TILE);
      if (scr.dtTile.size() < S_mov * detail::RES_TILE) scr.dtTile.resize(S_mov * detail::RES_TILE);
      scr.pairAcc.assign(nPairs, 0.0);
      const auto* pxPts = reinterpret_cast<const double (*)[3]>(bg.movPx.data());
      const auto* txPts = reinterpret_cast<const double (*)[3]>(bg.movTx.data());

      for (const auto& [segLo, segHi] : bg.validSegs) {
        for (size_t t0 = segLo; t0 < segHi; t0 += detail::RES_TILE) {
          const size_t len = std::min<size_t>(detail::RES_TILE, segHi - t0);
          detail::distTileRows(pxPts, K_mov, pRx0 + t0, pRx1 + t0, pRx2 + t0, len, scr.dpTile.data());
          detail::distTileRows(txPts, S_mov, pRxt0 + t0, pRxt1 + t0, pRxt2 + t0, len, scr.dtTile.data());
          for (size_t p = 0; p < nPairs; ++p) {
            const auto [um, vm] = bg.uniqPairs[p];
            scr.pairAcc[p] += detail::accumPairTile(&scr.dpTile[(size_t)um * detail::RES_TILE],
                                                    &scr.dtTile[(size_t)vm * detail::RES_TILE], len);
          }
        }
      }
      for (size_t j = 0; j < bg.M; ++j) {
        double s = 0;
        const int* rowP = &bg.pairIdxByJM[j * K_mov];
        for (size_t um = 0; um < K_mov; ++um) {
          const int pid = rowP[um];
          if (pid >= 0) s += scr.pairAcc[(size_t)pid];
        }
        bg.sMov[j] = s;
      }
    };

    size_t nFastActive = 0;
    for (size_t bi = 0; bi < nb; ++bi) nFastActive += (batch[bi].active && batch[bi].useFast) ? 1 : 0;
    if (nFastActive > 0) {
      const int useT = (nFastActive <= 1 || team.T <= 1) ? 1 : (int)std::min<size_t>(nFastActive, (size_t)team.T);
      if (useT <= 1) {
        for (size_t bi = 0; bi < nb; ++bi) {
          if (batch[bi].active && batch[bi].useFast) evalFastGroup(batch[bi], threadScratch[0]);
        }
      } else {
        std::atomic<size_t> nextBi{0};
        team.run(useT, [&](int tid, int) {
          ThreadScratch& scr = threadScratch[(size_t)tid];
          while (true) {
            const size_t bi = nextBi.fetch_add(1, std::memory_order_relaxed);
            if (bi >= nb) break;
            if (batch[bi].active && batch[bi].useFast) evalFastGroup(batch[bi], scr);
          }
        });
      }
    }

    // Commit groups sequentially in exact order: apply O(|dirty|) incremental delta to sMov, certify margin against
    // rigorous IEEE-754 rounding bound deltaSafe, and fall back to exact sequential evaluation on any tie / near-tie.
    dirtyAtoms.clear();
    ++dStamp;
    bool batchChangedResStatus = false;

    for (size_t bi = 0; bi < nb; ++bi) {
      BatchGroup& bg = batch[bi];
      if (!bg.active) continue;

      size_t inResNow = 0;
      for (int ai : bg.touchedAllIdx) inResNow += allGm[(size_t)ai];
      if (totalResolvedAll <= inResNow) continue;

      size_t bestJ = 0;
      bool certified = false;
      if (bg.useFast && coordsSafe) {
        size_t nDirtyUsed = 0;
        if (!dirtyAtoms.empty()) {
          if (bg.use2Cycles) {
            double d0 = 0, d1 = 0;
            for (const DirtyAtom& da : dirtyAtoms) {
              if (!da.oldRes && !da.curRes) continue;
              ++nDirtyUsed;
              for (const auto& cyc : bg.cycles2) {
                const double dp0 = detail::distPtr3(cyc.p0, da.px);
                const double dp1 = detail::distPtr3(cyc.p1, da.px);
                if (da.oldRes) {
                  const double dt0 = detail::distPtr3(cyc.t0, da.oldXt);
                  const double dt1 = detail::distPtr3(cyc.t1, da.oldXt);
                  const double v00 = (dp0 - dt0) * (dp0 - dt0), v11 = (dp1 - dt1) * (dp1 - dt1);
                  const double v01 = (dp0 - dt1) * (dp0 - dt1), v10 = (dp1 - dt0) * (dp1 - dt0);
                  d0 -= (v00 > 15.0 ? 15.0 : v00) + (v11 > 15.0 ? 15.0 : v11);
                  d1 -= (v01 > 15.0 ? 15.0 : v01) + (v10 > 15.0 ? 15.0 : v10);
                }
                if (da.curRes) {
                  const double dt0 = detail::distPtr3(cyc.t0, da.curXt);
                  const double dt1 = detail::distPtr3(cyc.t1, da.curXt);
                  const double v00 = (dp0 - dt0) * (dp0 - dt0), v11 = (dp1 - dt1) * (dp1 - dt1);
                  const double v01 = (dp0 - dt1) * (dp0 - dt1), v10 = (dp1 - dt0) * (dp1 - dt0);
                  d0 += (v00 > 15.0 ? 15.0 : v00) + (v11 > 15.0 ? 15.0 : v11);
                  d1 += (v01 > 15.0 ? 15.0 : v01) + (v10 > 15.0 ? 15.0 : v10);
                }
              }
            }
            bg.sMov[0] += d0;
            bg.sMov[1] += d1;
          } else {
            const size_t K_mov = bg.K_mov, S_mov = bg.S_mov, nPairs = bg.uniqPairs.size();
            dirtyDp.resize(K_mov);
            dirtyDtOld.resize(S_mov);
            dirtyDtNew.resize(S_mov);
            dirtyPairDelta.assign(nPairs, 0.0);
            for (const DirtyAtom& da : dirtyAtoms) {
              if (!da.oldRes && !da.curRes) continue;
              ++nDirtyUsed;
              for (size_t um = 0; um < K_mov; ++um) dirtyDp[um] = detail::distPtr3(bg.movPx[um].data(), da.px);
              if (da.oldRes) {
                for (size_t vm = 0; vm < S_mov; ++vm) dirtyDtOld[vm] = detail::distPtr3(bg.movTx[vm].data(), da.oldXt);
              }
              if (da.curRes) {
                for (size_t vm = 0; vm < S_mov; ++vm) dirtyDtNew[vm] = detail::distPtr3(bg.movTx[vm].data(), da.curXt);
              }
              for (size_t p = 0; p < nPairs; ++p) {
                const auto [um, vm] = bg.uniqPairs[p];
                double delta = 0;
                if (da.oldRes) {
                  const double df = dirtyDp[um] - dirtyDtOld[vm], v = df * df;
                  delta -= (v > 15.0 ? 15.0 : v);
                }
                if (da.curRes) {
                  const double df = dirtyDp[um] - dirtyDtNew[vm], v = df * df;
                  delta += (v > 15.0 ? 15.0 : v);
                }
                dirtyPairDelta[p] += delta;
              }
            }
            if (nDirtyUsed > 0) {
              for (size_t j = 0; j < bg.M; ++j) {
                double d = 0;
                const int* rowP = &bg.pairIdxByJM[j * K_mov];
                for (size_t um = 0; um < K_mov; ++um) {
                  const int pid = rowP[um];
                  if (pid >= 0) d += dirtyPairDelta[(size_t)pid];
                }
                bg.sMov[j] += d;
              }
            }
          }
        }

        bool allFinite = std::isfinite(bg.sMov[0]);
        double bestVal = bg.sMov[0];
        double secondVal = std::numeric_limits<double>::infinity();
        bestJ = 0;
        for (size_t j = 1; j < bg.M; ++j) {
          if (gs[bg.gi][j].size() != bg.K) continue;
          const double v = bg.sMov[j];
          if (!std::isfinite(v)) { allFinite = false; break; }
          if (v < bestVal) {
            secondVal = bestVal;
            bestVal = v;
            bestJ = j;
          } else if (v < secondVal) {
            secondVal = v;
          }
        }
        const double denom = (double)std::max<size_t>(1, bg.K * bg.restCount);
        const double maxTotal = 15.0 * (double)bg.K * (double)(bg.restCount + 2 * nDirtyUsed + 1);
        const double nOps = (double)bg.K * (double)(bg.restCount + 2 * nDirtyUsed + 4);
        const double deltaSafe = 8.0 * 1.1102230246251565e-16 * nOps * (maxTotal + 128.0 * batchMaxCoord + denom);
        if (allFinite && (secondVal - bestVal > deltaSafe)) certified = true;
      }

      if (!certified) bestJ = evalGroupExactLive(bg);
      if (bestJ == 0) continue;

      const auto& g = gs[bg.gi];
      const auto& id = g[0];
      const size_t K = bg.K;
      swapNx.resize(K * 3);
      swapNg.resize(K);
      for (size_t u = 0; u < K; ++u) {
        const size_t s = (size_t)g[bestJ][u];
        swapNg[u] = gm[s];
        for (int q = 0; q < 3; ++q) swapNx[u * 3 + q] = xt[s * 3 + q];
      }
      for (size_t u = 0; u < K; ++u) {
        const size_t dst = (size_t)id[u];
        gm[dst] = swapNg[u];
        for (int q = 0; q < 3; ++q) xt[dst * 3 + q] = swapNx[u * 3 + q];
        if (dst < nSlots && slotToAll[dst] >= 0) {
          const size_t a = (size_t)slotToAll[dst];
          const uint8_t newG = swapNg[u] > 0 ? 1 : 0;
          const uint8_t prevG = allGm[a];
          const double ox0 = allXt0[a], ox1 = allXt1[a], ox2 = allXt2[a];
          const double nx0 = swapNx[u * 3 + 0], nx1 = swapNx[u * 3 + 1], nx2 = swapNx[u * 3 + 2];
          if (prevG == newG && ox0 == nx0 && ox1 == nx1 && ox2 == nx2) continue;
          // A resolved source outside exists[] can enter the live rest set.
          // Cover dirty corrections now and carry its bound into later batches.
          if (newG && coordsSafe) {
            scanCoord3(&swapNx[u * 3]);
            batchMaxCoord = std::max(batchMaxCoord, maxAbsCoord);
          }

          totalResolvedAll = totalResolvedAll - prevG + newG;
          allGm[a] = newG;
          validMask[a] = newG;
          allXt0[a] = nx0; allXt1[a] = nx1; allXt2[a] = nx2;
          if (dirtyAllStamp[a] != dStamp) {
            dirtyAllStamp[a] = dStamp;
            dirtyListIdx[a] = (int)dirtyAtoms.size();
            DirtyAtom da;
            da.slot = dst;
            da.oldRes = prevG;
            da.curRes = newG;
            da.px[0] = allX0[a]; da.px[1] = allX1[a]; da.px[2] = allX2[a];
            da.oldXt[0] = ox0; da.oldXt[1] = ox1; da.oldXt[2] = ox2;
            da.curXt[0] = nx0; da.curXt[1] = nx1; da.curXt[2] = nx2;
            dirtyAtoms.push_back(da);
          } else {
            DirtyAtom& da = dirtyAtoms[(size_t)dirtyListIdx[a]];
            da.curRes = newG;
            da.curXt[0] = nx0; da.curXt[1] = nx1; da.curXt[2] = nx2;
          }
          if (prevG != newG) batchChangedResStatus = true;
        }
      }
    }

    if (gPos < gs.size() && !dirtyAtoms.empty()) {
      if (batchChangedResStatus) {
        rebuildResolvedSoA();
      } else {
        for (const DirtyAtom& da : dirtyAtoms) {
          if (!da.curRes) continue;
          const int r = slotToRes[da.slot];
          if (r >= 0) {
            resXt0[(size_t)r] = da.curXt[0];
            resXt1[(size_t)r] = da.curXt[1];
            resXt2[(size_t)r] = da.curXt[2];
          }
        }
      }
    }
  }
}

}  // namespace rf3sym
