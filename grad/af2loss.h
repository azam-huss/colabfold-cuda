// AlphaFold 2's training losses, on the host in float64, with their gradients into what the model outputs - a line by
// line transcription of DeepMind's own (alphafold/model/folding.py: backbone_loss, sidechain_loss,
// supervised_chi_loss, structural_violation_loss and find_structural_violations; all_atom.py: frame_aligned_point_error,
// find_optimal_renaming, the violation terms, atom37_to_frames, atom37_to_torsion_angles, get_alt_atom14; modules.py:
// the masked-MSA, pLDDT, PAE, experimentally-resolved and distogram heads' losses; lddt.py), held to it by
// grad/af2_loss_oracle.py, which runs that code itself under jax.grad.
//
// The truth (makeTruth) is derived from a structure's atom37 coordinates as AlphaFold 2's input pipeline derives it
// (tf/data_transforms.py: make_atom14_masks, make_atom14_positions, atom37_to_frames, atom37_to_torsion_angles,
// make_pseudo_beta); the backbone frame is rigid group 0 (the pipeline round-trips it through a quaternion, which
// changes nothing past rounding).
//
// Layouts: a rigid is 12 numbers, the rotation row-major then the translation, in angstroms; residue types in AF2's
// order (20 = unknown); angles are (sin, cos) pairs, AF2's seven torsions per residue (pre-omega, phi, psi, chi1-4).
#pragma once
#include <algorithm>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>
#ifdef __linux__
#include <sched.h>
#endif
#if defined(__SSE2__) && !defined(__CUDACC__)
#include <immintrin.h>
#endif

namespace grad {
namespace af2loss {

namespace detail {

constexpr double CLASH_COORD_LIMIT = 1e9;
constexpr double CLASH_RAD_LIMIT = 1e9;
constexpr int64_t CLASH_MAX_DENSE_CELLS = 262144;

inline int availPhysicalCpus() {
  static const int cached = []() {
#ifdef __linux__
    cpu_set_t cs;
    CPU_ZERO(&cs);
    if (sched_getaffinity(0, sizeof(cs), &cs) == 0) {
      const int c = CPU_COUNT(&cs);
      if (c > 0) return std::min(c, 32);
    }
#endif
    return std::max(1, std::min<int>((int)std::thread::hardware_concurrency(), 32));
  }();
  return cached;
}

inline int physicalThreads(int maxNeeded) {
  return std::max(1, std::min(availPhysicalCpus(), std::max(1, maxNeeded)));
}

// Persistent nested-safe worker pool: avoids spawning/joining ~100+ OS threads per af2Loss() call.
struct TeamPool {
  std::mutex mu, dispatchMu;
  std::condition_variable cvStart, cvDone;
  std::vector<std::thread> workers;
  bool stop = false;
  uint64_t generation = 0;
  int activeWorkers = 0;
  std::atomic<int> remainingWorkers{0};
  void (*thunk)(void*, int) = nullptr;
  void* ctx = nullptr;
  std::vector<std::exception_ptr> errors;

  // Delegate so ~TeamPool joins any started workers if construction unwinds.
  TeamPool() = default;
  explicit TeamPool(int nWorkers) : TeamPool() {
    workers.reserve((size_t)nWorkers);
    for (int k = 0; k < nWorkers; ++k) {
      try {
        workers.emplace_back([this, k] { workerLoop(k + 1); });
      } catch (const std::system_error&) {
        // run() distributes all logical IDs over the workers we actually got.
        break;
      }
    }
  }
  ~TeamPool() {
    {
      std::lock_guard<std::mutex> lk(mu);
      stop = true;
      ++generation;
    }
    cvStart.notify_all();
    for (auto& th : workers) {
      if (th.joinable()) th.join();
    }
  }
  static bool& threadInPool() {
    static thread_local bool flag = false;
    return flag;
  }
  struct InPoolGuard {
    bool& f;
    bool prev;
    explicit InPoolGuard(bool& ref) : f(ref), prev(ref) { f = true; }
    ~InPoolGuard() { f = prev; }
  };
  void workerLoop(int wid) {
    uint64_t myGen = 0;
    for (;;) {
      int runWorkers = 0;
      void (*myThunk)(void*, int) = nullptr;
      void* myCtx = nullptr;
      {
        std::unique_lock<std::mutex> lk(mu);
        cvStart.wait(lk, [&] { return generation != myGen; });
        if (stop) return;
        myGen = generation;
        runWorkers = activeWorkers;
        myThunk = thunk;
        myCtx = ctx;
      }
      if (wid < runWorkers) {
        try {
          InPoolGuard guard(threadInPool());
          myThunk(myCtx, wid);
        } catch (...) {
          errors[(size_t)wid] = std::current_exception();
        }
        std::lock_guard<std::mutex> lk(mu);
        if (remainingWorkers.fetch_sub(1, std::memory_order_acq_rel) == 1) cvDone.notify_one();
      }
    }
  }
  template <class Fn>
  void run(int P, Fn&& fn) {
    bool& inPool = threadInPool();
    std::fenv_t env;
    if (P <= 1 || workers.empty() || inPool || std::fegetenv(&env) != 0) {
      for (int t = 0; t < P; ++t) fn(t);
      return;
    }
    std::lock_guard<std::mutex> dlk(dispatchMu);
    InPoolGuard guard(inPool);
    const int launch = std::min(P, (int)workers.size() + 1);
    struct State {
      Fn& fn;
      const std::fenv_t& env;
      int P;
      int launch;
    } st{fn, env, P, launch};
    auto call = [](void* p, int tid) {
      auto* s = static_cast<State*>(p);
      // Match a fresh worker's floating-point environment on every dispatch.
      if (tid && std::fesetenv(&s->env) != 0)
        throw std::runtime_error("AF2 worker could not set the floating-point environment");
      for (int t = tid; t < s->P; t += s->launch) s->fn(t);
    };
    {
      std::lock_guard<std::mutex> lk(mu);
      errors.assign((size_t)launch, nullptr);
      thunk = call;
      ctx = &st;
      remainingWorkers.store(launch - 1, std::memory_order_relaxed);
      activeWorkers = launch;
      ++generation;
    }
    cvStart.notify_all();
    try {
      call(&st, 0);
    } catch (...) {
      errors[0] = std::current_exception();
    }
    {
      std::unique_lock<std::mutex> lk(mu);
      cvDone.wait(lk, [&] { return remainingWorkers.load(std::memory_order_acquire) == 0; });
      activeWorkers = 0;
      ctx = nullptr;
      thunk = nullptr;
    }
    std::exception_ptr first;
    for (const auto& e : errors) if (e) { first = e; break; }
    errors.clear();
    if (first) std::rethrow_exception(first);
  }
};

inline TeamPool& globalTeamPool() {
  static TeamPool pool(std::max(0, availPhysicalCpus() - 1));
  return pool;
}

template <class Fn>
inline void runTeam(int P, Fn&& fn) {
  if (P <= 1) {
    if (P == 1) fn(0);
    return;
  }
  globalTeamPool().run(P, std::forward<Fn>(fn));
}

// IEEE-754 hardware sqrt for s >= 0 (or +Inf / NaN), bypassing -fmath-errno's branch in g++ -O3.
inline double sqrtNonNeg(double s) {
#if defined(__SSE2__) && !defined(__CUDACC__)
  return _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(s)));
#else
  return std::sqrt(s);
#endif
}

inline bool bitEqD(double a, double b) {
  uint64_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, sizeof(double));
  std::memcpy(&ub, &b, sizeof(double));
  return ua == ub;
}

#if defined(__GNUC__) && defined(__x86_64__) && !defined(__CUDACC__) && !defined(__FMA__)
inline bool cpuHasAvx2() {
  static const bool ok = __builtin_cpu_supports("avx2");
  return ok;
}
#endif

struct DistogramBreaks63 {
  double br2[63];
  DistogramBreaks63() {
    for (int b = 0; b < 63; ++b) {
      const double br = 2.3125 + (21.6875 - 2.3125) * b / 62;
      br2[b] = br * br;
    }
  }
  inline int bin(double d2) const {
    if (!(d2 > br2[0])) return 0;
    if (d2 > br2[62]) return 63;
    int lo = 1, hi = 62;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (d2 > br2[mid]) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }
};

struct PaeBreaks63 {
  double br2[63];
  PaeBreaks63() {
    for (int k = 0; k < 63; ++k) {
      const double br = 31.0 * k / 62;
      br2[k] = br * br;
    }
  }
  inline int bin(double e2) const {
    if (!(e2 > br2[0])) return 0;
    if (e2 > br2[62]) return 63;
    int lo = 1, hi = 62;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (e2 > br2[mid]) lo = mid + 1;
      else hi = mid;
    }
    return lo;
  }
};

enum class ClashGridMode : uint8_t { Empty = 0, Dense3D = 1, HashCSR = 2 };

struct ClashCellKey {
  int64_t x = 0, y = 0, z = 0;
};

struct ActiveAtom {
  double x = 0, y = 0, z = 0, rad = 0, resIdx = 0;
  int res = 0;
  uint8_t atom = 0;
};

struct ClashHit {
  uint64_t sortKey = 0;
  int j = 0;
  uint8_t a = 0;
  uint8_t b = 0;
  double d = 0;
  double e = 0;
};

struct ClashGradHit {
  int i = 0, j = 0;
  uint8_t a = 0, b = 0;
  double d = 0;
};

inline uint64_t clashMix64(uint64_t v) {
  v ^= v >> 30;
  v *= 0xbf58476d1ce4e5b9ULL;
  v ^= v >> 27;
  v *= 0x94d049bb133111ebULL;
  v ^= v >> 31;
  return v;
}

inline uint64_t clashHashKey(int64_t x, int64_t y, int64_t z) {
  uint64_t h = clashMix64((uint64_t)x + 0x9e3779b97f4a7c15ULL);
  h ^= clashMix64((uint64_t)y + 0x517cc1b727220a95ULL + (h << 6) + (h >> 2));
  h ^= clashMix64((uint64_t)z + 0x2545f4914f6cdd1dULL + (h << 6) + (h >> 2));
  return h;
}

inline size_t clashNextPow2(size_t n) {
  size_t p = 1;
  while (p < n) p <<= 1;
  return p;
}

struct ClashSpatialGrid {
  ClashGridMode mode = ClashGridMode::Empty;
  double cellSize = 2.11;
  double invCellSize = 1.0 / 2.11;
  double minX = 0, minY = 0, minZ = 0;
  int64_t nx = 0, ny = 0, nz = 0;
  std::vector<uint32_t> cellOffset;
  std::vector<ActiveAtom> cellAtoms;
  std::vector<ClashCellKey> hashKeys;
  std::vector<uint32_t> hashCellId;
  size_t hashMask = 0;

  void build(const std::vector<ActiveAtom>& atoms, double h) {
    mode = ClashGridMode::Empty;
    cellSize = h;
    invCellSize = 1.0 / h;
    const size_t n = atoms.size();
    if (n == 0) return;

    double loX = atoms[0].x, hiX = atoms[0].x;
    double loY = atoms[0].y, hiY = atoms[0].y;
    double loZ = atoms[0].z, hiZ = atoms[0].z;
    for (size_t i = 1; i < n; ++i) {
      if (atoms[i].x < loX) loX = atoms[i].x;
      if (atoms[i].x > hiX) hiX = atoms[i].x;
      if (atoms[i].y < loY) loY = atoms[i].y;
      if (atoms[i].y > hiY) hiY = atoms[i].y;
      if (atoms[i].z < loZ) loZ = atoms[i].z;
      if (atoms[i].z > hiZ) hiZ = atoms[i].z;
    }

    const double spanX = (hiX - loX) * invCellSize;
    const double spanY = (hiY - loY) * invCellSize;
    const double spanZ = (hiZ - loZ) * invCellSize;
    bool useDense = false;
    int64_t dnx = 0, dny = 0, dnz = 0;
    if (spanX < (double)CLASH_MAX_DENSE_CELLS && spanY < (double)CLASH_MAX_DENSE_CELLS &&
        spanZ < (double)CLASH_MAX_DENSE_CELLS) {
      dnx = (int64_t)std::floor(spanX) + 1;
      dny = (int64_t)std::floor(spanY) + 1;
      dnz = (int64_t)std::floor(spanZ) + 1;
      if (dnx > 0 && dny > 0 && dnz > 0 && dnx <= CLASH_MAX_DENSE_CELLS && dny <= CLASH_MAX_DENSE_CELLS &&
          dnz <= CLASH_MAX_DENSE_CELLS && dnx * dny <= CLASH_MAX_DENSE_CELLS &&
          dnx * dny * dnz <= CLASH_MAX_DENSE_CELLS) {
        useDense = true;
      }
    }

    std::vector<uint32_t> atomCid(n);
    if (useDense) {
      mode = ClashGridMode::Dense3D;
      minX = loX; minY = loY; minZ = loZ;
      nx = dnx; ny = dny; nz = dnz;
      const size_t nCells = (size_t)(nx * ny * nz);
      cellOffset.assign(nCells + 1, 0);
      for (size_t i = 0; i < n; ++i) {
        int64_t ix = (int64_t)std::floor((atoms[i].x - minX) * invCellSize);
        int64_t iy = (int64_t)std::floor((atoms[i].y - minY) * invCellSize);
        int64_t iz = (int64_t)std::floor((atoms[i].z - minZ) * invCellSize);
        if (ix < 0) ix = 0; else if (ix >= nx) ix = nx - 1;
        if (iy < 0) iy = 0; else if (iy >= ny) iy = ny - 1;
        if (iz < 0) iz = 0; else if (iz >= nz) iz = nz - 1;
        const uint32_t cid = (uint32_t)(((ix * ny) + iy) * nz + iz);
        atomCid[i] = cid;
        ++cellOffset[cid + 1];
      }
      for (size_t c = 0; c < nCells; ++c) cellOffset[c + 1] += cellOffset[c];
      cellAtoms.resize(n);
      std::vector<uint32_t> cursor(cellOffset.begin(), cellOffset.begin() + (std::ptrdiff_t)nCells);
      for (size_t i = 0; i < n; ++i) cellAtoms[cursor[atomCid[i]]++] = atoms[i];
      return;
    }

    mode = ClashGridMode::HashCSR;
    const size_t cap = clashNextPow2(std::max<size_t>(16, n * 2));
    hashMask = cap - 1;
    hashKeys.resize(cap);
    hashCellId.assign(cap, UINT32_MAX);
    std::vector<uint32_t> counts;
    counts.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      const int64_t ix = (int64_t)std::floor(atoms[i].x * invCellSize);
      const int64_t iy = (int64_t)std::floor(atoms[i].y * invCellSize);
      const int64_t iz = (int64_t)std::floor(atoms[i].z * invCellSize);
      size_t slot = (size_t)clashHashKey(ix, iy, iz) & hashMask;
      uint32_t cid = UINT32_MAX;
      for (;;) {
        const uint32_t cur = hashCellId[slot];
        if (cur == UINT32_MAX) {
          cid = (uint32_t)counts.size();
          hashKeys[slot] = {ix, iy, iz};
          hashCellId[slot] = cid;
          counts.push_back(1);
          break;
        }
        if (hashKeys[slot].x == ix && hashKeys[slot].y == iy && hashKeys[slot].z == iz) {
          cid = cur;
          ++counts[cid];
          break;
        }
        slot = (slot + 1) & hashMask;
      }
      atomCid[i] = cid;
    }
    const size_t nCells = counts.size();
    cellOffset.assign(nCells + 1, 0);
    for (size_t c = 0; c < nCells; ++c) cellOffset[c + 1] = cellOffset[c] + counts[c];
    cellAtoms.resize(n);
    std::vector<uint32_t> cursor(cellOffset.begin(), cellOffset.begin() + (std::ptrdiff_t)nCells);
    for (size_t i = 0; i < n; ++i) cellAtoms[cursor[atomCid[i]]++] = atoms[i];
  }

  inline int32_t lookupHashCell(int64_t ix, int64_t iy, int64_t iz) const {
    size_t slot = (size_t)clashHashKey(ix, iy, iz) & hashMask;
    for (;;) {
      const uint32_t cur = hashCellId[slot];
      if (cur == UINT32_MAX) return -1;
      if (hashKeys[slot].x == ix && hashKeys[slot].y == iy && hashKeys[slot].z == iz) return (int32_t)cur;
      slot = (slot + 1) & hashMask;
    }
  }

  template <class Fn>
  inline void forEachNeighborCell(double x, double y, double z, Fn&& fn) const {
    if (mode == ClashGridMode::Empty) return;
    if (mode == ClashGridMode::Dense3D) {
      const int64_t cx = (int64_t)std::floor((x - minX) * invCellSize);
      const int64_t cy = (int64_t)std::floor((y - minY) * invCellSize);
      const int64_t cz = (int64_t)std::floor((z - minZ) * invCellSize);
      const int64_t x0 = std::max<int64_t>(0, cx - 1), x1 = std::min<int64_t>(nx - 1, cx + 1);
      const int64_t y0 = std::max<int64_t>(0, cy - 1), y1 = std::min<int64_t>(ny - 1, cy + 1);
      const int64_t z0 = std::max<int64_t>(0, cz - 1), z1 = std::min<int64_t>(nz - 1, cz + 1);
      if (x0 > x1 || y0 > y1 || z0 > z1) return;
      for (int64_t ix = x0; ix <= x1; ++ix) {
        const int64_t xBase = ix * ny;
        for (int64_t iy = y0; iy <= y1; ++iy) {
          const int64_t xyBase = (xBase + iy) * nz;
          // Cells (ix, iy, z0..z1) are contiguous in cellOffset/cellAtoms: 9 merged slices instead of 27 lookups.
          const uint32_t b = cellOffset[(size_t)(xyBase + z0)];
          const uint32_t e = cellOffset[(size_t)(xyBase + z1 + 1)];
          if (b < e) fn(b, e);
        }
      }
      return;
    }
    const int64_t cx = (int64_t)std::floor(x * invCellSize);
    const int64_t cy = (int64_t)std::floor(y * invCellSize);
    const int64_t cz = (int64_t)std::floor(z * invCellSize);
    for (int64_t dx = -1; dx <= 1; ++dx)
      for (int64_t dy = -1; dy <= 1; ++dy)
        for (int64_t dz = -1; dz <= 1; ++dz) {
          const int32_t cid = lookupHashCell(cx + dx, cy + dy, cz + dz);
          if (cid >= 0) {
            const uint32_t b = cellOffset[(size_t)cid], e = cellOffset[(size_t)cid + 1];
            if (b < e) fn(b, e);
          }
        }
  }
};

#if defined(__GNUC__) && defined(__x86_64__) && !defined(__CUDACC__) && !defined(__FMA__)
__attribute__((target("avx2")))
inline void fapeRowAvx2(const double* __restrict__ r, const double* __restrict__ rt, double fmf,
                        size_t M, const double* __restrict__ px, const double* __restrict__ py,
                        const double* __restrict__ pz, const double* __restrict__ tx,
                        const double* __restrict__ ty, const double* __restrict__ tz,
                        const double* __restrict__ pmp, double lengthScale, double clamp,
                        double scale, double Z, double eps, bool needGrad, double& sInOut, double* __restrict__ dR,
                        double* __restrict__ wx, double* __restrict__ wy, double* __restrict__ wz) {
  const __m256d r0 = _mm256_set1_pd(r[0]), r1 = _mm256_set1_pd(r[1]), r2 = _mm256_set1_pd(r[2]);
  const __m256d r3 = _mm256_set1_pd(r[3]), r4 = _mm256_set1_pd(r[4]), r5 = _mm256_set1_pd(r[5]);
  const __m256d r6 = _mm256_set1_pd(r[6]), r7 = _mm256_set1_pd(r[7]), r8 = _mm256_set1_pd(r[8]);
  const __m256d r9 = _mm256_set1_pd(r[9]), r10 = _mm256_set1_pd(r[10]), r11 = _mm256_set1_pd(r[11]);

  const __m256d rt0 = _mm256_set1_pd(rt[0]), rt1 = _mm256_set1_pd(rt[1]), rt2 = _mm256_set1_pd(rt[2]);
  const __m256d rt3 = _mm256_set1_pd(rt[3]), rt4 = _mm256_set1_pd(rt[4]), rt5 = _mm256_set1_pd(rt[5]);
  const __m256d rt6 = _mm256_set1_pd(rt[6]), rt7 = _mm256_set1_pd(rt[7]), rt8 = _mm256_set1_pd(rt[8]);
  const __m256d rt9 = _mm256_set1_pd(rt[9]), rt10 = _mm256_set1_pd(rt[10]), rt11 = _mm256_set1_pd(rt[11]);

  const __m256d fmfV = _mm256_set1_pd(fmf);
  const __m256d lenV = _mm256_set1_pd(lengthScale);
  const __m256d epsV = _mm256_set1_pd(eps);
  const __m256d clampV = _mm256_set1_pd(clamp);
  const __m256d scaleV = _mm256_set1_pd(scale);
  const __m256d zV = _mm256_set1_pd(Z);
  const __m256d infV = _mm256_set1_pd(std::numeric_limits<double>::infinity());
  const bool hasClamp = clamp > 0.0;
  const bool finiteClamp = hasClamp && std::isfinite(clamp);

  double s = sInOut;
  size_t k = 0;
  for (; k + 4 <= M; k += 4) {
    const __m256d v0 = _mm256_sub_pd(_mm256_loadu_pd(px + k), r9);
    const __m256d v1 = _mm256_sub_pd(_mm256_loadu_pd(py + k), r10);
    const __m256d v2 = _mm256_sub_pd(_mm256_loadu_pd(pz + k), r11);
    const __m256d lp0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r0, v0), _mm256_mul_pd(r3, v1)), _mm256_mul_pd(r6, v2));
    const __m256d lp1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r1, v0), _mm256_mul_pd(r4, v1)), _mm256_mul_pd(r7, v2));
    const __m256d lp2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r2, v0), _mm256_mul_pd(r5, v1)), _mm256_mul_pd(r8, v2));

    const __m256d u0 = _mm256_sub_pd(_mm256_loadu_pd(tx + k), rt9);
    const __m256d u1 = _mm256_sub_pd(_mm256_loadu_pd(ty + k), rt10);
    const __m256d u2 = _mm256_sub_pd(_mm256_loadu_pd(tz + k), rt11);
    const __m256d lt0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(rt0, u0), _mm256_mul_pd(rt3, u1)), _mm256_mul_pd(rt6, u2));
    const __m256d lt1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(rt1, u0), _mm256_mul_pd(rt4, u1)), _mm256_mul_pd(rt7, u2));
    const __m256d lt2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(rt2, u0), _mm256_mul_pd(rt5, u1)), _mm256_mul_pd(rt8, u2));

    const __m256d d0 = _mm256_sub_pd(lp0, lt0);
    const __m256d d1 = _mm256_sub_pd(lp1, lt1);
    const __m256d d2 = _mm256_sub_pd(lp2, lt2);
    const __m256d sq = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(d0, d0), _mm256_mul_pd(d1, d1)),
                                                   _mm256_mul_pd(d2, d2)), epsV);
    const __m256d eV = _mm256_sqrt_pd(sq);
    const __m256d wgtV = _mm256_div_pd(_mm256_mul_pd(fmfV, _mm256_loadu_pd(pmp + k)), lenV);

    if (!needGrad) {
      const __m256d chosen = hasClamp ? _mm256_blendv_pd(eV, clampV, _mm256_cmp_pd(eV, clampV, _CMP_GT_OQ)) : eV;
      alignas(32) double termA[4];
      _mm256_store_pd(termA, _mm256_mul_pd(wgtV, chosen));
      s += termA[0]; s += termA[1]; s += termA[2]; s += termA[3];
      continue;
    }

    const int okMask = finiteClamp ? _mm256_movemask_pd(_mm256_cmp_pd(eV, clampV, _CMP_LE_OQ))
                                   : (!hasClamp ? _mm256_movemask_pd(_mm256_cmp_pd(eV, infV, _CMP_LT_OQ)) : 0);
    if (okMask == 0xF) {
      const __m256d termV = _mm256_mul_pd(wgtV, eV);
      const __m256d g0V = _mm256_div_pd(_mm256_mul_pd(scaleV, wgtV), _mm256_mul_pd(zV, eV));
      const __m256d gx = _mm256_mul_pd(g0V, d0);
      const __m256d gy = _mm256_mul_pd(g0V, d1);
      const __m256d gz = _mm256_mul_pd(g0V, d2);
      const __m256d dv0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r0, gx), _mm256_mul_pd(r1, gy)), _mm256_mul_pd(r2, gz));
      const __m256d dv1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r3, gx), _mm256_mul_pd(r4, gy)), _mm256_mul_pd(r5, gz));
      const __m256d dv2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r6, gx), _mm256_mul_pd(r7, gy)), _mm256_mul_pd(r8, gz));
      if (wx) {
        _mm256_storeu_pd(wx + k, _mm256_add_pd(_mm256_loadu_pd(wx + k), dv0));
        _mm256_storeu_pd(wy + k, _mm256_add_pd(_mm256_loadu_pd(wy + k), dv1));
        _mm256_storeu_pd(wz + k, _mm256_add_pd(_mm256_loadu_pd(wz + k), dv2));
      }
      alignas(32) double termA[4], v0A[4], v1A[4], v2A[4], gxA[4], gyA[4], gzA[4], dv0A[4], dv1A[4], dv2A[4];
      _mm256_store_pd(termA, termV);
      _mm256_store_pd(v0A, v0); _mm256_store_pd(v1A, v1); _mm256_store_pd(v2A, v2);
      _mm256_store_pd(gxA, gx); _mm256_store_pd(gyA, gy); _mm256_store_pd(gzA, gz);
      _mm256_store_pd(dv0A, dv0); _mm256_store_pd(dv1A, dv1); _mm256_store_pd(dv2A, dv2);
      for (int ln = 0; ln < 4; ++ln) {
        s += termA[ln];
        dR[0] += v0A[ln] * gxA[ln]; dR[1] += v0A[ln] * gyA[ln]; dR[2] += v0A[ln] * gzA[ln];
        dR[3] += v1A[ln] * gxA[ln]; dR[4] += v1A[ln] * gyA[ln]; dR[5] += v1A[ln] * gzA[ln];
        dR[6] += v2A[ln] * gxA[ln]; dR[7] += v2A[ln] * gyA[ln]; dR[8] += v2A[ln] * gzA[ln];
        dR[9] -= dv0A[ln]; dR[10] -= dv1A[ln]; dR[11] -= dv2A[ln];
      }
    } else {
      alignas(32) double eA[4], wgtA[4], d0A[4], d1A[4], d2A[4], v0A[4], v1A[4], v2A[4];
      _mm256_store_pd(eA, eV); _mm256_store_pd(wgtA, wgtV);
      _mm256_store_pd(d0A, d0); _mm256_store_pd(d1A, d1); _mm256_store_pd(d2A, d2);
      _mm256_store_pd(v0A, v0); _mm256_store_pd(v1A, v1); _mm256_store_pd(v2A, v2);
      for (int ln = 0; ln < 4; ++ln) {
        const bool cl = hasClamp && eA[ln] > clamp;
        s += wgtA[ln] * (cl ? clamp : eA[ln]);
        if (cl) continue;
        const double g0 = scale * wgtA[ln] / (Z * eA[ln]);
        const double g[3] = {g0 * d0A[ln], g0 * d1A[ln], g0 * d2A[ln]};
        const double v[3] = {v0A[ln], v1A[ln], v2A[ln]};
        double dv[3];
        for (int i = 0; i < 3; ++i) {
          dv[i] = r[i * 3] * g[0] + r[i * 3 + 1] * g[1] + r[i * 3 + 2] * g[2];
          for (int j = 0; j < 3; ++j) dR[i * 3 + j] += v[i] * g[j];
        }
        if (wx) { wx[k + ln] += dv[0]; wy[k + ln] += dv[1]; wz[k + ln] += dv[2]; }
        for (int c = 0; c < 3; ++c) dR[9 + c] -= dv[c];
      }
    }
  }
  for (; k < M; ++k) {
    const double v[3] = {px[k] - r[9], py[k] - r[10], pz[k] - r[11]};
    const double lp[3] = {r[0] * v[0] + r[3] * v[1] + r[6] * v[2],
                          r[1] * v[0] + r[4] * v[1] + r[7] * v[2],
                          r[2] * v[0] + r[5] * v[1] + r[8] * v[2]};
    const double u[3] = {tx[k] - rt[9], ty[k] - rt[10], tz[k] - rt[11]};
    const double lt[3] = {rt[0] * u[0] + rt[3] * u[1] + rt[6] * u[2],
                          rt[1] * u[0] + rt[4] * u[1] + rt[7] * u[2],
                          rt[2] * u[0] + rt[5] * u[1] + rt[8] * u[2]};
    const double d[3] = {lp[0] - lt[0], lp[1] - lt[1], lp[2] - lt[2]};
    const double e = sqrtNonNeg(d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + eps);
    const double wgt = fmf * pmp[k] / lengthScale;
    const bool cl = hasClamp && e > clamp;
    s += wgt * (cl ? clamp : e);
    if (cl || !needGrad) continue;
    const double g0 = scale * wgt / (Z * e);
    const double g[3] = {g0 * d[0], g0 * d[1], g0 * d[2]};
    double dv[3];
    for (int i = 0; i < 3; ++i) {
      dv[i] = r[i * 3] * g[0] + r[i * 3 + 1] * g[1] + r[i * 3 + 2] * g[2];
      for (int j = 0; j < 3; ++j) dR[i * 3 + j] += v[i] * g[j];
    }
    if (wx) { wx[k] += dv[0]; wy[k] += dv[1]; wz[k] += dv[2]; }
    for (int c = 0; c < 3; ++c) dR[9 + c] -= dv[c];
  }
  sInOut = s;
}

__attribute__((target("avx2")))
inline void fapeDualRowAvx2(const double* __restrict__ r, const double* __restrict__ rt, double fmf,
                            size_t M, const double* __restrict__ px, const double* __restrict__ py,
                            const double* __restrict__ pz, const double* __restrict__ tx,
                            const double* __restrict__ ty, const double* __restrict__ tz,
                            const double* __restrict__ pmp, double lengthScale, double clamp1,
                            double scale1, double scale2, double Z, double eps,
                            double& s1Out, double& s2Out, double* __restrict__ dR1, double* __restrict__ dR2,
                            double* __restrict__ wx1, double* __restrict__ wy1, double* __restrict__ wz1,
                            double* __restrict__ wx2, double* __restrict__ wy2, double* __restrict__ wz2) {
  const __m256d r0 = _mm256_set1_pd(r[0]), r1 = _mm256_set1_pd(r[1]), r2 = _mm256_set1_pd(r[2]);
  const __m256d r3 = _mm256_set1_pd(r[3]), r4 = _mm256_set1_pd(r[4]), r5 = _mm256_set1_pd(r[5]);
  const __m256d r6 = _mm256_set1_pd(r[6]), r7 = _mm256_set1_pd(r[7]), r8 = _mm256_set1_pd(r[8]);
  const __m256d r9 = _mm256_set1_pd(r[9]), r10 = _mm256_set1_pd(r[10]), r11 = _mm256_set1_pd(r[11]);

  const __m256d rt0 = _mm256_set1_pd(rt[0]), rt1 = _mm256_set1_pd(rt[1]), rt2 = _mm256_set1_pd(rt[2]);
  const __m256d rt3 = _mm256_set1_pd(rt[3]), rt4 = _mm256_set1_pd(rt[4]), rt5 = _mm256_set1_pd(rt[5]);
  const __m256d rt6 = _mm256_set1_pd(rt[6]), rt7 = _mm256_set1_pd(rt[7]), rt8 = _mm256_set1_pd(rt[8]);
  const __m256d rt9 = _mm256_set1_pd(rt[9]), rt10 = _mm256_set1_pd(rt[10]), rt11 = _mm256_set1_pd(rt[11]);

  const __m256d fmfV = _mm256_set1_pd(fmf), lenV = _mm256_set1_pd(lengthScale), epsV = _mm256_set1_pd(eps);
  const __m256d clampV = _mm256_set1_pd(clamp1), sc1V = _mm256_set1_pd(scale1), sc2V = _mm256_set1_pd(scale2), zV = _mm256_set1_pd(Z);
  const bool hasClamp = clamp1 > 0.0;
  const bool finiteClamp = hasClamp && std::isfinite(clamp1);

  double s1 = s1Out, s2 = s2Out;
  size_t k = 0;
  for (; k + 4 <= M; k += 4) {
    const __m256d v0 = _mm256_sub_pd(_mm256_loadu_pd(px + k), r9);
    const __m256d v1 = _mm256_sub_pd(_mm256_loadu_pd(py + k), r10);
    const __m256d v2 = _mm256_sub_pd(_mm256_loadu_pd(pz + k), r11);
    const __m256d lp0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r0, v0), _mm256_mul_pd(r3, v1)), _mm256_mul_pd(r6, v2));
    const __m256d lp1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r1, v0), _mm256_mul_pd(r4, v1)), _mm256_mul_pd(r7, v2));
    const __m256d lp2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r2, v0), _mm256_mul_pd(r5, v1)), _mm256_mul_pd(r8, v2));

    const __m256d u0 = _mm256_sub_pd(_mm256_loadu_pd(tx + k), rt9);
    const __m256d u1 = _mm256_sub_pd(_mm256_loadu_pd(ty + k), rt10);
    const __m256d u2 = _mm256_sub_pd(_mm256_loadu_pd(tz + k), rt11);
    const __m256d lt0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(rt0, u0), _mm256_mul_pd(rt3, u1)), _mm256_mul_pd(rt6, u2));
    const __m256d lt1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(rt1, u0), _mm256_mul_pd(rt4, u1)), _mm256_mul_pd(rt7, u2));
    const __m256d lt2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(rt2, u0), _mm256_mul_pd(rt5, u1)), _mm256_mul_pd(rt8, u2));

    const __m256d d0 = _mm256_sub_pd(lp0, lt0);
    const __m256d d1 = _mm256_sub_pd(lp1, lt1);
    const __m256d d2 = _mm256_sub_pd(lp2, lt2);
    const __m256d sq = _mm256_add_pd(_mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(d0, d0), _mm256_mul_pd(d1, d1)),
                                                   _mm256_mul_pd(d2, d2)), epsV);
    const __m256d eV = _mm256_sqrt_pd(sq);
    const __m256d wgtV = _mm256_div_pd(_mm256_mul_pd(fmfV, _mm256_loadu_pd(pmp + k)), lenV);

    if (finiteClamp && _mm256_movemask_pd(_mm256_cmp_pd(eV, clampV, _CMP_LE_OQ)) == 0xF) {
      const __m256d termV = _mm256_mul_pd(wgtV, eV);
      const __m256d zeV = _mm256_mul_pd(zV, eV);
      alignas(32) double termA[4], v0A[4], v1A[4], v2A[4];
      _mm256_store_pd(termA, termV);
      _mm256_store_pd(v0A, v0); _mm256_store_pd(v1A, v1); _mm256_store_pd(v2A, v2);
      // Clamped branch (all 4 unclamped)
      {
        const __m256d g0V = _mm256_div_pd(_mm256_mul_pd(sc1V, wgtV), zeV);
        const __m256d gx = _mm256_mul_pd(g0V, d0), gy = _mm256_mul_pd(g0V, d1), gz = _mm256_mul_pd(g0V, d2);
        const __m256d dv0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r0, gx), _mm256_mul_pd(r1, gy)), _mm256_mul_pd(r2, gz));
        const __m256d dv1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r3, gx), _mm256_mul_pd(r4, gy)), _mm256_mul_pd(r5, gz));
        const __m256d dv2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r6, gx), _mm256_mul_pd(r7, gy)), _mm256_mul_pd(r8, gz));
        _mm256_storeu_pd(wx1 + k, _mm256_add_pd(_mm256_loadu_pd(wx1 + k), dv0));
        _mm256_storeu_pd(wy1 + k, _mm256_add_pd(_mm256_loadu_pd(wy1 + k), dv1));
        _mm256_storeu_pd(wz1 + k, _mm256_add_pd(_mm256_loadu_pd(wz1 + k), dv2));
        alignas(32) double gxA[4], gyA[4], gzA[4], dv0A[4], dv1A[4], dv2A[4];
        _mm256_store_pd(gxA, gx); _mm256_store_pd(gyA, gy); _mm256_store_pd(gzA, gz);
        _mm256_store_pd(dv0A, dv0); _mm256_store_pd(dv1A, dv1); _mm256_store_pd(dv2A, dv2);
        for (int ln = 0; ln < 4; ++ln) {
          s1 += termA[ln];
          dR1[0] += v0A[ln] * gxA[ln]; dR1[1] += v0A[ln] * gyA[ln]; dR1[2] += v0A[ln] * gzA[ln];
          dR1[3] += v1A[ln] * gxA[ln]; dR1[4] += v1A[ln] * gyA[ln]; dR1[5] += v1A[ln] * gzA[ln];
          dR1[6] += v2A[ln] * gxA[ln]; dR1[7] += v2A[ln] * gyA[ln]; dR1[8] += v2A[ln] * gzA[ln];
          dR1[9] -= dv0A[ln]; dR1[10] -= dv1A[ln]; dR1[11] -= dv2A[ln];
        }
      }
      // Unclamped branch
      {
        const __m256d g0V = _mm256_div_pd(_mm256_mul_pd(sc2V, wgtV), zeV);
        const __m256d gx = _mm256_mul_pd(g0V, d0), gy = _mm256_mul_pd(g0V, d1), gz = _mm256_mul_pd(g0V, d2);
        const __m256d dv0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r0, gx), _mm256_mul_pd(r1, gy)), _mm256_mul_pd(r2, gz));
        const __m256d dv1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r3, gx), _mm256_mul_pd(r4, gy)), _mm256_mul_pd(r5, gz));
        const __m256d dv2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(r6, gx), _mm256_mul_pd(r7, gy)), _mm256_mul_pd(r8, gz));
        _mm256_storeu_pd(wx2 + k, _mm256_add_pd(_mm256_loadu_pd(wx2 + k), dv0));
        _mm256_storeu_pd(wy2 + k, _mm256_add_pd(_mm256_loadu_pd(wy2 + k), dv1));
        _mm256_storeu_pd(wz2 + k, _mm256_add_pd(_mm256_loadu_pd(wz2 + k), dv2));
        alignas(32) double gxA[4], gyA[4], gzA[4], dv0A[4], dv1A[4], dv2A[4];
        _mm256_store_pd(gxA, gx); _mm256_store_pd(gyA, gy); _mm256_store_pd(gzA, gz);
        _mm256_store_pd(dv0A, dv0); _mm256_store_pd(dv1A, dv1); _mm256_store_pd(dv2A, dv2);
        for (int ln = 0; ln < 4; ++ln) {
          s2 += termA[ln];
          dR2[0] += v0A[ln] * gxA[ln]; dR2[1] += v0A[ln] * gyA[ln]; dR2[2] += v0A[ln] * gzA[ln];
          dR2[3] += v1A[ln] * gxA[ln]; dR2[4] += v1A[ln] * gyA[ln]; dR2[5] += v1A[ln] * gzA[ln];
          dR2[6] += v2A[ln] * gxA[ln]; dR2[7] += v2A[ln] * gyA[ln]; dR2[8] += v2A[ln] * gzA[ln];
          dR2[9] -= dv0A[ln]; dR2[10] -= dv1A[ln]; dR2[11] -= dv2A[ln];
        }
      }
    } else {
      alignas(32) double eA[4], wgtA[4], d0A[4], d1A[4], d2A[4], v0A[4], v1A[4], v2A[4];
      _mm256_store_pd(eA, eV); _mm256_store_pd(wgtA, wgtV);
      _mm256_store_pd(d0A, d0); _mm256_store_pd(d1A, d1); _mm256_store_pd(d2A, d2);
      _mm256_store_pd(v0A, v0); _mm256_store_pd(v1A, v1); _mm256_store_pd(v2A, v2);
      for (int ln = 0; ln < 4; ++ln) {
        const double v[3] = {v0A[ln], v1A[ln], v2A[ln]};
        const bool cl = hasClamp && eA[ln] > clamp1;
        s1 += wgtA[ln] * (cl ? clamp1 : eA[ln]);
        if (!cl) {
          const double g0 = scale1 * wgtA[ln] / (Z * eA[ln]);
          const double g[3] = {g0 * d0A[ln], g0 * d1A[ln], g0 * d2A[ln]};
          double dv[3];
          for (int i = 0; i < 3; ++i) {
            dv[i] = r[i * 3] * g[0] + r[i * 3 + 1] * g[1] + r[i * 3 + 2] * g[2];
            for (int j = 0; j < 3; ++j) dR1[i * 3 + j] += v[i] * g[j];
          }
          wx1[k + ln] += dv[0]; wy1[k + ln] += dv[1]; wz1[k + ln] += dv[2];
          for (int c = 0; c < 3; ++c) dR1[9 + c] -= dv[c];
        }
        s2 += wgtA[ln] * eA[ln];
        {
          const double g0 = scale2 * wgtA[ln] / (Z * eA[ln]);
          const double g[3] = {g0 * d0A[ln], g0 * d1A[ln], g0 * d2A[ln]};
          double dv[3];
          for (int i = 0; i < 3; ++i) {
            dv[i] = r[i * 3] * g[0] + r[i * 3 + 1] * g[1] + r[i * 3 + 2] * g[2];
            for (int j = 0; j < 3; ++j) dR2[i * 3 + j] += v[i] * g[j];
          }
          wx2[k + ln] += dv[0]; wy2[k + ln] += dv[1]; wz2[k + ln] += dv[2];
          for (int c = 0; c < 3; ++c) dR2[9 + c] -= dv[c];
        }
      }
    }
  }
  for (; k < M; ++k) {
    const double v[3] = {px[k] - r[9], py[k] - r[10], pz[k] - r[11]};
    const double lp[3] = {r[0] * v[0] + r[3] * v[1] + r[6] * v[2],
                          r[1] * v[0] + r[4] * v[1] + r[7] * v[2],
                          r[2] * v[0] + r[5] * v[1] + r[8] * v[2]};
    const double u[3] = {tx[k] - rt[9], ty[k] - rt[10], tz[k] - rt[11]};
    const double lt[3] = {rt[0] * u[0] + rt[3] * u[1] + rt[6] * u[2],
                          rt[1] * u[0] + rt[4] * u[1] + rt[7] * u[2],
                          rt[2] * u[0] + rt[5] * u[1] + rt[8] * u[2]};
    const double d[3] = {lp[0] - lt[0], lp[1] - lt[1], lp[2] - lt[2]};
    const double e = sqrtNonNeg(d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + eps);
    const double wgt = fmf * pmp[k] / lengthScale;
    const bool cl = hasClamp && e > clamp1;
    s1 += wgt * (cl ? clamp1 : e);
    if (!cl) {
      const double g0 = scale1 * wgt / (Z * e);
      const double g[3] = {g0 * d[0], g0 * d[1], g0 * d[2]};
      double dv[3];
      for (int i = 0; i < 3; ++i) {
        dv[i] = r[i * 3] * g[0] + r[i * 3 + 1] * g[1] + r[i * 3 + 2] * g[2];
        for (int j = 0; j < 3; ++j) dR1[i * 3 + j] += v[i] * g[j];
      }
      wx1[k] += dv[0]; wy1[k] += dv[1]; wz1[k] += dv[2];
      for (int c = 0; c < 3; ++c) dR1[9 + c] -= dv[c];
    }
    s2 += wgt * e;
    {
      const double g0 = scale2 * wgt / (Z * e);
      const double g[3] = {g0 * d[0], g0 * d[1], g0 * d[2]};
      double dv[3];
      for (int i = 0; i < 3; ++i) {
        dv[i] = r[i * 3] * g[0] + r[i * 3 + 1] * g[1] + r[i * 3 + 2] * g[2];
        for (int j = 0; j < 3; ++j) dR2[i * 3 + j] += v[i] * g[j];
      }
      wx2[k] += dv[0]; wy2[k] += dv[1]; wz2[k] += dv[2];
      for (int c = 0; c < 3; ++c) dR2[9 + c] -= dv[c];
    }
  }
  s1Out = s1;
  s2Out = s2;
}

__attribute__((target("avx2")))
inline void renameAtomAvx2(double px, double py, double pz, double gx0, double gy0, double gz0,
                           double ax0, double ay0, double az0, size_t M,
                           const double* __restrict__ ux, const double* __restrict__ uy, const double* __restrict__ uz,
                           const double* __restrict__ gx, const double* __restrict__ gy, const double* __restrict__ gz,
                           const double* __restrict__ ax, const double* __restrict__ ay, const double* __restrict__ az,
                           bool useCache, bool saveCache, double* __restrict__ dgCache, double* __restrict__ daCache,
                           double& s, double& sa) {
  const __m256d pxV = _mm256_set1_pd(px), pyV = _mm256_set1_pd(py), pzV = _mm256_set1_pd(pz);
  const __m256d gx0V = _mm256_set1_pd(gx0), gy0V = _mm256_set1_pd(gy0), gz0V = _mm256_set1_pd(gz0);
  const __m256d ax0V = _mm256_set1_pd(ax0), ay0V = _mm256_set1_pd(ay0), az0V = _mm256_set1_pd(az0);
  const __m256d epsV = _mm256_set1_pd(1e-10);
  size_t k = 0;
  for (; k + 4 <= M; k += 4) {
    const __m256d dxp = _mm256_sub_pd(pxV, _mm256_loadu_pd(ux + k));
    const __m256d dyp = _mm256_sub_pd(pyV, _mm256_loadu_pd(uy + k));
    const __m256d dzp = _mm256_sub_pd(pzV, _mm256_loadu_pd(uz + k));
    const __m256d dpV = _mm256_sqrt_pd(_mm256_add_pd(
        _mm256_add_pd(_mm256_add_pd(epsV, _mm256_mul_pd(dxp, dxp)), _mm256_mul_pd(dyp, dyp)), _mm256_mul_pd(dzp, dzp)));
    __m256d dgV, daV;
    if (useCache) {
      dgV = _mm256_loadu_pd(daCache + k);
      daV = _mm256_loadu_pd(dgCache + k);
    } else {
      const __m256d tgx = _mm256_loadu_pd(gx + k), tgy = _mm256_loadu_pd(gy + k), tgz = _mm256_loadu_pd(gz + k);
      const __m256d dxg = _mm256_sub_pd(gx0V, tgx), dyg = _mm256_sub_pd(gy0V, tgy), dzg = _mm256_sub_pd(gz0V, tgz);
      dgV = _mm256_sqrt_pd(_mm256_add_pd(
          _mm256_add_pd(_mm256_add_pd(epsV, _mm256_mul_pd(dxg, dxg)), _mm256_mul_pd(dyg, dyg)), _mm256_mul_pd(dzg, dzg)));
      const __m256d tax = ax ? _mm256_loadu_pd(ax + k) : tgx;
      const __m256d tay = ay ? _mm256_loadu_pd(ay + k) : tgy;
      const __m256d taz = az ? _mm256_loadu_pd(az + k) : tgz;
      const __m256d dxa = _mm256_sub_pd(ax0V, tax), dya = _mm256_sub_pd(ay0V, tay), dza = _mm256_sub_pd(az0V, taz);
      daV = _mm256_sqrt_pd(_mm256_add_pd(
          _mm256_add_pd(_mm256_add_pd(epsV, _mm256_mul_pd(dxa, dxa)), _mm256_mul_pd(dya, dya)), _mm256_mul_pd(dza, dza)));
      if (saveCache) {
        _mm256_storeu_pd(dgCache + k, dgV);
        _mm256_storeu_pd(daCache + k, daV);
      }
    }
    const __m256d eg = _mm256_sub_pd(dpV, dgV), ea = _mm256_sub_pd(dpV, daV);
    const __m256d esV = _mm256_sqrt_pd(_mm256_add_pd(epsV, _mm256_mul_pd(eg, eg)));
    const __m256d esaV = _mm256_sqrt_pd(_mm256_add_pd(epsV, _mm256_mul_pd(ea, ea)));
    alignas(32) double esA[4], esaA[4];
    _mm256_store_pd(esA, esV);
    _mm256_store_pd(esaA, esaV);
    s += esA[0]; s += esA[1]; s += esA[2]; s += esA[3];
    sa += esaA[0]; sa += esaA[1]; sa += esaA[2]; sa += esaA[3];
  }
  for (; k < M; ++k) {
    const double dxp = px - ux[k], dyp = py - uy[k], dzp = pz - uz[k];
    const double dp = sqrtNonNeg(((1e-10 + dxp * dxp) + dyp * dyp) + dzp * dzp);
    double dg, da;
    if (useCache) {
      dg = daCache[k];
      da = dgCache[k];
    } else {
      const double dxg = gx0 - gx[k], dyg = gy0 - gy[k], dzg = gz0 - gz[k];
      dg = sqrtNonNeg(((1e-10 + dxg * dxg) + dyg * dyg) + dzg * dzg);
      const double dxa = ax0 - (ax ? ax[k] : gx[k]);
      const double dya = ay0 - (ay ? ay[k] : gy[k]);
      const double dza = az0 - (az ? az[k] : gz[k]);
      da = sqrtNonNeg(((1e-10 + dxa * dxa) + dya * dya) + dza * dza);
      if (saveCache) { dgCache[k] = dg; daCache[k] = da; }
    }
    s += sqrtNonNeg(1e-10 + (dp - dg) * (dp - dg));
    sa += sqrtNonNeg(1e-10 + (dp - da) * (dp - da));
  }
}
#endif

inline void fapeRowScalar(const double* __restrict__ r, const double* __restrict__ rt, double fmf,
                          size_t M, const double* __restrict__ px, const double* __restrict__ py,
                          const double* __restrict__ pz, const double* __restrict__ tx,
                          const double* __restrict__ ty, const double* __restrict__ tz,
                          const double* __restrict__ pmp, double lengthScale, double clamp,
                          double scale, double Z, double eps, bool needGrad, double& sInOut, double* __restrict__ dR,
                          double* __restrict__ wx, double* __restrict__ wy, double* __restrict__ wz) {
  const double r0 = r[0], r1 = r[1], r2 = r[2], r3 = r[3], r4 = r[4], r5 = r[5];
  const double r6 = r[6], r7 = r[7], r8 = r[8], r9 = r[9], r10 = r[10], r11 = r[11];
  const double rt0 = rt[0], rt1 = rt[1], rt2 = rt[2], rt3 = rt[3], rt4 = rt[4], rt5 = rt[5];
  const double rt6 = rt[6], rt7 = rt[7], rt8 = rt[8], rt9 = rt[9], rt10 = rt[10], rt11 = rt[11];
  const bool hasClamp = clamp > 0.0;
  double s = sInOut;
  if (!needGrad) {
    for (size_t k = 0; k < M; ++k) {
      const double v0 = px[k] - r9, v1 = py[k] - r10, v2 = pz[k] - r11;
      const double lp0 = r0 * v0 + r3 * v1 + r6 * v2;
      const double lp1 = r1 * v0 + r4 * v1 + r7 * v2;
      const double lp2 = r2 * v0 + r5 * v1 + r8 * v2;
      const double u0 = tx[k] - rt9, u1 = ty[k] - rt10, u2 = tz[k] - rt11;
      const double lt0 = rt0 * u0 + rt3 * u1 + rt6 * u2;
      const double lt1 = rt1 * u0 + rt4 * u1 + rt7 * u2;
      const double lt2 = rt2 * u0 + rt5 * u1 + rt8 * u2;
      const double d0 = lp0 - lt0, d1 = lp1 - lt1, d2 = lp2 - lt2;
      const double e = sqrtNonNeg(d0 * d0 + d1 * d1 + d2 * d2 + eps);
      const double wgt = fmf * pmp[k] / lengthScale;
      const bool cl = hasClamp && e > clamp;
      s += wgt * (cl ? clamp : e);
    }
    sInOut = s;
    return;
  }
  const bool doWx = (wx != nullptr);
  double dr0 = dR[0], dr1 = dR[1], dr2 = dR[2], dr3 = dR[3], dr4 = dR[4], dr5 = dR[5];
  double dr6 = dR[6], dr7 = dR[7], dr8 = dR[8], dr9 = dR[9], dr10 = dR[10], dr11 = dR[11];
  for (size_t k = 0; k < M; ++k) {
    const double v0 = px[k] - r9, v1 = py[k] - r10, v2 = pz[k] - r11;
    const double lp0 = r0 * v0 + r3 * v1 + r6 * v2;
    const double lp1 = r1 * v0 + r4 * v1 + r7 * v2;
    const double lp2 = r2 * v0 + r5 * v1 + r8 * v2;
    const double u0 = tx[k] - rt9, u1 = ty[k] - rt10, u2 = tz[k] - rt11;
    const double lt0 = rt0 * u0 + rt3 * u1 + rt6 * u2;
    const double lt1 = rt1 * u0 + rt4 * u1 + rt7 * u2;
    const double lt2 = rt2 * u0 + rt5 * u1 + rt8 * u2;
    const double d0 = lp0 - lt0, d1 = lp1 - lt1, d2 = lp2 - lt2;
    const double e = sqrtNonNeg(d0 * d0 + d1 * d1 + d2 * d2 + eps);
    const double wgt = fmf * pmp[k] / lengthScale;
    const bool cl = hasClamp && e > clamp;
    s += wgt * (cl ? clamp : e);
    if (cl) continue;
    const double g0 = scale * wgt / (Z * e);
    const double gx = g0 * d0, gy = g0 * d1, gz = g0 * d2;
    const double dv0 = r0 * gx + r1 * gy + r2 * gz;
    const double dv1 = r3 * gx + r4 * gy + r5 * gz;
    const double dv2 = r6 * gx + r7 * gy + r8 * gz;
    dr0 += v0 * gx; dr1 += v0 * gy; dr2 += v0 * gz;
    dr3 += v1 * gx; dr4 += v1 * gy; dr5 += v1 * gz;
    dr6 += v2 * gx; dr7 += v2 * gy; dr8 += v2 * gz;
    if (doWx) { wx[k] += dv0; wy[k] += dv1; wz[k] += dv2; }
    dr9 -= dv0; dr10 -= dv1; dr11 -= dv2;
  }
  dR[0] = dr0; dR[1] = dr1; dR[2] = dr2; dR[3] = dr3; dR[4] = dr4; dR[5] = dr5;
  dR[6] = dr6; dR[7] = dr7; dR[8] = dr8; dR[9] = dr9; dR[10] = dr10; dR[11] = dr11;
  sInOut = s;
}

// Single-pass scalar fused clamped+unclamped FAPE row (exact 0-ULP match to two fapeRowScalar calls).
inline void fapeDualRowScalar(const double* __restrict__ r, const double* __restrict__ rt, double fmf,
                              size_t M, const double* __restrict__ px, const double* __restrict__ py,
                              const double* __restrict__ pz, const double* __restrict__ tx,
                              const double* __restrict__ ty, const double* __restrict__ tz,
                              const double* __restrict__ pmp, double lengthScale, double clamp1,
                              double scale1, double scale2, double Z, double eps,
                              double& s1Out, double& s2Out, double* __restrict__ dR1, double* __restrict__ dR2,
                              double* __restrict__ wx1, double* __restrict__ wy1, double* __restrict__ wz1,
                              double* __restrict__ wx2, double* __restrict__ wy2, double* __restrict__ wz2) {
  const double r0 = r[0], r1 = r[1], r2 = r[2], r3 = r[3], r4 = r[4], r5 = r[5];
  const double r6 = r[6], r7 = r[7], r8 = r[8], r9 = r[9], r10 = r[10], r11 = r[11];
  const double rt0 = rt[0], rt1 = rt[1], rt2 = rt[2], rt3 = rt[3], rt4 = rt[4], rt5 = rt[5];
  const double rt6 = rt[6], rt7 = rt[7], rt8 = rt[8], rt9 = rt[9], rt10 = rt[10], rt11 = rt[11];
  const bool hasClamp = clamp1 > 0.0;
  double s1 = s1Out, s2 = s2Out;
  double a0 = dR1[0], a1 = dR1[1], a2 = dR1[2], a3 = dR1[3], a4 = dR1[4], a5 = dR1[5];
  double a6 = dR1[6], a7 = dR1[7], a8 = dR1[8], a9 = dR1[9], a10 = dR1[10], a11 = dR1[11];
  double b0 = dR2[0], b1 = dR2[1], b2 = dR2[2], b3 = dR2[3], b4 = dR2[4], b5 = dR2[5];
  double b6 = dR2[6], b7 = dR2[7], b8 = dR2[8], b9 = dR2[9], b10 = dR2[10], b11 = dR2[11];
  for (size_t k = 0; k < M; ++k) {
    const double v0 = px[k] - r9, v1 = py[k] - r10, v2 = pz[k] - r11;
    const double lp0 = r0 * v0 + r3 * v1 + r6 * v2;
    const double lp1 = r1 * v0 + r4 * v1 + r7 * v2;
    const double lp2 = r2 * v0 + r5 * v1 + r8 * v2;
    const double u0 = tx[k] - rt9, u1 = ty[k] - rt10, u2 = tz[k] - rt11;
    const double lt0 = rt0 * u0 + rt3 * u1 + rt6 * u2;
    const double lt1 = rt1 * u0 + rt4 * u1 + rt7 * u2;
    const double lt2 = rt2 * u0 + rt5 * u1 + rt8 * u2;
    const double d0 = lp0 - lt0, d1 = lp1 - lt1, d2 = lp2 - lt2;
    const double e = sqrtNonNeg(d0 * d0 + d1 * d1 + d2 * d2 + eps);
    const double wgt = fmf * pmp[k] / lengthScale;
    const double ze = Z * e;
    const bool cl = hasClamp && e > clamp1;
    s1 += wgt * (cl ? clamp1 : e);
    if (!cl) {
      const double g0 = scale1 * wgt / ze;
      const double gx = g0 * d0, gy = g0 * d1, gz = g0 * d2;
      const double dv0 = r0 * gx + r1 * gy + r2 * gz;
      const double dv1 = r3 * gx + r4 * gy + r5 * gz;
      const double dv2 = r6 * gx + r7 * gy + r8 * gz;
      a0 += v0 * gx; a1 += v0 * gy; a2 += v0 * gz;
      a3 += v1 * gx; a4 += v1 * gy; a5 += v1 * gz;
      a6 += v2 * gx; a7 += v2 * gy; a8 += v2 * gz;
      wx1[k] += dv0; wy1[k] += dv1; wz1[k] += dv2;
      a9 -= dv0; a10 -= dv1; a11 -= dv2;
    }
    s2 += wgt * e;
    {
      const double g0 = scale2 * wgt / ze;
      const double gx = g0 * d0, gy = g0 * d1, gz = g0 * d2;
      const double dv0 = r0 * gx + r1 * gy + r2 * gz;
      const double dv1 = r3 * gx + r4 * gy + r5 * gz;
      const double dv2 = r6 * gx + r7 * gy + r8 * gz;
      b0 += v0 * gx; b1 += v0 * gy; b2 += v0 * gz;
      b3 += v1 * gx; b4 += v1 * gy; b5 += v1 * gz;
      b6 += v2 * gx; b7 += v2 * gy; b8 += v2 * gz;
      wx2[k] += dv0; wy2[k] += dv1; wz2[k] += dv2;
      b9 -= dv0; b10 -= dv1; b11 -= dv2;
    }
  }
  dR1[0] = a0; dR1[1] = a1; dR1[2] = a2; dR1[3] = a3; dR1[4] = a4; dR1[5] = a5;
  dR1[6] = a6; dR1[7] = a7; dR1[8] = a8; dR1[9] = a9; dR1[10] = a10; dR1[11] = a11;
  dR2[0] = b0; dR2[1] = b1; dR2[2] = b2; dR2[3] = b3; dR2[4] = b4; dR2[5] = b5;
  dR2[6] = b6; dR2[7] = b7; dR2[8] = b8; dR2[9] = b9; dR2[10] = b10; dR2[11] = b11;
  s1Out = s1;
  s2Out = s2;
}

template <bool Overwrite>
inline double softmaxXentCore(const double* logits, int K, int label, double scale, double* g) {
  int peak = 0;
  double mx = logits[0];
  for (int k = 1; k < K; ++k) {
    if (logits[k] > mx) { mx = logits[k]; peak = k; }
  }
  if (K <= 64 && g) {
    double shifted[64];
    double tail = 0;
    for (int k = 0; k < peak; ++k) {
      const double d = logits[k] - mx;
      shifted[k] = d;
      tail += std::exp(d);
    }
    shifted[peak] = logits[peak] - mx;
    for (int k = peak + 1; k < K; ++k) {
      const double d = logits[k] - mx;
      shifted[k] = d;
      tail += std::exp(d);
    }
    const double logZ = std::log1p(tail);
    if constexpr (Overwrite) {
      if (scale == 0.0 && !std::signbit(scale) && std::isfinite(mx) && std::isfinite(logZ)) {
        std::fill_n(g, K, 0.0);
        return (mx - logits[label]) + logZ;
      }
    }
    const int split = (label >= 0 && label < K) ? label : K;
    for (int k = 0; k < split; ++k) {
      const double v = scale * std::exp(shifted[k] - logZ);
      if constexpr (Overwrite) { g[k] = 0.0 + v; } else { g[k] += v; }
    }
    if (split < K) {
      const double v = scale * std::expm1(shifted[split] - logZ);
      if constexpr (Overwrite) { g[split] = 0.0 + v; } else { g[split] += v; }
      for (int k = split + 1; k < K; ++k) {
        const double v2 = scale * std::exp(shifted[k] - logZ);
        if constexpr (Overwrite) { g[k] = 0.0 + v2; } else { g[k] += v2; }
      }
    }
    return (mx - logits[label]) + logZ;
  }
  double tail = 0;
  for (int k = 0; k < peak; ++k) tail += std::exp(logits[k] - mx);
  for (int k = peak + 1; k < K; ++k) tail += std::exp(logits[k] - mx);
  const double logZ = std::log1p(tail);
  if (g) {
    for (int k = 0; k < K; ++k) {
      const double logp = (logits[k] - mx) - logZ;
      const double v = scale * (k == label ? std::expm1(logp) : std::exp(logp));
      if constexpr (Overwrite) { g[k] = 0.0 + v; } else { g[k] += v; }
    }
  }
  return (mx - logits[label]) + logZ;
}

}  // namespace detail

#include "af2train_tables.inc"

constexpr int GLY = 7;

// --------------------------------------------------------------------------------------------------- small helpers
inline int workers(int n) { return std::min(std::max(1, std::min<int>((int)std::thread::hardware_concurrency(), 32)), std::max(1, n)); }

template <class Fn>
inline void parallelLogical(int n, Fn&& f) {     // f(begin, end, worker): exact workers(n) chunks on physicalThreads
  const int T = workers(n);
  const int P = detail::physicalThreads(T);
  detail::runTeam(P, [&](int tid) {
    const int w0 = (int)((long)T * tid / P), w1 = (int)((long)T * (tid + 1) / P);
    for (int w = w0; w < w1; ++w) {
      f((int)((long)n * w / T), (int)((long)n * (w + 1) / T), w);
    }
  });
}

inline void parallelFor(int n, const std::function<void(int, int, int)>& f) {
  parallelLogical(n, f);
}

// r3.rigids_from_3_points: Gram-Schmidt, x along origin - negX, the rotation's columns e0, e1, e2
inline void frameFrom3(const double* negX, const double* origin, const double* xy, double* r) {
  double e0[3], e1[3], e2[3];
  for (int k = 0; k < 3; ++k) e0[k] = origin[k] - negX[k];
  double n0 = detail::sqrtNonNeg(e0[0] * e0[0] + e0[1] * e0[1] + e0[2] * e0[2] + 1e-8);
  for (int k = 0; k < 3; ++k) e0[k] /= n0;
  for (int k = 0; k < 3; ++k) e1[k] = xy[k] - origin[k];
  double c = e1[0] * e0[0] + e1[1] * e0[1] + e1[2] * e0[2];
  for (int k = 0; k < 3; ++k) e1[k] -= c * e0[k];
  double n1 = detail::sqrtNonNeg(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2] + 1e-8);
  for (int k = 0; k < 3; ++k) e1[k] /= n1;
  e2[0] = e0[1] * e1[2] - e0[2] * e1[1]; e2[1] = e0[2] * e1[0] - e0[0] * e1[2]; e2[2] = e0[0] * e1[1] - e0[1] * e1[0];
  for (int i = 0; i < 3; ++i) { r[i * 3] = e0[i]; r[i * 3 + 1] = e1[i]; r[i * 3 + 2] = e2[i]; }
  for (int k = 0; k < 3; ++k) r[9 + k] = origin[k];
}
// R <- R @ diag(d)
inline void rotDiag(double* r, double d0, double d1, double d2) {
  for (int i = 0; i < 3; ++i) { r[i * 3] *= d0; r[i * 3 + 1] *= d1; r[i * 3 + 2] *= d2; }
}
// local = R^T (x - t)
inline void toLocal(const double* r, const double* x, double* o) {
  double v[3] = {x[0] - r[9], x[1] - r[10], x[2] - r[11]};
  for (int j = 0; j < 3; ++j) o[j] = r[j] * v[0] + r[3 + j] * v[1] + r[6 + j] * v[2];
}
inline double dist(const double* a, const double* b, double eps) {
  double s = eps;
  for (int k = 0; k < 3; ++k) s += (a[k] - b[k]) * (a[k] - b[k]);
  return eps >= 0.0 ? detail::sqrtNonNeg(s) : std::sqrt(s);
}

// --------------------------------------------------------------------------------------------------- the truth
struct Truth {
  int L = 0;
  std::vector<int> aatype;
  std::vector<double> residueIndex, seqMask, pos37, mask37;      // [L], [L], [L,37,3], [L,37]
  double resolution = 0;                                         // 0: NMR or distillation (the heads that filter skip it)
  double useClampedFape = 1;                                     // 1 clamped, 0 unclamped (AF2 draws 0.9 / 0.1)
  // derived
  std::vector<double> gtFrames, altFrames, frameExists;          // [L,8,12] x2, [L,8]
  std::vector<double> pos14, altPos14, exists14, altExists14;    // the truth in atom14, and renamed
  std::vector<double> atomExists14, ambiguous14, atomExists37;   // what the residue type has
  std::vector<double> chi, chiMask;                              // [L,4,2] (sin, cos), [L,4]
  std::vector<double> pseudoBeta, pseudoBetaMask;                // [L,3], [L]
};

inline int clampAa(int a) { return a < 0 || a > 20 ? 20 : a; }

inline Truth makeTruth(int L, const std::vector<int>& aatype, const std::vector<double>& residueIndex,
                       const std::vector<double>& pos37, const std::vector<double>& mask37, double resolution) {
  Truth T;
  T.L = L; T.aatype = aatype; T.residueIndex = residueIndex; T.pos37 = pos37; T.mask37 = mask37; T.resolution = resolution;
  T.seqMask.assign(L, 1);
  T.gtFrames.assign((size_t)L * 96, 0); T.altFrames.assign((size_t)L * 96, 0); T.frameExists.assign((size_t)L * 8, 0);
  T.pos14.assign((size_t)L * 42, 0); T.altPos14.assign((size_t)L * 42, 0); T.exists14.assign((size_t)L * 14, 0);
  T.altExists14.assign((size_t)L * 14, 0); T.atomExists14.assign((size_t)L * 14, 0); T.ambiguous14.assign((size_t)L * 14, 0);
  T.atomExists37.assign((size_t)L * 37, 0);
  T.chi.assign((size_t)L * 8, 0); T.chiMask.assign((size_t)L * 4, 0);
  T.pseudoBeta.assign((size_t)L * 3, 0); T.pseudoBetaMask.assign(L, 0);
  for (int i = 0; i < L; ++i) {
    const int a = clampAa(aatype[i]);
    const double* p = &pos37[(size_t)i * 111];
    const double* m = &mask37[(size_t)i * 37];
    // atom14 (make_atom14_masks / make_atom14_positions / get_alt_atom14)
    for (int k = 0; k < 14; ++k) {
      const double ex = AF2T_ATOM14_MASK[a * 14 + k];
      const int at = AF2T_ATOM14_TO_37[a * 14 + k];
      T.atomExists14[i * 14 + k] = ex;
      T.ambiguous14[i * 14 + k] = AF2T_AMBIGUOUS14[a * 14 + k];
      T.exists14[i * 14 + k] = ex * m[at];
      for (int c = 0; c < 3; ++c) T.pos14[(size_t)i * 42 + k * 3 + c] = T.exists14[i * 14 + k] != 0 ? p[at * 3 + c] * T.exists14[i * 14 + k] : 0.0;
    }
    for (int k = 0; k < 14; ++k) {                    // the renaming is a permutation: alt[k] = gt[swap[k]]
      const int s = AF2T_SWAP14[a * 14 + k];
      T.altExists14[i * 14 + k] = T.exists14[i * 14 + s];
      for (int c = 0; c < 3; ++c) T.altPos14[(size_t)i * 42 + k * 3 + c] = T.pos14[(size_t)i * 42 + s * 3 + c];
    }
    for (int k = 0; k < 37; ++k) T.atomExists37[i * 37 + k] = AF2T_ATOM37_MASK[a * 37 + k];
    // the rigid groups (atom37_to_frames)
    for (int g = 0; g < 8; ++g) {
      const int* b = &AF2T_GROUP_BASE37[(a * 8 + g) * 3];
      T.frameExists[i * 8 + g] = std::min(m[b[0]], std::min(m[b[1]], m[b[2]])) * AF2T_GROUP_MASK[a * 8 + g];
      // (a masked group keeps the frame DeepMind's atom37_to_frames gives it; only non-finite positions leave it zero)
      bool finite = true;
      for (int k = 0; k < 3; ++k) for (int c = 0; c < 3; ++c) finite &= std::isfinite(p[b[k] * 3 + c]);
      if (T.frameExists[i * 8 + g] == 0 && !finite) continue;
      double* r = &T.gtFrames[(size_t)i * 96 + g * 12];
      frameFrom3(p + b[0] * 3, p + b[1] * 3, p + b[2] * 3, r);
      if (g == 0) rotDiag(r, -1, 1, -1);
      double* q = &T.altFrames[(size_t)i * 96 + g * 12];
      std::copy(r, r + 12, q);
      if (AF2T_GROUP_AMBIGUOUS[a * 8 + g] > 0) rotDiag(q, 1, -1, -1);
    }
    // the chi angles (atom37_to_torsion_angles' last four; the pipeline keeps them as angles, so a unit (sin, cos))
    for (int c = 0; c < 4; ++c) {
      const int* at = &AF2T_CHI_ATOMS37[(a * 4 + c) * 4];
      T.chiMask[i * 4 + c] = AF2T_CHI_MASK[a * 4 + c] * m[at[0]] * m[at[1]] * m[at[2]] * m[at[3]];
      if (T.chiMask[i * 4 + c] == 0) { T.chi[(size_t)i * 8 + c * 2] = 0; T.chi[(size_t)i * 8 + c * 2 + 1] = 1; continue; }
      double r[12], f[3];
      frameFrom3(p + at[1] * 3, p + at[2] * 3, p + at[0] * 3, r);
      toLocal(r, p + at[3] * 3, f);
      const double n = detail::sqrtNonNeg(f[2] * f[2] + f[1] * f[1]);
      T.chi[(size_t)i * 8 + c * 2] = n > 0 ? f[2] / n : 0;
      T.chi[(size_t)i * 8 + c * 2 + 1] = n > 0 ? f[1] / n : 1;
    }
    // the pseudo-beta (make_pseudo_beta): CA for glycine, CB otherwise
    const int pb = aatype[i] == GLY ? 1 : 3;
    for (int c = 0; c < 3; ++c) T.pseudoBeta[i * 3 + c] = p[pb * 3 + c];
    T.pseudoBetaMask[i] = m[pb];
  }
  return T;
}

// --------------------------------------------------------------------------------------------------- what the model outputs
struct Pred {
  int L = 0, layers = 8, msaRows = 0;
  const double* traj = nullptr;        // [layers, L, 12]  the backbone rigid of every structure-module iteration
  const double* scFrames = nullptr;    // [L, 8, 12]       the last iteration's eight global group frames
  const double* pos14 = nullptr;       // [L, 14, 3]       the last iteration's atoms
  const double* angles = nullptr;      // [layers, L, 7, 2]
  const double* unnormAngles = nullptr;// [layers, L, 7, 2]
  const double* distogram = nullptr;   // [L, L, 64]
  const double* maskedMsa = nullptr;   // [msaRows, L, 23]
  const int* trueMsa = nullptr;        // [msaRows, L]
  const double* bertMask = nullptr;    // [msaRows, L]
  const double* plddt = nullptr;       // [L, 50]
  const double* resolved = nullptr;    // [L, 37]
  const double* pae = nullptr;         // [L, L, 64]
};
struct Grads {   // d total / d each output (sized by af2Loss)
  std::vector<double> traj, scFrames, pos14, angles, unnormAngles, distogram, maskedMsa, plddt, resolved, pae;
};
// AlphaFold 2's config (model/config.py), heads and structure module; violation 1 and experimentally resolved 0.01 are
// its fine-tuning values (OpenFold's initial training has both 0), PAE 0 the monomer's (0.1 to fine-tune a pTM model)
struct Weights {
  double structure = 1, sidechainFrac = 0.5, chi = 0.5, angleNorm = 0.01, violation = 1;
  double distogram = 0.3, maskedMsa = 2, plddt = 0.01, resolved = 0.01, pae = 0;
  double fapeClamp = 10, fapeScale = 10, scClamp = 10, scScale = 10;
  double minResolution = 0.1, maxResolution = 3;
};
struct Terms {
  double bbFape = 0, bbFapeLast = 0, scFape = 0, chi = 0, angleNorm = 0, violation = 0;
  double bondCN = 0, angleCACN = 0, angleCNCA = 0, clash = 0, within = 0;   // the violation's parts (sums per atom)
  double distogram = 0, maskedMsa = 0, plddt = 0, resolved = 0, pae = 0;
  double structure = 0, total = 0;
  std::vector<double> altNamingIsBetter, lddtCa;
};

// all_atom.frame_aligned_point_error, with its gradient (times `scale`) into the predicted frames and points
inline double fape(int nF, const double* F, const double* Ft, const double* fm, int nP, const double* X, const double* Xt,
                   const double* pm, double lengthScale, double clamp, double scale, double* dF, double* dX,
                   double eps = 1e-4) {
  double sf = 0, sp = 0;
  for (int f = 0; f < nF; ++f) sf += fm[f];
  for (int p = 0; p < nP; ++p) sp += pm[p];
  const double Z = eps + sf * sp;
  std::vector<int> live;
  live.reserve((size_t)std::max(0, nP));
  for (int p = 0; p < nP; ++p) if (pm[p] != 0) live.push_back(p);
  const size_t M = live.size();
  std::vector<double> packed(M * 7);
  double* px = packed.data();
  double* py = px + M;
  double* pz = py + M;
  double* tx = pz + M;
  double* ty = tx + M;
  double* tz = ty + M;
  double* pmp = tz + M;
  for (size_t k = 0; k < M; ++k) {
    const size_t p3 = (size_t)live[k] * 3;
    px[k] = X[p3]; py[k] = X[p3 + 1]; pz[k] = X[p3 + 2];
    tx[k] = Xt[p3]; ty[k] = Xt[p3 + 1]; tz[k] = Xt[p3 + 2];
    pmp[k] = pm[live[k]];
  }
  const int W = workers(nF);
  const bool needGrad = (dF != nullptr || dX != nullptr);
  std::vector<double> part((size_t)W, 0.0);
  std::vector<double> dXp(dX ? (size_t)W * M * 3 : 0, 0.0);
#if defined(__GNUC__) && defined(__x86_64__) && !defined(__CUDACC__) && !defined(__FMA__)
  const bool useAvx2 = detail::cpuHasAvx2() && eps >= 0.0;
#endif
  parallelLogical(nF, [&](int f0, int f1, int w) {
    double s = 0.0;
    double* wx = dX ? dXp.data() + (size_t)w * M * 3 : nullptr;
    double* wy = dX ? wx + M : nullptr;
    double* wz = dX ? wy + M : nullptr;
    for (int f = f0; f < f1; ++f) {
      if (fm[f] == 0) continue;
      const double* r = F + (size_t)f * 12;
      const double* rt = Ft + (size_t)f * 12;
      double dR[12] = {0};
#if defined(__GNUC__) && defined(__x86_64__) && !defined(__CUDACC__) && !defined(__FMA__)
      if (useAvx2) {
        detail::fapeRowAvx2(r, rt, fm[f], M, px, py, pz, tx, ty, tz, pmp, lengthScale, clamp, scale, Z, eps,
                            needGrad, s, dR, wx, wy, wz);
      } else
#endif
      {
        detail::fapeRowScalar(r, rt, fm[f], M, px, py, pz, tx, ty, tz, pmp, lengthScale, clamp, scale, Z, eps,
                              needGrad, s, dR, wx, wy, wz);
      }
      if (dF) for (int k = 0; k < 12; ++k) dF[(size_t)f * 12 + k] += dR[k];
    }
    part[(size_t)w] = s;
  });
  if (dX && W > 0) {
    for (size_t q = 0; q < (size_t)nP * 3; ++q) dX[q] += 0.0;
    for (int w = 0; w < W; ++w) {
      const double* wx = dXp.data() + (size_t)w * M * 3;
      const double* wy = wx + M;
      const double* wz = wy + M;
      for (size_t k = 0; k < M; ++k) {
        const size_t p3 = (size_t)live[k] * 3;
        dX[p3] += wx[k]; dX[p3 + 1] += wy[k]; dX[p3 + 2] += wz[k];
      }
    }
  }
  double s = 0;
  for (double v : part) s += v;
  return s / Z;
}

// the softmax cross-entropy of one row, its gradient (softmax - one hot, times `scale`) into g
inline double softmaxXent(const double* logits, int K, int label, double scale, double* g) {
  return detail::softmaxXentCore<false>(logits, K, label, scale, g);
}
inline bool resolutionOk(const Truth& T, const Weights& W) { return T.resolution >= W.minResolution && T.resolution <= W.maxResolution; }

// d(v / sqrt(eps + |v|^2)) applied to g: g / n - v (v . g) / n^3
inline void unitBack(const double* v, double n, const double* g, double* out) {
  const double vg = v[0] * g[0] + v[1] * g[1] + v[2] * g[2];
  for (int k = 0; k < 3; ++k) out[k] = g[k] / n - v[k] * vg / (n * n * n);
}

// --------------------------------------------------------------------------------------------------- violations
// find_structural_violations + structural_violation_loss on the predicted atom14 positions: the loss, and its
// gradient (times scale) into dpos
inline double violationLoss(const Truth& T, const double* x, double scale, double* dx, Terms& out) {
  const int L = T.L;
  const double* ex = T.atomExists14.data();
  auto P = [&](int i, int k) { return x + (size_t)i * 42 + k * 3; };
  auto D = [&](int i, int k) { return dx + (size_t)i * 42 + k * 3; };
  double numAtoms = 0;
  for (int k = 0; k < L * 14; ++k) numAtoms += ex[k];
  // between_residue_bond_loss: the three means
  double sCN = 0, mCN = 0, sCACN = 0, mCACN = 0, sCNCA = 0, mCNCA = 0;
  struct Pep {
    double mkCN = 0, mkCACN = 0, mkCNCA = 0;
    double lenCN = 0, lenCAC = 0, lenNCA = 0;
    double errCN = 0, errCACN = 0, errCNCA = 0;
    double cos1 = 0, cos2 = 0, gtL = 0, sdL = 0;
  };
  std::vector<Pep> pep((size_t)std::max(0, L));
  const double tol = 12;
  for (int i = 0; i + 1 < L; ++i) {
    Pep& cur = pep[(size_t)i];
    const double gap = (T.residueIndex[i + 1] - T.residueIndex[i]) == 1.0 ? 1 : 0;
    cur.mkCN = ex[i * 14 + 2] * ex[(i + 1) * 14 + 0] * gap;
    cur.mkCACN = ex[i * 14 + 1] * ex[i * 14 + 2] * ex[(i + 1) * 14 + 0] * gap;
    cur.mkCNCA = ex[i * 14 + 2] * ex[(i + 1) * 14 + 0] * ex[(i + 1) * 14 + 1] * gap;
    if (cur.mkCN == 0 && cur.mkCACN == 0 && cur.mkCNCA == 0) continue;
    const bool pro = T.aatype[i + 1] == AF2T_PRO;
    const double* ca = P(i, 1); const double* c = P(i, 2); const double* n = P(i + 1, 0); const double* ca2 = P(i + 1, 1);
    cur.lenCN = dist(c, n, 1e-6);
    double u2[3];
    for (int k = 0; k < 3; ++k) u2[k] = (n[k] - c[k]) / cur.lenCN;
    if (cur.mkCN > 0) {
      cur.gtL = pro ? AF2T_CN_LENGTH[1] : AF2T_CN_LENGTH[0]; cur.sdL = pro ? AF2T_CN_STDDEV[1] : AF2T_CN_STDDEV[0];
      cur.errCN = detail::sqrtNonNeg(1e-6 + (cur.lenCN - cur.gtL) * (cur.lenCN - cur.gtL));
      sCN += cur.mkCN * std::max(0.0, cur.errCN - tol * cur.sdL); mCN += cur.mkCN;
    }
    if (cur.mkCACN > 0) {
      cur.lenCAC = dist(ca, c, 1e-6);
      double u1[3];
      for (int k = 0; k < 3; ++k) u1[k] = (ca[k] - c[k]) / cur.lenCAC;
      cur.cos1 = u1[0] * u2[0] + u1[1] * u2[1] + u1[2] * u2[2];
      cur.errCACN = detail::sqrtNonNeg(1e-6 + (cur.cos1 - AF2T_COS_CA_C_N[0]) * (cur.cos1 - AF2T_COS_CA_C_N[0]));
      sCACN += cur.mkCACN * std::max(0.0, cur.errCACN - tol * AF2T_CN_STDDEV[0]); mCACN += cur.mkCACN;   // (AF2's stddev, as written)
    }
    if (cur.mkCNCA > 0) {
      cur.lenNCA = dist(n, ca2, 1e-6);
      double u3[3];
      for (int k = 0; k < 3; ++k) u3[k] = (ca2[k] - n[k]) / cur.lenNCA;
      cur.cos2 = -(u2[0] * u3[0] + u2[1] * u3[1] + u2[2] * u3[2]);
      cur.errCNCA = detail::sqrtNonNeg(1e-6 + (cur.cos2 - AF2T_COS_C_N_CA[0]) * (cur.cos2 - AF2T_COS_C_N_CA[0]));
      sCNCA += cur.mkCNCA * std::max(0.0, cur.errCNCA - tol * AF2T_COS_C_N_CA[1]); mCNCA += cur.mkCNCA;
    }
  }
  out.bondCN = sCN / (mCN + 1e-6); out.angleCACN = sCACN / (mCACN + 1e-6); out.angleCNCA = sCNCA / (mCNCA + 1e-6);
  if (dx) {
    for (int i = 0; i + 1 < L; ++i) {
      const Pep& cur = pep[(size_t)i];
      if (cur.mkCN == 0 && cur.mkCACN == 0 && cur.mkCNCA == 0) continue;
      const double* ca = P(i, 1); const double* c = P(i, 2); const double* n = P(i + 1, 0); const double* ca2 = P(i + 1, 1);
      double vCN[3], vCAC[3] = {0, 0, 0}, vNCA[3] = {0, 0, 0};
      for (int k = 0; k < 3; ++k) vCN[k] = n[k] - c[k];
      double gLenCN = 0;                                    // d / d lenCN, then the unit vectors' cotangents
      double gU1[3] = {0, 0, 0}, gU2[3] = {0, 0, 0}, gU3[3] = {0, 0, 0};
      bool hasU1 = false, hasU2 = false, hasU3 = false;
      if (cur.mkCN > 0 && cur.errCN - tol * cur.sdL > 0) gLenCN += scale * cur.mkCN / (mCN + 1e-6) * (cur.lenCN - cur.gtL) / cur.errCN;
      if (cur.mkCACN > 0 && cur.errCACN - tol * AF2T_CN_STDDEV[0] > 0) {
        const double g = scale * cur.mkCACN / (mCACN + 1e-6) * (cur.cos1 - AF2T_COS_CA_C_N[0]) / cur.errCACN;
        for (int k = 0; k < 3; ++k) { vCAC[k] = ca[k] - c[k]; gU1[k] += g * vCN[k] / cur.lenCN; gU2[k] += g * vCAC[k] / cur.lenCAC; }
        hasU1 = hasU2 = true;
      }
      if (cur.mkCNCA > 0 && cur.errCNCA - tol * AF2T_COS_C_N_CA[1] > 0) {
        const double g = scale * cur.mkCNCA / (mCNCA + 1e-6) * (cur.cos2 - AF2T_COS_C_N_CA[0]) / cur.errCNCA;
        for (int k = 0; k < 3; ++k) { vNCA[k] = ca2[k] - n[k]; gU2[k] -= g * vNCA[k] / cur.lenNCA; gU3[k] -= g * vCN[k] / cur.lenCN; }
        hasU2 = hasU3 = true;
      }
      if (gLenCN != 0 || hasU2) {
        double b[3] = {0, 0, 0};
        if (hasU2) unitBack(vCN, cur.lenCN, gU2, b);
        for (int k = 0; k < 3; ++k) {
          const double gCN = (gLenCN != 0 ? gLenCN * vCN[k] / cur.lenCN : 0.0) + b[k];        // d / d vCN
          D(i + 1, 0)[k] += gCN; D(i, 2)[k] -= gCN;
        }
      }
      if (hasU1) {
        double a[3]; unitBack(vCAC, cur.lenCAC, gU1, a);
        for (int k = 0; k < 3; ++k) { D(i, 1)[k] += a[k]; D(i, 2)[k] -= a[k]; }
      }
      if (hasU3) {
        double cc[3]; unitBack(vNCA, cur.lenNCA, gU3, cc);
        for (int k = 0; k < 3; ++k) { D(i + 1, 1)[k] += cc[k]; D(i + 1, 0)[k] -= cc[k]; }
      }
    }
  }
  // between_residue_clash_loss (per-atom sums count each clashing pair twice) and within_residue_violations
  std::vector<double> radius((size_t)L * 14);
  for (int i = 0; i < L; ++i)
    for (int k = 0; k < 14; ++k) radius[i * 14 + k] = ex[i * 14 + k] * AF2T_VDW37[AF2T_ATOM14_TO_37[clampAa(T.aatype[i]) * 14 + k]];
  const double clashScale = 2 / (1e-6 + numAtoms);
  const int W = workers(L);
  std::vector<double> part((size_t)W, 0.0);

  // Collect active atoms (never touching masked-out ex == 0 entries) and detect non-finite / extreme values.
  bool useExactFallback = (L <= 16);
  double maxRadius = 0.0;
  std::vector<detail::ActiveAtom> activeAtoms;
  std::vector<uint32_t> resStart((size_t)L + 1, 0);
  if (!useExactFallback) {
    activeAtoms.reserve((size_t)L * 10);
    for (int i = 0; i < L && !useExactFallback; ++i) {
      resStart[i] = (uint32_t)activeAtoms.size();
      const double ri = T.residueIndex[i];
      for (int a = 0; a < 14; ++a) {
        if (ex[i * 14 + a] == 0) continue;
        const double* p = P(i, a);
        const double rad = radius[i * 14 + a];
        if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2]) ||
            std::fabs(p[0]) >= detail::CLASH_COORD_LIMIT || std::fabs(p[1]) >= detail::CLASH_COORD_LIMIT ||
            std::fabs(p[2]) >= detail::CLASH_COORD_LIMIT || !std::isfinite(rad) ||
            std::fabs(rad) >= detail::CLASH_RAD_LIMIT) {
          useExactFallback = true;
          break;
        }
        if (rad > maxRadius) maxRadius = rad;
        activeAtoms.push_back({p[0], p[1], p[2], rad, ri, i, (uint8_t)a});
      }
    }
    resStart[L] = (uint32_t)activeAtoms.size();
  }
  const double maxCutoff = 2.0 * maxRadius - 1.5;
  if (!std::isfinite(maxCutoff) || !std::isfinite(maxCutoff + 0.01)) useExactFallback = true;
  if (!useExactFallback && activeAtoms.size() <= 64) useExactFallback = true;

  if (useExactFallback) {
    std::vector<std::vector<double>> dxw(dx ? W : 0, std::vector<double>(dx ? (size_t)L * 42 : 0, 0.0));
    parallelLogical(L, [&](int i0, int i1, int w) {
      double s = 0.0;
      for (int i = i0; i < i1; ++i)
        for (int j = 0; j < L; ++j) {
          if (!(T.residueIndex[i] < T.residueIndex[j])) continue;
          const bool next = T.residueIndex[i] + 1 == T.residueIndex[j];
          for (int a = 0; a < 14; ++a) {
            if (ex[i * 14 + a] == 0) continue;
            for (int b = 0; b < 14; ++b) {
              if (ex[j * 14 + b] == 0) continue;
              if (next && a == 2 && b == 0) continue;
              if (a == AF2T_CYS_SG14 && b == AF2T_CYS_SG14) continue;
              const double* p = P(i, a); const double* q = P(j, b);
              const double d = dist(p, q, 1e-10);
              const double e = radius[i * 14 + a] + radius[j * 14 + b] - 1.5 - d;
              if (e <= 0) continue;
              s += e;
              if (dx) {
                const double g = -scale * clashScale / d;
                for (int k = 0; k < 3; ++k) {
                  dxw[w][(size_t)i * 42 + a * 3 + k] += g * (p[k] - q[k]);
                  dxw[w][(size_t)j * 42 + b * 3 + k] -= g * (p[k] - q[k]);
                }
              }
            }
          }
        }
      part[w] = s;
    });
    if (dx) for (auto& b : dxw) for (size_t k = 0; k < b.size(); ++k) dx[k] += b[k];
  } else if (maxCutoff > 0.0) {
    detail::ClashSpatialGrid grid;
    grid.build(activeAtoms, maxCutoff + 0.01);
    std::vector<std::vector<detail::ClashGradHit>> chunkHits(dx ? (size_t)W : 0);
    parallelLogical(L, [&](int i0, int i1, int w) {
      double s = 0.0;
      std::vector<detail::ClashHit> resHits;
      auto* gOut = dx ? &chunkHits[(size_t)w] : nullptr;
      for (int i = i0; i < i1; ++i) {
        resHits.clear();
        const uint32_t aBeg = resStart[i], aEnd = resStart[i + 1];
        if (aBeg == aEnd) continue;
        const double ri = T.residueIndex[i];
        const double riNext = ri + 1.0;
        for (uint32_t ai = aBeg; ai < aEnd; ++ai) {
          const detail::ActiveAtom& pa = activeAtoms[ai];
          const bool paIsSg = (pa.atom == AF2T_CYS_SG14);
          const bool paIsC = (pa.atom == 2);
          const double pax = pa.x, pay = pa.y, paz = pa.z, par = pa.rad;
          const detail::ActiveAtom* caPtr = grid.cellAtoms.data();
          grid.forEachNeighborCell(pax, pay, paz, [&](uint32_t cBeg, uint32_t cEnd) {
            for (uint32_t ci = cBeg; ci < cEnd; ++ci) {
              const detail::ActiveAtom& qb = caPtr[ci];
              if (!(ri < qb.resIdx)) continue;
              if (paIsSg && qb.atom == AF2T_CYS_SG14) continue;
              if (paIsC && riNext == qb.resIdx && qb.atom == 0) continue;
              const double rCut = par + qb.rad - 1.5;
              if (!(rCut > 0.0)) continue;
              const double d0 = pax - qb.x;
              const double d1 = pay - qb.y;
              const double d2 = paz - qb.z;
              double sDist = 1e-10; sDist += d0 * d0; sDist += d1 * d1; sDist += d2 * d2;
              const double rSup = rCut + 1e-6;
              if (sDist >= rSup * rSup) continue;
              const double d = detail::sqrtNonNeg(sDist);
              const double e = rCut - d;
              if (e <= 0.0) continue;
              const uint64_t key = ((uint64_t)(uint32_t)qb.res << 8) | ((uint64_t)pa.atom << 4) | (uint64_t)qb.atom;
              resHits.push_back({key, qb.res, pa.atom, qb.atom, d, e});
            }
          });
        }
        if (!resHits.empty()) {
          if (resHits.size() > 1) {
            std::sort(resHits.begin(), resHits.end(),
                      [](const detail::ClashHit& u, const detail::ClashHit& v) { return u.sortKey < v.sortKey; });
          }
          for (const detail::ClashHit& h : resHits) {
            s += h.e;
            if (gOut) gOut->push_back({i, h.j, h.a, h.b, h.d});
          }
        }
      }
      part[(size_t)w] = s;
    });

    if (dx) {
      std::vector<double> chunkDx((size_t)L * 42, 0.0);
      std::vector<uint32_t> touchedStamp((size_t)L * 14, 0);
      std::vector<uint32_t> touchedAtoms;
      uint32_t touchGen = 0;
      auto touch = [&](uint32_t aid) -> double* {
        if (touchedStamp[aid] != touchGen) {
          touchedStamp[aid] = touchGen;
          touchedAtoms.push_back(aid);
        }
        return &chunkDx[(size_t)aid * 3];
      };
      for (int w = 0; w < W; ++w) {
        if (chunkHits[(size_t)w].empty()) continue;
        if (++touchGen == 0) { std::fill(touchedStamp.begin(), touchedStamp.end(), 0); touchGen = 1; }
        for (const detail::ClashGradHit& h : chunkHits[(size_t)w]) {
          const double g = -scale * clashScale / h.d;
          const double* p = P(h.i, h.a); const double* q = P(h.j, h.b);
          double* da = touch((uint32_t)h.i * 14u + (uint32_t)h.a);
          for (int k = 0; k < 3; ++k) da[k] += g * (p[k] - q[k]);
          double* db = touch((uint32_t)h.j * 14u + (uint32_t)h.b);
          for (int k = 0; k < 3; ++k) db[k] -= g * (p[k] - q[k]);
        }
        for (uint32_t aid : touchedAtoms) {
          double* src = &chunkDx[(size_t)aid * 3];
          double* dst = &dx[(size_t)aid * 3];
          dst[0] += src[0]; dst[1] += src[1]; dst[2] += src[2];
          src[0] = 0.0; src[1] = 0.0; src[2] = 0.0;
        }
        touchedAtoms.clear();
      }
      if (W > 0) for (size_t k = 0; k < (size_t)L * 42; ++k) dx[k] += 0.0;
    }
  } else {
    if (dx && W > 0) for (size_t k = 0; k < (size_t)L * 42; ++k) dx[k] += 0.0;
  }
  double clash = 0;
  for (double v : part) clash += v;
  double within = 0;
  for (int i = 0; i < L; ++i) {
    const int t = clampAa(T.aatype[i]);
    int act[14];
    int na = 0;
    for (int a = 0; a < 14; ++a) if (ex[i * 14 + a] != 0) act[na++] = a;
    if (na < 2) continue;
    double dMat[14][14];
    for (int u = 0; u < na; ++u)
      for (int v = u + 1; v < na; ++v) {
        const double d = dist(P(i, act[u]), P(i, act[v]), 1e-10);
        dMat[u][v] = dMat[v][u] = d;
      }
    for (int u = 0; u < na; ++u) {
      const int a = act[u];
      const double* p = P(i, a);
      const int rowBase = (t * 14 + a) * 14;
      for (int v = 0; v < na; ++v) {
        if (u == v) continue;
        const int b = act[v];
        const double d = dMat[u][v];
        const double lo = AF2T_BOUND_LO[rowBase + b], hi = AF2T_BOUND_HI[rowBase + b];
        double l = 0, gd = 0;
        if (lo - d > 0) { l += lo - d; gd -= 1; }
        if (d - hi > 0) { l += d - hi; gd += 1; }
        within += l;
        if (dx && gd != 0) {
          const double* q = P(i, b);
          const double g = scale * clashScale * gd / d;
          for (int k = 0; k < 3; ++k) { D(i, a)[k] += g * (p[k] - q[k]); D(i, b)[k] -= g * (p[k] - q[k]); }
        }
      }
    }
  }
  out.clash = 2 * clash; out.within = 2 * within;
  out.violation = out.bondCN + out.angleCACN + out.angleCNCA + (out.clash + out.within) / (1e-6 + numAtoms);
  return out.violation;
}

// all_atom.find_optimal_renaming: 1 where the alternative naming is closer to the prediction (no gradient)
inline std::vector<double> optimalRenaming(const Truth& T, const double* x) {
  const int L = T.L;
  std::vector<double> alt(L, 0);
  std::vector<int> amb;
  for (int i = 0; i < L; ++i)
    for (int a = 0; a < 14; ++a)
      if (T.ambiguous14[i * 14 + a] > 0 && T.exists14[i * 14 + a] > 0) { amb.push_back(i); break; }
  if (amb.empty()) return alt;

  size_t M = 0;
  bool sameAltGt = true;
  for (int j = 0; j < L; ++j)
    for (int b = 0; b < 14; ++b) {
      if (!(T.exists14[j * 14 + b] > 0 && T.ambiguous14[j * 14 + b] == 0)) continue;
      ++M;
      const size_t o = (size_t)j * 42 + (size_t)b * 3;
      if (sameAltGt && (!detail::bitEqD(T.pos14[o], T.altPos14[o]) ||
                        !detail::bitEqD(T.pos14[o + 1], T.altPos14[o + 1]) ||
                        !detail::bitEqD(T.pos14[o + 2], T.altPos14[o + 2]))) {
        sameAltGt = false;
      }
    }
  if (M == 0) return alt;

  std::vector<double> packed(M * (sameAltGt ? 6 : 9));
  double* ux = packed.data();
  double* uy = ux + M;
  double* uz = uy + M;
  double* gx = uz + M;
  double* gy = gx + M;
  double* gz = gy + M;
  double* ax = sameAltGt ? nullptr : (gz + M);
  double* ay = sameAltGt ? nullptr : (ax + M);
  double* az = sameAltGt ? nullptr : (ay + M);
  size_t idx = 0;
  for (int j = 0; j < L; ++j)
    for (int b = 0; b < 14; ++b) {
      if (!(T.exists14[j * 14 + b] > 0 && T.ambiguous14[j * 14 + b] == 0)) continue;
      const size_t o = (size_t)j * 42 + (size_t)b * 3;
      ux[idx] = x[o]; uy[idx] = x[o + 1]; uz[idx] = x[o + 2];
      gx[idx] = T.pos14[o]; gy[idx] = T.pos14[o + 1]; gz[idx] = T.pos14[o + 2];
      if (!sameAltGt) { ax[idx] = T.altPos14[o]; ay[idx] = T.altPos14[o + 1]; az[idx] = T.altPos14[o + 2]; }
      ++idx;
    }

  const int nAmb = (int)amb.size();
  const int P = detail::physicalThreads(nAmb);
#if defined(__GNUC__) && defined(__x86_64__) && !defined(__CUDACC__) && !defined(__FMA__)
  const bool useAvx2 = detail::cpuHasAvx2();
#endif
  detail::runTeam(P, [&](int tid) {
    const int u0 = (int)((long)nAmb * tid / P), u1 = (int)((long)nAmb * (tid + 1) / P);
    std::vector<double> cache(sameAltGt ? 2 * M : 0);
    double* dgCache = sameAltGt ? cache.data() : nullptr;
    double* daCache = sameAltGt ? (dgCache + M) : nullptr;
    for (int u = u0; u < u1; ++u) {
      const int i = amb[(size_t)u];
      int actA[14];
      int nA = 0;
      for (int a = 0; a < 14; ++a)
        if (T.ambiguous14[i * 14 + a] > 0 && T.exists14[i * 14 + a] > 0) actA[nA++] = a;
      double s = 0.0, sa = 0.0;
      bool prevCached = false;
      int prevA = -1;
      for (int q = 0; q < nA; ++q) {
        const int a = actA[q];
        const size_t oa = (size_t)i * 42 + (size_t)a * 3;
        auto isSwapOf = [&](int a1, int a2) {
          if (!sameAltGt) return false;
          const size_t o1 = (size_t)i * 42 + (size_t)a1 * 3;
          const size_t o2 = (size_t)i * 42 + (size_t)a2 * 3;
          return detail::bitEqD(T.pos14[o1], T.altPos14[o2]) &&
                 detail::bitEqD(T.pos14[o1 + 1], T.altPos14[o2 + 1]) &&
                 detail::bitEqD(T.pos14[o1 + 2], T.altPos14[o2 + 2]) &&
                 detail::bitEqD(T.altPos14[o1], T.pos14[o2]) &&
                 detail::bitEqD(T.altPos14[o1 + 1], T.pos14[o2 + 1]) &&
                 detail::bitEqD(T.altPos14[o1 + 2], T.pos14[o2 + 2]);
        };
        const bool useCache = prevCached && isSwapOf(a, prevA);
        const bool saveCache = !useCache && (q + 1 < nA) && isSwapOf(actA[q + 1], a);
#if defined(__GNUC__) && defined(__x86_64__) && !defined(__CUDACC__) && !defined(__FMA__)
        if (useAvx2) {
          detail::renameAtomAvx2(x[oa], x[oa + 1], x[oa + 2],
                                 T.pos14[oa], T.pos14[oa + 1], T.pos14[oa + 2],
                                 T.altPos14[oa], T.altPos14[oa + 1], T.altPos14[oa + 2],
                                 M, ux, uy, uz, gx, gy, gz, ax, ay, az,
                                 useCache, saveCache, dgCache, daCache, s, sa);
        } else
#endif
        {
          const double px0 = x[oa], py0 = x[oa + 1], pz0 = x[oa + 2];
          const double gx0 = T.pos14[oa], gy0 = T.pos14[oa + 1], gz0 = T.pos14[oa + 2];
          const double ax0 = T.altPos14[oa], ay0 = T.altPos14[oa + 1], az0 = T.altPos14[oa + 2];
          if (useCache) {
            for (size_t k = 0; k < M; ++k) {
              const double dxp = px0 - ux[k], dyp = py0 - uy[k], dzp = pz0 - uz[k];
              double sp = 1e-10; sp += dxp * dxp; sp += dyp * dyp; sp += dzp * dzp;
              const double dp = detail::sqrtNonNeg(sp);
              const double dg = daCache[k], da = dgCache[k];
              s += detail::sqrtNonNeg(1e-10 + (dp - dg) * (dp - dg));
              sa += detail::sqrtNonNeg(1e-10 + (dp - da) * (dp - da));
            }
          } else {
            const double* taxPtr = ax ? ax : gx;
            const double* tayPtr = ay ? ay : gy;
            const double* tazPtr = az ? az : gz;
            if (saveCache) {
              for (size_t k = 0; k < M; ++k) {
                const double dxp = px0 - ux[k], dyp = py0 - uy[k], dzp = pz0 - uz[k];
                double sp = 1e-10; sp += dxp * dxp; sp += dyp * dyp; sp += dzp * dzp;
                const double dp = detail::sqrtNonNeg(sp);
                const double dxg = gx0 - gx[k], dyg = gy0 - gy[k], dzg = gz0 - gz[k];
                double sg = 1e-10; sg += dxg * dxg; sg += dyg * dyg; sg += dzg * dzg;
                const double dg = detail::sqrtNonNeg(sg);
                const double dxa = ax0 - taxPtr[k], dya = ay0 - tayPtr[k], dza = az0 - tazPtr[k];
                double sAlt = 1e-10; sAlt += dxa * dxa; sAlt += dya * dya; sAlt += dza * dza;
                const double da = detail::sqrtNonNeg(sAlt);
                dgCache[k] = dg; daCache[k] = da;
                s += detail::sqrtNonNeg(1e-10 + (dp - dg) * (dp - dg));
                sa += detail::sqrtNonNeg(1e-10 + (dp - da) * (dp - da));
              }
            } else {
              for (size_t k = 0; k < M; ++k) {
                const double dxp = px0 - ux[k], dyp = py0 - uy[k], dzp = pz0 - uz[k];
                double sp = 1e-10; sp += dxp * dxp; sp += dyp * dyp; sp += dzp * dzp;
                const double dp = detail::sqrtNonNeg(sp);
                const double dxg = gx0 - gx[k], dyg = gy0 - gy[k], dzg = gz0 - gz[k];
                double sg = 1e-10; sg += dxg * dxg; sg += dyg * dyg; sg += dzg * dzg;
                const double dg = detail::sqrtNonNeg(sg);
                const double dxa = ax0 - taxPtr[k], dya = ay0 - tayPtr[k], dza = az0 - tazPtr[k];
                double sAlt = 1e-10; sAlt += dxa * dxa; sAlt += dya * dya; sAlt += dza * dza;
                const double da = detail::sqrtNonNeg(sAlt);
                s += detail::sqrtNonNeg(1e-10 + (dp - dg) * (dp - dg));
                sa += detail::sqrtNonNeg(1e-10 + (dp - da) * (dp - da));
              }
            }
          }
        }
        prevCached = saveCache;
        prevA = a;
      }
      alt[(size_t)i] = sa < s ? 1 : 0;
    }
  });
  return alt;
}

// lddt.lddt, per residue, on CA
inline std::vector<double> lddtCa(const Truth& T, const double* x14) {
  const int L = T.L;
  std::vector<double> out(L);
  if (L <= 0) return out;
  std::vector<double> pCa((size_t)L * 3), tCa((size_t)L * 3), mCa((size_t)L);
  bool gridOk = (L >= 48);
  bool binaryMask = true;
  for (int i = 0; i < L; ++i) {
    const double aMask = AF2T_ATOM37_MASK[clampAa(T.aatype[i]) * 37 + 1];
    const double mi = T.mask37[(size_t)i * 37 + 1];
    mCa[(size_t)i] = mi;
    for (int k = 0; k < 3; ++k) {
      pCa[(size_t)i * 3 + k] = x14[(size_t)i * 42 + 3 + k] * aMask;
      tCa[(size_t)i * 3 + k] = T.pos37[(size_t)i * 111 + 3 + k];
    }
    if (gridOk) {
      if (!std::isfinite(mi) || mi < 0.0) { gridOk = false; continue; }
      if (!(mi == 0.0 || mi == 1.0)) binaryMask = false;
      for (int k = 0; k < 3; ++k) {
        const double pv = pCa[(size_t)i * 3 + k], tv = tCa[(size_t)i * 3 + k];
        if (!std::isfinite(pv) || !std::isfinite(tv) || std::fabs(tv) >= detail::CLASH_COORD_LIMIT) {
          gridOk = false;
          break;
        }
      }
    }
  }
  if (!gridOk) {
    for (int i = 0; i < L; ++i) {
      double num = 0, den = 0;
      const double mi = mCa[(size_t)i];
      const double* pi = &pCa[(size_t)i * 3];
      const double* ti = &tCa[(size_t)i * 3];
      for (int j = 0; j < L; ++j) {
        if (j == i) continue;
        const double dt = dist(ti, &tCa[(size_t)j * 3], 1e-10);
        const double dp = dist(pi, &pCa[(size_t)j * 3], 1e-10);
        const double w = (dt < 15 ? 1 : 0) * mi * mCa[(size_t)j];
        const double l1 = std::fabs(dt - dp);
        num += w * 0.25 * ((l1 < 0.5) + (l1 < 1.0) + (l1 < 2.0) + (l1 < 4.0));
        den += w;
      }
      out[i] = (1e-10 + num) / (1e-10 + den);
    }
    return out;
  }

  std::vector<detail::ActiveAtom> activeCa;
  activeCa.reserve((size_t)L);
  for (int j = 0; j < L; ++j) {
    if (mCa[(size_t)j] > 0.0) {
      activeCa.push_back({tCa[(size_t)j * 3], tCa[(size_t)j * 3 + 1], tCa[(size_t)j * 3 + 2], 0.0, 0.0, j, 0});
    }
  }
  detail::ClashSpatialGrid grid;
  grid.build(activeCa, 241.0 / 16.0);  // 15.0625 A > 15.0 A

  const int P = detail::physicalThreads(L >= 128 ? L : 1);
  detail::runTeam(P, [&](int tid) {
    const int i0 = (int)((long)L * tid / P), i1 = (int)((long)L * (tid + 1) / P);
    std::vector<std::pair<int, double>> hits;
    for (int i = i0; i < i1; ++i) {
      const double mi = mCa[(size_t)i];
      if (mi == 0.0 || activeCa.empty()) {
        out[(size_t)i] = 1.0;
        continue;
      }
      const double* pi = &pCa[(size_t)i * 3];
      const double* ti = &tCa[(size_t)i * 3];
      if (binaryMask) {
        const double ti0 = ti[0], ti1 = ti[1], ti2 = ti[2];
        const double pi0 = pi[0], pi1 = pi[1], pi2 = pi[2];
        const detail::ActiveAtom* caPtr = grid.cellAtoms.data();
        uint64_t q4 = 0, cnt = 0;
        grid.forEachNeighborCell(ti0, ti1, ti2, [&](uint32_t cBeg, uint32_t cEnd) {
          for (uint32_t ci = cBeg; ci < cEnd; ++ci) {
            const detail::ActiveAtom& qb = caPtr[ci];
            if (qb.res == i) continue;
            const double d0 = ti0 - qb.x, d1 = ti1 - qb.y, d2 = ti2 - qb.z;
            double st = 1e-10; st += d0 * d0; st += d1 * d1; st += d2 * d2;
            if (st >= 225.01) continue;
            const double dt = detail::sqrtNonNeg(st);
            if (!(dt < 15.0)) continue;
            const double* pj = &pCa[(size_t)qb.res * 3];
            const double e0 = pi0 - pj[0], e1 = pi1 - pj[1], e2 = pi2 - pj[2];
            double sp = 1e-10; sp += e0 * e0; sp += e1 * e1; sp += e2 * e2;
            const double dp = detail::sqrtNonNeg(sp);
            const double l1 = std::fabs(dt - dp);
            q4 += (uint64_t)((l1 < 0.5) + (l1 < 1.0) + (l1 < 2.0) + (l1 < 4.0));
            ++cnt;
          }
        });
        out[(size_t)i] = (1e-10 + 0.25 * (double)q4) / (1e-10 + (double)cnt);
      } else {
        hits.clear();
        grid.forEachNeighborCell(ti[0], ti[1], ti[2], [&](uint32_t cBeg, uint32_t cEnd) {
          for (uint32_t ci = cBeg; ci < cEnd; ++ci) {
            const detail::ActiveAtom& qb = grid.cellAtoms[ci];
            if (qb.res == i) continue;
            const double d0 = ti[0] - qb.x, d1 = ti[1] - qb.y, d2 = ti[2] - qb.z;
            double st = 1e-10; st += d0 * d0; st += d1 * d1; st += d2 * d2;
            if (st >= 225.01) continue;
            const double dt = detail::sqrtNonNeg(st);
            if (dt < 15.0) hits.push_back({qb.res, dt});
          }
        });
        std::sort(hits.begin(), hits.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        double num = 0.0, den = 0.0;
        for (const auto& [j, dt] : hits) {
          const double dp = dist(pi, &pCa[(size_t)j * 3], 1e-10);
          const double w = mi * mCa[(size_t)j];
          const double l1 = std::fabs(dt - dp);
          num += w * 0.25 * ((l1 < 0.5) + (l1 < 1.0) + (l1 < 2.0) + (l1 < 4.0));
          den += w;
        }
        out[(size_t)i] = (1e-10 + num) / (1e-10 + den);
      }
    }
  });
  return out;
}

// --------------------------------------------------------------------------------------------------- the whole loss
inline Terms af2Loss(const Truth& T, const Pred& P, const Weights& W, Grads& G) {
  const int L = T.L, NL = P.layers;
  const size_t nLayers = NL > 0 ? (size_t)NL : 0;
  Terms out;
  auto zeros = [](std::vector<double>& v, size_t n) { v.assign(n, 0); };
  zeros(G.traj, nLayers * L * 12); zeros(G.scFrames, (size_t)L * 96); zeros(G.pos14, (size_t)L * 42);
  zeros(G.angles, nLayers * L * 14); zeros(G.unnormAngles, nLayers * L * 14);
  // the structure module: backbone FAPE over every iteration (clamped or not, by the example), averaged
  std::vector<double> bbMask(L), gtBb((size_t)L * 12);
  for (int i = 0; i < L; ++i) { bbMask[i] = T.frameExists[i * 8]; std::copy(&T.gtFrames[(size_t)i * 96], &T.gtFrames[(size_t)i * 96] + 12, &gtBb[(size_t)i * 12]); }
  std::vector<double> gtT((size_t)L * 3);
  for (int i = 0; i < L; ++i) for (int c = 0; c < 3; ++c) gtT[i * 3 + c] = gtBb[(size_t)i * 12 + 9 + c];
  if (NL > 0 && L > 0) {
    const double wBb = W.structure * (1 - W.sidechainFrac) / NL;
    const double u = T.useClampedFape;
    const bool doClamped = (u != 0), doUnclamped = (u != 1), doBoth = (doClamped && doUnclamped);
    double sf = 0;
    std::vector<int> live;
    live.reserve((size_t)L);
    for (int i = 0; i < L; ++i) {
      sf += bbMask[i];
      if (bbMask[i] != 0) live.push_back(i);
    }
    const double Z = 1e-4 + sf * sf;
    const size_t M = live.size();
    std::vector<double> packedGt(M * 4), packedPred((size_t)NL * M * 3);
    double* tx = packedGt.data();
    double* ty = tx + M;
    double* tz = ty + M;
    double* pmp = tz + M;
    for (size_t k = 0; k < M; ++k) {
      const int p = live[k];
      tx[k] = gtT[(size_t)p * 3]; ty[k] = gtT[(size_t)p * 3 + 1]; tz[k] = gtT[(size_t)p * 3 + 2];
      pmp[k] = bbMask[p];
    }
    for (int l = 0; l < NL; ++l) {
      const double* F = P.traj + (size_t)l * L * 12;
      double* px = packedPred.data() + (size_t)l * M * 3;
      double* py = px + M;
      double* pz = py + M;
      for (size_t k = 0; k < M; ++k) {
        const double* tr = F + (size_t)live[k] * 12 + 9;
        px[k] = tr[0]; py[k] = tr[1]; pz[k] = tr[2];
      }
    }
    const int NW = workers(L);
    std::vector<double> part1(doClamped ? (size_t)NL * NW : 0, 0.0);
    std::vector<double> part2(doUnclamped ? (size_t)NL * NW : 0, 0.0);
    std::vector<double> dXp1(doClamped ? (size_t)NL * NW * M * 3 : 0, 0.0);
    std::vector<double> dXp2(doUnclamped ? (size_t)NL * NW * M * 3 : 0, 0.0);
#if defined(__GNUC__) && defined(__x86_64__) && !defined(__CUDACC__) && !defined(__FMA__)
    const bool useAvx2 = detail::cpuHasAvx2();
#endif
    parallelLogical(L, [&](int f0, int f1, int w) {
      for (int l = 0; l < NL; ++l) {
        const double* F = P.traj + (size_t)l * L * 12;
        double* dF = &G.traj[(size_t)l * L * 12];
        const double* px = packedPred.data() + (size_t)l * M * 3;
        const double* py = px + M;
        const double* pz = py + M;
        if (doBoth) {
          double s1 = 0.0, s2 = 0.0;
          double* wx1 = dXp1.data() + ((size_t)l * NW + w) * M * 3;
          double* wy1 = wx1 + M;
          double* wz1 = wy1 + M;
          double* wx2 = dXp2.data() + ((size_t)l * NW + w) * M * 3;
          double* wy2 = wx2 + M;
          double* wz2 = wy2 + M;
          for (int f = f0; f < f1; ++f) {
            if (bbMask[f] == 0) continue;
            double dR1[12] = {0}, dR2[12] = {0};
#if defined(__GNUC__) && defined(__x86_64__) && !defined(__CUDACC__) && !defined(__FMA__)
            if (useAvx2) {
              detail::fapeDualRowAvx2(F + (size_t)f * 12, &gtBb[(size_t)f * 12], bbMask[f], M, px, py, pz, tx, ty, tz,
                                      pmp, W.fapeScale, W.fapeClamp, wBb * u, wBb * (1 - u), Z, 1e-4,
                                      s1, s2, dR1, dR2, wx1, wy1, wz1, wx2, wy2, wz2);
            } else
#endif
            {
              detail::fapeDualRowScalar(F + (size_t)f * 12, &gtBb[(size_t)f * 12], bbMask[f], M, px, py, pz, tx, ty, tz,
                                        pmp, W.fapeScale, W.fapeClamp, wBb * u, wBb * (1 - u), Z, 1e-4,
                                        s1, s2, dR1, dR2, wx1, wy1, wz1, wx2, wy2, wz2);
            }
            for (int k = 0; k < 12; ++k) dF[(size_t)f * 12 + k] += dR1[k];
            for (int k = 0; k < 12; ++k) dF[(size_t)f * 12 + k] += dR2[k];
          }
          part1[(size_t)l * NW + w] = s1;
          part2[(size_t)l * NW + w] = s2;
        } else {
          const double clVal = doClamped ? W.fapeClamp : 0.0;
          const double scVal = doClamped ? (wBb * u) : (wBb * (1 - u));
          double* wx = (doClamped ? dXp1 : dXp2).data() + ((size_t)l * NW + w) * M * 3;
          double* wy = wx + M;
          double* wz = wy + M;
          double s = 0.0;
          for (int f = f0; f < f1; ++f) {
            if (bbMask[f] == 0) continue;
            double dR[12] = {0};
#if defined(__GNUC__) && defined(__x86_64__) && !defined(__CUDACC__) && !defined(__FMA__)
            if (useAvx2) {
              detail::fapeRowAvx2(F + (size_t)f * 12, &gtBb[(size_t)f * 12], bbMask[f], M, px, py, pz, tx, ty, tz,
                                  pmp, W.fapeScale, clVal, scVal, Z, 1e-4, true, s, dR, wx, wy, wz);
            } else
#endif
            {
              detail::fapeRowScalar(F + (size_t)f * 12, &gtBb[(size_t)f * 12], bbMask[f], M, px, py, pz, tx, ty, tz,
                                    pmp, W.fapeScale, clVal, scVal, Z, 1e-4, true, s, dR, wx, wy, wz);
            }
            for (int k = 0; k < 12; ++k) dF[(size_t)f * 12 + k] += dR[k];
          }
          (doClamped ? part1 : part2)[(size_t)l * NW + w] = s;
        }
      }
    });
    std::vector<double> dX((size_t)L * 3, 0.0);
    for (int l = 0; l < NL; ++l) {
      std::fill(dX.begin(), dX.end(), 0.0);
      double v = 0.0;
      if (doClamped) {
        double s = 0.0;
        for (int w = 0; w < NW; ++w) s += part1[(size_t)l * NW + w];
        v += u * (s / Z);
        for (int w = 0; w < NW; ++w) {
          const double* wx = dXp1.data() + ((size_t)l * NW + w) * M * 3;
          const double* wy = wx + M;
          const double* wz = wy + M;
          for (size_t k = 0; k < M; ++k) {
            const size_t p3 = (size_t)live[k] * 3;
            dX[p3] += wx[k]; dX[p3 + 1] += wy[k]; dX[p3 + 2] += wz[k];
          }
        }
      }
      if (doUnclamped) {
        double s = 0.0;
        for (int w = 0; w < NW; ++w) s += part2[(size_t)l * NW + w];
        v += (1 - u) * (s / Z);
        for (int w = 0; w < NW; ++w) {
          const double* wx = dXp2.data() + ((size_t)l * NW + w) * M * 3;
          const double* wy = wx + M;
          const double* wz = wy + M;
          for (size_t k = 0; k < M; ++k) {
            const size_t p3 = (size_t)live[k] * 3;
            dX[p3] += wx[k]; dX[p3 + 1] += wy[k]; dX[p3 + 2] += wz[k];
          }
        }
      }
      double* dF = &G.traj[(size_t)l * L * 12];
      for (int i = 0; i < L; ++i) for (int c = 0; c < 3; ++c) dF[(size_t)i * 12 + 9 + c] += dX[i * 3 + c];
      out.bbFape += v / NL;
      if (l == NL - 1) out.bbFapeLast = v;
    }
  }
  // the side chains: all-atom FAPE on the last iteration against the renamed truth
  out.altNamingIsBetter = optimalRenaming(T, P.pos14);
  {
    std::vector<double> gtF((size_t)L * 96), gtX((size_t)L * 42), gtM((size_t)L * 14);
    for (int i = 0; i < L; ++i) {
      const bool alt = out.altNamingIsBetter[i] > 0.5;
      const double* srcF = alt ? &T.altFrames[(size_t)i * 96] : &T.gtFrames[(size_t)i * 96];
      const double* srcX = alt ? &T.altPos14[(size_t)i * 42] : &T.pos14[(size_t)i * 42];
      const double* srcM = alt ? &T.altExists14[i * 14] : &T.exists14[i * 14];
      std::copy(srcF, srcF + 96, &gtF[(size_t)i * 96]);
      std::copy(srcX, srcX + 42, &gtX[(size_t)i * 42]);
      std::copy(srcM, srcM + 14, &gtM[(size_t)i * 14]);
    }
    out.scFape = fape(L * 8, P.scFrames, gtF.data(), T.frameExists.data(), L * 14, P.pos14, gtX.data(), gtM.data(),
                      W.scScale, W.scClamp, W.structure * W.sidechainFrac, G.scFrames.data(), G.pos14.data());
  }
  // supervised chi and the angle norm, every iteration
  if (NL > 0) {
    double chiDen = 0, seqDen = 0;
    for (int i = 0; i < L; ++i) { for (int c = 0; c < 4; ++c) chiDen += T.chiMask[i * 4 + c]; seqDen += T.seqMask[i]; }
    chiDen = chiDen * NL + 1e-10; seqDen = seqDen * NL * 7 + 1e-10;
    double chi = 0, nrm = 0;
    for (int l = 0; l < NL; ++l)
      for (int i = 0; i < L; ++i) {
        const int a = clampAa(T.aatype[i]);
        for (int c = 0; c < 4; ++c) {
          const double m = T.chiMask[i * 4 + c];
          if (m == 0) continue;
          const size_t o = ((size_t)l * L + i) * 14 + (3 + c) * 2;
          const double* p = P.angles + o;
          const double ts = T.chi[(size_t)i * 8 + c * 2], tc = T.chi[(size_t)i * 8 + c * 2 + 1];
          const double sh = 1 - 2 * AF2T_CHI_PI_PERIODIC[a * 4 + c];
          const double e1 = (ts - p[0]) * (ts - p[0]) + (tc - p[1]) * (tc - p[1]);
          const double e2 = (sh * ts - p[0]) * (sh * ts - p[0]) + (sh * tc - p[1]) * (sh * tc - p[1]);
          const double f = e1 <= e2 ? 1 : sh;
          chi += m * std::min(e1, e2);
          const double g = W.structure * W.chi * m / chiDen * 2;
          G.angles[o] += g * (p[0] - f * ts); G.angles[o + 1] += g * (p[1] - f * tc);
        }
        for (int k = 0; k < 7; ++k) {
          const size_t o = ((size_t)l * L + i) * 14 + k * 2;
          const double* u = P.unnormAngles + o;
          const double n = detail::sqrtNonNeg(u[0] * u[0] + u[1] * u[1] + 1e-6);
          nrm += T.seqMask[i] * std::fabs(n - 1);
          const double g = W.structure * W.angleNorm * T.seqMask[i] / seqDen * (n > 1 ? 1 : n < 1 ? -1 : 0) / n;
          G.unnormAngles[o] += g * u[0]; G.unnormAngles[o + 1] += g * u[1];
        }
      }
    out.chi = chi / chiDen; out.angleNorm = nrm / seqDen;
  }
  if (W.violation != 0) violationLoss(T, P.pos14, W.structure * W.violation, G.pos14.data(), out);
  else violationLoss(T, P.pos14, 0, nullptr, out);
  out.structure = (1 - W.sidechainFrac) * out.bbFape + W.sidechainFrac * out.scFape + W.chi * out.chi +
                  W.angleNorm * out.angleNorm + W.violation * out.violation;
  out.total = W.structure * out.structure;
  // Clear missing heads on reuse. Resolution-filtered heads keep their full gradient shape.
  // the distogram: the pseudo-beta's distance in 64 bins (63 breaks from 2.3125 to 21.6875 A)
  if (!P.distogram || L <= 0) {
    G.distogram.clear();
  } else {
    static const detail::DistogramBreaks63 dgBreaks;
    G.distogram.resize((size_t)L * L * 64);
    double den = 1e-6;
    bool finiteMask = true;
    for (int i = 0; i < L; ++i) finiteMask &= std::isfinite(T.pseudoBetaMask[i]);
    for (int i = 0; i < L; ++i) {
      const double mi = T.pseudoBetaMask[i];
      if (finiteMask && mi == 0.0) continue;
      for (int j = 0; j < L; ++j) den += mi * T.pseudoBetaMask[j];
    }
    std::vector<double> cellLoss((size_t)L * L);
    const int Pth = detail::physicalThreads(L >= 16 ? L : 1);
    detail::runTeam(Pth, [&](int tid) {
      const int i0 = (int)((long)L * tid / Pth), i1 = (int)((long)L * (tid + 1) / Pth);
      for (int i = i0; i < i1; ++i) {
        const double mi = T.pseudoBetaMask[i];
        if (finiteMask && mi == 0) {
          std::fill_n(&G.distogram[(size_t)i * L * 64], (size_t)L * 64, 0.0);
          continue;
        }
        const double p0 = T.pseudoBeta[i * 3], p1 = T.pseudoBeta[i * 3 + 1], p2 = T.pseudoBeta[i * 3 + 2];
        for (int j = 0; j < L; ++j) {
          const double m = mi * T.pseudoBetaMask[j];
          const size_t ij = (size_t)i * L + j;
          const size_t o = ij * 64;
          if (m == 0) {
            std::fill_n(&G.distogram[o], 64, 0.0);
            continue;
          }
          const double d0 = p0 - T.pseudoBeta[j * 3];
          const double d1 = p1 - T.pseudoBeta[j * 3 + 1];
          const double d2 = p2 - T.pseudoBeta[j * 3 + 2];
          double dist2 = 0; dist2 += d0 * d0; dist2 += d1 * d1; dist2 += d2 * d2;
          cellLoss[ij] = m * detail::softmaxXentCore<true>(P.distogram + o, 64, dgBreaks.bin(dist2),
                                                           W.distogram * m / den, &G.distogram[o]);
        }
      }
    });
    double s = 0;
    for (int i = 0; i < L; ++i) {
      const double mi = T.pseudoBetaMask[i];
      if (finiteMask && mi == 0) continue;
      for (int j = 0; j < L; ++j) {
        if (mi * T.pseudoBetaMask[j] == 0) continue;
        s += cellLoss[(size_t)i * L + j];
      }
    }
    out.distogram = s / den; out.total += W.distogram * out.distogram;
  }
  // the masked MSA: 23 classes, on the BERT-masked positions
  const size_t R = (P.maskedMsa && L > 0 && P.msaRows > 0) ? (size_t)P.msaRows * L : 0;
  if (R == 0) {
    G.maskedMsa.clear();
  } else {
    G.maskedMsa.resize(R * 23);
    double den = 1e-8;
    for (size_t r = 0; r < R; ++r) den += P.bertMask[r];
    if (R < 256) {
      double s = 0;
      for (size_t r = 0; r < R; ++r) {
        const double m = P.bertMask[r];
        if (m == 0) { std::fill_n(&G.maskedMsa[r * 23], 23, 0.0); continue; }
        s += m * detail::softmaxXentCore<true>(P.maskedMsa + r * 23, 23, P.trueMsa[r], W.maskedMsa * m / den,
                                               &G.maskedMsa[r * 23]);
      }
      out.maskedMsa = s / den; out.total += W.maskedMsa * out.maskedMsa;
    } else {
      std::vector<double> rowLoss(R);
      const int Pth = detail::physicalThreads((int)std::min<size_t>(R, 32));
      detail::runTeam(Pth, [&](int tid) {
        const size_t r0 = R * (size_t)tid / (size_t)Pth, r1 = R * (size_t)(tid + 1) / (size_t)Pth;
        for (size_t r = r0; r < r1; ++r) {
          const double m = P.bertMask[r];
          if (m == 0) { std::fill_n(&G.maskedMsa[r * 23], 23, 0.0); continue; }
          rowLoss[r] = m * detail::softmaxXentCore<true>(P.maskedMsa + r * 23, 23, P.trueMsa[r], W.maskedMsa * m / den,
                                                         &G.maskedMsa[r * 23]);
        }
      });
      double s = 0;
      for (size_t r = 0; r < R; ++r) if (P.bertMask[r] != 0) s += rowLoss[r];
      out.maskedMsa = s / den; out.total += W.maskedMsa * out.maskedMsa;
    }
  }
  const bool resOk = resolutionOk(T, W);
  // pLDDT: the per-residue CA lDDT of the final structure (no gradient), in 50 bins
  out.lddtCa = lddtCa(T, P.pos14);
  if (!P.plddt || L <= 0) {
    G.plddt.clear();
  } else if (!resOk) {
    zeros(G.plddt, (size_t)L * 50);
  } else {
    G.plddt.resize((size_t)L * 50);
    double den = 1e-8, s = 0;
    for (int i = 0; i < L; ++i) den += T.mask37[(size_t)i * 37 + 1];
    for (int i = 0; i < L; ++i) {
      const double m = T.mask37[(size_t)i * 37 + 1];
      if (m == 0) { std::fill_n(&G.plddt[(size_t)i * 50], 50, 0.0); continue; }
      const int bin = std::min((int)std::floor(out.lddtCa[i] * 50), 49);
      s += m * detail::softmaxXentCore<true>(P.plddt + (size_t)i * 50, 50, bin, W.plddt * m / den,
                                             &G.plddt[(size_t)i * 50]);
    }
    out.plddt = s / den; out.total += W.plddt * out.plddt;
  }
  // experimentally resolved: per atom37 slot the residue type has, a sigmoid cross-entropy against the truth's mask
  if (!P.resolved || L <= 0) {
    G.resolved.clear();
  } else if (!resOk) {
    zeros(G.resolved, (size_t)L * 37);
  } else {
    G.resolved.resize((size_t)L * 37);
    double den = 1e-8, s = 0;
    for (int k = 0; k < L * 37; ++k) den += T.atomExists37[k];
    for (int k = 0; k < L * 37; ++k) {
      const double e = T.atomExists37[k];
      if (e == 0) { G.resolved[k] = 0.0; continue; }
      const double z = P.resolved[k], y = T.mask37[k];
      // Evaluate the smaller sigmoid directly to retain the gradient at large margins.
      const double t = std::exp(-std::fabs(z)), tail = t / (1 + t);
      s += e * (std::log1p(t) + (z >= 0 ? (1 - y) * z : -y * z));
      G.resolved[k] = 0.0 + W.resolved * e / den * (z >= 0 ? (1 - y) - tail : tail - y);
    }
    out.resolved = s / den; out.total += W.resolved * out.resolved;
  }
  // PAE: the final backbone's aligned error (no gradient), in 64 bins (63 breaks from 0 to 31 A)
  if (!P.pae || NL <= 0 || L <= 0) {
    G.pae.clear();
  } else if (!resOk) {
    zeros(G.pae, (size_t)L * L * 64);
  } else {
    static const detail::PaeBreaks63 paeBreaks;
    G.pae.resize((size_t)L * L * 64);
    const double* F = P.traj + (size_t)(NL - 1) * L * 12;
    std::vector<double> predT((size_t)L * 3);
    for (int j = 0; j < L; ++j)
      for (int c = 0; c < 3; ++c) predT[(size_t)j * 3 + c] = F[(size_t)j * 12 + 9 + c];
    double den = 1e-8;
    bool finiteMask = true;
    for (int i = 0; i < L; ++i) finiteMask &= std::isfinite(bbMask[i]);
    for (int i = 0; i < L; ++i) {
      const double mi = bbMask[i];
      if (finiteMask && mi == 0.0) continue;
      for (int j = 0; j < L; ++j) den += mi * bbMask[j];
    }
    std::vector<double> cellLoss((size_t)L * L);
    const int Pth = detail::physicalThreads(L >= 16 ? L : 1);
    detail::runTeam(Pth, [&](int tid) {
      const int i0 = (int)((long)L * tid / Pth), i1 = (int)((long)L * (tid + 1) / Pth);
      for (int i = i0; i < i1; ++i) {
        const double mi = bbMask[i];
        if (finiteMask && mi == 0) {
          std::fill_n(&G.pae[(size_t)i * L * 64], (size_t)L * 64, 0.0);
          continue;
        }
        const double* ri = F + (size_t)i * 12;
        const double* ti = &gtBb[(size_t)i * 12];
        const double r0 = ri[0], r1 = ri[1], r2 = ri[2], r3 = ri[3], r4 = ri[4], r5 = ri[5];
        const double r6 = ri[6], r7 = ri[7], r8 = ri[8], r9 = ri[9], r10 = ri[10], r11 = ri[11];
        const double t0 = ti[0], t1 = ti[1], t2 = ti[2], t3 = ti[3], t4 = ti[4], t5 = ti[5];
        const double t6 = ti[6], t7 = ti[7], t8 = ti[8], t9 = ti[9], t10 = ti[10], t11 = ti[11];
        for (int j = 0; j < L; ++j) {
          const double m = mi * bbMask[j];
          const size_t ij = (size_t)i * L + j;
          const size_t o = ij * 64;
          if (m == 0) {
            std::fill_n(&G.pae[o], 64, 0.0);
            continue;
          }
          const double* pt = &predT[(size_t)j * 3];
          const double vp0 = pt[0] - r9;
          const double vp1 = pt[1] - r10;
          const double vp2 = pt[2] - r11;
          const double a0 = r0 * vp0 + r3 * vp1 + r6 * vp2;
          const double a1 = r1 * vp0 + r4 * vp1 + r7 * vp2;
          const double a2 = r2 * vp0 + r5 * vp1 + r8 * vp2;

          const double* gt = &gtT[(size_t)j * 3];
          const double vt0 = gt[0] - t9;
          const double vt1 = gt[1] - t10;
          const double vt2 = gt[2] - t11;
          const double b0 = t0 * vt0 + t3 * vt1 + t6 * vt2;
          const double b1 = t1 * vt0 + t4 * vt1 + t7 * vt2;
          const double b2 = t2 * vt0 + t5 * vt1 + t8 * vt2;

          const double e2 = (a0 - b0) * (a0 - b0) + (a1 - b1) * (a1 - b1) + (a2 - b2) * (a2 - b2);
          cellLoss[ij] = m * detail::softmaxXentCore<true>(P.pae + o, 64, paeBreaks.bin(e2),
                                                           W.pae * m / den, &G.pae[o]);
        }
      }
    });
    double s = 0;
    for (int i = 0; i < L; ++i) {
      const double mi = bbMask[i];
      if (finiteMask && mi == 0) continue;
      for (int j = 0; j < L; ++j) {
        if (mi * bbMask[j] == 0) continue;
        s += cellLoss[(size_t)i * L + j];
      }
    }
    out.pae = s / den; out.total += W.pae * out.pae;
  }
  return out;
}

}  // namespace af2loss
}  // namespace grad
