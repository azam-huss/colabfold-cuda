// Boltz-2's training-time pocket and contact conditioning: which constraints an example is conditioned on, decided per
// example after the crop (process_token_features in src/boltz/data/feature/featurizerv2_train.py of jwohlwend/boltz's cp
// branch, the "Pocket conditioned feature" and "Contact conditioning feature" blocks), and what the featuriser makes of
// it - contact_conditioning, a class per token pair (const.contact_conditioning_info: UNSPECIFIED 0, UNSELECTED 1,
// POCKET>BINDER 2, BINDER>POCKET 3, CONTACT 4), and contact_threshold, the pocket's cutoff on its pairs.
//
// Pocket (while random() < pocketProp): a binder chain drawn without replacement from the crop's ligand chains (all its
// chains if it has none, unless onlyLigandBinderPocket), a cutoff from 1/d on [cutoffMin, cutoffMax], and the pocket the
// resolved polymer tokens of other chains with a present atom within the cutoff of a present binder atom (float32
// distances, as numpy's norm on Boltz's float32 coordinates) - a geometric (p, at least 2) subset of it when
// geometricP > 0. Binder x pocket pairs BINDER>POCKET, pocket x binder POCKET>BINDER, both at the cutoff.
// Contact (while random() < contactProp): a cutoff, then with two or more chains (protein chains, if onlyPPContact) one
// chain, one other chain that touches it within the cutoff, and one token pair of the two that does (scipy's cdist:
// float64); with one chain (and not onlyPPContact) a pair within it more than 8 residues apart. CONTACT both ways - and
// Boltz sets NO threshold on a contact pair: it keeps 0 (or a pocket's cutoff it overwrote).
// Nothing chosen: every pair UNSPECIFIED (what the trunk embedder adds today). Held to the cp branch's own function by
// test-boltz2contact + boltz2_contact_oracle.py, which replays its random draws.
//
// Defaults are scripts/train/configs/structurev2.yaml's (train and val 0.15 / 0.15, cutoffs 4-20, geometric p 0.3; the
// validation set sets onlyLigandBinderPocket and onlyPPContact). No padding: a padded pair (Boltz's pad_dim, a one-hot of
// zeros) is class -1 in the module (boltz2contact.cuh) should a caller pad.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
#if (defined(__SSE2__) || defined(__AVX2__) || defined(__AVX512F__)) && !defined(__CUDACC__)
#include <immintrin.h>
#elif defined(__ARM_NEON) && defined(__aarch64__) && !defined(__CUDACC__)
#include <arm_neon.h>
#endif
#if defined(_MSC_VER) && !defined(__CUDACC__)
#include <intrin.h>
#endif

namespace b2contact {

enum { UNSPECIFIED = 0, UNSELECTED = 1, POCKET_BINDER = 2, BINDER_POCKET = 3, CONTACT = 4, CLASSES = 5 };
enum { PROTEIN = 0, DNA = 1, RNA = 2, NONPOLYMER = 3 };   // const.chain_type_ids

// a token as the featuriser reads it: chain, residue index, molecule type, resolved (its centre atom present), and its
// PRESENT atoms' coordinates in float32 (Boltz's atoms["coords"][is_present])
struct Token { int asym, res, mol; bool resolved; std::vector<std::array<float, 3>> atoms; };

// the trainer's layout (as boltz2crop.h's entry): [n] chain, residue index and molecule type, each token's centre slot
// (-1 none) and its existing slots, the truth [n*dense*3] and its resolved mask by slot
inline std::vector<Token> tokens(int n, int dense, const int* asym, const int* res, const int* mol, const std::vector<int>& center,
                                 const std::vector<char>& exists, const std::vector<double>& xt, const std::vector<double>& gm) {
  if (n < 0 || dense < 0) throw std::invalid_argument("b2contact::tokens: negative n or dense");
  const size_t total = (size_t)n * (size_t)dense;
  if (n > 0 && (!asym || !res || !mol)) throw std::invalid_argument("b2contact::tokens: null token metadata");
  if (center.size() < (size_t)n || exists.size() < total || gm.size() < total || xt.size() < total * 3)
    throw std::invalid_argument("b2contact::tokens: truncated input buffers");
  std::vector<Token> T(n);
  for (int t = 0; t < n; ++t) {
    Token& k = T[t];
    k.asym = asym[t]; k.res = res[t]; k.mol = mol[t];
    if (center[t] >= (int)gm.size()) throw std::out_of_range("b2contact::tokens: center index out of range");
    k.resolved = center[t] >= 0 && gm[center[t]] > 0;
    const size_t base = (size_t)t * (size_t)dense;
    int cnt = 0;
    for (int s = 0; s < dense; ++s) cnt += (exists[base + (size_t)s] && gm[base + (size_t)s] > 0) ? 1 : 0;
    if (cnt > 0) {
      k.atoms.reserve((size_t)cnt);
      for (int s = 0; s < dense; ++s) {
        const size_t i = base + (size_t)s;
        if (exists[i] && gm[i] > 0) k.atoms.push_back({(float)xt[i * 3], (float)xt[i * 3 + 1], (float)xt[i * 3 + 2]});
      }
    }
  }
  return T;
}

struct Options {
  double pocketProp = 0.15, contactProp = 0.15, cutoffMin = 4.0, cutoffMax = 20.0, geometricP = 0.3;
  bool onlyLigandBinderPocket = false, onlyPPContact = false;
};

// The draws, as numpy's RandomState makes them (trainingv2.py hands the featuriser np.random):
struct Rng {
  std::function<double()> random;                           // random.random(), and sample_d's random.random(1)[0]
  std::function<int(int)> pick;                             // random.choice(a) of a length-n array, random.randint(n)
  std::function<long(double)> geometric;                    // random.geometric(p): trials to the first success, >= 1
  std::function<std::vector<int>(int, int)> sample;         // random.choice(n-array, size=k, replace=False): k indices
};
// the same draws from a C++ engine, for the trainer (not numpy's stream: only its distributions)
inline Rng engineRng(std::mt19937_64& g) {
  Rng r;
  r.random = [&g] { return std::uniform_real_distribution<double>(0, 1)(g); };
  r.pick = [&g](int n) {
    if (n <= 0) throw std::invalid_argument("b2contact::engineRng: pick requires n > 0");
    return std::uniform_int_distribution<int>(0, n - 1)(g);
  };
  r.geometric = [&g](double p) -> long {
    if (!std::isfinite(p) || p <= 0.0 || p > 1.0)
      throw std::invalid_argument("b2contact::engineRng: geometric p must be in (0, 1]");
    if (p == 1.0) return 1L;  // numpy.random.geometric(1.0) == 1; std::geometric_distribution requires p < 1
    const long draws = std::geometric_distribution<long>(p)(g);
    return draws >= std::numeric_limits<long>::max() ? std::numeric_limits<long>::max() : draws + 1;
  };
  r.sample = [&g](int n, int k) {
    if (n < 0 || k < 0 || k > n) throw std::invalid_argument("b2contact::engineRng: invalid sample(n, k)");
    std::vector<int> a(n); for (int i = 0; i < n; ++i) a[i] = i;
    for (int i = 0; i < k; ++i) std::swap(a[i], a[std::uniform_int_distribution<int>(i, n - 1)(g)]);
    a.resize(k); return a;
  };
  return r;
}

struct Conditioning {
  int n = 0;
  std::vector<int> cls;      // [n*n] the class, row-major (i, j)
  std::vector<float> thr;    // [n*n] contact_threshold, Angstrom (float32, as the featuriser's .float())
  bool conditioned() const { for (int c : cls) if (c != UNSPECIFIED) return true; return false; }
};

// numpy's float32 norm: the difference, squares and their sum ((a + b) + c) in float32, then a float32 sqrt
inline float dist32(const std::array<float, 3>& p, const std::array<float, 3>& q) {
  const float a = p[0] - q[0], b = p[1] - q[1], c = p[2] - q[2];
  const float aa = a * a, bb = b * b, cc = c * c;
  const float s = (aa + bb) + cc;
  return std::sqrt(s);
}
// scipy's cdist: float64
inline double dist64(const std::array<float, 3>& p, const std::array<float, 3>& q) {
  double s = 0; for (int k = 0; k < 3; ++k) { const double d = (double)p[k] - (double)q[k]; s += d * d; }
  return std::sqrt(s);
}
// np.min(cdist(A, B)) < cutoff; an empty side is np.min of a zero-size array, which raises
inline bool within64(const std::vector<std::array<float, 3>>& A, const std::vector<std::array<float, 3>>& B, double cutoff) {
  if (A.empty() || B.empty()) throw std::runtime_error("zero-size array to reduction operation minimum which has no identity");
  double m = INFINITY;
  for (const auto& a : A) for (const auto& b : B) {
    const double d = dist64(a, b);
    if (std::isnan(d)) return false;  // match numpy np.min NaN propagation (NaN < cutoff is false)
    if (d < m) m = d;
  }
  return m < cutoff;
}

inline std::vector<int> uniqueAsym(const std::vector<Token>& T, int mol = -1) {
  std::vector<int> u; for (const auto& t : T) if (mol < 0 || t.mol == mol) u.push_back(t.asym);
  std::sort(u.begin(), u.end()); u.erase(std::unique(u.begin(), u.end()), u.end()); return u;
}
inline std::vector<std::array<float, 3>> chainAtoms(const std::vector<Token>& T, int asym) {
  std::vector<std::array<float, 3>> x;
  for (const auto& t : T) if (t.asym == asym) x.insert(x.end(), t.atoms.begin(), t.atoms.end());
  return x;
}

namespace detail {

#if defined(__GNUC__) || defined(__clang__)
#define B2C_UNLIKELY(x) __builtin_expect(!!(x), 0)
static inline int b2cCtz32(unsigned x) noexcept { return __builtin_ctz(x); }
#elif defined(_MSC_VER)
#define B2C_UNLIKELY(x) (x)
static inline int b2cCtz32(unsigned x) noexcept {
  unsigned long idx = 0;
  _BitScanForward(&idx, x);
  return (int)idx;
}
#else
#define B2C_UNLIKELY(x) (x)
static inline int b2cCtz32(unsigned x) noexcept {
  int n = 0;
  while ((x & 1u) == 0u) { x >>= 1; ++n; }
  return n;
}
#endif

// IEEE-754 hardware sqrt for s >= 0 (or +Inf / NaN), bypassing -fmath-errno's branch in g++ -O3.
static inline double sqrtNonNeg64(double s) noexcept {
#if defined(__SSE2__) && !defined(__CUDACC__)
  return _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(s)));
#elif defined(__ARM_NEON) && defined(__aarch64__) && !defined(__CUDACC__)
  return vgetq_lane_f64(vsqrtq_f64(vdupq_n_f64(s)), 0);
#else
  return std::sqrt(s);
#endif
}

struct BoxF32 {
  float lo[3] = {INFINITY, INFINITY, INFINITY};
  float hi[3] = {-INFINITY, -INFINITY, -INFINITY};
  float rep[3] = {0.0f, 0.0f, 0.0f};  // actual finite atom near AABB center: ||repA - repB|| >= min atom dist
};

struct BoxF64 {
  double lo[3] = {INFINITY, INFINITY, INFINITY};
  double hi[3] = {-INFINITY, -INFINITY, -INFINITY};
  double mid[3] = {0.0, 0.0, 0.0};
  double rad = 0.0;
};

// Conservative FP32 squared-cutoff envelope (1e-4 relative margin >> worst-case 3-ULP FP32 error ~3.6e-7).
// Guarantees: sMin32 > envHi => exact dist32 & dist64 >= cutoff; sMax32 < envLo => exact dist32 & dist64 < cutoff.
struct CutEnv {
  double cutoff = 0.0;
  float c2Lo32 = 0.0f, c2Hi32 = INFINITY;
  double c2Lo64 = 0.0, c2Hi64 = INFINITY;
  float envLo32 = 0.0f, envHi32 = INFINITY;

  static inline CutEnv make(double cutoff) noexcept {
    CutEnv e;
    e.cutoff = cutoff;
    const double c2 = cutoff * cutoff;
    if (std::isfinite(c2)) {
      e.c2Lo64 = c2 * (1.0 - 1e-12);
      e.c2Hi64 = c2 * (1.0 + 1e-12);
      if (c2 < 1e36) {
        e.c2Lo32 = c2 > 1e-30 ? (float)(c2 * (1.0 - 1e-5)) : 0.0f;
        e.c2Hi32 = (float)(c2 * (1.0 + 1e-5)) + 1e-30f;
        e.envLo32 = c2 > 1e-30 ? (float)(c2 * (1.0 - 1e-4)) : 0.0f;
        e.envHi32 = (float)(c2 * (1.0 + 1e-4)) + 1e-30f;
      }
    }
    return e;
  }
};

// IEEE-754 exact comparison `boxLowerBound32(A, B) < cutoff`
static inline bool boxWithin32(const BoxF32& A, const BoxF32& B, const CutEnv& E) noexcept {
  const float dx = std::max(0.0f, std::max(A.lo[0] - B.hi[0], B.lo[0] - A.hi[0]));
  const float dy = std::max(0.0f, std::max(A.lo[1] - B.hi[1], B.lo[1] - A.hi[1]));
  const float dz = std::max(0.0f, std::max(A.lo[2] - B.hi[2], B.lo[2] - A.hi[2]));
  const float s = ((dx * dx) + (dy * dy)) + (dz * dz);
  if (s > E.envHi32) return false;
  if (s < E.envLo32) return true;
  return (double)std::sqrt(s) < E.cutoff;
}

// IEEE-754 exact comparison `boxLowerBound64(A, B) < cutoff`
static inline bool boxWithin64(const BoxF64& A, const BoxF64& B, const CutEnv& E) noexcept {
  const double dx = std::max(0.0, std::max(A.lo[0] - B.hi[0], B.lo[0] - A.hi[0]));
  const double dy = std::max(0.0, std::max(A.lo[1] - B.hi[1], B.lo[1] - A.hi[1]));
  const double dz = std::max(0.0, std::max(A.lo[2] - B.hi[2], B.lo[2] - A.hi[2]));
  const double s = (dx * dx + dy * dy) + dz * dz;
  if (s > E.c2Hi64) return false;
  if (s < E.c2Lo64) return true;
  return sqrtNonNeg64(s) < E.cutoff;
}

// Return: -1 = definitely outside cutoff, +1 = definitely inside cutoff (0 atom checks!), 0 = boundary shell.
static inline int boxClassify32(float alx, float aly, float alz, float ahx, float ahy, float ahz,
                                float arx, float ary, float arz,
                                float blx, float bly, float blz, float bhx, float bhy, float bhz,
                                float brx, float bry, float brz,
                                const CutEnv& E) noexcept {
  const float dx = std::max(0.0f, std::max(alx - bhx, blx - ahx));
  const float dy = std::max(0.0f, std::max(aly - bhy, bly - ahy));
  const float dz = std::max(0.0f, std::max(alz - bhz, blz - ahz));
  const float sMin = ((dx * dx) + (dy * dy)) + (dz * dz);
  if (sMin > E.envHi32) return -1;
  const float rx = arx - brx, ry = ary - bry, rz = arz - brz;
  const float sRep = ((rx * rx) + (ry * ry)) + (rz * rz);
  if (sRep < E.envLo32) return 1;
  return 0;
}

static inline bool atomWithin32Exact(float ax, float ay, float az, float bx, float by, float bz, const CutEnv& E) noexcept {
  const float d0 = ax - bx, d1 = ay - by, d2 = az - bz;
  const float aa = d0 * d0, bb = d1 * d1, cc = d2 * d2;
  const float s = (aa + bb) + cc;
  if (s > E.c2Hi32) return false;
  if (s < E.c2Lo32) return true;
  return (double)dist32({ax, ay, az}, {bx, by, bz}) < E.cutoff;
}

// SIMD + flat padded-SoA exact atom-pair check for float32 distance < cutoff (all atoms finite, non-empty).
// padB is a multiple of 8 (padded with repeats of token B's last finite atom -> zero scalar tail, 0-ULP identical!).
static inline bool within32FiniteSoA(const float* __restrict__ ax, const float* __restrict__ ay, const float* __restrict__ az,
                                     int offA, int lenA, int padA, int offB, int lenB, int padB, const CutEnv& E) noexcept {
  if (lenA > lenB) { std::swap(offA, offB); std::swap(lenA, lenB); std::swap(padA, padB); }
  (void)padA;
  const float* __restrict__ pax = ax + offA;
  const float* __restrict__ pay = ay + offA;
  const float* __restrict__ paz = az + offA;
  const float* __restrict__ pbx = ax + offB;
  const float* __restrict__ pby = ay + offB;
  const float* __restrict__ pbz = az + offB;

  if (atomWithin32Exact(pax[0], pay[0], paz[0], pbx[0], pby[0], pbz[0], E)) return true;
  if (lenA == 1 && lenB == 1) return false;

#if defined(__AVX512F__) && !defined(__CUDACC__)
  const __m512 vLo16 = _mm512_set1_ps(E.envLo32), vHi16 = _mm512_set1_ps(E.envHi32);
  const __m256 vLo8 = _mm256_set1_ps(E.envLo32), vHi8 = _mm256_set1_ps(E.envHi32);
  for (int i = 0; i < lenA; ++i) {
    const float xi = pax[i], yi = pay[i], zi = paz[i];
    int j = 0;
    if (padB >= 16) {
      const __m512 vx = _mm512_set1_ps(xi), vy = _mm512_set1_ps(yi), vz = _mm512_set1_ps(zi);
      for (; j + 16 <= padB; j += 16) {
        const __m512 dx = _mm512_sub_ps(vx, _mm512_loadu_ps(pbx + j));
        const __m512 dy = _mm512_sub_ps(vy, _mm512_loadu_ps(pby + j));
        const __m512 dz = _mm512_sub_ps(vz, _mm512_loadu_ps(pbz + j));
        const __m512 s = _mm512_fmadd_ps(dz, dz, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dx, dx)));
        __mmask16 cand = _mm512_cmp_ps_mask(s, vHi16, _CMP_LE_OQ);
        if (B2C_UNLIKELY(cand != 0)) {
          if (_mm512_cmp_ps_mask(s, vLo16, _CMP_LT_OQ) != 0) return true;
          while (cand) {
            const int lane = b2cCtz32((unsigned)cand);
            cand &= (cand - 1);
            if (atomWithin32Exact(xi, yi, zi, pbx[j + lane], pby[j + lane], pbz[j + lane], E)) return true;
          }
        }
      }
    }
    if (j < padB) {
      const __m256 vx = _mm256_set1_ps(xi), vy = _mm256_set1_ps(yi), vz = _mm256_set1_ps(zi);
      const __m256 dx = _mm256_sub_ps(vx, _mm256_loadu_ps(pbx + j));
      const __m256 dy = _mm256_sub_ps(vy, _mm256_loadu_ps(pby + j));
      const __m256 dz = _mm256_sub_ps(vz, _mm256_loadu_ps(pbz + j));
#if defined(__FMA__)
      const __m256 s = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));
#else
      const __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));
#endif
      int cand = _mm256_movemask_ps(_mm256_cmp_ps(s, vHi8, _CMP_LE_OQ));
      if (B2C_UNLIKELY(cand != 0)) {
        if (_mm256_movemask_ps(_mm256_cmp_ps(s, vLo8, _CMP_LT_OQ)) != 0) return true;
        while (cand) {
          const int lane = b2cCtz32((unsigned)cand);
          cand &= (cand - 1);
          if (atomWithin32Exact(xi, yi, zi, pbx[j + lane], pby[j + lane], pbz[j + lane], E)) return true;
        }
      }
    }
  }
#elif defined(__AVX2__) && !defined(__CUDACC__)
  const __m256 vLo8 = _mm256_set1_ps(E.envLo32), vHi8 = _mm256_set1_ps(E.envHi32);
  for (int i = 0; i < lenA; ++i) {
    const float xi = pax[i], yi = pay[i], zi = paz[i];
    const __m256 vx = _mm256_set1_ps(xi), vy = _mm256_set1_ps(yi), vz = _mm256_set1_ps(zi);
    for (int j = 0; j < padB; j += 8) {
      const __m256 dx = _mm256_sub_ps(vx, _mm256_loadu_ps(pbx + j));
      const __m256 dy = _mm256_sub_ps(vy, _mm256_loadu_ps(pby + j));
      const __m256 dz = _mm256_sub_ps(vz, _mm256_loadu_ps(pbz + j));
#if defined(__FMA__)
      const __m256 s = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));
#else
      const __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));
#endif
      int cand = _mm256_movemask_ps(_mm256_cmp_ps(s, vHi8, _CMP_LE_OQ));
      if (B2C_UNLIKELY(cand != 0)) {
        if (_mm256_movemask_ps(_mm256_cmp_ps(s, vLo8, _CMP_LT_OQ)) != 0) return true;
        while (cand) {
          const int lane = b2cCtz32((unsigned)cand);
          cand &= (cand - 1);
          if (atomWithin32Exact(xi, yi, zi, pbx[j + lane], pby[j + lane], pbz[j + lane], E)) return true;
        }
      }
    }
  }
#elif defined(__ARM_NEON) && defined(__aarch64__) && !defined(__CUDACC__)
  const float32x4_t vLo = vdupq_n_f32(E.envLo32), vHi = vdupq_n_f32(E.envHi32);
  for (int i = 0; i < lenA; ++i) {
    const float xi = pax[i], yi = pay[i], zi = paz[i];
    const float32x4_t vx = vdupq_n_f32(xi), vy = vdupq_n_f32(yi), vz = vdupq_n_f32(zi);
    float32x4_t sMin = vdupq_n_f32(INFINITY);
    for (int j = 0; j < padB; j += 8) {
      const float32x4_t dx0 = vsubq_f32(vx, vld1q_f32(pbx + j));
      const float32x4_t dy0 = vsubq_f32(vy, vld1q_f32(pby + j));
      const float32x4_t dz0 = vsubq_f32(vz, vld1q_f32(pbz + j));
      const float32x4_t s0 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx0, dx0), dy0, dy0), dz0, dz0);
      const float32x4_t dx1 = vsubq_f32(vx, vld1q_f32(pbx + j + 4));
      const float32x4_t dy1 = vsubq_f32(vy, vld1q_f32(pby + j + 4));
      const float32x4_t dz1 = vsubq_f32(vz, vld1q_f32(pbz + j + 4));
      const float32x4_t s1 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx1, dx1), dy1, dy1), dz1, dz1);
      sMin = vminq_f32(sMin, vminq_f32(s0, s1));
    }
    if (B2C_UNLIKELY(vmaxvq_u32(vcleq_f32(sMin, vHi)) != 0u)) {
      if (vmaxvq_u32(vcltq_f32(sMin, vLo)) != 0u) return true;
      for (int j = 0; j < lenB; ++j) {
        if (atomWithin32Exact(xi, yi, zi, pbx[j], pby[j], pbz[j], E)) return true;
      }
    }
  }
#else
  for (int i = 0; i < lenA; ++i) {
    const float xi = pax[i], yi = pay[i], zi = paz[i];
    for (int j = 0; j < lenB; ++j) {
      if (atomWithin32Exact(xi, yi, zi, pbx[j], pby[j], pbz[j], E)) return true;
    }
  }
#endif
  return false;
}

static inline bool atomWithin64Exact(double ax, double ay, double az, double bx, double by, double bz, const CutEnv& E) noexcept {
  const double d0 = ax - bx, d1 = ay - by, d2 = az - bz;
  const double s = (d0 * d0 + d1 * d1) + d2 * d2;
  if (s > E.c2Hi64) return false;
  if (s < E.c2Lo64) return true;
  return sqrtNonNeg64(s) < E.cutoff;
}

// SIMD + flat padded-SoA exact atom-pair check for float64 distance < cutoff (all atoms finite, non-empty).
// Uses 16-wide (AVX-512) / 8-wide (AVX2, NEON-2x4) FP32 envelope pre-filter (1e-4 margin) + exact FP64 boundary check.
static inline bool within64FiniteSoA(const float* __restrict__ ax, const float* __restrict__ ay, const float* __restrict__ az,
                                     int offA, int lenA, int padA, int offB, int lenB, int padB, const CutEnv& E) noexcept {
  if (lenA > lenB) { std::swap(offA, offB); std::swap(lenA, lenB); std::swap(padA, padB); }
  (void)padA;
  const float* __restrict__ pax = ax + offA;
  const float* __restrict__ pay = ay + offA;
  const float* __restrict__ paz = az + offA;
  const float* __restrict__ pbx = ax + offB;
  const float* __restrict__ pby = ay + offB;
  const float* __restrict__ pbz = az + offB;

  if (atomWithin64Exact((double)pax[0], (double)pay[0], (double)paz[0],
                        (double)pbx[0], (double)pby[0], (double)pbz[0], E)) return true;
  if (lenA == 1 && lenB == 1) return false;

#if defined(__AVX512F__) && !defined(__CUDACC__)
  const __m512 vLo16 = _mm512_set1_ps(E.envLo32), vHi16 = _mm512_set1_ps(E.envHi32);
  const __m256 vLo8 = _mm256_set1_ps(E.envLo32), vHi8 = _mm256_set1_ps(E.envHi32);
  for (int i = 0; i < lenA; ++i) {
    const float xi = pax[i], yi = pay[i], zi = paz[i];
    int j = 0;
    if (padB >= 16) {
      const __m512 vx = _mm512_set1_ps(xi), vy = _mm512_set1_ps(yi), vz = _mm512_set1_ps(zi);
      for (; j + 16 <= padB; j += 16) {
        const __m512 dx = _mm512_sub_ps(vx, _mm512_loadu_ps(pbx + j));
        const __m512 dy = _mm512_sub_ps(vy, _mm512_loadu_ps(pby + j));
        const __m512 dz = _mm512_sub_ps(vz, _mm512_loadu_ps(pbz + j));
        const __m512 s = _mm512_fmadd_ps(dz, dz, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dx, dx)));
        __mmask16 cand = _mm512_cmp_ps_mask(s, vHi16, _CMP_LE_OQ);
        if (B2C_UNLIKELY(cand != 0)) {
          if (_mm512_cmp_ps_mask(s, vLo16, _CMP_LT_OQ) != 0) return true;
          while (cand) {
            const int lane = b2cCtz32((unsigned)cand);
            cand &= (cand - 1);
            if (atomWithin64Exact((double)xi, (double)yi, (double)zi,
                                  (double)pbx[j + lane], (double)pby[j + lane], (double)pbz[j + lane], E)) return true;
          }
        }
      }
    }
    if (j < padB) {
      const __m256 vx = _mm256_set1_ps(xi), vy = _mm256_set1_ps(yi), vz = _mm256_set1_ps(zi);
      const __m256 dx = _mm256_sub_ps(vx, _mm256_loadu_ps(pbx + j));
      const __m256 dy = _mm256_sub_ps(vy, _mm256_loadu_ps(pby + j));
      const __m256 dz = _mm256_sub_ps(vz, _mm256_loadu_ps(pbz + j));
#if defined(__FMA__)
      const __m256 s = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));
#else
      const __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));
#endif
      int cand = _mm256_movemask_ps(_mm256_cmp_ps(s, vHi8, _CMP_LE_OQ));
      if (B2C_UNLIKELY(cand != 0)) {
        if (_mm256_movemask_ps(_mm256_cmp_ps(s, vLo8, _CMP_LT_OQ)) != 0) return true;
        while (cand) {
          const int lane = b2cCtz32((unsigned)cand);
          cand &= (cand - 1);
          if (atomWithin64Exact((double)xi, (double)yi, (double)zi,
                                (double)pbx[j + lane], (double)pby[j + lane], (double)pbz[j + lane], E)) return true;
        }
      }
    }
  }
#elif defined(__AVX2__) && !defined(__CUDACC__)
  const __m256 vLo8 = _mm256_set1_ps(E.envLo32), vHi8 = _mm256_set1_ps(E.envHi32);
  for (int i = 0; i < lenA; ++i) {
    const float xi = pax[i], yi = pay[i], zi = paz[i];
    const __m256 vx = _mm256_set1_ps(xi), vy = _mm256_set1_ps(yi), vz = _mm256_set1_ps(zi);
    for (int j = 0; j < padB; j += 8) {
      const __m256 dx = _mm256_sub_ps(vx, _mm256_loadu_ps(pbx + j));
      const __m256 dy = _mm256_sub_ps(vy, _mm256_loadu_ps(pby + j));
      const __m256 dz = _mm256_sub_ps(vz, _mm256_loadu_ps(pbz + j));
#if defined(__FMA__)
      const __m256 s = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));
#else
      const __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));
#endif
      int cand = _mm256_movemask_ps(_mm256_cmp_ps(s, vHi8, _CMP_LE_OQ));
      if (B2C_UNLIKELY(cand != 0)) {
        if (_mm256_movemask_ps(_mm256_cmp_ps(s, vLo8, _CMP_LT_OQ)) != 0) return true;
        while (cand) {
          const int lane = b2cCtz32((unsigned)cand);
          cand &= (cand - 1);
          if (atomWithin64Exact((double)xi, (double)yi, (double)zi,
                                (double)pbx[j + lane], (double)pby[j + lane], (double)pbz[j + lane], E)) return true;
        }
      }
    }
  }
#elif defined(__ARM_NEON) && defined(__aarch64__) && !defined(__CUDACC__)
  const float32x4_t vLo = vdupq_n_f32(E.envLo32), vHi = vdupq_n_f32(E.envHi32);
  for (int i = 0; i < lenA; ++i) {
    const float xi = pax[i], yi = pay[i], zi = paz[i];
    const float32x4_t vx = vdupq_n_f32(xi), vy = vdupq_n_f32(yi), vz = vdupq_n_f32(zi);
    float32x4_t sMin = vdupq_n_f32(INFINITY);
    for (int j = 0; j < padB; j += 8) {
      const float32x4_t dx0 = vsubq_f32(vx, vld1q_f32(pbx + j));
      const float32x4_t dy0 = vsubq_f32(vy, vld1q_f32(pby + j));
      const float32x4_t dz0 = vsubq_f32(vz, vld1q_f32(pbz + j));
      const float32x4_t s0 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx0, dx0), dy0, dy0), dz0, dz0);
      const float32x4_t dx1 = vsubq_f32(vx, vld1q_f32(pbx + j + 4));
      const float32x4_t dy1 = vsubq_f32(vy, vld1q_f32(pby + j + 4));
      const float32x4_t dz1 = vsubq_f32(vz, vld1q_f32(pbz + j + 4));
      const float32x4_t s1 = vfmaq_f32(vfmaq_f32(vmulq_f32(dx1, dx1), dy1, dy1), dz1, dz1);
      sMin = vminq_f32(sMin, vminq_f32(s0, s1));
    }
    if (B2C_UNLIKELY(vmaxvq_u32(vcleq_f32(sMin, vHi)) != 0u)) {
      if (vmaxvq_u32(vcltq_f32(sMin, vLo)) != 0u) return true;
      for (int j = 0; j < lenB; ++j) {
        if (atomWithin64Exact((double)xi, (double)yi, (double)zi,
                              (double)pbx[j], (double)pby[j], (double)pbz[j], E)) return true;
      }
    }
  }
#else
  for (int i = 0; i < lenA; ++i) {
    const double xid = (double)pax[i], yid = (double)pay[i], zid = (double)paz[i];
    for (int j = 0; j < lenB; ++j) {
      if (atomWithin64Exact(xid, yid, zid, (double)pbx[j], (double)pby[j], (double)pbz[j], E)) return true;
    }
  }
#endif
  return false;
}

// Contiguous SoA AABBs + representative center atoms for 4/8/16-wide SIMD lower-bound reject + upper-bound accept.
struct SoaBoxes {
  std::vector<float> lx, ly, lz, hx, hy, hz, rx, ry, rz;
  std::vector<int> tok, aOff, aLen, aPad, res;

  void clear() {
    lx.clear(); ly.clear(); lz.clear(); hx.clear(); hy.clear(); hz.clear(); rx.clear(); ry.clear(); rz.clear();
    tok.clear(); aOff.clear(); aLen.clear(); aPad.clear(); res.clear();
  }
  void reserve(size_t m) {
    lx.reserve(m); ly.reserve(m); lz.reserve(m); hx.reserve(m); hy.reserve(m); hz.reserve(m);
    rx.reserve(m); ry.reserve(m); rz.reserve(m);
    tok.reserve(m); aOff.reserve(m); aLen.reserve(m); aPad.reserve(m); res.reserve(m);
  }
  void push(const BoxF32& b, int t, int off, int len, int pad, int r) {
    lx.push_back(b.lo[0]); ly.push_back(b.lo[1]); lz.push_back(b.lo[2]);
    hx.push_back(b.hi[0]); hy.push_back(b.hi[1]); hz.push_back(b.hi[2]);
    rx.push_back(b.rep[0]); ry.push_back(b.rep[1]); rz.push_back(b.rep[2]);
    tok.push_back(t); aOff.push_back(off); aLen.push_back(len); aPad.push_back(pad); res.push_back(r);
  }
  size_t size() const noexcept { return tok.size(); }
};

// SIMD sweep over B[beg..end) classifying each candidate against query box A:
// calls onInside(j) when ||repA - repB||^2 < envLo32 (guaranteed touch via real atom pair, 0 atom loops!),
// calls onShell(j) when boxMin <= envHi32 && ||repA - repB||^2 >= envLo32 (needs atom check).
// Stops early if either callback returns false.
template <typename OnInside, typename OnShell>
static inline bool sweepSoaBoxes(const BoxF32& A, const SoaBoxes& B, size_t beg, size_t end, const CutEnv& E,
                                 OnInside&& onInside, OnShell&& onShell) {
  const float alx = A.lo[0], aly = A.lo[1], alz = A.lo[2];
  const float ahx = A.hi[0], ahy = A.hi[1], ahz = A.hi[2];
  const float arx = A.rep[0], ary = A.rep[1], arz = A.rep[2];
  const float* __restrict__ blx = B.lx.data();
  const float* __restrict__ bly = B.ly.data();
  const float* __restrict__ blz = B.lz.data();
  const float* __restrict__ bhx = B.hx.data();
  const float* __restrict__ bhy = B.hy.data();
  const float* __restrict__ bhz = B.hz.data();
  const float* __restrict__ brx = B.rx.data();
  const float* __restrict__ bry = B.ry.data();
  const float* __restrict__ brz = B.rz.data();
  size_t j = beg;
#if defined(__AVX512F__) && !defined(__CUDACC__)
  {
    const __m512 vAlx = _mm512_set1_ps(alx), vAly = _mm512_set1_ps(aly), vAlz = _mm512_set1_ps(alz);
    const __m512 vAhx = _mm512_set1_ps(ahx), vAhy = _mm512_set1_ps(ahy), vAhz = _mm512_set1_ps(ahz);
    const __m512 vArx = _mm512_set1_ps(arx), vAry = _mm512_set1_ps(ary), vArz = _mm512_set1_ps(arz);
    const __m512 vZero = _mm512_setzero_ps();
    const __m512 vLo = _mm512_set1_ps(E.envLo32), vHi = _mm512_set1_ps(E.envHi32);
    for (; j + 16 <= end; j += 16) {
      const __m512 lx = _mm512_loadu_ps(blx + j), hx = _mm512_loadu_ps(bhx + j);
      const __m512 ly = _mm512_loadu_ps(bly + j), hy = _mm512_loadu_ps(bhy + j);
      const __m512 lz = _mm512_loadu_ps(blz + j), hz = _mm512_loadu_ps(bhz + j);
      const __m512 dx = _mm512_max_ps(vZero, _mm512_max_ps(_mm512_sub_ps(vAlx, hx), _mm512_sub_ps(lx, vAhx)));
      const __m512 dy = _mm512_max_ps(vZero, _mm512_max_ps(_mm512_sub_ps(vAly, hy), _mm512_sub_ps(ly, vAhy)));
      const __m512 dz = _mm512_max_ps(vZero, _mm512_max_ps(_mm512_sub_ps(vAlz, hz), _mm512_sub_ps(lz, vAhz)));
      const __m512 sMin = _mm512_fmadd_ps(dz, dz, _mm512_fmadd_ps(dy, dy, _mm512_mul_ps(dx, dx)));
      __mmask16 nearM = _mm512_cmp_ps_mask(sMin, vHi, _CMP_LE_OQ);
      if (!nearM) continue;
      const __m512 rdx = _mm512_sub_ps(vArx, _mm512_loadu_ps(brx + j));
      const __m512 rdy = _mm512_sub_ps(vAry, _mm512_loadu_ps(bry + j));
      const __m512 rdz = _mm512_sub_ps(vArz, _mm512_loadu_ps(brz + j));
      const __m512 sRep = _mm512_fmadd_ps(rdz, rdz, _mm512_fmadd_ps(rdy, rdy, _mm512_mul_ps(rdx, rdx)));
      const __mmask16 inM = nearM & _mm512_cmp_ps_mask(sRep, vLo, _CMP_LT_OQ);
      unsigned uNear = (unsigned)nearM;
      while (uNear) {
        const int lane = b2cCtz32(uNear);
        uNear &= (uNear - 1u);
        if (inM & (1u << lane)) {
          if (!onInside(j + (size_t)lane)) return false;
        } else {
          if (!onShell(j + (size_t)lane)) return false;
        }
      }
    }
  }
#elif defined(__AVX2__) && !defined(__CUDACC__)
  {
    const __m256 vAlx = _mm256_set1_ps(alx), vAly = _mm256_set1_ps(aly), vAlz = _mm256_set1_ps(alz);
    const __m256 vAhx = _mm256_set1_ps(ahx), vAhy = _mm256_set1_ps(ahy), vAhz = _mm256_set1_ps(ahz);
    const __m256 vArx = _mm256_set1_ps(arx), vAry = _mm256_set1_ps(ary), vArz = _mm256_set1_ps(arz);
    const __m256 vZero = _mm256_setzero_ps();
    const __m256 vLo = _mm256_set1_ps(E.envLo32), vHi = _mm256_set1_ps(E.envHi32);
    for (; j + 8 <= end; j += 8) {
      const __m256 lx = _mm256_loadu_ps(blx + j), hx = _mm256_loadu_ps(bhx + j);
      const __m256 ly = _mm256_loadu_ps(bly + j), hy = _mm256_loadu_ps(bhy + j);
      const __m256 lz = _mm256_loadu_ps(blz + j), hz = _mm256_loadu_ps(bhz + j);
      const __m256 dx = _mm256_max_ps(vZero, _mm256_max_ps(_mm256_sub_ps(vAlx, hx), _mm256_sub_ps(lx, vAhx)));
      const __m256 dy = _mm256_max_ps(vZero, _mm256_max_ps(_mm256_sub_ps(vAly, hy), _mm256_sub_ps(ly, vAhy)));
      const __m256 dz = _mm256_max_ps(vZero, _mm256_max_ps(_mm256_sub_ps(vAlz, hz), _mm256_sub_ps(lz, vAhz)));
#if defined(__FMA__)
      const __m256 sMin = _mm256_fmadd_ps(dz, dz, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dx, dx)));
#else
      const __m256 sMin = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)), _mm256_mul_ps(dz, dz));
#endif
      int nearM = _mm256_movemask_ps(_mm256_cmp_ps(sMin, vHi, _CMP_LE_OQ));
      if (!nearM) continue;
      const __m256 rdx = _mm256_sub_ps(vArx, _mm256_loadu_ps(brx + j));
      const __m256 rdy = _mm256_sub_ps(vAry, _mm256_loadu_ps(bry + j));
      const __m256 rdz = _mm256_sub_ps(vArz, _mm256_loadu_ps(brz + j));
#if defined(__FMA__)
      const __m256 sRep = _mm256_fmadd_ps(rdz, rdz, _mm256_fmadd_ps(rdy, rdy, _mm256_mul_ps(rdx, rdx)));
#else
      const __m256 sRep = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(rdx, rdx), _mm256_mul_ps(rdy, rdy)), _mm256_mul_ps(rdz, rdz));
#endif
      const int inM = nearM & _mm256_movemask_ps(_mm256_cmp_ps(sRep, vLo, _CMP_LT_OQ));
      unsigned uNear = (unsigned)nearM;
      while (uNear) {
        const int lane = b2cCtz32(uNear);
        uNear &= (uNear - 1u);
        if (inM & (1u << lane)) {
          if (!onInside(j + (size_t)lane)) return false;
        } else {
          if (!onShell(j + (size_t)lane)) return false;
        }
      }
    }
  }
#elif defined(__ARM_NEON) && defined(__aarch64__) && !defined(__CUDACC__)
  {
    const float32x4_t vAlx = vdupq_n_f32(alx), vAly = vdupq_n_f32(aly), vAlz = vdupq_n_f32(alz);
    const float32x4_t vAhx = vdupq_n_f32(ahx), vAhy = vdupq_n_f32(ahy), vAhz = vdupq_n_f32(ahz);
    const float32x4_t vArx = vdupq_n_f32(arx), vAry = vdupq_n_f32(ary), vArz = vdupq_n_f32(arz);
    const float32x4_t vZero = vdupq_n_f32(0.0f);
    const float32x4_t vLo = vdupq_n_f32(E.envLo32), vHi = vdupq_n_f32(E.envHi32);
    for (; j + 4 <= end; j += 4) {
      const float32x4_t lx = vld1q_f32(blx + j), hx = vld1q_f32(bhx + j);
      const float32x4_t ly = vld1q_f32(bly + j), hy = vld1q_f32(bhy + j);
      const float32x4_t lz = vld1q_f32(blz + j), hz = vld1q_f32(bhz + j);
      const float32x4_t dx = vmaxq_f32(vZero, vmaxq_f32(vsubq_f32(vAlx, hx), vsubq_f32(lx, vAhx)));
      const float32x4_t dy = vmaxq_f32(vZero, vmaxq_f32(vsubq_f32(vAly, hy), vsubq_f32(ly, vAhy)));
      const float32x4_t dz = vmaxq_f32(vZero, vmaxq_f32(vsubq_f32(vAlz, hz), vsubq_f32(lz, vAhz)));
      const float32x4_t sMin = vfmaq_f32(vfmaq_f32(vmulq_f32(dx, dx), dy, dy), dz, dz);
      const uint32x4_t nearV = vcleq_f32(sMin, vHi);
      if (vmaxvq_u32(nearV) == 0u) continue;
      const float32x4_t rdx = vsubq_f32(vArx, vld1q_f32(brx + j));
      const float32x4_t rdy = vsubq_f32(vAry, vld1q_f32(bry + j));
      const float32x4_t rdz = vsubq_f32(vArz, vld1q_f32(brz + j));
      const float32x4_t sRep = vfmaq_f32(vfmaq_f32(vmulq_f32(rdx, rdx), rdy, rdy), rdz, rdz);
      const uint32x4_t inV = vandq_u32(nearV, vcltq_f32(sRep, vLo));
      alignas(16) uint32_t nm[4], im[4];
      vst1q_u32(nm, nearV);
      vst1q_u32(im, inV);
      for (int q = 0; q < 4; ++q) {
        if (!nm[q]) continue;
        if (im[q]) {
          if (!onInside(j + (size_t)q)) return false;
        } else {
          if (!onShell(j + (size_t)q)) return false;
        }
      }
    }
  }
#endif
  for (; j < end; ++j) {
    const int cls = boxClassify32(alx, aly, alz, ahx, ahy, ahz, arx, ary, arz,
                                  blx[j], bly[j], blz[j], bhx[j], bhy[j], bhz[j], brx[j], bry[j], brz[j], E);
    if (cls < 0) continue;
    if (cls > 0) {
      if (!onInside(j)) return false;
    } else {
      if (!onShell(j)) return false;
    }
  }
  return true;
}

// Flat CSR spatial hash grid storing contiguous SoA boxes per cell for large complexes (>512 tokens with small cutoff).
struct TokenVoxelGrid {
  double origin[3] = {0.0, 0.0, 0.0};
  double invH = 0.0;
  double maxR = 0.0;
  bool valid = false;
  size_t mask = 0;
  std::vector<uint64_t> slotKey;
  std::vector<int> slotCell;   // -1 = empty, else cell index 0..numCells-1
  std::vector<int> cellStart;
  std::vector<int> cellEnd;
  std::vector<int> cellX, cellY, cellZ;
  std::vector<int> tokCellBuf, cellCntBuf, writePosBuf;
  SoaBoxes cellBoxes;          // tokens grouped contiguously by cell!

  static inline uint64_t packCell(int ix, int iy, int iz) noexcept {
    return ((uint64_t)(uint32_t)ix * 73856093ULL) ^
           ((uint64_t)(uint32_t)iy * 19349663ULL) ^
           ((uint64_t)(uint32_t)iz * 83492791ULL);
  }
  static inline uint64_t exactCellKey(int ix, int iy, int iz) noexcept {
    const uint64_t ux = (uint64_t)(uint32_t)(ix + (1 << 20)) & 0x1FFFFFULL;
    const uint64_t uy = (uint64_t)(uint32_t)(iy + (1 << 20)) & 0x1FFFFFULL;
    const uint64_t uz = (uint64_t)(uint32_t)(iz + (1 << 20)) & 0x1FFFFFULL;
    return (ux << 42) | (uy << 21) | uz;
  }

  void build(const SoaBoxes& src, const std::vector<BoxF64>& boxes64, double cutoff, bool isFp32 = false) {
    valid = false;
    const size_t M = src.size();
    // For M <= 512, direct L1-resident SIMD SoA AABB sweep is faster than probing 27 hash cells.
    if (M <= 512 || !(cutoff > 0.0) || !std::isfinite(cutoff)) return;
    double lo[3] = {INFINITY, INFINITY, INFINITY};
    double hi[3] = {-INFINITY, -INFINITY, -INFINITY};
    double mr = 0.0;
    for (size_t idx = 0; idx < M; ++idx) {
      const BoxF64& b = boxes64[(size_t)src.tok[idx]];
      for (int k = 0; k < 3; ++k) {
        if (b.mid[k] < lo[k]) lo[k] = b.mid[k];
        if (b.mid[k] > hi[k]) hi[k] = b.mid[k];
      }
      if (b.rad > mr) mr = b.rad;
    }
    maxR = mr;
    // Pocket queries compare FP32 dist32 (< 5 * 2^-24 relative rounding), so inflate cells accordingly.
    const double relPad = isFp32 ? 1e-5 : 1e-9;
    const double H = (cutoff + 2.0 * mr) * (1.0 + relPad) + 1e-6;
    if (!(H > 1e-6) || !std::isfinite(H)) return;
    double maxSpan = 0.0;
    for (int k = 0; k < 3; ++k) {
      const double span = hi[k] - lo[k];
      if (!std::isfinite(span) || !(span <= 500000.0 * H)) return;
      if (span > maxSpan) maxSpan = span;
      origin[k] = lo[k];
    }
    // If the entire complex fits within ~2.5 cells, direct SIMD sweep beats 27-cell hashing.
    if (maxSpan < 2.5 * H) return;
    invH = 1.0 / H;
    if (!std::isfinite(invH) || !(invH > 0.0)) return;

    size_t cap = 64;
    while (cap < M * 2 + 16) cap <<= 1;
    mask = cap - 1;
    slotKey.assign(cap, 0);
    slotCell.assign(cap, -1);

    tokCellBuf.resize(M);
    cellCntBuf.clear();
    cellX.clear(); cellY.clear(); cellZ.clear();
    for (size_t idx = 0; idx < M; ++idx) {
      const BoxF64& b = boxes64[(size_t)src.tok[idx]];
      const int ix = (int)std::floor((b.mid[0] - origin[0]) * invH);
      const int iy = (int)std::floor((b.mid[1] - origin[1]) * invH);
      const int iz = (int)std::floor((b.mid[2] - origin[2]) * invH);
      const uint64_t key = exactCellKey(ix, iy, iz);
      size_t s = (size_t)packCell(ix, iy, iz) & mask;
      while (slotCell[s] >= 0 && slotKey[s] != key) s = (s + 1) & mask;
      int cid = slotCell[s];
      if (cid < 0) {
        cid = (int)cellCntBuf.size();
        slotKey[s] = key;
        slotCell[s] = cid;
        cellCntBuf.push_back(0);
        cellX.push_back(ix); cellY.push_back(iy); cellZ.push_back(iz);
      }
      tokCellBuf[idx] = cid;
      ++cellCntBuf[(size_t)cid];
    }

    const size_t nCells = cellCntBuf.size();
    cellStart.resize(nCells);
    cellEnd.resize(nCells);
    writePosBuf.resize(nCells);
    int off = 0;
    for (size_t c = 0; c < nCells; ++c) {
      cellStart[c] = writePosBuf[c] = off;
      off += cellCntBuf[c];
      cellEnd[c] = off;
    }

    cellBoxes.lx.resize(M); cellBoxes.ly.resize(M); cellBoxes.lz.resize(M);
    cellBoxes.hx.resize(M); cellBoxes.hy.resize(M); cellBoxes.hz.resize(M);
    cellBoxes.rx.resize(M); cellBoxes.ry.resize(M); cellBoxes.rz.resize(M);
    cellBoxes.tok.resize(M); cellBoxes.aOff.resize(M); cellBoxes.aLen.resize(M); cellBoxes.aPad.resize(M); cellBoxes.res.resize(M);
    for (size_t idx = 0; idx < M; ++idx) {
      const size_t dst = (size_t)writePosBuf[(size_t)tokCellBuf[idx]]++;
      cellBoxes.lx[dst] = src.lx[idx]; cellBoxes.ly[dst] = src.ly[idx]; cellBoxes.lz[dst] = src.lz[idx];
      cellBoxes.hx[dst] = src.hx[idx]; cellBoxes.hy[dst] = src.hy[idx]; cellBoxes.hz[dst] = src.hz[idx];
      cellBoxes.rx[dst] = src.rx[idx]; cellBoxes.ry[dst] = src.ry[idx]; cellBoxes.rz[dst] = src.rz[idx];
      cellBoxes.tok[dst] = src.tok[idx]; cellBoxes.aOff[dst] = src.aOff[idx];
      cellBoxes.aLen[dst] = src.aLen[idx]; cellBoxes.aPad[dst] = src.aPad[idx]; cellBoxes.res[dst] = src.res[idx];
    }
    valid = true;
  }

  inline int findCell(int ix, int iy, int iz) const noexcept {
    const uint64_t key = exactCellKey(ix, iy, iz);
    size_t s = (size_t)packCell(ix, iy, iz) & mask;
    while (slotCell[s] >= 0) {
      if (slotKey[s] == key) return slotCell[s];
      s = (s + 1) & mask;
    }
    return -1;
  }

  // Visit every unordered pair (ia, jb) in cellBoxes within Chebyshev cell distance <= 1 exactly once,
  // probing only 13 forward neighbor cells per non-empty cell (instead of 27 probes per token).
  template <typename OnInside, typename OnShell>
  void forEachSelfPair(const std::vector<BoxF32>& tokBox32, const CutEnv& E,
                       OnInside&& onInside, OnShell&& onShell) const {
    static constexpr int kFwd[13][3] = {
        {0, 0, 1}, {0, 1, -1}, {0, 1, 0}, {0, 1, 1},
        {1, -1, -1}, {1, -1, 0}, {1, -1, 1}, {1, 0, -1}, {1, 0, 0}, {1, 0, 1},
        {1, 1, -1}, {1, 1, 0}, {1, 1, 1},
    };
    const size_t nCells = cellStart.size();
    for (size_t c = 0; c < nCells; ++c) {
      const size_t begA = (size_t)cellStart[c], endA = (size_t)cellEnd[c];
      for (size_t ia = begA; ia < endA; ++ia) {
        if (ia + 1 < endA) {
          const int a = cellBoxes.tok[ia];
          sweepSoaBoxes(tokBox32[(size_t)a], cellBoxes, ia + 1, endA, E,
                        [&](size_t jb) { return onInside(ia, jb); },
                        [&](size_t jb) { return onShell(ia, jb); });
        }
      }
      const int cx = cellX[c], cy = cellY[c], cz = cellZ[c];
      for (int d = 0; d < 13; ++d) {
        const int c2 = findCell(cx + kFwd[d][0], cy + kFwd[d][1], cz + kFwd[d][2]);
        if (c2 < 0) continue;
        const size_t begB = (size_t)cellStart[(size_t)c2], endB = (size_t)cellEnd[(size_t)c2];
        for (size_t ia = begA; ia < endA; ++ia) {
          const int a = cellBoxes.tok[ia];
          sweepSoaBoxes(tokBox32[(size_t)a], cellBoxes, begB, endB, E,
                        [&](size_t jb) { return onInside(ia, jb); },
                        [&](size_t jb) { return onShell(ia, jb); });
        }
      }
    }
  }

  template <typename OnInside, typename OnShell>
  bool queryBox(const BoxF32& q32, const BoxF64& q64, const CutEnv& E, OnInside&& onInside, OnShell&& onShell) const {
    if (q64.rad > maxR) {
      return sweepSoaBoxes(q32, cellBoxes, 0, cellBoxes.size(), E, onInside, onShell);
    }
    const double* mid = q64.mid;
    for (int k = 0; k < 3; ++k) {
      const double rel = (mid[k] - origin[k]) * invH;
      if (!std::isfinite(rel) || rel < -2.0 || rel > 500002.0) return true;
    }
    const int cx = (int)std::floor((mid[0] - origin[0]) * invH);
    const int cy = (int)std::floor((mid[1] - origin[1]) * invH);
    const int cz = (int)std::floor((mid[2] - origin[2]) * invH);
    for (int dx = -1; dx <= 1; ++dx) {
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dz = -1; dz <= 1; ++dz) {
          const int ix = cx + dx, iy = cy + dy, iz = cz + dz;
          const uint64_t key = exactCellKey(ix, iy, iz);
          size_t s = (size_t)packCell(ix, iy, iz) & mask;
          while (slotCell[s] >= 0) {
            if (slotKey[s] == key) {
              const int cid = slotCell[s];
              if (!sweepSoaBoxes(q32, cellBoxes, (size_t)cellStart[(size_t)cid], (size_t)cellEnd[(size_t)cid],
                                 E, onInside, onShell)) return false;
              break;
            }
            s = (s + 1) & mask;
          }
        }
      }
    }
    return true;
  }
};

struct SampleAccel {
  int n = 0;
  std::vector<char> tokFinite;
  std::vector<BoxF32> tokBox32;
  std::vector<BoxF64> tokBox64;
  std::vector<int> tokAtomOff;
  std::vector<int> tokAtomLen;
  std::vector<int> tokAtomPad;
  std::vector<float> atomX, atomY, atomZ;  // flat 8-padded SoA atoms for all finite tokens

  std::vector<int> allAsyms;
  std::vector<int> chainTokOff, chainTokList;
  std::vector<int> chainNeOff, chainNeList;
  std::vector<size_t> chainAtomCount;
  std::vector<char> chainAllFinite;
  std::vector<BoxF32> chainBox32;
  std::vector<BoxF64> chainBox64;
  std::vector<SoaBoxes> chainSoa;          // per-chain contiguous SoA AABBs (only populated for finite chains)

  int findChainIdx(int asym) const noexcept {
    auto it = std::lower_bound(allAsyms.begin(), allAsyms.end(), asym);
    return (it != allAsyms.end() && *it == asym) ? (int)(it - allAsyms.begin()) : -1;
  }

  void init(const std::vector<Token>& T) {
    n = (int)T.size();
    tokFinite.assign((size_t)n, 1);
    tokBox32.resize((size_t)n);
    tokBox64.resize((size_t)n);
    tokAtomOff.assign((size_t)n, 0);
    tokAtomLen.assign((size_t)n, 0);
    tokAtomPad.assign((size_t)n, 0);

    allAsyms.reserve((size_t)n);
    size_t totalAtoms = 0;
    for (int i = 0; i < n; ++i) {
      allAsyms.push_back(T[i].asym);
      totalAtoms += (T[i].atoms.size() + 7u) & ~7u;
    }
    std::sort(allAsyms.begin(), allAsyms.end());
    allAsyms.erase(std::unique(allAsyms.begin(), allAsyms.end()), allAsyms.end());

    const size_t C = allAsyms.size();
    std::vector<int> tokCi((size_t)n);
    std::vector<int> cCnt(C, 0), neCnt(C, 0);
    chainAtomCount.assign(C, 0);
    chainAllFinite.assign(C, 1);
    chainBox32.assign(C, BoxF32{});
    chainBox64.assign(C, BoxF64{});

    atomX.reserve(totalAtoms);
    atomY.reserve(totalAtoms);
    atomZ.reserve(totalAtoms);

    int lastAsym = 0, lastCi = -1;
    for (int i = 0; i < n; ++i) {
      const Token& t = T[i];
      int ci;
      if (lastCi >= 0 && t.asym == lastAsym) {
        ci = lastCi;
      } else {
        ci = findChainIdx(t.asym);
        lastAsym = t.asym;
        lastCi = ci;
      }
      tokCi[(size_t)i] = ci;
      ++cCnt[(size_t)ci];
      if (t.atoms.empty()) continue;
      ++neCnt[(size_t)ci];
      chainAtomCount[(size_t)ci] += t.atoms.size();

      const size_t aStart = atomX.size();
      float lx = INFINITY, ly = INFINITY, lz = INFINITY;
      float hx = -INFINITY, hy = -INFINITY, hz = -INFINITY;
      bool fin = true;
      for (const auto& a : t.atoms) {
        const float x = a[0], y = a[1], z = a[2];
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
          fin = false;
          break;
        }
        if (x < lx) lx = x;
        if (x > hx) hx = x;
        if (y < ly) ly = y;
        if (y > hy) hy = y;
        if (z < lz) lz = z;
        if (z > hz) hz = z;
        atomX.push_back(x);
        atomY.push_back(y);
        atomZ.push_back(z);
      }
      tokFinite[(size_t)i] = fin ? 1 : 0;
      if (!fin) {
        atomX.resize(aStart);
        atomY.resize(aStart);
        atomZ.resize(aStart);
        chainAllFinite[(size_t)ci] = 0;
        continue;
      }
      const int len = (int)t.atoms.size();
      const int pad = (len + 7) & ~7;
      const float lastX = atomX.back(), lastY = atomY.back(), lastZ = atomZ.back();
      for (int p = len; p < pad; ++p) {
        atomX.push_back(lastX);
        atomY.push_back(lastY);
        atomZ.push_back(lastZ);
      }
      tokAtomOff[(size_t)i] = (int)aStart;
      tokAtomLen[(size_t)i] = len;
      tokAtomPad[(size_t)i] = pad;

      BoxF32 b32;
      b32.lo[0] = lx; b32.lo[1] = ly; b32.lo[2] = lz;
      b32.hi[0] = hx; b32.hi[1] = hy; b32.hi[2] = hz;
      const float midX = 0.5f * lx + 0.5f * hx;
      const float midY = 0.5f * ly + 0.5f * hy;
      const float midZ = 0.5f * lz + 0.5f * hz;
      size_t bestA = aStart;
      float bestD2 = INFINITY;
      for (size_t ak = aStart; ak < aStart + (size_t)len; ++ak) {
        const float dx = atomX[ak] - midX, dy = atomY[ak] - midY, dz = atomZ[ak] - midZ;
        const float d2 = dx * dx + dy * dy + dz * dz;
        if (d2 < bestD2) { bestD2 = d2; bestA = ak; }
      }
      b32.rep[0] = atomX[bestA]; b32.rep[1] = atomY[bestA]; b32.rep[2] = atomZ[bestA];
      tokBox32[(size_t)i] = b32;

      BoxF64 b64;
      b64.lo[0] = (double)lx; b64.lo[1] = (double)ly; b64.lo[2] = (double)lz;
      b64.hi[0] = (double)hx; b64.hi[1] = (double)hy; b64.hi[2] = (double)hz;
      double rad = 0.0;
      for (int k = 0; k < 3; ++k) {
        b64.mid[k] = 0.5 * (b64.lo[k] + b64.hi[k]);
        const double r = std::max(b64.hi[k] - b64.mid[k], b64.mid[k] - b64.lo[k]);
        if (r > rad) rad = r;
      }
      b64.rad = rad;
      tokBox64[(size_t)i] = b64;

      BoxF32& cb32 = chainBox32[(size_t)ci];
      BoxF64& cb64 = chainBox64[(size_t)ci];
      for (int k = 0; k < 3; ++k) {
        if (b32.lo[k] < cb32.lo[k]) cb32.lo[k] = b32.lo[k];
        if (b32.hi[k] > cb32.hi[k]) cb32.hi[k] = b32.hi[k];
        if (b64.lo[k] < cb64.lo[k]) cb64.lo[k] = b64.lo[k];
        if (b64.hi[k] > cb64.hi[k]) cb64.hi[k] = b64.hi[k];
      }
    }

    chainTokOff.resize(C + 1, 0);
    chainNeOff.resize(C + 1, 0);
    for (size_t c = 0; c < C; ++c) {
      chainTokOff[c + 1] = chainTokOff[c] + cCnt[c];
      chainNeOff[c + 1] = chainNeOff[c] + neCnt[c];
    }
    chainTokList.resize((size_t)chainTokOff[C]);
    chainNeList.resize((size_t)chainNeOff[C]);
    std::vector<int> wTok(chainTokOff.begin(), chainTokOff.begin() + (ptrdiff_t)C);
    std::vector<int> wNe(chainNeOff.begin(), chainNeOff.begin() + (ptrdiff_t)C);
    chainSoa.resize(C);
    for (size_t c = 0; c < C; ++c) {
      if (chainAllFinite[c] && neCnt[c] > 0) chainSoa[c].reserve((size_t)neCnt[c]);
    }
    for (int i = 0; i < n; ++i) {
      const size_t ci = (size_t)tokCi[(size_t)i];
      chainTokList[(size_t)wTok[ci]++] = i;
      if (!T[i].atoms.empty()) {
        chainNeList[(size_t)wNe[ci]++] = i;
        if (chainAllFinite[ci]) {
          chainSoa[ci].push(tokBox32[(size_t)i], i, tokAtomOff[(size_t)i], tokAtomLen[(size_t)i], tokAtomPad[(size_t)i], T[i].res);
        }
      }
    }
  }
};

}  // namespace detail

// The conditioning for one (cropped) example. Throws where Boltz raises.
inline Conditioning sample(const std::vector<Token>& T, const Options& o, const Rng& r) {
  if (!std::isfinite(o.pocketProp) || o.pocketProp < 0.0 || o.pocketProp > 1.0)
    throw std::invalid_argument("b2contact::sample: pocketProp must be in [0, 1]");
  if (!std::isfinite(o.contactProp) || o.contactProp < 0.0 || o.contactProp >= 1.0)
    throw std::invalid_argument("b2contact::sample: contactProp must be in [0, 1)");
  if (!std::isfinite(o.cutoffMin) || !std::isfinite(o.cutoffMax) || o.cutoffMin <= 0.0 || o.cutoffMax < o.cutoffMin)
    throw std::invalid_argument("b2contact::sample: invalid cutoff range");
  if (!std::isfinite(o.geometricP) || o.geometricP < 0.0 || o.geometricP > 1.0)
    throw std::invalid_argument("b2contact::sample: geometricP must be in [0, 1]");

  const int n = (int)T.size();
  Conditioning C;
  C.n = n;
  bool any = false;
  auto ensureBuffers = [&] {
    if (C.cls.empty() && n > 0) {
      C.cls.assign((size_t)n * n, (int)UNSELECTED);
      C.thr.assign((size_t)n * n, 0.0f);
    }
  };

  detail::SampleAccel acc;
  bool accReady = false;
  auto getAcc = [&]() -> const detail::SampleAccel& {
    if (!accReady) {
      acc.init(T);
      accReady = true;
    }
    return acc;
  };

  auto sampleD = [&] { return o.cutoffMin * std::pow(o.cutoffMax / o.cutoffMin, r.random()); };

  if (o.pocketProp > 0) {
    std::vector<int> binders;
    bool bindersReady = false;
    detail::TokenVoxelGrid pGrid;
    while (r.random() < o.pocketProp) {
      if (!bindersReady) {
        binders = uniqueAsym(T, NONPOLYMER);
        if (binders.empty() && !o.onlyLigandBinderPocket) binders = uniqueAsym(T);
        bindersReady = true;
      }
      if (binders.empty()) break;
      const int pocketAsym = binders[r.pick((int)binders.size())];
      binders.erase(std::find(binders.begin(), binders.end(), pocketAsym));
      const double cutoff = sampleD();
      const auto E = detail::CutEnv::make(cutoff);
      const auto& A = getAcc();
      const int bci = A.findChainIdx(pocketAsym);
      const bool bxEmpty = (bci < 0 || A.chainAtomCount[(size_t)bci] == 0);
      const bool bxFinite = (!bxEmpty && A.chainAllFinite[(size_t)bci]);

      std::vector<std::array<float, 3>> bxFallback;
      if (!bxEmpty && !bxFinite) bxFallback = chainAtoms(T, pocketAsym);

      if (bxFinite) pGrid.build(A.chainSoa[(size_t)bci], A.tokBox64, cutoff, true);

      std::vector<int> pocketIdx;
      pocketIdx.reserve((size_t)n);
      for (int i = 0; i < n; ++i) {
        const Token& t = T[i];
        if (t.mol == NONPOLYMER || t.asym == pocketAsym || !t.resolved) continue;
        if (t.atoms.empty() || bxEmpty)
          throw std::runtime_error("zero-size array to reduction operation minimum which has no identity");

        if (bxFinite && A.tokFinite[(size_t)i]) {
          if (!detail::boxWithin32(A.tokBox32[(size_t)i], A.chainBox32[(size_t)bci], E)) continue;
          const int offA = A.tokAtomOff[(size_t)i], lenA = A.tokAtomLen[(size_t)i], padA = A.tokAtomPad[(size_t)i];
          bool hit = false;
          if (pGrid.valid) {
            const auto& cb = pGrid.cellBoxes;
            pGrid.queryBox(
                A.tokBox32[(size_t)i], A.tokBox64[(size_t)i], E,
                [&](size_t) { hit = true; return false; },
                [&](size_t j) {
                  if (detail::within32FiniteSoA(A.atomX.data(), A.atomY.data(), A.atomZ.data(),
                                                offA, lenA, padA, cb.aOff[j], cb.aLen[j], cb.aPad[j], E)) {
                    hit = true;
                    return false;
                  }
                  return true;
                });
          } else {
            const auto& bSoa = A.chainSoa[(size_t)bci];
            detail::sweepSoaBoxes(
                A.tokBox32[(size_t)i], bSoa, 0, bSoa.size(), E,
                [&](size_t) { hit = true; return false; },
                [&](size_t j) {
                  if (detail::within32FiniteSoA(A.atomX.data(), A.atomY.data(), A.atomZ.data(),
                                                offA, lenA, padA, bSoa.aOff[j], bSoa.aLen[j], bSoa.aPad[j], E)) {
                    hit = true;
                    return false;
                  }
                  return true;
                });
          }
          if (hit) pocketIdx.push_back(i);
        } else {
          if (bxFallback.empty()) bxFallback = chainAtoms(T, pocketAsym);
          float m = INFINITY;
          bool hasNan = false;
          for (const auto& a : t.atoms) {
            for (const auto& b : bxFallback) {
              const float d = dist32(a, b);
              if (std::isnan(d)) { hasNan = true; break; }
              if (d < m) m = d;
            }
            if (hasNan) break;
          }
          if (!hasNan && (double)m < cutoff) pocketIdx.push_back(i);
        }
      }
      const int count = (int)pocketIdx.size();
      if (!count) continue;

      if (o.geometricP > 0) {    // select_subset_from_mask
        const long g = r.geometric(o.geometricP);
        if (g < 1) throw std::invalid_argument("b2contact::sample: geometric draw must be >= 1");
        const int k = (g >= (long)count - 1) ? count : (int)(g + 1);
        const std::vector<int> pickd = r.sample(count, k);
        std::vector<int> subIdx;
        subIdx.reserve(pickd.size());
        for (int s : pickd) subIdx.push_back(pocketIdx[(size_t)s]);
        std::sort(subIdx.begin(), subIdx.end());
        pocketIdx = std::move(subIdx);
      }

      if (!pocketIdx.empty() && bci >= 0) {
        const int bBeg = A.chainTokOff[(size_t)bci], bEnd = A.chainTokOff[(size_t)bci + 1];
        if (bBeg < bEnd) {
          ensureBuffers();
          const float fcut = (float)cutoff;
          for (int bi = bBeg; bi < bEnd; ++bi) {
            const int i = A.chainTokList[(size_t)bi];
            const size_t row = (size_t)i * (size_t)n;
            for (int j : pocketIdx) {
              C.cls[row + (size_t)j] = BINDER_POCKET;
              C.thr[row + (size_t)j] = fcut;
              any = true;
            }
          }
          for (int i : pocketIdx) {
            const size_t row = (size_t)i * (size_t)n;
            for (int bi = bBeg; bi < bEnd; ++bi) {
              const int j = A.chainTokList[(size_t)bi];
              C.cls[row + (size_t)j] = POCKET_BINDER;
              C.thr[row + (size_t)j] = fcut;
              any = true;
            }
          }
        }
      }
    }
  }

  auto setContact = [&](int a, int b) {
    ensureBuffers();
    C.cls[(size_t)a * n + b] = CONTACT;
    C.cls[(size_t)b * n + a] = CONTACT;
    any = true;
  };

  if (o.contactProp > 0) {
    std::vector<int> chainsCache;
    bool chainsReady = false;
    detail::TokenVoxelGrid grid;
    std::vector<int> rowCnt;

    while (r.random() < o.contactProp) {
      const double cutoff = sampleD();
      const auto E = detail::CutEnv::make(cutoff);
      if (!chainsReady) {
        chainsCache = o.onlyPPContact ? uniqueAsym(T, PROTEIN) : uniqueAsym(T);
        chainsReady = true;
      }
      const std::vector<int>& chains = chainsCache;
      const auto& A = getAcc();

      if (chains.size() > 1) {
        const int chain = chains[r.pick((int)chains.size())];
        const int ci = A.findChainIdx(chain);
        const bool cxEmpty = (ci < 0 || A.chainAtomCount[(size_t)ci] == 0);
        const bool cxFinite = (!cxEmpty && A.chainAllFinite[(size_t)ci]);

        std::vector<std::array<float, 3>> cxFallback;
        bool gridBuilt = false;

        std::vector<int> others;
        for (int other : chains) {
          if (other == chain) continue;
          const int oi = A.findChainIdx(other);
          if (oi < 0 || A.chainNeOff[(size_t)oi] == A.chainNeOff[(size_t)oi + 1]) continue;
          if (cxEmpty)
            throw std::runtime_error("zero-size array to reduction operation minimum which has no identity");

          if (cxFinite && A.chainAllFinite[(size_t)oi]) {
            if (!detail::boxWithin64(A.chainBox64[(size_t)ci], A.chainBox64[(size_t)oi], E)) continue;
            if (!gridBuilt) {
              grid.build(A.chainSoa[(size_t)ci], A.tokBox64, cutoff);
              gridBuilt = true;
            }
            bool touches = false;
            const auto& oSoa = A.chainSoa[(size_t)oi];
            const size_t oLen = oSoa.size();
            if (grid.valid) {
              const auto& cb = grid.cellBoxes;
              for (size_t jb = 0; jb < oLen && !touches; ++jb) {
                const int b = oSoa.tok[jb];
                if (!detail::boxWithin64(A.chainBox64[(size_t)ci], A.tokBox64[(size_t)b], E)) continue;
                const int offB = oSoa.aOff[jb], lenB = oSoa.aLen[jb], padB = oSoa.aPad[jb];
                grid.queryBox(
                    A.tokBox32[(size_t)b], A.tokBox64[(size_t)b], E,
                    [&](size_t) { touches = true; return false; },
                    [&](size_t ia) {
                      if (detail::within64FiniteSoA(A.atomX.data(), A.atomY.data(), A.atomZ.data(),
                                                    cb.aOff[ia], cb.aLen[ia], cb.aPad[ia], offB, lenB, padB, E)) {
                        touches = true;
                        return false;
                      }
                      return true;
                    });
              }
            } else {
              const auto& cSoa = A.chainSoa[(size_t)ci];
              const bool oSmaller = oLen <= cSoa.size();
              const auto& outerS = oSmaller ? oSoa : cSoa;
              const auto& innerS = oSmaller ? cSoa : oSoa;
              const detail::BoxF64& innerBox = oSmaller ? A.chainBox64[(size_t)ci] : A.chainBox64[(size_t)oi];
              for (size_t jo = 0; jo < outerS.size() && !touches; ++jo) {
                const int u = outerS.tok[jo];
                if (!detail::boxWithin64(innerBox, A.tokBox64[(size_t)u], E)) continue;
                const int offU = outerS.aOff[jo], lenU = outerS.aLen[jo], padU = outerS.aPad[jo];
                detail::sweepSoaBoxes(
                    A.tokBox32[(size_t)u], innerS, 0, innerS.size(), E,
                    [&](size_t) { touches = true; return false; },
                    [&](size_t ji) {
                      if (detail::within64FiniteSoA(A.atomX.data(), A.atomY.data(), A.atomZ.data(),
                                                    offU, lenU, padU, innerS.aOff[ji], innerS.aLen[ji], innerS.aPad[ji], E)) {
                        touches = true;
                        return false;
                      }
                      return true;
                    });
              }
            }
            if (touches) others.push_back(other);
          } else {
            if (cxFallback.empty()) cxFallback = chainAtoms(T, chain);
            const int oBeg = A.chainNeOff[(size_t)oi], oEnd = A.chainNeOff[(size_t)oi + 1];
            for (int ob = oBeg; ob < oEnd; ++ob) {
              if (within64(cxFallback, T[(size_t)A.chainNeList[(size_t)ob]].atoms, cutoff)) {
                others.push_back(other);
                break;
              }
            }
          }
        }
        if (others.empty()) continue;

        const int other = others[r.pick((int)others.size())];
        const int oi = A.findChainIdx(other);
        if (cxFinite && oi >= 0 && A.chainAllFinite[(size_t)oi]) {
          const auto& cSoa = A.chainSoa[(size_t)ci];
          const auto& oSoa = A.chainSoa[(size_t)oi];
          const size_t cLen = cSoa.size();
          rowCnt.assign(cLen, 0);
          grid.build(oSoa, A.tokBox64, cutoff);
          int totalPairs = 0;
          if (grid.valid) {
            const auto& cb = grid.cellBoxes;
            for (size_t ia = 0; ia < cLen; ++ia) {
              const int a = cSoa.tok[ia];
              if (!detail::boxWithin64(A.tokBox64[(size_t)a], A.chainBox64[(size_t)oi], E)) continue;
              const int offA = cSoa.aOff[ia], lenA = cSoa.aLen[ia], padA = cSoa.aPad[ia];
              int cnt = 0;
              grid.queryBox(
                  A.tokBox32[(size_t)a], A.tokBox64[(size_t)a], E,
                  [&](size_t) { ++cnt; return true; },
                  [&](size_t jb) {
                    if (detail::within64FiniteSoA(A.atomX.data(), A.atomY.data(), A.atomZ.data(),
                                                  offA, lenA, padA, cb.aOff[jb], cb.aLen[jb], cb.aPad[jb], E)) ++cnt;
                    return true;
                  });
              rowCnt[ia] = cnt;
              totalPairs += cnt;
            }
          } else {
            for (size_t ia = 0; ia < cLen; ++ia) {
              const int a = cSoa.tok[ia];
              if (!detail::boxWithin64(A.tokBox64[(size_t)a], A.chainBox64[(size_t)oi], E)) continue;
              const int offA = cSoa.aOff[ia], lenA = cSoa.aLen[ia], padA = cSoa.aPad[ia];
              int cnt = 0;
              detail::sweepSoaBoxes(
                  A.tokBox32[(size_t)a], oSoa, 0, oSoa.size(), E,
                  [&](size_t) { ++cnt; return true; },
                  [&](size_t jb) {
                    if (detail::within64FiniteSoA(A.atomX.data(), A.atomY.data(), A.atomZ.data(),
                                                  offA, lenA, padA, oSoa.aOff[jb], oSoa.aLen[jb], oSoa.aPad[jb], E)) ++cnt;
                    return true;
                  });
              rowCnt[ia] = cnt;
              totalPairs += cnt;
            }
          }
          if (totalPairs <= 0) throw std::runtime_error("assert len(pairs) > 0");
          int rem = r.pick(totalPairs);
          size_t pickIa = 0;
          while (pickIa < cLen && rem >= rowCnt[pickIa]) { rem -= rowCnt[pickIa]; ++pickIa; }
          const int aStar = cSoa.tok[pickIa];
          const int offA = cSoa.aOff[pickIa], lenA = cSoa.aLen[pickIa], padA = cSoa.aPad[pickIa];
          int bStar = -1;
          // oSoa is in strictly ascending token order, so the rem-th hit is exact without sorting!
          detail::sweepSoaBoxes(
              A.tokBox32[(size_t)aStar], oSoa, 0, oSoa.size(), E,
              [&](size_t jb) {
                if (rem == 0) { bStar = oSoa.tok[jb]; return false; }
                --rem;
                return true;
              },
              [&](size_t jb) {
                if (detail::within64FiniteSoA(A.atomX.data(), A.atomY.data(), A.atomZ.data(),
                                              offA, lenA, padA, oSoa.aOff[jb], oSoa.aLen[jb], oSoa.aPad[jb], E)) {
                  if (rem == 0) { bStar = oSoa.tok[jb]; return false; }
                  --rem;
                }
                return true;
              });
          setContact(aStar, bStar);
        } else if (ci >= 0 && oi >= 0) {
          std::vector<std::pair<int, int>> pairs;
          const int cBeg = A.chainNeOff[(size_t)ci], cEnd = A.chainNeOff[(size_t)ci + 1];
          const int oBeg = A.chainNeOff[(size_t)oi], oEnd = A.chainNeOff[(size_t)oi + 1];
          for (int ia = cBeg; ia < cEnd; ++ia) {
            const int a = A.chainNeList[(size_t)ia];
            for (int ib = oBeg; ib < oEnd; ++ib) {
              const int b = A.chainNeList[(size_t)ib];
              if (within64(T[(size_t)a].atoms, T[(size_t)b].atoms, cutoff)) pairs.push_back({a, b});
            }
          }
          if (pairs.empty()) throw std::runtime_error("assert len(pairs) > 0");
          const auto p = pairs[r.pick((int)pairs.size())];
          setContact(p.first, p.second);
        } else {
          throw std::runtime_error("assert len(pairs) > 0");
        }
      } else if (!o.onlyPPContact) {
        bool allFin = true;
        detail::SoaBoxes allSoaBuf;
        const detail::SoaBoxes* allSoaPtr = nullptr;
        if (A.allAsyms.size() == 1 && A.chainAllFinite[0]) {
          allSoaPtr = &A.chainSoa[0];
        } else {
          allSoaBuf.reserve((size_t)n);
          for (int i = 0; i < n; ++i) {
            if (T[i].atoms.empty()) continue;
            if (!A.tokFinite[(size_t)i]) { allFin = false; break; }
            allSoaBuf.push(A.tokBox32[(size_t)i], i, A.tokAtomOff[(size_t)i], A.tokAtomLen[(size_t)i], A.tokAtomPad[(size_t)i], T[i].res);
          }
          allSoaPtr = &allSoaBuf;
        }
        if (allFin) {
          const detail::SoaBoxes& allSoa = *allSoaPtr;
          const size_t M = allSoa.size();
          rowCnt.assign((size_t)n, 0);
          grid.build(allSoa, A.tokBox64, cutoff);
          int totalPairs = 0;
          if (grid.valid) {
            const auto& cb = grid.cellBoxes;
            grid.forEachSelfPair(
                A.tokBox32, E,
                [&](size_t ia, size_t jb) {
                  if (std::llabs((long long)cb.res[ia] - (long long)cb.res[jb]) > 8) {
                    ++rowCnt[(size_t)cb.tok[ia]]; ++rowCnt[(size_t)cb.tok[jb]]; totalPairs += 2;
                  }
                  return true;
                },
                [&](size_t ia, size_t jb) {
                  if (std::llabs((long long)cb.res[ia] - (long long)cb.res[jb]) > 8 &&
                      detail::within64FiniteSoA(A.atomX.data(), A.atomY.data(), A.atomZ.data(),
                                                cb.aOff[ia], cb.aLen[ia], cb.aPad[ia],
                                                cb.aOff[jb], cb.aLen[jb], cb.aPad[jb], E)) {
                    ++rowCnt[(size_t)cb.tok[ia]]; ++rowCnt[(size_t)cb.tok[jb]]; totalPairs += 2;
                  }
                  return true;
                });
          } else {
            for (size_t ia = 0; ia < M; ++ia) {
              const int a = allSoa.tok[ia], resA = allSoa.res[ia];
              const int offA = allSoa.aOff[ia], lenA = allSoa.aLen[ia], padA = allSoa.aPad[ia];
              detail::sweepSoaBoxes(
                  A.tokBox32[(size_t)a], allSoa, ia + 1, M, E,
                  [&](size_t jb) {
                    if (std::llabs((long long)resA - (long long)allSoa.res[jb]) > 8) {
                      ++rowCnt[(size_t)a]; ++rowCnt[(size_t)allSoa.tok[jb]]; totalPairs += 2;
                    }
                    return true;
                  },
                  [&](size_t jb) {
                    if (std::llabs((long long)resA - (long long)allSoa.res[jb]) > 8 &&
                        detail::within64FiniteSoA(A.atomX.data(), A.atomY.data(), A.atomZ.data(),
                                                  offA, lenA, padA, allSoa.aOff[jb], allSoa.aLen[jb], allSoa.aPad[jb], E)) {
                      ++rowCnt[(size_t)a]; ++rowCnt[(size_t)allSoa.tok[jb]]; totalPairs += 2;
                    }
                    return true;
                  });
            }
          }
          if (totalPairs > 0) {
            int rem = r.pick(totalPairs);
            int aStar = 0;
            while (aStar < n && rem >= rowCnt[(size_t)aStar]) { rem -= rowCnt[(size_t)aStar]; ++aStar; }
            const int resA = T[(size_t)aStar].res;
            const int offA = A.tokAtomOff[(size_t)aStar], lenA = A.tokAtomLen[(size_t)aStar], padA = A.tokAtomPad[(size_t)aStar];
            int bStar = -1;
            // allSoa is in strictly ascending token order, so the rem-th hit is exact without sorting!
            detail::sweepSoaBoxes(
                A.tokBox32[(size_t)aStar], allSoa, 0, M, E,
                [&](size_t jb) {
                  if (std::llabs((long long)resA - (long long)allSoa.res[jb]) > 8) {
                    if (rem == 0) { bStar = allSoa.tok[jb]; return false; }
                    --rem;
                  }
                  return true;
                },
                [&](size_t jb) {
                  if (std::llabs((long long)resA - (long long)allSoa.res[jb]) > 8 &&
                      detail::within64FiniteSoA(A.atomX.data(), A.atomY.data(), A.atomZ.data(),
                                                offA, lenA, padA, allSoa.aOff[jb], allSoa.aLen[jb], allSoa.aPad[jb], E)) {
                    if (rem == 0) { bStar = allSoa.tok[jb]; return false; }
                    --rem;
                  }
                  return true;
                });
            setContact(aStar, bStar);
          }
        } else {
          std::vector<int> nonEmptyToks;
          nonEmptyToks.reserve((size_t)n);
          for (int i = 0; i < n; ++i) if (!T[i].atoms.empty()) nonEmptyToks.push_back(i);
          std::vector<std::pair<int, int>> pairs;
          for (int a : nonEmptyToks) {
            for (int b : nonEmptyToks) {
              if (std::llabs((long long)T[a].res - (long long)T[b].res) <= 8) continue;
              if (within64(T[a].atoms, T[b].atoms, cutoff)) pairs.push_back({a, b});
            }
          }
          if (!pairs.empty()) {
            const auto p = pairs[r.pick((int)pairs.size())];
            setContact(p.first, p.second);
          }
        }
      }
    }
  }

  if (!any) {
    C.cls.assign((size_t)n * n, (int)UNSPECIFIED);
    C.thr.assign((size_t)n * n, 0.0f);
  }
  return C;
}

}  // namespace b2contact
