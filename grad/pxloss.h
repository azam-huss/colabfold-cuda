// Protenix's own where its losses are not OpenFold3's: the bond loss over the structure's covalent ligand-polymer
// bonds, and the PAE loss over its token frames.
//
// The bonds: make_of3_example.py's bonds.txt, one line a bond, `chain residue name chain residue name` in the truth
// file's keys (the job's chain, residueIndex and the atom's own name) - the entry's struct_conn covalent bonds
// (covale*, disulf, modres; no metalc) between a ligand that is not an ion and a polymer, the asymmetric ones gone
// (protenix/data/utils.py get_ligand_polymer_bond_mask, filter.py remove_asymmetric_polymer_ligand_bonds). Resolved
// to atom slots of the featurised layout; a bond that names no slot refuses. Optional "#perm " lines in the same
// keys constrain symmetry only. Older readers skip them, and ordinary rows still serve both purposes.
//
// The loss (protenix/model/loss.py BondLoss.sparse_forward): per sample the mean, over the bonds whose two atoms are
// resolved, of (|x_i - x_j| - |x^_i - x^_j|)^2, weighted by the noise level's (t^2 + sd^2) / (t sd)^2; no bond, 0.
// ProtenixLoss weighs it alpha_diffusion * alpha_bond (4 x 1 in its fine-tuning stages 1 and 2) and means the samples.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#ifdef __linux__
#include <sched.h>
#endif
#if (defined(__SSE2__) || defined(__AVX2__) || defined(__AVX512F__)) && !defined(__CUDACC__)
#include <immintrin.h>
#elif defined(__ARM_NEON) && defined(__aarch64__) && !defined(__CUDACC__)
#include <arm_neon.h>
#endif
#include "of3loss.h"

namespace px {

using Bonds = std::vector<std::array<int, 2>>;   // (atom slot, atom slot): token * dense + slot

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

struct AtomSlotEntry {
  int asym = 0;
  int ri = 0;
  uint32_t nm = 0;
  int len = -1;  // -1 = empty
  int slot = -1;
};

static inline uint64_t hashAtomKey(int asym, int ri, uint32_t nm, int len) noexcept {
  uint64_t h = (uint64_t)(uint32_t)asym * 0x9e3779b97f4a7c15ull;
  h ^= (uint64_t)(uint32_t)ri * 0xbf58476d1ce4e5b9ull;
  h ^= ((uint64_t)nm | ((uint64_t)(uint32_t)len << 32)) * 0x94d049bb133111ebull;
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ull;
  h ^= h >> 27;
  return h;
}

// Sentinel-free open-addressed int -> non-negative int map: ((uint32_t)key << 32) | (uint32_t)(val + 1), 0 = empty.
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

struct Of3FrameBasis {
  double e1[3], e2[3], e3[3], o[3];

  static inline Of3FrameBasis make(const std::vector<double>& x, const std::array<int, 3>& f) noexcept {
    Of3FrameBasis B{};
    double w1[3], w2[3], n1 = of3::EPS, n2 = of3::EPS;
    for (int p = 0; p < 3; ++p) {
      B.o[p] = x[(size_t)f[1] * 3 + (size_t)p];
      w1[p] = x[(size_t)f[0] * 3 + (size_t)p] - B.o[p];
      w2[p] = x[(size_t)f[2] * 3 + (size_t)p] - B.o[p];
      n1 += w1[p] * w1[p];
      n2 += w2[p] * w2[p];
    }
    n1 = std::sqrt(n1);
    n2 = std::sqrt(n2);
    double a = of3::EPS, b = of3::EPS;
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

// IEEE-754 hardware sqrt for s >= 0 (or +Inf / NaN), bypassing -fmath-errno's branch in g++ -O3.
static inline double sqrtNonNeg(double s) noexcept {
#if defined(__SSE2__) && !defined(__CUDACC__)
  return _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(s)));
#elif defined(__ARM_NEON) && defined(__aarch64__) && !defined(__CUDACC__)
  return vgetq_lane_f64(vsqrtq_f64(vdupq_n_f64(s)), 0);
#else
  return std::sqrt(s);
#endif
}

inline int availCpus() {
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

// 106-bit double-double tables for Ziv-certified 0-ULP SIMD exp(double).
// Pre-rounding approximation error is < 8e-4 ULP (AVX-512 deg-8, N=16) and < 2e-5 ULP (AVX2/NEON deg-6, N=128);
// any lane within the Ziv rounding margin (0.015 ULP on glibc <= 0.502 ULP; 0.04 ULP on Apple <= 0.515 ULP) or
// outside [-708, 709] falls back directly to std::exp, guaranteeing 0-ULP identity with platform libm.
#if (defined(__GLIBC__) || defined(__APPLE__)) && \
    (defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__)) || (defined(__ARM_NEON) && defined(__aarch64__))) && \
    !defined(__CUDACC__)
template <int N>
struct alignas(64) ZivExpTable {
  double hi[N];
  double lo[N];
  double hl[N][2];
  ZivExpTable() {
    auto twoSum = [](double a, double b, double& s, double& e) {
      s = a + b;
      const double v = s - a;
      e = (a - (s - v)) + (b - v);
    };
    auto twoProd = [](double a, double b, double& p, double& e) {
      p = a * b;
      e = std::fma(a, b, -p);
    };
    auto ddAdd = [&](double a0, double a1, double b0, double b1, double& r0, double& r1) {
      double s, e;
      twoSum(a0, b0, s, e);
      e += a1 + b1;
      twoSum(s, e, r0, r1);
    };
    auto ddMul = [&](double a0, double a1, double b0, double b1, double& r0, double& r1) {
      double p, e;
      twoProd(a0, b0, p, e);
      e += a0 * b1 + a1 * b0;
      twoSum(p, e, r0, r1);
    };
    // ln(2) = ln2_hi + ln2_lo exact to 106 bits
    const double x0 = 0x1.62e42fefa39efp-1 / (double)N;
    const double x1 = 0x1.abc9e3b39803fp-56 / (double)N;
    double s0 = 1.0, s1 = 0.0, t0 = 1.0, t1 = 0.0;
    for (int k = 1; k <= 18; ++k) {
      ddMul(t0, t1, x0, x1, t0, t1);
      const double q0 = t0 / (double)k;
      double p0, p1, rem0, rem1;
      twoProd(q0, (double)k, p0, p1);
      ddAdd(t0, t1, -p0, -p1, rem0, rem1);
      twoSum(q0, (rem0 + rem1) / (double)k, t0, t1);
      ddAdd(s0, s1, t0, t1, s0, s1);
    }
    hi[0] = 1.0; lo[0] = 0.0; hl[0][0] = 1.0; hl[0][1] = 0.0;
    for (int j = 1; j < N; ++j) {
      ddMul(hi[j - 1], lo[j - 1], s0, s1, hi[j], lo[j]);
      hl[j][0] = hi[j]; hl[j][1] = lo[j];
    }
  }
};

#if defined(__AVX512F__)
inline const ZivExpTable<16>& zivExpTable16() {
  static const ZivExpTable<16> tbl;
  return tbl;
}
static inline __m512d load8d(const float* p) noexcept { return _mm512_cvtps_pd(_mm256_loadu_ps(p)); }
static inline __m512d load8d(const double* p) noexcept { return _mm512_loadu_pd(p); }
#elif defined(__AVX2__) && defined(__FMA__)
inline const ZivExpTable<128>& zivExpTable128() {
  static const ZivExpTable<128> tbl;
  return tbl;
}
static inline __m256d load4d(const float* p) noexcept { return _mm256_cvtps_pd(_mm_loadu_ps(p)); }
static inline __m256d load4d(const double* p) noexcept { return _mm256_loadu_pd(p); }
#elif defined(__ARM_NEON) && defined(__aarch64__)
inline const ZivExpTable<128>& zivExpTable128() {
  static const ZivExpTable<128> tbl;
  return tbl;
}
static inline void load4dNeon(const float* p, float64x2_t& v0, float64x2_t& v1) noexcept {
  const float32x4_t lf = vld1q_f32(p);
  v0 = vcvt_f64_f32(vget_low_f32(lf));
  v1 = vcvt_high_f64_f32(lf);
}
static inline void load4dNeon(const double* p, float64x2_t& v0, float64x2_t& v1) noexcept {
  v0 = vld1q_f64(p);
  v1 = vld1q_f64(p + 2);
}
#endif
#endif

template <class R>
static inline double maxRowFast(const R* __restrict__ lg, int K) noexcept {
#if defined(__AVX512F__) && !defined(__CUDACC__)
  if constexpr (std::is_same_v<R, float>) {
    if (K >= 16) {
      __m512 vmax = _mm512_loadu_ps(lg);
      __mmask16 nanM = _mm512_cmp_ps_mask(vmax, vmax, _CMP_UNORD_Q);
      int k = 16;
      for (; k + 16 <= K; k += 16) {
        const __m512 v = _mm512_loadu_ps(lg + k);
        nanM |= _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q);
        vmax = _mm512_max_ps(vmax, v);
      }
      if (__builtin_expect(nanM == 0, 1)) {
        double mx = (double)_mm512_reduce_max_ps(vmax);
        for (; k < K; ++k) mx = std::max(mx, (double)lg[k]);
        return mx;
      }
    }
  } else if constexpr (std::is_same_v<R, double>) {
    if (K >= 8) {
      __m512d vmax = _mm512_loadu_pd(lg);
      __mmask8 nanM = _mm512_cmp_pd_mask(vmax, vmax, _CMP_UNORD_Q);
      int k = 8;
      for (; k + 8 <= K; k += 8) {
        const __m512d v = _mm512_loadu_pd(lg + k);
        nanM |= _mm512_cmp_pd_mask(v, v, _CMP_UNORD_Q);
        vmax = _mm512_max_pd(vmax, v);
      }
      if (__builtin_expect(nanM == 0, 1)) {
        double mx = _mm512_reduce_max_pd(vmax);
        for (; k < K; ++k) mx = std::max(mx, (double)lg[k]);
        return mx;
      }
    }
  }
#elif defined(__AVX2__) && !defined(__CUDACC__)
  if constexpr (std::is_same_v<R, float>) {
    if (K >= 8) {
      __m256 vmax = _mm256_loadu_ps(lg);
      __m256 nanV = _mm256_cmp_ps(vmax, vmax, _CMP_UNORD_Q);
      int k = 8;
      for (; k + 8 <= K; k += 8) {
        const __m256 v = _mm256_loadu_ps(lg + k);
        nanV = _mm256_or_ps(nanV, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
        vmax = _mm256_max_ps(vmax, v);
      }
      if (__builtin_expect(_mm256_movemask_ps(nanV) == 0, 1)) {
        const __m128 hi = _mm256_extractf128_ps(vmax, 1);
        __m128 m = _mm_max_ps(_mm256_castps256_ps128(vmax), hi);
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
        double mx = (double)_mm_cvtss_f32(m);
        for (; k < K; ++k) mx = std::max(mx, (double)lg[k]);
        return mx;
      }
    }
  }
#elif defined(__ARM_NEON) && defined(__aarch64__) && !defined(__CUDACC__)
  if constexpr (std::is_same_v<R, float>) {
    if (K >= 8) {
      float32x4_t m0 = vld1q_f32(lg), m1 = vld1q_f32(lg + 4);
      uint32x4_t eq = vandq_u32(vceqq_f32(m0, m0), vceqq_f32(m1, m1));
      int k = 8;
      for (; k + 8 <= K; k += 8) {
        const float32x4_t v0 = vld1q_f32(lg + k), v1 = vld1q_f32(lg + k + 4);
        eq = vandq_u32(eq, vandq_u32(vceqq_f32(v0, v0), vceqq_f32(v1, v1)));
        m0 = vmaxq_f32(m0, v0);
        m1 = vmaxq_f32(m1, v1);
      }
      if (__builtin_expect(vminvq_u32(eq) != 0u, 1)) {
        double mx = (double)vmaxvq_f32(vmaxq_f32(m0, m1));
        for (; k < K; ++k) mx = std::max(mx, (double)lg[k]);
        return mx;
      }
    }
  }
#endif
  double mx = (double)lg[0];
  for (int k = 1; k < K; ++k) mx = std::max(mx, (double)lg[k]);
  return mx;
}

template <class R>
static inline void expRowFast(const R* __restrict__ lg, int K, double mx, double* __restrict__ out) noexcept {
#if (defined(__GLIBC__) || defined(__APPLE__)) && defined(__AVX512F__) && !defined(__CUDACC__)
  if constexpr (std::is_same_v<R, float> || std::is_same_v<R, double>) {
  const auto& tbl = zivExpTable16();
  const __m512d vmx = _mm512_set1_pd(mx);
  const __m512d kLoRange = _mm512_set1_pd(-708.0), kHiRange = _mm512_set1_pd(709.0);
  const __m512d kZero = _mm512_setzero_pd();
  const __m512d kInv = _mm512_set1_pd(0x1.71547652b82fep+4);
  const __m512d kHi = _mm512_set1_pd(0x1.62e42fef00000p-5), kLo = _mm512_set1_pd(0x1.473de6af278edp-38);
  const __m512d c2 = _mm512_set1_pd(0.5);
  const __m512d c3 = _mm512_set1_pd(0.16666666666666666);
  const __m512d c4 = _mm512_set1_pd(0.041666666666666664);
  const __m512d c5 = _mm512_set1_pd(0.0083333333333333332);
  const __m512d c6 = _mm512_set1_pd(0.0013888888888888889);
  const __m512d c7 = _mm512_set1_pd(0.00019841269841269841);
  const __m512d c8 = _mm512_set1_pd(2.4801587301587302e-05);
  const __m512d kOne = _mm512_set1_pd(1.0);
#ifdef __GLIBC__
  const __m512d kTgt = _mm512_set1_pd(0.97 * 0x1p-53), kTle = _mm512_set1_pd(0.97 * 0x1p-54);
#else
  const __m512d kTgt = _mm512_set1_pd(0.92 * 0x1p-53), kTle = _mm512_set1_pd(0.92 * 0x1p-54);
#endif
  const __m512i kMask15 = _mm512_set1_epi64(15);
  const __m512i kAbsMask = _mm512_set1_epi64(0x7fffffffffffffffLL);
  const __m512d th0 = _mm512_load_pd(tbl.hi), th1 = _mm512_load_pd(tbl.hi + 8);
  const __m512d tl0 = _mm512_load_pd(tbl.lo), tl1 = _mm512_load_pd(tbl.lo + 8);
  int k = 0;
  for (int blk = 0; blk < K; blk += 64) {
    const int lim = std::min(K, blk + 64);
    uint64_t badMask = 0;
    for (k = blk; k + 8 <= lim; k += 8) {
      const __m512d vx = _mm512_sub_pd(load8d(lg + k), vmx);
      const __mmask8 okR = _mm512_cmp_pd_mask(vx, kLoRange, _CMP_GE_OQ) & _mm512_cmp_pd_mask(vx, kHiRange, _CMP_LE_OQ);
      const __m512d vxs = _mm512_mask_mov_pd(kZero, okR, vx);
      const __m512d kd = _mm512_roundscale_pd(_mm512_mul_pd(vxs, kInv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      const __m512i ki = _mm512_cvtepi32_epi64(_mm512_cvtpd_epi32(kd));
      const __m512i j = _mm512_and_si512(ki, kMask15);
      const __m512i m = _mm512_srai_epi64(ki, 4);
      const __m512d rhi = _mm512_fnmadd_pd(kd, kHi, vxs);
      const __m512d r = _mm512_fnmadd_pd(kd, kLo, rhi);
      const __m512d rlo = _mm512_fnmadd_pd(kd, kLo, _mm512_sub_pd(rhi, r));
      const __m512d r2 = _mm512_mul_pd(r, r);
      const __m512d r4 = _mm512_mul_pd(r2, r2);
      const __m512d p01 = _mm512_fmadd_pd(r, c3, c2);
      const __m512d p23 = _mm512_fmadd_pd(r, c5, c4);
      const __m512d p45 = _mm512_fmadd_pd(r, _mm512_fmadd_pd(r, c8, c7), c6);
      const __m512d q = _mm512_fmadd_pd(r2, _mm512_fmadd_pd(r4, p45, _mm512_fmadd_pd(r2, p23, p01)), rlo);
      const __m512d th = _mm512_permutex2var_pd(th0, j, th1);
      const __m512d tl = _mm512_permutex2var_pd(tl0, j, tl1);
      const __m512d hr = _mm512_mul_pd(th, r);
      const __m512d hre = _mm512_fmsub_pd(th, r, hr);
      const __m512d dlo = _mm512_fmadd_pd(th, q, _mm512_add_pd(_mm512_fmadd_pd(tl, r, tl), hre));
      const __m512d s1 = _mm512_add_pd(th, hr);
      const __m512d e1 = _mm512_add_pd(_mm512_sub_pd(th, s1), hr);
      const __m512d tot = _mm512_add_pd(e1, dlo);
      const __m512d res = _mm512_add_pd(s1, tot);
      const __m512d err = _mm512_add_pd(_mm512_sub_pd(s1, res), tot);
      const __m512d absErr = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(err), kAbsMask));
      const __mmask8 gt1 = _mm512_cmp_pd_mask(res, kOne, _CMP_GT_OQ);
      const __m512d thr = _mm512_mask_blend_pd(gt1, kTle, kTgt);
      const __mmask8 okE = _mm512_cmp_pd_mask(absErr, thr, _CMP_LT_OQ);
      const __mmask8 bad = (uint8_t)(~(okR & okE));
      const __m512d sc = _mm512_castsi512_pd(_mm512_add_epi64(_mm512_castpd_si512(res), _mm512_slli_epi64(m, 52)));
      _mm512_storeu_pd(out + k, sc);
      badMask |= (uint64_t)bad << (k - blk);
    }
    while (badMask) {
      const int idx = blk + __builtin_ctzll(badMask);
      badMask &= badMask - 1;
      out[idx] = std::exp((double)lg[idx] - mx);
    }
  }
  for (; k < K; ++k) out[k] = std::exp((double)lg[k] - mx);
  return;
  }
#elif (defined(__GLIBC__) || defined(__APPLE__)) && defined(__AVX2__) && defined(__FMA__) && !defined(__CUDACC__)
  if constexpr (std::is_same_v<R, float> || std::is_same_v<R, double>) {
  const auto& tbl = zivExpTable128();
  const __m256d vmx = _mm256_set1_pd(mx);
  const __m256d kLoRange = _mm256_set1_pd(-708.0), kHiRange = _mm256_set1_pd(709.0);
  const __m256d kInv = _mm256_set1_pd(0x1.71547652b82fep+7);
  const __m256d kHi = _mm256_set1_pd(0x1.62e42fef00000p-8), kLo = _mm256_set1_pd(0x1.473de6af278edp-41);
  const __m256d c2 = _mm256_set1_pd(0.5);
  const __m256d c3 = _mm256_set1_pd(0.16666666666666666);
  const __m256d c4 = _mm256_set1_pd(0.041666666666666664);
  const __m256d c5 = _mm256_set1_pd(0.0083333333333333332);
  const __m256d c6 = _mm256_set1_pd(0.0013888888888888889);
  const __m256d kOne = _mm256_set1_pd(1.0);
#ifdef __GLIBC__
  const __m256d kTgt = _mm256_set1_pd(0.97 * 0x1p-53), kTle = _mm256_set1_pd(0.97 * 0x1p-54);
#else
  const __m256d kTgt = _mm256_set1_pd(0.92 * 0x1p-53), kTle = _mm256_set1_pd(0.92 * 0x1p-54);
#endif
  const __m256d kShift = _mm256_set1_pd(0x1.8p+52);
  const __m256d kAbsMask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
  const __m256i kMask127 = _mm256_set1_epi64x(127);
  const __m256i kBias20 = _mm256_set1_epi64x(1LL << 20), kBias13 = _mm256_set1_epi64x(1LL << 13);
  int k = 0;
  for (int blk = 0; blk < K; blk += 64) {
    const int lim = std::min(K, blk + 64);
    uint64_t badMask = 0;
    for (k = blk; k + 4 <= lim; k += 4) {
      const __m256d vx = _mm256_sub_pd(load4d(lg + k), vmx);
      const __m256d okR = _mm256_and_pd(_mm256_cmp_pd(vx, kLoRange, _CMP_GE_OQ), _mm256_cmp_pd(vx, kHiRange, _CMP_LE_OQ));
      const __m256d vxs = _mm256_and_pd(vx, okR);
      const __m256d kdShift = _mm256_fmadd_pd(vxs, kInv, kShift);
      const __m256d kd = _mm256_sub_pd(kdShift, kShift);
      const __m256i ki = _mm256_sub_epi64(_mm256_castpd_si256(kdShift), _mm256_castpd_si256(kShift));
      const __m256i j = _mm256_and_si256(ki, kMask127);
      const __m256i m = _mm256_sub_epi64(_mm256_srli_epi64(_mm256_add_epi64(ki, kBias20), 7), kBias13);
      const __m256d rhi = _mm256_fnmadd_pd(kd, kHi, vxs);
      const __m256d r = _mm256_fnmadd_pd(kd, kLo, rhi);
      const __m256d rlo = _mm256_fnmadd_pd(kd, kLo, _mm256_sub_pd(rhi, r));
      const __m256d r2 = _mm256_mul_pd(r, r);
      const __m256d p456 = _mm256_fmadd_pd(r, _mm256_fmadd_pd(r, c6, c5), c4);
      const __m256d q = _mm256_fmadd_pd(r2, _mm256_fmadd_pd(r2, p456, _mm256_fmadd_pd(r, c3, c2)), rlo);
      const __m256d th = _mm256_i64gather_pd(tbl.hi, j, 8);
      const __m256d tl = _mm256_i64gather_pd(tbl.lo, j, 8);
      const __m256d hr = _mm256_mul_pd(th, r);
      const __m256d hre = _mm256_fmsub_pd(th, r, hr);
      const __m256d dlo = _mm256_fmadd_pd(th, q, _mm256_add_pd(_mm256_fmadd_pd(tl, r, tl), hre));
      const __m256d s1 = _mm256_add_pd(th, hr);
      const __m256d e1 = _mm256_add_pd(_mm256_sub_pd(th, s1), hr);
      const __m256d tot = _mm256_add_pd(e1, dlo);
      const __m256d res = _mm256_add_pd(s1, tot);
      const __m256d err = _mm256_add_pd(_mm256_sub_pd(s1, res), tot);
      const __m256d absErr = _mm256_and_pd(err, kAbsMask);
      const __m256d gt1 = _mm256_cmp_pd(res, kOne, _CMP_GT_OQ);
      const __m256d thr = _mm256_blendv_pd(kTle, kTgt, gt1);
      const __m256d ok = _mm256_and_pd(okR, _mm256_cmp_pd(absErr, thr, _CMP_LT_OQ));
      const uint64_t bad = (uint64_t)(~_mm256_movemask_pd(ok) & 15);
      const __m256d sc = _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(res), _mm256_slli_epi64(m, 52)));
      _mm256_storeu_pd(out + k, sc);
      badMask |= bad << (k - blk);
    }
    while (badMask) {
      const int idx = blk + __builtin_ctzll(badMask);
      badMask &= badMask - 1;
      out[idx] = std::exp((double)lg[idx] - mx);
    }
  }
  for (; k < K; ++k) out[k] = std::exp((double)lg[k] - mx);
  return;
  }
#elif (defined(__GLIBC__) || defined(__APPLE__)) && defined(__ARM_NEON) && defined(__aarch64__) && !defined(__CUDACC__)
  if constexpr (std::is_same_v<R, float> || std::is_same_v<R, double>) {
  const auto& tbl = zivExpTable128();
  const float64x2_t vmx = vdupq_n_f64(mx);
  const float64x2_t kLoRange = vdupq_n_f64(-708.0), kHiRange = vdupq_n_f64(709.0);
  const float64x2_t kZero = vdupq_n_f64(0.0);
  const float64x2_t kInv = vdupq_n_f64(0x1.71547652b82fep+7);
  const float64x2_t kHi = vdupq_n_f64(0x1.62e42fef00000p-8), kLo = vdupq_n_f64(0x1.473de6af278edp-41);
  const float64x2_t c2 = vdupq_n_f64(0.5);
  const float64x2_t c3 = vdupq_n_f64(0.16666666666666666);
  const float64x2_t c4 = vdupq_n_f64(0.041666666666666664);
  const float64x2_t c5 = vdupq_n_f64(0.0083333333333333332);
  const float64x2_t c6 = vdupq_n_f64(0.0013888888888888889);
  const float64x2_t kOne = vdupq_n_f64(1.0);
#ifdef __GLIBC__
  const float64x2_t kTgt = vdupq_n_f64(0.97 * 0x1p-53), kTle = vdupq_n_f64(0.97 * 0x1p-54);
#else
  const float64x2_t kTgt = vdupq_n_f64(0.92 * 0x1p-53), kTle = vdupq_n_f64(0.92 * 0x1p-54);
#endif
  int k = 0;
  for (int blk = 0; blk < K; blk += 64) {
    const int lim = std::min(K, blk + 64);
    uint64_t badMask = 0;
    for (k = blk; k + 4 <= lim; k += 4) {
      float64x2_t raw0, raw1;
      load4dNeon(lg + k, raw0, raw1);
      const float64x2_t vx0 = vsubq_f64(raw0, vmx), vx1 = vsubq_f64(raw1, vmx);
      const uint64x2_t fin0 = vceqq_f64(vx0, vx0), fin1 = vceqq_f64(vx1, vx1);
      const float64x2_t vxn0 = vbslq_f64(fin0, vx0, kZero), vxn1 = vbslq_f64(fin1, vx1, kZero);
      const uint64x2_t okR0 = vandq_u64(fin0, vandq_u64(vcgeq_f64(vxn0, kLoRange), vcleq_f64(vxn0, kHiRange)));
      const uint64x2_t okR1 = vandq_u64(fin1, vandq_u64(vcgeq_f64(vxn1, kLoRange), vcleq_f64(vxn1, kHiRange)));
      const float64x2_t vxs0 = vbslq_f64(okR0, vx0, kZero), vxs1 = vbslq_f64(okR1, vx1, kZero);
      const float64x2_t kd0 = vrndnq_f64(vmulq_f64(vxs0, kInv)), kd1 = vrndnq_f64(vmulq_f64(vxs1, kInv));
      const int64x2_t ki0 = vcvtq_s64_f64(kd0), ki1 = vcvtq_s64_f64(kd1);
      const float64x2_t rhi0 = vfmsq_f64(vxs0, kd0, kHi), rhi1 = vfmsq_f64(vxs1, kd1, kHi);
      const float64x2_t r0 = vfmsq_f64(rhi0, kd0, kLo), r1 = vfmsq_f64(rhi1, kd1, kLo);
      const float64x2_t rlo0 = vfmsq_f64(vsubq_f64(rhi0, r0), kd0, kLo);
      const float64x2_t rlo1 = vfmsq_f64(vsubq_f64(rhi1, r1), kd1, kLo);
      const float64x2_t r20 = vmulq_f64(r0, r0), r21 = vmulq_f64(r1, r1);
      const float64x2_t p456_0 = vfmaq_f64(c4, r0, vfmaq_f64(c5, r0, c6));
      const float64x2_t p456_1 = vfmaq_f64(c4, r1, vfmaq_f64(c5, r1, c6));
      const float64x2_t q0 = vfmaq_f64(rlo0, r20, vfmaq_f64(vfmaq_f64(c2, r0, c3), r20, p456_0));
      const float64x2_t q1 = vfmaq_f64(rlo1, r21, vfmaq_f64(vfmaq_f64(c2, r1, c3), r21, p456_1));
      const float64x2_t e0 = vld1q_f64(tbl.hl[(int)(vgetq_lane_s64(ki0, 0) & 127)]);
      const float64x2_t e1 = vld1q_f64(tbl.hl[(int)(vgetq_lane_s64(ki0, 1) & 127)]);
      const float64x2_t e2 = vld1q_f64(tbl.hl[(int)(vgetq_lane_s64(ki1, 0) & 127)]);
      const float64x2_t e3 = vld1q_f64(tbl.hl[(int)(vgetq_lane_s64(ki1, 1) & 127)]);
      const float64x2_t th0 = vuzp1q_f64(e0, e1), tl0 = vuzp2q_f64(e0, e1);
      const float64x2_t th1 = vuzp1q_f64(e2, e3), tl1 = vuzp2q_f64(e2, e3);
      const float64x2_t hr0 = vmulq_f64(th0, r0), hr1 = vmulq_f64(th1, r1);
      const float64x2_t hre0 = vnegq_f64(vfmsq_f64(hr0, th0, r0)), hre1 = vnegq_f64(vfmsq_f64(hr1, th1, r1));
      const float64x2_t dlo0 = vfmaq_f64(vaddq_f64(vfmaq_f64(tl0, tl0, r0), hre0), th0, q0);
      const float64x2_t dlo1 = vfmaq_f64(vaddq_f64(vfmaq_f64(tl1, tl1, r1), hre1), th1, q1);
      const float64x2_t s10 = vaddq_f64(th0, hr0), s11 = vaddq_f64(th1, hr1);
      const float64x2_t e10 = vaddq_f64(vsubq_f64(th0, s10), hr0), e11 = vaddq_f64(vsubq_f64(th1, s11), hr1);
      const float64x2_t tot0 = vaddq_f64(e10, dlo0), tot1 = vaddq_f64(e11, dlo1);
      const float64x2_t res0 = vaddq_f64(s10, tot0), res1 = vaddq_f64(s11, tot1);
      const float64x2_t err0 = vaddq_f64(vsubq_f64(s10, res0), tot0), err1 = vaddq_f64(vsubq_f64(s11, res1), tot1);
      const float64x2_t thr0 = vbslq_f64(vcgtq_f64(res0, kOne), kTgt, kTle);
      const float64x2_t thr1 = vbslq_f64(vcgtq_f64(res1, kOne), kTgt, kTle);
      const uint64x2_t ok0 = vandq_u64(okR0, vcltq_f64(vabsq_f64(err0), thr0));
      const uint64x2_t ok1 = vandq_u64(okR1, vcltq_f64(vabsq_f64(err1), thr1));
      const float64x2_t sc0 = vreinterpretq_f64_u64(vaddq_u64(vreinterpretq_u64_f64(res0),
          vreinterpretq_u64_s64(vshlq_n_s64(vshrq_n_s64(ki0, 7), 52))));
      const float64x2_t sc1 = vreinterpretq_f64_u64(vaddq_u64(vreinterpretq_u64_f64(res1),
          vreinterpretq_u64_s64(vshlq_n_s64(vshrq_n_s64(ki1, 7), 52))));
      vst1q_f64(out + k, sc0);
      vst1q_f64(out + k + 2, sc1);
      const uint64_t b0 = (~vgetq_lane_u64(ok0, 0)) & 1ull;
      const uint64_t b1 = (~vgetq_lane_u64(ok0, 1)) & 2ull;
      const uint64_t b2 = (~vgetq_lane_u64(ok1, 0)) & 4ull;
      const uint64_t b3 = (~vgetq_lane_u64(ok1, 1)) & 8ull;
      badMask |= (b0 | b1 | b2 | b3) << (k - blk);
    }
    while (badMask) {
      const int idx = blk + __builtin_ctzll(badMask);
      badMask &= badMask - 1;
      out[idx] = std::exp((double)lg[idx] - mx);
    }
  }
  for (; k < K; ++k) out[k] = std::exp((double)lg[k] - mx);
  return;
  }
#endif
  for (int k = 0; k < K; ++k) out[k] = std::exp((double)lg[k] - mx);
}

// 0-ULP bit-identical crossEntropy using Ziv-certified SIMD exp(), exact sequential other-sum, and branchless gradient update.
template <class R>
inline double crossEntropyFast(const R* __restrict__ lg, int K, int bin, double scale, double* __restrict__ g) {
  if (K <= 0 || bin < 0 || bin >= K) return 0;
  if (K > 128) return of3::crossEntropy(lg, K, bin, scale, g);
  const double mx = maxRowFast(lg, K);
  alignas(64) double ex[128];
  expRowFast(lg, K, mx, ex);
  double other = 0;
  for (int k = 0; k < bin; ++k) other += ex[k];
  for (int k = bin + 1; k < K; ++k) other += ex[k];
  const double target = (double)lg[bin] - mx;
  const double z = ex[bin] + other;
  if (g) {
    ex[bin] = -other;
    for (int k = 0; k < K; ++k) g[k] += scale * (ex[k] / z);
  }
  return target == 0 ? std::log1p(other) : std::log(z) - target;
}

static inline bool isAsciiSpace(char c) noexcept {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

static inline bool parseSignedInt(const char*& p, const char* end, int& out) noexcept {
  while (p < end && isAsciiSpace(*p)) ++p;
  if (p >= end) return false;
  bool neg = false;
  if (*p == '-' || *p == '+') { neg = (*p == '-'); ++p; }
  if (p >= end || *p < '0' || *p > '9') return false;
  int64_t val = 0;
  const int64_t lim = neg ? ((int64_t)INT_MAX + 1) : (int64_t)INT_MAX;
  while (p < end && *p >= '0' && *p <= '9') {
    val = val * 10 + (*p - '0');
    if (val > lim) return false;
    ++p;
  }
  out = neg ? (int)(-val) : (int)val;
  return true;
}

static inline bool parseTokenSpan(const char*& p, const char* end, const char*& tokBeg, size_t& tokLen) noexcept {
  while (p < end && isAsciiSpace(*p)) ++p;
  if (p >= end) return false;
  tokBeg = p;
  while (p < end && !isAsciiSpace(*p)) ++p;
  tokLen = (size_t)(p - tokBeg);
  return tokLen > 0;
}

static inline bool packQuerySpan4(const char* s, size_t n, uint32_t& out, int& lenOut) noexcept {
  if (n > 4) return false;
  uint32_t u = 0;
  for (size_t q = 0; q < n; ++q) {
    if (s[q] == '\0') return false;
    u |= (uint32_t)(uint8_t)s[q] << (q * 8);
  }
  out = u;
  lenOut = (int)n;
  return true;
}

}  // namespace detail

// names: the batch's refAtomNameChars (four chars a slot, 32 subtracted, 0 none); exists: predDenseAtomMask
template <class F, class I>
inline Bonds resolve(const std::string& path, int n, int dense, const F* exists, const I* names, const I* asym, const I* ri,
                     Bonds* permutation = nullptr) {
  size_t liveEst = 0;
  const size_t totalSlots = (n > 0 && dense > 0) ? (size_t)n * (size_t)dense : 0u;
  for (size_t i = 0; i < totalSlots; ++i) if (exists[i] > 0) ++liveEst;
  size_t hcap = 32;
  while (hcap < liveEst * 2u + 16u) hcap <<= 1;
  const size_t hmask = hcap - 1;
  std::vector<detail::AtomSlotEntry> table(hcap);

  for (int t = 0; t < n; ++t) {
    const int ca = (int)asym[t], cr = (int)ri[t];
    for (int k = 0; k < dense; ++k) {
      const size_t i = (size_t)t * (size_t)dense + (size_t)k;
      if (!(exists[i] > 0)) continue;
      uint32_t packed = 0;
      int len = 0;
      for (int q = 0; q < 4; ++q) {
        const int ch = (int)names[i * 4 + (size_t)q];
        if (ch > 0) {
          packed |= (uint32_t)(uint8_t)(char)(ch + 32) << (len * 8);
          ++len;
        }
      }
      size_t pos = (size_t)detail::hashAtomKey(ca, cr, packed, len) & hmask;
      while (true) {
        auto& e = table[pos];
        if (e.len < 0 || (e.asym == ca && e.ri == cr && e.nm == packed && e.len == len)) {
          e = {ca, cr, packed, len, (int)i};
          break;
        }
        pos = (pos + 1) & hmask;
      }
    }
  }

  auto lookupSpan = [&](int ca, int cr, const char* nm, size_t nmLen) -> int {
    uint32_t packed = 0;
    int len = 0;
    if (!detail::packQuerySpan4(nm, nmLen, packed, len)) return -1;
    size_t pos = (size_t)detail::hashAtomKey(ca, cr, packed, len) & hmask;
    while (true) {
      const auto& e = table[pos];
      if (e.len < 0) return -1;
      if (e.asym == ca && e.ri == cr && e.nm == packed && e.len == len) return e.slot;
      pos = (pos + 1) & hmask;
    }
  };

  std::ifstream f(path, std::ios::binary);
  if (!f) { fprintf(stderr, "cannot read %s\n", path.c_str()); exit(1); }
  f.seekg(0, std::ios::end);
  const std::streamoff fsz = f.tellg();
  std::string buf;
  if (fsz > 0) {
    buf.resize((size_t)fsz);
    f.seekg(0, std::ios::beg);
    f.read(&buf[0], fsz);
    buf.resize((size_t)f.gcount());
  } else {
    f.clear();
    f.seekg(0, std::ios::beg);
    buf.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  }
  Bonds out;
  if (permutation) permutation->clear();
  const char* cur = buf.data();
  const char* const bufEnd = cur + buf.size();
  while (cur < bufEnd) {
    const char* lineStart = cur;
    const char* nl = (const char*)std::memchr(cur, '\n', (size_t)(bufEnd - cur));
    const char* lineEnd = nl ? nl : bufEnd;
    cur = nl ? (nl + 1) : bufEnd;
    if (lineEnd > lineStart && lineEnd[-1] == '\r') --lineEnd;
    const char* p = lineStart;
    while (p < lineEnd && detail::isAsciiSpace(*p)) ++p;
    if (p >= lineEnd) continue;
    const bool permOnly = (*p == '#');
    if (permOnly) {
      const char* tagBeg = nullptr;
      size_t tagLen = 0;
      if (!permutation || !detail::parseTokenSpan(p, lineEnd, tagBeg, tagLen) ||
          tagLen != 5 || std::memcmp(tagBeg, "#perm", 5) != 0) continue;
    }
    int c1 = 0, r1 = 0, c2 = 0, r2 = 0;
    const char *a1Beg = nullptr, *a2Beg = nullptr;
    size_t a1Len = 0, a2Len = 0;
    if (!(detail::parseSignedInt(p, lineEnd, c1) && detail::parseSignedInt(p, lineEnd, r1) &&
          detail::parseTokenSpan(p, lineEnd, a1Beg, a1Len) && detail::parseSignedInt(p, lineEnd, c2) &&
          detail::parseSignedInt(p, lineEnd, r2) && detail::parseTokenSpan(p, lineEnd, a2Beg, a2Len))) {
      if (!permOnly) continue;
      fprintf(stderr, "%s: malformed permutation bond: %.*s\n", path.c_str(), (int)(lineEnd - lineStart), lineStart);
      exit(1);
    }
    const int pv = lookupSpan(c1, r1, a1Beg, a1Len), qv = lookupSpan(c2, r2, a2Beg, a2Len);
    if (pv < 0 || qv < 0) {
      fprintf(stderr, "%s: the bond %d %d %.*s - %d %d %.*s names an atom the featurised input does not have\n",
              path.c_str(), c1, r1, (int)a1Len, a1Beg, c2, r2, (int)a2Len, a2Beg);
      exit(1);
    }
    if (permutation) permutation->push_back({pv, qv});
    if (!permOnly) out.push_back({pv, qv});
  }
  return out;
}

// a crop's: the bonds whose two tokens it keeps, at their new places
inline Bonds subset(const Bonds& b, int n, int dense, const std::vector<int>& keep) {
  std::vector<int> at((size_t)std::max(0, n), -1);
  for (size_t a = 0; a < keep.size(); ++a) at[(size_t)keep[a]] = (int)a;
  Bonds out;
  out.reserve(b.size());
  for (const auto& p : b) {
    const int ti = p[0] / dense, tj = p[1] / dense;
    if (at[(size_t)ti] < 0 || at[(size_t)tj] < 0) continue;
    out.push_back({at[(size_t)ti] * dense + p[0] % dense, at[(size_t)tj] * dense + p[1] % dense});
  }
  return out;
}

struct Value { double mean = 0, weighted = 0; };   // (the mean squared error, and it times the noise weight)

// x the prediction, xt the truth, gm the resolved mask, [atoms * 3] / [atoms]; dx += scale * d(weighted)/dx
inline Value loss(const Bonds& b, const std::vector<double>& x, const std::vector<double>& xt, const std::vector<double>& gm,
                  double t, double sd, double scale, std::vector<double>* dx) {
  Value v;
  int live = 0;
  for (const auto& p : b) live += gm[(size_t)p[0]] > 0 && gm[(size_t)p[1]] > 0;
  if (!live) return v;
  const double wt = (t * t + sd * sd) / ((t * sd) * (t * sd));
  for (const auto& p : b) {
    const int i = p[0], j = p[1];
    if (!(gm[(size_t)i] > 0 && gm[(size_t)j] > 0)) continue;
    double d[3], dp = 0, dt = 0;
    for (int q = 0; q < 3; ++q) {
      d[q] = x[(size_t)i * 3 + (size_t)q] - x[(size_t)j * 3 + (size_t)q]; dp += d[q] * d[q];
      const double e = xt[(size_t)i * 3 + (size_t)q] - xt[(size_t)j * 3 + (size_t)q]; dt += e * e;
    }
    dp = detail::sqrtNonNeg(dp); dt = detail::sqrtNonNeg(dt);
    const double e = dp - dt;
    v.mean += e * e / live;
    if (dx && dp > 0)
      for (int q = 0; q < 3; ++q) {
        const double g = scale * wt * 2 * e / live * d[q] / dp;
        (*dx)[(size_t)i * 3 + (size_t)q] += g; (*dx)[(size_t)j * 3 + (size_t)q] -= g;
      }
  }
  v.weighted = wt * v.mean;
  return v;
}

// ---- the PAE (loss.py PAELoss, its frames featurizer.py get_token_frame): each token's frame FIXED by the input - a
// standard residue's (N, CA, C) or (C1', C3', C4'); an atomised token's its atom with the two nearest of its residue's
// or component's atoms (one reference space) in the reference conformer, none under three atoms, a masked one or an
// angle within 25 degrees of a line - the same three atoms in the prediction and the truth (OpenFold3 chooses an
// atomised token's per structure, and orders a nucleotide's C3', C1', C4'). A pair (frame i, token j) counts when the
// truth's three frame atoms and j's centre atom (CA, C1', the atomised token's own) are resolved; its bin the number of
// squared boundaries linspace(0, 32, 65)^2 the squared error exceeds, clamped to 1..64, less one
struct Frames { std::vector<std::array<int, 3>> f; std::vector<char> has; std::vector<int> centre; };
inline Frames frames(const of3::Layout& L, const int* names, const float* refPos, const float* refMask, const int* uid) {
  const int n = L.n, D = L.dense;
  Frames F;
  F.f.assign((size_t)std::max(0, n), {-1, -1, -1});
  F.has.assign((size_t)std::max(0, n), 0);
  F.centre.assign((size_t)std::max(0, n), -1);
  if (n <= 0) return F;

  // Build CSR reference-space -> finite existing atom slots only for reference spaces actually queried by atomized tokens.
  detail::FlatIntMap uidMap;
  std::vector<int> uidStart, uidTotalCount, uidFinCount, spaceAtoms;
  std::vector<double> spaceX, spaceY, spaceZ;
  auto finitePos = [&](size_t i) noexcept {
    const float* p = refPos + i * 3;
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
  };
  {
    int atomizedCnt = 0;
    for (int t = 0; t < n; ++t) if (L.atomized[t] && L.start[t] >= 0) ++atomizedCnt;
    if (atomizedCnt > 0) {
      uidMap.init((size_t)std::max(16, atomizedCnt));
      for (int t = 0; t < n; ++t) {
        if (!L.atomized[t]) continue;
        const int b = L.start[t];
        if (b < 0) continue;
        if ((uidTotalCount.size() + 1) * 2 >= uidMap.slots.size()) {
          detail::FlatIntMap grown;
          grown.init((uidTotalCount.size() + 1) * 2);
          for (uint64_t s : uidMap.slots) {
            if (s != 0ull) {
              bool ins = false;
              grown.findOrInsert((int)(uint32_t)(s >> 32), (int)((uint32_t)s - 1u), ins);
            }
          }
          uidMap = std::move(grown);
        }
        bool ins = false;
        uidMap.findOrInsert(uid[b], (int)uidTotalCount.size(), ins);
        if (ins) { uidTotalCount.push_back(0); uidFinCount.push_back(0); }
      }
      const size_t A = L.atoms();
      std::vector<int> matchedSlots;
      std::vector<int> matchedIds;
      matchedSlots.reserve((size_t)atomizedCnt * 2);
      matchedIds.reserve((size_t)atomizedCnt * 2);
      int lastU = 0, lastId = -2;
      for (size_t i = 0; i < A; ++i) {
        if (!L.exists[i]) continue;
        const int u = uid[i];
        int id;
        if (lastId != -2 && u == lastU) {
          id = lastId;
        } else {
          id = uidMap.find(u);
          lastU = u;
          lastId = id;
        }
        if (id < 0) continue;
        ++uidTotalCount[(size_t)id];
        if (finitePos(i)) {
          ++uidFinCount[(size_t)id];
          matchedSlots.push_back((int)i);
          matchedIds.push_back(id);
        }
      }
      const size_t nU = uidFinCount.size();
      uidStart.resize(nU, 0);
      std::vector<int> uidWrite(nU, 0);
      int off = 0;
      for (size_t u = 0; u < nU; ++u) { uidStart[u] = uidWrite[u] = off; off += uidFinCount[u]; }
      spaceAtoms.resize((size_t)off);
      spaceX.resize((size_t)off);
      spaceY.resize((size_t)off);
      spaceZ.resize((size_t)off);
      for (size_t m = 0; m < matchedSlots.size(); ++m) {
        const int slot = matchedSlots[m];
        const int dst = uidWrite[(size_t)matchedIds[m]]++;
        spaceAtoms[(size_t)dst] = slot;
        spaceX[(size_t)dst] = (double)refPos[(size_t)slot * 3];
        spaceY[(size_t)dst] = (double)refPos[(size_t)slot * 3 + 1];
        spaceZ[(size_t)dst] = (double)refPos[(size_t)slot * 3 + 2];
      }
    }
  }

  constexpr uint32_t kN   = detail::packLit4("N");
  constexpr uint32_t kCA  = detail::packLit4("CA");
  constexpr uint32_t kC   = detail::packLit4("C");
  constexpr uint32_t kC1p = detail::packLit4("C1'");
  constexpr uint32_t kC3p = detail::packLit4("C3'");
  constexpr uint32_t kC4p = detail::packLit4("C4'");

  for (int t = 0; t < n; ++t) {
    if (!L.atomized[t]) {
      const bool prot = L.protein[t];
      const uint32_t w0 = prot ? kN : kC1p;
      const uint32_t w1 = prot ? kCA : kC3p;
      const uint32_t w2 = prot ? kC : kC4p;
      int s0 = -1, s1 = -1, s2 = -1;
      for (int k = 0; k < D; ++k) {
        const size_t i = (size_t)t * (size_t)D + (size_t)k;
        if (!L.exists[i]) continue;
        int len = 0;
        const uint32_t u = detail::packSlotName4(names + i * 4, len);
        if (len == 4) continue;
        if (s0 < 0 && u == w0) s0 = (int)i;
        if (s1 < 0 && u == w1) s1 = (int)i;
        if (s2 < 0 && u == w2) s2 = (int)i;
        if (s0 >= 0 && s1 >= 0 && s2 >= 0) break;
      }
      F.centre[t] = prot ? s1 : s0;  // CA for protein, C1' for nucleotide
      if (s0 >= 0 && s1 >= 0 && s2 >= 0) {
        F.f[t] = {s0, s1, s2};
        F.has[t] = 1;
      }
      continue;
    }

    const int b = L.start[t];
    F.centre[t] = b;
    if (b < 0) continue;
    F.f[t] = {-1, b, -1};
    const int uidId = uidMap.find(uid[b]);
    if (uidId < 0 || uidTotalCount[(size_t)uidId] < 3 || !finitePos((size_t)b)) continue;
    const int otherFin = uidFinCount[(size_t)uidId] - (L.exists[(size_t)b] ? 1 : 0);
    if (otherFin < 2) continue;

    // (the KD-tree's two nearest distinct neighbours to b's reference position)
    // Zero-allocation O(|g|) top-2 (s2, i) selection matching std::partial_sort on (double, int) pairs.
    double top0D = std::numeric_limits<double>::infinity(), top1D = top0D;
    int top0I = INT32_MAX, top1I = INT32_MAX;
    const int gBeg = uidStart[(size_t)uidId], gEnd = gBeg + uidFinCount[(size_t)uidId];
    const double bx = (double)refPos[(size_t)b * 3], by = (double)refPos[(size_t)b * 3 + 1], bz = (double)refPos[(size_t)b * 3 + 2];
    for (int p = gBeg; p < gEnd; ++p) {
      const int i = spaceAtoms[(size_t)p];
      if (i == b) continue;
      // Preserve exact stock accumulation order (s2 = 0; for q=0..2: s2 += d[q]*d[q]) under FMA contraction.
      const double dd[3] = {spaceX[(size_t)p] - bx, spaceY[(size_t)p] - by, spaceZ[(size_t)p] - bz};
      double s2 = 0.0;
      for (int q = 0; q < 3; ++q) s2 += dd[q] * dd[q];
      if (s2 < top0D || (s2 == top0D && i < top0I)) {
        top1D = top0D; top1I = top0I;
        top0D = s2; top0I = i;
      } else if (s2 < top1D || (s2 == top1D && i < top1I)) {
        top1D = s2; top1I = i;
      }
    }
    const std::array<int, 3> fr = {top0I, b, top1I};
    F.f[t] = fr;
    if (!(refMask[fr[0]] > 0 && refMask[fr[1]] > 0 && refMask[fr[2]] > 0)) continue;
    double u[3], v[3], uu = 0, vv = 0, uv = 0;
    for (int q = 0; q < 3; ++q) {
      u[q] = (double)refPos[(size_t)fr[1] * 3 + (size_t)q] - refPos[(size_t)fr[0] * 3 + (size_t)q];
      v[q] = (double)refPos[(size_t)fr[2] * 3 + (size_t)q] - refPos[(size_t)fr[1] * 3 + (size_t)q];
      uu += u[q] * u[q]; vv += v[q] * v[q]; uv += u[q] * v[q];
    }
    const double nu = detail::sqrtNonNeg(uu), nv = detail::sqrtNonNeg(vv);
    if (nu < 1e-8 || nv < 1e-8) continue;
    const double th = std::acos(std::max(-1.0, std::min(1.0, uv / (nu * nv)))) * 180 / M_PI;
    if (th <= 25 || th >= 155) continue;
    F.has[t] = 1;
  }
  return F;
}

// logits [n * n * K], i the frame token; g += scale * d(loss)/d(logits)
template <class R> inline double paeLoss(const Frames& F, int n, const std::vector<double>& x, const std::vector<double>& xt,
                                         const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  if (n <= 0 || K <= 0 || !logits) return 0.0;
  auto finiteXYZ = [](const std::vector<double>& xyz, size_t atom) {
    if (atom >= xyz.size() / 3) return false;
    const size_t i = atom * 3;
    return std::isfinite(xyz[i]) && std::isfinite(xyz[i + 1]) && std::isfinite(xyz[i + 2]);
  };
  auto usable = [&](int atom) {
    return atom >= 0 && (size_t)atom < gm.size() && gm[(size_t)atom] > 0 &&
           finiteXYZ(xt, (size_t)atom) && finiteXYZ(x, (size_t)atom);
  };

  // Exclude unusable frames and targets before counting pairs. A NaN error would land in bin zero.
  std::vector<int> fiIdx, tjIdx;
  fiIdx.reserve((size_t)n);
  tjIdx.reserve((size_t)n);
  for (int t = 0; t < n; ++t) {
    if ((size_t)t < F.has.size() && (size_t)t < F.f.size() && F.has[t] &&
        usable(F.f[t][0]) && usable(F.f[t][1]) && usable(F.f[t][2])) {
      fiIdx.push_back(t);
    }
    if ((size_t)t < F.centre.size() && usable(F.centre[t])) {
      tjIdx.push_back(t);
    }
  }
  const size_t Mi = fiIdx.size(), Mj = tjIdx.size();
  const double cnt = (double)Mi * (double)Mj;
  const double den = 1e-6 + cnt;
  if (Mi == 0 || Mj == 0) return 0.0;

  std::vector<double> bound2((size_t)K + 1u);
  for (int k = 0; k <= K; ++k) { const double b = 32.0 * k / K; bound2[(size_t)k] = b * b; }

  std::vector<double> tXp(Mj * 3), tXt(Mj * 3);
  for (size_t v = 0; v < Mj; ++v) {
    const size_t c = (size_t)F.centre[(size_t)tjIdx[v]] * 3;
    for (int q = 0; q < 3; ++q) {
      tXp[v * 3 + (size_t)q] = x[c + (size_t)q];
      tXt[v * 3 + (size_t)q] = xt[c + (size_t)q];
    }
  }

  const double sc = scale / den;
  const double invStep = (double)K / 32.0;
  const double b1 = bound2[1], bLast = bound2[(size_t)K - 1u];
  const double* const b2p = bound2.data();
  auto evalRow = [&](size_t u, double* ceRow, double* sumPtr) {
    const int i = fiIdx[u];
    // Hoist frame i's orthonormal basis out of the inner j loop (exact IEEE-754 operations of of3::inFrame).
    const auto bp = detail::Of3FrameBasis::make(x, F.f[(size_t)i]);
    const auto bt = detail::Of3FrameBasis::make(xt, F.f[(size_t)i]);
    const size_t rowBase = (size_t)i * (size_t)n;
    for (size_t v = 0; v < Mj; ++v) {
      const int j = tjIdx[v];
      double a[3], b[3];
      bp.apply(&tXp[v * 3], a);
      bt.apply(&tXt[v * 3], b);
      const double e2 = (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]);
      int bin;
      if (std::isnan(e2) || e2 <= b1) {
        bin = 0;
      } else if (e2 > bLast) {
        bin = K - 1;
      } else {
        int bb = (int)(detail::sqrtNonNeg(e2) * invStep);
        if (bb < 1) bb = 1;
        else if (bb > K - 1) bb = K - 1;
        while (bb < K && e2 > b2p[bb]) ++bb;
        while (bb > 1 && !(e2 > b2p[bb - 1])) --bb;
        bin = bb - 1;
      }
      const size_t ij = rowBase + (size_t)j;
      const double ce = detail::crossEntropyFast(logits + ij * K, K, bin, sc, g ? g + ij * K : nullptr);
      if (ceRow) ceRow[v] = ce;
      else *sumPtr += ce;
    }
  };

  const size_t pairs = Mi * Mj;
  const int maxT = detail::availCpus();
  const int T = (Mi < 16 || pairs < 2048) ? 1 : std::min<int>(maxT, (int)std::min<size_t>(Mi, pairs / 1024));
  if (T <= 1) {
    double sum = 0;
    for (size_t u = 0; u < Mi; ++u) evalRow(u, nullptr, &sum);
    return sum / den;
  }

  thread_local std::vector<double> ceScratch;
  std::vector<double> ceLocal;
  double* ceData = nullptr;
  if (pairs <= (4u << 20)) {
    if (ceScratch.size() < pairs) ceScratch.resize(pairs);
    ceData = ceScratch.data();
  } else {
    ceLocal.resize(pairs);
    ceData = ceLocal.data();
  }
  const size_t chunk = std::max<size_t>(1, std::min<size_t>(8, Mi / ((size_t)T * 4u + 1u)));
  std::atomic<size_t> nextRow{0};
  of3::runLossParts(T, [&](int) {
    while (true) {
      const size_t u0 = nextRow.fetch_add(chunk, std::memory_order_relaxed);
      if (u0 >= Mi) break;
      const size_t u1 = std::min(u0 + chunk, Mi);
      for (size_t u = u0; u < u1; ++u) evalRow(u, ceData + u * Mj, nullptr);
    }
  });
  double sum = 0;
  for (size_t uv = 0; uv < pairs; ++uv) sum += ceData[uv];
  return sum / den;
}

}  // namespace px
