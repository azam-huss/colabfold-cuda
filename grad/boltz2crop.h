// Boltz-2's training crop (BoltzCropper, src/boltz/data/crop/boltz.py in jwohlwend/boltz - the cp branch's copy, which
// fixes the v2 branch's neighbourhood loop): a query token - from the sampled interface, the sampled chain, or a random
// interface or chain of the entry - then every resolved token in order of its distance from it, each bringing the
// residues within a neighbourhood of it along its chain (0-40 tokens a crop, drawn in steps of 2: 0 the residue alone,
// larger a contiguous run - "interpolate between contiguous and spatial crops"), until the next would pass max_tokens
// or max_atoms. Held to cp's own crop by test-boltz2crop + boltz2_crop_oracle.py, which replays its random draws.
//
// A token's fields, as Boltz-2's tokenizer has them: its chain (asym), its residue index (res_idx: every token of a
// residue - a ligand's atoms - shares it), its centre atom's position (CA, C1', a ligand's atom) and whether that atom is
// resolved, its atom count. The entry's interfaces are its chain pairs with resolved atoms within 5 A
// (scripts/process/mmcif.py compute_interfaces); every chain is valid (Boltz's structure.mask). The DNA double-helix
// option is off in Boltz-2's configs and not ported.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if !defined(__CUDACC__)
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif
#endif

namespace b2crop {

struct Token { int asym, res; std::array<double, 3> c; bool resolved; int atoms; };

namespace detail {
// Keep ordinary squared distances unchanged. At either end of the range, shift by a
// power of two before squaring, leaving room to sum three squared components.
inline int distanceExponent(double length) {
  if (length >= std::sqrt(std::numeric_limits<double>::min()) &&
      length <= std::sqrt(std::numeric_limits<double>::max()) / 2) return 0;
  int e = 0;
  if (length > 0 && std::isfinite(length)) std::frexp(length, &e);
  return e;
}
inline double squaredDistance(const std::array<double, 3>& p, const std::array<double, 3>& q, int e) {
  double d2 = 0;
  for (int k = 0; k < 3; ++k) {
    double d = p[k] - q[k];
    if (e) d = std::ldexp(d, -e);
    d2 += d * d;
  }
  return d2;
}

// Sentinel-free open-addressed int -> non-negative int map: packs ((uint32_t)key << 32) | (uint32_t)(val + 1),
// with 0ull representing empty so every 32-bit int (including INT_MIN, -1, 0, INT_MAX) is valid.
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

static inline uint64_t mix64(uint64_t h) noexcept {
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ull;
  h ^= h >> 27;
  h *= 0x94d049bb133111ebull;
  h ^= h >> 31;
  return h;
}

struct ChainRun {
  int cid;
  int start;
  int end;
};

struct IfaceVoxel {
  int64_t key = 0;
  int64_t a = 0, b = 0, c = 0;
  int start = 0;
  int count = 0;
  int firstCid = 0;
  int runStart = 0;
  int runEnd = 0;
  uint64_t chainMask = 0;
  bool multiChain = false;
};

struct ResTok {
  int res;
  int tokIdx;
};

// Exact SIMD contact test between two contiguous SoA atom ranges [s1, e1) and [s2, e2):
// returns true iff exists (i, j) with squared distance <= r2 (bit-identical to squaredDistance with e == 0
// under both contracted FMA and -ffp-contract=off).
inline bool hasContactSoA(const double* cx, const double* cy, const double* cz,
                          int s1, int e1, int s2, int e2, double r2, int e) noexcept {
  if (e == 0) {
    // Keep outer loop on the smaller range so inner SIMD loop has maximum vector width.
    if ((e1 - s1) > (e2 - s2)) {
      std::swap(s1, s2);
      std::swap(e1, e2);
    }
    const double* bx = cx + s2;
    const double* by = cy + s2;
    const double* bz = cz + s2;
    const int n2 = e2 - s2;
    for (int i = s1; i < e1; ++i) {
      const double px = cx[i], py = cy[i], pz = cz[i];
      int j = 0;
#if !defined(__CUDACC__) && defined(__AVX512F__)
      const __m512d vx = _mm512_set1_pd(px), vy = _mm512_set1_pd(py), vz = _mm512_set1_pd(pz);
      const __m512d vr2 = _mm512_set1_pd(r2);
      for (; j + 8 <= n2; j += 8) {
        const __m512d dx = _mm512_sub_pd(vx, _mm512_loadu_pd(bx + j));
        const __m512d dy = _mm512_sub_pd(vy, _mm512_loadu_pd(by + j));
        const __m512d dz = _mm512_sub_pd(vz, _mm512_loadu_pd(bz + j));
#if defined(__GNUC__) || defined(__clang__)
        using v8d = double __attribute__((vector_size(64)));
        v8d vd2 = (v8d)dx * (v8d)dx;
        vd2 += (v8d)dy * (v8d)dy;
        vd2 += (v8d)dz * (v8d)dz;
        const __m512d d2 = (__m512d)vd2;
#else
        const __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
                                         _mm512_mul_pd(dz, dz));
#endif
        if (_mm512_cmp_pd_mask(d2, vr2, _CMP_LE_OQ) != 0) return true;
      }
#elif !defined(__CUDACC__) && defined(__AVX2__)
      const __m256d vx = _mm256_set1_pd(px), vy = _mm256_set1_pd(py), vz = _mm256_set1_pd(pz);
      const __m256d vr2 = _mm256_set1_pd(r2);
      for (; j + 4 <= n2; j += 4) {
        const __m256d dx = _mm256_sub_pd(vx, _mm256_loadu_pd(bx + j));
        const __m256d dy = _mm256_sub_pd(vy, _mm256_loadu_pd(by + j));
        const __m256d dz = _mm256_sub_pd(vz, _mm256_loadu_pd(bz + j));
#if defined(__GNUC__) || defined(__clang__)
        using v4d = double __attribute__((vector_size(32)));
        v4d vd2 = (v4d)dx * (v4d)dx;
        vd2 += (v4d)dy * (v4d)dy;
        vd2 += (v4d)dz * (v4d)dz;
        const __m256d d2 = (__m256d)vd2;
#else
        const __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
                                         _mm256_mul_pd(dz, dz));
#endif
        if (_mm256_movemask_pd(_mm256_cmp_pd(d2, vr2, _CMP_LE_OQ)) != 0) return true;
      }
#elif !defined(__CUDACC__) && defined(__ARM_NEON) && defined(__aarch64__)
      const float64x2_t vx = vdupq_n_f64(px), vy = vdupq_n_f64(py), vz = vdupq_n_f64(pz);
      const float64x2_t vr2 = vdupq_n_f64(r2);
      for (; j + 2 <= n2; j += 2) {
        const float64x2_t dx = vsubq_f64(vx, vld1q_f64(bx + j));
        const float64x2_t dy = vsubq_f64(vy, vld1q_f64(by + j));
        const float64x2_t dz = vsubq_f64(vz, vld1q_f64(bz + j));
#if defined(__GNUC__) || defined(__clang__)
        using v2d = double __attribute__((vector_size(16)));
        v2d vd2 = (v2d)dx * (v2d)dx;
        vd2 += (v2d)dy * (v2d)dy;
        vd2 += (v2d)dz * (v2d)dz;
        const float64x2_t d2 = (float64x2_t)vd2;
#else
        const float64x2_t d2 = vaddq_f64(vaddq_f64(vmulq_f64(dx, dx), vmulq_f64(dy, dy)), vmulq_f64(dz, dz));
#endif
        const uint64x2_t cmp = vcleq_f64(d2, vr2);
        if ((vgetq_lane_u64(cmp, 0) | vgetq_lane_u64(cmp, 1)) != 0ull) return true;
      }
#endif
      for (; j < n2; ++j) {
        const double dx = px - bx[j], dy = py - by[j], dz = pz - bz[j];
        double d2 = dx * dx;
        d2 += dy * dy;
        d2 += dz * dz;
        if (d2 <= r2) return true;
      }
    }
    return false;
  }
  for (int i = s1; i < e1; ++i) {
    const std::array<double, 3> pi{cx[i], cy[i], cz[i]};
    for (int j = s2; j < e2; ++j) {
      if (squaredDistance(pi, {cx[j], cy[j], cz[j]}, e) <= r2) return true;
    }
  }
  return false;
}

// Core interface finder operating on compact finite SoA arrays (px, py, pz, pcid) with C distinct chains in rawChain.
inline std::vector<std::pair<int, int>> interfacesCore(const double* px, const double* py, const double* pz,
                                                       const int* pcid, size_t nFin, const std::vector<int>& rawChain,
                                                       double cutoff, int e, double r2) {
  const size_t C = rawChain.size();
  if (C < 2 || nFin < 2) return {};

  // For C <= 512, compute chain AABBs in one linear pass to prune non-overlapping chains & interior atoms early.
  const bool useAabb = (C <= 512 && e == 0 && cutoff > 1e-100 && cutoff < 1e100);
  const bool useMask64 = (C <= 64);
  std::vector<uint64_t> needMask(useMask64 ? C : 0u, 0ull);
  std::vector<double> ovMinX, ovMaxX, ovMinY, ovMaxY, ovMinZ, ovMaxZ;
  std::vector<uint8_t> chainActive;
  int remainingPotentialPairs = -1;

  const bool densePairs = (C <= 2048);
  std::vector<uint8_t> pairMat(densePairs ? C * C : 0u, 0u);
  std::vector<uint64_t> pairHash;
  size_t pairHashMask = 0;
  if (!densePairs) {
    size_t pcap = 1024;
    while (pcap < C * 8u) pcap <<= 1;
    pairHash.assign(pcap, 0ull);
    pairHashMask = pcap - 1;
  }

  double maxAbsCoord = 0.0;
  if (useAabb) {
    constexpr double INF = std::numeric_limits<double>::infinity();
    std::vector<double> minX(C, INF), maxX(C, -INF), minY(C, INF), maxY(C, -INF), minZ(C, INF), maxZ(C, -INF);
    for (size_t i = 0; i < nFin; ++i) {
      const int c = pcid[i];
      const double x = px[i], y = py[i], z = pz[i];
      if (x < minX[(size_t)c]) minX[(size_t)c] = x;
      if (x > maxX[(size_t)c]) maxX[(size_t)c] = x;
      if (y < minY[(size_t)c]) minY[(size_t)c] = y;
      if (y > maxY[(size_t)c]) maxY[(size_t)c] = y;
      if (z < minZ[(size_t)c]) minZ[(size_t)c] = z;
      if (z > maxZ[(size_t)c]) maxZ[(size_t)c] = z;
    }
    for (size_t c = 0; c < C; ++c) {
      if (minX[c] <= maxX[c]) {
        maxAbsCoord = std::max(maxAbsCoord, std::max(std::fabs(minX[c]), std::fabs(maxX[c])));
        maxAbsCoord = std::max(maxAbsCoord, std::max(std::fabs(minY[c]), std::fabs(maxY[c])));
        maxAbsCoord = std::max(maxAbsCoord, std::max(std::fabs(minZ[c]), std::fabs(maxZ[c])));
      }
    }
    // Expand tolerance slightly so floating-point addition never drops a boundary contact.
    const double pad = cutoff * 1.000001 + 1e-12;
    ovMinX.assign(C, INF); ovMaxX.assign(C, -INF);
    ovMinY.assign(C, INF); ovMaxY.assign(C, -INF);
    ovMinZ.assign(C, INF); ovMaxZ.assign(C, -INF);
    chainActive.assign(C, 0);
    remainingPotentialPairs = 0;
    for (size_t c1 = 0; c1 < C; ++c1) {
      if (!(minX[c1] <= maxX[c1])) continue;
      for (size_t c2 = c1 + 1; c2 < C; ++c2) {
        if (!(minX[c2] <= maxX[c2])) continue;
        const bool ov = (maxX[c1] + pad >= minX[c2] && maxX[c2] + pad >= minX[c1] &&
                         maxY[c1] + pad >= minY[c2] && maxY[c2] + pad >= minY[c1] &&
                         maxZ[c1] + pad >= minZ[c2] && maxZ[c2] + pad >= minZ[c1]);
        if (ov) {
          ++remainingPotentialPairs;
          chainActive[c1] = 1;
          chainActive[c2] = 1;
          if (useMask64) {
            needMask[c1] |= (1ull << c2);
            needMask[c2] |= (1ull << c1);
          }
          // Expand each chain's overlap box with the intersection of the other chain's padded AABB.
          const double xLo1 = std::max(minX[c1], minX[c2] - pad), xHi1 = std::min(maxX[c1], maxX[c2] + pad);
          const double yLo1 = std::max(minY[c1], minY[c2] - pad), yHi1 = std::min(maxY[c1], maxY[c2] + pad);
          const double zLo1 = std::max(minZ[c1], minZ[c2] - pad), zHi1 = std::min(maxZ[c1], maxZ[c2] + pad);
          if (xLo1 < ovMinX[c1]) ovMinX[c1] = xLo1;
          if (xHi1 > ovMaxX[c1]) ovMaxX[c1] = xHi1;
          if (yLo1 < ovMinY[c1]) ovMinY[c1] = yLo1;
          if (yHi1 > ovMaxY[c1]) ovMaxY[c1] = yHi1;
          if (zLo1 < ovMinZ[c1]) ovMinZ[c1] = zLo1;
          if (zHi1 > ovMaxZ[c1]) ovMaxZ[c1] = zHi1;

          const double xLo2 = std::max(minX[c2], minX[c1] - pad), xHi2 = std::min(maxX[c2], maxX[c1] + pad);
          const double yLo2 = std::max(minY[c2], minY[c1] - pad), yHi2 = std::min(maxY[c2], maxY[c1] + pad);
          const double zLo2 = std::max(minZ[c2], minZ[c1] - pad), zHi2 = std::min(maxZ[c2], maxZ[c1] + pad);
          if (xLo2 < ovMinX[c2]) ovMinX[c2] = xLo2;
          if (xHi2 > ovMaxX[c2]) ovMaxX[c2] = xHi2;
          if (yLo2 < ovMinY[c2]) ovMinY[c2] = yLo2;
          if (yHi2 > ovMaxY[c2]) ovMaxY[c2] = yHi2;
          if (zLo2 < ovMinZ[c2]) ovMinZ[c2] = zLo2;
          if (zHi2 > ovMaxZ[c2]) ovMaxZ[c2] = zHi2;
        } else if (densePairs) {
          // Mark non-overlapping pairs as already ruled out so hasPair skips them in O(1).
          pairMat[c1 * C + c2] = 1;
          pairMat[c2 * C + c1] = 1;
        }
      }
    }
    if (remainingPotentialPairs == 0) return {};
  } else {
    if (useMask64) {
      const uint64_t allBits = (C == 64) ? ~0ull : ((1ull << C) - 1ull);
      for (size_t c = 0; c < C; ++c) needMask[c] = allBits ^ (1ull << c);
    }
    if (e == 0 && cutoff > 1e-100 && cutoff < 1e100) {
      for (size_t i = 0; i < nFin; ++i) {
        maxAbsCoord = std::max(maxAbsCoord, std::max(std::fabs(px[i]), std::max(std::fabs(py[i]), std::fabs(pz[i]))));
      }
    }
  }

  // Compute global overlap bounding box (when useAabb) so we can decide dense vs hash grid in one pass without candA/B/C.
  double gMinX = std::numeric_limits<double>::infinity(), gMaxX = -std::numeric_limits<double>::infinity();
  double gMinY = std::numeric_limits<double>::infinity(), gMaxY = -std::numeric_limits<double>::infinity();
  double gMinZ = std::numeric_limits<double>::infinity(), gMaxZ = -std::numeric_limits<double>::infinity();
  if (useAabb) {
    for (size_t c = 0; c < C; ++c) {
      if (!chainActive[c]) continue;
      if (ovMinX[c] < gMinX) gMinX = ovMinX[c];
      if (ovMaxX[c] > gMaxX) gMaxX = ovMaxX[c];
      if (ovMinY[c] < gMinY) gMinY = ovMinY[c];
      if (ovMaxY[c] > gMaxY) gMaxY = ovMaxY[c];
      if (ovMinZ[c] < gMinZ) gMinZ = ovMinZ[c];
      if (ovMaxZ[c] > gMaxZ) gMaxZ = ovMaxZ[c];
    }
  } else {
    for (size_t i = 0; i < nFin; ++i) {
      const double x = px[i], y = py[i], z = pz[i];
      if (x < gMinX) gMinX = x;
      if (x > gMaxX) gMaxX = x;
      if (y < gMinY) gMinY = y;
      if (y > gMaxY) gMaxY = y;
      if (z < gMinZ) gMinZ = z;
      if (z > gMaxZ) gMaxZ = z;
    }
  }

  // Use multiplication by invCell = 1 / (cutoff * 1.001) when coordinates are safely within 1e9 * cutoff;
  // every pair with |p - q| <= cutoff is guaranteed to lie within adjacent 3x3x3 cells (10,000x ULP margin).
  const bool useInvMul = (e == 0 && cutoff > 1e-100 && cutoff < 1e100 && maxAbsCoord < 1e9 * cutoff);
  const double invCell = useInvMul ? (1.0 / (cutoff * 1.001)) : 0.0;
  auto cellOf = [&](double v) noexcept -> int64_t {
    return useInvMul ? (int64_t)std::floor(v * invCell) : (int64_t)std::floor(v / cutoff);
  };
  auto keyOf = [](int64_t a, int64_t b, int64_t c) noexcept -> int64_t {
    return (a & 0x1fffff) | ((b & 0x1fffff) << 21) | ((c & 0x1fffff) << 42);
  };

  const int64_t minA = cellOf(gMinX), maxA = cellOf(gMaxX);
  const int64_t minB = cellOf(gMinY), maxB = cellOf(gMaxY);
  const int64_t minC = cellOf(gMinZ), maxC = cellOf(gMaxZ);

  // Use a flat 3D L1-resident grid when the bounding box is compact (zero hashing), else open-addressed hash table.
  const int64_t dxSpan = (maxA >= minA && (uint64_t)(maxA - minA) < 4096ull) ? (maxA - minA + 3) : 0;
  const int64_t dySpan = (maxB >= minB && (uint64_t)(maxB - minB) < 4096ull) ? (maxB - minB + 3) : 0;
  const int64_t dzSpan = (maxC >= minC && (uint64_t)(maxC - minC) < 4096ull) ? (maxC - minC + 3) : 0;
  const bool useDenseGrid = (dxSpan > 0 && dySpan > 0 && dzSpan > 0 &&
                             dxSpan * dySpan <= 262144 && dxSpan * dySpan * dzSpan <= 262144);

  std::vector<IfaceVoxel> buckets;
  buckets.reserve(std::min<size_t>(nFin, 4096));
  std::vector<uint32_t> candIdx;
  candIdx.reserve(nFin);
  std::vector<int> candBucket;
  candBucket.reserve(nFin);

  std::vector<int> denseGrid;
  std::vector<uint32_t> htab;
  size_t hmask = 0;
  int64_t strideY = 0, strideX = 0;

  if (useDenseGrid) {
    strideY = dzSpan;
    strideX = dySpan * dzSpan;
    denseGrid.assign((size_t)(dxSpan * dySpan * dzSpan), -1);
    auto insertDense = [&](size_t i, int cid, double x, double y, double z) {
      const int64_t ca = cellOf(x), cb = cellOf(y), cc = cellOf(z);
      const size_t gPos = (size_t)((ca - minA + 1) * strideX + (cb - minB + 1) * strideY + (cc - minC + 1));
      int bid = denseGrid[gPos];
      if (bid < 0) {
        bid = (int)buckets.size();
        denseGrid[gPos] = bid;
        IfaceVoxel bk;
        bk.key = (int64_t)gPos;
        bk.a = ca; bk.b = cb; bk.c = cc;
        bk.count = 1;
        bk.firstCid = cid;
        bk.chainMask = useMask64 ? (1ull << cid) : 0ull;
        buckets.push_back(bk);
      } else {
        auto& bk = buckets[(size_t)bid];
        ++bk.count;
        if (bk.firstCid != cid) bk.multiChain = true;
        if (useMask64) bk.chainMask |= (1ull << cid);
      }
      candIdx.push_back((uint32_t)i);
      candBucket.push_back(bid);
    };
    if (useAabb) {
      for (size_t i = 0; i < nFin; ++i) {
        const int c = pcid[i];
        if (!chainActive[(size_t)c]) continue;
        const double x = px[i], y = py[i], z = pz[i];
        if (x < ovMinX[(size_t)c] || x > ovMaxX[(size_t)c] ||
            y < ovMinY[(size_t)c] || y > ovMaxY[(size_t)c] ||
            z < ovMinZ[(size_t)c] || z > ovMaxZ[(size_t)c]) continue;
        insertDense(i, c, x, y, z);
      }
    } else {
      for (size_t i = 0; i < nFin; ++i) insertDense(i, pcid[i], px[i], py[i], pz[i]);
    }
  } else {
    size_t hcap = 32;
    while (hcap < nFin * 2u + 16u) hcap <<= 1;
    hmask = hcap - 1;
    htab.assign(hcap, 0u);
    auto insertHash = [&](size_t i, int cid, double x, double y, double z) {
      const int64_t ca = cellOf(x), cb = cellOf(y), cc = cellOf(z);
      const int64_t key = keyOf(ca, cb, cc);
      size_t pos = (size_t)mix64((uint64_t)key) & hmask;
      int bid = -1;
      while (true) {
        const uint32_t slot = htab[pos];
        if (slot == 0u) {
          bid = (int)buckets.size();
          htab[pos] = (uint32_t)(bid + 1);
          IfaceVoxel bk;
          bk.key = key;
          bk.a = ca; bk.b = cb; bk.c = cc;
          bk.count = 1;
          bk.firstCid = cid;
          bk.chainMask = useMask64 ? (1ull << cid) : 0ull;
          buckets.push_back(bk);
          break;
        }
        auto& bk = buckets[(size_t)(slot - 1u)];
        if (bk.key == key) {
          bid = (int)(slot - 1u);
          ++bk.count;
          if (bk.firstCid != cid) bk.multiChain = true;
          if (useMask64) bk.chainMask |= (1ull << cid);
          break;
        }
        pos = (pos + 1) & hmask;
      }
      candIdx.push_back((uint32_t)i);
      candBucket.push_back(bid);
    };
    if (useAabb) {
      for (size_t i = 0; i < nFin; ++i) {
        const int c = pcid[i];
        if (!chainActive[(size_t)c]) continue;
        const double x = px[i], y = py[i], z = pz[i];
        if (x < ovMinX[(size_t)c] || x > ovMaxX[(size_t)c] ||
            y < ovMinY[(size_t)c] || y > ovMaxY[(size_t)c] ||
            z < ovMinZ[(size_t)c] || z > ovMaxZ[(size_t)c]) continue;
        insertHash(i, c, x, y, z);
      }
    } else {
      for (size_t i = 0; i < nFin; ++i) insertHash(i, pcid[i], px[i], py[i], pz[i]);
    }
  }
  const size_t nCand = candIdx.size();
  if (nCand < 2) return {};

  // Scatter into contiguous SoA voxel storage (cellX, cellY, cellZ, cellCid) and build per-chain runs for multi-chain voxels.
  int off = 0;
  for (auto& bk : buckets) {
    bk.start = off;
    off += bk.count;
    bk.count = 0;
  }
  std::vector<double> cellX(nCand), cellY(nCand), cellZ(nCand);
  std::vector<int> cellCid(nCand);
  for (size_t k = 0; k < nCand; ++k) {
    auto& bk = buckets[(size_t)candBucket[k]];
    const int dst = bk.start + bk.count++;
    const uint32_t idx = candIdx[k];
    cellX[(size_t)dst] = px[idx];
    cellY[(size_t)dst] = py[idx];
    cellZ[(size_t)dst] = pz[idx];
    cellCid[(size_t)dst] = pcid[idx];
  }

  // Group multi-chain voxels by cid so each voxel-pair checks O(chains_in_v1 * chains_in_v2) instead of O(atoms1 * atoms2).
  std::vector<ChainRun> voxelRuns;
  voxelRuns.reserve(buckets.size() * 2);
  std::vector<int> tmpOrder;
  std::vector<double> tmpX, tmpY, tmpZ;
  std::vector<int> tmpC;
  for (auto& bk : buckets) {
    if (!bk.multiChain) continue;
    const int s = bk.start, end = bk.start + bk.count;
    bool sortedByCid = true;
    for (int p = s + 1; p < end; ++p) {
      if (cellCid[(size_t)p] < cellCid[(size_t)(p - 1)]) { sortedByCid = false; break; }
    }
    if (!sortedByCid) {
      const int cnt = bk.count;
      tmpOrder.resize((size_t)cnt);
      for (int i = 0; i < cnt; ++i) tmpOrder[(size_t)i] = s + i;
      std::sort(tmpOrder.begin(), tmpOrder.end(), [&](int u, int v) { return cellCid[(size_t)u] < cellCid[(size_t)v]; });
      tmpX.resize((size_t)cnt); tmpY.resize((size_t)cnt); tmpZ.resize((size_t)cnt); tmpC.resize((size_t)cnt);
      for (int i = 0; i < cnt; ++i) {
        const int src = tmpOrder[(size_t)i];
        tmpX[(size_t)i] = cellX[(size_t)src];
        tmpY[(size_t)i] = cellY[(size_t)src];
        tmpZ[(size_t)i] = cellZ[(size_t)src];
        tmpC[(size_t)i] = cellCid[(size_t)src];
      }
      for (int i = 0; i < cnt; ++i) {
        cellX[(size_t)(s + i)] = tmpX[(size_t)i];
        cellY[(size_t)(s + i)] = tmpY[(size_t)i];
        cellZ[(size_t)(s + i)] = tmpZ[(size_t)i];
        cellCid[(size_t)(s + i)] = tmpC[(size_t)i];
      }
    }
    bk.runStart = (int)voxelRuns.size();
    for (int p = s; p < end;) {
      const int c0 = cellCid[(size_t)p];
      int q = p + 1;
      while (q < end && cellCid[(size_t)q] == c0) ++q;
      voxelRuns.push_back({c0, p, q});
      p = q;
    }
    bk.runEnd = (int)voxelRuns.size();
  }

  std::vector<std::pair<int, int>> out;
  out.reserve(std::min<size_t>(C * 4u, 256u));

  auto hasPair = [&](int c1, int c2) noexcept -> bool {
    if (useMask64) return ((needMask[(size_t)c1] >> c2) & 1ull) == 0ull;
    if (densePairs) return pairMat[(size_t)c1 * C + (size_t)c2] != 0;
    const uint32_t lo = (uint32_t)std::min(c1, c2), hi = (uint32_t)std::max(c1, c2);
    const uint64_t pk = ((uint64_t)(lo + 1u) << 32) | (uint64_t)(hi + 1u);
    size_t pos = (size_t)mix64(pk) & pairHashMask;
    while (true) {
      const uint64_t s = pairHash[pos];
      if (s == 0ull) return false;
      if (s == pk) return true;
      pos = (pos + 1) & pairHashMask;
    }
  };
  auto insertPairKey = [&](uint64_t pk) {
    size_t pos = (size_t)mix64(pk) & pairHashMask;
    while (pairHash[pos] != 0ull && pairHash[pos] != pk) pos = (pos + 1) & pairHashMask;
    pairHash[pos] = pk;
  };
  auto recordPair = [&](int c1, int c2) {
    if (useMask64) {
      needMask[(size_t)c1] &= ~(1ull << c2);
      needMask[(size_t)c2] &= ~(1ull << c1);
    }
    if (densePairs) {
      pairMat[(size_t)c1 * C + (size_t)c2] = 1;
      pairMat[(size_t)c2 * C + (size_t)c1] = 1;
    } else {
      const uint32_t lo = (uint32_t)std::min(c1, c2), hi = (uint32_t)std::max(c1, c2);
      const uint64_t pk = ((uint64_t)(lo + 1u) << 32) | (uint64_t)(hi + 1u);
      if (out.size() >= pairHash.size() / 2) {
        if (pairHash.size() > pairHash.max_size() / 2) throw std::length_error("Too many chain pairs");
        std::vector<uint64_t> old(pairHash.size() * 2, 0ull);
        pairHash.swap(old);
        pairHashMask = pairHash.size() - 1;
        for (uint64_t k : old) if (k) insertPairKey(k);
      }
      insertPairKey(pk);
    }
    if (remainingPotentialPairs > 0) --remainingPotentialPairs;
    const int ch1 = rawChain[(size_t)c1], ch2 = rawChain[(size_t)c2];
    out.push_back({std::min(ch1, ch2), std::max(ch1, ch2)});
  };

  static constexpr int64_t HALF_OFFS[13][3] = {
      {0, 0, 1},  {0, 1, -1}, {0, 1, 0},  {0, 1, 1},
      {1, -1, -1},{1, -1, 0}, {1, -1, 1}, {1, 0, -1}, {1, 0, 0},
      {1, 0, 1},  {1, 1, -1}, {1, 1, 0},  {1, 1, 1},
  };
  int64_t denseOffs[13];
  if (useDenseGrid) {
    for (int d = 0; d < 13; ++d) {
      denseOffs[d] = HALF_OFFS[d][0] * strideX + HALF_OFFS[d][1] * strideY + HALF_OFFS[d][2];
    }
  }

  const double *cxPtr = cellX.data(), *cyPtr = cellY.data(), *czPtr = cellZ.data();
  const size_t nBuckets = buckets.size();

  for (size_t bIdx = 0; bIdx < nBuckets; ++bIdx) {
    if (remainingPotentialPairs == 0) break;
    const auto& bk = buckets[bIdx];

    // Intra-voxel chain-run pairs (only when >= 2 chains share this cell).
    if (bk.multiChain) {
      for (int r1 = bk.runStart; r1 < bk.runEnd; ++r1) {
        const auto& run1 = voxelRuns[(size_t)r1];
        if (useMask64 && (needMask[(size_t)run1.cid] & bk.chainMask) == 0ull) continue;
        for (int r2Idx = r1 + 1; r2Idx < bk.runEnd; ++r2Idx) {
          const auto& run2 = voxelRuns[(size_t)r2Idx];
          if (hasPair(run1.cid, run2.cid)) continue;
          if (hasContactSoA(cxPtr, cyPtr, czPtr, run1.start, run1.end, run2.start, run2.end, r2, e)) {
            recordPair(run1.cid, run2.cid);
          }
        }
      }
      if (remainingPotentialPairs == 0) break;
    }

    // 13 positive half-space neighbor voxels.
    for (int d = 0; d < 13; ++d) {
      int nbIdx = -1;
      if (useDenseGrid) {
        nbIdx = denseGrid[(size_t)(bk.key + denseOffs[d])];
      } else {
        const int64_t nk = keyOf(bk.a + HALF_OFFS[d][0], bk.b + HALF_OFFS[d][1], bk.c + HALF_OFFS[d][2]);
        if (nk == bk.key) continue;
        size_t pos = (size_t)mix64((uint64_t)nk) & hmask;
        while (true) {
          const uint32_t slot = htab[pos];
          if (slot == 0u) break;
          if (buckets[(size_t)(slot - 1u)].key == nk) {
            nbIdx = (int)(slot - 1u);
            break;
          }
          pos = (pos + 1) & hmask;
        }
      }
      if (nbIdx < 0) continue;
      const auto& nb = buckets[(size_t)nbIdx];

      if (!bk.multiChain && !nb.multiChain) {
        const int c1 = bk.firstCid, c2 = nb.firstCid;
        if (c1 == c2 || hasPair(c1, c2)) continue;
        if (hasContactSoA(cxPtr, cyPtr, czPtr, bk.start, bk.start + bk.count, nb.start, nb.start + nb.count, r2, e)) {
          recordPair(c1, c2);
        }
      } else if (!bk.multiChain) {
        const int c1 = bk.firstCid;
        if (useMask64 && (needMask[(size_t)c1] & nb.chainMask) == 0ull) continue;
        for (int r2Idx = nb.runStart; r2Idx < nb.runEnd; ++r2Idx) {
          const auto& run2 = voxelRuns[(size_t)r2Idx];
          if (c1 == run2.cid || hasPair(c1, run2.cid)) continue;
          if (hasContactSoA(cxPtr, cyPtr, czPtr, bk.start, bk.start + bk.count, run2.start, run2.end, r2, e)) {
            recordPair(c1, run2.cid);
          }
        }
      } else if (!nb.multiChain) {
        const int c2 = nb.firstCid;
        if (useMask64 && (needMask[(size_t)c2] & bk.chainMask) == 0ull) continue;
        for (int r1 = bk.runStart; r1 < bk.runEnd; ++r1) {
          const auto& run1 = voxelRuns[(size_t)r1];
          if (run1.cid == c2 || hasPair(run1.cid, c2)) continue;
          if (hasContactSoA(cxPtr, cyPtr, czPtr, run1.start, run1.end, nb.start, nb.start + nb.count, r2, e)) {
            recordPair(run1.cid, c2);
          }
        }
      } else {
        for (int r1 = bk.runStart; r1 < bk.runEnd; ++r1) {
          const auto& run1 = voxelRuns[(size_t)r1];
          if (useMask64 && (needMask[(size_t)run1.cid] & nb.chainMask) == 0ull) continue;
          for (int r2Idx = nb.runStart; r2Idx < nb.runEnd; ++r2Idx) {
            const auto& run2 = voxelRuns[(size_t)r2Idx];
            if (run1.cid == run2.cid || hasPair(run1.cid, run2.cid)) continue;
            if (hasContactSoA(cxPtr, cyPtr, czPtr, run1.start, run1.end, run2.start, run2.end, r2, e)) {
              recordPair(run1.cid, run2.cid);
            }
          }
        }
      }
    }
  }

  std::sort(out.begin(), out.end());
  return out;
}

}  // namespace detail

// the chain pairs (low, high) with present atoms within `cutoff` of each other - a 5 A grid
inline std::vector<std::pair<int, int>> interfaces(const std::vector<std::array<double, 3>>& x, const std::vector<int>& chain,
                                                   double cutoff = 5.0) {
  if (!(cutoff > 0.0) || !std::isfinite(cutoff)) return {};
  const size_t n = std::min(x.size(), chain.size());
  if (n < 2) return {};

  const int e = detail::distanceExponent(cutoff);
  const double radius = e ? std::ldexp(cutoff, -e) : cutoff;
  const double r2 = radius * radius;
  const double safeLim = (e == 0 && cutoff > 1e-100 && cutoff < 1e100) ? (cutoff * 0.999e15) : -1.0;

  auto finitePt = [&](const std::array<double, 3>& p) noexcept {
    const double ax = std::fabs(p[0]), ay = std::fabs(p[1]), az = std::fabs(p[2]);
    if (safeLim > 0.0 && ax < safeLim && ay < safeLim && az < safeLim) return true;
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]) &&
           std::fabs(p[0] / cutoff) < 1e15 && std::fabs(p[1] / cutoff) < 1e15 && std::fabs(p[2] / cutoff) < 1e15;
  };

  detail::FlatIntMap chainMap;
  chainMap.init(64);
  std::vector<int> rawChain;
  int lastChain = 0, lastCid = -1;

  std::vector<double> px, py, pz;
  std::vector<int> pcid;
  px.reserve(n); py.reserve(n); pz.reserve(n); pcid.reserve(n);

  for (size_t i = 0; i < n; ++i) {
    if (!finitePt(x[i])) continue;
    const int ch = chain[i];
    int cid;
    if (lastCid >= 0 && ch == lastChain) {
      cid = lastCid;
    } else {
      if ((rawChain.size() + 1) * 2 >= chainMap.slots.size()) {
        detail::FlatIntMap grown;
        grown.init((rawChain.size() + 1) * 2);
        for (size_t u = 0; u < rawChain.size(); ++u) {
          bool ins = false;
          grown.findOrInsert(rawChain[u], (int)u, ins);
        }
        chainMap = std::move(grown);
      }
      bool ins = false;
      cid = chainMap.findOrInsert(ch, (int)rawChain.size(), ins);
      if (ins) rawChain.push_back(ch);
      lastChain = ch;
      lastCid = cid;
    }
    px.push_back(x[i][0]);
    py.push_back(x[i][1]);
    pz.push_back(x[i][2]);
    pcid.push_back(cid);
  }

  return detail::interfacesCore(px.data(), py.data(), pz.data(), pcid.data(), px.size(), rawChain, cutoff, e, r2);
}

// an entry's tokens and interfaces from the trainer's layout: [n] chains and residue indices, each token's centre slot
// (b2::Layout's, -1 for none) and its existing slots, the truth and its resolved mask by slot
struct Entry { std::vector<Token> tok; std::vector<int> chains; std::vector<std::pair<int, int>> ifaces; };
inline Entry entry(int n, int dense, const int* asym, const int* res, const std::vector<int>& center, const std::vector<char>& exists,
                   const std::vector<double>& xt, const std::vector<double>& gm) {
  Entry E;
  if (n <= 0) return E;
  E.tok.resize((size_t)n);

  constexpr double CUTOFF = 5.0;
  constexpr double SAFE_LIM = CUTOFF * 0.999e15;
  const size_t estAtoms = (size_t)n * (size_t)std::max(1, std::min(dense, 8));
  std::vector<double> px, py, pz;
  std::vector<int> pcid;
  px.reserve(estAtoms); py.reserve(estAtoms); pz.reserve(estAtoms); pcid.reserve(estAtoms);

  detail::FlatIntMap seenChains;
  seenChains.init(64);
  int lastAsym = 0, lastCid = -1;

  const char* exData = exists.data();
  const double* xtData = xt.data();
  const double* gmData = gm.data();

  for (int t = 0; t < n; ++t) {
    const int a = asym[t];
    int cid;
    if (lastCid >= 0 && a == lastAsym) {
      cid = lastCid;
    } else {
      if ((E.chains.size() + 1) * 2 >= seenChains.slots.size()) {
        detail::FlatIntMap grown;
        grown.init((E.chains.size() + 1) * 2);
        for (size_t u = 0; u < E.chains.size(); ++u) {
          bool ins = false;
          grown.findOrInsert(E.chains[u], (int)u, ins);
        }
        seenChains = std::move(grown);
      }
      bool ins = false;
      cid = seenChains.findOrInsert(a, (int)E.chains.size(), ins);
      if (ins) E.chains.push_back(a);
      lastAsym = a;
      lastCid = cid;
    }

    Token k{a, res[t], {0, 0, 0}, false, 0};
    const int c = center[(size_t)t];
    if (c >= 0) {
      const size_t c3 = (size_t)c * 3;
      k.c = {xtData[c3], xtData[c3 + 1], xtData[c3 + 2]};
      k.resolved = gmData[(size_t)c] > 0;
    }
    const size_t base = (size_t)t * (size_t)dense;
    for (int s = 0; s < dense; ++s) {
      const size_t i = base + (size_t)s;
      if (!exData[i]) continue;
      ++k.atoms;
      if (gmData[i] > 0) {
        const size_t i3 = i * 3;
        const double x0 = xtData[i3], x1 = xtData[i3 + 1], x2 = xtData[i3 + 2];
        const double ax = std::fabs(x0), ay = std::fabs(x1), az = std::fabs(x2);
        const bool fin = (ax < SAFE_LIM && ay < SAFE_LIM && az < SAFE_LIM) ||
                         (std::isfinite(x0) && std::isfinite(x1) && std::isfinite(x2) &&
                          std::fabs(x0 / CUTOFF) < 1e15 && std::fabs(x1 / CUTOFF) < 1e15 &&
                          std::fabs(x2 / CUTOFF) < 1e15);
        if (fin) {
          px.push_back(x0);
          py.push_back(x1);
          pz.push_back(x2);
          pcid.push_back(cid);
        }
      }
    }
    E.tok[(size_t)t] = k;
  }

  E.ifaces = detail::interfacesCore(px.data(), py.data(), pz.data(), pcid.data(), px.size(), E.chains, CUTOFF, 0, 25.0);
  return E;
}

inline double dist(const std::array<double, 3>& p, const std::array<double, 3>& q) {
  const double dx = p[0] - q[0], dy = p[1] - q[1], dz = p[2] - q[2];
  const double ax = std::fabs(dx), ay = std::fabs(dy), az = std::fabs(dz);
  const double largest = std::max(ax, std::max(ay, az));
  // 0x1p-511 == sqrt(DBL_MIN) and 0x1p510 < sqrt(DBL_MAX)/2: distanceExponent(largest) is identically 0 here.
  if (largest == 0.0 || (largest >= 0x1p-511 && largest <= 0x1p510)) {
    return std::sqrt(dx * dx + dy * dy + dz * dz);
  }
  const int e = detail::distanceExponent(largest);
  const double d = std::sqrt(detail::squaredDistance(p, q, e));
  return e ? std::ldexp(d, e) : d;
}

// the crop: the kept tokens' indices, ascending. `draw(n)` is a uniform draw in [0, n) - numpy's randint(n), and
// choice(list) as list[randint(len)]; `chain` / `iface` the sampler's chain or interface (-1 / {-1, -1}: none).
// Throws where Boltz raises.
inline std::vector<int> crop(const Entry& E,
                             int maxTokens, int maxAtoms, const std::function<int(int)>& draw, int chain = -1,
                             std::pair<int, int> iface = {-1, -1}, int minNeighbourhood = 0, int maxNeighbourhood = 40) {
  const auto& tok = E.tok;
  const auto& chains = E.chains;
  const auto& ifaces = E.ifaces;
  if (minNeighbourhood > maxNeighbourhood) throw std::invalid_argument("Empty neighbourhood size range");
  const int nSizes = (int)(((int64_t)maxNeighbourhood - (int64_t)minNeighbourhood) / 2 + 1);
  const int neighbourhood = minNeighbourhood + 2 * draw(nSizes);

  const int n = (int)tok.size();
  if (n <= 0) throw std::runtime_error("No valid tokens in structure");

  // Single pass over tok[0..n-1]: collect resolved tokens AND detect contiguous chain runs with sorted res.
  struct TokRun { int asym, start, end; bool resSorted; };
  std::vector<int> valid;
  valid.reserve((size_t)n);
  detail::FlatIntMap runAsymMap;
  runAsymMap.init(std::max<size_t>(16, chains.size()));
  std::vector<TokRun> runs;
  runs.reserve(std::max<size_t>(16, chains.size()));
  bool contiguousChains = true;

  {
    int curAsym = tok[0].asym;
    int curStart = 0;
    bool curSorted = true;
    bool ins0 = false;
    runAsymMap.findOrInsert(curAsym, 0, ins0);
    if (tok[0].resolved) valid.push_back(0);
    for (int t = 1; t < n; ++t) {
      const auto& tk = tok[(size_t)t];
      if (tk.resolved) valid.push_back(t);
      if (tk.asym == curAsym) {
        if (tk.res < tok[(size_t)(t - 1)].res) curSorted = false;
      } else {
        runs.push_back({curAsym, curStart, t, curSorted});
        curAsym = tk.asym;
        curStart = t;
        curSorted = true;
        if (contiguousChains) {
          if ((runs.size() + 2) * 2 >= runAsymMap.slots.size()) {
            detail::FlatIntMap grown;
            grown.init((runs.size() + 2) * 2);
            for (size_t u = 0; u < runs.size(); ++u) {
              bool gIns = false;
              grown.findOrInsert(runs[u].asym, (int)u, gIns);
            }
            runAsymMap = std::move(grown);
          }
          bool ins = false;
          runAsymMap.findOrInsert(curAsym, (int)runs.size(), ins);
          if (!ins) contiguousChains = false;
        }
      }
    }
    runs.push_back({curAsym, curStart, n, curSorted});
  }
  if (valid.empty()) throw std::runtime_error("No valid tokens in structure");

  auto pickFrom = [&](const std::vector<int>& from) { return from[(size_t)draw((int)from.size())]; };
  auto ofChain = [&](int c) {
    std::vector<int> o;
    if (contiguousChains) {
      const int rid = runAsymMap.find(c);
      if (rid >= 0) {
        const auto& r = runs[(size_t)rid];
        o.reserve((size_t)(r.end - r.start));
        for (int t = r.start; t < r.end; ++t) {
          if (tok[(size_t)t].resolved) o.push_back(t);
        }
      }
      return o;
    }
    for (int t : valid) {
      if (tok[(size_t)t].asym == c) o.push_back(t);
    }
    return o;
  };
  auto pickChain = [&](int c) {
    auto o = ofChain(c);
    return pickFrom(o.empty() ? valid : o);
  };
  auto pickInterface = [&](std::pair<int, int> f) {
    auto a = ofChain(f.first), b = ofChain(f.second);
    if (!a.empty() && b.empty()) return pickFrom(a);
    if (a.empty() && !b.empty()) return pickFrom(b);
    if (a.empty() && b.empty()) return pickFrom(valid);

    const size_t na = a.size(), nb = b.size();
    std::vector<uint8_t> hit15A(na, 0), hit15B(nb, 0), hit20A(na, 0), hit20B(nb, 0);
    bool any15 = false, any20 = false;

    // Check finite coordinates within 1e13 A (guarantees dist(p, q) == sqrt(dx^2 + dy^2 + dz^2) with e == 0).
    constexpr double INF = std::numeric_limits<double>::infinity();
    double bMinX = INF, bMaxX = -INF, bMinY = INF, bMaxY = -INF, bMinZ = INF, bMaxZ = -INF;
    bool fastCoords = true;
    for (size_t ia = 0; ia < na; ++ia) {
      const auto& p = tok[(size_t)a[ia]].c;
      if (!(std::fabs(p[0]) < 1e13 && std::fabs(p[1]) < 1e13 && std::fabs(p[2]) < 1e13)) {
        fastCoords = false;
        break;
      }
    }
    for (size_t jb = 0; jb < nb && fastCoords; ++jb) {
      const auto& p = tok[(size_t)b[jb]].c;
      if (!(std::fabs(p[0]) < 1e13 && std::fabs(p[1]) < 1e13 && std::fabs(p[2]) < 1e13)) {
        fastCoords = false;
        break;
      }
      if (p[0] < bMinX) bMinX = p[0];
      if (p[0] > bMaxX) bMaxX = p[0];
      if (p[1] < bMinY) bMinY = p[1];
      if (p[1] > bMaxY) bMaxY = p[1];
      if (p[2] < bMinZ) bMinZ = p[2];
      if (p[2] > bMaxZ) bMaxZ = p[2];
    }

    // Exact 15 A / 20 A check avoiding std::sqrt except in the 1-ULP strip below 225.0 / 400.0.
    auto checkPairFast = [&](size_t ia, const std::array<double, 3>& pa, size_t jb, const std::array<double, 3>& pb) noexcept {
      const double dx = pa[0] - pb[0], dy = pa[1] - pb[1], dz = pa[2] - pb[2];
      double d2 = dx * dx;
      d2 += dy * dy;
      d2 += dz * dz;
      if (d2 < 224.999999999999 || (d2 <= 225.0 && std::sqrt(d2) < 15.0)) {
        hit15A[ia] = 1; hit15B[jb] = 1; any15 = true;
      } else if (!any15 && (d2 < 399.999999999999 || (d2 <= 400.0 && std::sqrt(d2) < 20.0))) {
        hit20A[ia] = 1; hit20B[jb] = 1; any20 = true;
      }
    };

    if (fastCoords && na * nb > 1024) {
      // Exact 20.0625 A (321/16 > 20.0 A) voxel grid over b (dense 3D grid when compact, hash fallback otherwise).
      constexpr double INV_CELL = 16.0 / 321.0;
      const int64_t cMinX = (int64_t)std::floor(bMinX * INV_CELL), cMaxX = (int64_t)std::floor(bMaxX * INV_CELL);
      const int64_t cMinY = (int64_t)std::floor(bMinY * INV_CELL), cMaxY = (int64_t)std::floor(bMaxY * INV_CELL);
      const int64_t cMinZ = (int64_t)std::floor(bMinZ * INV_CELL), cMaxZ = (int64_t)std::floor(bMaxZ * INV_CELL);
      const int64_t nx = (cMaxX >= cMinX && (uint64_t)(cMaxX - cMinX) < 1024ull) ? (cMaxX - cMinX + 3) : 0;
      const int64_t ny = (cMaxY >= cMinY && (uint64_t)(cMaxY - cMinY) < 1024ull) ? (cMaxY - cMinY + 3) : 0;
      const int64_t nz = (cMaxZ >= cMinZ && (uint64_t)(cMaxZ - cMinZ) < 1024ull) ? (cMaxZ - cMinZ + 3) : 0;
      const bool useDenseB = (nx > 0 && ny > 0 && nz > 0 && nx * ny <= 65536 && nx * ny * nz <= 65536);

      struct BVox { int64_t cx, cy, cz; int start, count; };
      std::vector<BVox> buckets;
      buckets.reserve(nb);
      std::vector<int> bBid(nb, -1);
      std::vector<int> denseB;
      std::vector<uint32_t> htab;
      size_t hmask = 0;
      int64_t sy = 0, sx = 0;

      auto hCell = [](int64_t x, int64_t y, int64_t z) noexcept {
        return detail::mix64((uint64_t)x * 0x9e3779b97f4a7c15ull ^
                             (uint64_t)y * 0xbf58476d1ce4e5b9ull ^
                             (uint64_t)z * 0x94d049bb133111ebull);
      };

      if (useDenseB) {
        sy = nz;
        sx = ny * nz;
        denseB.assign((size_t)(nx * ny * nz), -1);
        for (size_t jb = 0; jb < nb; ++jb) {
          const auto& p = tok[(size_t)b[jb]].c;
          const int64_t cx = (int64_t)std::floor(p[0] * INV_CELL);
          const int64_t cy = (int64_t)std::floor(p[1] * INV_CELL);
          const int64_t cz = (int64_t)std::floor(p[2] * INV_CELL);
          const size_t gp = (size_t)((cx - cMinX + 1) * sx + (cy - cMinY + 1) * sy + (cz - cMinZ + 1));
          int bid = denseB[gp];
          if (bid < 0) {
            bid = (int)buckets.size();
            denseB[gp] = bid;
            buckets.push_back({cx, cy, cz, 0, 1});
          } else {
            ++buckets[(size_t)bid].count;
          }
          bBid[jb] = bid;
        }
      } else {
        size_t hcap = 32;
        while (hcap < nb * 2u + 16u) hcap <<= 1;
        hmask = hcap - 1;
        htab.assign(hcap, 0u);
        for (size_t jb = 0; jb < nb; ++jb) {
          const auto& p = tok[(size_t)b[jb]].c;
          const int64_t cx = (int64_t)std::floor(p[0] * INV_CELL);
          const int64_t cy = (int64_t)std::floor(p[1] * INV_CELL);
          const int64_t cz = (int64_t)std::floor(p[2] * INV_CELL);
          size_t pos = (size_t)hCell(cx, cy, cz) & hmask;
          while (true) {
            const uint32_t slot = htab[pos];
            if (slot == 0u) {
              const int bid = (int)buckets.size();
              htab[pos] = (uint32_t)(bid + 1);
              buckets.push_back({cx, cy, cz, 0, 1});
              bBid[jb] = bid;
              break;
            }
            auto& bk = buckets[(size_t)(slot - 1u)];
            if (bk.cx == cx && bk.cy == cy && bk.cz == cz) {
              ++bk.count;
              bBid[jb] = (int)(slot - 1u);
              break;
            }
            pos = (pos + 1) & hmask;
          }
        }
      }

      int off = 0;
      std::vector<int> bkRem15(buckets.size());
      for (size_t bi = 0; bi < buckets.size(); ++bi) {
        buckets[bi].start = off;
        bkRem15[bi] = buckets[bi].count;
        off += buckets[bi].count;
        buckets[bi].count = 0;
      }
      std::vector<size_t> cellB(nb);
      std::vector<double> bx(nb), by(nb), bz(nb);
      for (size_t jb = 0; jb < nb; ++jb) {
        auto& bk = buckets[(size_t)bBid[jb]];
        const int dst = bk.start + bk.count++;
        cellB[(size_t)dst] = jb;
        const auto& pb = tok[(size_t)b[jb]].c;
        bx[(size_t)dst] = pb[0]; by[(size_t)dst] = pb[1]; bz[(size_t)dst] = pb[2];
      }

      auto checkBucket = [&](size_t ia, const std::array<double, 3>& pa, int bid) {
        if (hit15A[ia] && bkRem15[(size_t)bid] == 0) return;
        const auto& bk = buckets[(size_t)bid];
        const int end = bk.start + bk.count;
        int& rem = bkRem15[(size_t)bid];
        for (int p = bk.start; p < end; ++p) {
          const size_t jb = cellB[(size_t)p];
          if (hit15A[ia] && hit15B[jb]) continue;
          const uint8_t prevB = hit15B[jb];
          checkPairFast(ia, pa, jb, {bx[(size_t)p], by[(size_t)p], bz[(size_t)p]});
          if (!prevB && hit15B[jb]) --rem;
          if (hit15A[ia] && rem == 0) break;
        }
      };

      for (size_t ia = 0; ia < na; ++ia) {
        const auto& pa = tok[(size_t)a[ia]].c;
        if (pa[0] < bMinX - 20.0625 || pa[0] > bMaxX + 20.0625 ||
            pa[1] < bMinY - 20.0625 || pa[1] > bMaxY + 20.0625 ||
            pa[2] < bMinZ - 20.0625 || pa[2] > bMaxZ + 20.0625) continue;
        const int64_t cx = (int64_t)std::floor(pa[0] * INV_CELL);
        const int64_t cy = (int64_t)std::floor(pa[1] * INV_CELL);
        const int64_t cz = (int64_t)std::floor(pa[2] * INV_CELL);
        if (useDenseB) {
          const int64_t ox0 = std::max<int64_t>(0, cx - cMinX), ox1 = std::min<int64_t>(nx - 1, cx - cMinX + 2);
          const int64_t oy0 = std::max<int64_t>(0, cy - cMinY), oy1 = std::min<int64_t>(ny - 1, cy - cMinY + 2);
          const int64_t oz0 = std::max<int64_t>(0, cz - cMinZ), oz1 = std::min<int64_t>(nz - 1, cz - cMinZ + 2);
          for (int64_t ox = ox0; ox <= ox1; ++ox) {
            const int64_t xBase = ox * sx;
            for (int64_t oy = oy0; oy <= oy1; ++oy) {
              const int64_t xyBase = xBase + oy * sy;
              for (int64_t oz = oz0; oz <= oz1; ++oz) {
                const int bid = denseB[(size_t)(xyBase + oz)];
                if (bid >= 0) checkBucket(ia, pa, bid);
              }
            }
          }
        } else {
          for (int64_t dx = -1; dx <= 1; ++dx) {
            for (int64_t dy = -1; dy <= 1; ++dy) {
              for (int64_t dz = -1; dz <= 1; ++dz) {
                const int64_t qx = cx + dx, qy = cy + dy, qz = cz + dz;
                size_t pos = (size_t)hCell(qx, qy, qz) & hmask;
                while (true) {
                  const uint32_t slot = htab[pos];
                  if (slot == 0u) break;
                  const auto& bk = buckets[(size_t)(slot - 1u)];
                  if (bk.cx == qx && bk.cy == qy && bk.cz == qz) {
                    checkBucket(ia, pa, (int)(slot - 1u));
                    break;
                  }
                  pos = (pos + 1) & hmask;
                }
              }
            }
          }
        }
      }
    } else if (fastCoords) {
      for (size_t ia = 0; ia < na; ++ia) {
        const auto& pa = tok[(size_t)a[ia]].c;
        if (pa[0] < bMinX - 20.0625 || pa[0] > bMaxX + 20.0625 ||
            pa[1] < bMinY - 20.0625 || pa[1] > bMaxY + 20.0625 ||
            pa[2] < bMinZ - 20.0625 || pa[2] > bMaxZ + 20.0625) continue;
        for (size_t jb = 0; jb < nb; ++jb) {
          if (hit15A[ia] && hit15B[jb]) continue;
          checkPairFast(ia, pa, jb, tok[(size_t)b[jb]].c);
        }
      }
    } else {
      for (size_t ia = 0; ia < na; ++ia) {
        const auto& pa = tok[(size_t)a[ia]].c;
        for (size_t jb = 0; jb < nb; ++jb) {
          if (hit15A[ia] && hit15B[jb]) continue;
          const double d = dist(pa, tok[(size_t)b[jb]].c);
          if (d < 15.0) {
            hit15A[ia] = 1; hit15B[jb] = 1; any15 = true;
          } else if (!any15 && d < 20.0) {
            hit20A[ia] = 1; hit20B[jb] = 1; any20 = true;
          }
        }
      }
    }

    std::vector<int> cand;
    if (any15) {
      cand.reserve(na + nb);
      for (size_t ia = 0; ia < na; ++ia) if (hit15A[ia]) cand.push_back(a[ia]);
      for (size_t jb = 0; jb < nb; ++jb) if (hit15B[jb]) cand.push_back(b[jb]);
    } else if (any20) {
      cand.reserve(na + nb);
      for (size_t ia = 0; ia < na; ++ia) if (hit20A[ia]) cand.push_back(a[ia]);
      for (size_t jb = 0; jb < nb; ++jb) if (hit20B[jb]) cand.push_back(b[jb]);
    }
    if (cand.empty()) {
      double nearest = dist(tok[(size_t)a.front()].c, tok[(size_t)b.front()].c);
      for (int s : a) for (int t : b) nearest = std::min(nearest, dist(tok[(size_t)s].c, tok[(size_t)t].c));
      throw std::runtime_error("No centre pair < 20 A for interface " + std::to_string(f.first) + "-" + std::to_string(f.second)
                               + " (resolved centres " + std::to_string(a.size()) + "/" + std::to_string(b.size())
                               + ", nearest " + std::to_string(nearest) + " A)");
    }
    return pickFrom(cand);
  };

  int query;
  if (chain >= 0) query = pickChain(chain);
  else if (iface.first >= 0) query = pickInterface(iface);
  else if (!ifaces.empty()) query = pickInterface(ifaces[(size_t)draw((int)ifaces.size())]);
  else if (!chains.empty()) query = pickChain(chains[(size_t)draw((int)chains.size())]);
  else query = pickFrom(valid);

  // Resolved tokens ordered by distance from query (exact IEEE-754 SIMD sqrt on fast range, scalar fallback otherwise).
  const size_t nValid = valid.size();
  std::vector<std::pair<double, int>> order(nValid);
  const auto& qc = tok[(size_t)query].c;
  const double qx = qc[0], qy = qc[1], qz = qc[2];
  const int* vPtr = valid.data();
  const Token* tPtr = tok.data();
  size_t vi = 0;
#if !defined(__CUDACC__) && defined(__AVX512F__)
  {
    const __m512d vqx = _mm512_set1_pd(qx), vqy = _mm512_set1_pd(qy), vqz = _mm512_set1_pd(qz);
    const __m512d vLo = _mm512_set1_pd(0x1p-511), vHi = _mm512_set1_pd(0x1p510), vZero = _mm512_setzero_pd();
    const __m512i vAbsMask = _mm512_set1_epi64(0x7fffffffffffffffll);
    for (; vi + 8 <= nValid; vi += 8) {
      const int t0 = vPtr[vi], t1 = vPtr[vi + 1], t2 = vPtr[vi + 2], t3 = vPtr[vi + 3];
      const int t4 = vPtr[vi + 4], t5 = vPtr[vi + 5], t6 = vPtr[vi + 6], t7 = vPtr[vi + 7];
      const __m512d vx = _mm512_set_pd(tPtr[t7].c[0], tPtr[t6].c[0], tPtr[t5].c[0], tPtr[t4].c[0],
                                       tPtr[t3].c[0], tPtr[t2].c[0], tPtr[t1].c[0], tPtr[t0].c[0]);
      const __m512d vy = _mm512_set_pd(tPtr[t7].c[1], tPtr[t6].c[1], tPtr[t5].c[1], tPtr[t4].c[1],
                                       tPtr[t3].c[1], tPtr[t2].c[1], tPtr[t1].c[1], tPtr[t0].c[1]);
      const __m512d vz = _mm512_set_pd(tPtr[t7].c[2], tPtr[t6].c[2], tPtr[t5].c[2], tPtr[t4].c[2],
                                       tPtr[t3].c[2], tPtr[t2].c[2], tPtr[t1].c[2], tPtr[t0].c[2]);
      const __m512d dx = _mm512_sub_pd(vx, vqx), dy = _mm512_sub_pd(vy, vqy), dz = _mm512_sub_pd(vz, vqz);
      const __m512d ax = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(dx), vAbsMask));
      const __m512d ay = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(dy), vAbsMask));
      const __m512d az = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(dz), vAbsMask));
      const __m512d lg = _mm512_max_pd(ax, _mm512_max_pd(ay, az));
      const __mmask8 okZero = _mm512_cmp_pd_mask(lg, vZero, _CMP_EQ_OQ);
      const __mmask8 okRange = _mm512_cmp_pd_mask(lg, vLo, _CMP_GE_OQ) & _mm512_cmp_pd_mask(lg, vHi, _CMP_LE_OQ);
      const __mmask8 nanM = _mm512_cmp_pd_mask(dx, dx, _CMP_UNORD_Q) | _mm512_cmp_pd_mask(dy, dy, _CMP_UNORD_Q) |
                            _mm512_cmp_pd_mask(dz, dz, _CMP_UNORD_Q);
      if (((okZero | okRange) & ~nanM) == 0xff) {
#if defined(__GNUC__) || defined(__clang__)
        using v8d = double __attribute__((vector_size(64)));
        const __m512d d2 = (__m512d)((v8d)dx * (v8d)dx + (v8d)dy * (v8d)dy + (v8d)dz * (v8d)dz);
#else
        const __m512d d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)),
                                         _mm512_mul_pd(dz, dz));
#endif
        const __m512d vd = _mm512_sqrt_pd(d2);
        alignas(64) double ds[8];
        _mm512_store_pd(ds, vd);
        for (int k = 0; k < 8; ++k) order[vi + (size_t)k] = {ds[k], vPtr[vi + (size_t)k]};
      } else {
        for (int k = 0; k < 8; ++k) {
          const int t = vPtr[vi + (size_t)k];
          const double d = dist(tPtr[t].c, qc);
          if (!std::isfinite(d)) throw std::runtime_error("Non-finite token coordinate");
          order[vi + (size_t)k] = {d, t};
        }
      }
    }
  }
#elif !defined(__CUDACC__) && defined(__AVX2__)
  {
    const __m256d vqx = _mm256_set1_pd(qx), vqy = _mm256_set1_pd(qy), vqz = _mm256_set1_pd(qz);
    const __m256d vLo = _mm256_set1_pd(0x1p-511), vHi = _mm256_set1_pd(0x1p510), vZero = _mm256_setzero_pd();
    const __m256d vAbsMask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffll));
    for (; vi + 4 <= nValid; vi += 4) {
      const int t0 = vPtr[vi], t1 = vPtr[vi + 1], t2 = vPtr[vi + 2], t3 = vPtr[vi + 3];
      const __m256d vx = _mm256_set_pd(tPtr[t3].c[0], tPtr[t2].c[0], tPtr[t1].c[0], tPtr[t0].c[0]);
      const __m256d vy = _mm256_set_pd(tPtr[t3].c[1], tPtr[t2].c[1], tPtr[t1].c[1], tPtr[t0].c[1]);
      const __m256d vz = _mm256_set_pd(tPtr[t3].c[2], tPtr[t2].c[2], tPtr[t1].c[2], tPtr[t0].c[2]);
      const __m256d dx = _mm256_sub_pd(vx, vqx), dy = _mm256_sub_pd(vy, vqy), dz = _mm256_sub_pd(vz, vqz);
      const __m256d ax = _mm256_and_pd(dx, vAbsMask), ay = _mm256_and_pd(dy, vAbsMask), az = _mm256_and_pd(dz, vAbsMask);
      const __m256d lg = _mm256_max_pd(ax, _mm256_max_pd(ay, az));
      const int okZero = _mm256_movemask_pd(_mm256_cmp_pd(lg, vZero, _CMP_EQ_OQ));
      const int okRange = _mm256_movemask_pd(_mm256_and_pd(_mm256_cmp_pd(lg, vLo, _CMP_GE_OQ),
                                                           _mm256_cmp_pd(lg, vHi, _CMP_LE_OQ)));
      const int nanM = _mm256_movemask_pd(_mm256_cmp_pd(dx, dx, _CMP_UNORD_Q)) |
                       _mm256_movemask_pd(_mm256_cmp_pd(dy, dy, _CMP_UNORD_Q)) |
                       _mm256_movemask_pd(_mm256_cmp_pd(dz, dz, _CMP_UNORD_Q));
      if (((okZero | okRange) & ~nanM) == 0xf) {
#if defined(__GNUC__) || defined(__clang__)
        using v4d = double __attribute__((vector_size(32)));
        const __m256d d2 = (__m256d)((v4d)dx * (v4d)dx + (v4d)dy * (v4d)dy + (v4d)dz * (v4d)dz);
#else
        const __m256d d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)),
                                         _mm256_mul_pd(dz, dz));
#endif
        const __m256d vd = _mm256_sqrt_pd(d2);
        alignas(32) double ds[4];
        _mm256_store_pd(ds, vd);
        for (int k = 0; k < 4; ++k) order[vi + (size_t)k] = {ds[k], vPtr[vi + (size_t)k]};
      } else {
        for (int k = 0; k < 4; ++k) {
          const int t = vPtr[vi + (size_t)k];
          const double d = dist(tPtr[t].c, qc);
          if (!std::isfinite(d)) throw std::runtime_error("Non-finite token coordinate");
          order[vi + (size_t)k] = {d, t};
        }
      }
    }
  }
#elif !defined(__CUDACC__) && defined(__ARM_NEON) && defined(__aarch64__)
  {
    const float64x2_t vqx = vdupq_n_f64(qx), vqy = vdupq_n_f64(qy), vqz = vdupq_n_f64(qz);
    const float64x2_t vLo = vdupq_n_f64(0x1p-511), vHi = vdupq_n_f64(0x1p510), vZero = vdupq_n_f64(0.0);
    for (; vi + 2 <= nValid; vi += 2) {
      const int t0 = vPtr[vi], t1 = vPtr[vi + 1];
      const double xArr[2] = {tPtr[t0].c[0], tPtr[t1].c[0]};
      const double yArr[2] = {tPtr[t0].c[1], tPtr[t1].c[1]};
      const double zArr[2] = {tPtr[t0].c[2], tPtr[t1].c[2]};
      const float64x2_t dx = vsubq_f64(vld1q_f64(xArr), vqx);
      const float64x2_t dy = vsubq_f64(vld1q_f64(yArr), vqy);
      const float64x2_t dz = vsubq_f64(vld1q_f64(zArr), vqz);
      const float64x2_t ax = vabsq_f64(dx), ay = vabsq_f64(dy), az = vabsq_f64(dz);
      const float64x2_t lg = vmaxq_f64(ax, vmaxq_f64(ay, az));
      const uint64x2_t okZ = vceqq_f64(lg, vZero);
      const uint64x2_t okR = vandq_u64(vcgeq_f64(lg, vLo), vcleq_f64(lg, vHi));
      const uint64x2_t finM = vandq_u64(vceqq_f64(dx, dx), vandq_u64(vceqq_f64(dy, dy), vceqq_f64(dz, dz)));
      const uint64x2_t ok = vandq_u64(vorrq_u64(okZ, okR), finM);
      if ((vgetq_lane_u64(ok, 0) & vgetq_lane_u64(ok, 1)) != 0ull) {
#if defined(__GNUC__) || defined(__clang__)
        using v2d = double __attribute__((vector_size(16)));
        const float64x2_t d2 = (float64x2_t)((v2d)dx * (v2d)dx + (v2d)dy * (v2d)dy + (v2d)dz * (v2d)dz);
#else
        const float64x2_t d2 = vaddq_f64(vaddq_f64(vmulq_f64(dx, dx), vmulq_f64(dy, dy)), vmulq_f64(dz, dz));
#endif
        const float64x2_t vd = vsqrtq_f64(d2);
        order[vi] = {vgetq_lane_f64(vd, 0), t0};
        order[vi + 1] = {vgetq_lane_f64(vd, 1), t1};
      } else {
        for (int k = 0; k < 2; ++k) {
          const int t = vPtr[vi + (size_t)k];
          const double d = dist(tPtr[t].c, qc);
          if (!std::isfinite(d)) throw std::runtime_error("Non-finite token coordinate");
          order[vi + (size_t)k] = {d, t};
        }
      }
    }
  }
#endif
  for (; vi < nValid; ++vi) {
    const int t = vPtr[vi];
    const double d = dist(tPtr[t].c, qc);
    if (!std::isfinite(d)) throw std::runtime_error("Non-finite token coordinate");
    order[vi] = {d, t};
  }

  auto orderCmp = [](const std::pair<double, int>& p, const std::pair<double, int>& q) {
    return (p.first < q.first) || (p.first == q.first && p.second < q.second);
  };
  const size_t kOrder = (neighbourhood >= 0)
                            ? std::min(order.size(), (size_t)std::max(0, maxTokens) + 1u)
                            : order.size();
  if (kOrder < order.size()) {
    std::nth_element(order.begin(), order.begin() + (ptrdiff_t)kOrder, order.end(), orderCmp);
    std::sort(order.begin(), order.begin() + (ptrdiff_t)kOrder, orderCmp);
    order.resize(kOrder);
  } else {
    std::sort(order.begin(), order.end(), orderCmp);
  }

  // Compact bitset for cropped membership + direct push into result (sorted at end) avoids scanning all n tokens.
  std::vector<uint64_t> croppedBits((size_t)((n + 63) / 64), 0ull);
  std::vector<int> result;
  result.reserve((size_t)std::min(n, std::max(0, maxTokens)));
  int croppedCount = 0;
  long atoms = 0;

  if (contiguousChains) {
    // Fast path: every chain is a contiguous slice [r.start, r.end) of tok. Lazily sort res only for unsorted touched chains.
    std::vector<std::vector<detail::ResTok>> lazySorted(runs.size());
    int lastRid = -1;

    for (const auto& [d, t] : order) {
      (void)d;
      int rid = lastRid;
      if (rid < 0 || t < runs[(size_t)rid].start || t >= runs[(size_t)rid].end) {
        rid = runAsymMap.find(tok[(size_t)t].asym);
        lastRid = rid;
      }
      const auto& rn = runs[(size_t)rid];
      const int cLen = rn.end - rn.start;

      if (rn.resSorted) {
        int pLo = rn.start, pHi = rn.end;
        if (cLen > neighbourhood) {
          if (neighbourhood < 0) {
            pLo = pHi = rn.start;
          } else {
            const int64_t r = tok[(size_t)t].res;
            const int64_t minR = r - (int64_t)neighbourhood;
            const int64_t maxR = r + (int64_t)neighbourhood;
            const auto cBeg = tok.begin() + rn.start;
            const auto cEnd = tok.begin() + rn.end;
            const int wLo = (int)(std::lower_bound(cBeg, cEnd, minR,
                                                   [](const Token& e, int64_t v) { return (int64_t)e.res < v; }) -
                                  tok.begin());
            const int wHi = (int)(std::upper_bound(tok.begin() + wLo, cEnd, maxR,
                                                   [](int64_t v, const Token& e) { return v < (int64_t)e.res; }) -
                                  tok.begin());
            const int target = std::min(neighbourhood, wHi - wLo);
            pLo = (int)(std::lower_bound(tok.begin() + wLo, tok.begin() + wHi, r,
                                         [](const Token& e, int64_t v) { return (int64_t)e.res < v; }) -
                        tok.begin());
            pHi = (int)(std::upper_bound(tok.begin() + pLo, tok.begin() + wHi, r,
                                         [](int64_t v, const Token& e) { return v < (int64_t)e.res; }) -
                        tok.begin());
            while (pHi - pLo < target) {
              const int64_t dL = (pLo > wLo) ? (r - (int64_t)tok[(size_t)(pLo - 1)].res) : INT64_MAX;
              const int64_t dR = (pHi < wHi) ? ((int64_t)tok[(size_t)pHi].res - r) : INT64_MAX;
              const int64_t nextK = std::min(dL, dR);
              const int64_t loR = r - nextK, hiR = r + nextK;
              while (pLo > wLo && (int64_t)tok[(size_t)(pLo - 1)].res >= loR) --pLo;
              while (pHi < wHi && (int64_t)tok[(size_t)pHi].res <= hiR) ++pHi;
            }
          }
        }
        int addCount = 0;
        long more = 0;
        for (int u = pLo; u < pHi; ++u) {
          if (!((croppedBits[(size_t)(u >> 6)] >> (u & 63)) & 1ull)) {
            ++addCount;
            more += tok[(size_t)u].atoms;
          }
        }
        if (addCount > maxTokens - croppedCount || (maxAtoms > 0 && atoms + more > maxAtoms)) break;
        for (int u = pLo; u < pHi; ++u) {
          uint64_t& w = croppedBits[(size_t)(u >> 6)];
          const uint64_t bit = 1ull << (u & 63);
          if (!(w & bit)) {
            w |= bit;
            result.push_back(u);
          }
        }
        croppedCount += addCount;
        atoms += more;
      } else {
        auto& sl = lazySorted[(size_t)rid];
        if (sl.empty()) {
          sl.resize((size_t)cLen);
          for (int i = 0; i < cLen; ++i) sl[(size_t)i] = {tok[(size_t)(rn.start + i)].res, rn.start + i};
          std::sort(sl.begin(), sl.end(), [](const detail::ResTok& x, const detail::ResTok& y) {
            return (x.res < y.res) || (x.res == y.res && x.tokIdx < y.tokIdx);
          });
        }
        int pLo = 0, pHi = cLen;
        if (cLen > neighbourhood) {
          if (neighbourhood < 0) {
            pLo = pHi = 0;
          } else {
            const int64_t r = tok[(size_t)t].res;
            const int64_t minR = r - (int64_t)neighbourhood;
            const int64_t maxR = r + (int64_t)neighbourhood;
            const int wLo = (int)(std::lower_bound(sl.begin(), sl.end(), minR,
                                                   [](const detail::ResTok& e, int64_t v) { return (int64_t)e.res < v; }) -
                                  sl.begin());
            const int wHi = (int)(std::upper_bound(sl.begin() + wLo, sl.end(), maxR,
                                                   [](int64_t v, const detail::ResTok& e) { return v < (int64_t)e.res; }) -
                                  sl.begin());
            const int target = std::min(neighbourhood, wHi - wLo);
            pLo = (int)(std::lower_bound(sl.begin() + wLo, sl.begin() + wHi, r,
                                         [](const detail::ResTok& e, int64_t v) { return (int64_t)e.res < v; }) -
                        sl.begin());
            pHi = (int)(std::upper_bound(sl.begin() + pLo, sl.begin() + wHi, r,
                                         [](int64_t v, const detail::ResTok& e) { return v < (int64_t)e.res; }) -
                        sl.begin());
            while (pHi - pLo < target) {
              const int64_t dL = (pLo > wLo) ? (r - (int64_t)sl[(size_t)(pLo - 1)].res) : INT64_MAX;
              const int64_t dR = (pHi < wHi) ? ((int64_t)sl[(size_t)pHi].res - r) : INT64_MAX;
              const int64_t nextK = std::min(dL, dR);
              const int64_t loR = r - nextK, hiR = r + nextK;
              while (pLo > wLo && (int64_t)sl[(size_t)(pLo - 1)].res >= loR) --pLo;
              while (pHi < wHi && (int64_t)sl[(size_t)pHi].res <= hiR) ++pHi;
            }
          }
        }
        int addCount = 0;
        long more = 0;
        for (int p = pLo; p < pHi; ++p) {
          const int u = sl[(size_t)p].tokIdx;
          if (!((croppedBits[(size_t)(u >> 6)] >> (u & 63)) & 1ull)) {
            ++addCount;
            more += tok[(size_t)u].atoms;
          }
        }
        if (addCount > maxTokens - croppedCount || (maxAtoms > 0 && atoms + more > maxAtoms)) break;
        for (int p = pLo; p < pHi; ++p) {
          const int u = sl[(size_t)p].tokIdx;
          uint64_t& w = croppedBits[(size_t)(u >> 6)];
          const uint64_t bit = 1ull << (u & 63);
          if (!(w & bit)) {
            w |= bit;
            result.push_back(u);
          }
        }
        croppedCount += addCount;
        atoms += more;
      }
    }
  } else {
    // Non-contiguous chain fallback: flat CSR slices sorted by res ascending.
    detail::FlatIntMap asymToCid;
    asymToCid.init((size_t)std::max<size_t>(16, chains.size()));
    std::vector<int> chainCount;
    std::vector<int> tokCid((size_t)n);
    int lastAsym = 0, lastCid = -1;
    for (int t = 0; t < n; ++t) {
      const int a = tok[(size_t)t].asym;
      int cid;
      if (lastCid >= 0 && a == lastAsym) {
        cid = lastCid;
      } else {
        if ((chainCount.size() + 1) * 2 >= asymToCid.slots.size()) {
          detail::FlatIntMap grown;
          grown.init((chainCount.size() + 1) * 2);
          for (uint64_t s : asymToCid.slots) {
            if (s != 0ull) {
              bool ins = false;
              grown.findOrInsert((int)(uint32_t)(s >> 32), (int)((uint32_t)s - 1u), ins);
            }
          }
          asymToCid = std::move(grown);
        }
        bool ins = false;
        cid = asymToCid.findOrInsert(a, (int)chainCount.size(), ins);
        if (ins) chainCount.push_back(0);
        lastAsym = a;
        lastCid = cid;
      }
      ++chainCount[(size_t)cid];
      tokCid[(size_t)t] = cid;
    }

    const size_t nC = chainCount.size();
    std::vector<int> chainStart(nC, 0), chainWrite(nC, 0);
    int totalTok = 0;
    for (size_t c = 0; c < nC; ++c) {
      chainStart[c] = totalTok;
      chainWrite[c] = totalTok;
      totalTok += chainCount[c];
    }
    std::vector<detail::ResTok> chainSlices((size_t)n);
    for (int t = 0; t < n; ++t) {
      const int cid = tokCid[(size_t)t];
      chainSlices[(size_t)chainWrite[(size_t)cid]++] = {tok[(size_t)t].res, t};
    }
    for (size_t c = 0; c < nC; ++c) {
      auto beg = chainSlices.begin() + chainStart[c];
      auto end = beg + chainCount[c];
      if (!std::is_sorted(beg, end, [](const detail::ResTok& x, const detail::ResTok& y) { return x.res < y.res; })) {
        std::sort(beg, end, [](const detail::ResTok& x, const detail::ResTok& y) {
          return (x.res < y.res) || (x.res == y.res && x.tokIdx < y.tokIdx);
        });
      }
    }

    for (const auto& [d, t] : order) {
      (void)d;
      const int cid = tokCid[(size_t)t];
      const int cStart = chainStart[(size_t)cid];
      const int cLen = chainCount[(size_t)cid];
      int pLo = cStart, pHi = cStart + cLen;

      if (cLen > neighbourhood) {
        if (neighbourhood < 0) {
          pLo = pHi = cStart;
        } else {
          const int64_t r = tok[(size_t)t].res;
          const int64_t minR = r - (int64_t)neighbourhood;
          const int64_t maxR = r + (int64_t)neighbourhood;
          const auto cBeg = chainSlices.begin() + cStart;
          const auto cEnd = cBeg + cLen;

          const int wLo = (int)(std::lower_bound(cBeg, cEnd, minR,
                                                 [](const detail::ResTok& e, int64_t v) { return (int64_t)e.res < v; }) -
                                chainSlices.begin());
          const int wHi = (int)(std::upper_bound(chainSlices.begin() + wLo, cEnd, maxR,
                                                 [](int64_t v, const detail::ResTok& e) { return v < (int64_t)e.res; }) -
                                chainSlices.begin());
          const int target = std::min(neighbourhood, wHi - wLo);

          pLo = (int)(std::lower_bound(chainSlices.begin() + wLo, chainSlices.begin() + wHi, r,
                                       [](const detail::ResTok& e, int64_t v) { return (int64_t)e.res < v; }) -
                      chainSlices.begin());
          pHi = (int)(std::upper_bound(chainSlices.begin() + pLo, chainSlices.begin() + wHi, r,
                                       [](int64_t v, const detail::ResTok& e) { return v < (int64_t)e.res; }) -
                      chainSlices.begin());

          while (pHi - pLo < target) {
            const int64_t dL = (pLo > wLo) ? (r - (int64_t)chainSlices[(size_t)(pLo - 1)].res) : INT64_MAX;
            const int64_t dR = (pHi < wHi) ? ((int64_t)chainSlices[(size_t)pHi].res - r) : INT64_MAX;
            const int64_t nextK = std::min(dL, dR);
            const int64_t loR = r - nextK, hiR = r + nextK;
            while (pLo > wLo && (int64_t)chainSlices[(size_t)(pLo - 1)].res >= loR) --pLo;
            while (pHi < wHi && (int64_t)chainSlices[(size_t)pHi].res <= hiR) ++pHi;
          }
        }
      }

      int addCount = 0;
      long more = 0;
      for (int p = pLo; p < pHi; ++p) {
        const int u = chainSlices[(size_t)p].tokIdx;
        if (!((croppedBits[(size_t)(u >> 6)] >> (u & 63)) & 1ull)) {
          ++addCount;
          more += tok[(size_t)u].atoms;
        }
      }
      if (addCount > maxTokens - croppedCount || (maxAtoms > 0 && atoms + more > maxAtoms)) break;
      for (int p = pLo; p < pHi; ++p) {
        const int u = chainSlices[(size_t)p].tokIdx;
        uint64_t& w = croppedBits[(size_t)(u >> 6)];
        const uint64_t bit = 1ull << (u & 63);
        if (!(w & bit)) {
          w |= bit;
          result.push_back(u);
        }
      }
      croppedCount += addCount;
      atoms += more;
    }
  }

  std::sort(result.begin(), result.end());
  return result;
}

}  // namespace b2crop
