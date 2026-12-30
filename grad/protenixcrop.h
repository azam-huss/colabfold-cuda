// Protenix's training crop (protenix/utils/cropping.py, bytedance/Protenix: CropData.get_crop_indices) with the options
// its training dataset passes (dataset.py's crop: contiguous_crop_complete_lig, spatial_crop_complete_lig, drop_last,
// remove_metal all on): one of ContiguousCropping, SpatialCropping, SpatialInterfaceCropping by method_weights
// (0.2 / 0.4 / 0.4) -
//   contiguous   AF-Multimer's Algorithm 1: the chains in a random order, each a random-length run at a random start,
//                its ends moved off the middle of a ligand or non-standard residue (one reference space), the last
//                fragment dropped rather than cut, a metal ion (a one-token chain of one atom) left out
//   spatial      a random resolved token of the reference chains (the sampled chain or interface), then the crop's
//                nearest tokens to it by centre-atom distance - float32, with 1e-3 x the token index added to break
//                ties - the unresolved at infinity, and a molecule the crop would cut dropped whole
//   interface    the same, the reference token one of the reference chains' within 15 A of another chain
// Held to Protenix's own by test-protenixcrop + protenix_crop_oracle.py, which replays its random draws.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#if defined(__AVX2__) && !defined(__CUDACC__)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#elif defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
#include <arm_neon.h>
#endif

namespace pxcrop {

// a token: its chain (Protenix's asym_id_int, numbered from 0 in order), its centre atom's position (float32, as the
// AtomArray holds it) and whether that atom is resolved, its reference space (ref_space_uid: a residue or molecule),
// its atom count
struct Token { int chain; std::array<float, 3> c; bool resolved; int uid, atoms; };

// the random draws, as Protenix makes them: random.choices(k=1, weights) (an index), torch.randint(lo, hi) ([lo, hi)),
// torch.randperm(n)
struct Draws {
  std::function<int(const std::vector<double>&)> choice;
  std::function<int(int, int)> randint;
  std::function<std::vector<int>(int)> randperm;
};

struct Crop { std::vector<int> keep; std::string method; int reference = -1; };

namespace detail {

// Sentinel-free open-addressed int -> non-negative int map: packs ((uint32_t)key << 32) | (uint32_t)(val + 1),
// with 0ull representing an empty slot so every 32-bit int (including INT_MIN, -1, 0, INT_MAX) is valid.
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

  inline void insertSet(int key) noexcept {
    bool ins = false;
    (void)findOrInsert(key, 0, ins);
  }
};

struct UidSpan {
  int first = -1;
  int last = -1;
  int count = 0;
  int atoms = 0;
};

struct CellBucket {
  int64_t cx = 0, cy = 0, cz = 0;
  int start = 0;
  int count = 0;
  int firstChain = 0;
  bool multiChain = false;
};

struct CropScratch {
  // Contiguous crop scratch
  std::vector<int> rawChain, rawLen, rawFirst, chainLen, offset;
  std::vector<uint8_t> chainMetal;
  std::vector<std::pair<int, int>> segs;
  // Spatial / interface crop scratch
  std::vector<int> refRes, refGid, ifaceToks;
  std::vector<int> cellCount, cellStart, cellEnd, cellFirstCh, cellActCh;
  std::vector<uint8_t> cellMulti, cellActState, refHit;
  std::vector<float> refX, refY, refZ;
  std::vector<int> refCh, refIdx;
  std::vector<int> nbrOff, nbrLen, nbrPool;
  std::vector<uint32_t> approxFb;
  std::vector<uint64_t> border;
};

inline CropScratch& cropScratch() {
  thread_local CropScratch s;
  return s;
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

#if defined(__AVX2__) && !defined(__CUDACC__)
static inline int ctz32(uint32_t m) noexcept {
#if defined(_MSC_VER)
  unsigned long idx = 0;
  _BitScanForward(&idx, m);
  return (int)idx;
#else
  return __builtin_ctz(m);
#endif
}

static inline int bsr32(uint32_t m) noexcept {
#if defined(_MSC_VER)
  unsigned long idx = 0;
  _BitScanReverse(&idx, m);
  return (int)idx;
#else
  return 31 - __builtin_clz(m);
#endif
}
#endif

static inline uint32_t floatBitsNonNeg(float x) noexcept {
  if (x == 0.0f) return 0u;
  uint32_t u;
  std::memcpy(&u, &x, 4);
  return u;
}

static inline bool exactHitCoords(float ax, float ay, float az, float bx, float by, float bz) noexcept {
  const double dx = (double)ax - (double)bx;
  const double dy = (double)ay - (double)by;
  const double dz = (double)az - (double)bz;
  double d2 = 0.0;
  d2 += dx * dx;
  d2 += dy * dy;
  d2 += dz * dz;
  return d2 <= 225.0 && (float)std::sqrt(d2) < 15.0f;
}

// Sweep active reference points in cell [cs0, ce) against candidate b, swap-deleting hits so matched ref tokens
// are never tested again. Exact 0-ULP around the 15.0f threshold via double fallback only in [224.99f, 225.01f].
static inline int sweepRefCell(float bx, float by, float bz, int chB,
                               float* __restrict__ rx, float* __restrict__ ry, float* __restrict__ rz,
                               int* __restrict__ rch, int* __restrict__ ridx,
                               uint8_t* __restrict__ hitP, int cs0, int ce, int& remaining) noexcept {
  int p = ce;
#if defined(__AVX2__) && !defined(__CUDACC__)
  if (p - cs0 >= 8) {
    const __m256 vbx = _mm256_set1_ps(bx), vby = _mm256_set1_ps(by), vbz = _mm256_set1_ps(bz);
    const __m256i vch = _mm256_set1_epi32(chB);
    const __m256 vHi = _mm256_set1_ps(225.01f);
    const __m256 vLo = _mm256_set1_ps(224.99f);
    while (p - 8 >= cs0) {
      p -= 8;
      const __m256i sameCh = _mm256_cmpeq_epi32(_mm256_loadu_si256((const __m256i*)(rch + p)), vch);
      const int diffMask = (~_mm256_movemask_ps(_mm256_castsi256_ps(sameCh))) & 0xff;
      if (diffMask == 0) continue;
      const __m256 dx = _mm256_sub_ps(vbx, _mm256_loadu_ps(rx + p));
      const __m256 dy = _mm256_sub_ps(vby, _mm256_loadu_ps(ry + p));
      const __m256 dz = _mm256_sub_ps(vbz, _mm256_loadu_ps(rz + p));
      const __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)),
                                      _mm256_mul_ps(dz, dz));
      const int nearM = _mm256_movemask_ps(_mm256_cmp_ps(d2, vHi, _CMP_LE_OQ)) & diffMask;
      if (nearM == 0) continue;
      const int sureM = _mm256_movemask_ps(_mm256_cmp_ps(d2, vLo, _CMP_LT_OQ)) & nearM;
      uint32_t m = (uint32_t)nearM;
      while (m) {
        const int lane = bsr32(m);
        m &= ~(1u << lane);
        const int idx = p + lane;
        if ((((uint32_t)sureM >> lane) & 1u) || exactHitCoords(bx, by, bz, rx[idx], ry[idx], rz[idx])) {
          hitP[ridx[idx]] = 1;
          --remaining;
          --ce;
          rx[idx] = rx[ce]; ry[idx] = ry[ce]; rz[idx] = rz[ce]; rch[idx] = rch[ce]; ridx[idx] = ridx[ce];
        }
      }
    }
  }
#elif defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
  if (p - cs0 >= 4) {
    const float32x4_t vbx = vdupq_n_f32(bx), vby = vdupq_n_f32(by), vbz = vdupq_n_f32(bz);
    const int32x4_t vch = vdupq_n_s32(chB);
    const float32x4_t vHi = vdupq_n_f32(225.01f);
    const float32x4_t vLo = vdupq_n_f32(224.99f);
    while (p - 4 >= cs0) {
      p -= 4;
      const uint32x4_t diffCh = vmvnq_u32(vceqq_s32(vld1q_s32(rch + p), vch));
      if (vmaxvq_u32(diffCh) == 0) continue;
      const float32x4_t dx = vsubq_f32(vbx, vld1q_f32(rx + p));
      const float32x4_t dy = vsubq_f32(vby, vld1q_f32(ry + p));
      const float32x4_t dz = vsubq_f32(vbz, vld1q_f32(rz + p));
      const float32x4_t d2 = vaddq_f32(vaddq_f32(vmulq_f32(dx, dx), vmulq_f32(dy, dy)), vmulq_f32(dz, dz));
      const uint32x4_t nearM = vandq_u32(diffCh, vcleq_f32(d2, vHi));
      if (vmaxvq_u32(nearM) == 0) continue;
      const uint32x4_t sureM = vandq_u32(nearM, vcltq_f32(d2, vLo));
      alignas(16) uint32_t nm[4], sm[4];
      vst1q_u32(nm, nearM);
      vst1q_u32(sm, sureM);
      for (int lane = 3; lane >= 0; --lane) {
        if (nm[lane]) {
          const int idx = p + lane;
          if (sm[lane] || exactHitCoords(bx, by, bz, rx[idx], ry[idx], rz[idx])) {
            hitP[ridx[idx]] = 1;
            --remaining;
            --ce;
            rx[idx] = rx[ce]; ry[idx] = ry[ce]; rz[idx] = rz[ce]; rch[idx] = rch[ce]; ridx[idx] = ridx[ce];
          }
        }
      }
    }
  }
#endif
  for (int i = p - 1; i >= cs0; --i) {
    if (rch[i] == chB) continue;
    const float dx = bx - rx[i], dy = by - ry[i], dz = bz - rz[i];
    const float d2f = dx * dx + dy * dy + dz * dz;
    if (d2f > 225.01f) continue;
    if (d2f < 224.99f || exactHitCoords(bx, by, bz, rx[i], ry[i], rz[i])) {
      hitP[ridx[i]] = 1;
      --remaining;
      --ce;
      rx[i] = rx[ce]; ry[i] = ry[ce]; rz[i] = rz[ce]; rch[i] = rch[ce]; ridx[i] = ridx[ce];
    }
  }
  return ce;
}

static inline bool cellScanHit(float ax, float ay, float az, int chA,
                               const float* __restrict__ bx, const float* __restrict__ by,
                               const float* __restrict__ bz, const int* __restrict__ bch,
                               int start, int end) noexcept {
  for (int p = start; p < end; ++p) {
    if (bch[p] == chA) continue;
    const float dx = ax - bx[p], dy = ay - by[p], dz = az - bz[p];
    const float d2f = dx * dx + dy * dy + dz * dz;
    if (d2f > 225.01f) continue;
    if (d2f < 224.99f || exactHitCoords(ax, ay, az, bx[p], by[p], bz[p])) return true;
  }
  return false;
}

}  // namespace detail

// the tokens from the trainer's layout: [n] chains (any labels: numbered from 0 here in order of appearance), each
// token's centre slot (CA, C1', an atomised token's atom; -1 none), its existing slots, the reference spaces and the
// truth by slot
inline std::vector<Token> tokens(int n, int dense, const int* asym, const std::vector<int>& centre, const std::vector<char>& exists,
                                 const int* uid, const std::vector<double>& xt, const std::vector<double>& gm) {
  if (n <= 0) return {};
  std::vector<Token> out((size_t)n);
  detail::FlatIntMap chainOf;
  chainOf.init(64);
  int nextChain = 0;
  int lastAsym = 0, lastChain = -1;

  for (int t = 0; t < n; ++t) {
    const int a = asym[t];
    int ch;
    if (lastChain >= 0 && a == lastAsym) {
      ch = lastChain;
    } else {
      if ((size_t)(nextChain + 1) * 2 >= chainOf.slots.size()) {
        detail::FlatIntMap grown;
        grown.init((size_t)(nextChain + 1) * 2);
        for (uint64_t s : chainOf.slots) {
          if (s != 0ull) {
            bool ins = false;
            grown.findOrInsert((int)(uint32_t)(s >> 32), (int)((uint32_t)s - 1u), ins);
          }
        }
        chainOf = std::move(grown);
      }
      bool ins = false;
      ch = chainOf.findOrInsert(a, nextChain, ins);
      if (ins) ++nextChain;
      lastAsym = a;
      lastChain = ch;
    }

    Token k{ch, {0.f, 0.f, 0.f}, false, -1, 0};
    const int c = centre[t];
    if (c >= 0) {
      const size_t c3 = (size_t)c * 3;
      k.c[0] = (float)xt[c3 + 0];
      k.c[1] = (float)xt[c3 + 1];
      k.c[2] = (float)xt[c3 + 2];
      k.resolved = gm[c] > 0;
      k.uid = uid[c];
    }
    const size_t base = (size_t)t * (size_t)dense;
    const char* __restrict__ ex = exists.data() + base;
    if (k.uid >= 0) {
      int atoms = 0;
      for (int s = 0; s < dense; ++s) atoms += (ex[s] != 0);
      k.atoms = atoms;
    } else {
      for (int s = 0; s < dense; ++s) {
        if (ex[s]) {
          ++k.atoms;
          if (k.uid < 0) k.uid = uid[base + (size_t)s];
        }
      }
    }
    out[(size_t)t] = k;
  }
  return out;
}

inline Crop crop(const std::vector<Token>& tok, int cropSize, const std::vector<int>& refChains, Draws& D,
                 const std::vector<double>& weights = {0.2, 0.4, 0.4}) {
  const int n = (int)tok.size();
  static const char* names[3] = {"ContiguousCropping", "SpatialCropping", "SpatialInterfaceCropping"};
  Crop out;
  const int method = D.choice(weights);
  if (method < 0 || method >= 3) throw std::runtime_error("Invalid crop method index");
  out.method = names[method];

  const Token* __restrict__ tp = tok.data();
  auto& S = detail::cropScratch();

  if (method == 0) {
    if (tok.empty()) throw std::runtime_error("No tokens to crop");

    // Single pass: validate chain >= 0, group unique chains (zero-hash fast path when chain ids are non-decreasing),
    // and detect contiguous uid runs.
    S.rawChain.clear();
    S.rawLen.clear();
    S.rawFirst.clear();
    detail::FlatIntMap chainMap;
    bool useChainMap = false;
    int lastCh = -1, lastCid = -1, maxCh = -1;
    int maxUid = -1, prevUid = -2;
    bool chainsSorted = true;
    bool uidContig = true;

    for (int t = 0; t < n; ++t) {
      const int c = tp[t].chain;
      if (c < 0) throw std::runtime_error("Negative chain index");
      int cid;
      if (c == lastCh && lastCid >= 0) {
        cid = lastCid;
      } else if (!useChainMap && c > maxCh) {
        cid = (int)S.rawChain.size();
        S.rawChain.push_back(c);
        S.rawLen.push_back(0);
        S.rawFirst.push_back(t);
        maxCh = c;
        lastCh = c;
        lastCid = cid;
      } else {
        if (!useChainMap) {
          useChainMap = true;
          chainMap.init(std::max((size_t)64, S.rawChain.size() * 2 + 16));
          for (size_t i = 0; i < S.rawChain.size(); ++i) {
            bool ins = false;
            chainMap.findOrInsert(S.rawChain[i], (int)i, ins);
          }
        }
        if ((S.rawChain.size() + 1) * 2 >= chainMap.slots.size()) {
          detail::FlatIntMap grown;
          grown.init((S.rawChain.size() + 1) * 2);
          for (size_t i = 0; i < S.rawChain.size(); ++i) {
            bool ins = false;
            grown.findOrInsert(S.rawChain[i], (int)i, ins);
          }
          chainMap = std::move(grown);
        }
        bool ins = false;
        cid = chainMap.findOrInsert(c, (int)S.rawChain.size(), ins);
        if (ins) {
          if (!S.rawChain.empty() && c < S.rawChain.back()) chainsSorted = false;
          S.rawChain.push_back(c);
          S.rawLen.push_back(0);
          S.rawFirst.push_back(t);
          if (c > maxCh) maxCh = c;
        }
        lastCh = c;
        lastCid = cid;
      }
      ++S.rawLen[(size_t)cid];
      const int u = tp[t].uid;
      if (u >= 0) {
        if (u > maxUid) maxUid = u;
        else if (u != prevUid) uidContig = false;
      }
      prevUid = u;
    }

    const int nChains = (int)S.rawChain.size();
    const int* chainLenP = S.rawLen.data();
    const int* offsetP = S.rawFirst.data();
    if (!chainsSorted) {
      S.chainLen.resize((size_t)nChains);
      S.offset.resize((size_t)nChains);
      std::vector<int> perm((size_t)nChains);
      for (int i = 0; i < nChains; ++i) perm[(size_t)i] = i;
      std::sort(perm.begin(), perm.end(), [&](int a, int b) { return S.rawChain[(size_t)a] < S.rawChain[(size_t)b]; });
      for (int i = 0; i < nChains; ++i) {
        const int cid = perm[(size_t)i];
        S.chainLen[(size_t)i] = S.rawLen[(size_t)cid];
        S.offset[(size_t)i] = S.rawFirst[(size_t)cid];
      }
      chainLenP = S.chainLen.data();
      offsetP = S.offset.data();
    }

    // Fast path when every uid >= 0 forms a contiguous run (standard PDB/AF3 layout): zero O(n) span/first/last tables.
    std::vector<int> firstArr, lastArr;
    S.chainMetal.assign((size_t)nChains, 0);
    int metalCount = 0;

    if (uidContig) {
      for (int i = 0; i < nChains; ++i) {
        if (chainLenP[i] == 1) {
          const int t = offsetP[i];
          const int u = tp[t].uid;
          if (u >= 0 && tp[t].atoms == 1 && (t == 0 || tp[t - 1].uid != u) && (t + 1 == n || tp[t + 1].uid != u)) {
            S.chainMetal[(size_t)i] = 1;
            ++metalCount;
          }
        }
      }
    } else {
      firstArr.resize((size_t)n);
      lastArr.resize((size_t)n);
      if (maxUid >= 0 && (size_t)maxUid <= (size_t)n * 4u + 64u) {
        std::vector<detail::UidSpan> spans((size_t)maxUid + 1u);
        for (int t = 0; t < n; ++t) {
          const int u = tp[t].uid;
          if (u >= 0) {
            auto& sp = spans[(size_t)u];
            if (sp.first < 0) sp.first = t;
            sp.last = t;
            ++sp.count;
            sp.atoms += tp[t].atoms;
          }
        }
        for (int t = 0; t < n; ++t) {
          const int u = tp[t].uid;
          if (u >= 0) {
            const auto& sp = spans[(size_t)u];
            firstArr[(size_t)t] = sp.first;
            lastArr[(size_t)t] = sp.last;
          } else {
            firstArr[(size_t)t] = t;
            lastArr[(size_t)t] = t;
          }
        }
        for (int i = 0; i < nChains; ++i) {
          if (chainLenP[i] == 1) {
            const int t = offsetP[i];
            const int u = tp[t].uid;
            if (u >= 0 && spans[(size_t)u].count == 1 && spans[(size_t)u].atoms == 1) {
              S.chainMetal[(size_t)i] = 1;
              ++metalCount;
            }
          }
        }
      } else if (maxUid >= 0) {
        detail::FlatIntMap uidMap;
        uidMap.init((size_t)n);
        std::vector<detail::UidSpan> spans;
        spans.reserve((size_t)n);
        std::vector<int> tokUidIdx((size_t)n, -1);
        for (int t = 0; t < n; ++t) {
          const int u = tp[t].uid;
          if (u >= 0) {
            bool ins = false;
            const int idx = uidMap.findOrInsert(u, (int)spans.size(), ins);
            if (ins) spans.push_back({t, t, 1, tp[t].atoms});
            else {
              auto& sp = spans[(size_t)idx];
              sp.last = t;
              ++sp.count;
              sp.atoms += tp[t].atoms;
            }
            tokUidIdx[(size_t)t] = idx;
          }
        }
        for (int t = 0; t < n; ++t) {
          const int idx = tokUidIdx[(size_t)t];
          if (idx >= 0) {
            const auto& sp = spans[(size_t)idx];
            firstArr[(size_t)t] = sp.first;
            lastArr[(size_t)t] = sp.last;
          } else {
            firstArr[(size_t)t] = t;
            lastArr[(size_t)t] = t;
          }
        }
        for (int i = 0; i < nChains; ++i) {
          if (chainLenP[i] == 1) {
            const int t = offsetP[i];
            const int idx = tokUidIdx[(size_t)t];
            if (idx >= 0 && spans[(size_t)idx].count == 1 && spans[(size_t)idx].atoms == 1) {
              S.chainMetal[(size_t)i] = 1;
              ++metalCount;
            }
          }
        }
      } else {
        for (int t = 0; t < n; ++t) {
          firstArr[(size_t)t] = t;
          lastArr[(size_t)t] = t;
        }
      }
    }

    auto getFirst = [&](int t) noexcept -> int {
      if (!uidContig) return firstArr[(size_t)t];
      const int u = tp[t].uid;
      if (u < 0) return t;
      int l = t;
      while (l > 0 && tp[l - 1].uid == u) --l;
      return l;
    };
    auto getLast = [&](int t) noexcept -> int {
      if (!uidContig) return lastArr[(size_t)t];
      const int u = tp[t].uid;
      if (u < 0) return t;
      int r = t;
      while (r + 1 < n && tp[r + 1].uid == u) ++r;
      return r;
    };

    auto qualify = [&](int size, int minSize, int added) { return size >= minSize && size + added <= cropSize; };
    // _determine_start_end_point: a run's ends off the middle of a reference space (drop_last on)
    auto ends = [&](int s, int e, int minSize, int added) -> std::pair<int, int> {
      if (s == e) return {s, e};
      int ls = s, rs = s; bool sm = false;
      const int fs = getFirst(s);
      if (fs != s) { sm = true; ls = fs; rs = getLast(s) + 1; }
      int le = e, re = e; bool em = false;
      if (e > 0) {
        const int lee = getLast(e - 1);
        if (lee != e - 1) { em = true; le = getFirst(e - 1); re = lee + 1; }
      }
      if (!sm && !em) return {s, e};
      if (sm && em) { sm = false; s = ls; }
      if (!sm && em) {
        const bool lok = qualify(le - s, minSize, added), rok = qualify(re - s, minSize, added);
        if (lok && rok) return {s, D.randint(0, 2) == 0 ? le : re};
        if (lok) return {s, le};
        if (rok) return {s, re};
        int ep = le;
        while (ep - s + added > cropSize) { if (ep > s) ep = getFirst(ep - 1); else break; }
        return {s, ep};
      }
      const bool lok = qualify(e - ls, minSize, added), rok = qualify(e - rs, minSize, added);
      if (lok && rok) return {D.randint(0, 2) == 0 ? ls : rs, e};
      if (lok) return {ls, e};
      if (rok) return {rs, e};
      return {rs, e};
    };

    const std::vector<int> order = D.randperm(nChains);
    int added = 0, remaining = n - metalCount;
    S.segs.clear();
    for (int i : order) {
      if (added >= cropSize) break;
      if (S.chainMetal[(size_t)i]) continue;
      const int L = chainLenP[i];
      remaining -= L;
      const int lo = std::min(L, std::max(0, cropSize - (added + remaining))), hi = std::min(cropSize - added, L);
      const int size0 = D.randint(lo, hi + 1);
      const int start0 = D.randint(0, L - size0 + 1);
      auto [s, e] = ends(offsetP[i] + start0, offsetP[i] + start0 + size0, lo, added);
      if (e < s) throw std::runtime_error("invalid crop indices");
      if (e > s) S.segs.push_back({s, e});
      added += e - s;
    }
    if (added > cropSize) throw std::runtime_error("contiguous crop past its size");
    std::sort(S.segs.begin(), S.segs.end());
    bool disjoint = true;
    for (size_t i = 1; i < S.segs.size(); ++i) {
      if (S.segs[i].first < S.segs[i - 1].second) { disjoint = false; break; }
    }
    std::vector<int> keep;
    keep.resize((size_t)added);
    int* kp = keep.data();
    size_t wpos = 0;
    for (const auto& [s, e] : S.segs) {
      for (int t = s; t < e; ++t) kp[wpos++] = t;
    }
    if (!disjoint) std::sort(keep.begin(), keep.end());
    out.keep = std::move(keep);
    return out;
  }

  // spatial / interface: build O(1) refChains membership test while scanning resolved centres, uid contiguity, and ref AABB.
  detail::FlatIntMap refSet;
  const size_t nRefCh = refChains.size();
  const int rc0 = nRefCh >= 1 ? refChains[0] : 0;
  const int rc1 = nRefCh >= 2 ? refChains[1] : 0;
  if (nRefCh > 2) {
    refSet.init(nRefCh);
    for (int c : refChains) refSet.insertSet(c);
  }
  auto inRefChains = [&](int c) noexcept -> bool {
    if (nRefCh == 0) return false;
    if (nRefCh == 1) return c == rc0;
    if (nRefCh == 2) return c == rc0 || c == rc1;
    return refSet.find(c) >= 0;
  };

  S.refRes.resize((size_t)n);
  int* __restrict__ refResOut = S.refRes.data();
  int nRefRes = 0;
  bool coordsGridSafe = true;
  bool anyResolved = false, multiResolvedChains = false;
  int firstResolvedChain = 0;
  int maxUid = -1, prevUid = -2;
  bool uidContig = true;
  uint32_t maxCoordBits = 0;
  float refMinX = std::numeric_limits<float>::infinity(), refMaxX = -std::numeric_limits<float>::infinity();
  float refMinY = std::numeric_limits<float>::infinity(), refMaxY = -std::numeric_limits<float>::infinity();
  float refMinZ = std::numeric_limits<float>::infinity(), refMaxZ = -std::numeric_limits<float>::infinity();

  if (method == 1) {
    for (int t = 0; t < n; ++t) {
      const int u = tp[t].uid;
      if (u >= 0) {
        if (u > maxUid) maxUid = u;
        else if (u != prevUid) uidContig = false;
      }
      prevUid = u;
      if (tp[t].resolved) {
        uint32_t u0, u1, u2;
        std::memcpy(&u0, &tp[t].c[0], 4);
        std::memcpy(&u1, &tp[t].c[1], 4);
        std::memcpy(&u2, &tp[t].c[2], 4);
        const uint32_t mb = std::max(u0 & 0x7fffffffu, std::max(u1 & 0x7fffffffu, u2 & 0x7fffffffu));
        if (mb > maxCoordBits) maxCoordBits = mb;
        if (inRefChains(tp[t].chain)) refResOut[nRefRes++] = t;
      }
    }
  } else {
    for (int t = 0; t < n; ++t) {
      const int u = tp[t].uid;
      if (u >= 0) {
        if (u > maxUid) maxUid = u;
        else if (u != prevUid) uidContig = false;
      }
      prevUid = u;
      if (tp[t].resolved) {
        uint32_t u0, u1, u2;
        std::memcpy(&u0, &tp[t].c[0], 4);
        std::memcpy(&u1, &tp[t].c[1], 4);
        std::memcpy(&u2, &tp[t].c[2], 4);
        const uint32_t mb = std::max(u0 & 0x7fffffffu, std::max(u1 & 0x7fffffffu, u2 & 0x7fffffffu));
        if (mb > maxCoordBits) maxCoordBits = mb;
        const int ch = tp[t].chain;
        if (!anyResolved) {
          anyResolved = true;
          firstResolvedChain = ch;
        } else if (ch != firstResolvedChain) {
          multiResolvedChains = true;
        }
        if (inRefChains(ch)) {
          refResOut[nRefRes++] = t;
          const float x = tp[t].c[0], y = tp[t].c[1], z = tp[t].c[2];
          if (x < refMinX) refMinX = x;
          if (x > refMaxX) refMaxX = x;
          if (y < refMinY) refMinY = y;
          if (y > refMaxY) refMaxY = y;
          if (z < refMinZ) refMinZ = z;
          if (z > refMaxZ) refMaxZ = z;
        }
      }
    }
  }
  S.refRes.resize((size_t)nRefRes);

  // 0x54800000u == 2^42 (~4.4e12f < 1e13f); if any resolved coord reached >= 2^42 (incl. Inf/NaN), validate exactly.
  if (maxCoordBits >= 0x54800000u) {
    for (int t = 0; t < n; ++t) {
      if (!tp[t].resolved) continue;
      const auto& c = tp[t].c;
      if (!std::isfinite(c[0]) || !std::isfinite(c[1]) || !std::isfinite(c[2])) {
        throw std::runtime_error("Non-finite resolved crop centre");
      }
      if (std::fabs((double)c[0]) >= 1e13 || std::fabs((double)c[1]) >= 1e13 || std::fabs((double)c[2]) >= 1e13) {
        coordsGridSafe = false;
      }
    }
  }

  auto distanceSq = [&](int a, int b) noexcept -> double {
    const double dx = (double)tp[a].c[0] - (double)tp[b].c[0];
    const double dy = (double)tp[a].c[1] - (double)tp[b].c[1];
    const double dz = (double)tp[a].c[2] - (double)tp[b].c[2];
    double v = 0.0;
    v += dx * dx;
    v += dy * dy;
    v += dz * dz;
    return v;
  };
  auto distance = [&](int a, int b) noexcept -> float {
    return (float)std::sqrt(distanceSq(a, b));
  };

  int a = -1;
  if (method == 1) {
    if (S.refRes.empty()) throw std::runtime_error("No resolved atoms in reference tokens!");
    a = S.refRes[(size_t)D.randint(0, (int)S.refRes.size())];
  } else {
    S.ifaceToks.clear();
    const int nRef = (int)S.refRes.size();
    if (nRef > 0 && multiResolvedChains) {
      if (coordsGridSafe) {
        // Exact 3D spatial voxel grid (CELL = 16.0, INV_CELL_D = 0.0625 = 2^-4 > 15.0 A so binary FP floor never misses a < 15 A pair).
        constexpr double INV_CELL_D = 0.0625;
        const int64_t bx0 = (int64_t)std::floor((double)refMinX * INV_CELL_D) - 1;
        const int64_t bx1 = (int64_t)std::floor((double)refMaxX * INV_CELL_D) + 1;
        const int64_t by0 = (int64_t)std::floor((double)refMinY * INV_CELL_D) - 1;
        const int64_t by1 = (int64_t)std::floor((double)refMaxY * INV_CELL_D) + 1;
        const int64_t bz0 = (int64_t)std::floor((double)refMinZ * INV_CELL_D) - 1;
        const int64_t bz1 = (int64_t)std::floor((double)refMaxZ * INV_CELL_D) + 1;
        const int64_t nx64 = bx1 - bx0 + 1, ny64 = by1 - by0 + 1, nz64 = bz1 - bz0 + 1;
        float fMinX = refMinX - 15.125f, fMaxX = refMaxX + 15.125f;
        float fMinY = refMinY - 15.125f, fMaxY = refMaxY + 15.125f;
        float fMinZ = refMinZ - 15.125f, fMaxZ = refMaxZ + 15.125f;

        if (nx64 > 0 && ny64 > 0 && nz64 > 0 && nx64 <= 128 && ny64 <= 128 && nz64 <= 128 &&
            nx64 * ny64 * nz64 <= 32768) {
          // Reverse dense L1-resident grid on refRes only + chain-aware cell pruning + stride-16 dynamic swap-delete + SoA SIMD.
          const int nx = (int)nx64, ny = (int)ny64, nz = (int)nz64;
          const int G = nx * ny * nz, sy = nz, sx = ny * nz;
          const int dGid[27] = {
              0,
              -1, 1, -sy, sy, -sx, sx,
              -sy - 1, -sy + 1, sy - 1, sy + 1, -sx - 1, -sx + 1, sx - 1, sx + 1, -sx - sy, -sx + sy, sx - sy, sx + sy,
              -sx - sy - 1, -sx - sy + 1, -sx + sy - 1, -sx + sy + 1, sx - sy - 1, sx - sy + 1, sx + sy - 1, sx + sy + 1
          };

          S.cellCount.assign((size_t)G, 0);
          S.cellFirstCh.resize((size_t)G);
          S.cellMulti.assign((size_t)G, 0);
          S.cellActState.assign((size_t)G, 0);  // 0 = empty, 1 = single chain cellActCh[g], 2 = multi-chain
          S.cellActCh.resize((size_t)G);
          S.refGid.resize((size_t)nRef);

          int* __restrict__ cntP = S.cellCount.data();
          int* __restrict__ firstP = S.cellFirstCh.data();
          uint8_t* __restrict__ multiP = S.cellMulti.data();
          uint8_t* __restrict__ actStP = S.cellActState.data();
          int* __restrict__ actChP = S.cellActCh.data();
          int* __restrict__ rgP = S.refGid.data();
          const int* __restrict__ refResP = S.refRes.data();

          auto markNbr = [&](int g, uint8_t st, int ch) noexcept {
            for (int o = 0; o < 27; ++o) {
              const int ng = g + dGid[o];
              const uint8_t cur = actStP[ng];
              if (st == 2 || (cur == 1 && actChP[ng] != ch)) {
                actStP[ng] = 2;
              } else if (cur == 0) {
                actStP[ng] = 1;
                actChP[ng] = ch;
              }
            }
          };

          for (int i = 0; i < nRef; ++i) {
            const int tRef = refResP[i];
            const int gx = (int)((int64_t)std::floor((double)tp[tRef].c[0] * INV_CELL_D) - bx0);
            const int gy = (int)((int64_t)std::floor((double)tp[tRef].c[1] * INV_CELL_D) - by0);
            const int gz = (int)((int64_t)std::floor((double)tp[tRef].c[2] * INV_CELL_D) - bz0);
            const int gid = gx * sx + gy * sy + gz;
            rgP[i] = gid;
            const int ch = tp[tRef].chain;
            const int prev = cntP[gid]++;
            if (prev == 0) {
              firstP[gid] = ch;
              markNbr(gid, 1, ch);
            } else if (!multiP[gid] && firstP[gid] != ch) {
              multiP[gid] = 1;
              markNbr(gid, 2, 0);
            }
          }

          S.cellStart.resize((size_t)G + 1u);
          S.cellEnd.resize((size_t)G);
          int* __restrict__ startP = S.cellStart.data();
          int* __restrict__ endP = S.cellEnd.data();
          int total = 0;
          for (int g = 0; g < G; ++g) {
            startP[g] = total;
            total += cntP[g];
            endP[g] = total;
            cntP[g] = 0;
          }
          startP[G] = total;

          S.refX.resize((size_t)nRef);
          S.refY.resize((size_t)nRef);
          S.refZ.resize((size_t)nRef);
          S.refCh.resize((size_t)nRef);
          S.refIdx.resize((size_t)nRef);
          float* __restrict__ rxP = S.refX.data();
          float* __restrict__ ryP = S.refY.data();
          float* __restrict__ rzP = S.refZ.data();
          int* __restrict__ rchP = S.refCh.data();
          int* __restrict__ ridxP = S.refIdx.data();

          for (int i = 0; i < nRef; ++i) {
            const int gid = rgP[i];
            const int dst = startP[gid] + cntP[gid]++;
            const int tRef = refResP[i];
            rxP[dst] = tp[tRef].c[0];
            ryP[dst] = tp[tRef].c[1];
            rzP[dst] = tp[tRef].c[2];
            rchP[dst] = tp[tRef].chain;
            ridxP[dst] = i;
          }

          S.refHit.assign((size_t)nRef, 0);
          uint8_t* __restrict__ hitP = S.refHit.data();
          S.nbrOff.assign((size_t)G, -1);
          S.nbrLen.resize((size_t)G);
          S.nbrPool.clear();
          int remaining = nRef;

          auto visitB = [&](int b) noexcept {
            if (!tp[b].resolved) return;
            const float bx = tp[b].c[0], by = tp[b].c[1], bz = tp[b].c[2];
            if (bx < fMinX || bx > fMaxX || by < fMinY || by > fMaxY || bz < fMinZ || bz > fMaxZ) return;
            const int64_t cx = (int64_t)std::floor((double)bx * INV_CELL_D);
            const int64_t cy = (int64_t)std::floor((double)by * INV_CELL_D);
            const int64_t cz = (int64_t)std::floor((double)bz * INV_CELL_D);
            if (cx < bx0 || cx > bx1 || cy < by0 || cy > by1 || cz < bz0 || cz > bz1) return;
            const int gx = (int)(cx - bx0);
            const int gy = (int)(cy - by0);
            const int gz = (int)(cz - bz0);
            const int gid = gx * sx + gy * sy + gz;
            const uint8_t st = actStP[gid];
            const int chB = tp[b].chain;
            if (st == 0 || (st == 1 && actChP[gid] == chB)) return;

            int off = S.nbrOff[(size_t)gid];
            int nlen = S.nbrLen[(size_t)gid];
            if (off < 0) {
              off = (int)S.nbrPool.size();
              const int xLo = std::max(1, gx - 1), xHi = std::min(nx - 2, gx + 1);
              const int yLo = std::max(1, gy - 1), yHi = std::min(ny - 2, gy + 1);
              const int zLo = std::max(1, gz - 1), zHi = std::min(nz - 2, gz + 1);
              for (int qx = xLo; qx <= xHi; ++qx) {
                for (int qy = yLo; qy <= yHi; ++qy) {
                  for (int qz = zLo; qz <= zHi; ++qz) {
                    const int ng = qx * sx + qy * sy + qz;
                    if (endP[ng] > startP[ng]) S.nbrPool.push_back(ng);
                  }
                }
              }
              nlen = (int)S.nbrPool.size() - off;
              S.nbrOff[(size_t)gid] = off;
              S.nbrLen[(size_t)gid] = nlen;
            }
            int* __restrict__ nPtr = S.nbrPool.data() + off;
            int wNbr = 0;
            for (int ni = 0; ni < nlen; ++ni) {
              const int ng = nPtr[ni];
              int ce = endP[ng];
              const int cs0 = startP[ng];
              if (ce <= cs0) continue;
              if (multiP[ng] || firstP[ng] != chB) {
                ce = detail::sweepRefCell(bx, by, bz, chB, rxP, ryP, rzP, rchP, ridxP, hitP, cs0, ce, remaining);
                endP[ng] = ce;
              }
              if (ce > cs0) nPtr[wNbr++] = ng;
            }
            S.nbrLen[(size_t)gid] = wNbr;
            if (wNbr == 0) actStP[gid] = 0;
          };

          // Stride-16 passes knock out 90-100% of interface ref tokens in ~1/8th of n; tighten bbox before sequential cleanup.
          for (int b = 0; b < n && remaining > 0; b += 16) visitB(b);
          for (int b = 8; b < n && remaining > 0; b += 16) visitB(b);
          if (remaining > 0) {
            if (remaining < nRef) {
              float uMinX = std::numeric_limits<float>::infinity(), uMaxX = -std::numeric_limits<float>::infinity();
              float uMinY = std::numeric_limits<float>::infinity(), uMaxY = -std::numeric_limits<float>::infinity();
              float uMinZ = std::numeric_limits<float>::infinity(), uMaxZ = -std::numeric_limits<float>::infinity();
              std::memset(actStP, 0, (size_t)G);
              for (int g = 0; g < G; ++g) {
                const int cs0 = startP[g], ce = endP[g];
                if (ce <= cs0) continue;
                markNbr(g, multiP[g] ? 2 : 1, firstP[g]);
                for (int p = cs0; p < ce; ++p) {
                  const float x = rxP[p], y = ryP[p], z = rzP[p];
                  if (x < uMinX) uMinX = x;
                  if (x > uMaxX) uMaxX = x;
                  if (y < uMinY) uMinY = y;
                  if (y > uMaxY) uMaxY = y;
                  if (z < uMinZ) uMinZ = z;
                  if (z > uMaxZ) uMaxZ = z;
                }
              }
              fMinX = uMinX - 15.125f; fMaxX = uMaxX + 15.125f;
              fMinY = uMinY - 15.125f; fMaxY = uMaxY + 15.125f;
              fMinZ = uMinZ - 15.125f; fMaxZ = uMaxZ + 15.125f;
            }
            for (int b = 0; b < n && remaining > 0; ++b) {
              if ((b & 7) == 0) continue;
              visitB(b);
            }
          }

          for (int i = 0; i < nRef; ++i) {
            if (hitP[i]) S.ifaceToks.push_back(refResP[i]);
          }
        } else {
          // Sparse hash voxel grid fallback for ultra-spread coordinates (bbox-culled + SoA SIMD).
          size_t hcap = 32;
          while (hcap < (size_t)n * 2u + 16u) hcap <<= 1;
          const size_t hmask = hcap - 1;
          std::vector<uint32_t> htab(hcap, 0u);
          std::vector<detail::CellBucket> buckets;
          buckets.reserve((size_t)n);
          std::vector<int> tokBucket((size_t)n, -1);

          for (int b = 0; b < n; ++b) {
            if (!tp[b].resolved) continue;
            const float x = tp[b].c[0], y = tp[b].c[1], z = tp[b].c[2];
            if (x < fMinX || x > fMaxX || y < fMinY || y > fMaxY || z < fMinZ || z > fMaxZ) continue;
            const int64_t cx = (int64_t)std::floor((double)x * INV_CELL_D);
            const int64_t cy = (int64_t)std::floor((double)y * INV_CELL_D);
            const int64_t cz = (int64_t)std::floor((double)z * INV_CELL_D);
            size_t pos = (size_t)detail::hashVoxel(cx, cy, cz) & hmask;
            int bid = -1;
            while (true) {
              const uint32_t slot = htab[pos];
              if (slot == 0u) {
                bid = (int)buckets.size();
                htab[pos] = (uint32_t)(bid + 1);
                buckets.push_back({cx, cy, cz, 0, 1, tp[b].chain, false});
                break;
              }
              auto& bk = buckets[(size_t)(slot - 1u)];
              if (bk.cx == cx && bk.cy == cy && bk.cz == cz) {
                bid = (int)(slot - 1u);
                ++bk.count;
                if (bk.firstChain != tp[b].chain) bk.multiChain = true;
                break;
              }
              pos = (pos + 1) & hmask;
            }
            tokBucket[(size_t)b] = bid;
          }

          int totalRes = 0;
          for (auto& bk : buckets) { bk.start = totalRes; totalRes += bk.count; bk.count = 0; }
          std::unique_ptr<float[]> cellX(totalRes ? new float[(size_t)totalRes] : nullptr);
          std::unique_ptr<float[]> cellY(totalRes ? new float[(size_t)totalRes] : nullptr);
          std::unique_ptr<float[]> cellZ(totalRes ? new float[(size_t)totalRes] : nullptr);
          std::unique_ptr<int[]> cellCh(totalRes ? new int[(size_t)totalRes] : nullptr);
          for (int b = 0; b < n; ++b) {
            const int bid = tokBucket[(size_t)b];
            if (bid >= 0) {
              auto& bk = buckets[(size_t)bid];
              const int dst = bk.start + bk.count++;
              cellX[dst] = tp[b].c[0]; cellY[dst] = tp[b].c[1]; cellZ[dst] = tp[b].c[2]; cellCh[dst] = tp[b].chain;
            }
          }

          for (int tRef : S.refRes) {
            const int chA = tp[tRef].chain;
            const auto& ownBk = buckets[(size_t)tokBucket[(size_t)tRef]];
            const int64_t cx = ownBk.cx, cy = ownBk.cy, cz = ownBk.cz;
            const float ax = tp[tRef].c[0], ay = tp[tRef].c[1], az = tp[tRef].c[2];
            bool hit = false;
            for (int64_t dx = -1; dx <= 1 && !hit; ++dx) {
              for (int64_t dy = -1; dy <= 1 && !hit; ++dy) {
                for (int64_t dz = -1; dz <= 1 && !hit; ++dz) {
                  const int64_t qx = cx + dx, qy = cy + dy, qz = cz + dz;
                  size_t pos = (size_t)detail::hashVoxel(qx, qy, qz) & hmask;
                  while (true) {
                    const uint32_t slot = htab[pos];
                    if (slot == 0u) break;
                    const auto& bk = buckets[(size_t)(slot - 1u)];
                    if (bk.cx == qx && bk.cy == qy && bk.cz == qz) {
                      if (bk.multiChain || bk.firstChain != chA) {
                        if (detail::cellScanHit(ax, ay, az, chA, cellX.get(), cellY.get(), cellZ.get(), cellCh.get(),
                                                bk.start, bk.start + bk.count)) {
                          hit = true;
                        }
                      }
                      break;
                    }
                    pos = (pos + 1) & hmask;
                  }
                }
              }
            }
            if (hit) S.ifaceToks.push_back(tRef);
          }
        }
      } else {
        for (int tRef : S.refRes) {
          bool hit = false;
          for (int b = 0; b < n && !hit; ++b) {
            hit = tp[b].resolved && tp[b].chain != tp[tRef].chain && distance(tRef, b) < 15.0f;
          }
          if (hit) S.ifaceToks.push_back(tRef);
        }
      }
    }
    if (S.ifaceToks.empty() && refChains.size() == 1) {
      if (S.refRes.empty()) throw std::runtime_error("No resolved atoms in reference tokens!");
      a = S.refRes[(size_t)D.randint(0, (int)S.refRes.size())];
    } else {
      if (S.ifaceToks.empty()) throw std::runtime_error("No resolved atoms in reference tokens!");
      a = S.ifaceToks[(size_t)D.randint(0, (int)S.ifaceToks.size())];
    }
  }
  out.reference = a;

  const int k = std::max(0, std::min(cropSize, n));
  if (k == 0) {
    out.keep.clear();
    return out;
  }
  if (k == n) {
    out.keep.resize((size_t)n);
    for (int t = 0; t < n; ++t) out.keep[(size_t)t] = t;
    return out;
  }

  std::vector<int> keep;
  keep.resize((size_t)k);
  int* __restrict__ kp = keep.data();
  const double axd = (double)tp[a].c[0], ayd = (double)tp[a].c[1], azd = (double)tp[a].c[2];
  constexpr uint32_t kInfBits = 0x7f800000u;

  bool topKDone = false;
  if (coordsGridSafe && n >= 512 && k * 2 <= n && n <= 100000000) {
    // 1-pass exact sample-pivot d2f pruning: estimate a conservative upper bound `pivot` from 256 strided tokens,
    // skip all tokens with d2f > (pivot * (1 + 1e-4) + 1e-4)^2 (guaranteed exactKey > pivot), and verify nLe >= k.
    const float axf = tp[a].c[0], ayf = tp[a].c[1], azf = tp[a].c[2];
    constexpr int kS = 256;
    float samp[kS];
    const int step = n / kS;
    for (int s = 0; s < kS; ++s) {
      const int idx = s * step;
      if (tp[idx].resolved) {
        const float dx = axf - tp[idx].c[0], dy = ayf - tp[idx].c[1], dz = azf - tp[idx].c[2];
        samp[s] = std::sqrt(dx * dx + dy * dy + dz * dz) + (float)idx * 1e-3f;
      } else {
        samp[s] = std::numeric_limits<float>::infinity();
      }
    }
    const int qIdx = std::min(kS - 1, (int)((size_t)kS * (size_t)k / (size_t)n) + 12);
    std::nth_element(samp, samp + qIdx, samp + kS);
    const float pivot = samp[qIdx];
    const double pivotHiD = (double)pivot * (1.0 + 1e-4) + 1e-4;
    const double pivotHiSqD = pivotHiD * pivotHiD;

    if (pivot > 0.0f && std::isfinite(pivot) && pivotHiSqD < 1e37) {
      const uint32_t pivotFb = detail::floatBitsNonNeg(pivot);
      const float pivotHiSq = (float)pivotHiSqD;
      S.border.clear();
      int nLe = 0;
      auto pushCand = [&](int i) noexcept {
        if (!tp[i].resolved) return;
        const double dx = axd - (double)tp[i].c[0];
        const double dy = ayd - (double)tp[i].c[1];
        const double dz = azd - (double)tp[i].c[2];
        double d2 = 0.0;
        d2 += dx * dx;
        d2 += dy * dy;
        d2 += dz * dz;
        const float key = (float)std::sqrt(d2) + (float)i * 1e-3f;
        const uint32_t fb = detail::floatBitsNonNeg(key);
        S.border.push_back(((uint64_t)fb << 32) | (uint32_t)i);
        nLe += (fb <= pivotFb);
      };

      int b = 0;
#if defined(__AVX2__) && !defined(__CUDACC__)
      {
        const __m256 vax = _mm256_set1_ps(axf), vay = _mm256_set1_ps(ayf), vaz = _mm256_set1_ps(azf);
        const __m256 vLim = _mm256_set1_ps(pivotHiSq);
        for (; b + 8 <= n; b += 8) {
          const __m256 bx = _mm256_setr_ps(tp[b].c[0], tp[b + 1].c[0], tp[b + 2].c[0], tp[b + 3].c[0],
                                           tp[b + 4].c[0], tp[b + 5].c[0], tp[b + 6].c[0], tp[b + 7].c[0]);
          const __m256 byv = _mm256_setr_ps(tp[b].c[1], tp[b + 1].c[1], tp[b + 2].c[1], tp[b + 3].c[1],
                                            tp[b + 4].c[1], tp[b + 5].c[1], tp[b + 6].c[1], tp[b + 7].c[1]);
          const __m256 bz = _mm256_setr_ps(tp[b].c[2], tp[b + 1].c[2], tp[b + 2].c[2], tp[b + 3].c[2],
                                           tp[b + 4].c[2], tp[b + 5].c[2], tp[b + 6].c[2], tp[b + 7].c[2]);
          const __m256 dx = _mm256_sub_ps(vax, bx);
          const __m256 dy = _mm256_sub_ps(vay, byv);
          const __m256 dz = _mm256_sub_ps(vaz, bz);
          const __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)),
                                          _mm256_mul_ps(dz, dz));
          uint32_t m = (uint32_t)_mm256_movemask_ps(_mm256_cmp_ps(d2, vLim, _CMP_LE_OQ));
          while (m) {
            const int lane = detail::ctz32(m);
            pushCand(b + lane);
            m &= m - 1;
          }
        }
      }
#elif defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
      {
        const float32x4_t vax = vdupq_n_f32(axf), vay = vdupq_n_f32(ayf), vaz = vdupq_n_f32(azf);
        const float32x4_t vLim = vdupq_n_f32(pivotHiSq);
        for (; b + 4 <= n; b += 4) {
          const float bxA[4] = {tp[b].c[0], tp[b + 1].c[0], tp[b + 2].c[0], tp[b + 3].c[0]};
          const float byA[4] = {tp[b].c[1], tp[b + 1].c[1], tp[b + 2].c[1], tp[b + 3].c[1]};
          const float bzA[4] = {tp[b].c[2], tp[b + 1].c[2], tp[b + 2].c[2], tp[b + 3].c[2]};
          const float32x4_t dx = vsubq_f32(vax, vld1q_f32(bxA));
          const float32x4_t dy = vsubq_f32(vay, vld1q_f32(byA));
          const float32x4_t dz = vsubq_f32(vaz, vld1q_f32(bzA));
          const float32x4_t d2 = vaddq_f32(vaddq_f32(vmulq_f32(dx, dx), vmulq_f32(dy, dy)), vmulq_f32(dz, dz));
          const uint32x4_t pass = vcleq_f32(d2, vLim);
          if (vmaxvq_u32(pass) == 0) continue;
          if (vgetq_lane_u32(pass, 0)) pushCand(b);
          if (vgetq_lane_u32(pass, 1)) pushCand(b + 1);
          if (vgetq_lane_u32(pass, 2)) pushCand(b + 2);
          if (vgetq_lane_u32(pass, 3)) pushCand(b + 3);
        }
      }
#endif
      for (; b < n; ++b) {
        if (!tp[b].resolved) continue;
        const float dx = axf - tp[b].c[0], dy = ayf - tp[b].c[1], dz = azf - tp[b].c[2];
        if (dx * dx + dy * dy + dz * dz <= pivotHiSq) pushCand(b);
      }

      if (nLe >= k) {
        if ((int)S.border.size() > k) {
          std::nth_element(S.border.begin(), S.border.begin() + k, S.border.end());
        }
        for (int i = 0; i < k; ++i) kp[i] = (int)(uint32_t)S.border[(size_t)i];
        std::sort(keep.begin(), keep.end());
        topKDone = true;
      }
    }
  }

  if (!topKDone && coordsGridSafe && n >= 256 && n <= 100000000) {
    // Two-stage 0-ULP top-k selection:
    // Stage 1: fast float32 SIMD approximate key + 2048-bucket radix histogram (error < 1e-6 relative when |c| < 1e13).
    // Stage 2: exact scalar double sqrt + tie-break ONLY on the ~1-2% boundary band around the k-th bucket.
    const float axf = tp[a].c[0], ayf = tp[a].c[1], azf = tp[a].c[2];
    S.approxFb.resize((size_t)n);
    uint32_t* __restrict__ afb = S.approxFb.data();
    uint32_t hist[2048] = {};

    int b = 0;
#if defined(__AVX2__) && !defined(__CUDACC__)
    {
      const __m256 vax = _mm256_set1_ps(axf), vay = _mm256_set1_ps(ayf), vaz = _mm256_set1_ps(azf);
      const __m256 vScale = _mm256_set1_ps(1e-3f);
      for (; b + 8 <= n; b += 8) {
        const __m256 bx = _mm256_setr_ps(tp[b].c[0], tp[b + 1].c[0], tp[b + 2].c[0], tp[b + 3].c[0],
                                         tp[b + 4].c[0], tp[b + 5].c[0], tp[b + 6].c[0], tp[b + 7].c[0]);
        const __m256 byv = _mm256_setr_ps(tp[b].c[1], tp[b + 1].c[1], tp[b + 2].c[1], tp[b + 3].c[1],
                                          tp[b + 4].c[1], tp[b + 5].c[1], tp[b + 6].c[1], tp[b + 7].c[1]);
        const __m256 bz = _mm256_setr_ps(tp[b].c[2], tp[b + 1].c[2], tp[b + 2].c[2], tp[b + 3].c[2],
                                         tp[b + 4].c[2], tp[b + 5].c[2], tp[b + 6].c[2], tp[b + 7].c[2]);
        const __m256 dx = _mm256_sub_ps(vax, bx);
        const __m256 dy = _mm256_sub_ps(vay, byv);
        const __m256 dz = _mm256_sub_ps(vaz, bz);
        const __m256 d2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)),
                                        _mm256_mul_ps(dz, dz));
        const __m256 idx = _mm256_setr_ps((float)b, (float)(b + 1), (float)(b + 2), (float)(b + 3),
                                          (float)(b + 4), (float)(b + 5), (float)(b + 6), (float)(b + 7));
        const __m256 key = _mm256_add_ps(_mm256_sqrt_ps(d2), _mm256_mul_ps(idx, vScale));
        alignas(32) uint32_t u[8];
        _mm256_store_si256((__m256i*)u, _mm256_castps_si256(key));
        for (int l = 0; l < 8; ++l) {
          const uint32_t fb = tp[b + l].resolved ? (u[l] & 0x7fffffffu) : kInfBits;
          afb[b + l] = fb;
          ++hist[fb >> 20];
        }
      }
    }
#elif defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
    {
      const float32x4_t vax = vdupq_n_f32(axf), vay = vdupq_n_f32(ayf), vaz = vdupq_n_f32(azf);
      const float32x4_t vScale = vdupq_n_f32(1e-3f);
      const uint32x4_t vAbsM = vdupq_n_u32(0x7fffffffu);
      const uint32x4_t vInf = vdupq_n_u32(kInfBits);
      for (; b + 4 <= n; b += 4) {
        const float bxA[4] = {tp[b].c[0], tp[b + 1].c[0], tp[b + 2].c[0], tp[b + 3].c[0]};
        const float byA[4] = {tp[b].c[1], tp[b + 1].c[1], tp[b + 2].c[1], tp[b + 3].c[1]};
        const float bzA[4] = {tp[b].c[2], tp[b + 1].c[2], tp[b + 2].c[2], tp[b + 3].c[2]};
        const uint32_t rmA[4] = {tp[b].resolved ? 0xffffffffu : 0u, tp[b + 1].resolved ? 0xffffffffu : 0u,
                                 tp[b + 2].resolved ? 0xffffffffu : 0u, tp[b + 3].resolved ? 0xffffffffu : 0u};
        const float32x4_t dx = vsubq_f32(vax, vld1q_f32(bxA));
        const float32x4_t dy = vsubq_f32(vay, vld1q_f32(byA));
        const float32x4_t dz = vsubq_f32(vaz, vld1q_f32(bzA));
        const float32x4_t d2 = vaddq_f32(vaddq_f32(vmulq_f32(dx, dx), vmulq_f32(dy, dy)), vmulq_f32(dz, dz));
        const float idxA[4] = {(float)b, (float)(b + 1), (float)(b + 2), (float)(b + 3)};
        const float32x4_t key = vaddq_f32(vsqrtq_f32(d2), vmulq_f32(vld1q_f32(idxA), vScale));
        const uint32x4_t fb = vbslq_u32(vld1q_u32(rmA), vandq_u32(vreinterpretq_u32_f32(key), vAbsM), vInf);
        vst1q_u32(afb + b, fb);
        const uint32x4_t bk = vshrq_n_u32(fb, 20);
        ++hist[vgetq_lane_u32(bk, 0)];
        ++hist[vgetq_lane_u32(bk, 1)];
        ++hist[vgetq_lane_u32(bk, 2)];
        ++hist[vgetq_lane_u32(bk, 3)];
      }
    }
#endif
    for (; b < n; ++b) {
      uint32_t fb = kInfBits;
      if (tp[b].resolved) {
        const float dx = axf - tp[b].c[0], dy = ayf - tp[b].c[1], dz = azf - tp[b].c[2];
        const float key = std::sqrt(dx * dx + dy * dy + dz * dz) + (float)b * 1e-3f;
        fb = detail::floatBitsNonNeg(key);
      }
      afb[b] = fb;
      ++hist[fb >> 20];
    }

    uint32_t cutB = 0, prefix = 0;
    for (; cutB < 2048; ++cutB) {
      if (prefix + hist[cutB] >= (uint32_t)k) break;
      prefix += hist[cutB];
    }
    constexpr uint32_t kInfBucket = kInfBits >> 20;
    if (cutB >= kInfBucket) {
      // Top-k includes unresolved (+inf) tokens: take all resolved tokens plus first (k - prefix) unresolved tokens.
      uint32_t infNeed = (uint32_t)k - prefix;
      size_t w = 0;
      for (int i = 0; i < n; ++i) {
        if (afb[i] < kInfBits) {
          kp[w++] = i;
        } else if (infNeed > 0) {
          kp[w++] = i;
          --infNeed;
        }
      }
    } else {
      const uint32_t cutLoU = cutB << 20;
      const uint32_t cutHiU = (cutB + 1u) << 20;
      float cutLoF, cutHiF;
      std::memcpy(&cutLoF, &cutLoU, 4);
      std::memcpy(&cutHiF, &cutHiU, 4);
      const double loSafeD = (double)cutLoF * (1.0 - 1e-4) - 1e-4;
      const uint32_t loSafeU = loSafeD > 0.0 ? detail::floatBitsNonNeg((float)loSafeD) : 0u;
      uint32_t hiSafeU = kInfBits - 1u;
      if (cutHiU < kInfBits) {
        const double hiSafeD = (double)cutHiF * (1.0 + 1e-4) + 1e-4;
        if (hiSafeD < (double)std::numeric_limits<float>::max()) {
          hiSafeU = detail::floatBitsNonNeg((float)hiSafeD);
        }
      }
      size_t wLess = 0;
      S.border.clear();
      for (int i = 0; i < n; ++i) {
        const uint32_t fb = afb[i];
        if (fb < loSafeU) {
          kp[wLess++] = i;
        } else if (fb <= hiSafeU) {
          const double dx = axd - (double)tp[i].c[0];
          const double dy = ayd - (double)tp[i].c[1];
          const double dz = azd - (double)tp[i].c[2];
          double d2 = 0.0;
          d2 += dx * dx;
          d2 += dy * dy;
          d2 += dz * dz;
          const float key = (float)std::sqrt(d2) + (float)i * 1e-3f;
          const uint32_t efb = detail::floatBitsNonNeg(key);
          S.border.push_back(((uint64_t)efb << 32) | (uint32_t)i);
        }
      }
      const uint32_t need = (uint32_t)k - (uint32_t)wLess;
      if (need > 0) {
        if (S.border.size() > need) {
          std::nth_element(S.border.begin(), S.border.begin() + need, S.border.end());
        }
        const size_t wMid = wLess;
        for (uint32_t i = 0; i < need; ++i) kp[wLess++] = (int)(uint32_t)S.border[i];
        if (need > 1) std::sort(keep.begin() + (ptrdiff_t)wMid, keep.end());
        if (wMid > 0) std::inplace_merge(keep.begin(), keep.begin() + (ptrdiff_t)wMid, keep.end());
      }
    }
  } else if (!topKDone) {
    // Exact scalar double path for small n or extreme coordinates (|c| >= 1e13).
    std::unique_ptr<uint64_t[]> packed(new uint64_t[(size_t)n]);
    uint64_t* __restrict__ pk = packed.get();
    uint32_t hist[1024] = {};
    for (int b = 0; b < n; ++b) {
      uint32_t fb = kInfBits;
      if (tp[b].resolved) {
        const double dx = axd - (double)tp[b].c[0];
        const double dy = ayd - (double)tp[b].c[1];
        const double dz = azd - (double)tp[b].c[2];
        double d2 = 0.0;
        d2 += dx * dx;
        d2 += dy * dy;
        d2 += dz * dz;
        const float key = (float)std::sqrt(d2) + (float)b * 1e-3f;
        fb = detail::floatBitsNonNeg(key);
      }
      pk[b] = ((uint64_t)fb << 32) | (uint32_t)b;
      ++hist[fb >> 21];
    }
    uint32_t cutB = 0, prefix = 0;
    for (; cutB < 1024; ++cutB) {
      if (prefix + hist[cutB] >= (uint32_t)k) break;
      prefix += hist[cutB];
    }
    const uint32_t need = (uint32_t)k - prefix;
    size_t wLess = 0;
    S.border.clear();
    const uint64_t cutLo = (uint64_t)cutB << 53;
    const uint64_t cutHi = (uint64_t)(cutB + 1u) << 53;
    for (int i = 0; i < n; ++i) {
      const uint64_t v = pk[i];
      if (v < cutLo) kp[wLess++] = i;
      else if (v < cutHi) S.border.push_back(v);
    }
    if (need > 0) {
      if (S.border.size() > need) {
        std::nth_element(S.border.begin(), S.border.begin() + need, S.border.end());
      }
      const size_t wMid = wLess;
      for (uint32_t i = 0; i < need; ++i) kp[wLess++] = (int)(uint32_t)S.border[i];
      if (need > 1) std::sort(keep.begin() + (ptrdiff_t)wMid, keep.end());
      if (wMid > 0) std::inplace_merge(keep.begin(), keep.begin() + (ptrdiff_t)wMid, keep.end());
    }
  }

  // drop_uncompleted_mol: a reference space the crop cuts, dropped whole.
  if (maxUid < 0) {
    out.keep = std::move(keep);
    return out;
  }
  if (uidContig) {
    // O(k) zero-allocation contiguous uid filter: each uid >= 0 occupies one exact interval [L_u, R_u].
    std::vector<int> kept;
    kept.reserve(keep.size());
    size_t i = 0;
    while (i < keep.size()) {
      const int t0 = kp[i];
      const int u = tp[t0].uid;
      if (u < 0) {
        kept.push_back(t0);
        ++i;
        continue;
      }
      size_t j = i + 1;
      while (j < keep.size() && kp[j] == kp[j - 1] + 1 && tp[kp[j]].uid == u) ++j;
      const int tLast = kp[j - 1];
      const bool cutLeft = (t0 > 0 && tp[t0 - 1].uid == u);
      const bool cutRight = (tLast + 1 < n && tp[tLast + 1].uid == u);
      if (!cutLeft && !cutRight) {
        for (size_t q = i; q < j; ++q) kept.push_back(kp[q]);
      }
      i = j;
    }
    out.keep = std::move(kept);
    return out;
  }

  std::vector<uint8_t> in((size_t)n, 0);
  for (int t : keep) in[(size_t)t] = 1;

  std::vector<int> kept;
  kept.reserve(keep.size());
  if ((size_t)maxUid <= (size_t)n * 4u + 64u) {
    std::vector<uint8_t> outside((size_t)maxUid + 1u, 0);
    for (int t = 0; t < n; ++t) {
      if (!in[(size_t)t] && tp[t].uid >= 0) outside[(size_t)tp[t].uid] = 1;
    }
    for (int t : keep) {
      if (tp[t].uid < 0 || !outside[(size_t)tp[t].uid]) kept.push_back(t);
    }
  } else {
    detail::FlatIntMap outside;
    outside.init((size_t)(n - k + 1));
    for (int t = 0; t < n; ++t) {
      if (!in[(size_t)t] && tp[t].uid >= 0) outside.insertSet(tp[t].uid);
    }
    for (int t : keep) {
      if (tp[t].uid < 0 || outside.find(tp[t].uid) < 0) kept.push_back(t);
    }
  }
  out.keep = std::move(kept);
  return out;
}

}  // namespace pxcrop
