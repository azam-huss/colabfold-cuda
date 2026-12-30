// Standalone pure-CPU test for b2crop::interfaces and b2crop::crop bounds/finiteness guards.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>
#include "boltz2crop.h"

int main() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  // 1. interfaces(): cutoff <= 0, non-finite cutoff, and non-finite/huge coordinates must not trigger float-cast-overflow UB.
  {
    std::vector<std::array<double, 3>> pts = {{0, 0, 0}, {1, 0, 0}, {nan, 0, 0}, {inf, 0, 0}, {1e30, 0, 0}};
    std::vector<int> ch = {0, 1, 2, 3, 4};
    if (!b2crop::interfaces(pts, ch, 0.0).empty()) return 1;
    if (!b2crop::interfaces(pts, ch, -5.0).empty()) return 1;
    if (!b2crop::interfaces(pts, ch, nan).empty()) return 1;
    auto pairs = b2crop::interfaces(pts, ch, 5.0);
    if (pairs.size() != 1 || pairs[0] != std::pair<int, int>{0, 1}) {
      fprintf(stderr, "FAIL interfaces_nonfinite: got %zu pairs\n", pairs.size());
      return 1;
    }
  }

  // 2. crop(): inverted neighbourhood range must throw invalid_argument instead of OOB sizes[draw(0)].
  {
    b2crop::Entry E;
    E.tok.push_back({0, 0, {0, 0, 0}, true, 1});
    E.chains = {0};
    bool threw = false;
    try {
      (void)b2crop::crop(E, 10, 100, [](int) { return 0; }, -1, {-1, -1}, 10, 4);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    if (!threw) {
      fprintf(stderr, "FAIL inverted_neighbourhood: expected invalid_argument\n");
      return 1;
    }
  }

  // 3. crop(): empty E.chains with valid resolved tokens must not read chains[draw(0)] OOB.
  {
    b2crop::Entry E;
    E.tok.push_back({0, 0, {0, 0, 0}, true, 1});
    E.tok.push_back({0, 1, {3.8, 0, 0}, true, 1});
    auto keep = b2crop::crop(E, 10, 100, [](int) { return 0; });
    if (keep.size() != 2) {
      fprintf(stderr, "FAIL empty_chains: got %zu tokens\n", keep.size());
      return 1;
    }
  }

  // 4. crop(): NaN resolved coordinate must throw instead of violating strict weak ordering in std::stable_sort.
  {
    b2crop::Entry E;
    E.tok.push_back({0, 0, {0, 0, 0}, true, 1});
    E.tok.push_back({0, 1, {nan, 0, 0}, true, 1});
    E.chains = {0};
    bool threw = false;
    try {
      (void)b2crop::crop(E, 10, 100, [](int) { return 0; });
    } catch (const std::runtime_error&) {
      threw = true;
    }
    if (!threw) {
      fprintf(stderr, "FAIL nan_coord: expected runtime_error\n");
      return 1;
    }
  }

  // 5. FMA-contraction parity witnesses across SIMD and scalar paths (must match squaredDistance/dist under -O3 and -ffp-contract=off).
  {
    volatile double w1x = 0x1.039d9a5128204p+2, w1y = 0x1.e4fdbc8002122p+0, w1z = 0x1.1cf26d2f83007p+1;
    volatile double ox = 0.0, oy = 0.0, oz = 0.0;
    const std::array<double, 3> w1 = {w1x, w1y, w1z};
    const std::array<double, 3> origin = {ox, oy, oz};
    const bool expectHit = b2crop::detail::squaredDistance(w1, origin, 0) <= 25.0;
    for (int pad = 0; pad <= 16; ++pad) {
      std::vector<std::array<double, 3>> pts;
      std::vector<int> ch;
      pts.push_back(origin);
      ch.push_back(0);
      for (int k = 0; k < pad; ++k) { pts.push_back({100.0, 0.0, 0.0}); ch.push_back(1); }
      pts.push_back(w1);
      ch.push_back(1);
      const bool gotHit = !b2crop::interfaces(pts, ch, 5.0).empty();
      if (gotHit != expectHit) {
        fprintf(stderr, "FAIL interfaces_fma_witness (pad=%d): got %d expected %d\n", pad, (int)gotHit, (int)expectHit);
        return 1;
      }
    }
    volatile double w2x = 0x1.43bdfac15f936p+0, w2y = 0x1.b783c776901e2p+1, w2z = 0x1.673aaeeeb91d6p+2;
    const std::array<double, 3> w2 = {w2x, w2y, w2z};
    const double expectD = b2crop::dist(w2, origin);
    // Exercise crop() SIMD distance loop (nValid >= 16) with w2 tied against expectD to ensure exact ordering.
    b2crop::Entry E;
    E.chains = {0};
    E.tok.push_back({0, 0, origin, true, 1});
    for (int i = 0; i < 8; ++i) E.tok.push_back({0, i + 1, {expectD, 0.0, 0.0}, true, 1});
    E.tok.push_back({0, 9, w2, true, 1});
    for (int i = 0; i < 8; ++i) E.tok.push_back({0, 10 + i, {50.0 + i, 0.0, 0.0}, true, 1});
    auto keep = b2crop::crop(E, 10, 100, [](int) { return 0; }, 0, {-1, -1}, 0, 0);
    if (std::find(keep.begin(), keep.end(), 9) == keep.end()) {
      fprintf(stderr, "FAIL crop_simd_fma_witness: token 9 missing from crop\n");
      return 1;
    }
  }

  printf("PASS boltz2crop_safety_test\n");
  return 0;
}
