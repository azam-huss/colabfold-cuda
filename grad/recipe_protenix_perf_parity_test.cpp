// Standalone host-only bit-exact parity and paired benchmark test for grad/recipe_protenix.h.
// Compile & run (works against both unmodified and optimized recipe_protenix.h):
//   c++ -std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror -Igrad grad/recipe_protenix_perf_parity_test.cpp -o recipe_protenix_perf_parity_test
#include "of3loss.h"
#include "of3perm.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

// Minimal host-only stubs matching the types recipe_of3.h / recipe_protenix.h expect from train_core.cuh.
namespace g {
using real = float;
namespace af3 {
struct ConfidenceHead {
  int PB = 50, NB = 64;
};
}  // namespace af3
}  // namespace g

struct Dev {};
struct Sampler {};
struct ParamStub {
  std::string name;
};
struct ParamSetStub {
  std::vector<ParamStub*> all;
};
struct OptStub {
  std::vector<char> frozen;
};
struct OptimizerSetup {
  ParamSetStub& ps;
  OptStub& opt;
};
struct CropWeights {
  double contiguous = 0.2, spatial = 0.4, interface = 0.4;
};
struct Losses {
  double total = 0, diffusion = 0, mse = 0, bond = 0, lddt = 0, distogram = 0;
  double plddt = 0, pde = 0, pae = 0, resolved = 0;
};
struct Example {
  std::string input, set = "pdb";
  int n = 0, dense = 4, P = 0;
  double resolution = 2.0, weight = 1.0, copies = 1.0;
  bool ion = false;
  std::vector<int> preferred;
  std::vector<int> asym, uid, names, isDna, isRna, isLigand;
  std::vector<int> msaCode;
  std::vector<float> msaDel, msaMask;
  std::vector<char> msaPaired;
  std::vector<unsigned char> msaPairedCell;
  std::vector<double> xt, gm;
  std::vector<float> refPos, refMask;
  std::vector<std::array<int, 2>> atomBonds;
  size_t atoms() const { return (size_t)n * (size_t)dense; }
};

inline std::vector<int> subsampleAllMsa(const Example&, std::mt19937_64&, int) { return {}; }
inline std::vector<int> cropTokens(const Example&, const of3::Layout&, int, const CropWeights&,
                                   std::mt19937_64&, std::string&) {
  return {};
}

// Stub px::loss / px::paeLoss / px::frames signatures only needed if diffusionLoss/confidenceLosses are called.
#include "recipe_protenix.h"

namespace {

static uint64_t gFails = 0;

static void check(bool ok, const char* msg) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++gFails;
  }
}

struct Hasher {
  uint64_t h = 14695981039346656037ULL;
  void bytes(const void* p, size_t n) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) {
      h ^= b[i];
      h *= 1099511628211ULL;
    }
  }
  template <typename T>
  void pod(const T& v) {
    bytes(&v, sizeof(T));
  }
  void str(const std::string& s) {
    uint64_t len = s.size();
    pod(len);
    if (len) bytes(s.data(), len);
  }
  template <typename T>
  void vec(const std::vector<T>& v) {
    uint64_t len = v.size();
    pod(len);
    if (len) bytes(v.data(), len * sizeof(T));
  }
};

struct Fixture {
  Example e;
  of3::Layout L;
};

static Fixture buildFixture(int nChains, int tokensPerChain, bool interleaved,
                            const std::vector<int>& preferred, bool oddAsymIds = false) {
  Fixture f;
  const int n = nChains * tokensPerChain;
  const int dense = 2;
  f.e.n = n;
  f.e.dense = dense;
  f.e.preferred = preferred;
  f.e.asym.resize((size_t)n);
  f.e.uid.resize((size_t)n * (size_t)dense);
  f.e.xt.assign((size_t)n * dense * 3, 0.0);
  f.e.gm.assign((size_t)n * dense, 1.0);
  f.L.n = n;
  f.L.dense = dense;
  f.L.exists.assign((size_t)n * dense, 1);
  f.L.atomized.assign((size_t)n, 0);
  f.L.start.assign((size_t)n, 0);
  f.L.lddtRep.assign((size_t)n, 0);

  auto asymFor = [&](int c) -> int {
    if (!oddAsymIds) return c;
    if (c == 0) return INT_MIN;
    if (c == 1) return -1;
    if (c == 2) return 0;
    if (c == 3) return INT_MAX;
    return c * 7 - 1000;
  };

  for (int t = 0; t < n; ++t) {
    const int c = interleaved ? (t % nChains) : (t / tokensPerChain);
    f.e.asym[(size_t)t] = asymFor(c);
    for (int k = 0; k < dense; ++k) f.e.uid[(size_t)t * dense + k] = t;
    const int slot = t * dense + (t % 2);
    f.L.atomized[(size_t)t] = (char)(t % 11 == 0 ? 1 : 0);
    f.L.start[(size_t)t] = t * dense;
    f.L.lddtRep[(size_t)t] = slot;
    // Place chains in a compact 3D cluster so spatial and interface crops always find neighbors.
    const double ang = (double)c * 0.45;
    const double r = 2.0 + (double)(c % 5) * 1.4;
    const double x = r * std::cos(ang) + (double)(t % 5) * 0.9;
    const double y = r * std::sin(ang) + (double)(t % 3) * 0.8;
    const double z = (double)(t / std::max(1, nChains)) * 1.2 + (double)(c / 16) * 1.5;
    f.e.xt[(size_t)slot * 3 + 0] = x;
    f.e.xt[(size_t)slot * 3 + 1] = y;
    f.e.xt[(size_t)slot * 3 + 2] = z;
    f.e.xt[(size_t)t * dense * 3 + 0] = x + 0.5;
    f.e.xt[(size_t)t * dense * 3 + 1] = y - 0.25;
    f.e.xt[(size_t)t * dense * 3 + 2] = z + 0.125;
  }
  return f;
}

static void runParity() {
  ProtenixRecipe R;
  check(R.msaRows([] { Example e; e.P = 50000; return e; }()) == 16384, "msaRows cap");
  check(R.msaRows([] { Example e; e.P = 32; return e; }()) == 32, "msaRows small");
  check(R.setWeight("pdb") == -1.0, "setWeight");
  check(!R.chainCrop(Example{}), "chainCrop");
  {
    Example e;
    e.weight = 6.0;
    e.copies = 3.0;
    e.ion = false;
    check(R.lineWeight(e) == 2.0, "lineWeight non-ion");
    e.ion = true;
    check(R.lineWeight(e) == 0.0, "lineWeight ion");
  }
  {
    ProtenixRecipe r1;
    check(r1.arg("--stage=finetune1"), "arg stage");
    check(r1.configure("protenix2", false), "configure finetune1");
    check(r1.crop == 640 && r1.samples == 32 && r1.bondWeight == 4 && !r1.paeOn, "finetune1 fields");
    ProtenixRecipe r3;
    check(r3.arg("--stage=finetune3"), "arg stage3");
    check(r3.configure("protenix2", false), "configure finetune3");
    check(r3.crop == 768 && r3.paeOn && r3.trunkEval, "finetune3 fields");
  }

  // cycleRows & templateDraw parity
  {
    Hasher H;
    std::mt19937_64 gen(123456789ULL);
    for (int P : {0, 1, 2, 17, 256}) {
      Example e;
      e.P = P;
      auto rows = R.cycleRows(e, gen, 64);
      H.vec(rows);
    }
    for (int l : {0, 1, 3, 4, 12}) {
      auto td = R.templateDraw(l, 10, gen);
      H.vec(td);
    }
    H.pod((uint64_t)gen());
    std::printf("DIG draws=%016llx\n", (unsigned long long)H.h);
  }

  // cropTokens parity across empty/1/2/3..8/>8 preferred, contiguous & interleaved, odd asym IDs,
  // <=64 and >64 chains, duplicate preferred IDs.
  struct Case {
    const char* name;
    int nChains, tpc;
    bool interleaved;
    std::vector<int> pref;
    bool odd;
    int budget;
  };
  const std::vector<Case> cases = {
      {"small_all", 4, 12, false, {}, false, 24},
      {"small_pref1", 4, 12, false, {2}, false, 24},
      {"small_pref2", 4, 12, false, {1, 3}, false, 24},
      {"odd_pref_edge", 8, 6, true, {INT_MIN, -1, 0, INT_MAX, INT_MIN, 0}, true, 24},
      {"med_pref5", 40, 8, false, {0, 7, 15, 29, 39}, false, 64},
      {"med_pref12_inter", 40, 8, true, {1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23}, false, 64},
      {"ch64_all", 64, 6, false, {}, false, 96},
      {"ch65_all", 65, 6, false, {}, false, 96},
      {"ch256_all", 256, 4, false, {}, false, 128},
      {"ch256_pref32_inter", 256, 4, true,
       {0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120,
        128, 136, 144, 152, 160, 168, 176, 184, 192, 200, 208, 216, 224, 232, 240, 248, 8, 64},
       false, 128},
  };

  for (const auto& c : cases) {
    Fixture fx = buildFixture(c.nChains, c.tpc, c.interleaved, c.pref, c.odd);
    Hasher H;
    for (uint64_t seed = 100; seed < 112; ++seed) {
      std::mt19937_64 gen(seed);
      std::string strat;
      auto keep = R.cropTokens(fx.e, fx.L, c.budget, gen, strat);
      H.vec(keep);
      H.str(strat);
      H.pod(R.lastSpatial);
      H.pod((uint64_t)gen());
    }
    std::printf("DIG %-20s=%016llx\n", c.name, (unsigned long long)H.h);
    std::fflush(stdout);
  }

  if (gFails != 0) {
    std::fprintf(stderr, "PARITY FAILED: %llu\n", (unsigned long long)gFails);
    std::exit(1);
  }
  std::printf("PARITY OK (0 failures)\n");
}

template <typename Fn>
static double benchUs(int warmup, int iters, Fn&& fn, volatile uint64_t& sink) {
  for (int i = 0; i < warmup; ++i) sink ^= fn();
  std::vector<double> samples;
  samples.reserve((size_t)iters);
  for (int i = 0; i < iters; ++i) {
    auto t0 = std::chrono::steady_clock::now();
    uint64_t v = fn();
    auto t1 = std::chrono::steady_clock::now();
    sink ^= v;
    samples.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
  }
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

static void runBench() {
  volatile uint64_t sink = 0;
  ProtenixRecipe R;
  auto benchCrop = [&](const char* name, const Fixture& fx, int budget, int warmup, int iters) {
    uint64_t seed = 42;
    double us = benchUs(warmup, iters, [&] {
      std::mt19937_64 gen(seed);
      seed = seed * 6364136223846793005ULL + 1ULL;
      std::string strat;
      auto k = R.cropTokens(fx.e, fx.L, budget, gen, strat);
      return (uint64_t)k.size() ^ (uint64_t)(k.empty() ? 0 : k.back());
    }, sink);
    std::printf("BENCH %-26s %10.2f us\n", name, us);
  };

  benchCrop("crop_4c_pref2", buildFixture(4, 96, false, {1, 2}), 192, 5, 41);
  benchCrop("crop_64c_all", buildFixture(64, 16, false, {}), 256, 5, 31);
  benchCrop("crop_256c_all", buildFixture(256, 8, false, {}), 256, 3, 19);
  {
    std::vector<int> p32;
    for (int i = 0; i < 32; ++i) p32.push_back(i * 8);
    benchCrop("crop_256c_pref32_inter", buildFixture(256, 8, true, p32), 256, 3, 19);
  }
  {
    std::vector<int> p64;
    for (int i = 0; i < 64; ++i) p64.push_back(i * 4);
    benchCrop("crop_256c_pref64_inter", buildFixture(256, 4, true, p64), 256, 3, 19);
  }
  benchCrop("crop_1024c_all", buildFixture(1024, 2, false, {}), 256, 2, 11);

  {
    Example e;
    e.P = 1024;
    uint64_t seed = 77;
    double us = benchUs(5, 41, [&] {
      std::mt19937_64 gen(seed++);
      auto r = R.cycleRows(e, gen, 256);
      return (uint64_t)r.size() ^ (uint64_t)(r.empty() ? 0 : r.back());
    }, sink);
    std::printf("BENCH %-26s %10.2f us\n", "cycleRows_1024", us);
  }
  (void)sink;
}

}  // namespace

int main(int argc, char** argv) {
  bool benchOnly = false, parityOnly = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench-only") == 0) benchOnly = true;
    else if (std::strcmp(argv[i], "--parity-only") == 0) parityOnly = true;
  }
  if (!benchOnly) runParity();
  if (!parityOnly) runBench();
  return 0;
}
