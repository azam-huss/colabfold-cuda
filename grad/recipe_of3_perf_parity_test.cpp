// Host parity + paired benchmark for Of3Recipe (grad/recipe_of3.h).
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

// Minimal host stubs matching grad/test_of3_msa_step.cpp (no CUDA/NCCL required).
struct Example {
  int n = 0, P = 0, dense = 0;
  double resolution = 2.0, weight = 1.0;
  std::string set = "pdb";
  std::vector<int> asym, isDna, isRna, isLigand, msaCode;
  std::vector<float> msaDel, msaMask;
  std::vector<char> msaPaired;
  std::vector<unsigned char> msaPairedCell;
  std::vector<double> xt, gm;
  size_t atoms() const { return (size_t)n * dense; }
};
struct ParamStub { std::string name; };
struct ParamSetStub { std::vector<ParamStub*> all; };
struct OptStub { std::vector<int> frozen; };
struct OptimizerSetup { ParamSetStub ps; mutable OptStub opt; };
struct Dev {};
struct Sampler {};
struct Losses { double total = 0, diffusion = 0, distogram = 0, plddt = 0, pde = 0, pae = 0, resolved = 0, mse = 0, bond = 0, lddt = 0; };
struct CropWeights { double a = 0, b = 0, c = 0; };
namespace g {
  using real = float;
  namespace af3 { struct ConfidenceHead { int PB = 50, NB = 64; }; }
}
namespace of3 {
  struct Layout {};
  struct PermInput {};
  struct DiffusionWeights { double mse = 4, bond = 0, lddt = 4, dna = 5, rna = 5, ligand = 10, sigmaData = 16; bool rf3Lddt = false; };
  struct DiffOut { double mse = 0, bond = 0, lddt = 0, total = 0; };
  inline void permuteTruth(const PermInput&, const std::vector<int>&, const std::vector<double>&, std::vector<double>&, std::vector<double>&, void*, bool) {}
  inline double distogramLoss(const Layout&, const std::vector<double>&, const std::vector<double>&, const g::real*, int, double, double*) { return 0; }
  inline double plddtLoss(const Layout&, const std::vector<double>&, const std::vector<double>&, const std::vector<double>&, const g::real*, int, double, double*) { return 0; }
  inline double pdeLoss(const Layout&, const std::vector<double>&, const std::vector<double>&, const std::vector<double>&, const g::real*, int, double, double*) { return 0; }
  inline double paeLoss(const Layout&, const std::vector<double>&, const std::vector<double>&, const std::vector<double>&, const g::real*, int, double, double*) { return 0; }
  inline double resolvedLoss(const Layout&, const std::vector<double>&, const g::real*, double, double*) { return 0; }
  inline DiffOut diffusionLoss(const Layout&, const std::vector<double>&, const std::vector<double>&, const std::vector<double>&, double, const DiffusionWeights&, std::vector<double>*, double, const std::function<double(double, std::vector<double>*)>&, const std::vector<double>*) { return {}; }
}
inline std::vector<int> subsampleAllMsa(const Example&, std::mt19937_64&, int) { return {}; }
inline std::vector<int> cropTokens(const Example&, const of3::Layout&, int, CropWeights, std::mt19937_64&, std::string&) { return {}; }

#include "recipe_of3.h"

using Clock = std::chrono::steady_clock;

static double elapsedMs(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

static void mix(uint64_t& h, const void* p, size_t n) noexcept {
  const auto* b = static_cast<const unsigned char*>(p);
  for (size_t i = 0; i < n; ++i) {
    h ^= b[i];
    h *= 1099511628211ULL;
  }
}

static uint64_t hashExample(const Example& e, std::mt19937_64& gen) {
  uint64_t h = 14695981039346656037ULL;
  mix(h, &e.n, sizeof(e.n));
  mix(h, &e.P, sizeof(e.P));
  mix(h, e.msaCode.data(), e.msaCode.size() * sizeof(int));
  mix(h, e.msaDel.data(), e.msaDel.size() * sizeof(float));
  mix(h, e.msaMask.data(), e.msaMask.size() * sizeof(float));
  mix(h, e.msaPaired.data(), e.msaPaired.size() * sizeof(char));
  mix(h, e.msaPairedCell.data(), e.msaPairedCell.size() * sizeof(unsigned char));
  const uint64_t nextRng = gen();
  mix(h, &nextRng, sizeof(nextRng));
  return h;
}

static Example makeBlockDiag(int chains, int tokPerChain, int paired, int rowsPerChain, bool withCell, bool sparse = false) {
  Example e;
  e.n = chains * tokPerChain;
  e.P = paired + chains * rowsPerChain;
  e.asym.resize(e.n);
  for (int c = 0; c < chains; ++c) {
    for (int t = 0; t < tokPerChain; ++t) e.asym[c * tokPerChain + t] = c;
  }
  e.msaCode.assign((size_t)e.P * e.n, 21);
  e.msaDel.assign((size_t)e.P * e.n, 0.f);
  e.msaMask.assign((size_t)e.P * e.n, 0.f);
  e.msaPaired.assign((size_t)e.P, 0);
  if (withCell) e.msaPairedCell.assign((size_t)e.P * e.n, 0);
  for (int r = 0; r < paired; ++r) {
    e.msaPaired[r] = 1;
    for (int t = 0; t < e.n; ++t) {
      e.msaCode[(size_t)r * e.n + t] = (r + t) % 20;
      e.msaDel[(size_t)r * e.n + t] = 0.05f * (float)(r % 4);
      e.msaMask[(size_t)r * e.n + t] = 1.f;
      if (withCell) e.msaPairedCell[(size_t)r * e.n + t] = (unsigned char)((r + t) & 1);
    }
  }
  for (int c = 0; c < chains; ++c) {
    const int t0 = c * tokPerChain;
    for (int i = 0; i < rowsPerChain; ++i) {
      const int r = paired + c * rowsPerChain + i;
      if (sparse && (i % 3 == 0)) continue;  // all-gap row
      for (int t = 0; t < tokPerChain; ++t) {
        if (sparse && t < tokPerChain - 3) continue;  // hit only near chain end
        e.msaCode[(size_t)r * e.n + t0 + t] = (c * 7 + i + t) % 20;
        e.msaDel[(size_t)r * e.n + t0 + t] = (float)(t % 3) * 0.1f;
        e.msaMask[(size_t)r * e.n + t0 + t] = 1.f;
        if (withCell) e.msaPairedCell[(size_t)r * e.n + t0 + t] = (unsigned char)((i + t) & 1);
      }
    }
  }
  return e;
}

static Example makeInterleaved(int chains, int tokPerChain, int paired, int totalUnpaired) {
  Example e;
  e.n = chains * tokPerChain;
  e.P = paired + totalUnpaired;
  e.asym.resize(e.n);
  for (int t = 0; t < e.n; ++t) e.asym[t] = (t % chains) * 10 + 1;  // non-contiguous, non-zero asym IDs
  e.msaCode.assign((size_t)e.P * e.n, 21);
  e.msaDel.assign((size_t)e.P * e.n, 0.f);
  e.msaMask.assign((size_t)e.P * e.n, 0.f);
  e.msaPaired.assign((size_t)e.P, 0);
  e.msaPairedCell.assign((size_t)e.P * e.n, 0);
  for (int r = 0; r < paired; ++r) {
    e.msaPaired[r] = 1;
    for (int t = 0; t < e.n; ++t) {
      e.msaCode[(size_t)r * e.n + t] = t % 20;
      e.msaMask[(size_t)r * e.n + t] = 1.f;
    }
  }
  for (int i = 0; i < totalUnpaired; ++i) {
    const int r = paired + i;
    const int c1 = i % chains;
    const int c2 = (i + 1) % chains;
    for (int t = 0; t < e.n; ++t) {
      const int cid = (t % chains);
      if (cid == c1 || (i % 5 == 0 && cid == c2)) {
        e.msaCode[(size_t)r * e.n + t] = (r + t) % 20;
        e.msaDel[(size_t)r * e.n + t] = 0.25f;
        e.msaMask[(size_t)r * e.n + t] = 1.f;
        e.msaPairedCell[(size_t)r * e.n + t] = (unsigned char)(r & 3);
      }
    }
  }
  return e;
}

static Example makeDisordered(int n, int dense) {
  Example e;
  e.n = n;
  e.dense = dense;
  e.set = "disordered";
  e.resolution = 2.0;
  e.isDna.assign(n, 0);
  e.isRna.assign(n, 0);
  e.isLigand.assign(n, 0);
  for (int t = 0; t < n; ++t) {
    if (t % 11 == 0) e.isDna[t] = 1;
    else if (t % 13 == 0) e.isRna[t] = 1;
    else if (t % 17 == 0) e.isLigand[t] = 1;
  }
  return e;
}

int main(int argc, char** argv) {
  bool dump = false, bench = false;
  int scale = 1;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--dump")) dump = true;
    else if (!std::strcmp(argv[i], "--bench")) bench = true;
    else if (!std::strcmp(argv[i], "--scale") && i + 1 < argc) scale = std::stoi(argv[++i]);
  }

  Of3Recipe recipe;

  if (dump || !bench) {
    auto chk = [&](const char* name, const Example& src, uint64_t seed) {
      Example e = src;
      std::mt19937_64 gen(seed);
      recipe.msaStep(e, gen);
      std::printf("%s=%016llx\n", name, (unsigned long long)hashExample(e, gen));
    };
    chk("block6", makeBlockDiag(6, 64, 16, 336, false), 42);
    chk("block6_cell", makeBlockDiag(6, 64, 16, 336, true), 1337);
    chk("block4_sparse", makeBlockDiag(4, 64, 8, 256, true, true), 99);
    chk("interleaved", makeInterleaved(4, 32, 4, 508), 7);
    chk("single", makeBlockDiag(1, 256, 4, 1024, false), 2025);

    // Edge cases: empty P, empty n, all-paired, empty-chain rows, lim == 0
    {
      Example emptyP;
      emptyP.n = 10; emptyP.P = 0; emptyP.asym.assign(10, 0);
      std::mt19937_64 g(1);
      recipe.msaStep(emptyP, g);
      std::printf("emptyP=%016llx\n", (unsigned long long)hashExample(emptyP, g));

      Example emptyN;
      emptyN.n = 0; emptyN.P = 4; emptyN.msaPaired = {1, 0, 0, 0};
      std::mt19937_64 g2(2);
      recipe.msaStep(emptyN, g2);
      std::printf("emptyN=%016llx\n", (unsigned long long)hashExample(emptyN, g2));

      Example limZero;
      limZero.n = 4; limZero.P = 16385; limZero.asym = {0, 0, 1, 1};
      limZero.msaCode.assign((size_t)limZero.P * 4, 1);
      limZero.msaDel.assign((size_t)limZero.P * 4, 0.f);
      limZero.msaMask.assign((size_t)limZero.P * 4, 1.f);
      limZero.msaPaired.assign(limZero.P, 1);
      limZero.msaPaired[16384] = 0;
      std::mt19937_64 g3(3);
      recipe.msaStep(limZero, g3);
      std::printf("limZero_P=%d rng=%016llx\n", limZero.P, (unsigned long long)g3());

      Example limExact;
      limExact.n = 4; limExact.P = 16384; limExact.asym = {0, 0, 1, 1};
      limExact.msaCode.assign((size_t)limExact.P * 4, 1);
      limExact.msaDel.assign((size_t)limExact.P * 4, 0.f);
      limExact.msaMask.assign((size_t)limExact.P * 4, 1.f);
      limExact.msaPaired.assign(limExact.P, 1);
      std::mt19937_64 g4(4);
      recipe.msaStep(limExact, g4);
      std::printf("limExact_P=%d rng=%016llx\n", limExact.P, (unsigned long long)g4());
    }

    // Check begin() disordered lossAtom (including dense == 0)
    {
      const Example dis = makeDisordered(384, 24);
      of3::Layout lay;
      std::mt19937_64 g(5);
      auto ex = recipe.begin(dis, dis, lay, g, false);
      uint64_t h = 14695981039346656037ULL;
      mix(h, ex.lossAtom.data(), ex.lossAtom.size() * sizeof(double));
      std::printf("begin_dis=%016llx\n", (unsigned long long)h);

      const Example dis0 = makeDisordered(16, 0);
      auto ex0 = recipe.begin(dis0, dis0, lay, g, false);
      std::printf("begin_dis0_sz=%zu\n", ex0.lossAtom.size());
    }

    // Check templateDraw, optimizer finetune3, configure, setWeight
    {
      std::mt19937_64 g(6);
      auto td = recipe.templateDraw(12, 32, g);
      uint64_t h = 14695981039346656037ULL;
      mix(h, td.data(), td.size() * sizeof(int));
      std::printf("templateDraw=%016llx\n", (unsigned long long)h);
    }
  }

  if (bench) {
    const Example b6 = makeBlockDiag(6, 64, 16, 336, false);
    const Example b6c = makeBlockDiag(6, 64, 16, 336, true);
    const Example b4s = makeBlockDiag(4, 64, 8, 512, true, true);
    const Example bil = makeInterleaved(4, 32, 4, 508);
    const Example b1 = makeBlockDiag(1, 256, 4, 2048, false);
    const Example bdis = makeDisordered(512, 24);
    of3::Layout lay;

    auto runMsa = [&](const char* name, int reps, const Example& tpl, uint64_t seedBase) {
      double totalMs = 0.0;
      uint64_t sink = 0;
      for (int r = 0; r < reps; ++r) {
        Example e = tpl;
        std::mt19937_64 g(seedBase + r);
        auto t0 = Clock::now();
        recipe.msaStep(e, g);
        auto t1 = Clock::now();
        totalMs += elapsedMs(t0, t1);
        sink += (uint64_t)e.P;
      }
      std::printf("%-26s %8.3f ms (reps=%d sink=%llu)\n", name, totalMs / reps, reps, (unsigned long long)sink);
    };
    auto run = [](const char* name, int reps, auto fn) {
      auto t0 = Clock::now();
      uint64_t sink = 0;
      for (int r = 0; r < reps; ++r) sink += fn(r);
      auto t1 = Clock::now();
      std::printf("%-26s %8.3f ms (reps=%d sink=%llu)\n", name, elapsedMs(t0, t1) / reps, reps, (unsigned long long)sink);
    };

    runMsa("msaStep_block6_2032x384", 8 * scale, b6, 100);
    runMsa("msaStep_block6cell_2032", 8 * scale, b6c, 200);
    runMsa("msaStep_sparse4_2056x256", 8 * scale, b4s, 300);
    runMsa("msaStep_interleaved_4c", 16 * scale, bil, 400);
    runMsa("msaStep_single_2052x256", 8 * scale, b1, 500);
    run("begin_disordered_512x24", 1000 * scale, [&](int r) {
      std::mt19937_64 g(600 + r);
      auto ex = recipe.begin(bdis, bdis, lay, g, false);
      return (uint64_t)ex.lossAtom[0] + ex.lossAtom.size();
    });
  }
  return 0;
}
