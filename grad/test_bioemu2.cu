// BioEmu2's trunk for training (grad/bioemu2.cuh), two ways:
//   1. float32: an MSA layer and a PairMixer layer, forward, against bioemu2's own pairWeightedAveraging,
//      transition, outerProductMean and trimul on the published bundle (model-bioemu2-int5: both sides read the same
//      decoded weights);
//   2. -DGRAD_F64: the backward against central differences on small random layers.
//
//   nvcc -O1 -std=c++17 -arch=sm_80 -o grad/test-bioemu2 grad/test_bioemu2.cu -lcublas -lcublasLt -ldl -lcurand
//   grad/test-bioemu2 [--bundle=<dir with bioemu2.bin.zst: af3-any-model's float32 blob, ~/ported/bioemu2>] [--S=5] [--T=29] [--layer=0]
//   nvcc -O2 -std=c++17 -arch=sm_80 -DGRAD_F64 -o grad/test-bioemu2-f64 grad/test_bioemu2.cu -lcublas -lcurand
#include "cli.h"
#ifndef GRAD_F64
#include "../bioemu2/src/layers.cuh"
#include "../bioemu2/src/trunk.cuh"
#endif
#include "bioemu2.cuh"
#include "gradcheck.cuh"

namespace g = grad;

static g::real* devReal(const std::vector<double>& h) {
  std::vector<g::real> r(h.begin(), h.end());
  g::real* d; GK(cudaMalloc(&d, r.size() * sizeof(g::real)));
  GK(cudaMemcpy(d, r.data(), r.size() * sizeof(g::real), cudaMemcpyHostToDevice));
  return d;
}
static std::vector<double> gauss(size_t n, unsigned seed, double sd) {
  std::vector<double> v(n);
  unsigned long long x = seed * 2654435761ull + 1;
  for (auto& e : v) {
    double u1, u2;
    x = x * 6364136223846793005ull + 1442695040888963407ull; u1 = ((x >> 11) + 0.5) / 9007199254740992.0;
    x = x * 6364136223846793005ull + 1442695040888963407ull; u2 = ((x >> 11) + 0.5) / 9007199254740992.0;
    e = sd * std::sqrt(-2 * std::log(u1)) * std::cos(6.283185307179586 * u2);
  }
  return v;
}
__global__ void transposeIntoK(const float* in, g::real* out, int R, int C) {   // in [R, C] -> out [C, R]
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)R * C) return;
  int r = t / C, c = t % C;
  out[(size_t)c * R + r] = (g::real)in[t];
}
__global__ void toRealK(const float* x, g::real* y, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = (g::real)x[t];
}

int main(int argc, char** argv) {
  int failed = 0;
  std::string bundle = std::string(getenv("HOME") ? getenv("HOME") : "") + "/ported/bioemu2";    // (--bundle=<dir> names another)
  int S = 5, T = 29, layer = 0;
  for (int i = 1; i < argc; ++i) {
    if (!strncmp(argv[i], "--bundle=", 9)) bundle = argv[i] + 9;
    else if (!strncmp(argv[i], "--S=", 4)) S = atoi(argv[i] + 4);
    else if (!strncmp(argv[i], "--T=", 4)) T = atoi(argv[i] + 4);
    else if (!strncmp(argv[i], "--layer=", 8)) layer = atoi(argv[i] + 8);
    else g::cli::unknown(argv[i]);
  }
#ifdef GRAD_F64
  g::init();
  for (int mixer = 0; mixer < 2; ++mixer) {
    const int Cm = 12, C = 16, H = 2, D = 4, Co = 4, Im = 20, Iz = 24;
    S = 4; T = 7;
    g::bioemu2::MsaLayer ml;
    g::bioemu2::PairHalf ph;
    g::Params ps;
    auto f = [&](const std::string& nm, g::Param& p, size_t len) { g::allocParam(p, nm, len); ps.add(p); };
    if (mixer) g::bioemu2::mixerParams(ph, "pm/", 0, C, Iz, f);
    else g::bioemu2::msaLayerParams(ml, "ml/", 0, Cm, C, H, D, Co, Im, Iz, (g::real)S, f);
    unsigned k = 61;
    for (auto* p : ps.all) {
      bool scale = p->name.find("norm") != std::string::npos && p->name.find("/weight") != std::string::npos;
      auto v = gauss(p->n, ++k, scale ? 0.1 : 0.3);
      if (scale) for (auto& x : v) x += 1;
      std::vector<g::real> r(v.begin(), v.end());
      GK(cudaMemcpy(p->w, r.data(), p->n * sizeof(g::real), cudaMemcpyHostToDevice));
    }
    const size_t R = (size_t)S * T, P = (size_t)T * T;
    std::vector<double> ones(P, 1.0);
    g::real *m = devReal(gauss(R * Cm, 71, 1)), *z = devReal(gauss(P * C, 72, 1)), *one = devReal(ones);
    g::real *ctm = devReal(gauss(R * Cm, 73, 1)), *ctz = devReal(gauss(P * C, 74, 1));
    g::real *mo, *zo, *dm, *dz;
    GK(cudaMalloc(&mo, R * Cm * sizeof(g::real))); GK(cudaMalloc(&zo, P * C * sizeof(g::real)));
    GK(cudaMalloc(&dm, R * Cm * sizeof(g::real))); GK(cudaMalloc(&dz, P * C * sizeof(g::real)));
    ps.zeroGrad();
    g::ARENA.reset();
    g::GradCheck gc;
    if (mixer) {
      auto sv = g::bioemu2::pairHalfForward(ph, z, one, zo, T);
      g::bioemu2::pairHalfBackward(ph, sv, one, ctz, dz);
    } else {
      auto sv = g::bioemu2::msaLayerForward(ml, m, z, one, mo, zo, S, T);
      g::bioemu2::msaLayerBackward(ml, sv, one, ctm, ctz, dm, dz, S, T);
      gc.add("in/msa", m, dm, R * Cm);
      gc.output(mo, ctm, R * Cm);
    }
    gc.add("in/pair", z, dz, P * C);
    for (auto* p : ps.all) gc.add(*p);
    gc.output(zo, ctz, P * C);
    printf("BioEmu2 %s (small, random):\n", mixer ? "PairMixer layer" : "MSA layer");
    failed += gc.run([&] {
      g::ARENA.reset();
      if (mixer) g::bioemu2::pairHalfForward(ph, z, one, zo, T);
      else g::bioemu2::msaLayerForward(ml, m, z, one, mo, zo, S, T);
    });
    // in-place aliasing and individual frozen-weight parity on input gradients
    auto refDz = g::host(dz, P * C), refDm = mixer ? std::vector<g::real>{} : g::host(dm, R * Cm);
    g::Param* fc1w = mixer ? &ph.tr.fc1.w : &ml.msaTr.fc1.w;
    g::real* savedG = fc1w->g;
    fc1w->g = nullptr;
    g::ARENA.reset();
    if (mixer) {
      GK(cudaMemcpy(dz, ctz, P * C * sizeof(g::real), cudaMemcpyDeviceToDevice));
      auto sv2 = g::bioemu2::pairHalfForward(ph, z, one, zo, T);
      g::bioemu2::pairHalfBackward(ph, sv2, one, dz, dz);
    } else {
      GK(cudaMemcpy(dm, ctm, R * Cm * sizeof(g::real), cudaMemcpyDeviceToDevice));
      GK(cudaMemcpy(dz, ctz, P * C * sizeof(g::real), cudaMemcpyDeviceToDevice));
      auto sv2 = g::bioemu2::msaLayerForward(ml, m, z, one, mo, zo, S, T);
      g::bioemu2::msaLayerBackward(ml, sv2, one, dm, dz, dm, dz, S, T);
    }
    fc1w->g = savedG;
    auto gotDz = g::host(dz, P * C);
    for (size_t i = 0; i < P * C; ++i) if (memcmp(&refDz[i], &gotDz[i], sizeof(g::real)) != 0) { ++failed; break; }
    if (!mixer) {
      auto gotDm = g::host(dm, R * Cm);
      for (size_t i = 0; i < R * Cm; ++i) if (memcmp(&refDm[i], &gotDm[i], sizeof(g::real)) != 0) { ++failed; break; }
    }
  }
#else
  CB(cublasCreate(&H)); CB(cublasSetStream(H, STREAM));
  g::STREAM = STREAM;
  g::init();
  FAST = false;
  M.loadBundle(bundle, "w");
  using namespace be2;
  const std::string ml = SE + "msa_module/layers/", pm = SE + "pairmixer_module/layers/";
  const int Cm = 128, C = 256, Hh = 8, Dd = 32;
  const int Co = dimP(ml + "outer_product_mean/proj_ab/weight", 1) / 2;
  const int Im = dimP(ml + "msa_transition/fc1/weight", 1), Iz = dimP(ml + "z_transition/fc1/weight", 1);
  const int Izm = dimP(pm + "transition_z/fc1/weight", 1);
  D_.T = T; D_.S = S; D_.nValidRows = S;
  // a slice of a stacked tensor "<name>@<l>" into the parameter: (out, in) as it is, but the outer product's output
  // transposed into [Co Co, C]
  auto load = [&](const std::string& nm, g::Param& p, size_t len) {
    g::allocParam(p, nm, len);
    size_t at = nm.rfind('@');
    std::string base = nm.substr(0, at); int l = atoi(nm.c_str() + at + 1);
    if (lenP(base) / dimP(base, 0) != len) { fprintf(stderr, "%s: %zu a layer, %zu expected\n", base.c_str(), lenP(base) / dimP(base, 0), len); exit(1); }
    if (base.find("outer_product_mean/proj_o/weight") != std::string::npos)
      transposeIntoK<<<g::blocks(len), 256, 0, STREAM>>>(PL(base, l), p.w, C, Co * Co);
    else toRealK<<<g::blocks(len), 256, 0, STREAM>>>(PL(base, l), p.w, len);
  };
  const size_t R = (size_t)S * T, P = (size_t)T * T;
  std::vector<double> ones(P, 1.0);
  auto mH = gauss(R * Cm, 1, 1), zH = gauss(P * C, 2, 1);
  g::real *m = devReal(mH), *z = devReal(zH), *one = devReal(ones), *mo, *zo;
  GK(cudaMalloc(&mo, R * Cm * 4)); GK(cudaMalloc(&zo, P * C * 4));
  auto allFinite = [](const std::vector<g::real>& v) {
    for (g::real x : v) if (!std::isfinite(x)) return false;
    return true;
  };
  auto checkBtBf = [&](const char* tag, g::bioemu2::BTransition& tr, const g::real* x, size_t rows, unsigned seed) {
    const size_t n = rows * (size_t)tr.C;
    g::real *o32, *o16, *dx32d, *dx16d, *ct = devReal(gauss(n, seed, 1));
    GK(cudaMalloc(&o32, n * 4)); GK(cudaMalloc(&o16, n * 4));
    GK(cudaMalloc(&dx32d, n * 4)); GK(cudaMalloc(&dx16d, n * 4));
    g::Params bps;
    for (g::Param* p : {&tr.ln.g, &tr.ln.b, &tr.fc1.w, &tr.fc2.w, &tr.fc3.w}) bps.add(*p);
    bps.zeroGrad(); g::ARENA.reset();
    GK(cudaMemcpy(o32, x, n * 4, cudaMemcpyDeviceToDevice));
    auto s32 = g::bioemu2::btForward(tr, x, o32, rows);
    GK(cudaMemcpy(dx32d, ct, n * 4, cudaMemcpyDeviceToDevice));
    g::bioemu2::btBackward(tr, s32, ct, dx32d);
    auto ho32 = g::host(o32, n), hdx32 = g::host(dx32d, n);
    std::vector<std::vector<g::real>> hg32;
    for (auto* p : bps.all) hg32.push_back(g::host(p->g, p->n));
    bps.zeroGrad(); g::setBf16(true); g::ARENA.reset();
    GK(cudaMemcpy(o16, x, n * 4, cudaMemcpyDeviceToDevice));
    auto s16 = g::bioemu2::btForward(tr, o16, o16, rows, true);
    GK(cudaMemcpy(dx16d, ct, n * 4, cudaMemcpyDeviceToDevice));
    g::bioemu2::btBackward(tr, s16, dx16d, dx16d);
    g::setBf16(false);
    double eo = g::relRms(g::host(o16, n), ho32), edx = g::relRms(g::host(dx16d, n), hdx32), eg = 0;
    for (size_t k = 0; k < bps.all.size(); ++k) eg = std::max(eg, g::relRms(g::host(bps.all[k]->g, bps.all[k]->n), hg32[k]));
    printf("  %-34s BF16: fwd %.3e, dx %.3e, worst dW %.3e%s\n", tag, eo, edx, eg,
           (eo < 2e-2 && edx < 2e-2 && eg < 2e-2) ? "" : "  <-- ABOVE 2e-2");
    if (!(eo < 2e-2 && edx < 2e-2 && eg < 2e-2)) ++failed;
    for (g::real* p : {o32, o16, dx32d, dx16d, ct}) GK(cudaFree(p));
  };
  {
    g::bioemu2::MsaLayer l;
    g::bioemu2::msaLayerParams(l, ml, layer, Cm, C, Hh, Dd, Co, Im, Iz, (g::real)S, load);
    g::ARENA.reset();
    g::bioemu2::msaLayerForward(l, m, z, one, mo, zo, S, T);
    float *rm, *rz;
    GK(cudaMalloc(&rm, R * Cm * 4)); GK(cudaMalloc(&rz, P * C * 4));
    GK(cudaMemcpy(rm, m, R * Cm * 4, cudaMemcpyDeviceToDevice)); GK(cudaMemcpy(rz, z, P * C * 4, cudaMemcpyDeviceToDevice));
    pairWeightedAveraging(rm, rz, layer);
    transition(rm, rm, R, Cm, ml + "msa_transition/", layer);
    outerProductMean(rm, rz, layer);
    trimul(rz, ml + "tri_mul_out/", layer, true);
    trimul(rz, ml + "tri_mul_in/", layer, false);
    pairTransitionF32(rz, ml + "z_transition/", layer);
    CK(cudaStreamSynchronize(STREAM));
    double em = g::relRms(g::host(mo, R * Cm), g::host(rm, R * Cm)), ez = g::relRms(g::host(zo, P * C), g::host(rz, P * C));
    printf("BioEmu2 MSA layer %d (%s), S %d T %d: against bioemu2's float32 path: msa %.3e, pair %.3e\n", layer,
           bundle.c_str(), S, T, em, ez);
    if (!(em < 1e-4 && ez < 1e-4)) { printf("  <-- ABOVE 1e-4\n"); ++failed; }
    checkBtBf("MSA msa_transition", l.msaTr, m, R, 21);
    checkBtBf("MSA z_transition", l.pair.tr, z, P, 22);
    g::real *ctm = devReal(gauss(R * Cm, 11, 1)), *ctz = devReal(gauss(P * C, 12, 1)), *dm, *dz;
    GK(cudaMalloc(&dm, R * Cm * 4)); GK(cudaMalloc(&dz, P * C * 4));
    g::ARENA.reset();
    auto sv32 = g::bioemu2::msaLayerForward(l, m, z, one, mo, zo, S, T);
    g::bioemu2::msaLayerBackward(l, sv32, one, ctm, ctz, dm, dz, S, T);
    auto dm32 = g::host(dm, R * Cm), dz32 = g::host(dz, P * C);
    g::setBf16(true);
    g::ARENA.reset();
    auto sv16 = g::bioemu2::msaLayerForward(l, m, z, one, mo, zo, S, T);
    GK(cudaMemcpy(dm, ctm, R * Cm * 4, cudaMemcpyDeviceToDevice));
    GK(cudaMemcpy(dz, ctz, P * C * 4, cudaMemcpyDeviceToDevice));
    g::bioemu2::msaLayerBackward(l, sv16, one, dm, dz, dm, dz, S, T);
    g::setBf16(false);
    auto mo16 = g::host(mo, R * Cm), zo16 = g::host(zo, P * C), dm16 = g::host(dm, R * Cm), dz16 = g::host(dz, P * C);
    const bool fin = allFinite(mo16) && allFinite(zo16) && allFinite(dm16) && allFinite(dz16);
    printf("BioEmu2 MSA layer %d BF16 (bundle): fwd msa %.3e, pair %.3e; bwd dmsa %.3e, dpair %.3e (%s)\n", layer,
           g::relRms(mo16, g::host(rm, R * Cm)), g::relRms(zo16, g::host(rz, P * C)),
           g::relRms(dm16, dm32), g::relRms(dz16, dz32), fin ? "finite" : "NON-FINITE");
    if (!fin) ++failed;
  }
  {
    g::bioemu2::PairHalf ph;
    g::bioemu2::mixerParams(ph, pm, layer, C, Izm, load);
    g::ARENA.reset();
    g::bioemu2::pairHalfForward(ph, z, one, zo, T);
    float* rz; GK(cudaMalloc(&rz, P * C * 4));
    GK(cudaMemcpy(rz, z, P * C * 4, cudaMemcpyDeviceToDevice));
    trimul(rz, pm + "tri_mul_out/", layer, true);
    trimul(rz, pm + "tri_mul_in/", layer, false);
    pairTransitionF32(rz, pm + "transition_z/", layer);
    CK(cudaStreamSynchronize(STREAM));
    double ez = g::relRms(g::host(zo, P * C), g::host(rz, P * C));
    printf("BioEmu2 PairMixer layer %d: against bioemu2's float32 path: pair %.3e\n", layer, ez);
    if (!(ez < 1e-4)) { printf("  <-- ABOVE 1e-4\n"); ++failed; }
    checkBtBf("PairMixer transition_z", ph.tr, z, P, 23);
    g::real *ctz = devReal(gauss(P * C, 13, 1)), *dz;
    GK(cudaMalloc(&dz, P * C * 4));
    g::ARENA.reset();
    auto sv32 = g::bioemu2::pairHalfForward(ph, z, one, zo, T);
    g::bioemu2::pairHalfBackward(ph, sv32, one, ctz, dz);
    auto dz32 = g::host(dz, P * C);
    g::setBf16(true);
    g::ARENA.reset();
    auto sv16 = g::bioemu2::pairHalfForward(ph, z, one, zo, T);
    GK(cudaMemcpy(dz, ctz, P * C * 4, cudaMemcpyDeviceToDevice));
    g::bioemu2::pairHalfBackward(ph, sv16, one, dz, dz);
    g::setBf16(false);
    auto zo16 = g::host(zo, P * C), dz16 = g::host(dz, P * C);
    const bool fin = allFinite(zo16) && allFinite(dz16);
    printf("BioEmu2 PairMixer layer %d BF16 (bundle): fwd pair %.3e; bwd dpair %.3e (%s)\n", layer,
           g::relRms(zo16, g::host(rz, P * C)), g::relRms(dz16, dz32), fin ? "finite" : "NON-FINITE");
    if (!fin) ++failed;
  }
  // Full-shape well-conditioned BF16 vs FP32 parity (outputs, in-place input grads, and all parameter grads)
  for (int mixer = 0; mixer < 2; ++mixer) {
    g::bioemu2::MsaLayer mlr;
    g::bioemu2::PairHalf phr;
    g::Params ps;
    auto mk = [&](const std::string& nm, g::Param& p, size_t len) { g::allocParam(p, nm, len); ps.add(p); };
    if (mixer) g::bioemu2::mixerParams(phr, "pm/", 0, C, Izm, mk);
    else g::bioemu2::msaLayerParams(mlr, "ml/", 0, Cm, C, Hh, Dd, Co, Im, Iz, (g::real)S, mk);
    unsigned k = 101 + (unsigned)mixer * 64;
    for (auto* p : ps.all) {
      bool scale = p->name.find("norm") != std::string::npos && p->name.find("/weight") != std::string::npos;
      auto v = gauss(p->n, ++k, scale ? 0.05 : 0.03);
      if (scale) for (auto& x : v) x += 1;
      std::vector<g::real> r(v.begin(), v.end());
      GK(cudaMemcpy(p->w, r.data(), p->n * sizeof(g::real), cudaMemcpyHostToDevice));
    }
    g::real *ctm = devReal(gauss(R * Cm, 31, 1)), *ctz = devReal(gauss(P * C, 32, 1)), *dm, *dz;
    GK(cudaMalloc(&dm, R * Cm * 4)); GK(cudaMalloc(&dz, P * C * 4));
    ps.zeroGrad(); g::ARENA.reset();
    if (mixer) {
      auto s32 = g::bioemu2::pairHalfForward(phr, z, one, zo, T);
      g::bioemu2::pairHalfBackward(phr, s32, one, ctz, dz);
    } else {
      auto s32 = g::bioemu2::msaLayerForward(mlr, m, z, one, mo, zo, S, T);
      g::bioemu2::msaLayerBackward(mlr, s32, one, ctm, ctz, dm, dz, S, T);
    }
    auto mo32 = mixer ? std::vector<g::real>{} : g::host(mo, R * Cm), zo32 = g::host(zo, P * C);
    auto dm32 = mixer ? std::vector<g::real>{} : g::host(dm, R * Cm), dz32 = g::host(dz, P * C);
    std::vector<std::vector<g::real>> pg32;
    for (auto* p : ps.all) pg32.push_back(g::host(p->g, p->n));
    ps.zeroGrad(); g::setBf16(true); g::ARENA.reset();
    if (mixer) {
      auto s16 = g::bioemu2::pairHalfForward(phr, z, one, zo, T);
      GK(cudaMemcpy(dz, ctz, P * C * 4, cudaMemcpyDeviceToDevice));
      g::bioemu2::pairHalfBackward(phr, s16, one, dz, dz);
    } else {
      auto s16 = g::bioemu2::msaLayerForward(mlr, m, z, one, mo, zo, S, T);
      GK(cudaMemcpy(dm, ctm, R * Cm * 4, cudaMemcpyDeviceToDevice));
      GK(cudaMemcpy(dz, ctz, P * C * 4, cudaMemcpyDeviceToDevice));
      g::bioemu2::msaLayerBackward(mlr, s16, one, dm, dz, dm, dz, S, T);
    }
    g::setBf16(false);
    double ez16 = g::relRms(g::host(zo, P * C), zo32), edz = g::relRms(g::host(dz, P * C), dz32);
    double em16 = mixer ? 0 : g::relRms(g::host(mo, R * Cm), mo32), edm = mixer ? 0 : g::relRms(g::host(dm, R * Cm), dm32);
    double allE = 0, allY = 0;
    size_t totalN = 0;
    std::vector<double> pe(ps.all.size(), 0), py(ps.all.size(), 0);
    for (size_t i = 0; i < ps.all.size(); ++i) {
      auto ga = g::host(ps.all[i]->g, ps.all[i]->n);
      for (size_t j = 0; j < ga.size(); ++j) {
        double d = (double)ga[j] - (double)pg32[i][j];
        pe[i] += d * d; py[i] += (double)pg32[i][j] * (double)pg32[i][j];
      }
      allE += pe[i]; allY += py[i]; totalN += ps.all[i]->n;
    }
    double allEg = std::sqrt(allE / (allY + 1e-30)), eg = 0;
    std::string wn = "none";
    for (size_t i = 0; i < ps.all.size(); ++i) {
      double floorY = 1e-2 * (double)ps.all[i]->n * allY / std::max<size_t>(totalN, 1);
      double r = std::sqrt(pe[i] / std::max(py[i], std::max(floorY, 1e-30)));
      if (r > eg) { eg = r; wn = ps.all[i]->name; }
    }
    const bool ok = em16 < 2e-2 && ez16 < 2e-2 && edm < 2e-2 && edz < 2e-2 && allEg < 2e-2 && eg < 2e-2;
    printf("BioEmu2 %s BF16 (well-conditioned): fwd msa %.3e, pair %.3e; bwd dmsa %.3e, dpair %.3e, all dW %.3e, worst dW %.3e (%s)%s\n",
           mixer ? "PairMixer" : "MSA layer", em16, ez16, edm, edz, allEg, eg, wn.c_str(), ok ? "" : "  <-- ABOVE 2e-2");
    if (!ok) ++failed;
    for (g::real* p : {ctm, ctz, dm, dz}) GK(cudaFree(p));
  }
#endif
  printf("%s\n", failed ? "FAIL" : "PASS");
  return failed ? 1 : 0;
}
