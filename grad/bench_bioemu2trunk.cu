// BioEmu2's training trunk cost (grad/bioemu2.cuh + grad/bioemu2trunk.cuh): initForward, passes of MSA + PairMixer
// layers, distogramForward, then distogramBackward, pass replays + passBackward, and initBackward.
//   grad/bench-bioemu2trunk [--T=256] [--S=128] [--passes=2] [--msa=4] [--mixers=16] [--contacts=16] [--bf16] [--tf32]
#include <algorithm>
#include <cstring>
#include <curand.h>
#include "bioemu2trunk.cuh"
using namespace grad;

static int* devInt(const std::vector<int>& h) {
  int* d; GK(cudaMalloc(&d, std::max<size_t>(h.size(), 1) * sizeof(int)));
  GK(cudaMemcpy(d, h.data(), h.size() * sizeof(int), cudaMemcpyHostToDevice));
  return d;
}

int main(int argc, char** argv) {
  int T = 256, S = 128, passes = 2, msaL = 4, mixL = 16, contacts = 16, iters = 7;
  for (int i = 1; i < argc; ++i) {
    if (!strncmp(argv[i], "--T=", 4)) T = atoi(argv[i] + 4);
    else if (!strncmp(argv[i], "--S=", 4)) S = atoi(argv[i] + 4);
    else if (!strncmp(argv[i], "--passes=", 9)) passes = atoi(argv[i] + 9);
    else if (!strncmp(argv[i], "--msa=", 6)) msaL = atoi(argv[i] + 6);
    else if (!strncmp(argv[i], "--mixers=", 9)) mixL = atoi(argv[i] + 9);
    else if (!strncmp(argv[i], "--contacts=", 11)) contacts = atoi(argv[i] + 11);
    else if (!strncmp(argv[i], "--iters=", 8)) iters = atoi(argv[i] + 8);
    else if (!strcmp(argv[i], "--tf32")) TF32 = true;
    else if (!strcmp(argv[i], "--bf16")) BF16 = true;
  }
  init();
  ARENA.growable();
  curandGenerator_t gen;
  curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
  curandSetPseudoRandomGeneratorSeed(gen, 17);
  auto randn = [&](size_t n, float sd) {
    const size_t m = (n + 1) & ~(size_t)1;
    float* p; GK(cudaMalloc(&p, std::max<size_t>(m, 2) * sizeof(float)));
    curandGenerateNormal(gen, p, std::max<size_t>(m, 2), 0.f, sd);
    return p;
  };

  const int methods = 4;
  be2::Trunk tr;
  Params ps;
  auto dimFn = [](const std::string& n, int) {
    return n.find("embed_rel_chain") != std::string::npos ? 6 : 66;
  };
  be2::forEachParam(tr, msaL, mixL, 8, 32, 32, 512, 1024, 1024, (float)S, methods, dimFn,
                    [&](const std::string& nm, Param& p, size_t len) {
                      p.name = nm; p.n = len; p.w = randn(len, 0.03f);
                      GK(cudaMalloc(&p.g, len * sizeof(float)));
                      ps.add(p);
                    });
  for (auto* p : ps.all) {
    if (p->name.find("norm") != std::string::npos && p->name.find("/weight") != std::string::npos) {
      std::vector<float> one(p->n, 1.f);
      GK(cudaMemcpy(p->w, one.data(), p->n * sizeof(float), cudaMemcpyHostToDevice));
    }
  }

  const size_t P = (size_t)T * T, R = (size_t)S * T;
  std::vector<int> meth(T), asym(T), ent(T), res(T), sym(T), cls(P, 0), msa(R), hasDel(R), paired(R);
  std::vector<float> bondsH(P, 0.f), thrH(P, 8.f), onesH(P, 1.f);
  for (int i = 0; i < T; ++i) {
    meth[i] = i % methods;
    asym[i] = i / std::max(1, T / 2);
    ent[i] = 0;
    res[i] = i % std::max(1, T / 2);
    sym[i] = asym[i];
    if (i + 1 < T && asym[i] == asym[i + 1]) bondsH[(size_t)i * T + i + 1] = bondsH[(size_t)(i + 1) * T + i] = 1.f;
  }
  if (contacts > 0) {
    for (size_t ij = 0; ij < P; ij += (size_t)contacts) {
      cls[ij] = 2 + (int)((ij / (size_t)contacts) % 3);
      thrH[ij] = 6.f + (float)(ij % 11);
    }
  }
  for (size_t r = 0; r < R; ++r) {
    msa[r] = (int)((r * 7 + 3) % 33);
    hasDel[r] = (r % 19) == 0 ? 1 : 0;
    paired[r] = 1;
  }
  float *bondsD, *thrD, *onesD, *F;
  GK(cudaMalloc(&bondsD, P * sizeof(float))); GK(cudaMemcpy(bondsD, bondsH.data(), P * sizeof(float), cudaMemcpyHostToDevice));
  GK(cudaMalloc(&thrD, P * sizeof(float))); GK(cudaMemcpy(thrD, thrH.data(), P * sizeof(float), cudaMemcpyHostToDevice));
  GK(cudaMalloc(&onesD, P * sizeof(float))); GK(cudaMemcpy(onesD, onesH.data(), P * sizeof(float), cudaMemcpyHostToDevice));
  GK(cudaMalloc(&F, R * 36 * sizeof(float)));

  be2::TrunkBatch tb{devInt(meth), devInt(asym), devInt(ent), devInt(res), devInt(sym), devInt(cls),
                     bondsD, thrD, devInt(msa), devInt(hasDel), devInt(paired), randn(R, 0.1f), T, S, (float)S};
  be2::msaFeatK<<<blocks(R), 256, 0, STREAM>>>(tb.msa, tb.hasDel, tb.delVal, tb.paired, F, R);

  const size_t ls = (size_t)T * tr.Cs, lz = P * tr.C, li = (size_t)T * tr.Si, ll = P * tr.B;
  float *sIn = randn(li, 1.f), *ctL = randn(ll, 1.f), *ctS = randn(ls, 1.f);
  float *sInit, *zInit, *s, *z, *lg, *ds, *dz, *dsInit, *dzInit, *dsIn;
  for (auto [p, len] : std::vector<std::pair<float**, size_t>>{{&sInit, ls}, {&zInit, lz}, {&s, ls}, {&z, lz}, {&lg, ll},
                                                               {&ds, ls}, {&dz, lz}, {&dsInit, ls}, {&dzInit, lz}, {&dsIn, li}})
    GK(cudaMalloc(p, len * sizeof(float)));
  std::vector<float*> sPrev(passes), zPrev(passes);
  for (int k = 0; k < passes; ++k) {
    GK(cudaMalloc(&sPrev[k], ls * sizeof(float)));
    GK(cudaMalloc(&zPrev[k], lz * sizeof(float)));
  }

  cudaEvent_t e0, e1, e2, e3;
  cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2); cudaEventCreate(&e3);
  std::vector<float> fv, bv, iv, tv;
  for (int r = 0; r < iters; ++r) {
    ps.zeroGrad();
    for (auto [p, len] : std::vector<std::pair<float*, size_t>>{{ds, ls}, {dz, lz}, {dsInit, ls}, {dzInit, lz}, {&dsIn[0], li}})
      GK(cudaMemsetAsync(p, 0, len * sizeof(float), STREAM));
    ARENA.reset(); ARENA.high = 0;
    cudaEventRecord(e0, STREAM);
    be2::initForward(tr, tb, sIn, sInit, zInit);
    be2::TrunkRun run{sInit, zInit, onesD, F, sPrev, zPrev, passes};
    GK(cudaMemsetAsync(s, 0, ls * sizeof(float), STREAM));
    GK(cudaMemsetAsync(z, 0, lz * sizeof(float), STREAM));
    for (int k = 0; k < passes; ++k) {
      GK(cudaMemcpyAsync(sPrev[k], s, ls * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
      GK(cudaMemcpyAsync(zPrev[k], z, lz * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
      be2::passForward(tr, tb, run, sIn, s, z, false);
    }
    be2::distogramForward(tr, z, T, lg);
    cudaEventRecord(e1, STREAM);
    GK(cudaMemcpyAsync(ds, ctS, ls * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
    be2::distogramBackward(tr, z, T, ctL, dz);
    for (int k = passes; k-- > 0;) {
      ARENA.reset();
      GK(cudaMemcpyAsync(s, sPrev[k], ls * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
      GK(cudaMemcpyAsync(z, zPrev[k], lz * sizeof(float), cudaMemcpyDeviceToDevice, STREAM));
      be2::PassSave sv = be2::passForward(tr, tb, run, sIn, s, z, true);
      be2::passBackward(tr, tb, run, sv, sIn, ds, dz, dsInit, dzInit, dsIn);
    }
    cudaEventRecord(e2, STREAM);
    be2::initBackward(tr, tb, sIn, dsInit, dzInit, dsIn);
    cudaEventRecord(e3, STREAM);
    GK(cudaStreamSynchronize(STREAM));
    float f, b1, b2, tot;
    cudaEventElapsedTime(&f, e0, e1);
    cudaEventElapsedTime(&b1, e1, e3);
    cudaEventElapsedTime(&b2, e2, e3);
    cudaEventElapsedTime(&tot, e0, e3);
    if (r >= 2) { fv.push_back(f); bv.push_back(b1); iv.push_back(b2); tv.push_back(tot); }
  }
  GK(cudaGetLastError());
  auto med = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
  printf("T %d S %d passes %d (%d msa + %d mixer%s, contacts %d): forward %.2f ms, backward %.2f ms (init_bwd %.2f ms), total %.2f ms; arena high water %.0f MiB\n",
         T, S, passes, msaL, mixL, BF16 ? ", bf16" : TF32 ? ", tf32" : ", fp32", contacts,
         med(fv), med(bv), med(iv), med(tv), ARENA.high / 1048576.0);
  return 0;
}
