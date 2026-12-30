// OpenFold3's optimisation (openfold3/projects/of3_all_atom/runner.py and core/utils): what turns a step's gradients
// into an update.
//
//   per-sample clipping   each example's gradient clipped to a global norm of 10 (grad_manager.py _clip_grads: the
//                         norm over the parameters that example ENABLES - a sample whose confidence losses all weigh
//                         zero leaves the confidence head out, of the norm and of the count) and added to an
//                         accumulator; at the step each parameter's sum divided by how many examples it took part in
//   Adam                  torch.optim.Adam, betas (0.9, 0.95), eps 1e-8, no weight decay - or AdamW's decoupled decay
//                         a tensor (`decay`, setDecay: Boltz-2's 0.003 with its exclusions, train-boltz2, recipe_boltz2.h),
//                         w (1 - lr wd) before the step as torch.optim.AdamW applies it
//   AlphaFoldLRScheduler  lr = base + step / warmup * max through the warmup (1000 steps from 0), max on the plateau,
//                         max * 0.95^(floor((step - 50000) / 50000) + 1) past step 50000; max 1.8e-3
//   EMA                   after each step, ema -= (1 - 0.999) (ema - w), every parameter
//
// And a checkpoint of the whole of it (weights, moments, the EMA, the accumulator's step), by parameter name, so a
// run resumes where it stopped.
#pragma once
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <set>
#include <string_view>
#include <unordered_map>
#include "adam.cuh"
#include "checkpoint_steps.h"
#include "of3dist.cuh"

namespace grad {

// The optimiser's passes over EVERY parameter in one launch each (a chunk list of 16K-element pieces, a table of each
// parameter's pointers): a launch a tensor was four kernels x 3,760 tensors a step - 15K launches, ~37 ms of a 256-token
// step's GPU time in kernels of a few blocks, and the host's time to issue them. The arithmetic per element unchanged.
struct OptTab { real *w, *g, *acc, *m, *v, *ema; size_t n; };
constexpr int OPT_CHUNK = 16384;
// (fromAcc: the accumulator's norm, each parameter's scaled by scale[]; else the gradients')
__global__ void sqSumAllK(const OptTab* __restrict__ tab, const uint2* __restrict__ chunks, const unsigned char* __restrict__ on, double* out,
                          bool fromAcc = false, const real* __restrict__ scale = nullptr) {
  const uint2 c = chunks[blockIdx.x];
  double s = 0;
  if (on[c.x]) {
    const OptTab& t = tab[c.x];
    const size_t end = t.n < (size_t)c.y + OPT_CHUNK ? t.n : (size_t)c.y + OPT_CHUNK;
    const double sc = fromAcc ? (double)scale[c.x] : 1.0;
    for (size_t i = (size_t)c.y + threadIdx.x; i < end; i += blockDim.x) { const double v = (fromAcc ? t.acc[i] : t.g[i]) * sc; s += v * v; }
  }
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  __shared__ double sh[32];
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x / 32] = s;
  __syncthreads();
  if (threadIdx.x < 32) {
    s = threadIdx.x < blockDim.x / 32 ? sh[threadIdx.x] : 0;
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
    if (threadIdx.x == 0 && s != 0) atomicAdd(out, s);
  }
}
__global__ void scaleAddAllK(const OptTab* __restrict__ tab, const uint2* __restrict__ chunks, const unsigned char* __restrict__ on, real coef) {
  const uint2 c = chunks[blockIdx.x];
  if (!on[c.x]) return;
  const OptTab& t = tab[c.x];
  const size_t end = (t.n < (size_t)c.y + OPT_CHUNK ? t.n : (size_t)c.y + OPT_CHUNK);
  for (size_t i = (size_t)c.y + threadIdx.x; i < end; i += blockDim.x) t.acc[i] += coef * t.g[i];
}
__global__ void adamAllK(const OptTab* __restrict__ tab, const uint2* __restrict__ chunks, const real* __restrict__ invs,
                         const real* __restrict__ wds, const real* __restrict__ c1s, const real* __restrict__ c2s,
                         real lr, real b1, real b2, real eps, real decay) {
  const uint2 c = chunks[blockIdx.x];
  const real inv = invs[c.x];
  if (inv < 0 && inv > (real)-1.5) return;              // (frozen)
  const OptTab& t = tab[c.x];
  if (inv < 0) {                                        // (idle - no gradient this step: no step, the EMA only)
    const size_t end = (t.n < (size_t)c.y + OPT_CHUNK ? t.n : (size_t)c.y + OPT_CHUNK);
    for (size_t i = (size_t)c.y + threadIdx.x; i < end; i += blockDim.x) { t.ema[i] -= (1 - decay) * (t.ema[i] - t.w[i]); t.acc[i] = 0; }
    return;
  }
  const real c1 = c1s[c.x], sc2 = sqrt(c2s[c.x]);
  const real keep = 1 - lr * wds[c.x];                  // (AdamW: the weight decayed first)
  const size_t end = (t.n < (size_t)c.y + OPT_CHUNK ? t.n : (size_t)c.y + OPT_CHUNK);
  for (size_t i = (size_t)c.y + threadIdx.x; i < end; i += blockDim.x) {
    const real g = t.acc[i] * inv;
    const real mt = b1 * t.m[i] + (1 - b1) * g, vt = b2 * t.v[i] + (1 - b2) * g * g;
    t.m[i] = mt; t.v[i] = vt;
    const real w = t.w[i] * keep - lr * (mt / c1) / (sqrt(vt) / sc2 + eps);
    t.w[i] = w;
    t.ema[i] -= (1 - decay) * (t.ema[i] - w);
    t.acc[i] = 0;
  }
}

struct Of3Optimizer {
  // the run's settings (model_config.py's optimizer, lr_scheduler, ema, gradient_clipping)
  double maxLr = 1.8e-3, baseLr = 0, b1 = 0.9, b2 = 0.95, eps = 1e-8, clip = 10, emaDecay = 0.999, decayFactor = 0.95;
  long warmup = 1000, decayAfter = 50000, decayEvery = 50000;
  long step = 0;                         // optimiser steps taken (the scheduler's last_epoch)
  std::vector<real *> m, v, acc, ema;
  std::vector<int> participation;        // examples a parameter took part in since the last step
  std::vector<long> paramStep;           // per-parameter Adam step count (differs from step when skipIdle skips idle params)
  std::vector<char> frozen;              // a buffer in OpenFold3 (the Fourier noise embedding): never updated, never clipped
  int examples = 0;
  double* norm = nullptr;
  OptTab* tab = nullptr; uint2* chunks = nullptr; unsigned char* onD = nullptr; real* invD = nullptr; real* decayD = nullptr;
  real *c1D = nullptr, *c2D = nullptr; unsigned nChunks = 0;
  std::vector<unsigned char> onH; std::vector<real> invH, decay, c1H, c2H;    // decay: each parameter's weight decay (0: Adam's)
  double lastNorm = 0, lastLr = 0;
  // the recipe's rules (all off: OpenFold3's): skipIdle - a parameter no example of the step took part in is not stepped
  // (torch skips a parameter whose grad is None: Boltz-2's); clipAfterMean - the examples' gradients averaged over every
  // example of the step (and rank) and that mean clipped once, as a loss averaged then backpropagated is (Boltz-2's
  // Lightning, Protenix's), where OpenFold3 clips each example and averages a parameter over the examples it took part
  // in; emaWarm - the EMA's decay min(decay, (1 + step) / (10 + step)) (Boltz-2's EMA warm_start)
  bool skipIdle = false, clipAfterMean = false, emaWarm = false;
  // m, v, the accumulator and the EMA each one allocation, every parameter's at its offset (64-element aligned): four
  // slabs instead of a cudaMalloc a tensor (3760 of them in OpenBind-0, each rounded up - 2 GB of rounding over the
  // four), and the accumulators one contiguous range the data-parallel sum reads in place
  real *mSlab = nullptr, *vSlab = nullptr, *accSlab = nullptr, *emaSlab = nullptr; size_t slabN = 0;
  void init(const Params& ps) {
    const size_t nAll = ps.all.size();
    std::vector<size_t> off;
    off.reserve(nAll);
    m.reserve(nAll); v.reserve(nAll); acc.reserve(nAll); ema.reserve(nAll);
    for (auto* p : ps.all) { off.push_back(slabN); slabN += (p->n + 63) / 64 * 64; }
    auto zeros = [&] { real* p; GK(cudaMalloc(&p, std::max<size_t>(slabN, 1) * sizeof(real))); GK(cudaMemset(p, 0, std::max<size_t>(slabN, 1) * sizeof(real))); return p; };
    mSlab = zeros(); vSlab = zeros(); accSlab = zeros(); emaSlab = zeros();
    for (size_t i = 0; i < nAll; ++i) {
      m.push_back(mSlab + off[i]); v.push_back(vSlab + off[i]); acc.push_back(accSlab + off[i]); ema.push_back(emaSlab + off[i]);
      if (ps.all[i]->n) GK(cudaMemcpy(ema[i], ps.all[i]->w, ps.all[i]->n * sizeof(real), cudaMemcpyDeviceToDevice));
    }
    participation.assign(nAll, 0);
    paramStep.assign(nAll, 0);
    frozen.assign(nAll, 0);
    GK(cudaMalloc(&norm, sizeof(double)));
    std::vector<OptTab> th; std::vector<uint2> ch;
    th.reserve(nAll);
    size_t estChunks = 0;
    for (const Param* p : ps.all) estChunks += (p->n + OPT_CHUNK - 1) / OPT_CHUNK;
    ch.reserve(estChunks);
    for (size_t i = 0; i < nAll; ++i) {
      const Param* p = ps.all[i];
      th.push_back({p->w, p->g, acc[i], m[i], v[i], ema[i], p->n});
      for (size_t b = 0; b < p->n; b += OPT_CHUNK) ch.push_back(make_uint2((unsigned)i, (unsigned)b));
    }
    nChunks = (unsigned)ch.size();
    const size_t nP = std::max<size_t>(ps.all.size(), 1);
    GK(cudaMalloc(&tab, std::max<size_t>(th.size(), 1) * sizeof(OptTab)));
    if (!th.empty()) GK(cudaMemcpy(tab, th.data(), th.size() * sizeof(OptTab), cudaMemcpyHostToDevice));
    GK(cudaMalloc(&chunks, std::max<size_t>(ch.size(), 1) * sizeof(uint2)));
    if (!ch.empty()) GK(cudaMemcpy(chunks, ch.data(), ch.size() * sizeof(uint2), cudaMemcpyHostToDevice));
    GK(cudaMalloc(&onD, nP)); GK(cudaMalloc(&invD, nP * sizeof(real)));
    GK(cudaMalloc(&c1D, nP * sizeof(real))); GK(cudaMalloc(&c2D, nP * sizeof(real)));
    onH.resize(ps.all.size()); invH.resize(ps.all.size());
    c1H.assign(ps.all.size(), (real)1); c2H.assign(ps.all.size(), (real)1);
    GK(cudaMalloc(&decayD, nP * sizeof(real)));
    setDecay(std::vector<real>(ps.all.size(), 0));
  }
  void setDecay(const std::vector<real>& wd) {
    decay = wd;
    if (!decay.empty()) GK(cudaMemcpy(decayD, decay.data(), decay.size() * sizeof(real), cudaMemcpyHostToDevice));
  }
  double lr(long s) const {
    if (warmup > 0 && s <= warmup) return baseLr + (double)s / warmup * maxLr;
    if (s > decayAfter) return maxLr * std::pow(decayFactor, (double)((s - decayAfter) / decayEvery + 1));
    return maxLr;
  }
  // one example's gradients (in the parameters' g): clipped by their global norm over the enabled parameters, added to
  // the accumulator. `disabled(i)` true leaves parameter i out of the norm and the count.
  template <class F> double clipAndAccumulate(const Params& ps, F disabled) {
    for (size_t i = 0; i < ps.all.size(); ++i) onH[i] = !(disabled(i) || frozen[i]);
    if (nChunks > 0) {
      GK(cudaMemsetAsync(norm, 0, sizeof(double), STREAM));
      if (!onH.empty()) GK(cudaMemcpyAsync(onD, onH.data(), onH.size(), cudaMemcpyHostToDevice, STREAM));
      sqSumAllK<<<nChunks, 256, 0, STREAM>>>(tab, chunks, onD, norm);
      GK(cudaGetLastError());
      double h; GK(cudaMemcpyAsync(&h, norm, sizeof(double), cudaMemcpyDeviceToHost, STREAM));
      GK(cudaStreamSynchronize(STREAM));
      lastNorm = std::sqrt(h);
      const double coef = clipAfterMean ? 1.0 : clip / std::max(lastNorm, clip);
      scaleAddAllK<<<nChunks, 256, 0, STREAM>>>(tab, chunks, onD, (real)coef);
      GK(cudaGetLastError());
    } else {
      lastNorm = 0;
    }
    for (size_t i = 0; i < ps.all.size(); ++i) if (onH[i]) ++participation[i];
    ++examples;
    return lastNorm;
  }
  // the optimiser step over the accumulated examples, then the EMA; the accumulator cleared
  void apply(Params& ps, Comm* comm = nullptr) {
    if (!validCheckpointRun(step, 1)) { fprintf(stderr, "optimizer step limit reached\n"); exit(1); }
    for (size_t i = 0; i < ps.all.size(); ++i) {
      if (!validCheckpointSteps(step, paramStep[i])) { fprintf(stderr, "optimizer step limit reached\n"); exit(1); }
    }
    // (data-parallel: every rank's accumulators and participation counts summed first - the same global average, the
    // same step, on every rank; the slab's alignment padding is zero on every rank, so it sums to zero)
    if (comm && comm->world > 1) {
      if (slabN > 0) comm->sumReals(accSlab, slabN);
      if (!participation.empty()) comm->sumInts(participation);
    }
    int total = examples;
    if (clipAfterMean && comm && comm->world > 1) { std::vector<int> e{examples}; comm->sumInts(e); total = e[0]; }
    lastLr = lr(step);             // (the scheduler's lr for this step, then stepped)
    ++step;
    // Most trainable tensors have the same step. Reuse each run's corrections
    // without sharing the clocks of tensors that skipped earlier updates.
    long correctedAt = -1;
    real c1 = 1, c2 = 1;
    for (size_t i = 0; i < ps.all.size(); ++i) {
      invH[i] = frozen[i] ? (real)-1 : skipIdle && participation[i] == 0 ? (real)-2
              : clipAfterMean ? (real)(1.0 / std::max(1, total)) : (real)(1.0 / std::max(1, participation[i]));
      participation[i] = 0;
      if (invH[i] >= 0) {
        const long t = ++paramStep[i];
        if (t != correctedAt) {
          c1 = (real)(1 - std::pow(b1, (double)t));
          c2 = (real)(1 - std::pow(b2, (double)t));
          correctedAt = t;
        }
        c1H[i] = c1;
        c2H[i] = c2;
      } else {
        c1H[i] = (real)1;
        c2H[i] = (real)1;
      }
    }
    if (nChunks > 0) {
      if (!invH.empty()) {
        GK(cudaMemcpyAsync(invD, invH.data(), invH.size() * sizeof(real), cudaMemcpyHostToDevice, STREAM));
        GK(cudaMemcpyAsync(c1D, c1H.data(), c1H.size() * sizeof(real), cudaMemcpyHostToDevice, STREAM));
        GK(cudaMemcpyAsync(c2D, c2H.data(), c2H.size() * sizeof(real), cudaMemcpyHostToDevice, STREAM));
      }
      if (clipAfterMean) {   // (the mean's global norm, over the parameters being stepped, clipped at `clip`)
        for (size_t i = 0; i < ps.all.size(); ++i) onH[i] = invH[i] > 0;
        if (!onH.empty()) GK(cudaMemcpyAsync(onD, onH.data(), onH.size(), cudaMemcpyHostToDevice, STREAM));
        GK(cudaMemsetAsync(norm, 0, sizeof(double), STREAM));
        sqSumAllK<<<nChunks, 256, 0, STREAM>>>(tab, chunks, onD, norm, true, invD);
        GK(cudaGetLastError());
        double h; GK(cudaMemcpyAsync(&h, norm, sizeof(double), cudaMemcpyDeviceToHost, STREAM));
        GK(cudaStreamSynchronize(STREAM));
        lastNorm = std::sqrt(h);
        const double coef = clip / std::max(lastNorm, clip);
        for (size_t i = 0; i < ps.all.size(); ++i) if (invH[i] > 0) invH[i] = (real)(invH[i] * coef);
        if (!invH.empty()) GK(cudaMemcpyAsync(invD, invH.data(), invH.size() * sizeof(real), cudaMemcpyHostToDevice, STREAM));
      }
      const double dEma = emaWarm ? std::min(emaDecay, (1.0 + step) / (10.0 + step)) : emaDecay;
      adamAllK<<<nChunks, 256, 0, STREAM>>>(tab, chunks, invD, decayD, c1D, c2D, (real)lastLr, (real)b1, (real)b2, (real)eps, (real)dEma);
      GK(cudaGetLastError());
    } else if (clipAfterMean) {
      lastNorm = 0;
    }
    examples = 0;
  }
  // ---- a checkpoint: "LFCKPT2", sizeof(real), step, count, then per parameter: name, length, paramStep, and four arrays (w, m, v, ema)
  void save(const Params& ps, const std::string& path) const {
    const std::string tmp = path + ".tmp";
    static constexpr size_t kIoBufBytes = 256u << 10;
    std::unique_ptr<char[]> ioBuf(new char[kIoBufBytes]);
    std::ofstream f;
    f.rdbuf()->pubsetbuf(ioBuf.get(), static_cast<std::streamsize>(kIoBufBytes));
    f.open(tmp, std::ios::binary);
    f.write("LFCKPT2", 7);
    const uint8_t realBytes = (uint8_t)sizeof(real);
    f.write((const char*)&realBytes, 1);
    const int64_t step64 = (int64_t)step;
    f.write((const char*)&step64, 8);
    const uint64_t count = ps.all.size(); f.write((const char*)&count, 8);
    size_t maxN = 0;
    for (const Param* p : ps.all) maxN = std::max(maxN, p->n);
    std::vector<real> h;
    h.reserve(maxN);
    for (size_t i = 0; i < ps.all.size(); ++i) {
      const Param* p = ps.all[i];
      const uint32_t len = (uint32_t)p->name.size(); f.write((const char*)&len, 4); f.write(p->name.data(), len);
      const uint64_t n = p->n; f.write((const char*)&n, 8);
      const int64_t ps64 = i < paramStep.size() ? (int64_t)paramStep[i] : step64;
      f.write((const char*)&ps64, 8);
      h.resize(p->n);
      for (const real* d : {(const real*)p->w, (const real*)m[i], (const real*)v[i], (const real*)ema[i]}) {
        if (p->n) {
          GK(cudaMemcpyAsync(h.data(), d, p->n * sizeof(real), cudaMemcpyDeviceToHost, STREAM));
          GK(cudaStreamSynchronize(STREAM));
          f.write((const char*)h.data(), p->n * sizeof(real));
        }
      }
    }
    f.close();
    if (!f) { std::remove(tmp.c_str()); fprintf(stderr, "could not write %s\n", path.c_str()); exit(1); }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
      const int err = errno;
      std::remove(tmp.c_str());
      fprintf(stderr, "could not publish checkpoint %s: %s\n", path.c_str(), std::strerror(err));
      exit(1);
    }
  }
  // every parameter by name, and nothing missing, duplicate, wrong dtype, or extra (a checkpoint from another model is refused, not half read)
  void load(Params& ps, const std::string& path) {
    static constexpr size_t kIoBufBytes = 256u << 10;
    std::unique_ptr<char[]> ioBuf(new char[kIoBufBytes]);
    std::ifstream f;
    f.rdbuf()->pubsetbuf(ioBuf.get(), static_cast<std::streamsize>(kIoBufBytes));
    f.open(path, std::ios::binary);
    if (!f) { fprintf(stderr, "cannot read checkpoint %s\n", path.c_str()); exit(1); }
    char tag[7] = {}; f.read(tag, 7);
    const bool v2 = std::memcmp(tag, "LFCKPT2", 7) == 0;
    if (!v2 && std::memcmp(tag, "LFCKPT1", 7) != 0) { fprintf(stderr, "%s: not a checkpoint\n", path.c_str()); exit(1); }
    if (v2) {
      uint8_t realBytes = 0; f.read((char*)&realBytes, 1);
      if (!f || realBytes != (uint8_t)sizeof(real)) {
        fprintf(stderr, "%s: checkpoint dtype is %u bytes/real, this build uses %zu\n", path.c_str(), (unsigned)realBytes, sizeof(real));
        exit(1);
      }
      int64_t step64 = 0; f.read((char*)&step64, 8);
      if (!f || !validCheckpointSteps(step64, 0)) { fprintf(stderr, "%s: invalid checkpoint step\n", path.c_str()); exit(1); }
      step = (long)step64;
    } else {
      f.read((char*)&step, sizeof(step));
      if (!f || !validCheckpointSteps(step, 0)) { fprintf(stderr, "%s: invalid checkpoint step\n", path.c_str()); exit(1); }
    }
    uint64_t count = 0; f.read((char*)&count, 8);
    if (!f) { fprintf(stderr, "%s is truncated\n", path.c_str()); exit(1); }
    if (count != ps.all.size()) { fprintf(stderr, "%s: %zu parameters, this model has %zu\n", path.c_str(), (size_t)count, ps.all.size()); exit(1); }
    std::unordered_map<std::string_view, size_t> at;
    at.reserve(ps.all.size() * 2);
    size_t maxName = 0;
    for (size_t i = 0; i < ps.all.size(); ++i) {
      if (!at.emplace(ps.all[i]->name, i).second) {
        fprintf(stderr, "%s: model has duplicate parameter name %s\n", path.c_str(), ps.all[i]->name.c_str());
        exit(1);
      }
      maxName = std::max(maxName, ps.all[i]->name.size());
    }
    std::vector<char> seen(ps.all.size(), 0);
    std::vector<long> loadedParamStep(ps.all.size(), step);
    std::string name;
    name.reserve(maxName);
    std::vector<real> h;
    for (uint64_t k = 0; k < count; ++k) {
      uint32_t len = 0; f.read((char*)&len, 4);
      if (!f || len > maxName) { fprintf(stderr, "%s: invalid or unknown parameter entry\n", path.c_str()); exit(1); }
      name.resize(len);
      if (len) f.read(&name[0], len);
      uint64_t n = 0; f.read((char*)&n, 8);
      int64_t ps64 = (int64_t)step;
      if (v2) f.read((char*)&ps64, 8);
      if (!f || !validCheckpointSteps(step, ps64)) { fprintf(stderr, "%s: invalid checkpoint parameter step\n", path.c_str()); exit(1); }
      auto it = at.find(name);
      if (it == at.end() || ps.all[it->second]->n != n) { fprintf(stderr, "%s: %s does not match this model\n", path.c_str(), name.c_str()); exit(1); }
      const size_t i = it->second;
      if (seen[i]) { fprintf(stderr, "%s: duplicate parameter %s\n", path.c_str(), name.c_str()); exit(1); }
      seen[i] = 1;
      loadedParamStep[i] = (long)ps64;
      h.resize(n);
      for (real* d : {ps.all[i]->w, m[i], v[i], ema[i]}) {
        if (n) {
          f.read((char*)h.data(), n * sizeof(real));
          if (!f) { fprintf(stderr, "%s is truncated\n", path.c_str()); exit(1); }
          GK(cudaMemcpyAsync(d, h.data(), n * sizeof(real), cudaMemcpyHostToDevice, STREAM));
          GK(cudaStreamSynchronize(STREAM));
        }
      }
    }
    if (!f) { fprintf(stderr, "%s is truncated\n", path.c_str()); exit(1); }
    if (f.peek() != std::ifstream::traits_type::eof()) {
      fprintf(stderr, "%s: unexpected trailing bytes (possible dtype mismatch)\n", path.c_str());
      exit(1);
    }
    paramStep = std::move(loadedParamStep);
  }
  // swap the live weights with the EMA's (evaluation reads the EMA, as OpenFold3's validation does); call again to swap back
  void swapEma(Params& ps) {
    for (size_t i = 0; i < ps.all.size(); ++i) std::swap(ps.all[i]->w, ema[i]);
  }
};

}  // namespace grad
