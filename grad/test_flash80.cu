// Dedicated Ampere (sm_80 / sm_86) BF16 D=32 FlashAttention-2 gate for grad/flash80.cuh (LF_GRAD_FLASH80=1).
// Covers:
//   1. rangeChecks() on gridFwdBf80K + backwardBf: control, large128/256 (V=2^100), tail80 (bias=-80), uniform,
//      bias=3.0, bias=6.0, offset=4096.0, neg65536=-65536.0 (0 NaN/Inf + tight dV), step075_asc/desc.
//   2. gridForwardBf (WQ=4 and WQ=8, with/without gate, holes, deadRow) vs baseline gridFwdBf.
//   3. bwdBf80WarpRowK2_BC128 (withdb) & bwdBf80SingleK_BC128 (no-db & per-batch db) on BC128-dispatched shapes
//      (K >= 128, grid128 >= 216): odd B, partial K (144, 192), CLIP=false/true, accK/accV=false/true,
//      dqo=false/true, null bias, head-shared bias, plus direct FP64 reference check.
//   4. Explicit dispatch confirmation (FLASH80_LAST_FWD / FLASH80_LAST_BWD) so silent fallbacks fail loudly.
//   5. CUDA graph capture safety on gridForwardBf + backwardBf.
//
// Build & run:
//   nvcc -std=c++17 -arch=sm_80 -O2 -DLF_GRAD_FLASH80=1 grad/test_flash80.cu -o grad/test-flash80 -lcublas -lcublasLt -lcurand && ./grad/test-flash80
//   nvcc -std=c++17 -arch=sm_80 -O2 -DLF_GRAD_FLASH80=0 grad/test_flash80.cu -o grad/test-flash80-off -lcublas -lcublasLt -lcurand && ./grad/test-flash80-off
#include "ops.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <curand.h>
#include <vector>

using namespace grad;

static uint16_t toBfBits(float x) {
  uint32_t u;
  memcpy(&u, &x, 4);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)(u >> 16);
}
static float fromBfBits(uint16_t x) {
  uint32_t u = (uint32_t)x << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

#if LF_GRAD_FLASH80

__global__ void f32ToBfK(const float* x, __nv_bfloat16* y, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = __float2bfloat16(x[i]);
}

static bool deviceSupportsFlash80() {
  int dev = 0, major = 0, minor = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
  if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  const int cc = major * 10 + minor;
#ifndef LF_GRAD_FLASH80_MAX_CC
#define LF_GRAD_FLASH80_MAX_CC 89
#endif
  constexpr int maxCc = LF_GRAD_FLASH80_MAX_CC;
  if (cc < 80 || cc >= maxCc) return false;
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, flash::gridFwdBf80K<8>) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return fa.ptxVersion >= 80 && fa.ptxVersion < maxCc;
}

static int rangeChecks() {
  struct Case { const char* name; int n, split; float bias0, bias1, v0, v1; int bwdMode; };
  // bwdMode: 0 = forward + lse sum; 1 = uniform dV == expectedDv check; 2 = constant-V step-bias dbias == 0 check
  constexpr float large = 0x1p100f;
  int fails = 0;
  for (Case c : {Case{"control",      256,  64,      0.f,       4.f,   1.f,   1.f, 0},
                 Case{"large128",     128,  64,      0.f,       4.f, large, large, 0},
                 Case{"large256",     256,  64,      0.f,       4.f, large, large, 0},
                 Case{"tail80",       256,  64,      0.f,     -80.f,   0.f, large, 0},
                 Case{"uniform",      256,  64,      0.f,       0.f,   1.f,   1.f, 1},
                 Case{"bias3",        256,  64,      3.f,       3.f,   1.f,   1.f, 1},
                 Case{"bias6",        256,  64,      6.f,       6.f,   1.f,   1.f, 1},
                 Case{"offset",       256,  64,  0x1p12f,   0x1p12f,   1.f,   1.f, 1},
                 Case{"neg65536",     256,  64, -0x1p16f,  -0x1p16f,   1.f,   1.f, 1},
                 Case{"step075_asc",  256,  64,      0.f,     0.75f,   1.f,   1.f, 2},
                 Case{"step075_desc", 256, 192,    0.75f,       0.f,   1.f,   1.f, 2}}) {
    Scratch scratch;
    constexpr int B = 3, D = 32;
    const int n = c.n, rows = B * n, count = rows * D;
    const double a0 = (double)c.split, a1 = (n - c.split) * std::exp(double(c.bias1) - c.bias0);
    const double expected = (a0 * c.v0 + a1 * c.v1) / (a0 + a1);
    const double expectedLse = double(c.bias0) + std::log(a0 + a1);
    std::vector<float> bias((size_t)n * n);
    std::vector<uint16_t> values(count);
    for (int r = 0; r < n; ++r)
      for (int k = 0; k < n; ++k) bias[(size_t)r * n + k] = k < c.split ? c.bias0 : c.bias1;
    for (int i = 0; i < count; ++i) values[i] = toBfBits((i / D) % n < c.split ? c.v0 : c.v1);
    float* db = ARENA.get(bias.size());
    bf *q = bfZeros(count), *k = bfZeros(count), *v = bfGet(count), *out = bfGet(count);
    float* lse = ARENA.get(2 * rows);
    GK(cudaMemcpy(db, bias.data(), bias.size() * sizeof(float), cudaMemcpyHostToDevice));
    GK(cudaMemcpy(v, values.data(), count * sizeof(bf), cudaMemcpyHostToDevice));
    Sdpa a;
    a.B = B; a.Q = a.K = n; a.H = 1; a.D = D; a.scale = 1.f / sqrtf(float(D));
    a.bias[0] = Bias{db, 0, 0, n, nullptr};

    flash::FLASH80_ENABLED = true;
    GK(cudaMemsetAsync(out, 0xff, count * sizeof(bf), STREAM));
    GK(cudaMemsetAsync(lse, 0xff, 2 * rows * sizeof(float), STREAM));
    if (!flash::gridForwardBf(a, q, D, k, D, v, D, out, D, lse, nullptr, D, nullptr, D, false)) {
      std::fprintf(stderr, "rangeChecks: gridForwardBf declined %s\n", c.name);
      return 1;
    }
    const bool hit80 = (flash::FLASH80_LAST_FWD == flash::F80_GRID_FWD);
    GK(cudaStreamSynchronize(STREAM));
    GK(cudaGetLastError());

    std::vector<uint16_t> got(count);
    std::vector<float> ls(2 * rows);
    GK(cudaMemcpy(got.data(), out, count * sizeof(bf), cudaMemcpyDeviceToHost));
    GK(cudaMemcpy(ls.data(), lse, 2 * rows * sizeof(float), cudaMemcpyDeviceToHost));
    double eo = 0, el = 0, ebwd = 0;
    int nonFinite = 0;
    for (auto bits : got) {
      const float fv = fromBfBits(bits);
      if (!std::isfinite(fv)) { ++nonFinite; eo = INFINITY; continue; }
      const double error = std::fabs(double(fv) / expected - 1.);
      eo = std::isfinite(error) ? std::max(eo, error) : INFINITY;
    }
    for (int i = 0; i < rows; ++i) {
      const double s = double(ls[i]) + double(ls[rows + i]);
      if (!std::isfinite(s)) { ++nonFinite; el = INFINITY; continue; }
      const double error = std::fabs(s - expectedLse);
      el = std::isfinite(error) ? std::max(el, error) : INFINITY;
    }
    if (c.bwdMode > 0) {
      bf* dout = bfGet(count);
      std::vector<uint16_t> ones(count, toBfBits(1.f));
      GK(cudaMemcpy(dout, ones.data(), count * sizeof(bf), cudaMemcpyHostToDevice));
      std::vector<float> dot(rows, 0.f);
      for (int r = 0; r < rows; ++r) {
        double s = 0;
        for (int d = 0; d < D; ++d) s += (double)fromBfBits(got[(size_t)r * D + d]);
        dot[r] = (float)s;
      }
      float *di = ARENA.get(rows), *dq = ARENA.get(count), *dk = ARENA.get(count), *dv = ARENA.get(count);
      float* dnb = c.bwdMode == 2 ? ARENA.zeros((size_t)n * n) : nullptr;
      GK(cudaMemcpy(di, dot.data(), rows * sizeof(float), cudaMemcpyHostToDevice));
      GK(cudaMemsetAsync(dq, 0, count * sizeof(float), STREAM));
      GK(cudaMemsetAsync(dv, 0xff, count * sizeof(float), STREAM));
      Sdpa b = a; b.bias[0].grad = dnb;
      flash::backwardBf<D>(b, q, D, k, D, v, D, dout, D, lse, di, dq, D, dk, D, dv, D, false, false);
      GK(cudaStreamSynchronize(STREAM));
      GK(cudaGetLastError());
      auto expectedDv = [&](float biasVal) {
        float p = (float)(std::exp(double(biasVal) - c.bias0) / (a0 + a1));
        return n * double(fromBfBits(toBfBits(p)));
      };
      const double dv0 = expectedDv(c.bias0), dv1 = expectedDv(c.bias1);
      std::vector<float> gradV(count);
      GK(cudaMemcpy(gradV.data(), dv, count * sizeof(float), cudaMemcpyDeviceToHost));
      for (int i = 0; i < count; ++i) {
        if (!std::isfinite(gradV[i])) { ++nonFinite; ebwd = INFINITY; continue; }
        const double ref = (i / D) % n < c.split ? dv0 : dv1;
        ebwd = std::max(ebwd, std::fabs(double(gradV[i]) - ref));
      }
      if (c.bwdMode == 2) {
        std::vector<float> gradB((size_t)n * n);
        GK(cudaMemcpy(gradB.data(), dnb, gradB.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (float x : gradB) {
          if (!std::isfinite(x)) { ++nonFinite; ebwd = INFINITY; }
          else ebwd = std::max(ebwd, std::fabs(double(x)));
        }
      }
    }
    const double eoBar = 1. / 128;
    const double elBar = 1e-3;
    const double bwdBar = (c.bwdMode == 2) ? 3e-3 : 1e-3;
    const bool pass = hit80 && nonFinite == 0 && eo <= eoBar && el < elBar && ebwd < bwdBar;
    std::printf("  range %-12s hit80=%d nonFin=%d rel=%.3e lse_err=%.3e bwd_err=%.3e  %s\n",
                c.name, (int)hit80, nonFinite, eo, el, ebwd, pass ? "PASS" : "FAIL");
    fails += !pass;
  }
  return fails;
}

static int gridFwdChecks(curandGenerator_t gen) {
  struct Case { int B, H, Q, K; float sd; bool holes, deadRow, useGate; };
  int fails = 0;
  for (Case c : {Case{8, 4,  48,  48, 1.f, false, false, true},   // WQ=4
                 Case{8, 4, 128, 128, 1.f, true,  false, true},   // WQ=8
                 Case{9, 4, 192, 144, 2.f, true,  true,  true},   // odd B, Q != K, partial K
                 Case{6, 4, 144, 192, 1.f, true,  false, false}}) {
    const int D = 32, HD = c.H * D, P = 4 * HD;
    const size_t nq = (size_t)c.B * c.Q, nk = (size_t)c.B * c.K, qk = (size_t)c.Q * c.K;
    auto randBf = [&](size_t len, float sd) {
      float* f; GK(cudaMalloc(&f, (len + 1) * 4));
      curandGenerateNormal(gen, f, len + (len & 1), 0.f, sd);
      bf* b; GK(cudaMalloc(&b, len * 2));
      f32ToBfK<<<(unsigned)((len + 255) / 256), 256>>>(f, b, len);
      GK(cudaDeviceSynchronize()); GK(cudaFree(f));
      return b;
    };
    bf* q = randBf(nq * P, c.sd);
    bf* kv = randBf(nk * (2 * HD), c.sd);
    float* nb; GK(cudaMalloc(&nb, ((size_t)c.H * qk + 1) * 4));
    curandGenerateNormal(gen, nb, (size_t)c.H * qk + (((size_t)c.H * qk) & 1), 0.f, c.sd);
    std::vector<float> hm(nk, 1.f);
    for (int b = 0; b < c.B; ++b)
      for (int k = 0; k < c.K; ++k) {
        if (c.holes && (b * 7 + k * 13) % 11 == 0) hm[(size_t)b * c.K + k] = 0.f;
        if (c.deadRow && b == c.B / 2) hm[(size_t)b * c.K + k] = 0.f;
      }
    float* m; GK(cudaMalloc(&m, nk * 4));
    GK(cudaMemcpy(m, hm.data(), nk * 4, cudaMemcpyHostToDevice));
    Sdpa a; a.B = c.B; a.H = c.H; a.Q = c.Q; a.K = c.K; a.D = D; a.scale = 1.f / sqrtf((float)D);
    a.keyMask = m;
    a.bias[0] = Bias{nb, 0, (long long)qk, c.K, nullptr};

    struct Out { std::vector<uint16_t> o, og, g; std::vector<float> lse; flash::Flash80Path path; };
    auto run = [&](bool en) {
      flash::FLASH80_ENABLED = en;
      bf *qcopy, *o, *og; float* lse;
      GK(cudaMalloc(&qcopy, nq * P * 2));
      GK(cudaMemcpy(qcopy, q, nq * P * 2, cudaMemcpyDeviceToDevice));
      GK(cudaMalloc(&o, nq * HD * 2));
      GK(cudaMalloc(&og, nq * HD * 2));
      GK(cudaMalloc(&lse, 2 * nq * c.H * 4));
      GK(cudaMemset(o, 0, nq * HD * 2));
      GK(cudaMemset(og, 0, nq * HD * 2));
      const bool ok = flash::gridForwardBf(a, qcopy, P, kv, 2 * HD, kv + HD, 2 * HD, o, HD, lse,
                                           c.useGate ? qcopy + 3 * HD : nullptr, P, c.useGate ? og : nullptr, HD, false);
      GK(cudaDeviceSynchronize());
      if (!ok) { std::fprintf(stderr, "gridFwdChecks: gridForwardBf declined\n"); exit(1); }
      Out r; r.path = flash::FLASH80_LAST_FWD;
      r.o.resize(nq * HD); r.og.resize(nq * HD); r.g.resize(nq * P); r.lse.resize(2 * nq * c.H);
      GK(cudaMemcpy(r.o.data(), o, nq * HD * 2, cudaMemcpyDeviceToHost));
      GK(cudaMemcpy(r.og.data(), og, nq * HD * 2, cudaMemcpyDeviceToHost));
      GK(cudaMemcpy(r.g.data(), qcopy, nq * P * 2, cudaMemcpyDeviceToHost));
      GK(cudaMemcpy(r.lse.data(), lse, 2 * nq * c.H * 4, cudaMemcpyDeviceToHost));
      GK(cudaFree(qcopy)); GK(cudaFree(o)); GK(cudaFree(og)); GK(cudaFree(lse));
      return r;
    };
    const Out A = run(false), B = run(true);
    auto worst = [&](const std::vector<uint16_t>& x, const std::vector<uint16_t>& y, size_t stride, size_t off, size_t w) {
      double e = 0, mx = 0;
      for (size_t r = 0; r < x.size() / stride; ++r)
        for (size_t j = 0; j < w; ++j) {
          const size_t i = r * stride + off + j;
          const float fx = fromBfBits(x[i]), fy = fromBfBits(y[i]);
          if (!std::isfinite(fx) || !std::isfinite(fy)) return (double)INFINITY;
          e = std::max(e, (double)std::fabs(fx - fy));
          mx = std::max(mx, (double)std::fabs(fx));
        }
      return e / std::max(mx, 1e-30);
    };
    const double eo = worst(A.o, B.o, HD, 0, HD);
    const double eog = c.useGate ? worst(A.og, B.og, HD, 0, HD) : 0.0;
    const double eg = c.useGate ? worst(A.g, B.g, P, 3 * HD, HD) : 0.0;
    double el = 0;
    const size_t half = A.lse.size() / 2;
    for (size_t i = 0; i < half; ++i) {
      const float x = A.lse[i] + A.lse[half + i], y = B.lse[i] + B.lse[half + i];
      if (!std::isfinite(x) || !std::isfinite(y)) { el = INFINITY; break; }
      el = std::max(el, (double)std::fabs(x - y));
    }
    const bool hit80 = (B.path == flash::F80_GRID_FWD);
    const bool ok = hit80 && eo < 2e-2 && eog < 2e-2 && eg == 0.0 && el < 5e-3;
    std::printf("  gridFwd B=%d Q=%d K=%d gate=%d hit80=%d: o=%.2e og=%.2e g=%.1e lse=%.2e  %s\n",
                c.B, c.Q, c.K, (int)c.useGate, (int)hit80, eo, eog, eg, el, ok ? "PASS" : "FAIL");
    fails += !ok;
    GK(cudaFree(q)); GK(cudaFree(kv)); GK(cudaFree(nb)); GK(cudaFree(m));
  }
  return fails;
}

static int bc128BwdChecks(curandGenerator_t gen) {
  struct Case {
    const char* name;
    int B, H, Q, K;
    bool clip, accK, accV, useDqo, withDb, perBatchBias, headSharedBias, nullBias, bfDkv;
    flash::Flash80Path expectPath;
  };
  // Every shape here satisfies K >= 128 and grid128 >= 216 (LF_GRAD_FLASH80_MIN_CTAS_128) so BC128 actually executes!
  std::vector<Case> cases = {
    // Shared-bias BC128 (bwdBf80WarpRowK2_BC128): grid128 = ceil(K/128) * H * ceil(B/2) >= 216
    {"wr2_oddB_K144_dqo",   109, 4, 144, 144, false, false, false, true,  true,  false, false, false, true,  flash::F80_BWD_WR2_128},
    {"wr2_oddB_K192_clip",  111, 4, 128, 192, true,  true,  true,  false, true,  false, false, false, false, flash::F80_BWD_WR2_128},
    {"wr2_headSh_accV_dqo", 112, 4,  96, 160, false, false, true,  true,  true,  false, true,  false, false, flash::F80_BWD_WR2_128},
    // Single-row BC128 (bwdBf80SingleK_BC128): grid128 = ceil(K/128) * H * B >= 216
    {"sgl_nodb_oddB_K144",   55, 4, 144, 144, false, false, false, true,  false, false, false, false, true,  flash::F80_BWD_SGL_128},
    {"sgl_nodb_K192_clip",   57, 4, 128, 192, true,  true,  true,  false, false, false, false, false, false, flash::F80_BWD_SGL_128},
    {"sgl_perB_db_K144",     56, 4,  96, 144, false, false, false, true,  true,  true,  false, false, false, flash::F80_BWD_SGL_128},
    {"sgl_nullBias_K128",   110, 4,  96, 128, false, true,  false, false, false, false, false, true,  false, flash::F80_BWD_SGL_128},
  };
  int fails = 0;
  for (const Case& c : cases) {
    const int D = 32, HD = c.H * D;
    const size_t nq = (size_t)c.B * c.Q, nk = (size_t)c.B * c.K, qk = (size_t)c.Q * c.K;
    auto randF = [&](size_t len, float sd) {
      float* f; GK(cudaMalloc(&f, (len + 1) * 4));
      curandGenerateNormal(gen, f, len + (len & 1), 0.f, sd);
      GK(cudaDeviceSynchronize());
      return f;
    };
    auto randBf = [&](size_t len, float sd) {
      float* f = randF(len, sd);
      bf* b; GK(cudaMalloc(&b, len * 2));
      f32ToBfK<<<(unsigned)((len + 255) / 256), 256>>>(f, b, len);
      GK(cudaDeviceSynchronize()); GK(cudaFree(f));
      return b;
    };
    bf *q = randBf(nq * HD, 1.f), *k = randBf(nk * HD, 1.f), *v = randBf(nk * HD, 1.f), *dO = randBf(nq * HD, 1.f);
    const size_t bCount = c.nullBias ? 0 : (size_t)(c.perBatchBias ? c.B : 1) * (c.headSharedBias ? 1 : c.H) * qk;
    float* b0 = bCount ? randF(bCount, 1.f) : nullptr;
    std::vector<float> hm(nk, 1.f);
    for (int b = 0; b < c.B; ++b)
      for (int kk = 0; kk < c.K; ++kk) {
        if ((b * 7 + kk * 13) % 17 == 0) hm[(size_t)b * c.K + kk] = 0.f;
        if (b == c.B / 2 && !c.clip) hm[(size_t)b * c.K + kk] = 0.f;
      }
    float* m; GK(cudaMalloc(&m, nk * 4));
    GK(cudaMemcpy(m, hm.data(), nk * 4, cudaMemcpyHostToDevice));
    Sdpa a; a.B = c.B; a.H = c.H; a.Q = c.Q; a.K = c.K; a.D = D; a.scale = 1.f / sqrtf((float)D);
    a.clip = c.clip; a.keyMask = m;
    if (!c.nullBias) {
      const long long sh = c.headSharedBias ? 0 : (long long)qk;
      const long long sb = c.perBatchBias ? (long long)(c.headSharedBias ? 1 : c.H) * qk : 0;
      a.bias[0] = Bias{b0, sb, sh, c.K, nullptr};
    }

    // Forward reference (baseline fwdBf) to get o, lse, Di
    flash::FLASH80_ENABLED = false;
    float *o, *lse; GK(cudaMalloc(&o, nq * HD * 4)); GK(cudaMalloc(&lse, 2 * nq * c.H * 4));
    flash::forwardBf<32>(a, q, HD, k, HD, v, HD, o, HD, lse);
    GK(cudaDeviceSynchronize());
    std::vector<float> ho(nq * HD); std::vector<uint16_t> hdo(nq * HD);
    GK(cudaMemcpy(ho.data(), o, nq * HD * 4, cudaMemcpyDeviceToHost));
    GK(cudaMemcpy(hdo.data(), dO, nq * HD * 2, cudaMemcpyDeviceToHost));
    std::vector<float> hDi(nq * c.H);
    for (size_t r = 0; r < nq; ++r)
      for (int h = 0; h < c.H; ++h) {
        double s = 0;
        for (int d = 0; d < D; ++d) s += (double)ho[r * HD + h * D + d] * fromBfBits(hdo[r * HD + h * D + d]);
        hDi[((r / c.Q) * c.H + h) * c.Q + (r % c.Q)] = (float)s;
      }
    float* Di; GK(cudaMalloc(&Di, nq * c.H * 4));
    GK(cudaMemcpy(Di, hDi.data(), nq * c.H * 4, cudaMemcpyHostToDevice));

    float* initF = randF(nk * HD, 0.5f);
    bf* initBf = randBf(nk * HD, 0.5f);
    float *dq, *dkF, *dvF, *dnb = nullptr;
    bf *dkB, *dvB, *dqo;
    GK(cudaMalloc(&dq, nq * HD * 4));
    GK(cudaMalloc(&dkF, nk * HD * 4)); GK(cudaMalloc(&dvF, nk * HD * 4));
    GK(cudaMalloc(&dkB, nk * HD * 2)); GK(cudaMalloc(&dvB, nk * HD * 2));
    GK(cudaMalloc(&dqo, nq * HD * 2));
    if (c.withDb && bCount) GK(cudaMalloc(&dnb, bCount * 4));

    struct Res { std::vector<float> dq, dk, dv, dnb; std::vector<uint16_t> dqo; flash::Flash80Path path; };
    auto runBwd = [&](bool en) {
      flash::FLASH80_ENABLED = en;
      flash::FLASH80_LAST_BWD = flash::F80_NONE;
      GK(cudaMemset(dq, 0, nq * HD * 4));
      GK(cudaMemset(dqo, 0, nq * HD * 2));
      if (dnb) GK(cudaMemset(dnb, 0, bCount * 4));
      Sdpa b = a;
      if (c.withDb && dnb) b.bias[0].grad = dnb;
      if (c.bfDkv) {
        GK(cudaMemcpy(dkB, initBf, nk * HD * 2, cudaMemcpyDeviceToDevice));
        GK(cudaMemcpy(dvB, initBf, nk * HD * 2, cudaMemcpyDeviceToDevice));
        flash::backwardBf<32>(b, q, HD, k, HD, v, HD, dO, HD, lse, Di, dq, HD, dkB, HD, dvB, HD,
                              c.accK, c.accV, c.useDqo ? dqo : nullptr, HD);
      } else {
        GK(cudaMemcpy(dkF, initF, nk * HD * 4, cudaMemcpyDeviceToDevice));
        GK(cudaMemcpy(dvF, initF, nk * HD * 4, cudaMemcpyDeviceToDevice));
        flash::backwardBf<32>(b, q, HD, k, HD, v, HD, dO, HD, lse, Di, dq, HD, dkF, HD, dvF, HD,
                              c.accK, c.accV, c.useDqo ? dqo : nullptr, HD);
      }
      GK(cudaDeviceSynchronize());
      Res r; r.path = flash::FLASH80_LAST_BWD;
      r.dq.resize(nq * HD); GK(cudaMemcpy(r.dq.data(), dq, nq * HD * 4, cudaMemcpyDeviceToHost));
      r.dk.resize(nk * HD); r.dv.resize(nk * HD);
      if (c.bfDkv) {
        std::vector<uint16_t> tk(nk * HD), tv(nk * HD);
        GK(cudaMemcpy(tk.data(), dkB, nk * HD * 2, cudaMemcpyDeviceToHost));
        GK(cudaMemcpy(tv.data(), dvB, nk * HD * 2, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < nk * HD; ++i) { r.dk[i] = fromBfBits(tk[i]); r.dv[i] = fromBfBits(tv[i]); }
      } else {
        GK(cudaMemcpy(r.dk.data(), dkF, nk * HD * 4, cudaMemcpyDeviceToHost));
        GK(cudaMemcpy(r.dv.data(), dvF, nk * HD * 4, cudaMemcpyDeviceToHost));
      }
      if (c.useDqo) { r.dqo.resize(nq * HD); GK(cudaMemcpy(r.dqo.data(), dqo, nq * HD * 2, cudaMemcpyDeviceToHost)); }
      if (dnb) { r.dnb.resize(bCount); GK(cudaMemcpy(r.dnb.data(), dnb, bCount * 4, cudaMemcpyDeviceToHost)); }
      return r;
    };
    const Res A = runBwd(false), B = runBwd(true);
    auto rrms = [](const std::vector<float>& x, const std::vector<float>& y) {
      double num = 0, den = 0;
      for (size_t i = 0; i < x.size(); ++i) {
        if (!std::isfinite(x[i]) || !std::isfinite(y[i])) return (double)INFINITY;
        const double d = double(x[i]) - double(y[i]);
        num += d * d; den += double(y[i]) * double(y[i]);
      }
      return std::sqrt(num / std::max(den, 1e-30));
    };
    const double eq = rrms(B.dq, A.dq), ek = rrms(B.dk, A.dk), ev = rrms(B.dv, A.dv);
    const double eb = dnb ? rrms(B.dnb, A.dnb) : 0.0;
    double eqo = 0.0;
    if (c.useDqo) {
      std::vector<float> xa(nq * HD), xb(nq * HD);
      for (size_t i = 0; i < nq * HD; ++i) { xa[i] = fromBfBits(A.dqo[i]); xb[i] = fromBfBits(B.dqo[i]); }
      eqo = rrms(xb, xa);
    }
    const bool hitPath = (B.path == c.expectPath);
    const double bar = 2e-2;
    const bool ok = hitPath && eq < bar && ek < bar && ev < bar && eb < bar && eqo < bar;
    std::printf("  bc128 %-19s path=%d(exp %d): dq=%.2e dk=%.2e dv=%.2e dnb=%.2e dqo=%.2e  %s\n",
                c.name, (int)B.path, (int)c.expectPath, eq, ek, ev, eb, eqo, ok ? "PASS" : "FAIL");
    fails += !ok;
    for (void* p : {(void*)q, (void*)k, (void*)v, (void*)dO, (void*)m, (void*)o, (void*)lse, (void*)Di,
                    (void*)initF, (void*)initBf, (void*)dq, (void*)dkF, (void*)dvF, (void*)dkB, (void*)dvB, (void*)dqo})
      GK(cudaFree(p));
    if (b0) GK(cudaFree(b0));
    if (dnb) GK(cudaFree(dnb));
  }
  return fails;
}

// Compact FP64 CPU reference check on real BC128-dispatched shapes (B=109, H=4, Q=32, K=144 -> grid128=440 >= 216).
static int fp64RefCheck() {
  constexpr int B = 109, H = 4, Q = 32, K = 144, D = 32, HD = H * D;
  const size_t nq = (size_t)B * Q, nk = (size_t)B * K, qk = (size_t)Q * K;
  unsigned rng = 12345u;
  auto rnd = [&]() {
    rng = rng * 1664525u + 1013904223u;
    return ((rng >> 8) / 16777216.0f - 0.5f) * 2.f;
  };
  std::vector<uint16_t> hq(nq * HD), hk(nk * HD), hv(nk * HD), hdo(nq * HD);
  std::vector<float> hb((size_t)H * qk);
  for (auto& x : hq) x = toBfBits(rnd());
  for (auto& x : hk) x = toBfBits(rnd());
  for (auto& x : hv) x = toBfBits(rnd());
  for (auto& x : hdo) x = toBfBits(rnd());
  for (auto& x : hb) x = fromBfBits(toBfBits(rnd()));

  // Compute exact FP64 forward + backward on the quantized BF16 inputs
  const double scale = 1.0 / std::sqrt((double)D);
  std::vector<double> ro(nq * HD, 0.0), rdq(nq * HD, 0.0), rdk(nk * HD, 0.0), rdv(nk * HD, 0.0), rdb((size_t)H * qk, 0.0);
  std::vector<float> rDi(nq * H, 0.f);
  std::vector<double> sc(K), p(K), dp(K);
  for (int b = 0; b < B; ++b)
    for (int h = 0; h < H; ++h)
      for (int qi = 0; qi < Q; ++qi) {
        const size_t qr = ((size_t)b * Q + qi) * HD + h * D;
        double mx = -1e300;
        for (int ki = 0; ki < K; ++ki) {
          const size_t kr = ((size_t)b * K + ki) * HD + h * D;
          double dot = 0.0;
          for (int d = 0; d < D; ++d) dot += (double)fromBfBits(hq[qr + d]) * fromBfBits(hk[kr + d]);
          sc[ki] = dot * scale + (double)hb[((size_t)h * Q + qi) * K + ki];
          mx = std::max(mx, sc[ki]);
        }
        double sum = 0.0;
        for (int ki = 0; ki < K; ++ki) { p[ki] = std::exp(sc[ki] - mx); sum += p[ki]; }
        for (int ki = 0; ki < K; ++ki) p[ki] /= sum;
        double di = 0.0;
        for (int d = 0; d < D; ++d) {
          double acc = 0.0;
          for (int ki = 0; ki < K; ++ki) acc += p[ki] * (double)fromBfBits(hv[((size_t)b * K + ki) * HD + h * D + d]);
          ro[qr + d] = acc;
          di += acc * (double)fromBfBits(hdo[qr + d]);
        }
        rDi[((size_t)b * H + h) * Q + qi] = (float)di;
        for (int ki = 0; ki < K; ++ki) {
          const size_t kr = ((size_t)b * K + ki) * HD + h * D;
          double vdot = 0.0;
          for (int d = 0; d < D; ++d) {
            const double dov = (double)fromBfBits(hdo[qr + d]);
            vdot += dov * (double)fromBfBits(hv[kr + d]);
            rdv[kr + d] += p[ki] * dov;
          }
          const double ds = p[ki] * (vdot - di);
          rdb[((size_t)h * Q + qi) * K + ki] += ds;
          for (int d = 0; d < D; ++d) {
            rdq[qr + d] += ds * scale * (double)fromBfBits(hk[kr + d]);
            rdk[kr + d] += ds * scale * (double)fromBfBits(hq[qr + d]);
          }
        }
      }

  bf *q, *k, *v, *dO, *o; float *b0, *lse, *Di, *dq, *dk, *dv, *dnb;
  GK(cudaMalloc(&q, nq * HD * 2)); GK(cudaMalloc(&k, nk * HD * 2));
  GK(cudaMalloc(&v, nk * HD * 2)); GK(cudaMalloc(&dO, nq * HD * 2));
  GK(cudaMalloc(&o, nq * HD * 2)); GK(cudaMalloc(&b0, (size_t)H * qk * 4));
  GK(cudaMalloc(&lse, 2 * nq * H * 4)); GK(cudaMalloc(&Di, nq * H * 4));
  GK(cudaMalloc(&dq, nq * HD * 4)); GK(cudaMalloc(&dk, nk * HD * 4));
  GK(cudaMalloc(&dv, nk * HD * 4)); GK(cudaMalloc(&dnb, (size_t)H * qk * 4));
  GK(cudaMemcpy(q, hq.data(), nq * HD * 2, cudaMemcpyHostToDevice));
  GK(cudaMemcpy(k, hk.data(), nk * HD * 2, cudaMemcpyHostToDevice));
  GK(cudaMemcpy(v, hv.data(), nk * HD * 2, cudaMemcpyHostToDevice));
  GK(cudaMemcpy(dO, hdo.data(), nq * HD * 2, cudaMemcpyHostToDevice));
  GK(cudaMemcpy(b0, hb.data(), (size_t)H * qk * 4, cudaMemcpyHostToDevice));
  GK(cudaMemcpy(Di, rDi.data(), nq * H * 4, cudaMemcpyHostToDevice));

  Sdpa a; a.B = B; a.H = H; a.Q = Q; a.K = K; a.D = D; a.scale = (float)scale;
  a.bias[0] = Bias{b0, 0, (long long)qk, K, nullptr};

  flash::FLASH80_ENABLED = true;
  if (!flash::gridForwardBf(a, q, HD, k, HD, v, HD, o, HD, lse)) {
    std::fprintf(stderr, "fp64RefCheck: gridForwardBf declined\n");
    return 1;
  }
  const bool hitFwd = (flash::FLASH80_LAST_FWD == flash::F80_GRID_FWD);
  GK(cudaMemset(dq, 0, nq * HD * 4));
  GK(cudaMemset(dnb, 0, (size_t)H * qk * 4));
  Sdpa bw = a; bw.bias[0].grad = dnb;
  flash::backwardBf<32>(bw, q, HD, k, HD, v, HD, dO, HD, lse, Di, dq, HD, dk, HD, dv, HD, false, false);
  const bool hitWr2 = (flash::FLASH80_LAST_BWD == flash::F80_BWD_WR2_128);
  GK(cudaDeviceSynchronize());

  std::vector<uint16_t> go(nq * HD);
  std::vector<float> gdq(nq * HD), gdk(nk * HD), gdv(nk * HD), gdb((size_t)H * qk);
  GK(cudaMemcpy(go.data(), o, nq * HD * 2, cudaMemcpyDeviceToHost));
  GK(cudaMemcpy(gdq.data(), dq, nq * HD * 4, cudaMemcpyDeviceToHost));
  GK(cudaMemcpy(gdk.data(), dk, nk * HD * 4, cudaMemcpyDeviceToHost));
  GK(cudaMemcpy(gdv.data(), dv, nk * HD * 4, cudaMemcpyDeviceToHost));
  GK(cudaMemcpy(gdb.data(), dnb, (size_t)H * qk * 4, cudaMemcpyDeviceToHost));

  auto rrms64 = [](const std::vector<float>& g, const std::vector<double>& r) {
    double num = 0, den = 0;
    for (size_t i = 0; i < r.size(); ++i) {
      if (!std::isfinite(g[i])) return (double)INFINITY;
      const double d = double(g[i]) - r[i];
      num += d * d; den += r[i] * r[i];
    }
    return std::sqrt(num / std::max(den, 1e-30));
  };
  std::vector<float> gof(nq * HD);
  for (size_t i = 0; i < nq * HD; ++i) gof[i] = fromBfBits(go[i]);
  const double eo = rrms64(gof, ro), eq = rrms64(gdq, rdq), ek = rrms64(gdk, rdk), ev = rrms64(gdv, rdv), eb = rrms64(gdb, rdb);

  // Also test no-db SingleK_BC128 on the exact same inputs against FP64 ref
  GK(cudaMemset(dq, 0, nq * HD * 4));
  flash::backwardBf<32>(a, q, HD, k, HD, v, HD, dO, HD, lse, Di, dq, HD, dk, HD, dv, HD, false, false);
  const bool hitSgl = (flash::FLASH80_LAST_BWD == flash::F80_BWD_SGL_128);
  GK(cudaDeviceSynchronize());
  GK(cudaMemcpy(gdq.data(), dq, nq * HD * 4, cudaMemcpyDeviceToHost));
  GK(cudaMemcpy(gdk.data(), dk, nk * HD * 4, cudaMemcpyDeviceToHost));
  GK(cudaMemcpy(gdv.data(), dv, nk * HD * 4, cudaMemcpyDeviceToHost));
  const double eqS = rrms64(gdq, rdq), ekS = rrms64(gdk, rdk), evS = rrms64(gdv, rdv);

  const bool ok = hitFwd && hitWr2 && hitSgl &&
                  eo < 1e-2 && eq < 1e-2 && ek < 1e-2 && ev < 1e-2 && eb < 1e-2 &&
                  eqS < 1e-2 && ekS < 1e-2 && evS < 1e-2;
  std::printf("  fp64ref B=%d Q=%d K=%d (fwd=%d wr2=%d sgl=%d): o=%.2e wr2[dq=%.2e dk=%.2e dv=%.2e db=%.2e] sgl[dq=%.2e dk=%.2e dv=%.2e]  %s\n",
              B, Q, K, (int)hitFwd, (int)hitWr2, (int)hitSgl, eo, eq, ek, ev, eb, eqS, ekS, evS, ok ? "PASS" : "FAIL");
  for (void* p : {(void*)q, (void*)k, (void*)v, (void*)dO, (void*)o, (void*)b0, (void*)lse, (void*)Di, (void*)dq, (void*)dk, (void*)dv, (void*)dnb})
    GK(cudaFree(p));
  return ok ? 0 : 1;
}

static int captureSafetyCheck(bool expectHot) {
  Scratch scratch;
  cudaStream_t capStream = nullptr;
  GK(cudaStreamCreateWithFlags(&capStream, cudaStreamNonBlocking));
  cudaStream_t saved = STREAM;
  STREAM = capStream;
  constexpr int B = 4, H = 4, Q = 64, K = 64, D = 32, HD = H * D;
  const size_t n = (size_t)B * Q * HD, bsz = (size_t)H * Q * K;
  bf *q = bfZeros(n), *k = bfZeros(n), *v = bfZeros(n), *o = bfZeros(n), *dO = bfZeros(n);
  float *b0 = ARENA.zeros(bsz), *lse = ARENA.zeros(2 * B * H * Q), *Di = ARENA.zeros(B * H * Q);
  float *dq = ARENA.zeros(n), *dk = ARENA.zeros(n), *dv = ARENA.zeros(n), *dnb = ARENA.zeros(bsz);
  Sdpa a; a.B = B; a.H = H; a.Q = Q; a.K = K; a.D = D; a.scale = 1.f / sqrtf((float)D);
  a.bias[0] = Bias{b0, 0, (long long)Q * K, K, dnb};

  if (!expectHot) {
    // Prime baseline gridFwdBf/bwdBf attributes eagerly while FLASH80 per-device caches remain cold.
    flash::FLASH80_ENABLED = false;
    if (!flash::gridForwardBf(a, q, HD, k, HD, v, HD, o, HD, lse)) return 1;
    flash::backwardBf<32>(a, q, HD, k, HD, v, HD, dO, HD, lse, Di, dq, HD, dk, HD, dv, HD, false, false);
    GK(cudaStreamSynchronize(capStream));
  }

  cudaGraph_t g = nullptr;
  cudaGraphExec_t exec = nullptr;
  flash::FLASH80_ENABLED = true;
  flash::FLASH80_LAST_FWD = flash::F80_NONE;
  flash::FLASH80_LAST_BWD = flash::F80_NONE;
  GK(cudaStreamBeginCapture(capStream, cudaStreamCaptureModeGlobal));
  const bool okFwd = flash::gridForwardBf(a, q, HD, k, HD, v, HD, o, HD, lse);
  flash::backwardBf<32>(a, q, HD, k, HD, v, HD, dO, HD, lse, Di, dq, HD, dk, HD, dv, HD, false, false);
  GK(cudaStreamEndCapture(capStream, &g));
  const bool pathOk = expectHot
      ? (flash::FLASH80_LAST_FWD == flash::F80_GRID_FWD && flash::FLASH80_LAST_BWD != flash::F80_NONE)
      : (flash::FLASH80_LAST_FWD == flash::F80_NONE && flash::FLASH80_LAST_BWD == flash::F80_NONE);
  GK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
  GK(cudaGraphLaunch(exec, capStream));
  GK(cudaStreamSynchronize(capStream));
  GK(cudaGetLastError());
  GK(cudaGraphExecDestroy(exec));
  GK(cudaGraphDestroy(g));
  STREAM = saved;
  GK(cudaStreamDestroy(capStream));
  const bool ok = okFwd && pathOk;
  std::printf("  capture %-4s (gridForwardBf + backwardBf): pathOk=%d  %s\n",
              expectHot ? "warm" : "cold", (int)pathOk, ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}

#endif  // LF_GRAD_FLASH80

int main() {
#if !LF_GRAD_FLASH80
  std::printf("test_flash80: LF_GRAD_FLASH80=0: SKIP\nPASS\n");
  return 0;
#else
  // Verify dispatch limits without allocating a multi-gigabyte bias.
  static_assert(flash::flash80BiasOffsetsFit(32768, 65536));
  static_assert(!flash::flash80BiasOffsetsFit(32769, 65536));
  static_assert(flash::flash80BiasOffsetsFit(65, (INT_MAX - 127) / 127));
  static_assert(!flash::flash80BiasOffsetsFit(65, (INT_MAX - 127) / 127 + 1));
  static_assert(!flash::flash80BiasOffsetsFit(1, 1LL << 32));
  static_assert(flash::flash80BiasOffsetsFit(65536, 0));
  init();
  if (!deviceSupportsFlash80()) {
    std::printf("test_flash80: device or binary is not Ampere sm_8x: SKIP\nPASS\n");
    return 0;
  }
  curandGenerator_t gen;
  curandCreateGenerator(&gen, CURAND_RNG_PSEUDO_DEFAULT);
  curandSetPseudoRandomGeneratorSeed(gen, 19);
  int fails = 0;
  fails += captureSafetyCheck(false);   // cold FLASH80 cache -> capture guard falls back without cudaFuncSetAttribute
  fails += rangeChecks();
  fails += gridFwdChecks(gen);
  fails += bc128BwdChecks(gen);
  fails += fp64RefCheck();
  fails += captureSafetyCheck(true);    // warm FLASH80 cache -> captures FLASH80 kernels directly into graph
  curandDestroyGenerator(gen);
  std::printf(fails ? "FAIL\n" : "PASS\n");
  return fails ? 1 : 0;
#endif
}
