// The AF3 lineage's diffusion transformer for training (cpu/af3/diffusion/diffusion.js's diffusionTransformer;
// af3/src/diffusion.cuh's diffusionTransformer<float> is what the forward is held to):
//
//   per block:  x = AdaLN(act, cond); attention over tokens (q has a bias; an optional q/k LayerNorm) biased by the
//               pair logits and the token mask, gated, projected and AdaLN-zero gated on cond;
//               act += that; then a SwiGLU transition (Boltz-2: times an up-gate) on AdaLN(act or the block input),
//               AdaLN-zero gated, added. rf3 (noResidual): the transition reads the block's INPUT.
//   pair logits: LN(pairCond; scale only) once, then a projection per super-block to its blocks' heads
//
// AdaLN, AlphaFold 3's: sigmoid(LN(cond; scale) Ws + bs) * LN(x) + LN(cond; scale) Wb  (eps 1e-5)
//        chai-1's:      (cond Ws + 1) * LN(x; eps 0.1) + cond Wb, and its gating query zero, undone by 2x the output
#pragma once
#include "af3.cuh"

namespace grad {
namespace af3 {

// ---- packed projections on one input (2..4 Linears side by side, real or bf16) and atomic-free warp LayerNorms
struct LinPack { const real* w[4]; real* g[4]; bool trans[4]; int off[5]; int n; };
inline LinPack linPack(std::initializer_list<const Linear*> L) {
  LinPack p{};
  for (const Linear* l : L) {
    const int r = p.n++;
    p.w[r] = l->w.w; p.g[r] = l->w.g; p.trans[r] = l->trans; p.off[r + 1] = p.off[r] + l->N;
  }
  return p;
}
inline bool anyGrad(const LinPack& p) {
  for (int r = 0; r < p.n; ++r) if (p.g[r]) return true;
  return false;
}
template <class W>
__global__ void packDiffLinK(LinPack p, W* out, const real* dW, int K, bool back) {
  const int Nt = p.off[p.n];
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)K * Nt) return;
  const int col = (int)(i % Nt), k = (int)(i / Nt);
  int r = 0;
  while (col >= p.off[r + 1]) ++r;
  const int j = col - p.off[r], N = p.off[r + 1] - p.off[r];
  const size_t at = p.trans[r] ? (size_t)j * K + k : (size_t)k * N + j;
  if (back) { if (p.g[r]) p.g[r][at] += dW[i]; }
  else str(out + i, p.w[r][at]);
}
inline real* packWeightsR(const LinPack& p, int K) {
  const size_t n = (size_t)K * p.off[p.n];
  real* W = ARENA.get(n);
  packDiffLinK<<<blocks(n), 256, 0, STREAM>>>(p, W, nullptr, K, false);
  return W;
}
#ifndef GRAD_F64
inline bf* packWeightsBf(const LinPack& p, int K) {
  const size_t n = (size_t)K * p.off[p.n];
  bf* W = bfGet(n);
  packDiffLinK<<<blocks(n), 256, 0, STREAM>>>(p, W, nullptr, K, false);
  return W;
}
#endif
inline void unpackGrads(const LinPack& p, const real* dW, int K) {
  const size_t n = (size_t)K * p.off[p.n];
  packDiffLinK<real><<<blocks(n), 256, 0, STREAM>>>(p, nullptr, dW, K, true);
}
inline bool diffBfOk(int C, int Cc, int D, int I) {
#ifdef GRAD_F64
  (void)C; (void)Cc; (void)D; (void)I;
  return false;
#else
  return BF16 && C % 8 == 0 && Cc % 8 == 0 && D % 8 == 0 && I % 8 == 0;
#endif
}

// affine-free LayerNorm (AdaLN's xNorm, and the shared condHat of DiffTransformer's cNorms)
template <class Y, class X>
__global__ void xNormFwdK(const X* __restrict__ x, Y* __restrict__ y, real* __restrict__ rstd, size_t rows, int C, real eps) {
  const size_t r = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (r >= rows) return;
  const X* xr = x + r * C;
  real s = 0;
  for (int c = lane; c < C; c += 32) s += ldr(xr + c);
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const real mu = s / C;
  real v = 0;
  for (int c = lane; c < C; c += 32) { const real d = ldr(xr + c) - mu; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  const real rs = rsqrt(v / C + eps);
  for (int c = lane; c < C; c += 32) str(y + r * C + c, (ldr(xr + c) - mu) * rs);
  if (lane == 0) rstd[r] = rs;
}
template <class XN, class DY, class DX>
__global__ void xNormBwdK(const XN* __restrict__ xn, const real* __restrict__ rstd, const DY* __restrict__ dy,
                          DX* __restrict__ dx, size_t rows, int C, bool accumulate) {
  const int warps = blockDim.x / 32, lane = threadIdx.x & 31;
  for (size_t r = (size_t)blockIdx.x * warps + threadIdx.x / 32; r < rows; r += (size_t)gridDim.x * warps) {
    const XN* xh = xn + r * C;
    const DY* dr = dy + r * C;
    DX* o = dx + r * C;
    const real rs = rstd[r];
    real s1 = 0, s2 = 0;
    for (int c = lane; c < C; c += 32) {
      const real x = ldr(xh + c), d = ldr(dr + c);
      s1 += d; s2 += d * x;
    }
    for (int m = 16; m; m >>= 1) { s1 += __shfl_xor_sync(~0u, s1, m); s2 += __shfl_xor_sync(~0u, s2, m); }
    s1 /= C; s2 /= C;
    for (int c = lane; c < C; c += 32) {
      const real v = rs * (ldr(dr + c) - s1 - ldr(xh + c) * s2);
      str(o + c, accumulate ? ldr(o + c) + v : v);
    }
  }
}

// in-place strided LayerNorm (q/k LayerNorm on packed qkvg) and atomic-free warp-reduced LayerNorm backward (covering
// C = 768, Cp = 16 and strided q/k columns without lnBwdK's per-element shared-memory atomics)
template <class T>
__global__ void lnFwdInPlaceK(T* __restrict__ y, const real* __restrict__ g, const real* __restrict__ b,
                              T* __restrict__ xc, real* __restrict__ rstd, size_t rows, int C, int ld, real eps) {
  const size_t r = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (r >= rows) return;
  T* yr = y + r * ld;
  real s = 0;
  for (int c = lane; c < C; c += 32) s += ldr(yr + c);
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const real mu = s / C;
  real v = 0;
  for (int c = lane; c < C; c += 32) { const real d = ldr(yr + c) - mu; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  const real rs = rsqrt(v / C + eps);
  for (int c = lane; c < C; c += 32) {
    const real d = ldr(yr + c) - mu;
    str(xc + r * C + c, d);
    str(yr + c, d * rs * (g ? g[c] : (real)1) + (b ? b[c] : (real)0));
  }
  if (lane == 0) rstd[r] = rs;
}
template <class X, class DY, class DX>
__global__ void lnBwdWarpK(const X* __restrict__ x, const DY* dy, const real* __restrict__ g,
                           const real* __restrict__ mean, const real* __restrict__ rstd, DX* dx,
                           real* __restrict__ dg, real* __restrict__ db, size_t rows, int C, int ldDy, int ldDx,
                           bool accumulate, unsigned long long* fg = nullptr, unsigned long long* fb = nullptr) {
  extern __shared__ real sh[];   // [8][C] per active weight gradient (dg, db): each warp owns its slice, no atomics
  const int warps = blockDim.x / 32, warp = threadIdx.x / 32, lane = threadIdx.x & 31;
  const int slots = warps == 1 ? 0 : (dg != nullptr) + (db != nullptr);
  for (int i = threadIdx.x; i < warps * slots * C; i += blockDim.x) sh[i] = 0;
  if (slots) __syncthreads();
  real* shG = slots && dg ? sh + warp * C : nullptr;
  real* shB = slots && db ? sh + (dg ? warps + warp : warp) * C : nullptr;
  for (size_t r = (size_t)blockIdx.x * warps + warp; r < rows; r += (size_t)gridDim.x * warps) {
    const X* xr = x + r * C;
    const DY* dr = dy + r * ldDy;
    DX* o = dx + r * ldDx;
    const real mu = mean ? mean[r] : (real)0, rs = rstd[r];
    real s1 = 0, s2 = 0;
    for (int c = lane; c < C; c += 32) {
      const real xh = (ldr(xr + c) - mu) * rs, d = ldr(dr + c), dh = d * (g ? g[c] : (real)1);
      s1 += dh; s2 += dh * xh;
      if (shG) shG[c] += d * xh;
      else if (dg) addFx(dg + c, fg ? fg + c : nullptr, d * xh);
      if (shB) shB[c] += d;
      else if (db) addFx(db + c, fb ? fb + c : nullptr, d);
    }
    for (int m = 16; m; m >>= 1) { s1 += __shfl_xor_sync(~0u, s1, m); s2 += __shfl_xor_sync(~0u, s2, m); }
    s1 /= C; s2 /= C;
    for (int c = lane; c < C; c += 32) {
      const real xh = (ldr(xr + c) - mu) * rs, d = ldr(dr + c);
      const real v = rs * (d * (g ? g[c] : (real)1) - s1 - xh * s2);
      str(o + c, accumulate ? ldr(o + c) + v : v);
    }
  }
  if (!slots) return;
  __syncthreads();
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    if (dg) {
      real a = 0;
      for (int w = 0; w < warps; ++w) a += sh[w * C + c];
      addFx(&dg[c], fg ? fg + c : nullptr, a);
    }
    if (db) {
      const int base = dg ? warps * C : 0;
      real b = 0;
      for (int w = 0; w < warps; ++w) b += sh[base + w * C + c];
      addFx(&db[c], fb ? fb + c : nullptr, b);
    }
  }
}
template <class DY, class DX>
inline void diffLnBackward(LayerNorm& ln, const LnSave& s, const DY* dy, DX* dx, size_t rows, bool accumulate,
                           int ldDy = 0, int ldDx = 0) {
  const int C = ln.C;
  if (!ldDy) ldDy = C;
  if (!ldDx) ldDx = C;
  const bool regOk = C % 32 == 0 && (C <= 256 || C == 320 || C == 384 || C == 448);
  if (ldDy == C && ldDx == C && regOk && (s.mean || s.xb) && (const void*)dy != (const void*)dx) {
    lnBackward(ln, s, dy, dx, rows, accumulate);
    return;
  }
  const int slots = (ln.g.g != nullptr) + (ln.b.g != nullptr);
  // Packed Q/K gradients are in place with a stride of 2*C or 4*C and a centered input.
  // Keep those strides at every width. A lone warp can accumulate directly without staging partials.
  const size_t perWarp = (size_t)slots * C * sizeof(real);
  int warps = 8;
  while (warps > 1 && warps * perWarp > 48 * 1024) warps /= 2;
  const size_t shBytes = warps == 1 ? 0 : warps * perWarp;
  const unsigned gr = (unsigned)std::min<size_t>(blocks(rows, warps), 1024);
  const FixedSum fg(ln.g.g, C), fb(ln.b.g, C);
#ifndef GRAD_F64
  if (s.xb) {
    lnBwdWarpK<<<gr, 32 * warps, shBytes, STREAM>>>(static_cast<const bf*>(s.xb), dy, ln.g.w, nullptr, s.rstd, dx, ln.g.g,
                                             ln.b.g, rows, C, ldDy, ldDx, accumulate, fg.fx(), fb.fx());
    fg.finish(); fb.finish();
    return;
  }
#endif
  lnBwdWarpK<<<gr, 32 * warps, shBytes, STREAM>>>(s.x, dy, ln.g.w, s.mean, s.rstd, dx, ln.g.g, ln.b.g, rows, C, ldDy, ldDx,
                                           accumulate, fg.fx(), fb.fx());
  fg.finish(); fb.finish();
}

// shared condHat = LN_plain(cond) scaled by each AdaLN's cNorm.g; backward sums dcondHat and takes one xNormBwdK
template <class Y, class X>
__global__ void scaleColsK(const X* __restrict__ x, const real* __restrict__ g, Y* __restrict__ y, size_t rows, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * C) str(y + t, ldr(x + t) * g[t % C]);
}
template <class DCN, class CH>
__global__ void cScaleBwdK(const DCN* __restrict__ dcn, const CH* __restrict__ ch, const real* __restrict__ g,
                           real* __restrict__ dch, real* __restrict__ dg, size_t rows, int Cc,
                           unsigned long long* fg = nullptr) {
  __shared__ real part[8][33];
  const int c = blockIdx.x * 32 + threadIdx.x;
  const real gv = c < Cc ? g[c] : (real)0;
  real s = 0;
  if (c < Cc) {
    for (size_t r = (size_t)blockIdx.y * 8 + threadIdx.y; r < rows; r += (size_t)gridDim.y * 8) {
      const size_t i = r * Cc + c;
      const real d = ldr(dcn + i);
      dch[i] += d * gv;
      s += d * ldr(ch + i);
    }
  }
  if (!dg) return;
  part[threadIdx.y][threadIdx.x] = s;
  __syncthreads();
  if (threadIdx.y == 0 && c < Cc) {
    for (int y = 1; y < 8; ++y) s += part[y][threadIdx.x];
    addFx(&dg[c], fg ? fg + c : nullptr, s);
  }
}
template <class DCN, class CH>
inline void cScaleBackward(const DCN* dcn, const CH* ch, LayerNorm& cNorm, real* dch, size_t rows) {
  const int Cc = cNorm.C;
  const unsigned xb = (Cc + 31) / 32;
  dim3 b(32, 8), gr(xb, (unsigned)std::min<size_t>((rows + 7) / 8, std::max(1u, 512 / xb)));
  const FixedSum fg(cNorm.g.g, Cc);
  cScaleBwdK<<<gr, b, 0, STREAM>>>(dcn, ch, cNorm.g.w, dch, cNorm.g.g, rows, Cc, fg.fx());
  fg.finish();
}

// ---- AdaLN and AdaLN-zero
struct AdaLn {
  LayerNorm xNorm;         // no affine
  LayerNorm cNorm;         // scale only (AlphaFold 3); unused for chai
  Linear scale, shift;     // [Cc, C]: scale with a bias (none for chai), shift without
  int C = 0, Cc = 0;
  bool chai = false;
};
struct AdaSave { LnSave lc; real *xn = nullptr, *rstd = nullptr, *cn = nullptr, *ss = nullptr; size_t rows = 0; };

// fused xNorm(x) + AdaLN combine from packed ss = [sig_raw | sh] [perRows, 2 C]
template <class Y, class X, class SS>
__global__ void adaXNormFwdK(const X* __restrict__ x, const SS* __restrict__ ss, const real* __restrict__ sb,
                             Y* __restrict__ xn, real* __restrict__ rstd, Y* __restrict__ out, size_t rows,
                             size_t perRows, int C, real eps, real plus, bool raw) {
  const size_t r = (size_t)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  const int lane = threadIdx.x & 31;
  if (r >= rows) return;
  const X* xr = x + r * C;
  real s = 0;
  for (int c = lane; c < C; c += 32) s += ldr(xr + c);
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const real mu = s / C;
  real v = 0;
  for (int c = lane; c < C; c += 32) { const real d = ldr(xr + c) - mu; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  const real rs = rsqrt(v / C + eps);
  const SS* sr = ss + (r % perRows) * 2 * C;
  for (int c = lane; c < C; c += 32) {
    const real xh = (ldr(xr + c) - mu) * rs;
    str(xn + r * C + c, xh);
    const real pre = ldr(sr + c) + (sb ? sb[c] : (real)0);
    const real sc = raw ? pre + plus : (real)1 / ((real)1 + exp(-pre));
    str(out + r * C + c, sc * xh + ldr(sr + C + c));
  }
  if (lane == 0) rstd[r] = rs;
}
// 0-GEMM rebuild of AdaLN's output from saved xn and packed ss [rows, 2 C] (DiffRun::keep)
template <class Y, class XN, class SS>
__global__ void adaRebuildK(const XN* __restrict__ xn, const SS* __restrict__ ss, const real* __restrict__ sb,
                            Y* __restrict__ out, size_t rows, int C, real plus, bool raw) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  const size_t r = t / C; const int c = (int)(t % C);
  const real pre = ldr(ss + r * 2 * C + c) + (sb ? sb[c] : (real)0);
  const real sc = raw ? pre + plus : (real)1 / ((real)1 + exp(-pre));
  str(out + t, sc * ldr(xn + t) + ldr(ss + r * 2 * C + C + c));
}
// fused adaBwd + xNormBwd: writes dss = [dpre | dout] [rows, 2 C] and writes/adds dx [rows, C] in one warp-per-row pass
template <class XN, class SS, class DY, class DSS, class DX>
__global__ void adaXNormBwdK(const DY* __restrict__ dout, const XN* __restrict__ xn, const SS* __restrict__ ss,
                             const real* __restrict__ sb, const real* __restrict__ rstd, DSS* __restrict__ dss,
                             DX* __restrict__ dx, size_t rows, int C, real plus, bool raw, bool accumulate) {
  const int warps = blockDim.x / 32, lane = threadIdx.x & 31;
  for (size_t r = (size_t)blockIdx.x * warps + threadIdx.x / 32; r < rows; r += (size_t)gridDim.x * warps) {
    const DY* dr = dout + r * C;
    const XN* xh = xn + r * C;
    const SS* sr = ss + r * 2 * C;
    DSS* ds = dss + r * 2 * C;
    DX* o = dx + r * C;
    const real rs = rstd[r];
    real s1 = 0, s2 = 0;
    for (int c = lane; c < C; c += 32) {
      const real p = ldr(sr + c) + (sb ? sb[c] : (real)0), x = ldr(xh + c), dy = ldr(dr + c);
      real s, dsig;
      if (raw) { s = p + plus; dsig = 1; } else { s = (real)1 / ((real)1 + exp(-p)); dsig = s * ((real)1 - s); }
      str(ds + c, dy * x * dsig);
      str(ds + C + c, dy);
      const real dh = dy * s;
      s1 += dh; s2 += dh * x;
    }
    for (int m = 16; m; m >>= 1) { s1 += __shfl_xor_sync(~0u, s1, m); s2 += __shfl_xor_sync(~0u, s2, m); }
    s1 /= C; s2 /= C;
    for (int c = lane; c < C; c += 32) {
      const real p = ldr(sr + c) + (sb ? sb[c] : (real)0), dy = ldr(dr + c);
      const real s = raw ? p + plus : (real)1 / ((real)1 + exp(-p));
      const real v = rs * (dy * s - s1 - ldr(xh + c) * s2);
      str(o + c, accumulate ? ldr(o + c) + v : v);
    }
  }
}

inline AdaSave adaForward(const AdaLn& a, const real* x, const real* cond, real* out, size_t rows) {
  AdaSave s{}; s.rows = rows;
  if (a.chai) s.cn = const_cast<real*>(cond);
  else { s.cn = ARENA.get(rows * a.Cc); s.lc = lnForward(a.cNorm, cond, s.cn, rows); }
  s.ss = ARENA.get(rows * 2 * a.C);
  {
    Scratch sc;
    const LinPack pk = linPack({&a.scale, &a.shift});
    mm(s.cn, packWeightsR(pk, a.Cc), s.ss, (int)rows, a.Cc, 2 * a.C);
  }
  s.xn = ARENA.get(rows * a.C); s.rstd = ARENA.get(rows);
  adaXNormFwdK<<<blocks(rows, 8), 256, 0, STREAM>>>(x, s.ss, a.scale.hasBias ? a.scale.b.w : nullptr, s.xn, s.rstd, out,
                                                    rows, rows, a.C, a.xNorm.eps, (real)1, a.chai);
  return s;
}
// dout -> dx (added), dcond (added)
inline void adaBackward(AdaLn& a, const AdaSave& s, const real* dout, real* dx, real* dcond, bool accDx = true) {
  Scratch scratch;
  const size_t rows = s.rows;
  real* dss = ARENA.get(rows * 2 * a.C);
  adaXNormBwdK<<<(unsigned)std::min<size_t>(blocks(rows, 8), 1024), 256, 0, STREAM>>>(
      dout, s.xn, s.ss, a.scale.hasBias ? a.scale.b.w : nullptr, s.rstd, dss, dx, rows, a.C, (real)1, a.chai, accDx);
  if (a.scale.hasBias) colSum(a.scale.b.g, dss, rows, a.C, 2 * a.C);
  const LinPack pk = linPack({&a.scale, &a.shift});
  if (anyGrad(pk)) {
    real* dW = ARENA.get((size_t)a.Cc * 2 * a.C);
    mmAT(s.cn, dss, dW, (int)rows, a.Cc, 2 * a.C, 0.f);
    unpackGrads(pk, dW, a.Cc);
  }
  if (a.chai) {
    mmBT(dss, packWeightsR(pk, a.Cc), dcond, (int)rows, a.Cc, 2 * a.C, 1.f);
  } else {
    real* dcn = ARENA.get(rows * a.Cc);
    mmBT(dss, packWeightsR(pk, a.Cc), dcn, (int)rows, a.Cc, 2 * a.C);
    diffLnBackward(a.cNorm, s.lc, dcn, dcond, rows, true);
  }
}

// AdaLN-zero: out (+)= (y W2) * sigmoid(cond Wz + bz) * mult
struct AdaZero {
  Linear proj, gate;       // proj [In, C] (Transition2 / ffwTransition2), gate [Cc, C] with its bias
  real mult = 1;
  bool identity = false;   // chai-1's atom blocks: no Transition2 (In == C), the input as it is
};
struct AzSave { const real* y; const real* cond; real *p, *g; size_t rows; size_t perRows = 0; int ldG = 0, offG = 0; };

template <class T>
__global__ void bias2SigK(T* __restrict__ zg, const real* __restrict__ b1, const real* __restrict__ b2, size_t rows, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * 2 * C) return;
  const int col = (int)(t % (2 * C));
  const real b = col < C ? (b1 ? b1[col] : (real)0) : (b2 ? b2[col - C] : (real)0);
  const real x = ldr(zg + t) + b;
  str(zg + t, (real)1 / ((real)1 + exp(-x)));
}
template <class P, class G>
__global__ void azAddK(const real* __restrict__ base, P* __restrict__ p, const G* __restrict__ g,
                       real* __restrict__ out, size_t rows, size_t perRows, int C, int ldG, int offG, real mult) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  const size_t r = t / C; const int c = (int)(t % C);
  real pv = ldr(p + t);
  if (mult != (real)1) {
    pv *= mult;
    str(p + t, pv);
    if constexpr (sizeof(P) == 2) { pv = ldr(p + t); }
  }
  const real gv = ldr(g + (r % perRows) * ldG + offG + c);
  out[t] = base[t] + pv * gv;
}
template <class P, class G, class DP, class DG>
__global__ void azGateBwdK(const real* __restrict__ dout, const P* __restrict__ p, const G* __restrict__ g,
                           DP* __restrict__ dp, DG* __restrict__ dg, size_t rows, int C, int ldG, int offG, real mult) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  const size_t r = t / C; const int c = (int)(t % C);
  const real dy = dout[t], pv = ldr(p + t), gv = ldr(g + r * ldG + offG + c);
  str(dp + t, dy * gv * mult);
  str(dg + r * ldG + offG + c, dy * pv * gv * ((real)1 - gv));
}

inline AzSave azForward(const AdaZero& z, const real* y, const real* cond, real* out, size_t rows) {
  const int C = z.proj.N;
  AzSave s{y, cond, ARENA.get(rows * C), ARENA.get(rows * C), rows, rows, C, 0};
  if (z.identity) GK(cudaMemcpyAsync(s.p, y, rows * C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  else z.proj.forward(y, s.p, rows);
  z.gate.forward(cond, s.g, rows);
  sigmoidK<<<blocks(rows * C), 256, 0, STREAM>>>(s.g, rows * C);
  azAddK<<<blocks(rows * C), 256, 0, STREAM>>>(out, s.p, s.g, out, rows, rows, C, C, 0, z.mult);
  return s;
}
inline void azBackward(AdaZero& z, const AzSave& s, const real* dout, real* dy, real* dcond) {
  Scratch scratch;
  const size_t rows = s.rows; const int C = z.proj.N;
  real *dp = ARENA.get(rows * C), *dg = ARENA.get(rows * C);
  azGateBwdK<<<blocks(rows * C), 256, 0, STREAM>>>(dout, s.p, s.g, dp, dg, rows, C, C, 0, z.mult);
  z.gate.backward(s.cond, dg, dcond, rows, true);
  if (z.identity) GK(cudaMemcpyAsync(dy, dp, rows * C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  else z.proj.backward(s.y, dp, dy, rows);
}

// ---- the conditioning half of AdaLN and AdaLN-zero, once for every sample that shares the conditioning (a diffusion
// batch's atom stacks): packed [scale | shift] and packed [z1.gate | z2.gate]
struct AdaPre { LnSave lc; real *cn = nullptr, *ss = nullptr; size_t rows = 0; };
inline AdaPre adaPre(const AdaLn& a, const real* cond, size_t rows) {
  AdaPre p; p.rows = rows;
  if (a.chai) p.cn = const_cast<real*>(cond);
  else { p.cn = ARENA.get(rows * a.Cc); p.lc = lnForward(a.cNorm, cond, p.cn, rows); }
  p.ss = ARENA.get(rows * 2 * a.C);
  Scratch sc;
  const LinPack pk = linPack({&a.scale, &a.shift});
#ifndef GRAD_F64
  if (BF16 && a.Cc % 8 == 0 && a.C % 8 == 0) {
    mmBf(toBf(p.cn, rows * a.Cc), packWeightsBf(pk, a.Cc), p.ss, (int)rows, a.Cc, 2 * a.C);
    return p;
  }
#endif
  mm(p.cn, packWeightsR(pk, a.Cc), p.ss, (int)rows, a.Cc, 2 * a.C);
  return p;
}
inline AdaSave adaForward(const AdaLn& a, const real* x, const AdaPre& p, real* out, int S = 1) {
  AdaSave s{}; s.rows = p.rows * S;
  s.cn = p.cn; s.ss = p.ss; s.lc = p.lc;
  s.xn = ARENA.get(s.rows * a.C); s.rstd = ARENA.get(s.rows);
  adaXNormFwdK<<<blocks(s.rows, 8), 256, 0, STREAM>>>(x, p.ss, a.scale.hasBias ? a.scale.b.w : nullptr, s.xn, s.rstd,
                                                      out, s.rows, p.rows, a.C, a.xNorm.eps, (real)1, a.chai);
  return s;
}
// over S samples stacked on one conditioning [perRows, 2 C]: each element's S terms summed in sample order
template <class XN, class DY, class DXN>
__global__ void adaBwdAcc2K(const DY* __restrict__ dout, const XN* __restrict__ xn, const real* __restrict__ ss,
                            const real* __restrict__ sb, real* __restrict__ dss, DXN* __restrict__ dxn,
                            size_t perRows, int C, int S, real plus, bool raw) {
  const size_t u = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (u >= perRows * C) return;
  const size_t ur = u / C; const int c = (int)(u % C);
  const real pre = ss[ur * 2 * C + c] + (sb ? sb[c] : (real)0);
  real s, ds;
  if (raw) { s = pre + plus; ds = 1; } else { s = (real)1 / ((real)1 + exp(-pre)); ds = s * ((real)1 - s); }
  real gs = dss[ur * 2 * C + c], gh = dss[ur * 2 * C + C + c];
  for (int k = 0; k < S; ++k) {
    const size_t t = (size_t)k * perRows * C + u;
    const real dy = ldr(dout + t);
    gs += dy * ldr(xn + t) * ds;
    gh += dy;
    str(dxn + t, dy * s);
  }
  dss[ur * 2 * C + c] = gs;
  dss[ur * 2 * C + C + c] = gh;
}
inline void adaBackwardAcc(AdaLn& a, const AdaSave& s, const real* dout, real* dx, real* dss, int S = 1, bool accDx = true) {
  Scratch scratch;
  real* dxn = ARENA.get(s.rows * a.C);
  const size_t perRows = s.rows / S;
  adaBwdAcc2K<<<blocks(perRows * a.C), 256, 0, STREAM>>>(dout, s.xn, s.ss, a.scale.hasBias ? a.scale.b.w : nullptr,
                                                         dss, dxn, perRows, a.C, S, (real)1, a.chai);
  xNormBwdK<<<(unsigned)std::min<size_t>(blocks(s.rows, 8), 1024), 256, 0, STREAM>>>(s.xn, s.rstd, dxn, dx, s.rows, a.C, accDx);
}
inline void adaPreBackward(AdaLn& a, const AdaPre& p, const real* dss, real* dcond) {
  Scratch scratch;
  if (a.scale.hasBias) colSum(a.scale.b.g, dss, p.rows, a.C, 2 * a.C);
  const LinPack pk = linPack({&a.scale, &a.shift});
#ifndef GRAD_F64
  if (BF16 && a.Cc % 8 == 0 && a.C % 8 == 0) {
    const bf* dssB = toBf(dss, p.rows * 2 * a.C);
    if (anyGrad(pk)) {
      real* dW = ARENA.get((size_t)a.Cc * 2 * a.C);
      mmATBf(toBf(p.cn, p.rows * a.Cc), dssB, dW, (int)p.rows, a.Cc, 2 * a.C, 0.f);
      unpackGrads(pk, dW, a.Cc);
    }
    if (a.chai) {
      mmBTBf(dssB, packWeightsBf(pk, a.Cc), dcond, (int)p.rows, a.Cc, 2 * a.C, 1.f);
    } else {
      bf* dcn = bfGet(p.rows * a.Cc);
      mmBTBf(dssB, packWeightsBf(pk, a.Cc), dcn, (int)p.rows, a.Cc, 2 * a.C);
      diffLnBackward(a.cNorm, p.lc, dcn, dcond, p.rows, true);
    }
    return;
  }
#endif
  if (anyGrad(pk)) {
    real* dW = ARENA.get((size_t)a.Cc * 2 * a.C);
    mmAT(p.cn, dss, dW, (int)p.rows, a.Cc, 2 * a.C, 0.f);
    unpackGrads(pk, dW, a.Cc);
  }
  if (a.chai) {
    mmBT(dss, packWeightsR(pk, a.Cc), dcond, (int)p.rows, a.Cc, 2 * a.C, 1.f);
  } else {
    real* dcn = ARENA.get(p.rows * a.Cc);
    mmBT(dss, packWeightsR(pk, a.Cc), dcn, (int)p.rows, a.Cc, 2 * a.C);
    diffLnBackward(a.cNorm, p.lc, dcn, dcond, p.rows, true);
  }
}

// both zero gates packed: [sigmoid(cond Wz1 + bz1) | sigmoid(cond Wz2 + bz2)] [rows, 2 C]
inline real* azPre(const AdaZero& z, const real* cond, size_t rows) {
  real* g = ARENA.get(rows * z.proj.N);
  z.gate.forward(cond, g, rows);
  sigmoidK<<<blocks(rows * z.proj.N), 256, 0, STREAM>>>(g, rows * z.proj.N);
  return g;
}
inline real* azPre2(const AdaZero& z1, const AdaZero& z2, const real* cond, size_t rows) {
  const int Cc = z1.gate.K, C = z1.proj.N;
  real* zg = ARENA.get(rows * 2 * C);
  {
    Scratch sc;
    const LinPack pk = linPack({&z1.gate, &z2.gate});
#ifndef GRAD_F64
    if (BF16 && Cc % 8 == 0 && C % 8 == 0) mmBf(toBf(cond, rows * Cc), packWeightsBf(pk, Cc), zg, (int)rows, Cc, 2 * C);
    else
#endif
    mm(cond, packWeightsR(pk, Cc), zg, (int)rows, Cc, 2 * C);
  }
  bias2SigK<<<blocks(rows * 2 * C), 256, 0, STREAM>>>(zg, z1.gate.hasBias ? z1.gate.b.w : nullptr,
                                                      z2.gate.hasBias ? z2.gate.b.w : nullptr, rows, C);
  return zg;
}
inline void azPre2Backward(AdaZero& z1, AdaZero& z2, const real* cond, const real* dzg, size_t rows, real* dcond) {
  Scratch scratch;
  const int Cc = z1.gate.K, C = z1.proj.N;
  if (z1.gate.hasBias) colSum(z1.gate.b.g, dzg, rows, C, 2 * C);
  if (z2.gate.hasBias) colSum(z2.gate.b.g, dzg + C, rows, C, 2 * C);
  const LinPack pk = linPack({&z1.gate, &z2.gate});
#ifndef GRAD_F64
  if (BF16 && Cc % 8 == 0 && C % 8 == 0) {
    const bf* dzb = toBf(dzg, rows * 2 * C);
    if (anyGrad(pk)) {
      real* dW = ARENA.get((size_t)Cc * 2 * C);
      mmATBf(toBf(cond, rows * Cc), dzb, dW, (int)rows, Cc, 2 * C, 0.f);
      unpackGrads(pk, dW, Cc);
    }
    mmBTBf(dzb, packWeightsBf(pk, Cc), dcond, (int)rows, Cc, 2 * C, 1.f);
    return;
  }
#endif
  if (anyGrad(pk)) {
    real* dW = ARENA.get((size_t)Cc * 2 * C);
    mmAT(cond, dzg, dW, (int)rows, Cc, 2 * C, 0.f);
    unpackGrads(pk, dW, Cc);
  }
  mmBT(dzg, packWeightsR(pk, Cc), dcond, (int)rows, Cc, 2 * C, 1.f);
}
template <class P, class DP>
__global__ void gateBwdAcc2K(const real* __restrict__ dy, const P* __restrict__ p, const real* __restrict__ zg,
                             DP* __restrict__ dp, real* __restrict__ dzg, size_t perRows, int C, int ldG, int offG,
                             int S, real mult) {
  const size_t u = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (u >= perRows * C) return;
  const size_t ur = u / C; const int c = (int)(u % C);
  const real s = zg[ur * ldG + offG + c];
  real g = dzg[ur * ldG + offG + c];
  for (int k = 0; k < S; ++k) {
    const size_t t = (size_t)k * perRows * C + u;
    str(dp + t, dy[t] * s * mult);
    g += dy[t] * ldr(p + t) * s * ((real)1 - s);
  }
  dzg[ur * ldG + offG + c] = g;
}
inline AzSave azForwardGate(const AdaZero& z, const real* y, real* zg, const real* base, real* out, size_t rows,
                            int ldG, int offG, int S = 1) {
  const int C = z.proj.N;
  const size_t perRows = rows / S;
  AzSave s{y, nullptr, ARENA.get(rows * C), zg, rows, perRows, ldG, offG};
  if (z.identity) GK(cudaMemcpyAsync(s.p, y, rows * C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  else z.proj.forward(y, s.p, rows);
  azAddK<<<blocks(rows * C), 256, 0, STREAM>>>(base, s.p, zg, out, rows, perRows, C, ldG, offG, z.mult);
  return s;
}
inline void azBackwardGate(AdaZero& z, const AzSave& s, const real* dout, real* dy, real* dzg) {
  Scratch scratch;
  const size_t rows = s.rows; const int C = z.proj.N;
  real* dp = ARENA.get(rows * C);
  gateBwdAcc2K<<<blocks(s.perRows * C), 256, 0, STREAM>>>(dout, s.p, s.g, dp, dzg, s.perRows, C, s.ldG, s.offG,
                                                          (int)(rows / s.perRows), z.mult);
  if (z.identity) GK(cudaMemcpyAsync(dy, dp, rows * C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  else z.proj.backward(s.y, dp, dy, rows);
}
inline void azPreBackward(AdaZero& z, const real* cond, const real* dg, size_t rows, real* dcond) {
  z.gate.backward(cond, dg, dcond, rows, true);
}

// ---- the 24-block token diffusion transformer
struct DiffBlock {
  AdaLn ln1, ln2;
  Linear q, k, v, gate;            // [C, HD]; q with qBias
  LayerNorm qn, kn;                // the optional q/k LayerNorm over HD
  bool kqNorm = false;
  AdaZero z1, z2;                  // Transition2 + AdaptiveZeroCond; ffwTransition2 + ffwAdaptiveZeroCond
  Linear t1, up;                   // ffwTransition1 [C, 2I]; ffwAToB [C, I] (Boltz-2)
  bool hasUp = false;
  int C = 0, H = 0, D = 0, I = 0;
};
struct DiffTransformer {
  std::vector<DiffBlock> blocks;
  std::vector<Linear> superProj;   // [Cz, perSuper H]
  LayerNorm pairNorm;              // scale only
  int C = 0, Cc = 0, Cz = 0, H = 0, D = 0, perSuper = 4, factor = 2;
  bool noResidual = false, chai = false;
  Params params;
};

inline void forEachParam(DiffTransformer& t, const std::string& Tn, int nSuper, bool upGate, bool kqNorm,
                         const std::function<void(const std::string&, Param&, size_t)>& f) {
  const int C = t.C, Cc = t.Cc, HD = t.H * t.D, I = C * t.factor;
  t.pairNorm.C = t.Cz; f(Tn + ".pairInputLayerNormScale", t.pairNorm.g, t.Cz);
  t.superProj.assign(nSuper, Linear{});
  t.blocks.assign((size_t)nSuper * t.perSuper, DiffBlock{});
  auto lin = [&](const std::string& n, Linear& l, int K, int N, const std::string& bias = "") {
    l.K = K; l.N = N; l.hasBias = !bias.empty(); l.w.fanIn = K; f(n, l.w, (size_t)K * N); if (!bias.empty()) f(bias, l.b, N);
  };
  auto ada = [&](const std::string& B, AdaLn& a) {
    a.C = C; a.Cc = Cc; a.chai = t.chai; a.xNorm.C = C;
    if (t.chai) a.xNorm.eps = 0.1f;
    if (!t.chai) { a.cNorm.C = Cc; f(B + "SingleCondLayerNormScale", a.cNorm.g, Cc); }
    lin(B + "SingleCondScaleWeights", a.scale, Cc, C, t.chai ? "" : B + "SingleCondScaleBias");
    lin(B + "SingleCondBias", a.shift, Cc, C);
  };
  for (int sb = 0; sb < nSuper; ++sb) {
    const std::string S = Tn + ".superBlocks." + std::to_string(sb);
    lin(S + ".pairLogitsProjection", t.superProj[sb], t.Cz, t.perSuper * t.H);
    for (int k = 0; k < t.perSuper; ++k) {
      DiffBlock& b = t.blocks[(size_t)sb * t.perSuper + k];
      const std::string B = S + ".blocks." + std::to_string(k);
      b.C = C; b.H = t.H; b.D = t.D; b.I = I; b.kqNorm = kqNorm; b.hasUp = upGate;
      ada(B + ".", b.ln1);
      lin(B + ".qProjection", b.q, C, HD, B + ".qBias");
      lin(B + ".kProjection", b.k, C, HD);
      lin(B + ".vProjection", b.v, C, HD);
      lin(B + ".gatingQuery", b.gate, C, HD);
      if (kqNorm) {
        b.qn.C = HD; f(B + ".queryLayerNormScale", b.qn.g, HD); f(B + ".queryLayerNormOffset", b.qn.b, HD);
        b.kn.C = HD; f(B + ".keyLayerNormScale", b.kn.g, HD); f(B + ".keyLayerNormOffset", b.kn.b, HD);
      }
      lin(B + ".Transition2", b.z1.proj, HD, C);
      lin(B + ".AdaptiveZeroCondWeights", b.z1.gate, Cc, C, B + ".AdaptiveZeroCondBias");
      b.z1.mult = t.chai ? 2 : 1;
      ada(B + ".ffw", b.ln2);
      lin(B + ".ffwTransition1", b.t1, C, 2 * I);
      if (upGate) lin(B + ".ffwAToB", b.up, C, I);
      lin(B + ".ffwTransition2", b.z2.proj, I, C);
      lin(B + ".ffwAdaptiveZeroCondWeights", b.z2.gate, Cc, C, B + ".ffwAdaptiveZeroCondBias");
    }
  }
}

struct DiffBlockSave {
  AdaSave a1, a2;
  LnSave lq, lk;
  real *x = nullptr, *x2 = nullptr, *zg = nullptr, *qkvg = nullptr, *o = nullptr, *og = nullptr, *x1 = nullptr,
       *h = nullptr, *g = nullptr, *p1 = nullptr, *p2 = nullptr;
  real* lse = nullptr;   // the attention's logit max and log-sum, kept for its backward
  bool rebuild = false, bf = false;
};
inline Sdpa tokenSdpa(const DiffBlock& b, int n, const real* mask, const real* pl, real* dpl = nullptr, int S = 1) {
  Sdpa a;
  a.B = S; a.H = b.H; a.Q = n; a.K = n; a.D = b.D; a.scale = 1 / sqrt((real)b.D);
  a.keyMask = mask;
  a.bias[0] = Bias{pl, 0, (long long)n * n, n, dpl};
  return a;
}
template <class T>
__global__ void qBiasGateSigK(T* __restrict__ y, const real* __restrict__ qb, size_t rows, int HD, int ld, int gateOff) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * HD) return;
  const size_t r = t / HD; const int c = (int)(t % HD);
  if (qb) { T* qp = y + r * ld + c; str(qp, ldr(qp) + qb[c]); }
  T* gp = y + r * ld + gateOff + c;
  str(gp, (real)1 / ((real)1 + exp(-ldr(gp))));
}
template <class T>
__global__ void biasLdAnyK(T* __restrict__ y, const real* __restrict__ b, size_t rows, int C, int ld) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  T* p = y + (t / C) * ld + t % C;
  str(p, ldr(p) + b[t % C]);
}
// packed [t1 (2I) | up (I)] -> g [rows, I]
template <class T>
__global__ void swigluUp3K(const T* __restrict__ hu, T* __restrict__ g, size_t rows, int I) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * I) return;
  const size_t r = t / I; const int i = (int)(t % I);
  const real a = ldr(hu + r * 3 * I + i), b = ldr(hu + r * 3 * I + I + i), u = ldr(hu + r * 3 * I + 2 * I + i);
  str(g + t, a / ((real)1 + exp(-a)) * b * u);
}
template <class T>
__global__ void swigluUp3BwdK(const T* __restrict__ hu, const T* __restrict__ dg, T* __restrict__ dhu, size_t rows, int I) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * I) return;
  const size_t r = t / I; const int i = (int)(t % I);
  const real a = ldr(hu + r * 3 * I + i), b = ldr(hu + r * 3 * I + I + i), u = ldr(hu + r * 3 * I + 2 * I + i);
  const real s = (real)1 / ((real)1 + exp(-a)), d = ldr(dg + t);
  str(dhu + r * 3 * I + i, d * b * u * (s + a * s * ((real)1 - s)));
  str(dhu + r * 3 * I + I + i, d * a * s * u);
  str(dhu + r * 3 * I + 2 * I + i, d * a * s * b);
}

#ifndef GRAD_F64
__global__ void swigluUp3Bf8K(const uint4* __restrict__ hu, uint4* __restrict__ g, size_t rows, int I) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x, I8 = I / 8;
  if (t >= rows * I8) return;
  const size_t r = t / I8, f = t % I8;
  float a[8], b[8], u[8], o[8];
  bf8(hu[r * 3 * I8 + f], a); bf8(hu[r * 3 * I8 + I8 + f], b); bf8(hu[r * 3 * I8 + 2 * I8 + f], u);
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] = a[i] / (1.f + __expf(-a[i])) * b[i] * u[i];
  g[t] = bf8(o);
}
__global__ void swigluUp3BwdBf8K(const uint4* __restrict__ hu, const uint4* __restrict__ dg, uint4* __restrict__ dhu,
                                 size_t rows, int I) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x, I8 = I / 8;
  if (t >= rows * I8) return;
  const size_t r = t / I8, f = t % I8;
  float a[8], b[8], u[8], d[8], da[8], db[8], du[8];
  bf8(hu[r * 3 * I8 + f], a); bf8(hu[r * 3 * I8 + I8 + f], b); bf8(hu[r * 3 * I8 + 2 * I8 + f], u); bf8(dg[t], d);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float sg = 1.f / (1.f + __expf(-a[i]));
    da[i] = d[i] * b[i] * u[i] * (sg + a[i] * sg * (1.f - sg));
    db[i] = d[i] * a[i] * sg * u[i];
    du[i] = d[i] * a[i] * sg * b[i];
  }
  dhu[r * 3 * I8 + f] = bf8(da); dhu[r * 3 * I8 + I8 + f] = bf8(db); dhu[r * 3 * I8 + 2 * I8 + f] = bf8(du);
}
inline void swigluUp3Bf(const bf* hu, bf* g, size_t rows, int I) {
  if (I % 8 == 0 && ((uintptr_t)hu | (uintptr_t)g) % 16 == 0)
    swigluUp3Bf8K<<<blocks(rows * I / 8), 256, 0, STREAM>>>(reinterpret_cast<const uint4*>(hu), reinterpret_cast<uint4*>(g), rows, I);
  else swigluUp3K<<<blocks(rows * I), 256, 0, STREAM>>>(hu, g, rows, I);
}
inline void swigluUp3BwdBf(const bf* hu, const bf* dg, bf* dhu, size_t rows, int I) {
  if (I % 8 == 0 && ((uintptr_t)hu | (uintptr_t)dg | (uintptr_t)dhu) % 16 == 0)
    swigluUp3BwdBf8K<<<blocks(rows * I / 8), 256, 0, STREAM>>>(reinterpret_cast<const uint4*>(hu),
        reinterpret_cast<const uint4*>(dg), reinterpret_cast<uint4*>(dhu), rows, I);
  else swigluUp3BwdK<<<blocks(rows * I), 256, 0, STREAM>>>(hu, dg, dhu, rows, I);
}

// BF16 token block: activations and packed projections in bf16, float residual links
inline DiffBlockSave diffBlockForwardBf(const DiffTransformer& t, const DiffBlock& b, const real* act, const bf* condBf,
                                        const real* condHat, const real* mask, const real* pl, real* out, int nTok,
                                        int S, bf* tmpC, bf* tmpW, bf* tmpCn) {
  const int C = b.C, Cc = b.ln1.Cc, HD = b.H * b.D, I = b.I, P = 4 * HD, n = nTok * S;
  DiffBlockSave s{}; s.rebuild = tmpC && tmpW; s.bf = true;
  bf* zg = bfGet((size_t)n * 2 * C);
  {
    Scratch sc;
    mmBf(condBf, packWeightsBf(linPack({&b.z1.gate, &b.z2.gate}), Cc), zg, n, Cc, 2 * C);
  }
  bias2SigK<<<blocks((size_t)n * 2 * C), 256, 0, STREAM>>>(zg, b.z1.gate.hasBias ? b.z1.gate.b.w : nullptr,
                                                           b.z2.gate.hasBias ? b.z2.gate.b.w : nullptr, n, C);
  auto runAda = [&](const AdaLn& a, const real* xin, bf* xout, AdaSave& as) {
    as.rows = n;
    bf* cn;
    if (a.chai) cn = const_cast<bf*>(condBf);
    else {
      cn = s.rebuild ? tmpCn : bfGet((size_t)n * Cc);
      scaleColsK<<<blocks((size_t)n * Cc), 256, 0, STREAM>>>(condHat, a.cNorm.g.w, cn, n, Cc);
    }
    bf* ss = bfGet((size_t)n * 2 * C);
    { Scratch sc; mmBf(cn, packWeightsBf(linPack({&a.scale, &a.shift}), Cc), ss, n, Cc, 2 * C); }
    bf* xn = bfGet((size_t)n * C);
    as.rstd = ARENA.get(n);
    adaXNormFwdK<<<blocks(n, 8), 256, 0, STREAM>>>(xin, ss, a.scale.hasBias ? a.scale.b.w : nullptr, xn, as.rstd, xout,
                                                   n, n, C, a.xNorm.eps, 1.f, a.chai);
    as.xn = reinterpret_cast<real*>(xn); as.ss = reinterpret_cast<real*>(ss);
    as.cn = s.rebuild && !a.chai ? nullptr : reinterpret_cast<real*>(cn);
  };
  bf* x = s.rebuild ? tmpC : bfGet((size_t)n * C);
  runAda(b.ln1, act, x, s.a1);
  if (!s.rebuild) s.x = reinterpret_cast<real*>(x);
  bf* qkvg = bfGet((size_t)n * P);
  { Scratch sc; mmBf(x, packWeightsBf(linPack({&b.q, &b.k, &b.v, &b.gate}), C), qkvg, n, C, P); }
  if (b.k.hasBias) biasLdAnyK<<<blocks((size_t)n * HD), 256, 0, STREAM>>>(qkvg + HD, b.k.b.w, n, HD, P);
  if (b.v.hasBias) biasLdAnyK<<<blocks((size_t)n * HD), 256, 0, STREAM>>>(qkvg + 2 * HD, b.v.b.w, n, HD, P);
  if (b.gate.hasBias) biasLdAnyK<<<blocks((size_t)n * HD), 256, 0, STREAM>>>(qkvg + 3 * HD, b.gate.b.w, n, HD, P);
  qBiasGateSigK<<<blocks((size_t)n * HD), 256, 0, STREAM>>>(qkvg, b.q.hasBias ? b.q.b.w : nullptr, n, HD, P, 3 * HD);
  if (b.kqNorm) {
    bf *qxc = bfGet((size_t)n * HD), *kxc = bfGet((size_t)n * HD);
    s.lq = LnSave{nullptr, nullptr, ARENA.get(n), qxc};
    s.lk = LnSave{nullptr, nullptr, ARENA.get(n), kxc};
    lnFwdInPlaceK<<<blocks(n, 8), 256, 0, STREAM>>>(qkvg, b.qn.g.w, b.qn.b.w, qxc, s.lq.rstd, n, HD, P, b.qn.eps);
    lnFwdInPlaceK<<<blocks(n, 8), 256, 0, STREAM>>>(qkvg + HD, b.kn.g.w, b.kn.b.w, kxc, s.lk.rstd, n, HD, P, b.kn.eps);
  }
  bf* ob = bfGet((size_t)n * HD);
  {
    const Sdpa sd = tokenSdpa(b, nTok, mask, pl, nullptr, S);
    s.lse = ARENA.get((size_t)2 * sd.B * sd.H * sd.Q);
    sdpaForwardBf(sd, qkvg, P, qkvg + HD, P, qkvg + 2 * HD, P, ob, HD, s.lse);
  }
  bf* og = s.rebuild ? tmpW : bfGet((size_t)n * HD);
  gateMulBfK<<<blocks((size_t)n * HD), 256, 0, STREAM>>>(og, ob, qkvg + 3 * HD, n, HD, P);
  bf* p1 = bfGet((size_t)n * C);
  linearFwdBf(b.z1.proj, og, p1, n);
  s.x1 = ARENA.get((size_t)n * C);
  azAddK<<<blocks((size_t)n * C), 256, 0, STREAM>>>(act, p1, zg, s.x1, n, n, C, 2 * C, 0, b.z1.mult);
  bf* x2 = s.rebuild ? tmpC : bfGet((size_t)n * C);
  runAda(b.ln2, t.noResidual ? act : s.x1, x2, s.a2);
  if (!s.rebuild) s.x2 = reinterpret_cast<real*>(x2);
  const int hCols = b.hasUp ? 3 * I : 2 * I;
  bf* h = bfGet((size_t)n * hCols);
  {
    Scratch sc;
    if (b.hasUp) mmBf(x2, packWeightsBf(linPack({&b.t1, &b.up}), C), h, n, C, 3 * I);
    else mmBf(x2, toBf(b.t1.w.w, (size_t)C * 2 * I), h, n, C, 2 * I);
  }
  bf* g = s.rebuild ? tmpW : bfGet((size_t)n * I);
  if (b.hasUp) swigluUp3Bf(h, g, n, I); else swigluBf(h, g, n, I);
  bf* p2 = bfGet((size_t)n * C);
  linearFwdBf(b.z2.proj, g, p2, n);
  azAddK<<<blocks((size_t)n * C), 256, 0, STREAM>>>(s.x1, p2, zg, out, n, n, C, 2 * C, C, b.z2.mult);
  s.zg = reinterpret_cast<real*>(zg); s.qkvg = reinterpret_cast<real*>(qkvg); s.o = reinterpret_cast<real*>(ob);
  s.og = s.rebuild ? nullptr : reinterpret_cast<real*>(og);
  s.h = reinterpret_cast<real*>(h); s.g = s.rebuild ? nullptr : reinterpret_cast<real*>(g);
  s.p1 = reinterpret_cast<real*>(p1); s.p2 = reinterpret_cast<real*>(p2);
  return s;
}

inline void diffBlockBackwardBf(const DiffTransformer& t, DiffBlock& b, const DiffBlockSave& s, const bf* condBf,
                                const real* condHat, real* dcondHat, const real* mask, const real* pl,
                                const real* dout, real* dact, real* dcond, real* dpl, int nTok, int S) {
  Scratch scratch;
  const int C = b.C, Cc = b.ln1.Cc, HD = b.H * b.D, I = b.I, P = 4 * HD, n = nTok * S;
  const bf *zg = reinterpret_cast<const bf*>(s.zg), *qkvg = reinterpret_cast<const bf*>(s.qkvg),
           *ob = reinterpret_cast<const bf*>(s.o), *h = reinterpret_cast<const bf*>(s.h),
           *p1 = reinterpret_cast<const bf*>(s.p1), *p2 = reinterpret_cast<const bf*>(s.p2);
  real* dx1 = cloneR(dout, (size_t)n * C);
  real* dact0 = t.noResidual ? ARENA.zeros((size_t)n * C) : nullptr;
  bf* dzg = bfGet((size_t)n * 2 * C);
  const bf* g2 = reinterpret_cast<const bf*>(s.g);
  if (!g2) {
    bf* gr = bfGet((size_t)n * I);
    if (b.hasUp) swigluUp3Bf(h, gr, n, I); else swigluBf(h, gr, n, I);
    g2 = gr;
  }
  bf* dp2 = bfGet((size_t)n * C);
  azGateBwdK<<<blocks((size_t)n * C), 256, 0, STREAM>>>(dout, p2, zg, dp2, dzg, n, C, 2 * C, C, b.z2.mult);
  bf* dg = bfGet((size_t)n * I);
  linearBwdBf(b.z2.proj, g2, dp2, dg, n);
  const bf* x2 = reinterpret_cast<const bf*>(s.x2);
  if (!x2) {
    bf* xr = bfGet((size_t)n * C);
    adaRebuildK<<<blocks((size_t)n * C), 256, 0, STREAM>>>(reinterpret_cast<const bf*>(s.a2.xn),
        reinterpret_cast<const bf*>(s.a2.ss), b.ln2.scale.hasBias ? b.ln2.scale.b.w : nullptr, xr, n, C, 1.f, b.ln2.chai);
    x2 = xr;
  }
  bf* dx2 = bfGet((size_t)n * C);
  if (b.hasUp) {
    bf* dhu = bfGet((size_t)n * 3 * I);
    swigluUp3BwdBf(h, dg, dhu, n, I);
    const LinPack pk = linPack({&b.t1, &b.up});
    if (anyGrad(pk)) { real* dW = ARENA.get((size_t)C * 3 * I); mmATBf(x2, dhu, dW, n, C, 3 * I, 0.f); unpackGrads(pk, dW, C); }
    mmBTBf(dhu, packWeightsBf(pk, C), dx2, n, C, 3 * I);
  } else {
    bf* dh = bfGet((size_t)n * 2 * I);
    swigluBwdBf(h, dg, dh, n, I);
    mmATBf(x2, dh, b.t1.w.g, n, C, 2 * I);
    mmBTBf(dh, toBf(b.t1.w.w, (size_t)C * 2 * I), dx2, n, C, 2 * I);
  }
  auto bwdAda = [&](AdaLn& a, const AdaSave& as, const bf* dy, real* dxOut) {
    bf* dss = bfGet((size_t)n * 2 * C);
    adaXNormBwdK<<<(unsigned)std::min<size_t>(blocks(n, 8), 1024), 256, 0, STREAM>>>(
        dy, reinterpret_cast<const bf*>(as.xn), reinterpret_cast<const bf*>(as.ss),
        a.scale.hasBias ? a.scale.b.w : nullptr, as.rstd, dss, dxOut, n, C, 1.f, a.chai, true);
    if (a.scale.hasBias) colSumBf(a.scale.b.g, dss, n, C, 2 * C);
    const bf* cn = reinterpret_cast<const bf*>(as.cn);
    if (!cn) {
      bf* cr = bfGet((size_t)n * Cc);
      scaleColsK<<<blocks((size_t)n * Cc), 256, 0, STREAM>>>(condHat, a.cNorm.g.w, cr, n, Cc);
      cn = cr;
    }
    const LinPack pk = linPack({&a.scale, &a.shift});
    if (anyGrad(pk)) { real* dW = ARENA.get((size_t)Cc * 2 * C); mmATBf(cn, dss, dW, n, Cc, 2 * C, 0.f); unpackGrads(pk, dW, Cc); }
    if (a.chai) {
      mmBTBf(dss, packWeightsBf(pk, Cc), dcond, n, Cc, 2 * C, 1.f);
    } else {
      bf* dcn = bfGet((size_t)n * Cc);
      mmBTBf(dss, packWeightsBf(pk, Cc), dcn, n, Cc, 2 * C);
      cScaleBackward(dcn, condHat, a.cNorm, dcondHat, n);
    }
  };
  bwdAda(b.ln2, s.a2, dx2, t.noResidual ? dact0 : dx1);
  const bf* og = reinterpret_cast<const bf*>(s.og);
  if (!og) {
    bf* or_ = bfGet((size_t)n * HD);
    gateMulBfK<<<blocks((size_t)n * HD), 256, 0, STREAM>>>(or_, ob, qkvg + 3 * HD, n, HD, P);
    og = or_;
  }
  bf* dp1 = bfGet((size_t)n * C);
  azGateBwdK<<<blocks((size_t)n * C), 256, 0, STREAM>>>(dx1, p1, zg, dp1, dzg, n, C, 2 * C, 0, b.z1.mult);
  bf* dog = bfGet((size_t)n * HD);
  linearBwdBf(b.z1.proj, og, dp1, dog, n);
  bf* dqkvg = bfGet((size_t)n * P);
  bf* dO = bfGet((size_t)n * HD);
  real* Di = ARENA.get((size_t)n * b.H);
  gateBwdLdDiBfK<<<blocks((size_t)n * b.H * 32), 256, 0, STREAM>>>(dog, ob, qkvg + 3 * HD, dO, dqkvg + 3 * HD, Di, n,
                                                                   b.H, b.D, P, nTok);
  real* dq = ARENA.get((size_t)n * HD);
  sdpaBackwardBf(tokenSdpa(b, nTok, mask, pl, dpl, S), qkvg, P, qkvg + HD, P, qkvg + 2 * HD, P, dO, HD, dq, HD,
                 dqkvg + HD, P, dqkvg + 2 * HD, P, nullptr, HD, s.lse, Di, dqkvg, P);
  if (b.kqNorm) {
    diffLnBackward(b.qn, s.lq, dqkvg, dqkvg, n, false, P, P);
    diffLnBackward(b.kn, s.lk, dqkvg + HD, dqkvg + HD, n, false, P, P);
  }
  const Linear* roles[4] = {&b.q, &b.k, &b.v, &b.gate};
  for (int r = 0; r < 4; ++r) if (roles[r]->hasBias) colSumBf(roles[r]->b.g, dqkvg + r * HD, n, HD, P);
  const bf* x = reinterpret_cast<const bf*>(s.x);
  if (!x) {
    bf* xr = bfGet((size_t)n * C);
    adaRebuildK<<<blocks((size_t)n * C), 256, 0, STREAM>>>(reinterpret_cast<const bf*>(s.a1.xn),
        reinterpret_cast<const bf*>(s.a1.ss), b.ln1.scale.hasBias ? b.ln1.scale.b.w : nullptr, xr, n, C, 1.f, b.ln1.chai);
    x = xr;
  }
  const LinPack qpk = linPack({&b.q, &b.k, &b.v, &b.gate});
  if (anyGrad(qpk)) { real* dW = ARENA.get((size_t)C * P); mmATBf(x, dqkvg, dW, n, C, P, 0.f); unpackGrads(qpk, dW, C); }
  bf* dx = bfGet((size_t)n * C);
  mmBTBf(dqkvg, packWeightsBf(qpk, C), dx, n, C, P);
  if (t.noResidual) add(dx1, dact0, (size_t)n * C);
  bwdAda(b.ln1, s.a1, dx, dx1);
  if (b.z1.gate.hasBias) colSumBf(b.z1.gate.b.g, dzg, n, C, 2 * C);
  if (b.z2.gate.hasBias) colSumBf(b.z2.gate.b.g, dzg + C, n, C, 2 * C);
  const LinPack zpk = linPack({&b.z1.gate, &b.z2.gate});
  if (anyGrad(zpk)) { real* dW = ARENA.get((size_t)Cc * 2 * C); mmATBf(condBf, dzg, dW, n, Cc, 2 * C, 0.f); unpackGrads(zpk, dW, Cc); }
  mmBTBf(dzg, packWeightsBf(zpk, Cc), dcond, n, Cc, 2 * C, 1.f);
  GK(cudaMemcpyAsync(dact, dx1, (size_t)n * C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
}
#endif

// act [n, C] -> out [n, C]; S samples batched: act, cond and mask [S n, ...], one set of pair logits
inline DiffBlockSave diffBlockForward(const DiffTransformer& t, const DiffBlock& b, const real* act, const real* cond,
                                      const real* mask, const real* pl, real* out, int nTok, int S = 1,
                                      real* tmpC = nullptr, real* tmpW = nullptr, const real* condHat = nullptr,
                                      real* tmpCn = nullptr, const void* condBf = nullptr) {
  const int C = b.C, Cc = b.ln1.Cc, HD = b.H * b.D, I = b.I, P = 4 * HD, n = nTok * S;
#ifndef GRAD_F64
  if (diffBfOk(C, Cc, b.D, I)) {
    const bf* cb = condBf ? static_cast<const bf*>(condBf) : toBf(cond, (size_t)n * Cc);
    real* ch = const_cast<real*>(condHat);
    if (!t.chai && !ch) {
      ch = ARENA.get((size_t)n * Cc);
      real* cr = ARENA.get(n);
      xNormFwdK<<<blocks(n, 8), 256, 0, STREAM>>>(cond, ch, cr, n, Cc, b.ln1.cNorm.eps);
    }
    bf* tcn = reinterpret_cast<bf*>(tmpCn);
    if (tmpC && tmpW && !t.chai && !tcn) tcn = bfGet((size_t)n * Cc);
    return diffBlockForwardBf(t, b, act, cb, ch, mask, pl, out, nTok, S, reinterpret_cast<bf*>(tmpC),
                              reinterpret_cast<bf*>(tmpW), tcn);
  }
#endif
  DiffBlockSave s{};
  s.rebuild = tmpC && tmpW;
  s.zg = azPre2(b.z1, b.z2, cond, n);
  auto runAda = [&](const AdaLn& a, const real* xin, real* xout, AdaSave& as) {
    if (condHat && !a.chai) {
      as.rows = n;
      real* cn = s.rebuild && tmpCn ? tmpCn : ARENA.get((size_t)n * Cc);
      scaleColsK<<<blocks((size_t)n * Cc), 256, 0, STREAM>>>(condHat, a.cNorm.g.w, cn, n, Cc);
      as.ss = ARENA.get((size_t)n * 2 * C);
      { Scratch sc; mm(cn, packWeightsR(linPack({&a.scale, &a.shift}), Cc), as.ss, n, Cc, 2 * C); }
      as.xn = ARENA.get((size_t)n * C); as.rstd = ARENA.get(n);
      adaXNormFwdK<<<blocks(n, 8), 256, 0, STREAM>>>(xin, as.ss, a.scale.hasBias ? a.scale.b.w : nullptr, as.xn,
                                                     as.rstd, xout, n, n, C, a.xNorm.eps, (real)1, a.chai);
      as.cn = s.rebuild && tmpCn ? nullptr : cn;
    } else {
      as = adaForward(a, xin, cond, xout, n);
    }
  };
  real* x = s.rebuild ? tmpC : ARENA.get((size_t)n * C);
  runAda(b.ln1, act, x, s.a1);
  if (!s.rebuild) s.x = x;
  s.qkvg = ARENA.get((size_t)n * P);
  { Scratch sc; mm(x, packWeightsR(linPack({&b.q, &b.k, &b.v, &b.gate}), C), s.qkvg, n, C, P); }
  if (b.k.hasBias) biasLdAnyK<<<blocks((size_t)n * HD), 256, 0, STREAM>>>(s.qkvg + HD, b.k.b.w, n, HD, P);
  if (b.v.hasBias) biasLdAnyK<<<blocks((size_t)n * HD), 256, 0, STREAM>>>(s.qkvg + 2 * HD, b.v.b.w, n, HD, P);
  if (b.gate.hasBias) biasLdAnyK<<<blocks((size_t)n * HD), 256, 0, STREAM>>>(s.qkvg + 3 * HD, b.gate.b.w, n, HD, P);
  qBiasGateSigK<<<blocks((size_t)n * HD), 256, 0, STREAM>>>(s.qkvg, b.q.hasBias ? b.q.b.w : nullptr, n, HD, P, 3 * HD);
  if (b.kqNorm) {
    real *qxc = ARENA.get((size_t)n * HD), *kxc = ARENA.get((size_t)n * HD);
    s.lq = LnSave{qxc, nullptr, ARENA.get(n)};
    s.lk = LnSave{kxc, nullptr, ARENA.get(n)};
    lnFwdInPlaceK<<<blocks(n, 8), 256, 0, STREAM>>>(s.qkvg, b.qn.g.w, b.qn.b.w, qxc, s.lq.rstd, n, HD, P, b.qn.eps);
    lnFwdInPlaceK<<<blocks(n, 8), 256, 0, STREAM>>>(s.qkvg + HD, b.kn.g.w, b.kn.b.w, kxc, s.lk.rstd, n, HD, P, b.kn.eps);
  }
  s.o = ARENA.get((size_t)n * HD);
  {
    const Sdpa sd = tokenSdpa(b, nTok, mask, pl, nullptr, S);
    s.lse = ARENA.get((size_t)2 * sd.B * sd.H * sd.Q);
    sdpaForward(sd, s.qkvg, P, s.qkvg + HD, P, s.qkvg + 2 * HD, P, s.o, HD, s.lse);
  }
  real* og = s.rebuild ? tmpW : ARENA.get((size_t)n * HD);
  gateMulK<<<blocks((size_t)n * HD), 256, 0, STREAM>>>(og, s.o, s.qkvg + 3 * HD, n, HD, P);
  if (!s.rebuild) s.og = og;
  s.p1 = ARENA.get((size_t)n * C);
  b.z1.proj.forward(og, s.p1, n);
  s.x1 = ARENA.get((size_t)n * C);
  azAddK<<<blocks((size_t)n * C), 256, 0, STREAM>>>(act, s.p1, s.zg, s.x1, n, n, C, 2 * C, 0, b.z1.mult);
  real* x2 = s.rebuild ? tmpC : ARENA.get((size_t)n * C);
  runAda(b.ln2, t.noResidual ? act : s.x1, x2, s.a2);
  if (!s.rebuild) s.x2 = x2;
  const int hCols = b.hasUp ? 3 * I : 2 * I;
  s.h = ARENA.get((size_t)n * hCols);
  if (b.hasUp) { Scratch sc; mm(x2, packWeightsR(linPack({&b.t1, &b.up}), C), s.h, n, C, 3 * I); }
  else b.t1.forward(x2, s.h, n);
  real* g = s.rebuild ? tmpW : ARENA.get((size_t)n * I);
  if (b.hasUp) swigluUp3K<<<blocks((size_t)n * I), 256, 0, STREAM>>>(s.h, g, n, I);
  else swigluK<<<blocks((size_t)n * I), 256, 0, STREAM>>>(s.h, g, n, I);
  if (!s.rebuild) s.g = g;
  s.p2 = ARENA.get((size_t)n * C);
  b.z2.proj.forward(g, s.p2, n);
  azAddK<<<blocks((size_t)n * C), 256, 0, STREAM>>>(s.x1, s.p2, s.zg, out, n, n, C, 2 * C, C, b.z2.mult);
  return s;
}

// dout -> dact (written), dcond (added), dpl (added)
inline void diffBlockBackward(const DiffTransformer& t, DiffBlock& b, const DiffBlockSave& s, const real* act,
                              const real* cond, const real* mask, const real* pl, const real* dout, real* dact,
                              real* dcond, real* dpl, int nTok, int S = 1, const real* condHat = nullptr,
                              real* dcondHat = nullptr, const void* condBf = nullptr) {
  (void)act;
  const int C = b.C, Cc = b.ln1.Cc, HD = b.H * b.D, I = b.I, P = 4 * HD, n = nTok * S;
#ifndef GRAD_F64
  if (s.bf) {
    Scratch sc;
    const bf* cb = condBf ? static_cast<const bf*>(condBf) : toBf(cond, (size_t)n * Cc);
    const real* ch = condHat;
    real *cr = nullptr, *dch = dcondHat;
    if (!t.chai && (!ch || !dch)) {
      real* chBuf = ARENA.get((size_t)n * Cc);
      cr = ARENA.get(n);
      xNormFwdK<<<blocks(n, 8), 256, 0, STREAM>>>(cond, chBuf, cr, n, Cc, b.ln1.cNorm.eps);
      ch = chBuf;
      dch = ARENA.zeros((size_t)n * Cc);
    }
    diffBlockBackwardBf(t, b, s, cb, ch, dch, mask, pl, dout, dact, dcond, dpl, nTok, S);
    if (!t.chai && !dcondHat)
      xNormBwdK<<<(unsigned)std::min<size_t>(blocks(n, 8), 1024), 256, 0, STREAM>>>(ch, cr, dch, dcond, n, Cc, true);
    return;
  }
#endif
  Scratch scratch;
  real* dx1 = cloneR(dout, (size_t)n * C);
  real* dact0 = t.noResidual ? ARENA.zeros((size_t)n * C) : nullptr;
  real* dzg = ARENA.get((size_t)n * 2 * C);
  const real* g2 = s.g;
  if (!g2) {
    real* gr = ARENA.get((size_t)n * I);
    if (b.hasUp) swigluUp3K<<<blocks((size_t)n * I), 256, 0, STREAM>>>(s.h, gr, n, I);
    else swigluK<<<blocks((size_t)n * I), 256, 0, STREAM>>>(s.h, gr, n, I);
    g2 = gr;
  }
  real* dp2 = ARENA.get((size_t)n * C);
  azGateBwdK<<<blocks((size_t)n * C), 256, 0, STREAM>>>(dout, s.p2, s.zg, dp2, dzg, n, C, 2 * C, C, b.z2.mult);
  real* dg = ARENA.get((size_t)n * I);
  b.z2.proj.backward(g2, dp2, dg, n);
  const real* x2 = s.x2;
  if (!x2) {
    real* xr = ARENA.get((size_t)n * C);
    adaRebuildK<<<blocks((size_t)n * C), 256, 0, STREAM>>>(s.a2.xn, s.a2.ss, b.ln2.scale.hasBias ? b.ln2.scale.b.w : nullptr,
                                                           xr, n, C, (real)1, b.ln2.chai);
    x2 = xr;
  }
  real* dx2 = ARENA.get((size_t)n * C);
  if (b.hasUp) {
    real* dhu = ARENA.get((size_t)n * 3 * I);
    swigluUp3BwdK<<<blocks((size_t)n * I), 256, 0, STREAM>>>(s.h, dg, dhu, n, I);
    const LinPack pk = linPack({&b.t1, &b.up});
    if (anyGrad(pk)) { real* dW = ARENA.get((size_t)C * 3 * I); mmAT(x2, dhu, dW, n, C, 3 * I, 0.f); unpackGrads(pk, dW, C); }
    mmBT(dhu, packWeightsR(pk, C), dx2, n, C, 3 * I);
  } else {
    real* dh = ARENA.get((size_t)n * 2 * I);
    swigluBwdK<<<blocks((size_t)n * I), 256, 0, STREAM>>>(s.h, dg, dh, n, I);
    b.t1.backward(x2, dh, dx2, n);
  }
  auto bwdAda = [&](AdaLn& a, const AdaSave& as, const real* dy, real* dxOut) {
    if (condHat && dcondHat && !a.chai) {
      real* dss = ARENA.get((size_t)n * 2 * C);
      adaXNormBwdK<<<(unsigned)std::min<size_t>(blocks(n, 8), 1024), 256, 0, STREAM>>>(
          dy, as.xn, as.ss, a.scale.hasBias ? a.scale.b.w : nullptr, as.rstd, dss, dxOut, n, C, (real)1, a.chai, true);
      if (a.scale.hasBias) colSum(a.scale.b.g, dss, n, C, 2 * C);
      const real* cn = as.cn;
      if (!cn) {
        real* cr = ARENA.get((size_t)n * Cc);
        scaleColsK<<<blocks((size_t)n * Cc), 256, 0, STREAM>>>(condHat, a.cNorm.g.w, cr, n, Cc);
        cn = cr;
      }
      const LinPack pk = linPack({&a.scale, &a.shift});
      if (anyGrad(pk)) { real* dW = ARENA.get((size_t)Cc * 2 * C); mmAT(cn, dss, dW, n, Cc, 2 * C, 0.f); unpackGrads(pk, dW, Cc); }
      real* dcn = ARENA.get((size_t)n * Cc);
      mmBT(dss, packWeightsR(pk, Cc), dcn, n, Cc, 2 * C);
      cScaleBackward(dcn, condHat, a.cNorm, dcondHat, n);
    } else {
      adaBackward(a, as, dy, dxOut, dcond);
    }
  };
  bwdAda(b.ln2, s.a2, dx2, t.noResidual ? dact0 : dx1);
  const real* og = s.og;
  if (!og) {
    real* or_ = ARENA.get((size_t)n * HD);
    gateMulK<<<blocks((size_t)n * HD), 256, 0, STREAM>>>(or_, s.o, s.qkvg + 3 * HD, n, HD, P);
    og = or_;
  }
  real* dp1 = ARENA.get((size_t)n * C);
  azGateBwdK<<<blocks((size_t)n * C), 256, 0, STREAM>>>(dx1, s.p1, s.zg, dp1, dzg, n, C, 2 * C, 0, b.z1.mult);
  real* dog = ARENA.get((size_t)n * HD);
  b.z1.proj.backward(og, dp1, dog, n);
  real* dqkvg = ARENA.get((size_t)n * P);
  real* dO = ARENA.get((size_t)n * HD);
  gateBwdLdK<<<blocks((size_t)n * HD), 256, 0, STREAM>>>(dog, s.o, s.qkvg + 3 * HD, dO, dqkvg + 3 * HD, n, HD, P);
  sdpaBackward(tokenSdpa(b, nTok, mask, pl, dpl, S), s.qkvg, P, s.qkvg + HD, P, s.qkvg + 2 * HD, P, dO, HD,
               dqkvg, P, dqkvg + HD, P, dqkvg + 2 * HD, P, false, false, false, s.o, HD, s.lse);
  if (b.kqNorm) {
    diffLnBackward(b.qn, s.lq, dqkvg, dqkvg, n, false, P, P);
    diffLnBackward(b.kn, s.lk, dqkvg + HD, dqkvg + HD, n, false, P, P);
  }
  const Linear* roles[4] = {&b.q, &b.k, &b.v, &b.gate};
  for (int r = 0; r < 4; ++r) if (roles[r]->hasBias) colSum(roles[r]->b.g, dqkvg + r * HD, n, HD, P);
  const real* x = s.x;
  if (!x) {
    real* xr = ARENA.get((size_t)n * C);
    adaRebuildK<<<blocks((size_t)n * C), 256, 0, STREAM>>>(s.a1.xn, s.a1.ss, b.ln1.scale.hasBias ? b.ln1.scale.b.w : nullptr,
                                                           xr, n, C, (real)1, b.ln1.chai);
    x = xr;
  }
  const LinPack qpk = linPack({&b.q, &b.k, &b.v, &b.gate});
  if (anyGrad(qpk)) { real* dW = ARENA.get((size_t)C * P); mmAT(x, dqkvg, dW, n, C, P, 0.f); unpackGrads(qpk, dW, C); }
  real* dx = ARENA.get((size_t)n * C);
  mmBT(dqkvg, packWeightsR(qpk, C), dx, n, C, P);
  if (t.noResidual) add(dx1, dact0, (size_t)n * C);
  bwdAda(b.ln1, s.a1, dx, dx1);
  azPre2Backward(b.z1, b.z2, cond, dzg, n, dcond);
  GK(cudaMemcpyAsync(dact, dx1, (size_t)n * C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
}

// [nn, perSuper H] <-> cnt blocks' [H, n, n] in one launch per super-block
__global__ void superBiasAllK(real* __restrict__ flat, real* __restrict__ pl, int n, int H, int perSuper, int cnt,
                              bool back) {
  const size_t nn = (size_t)n * n;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (back) {
    if (t >= nn * perSuper * H) return;
    const int col = (int)(t % (perSuper * H)), k = col / H, h = col % H;
    const size_t ij = t / (perSuper * H);
    flat[t] = k < cnt ? pl[((size_t)k * H + h) * nn + ij] : (real)0;
    return;
  }
  if (t >= (size_t)cnt * H * nn) return;
  const size_t ij = t % nn, kh = t / nn;
  const int h = (int)(kh % H), k = (int)(kh / H);
  pl[t] = flat[ij * perSuper * H + (size_t)k * H + h];
}

// The whole transformer, every block's input kept and each replayed before its backward.
struct DiffRun {
  std::vector<real*> acts;         // [blocks + 1]
  real *pn = nullptr, *pl = nullptr;   // LN'd pair [nn, Cz]; every block's logits [blocks][H, n, n]
  real *dx = nullptr, *tmp = nullptr, *dpl = nullptr;   // the backward's
  LnSave pln;
  int n = 0, S = 1;     // tokens, and samples batched
  size_t capRows = 0, capNn = 0;
  bool keep = false, streamPl = false;
  std::vector<DiffBlockSave> saves;
  size_t keptBytes = 0;
  cudaEvent_t* timed = nullptr;
};
inline void freeRun(DiffRun& r) {
  for (real* p : r.acts) GK(cudaFreeAsync(p, STREAM));
  for (real* p : {r.pn, r.pl, r.dx, r.tmp, r.dpl}) if (p) GK(cudaFreeAsync(p, STREAM));
  const bool keep = r.keep;
  cudaEvent_t* timed = r.timed;
  r = DiffRun{};
  r.keep = keep; r.timed = timed;
}
inline void releaseRun(DiffRun& r) {
  freeRun(r);
  GK(cudaStreamSynchronize(STREAM));
  int dev; GK(cudaGetDevice(&dev));
  cudaMemPool_t pool; GK(cudaDeviceGetDefaultMemPool(&pool, dev));
  GK(cudaMemPoolTrimTo(pool, 0));
}
#ifndef LF_GRAD_DIFF_STREAM_PL
#define LF_GRAD_DIFF_STREAM_PL 0
#endif
inline bool gradDiffStreamPlOn() {
  return LF_GRAD_DIFF_STREAM_PL != 0;
}
inline void transformerForward(DiffTransformer& t, DiffRun& r, const real* act, const real* cond, const real* mask,
                               const real* pairCond, real* out, int n, int S = 1, bool logitsKept = false) {
  const Arena::Mark m0 = ARENA.mark();
  const size_t nn = (size_t)n * n, rows = (size_t)n * S;
  const int nb = (int)t.blocks.size();
  const bool wantStream = gradDiffStreamPlOn() && t.perSuper > 0 && nb > t.perSuper;
  if (r.n != n || wantStream != r.streamPl) logitsKept = false;
  if (r.acts.empty() || rows > r.capRows || nn > r.capNn || wantStream != r.streamPl) {
    logitsKept = false;
    const size_t capRows = std::max(rows, r.capRows), capNn = std::max(nn, r.capNn);
    freeRun(r);
    r.streamPl = wantStream;
    r.acts.assign(nb + 1, nullptr);
    for (auto& p : r.acts) GK(cudaMallocAsync(&p, capRows * t.C * sizeof(real), STREAM));
    GK(cudaMallocAsync(&r.pn, capNn * t.Cz * sizeof(real), STREAM));
    const int plBlocks = wantStream ? t.perSuper : nb;
    GK(cudaMallocAsync(&r.pl, (size_t)plBlocks * t.H * capNn * sizeof(real), STREAM));
    r.capRows = capRows; r.capNn = capNn;
  }
  r.n = n; r.S = S;
  r.saves.clear();
  ARENA.rewind(m0);
  if (r.streamPl) {
    real* mean = ARENA.get(nn); real* rstd = ARENA.get(nn);
    lnFwdK<<<blocks(nn, 8), 256, 0, STREAM>>>(pairCond, t.pairNorm.g.w, nullptr, r.pn, mean, rstd, nn, t.Cz, t.pairNorm.eps);
  } else if (!logitsKept) {
    real* mean = ARENA.get(nn); real* rstd = ARENA.get(nn);
    lnFwdK<<<blocks(nn, 8), 256, 0, STREAM>>>(pairCond, t.pairNorm.g.w, nullptr, r.pn, mean, rstd, nn, t.Cz, t.pairNorm.eps);
    real* flat = ARENA.get(nn * t.perSuper * t.H);
    for (int sb = 0; sb * t.perSuper < nb; ++sb) {
      const int b0 = sb * t.perSuper, cnt = std::min(t.perSuper, nb - b0);
      t.superProj[sb].forward(r.pn, flat, nn);
      superBiasAllK<<<blocks((size_t)cnt * t.H * nn), 256, 0, STREAM>>>(flat, r.pl + (size_t)b0 * t.H * nn, n, t.H,
                                                                        t.perSuper, cnt, false);
    }
  }
  GK(cudaMemcpyAsync(r.acts[0], act, rows * t.C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  ARENA.rewind(m0);
  const size_t used0 = ARENA.used;
  real *condHat = nullptr, *tmpC = nullptr, *tmpW = nullptr, *tmpCn = nullptr;
  const void* condBf = nullptr;
  if (nb && !t.chai) {
    condHat = ARENA.get(rows * t.Cc);
    real* cr = ARENA.get(rows);
    xNormFwdK<<<blocks(rows, 8), 256, 0, STREAM>>>(cond, condHat, cr, rows, t.Cc, t.blocks[0].ln1.cNorm.eps);
  }
#ifndef GRAD_F64
  const bool useBf = nb && diffBfOk(t.C, t.Cc, t.D, t.C * t.factor);
  if (useBf) condBf = toBf(cond, rows * t.Cc);
#endif
  if (r.keep) {
    int wide = 0; for (const auto& bk : t.blocks) wide = std::max({wide, bk.H * bk.D, bk.I});
    tmpC = ARENA.get(rows * t.C); tmpW = ARENA.get(rows * wide);
    if (!t.chai) tmpCn = ARENA.get(rows * t.Cc);
  }
  const Arena::Mark mLoop = ARENA.mark();
  if (r.timed) GK(cudaEventRecord(r.timed[0], STREAM));
  real* sbFlatF = r.streamPl ? ARENA.get(nn * t.perSuper * t.H) : nullptr;
  const Arena::Mark mLoop2 = ARENA.mark();
  for (int b = 0; b < nb; ++b) {
    if (!r.keep) ARENA.rewind(mLoop2);
    const int sb = r.streamPl ? (b / t.perSuper) : 0;
    const int b0 = r.streamPl ? (sb * t.perSuper) : 0;
    if (r.streamPl && b == b0) {
      const int cnt = std::min(t.perSuper, nb - b0);
      t.superProj[sb].forward(r.pn, sbFlatF, nn);
      superBiasAllK<<<blocks((size_t)cnt * t.H * nn), 256, 0, STREAM>>>(sbFlatF, r.pl, n, t.H, t.perSuper, cnt, false);
    }
    DiffBlockSave sv = diffBlockForward(t, t.blocks[b], r.acts[b], cond, mask, r.pl + (size_t)(b - b0) * t.H * nn,
                                        r.acts[b + 1], n, S, tmpC, tmpW, condHat, tmpCn, condBf);
    if (r.keep) r.saves.push_back(sv);
  }
  (void)mLoop;
  if (r.timed) GK(cudaEventRecord(r.timed[1], STREAM));
  if (r.keep) r.keptBytes = ARENA.used - used0;
  else ARENA.rewind(m0);
  GK(cudaMemcpyAsync(out, r.acts[nb], rows * t.C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
}

inline void transformerBackward(DiffTransformer& t, DiffRun& r, const real* cond, const real* mask,
                                const real* pairCond, const real* dout, real* dact, real* dcond, real* dpairCond) {
  const Arena::Mark m0 = ARENA.mark();
  const int n = r.n, S = r.S, nb = (int)t.blocks.size();
  const size_t nn = (size_t)n * n, rows = (size_t)n * S;
  if (!r.dx) {
    GK(cudaMallocAsync(&r.dx, r.capRows * t.C * sizeof(real), STREAM));
    GK(cudaMallocAsync(&r.tmp, r.capRows * t.C * sizeof(real), STREAM));
    const int dplBlocks = r.streamPl ? t.perSuper : nb;
    GK(cudaMallocAsync(&r.dpl, (size_t)dplBlocks * t.H * r.capNn * sizeof(real), STREAM));
  }
  real *dx = r.dx, *dpl = r.dpl, *tmp = r.tmp;
  if (!r.streamPl) GK(cudaMemsetAsync(dpl, 0, (size_t)nb * t.H * nn * sizeof(real), STREAM));
  GK(cudaMemcpyAsync(dx, dout, rows * t.C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  real *condHat = nullptr, *condRstd = nullptr, *dcondHat = nullptr;
  const void* condBf = nullptr;
  if (nb && !t.chai) {
    condHat = ARENA.get(rows * t.Cc); condRstd = ARENA.get(rows);
    xNormFwdK<<<blocks(rows, 8), 256, 0, STREAM>>>(cond, condHat, condRstd, rows, t.Cc, t.blocks[0].ln1.cNorm.eps);
    dcondHat = ARENA.zeros(rows * t.Cc);
  }
#ifndef GRAD_F64
  const bool wantBf = nb && (((int)r.saves.size() == nb && r.saves[0].bf) || diffBfOk(t.C, t.Cc, t.D, t.C * t.factor));
  if (wantBf) condBf = toBf(cond, rows * t.Cc);
#endif
  real* sbFlatB = r.streamPl ? ARENA.get(nn * t.perSuper * t.H) : nullptr;
  real* dpnStream = r.streamPl ? ARENA.zeros(nn * t.Cz) : nullptr;
  const Arena::Mark mLoop = ARENA.mark();
  for (int b = nb; b-- > 0;) {
    ARENA.rewind(mLoop);
    const int sb = r.streamPl ? (b / t.perSuper) : 0;
    const int b0 = r.streamPl ? (sb * t.perSuper) : 0;
    const int cnt = r.streamPl ? std::min(t.perSuper, nb - b0) : nb;
    if (r.streamPl && b == b0 + cnt - 1) {
      t.superProj[sb].forward(r.pn, sbFlatB, nn);
      superBiasAllK<<<blocks((size_t)cnt * t.H * nn), 256, 0, STREAM>>>(sbFlatB, r.pl, n, t.H, t.perSuper, cnt, false);
      GK(cudaMemsetAsync(dpl, 0, (size_t)cnt * t.H * nn * sizeof(real), STREAM));
    }
    const real* pl = r.pl + (size_t)(b - b0) * t.H * nn;
    const DiffBlockSave s = (int)r.saves.size() == nb ? r.saves[b]
        : diffBlockForward(t, t.blocks[b], r.acts[b], cond, mask, pl, tmp, n, S, nullptr, nullptr, condHat, nullptr, condBf);
    diffBlockBackward(t, t.blocks[b], s, r.acts[b], cond, mask, pl, dx, dx, dcond, dpl + (size_t)(b - b0) * t.H * nn, n, S,
                      condHat, dcondHat, condBf);
    if (r.streamPl && b == b0) {
      superBiasAllK<<<blocks(nn * t.perSuper * t.H), 256, 0, STREAM>>>(sbFlatB, dpl, n, t.H, t.perSuper, cnt, true);
      t.superProj[sb].backward(r.pn, sbFlatB, dpnStream, nn, true);
    }
  }
  if (dcondHat)
    xNormBwdK<<<(unsigned)std::min<size_t>(blocks(rows, 8), 1024), 256, 0, STREAM>>>(condHat, condRstd, dcondHat, dcond,
                                                                                     rows, t.Cc, true);
  if (r.streamPl) {
    real *mean = ARENA.get(nn), *rstd = ARENA.get(nn), *y = ARENA.get(nn * t.Cz);
    lnFwdK<<<blocks(nn, 8), 256, 0, STREAM>>>(pairCond, t.pairNorm.g.w, nullptr, y, mean, rstd, nn, t.Cz, t.pairNorm.eps);
    LnSave ls{pairCond, mean, rstd};
    diffLnBackward(t.pairNorm, ls, dpnStream, dpairCond, nn, true);
    ARENA.rewind(m0);
  } else {
    ARENA.rewind(m0);
    real* dflat = ARENA.get(nn * t.perSuper * t.H);
    real* dpn = ARENA.zeros(nn * t.Cz);
    for (int sb = 0; sb * t.perSuper < nb; ++sb) {
      const int b0 = sb * t.perSuper, cnt = std::min(t.perSuper, nb - b0);
      superBiasAllK<<<blocks(nn * t.perSuper * t.H), 256, 0, STREAM>>>(dflat, dpl + (size_t)b0 * t.H * nn, n, t.H,
                                                                       t.perSuper, cnt, true);
      t.superProj[sb].backward(r.pn, dflat, dpn, nn, true);
    }
    real *mean = ARENA.get(nn), *rstd = ARENA.get(nn), *y = ARENA.get(nn * t.Cz);
    lnFwdK<<<blocks(nn, 8), 256, 0, STREAM>>>(pairCond, t.pairNorm.g.w, nullptr, y, mean, rstd, nn, t.Cz, t.pairNorm.eps);
    LnSave ls{pairCond, mean, rstd};
    diffLnBackward(t.pairNorm, ls, dpn, dpairCond, nn, true);
  }
  ARENA.rewind(m0);
  GK(cudaMemcpyAsync(dact, dx, rows * t.C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  r.saves.clear();
}


// ---------------------------------------------------------------- the atom transformer (cross-attention over windows)
struct Gather { const int* idx; const real* mask; int count; };
template <class T>
__global__ void gatherTK(const int* __restrict__ idx, const real* __restrict__ m, const T* __restrict__ src,
                         T* __restrict__ out, int count, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)count * C) return;
  const size_t r = t / C; const int c = (int)(t % C);
  str(out + t, m[r] != 0 ? ldr(src + (size_t)idx[r] * C + c) : (real)0);
}
__global__ void scatterK(const int* idx, const real* m, const real* d, real* dsrc, int count, int C,
                         unsigned long long* fx = nullptr) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)count * C) return;
  size_t r = t / C; int c = t % C;
  if (m[r] != 0) { const size_t k = (size_t)idx[r] * C + c; addFx(&dsrc[k], fx ? fx + k : nullptr, d[t]); }
}
template <class T>
inline void gatherT(const Gather& g, const T* src, T* out, int C) {
  gatherTK<<<blocks((size_t)g.count * C), 256, 0, STREAM>>>(g.idx, g.mask, src, out, g.count, C);
}
inline void gather(const Gather& g, const real* src, real* out, int C) { gatherT(g, src, out, C); }
inline void scatter(const Gather& g, const real* d, real* dsrc, int C, size_t rows) {
  const FixedSum fs(dsrc, rows * C);
  scatterK<<<blocks((size_t)g.count * C), 256, 0, STREAM>>>(g.idx, g.mask, d, dsrc, g.count, C, fs.fx());
  fs.finish();
}
__global__ void atomMaskBiasK(const real* qm, const real* km, real* out, int subsets, int Q, int K, bool keyMasked) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)subsets * Q * K) return;
  int k = t % K; size_t r = t / K; int q = r % Q; int s = (int)(r / Q);
  real a = qm[(size_t)s * Q + q], b = km[(size_t)s * K + k];
  out[t] = keyMasked ? (real)-1e9 * ((1 - a) + (1 - b)) : (real)1e9 * (a - 1) * (b - 1);
}

struct AtomBlock {
  AdaLn lnQ, lnK, lnF;
  Linear q, k, v, gate, t1, up;
  AdaZero z1, z2;
  bool hasUp = false, chained = false, noResidual = false, keyMasked = false, maskActPerBlock = false;
  bool kqNorm = false;            // rf3: q = LN(xq Wq + bq), k = LN(xk Wk) over H D, with scale and offset
  LayerNorm qn, kn;
  int C = 0, H = 0, D = 0, I = 0;
};
struct AtomCtx {
  Gather toKeys;               // queriesToKeys
  const real *qMask, *kMask, *qCond, *kCond, *maskBias;
  int subsets = 0, Q = 32, K = 128;
  int share = 0;
  int samples() const { return share ? subsets / share : 1; }
};
struct AtomSave {
  AdaSave aq, ak, af;
  LnSave lq, lk;
  real *act0 = nullptr, *xq = nullptr, *xk = nullptr, *xf = nullptr, *zg = nullptr, *qg = nullptr, *kv = nullptr,
       *o = nullptr, *og = nullptr, *x1 = nullptr, *h = nullptr, *g = nullptr, *p1 = nullptr, *p2 = nullptr;
  real* lse = nullptr;
  bool bf = false;
};
inline Sdpa atomSdpa(const AtomBlock& b, const AtomCtx& c, const real* pl, real* dpl = nullptr) {
  Sdpa a;
  a.B = c.subsets; a.H = b.H; a.Q = c.Q; a.K = c.K; a.D = b.D; a.scale = 1 / sqrt((real)b.D);
  a.bias[0] = Bias{pl, (long long)b.H * c.Q * c.K, (long long)c.Q * c.K, c.K, dpl, c.share};
  a.bias[1] = Bias{c.maskBias, (long long)c.Q * c.K, 0, c.K, nullptr, c.share};
  return a;
}
struct BlockPre { AdaPre q, k, f; real* zg = nullptr; };
struct BlockGrads { real *ssQ, *ssK, *ssF, *zg; };

#ifndef GRAD_F64
inline AtomSave atomForwardBf(const AtomBlock& b, const AtomCtx& c, const real* act, const real* pl, real* out,
                              const BlockPre* bp) {
  const int C = b.C, HD = b.H * b.D, I = b.I, P2 = 2 * HD, S = c.samples();
  const size_t Rq = (size_t)c.subsets * c.Q, Rk = (size_t)c.subsets * c.K;
  AtomSave s{}; s.bf = true;
  s.act0 = const_cast<real*>(act);
  if (b.maskActPerBlock) { s.act0 = cloneR(act, Rq * C); rowMaskK<<<blocks(Rq * C), 256, 0, STREAM>>>(s.act0, c.qMask, Rq, C); }
  s.zg = bp ? bp->zg : azPre2(b.z1, b.z2, c.qCond, Rq);
  auto prepAda = [&](const AdaLn& a, const real* cond, size_t rows, const AdaPre* ap, AdaSave& as) {
    as.rows = rows;
    as.xn = reinterpret_cast<real*>(bfGet(rows * C));
    as.rstd = ARENA.get(rows);
    if (ap) { as.cn = ap->cn; as.ss = ap->ss; as.lc = ap->lc; return; }
    bf* cn;
    if (a.chai) cn = toBf(cond, rows * C);
    else { cn = bfGet(rows * C); as.lc = lnForward(a.cNorm, cond, cn, rows); }
    bf* ss = bfGet(rows * 2 * C);
    { Scratch sc; mmBf(cn, packWeightsBf(linPack({&a.scale, &a.shift}), C), ss, (int)rows, C, 2 * C); }
    as.cn = reinterpret_cast<real*>(cn); as.ss = reinterpret_cast<real*>(ss);
  };
  auto applyAda = [&](const AdaLn& a, auto* xin, size_t rows, const AdaPre* ap, bf* xout, AdaSave& as) {
    bf* xn = reinterpret_cast<bf*>(as.xn);
    if (ap)
      adaXNormFwdK<<<blocks(rows, 8), 256, 0, STREAM>>>(xin, ap->ss, a.scale.hasBias ? a.scale.b.w : nullptr, xn,
                                                        as.rstd, xout, rows, ap->rows, C, a.xNorm.eps, 1.f, a.chai);
    else
      adaXNormFwdK<<<blocks(rows, 8), 256, 0, STREAM>>>(xin, reinterpret_cast<const bf*>(as.ss),
                                                        a.scale.hasBias ? a.scale.b.w : nullptr, xn, as.rstd, xout,
                                                        rows, rows, C, a.xNorm.eps, 1.f, a.chai);
  };
  bf* xq = bfGet(Rq * C);
  prepAda(b.lnQ, c.qCond, Rq, bp ? &bp->q : nullptr, s.aq);
  applyAda(b.lnQ, s.act0, Rq, bp ? &bp->q : nullptr, xq, s.aq);
  bf* xk = bfGet(Rk * C);
  prepAda(b.lnK, c.kCond, Rk, bp ? &bp->k : nullptr, s.ak);
  {
    Scratch sc;
    bf* keys = bfGet(Rk * C);
    if (b.chained) gatherT(c.toKeys, xq, keys, C);
    else { bf* a0 = toBf(s.act0, Rq * C); gatherT(c.toKeys, a0, keys, C); }
    applyAda(b.lnK, keys, Rk, bp ? &bp->k : nullptr, xk, s.ak);
  }
  bf *qg = bfGet(Rq * P2), *kv = bfGet(Rk * P2);
  {
    Scratch sc;
    mmBf(xq, packWeightsBf(linPack({&b.q, &b.gate}), C), qg, (int)Rq, C, P2);
    mmBf(xk, packWeightsBf(linPack({&b.k, &b.v}), C), kv, (int)Rk, C, P2);
  }
  if (b.gate.hasBias) biasLdAnyK<<<blocks(Rq * HD), 256, 0, STREAM>>>(qg + HD, b.gate.b.w, Rq, HD, P2);
  if (b.k.hasBias) biasLdAnyK<<<blocks(Rk * HD), 256, 0, STREAM>>>(kv, b.k.b.w, Rk, HD, P2);
  if (b.v.hasBias) biasLdAnyK<<<blocks(Rk * HD), 256, 0, STREAM>>>(kv + HD, b.v.b.w, Rk, HD, P2);
  qBiasGateSigK<<<blocks(Rq * HD), 256, 0, STREAM>>>(qg, b.q.hasBias ? b.q.b.w : nullptr, Rq, HD, P2, HD);
  if (b.kqNorm) {
    bf *qxc = bfGet(Rq * HD), *kxc = bfGet(Rk * HD);
    s.lq = LnSave{nullptr, nullptr, ARENA.get(Rq), qxc};
    s.lk = LnSave{nullptr, nullptr, ARENA.get(Rk), kxc};
    lnFwdInPlaceK<<<blocks(Rq, 8), 256, 0, STREAM>>>(qg, b.qn.g.w, b.qn.b.w, qxc, s.lq.rstd, Rq, HD, P2, b.qn.eps);
    lnFwdInPlaceK<<<blocks(Rk, 8), 256, 0, STREAM>>>(kv, b.kn.g.w, b.kn.b.w, kxc, s.lk.rstd, Rk, HD, P2, b.kn.eps);
  }
  bf* ob = bfGet(Rq * HD);
  {
    const Sdpa sd = atomSdpa(b, c, pl);
    s.lse = ARENA.get((size_t)2 * sd.B * sd.H * sd.Q);
    sdpaForwardBf(sd, qg, P2, kv, P2, kv + HD, P2, ob, HD, s.lse);
  }
  bf* og = bfGet(Rq * HD);
  gateMulBfK<<<blocks(Rq * HD), 256, 0, STREAM>>>(og, ob, qg + HD, Rq, HD, P2);
  bf* p1 = bfGet(Rq * C);
  if (b.z1.identity) GK(cudaMemcpyAsync(p1, og, Rq * C * sizeof(bf), cudaMemcpyDeviceToDevice, STREAM));
  else linearFwdBf(b.z1.proj, og, p1, Rq);
  const size_t perRows = Rq / S;
  s.x1 = ARENA.get(Rq * C);
  azAddK<<<blocks(Rq * C), 256, 0, STREAM>>>(s.act0, p1, s.zg, s.x1, Rq, perRows, C, 2 * C, 0, b.z1.mult);
  bf* xf = bfGet(Rq * C);
  prepAda(b.lnF, c.qCond, Rq, bp ? &bp->f : nullptr, s.af);
  applyAda(b.lnF, b.noResidual ? s.act0 : s.x1, Rq, bp ? &bp->f : nullptr, xf, s.af);
  bf* h = bfGet(Rq * (b.hasUp ? 3 : 2) * I);
  {
    Scratch sc;
    if (b.hasUp) mmBf(xf, packWeightsBf(linPack({&b.t1, &b.up}), C), h, (int)Rq, C, 3 * I);
    else mmBf(xf, toBf(b.t1.w.w, (size_t)C * 2 * I), h, (int)Rq, C, 2 * I);
  }
  bf* g = bfGet(Rq * I);
  if (b.hasUp) swigluUp3Bf(h, g, Rq, I); else swigluBf(h, g, Rq, I);
  bf* p2 = bfGet(Rq * C);
  linearFwdBf(b.z2.proj, g, p2, Rq);
  azAddK<<<blocks(Rq * C), 256, 0, STREAM>>>(s.x1, p2, s.zg, out, Rq, perRows, C, 2 * C, C, b.z2.mult);
  s.xq = reinterpret_cast<real*>(xq); s.xk = reinterpret_cast<real*>(xk); s.xf = reinterpret_cast<real*>(xf);
  s.qg = reinterpret_cast<real*>(qg); s.kv = reinterpret_cast<real*>(kv); s.o = reinterpret_cast<real*>(ob);
  s.og = reinterpret_cast<real*>(og); s.h = reinterpret_cast<real*>(h); s.g = reinterpret_cast<real*>(g);
  s.p1 = reinterpret_cast<real*>(p1); s.p2 = reinterpret_cast<real*>(p2);
  return s;
}

inline void atomBackwardBf(AtomBlock& b, const AtomCtx& c, const AtomSave& s, const real* pl, const real* dout,
                           real* dact, real* dqCond, real* dkCond, real* dpl, BlockGrads* bg) {
  Scratch scratch;
  const int C = b.C, HD = b.H * b.D, I = b.I, P2 = 2 * HD, S = c.samples();
  const size_t Rq = (size_t)c.subsets * c.Q, Rk = (size_t)c.subsets * c.K, perRows = Rq / S;
  const bf *xq = reinterpret_cast<const bf*>(s.xq), *xk = reinterpret_cast<const bf*>(s.xk),
           *xf = reinterpret_cast<const bf*>(s.xf), *qg = reinterpret_cast<const bf*>(s.qg),
           *kv = reinterpret_cast<const bf*>(s.kv), *ob = reinterpret_cast<const bf*>(s.o),
           *og = reinterpret_cast<const bf*>(s.og), *h = reinterpret_cast<const bf*>(s.h),
           *g = reinterpret_cast<const bf*>(s.g), *p1 = reinterpret_cast<const bf*>(s.p1),
           *p2 = reinterpret_cast<const bf*>(s.p2);
  real* dx1 = cloneR(dout, Rq * C);
  real* dact0 = ARENA.zeros(Rq * C);
  real* dzg = bg ? bg->zg : ARENA.zeros(Rq * 2 * C);
  bf* dp2 = bfGet(Rq * C);
  gateBwdAcc2K<<<blocks(perRows * C), 256, 0, STREAM>>>(dout, p2, s.zg, dp2, dzg, perRows, C, 2 * C, C, S, b.z2.mult);
  bf* dg = bfGet(Rq * I);
  linearBwdBf(b.z2.proj, g, dp2, dg, Rq);
  bf* dxf = bfGet(Rq * C);
  if (b.hasUp) {
    bf* dhu = bfGet(Rq * 3 * I);
    swigluUp3BwdBf(h, dg, dhu, Rq, I);
    const LinPack pk = linPack({&b.t1, &b.up});
    if (anyGrad(pk)) { real* dW = ARENA.get((size_t)C * 3 * I); mmATBf(xf, dhu, dW, (int)Rq, C, 3 * I, 0.f); unpackGrads(pk, dW, C); }
    mmBTBf(dhu, packWeightsBf(pk, C), dxf, (int)Rq, C, 3 * I);
  } else {
    bf* dh = bfGet(Rq * 2 * I);
    swigluBwdBf(h, dg, dh, Rq, I);
    mmATBf(xf, dh, b.t1.w.g, (int)Rq, C, 2 * I);
    mmBTBf(dh, toBf(b.t1.w.w, (size_t)C * 2 * I), dxf, (int)Rq, C, 2 * I);
  }
  auto bwdAda = [&](AdaLn& a, const AdaSave& as, const auto* dy, real* dxOut, real* dcond, real* dssAcc, bool accDx) {
    const bf* xnb = reinterpret_cast<const bf*>(as.xn);
    if (dssAcc) {
      bf* dxn = bfGet(as.rows * C);
      const size_t pr = as.rows / S;
      adaBwdAcc2K<<<blocks(pr * C), 256, 0, STREAM>>>(dy, xnb, as.ss, a.scale.hasBias ? a.scale.b.w : nullptr, dssAcc,
                                                      dxn, pr, C, S, 1.f, a.chai);
      xNormBwdK<<<(unsigned)std::min<size_t>(blocks(as.rows, 8), 1024), 256, 0, STREAM>>>(xnb, as.rstd, dxn, dxOut,
                                                                                          as.rows, C, accDx);
      return;
    }
    bf* dss = bfGet(as.rows * 2 * C);
    adaXNormBwdK<<<(unsigned)std::min<size_t>(blocks(as.rows, 8), 1024), 256, 0, STREAM>>>(
        dy, xnb, reinterpret_cast<const bf*>(as.ss), a.scale.hasBias ? a.scale.b.w : nullptr, as.rstd, dss, dxOut,
        as.rows, C, 1.f, a.chai, accDx);
    if (a.scale.hasBias) colSumBf(a.scale.b.g, dss, as.rows, C, 2 * C);
    const bf* cn = reinterpret_cast<const bf*>(as.cn);
    const LinPack pk = linPack({&a.scale, &a.shift});
    if (anyGrad(pk)) { real* dW = ARENA.get((size_t)C * 2 * C); mmATBf(cn, dss, dW, (int)as.rows, C, 2 * C, 0.f); unpackGrads(pk, dW, C); }
    if (a.chai) {
      mmBTBf(dss, packWeightsBf(pk, C), dcond, (int)as.rows, C, 2 * C, 1.f);
    } else {
      bf* dcn = bfGet(as.rows * C);
      mmBTBf(dss, packWeightsBf(pk, C), dcn, (int)as.rows, C, 2 * C);
      diffLnBackward(a.cNorm, as.lc, dcn, dcond, as.rows, true);
    }
  };
  bwdAda(b.lnF, s.af, dxf, b.noResidual ? dact0 : dx1, dqCond, bg ? bg->ssF : nullptr, true);
  bf* dp1 = bfGet(Rq * C);
  gateBwdAcc2K<<<blocks(perRows * C), 256, 0, STREAM>>>(dx1, p1, s.zg, dp1, dzg, perRows, C, 2 * C, 0, S, b.z1.mult);
  bf* dog = dp1;
  if (!b.z1.identity) { dog = bfGet(Rq * HD); linearBwdBf(b.z1.proj, og, dp1, dog, Rq); }
  bf *dqg = bfGet(Rq * P2), *dkv = bfGet(Rk * P2), *dO = bfGet(Rq * HD);
  real* Di = ARENA.get(Rq * b.H);
  if (b.D % 8 == 0 && b.D <= 256 && !((b.D / 8) & (b.D / 8 - 1)) && P2 % 8 == 0 && 256 % (HD / 8) == 0)
    gateBwdLdDiBf8K<<<432, 256, 0, STREAM>>>(reinterpret_cast<const uint4*>(dog), reinterpret_cast<const uint4*>(ob),
        reinterpret_cast<const uint4*>(qg + HD), reinterpret_cast<uint4*>(dO), reinterpret_cast<uint4*>(dqg + HD), Di,
        Rq, b.H, b.D, P2, c.Q, nullptr, nullptr);
  else
    gateBwdLdDiBfK<<<blocks(Rq * b.H * 32), 256, 0, STREAM>>>(dog, ob, qg + HD, dO, dqg + HD, Di, Rq, b.H, b.D, P2, c.Q);
  real* dq = ARENA.get(Rq * HD);
  sdpaBackwardBf(atomSdpa(b, c, pl, dpl), qg, P2, kv, P2, kv + HD, P2, dO, HD, dq, HD, dkv, P2, dkv + HD, P2, nullptr,
                 HD, s.lse, Di, dqg, P2);
  if (b.kqNorm) {
    diffLnBackward(b.qn, s.lq, dqg, dqg, Rq, false, P2, P2);
    diffLnBackward(b.kn, s.lk, dkv, dkv, Rk, false, P2, P2);
  }
  if (b.q.hasBias) colSumBf(b.q.b.g, dqg, Rq, HD, P2);
  if (b.gate.hasBias) colSumBf(b.gate.b.g, dqg + HD, Rq, HD, P2);
  if (b.k.hasBias) colSumBf(b.k.b.g, dkv, Rk, HD, P2);
  if (b.v.hasBias) colSumBf(b.v.b.g, dkv + HD, Rk, HD, P2);
  const LinPack qpk = linPack({&b.q, &b.gate}), kpk = linPack({&b.k, &b.v});
  if (anyGrad(qpk)) { real* dW = ARENA.get((size_t)C * P2); mmATBf(xq, dqg, dW, (int)Rq, C, P2, 0.f); unpackGrads(qpk, dW, C); }
  if (anyGrad(kpk)) { real* dW = ARENA.get((size_t)C * P2); mmATBf(xk, dkv, dW, (int)Rk, C, P2, 0.f); unpackGrads(kpk, dW, C); }
  real* dxq = ARENA.get(Rq * C);
  mmBTBf(dqg, packWeightsBf(qpk, C), dxq, (int)Rq, C, P2);
  bf* dxk = bfGet(Rk * C);
  mmBTBf(dkv, packWeightsBf(kpk, C), dxk, (int)Rk, C, P2);
  real* dkeys = ARENA.get(Rk * C);
  bwdAda(b.lnK, s.ak, dxk, dkeys, dkCond, bg ? bg->ssK : nullptr, false);
  scatter(c.toKeys, dkeys, b.chained ? dxq : dact0, C, Rq);
  bwdAda(b.lnQ, s.aq, dxq, dact0, dqCond, bg ? bg->ssQ : nullptr, true);
  if (!bg) azPre2Backward(b.z1, b.z2, c.qCond, dzg, Rq, dqCond);
  add(dx1, dact0, Rq * C);
  if (b.maskActPerBlock) rowMaskK<<<blocks(Rq * C), 256, 0, STREAM>>>(dx1, c.qMask, Rq, C);
  GK(cudaMemcpyAsync(dact, dx1, Rq * C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
}
#endif

inline AtomSave atomForward(const AtomBlock& b, const AtomCtx& c, const real* act, const real* pl, real* out,
                            const BlockPre* bp = nullptr) {
#ifndef GRAD_F64
  if (diffBfOk(b.C, b.C, b.D, b.I)) return atomForwardBf(b, c, act, pl, out, bp);
#endif
  const int C = b.C, HD = b.H * b.D, I = b.I, P2 = 2 * HD, S = c.samples();
  const size_t Rq = (size_t)c.subsets * c.Q, Rk = (size_t)c.subsets * c.K, perRows = Rq / S;
  AtomSave s{};
  s.act0 = const_cast<real*>(act);
  if (b.maskActPerBlock) { s.act0 = cloneR(act, Rq * C); rowMaskK<<<blocks(Rq * C), 256, 0, STREAM>>>(s.act0, c.qMask, Rq, C); }
  s.zg = bp ? bp->zg : azPre2(b.z1, b.z2, c.qCond, Rq);
  s.xq = ARENA.get(Rq * C);
  s.aq = bp ? adaForward(b.lnQ, s.act0, bp->q, s.xq, S) : adaForward(b.lnQ, s.act0, c.qCond, s.xq, Rq);
  s.xk = ARENA.get(Rk * C);
  s.ak.rows = Rk; s.ak.xn = ARENA.get(Rk * C); s.ak.rstd = ARENA.get(Rk);
  if (bp) {
    s.ak.cn = bp->k.cn; s.ak.ss = bp->k.ss; s.ak.lc = bp->k.lc;
  } else {
    if (b.lnK.chai) s.ak.cn = const_cast<real*>(c.kCond);
    else { s.ak.cn = ARENA.get(Rk * C); s.ak.lc = lnForward(b.lnK.cNorm, c.kCond, s.ak.cn, Rk); }
    s.ak.ss = ARENA.get(Rk * 2 * C);
    { Scratch sc; mm(s.ak.cn, packWeightsR(linPack({&b.lnK.scale, &b.lnK.shift}), C), s.ak.ss, (int)Rk, C, 2 * C); }
  }
  {
    Scratch sc;
    real* keys = ARENA.get(Rk * C);
    gather(c.toKeys, b.chained ? s.xq : s.act0, keys, C);
    adaXNormFwdK<<<blocks(Rk, 8), 256, 0, STREAM>>>(keys, s.ak.ss, b.lnK.scale.hasBias ? b.lnK.scale.b.w : nullptr,
        s.ak.xn, s.ak.rstd, s.xk, Rk, bp ? bp->k.rows : Rk, C, b.lnK.xNorm.eps, (real)1, b.lnK.chai);
  }
  s.qg = ARENA.get(Rq * P2); s.kv = ARENA.get(Rk * P2);
  {
    Scratch sc;
    mm(s.xq, packWeightsR(linPack({&b.q, &b.gate}), C), s.qg, (int)Rq, C, P2);
    mm(s.xk, packWeightsR(linPack({&b.k, &b.v}), C), s.kv, (int)Rk, C, P2);
  }
  if (b.gate.hasBias) biasLdAnyK<<<blocks(Rq * HD), 256, 0, STREAM>>>(s.qg + HD, b.gate.b.w, Rq, HD, P2);
  if (b.k.hasBias) biasLdAnyK<<<blocks(Rk * HD), 256, 0, STREAM>>>(s.kv, b.k.b.w, Rk, HD, P2);
  if (b.v.hasBias) biasLdAnyK<<<blocks(Rk * HD), 256, 0, STREAM>>>(s.kv + HD, b.v.b.w, Rk, HD, P2);
  qBiasGateSigK<<<blocks(Rq * HD), 256, 0, STREAM>>>(s.qg, b.q.hasBias ? b.q.b.w : nullptr, Rq, HD, P2, HD);
  if (b.kqNorm) {
    real *qxc = ARENA.get(Rq * HD), *kxc = ARENA.get(Rk * HD);
    s.lq = LnSave{qxc, nullptr, ARENA.get(Rq)};
    s.lk = LnSave{kxc, nullptr, ARENA.get(Rk)};
    lnFwdInPlaceK<<<blocks(Rq, 8), 256, 0, STREAM>>>(s.qg, b.qn.g.w, b.qn.b.w, qxc, s.lq.rstd, Rq, HD, P2, b.qn.eps);
    lnFwdInPlaceK<<<blocks(Rk, 8), 256, 0, STREAM>>>(s.kv, b.kn.g.w, b.kn.b.w, kxc, s.lk.rstd, Rk, HD, P2, b.kn.eps);
  }
  s.o = ARENA.get(Rq * HD);
  {
    const Sdpa sd = atomSdpa(b, c, pl);
    s.lse = ARENA.get((size_t)2 * sd.B * sd.H * sd.Q);
    sdpaForward(sd, s.qg, P2, s.kv, P2, s.kv + HD, P2, s.o, HD, s.lse);
  }
  s.og = ARENA.get(Rq * HD);
  gateMulK<<<blocks(Rq * HD), 256, 0, STREAM>>>(s.og, s.o, s.qg + HD, Rq, HD, P2);
  s.p1 = ARENA.get(Rq * C);
  if (b.z1.identity) GK(cudaMemcpyAsync(s.p1, s.og, Rq * C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  else b.z1.proj.forward(s.og, s.p1, Rq);
  s.x1 = ARENA.get(Rq * C);
  azAddK<<<blocks(Rq * C), 256, 0, STREAM>>>(s.act0, s.p1, s.zg, s.x1, Rq, perRows, C, 2 * C, 0, b.z1.mult);
  s.xf = ARENA.get(Rq * C);
  s.af = bp ? adaForward(b.lnF, b.noResidual ? s.act0 : s.x1, bp->f, s.xf, S)
            : adaForward(b.lnF, b.noResidual ? s.act0 : s.x1, c.qCond, s.xf, Rq);
  s.h = ARENA.get(Rq * (b.hasUp ? 3 : 2) * I);
  if (b.hasUp) { Scratch sc; mm(s.xf, packWeightsR(linPack({&b.t1, &b.up}), C), s.h, (int)Rq, C, 3 * I); }
  else b.t1.forward(s.xf, s.h, Rq);
  s.g = ARENA.get(Rq * I);
  if (b.hasUp) swigluUp3K<<<blocks(Rq * I), 256, 0, STREAM>>>(s.h, s.g, Rq, I);
  else swigluK<<<blocks(Rq * I), 256, 0, STREAM>>>(s.h, s.g, Rq, I);
  s.p2 = ARENA.get(Rq * C);
  b.z2.proj.forward(s.g, s.p2, Rq);
  azAddK<<<blocks(Rq * C), 256, 0, STREAM>>>(s.x1, s.p2, s.zg, out, Rq, perRows, C, 2 * C, C, b.z2.mult);
  return s;
}

inline void atomBackward(AtomBlock& b, const AtomCtx& c, const AtomSave& s, const real* pl, const real* dout, real* dact,
                         real* dqCond, real* dkCond, real* dpl, const BlockPre* bp = nullptr, BlockGrads* bg = nullptr) {
  (void)bp;
#ifndef GRAD_F64
  if (s.bf) { atomBackwardBf(b, c, s, pl, dout, dact, dqCond, dkCond, dpl, bg); return; }
#endif
  Scratch scratch;
  const int C = b.C, HD = b.H * b.D, I = b.I, P2 = 2 * HD, S = c.samples();
  const size_t Rq = (size_t)c.subsets * c.Q, Rk = (size_t)c.subsets * c.K, perRows = Rq / S;
  real* dx1 = cloneR(dout, Rq * C);
  real* dact0 = ARENA.zeros(Rq * C);
  real* dzg = bg ? bg->zg : ARENA.zeros(Rq * 2 * C);
  real* dp2 = ARENA.get(Rq * C);
  gateBwdAcc2K<<<blocks(perRows * C), 256, 0, STREAM>>>(dout, s.p2, s.zg, dp2, dzg, perRows, C, 2 * C, C, S, b.z2.mult);
  real* dg = ARENA.get(Rq * I);
  b.z2.proj.backward(s.g, dp2, dg, Rq);
  real* dxf = ARENA.get(Rq * C);
  if (b.hasUp) {
    real* dhu = ARENA.get(Rq * 3 * I);
    swigluUp3BwdK<<<blocks(Rq * I), 256, 0, STREAM>>>(s.h, dg, dhu, Rq, I);
    const LinPack pk = linPack({&b.t1, &b.up});
    if (anyGrad(pk)) { real* dW = ARENA.get((size_t)C * 3 * I); mmAT(s.xf, dhu, dW, (int)Rq, C, 3 * I, 0.f); unpackGrads(pk, dW, C); }
    mmBT(dhu, packWeightsR(pk, C), dxf, (int)Rq, C, 3 * I);
  } else {
    real* dh = ARENA.get(Rq * 2 * I);
    swigluBwdK<<<blocks(Rq * I), 256, 0, STREAM>>>(s.h, dg, dh, Rq, I);
    b.t1.backward(s.xf, dh, dxf, Rq);
  }
  if (bg) adaBackwardAcc(b.lnF, s.af, dxf, b.noResidual ? dact0 : dx1, bg->ssF, S);
  else adaBackward(b.lnF, s.af, dxf, b.noResidual ? dact0 : dx1, dqCond);
  real* dp1 = ARENA.get(Rq * C);
  gateBwdAcc2K<<<blocks(perRows * C), 256, 0, STREAM>>>(dx1, s.p1, s.zg, dp1, dzg, perRows, C, 2 * C, 0, S, b.z1.mult);
  real* dog = dp1;
  if (!b.z1.identity) { dog = ARENA.get(Rq * HD); b.z1.proj.backward(s.og, dp1, dog, Rq); }
  real *dqg = ARENA.get(Rq * P2), *dkv = ARENA.get(Rk * P2), *dO = ARENA.get(Rq * HD);
  gateBwdLdK<<<blocks(Rq * HD), 256, 0, STREAM>>>(dog, s.o, s.qg + HD, dO, dqg + HD, Rq, HD, P2);
  sdpaBackward(atomSdpa(b, c, pl, dpl), s.qg, P2, s.kv, P2, s.kv + HD, P2, dO, HD, dqg, P2, dkv, P2, dkv + HD, P2,
               false, false, false, s.o, HD, s.lse);
  if (b.kqNorm) {
    diffLnBackward(b.qn, s.lq, dqg, dqg, Rq, false, P2, P2);
    diffLnBackward(b.kn, s.lk, dkv, dkv, Rk, false, P2, P2);
  }
  if (b.q.hasBias) colSum(b.q.b.g, dqg, Rq, HD, P2);
  if (b.gate.hasBias) colSum(b.gate.b.g, dqg + HD, Rq, HD, P2);
  if (b.k.hasBias) colSum(b.k.b.g, dkv, Rk, HD, P2);
  if (b.v.hasBias) colSum(b.v.b.g, dkv + HD, Rk, HD, P2);
  const LinPack qpk = linPack({&b.q, &b.gate}), kpk = linPack({&b.k, &b.v});
  if (anyGrad(qpk)) { real* dW = ARENA.get((size_t)C * P2); mmAT(s.xq, dqg, dW, (int)Rq, C, P2, 0.f); unpackGrads(qpk, dW, C); }
  if (anyGrad(kpk)) { real* dW = ARENA.get((size_t)C * P2); mmAT(s.xk, dkv, dW, (int)Rk, C, P2, 0.f); unpackGrads(kpk, dW, C); }
  real *dxq = ARENA.get(Rq * C), *dxk = ARENA.get(Rk * C);
  mmBT(dqg, packWeightsR(qpk, C), dxq, (int)Rq, C, P2);
  mmBT(dkv, packWeightsR(kpk, C), dxk, (int)Rk, C, P2);
  real* dkeys = ARENA.get(Rk * C);
  if (bg) adaBackwardAcc(b.lnK, s.ak, dxk, dkeys, bg->ssK, S, false);
  else adaBackward(b.lnK, s.ak, dxk, dkeys, dkCond, false);
  scatter(c.toKeys, dkeys, b.chained ? dxq : dact0, C, Rq);
  if (bg) adaBackwardAcc(b.lnQ, s.aq, dxq, dact0, bg->ssQ, S);
  else {
    adaBackward(b.lnQ, s.aq, dxq, dact0, dqCond);
    azPre2Backward(b.z1, b.z2, c.qCond, dzg, Rq, dqCond);
  }
  add(dx1, dact0, Rq * C);
  if (b.maskActPerBlock) rowMaskK<<<blocks(Rq * C), 256, 0, STREAM>>>(dx1, c.qMask, Rq, C);
  GK(cudaMemcpyAsync(dact, dx1, Rq * C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
}

// a stack of blocks with its pair logits: LN (scale only) of the atom pair, one projection to blocks * heads (or a norm
// and a projection a block: pairNormPerBlock), each block's [subsets, H, Q, K]
struct AtomStack {
  std::vector<AtomBlock> blocks;
  LayerNorm pn; Linear proj;                        // shared
  std::vector<LayerNorm> pns; std::vector<Linear> projs;   // per block
  bool perBlock = false;
  int C = 0, Cp = 0, H = 0, D = 0;
};
// [rows = subsets Q K, nb H] <-> pl[nb][subsets, H, Q, K] in one launch
__global__ void atomLogitsAllK(real* __restrict__ flat, real* __restrict__ pl, int subsets, int H, int Q, int K,
                               int nb, bool back) {
  const size_t total = (size_t)nb * subsets * H * Q * K;
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= total) return;
  if (back) {
    const int bh = (int)(t % (nb * H)), b = bh / H, h = bh % H;
    const size_t row = t / (nb * H);
    const int k = (int)(row % K); const size_t sq = row / K; const int q = (int)(sq % Q), s = (int)(sq / Q);
    flat[t] = pl[((((size_t)b * subsets + s) * H + h) * Q + q) * K + k];
    return;
  }
  const int k = (int)(t % K); size_t r = t / K;
  const int q = (int)(r % Q); r /= Q;
  const int h = (int)(r % H); r /= H;
  const int s = (int)(r % subsets), b = (int)(r / subsets);
  const size_t row = ((size_t)s * Q + q) * K + k;
  pl[t] = flat[row * nb * H + (size_t)b * H + h];
}
struct StackRun { std::vector<real*> acts; real* pl = nullptr; real* pn = nullptr; size_t Rq = 0; };
inline void stackLogits(AtomStack& st, const AtomCtx& c, const real* pair, real* pn, real* pl) {
  const int nb = (int)st.blocks.size(), H = st.H;
  const size_t rows = (size_t)c.subsets * c.Q * c.K, per = (size_t)c.subsets * H * c.Q * c.K;
  Scratch scratch;
  if (st.perBlock) {
    real* flat = ARENA.get(rows * H);
    for (int b = 0; b < nb; ++b) {
      Scratch sc;
      lnForward(st.pns[b], pair, pn, rows);
      st.projs[b].forward(pn, flat, rows);
      atomLogitsAllK<<<blocks(per), 256, 0, STREAM>>>(flat, pl + b * per, c.subsets, H, c.Q, c.K, 1, false);
    }
  } else {
    lnForward(st.pn, pair, pn, rows);
    real* flat = ARENA.get(rows * nb * H);
    st.proj.forward(pn, flat, rows);
    atomLogitsAllK<<<blocks(nb * per), 256, 0, STREAM>>>(flat, pl, c.subsets, H, c.Q, c.K, nb, false);
  }
}
inline void stackLogitsBackward(AtomStack& st, const AtomCtx& c, const real* pair, const real* dpl, real* dpair) {
  Scratch scratch;
  const int nb = (int)st.blocks.size(), H = st.H;
  const size_t rows = (size_t)c.subsets * c.Q * c.K, per = (size_t)c.subsets * H * c.Q * c.K;
  if (st.perBlock) {
    real* dflat = ARENA.get(rows * H);
    for (int b = 0; b < nb; ++b) {
      Scratch sc;
      real* pn = ARENA.get(rows * st.Cp);
      LnSave ls = lnForward(st.pns[b], pair, pn, rows);
      atomLogitsAllK<<<blocks(per), 256, 0, STREAM>>>(dflat, const_cast<real*>(dpl) + b * per, c.subsets, H, c.Q, c.K, 1, true);
      real* d1 = ARENA.get(rows * st.Cp);
      st.projs[b].backward(pn, dflat, d1, rows);
      diffLnBackward(st.pns[b], ls, d1, dpair, rows, true);
    }
  } else {
    real* dflat = ARENA.get(rows * nb * H);
    atomLogitsAllK<<<blocks(nb * per), 256, 0, STREAM>>>(dflat, const_cast<real*>(dpl), c.subsets, H, c.Q, c.K, nb, true);
    real* pn = ARENA.get(rows * st.Cp);
    LnSave ls = lnForward(st.pn, pair, pn, rows);
    real* dpn = ARENA.get(rows * st.Cp);
    st.proj.backward(pn, dflat, dpn, rows);
    diffLnBackward(st.pn, ls, dpn, dpair, rows, true);
  }
}
struct StackPre { std::vector<BlockPre> b; real* pl = nullptr; };
struct StackGrads { std::vector<BlockGrads> b; real* dpl = nullptr; };
inline StackPre stackPre(AtomStack& st, const AtomCtx& c, const real* pair) {
  const int nb = (int)st.blocks.size();
  const size_t Rq = (size_t)c.subsets * c.Q, Rk = (size_t)c.subsets * c.K, rows = Rq * c.K,
               per = (size_t)c.subsets * st.H * c.Q * c.K;
  StackPre p;
  p.pl = ARENA.get(per * nb);
  { Scratch sc; real* pn = ARENA.get(rows * st.Cp); stackLogits(st, c, pair, pn, p.pl); }
  p.b.resize(nb);
  for (int i = 0; i < nb; ++i) {
    const AtomBlock& k = st.blocks[i];
    p.b[i].q = adaPre(k.lnQ, c.qCond, Rq);
    p.b[i].k = adaPre(k.lnK, c.kCond, Rk);
    p.b[i].f = adaPre(k.lnF, c.qCond, Rq);
    p.b[i].zg = azPre2(k.z1, k.z2, c.qCond, Rq);
  }
  return p;
}
inline StackGrads stackGrads(const AtomStack& st, const AtomCtx& c) {
  const int nb = (int)st.blocks.size(), C = st.C;
  const size_t Rq = (size_t)c.subsets * c.Q, Rk = (size_t)c.subsets * c.K, per = (size_t)c.subsets * st.H * c.Q * c.K;
  StackGrads g;
  g.dpl = ARENA.zeros(per * nb);
  g.b.resize(nb);
  for (auto& x : g.b) {
    real* z = ARENA.zeros(6 * Rq * C + 2 * Rk * C);
    x.ssQ = z; x.ssF = z + 2 * Rq * C; x.zg = z + 4 * Rq * C; x.ssK = z + 6 * Rq * C;
  }
  return g;
}
inline void stackPreBackward(AtomStack& st, const AtomCtx& c, const real* pair, const StackPre& p, const StackGrads& g,
                             real* dqCond, real* dkCond, real* dpair) {
  const size_t Rq = (size_t)c.subsets * c.Q;
  stackLogitsBackward(st, c, pair, g.dpl, dpair);
  for (size_t i = 0; i < st.blocks.size(); ++i) {
    AtomBlock& k = st.blocks[i];
    adaPreBackward(k.lnQ, p.b[i].q, g.b[i].ssQ, dqCond);
    adaPreBackward(k.lnK, p.b[i].k, g.b[i].ssK, dkCond);
    adaPreBackward(k.lnF, p.b[i].f, g.b[i].ssF, dqCond);
    azPre2Backward(k.z1, k.z2, c.qCond, g.b[i].zg, Rq, dqCond);
  }
}
inline void stackForward(AtomStack& st, const AtomCtx& c, const real* pair, const real* act, real* out, StackRun& r,
                         const StackPre* pre = nullptr) {
  const int nb = (int)st.blocks.size(), H = st.H;
  const size_t Rq = (size_t)c.subsets * c.Q, rows = (size_t)c.subsets * c.Q * c.K,
               per = (size_t)(c.share ? c.share : c.subsets) * H * c.Q * c.K;
  r.Rq = Rq;
  r.acts.assign(nb + 1, nullptr);
  for (auto& p : r.acts) p = ARENA.get(Rq * st.C);
  if (pre) r.pl = pre->pl;
  else {
    r.pl = ARENA.get(per * nb);
    r.pn = ARENA.get(rows * st.Cp);
    stackLogits(st, c, pair, r.pn, r.pl);
  }
  GK(cudaMemcpyAsync(r.acts[0], act, Rq * st.C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  for (int b = 0; b < nb; ++b) { Scratch sc; atomForward(st.blocks[b], c, r.acts[b], r.pl + b * per, r.acts[b + 1], pre ? &pre->b[b] : nullptr); }
  GK(cudaMemcpyAsync(out, r.acts[nb], Rq * st.C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
}
inline void stackBackward(AtomStack& st, const AtomCtx& c, const real* pair, const StackRun& r, const real* dout, real* dact,
                          real* dqCond, real* dkCond, real* dpair, const StackPre* pre = nullptr, StackGrads* sg = nullptr) {
  Scratch scratch;
  const int nb = (int)st.blocks.size(), H = st.H;
  const size_t Rq = r.Rq, per = (size_t)(c.share ? c.share : c.subsets) * H * c.Q * c.K;
  real* dpl = sg ? sg->dpl : ARENA.zeros(per * nb);
  real* dx = cloneR(dout, Rq * st.C);
  real* tmp = ARENA.get(Rq * st.C);
  for (int b = nb; b-- > 0;) {
    Scratch sc;
    const BlockPre* bp = pre ? &pre->b[b] : nullptr;
    AtomSave s = atomForward(st.blocks[b], c, r.acts[b], r.pl + b * per, tmp, bp);
    atomBackward(st.blocks[b], c, s, r.pl + b * per, dx, dx, dqCond, dkCond, dpl + b * per, bp, sg ? &sg->b[b] : nullptr);
  }
  if (!sg) stackLogitsBackward(st, c, pair, dpl, dpair);
  GK(cudaMemcpyAsync(dact, dx, Rq * st.C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
}

// every parameter of an atom stack under `P` ("diffusion.encoder"), with its nb blocks
inline void forEachParam(AtomStack& st, const std::string& P, int nb, bool perBlock, bool chai, bool upGate,
                         const std::function<void(const std::string&, Param&, size_t)>& f, bool kqNorm = false,
                         bool noTransition2 = false) {
  const int C = st.C, Cp = st.Cp, H = st.H, HD = H * st.D, I = 2 * C;
  st.perBlock = perBlock;
  auto lin = [&](const std::string& n, Linear& l, int K, int N, const std::string& bias = "") {
    l.K = K; l.N = N; l.hasBias = !bias.empty(); l.w.fanIn = K; f(n, l.w, (size_t)K * N); if (!bias.empty()) f(bias, l.b, N);
  };
  if (perBlock) {
    st.pns.assign(nb, LayerNorm{}); st.projs.assign(nb, Linear{});
    for (int b = 0; b < nb; ++b) {
      st.pns[b].C = Cp; f(P + ".pairInputLayerNormScales." + std::to_string(b), st.pns[b].g, Cp);
      lin(P + ".pairLogitsProjections." + std::to_string(b), st.projs[b], Cp, H);
    }
  } else {
    st.pn.C = Cp; f(P + ".pairInputLayerNormScale", st.pn.g, Cp);
    lin(P + ".pairLogitsProjection", st.proj, Cp, nb * H);
  }
  st.blocks.assign(nb, AtomBlock{});
  auto ada = [&](const std::string& B, AdaLn& a) {
    a.C = C; a.Cc = C; a.chai = chai; a.xNorm.C = C;
    if (chai) a.xNorm.eps = 0.1f;
    if (!chai) { a.cNorm.C = C; f(B + "SingleCondLayerNormScale", a.cNorm.g, C); }
    lin(B + "SingleCondScaleWeights", a.scale, C, C, chai ? "" : B + "SingleCondScaleBias");
    lin(B + "SingleCondBias", a.shift, C, C);
  };
  for (int b = 0; b < nb; ++b) {
    AtomBlock& k = st.blocks[b];
    const std::string B = P + ".blocks." + std::to_string(b);
    k.C = C; k.H = H; k.D = st.D; k.I = I; k.hasUp = upGate;
    ada(B + ".q", k.lnQ); ada(B + ".k", k.lnK); ada(B + ".ffw", k.lnF);
    lin(B + ".qProjection", k.q, C, HD, B + ".qBias");
    lin(B + ".kProjection", k.k, C, HD);
    lin(B + ".vProjection", k.v, C, HD);
    lin(B + ".gatingQuery", k.gate, C, HD);
    k.kqNorm = kqNorm;
    if (kqNorm) {
      k.qn.C = HD; f(B + ".queryLayerNormScale", k.qn.g, HD); f(B + ".queryLayerNormOffset", k.qn.b, HD);
      k.kn.C = HD; f(B + ".keyLayerNormScale", k.kn.g, HD); f(B + ".keyLayerNormOffset", k.kn.b, HD);
    }
    if (noTransition2) { k.z1.identity = true; k.z1.proj.N = C; }
    else lin(B + ".Transition2", k.z1.proj, HD, C);
    lin(B + ".AdaptiveZeroCondWeights", k.z1.gate, C, C, B + ".AdaptiveZeroCondBias");
    k.z1.mult = noTransition2 ? 2 : 1;
    lin(B + ".ffwTransition1", k.t1, C, 2 * I);
    if (upGate) lin(B + ".ffwAToB", k.up, C, I);
    lin(B + ".ffwTransition2", k.z2.proj, I, C);
    lin(B + ".ffwAdaptiveZeroCondWeights", k.z2.gate, C, C, B + ".ffwAdaptiveZeroCondBias");
  }
}

}  // namespace af3
}  // namespace grad
