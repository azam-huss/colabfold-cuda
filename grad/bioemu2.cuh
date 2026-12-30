// BioEmu2's trunk for training (bioemu2/src/trunk.cuh is the reading: network/bioemu2.py's trunk_pass): Boltz's
// modules on the vendor's PyTorch layouts ((out, in), stacked [layers, ...] - a parameter here is one layer's slice,
// named "<tensor>@<layer>"):
//
//   MSA layer:   m += PWA(m, z)  (no mask);  m += T(m);  z += OPM(m) / valid rows + b;
//                z += triangle out (z);  z += triangle in (z);  z += T(z)
//   PairMixer:   z += triangle out;  z += triangle in;  z += T(z)
//   T(x) = fc3(silu(fc1 LN(x)) * fc2 LN(x)), no biases;  triangles blocked a | b, no mask, the incoming form
//   sum_k a_ki b_kj (Boltz's), every Linear bias-free but the outer product's output
#pragma once
#include "af3.cuh"

namespace grad {
namespace bioemu2 {

struct BTransition {
  LayerNorm ln;
  Linear fc1, fc2, fc3;     // [I, C], [I, C], [Co, I] (out, in)
  int C = 0, I = 0, Co = 0;
};
struct BtSave {
  LnSave ln;
  real *xn = nullptr, *h1 = nullptr, *h2 = nullptr, *g = nullptr, *W = nullptr;
  size_t rows = 0;
  void *xb = nullptr, *hb = nullptr, *gb = nullptr, *Wb = nullptr;
  bool bf = false, contig12 = false;
};
__global__ void siluMulK(const real* a, const real* b, real* y, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < n) y[t] = a[t] / (1 + exp(-a[t])) * b[t];
}
__global__ void siluMulBwdK(const real* a, const real* b, const real* dy, real* da, real* db, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  real s = 1 / (1 + exp(-a[t]));
  da[t] = dy[t] * b[t] * (s + a[t] * s * (1 - s));
  db[t] = dy[t] * a[t] * s;
}
#ifndef GRAD_F64
inline bool lnRegCovers(int C) {
  if (C <= 0 || C % 32 != 0) return false;
  const int n = C / 32;
  return n <= 8 || n == 10 || n == 12 || n == 14;
}
inline const bf* asBfIn(const bf* x, size_t) { return x; }
inline const bf* asBfIn(const float* x, size_t n) { return toBf(x, n); }

// BF16: LN -> bf16, [fc1; fc2] packed into one bf16 GEMM, vectorised swigluBf, bf16 fc3 GEMM
inline BtSave btForwardBf(const BTransition& t, const real* x, real* out, size_t rows, bool saveLnBf = false) {
  BtSave s{}; s.rows = rows; s.bf = true;
  bf* xb = bfGet(rows * t.C);
  s.ln = lnForward(t.ln, x, xb, rows, saveLnBf);
  const size_t ic = (size_t)t.I * t.C;
  s.contig12 = t.fc1.trans && t.fc2.trans && !t.fc1.hasBias && !t.fc2.hasBias && (ic % 2 == 0);
  bf* hb = bfGet(rows * 2 * t.I);
  bf* W = nullptr;
  if (s.contig12) {
    W = bfGet(2 * ic);
    toBf(t.fc1.w.w, W, ic);
    toBf(t.fc2.w.w, W + ic, ic);
    mmBTBf(xb, W, hb, (int)rows, 2 * t.I, t.C);
  } else {
    const Linear* roles[2] = {&t.fc1, &t.fc2};
    bf* bias = nullptr;
    W = packLinears(roles, 2, &bias);
    if (bias) ltLinear(xb, W, false, bias, false, hb, (int)rows, t.C, 2 * t.I, 0.f);
    else mmBf(xb, W, hb, (int)rows, t.C, 2 * t.I);
  }
  bf* gb = bfGet(rows * t.I);
  swigluBf(hb, gb, rows, t.I);
  linearFwdBf(t.fc3, gb, out, rows, 1.f);
  s.xb = xb; s.hb = hb; s.gb = gb; s.Wb = W;
  return s;
}
template <class PD>
inline void btBackwardBf(BTransition& t, const BtSave& s, const PD* dout, PD* dx) {
  Scratch scratch;
  const size_t rows = s.rows, ic = (size_t)t.I * t.C;
  const bf *xb = static_cast<const bf*>(s.xb), *hb = static_cast<const bf*>(s.hb),
           *gb = static_cast<const bf*>(s.gb), *W = static_cast<const bf*>(s.Wb);
  const bf* db = asBfIn(dout, rows * t.Co);
  bf* dgb = bfGet(rows * t.I);
  linearBwdBf(t.fc3, gb, db, dgb, rows);
  bf* dhb = bfGet(rows * 2 * t.I);
  swigluBwdBf(hb, dgb, dhb, rows, t.I);
  if (s.contig12) {
    if (t.fc1.w.g || t.fc2.w.g) {
      Scratch sc;
      real* dW = ARENA.get(2 * ic);
      mmATBf(dhb, xb, dW, (int)rows, 2 * t.I, t.C, 0.f);
      if (t.fc1.w.g) add(t.fc1.w.g, dW, ic);
      if (t.fc2.w.g) add(t.fc2.w.g, dW + ic, ic);
    }
    bf* dxn = bfGet(rows * t.C);
    mmBf(dhb, W, dxn, (int)rows, 2 * t.I, t.C);
    lnBackward(t.ln, s.ln, dxn, dx, rows, true);
  } else {
    const Linear* roles[2] = {&t.fc1, &t.fc2};
    for (int r = 0; r < 2; ++r)
      if (roles[r]->hasBias) colSumBf(roles[r]->b.g, dhb + r * t.I, rows, t.I, 2 * t.I);
    if (t.fc1.w.g || t.fc2.w.g) {
      Scratch sc;
      real* dW = ARENA.get((size_t)t.C * 2 * t.I);
      mmATBf(xb, dhb, dW, (int)rows, t.C, 2 * t.I, 0.f);
      unpackLinearGrads(roles, 2, dW);
    }
    bf* dxn = bfGet(rows * t.C);
    mmBTBf(dhb, W, dxn, (int)rows, t.C, 2 * t.I);
    lnBackward(t.ln, s.ln, dxn, dx, rows, true);
  }
}
#endif
// out (+)= T(x)
inline BtSave btForward(const BTransition& t, const real* x, real* out, size_t rows, bool saveLnBf = false) {
#ifndef GRAD_F64
  if (BF16) return btForwardBf(t, x, out, rows, saveLnBf);
#endif
  (void)saveLnBf;
  BtSave s{}; s.rows = rows;
  s.xn = ARENA.get(rows * t.C);
  s.ln = lnForward(t.ln, x, s.xn, rows);
  const size_t ic = (size_t)t.I * t.C;
  s.contig12 = t.fc1.trans && t.fc2.trans && !t.fc1.hasBias && !t.fc2.hasBias;
  if (s.contig12) {
    s.W = ARENA.get(2 * ic);
    GK(cudaMemcpyAsync(s.W, t.fc1.w.w, ic * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    GK(cudaMemcpyAsync(s.W + ic, t.fc2.w.w, ic * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    s.h1 = ARENA.get(rows * 2 * t.I);
    mmBT(s.xn, s.W, s.h1, (int)rows, 2 * t.I, t.C);
    s.g = ARENA.get(rows * t.I);
    swigluK<<<blocks(rows * t.I), 256, 0, STREAM>>>(s.h1, s.g, rows, t.I);
    t.fc3.forward(s.g, out, rows, 1);
    return s;
  }
  s.h1 = ARENA.get(rows * t.I); s.h2 = ARENA.get(rows * t.I);
  t.fc1.forward(s.xn, s.h1, rows); t.fc2.forward(s.xn, s.h2, rows);
  s.g = ARENA.get(rows * t.I);
  siluMulK<<<blocks(rows * t.I), 256, 0, STREAM>>>(s.h1, s.h2, s.g, rows * t.I);
  t.fc3.forward(s.g, out, rows, 1);
  return s;
}
#ifndef GRAD_F64
inline void btBackward(BTransition& t, const BtSave& s, const bf* dout, bf* dx) { btBackwardBf(t, s, dout, dx); }
#endif
inline void btBackward(BTransition& t, const BtSave& s, const real* dout, real* dx) {
#ifndef GRAD_F64
  if (s.bf) { btBackwardBf(t, s, dout, dx); return; }
#endif
  Scratch scratch;
  const size_t rows = s.rows, ic = (size_t)t.I * t.C;
  real* dg = ARENA.get(rows * t.I);
  t.fc3.backward(s.g, dout, dg, rows);
  real* dxn = ARENA.get(rows * t.C);
  if (s.contig12) {
    real* dh = ARENA.get(rows * 2 * t.I);
    swigluBwdK<<<blocks(rows * t.I), 256, 0, STREAM>>>(s.h1, dg, dh, rows, t.I);
    if (t.fc1.w.g || t.fc2.w.g) {
      Scratch sc;
      real* dW = ARENA.get(2 * ic);
      mmAT(dh, s.xn, dW, (int)rows, 2 * t.I, t.C, 0.f);
      if (t.fc1.w.g) add(t.fc1.w.g, dW, ic);
      if (t.fc2.w.g) add(t.fc2.w.g, dW + ic, ic);
    }
    mm(dh, s.W, dxn, (int)rows, 2 * t.I, t.C);
  } else {
    real *d1 = ARENA.get(rows * t.I), *d2 = ARENA.get(rows * t.I);
    siluMulBwdK<<<blocks(rows * t.I), 256, 0, STREAM>>>(s.h1, s.h2, dg, d1, d2, rows * t.I);
    t.fc1.backward(s.xn, d1, dxn, rows);
    t.fc2.backward(s.xn, d2, dxn, rows, true);
  }
  lnBackward(t.ln, s.ln, dxn, dx, rows, true);
}

// the pair half every layer has
struct PairHalf { TriMul out, in; BTransition tr; };
struct PairHalfSave { TriMulSave o, i; BtSave t; real *z1 = nullptr, *z2 = nullptr; };
inline PairHalfSave pairHalfForward(PairHalf& p, const real* z, const real* ones, real* zOut, int T) {
  const int C = p.out.C; const size_t P = (size_t)T * T;
  PairHalfSave s{};
  s.z1 = ARENA.get(P * C);
  s.o = triMulForward(p.out, z, ones, s.z1, T, Resid{z});
#ifndef GRAD_F64
  if (BF16 && zOut != z) {
    s.i = triMulForward(p.in, s.z1, ones, zOut, T, Resid{s.z1});
    s.t = btForward(p.tr, zOut, zOut, P, true);
    return s;
  }
#endif
  s.z2 = ARENA.get(P * C);
  s.i = triMulForward(p.in, s.z1, ones, s.z2, T, Resid{s.z1});
  GK(cudaMemcpyAsync(zOut, s.z2, P * C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  s.t = btForward(p.tr, s.z2, zOut, P);
  return s;
}
#ifndef GRAD_F64
inline void pairHalfBackward(PairHalf& p, const PairHalfSave& s, const real* ones, const bf* dzOut, bf* dz) {
  const int C = p.out.C; const size_t P = s.t.rows;
  if (dz != dzOut) GK(cudaMemcpyAsync(dz, dzOut, P * C * sizeof(bf), cudaMemcpyDeviceToDevice, STREAM));
  btBackward(p.tr, s.t, dz, dz);
  triMulBackward(p.in, s.i, ones, dz, dz);
  triMulBackward(p.out, s.o, ones, dz, dz);
}
#endif
// dzOut -> dz (written; may alias)
inline void pairHalfBackward(PairHalf& p, const PairHalfSave& s, const real* ones, const real* dzOut, real* dz) {
  const int C = p.out.C; const size_t P = (size_t)s.t.rows;
#ifndef GRAD_F64
  if (s.t.bf && s.i.bf && s.o.bf && lnRegCovers(C)) {
    Scratch sc;
    bf* dpb = toBf(dzOut, P * C);
    pairHalfBackward(p, s, ones, dpb, dpb);
    bfToFK<<<blocks(P * C), 256, 0, STREAM>>>(dpb, dz, P * C);
    return;
  }
#endif
  if (dz != dzOut) GK(cudaMemcpyAsync(dz, dzOut, P * C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  btBackward(p.tr, s.t, dz, dz);
  triMulBackward(p.in, s.i, ones, dz, dz);
  triMulBackward(p.out, s.o, ones, dz, dz);
}

struct MsaLayer {
  af3::Pwa pwa;
  BTransition msaTr;
  Opm opm;
  PairHalf pair;
};
struct MsaLayerSave { af3::PwaSave pwa; BtSave tr; OpmSave opm; PairHalfSave ph; real *m1 = nullptr, *z1 = nullptr; };
#ifndef GRAD_F64
inline bool msaLayerBfReady(const MsaLayer& l) {
  const int Cm = l.pwa.Cm, C = l.pair.out.C, H = l.pwa.H, HD = H * l.pwa.D;
  return BF16 && lnRegCovers(Cm) && lnRegCovers(C) && !l.opm.grouped && l.opm.O % 8 == 0 && ((Cm | C | H | HD) % 2 == 0);
}
inline bool msaSaveBfReady(const MsaLayer& l, const MsaLayerSave& s) {
  return s.pwa.bf && s.tr.bf && s.opm.bf && s.ph.t.bf && s.ph.i.bf && s.ph.o.bf &&
         lnRegCovers(l.pwa.Cm) && lnRegCovers(l.pair.out.C);
}
#endif
inline MsaLayerSave msaLayerForward(MsaLayer& l, const real* m, const real* z, const real* ones, real* mOut, real* zOut,
                                    int S, int T) {
  const int Cm = l.pwa.Cm, C = l.pair.out.C;
  const size_t R = (size_t)S * T, P = (size_t)T * T;
  MsaLayerSave s{};
#ifndef GRAD_F64
  if (BF16 && mOut != m) {
    GK(cudaMemcpyAsync(mOut, m, R * Cm * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    s.pwa = af3::pwaForward(l.pwa, m, nullptr, nullptr, z, mOut, S, T);
    s.tr = btForward(l.msaTr, mOut, mOut, R, true);
    s.z1 = af3::cloneR(z, P * C);
    s.opm = opmForward(l.opm, mOut, nullptr, s.z1, S, T);
    s.ph = pairHalfForward(l.pair, s.z1, ones, zOut, T);
    return s;
  }
#endif
  s.m1 = af3::cloneR(m, R * Cm);
  s.pwa = af3::pwaForward(l.pwa, m, nullptr, nullptr, z, s.m1, S, T);
  GK(cudaMemcpyAsync(mOut, s.m1, R * Cm * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  s.tr = btForward(l.msaTr, s.m1, mOut, R);
  s.z1 = af3::cloneR(z, P * C);
  s.opm = opmForward(l.opm, mOut, nullptr, s.z1, S, T);
  s.ph = pairHalfForward(l.pair, s.z1, ones, zOut, T);
  return s;
}
#ifndef GRAD_F64
inline void msaLayerBackward(MsaLayer& l, const MsaLayerSave& s, const real* ones, const bf* dmOut, const bf* dzOut,
                             bf* dm, bf* dz, int S, int T) {
  const int Cm = l.pwa.Cm;
  const size_t R = (size_t)S * T;
  (void)T;
  pairHalfBackward(l.pair, s.ph, ones, dzOut, dz);
  if (dm != dmOut) GK(cudaMemcpyAsync(dm, dmOut, R * Cm * sizeof(bf), cudaMemcpyDeviceToDevice, STREAM));
  opmBackward(l.opm, s.opm, nullptr, dz, dm);
  btBackward(l.msaTr, s.tr, dm, dm);
  af3::pwaBackward(l.pwa, s.pwa, nullptr, dm, dm, dz);
}
#endif
inline void msaLayerBackward(MsaLayer& l, const MsaLayerSave& s, const real* ones, const real* dmOut, const real* dzOut,
                             real* dm, real* dz, int S, int T) {
  const int Cm = l.pwa.Cm, C = l.pair.out.C;
  const size_t R = (size_t)S * T, P = (size_t)T * T;
#ifndef GRAD_F64
  if (msaSaveBfReady(l, s)) {
    Scratch sc;
    bf *dmb = toBf(dmOut, R * Cm), *dpb = toBf(dzOut, P * C);
    msaLayerBackward(l, s, ones, dmb, dpb, dmb, dpb, S, T);
    bfToFK<<<blocks(R * Cm), 256, 0, STREAM>>>(dmb, dm, R * Cm);
    bfToFK<<<blocks(P * C), 256, 0, STREAM>>>(dpb, dz, P * C);
    return;
  }
#endif
  (void)C; (void)P;
  pairHalfBackward(l.pair, s.ph, ones, dzOut, dz);
  if (dm != dmOut) GK(cudaMemcpyAsync(dm, dmOut, R * Cm * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
  opmBackward(l.opm, s.opm, nullptr, dz, dm);                          // z1 = z + OPM(mOut)
  btBackward(l.msaTr, s.tr, dm, dm);
  af3::pwaBackward(l.pwa, s.pwa, nullptr, dm, dm, dz);
}

// names: the vendor's, a layer's slice "<tensor>@<l>"; dims from the caller (C 256, Cm 128, 8 heads of 32, ...)
using ParamFn = std::function<void(const std::string&, Param&, size_t)>;
inline void triParams(TriMul& t, const std::string& p, int l, int C, bool outgoing, const ParamFn& f) {
  const std::string L = "@" + std::to_string(l);
  auto lin = [&](const std::string& n, Linear& x, int K, int N) { x.K = K; x.N = N; x.trans = true; x.hasBias = false; f(p + n + L, x.w, (size_t)K * N); };
  t.C = C; t.I = C; t.outgoing = outgoing; t.interleaved = false; t.swapAB = !outgoing; t.masked = false;
  t.lnIn.C = C; f(p + "norm_in/weight" + L, t.lnIn.g, C); f(p + "norm_in/bias" + L, t.lnIn.b, C);
  t.lnCenter.C = C; f(p + "norm_out/weight" + L, t.lnCenter.g, C); f(p + "norm_out/bias" + L, t.lnCenter.b, C);
  lin("p_in/weight", t.proj, C, 2 * C);
  lin("g_in/weight", t.gate, C, 2 * C);
  lin("p_out/weight", t.out, C, C);
  lin("g_out/weight", t.gating, C, C);
}
inline void trParams(BTransition& t, const std::string& p, int l, int C, int I, int Co, const ParamFn& f) {
  const std::string L = "@" + std::to_string(l);
  t.C = C; t.I = I; t.Co = Co;
  t.ln.C = C; f(p + "norm/weight" + L, t.ln.g, C); f(p + "norm/bias" + L, t.ln.b, C);
  auto lin = [&](const std::string& n, Linear& x, int K, int N) { x.K = K; x.N = N; x.trans = true; x.hasBias = false; f(p + n + L, x.w, (size_t)K * N); };
  lin("fc1/weight", t.fc1, C, I); lin("fc2/weight", t.fc2, C, I); lin("fc3/weight", t.fc3, I, Co);
}
inline void msaLayerParams(MsaLayer& m, const std::string& ml, int l, int Cm, int C, int H, int D, int Co, int Im, int Iz,
                           real validRows, const ParamFn& f) {
  const std::string L = "@" + std::to_string(l);
  const std::string pw = ml + "pair_weighted_averaging/";
  auto lin = [&](const std::string& n, Linear& x, int K, int N) { x.K = K; x.N = N; x.trans = true; x.hasBias = false; f(n + L, x.w, (size_t)K * N); };
  af3::Pwa& a = m.pwa;
  a.Cm = Cm; a.Cz = C; a.H = H; a.D = D; a.noKeyMask = true;
  a.ln.C = Cm; f(pw + "norm_m/weight" + L, a.ln.g, Cm); f(pw + "norm_m/bias" + L, a.ln.b, Cm);
  a.pn.C = C; f(pw + "norm_z/weight" + L, a.pn.g, C); f(pw + "norm_z/bias" + L, a.pn.b, C);
  lin(pw + "proj_z/weight", a.logits, C, H);
  lin(pw + "proj_m/weight", a.v, Cm, H * D);
  lin(pw + "proj_g/weight", a.gate, Cm, H * D);
  lin(pw + "proj_o/weight", a.out, H * D, Cm);
  trParams(m.msaTr, ml + "msa_transition/", l, Cm, Im, Cm, f);
  const std::string op = ml + "outer_product_mean/";
  Opm& o = m.opm;
  o.C = Cm; o.O = Co; o.Cz = C; o.fused = true; o.fixedCount = validRows;
  o.ln.C = Cm; f(op + "norm/weight" + L, o.ln.g, Cm); f(op + "norm/bias" + L, o.ln.b, Cm);
  lin(op + "proj_ab/weight", o.proj, Cm, 2 * Co);
  f(op + "proj_o/weight" + L, o.wo, (size_t)Co * Co * C);       // (out, in): [C, Co Co] - transposed when loaded
  f(op + "proj_o/bias" + L, o.bo, C);
  triParams(m.pair.out, ml + "tri_mul_out/", l, C, true, f);
  triParams(m.pair.in, ml + "tri_mul_in/", l, C, false, f);
  trParams(m.pair.tr, ml + "z_transition/", l, C, Iz, C, f);
}
inline void mixerParams(PairHalf& p, const std::string& pm, int l, int C, int Iz, const ParamFn& f) {
  triParams(p.out, pm + "tri_mul_out/", l, C, true, f);
  triParams(p.in, pm + "tri_mul_in/", l, C, false, f);
  trParams(p.tr, pm + "transition_z/", l, C, Iz, C, f);
}

}  // namespace bioemu2
}  // namespace grad
