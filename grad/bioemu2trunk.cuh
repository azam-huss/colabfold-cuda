// BioEmu2's trunk for training (bioemu2/src/trunk.cuh is the forward it follows: network/bioemu2.py's
// input_embedder, trunk_init, trunk_pass and distogram):
//
//   s_inputs = [mean_atoms(relu(W q)) | one-hot res_type | profile | deletion_mean | one-hot pocket]   (455)
//     q: the per-atom features c through three windowed conditioned layers (the atom encoder, on the tape - tape.cuh
//        and bioemu2den.cuh's ops, its weights under input_embedder/)
//   s_init = W s_inputs + method[m];  z_init = W1 s_i + W2 s_j + method_pair[m_i] + method_pair[m_j] + relpos
//            + bonds W_b + the contact conditioning (a class's own vector, or an encoder of its threshold's Fourier features)
//   a pass: s = s_init + W LN(s_prev);  z = z_init + W LN(z_prev); four MSA layers over m = W msa_feat + W s_inputs, then
//           the PairMixer layers (bioemu2.cuh's)
//   distogram = W (z + z^T) + b
// Saved for the backward: each pass's s and z before its recycle, and each layer's inputs; a layer is replayed before
// its backward. The tape holds only the input embedder.
#pragma once
#include "bioemu2.cuh"
#include "bioemu2den.cuh"

namespace grad {
namespace be2 {

const std::string IE = "input_embedder/atom_attention_encoder/", SE = "sequence_embedder/";

// ---------------------------------------------------------------- the input embedder, on the tape
struct InputBatch {
  const int *start;                    // [T + 1]: each token's (contiguous) real atoms
  const int *resType, *pocket;         // [T]
  const real *profile, *delMean;       // [T, 33], [T]
};
__global__ void meanReluK(const real* h, const int* start, real* out, int T, int C, int ld) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * C) return;
  int i = t / C, c = t % C;
  real s = 0; int a0 = start[i], a1 = start[i + 1];
  for (int a = a0; a < a1; ++a) s += fmax(h[(size_t)a * C + c], (real)0);
  out[(size_t)i * ld + c] = s / ((real)(a1 - a0) + (real)1e-6);
}
__global__ void meanReluBK(const real* d, const real* h, const int* start, real* dh, int T, int C, int ld) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * C) return;
  int i = t / C, c = t % C;
  int a0 = start[i], a1 = start[i + 1];
  real g = d[(size_t)i * ld + c] / ((real)(a1 - a0) + (real)1e-6);
  for (int a = a0; a < a1; ++a) if (h[(size_t)a * C + c] > 0) dh[(size_t)a * C + c] += g;
}
__global__ void sInputsTailK(real* s, const int* resType, const real* profile, const real* delMean, const int* pocket, int T, int C0, int ld) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int W = 33 + 33 + 1 + 4;
  if (t >= (size_t)T * W) return;
  int i = t / W, k = t % W;
  real v;
  if (k < 33) v = resType[i] == k ? 1 : 0;
  else if (k < 66) v = profile[(size_t)i * 33 + (k - 33)];
  else if (k == 66) v = delMean[i];
  else v = pocket[i] == k - 67 ? 1 : 0;
  s[(size_t)i * ld + C0 + k] = v;
}
// general-CP multi-CTA slab reduction over the N * WK windowed atom pairs (CP == 16 uses bioemu2den.cuh's pairGeomPar16BK)
__global__ void trunkPairGeomBK(const real* __restrict__ g, const real* __restrict__ ref,
                                const int* __restrict__ uid, const int* __restrict__ pad,
                                real* gP, real* gD, real* gM, int N, int CP) {
  __shared__ real sh[5][8][32];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, c = blockIdx.y * 32 + lane;
  const size_t NW = (size_t)N * WK, per = (NW + gridDim.x - 1) / gridDim.x;
  const size_t t0 = (size_t)blockIdx.x * per, t1 = t0 + per < NW ? t0 + per : NW;
  real sp0 = 0, sp1 = 0, sp2 = 0, sd = 0, sm = 0;
  for (size_t t = t0 + w; t < t1; t += 8) {
    real d[3], inv, same;
    geomOf(ref, uid, pad, N, t, d, inv, same);
    if (same != 0 && c < CP) {
      const real gv = g[t * CP + c];
      sp0 += gv * d[0]; sp1 += gv * d[1]; sp2 += gv * d[2];
      sd += gv * inv; sm += gv;
    }
  }
  sh[0][w][lane] = sp0; sh[1][w][lane] = sp1; sh[2][w][lane] = sp2;
  sh[3][w][lane] = sd; sh[4][w][lane] = sm;
  __syncthreads();
  if (w == 0 && c < CP) {
    for (int q = 1; q < 8; ++q) {
      sp0 += sh[0][q][lane]; sp1 += sh[1][q][lane]; sp2 += sh[2][q][lane];
      sd += sh[3][q][lane]; sm += sh[4][q][lane];
    }
    if (gP) {
      addFxT(&gP[c * 3 + 0], sp0);
      addFxT(&gP[c * 3 + 1], sp1);
      addFxT(&gP[c * 3 + 2], sp2);
    }
    if (gD) addFxT(&gD[c], sd);
    if (gM) addFxT(&gM[c], sm);
  }
}
// s_inputs [T, Si] (a node), from the batch's atoms
inline Node* inputEmbedder(Graph& g, const InputBatch& ib, int Si) {
  Tape& t = g.t; Weights& W = g.W; const Batch& b = g.b;
  const int T = b.T, N = b.N;
  const std::string root = g.root;
  g.root = "";
  const int Ca = W.dim(IE + "proj_atom_continuous/weight", 0);
  Param &wC = W.get(IE + "proj_atom_continuous/weight"), &wE = W.get(IE + "embed_element/weight");
  Param* wn[4];
  for (int q = 0; q < 4; ++q) wn[q] = &W.get(IE + "embed_atom_name_chars_" + std::to_string(q) + "/weight");
  Node* c = t.custom(N, Ca, [&](Node* y) {
    atomFeatK<<<blocks((size_t)N * Ca), 256, 0, STREAM>>>(b.ref, b.charge, b.element, b.names, b.atomPad, wC.w, wE.w, wn[0]->w, wn[1]->w,
                                                          wn[2]->w, wn[3]->w, y->v, N, Ca);
  }, [=, wn0 = wn[0], wn1 = wn[1], wn2 = wn[2], wn3 = wn[3], pC = &wC, pE = &wE](Node* y) {
    { FxScope fxs({{pC->g, pC->n}, {pE->g, pE->n}, {wn0->g, wn0->n}, {wn1->g, wn1->n}, {wn2->g, wn2->n}, {wn3->g, wn3->n}});
      if (pC->g || pE->g || wn0->g || wn1->g || wn2->g || wn3->g)
        atomFeatBK<<<blocks((size_t)N * Ca), 256, 0, STREAM>>>(y->g, b.ref, b.charge, b.element, b.names, b.atomPad, pC->g, pE->g, wn0->g,
                                                               wn1->g, wn2->g, wn3->g, N, Ca); }
  });
  const int CP = W.dim(IE + "embed_atompair_ref_pos/weight", 0);
  Param &wP = W.get(IE + "embed_atompair_ref_pos/weight"), &wD = W.get(IE + "embed_atompair_ref_dist/weight"),
        &wM = W.get(IE + "embed_atompair_mask/weight");
  Node* geo = t.custom((size_t)N * WK, CP, [&](Node* y) {
    pairGeomK<<<blocks((size_t)N * WK), 256, 0, STREAM>>>(b.ref, b.uid, b.atomPad, wP.w, wD.w, wM.w, y->v, N, CP);
  }, [=, pP = &wP, pD = &wD, pM = &wM](Node* y) {
    if (!(pP->g || pD->g || pM->g) || N <= 0 || CP <= 0) return;
    if (CP == 16) {
      Scratch sc;
      const int G = (int)std::min<size_t>(((size_t)N * WK + 15) / 16, 256);
      real* part = ARENA.get((size_t)G * 80);
      pairGeomPar16BK<<<G, 256, 0, STREAM>>>(y->g, b.ref, b.uid, b.atomPad, part, N);
      addParts(pP->g, part, G, 48, 80, 0);
      addParts(pD->g, part, G, 16, 80, 48);
      addParts(pM->g, part, G, 16, 80, 64);
    } else {
      FxScope fxs({{pP->g, pP->n}, {pD->g, pD->n}, {pM->g, pM->n}});
      const unsigned gp = (unsigned)std::min<size_t>(blocks((size_t)N * WK, 64), 256);
      trunkPairGeomBK<<<dim3(gp, blocks(CP, 32)), 256, 0, STREAM>>>(y->g, b.ref, b.uid, b.atomPad, pP->g, pD->g, pM->g, N, CP);
    }
  });
  Node* rc = t.relu(c);
  Node* cq = t.linear(rc, W.get(IE + "c_to_p_trans_q_1/weight"), nullptr, CP);
  Node* ck = t.linear(rc, W.get(IE + "c_to_p_trans_k_1/weight"), nullptr, CP);
  Node* p2 = t.custom((size_t)N * WK, CP, [=](Node* y) {
    pairQKAddK<<<blocks((size_t)N * WK * CP), 256, 0, STREAM>>>(geo->v, cq->v, ck->v, y->v, N, CP);
  }, [=](Node* y) {
    tp::accK<<<blocks(y->n()), 256, 0, STREAM>>>(geo->g, y->g, y->n());
    const FixedSum fq(cq->g, cq->n()), fk(ck->g, ck->n());
    pairQKAddBK<<<blocks((size_t)N * WK * CP), 256, 0, STREAM>>>(y->g, cq->g, ck->g, N, CP, fq.fx(), fk.fx());
    fq.finish(); fk.finish();
  });
  Node* h = p2;
  for (int k : {1, 3, 5}) h = t.linear(t.relu(h), W.get(IE + "p_mlp_" + std::to_string(k) + "/weight"), nullptr, CP);
  Node* p = t.add(p2, h);
  const std::string a = "attention/attention_layer/pair_bias_attn/";
  const int Ha = W.dim(IE + "atom_encoder_layers_0/transformer_layer/" + a + "proj_z/weight", 0);
  Node* q = c;
  for (int i = 0; i < 3; ++i) {
    const std::string lp = IE + "atom_encoder_layers_" + std::to_string(i) + "/transformer_layer/";
    Node* pb = t.linear(t.layerNorm(p, &W.get(lp + a + "norm_z/weight"), nullptr), W.get(lp + a + "proj_z/weight"), nullptr, Ha);
    Node* bias = t.custom(windowBiasElements(N, Ha), 1, [=](Node* y) { winPermK<<<blocks((size_t)N * WK * Ha), 256, 0, STREAM>>>(pb->v, y->v, N, Ha, false); },
                          [=](Node* y) { winPermK<<<blocks((size_t)N * WK * Ha), 256, 0, STREAM>>>(y->g, pb->g, N, Ha, true); });
    Node* cond = layerCondition(g, c, lp, -1, 6 * Ca);
    q = conditioned(g, q, cond, lp, a, -1, bias, AttnShape{true, N, Ha, Ca / Ha, WK, b.atomPad});
  }
  const int A = W.dim(IE + "atom_to_token_trans_0/weight", 0);
  Node* hA = t.linear(q, W.get(IE + "atom_to_token_trans_0/weight"), nullptr, A);
  Node* sIn = t.custom(T, Si, [=](Node* y) {
    meanReluK<<<blocks((size_t)T * A), 256, 0, STREAM>>>(hA->v, ib.start, y->v, T, A, Si);
    sInputsTailK<<<blocks((size_t)T * 71), 256, 0, STREAM>>>(y->v, ib.resType, ib.profile, ib.delMean, ib.pocket, T, A, Si);
  }, [=](Node* y) {
    meanReluBK<<<blocks((size_t)T * A), 256, 0, STREAM>>>(y->g, hA->v, ib.start, hA->g, T, A, Si);
  });
  g.root = root;
  return sIn;
}

// ---------------------------------------------------------------- s_init, z_init, the passes, the distogram
struct TrunkBatch {
  const int *meth, *asym, *ent, *res, *sym, *cls;   // [T], [T]..., contact_class [T, T]
  const real *bonds, *thr;                          // [T, T]
  const int *msa, *hasDel, *paired;                 // [S, T]
  const real* delVal;                               // [S, T]
  int T, S;
  real validRows;
};
struct Trunk {
  Linear sInit, z1, z2, sRec, zRec, sProj, msaProj, dist;
  Param methEmb, methPair, bondW, ccEnc, ccEncB, unspec, unsel, fw, fb, rP, rT, rE, rC;
  LayerNorm sNorm, zNorm;
  std::vector<bioemu2::MsaLayer> msa;
  std::vector<bioemu2::PairHalf> mixers;
  int Si = 455, Cs = 384, C = 256, Cm = 128, B = 64;
};
// every parameter (the vendor's (out, in) names; a layer's slice "<tensor>@<l>")
inline void forEachParam(Trunk& m, int msaLayers, int mixers, int H, int D, int Co, int Im, int Iz, int Izm, real validRows,
                         int methods, const std::function<int(const std::string&, int)>& dim,
                         const std::function<void(const std::string&, Param&, size_t)>& f) {
  auto lin = [&](const std::string& n, Linear& x, int K, int N, const std::string& bias = "") {
    x.K = K; x.N = N; x.trans = true; x.hasBias = !bias.empty(); f(n, x.w, (size_t)K * N); if (x.hasBias) f(bias, x.b, N);
  };
  const int Si = m.Si, Cs = m.Cs, C = m.C, Cm = m.Cm;
  lin(SE + "s_init/weight", m.sInit, Si, Cs);
  lin(SE + "z_init_1/weight", m.z1, Si, C); lin(SE + "z_init_2/weight", m.z2, Si, C);
  f(SE + "method_conditioning/embedding/weight", m.methEmb, (size_t)methods * Cs);
  f(SE + "method_conditioning/pair_embedding/weight", m.methPair, (size_t)methods * C);
  f(SE + "token_bonds/weight", m.bondW, C);
  const std::string cc = SE + "contact_conditioning/";
  f(cc + "encoder/weight", m.ccEnc, (size_t)C * (4 + C)); f(cc + "encoder/bias", m.ccEncB, C);
  f(cc + "encoding_unspecified", m.unspec, C); f(cc + "encoding_unselected", m.unsel, C);
  f(cc + "fourier_embedding/proj/weight", m.fw, C); f(cc + "fourier_embedding/proj/bias", m.fb, C);
  const std::string rp = SE + "rel_pos/";
  f(rp + "embed_rel_pos/weight", m.rP, (size_t)dim(rp + "embed_rel_pos/weight", 0) * C);
  f(rp + "embed_rel_token/weight", m.rT, (size_t)dim(rp + "embed_rel_token/weight", 0) * C);
  f(rp + "embed_same_entity/weight", m.rE, C);
  f(rp + "embed_rel_chain/weight", m.rC, (size_t)dim(rp + "embed_rel_chain/weight", 0) * C);
  m.sNorm.C = Cs; f(SE + "s_norm/weight", m.sNorm.g, Cs); f(SE + "s_norm/bias", m.sNorm.b, Cs);
  m.zNorm.C = C; f(SE + "z_norm/weight", m.zNorm.g, C); f(SE + "z_norm/bias", m.zNorm.b, C);
  lin(SE + "s_recycle/weight", m.sRec, Cs, Cs); lin(SE + "z_recycle/weight", m.zRec, C, C);
  lin(SE + "msa_module/s_proj/weight", m.sProj, Si, Cm);
  lin(SE + "msa_module/msa_proj/weight", m.msaProj, 36, Cm);
  const std::string ml = SE + "msa_module/layers/", pm = SE + "pairmixer_module/layers/";
  m.msa.resize(msaLayers);
  for (int l = 0; l < msaLayers; ++l) bioemu2::msaLayerParams(m.msa[l], ml, l, Cm, C, H, D, Co, Im, Iz, validRows, f);
  m.mixers.resize(mixers);
  for (int l = 0; l < mixers; ++l) bioemu2::mixerParams(m.mixers[l], pm, l, C, Izm, f);
  lin("distogram_module/distogram/weight", m.dist, C, m.B, "distogram_module/distogram/bias");
}
// z_init fused in one write pass: outer sum + method pair + bonds + contact conditioning + relative position
// (a CTA per pair and 256-channel tile: cos evaluated cooperatively in shared memory when cls[ij] >= 2)
__global__ void zInitFwdK(real* __restrict__ z, const real* __restrict__ rows, const real* __restrict__ cols,
                          const int* __restrict__ meth, const real* __restrict__ mp, const real* __restrict__ bonds,
                          const real* __restrict__ wb, const int* __restrict__ cls, const real* __restrict__ thr,
                          const real* __restrict__ enc, const real* __restrict__ encB, const real* __restrict__ unspec,
                          const real* __restrict__ unsel, const real* __restrict__ fw, const real* __restrict__ fb,
                          const int* __restrict__ asym, const int* __restrict__ ent, const int* __restrict__ res,
                          const int* __restrict__ sym, const real* __restrict__ wP, const real* __restrict__ wT,
                          const real* __restrict__ wE, const real* __restrict__ wC, int T, int C) {
  __shared__ real shCos[256];
  const size_t ij = blockIdx.x;
  if (ij >= (size_t)T * T) return;
  const int tc = threadIdx.x, c = blockIdx.y * 256 + tc;
  const int i = (int)(ij / T), j = (int)(ij % T);
  const int k = cls[ij];
  real e = 0;
  if (k >= 2) {
    const int W = 4 + C;
    const real th = (thr[ij] - 4) / (real)16;
    const real* row = c < C ? enc + (size_t)c * W : nullptr;
    if (c < C) e = encB[c] + row[k - 2] + row[3] * th;
    for (int q0 = 0; q0 < C; q0 += 256) {
      shCos[tc] = (q0 + tc < C) ? cos(2 * (real)M_PI * (th * fw[q0 + tc] + fb[q0 + tc])) : (real)0;
      __syncthreads();
      const int bq = C - q0 < 256 ? C - q0 : 256;
      if (c < C)
        for (int dq = 0; dq < bq; ++dq) e += row[4 + q0 + dq] * shCos[dq];
      __syncthreads();
    }
  }
  if (c >= C) return;
  real v = mp[(size_t)meth[i] * C + c] + mp[(size_t)meth[j] * C + c] + bonds[ij] * wb[c];
  if (k == 0) v += unspec[c];
  else if (k == 1) v += unsel[c];
  else v += e;
  int dR, dT, dC; bool se;
  relRows(asym, ent, res, sym, i, j, dR, dT, dC, se);
  const real rlv = wP[(size_t)dR * C + c] + wT[(size_t)dT * C + c] + (se ? wE[c] : (real)0) + wC[(size_t)dC * C + c];
  z[ij * C + c] = ((rows[(size_t)i * C + c] + cols[(size_t)j * C + c]) + v) + rlv;
}
// relative-position backward reduced across pair slabs: hot rows held in scalar registers per channel
__global__ void trunkRelEmbBK(const real* __restrict__ d, const int* __restrict__ asym, const int* __restrict__ ent,
                              const int* __restrict__ res, const int* __restrict__ sym,
                              real* gP, real* gT, real* gE, real* gC, int T, int C) {
  __shared__ unsigned char shDR[16], shDT[16], shDC[16], shSE[16];
  const int tc = threadIdx.x, c = blockIdx.y * 256 + tc;
  const size_t P = (size_t)T * T, per = (P + gridDim.x - 1) / gridDim.x;
  const size_t ij0 = (size_t)blockIdx.x * per, ij1 = ij0 + per < P ? ij0 + per : P;
  if (ij0 >= ij1) return;
  real seSum = 0, sc0 = 0, sc1 = 0, sc2 = 0, sc3 = 0, sc4 = 0, sc5 = 0, st65 = 0, sp0 = 0, sp64 = 0, sp65 = 0;
  for (size_t base = ij0; base < ij1; base += 16) {
    const int len = ij1 - base < 16 ? (int)(ij1 - base) : 16;
    if (tc < len) {
      const size_t ij = base + tc;
      int dR, dT, dC; bool se;
      relRows(asym, ent, res, sym, (int)(ij / T), (int)(ij % T), dR, dT, dC, se);
      shDR[tc] = (unsigned char)dR; shDT[tc] = (unsigned char)dT;
      shDC[tc] = (unsigned char)dC; shSE[tc] = (unsigned char)se;
    }
    __syncthreads();
    if (c < C) {
      for (int p = 0; p < len; ++p) {
        const real g = d[(base + p) * C + c];
        const int dR = shDR[p], dT = shDT[p], dC = shDC[p];
        if (shSE[p]) seSum += g;
        if (dC == 0) sc0 += g;
        else if (dC == 1) sc1 += g;
        else if (dC == 2) sc2 += g;
        else if (dC == 3) sc3 += g;
        else if (dC == 4) sc4 += g;
        else sc5 += g;
        if (dT == 65) st65 += g;
        else if (gT) addFxT(&gT[(size_t)dT * C + c], g);
        if (dR == 0) sp0 += g;
        else if (dR == 64) sp64 += g;
        else if (dR == 65) sp65 += g;
        else if (gP) addFxT(&gP[(size_t)dR * C + c], g);
      }
    }
    __syncthreads();
  }
  if (c >= C) return;
  if (gE) addFxT(&gE[c], seSum);
  if (gC) {
    addFxT(&gC[0 * C + c], sc0); addFxT(&gC[1 * C + c], sc1); addFxT(&gC[2 * C + c], sc2);
    addFxT(&gC[3 * C + c], sc3); addFxT(&gC[4 * C + c], sc4); addFxT(&gC[5 * C + c], sc5);
  }
  if (gT) addFxT(&gT[(size_t)65 * C + c], st65);
  if (gP) {
    addFxT(&gP[0 * C + c], sp0);
    addFxT(&gP[(size_t)64 * C + c], sp64);
    addFxT(&gP[(size_t)65 * C + c], sp65);
  }
}
// flush up to 16 active (cls >= 2) pairs' outer product into genc[c, 4 + q] with coalesced 16x16 tiles
__device__ __forceinline__ void flushZInitAct(const real* __restrict__ d, const real* __restrict__ fw,
                                              const real* __restrict__ fb, real* genc, const size_t* actIdx,
                                              const real* actTh, real (*shG)[256], real (*shCos)[16], int nAct,
                                              int tc, int c0, int bc, int C, int W) {
  for (int a = 0; a < nAct; ++a)
    shG[a][tc] = (tc < bc) ? d[actIdx[a] * C + c0 + tc] : (real)0;
  __syncthreads();
  const int dc = tc >> 4, dq = tc & 15;
  for (int q0 = 0; q0 < C; q0 += 16) {
    if (dc < nAct && q0 + dq < C)
      shCos[dc][dq] = cos(2 * (real)M_PI * (actTh[dc] * fw[q0 + dq] + fb[q0 + dq]));
    __syncthreads();
    const int q = q0 + dq;
    if (q < C) {
      for (int cb = 0; cb < bc; cb += 16) {
        const int cc = cb + dc;
        if (cc < bc) {
          real s = 0;
          for (int a = 0; a < nAct; ++a) s += shG[a][cc] * shCos[a][dq];
          addFxT(&genc[(size_t)(c0 + cc) * W + 4 + q], s);
        }
      }
    }
    __syncthreads();
  }
}
// multi-CTA pair-slab backward for z_init's bond and contact-conditioning terms (method_pair uses dr + dc below)
__global__ void zInitTermsBK(const real* __restrict__ d, const real* __restrict__ bonds, const int* __restrict__ cls,
                             const real* __restrict__ thr, const real* __restrict__ fw, const real* __restrict__ fb,
                             real* gwb, real* genc, real* gencB, real* gun, real* gus, int T, int C) {
  __shared__ int shCls[16];
  __shared__ real shBonds[16], shThr[16];
  __shared__ unsigned shMask;
  __shared__ size_t actIdx[16];
  __shared__ real actTh[16];
  __shared__ int shNAct;
  __shared__ real shG[16][256];
  __shared__ real shCos[16][16];

  const int tc = threadIdx.x, c0 = blockIdx.y * 256, c = c0 + tc;
  const int bc = C - c0 < 256 ? C - c0 : 256;
  const int W = 4 + C;
  const size_t P = (size_t)T * T, per = (P + gridDim.x - 1) / gridDim.x;
  const size_t ij0 = (size_t)blockIdx.x * per, ij1 = ij0 + per < P ? ij0 + per : P;
  if (ij0 >= ij1) return;

  if (tc == 0) shNAct = 0;
  __syncthreads();

  real sb = 0, su = 0, ss = 0, se = 0, s3 = 0, sk0 = 0, sk1 = 0, sk2 = 0;
  for (size_t base = ij0; base < ij1; base += 16) {
    const int len = ij1 - base < 16 ? (int)(ij1 - base) : 16;
    if (tc < 32) {
      int k = 0;
      if (tc < len) {
        k = cls[base + tc];
        shCls[tc] = k;
        shBonds[tc] = bonds[base + tc];
        shThr[tc] = k >= 2 ? (thr[base + tc] - 4) / (real)16 : (real)0;
      }
      const unsigned m = __ballot_sync(~0u, tc < len && k >= 2);
      if (tc == 0) shMask = m;
    }
    __syncthreads();
    if (tc < bc) {
      for (int p = 0; p < len; ++p) {
        const real g = d[(base + p) * C + c];
        sb += shBonds[p] * g;
        const int k = shCls[p];
        if (k == 0) su += g;
        else if (k == 1) ss += g;
        else {
          const real th = shThr[p];
          se += g; s3 += g * th;
          if (k == 2) sk0 += g;
          else if (k == 3) sk1 += g;
          else if (k == 4) sk2 += g;
        }
      }
    }
    const unsigned mask = shMask;
    if (genc && mask) {
      const int chunkAct = __popc(mask);
      if (shNAct + chunkAct > 16) {
        flushZInitAct(d, fw, fb, genc, actIdx, actTh, shG, shCos, shNAct, tc, c0, bc, C, W);
        if (tc == 0) shNAct = 0;
        __syncthreads();
      }
      if (tc < 16 && (mask & (1u << tc))) {
        const int pos = shNAct + __popc(mask & ((1u << tc) - 1));
        actIdx[pos] = base + tc;
        actTh[pos] = shThr[tc];
      }
      __syncthreads();
      if (tc == 0) shNAct += chunkAct;
    }
    __syncthreads();
  }
  if (genc && shNAct > 0)
    flushZInitAct(d, fw, fb, genc, actIdx, actTh, shG, shCos, shNAct, tc, c0, bc, C, W);
  if (tc >= bc) return;
  if (gwb) addFxT(&gwb[c], sb);
  if (gun) addFxT(&gun[c], su);
  if (gus) addFxT(&gus[c], ss);
  if (gencB) addFxT(&gencB[c], se);
  if (genc) {
    addFxT(&genc[(size_t)c * W + 0], sk0);
    addFxT(&genc[(size_t)c * W + 1], sk1);
    addFxT(&genc[(size_t)c * W + 2], sk2);
    addFxT(&genc[(size_t)c * W + 3], s3);
  }
}
// multi-CTA pair-slab backward for the contact encoder's Fourier projection weights, reduced in block order via part
__global__ void zInitFourierBK(const real* __restrict__ d, const int* __restrict__ cls, const real* __restrict__ thr,
                               const real* __restrict__ enc, const real* __restrict__ fw, const real* __restrict__ fb,
                               real* __restrict__ part, int T, int C) {
  __shared__ size_t actIdx[64];
  __shared__ real actTh[64];
  __shared__ int actCnt;
  __shared__ real shD[256];

  const int tq = threadIdx.x, q = blockIdx.y * 256 + tq;
  const int W = 4 + C;
  const size_t P = (size_t)T * T, per = (P + gridDim.x - 1) / gridDim.x;
  const size_t ij0 = (size_t)blockIdx.x * per, ij1 = ij0 + per < P ? ij0 + per : P;
  if (ij0 >= ij1) {
    if (q < C) { part[(size_t)blockIdx.x * 2 * C + q] = 0; part[(size_t)blockIdx.x * 2 * C + C + q] = 0; }
    return;
  }

  const real fwq = q < C ? fw[q] : (real)0, fbq = q < C ? fb[q] : (real)0;
  real a = 0, b = 0;
  for (size_t base = ij0; base < ij1; base += 64) {
    const int len = ij1 - base < 64 ? (int)(ij1 - base) : 64;
    if (tq < 32) {
      const unsigned m0 = __ballot_sync(~0u, tq < len && cls[base + tq] >= 2);
      if (m0 & (1u << tq)) {
        const int pos = __popc(m0 & ((1u << tq) - 1));
        actIdx[pos] = base + tq;
        actTh[pos] = (thr[base + tq] - 4) / (real)16;
      }
      const int n0 = __popc(m0), i1 = tq + 32;
      const unsigned m1 = __ballot_sync(~0u, i1 < len && cls[base + i1] >= 2);
      if (m1 & (1u << tq)) {
        const int pos = n0 + __popc(m1 & ((1u << tq) - 1));
        actIdx[pos] = base + i1;
        actTh[pos] = (thr[base + i1] - 4) / (real)16;
      }
      if (tq == 0) actCnt = n0 + __popc(m1);
    }
    __syncthreads();
    const int cnt = actCnt;
    for (int p = 0; p < cnt; ++p) {
      const size_t ij = actIdx[p];
      const real th = actTh[p];
      real e = 0;
      for (int c0 = 0; c0 < C; c0 += 256) {
        shD[tq] = (c0 + tq < C) ? d[ij * C + c0 + tq] : (real)0;
        __syncthreads();
        const int bc = C - c0 < 256 ? C - c0 : 256;
        if (q < C)
          for (int dc = 0; dc < bc; ++dc) e += shD[dc] * enc[(size_t)(c0 + dc) * W + 4 + q];
        __syncthreads();
      }
      if (q < C) {
        const real s = -e * sin(2 * (real)M_PI * (th * fwq + fbq)) * 2 * (real)M_PI;
        a += s * th;
        b += s;
      }
    }
    __syncthreads();
  }
  if (q < C) {
    part[(size_t)blockIdx.x * 2 * C + q] = a;
    part[(size_t)blockIdx.x * 2 * C + C + q] = b;
  }
}
// drows[a] = sum_o d[a, o], dcols[a] = sum_o d[o, a]: 8 warps split o per (a, 32-channel tile), deterministic reduction
__global__ void outerBK(const real* __restrict__ d, real* __restrict__ dr, real* __restrict__ dc, int T, int C) {
  __shared__ real sr[8][32], sk[8][32];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const int c = blockIdx.x * 32 + lane, a = blockIdx.y;
  real r = 0, k = 0;
  if (c < C) {
    for (int o = w; o < T; o += 8) {
      r += d[((size_t)a * T + o) * C + c];
      k += d[((size_t)o * T + a) * C + c];
    }
  }
  sr[w][lane] = r; sk[w][lane] = k;
  __syncthreads();
  if (w == 0 && c < C) {
    for (int q = 1; q < 8; ++q) { r += sr[q][lane]; k += sk[q][lane]; }
    dr[(size_t)a * C + c] = r;
    dc[(size_t)a * C + c] = k;
  }
}
// sum_{i, j} (mp[meth[i]] + mp[meth[j]])'s gradient from dr = sum_j d[i, j] and dc = sum_i d[i, j]
__global__ void methPairBK(const real* __restrict__ dr, const real* __restrict__ dc, const int* __restrict__ meth,
                           real* gmp, int T, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < (size_t)T * C) addFxT(&gmp[(size_t)meth[t / C] * C + t % C], dr[t] + dc[t]);
}
// the method rows of s_init, and back
__global__ void methAddK(real* s, const int* meth, const real* emb, int T, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < (size_t)T * C) s[t] += emb[(size_t)meth[t / C] * C + t % C];
}
__global__ void methAddBK(const real* d, const int* meth, real* g, int T, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < (size_t)T * C) addFxT(&g[(size_t)meth[t / C] * C + t % C], d[t]);
}
// the MSA's 36 feature columns [S T, 36]: one-hot msa (33) | has_deletion | deletion_value | paired (an input)
__global__ void msaFeatK(const int* msa, const int* hasDel, const real* delVal, const int* paired, real* F, size_t rows) {
  size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  real* f = F + r * 36;
  for (int k = 0; k < 36; ++k) f[k] = 0;
  f[msa[r]] = 1; f[33] = hasDel[r]; f[34] = delVal[r]; f[35] = paired[r];
}
__global__ void addRowsK(real* m, const real* sp, size_t rows, int T, int C) {    // m[s, i] += sp[i]
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < rows * C) m[t] += sp[((t / C) % T) * C + t % C];
}
template <class X>
__global__ void sumOverSK(const X* __restrict__ d, real* __restrict__ out, int S, int T, int C) {
  __shared__ real sh[8][32];
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  const size_t t = (size_t)blockIdx.x * 32 + lane, TC = (size_t)T * C;
  real a = 0;
  if (t < TC)
    for (int s = w; s < S; s += 8) a += ldr(d + (size_t)s * TC + t);
  sh[w][lane] = a;
  __syncthreads();
  if (w == 0 && t < TC) {
    for (int q = 1; q < 8; ++q) a += sh[q][lane];
    out[t] = a;
  }
}
__global__ void symAddK(const real* __restrict__ z, real* __restrict__ out, int T, int C) {    // out = z + z^T
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * T * C) return;
  const int c = (int)(t % C); const size_t ij = t / C; const int i = (int)(ij / T), j = (int)(ij % T);
  out[t] = z[t] + z[((size_t)j * T + i) * C + c];
}
__global__ void symAddAccK(const real* __restrict__ z, real* __restrict__ out, int T, int C) { // out += z + z^T
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * T * C) return;
  const int c = (int)(t % C); const size_t ij = t / C; const int i = (int)(ij / T), j = (int)(ij % T);
  out[t] += z[t] + z[((size_t)j * T + i) * C + c];
}
#ifndef GRAD_F64
__global__ void symAddToBfK(const float* __restrict__ z, bf* __restrict__ out, int T, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * T * C) return;
  const int c = (int)(t % C); const size_t ij = t / C; const int i = (int)(ij / T), j = (int)(ij % T);
  out[t] = __float2bfloat16(z[t] + z[((size_t)j * T + i) * C + c]);
}
__global__ void symAddAccBfK(const bf* __restrict__ z, float* __restrict__ out, int T, int C) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * T * C) return;
  const int c = (int)(t % C); const size_t ij = t / C; const int i = (int)(ij / T), j = (int)(ij % T);
  out[t] += __bfloat162float(z[t]) + __bfloat162float(z[((size_t)j * T + i) * C + c]);
}
#endif
struct TrunkRun {
  real *sInit, *zInit, *ones, *F;
  std::vector<real*> sPrev, zPrev;                       // [passes]: each pass's incoming s, z
  int passes = 0;
};
// z_init and s_init from s_inputs
inline void initForward(Trunk& m, const TrunkBatch& b, const real* sIn, real* sInit, real* zInit) {
  Scratch sc;
  const int T = b.T, C = m.C; const size_t P = (size_t)T * T;
  real *rows = ARENA.get((size_t)T * C), *cols = ARENA.get((size_t)T * C);
#ifndef GRAD_F64
  if (BF16) {
    const bf* sb = toBf(sIn, (size_t)T * m.Si);
    linearFwdBf(m.sInit, sb, sInit, T);
    linearFwdBf(m.z1, sb, rows, T);
    linearFwdBf(m.z2, sb, cols, T);
  } else
#endif
  {
    m.sInit.forward(sIn, sInit, T);
    m.z1.forward(sIn, rows, T);
    m.z2.forward(sIn, cols, T);
  }
  methAddK<<<blocks((size_t)T * m.Cs), 256, 0, STREAM>>>(sInit, b.meth, m.methEmb.w, T, m.Cs);
  if (P > 0 && C > 0)
    zInitFwdK<<<dim3((unsigned)P, blocks(C, 256)), 256, 0, STREAM>>>(zInit, rows, cols, b.meth, m.methPair.w, b.bonds,
        m.bondW.w, b.cls, b.thr, m.ccEnc.w, m.ccEncB.w, m.unspec.w, m.unsel.w, m.fw.w, m.fb.w, b.asym, b.ent, b.res,
        b.sym, m.rP.w, m.rT.w, m.rE.w, m.rC.w, T, C);
}
inline void initBackward(Trunk& m, const TrunkBatch& b, const real* sIn, const real* dsInit, const real* dzInit, real* dsIn) {
  Scratch sc;
  const int T = b.T, C = m.C; const size_t P = (size_t)T * T;
  { FxScope fxs({{m.methEmb.g, m.methEmb.n}});
    if (m.methEmb.g && T > 0) methAddBK<<<blocks((size_t)T * m.Cs), 256, 0, STREAM>>>(dsInit, b.meth, m.methEmb.g, T, m.Cs); }
  const unsigned gp = (unsigned)std::min<size_t>(blocks(P, 64), 512);
  if ((m.rP.g || m.rT.g || m.rE.g || m.rC.g) && P > 0 && C > 0) {
    FxScope fxs({{m.rP.g, m.rP.n}, {m.rT.g, m.rT.n}, {m.rE.g, m.rE.n}, {m.rC.g, m.rC.n}});
    trunkRelEmbBK<<<dim3(gp, blocks(C, 256)), 256, 0, STREAM>>>(dzInit, b.asym, b.ent, b.res, b.sym,
                                                                m.rP.g, m.rT.g, m.rE.g, m.rC.g, T, C);
  }
  if ((m.bondW.g || m.ccEnc.g || m.ccEncB.g || m.unspec.g || m.unsel.g) && P > 0 && C > 0) {
    FxScope fxs({{m.bondW.g, m.bondW.n}, {m.ccEnc.g, m.ccEnc.n}, {m.ccEncB.g, m.ccEncB.n},
                 {m.unspec.g, m.unspec.n}, {m.unsel.g, m.unsel.n}});
    zInitTermsBK<<<dim3(gp, blocks(C, 256)), 256, 0, STREAM>>>(dzInit, b.bonds, b.cls, b.thr, m.fw.w, m.fb.w,
                                                               m.bondW.g, m.ccEnc.g, m.ccEncB.g, m.unspec.g, m.unsel.g, T, C);
  }
  real *dr = ARENA.get((size_t)T * C), *dc = ARENA.get((size_t)T * C);
  if (T > 0 && C > 0) outerBK<<<dim3(blocks(C, 32), (unsigned)T), 256, 0, STREAM>>>(dzInit, dr, dc, T, C);
  if (m.methPair.g && T > 0 && C > 0) {
    FxScope fxs({{m.methPair.g, m.methPair.n}});
    methPairBK<<<blocks((size_t)T * C), 256, 0, STREAM>>>(dr, dc, b.meth, m.methPair.g, T, C);
  }
  if ((m.fw.g || m.fb.g) && P > 0 && C > 0) {
    Scratch fsc;
    real* part = ARENA.get((size_t)gp * 2 * C);
    zInitFourierBK<<<dim3(gp, blocks(C, 256)), 256, 0, STREAM>>>(dzInit, b.cls, b.thr, m.ccEnc.w, m.fw.w, m.fb.w,
                                                                 part, T, C);
    addParts(m.fw.g, part, (int)gp, C, 2 * C, 0);
    addParts(m.fb.g, part, (int)gp, C, 2 * C, C);
  }
#ifndef GRAD_F64
  if (BF16) {
    const bf* sb = toBf(sIn, (size_t)T * m.Si);
    linearBwdBf(m.sInit, sb, toBf(dsInit, (size_t)T * m.Cs), dsIn, T, true);
    linearBwdBf(m.z1, sb, toBf(dr, (size_t)T * C), dsIn, T, true);
    linearBwdBf(m.z2, sb, toBf(dc, (size_t)T * C), dsIn, T, true);
    return;
  }
#endif
  m.sInit.backward(sIn, dsInit, dsIn, T, true);
  m.z1.backward(sIn, dr, dsIn, T, true);
  m.z2.backward(sIn, dc, dsIn, T, true);
}
// one pass, in place on s and z (the layers kept: their inputs in `ms`, `zs` - each layer's m and z)
struct PassSave { real *sn = nullptr, *zn = nullptr, *m0 = nullptr; LnSave ls, lz; std::vector<real*> ms, zs; bool bf = false; };
inline PassSave passForward(Trunk& m, const TrunkBatch& b, const TrunkRun& r, const real* sIn, real* s, real* z, bool keep) {
  PassSave p{};
  const int T = b.T, S = b.S, C = m.C, Cm = m.Cm; const size_t P = (size_t)T * T, R = (size_t)S * T;
  const int L = (int)m.msa.size(), Q = (int)m.mixers.size(), N = L + Q;
  if (!keep) {
    Scratch passSc;
#ifndef GRAD_F64
    if (BF16) {
      bf* snb = bfGet((size_t)T * m.Cs);
      lnForward(m.sNorm, s, snb, T, false);
      GK(cudaMemcpyAsync(s, r.sInit, (size_t)T * m.Cs * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
      linearFwdBf(m.sRec, snb, s, T, 1.f);
      bf* znb = bfGet(P * C);
      lnForward(m.zNorm, z, znb, P, false);
      GK(cudaMemcpyAsync(z, r.zInit, P * C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
      linearFwdBf(m.zRec, znb, z, P, 1.f);
    } else
#endif
    {
      real* sn = ARENA.get((size_t)T * m.Cs); lnForward(m.sNorm, s, sn, T);
      GK(cudaMemcpyAsync(s, r.sInit, (size_t)T * m.Cs * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
      m.sRec.forward(sn, s, T, 1);
      real* zn = ARENA.get(P * C); lnForward(m.zNorm, z, zn, P);
      GK(cudaMemcpyAsync(z, r.zInit, P * C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
      m.zRec.forward(zn, z, P, 1);
    }
    real* mCur = ARENA.get(R * Cm);
#ifndef GRAD_F64
    if (BF16) {
      { Scratch sc; linearFwdBf(m.msaProj, toBf(r.F, R * m.msaProj.K), mCur, R); }
      {
        Scratch sc;
        real* sp = ARENA.get((size_t)T * Cm);
        linearFwdBf(m.sProj, toBf(sIn, (size_t)T * m.sProj.K), sp, T);
        addRowsK<<<blocks(R * Cm), 256, 0, STREAM>>>(mCur, sp, R, T, Cm);
      }
    } else
#endif
    {
      m.msaProj.forward(r.F, mCur, R);
      Scratch sc;
      real* sp = ARENA.get((size_t)T * Cm); m.sProj.forward(sIn, sp, T);
      addRowsK<<<blocks(R * Cm), 256, 0, STREAM>>>(mCur, sp, R, T, Cm);
    }
    real* mNext = (L > 1) ? ARENA.get(R * Cm) : nullptr;
    real *zCur = z, *zNext = (N > 0) ? ARENA.get(P * C) : nullptr;
    for (int l = 0; l < L; ++l) {
      Scratch sc;
      real* mo = (l + 1 < L) ? mNext : ARENA.get(R * Cm);
      bioemu2::msaLayerForward(m.msa[l], mCur, zCur, r.ones, mo, zNext, S, T);
      if (l + 1 < L) std::swap(mCur, mNext);
      std::swap(zCur, zNext);
    }
    for (int l = 0; l < Q; ++l) {
      Scratch sc;
      bioemu2::pairHalfForward(m.mixers[l], zCur, r.ones, zNext, T);
      std::swap(zCur, zNext);
    }
    if (zCur != z) GK(cudaMemcpyAsync(z, zCur, P * C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    return p;
  }
  // keep: s and z are overwritten below, so the norms keep a copy (centred bf16 in BF16 mode, float clone otherwise)
#ifndef GRAD_F64
  if (BF16) {
    p.bf = true;
    bf* snb = bfGet((size_t)T * m.Cs);
    p.ls = lnForward(m.sNorm, s, snb, T, true);
    GK(cudaMemcpyAsync(s, r.sInit, (size_t)T * m.Cs * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    linearFwdBf(m.sRec, snb, s, T, 1.f);
    p.sn = reinterpret_cast<real*>(snb);
    bf* znb = bfGet(P * C);
    p.lz = lnForward(m.zNorm, z, znb, P, true);
    GK(cudaMemcpyAsync(z, r.zInit, P * C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    linearFwdBf(m.zRec, znb, z, P, 1.f);
    p.zn = reinterpret_cast<real*>(znb);
  } else
#endif
  {
    p.sn = ARENA.get((size_t)T * m.Cs); p.ls = lnForward(m.sNorm, cloneR(s, (size_t)T * m.Cs), p.sn, T);
    GK(cudaMemcpyAsync(s, r.sInit, (size_t)T * m.Cs * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    m.sRec.forward(p.sn, s, T, 1);
    p.zn = ARENA.get(P * C); p.lz = lnForward(m.zNorm, cloneR(z, P * C), p.zn, P);
    GK(cudaMemcpyAsync(z, r.zInit, P * C * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    m.zRec.forward(p.zn, z, P, 1);
  }
  p.m0 = ARENA.get(R * Cm);
#ifndef GRAD_F64
  if (BF16) {
    { Scratch sc; linearFwdBf(m.msaProj, toBf(r.F, R * m.msaProj.K), p.m0, R); }
    {
      Scratch sc;
      real* sp = ARENA.get((size_t)T * Cm);
      linearFwdBf(m.sProj, toBf(sIn, (size_t)T * m.sProj.K), sp, T);
      addRowsK<<<blocks(R * Cm), 256, 0, STREAM>>>(p.m0, sp, R, T, Cm);
    }
  } else
#endif
  {
    m.msaProj.forward(r.F, p.m0, R);
    Scratch sc;
    real* sp = ARENA.get((size_t)T * Cm); m.sProj.forward(sIn, sp, T);
    addRowsK<<<blocks(R * Cm), 256, 0, STREAM>>>(p.m0, sp, R, T, Cm);
  }
  p.ms.assign(L, nullptr); p.zs.assign(N, nullptr);
  if (N > 0) p.zs[0] = cloneR(z, P * C);
  for (int k = 1; k < N; ++k) p.zs[k] = ARENA.get(P * C);
  if (L > 0) p.ms[0] = p.m0;
  for (int l = 1; l < L; ++l) p.ms[l] = ARENA.get(R * Cm);
  for (int l = 0; l < L; ++l) {
    Scratch sc;
    real* mo = (l + 1 < L) ? p.ms[l + 1] : ARENA.get(R * Cm);
    real* zo = (l + 1 < N) ? p.zs[l + 1] : z;
    bioemu2::msaLayerForward(m.msa[l], p.ms[l], p.zs[l], r.ones, mo, zo, S, T);
  }
  for (int l = 0; l < Q; ++l) {
    Scratch sc;
    real* zo = (L + l + 1 < N) ? p.zs[L + l + 1] : z;
    bioemu2::pairHalfForward(m.mixers[l], p.zs[L + l], r.ones, zo, T);
  }
  return p;
}
// ds, dz: the pass's outputs' gradients, replaced by its inputs'; dsInit, dzInit, dsIn added
inline void passBackward(Trunk& m, const TrunkBatch& b, const TrunkRun& r, const PassSave& p, const real* sIn, real* ds, real* dz,
                         real* dsInit, real* dzInit, real* dsIn) {
  Scratch scratch;
  const int T = b.T, S = b.S, C = m.C, Cm = m.Cm; const size_t P = (size_t)T * T, R = (size_t)S * T;
  const int L = (int)m.msa.size(), Q = (int)m.mixers.size();
#ifndef GRAD_F64
  bool bfAll = p.bf && BF16 && bioemu2::lnRegCovers(C);
  for (int l = 0; bfAll && l < L; ++l) bfAll = bioemu2::msaLayerBfReady(m.msa[l]);
  if (bfAll) {
    bf* dpb = toBf(dz, P * C);
    for (int l = Q; l-- > 0;) {
      Scratch sc;
      real* zo = ARENA.get(P * C);
      auto sv = bioemu2::pairHalfForward(m.mixers[l], p.zs[L + l], r.ones, zo, T);
      bioemu2::pairHalfBackward(m.mixers[l], sv, r.ones, dpb, dpb);
    }
    bf* dmb = bfZeros(R * Cm);
    for (int l = L; l-- > 0;) {
      Scratch sc;
      real *mo = ARENA.get(R * Cm), *zo = ARENA.get(P * C);
      auto sv = bioemu2::msaLayerForward(m.msa[l], p.ms[l], p.zs[l], r.ones, mo, zo, S, T);
      bioemu2::msaLayerBackward(m.msa[l], sv, r.ones, dmb, dpb, dmb, dpb, S, T);
    }
    real* dsp = ARENA.get((size_t)T * Cm);
    if (T > 0 && Cm > 0) sumOverSK<<<blocks((size_t)T * Cm, 32), 256, 0, STREAM>>>(dmb, dsp, S, T, Cm);
    { Scratch sc; linearBwdBf(m.msaProj, toBf(r.F, R * m.msaProj.K), dmb, (real*)nullptr, R); }
    { Scratch sc; linearBwdBf(m.sProj, toBf(sIn, (size_t)T * m.sProj.K), toBf(dsp, (size_t)T * Cm), dsIn, T, true); }
    bfToFK<<<blocks(P * C), 256, 0, STREAM>>>(dpb, dz, P * C);
    add(dzInit, dz, P * C);
    {
      Scratch sc;
      bf* dznb = bfGet(P * C);
      linearBwdBf(m.zRec, reinterpret_cast<const bf*>(p.zn), dpb, dznb, P);
      lnBackward(m.zNorm, p.lz, dznb, dz, P, false);
    }
    add(dsInit, ds, (size_t)T * m.Cs);
    {
      Scratch sc;
      bf* dsnb = bfGet((size_t)T * m.Cs);
      linearBwdBf(m.sRec, reinterpret_cast<const bf*>(p.sn), toBf(ds, (size_t)T * m.Cs), dsnb, T);
      lnBackward(m.sNorm, p.ls, dsnb, ds, T, false);
    }
    return;
  }
#endif
  for (int l = Q; l-- > 0;) {
    Scratch sc;
    real* zo = ARENA.get(P * C);
    auto sv = bioemu2::pairHalfForward(m.mixers[l], p.zs[L + l], r.ones, zo, T);
    bioemu2::pairHalfBackward(m.mixers[l], sv, r.ones, dz, dz);
  }
  real* dm = ARENA.zeros(R * Cm);
  for (int l = L; l-- > 0;) {
    Scratch sc;
    real *mo = ARENA.get(R * Cm), *zo = ARENA.get(P * C);
    auto sv = bioemu2::msaLayerForward(m.msa[l], p.ms[l], p.zs[l], r.ones, mo, zo, S, T);
    bioemu2::msaLayerBackward(m.msa[l], sv, r.ones, dm, dz, dm, dz, S, T);
  }
  // m0 = msaProj(F) + sProj(sIn)[i]
  real* dsp = ARENA.get((size_t)T * Cm);
  if (T > 0 && Cm > 0) sumOverSK<<<blocks((size_t)T * Cm, 32), 256, 0, STREAM>>>(dm, dsp, S, T, Cm);
#ifndef GRAD_F64
  if (p.bf) {
    { Scratch sc; linearBwdBf(m.msaProj, toBf(r.F, R * m.msaProj.K), toBf(dm, R * Cm), (real*)nullptr, R); }
    { Scratch sc; linearBwdBf(m.sProj, toBf(sIn, (size_t)T * m.sProj.K), toBf(dsp, (size_t)T * Cm), dsIn, T, true); }
    add(dzInit, dz, P * C);
    {
      Scratch sc;
      bf* dznb = bfGet(P * C);
      linearBwdBf(m.zRec, reinterpret_cast<const bf*>(p.zn), toBf(dz, P * C), dznb, P);
      lnBackward(m.zNorm, p.lz, dznb, dz, P, false);
    }
    add(dsInit, ds, (size_t)T * m.Cs);
    {
      Scratch sc;
      bf* dsnb = bfGet((size_t)T * m.Cs);
      linearBwdBf(m.sRec, reinterpret_cast<const bf*>(p.sn), toBf(ds, (size_t)T * m.Cs), dsnb, T);
      lnBackward(m.sNorm, p.ls, dsnb, ds, T, false);
    }
    return;
  }
#endif
  m.msaProj.backward(r.F, dm, nullptr, R);
  m.sProj.backward(sIn, dsp, dsIn, T, true);
  // z = zInit + zRec(LN(z_prev)); s = sInit + sRec(LN(s_prev))
  add(dzInit, dz, P * C);
  real* dzn = ARENA.get(P * C); m.zRec.backward(p.zn, dz, dzn, P);
  lnBackward(m.zNorm, p.lz, dzn, dz, P, false);
  add(dsInit, ds, (size_t)T * m.Cs);
  real* dsn = ARENA.get((size_t)T * m.Cs); m.sRec.backward(p.sn, ds, dsn, T);
  lnBackward(m.sNorm, p.ls, dsn, ds, T, false);
}
inline void distogramForward(Trunk& m, const real* z, int T, real* logits) {
  Scratch sc;
  const size_t P = (size_t)T * T;
#ifndef GRAD_F64
  if (BF16) {
    bf* zsb = bfGet(P * m.C);
    symAddToBfK<<<blocks(P * m.C), 256, 0, STREAM>>>(z, zsb, T, m.C);
    linearFwdBf(m.dist, zsb, logits, P);
    return;
  }
#endif
  real* zs = ARENA.get(P * m.C); symAddK<<<blocks(P * m.C), 256, 0, STREAM>>>(z, zs, T, m.C);
  m.dist.forward(zs, logits, P);
}
inline void distogramBackward(Trunk& m, const real* z, int T, const real* dl, real* dz) {     // dz added
  Scratch sc;
  const size_t P = (size_t)T * T;
#ifndef GRAD_F64
  if (BF16) {
    bf* zsb = bfGet(P * m.C);
    symAddToBfK<<<blocks(P * m.C), 256, 0, STREAM>>>(z, zsb, T, m.C);
    bf* dzsb = bfGet(P * m.C);
    linearBwdBf(m.dist, zsb, toBf(dl, P * m.dist.N), dzsb, P);
    symAddAccBfK<<<blocks(P * m.C), 256, 0, STREAM>>>(dzsb, dz, T, m.C);
    return;
  }
#endif
  real* zs = ARENA.get(P * m.C); symAddK<<<blocks(P * m.C), 256, 0, STREAM>>>(z, zs, T, m.C);
  real* dzs = ARENA.get(P * m.C); m.dist.backward(zs, dl, dzs, P);
  symAddAccK<<<blocks(P * m.C), 256, 0, STREAM>>>(dzs, dz, T, m.C);
}

}  // namespace be2
}  // namespace grad
