// BioEmu2's denoiser for training: the static context (the pairwise conditioner's pair, the atom features and the
// windowed atom pair with its tail, every layer's window and token biases, the single conditioner's static half, a's
// trunk half) and one call D(x, sigma) - 16 dual-stream layers and the readout - on the tape (tape.cuh), into every
// weight. bioemu2/src/denoise.cuh's staticContext() and vjp.cuh's graph are what it follows op for op; the
// forward is held to the port's denoise() (and, through the port's vjp tape, its x gradient to af3-any-model's jax.grad).
//
// Not here: the dynamics-conditioned frame (cond_to_q_trans, the lag's time embedding).
#pragma once
#include <algorithm>
#include <map>
#include "tape.cuh"

namespace grad {
namespace be2 {

using tp::Node; using tp::Tape; using tp::AttnShape;
constexpr int WQ = 32, WK = 128, CTX = (WK - WQ) / 2;

// the weights by name (and layer, for a layer-stacked tensor), each a Param, made from the bundle on first use
struct Weights {
  std::function<bool(const std::string&)> has;
  std::function<int(const std::string&, int)> dim;
  std::function<std::vector<float>(const std::string&, int)> fetch;      // (layer -1: the whole tensor)
  std::map<std::string, Param> p;
  Params all;
  Param& get(const std::string& n, int l = -1) {
    std::string key = l < 0 ? n : n + "@" + std::to_string(l);
    auto it = p.find(key);
    if (it != p.end()) return it->second;
    std::vector<float> h = fetch(n, l);
    Param& q = p[key];
    allocParam(q, key, h.size());
    std::vector<real> r(h.begin(), h.end());
    GK(cudaMemcpy(q.w, r.data(), r.size() * sizeof(real), cudaMemcpyHostToDevice));
    all.add(q);
    return q;
  }
  Param* opt(const std::string& n, int l = -1) { return has(n) ? &get(n, l) : nullptr; }
};
// the batch, on the device
struct Batch {
  int T = 0, N = 0, Si = 0;
  const int *atomPad, *tokAtAtom, *centre, *tokPad, *element, *names, *uid, *asym, *ent, *res, *sym;
  const real *ref, *charge;
  const int* atomRowCond;     // [N]: an atom's token, a padding atom T (the zero row of cond)
  const int* atomTok;         // [N]: an atom's token, a padding atom -1
};

// ---------------------------------------------------------------- reductions and CSR gathers (no atomics)
__global__ void sumPartsK(real* dst, const real* part, int parts, int M, int ld, int off) {
  int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M) return;
  real s = 0;
  for (int b = 0; b < parts; ++b) s += part[(size_t)b * ld + off + m];
  dst[m] += s;
}
inline void addParts(real* dst, const real* part, int parts, int M, int ld = 0, int off = 0) {
  if (!dst || !parts || !M) return;
  if (!ld) ld = M;
  sumPartsK<<<blocks(M), 256, 0, STREAM>>>(dst, part, parts, M, ld, off);
}

// CSR of idx[0..N) -> [0..R), each bucket's indices kept in ascending order so its backward sum has no atomics
struct Csr { const int *off = nullptr, *perm = nullptr; int R = 0; };
__global__ void buildCsrK(const int* idx, int N, int R, int* off, int* perm, int* wcnt) {
  __shared__ int wsum[32];
  int tid = threadIdx.x, chunk = (N + 31) / 32;
  for (int i = tid; i < 32 * R; i += 256) wcnt[i] = 0;
  __syncthreads();
  if (tid < 32) {
    int a0 = tid * chunk, a1 = min(N, a0 + chunk);
    for (int a = a0; a < a1; ++a) { int r = idx[a]; if (r >= 0 && r < R) ++wcnt[tid * R + r]; }
  }
  __syncthreads();
  for (int r = tid; r < R; r += 256) {
    int s = 0;
    for (int p = 0; p < 32; ++p) { int c = wcnt[p * R + r]; wcnt[p * R + r] = s; s += c; }
    off[r] = s;
  }
  __syncthreads();
  if (tid < 32) {
    int rc = (R + 31) / 32, r0 = tid * rc, r1 = min(R, r0 + rc), s = 0;
    for (int r = r0; r < r1; ++r) { int c = off[r]; off[r] = s; s += c; }
    wsum[tid] = s;
    for (int d = 1; d < 32; d <<= 1) { int up = __shfl_up_sync(~0u, s, d); if (tid >= d) s += up; }
    int base = s - wsum[tid];
    for (int r = r0; r < r1; ++r) off[r] += base;
    if (tid == 31) off[R] = s;
  }
  __syncthreads();
  for (int r = tid; r < R; r += 256) {
    int base = off[r];
    for (int p = 0; p < 32; ++p) wcnt[p * R + r] += base;
  }
  __syncthreads();
  if (tid < 32) {
    int a0 = tid * chunk, a1 = min(N, a0 + chunk);
    for (int a = a0; a < a1; ++a) { int r = idx[a]; if (r >= 0 && r < R) perm[wcnt[tid * R + r]++] = a; }
  }
}
inline Csr makeCsr(const int* idx, int N, int R) {
  int *off = (int*)ARENA.get((size_t)R + 1), *perm = (int*)ARENA.get(std::max(N, 1));
  Scratch sc;
  int* wcnt = (int*)ARENA.get(std::max<size_t>((size_t)32 * R, 1));
  buildCsrK<<<1, 256, 0, STREAM>>>(idx, N, R, off, perm, wcnt);
  return {off, perm, R};
}
__global__ void csrScatterColsBK(real* gx, int ldx, int ox, const real* dy, int ldy, int oy,
                                 const int* off, const int* perm, int R, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)R * C) return;
  int r = (int)(t / C), c = (int)(t % C);
  real s = 0;
  for (int k = off[r], k1 = off[r + 1]; k < k1; ++k) s += dy[(size_t)perm[k] * ldy + oy + c];
  gx[(size_t)r * ldx + ox + c] += s;
}
inline Node* csrGather(Tape& t, Node* x, const int* idx, size_t rows, const Csr& csr) {
  const int C = (int)x->cols;
  return t.custom(rows, C, [=](Node* y) {
    tp::gatherK2<<<blocks(y->n()), 256, 0, STREAM>>>(x->v, y->v, idx, rows, C);
  }, [=](Node* y) {
    if (csr.R > 0 && C > 0)
      csrScatterColsBK<<<blocks((size_t)csr.R * C), 256, 0, STREAM>>>(x->g, C, 0, y->g, C, 0, csr.off, csr.perm, csr.R, C);
  });
}

// ---------------------------------------------------------------- the static context's own ops
// c = proj_atom_continuous([ref, charge]) + embed_element[element] + sum embed_atom_name_chars_i[name_i], zero on padding
__global__ void atomFeatK(const real* ref, const real* charge, const int* element, const int* names, const int* pad,
                          const real* wC, const real* wE, const real* n0, const real* n1, const real* n2, const real* n3, real* c,
                          size_t N, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= N * C) return;
  size_t a = t / C; int k = t % C;
  if (!pad[a]) { c[t] = 0; return; }
  const real in[4] = {ref[a * 3], ref[a * 3 + 1], ref[a * 3 + 2], charge[a]};
  real v = 0;
  for (int q = 0; q < 4; ++q) v += wC[k * 4 + q] * in[q];
  v += wE[(size_t)element[a] * C + k];
  const real* tb[4] = {n0, n1, n2, n3};
  for (int q = 0; q < 4; ++q) v += tb[q][(size_t)names[a * 4 + q] * C + k];
  c[t] = v;
}
__global__ void atomFeatBK(const real* g, const real* ref, const real* charge, const int* element, const int* names, const int* pad,
                           real* gC, real* gE, real* g0, real* g1, real* g2, real* g3, size_t N, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= N * C) return;
  size_t a = t / C; int k = t % C;
  if (!pad[a]) return;
  const real in[4] = {ref[a * 3], ref[a * 3 + 1], ref[a * 3 + 2], charge[a]};
  if (gC) for (int q = 0; q < 4; ++q) addFxT(&gC[k * 4 + q], g[t] * in[q]);
  if (gE) addFxT(&gE[(size_t)element[a] * C + k], g[t]);
  real* tb[4] = {g0, g1, g2, g3};
  for (int q = 0; q < 4; ++q) if (tb[q]) addFxT(&tb[q][(size_t)names[a * 4 + q] * C + k], g[t]);
}
// the windowed pair's geometry: (W_pos disp + W_dist / (1 + |disp|^2) + W_mask same) same
__device__ inline void geomOf(const real* ref, const int* uid, const int* pad, int N, size_t t, real d[3], real& inv, real& same) {
  int j = t % WK; size_t qa = t / WK; int w = qa / WQ;
  int ka = w * WQ - CTX + j;
  bool in = ka >= 0 && ka < N;
  real kx = in ? ref[ka * 3] : 0, ky = in ? ref[ka * 3 + 1] : 0, kz = in ? ref[ka * 3 + 2] : 0;
  d[0] = kx - ref[qa * 3]; d[1] = ky - ref[qa * 3 + 1]; d[2] = kz - ref[qa * 3 + 2];
  inv = 1 / (1 + d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
  int ku = in && pad[ka] ? uid[ka] : -1;
  same = pad[qa] && uid[qa] == ku ? (real)1 : 0;
}
__global__ void pairGeomK(const real* ref, const int* uid, const int* pad, const real* wP, const real* wD, const real* wM, real* pr, int N, int CP) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)N * WK) return;
  real d[3], inv, same; geomOf(ref, uid, pad, N, t, d, inv, same);
  for (int c = 0; c < CP; ++c)
    pr[t * CP + c] = (wP[c * 3] * d[0] + wP[c * 3 + 1] * d[1] + wP[c * 3 + 2] * d[2] + wD[c] * inv + wM[c] * same) * same;
}
__global__ void pairGeomBK(const real* g, const real* ref, const int* uid, const int* pad, real* gP, real* gD, real* gM, int N, int CP) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;     // by channel (kept for bioemu2trunk.cuh)
  if (c >= CP) return;
  real sp[3] = {0, 0, 0}, sd = 0, sm = 0;
  for (size_t t = 0; t < (size_t)N * WK; ++t) {
    real d[3], inv, same; geomOf(ref, uid, pad, N, t, d, inv, same);
    if (same == 0) continue;
    real gv = g[t * CP + c];
    for (int k = 0; k < 3; ++k) sp[k] += gv * d[k];
    sd += gv * inv; sm += gv;
  }
  if (gP) for (int k = 0; k < 3; ++k) gP[c * 3 + k] += sp[k];
  if (gD) gD[c] += sd;
  if (gM) gM[c] += sm;
}
// multi-CTA geometry backward for CP == 16: 16 half-warps per CTA, partials reduced in block order
__global__ void pairGeomPar16BK(const real* g, const real* ref, const int* uid, const int* pad, real* part, int N) {
  __shared__ real sh[16][80];
  int rg = threadIdx.x >> 4, c = threadIdx.x & 15;
  real sp0 = 0, sp1 = 0, sp2 = 0, sd = 0, sm = 0;
  const size_t R = (size_t)N * WK;
  for (size_t t = (size_t)blockIdx.x * 16 + rg; t < R; t += (size_t)gridDim.x * 16) {
    real d[3], inv, same; geomOf(ref, uid, pad, N, t, d, inv, same);
    if (same == 0) continue;
    real gv = g[t * 16 + c];
    sp0 += gv * d[0]; sp1 += gv * d[1]; sp2 += gv * d[2]; sd += gv * inv; sm += gv;
  }
  sh[rg][c * 3 + 0] = sp0; sh[rg][c * 3 + 1] = sp1; sh[rg][c * 3 + 2] = sp2;
  sh[rg][48 + c] = sd; sh[rg][64 + c] = sm;
  __syncthreads();
  if (threadIdx.x < 80) {
    real s = 0;
    for (int k = 0; k < 16; ++k) s += sh[k][threadIdx.x];
    part[(size_t)blockIdx.x * 80 + threadIdx.x] = s;
  }
}
// pr += zp[tok_q, tok_k] where both atoms are real; and pr += cq[q] + ck[k] (ck zero past the edge)
__global__ void pairTokAddK(const real* zp, const int* atomTok, const int* pad, const real* in, real* pr, int N, int T, int CP) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)N * WK * CP) return;
  int c = t % CP; size_t r = t / CP; int j = r % WK; size_t qa = r / WK; int w = qa / WQ;
  int ka = w * WQ - CTX + j;
  real v = in[t];
  if (ka >= 0 && ka < N && pad[ka] && pad[qa]) v += zp[((size_t)atomTok[qa] * T + atomTok[ka]) * CP + c];
  pr[t] = v;
}
__global__ void pairTokAddBK(const real* g, const int* atomTok, const int* pad, real* gzp, int N, int T, int CP,
                             unsigned long long* fx = nullptr) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)N * WK * CP) return;
  int c = t % CP; size_t r = t / CP; int j = r % WK; size_t qa = r / WK; int w = qa / WQ;
  int ka = w * WQ - CTX + j;
  if (ka >= 0 && ka < N && pad[ka] && pad[qa]) {
    const size_t k = ((size_t)atomTok[qa] * T + atomTok[ka]) * CP + c;
    addFx(&gzp[k], fx ? fx + k : nullptr, g[t]);
  }
}
// run-length aggregated over each key token's contiguous atoms
__global__ void pairTokAddRunBK(const real* g, const int* atomTok, const int* pad, real* gzp, int N, int T, int CP,
                                unsigned long long* fx = nullptr) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)N * CP) return;
  int qa = (int)(t / CP), c = (int)(t % CP);
  if (!pad[qa]) return;
  int tq = atomTok[qa], w = qa / WQ, cur = -1;
  real acc = 0;
  for (int j = 0; j < WK; ++j) {
    int ka = w * WQ - CTX + j;
    if (ka < 0 || ka >= N || !pad[ka]) continue;
    int tk = atomTok[ka];
    real gv = g[((size_t)qa * WK + j) * CP + c];
    if (tk == cur) acc += gv;
    else {
      if (cur >= 0) { const size_t k = ((size_t)tq * T + cur) * CP + c; addFx(&gzp[k], fx ? fx + k : nullptr, acc); }
      cur = tk; acc = gv;
    }
  }
  if (cur >= 0) { const size_t k = ((size_t)tq * T + cur) * CP + c; addFx(&gzp[k], fx ? fx + k : nullptr, acc); }
}
__global__ void pairQKAddK(const real* in, const real* cq, const real* ck, real* pr, int N, int CP) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)N * WK * CP) return;
  int c = t % CP; size_t r = t / CP; int j = r % WK; size_t qa = r / WK; int w = qa / WQ;
  int ka = w * WQ - CTX + j;
  pr[t] = in[t] + cq[qa * CP + c] + (ka >= 0 && ka < N ? ck[(size_t)ka * CP + c] : (real)0);
}
__global__ void pairQKAddBK(const real* g, real* gcq, real* gck, int N, int CP, unsigned long long* fq = nullptr,
                            unsigned long long* fk = nullptr) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)N * WK * CP) return;
  int c = t % CP; size_t r = t / CP; int j = r % WK; size_t qa = r / WK; int w = qa / WQ;
  int ka = w * WQ - CTX + j;
  addFx(&gcq[qa * CP + c], fq ? fq + qa * CP + c : nullptr, g[t]);
  if (ka >= 0 && ka < N) addFx(&gck[(size_t)ka * CP + c], fk ? fk + (size_t)ka * CP + c : nullptr, g[t]);
}
// atomic-free cq/ck gradient from dp2 [N * WK, CP], into packed gcqk [N, 2 * CP] (cq | ck)
__global__ void pairQKFastBK(const real* g, real* gcqk, int N, int CP) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)N * CP) return;
  int a = (int)(t / CP), c = (int)(t % CP);
  real sq = 0, sk = 0;
  for (int j = 0; j < WK; ++j) sq += g[((size_t)a * WK + j) * CP + c];
  int nw = (N + WQ - 1) / WQ;
  int w0 = max(0, (a - 79) / WQ - 1), w1 = min(nw - 1, (a + CTX) / WQ + 1);
  for (int w = w0; w <= w1; ++w) {
    int j = a - (w * WQ - CTX);
    if (j < 0 || j >= WK) continue;
    int q0 = w * WQ, q1 = min(N, q0 + WQ);
    for (int qa = q0; qa < q1; ++qa) sk += g[((size_t)qa * WK + j) * CP + c];
  }
  gcqk[(size_t)a * 2 * CP + c] += sq;
  gcqk[(size_t)a * 2 * CP + CP + c] += sk;
}
// fused pair tail for CP == 16: p2 = p1 + cq[q] + ck[k], p = p2 + W5 relu(W3 relu(W1 relu(p2)))
__global__ void pTail16FK(const real* p1, const real* cqk, const real* w1, const real* w3, const real* w5, real* out, int N) {
  __shared__ real Ws[3][16][17];
  if (threadIdx.x < 256) {
    int r = threadIdx.x >> 4, c = threadIdx.x & 15;
    Ws[0][r][c] = w1[threadIdx.x]; Ws[1][r][c] = w3[threadIdx.x]; Ws[2][r][c] = w5[threadIdx.x];
  }
  __syncthreads();
  const size_t R = (size_t)N * WK, row = (size_t)blockIdx.x * 16 + (threadIdx.x >> 4);
  const int c = threadIdx.x & 15, base = threadIdx.x & 16;
  real v0 = 0;
  if (row < R) {
    int j = (int)(row % WK), qa = (int)(row / WK), ka = (qa / WQ) * WQ - CTX + j;
    v0 = p1[row * 16 + c] + cqk[(size_t)qa * 32 + c] + (ka >= 0 && ka < N ? cqk[(size_t)ka * 32 + 16 + c] : (real)0);
  }
  real r0 = v0 > 0 ? v0 : (real)0, h1 = 0;
#pragma unroll
  for (int k = 0; k < 16; ++k) h1 += Ws[0][c][k] * __shfl_sync(~0u, r0, base + k);
  real r1 = h1 > 0 ? h1 : (real)0, h3 = 0;
#pragma unroll
  for (int k = 0; k < 16; ++k) h3 += Ws[1][c][k] * __shfl_sync(~0u, r1, base + k);
  real r3 = h3 > 0 ? h3 : (real)0, h5 = 0;
#pragma unroll
  for (int k = 0; k < 16; ++k) h5 += Ws[2][c][k] * __shfl_sync(~0u, r3, base + k);
  if (row < R) out[row * 16 + c] = v0 + h5;
}
__global__ void pTail16BK(const real* dy, const real* p1, const real* cqk, const real* w1, const real* w3, const real* w5,
                          real* gp1, real* dp2, real* part, int N) {
  __shared__ real Ws[3][16][17];
  int rg = threadIdx.x >> 4, c = threadIdx.x & 15, base = threadIdx.x & 16;
  Ws[0][rg][c] = w1[threadIdx.x]; Ws[1][rg][c] = w3[threadIdx.x]; Ws[2][rg][c] = w5[threadIdx.x];
  __syncthreads();
  real dw1[16], dw3[16], dw5[16];
#pragma unroll
  for (int k = 0; k < 16; ++k) dw1[k] = dw3[k] = dw5[k] = 0;
  const size_t R = (size_t)N * WK;
  for (size_t row = (size_t)blockIdx.x * 16 + rg; row < R; row += (size_t)gridDim.x * 16) {
    int j = (int)(row % WK), qa = (int)(row / WK), ka = (qa / WQ) * WQ - CTX + j;
    real v0 = p1[row * 16 + c] + cqk[(size_t)qa * 32 + c] + (ka >= 0 && ka < N ? cqk[(size_t)ka * 32 + 16 + c] : (real)0);
    real r0 = v0 > 0 ? v0 : (real)0, h1 = 0;
#pragma unroll
    for (int k = 0; k < 16; ++k) h1 += Ws[0][c][k] * __shfl_sync(~0u, r0, base + k);
    real r1 = h1 > 0 ? h1 : (real)0, h3 = 0;
#pragma unroll
    for (int k = 0; k < 16; ++k) h3 += Ws[1][c][k] * __shfl_sync(~0u, r1, base + k);
    real r3 = h3 > 0 ? h3 : (real)0, g = dy[row * 16 + c];
    real dr3 = 0;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      dw5[k] += g * __shfl_sync(~0u, r3, base + k);
      dr3 += Ws[2][k][c] * __shfl_sync(~0u, g, base + k);
    }
    real dh3 = h3 > 0 ? dr3 : (real)0, dr1 = 0;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      dw3[k] += dh3 * __shfl_sync(~0u, r1, base + k);
      dr1 += Ws[1][k][c] * __shfl_sync(~0u, dh3, base + k);
    }
    real dh1 = h1 > 0 ? dr1 : (real)0, dr0 = 0;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      dw1[k] += dh1 * __shfl_sync(~0u, r0, base + k);
      dr0 += Ws[0][k][c] * __shfl_sync(~0u, dh1, base + k);
    }
    real dv0 = g + (v0 > 0 ? dr0 : (real)0);
    dp2[row * 16 + c] = dv0;
    gp1[row * 16 + c] += dv0;
  }
  if (!part) return;
  for (int k = 0; k < 16; ++k) {
    __syncthreads();
    Ws[0][rg][c] = dw1[k]; Ws[1][rg][c] = dw3[k]; Ws[2][rg][c] = dw5[k];
    __syncthreads();
    if (rg < 3) {
      real s = 0;
      for (int m = 0; m < 16; ++m) s += Ws[rg][m][c];
      part[(size_t)blockIdx.x * 768 + rg * 256 + c * 16 + k] = s;
    }
  }
}

// [rows (qa WK + j), H] -> [NW, H, WQ, WK]; [P, H] -> [H, P]; and back
// Keys are contiguous within a full WQ-row slab per head, even in the last
// partial query window. Tape uses the same layout for the bias gradient.
inline size_t windowBiasElements(int N, int H) {
  return ((size_t)N + WQ - 1) / WQ * H * WQ * WK;
}
__global__ void winPermK(const real* x, real* y, int N, int H, bool back) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)N * WK * H) return;
  int h = t % H; size_t r = t / H; int j = r % WK; size_t qa = r / WK; int w = qa / WQ, i = qa % WQ;
  size_t o = (((size_t)w * H + h) * WQ + i) * WK + j;
  if (back) y[t] += x[o]; else y[o] = x[t];
}
__global__ void tokPermK(const real* x, real* y, size_t P, int H, bool back) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= P * H) return;
  size_t p = t / H; int h = t % H;
  if (back) y[t] += x[(size_t)h * P + p]; else y[(size_t)h * P + p] = x[t];
}
// all layers' biases in one LN + GEMM: LN(x; gamma_l, no offset) W_l^T = xhat (gamma_l * W_l)^T
constexpr int MAX_BIAS_BLK = 16;
struct BiasTab { const real* gw[MAX_BIAS_BLK]; const real* pw[MAX_BIAS_BLK]; real* gg[MAX_BIAS_BLK]; real* pg[MAX_BIAS_BLK]; };
struct PtrTab { real* p[MAX_BIAS_BLK]; };
__global__ void biasWeffFK(BiasTab tab, real* Weff, int L, int H, int C) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= L * H * C) return;
  int c = t % C, lh = t / C, l = lh / H, h = lh % H;
  Weff[t] = tab.gw[l][c] * tab.pw[l][h * C + c];
}
__global__ void biasWeffBK(BiasTab tab, const real* dWeff, int L, int H, int C) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= L * C) return;
  int c = t % C, l = t / C;
  real g = tab.gw[l][c], sg = 0;
  real* pg = tab.pg[l];
  for (int h = 0; h < H; ++h) {
    real dw = dWeff[(l * H + h) * C + c];
    if (pg) pg[h * C + c] += g * dw;
    sg += tab.pw[l][h * C + c] * dw;
  }
  if (tab.gg[l]) tab.gg[l][c] += sg;
}
__global__ void winPermAllK(real* pbAll, PtrTab out, int N, int L, int H, bool back) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int LH = L * H;
  if (t >= (size_t)N * WK * LH) return;
  int lh = (int)(t % LH), l = lh / H, h = lh % H;
  size_t r = t / LH; int j = (int)(r % WK); size_t qa = r / WK; int w = (int)(qa / WQ), i = (int)(qa % WQ);
  size_t o = (((size_t)w * H + h) * WQ + i) * WK + j;
  if (back) pbAll[t] = out.p[l][o]; else out.p[l][o] = pbAll[t];
}
__global__ void tokPermAllK(real* pbAll, PtrTab out, size_t P, int L, int H, bool back) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int LH = L * H;
  if (t >= P * LH) return;
  int lh = (int)(t % LH), l = lh / H, h = lh % H;
  size_t p = t / LH;
  if (back) pbAll[t] = out.p[l][(size_t)h * P + p]; else out.p[l][(size_t)h * P + p] = pbAll[t];
}

// the pairwise conditioner's relative encoding from its four tables
__device__ inline void relRows(const int* asym, const int* ent, const int* res, const int* sym, int i, int j, int& dRes, int& dTok,
                               int& dChain, bool& sameEnt) {
  const int rmax = 32, smax = 2;
  auto clip = [](int v, int lo, int hi) { return v < lo ? lo : v > hi ? hi : v; };
  bool sameChain = asym[i] == asym[j], sameRes = res[i] == res[j];
  sameEnt = ent[i] == ent[j];
  dRes = sameChain ? clip(res[i] - res[j] + rmax, 0, 2 * rmax) : 2 * rmax + 1;
  dTok = sameChain && sameRes ? clip(i - j + rmax, 0, 2 * rmax) : 2 * rmax + 1;
  dChain = sameEnt ? clip(sym[i] - sym[j] + smax, 0, 2 * smax) : 2 * smax + 1;
}
__global__ void relEmbK(const int* asym, const int* ent, const int* res, const int* sym, const real* wP, const real* wT,
                        const real* wE, const real* wC, real* out, int T, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * T * C) return;
  int c = t % C; size_t ij = t / C; int i = ij / T, j = ij % T;
  int dR, dT, dC; bool se; relRows(asym, ent, res, sym, i, j, dR, dT, dC, se);
  out[t] = wP[(size_t)dR * C + c] + wT[(size_t)dT * C + c] + (se ? wE[c] : (real)0) + wC[(size_t)dC * C + c];
}
__global__ void relEmbBK(const real* g, const int* asym, const int* ent, const int* res, const int* sym, real* gP, real* gT,
                         real* gE, real* gC, int T, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * T * C) return;
  int c = t % C; size_t ij = t / C; int i = ij / T, j = ij % T;
  int dR, dT, dC; bool se; relRows(asym, ent, res, sym, i, j, dR, dT, dC, se);
  if (gP) addFxT(&gP[(size_t)dR * C + c], g[t]);
  if (gT) addFxT(&gT[(size_t)dT * C + c], g[t]);
  if (se && gE) addFxT(&gE[c], g[t]);
  if (gC) addFxT(&gC[(size_t)dC * C + c], g[t]);
}
// cos(2 pi (t w + b)), one row; its parameters' gradient (t a constant here)
__global__ void fourK(const real* w, const real* b, real tt, real* y, int F) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < F) y[k] = cos(2 * (real)M_PI * (tt * w[k] + b[k]));
}
__global__ void fourBK(const real* w, const real* b, real tt, const real* g, real* gw, real* gb, int F) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= F) return;
  real s = -g[k] * sin(2 * (real)M_PI * (tt * w[k] + b[k])) * 2 * (real)M_PI;
  if (gw) gw[k] += s * tt;
  if (gb) gb[k] += s;
}

// ---------------------------------------------------------------- fast norms, conditioning, and attentions
__global__ void lnParamParBK(const real* gy, const real* xhat, real* part, size_t rows, int C) {
  __shared__ real shW[8][33], shB[8][33];
  int c = blockIdx.x * 32 + threadIdx.x;
  real sw = 0, sb = 0;
  if (c < C) {
    for (size_t r = (size_t)blockIdx.y * 8 + threadIdx.y; r < rows; r += (size_t)gridDim.y * 8) {
      real g = gy[r * C + c];
      sw += g * xhat[r * C + c];
      sb += g;
    }
  }
  shW[threadIdx.y][threadIdx.x] = sw;
  shB[threadIdx.y][threadIdx.x] = sb;
  __syncthreads();
  if (threadIdx.y == 0 && c < C) {
    for (int y = 1; y < 8; ++y) { sw += shW[y][threadIdx.x]; sb += shB[y][threadIdx.x]; }
    part[(size_t)blockIdx.y * 2 * C + c] = sw;
    part[(size_t)blockIdx.y * 2 * C + C + c] = sb;
  }
}
inline void lnParamsBwd(const real* gy, const real* xhat, Param* w, Param* b, size_t rows, int C) {
  real *gw = w ? w->g : nullptr, *gb = b ? b->g : nullptr;
  if ((!gw && !gb) || !rows || !C) return;
  Scratch sc;
  int G = (int)std::min<size_t>((rows + 7) / 8, 256);
  real* part = ARENA.get((size_t)G * 2 * C);
  lnParamParBK<<<dim3((C + 31) / 32, G), dim3(32, 8), 0, STREAM>>>(gy, xhat, part, rows, C);
  addParts(gw, part, G, C, 2 * C, 0);
  addParts(gb, part, G, C, 2 * C, C);
}
inline Node* be2Linear(Tape& t, Node* x, Param& W, Param* b, int out) {
  const int in = (int)x->cols; const size_t rows = x->rows;
  Param* Wp = &W;
  return t.custom(rows, out, [=](Node* y) {
    mmBT(x->v, Wp->w, y->v, (int)rows, out, in);
    if (b) biasK<<<blocks(rows * out), 256, 0, STREAM>>>(y->v, b->w, rows, out);
  }, [=](Node* y) {
    if (Wp->g) mmAT(y->g, x->v, Wp->g, (int)rows, out, in, 1);
    if (b && b->g) colSum(b->g, y->g, rows, out);
    mm(y->g, Wp->w, x->g, (int)rows, out, in, 1);
  });
}
inline Node* be2Ln(Tape& t, Node* x, Param* w, Param* b, real eps = (real)1e-5) {
  const int C = (int)x->cols; const size_t rows = x->rows;
  real *xhat = ARENA.get(x->n()), *inv = ARENA.get(rows);
  return t.custom(rows, C, [=](Node* y) {
    tp::lnFK<<<blocks(rows, 8), 256, 0, STREAM>>>(x->v, y->v, xhat, inv, rows, C, w ? w->w : nullptr, b ? b->w : nullptr, eps);
  }, [=](Node* y) {
    tp::lnBK<<<blocks(rows, 8), 256, 0, STREAM>>>(x->g, y->g, xhat, inv, rows, C, w ? w->w : nullptr);
    lnParamsBwd(y->g, xhat, w, b, rows, C);
  });
}
inline Node* be2Add(Tape& t, Node* a, Node* b) {
  return t.custom(a->rows, a->cols, [=](Node* y) {
    tp::addBK<<<blocks(a->n()), 256, 0, STREAM>>>(a->v, b->v, y->v, a->n(), b->n());
  }, [=](Node* y) {
    tp::accK<<<blocks(a->n()), 256, 0, STREAM>>>(a->g, y->g, a->n());
    if (b->n() == a->n()) tp::accK<<<blocks(a->n()), 256, 0, STREAM>>>(b->g, y->g, a->n());
    else colSum(b->g, y->g, a->rows, (int)b->n());
  });
}

// LN([a | b]) without materialising the concatenation
__global__ void catLnFK(const real* a, int CA, const real* b, int CB, real* y, real* xhat, real* inv,
                        size_t rows, const real* w, const real* bias, real eps) {
  size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31, C = CA + CB;
  if (row >= rows) return;
  const real *ar = a + row * CA, *br = b + row * CB;
  real s = 0;
  for (int c = lane; c < C; c += 32) s += c < CA ? ar[c] : br[c - CA];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  real mean = s / C, v = 0;
  for (int c = lane; c < C; c += 32) { real d = (c < CA ? ar[c] : br[c - CA]) - mean; v += d * d; }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  real iv = (real)1 / sqrt(v / C + eps);
  if (lane == 0) inv[row] = iv;
  for (int c = lane; c < C; c += 32) {
    real h = ((c < CA ? ar[c] : br[c - CA]) - mean) * iv;
    xhat[row * C + c] = h;
    y[row * C + c] = h * (w ? w[c] : (real)1) + (bias ? bias[c] : (real)0);
  }
}
__global__ void catLnBK(real* ga, int CA, real* gb, int CB, const real* gy, const real* xhat, const real* inv,
                        size_t rows, const real* w) {
  size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31, C = CA + CB;
  if (row >= rows) return;
  real s1 = 0, s2 = 0;
  for (int c = lane; c < C; c += 32) {
    real g = gy[row * C + c] * (w ? w[c] : (real)1);
    s1 += g; s2 += g * xhat[row * C + c];
  }
  for (int o = 16; o; o >>= 1) { s1 += __shfl_xor_sync(~0u, s1, o); s2 += __shfl_xor_sync(~0u, s2, o); }
  s1 /= C; s2 /= C;
  real iv = inv[row];
  for (int c = lane; c < C; c += 32) {
    real g = gy[row * C + c] * (w ? w[c] : (real)1);
    real dx = iv * (g - s1 - xhat[row * C + c] * s2);
    if (c < CA) ga[row * CA + c] += dx; else gb[row * CB + (c - CA)] += dx;
  }
}
inline Node* be2CatLn(Tape& t, Node* a, Node* b, Param* w, Param* bias, real eps = (real)1e-5) {
  const int CA = (int)a->cols, CB = (int)b->cols, C = CA + CB; const size_t rows = a->rows;
  real *xhat = ARENA.get(rows * C), *inv = ARENA.get(rows);
  return t.custom(rows, C, [=](Node* y) {
    catLnFK<<<blocks(rows, 8), 256, 0, STREAM>>>(a->v, CA, b->v, CB, y->v, xhat, inv, rows,
                                                 w ? w->w : nullptr, bias ? bias->w : nullptr, eps);
  }, [=](Node* y) {
    catLnBK<<<blocks(rows, 8), 256, 0, STREAM>>>(a->g, CA, b->g, CB, y->g, xhat, inv, rows, w ? w->w : nullptr);
    lnParamsBwd(y->g, xhat, w, bias, rows, C);
  });
}

// fused adaLN (CL == 0) and coupling's adaLN([gather(left, idx) | right], cond) (condRow: token-indexed conditioning)
__global__ void adaLnCatFK(const real* left, const int* idx, int CL, const real* right, int CR,
                           const real* cond, const int* condRow, int ldc, int oa, int ob,
                           real* y, real* xhat, real* inv, size_t rows) {
  size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31, C = CL + CR;
  if (row >= rows) return;
  int li = CL ? idx[row] : -1;
  const real* lr = li >= 0 ? left + (size_t)li * CL : nullptr;
  const real* rr = right + row * CR;
  real s = 0;
  for (int c = lane; c < C; c += 32) s += c < CL ? (lr ? lr[c] : (real)0) : rr[c - CL];
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  real mean = s / C, v = 0;
  for (int c = lane; c < C; c += 32) {
    real d = (c < CL ? (lr ? lr[c] : (real)0) : rr[c - CL]) - mean;
    v += d * d;
  }
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  real iv = (real)1 / sqrt(v / C + (real)1e-5);
  if (lane == 0) inv[row] = iv;
  const real* cr = cond + (size_t)(condRow ? condRow[row] : (int)row) * ldc;
  for (int c = lane; c < C; c += 32) {
    real h = ((c < CL ? (lr ? lr[c] : (real)0) : rr[c - CL]) - mean) * iv;
    xhat[row * C + c] = h;
    y[row * C + c] = h * ((real)1 + cr[oa + c]) + cr[ob + c];
  }
}
__global__ void adaLnCatBK(const real* dy, const real* xhat, const real* inv, int CL, int CR,
                           const real* cond, const int* condRow, int ldc, int oa, int ob,
                           real* dLeft, real* gRight, real* gc, real* dcTmp, size_t rows) {
  size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31, C = CL + CR;
  if (row >= rows) return;
  const real* cr = cond + (size_t)(condRow ? condRow[row] : (int)row) * ldc;
  real s1 = 0, s2 = 0;
  for (int c = lane; c < C; c += 32) {
    real gy = dy[row * C + c], xh = xhat[row * C + c], gn = gy * ((real)1 + cr[oa + c]);
    s1 += gn; s2 += gn * xh;
    if (condRow) { dcTmp[row * 2 * C + c] = gy * xh; dcTmp[row * 2 * C + C + c] = gy; }
    else if (gc) { gc[row * ldc + oa + c] += gy * xh; gc[row * ldc + ob + c] += gy; }
  }
  for (int o = 16; o; o >>= 1) { s1 += __shfl_xor_sync(~0u, s1, o); s2 += __shfl_xor_sync(~0u, s2, o); }
  s1 /= C; s2 /= C;
  real iv = inv[row];
  for (int c = lane; c < C; c += 32) {
    real gn = dy[row * C + c] * ((real)1 + cr[oa + c]);
    real dx = iv * (gn - s1 - xhat[row * C + c] * s2);
    if (c < CL) dLeft[row * CL + c] = dx; else gRight[row * CR + (c - CL)] += dx;
  }
}
inline Node* be2CatGatherAdaLn(Tape& t, Node* left, const int* idx, const Csr& idxCsr, Node* right,
                               Node* cond, int oa, int ob, const int* condRow = nullptr, const Csr* condCsr = nullptr) {
  const int CL = left ? (int)left->cols : 0, CR = (int)right->cols, C = CL + CR, ldc = (int)cond->cols;
  const size_t rows = right->rows;
  real *xhat = ARENA.get(rows * C), *inv = ARENA.get(rows);
  Csr cs = condCsr ? *condCsr : Csr{};
  return t.custom(rows, C, [=](Node* y) {
    adaLnCatFK<<<blocks(rows, 8), 256, 0, STREAM>>>(left ? left->v : nullptr, idx, CL, right->v, CR, cond->v, condRow,
                                                    ldc, oa, ob, y->v, xhat, inv, rows);
  }, [=](Node* y) {
    Scratch sc;
    real *dLeft = CL ? ARENA.get(rows * CL) : nullptr, *dcTmp = condRow ? ARENA.get(rows * 2 * C) : nullptr;
    adaLnCatBK<<<blocks(rows, 8), 256, 0, STREAM>>>(y->g, xhat, inv, CL, CR, cond->v, condRow, ldc, oa, ob,
                                                    dLeft, right->g, cond->g, dcTmp, rows);
    if (CL && idxCsr.R > 0)
      csrScatterColsBK<<<blocks((size_t)idxCsr.R * CL), 256, 0, STREAM>>>(left->g, CL, 0, dLeft, CL, 0, idxCsr.off, idxCsr.perm, idxCsr.R, CL);
    if (condRow && cs.R > 0) {
      if (ob == oa + C)
        csrScatterColsBK<<<blocks((size_t)cs.R * 2 * C), 256, 0, STREAM>>>(cond->g, ldc, oa, dcTmp, 2 * C, 0, cs.off, cs.perm, cs.R, 2 * C);
      else {
        csrScatterColsBK<<<blocks((size_t)cs.R * C), 256, 0, STREAM>>>(cond->g, ldc, oa, dcTmp, 2 * C, 0, cs.off, cs.perm, cs.R, C);
        csrScatterColsBK<<<blocks((size_t)cs.R * C), 256, 0, STREAM>>>(cond->g, ldc, ob, dcTmp, 2 * C, C, cs.off, cs.perm, cs.R, C);
      }
    }
  });
}
inline Node* be2AdaLn(Tape& t, Node* x, Node* cond, int oa, int ob, const int* condRow = nullptr, const Csr* condCsr = nullptr) {
  return be2CatGatherAdaLn(t, nullptr, nullptr, Csr{}, x, cond, oa, ob, condRow, condCsr);
}
__global__ void gateMappedFK(const real* x, const real* h, const real* cond, const int* condRow, int ldc, int og,
                             real* y, size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  size_t r = t / C; int c = (int)(t % C); int cr = condRow ? condRow[r] : (int)r;
  y[t] = x[t] + cond[(size_t)cr * ldc + og + c] * h[t];
}
__global__ void gateMappedBK(const real* gy, const real* h, const real* cond, const int* condRow, int ldc, int og,
                             real* gx, real* gh, real* gc, real* dcTmp, size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  size_t r = t / C; int c = (int)(t % C); int cr = condRow ? condRow[r] : (int)r;
  real dy = gy[t];
  gx[t] += dy;
  gh[t] += dy * cond[(size_t)cr * ldc + og + c];
  if (condRow) dcTmp[t] = dy * h[t];
  else gc[r * ldc + og + c] += dy * h[t];
}
inline Node* be2GatedAdd(Tape& t, Node* x, Node* h, Node* cond, int og, const int* condRow = nullptr, const Csr* condCsr = nullptr) {
  const int C = (int)x->cols, ldc = (int)cond->cols; const size_t rows = x->rows;
  Csr cs = condCsr ? *condCsr : Csr{};
  return t.custom(rows, C, [=](Node* y) {
    gateMappedFK<<<blocks(x->n()), 256, 0, STREAM>>>(x->v, h->v, cond->v, condRow, ldc, og, y->v, rows, C);
  }, [=](Node* y) {
    Scratch sc;
    real* dcTmp = condRow ? ARENA.get(x->n()) : nullptr;
    gateMappedBK<<<blocks(x->n()), 256, 0, STREAM>>>(y->g, h->v, cond->v, condRow, ldc, og, x->g, h->g, cond->g, dcTmp, rows, C);
    if (condRow && cs.R > 0)
      csrScatterColsBK<<<blocks((size_t)cs.R * C), 256, 0, STREAM>>>(cond->g, ldc, og, dcTmp, C, 0, cs.off, cs.perm, cs.R, C);
  });
}

// conditioning's silu(xhat * w0 + b0) from a shared xhat(cond)
__global__ void affineSiluFK(const real* xhat, const real* w, const real* b, real* y, size_t rows, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  int c = (int)(t % C);
  real z = xhat[t] * (w ? w[c] : (real)1) + (b ? b[c] : (real)0);
  y[t] = z / ((real)1 + exp(-z));
}
__global__ void affineSiluBK(const real* dh, const real* xhat, const real* w, const real* b,
                             real* gxhat, real* part, size_t rows, int C) {
  __shared__ real shW[8][33], shB[8][33];
  int c = blockIdx.x * 32 + threadIdx.x;
  real sw = 0, sb = 0;
  if (c < C) {
    real wc = w ? w[c] : (real)1, bc = b ? b[c] : (real)0;
    for (size_t r = (size_t)blockIdx.y * 8 + threadIdx.y; r < rows; r += (size_t)gridDim.y * 8) {
      size_t t = r * C + c;
      real xh = xhat[t], z = xh * wc + bc, sg = (real)1 / ((real)1 + exp(-z));
      real dz = dh[t] * sg * ((real)1 + z * ((real)1 - sg));
      gxhat[t] += dz * wc;
      sw += dz * xh;
      sb += dz;
    }
  }
  if (!part) return;
  shW[threadIdx.y][threadIdx.x] = sw;
  shB[threadIdx.y][threadIdx.x] = sb;
  __syncthreads();
  if (threadIdx.y == 0 && c < C) {
    for (int y = 1; y < 8; ++y) { sw += shW[y][threadIdx.x]; sb += shB[y][threadIdx.x]; }
    part[(size_t)blockIdx.y * 2 * C + c] = sw;
    part[(size_t)blockIdx.y * 2 * C + C + c] = sb;
  }
}
inline Node* condFromXhat(Tape& t, Node* cNorm, size_t rows, Param& w0, Param* b0, Param& w2, Param* b2, int width) {
  const int C = (int)cNorm->cols;
  real* h = ARENA.get(rows * C);
  Param *pw0 = &w0, *pw2 = &w2;
  return t.custom(rows, width, [=](Node* y) {
    affineSiluFK<<<blocks(rows * C), 256, 0, STREAM>>>(cNorm->v, pw0->w, b0 ? b0->w : nullptr, h, rows, C);
    mmBT(h, pw2->w, y->v, (int)rows, width, C);
    if (b2) biasK<<<blocks(rows * width), 256, 0, STREAM>>>(y->v, b2->w, rows, width);
  }, [=](Node* y) {
    Scratch sc;
    if (pw2->g) mmAT(y->g, h, pw2->g, (int)rows, width, C, 1);
    if (b2 && b2->g) colSum(b2->g, y->g, rows, width);
    real* dh = ARENA.get(rows * C);
    mm(y->g, pw2->w, dh, (int)rows, width, C, 0);
    bool want0 = pw0->g || (b0 && b0->g);
    int G = (int)std::min<size_t>((rows + 7) / 8, 64);
    real* part = want0 ? ARENA.get((size_t)G * 2 * C) : nullptr;
    affineSiluBK<<<dim3((C + 31) / 32, G), dim3(32, 8), 0, STREAM>>>(dh, cNorm->v, pw0->w, b0 ? b0->w : nullptr,
                                                                     cNorm->g, part, rows, C);
    if (want0) {
      addParts(pw0->g, part, G, C, 2 * C, 0);
      if (b0) addParts(b0->g, part, G, C, 2 * C, C);
    }
  });
}

// token full attention (cuBLAS strided-batched GEMM + warp softmax) and gated output, from packed qkvg [T, 4 D]
__global__ void tokQkvSplitK(const real* qkvg, const real* qb, real* qh, real* kh, real* vh, int T, int H, int HD) {
  const int D = H * HD;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * D) return;
  int q = (int)(t / D), c = (int)(t % D), h = c / HD, d = c % HD;
  size_t o = ((size_t)h * T + q) * HD + d, base = (size_t)q * 4 * D;
  qh[o] = qkvg[base + c] + qb[c];
  kh[o] = qkvg[base + D + c];
  vh[o] = qkvg[base + 2 * D + c];
}
__global__ void tokSoftmaxFK(real* P, const real* bias, const int* live, int H, int T) {
  size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= (size_t)H * T) return;
  real* p = P + row * T;
  const real* b = bias + row * T;
  real mx = -INFINITY;
  for (int j = lane; j < T; j += 32) {
    real l = live[j] ? p[j] + b[j] : (real)-1e6;
    p[j] = l; mx = fmax(mx, l);
  }
  for (int o = 16; o; o >>= 1) mx = fmax(mx, __shfl_xor_sync(~0u, mx, o));
  real sum = 0;
  for (int j = lane; j < T; j += 32) { real e = exp(p[j] - mx); p[j] = e; sum += e; }
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  for (int j = lane; j < T; j += 32) p[j] /= sum;
}
__global__ void tokGateJoinFK(const real* oh, const real* qkvg, real* o, real* og, int T, int H, int HD) {
  const int D = H * HD;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * D) return;
  int q = (int)(t / D), c = (int)(t % D), h = c / HD, d = c % HD;
  real ov = oh[((size_t)h * T + q) * HD + d];
  o[t] = ov;
  og[t] = ov / ((real)1 + exp(-qkvg[(size_t)q * 4 * D + 3 * D + c]));
}
__global__ void tokGateSplitBK(const real* dog, const real* o, const real* qkvg, real* doh, real* dqkvg, int T, int H, int HD) {
  const int D = H * HD;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * D) return;
  int q = (int)(t / D), c = (int)(t % D), h = c / HD, d = c % HD;
  real dy = dog[t], ov = o[t], sig = (real)1 / ((real)1 + exp(-qkvg[(size_t)q * 4 * D + 3 * D + c]));
  doh[((size_t)h * T + q) * HD + d] = dy * sig;
  dqkvg[(size_t)q * 4 * D + 3 * D + c] = dy * ov * sig * ((real)1 - sig);
}
__global__ void tokSoftmaxBK(real* dP, const real* P, real* gbias, const int* live, int H, int T) {
  size_t row = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= (size_t)H * T) return;
  real* d = dP + row * T;
  const real* p = P + row * T;
  real* gb = gbias ? gbias + row * T : nullptr;
  real dot = 0;
  for (int j = lane; j < T; j += 32) dot += p[j] * d[j];
  for (int o = 16; o; o >>= 1) dot += __shfl_xor_sync(~0u, dot, o);
  for (int j = lane; j < T; j += 32) {
    real v = live[j] ? p[j] * (d[j] - dot) : (real)0;
    d[j] = v;
    if (gb) gb[j] += v;
  }
}
__global__ void tokQkvJoinBK(const real* dqh, const real* dkh, const real* dvh, real* dqkvg, int T, int H, int HD) {
  const int D = H * HD;
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)T * D) return;
  int q = (int)(t / D), c = (int)(t % D), h = c / HD, d = c % HD;
  size_t i = ((size_t)h * T + q) * HD + d, base = (size_t)q * 4 * D;
  dqkvg[base + c] = dqh[i];
  dqkvg[base + D + c] = dkh[i];
  dqkvg[base + 2 * D + c] = dvh[i];
}

// windowed atom attention (WQ 32, WK 128, HD 32): one CTA per (window, head), shared-memory tiled, zero atomics
__global__ void winAttnGateFK(const real* qkvg, const real* qb, const real* bias, const int* live,
                              real* P, real* o, real* og, int N, int H) {
  // After all Q reads, reuse the same storage as eight warp rows with 129 entries.
  static_assert(8 * 129 <= 32 * 33);
  __shared__ real Qs[32 * 33], KVs[128][33];
  __shared__ int liveK[128];
  const int w = blockIdx.x / H, h = blockIdx.x % H, wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int D = H * 32, ld = 4 * D;
  const real sc = (real)1 / sqrt((real)32);
  if (threadIdx.x < 128) {
    int ka = w * WQ - CTX + (int)threadIdx.x;
    liveK[threadIdx.x] = (ka >= 0 && ka < N && live[ka]) ? 1 : 0;
  }
  for (int r = wp; r < WQ; r += 8) {
    int qa = w * WQ + r;
    Qs[r * 33 + lane] = qkvg[(size_t)qa * ld + h * 32 + lane] + qb[h * 32 + lane];
  }
  for (int j = wp; j < WK; j += 8) {
    int ka = w * WQ - CTX + j;
    KVs[j][lane] = (ka >= 0 && ka < N) ? qkvg[(size_t)ka * ld + D + h * 32 + lane] : (real)0;
  }
  __syncthreads();
  real pr[4][4];
  const size_t baseP = ((size_t)w * H + h) * WQ * WK;
  for (int m = 0; m < 4; ++m) {
    int i = wp + m * 8;
    real s[4], mx = -INFINITY;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      int j = lane + u * 32;
      real l;
      if (!liveK[j]) l = (real)-1e6;
      else {
        real dot = 0;
#pragma unroll
        for (int d = 0; d < 32; ++d) dot += Qs[i * 33 + d] * KVs[j][d];
        l = dot * sc + bias[baseP + i * WK + j];
      }
      s[u] = l; mx = fmax(mx, l);
    }
    for (int off = 16; off; off >>= 1) mx = fmax(mx, __shfl_xor_sync(~0u, mx, off));
    real sum = 0;
#pragma unroll
    for (int u = 0; u < 4; ++u) { s[u] = exp(s[u] - mx); sum += s[u]; }
    for (int off = 16; off; off >>= 1) sum += __shfl_xor_sync(~0u, sum, off);
#pragma unroll
    for (int u = 0; u < 4; ++u) { real pv = s[u] / sum; pr[m][u] = pv; P[baseP + i * WK + lane + u * 32] = pv; }
  }
  __syncthreads();
  for (int j = wp; j < WK; j += 8) {
    int ka = w * WQ - CTX + j;
    KVs[j][lane] = (ka >= 0 && ka < N) ? qkvg[(size_t)ka * ld + 2 * D + h * 32 + lane] : (real)0;
  }
  __syncthreads();
  real* Ps = Qs + wp * 129;
  for (int m = 0; m < 4; ++m) {
    int i = wp + m * 8, qa = w * WQ + i;
#pragma unroll
    for (int u = 0; u < 4; ++u) Ps[lane + u * 32] = pr[m][u];
    __syncwarp();
    real ov = 0;
    for (int j = 0; j < WK; ++j) ov += Ps[j] * KVs[j][lane];
    __syncwarp();
    size_t oa = (size_t)qa * D + h * 32 + lane;
    o[oa] = ov;
    og[oa] = ov / ((real)1 + exp(-qkvg[(size_t)qa * ld + 3 * D + h * 32 + lane]));
  }
}
__global__ void winAttnGateBwdQK(const real* qkvg, const real* P, const real* o, const real* dog, const int* live,
                                 real* dl, real* dqkvg, real* partQb, real* gbias, int N, int H) {
  __shared__ real dOs[32 * 33], KVs[128][33];
  __shared__ int liveK[128];
  const int w = blockIdx.x / H, h = blockIdx.x % H, wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int D = H * 32, ld = 4 * D;
  const real sc = (real)1 / sqrt((real)32);
  if (threadIdx.x < 128) {
    int ka = w * WQ - CTX + (int)threadIdx.x;
    liveK[threadIdx.x] = (ka >= 0 && ka < N && live[ka]) ? 1 : 0;
  }
  for (int r = wp; r < WQ; r += 8) {
    int qa = w * WQ + r;
    size_t oa = (size_t)qa * D + h * 32 + lane, ga = (size_t)qa * ld + 3 * D + h * 32 + lane;
    real dy = dog[oa], ov = o[oa], sig = (real)1 / ((real)1 + exp(-qkvg[ga]));
    dOs[r * 33 + lane] = dy * sig;
    dqkvg[ga] = dy * ov * sig * ((real)1 - sig);
  }
  for (int j = wp; j < WK; j += 8) {
    int ka = w * WQ - CTX + j;
    KVs[j][lane] = (ka >= 0 && ka < N) ? qkvg[(size_t)ka * ld + 2 * D + h * 32 + lane] : (real)0;
  }
  __syncthreads();
  real ds[4][4];
  const size_t baseP = ((size_t)w * H + h) * WQ * WK;
  for (int m = 0; m < 4; ++m) {
    int i = wp + m * 8;
    real dp[4], pv[4], dot = 0;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      int j = lane + u * 32;
      real s = 0;
#pragma unroll
      for (int d = 0; d < 32; ++d) s += dOs[i * 33 + d] * KVs[j][d];
      dp[u] = s; pv[u] = P[baseP + i * WK + j];
      dot += pv[u] * s;
    }
    for (int off = 16; off; off >>= 1) dot += __shfl_xor_sync(~0u, dot, off);
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      int j = lane + u * 32;
      real dv = liveK[j] ? pv[u] * (dp[u] - dot) : (real)0;
      ds[m][u] = dv;
      size_t at = baseP + i * WK + j;
      dl[at] = dv;
      if (gbias) gbias[at] += dv;
    }
  }
  __syncthreads();
  for (int j = wp; j < WK; j += 8) {
    int ka = w * WQ - CTX + j;
    KVs[j][lane] = (ka >= 0 && ka < N) ? qkvg[(size_t)ka * ld + D + h * 32 + lane] : (real)0;
  }
  __syncthreads();
  real* Ds = dOs + wp * 129;
  real qbs = 0;
  for (int m = 0; m < 4; ++m) {
    int i = wp + m * 8, qa = w * WQ + i;
#pragma unroll
    for (int u = 0; u < 4; ++u) Ds[lane + u * 32] = ds[m][u];
    __syncwarp();
    real dqv = 0;
    for (int j = 0; j < WK; ++j) dqv += Ds[j] * KVs[j][lane];
    __syncwarp();
    dqv *= sc;
    dqkvg[(size_t)qa * ld + h * 32 + lane] = dqv;
    qbs += dqv;
  }
  if (partQb) {
    __syncthreads();
    dOs[wp * 33 + lane] = qbs;
    __syncthreads();
    if (wp == 0) {
      real s = 0;
      for (int k = 0; k < 8; ++k) s += dOs[k * 33 + lane];
      partQb[(size_t)w * D + h * 32 + lane] = s;
    }
  }
}
__global__ void winAttnBwdKVK(const real* qkvg, const real* qb, const real* P, const real* dl, const real* dog,
                              real* dqkvg, int NW, int H) {
  __shared__ real Qs[32][33], dOs[32][33], dls[32][33], Ps[32][33];
  const int kw = blockIdx.x / H, h = blockIdx.x % H, wp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int D = H * 32, ld = 4 * D;
  const real sc = (real)1 / sqrt((real)32);
  real dk[4] = {0, 0, 0, 0}, dv[4] = {0, 0, 0, 0};
  for (int w = max(0, kw - 2); w <= min(NW - 1, kw + 2); ++w) {
    int j0 = (kw - w) * WQ + CTX;
    const size_t baseP = ((size_t)w * H + h) * WQ * WK;
    for (int q = wp; q < WQ; q += 8) {
      int qa = w * WQ + q;
      Qs[q][lane] = (qkvg[(size_t)qa * ld + h * 32 + lane] + qb[h * 32 + lane]) * sc;
      real sig = (real)1 / ((real)1 + exp(-qkvg[(size_t)qa * ld + 3 * D + h * 32 + lane]));
      dOs[q][lane] = dog[(size_t)qa * D + h * 32 + lane] * sig;
      int j = j0 + lane;
      bool ok = j >= 0 && j < WK;
      dls[q][lane] = ok ? dl[baseP + q * WK + j] : (real)0;
      Ps[q][lane] = ok ? P[baseP + q * WK + j] : (real)0;
    }
    __syncthreads();
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      int ki = wp + m * 8, j = j0 + ki;
      if (j >= 0 && j < WK) {
        for (int q = 0; q < WQ; ++q) {
          dk[m] += dls[q][ki] * Qs[q][lane];
          dv[m] += Ps[q][ki] * dOs[q][lane];
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    int ka = kw * WQ + wp + m * 8;
    dqkvg[(size_t)ka * ld + D + h * 32 + lane] = dk[m];
    dqkvg[(size_t)ka * ld + 2 * D + h * 32 + lane] = dv[m];
  }
}

// ---------------------------------------------------------------- the graph
inline const std::string SM = "structure_module/";
struct Graph { Weights& W; const Batch& b; Tape& t; std::string root = SM; };   // (root: the weights' prefix, the trunk's input embedder "")

// fc3(silu(fc1 x) * fc2 x), fc1 | fc2 packed as one GEMM
inline Node* swiglu(Graph& g, Node* x, const std::string& p, int l) {
  Weights& W = g.W;
  const int Cin = (int)x->cols;
  const int I = W.dim(g.root + p + "fc1/weight", l < 0 ? 0 : 1), Co = W.dim(g.root + p + "fc3/weight", l < 0 ? 0 : 1);
  Param &w1 = W.get(g.root + p + "fc1/weight", l), &w2 = W.get(g.root + p + "fc2/weight", l),
        &w3 = W.get(g.root + p + "fc3/weight", l);
  const size_t rows = x->rows, n1 = (size_t)I * Cin;
  real *W12 = ARENA.get(2 * n1), *h12 = ARENA.get(rows * 2 * I), *gate = ARENA.get(rows * I);
  Param *p1 = &w1, *p2 = &w2, *p3 = &w3;
  return g.t.custom(rows, Co, [=](Node* y) {
    GK(cudaMemcpyAsync(W12, p1->w, n1 * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    GK(cudaMemcpyAsync(W12 + n1, p2->w, n1 * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
    mmBT(x->v, W12, h12, (int)rows, 2 * I, Cin);
    swigluK<<<blocks(rows * I), 256, 0, STREAM>>>(h12, gate, rows, I);
    mmBT(gate, p3->w, y->v, (int)rows, Co, I);
  }, [=](Node* y) {
    Scratch sc;
    if (p3->g) mmAT(y->g, gate, p3->g, (int)rows, Co, I, 1);
    real *dgate = ARENA.get(rows * I), *dh12 = ARENA.get(rows * 2 * I);
    mm(y->g, p3->w, dgate, (int)rows, Co, I, 0);
    swigluBwdK<<<blocks(rows * I), 256, 0, STREAM>>>(h12, dgate, dh12, rows, I);
    if (p1->g || p2->g) {
      real* dW12 = ARENA.get(2 * n1);
      mmAT(dh12, x->v, dW12, (int)rows, 2 * I, Cin, 0);
      if (p1->g) tp::accK<<<blocks(n1), 256, 0, STREAM>>>(p1->g, dW12, n1);
      if (p2->g) tp::accK<<<blocks(n1), 256, 0, STREAM>>>(p2->g, dW12 + n1, n1);
    }
    mm(dh12, W12, x->g, (int)rows, 2 * I, Cin, 1);
  });
}
inline Node* transition(Graph& g, Node* x, const std::string& p, int l) {      // x + swiglu(LN x)
  Weights& W = g.W;
  return be2Add(g.t, x, swiglu(g, be2Ln(g.t, x, &W.get(g.root + p + "norm/weight", l), W.opt(g.root + p + "norm/bias", l)), p, l));
}
inline Node* layerCondition(Graph& g, Node* c, const std::string& p, int l, int width) {
  Weights& W = g.W;
  return be2Linear(g.t, g.t.silu(be2Ln(g.t, c, &W.get(g.root + p + "cond_0/weight", l), W.opt(g.root + p + "cond_0/bias", l))),
                   W.get(g.root + p + "cond_2/weight", l), W.opt(g.root + p + "cond_2/bias", l), width);
}
inline Node* conditioned(Graph& g, Node* x, Node* cond, const std::string& p, const std::string& att, int l, Node* bias,
                         AttnShape a, const int* condRow = nullptr, const Csr* condCsr = nullptr) {
  Tape& t = g.t; Weights& W = g.W;
  const int D = (int)x->cols, R = a.R;
  Node* h = be2AdaLn(t, x, cond, 0, D, condRow, condCsr);
  Param &wQkv = W.get(g.root + p + att + "proj_qkv/weight", l), &wG = W.get(g.root + p + att + "proj_g/weight", l),
        &qb = W.get(g.root + p + att + "proj_q_bias", l), &wO = W.get(g.root + p + att + "proj_o/weight", l);
  const bool fastWin = a.window && R > 0 && R % WQ == 0 && a.HD == 32 && a.K == WK;
  const bool fastTok = !a.window && R > 0 && a.K == R;
  Node* ao = nullptr;
  if (fastWin || fastTok) {
    const size_t nQkv = (size_t)3 * D * D, nG = (size_t)D * D;
    real *Wqkvg = ARENA.get(nQkv + nG), *qkvg = ARENA.get((size_t)R * 4 * D);
    real *P = ARENA.get((size_t)R * a.H * a.K), *o = ARENA.get((size_t)R * D), *og = ARENA.get((size_t)R * D);
    Param *pQkv = &wQkv, *pG = &wG, *pQb = &qb, *pO = &wO;
    ao = t.custom(R, D, [=](Node* y) {
      GK(cudaMemcpyAsync(Wqkvg, pQkv->w, nQkv * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
      GK(cudaMemcpyAsync(Wqkvg + nQkv, pG->w, nG * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
      mmBT(h->v, Wqkvg, qkvg, R, 4 * D, D);
      if (fastWin) {
        winAttnGateFK<<<(R / WQ) * a.H, 256, 0, STREAM>>>(qkvg, pQb->w, bias->v, a.live, P, o, og, R, a.H);
      } else {
        Scratch sc;
        const size_t nHD = (size_t)a.H * R * a.HD;
        real *qh = ARENA.get(nHD), *kh = ARENA.get(nHD), *vh = ARENA.get(nHD), *oh = ARENA.get(nHD);
        tokQkvSplitK<<<blocks((size_t)R * D), 256, 0, STREAM>>>(qkvg, pQb->w, qh, kh, vh, R, a.H, a.HD);
        const real scale = (real)1 / sqrt((real)a.HD);
        bmm(false, true, R, R, a.HD, qh, (long long)R * a.HD, kh, (long long)R * a.HD, P, (long long)R * R, a.H, (real)0, scale);
        tokSoftmaxFK<<<blocks((size_t)a.H * R, 8), 256, 0, STREAM>>>(P, bias->v, a.live, a.H, R);
        bmm(false, false, R, a.HD, R, P, (long long)R * R, vh, (long long)R * a.HD, oh, (long long)R * a.HD, a.H);
        tokGateJoinFK<<<blocks((size_t)R * D), 256, 0, STREAM>>>(oh, qkvg, o, og, R, a.H, a.HD);
      }
      mmBT(og, pO->w, y->v, R, D, D);
    }, [=](Node* y) {
      Scratch sc;
      if (pO->g) mmAT(y->g, og, pO->g, R, D, D, 1);
      real *dog = ARENA.get((size_t)R * D), *dqkvg = ARENA.get((size_t)R * 4 * D);
      mm(y->g, pO->w, dog, R, D, D, 0);
      if (fastWin) {
        const int NW = R / WQ;
        real *dl = ARENA.get((size_t)R * a.H * WK), *partQb = pQb->g ? ARENA.get((size_t)NW * D) : nullptr;
        winAttnGateBwdQK<<<NW * a.H, 256, 0, STREAM>>>(qkvg, P, o, dog, a.live, dl, dqkvg, partQb, bias->g, R, a.H);
        addParts(pQb->g, partQb, NW, D);
        winAttnBwdKVK<<<NW * a.H, 256, 0, STREAM>>>(qkvg, pQb->w, P, dl, dog, dqkvg, NW, a.H);
      } else {
        const size_t nHD = (size_t)a.H * R * a.HD;
        real *qh = ARENA.get(nHD), *kh = ARENA.get(nHD), *vh = ARENA.get(nHD), *doh = ARENA.get(nHD);
        real *dqh = ARENA.get(nHD), *dkh = ARENA.get(nHD), *dvh = ARENA.get(nHD), *dP = ARENA.get((size_t)a.H * R * R);
        tokQkvSplitK<<<blocks((size_t)R * D), 256, 0, STREAM>>>(qkvg, pQb->w, qh, kh, vh, R, a.H, a.HD);
        tokGateSplitBK<<<blocks((size_t)R * D), 256, 0, STREAM>>>(dog, o, qkvg, doh, dqkvg, R, a.H, a.HD);
        bmm(true, false, R, a.HD, R, P, (long long)R * R, doh, (long long)R * a.HD, dvh, (long long)R * a.HD, a.H);
        bmm(false, true, R, R, a.HD, doh, (long long)R * a.HD, vh, (long long)R * a.HD, dP, (long long)R * R, a.H);
        tokSoftmaxBK<<<blocks((size_t)a.H * R, 8), 256, 0, STREAM>>>(dP, P, bias->g, a.live, a.H, R);
        const real scale = (real)1 / sqrt((real)a.HD);
        bmm(false, false, R, a.HD, R, dP, (long long)R * R, kh, (long long)R * a.HD, dqh, (long long)R * a.HD, a.H, (real)0, scale);
        bmm(true, false, R, a.HD, R, dP, (long long)R * R, qh, (long long)R * a.HD, dkh, (long long)R * a.HD, a.H, (real)0, scale);
        tokQkvJoinBK<<<blocks((size_t)R * D), 256, 0, STREAM>>>(dqh, dkh, dvh, dqkvg, R, a.H, a.HD);
        if (pQb->g) colSum(pQb->g, dqkvg, R, D, 4 * D);
      }
      if (pQkv->g || pG->g) {
        real* dW = ARENA.get(nQkv + nG);
        mmAT(dqkvg, h->v, dW, R, 4 * D, D, 0);
        if (pQkv->g) tp::accK<<<blocks(nQkv), 256, 0, STREAM>>>(pQkv->g, dW, nQkv);
        if (pG->g) tp::accK<<<blocks(nG), 256, 0, STREAM>>>(pG->g, dW + nQkv, nG);
      }
      mm(dqkvg, Wqkvg, h->g, R, 4 * D, D, 1);
    });
  } else {
    Node* qkv = be2Linear(t, h, wQkv, nullptr, 3 * D);
    Node* gt = t.sigmoid(be2Linear(t, h, wG, nullptr, D));
    Node* o = t.attention(qkv, qb, bias, a);
    ao = be2Linear(t, t.mul(gt, o), wO, nullptr, D);
  }
  x = be2GatedAdd(t, x, ao, cond, 2 * D, condRow, condCsr);
  Node* m = swiglu(g, be2AdaLn(t, x, cond, 3 * D, 4 * D, condRow, condCsr), p + "transition/", l);
  return be2GatedAdd(t, x, m, cond, 5 * D, condRow, condCsr);
}
// the windowed pair's bias for layer l: LN(p; norm_z, no offset) proj_z -> [NW, H, WQ, WK]
inline Node* windowBias(Graph& g, Node* p, int l, int N, int H) {
  const std::string ab = "layers/atom_block/transformer_layer/attention/attention_layer/pair_bias_attn/";
  Node* pb = be2Linear(g.t, be2Ln(g.t, p, &g.W.get(SM + ab + "norm_z/weight", l), nullptr), g.W.get(SM + ab + "proj_z/weight", l), nullptr, H);
  return g.t.custom(windowBiasElements(N, H), 1, [=](Node* y) { winPermK<<<blocks((size_t)N * WK * H), 256, 0, STREAM>>>(pb->v, y->v, N, H, false); },
                    [=](Node* y) { winPermK<<<blocks((size_t)N * WK * H), 256, 0, STREAM>>>(y->g, pb->g, N, H, true); });
}
inline Node* tokenBias(Graph& g, Node* z, int l, int T, int H) {
  const std::string tb = "layers/token_block/attention/pair_bias_attn/";
  Node* pb = be2Linear(g.t, be2Ln(g.t, z, &g.W.get(SM + tb + "norm_z/weight", l), nullptr), g.W.get(SM + tb + "proj_z/weight", l), nullptr, H);
  const size_t P = (size_t)T * T;
  return g.t.custom(P * H, 1, [=](Node* y) { tokPermK<<<blocks(P * H), 256, 0, STREAM>>>(pb->v, y->v, P, H, false); },
                    [=](Node* y) { tokPermK<<<blocks(P * H), 256, 0, STREAM>>>(y->g, pb->g, P, H, true); });
}
// all layers' biases from one normalisation of src (windowed when win, else token)
inline void allPairBiases(Graph& g, Node* src, const std::string& sub, int layers, int N_or_T, int H, bool win,
                          std::vector<Node*>& out) {
  if (layers <= 0) return;
  Tape& t = g.t; Weights& W = g.W;
  const size_t rows = src->rows, perLayer = win ? windowBiasElements(N_or_T, H) : rows * H;
  const int C = (int)src->cols;
  real *xhat = ARENA.get(rows * C), *inv = ARENA.get(rows);
  {
    Scratch sc;
    real* dummy = ARENA.get(rows * C);
    tp::lnFK<<<blocks(rows, 8), 256, 0, STREAM>>>(src->v, dummy, xhat, inv, rows, C, nullptr, nullptr, (real)1e-5);
  }
  out.resize(layers);
  for (int l = 0; l < layers; ++l) out[l] = t.zeros(perLayer, 1);
  // chunks of MAX_BIAS_BLK layers share one xhat and accumulate into one dxhat in backward
  struct Blk { int l0, L; BiasTab tab; PtrTab vPtr, gPtr; real* Weff; };
  std::vector<Blk> blks;
  for (int l0 = 0; l0 < layers; l0 += MAX_BIAS_BLK) {
    Blk b{}; b.l0 = l0; b.L = std::min(MAX_BIAS_BLK, layers - l0);
    for (int k = 0; k < b.L; ++k) {
      Param &gw = W.get(SM + sub + "norm_z/weight", l0 + k), &pw = W.get(SM + sub + "proj_z/weight", l0 + k);
      b.tab.gw[k] = gw.w; b.tab.pw[k] = pw.w; b.tab.gg[k] = gw.g; b.tab.pg[k] = pw.g;
      b.vPtr.p[k] = out[l0 + k]->v; b.gPtr.p[k] = out[l0 + k]->g;
    }
    b.Weff = ARENA.get((size_t)b.L * H * C);
    biasWeffFK<<<blocks(b.L * H * C), 256, 0, STREAM>>>(b.tab, b.Weff, b.L, H, C);
    Scratch sc;
    real* pbAll = ARENA.get(rows * b.L * H);
    mmBT(xhat, b.Weff, pbAll, (int)rows, b.L * H, C);
    if (win) winPermAllK<<<blocks(rows * b.L * H), 256, 0, STREAM>>>(pbAll, b.vPtr, N_or_T, b.L, H, false);
    else tokPermAllK<<<blocks(rows * b.L * H), 256, 0, STREAM>>>(pbAll, b.vPtr, rows, b.L, H, false);
    blks.push_back(b);
  }
  // capture Param* so frozen-weight toggles after first get() are respected on every run
  std::vector<Param*> gParams(layers), pParams(layers);
  for (int l = 0; l < layers; ++l) {
    gParams[l] = &W.get(SM + sub + "norm_z/weight", l);
    pParams[l] = &W.get(SM + sub + "proj_z/weight", l);
  }
  t.append([=]() mutable {
    Scratch sc;
    real* dxhat = ARENA.zeros(rows * C);
    for (auto& b : blks) {
      Scratch scb;
      bool anyG = false;
      for (int k = 0; k < b.L; ++k) {
        b.tab.gg[k] = gParams[b.l0 + k]->g; b.tab.pg[k] = pParams[b.l0 + k]->g;
        anyG = anyG || b.tab.gg[k] || b.tab.pg[k];
      }
      real* dpbAll = ARENA.get(rows * b.L * H);
      if (win) winPermAllK<<<blocks(rows * b.L * H), 256, 0, STREAM>>>(dpbAll, b.gPtr, N_or_T, b.L, H, true);
      else tokPermAllK<<<blocks(rows * b.L * H), 256, 0, STREAM>>>(dpbAll, b.gPtr, rows, b.L, H, true);
      if (anyG) {
        real* dWeff = ARENA.get((size_t)b.L * H * C);
        mmAT(dpbAll, xhat, dWeff, (int)rows, b.L * H, C, 0);
        biasWeffBK<<<blocks(b.L * C), 256, 0, STREAM>>>(b.tab, dWeff, b.L, H, C);
      }
      mm(dpbAll, b.Weff, dxhat, (int)rows, b.L * H, C, 1);
    }
    tp::lnBK<<<blocks(rows, 8), 256, 0, STREAM>>>(src->g, dxhat, xhat, inv, rows, C, nullptr);
  });
}

struct Ctx { Node *z, *q0, *p, *sc0, *a0; std::vector<Node*> wbias, tbias; };
// the static context, on the tape: sTrunk [T, 384], zTrunk [T*T, 256], sInputs [T, Si] nodes
inline Ctx staticContext(Graph& g, Node* sTrunk, Node* zTrunk, Node* sInputs, int layers) {
  Tape& t = g.t; Weights& W = g.W; const Batch& b = g.b;
  const int T = b.T, N = b.N, C = 256;
  const size_t P = (size_t)T * T;
  const std::string pc = "pairwise_conditioner/", af = "atom_feature_embedder/", sc = "single_conditioner/";
  Ctx x{};
  const Csr csrTok = makeCsr(b.atomTok, N, T);
  // the atoms
  const int Ca = W.dim(SM + af + "proj_atom_continuous/weight", 0);
  Param &wC = W.get(SM + af + "proj_atom_continuous/weight"), &wE = W.get(SM + af + "embed_element/weight");
  Param* wn[4];
  for (int q = 0; q < 4; ++q) wn[q] = &W.get(SM + af + "embed_atom_name_chars_" + std::to_string(q) + "/weight");
  Node* c = t.custom(N, Ca, [&](Node* y) {
    atomFeatK<<<blocks((size_t)N * Ca), 256, 0, STREAM>>>(b.ref, b.charge, b.element, b.names, b.atomPad, wC.w, wE.w, wn[0]->w, wn[1]->w,
                                                          wn[2]->w, wn[3]->w, y->v, N, Ca);
  }, [=, wn0 = wn[0], wn1 = wn[1], wn2 = wn[2], wn3 = wn[3], pC = &wC, pE = &wE](Node* y) {
    { FxScope fxs({{pC->g, pC->n}, {pE->g, pE->n}, {wn0->g, wn0->n}, {wn1->g, wn1->n}, {wn2->g, wn2->n}, {wn3->g, wn3->n}});
      if (pC->g || pE->g || wn0->g || wn1->g || wn2->g || wn3->g)
        atomFeatBK<<<blocks((size_t)N * Ca), 256, 0, STREAM>>>(y->g, b.ref, b.charge, b.element, b.names, b.atomPad, pC->g, pE->g, wn0->g,
                                                           wn1->g, wn2->g, wn3->g, N, Ca); }
  });
  x.q0 = c;
  // c' = c + s_to_c(LN s_trunk) at each real atom
  Node* s2c = be2Linear(t, be2Ln(t, sTrunk, &W.get(SM + af + "s_to_c_trans_0/weight"), W.opt(SM + af + "s_to_c_trans_0/bias")),
                        W.get(SM + af + "s_to_c_trans_1/weight"), nullptr, Ca);
  Node* cp = be2Add(t, c, csrGather(t, s2c, b.atomTok, N, csrTok));
  // the windowed pair: geometry, the token pair's projection, the tail
  const int CP = W.dim(SM + af + "embed_atompair_ref_pos/weight", 0);
  Param &wP = W.get(SM + af + "embed_atompair_ref_pos/weight"), &wD = W.get(SM + af + "embed_atompair_ref_dist/weight"),
        &wM = W.get(SM + af + "embed_atompair_mask/weight");
  Node* geo = t.custom((size_t)N * WK, CP, [&](Node* y) {
    pairGeomK<<<blocks((size_t)N * WK), 256, 0, STREAM>>>(b.ref, b.uid, b.atomPad, wP.w, wD.w, wM.w, y->v, N, CP);
  }, [=, pP = &wP, pD = &wD, pM = &wM](Node* y) {
    if (!pP->g && !pD->g && !pM->g) return;
    if (CP == 16 && N > 0) {
      Scratch scs;
      int G = (int)std::min<size_t>(blocks((size_t)N * WK, 16), 256);
      real* part = ARENA.get((size_t)G * 80);
      pairGeomPar16BK<<<G, 256, 0, STREAM>>>(y->g, b.ref, b.uid, b.atomPad, part, N);
      addParts(pP->g, part, G, 48, 80, 0);
      addParts(pD->g, part, G, 16, 80, 48);
      addParts(pM->g, part, G, 16, 80, 64);
    } else pairGeomBK<<<blocks(CP, 32), 32, 0, STREAM>>>(y->g, b.ref, b.uid, b.atomPad, pP->g, pD->g, pM->g, N, CP);
  });
  Node* z2p = be2Linear(t, be2Ln(t, zTrunk, &W.get(SM + af + "z_to_p_trans_0/weight"), W.opt(SM + af + "z_to_p_trans_0/bias")),
                        W.get(SM + af + "z_to_p_trans_1/weight"), nullptr, CP);
  Node* p1 = t.custom((size_t)N * WK, CP, [=](Node* y) {
    pairTokAddK<<<blocks((size_t)N * WK * CP), 256, 0, STREAM>>>(z2p->v, b.tokAtAtom, b.atomPad, geo->v, y->v, N, T, CP);
  }, [=](Node* y) {
    tp::accK<<<blocks(y->n()), 256, 0, STREAM>>>(geo->g, y->g, y->n());
    const FixedSum fs(z2p->g, z2p->n());
    pairTokAddRunBK<<<blocks((size_t)N * CP), 256, 0, STREAM>>>(y->g, b.tokAtAtom, b.atomPad, z2p->g, N, T, CP, fs.fx());
    fs.finish();
  });
  Node* rc = t.relu(cp);
  if (CP == 16 && N > 0) {
    Param &wQ = W.get(SM + af + "c_to_p_trans_q_1/weight"), &wK = W.get(SM + af + "c_to_p_trans_k_1/weight");
    Param &m1 = W.get(SM + af + "p_mlp_1/weight"), &m3 = W.get(SM + af + "p_mlp_3/weight"), &m5 = W.get(SM + af + "p_mlp_5/weight");
    const size_t n1 = (size_t)CP * Ca;
    real* Wqk = ARENA.get(2 * n1);
    Param *pQ = &wQ, *pK = &wK, *pm1 = &m1, *pm3 = &m3, *pm5 = &m5;
    Node* cqk = t.custom(N, 2 * CP, [=](Node* y) {
      GK(cudaMemcpyAsync(Wqk, pQ->w, n1 * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
      GK(cudaMemcpyAsync(Wqk + n1, pK->w, n1 * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
      mmBT(rc->v, Wqk, y->v, N, 2 * CP, Ca);
    }, [=](Node* y) {
      Scratch scs;
      if (pQ->g || pK->g) {
        real* dW = ARENA.get(2 * n1);
        mmAT(y->g, rc->v, dW, N, 2 * CP, Ca, 0);
        if (pQ->g) tp::accK<<<blocks(n1), 256, 0, STREAM>>>(pQ->g, dW, n1);
        if (pK->g) tp::accK<<<blocks(n1), 256, 0, STREAM>>>(pK->g, dW + n1, n1);
      }
      mm(y->g, Wqk, rc->g, N, 2 * CP, Ca, 1);
    });
    x.p = t.custom((size_t)N * WK, CP, [=](Node* y) {
      pTail16FK<<<blocks((size_t)N * WK, 16), 256, 0, STREAM>>>(p1->v, cqk->v, pm1->w, pm3->w, pm5->w, y->v, N);
    }, [=](Node* y) {
      Scratch scs;
      real* dp2 = ARENA.get((size_t)N * WK * CP);
      bool anyM = pm1->g || pm3->g || pm5->g;
      int G = (int)std::min<size_t>(blocks((size_t)N * WK, 16), 256);
      real* part = anyM ? ARENA.get((size_t)G * 768) : nullptr;
      pTail16BK<<<G, 256, 0, STREAM>>>(y->g, p1->v, cqk->v, pm1->w, pm3->w, pm5->w, p1->g, dp2, part, N);
      if (anyM) {
        addParts(pm1->g, part, G, 256, 768, 0);
        addParts(pm3->g, part, G, 256, 768, 256);
        addParts(pm5->g, part, G, 256, 768, 512);
      }
      pairQKFastBK<<<blocks((size_t)N * CP), 256, 0, STREAM>>>(dp2, cqk->g, N, CP);
    });
  } else {
    Node* cq = be2Linear(t, rc, W.get(SM + af + "c_to_p_trans_q_1/weight"), nullptr, CP);
    Node* ck = be2Linear(t, rc, W.get(SM + af + "c_to_p_trans_k_1/weight"), nullptr, CP);
    Node* p2 = t.custom((size_t)N * WK, CP, [=](Node* y) {
      pairQKAddK<<<blocks((size_t)N * WK * CP), 256, 0, STREAM>>>(p1->v, cq->v, ck->v, y->v, N, CP);
    }, [=](Node* y) {
      tp::accK<<<blocks(y->n()), 256, 0, STREAM>>>(p1->g, y->g, y->n());
      const FixedSum fq(cq->g, cq->n()), fk(ck->g, ck->n());
      pairQKAddBK<<<blocks((size_t)N * WK * CP), 256, 0, STREAM>>>(y->g, cq->g, ck->g, N, CP, fq.fx(), fk.fx());
      fq.finish(); fk.finish();
    });
    Node* h = p2;
    for (int k : {1, 3, 5}) h = be2Linear(t, t.relu(h), W.get(SM + af + "p_mlp_" + std::to_string(k) + "/weight"), nullptr, CP);
    x.p = be2Add(t, p2, h);
  }
  // the pairwise conditioner
  Param &rP = W.get("rel_pos/embed_rel_pos/weight"), &rT = W.get("rel_pos/embed_rel_token/weight"),
        &rE = W.get("rel_pos/embed_same_entity/weight"), &rC = W.get("rel_pos/embed_rel_chain/weight");
  Node* rel = t.custom(P, C, [&](Node* y) {
    relEmbK<<<blocks(P * C), 256, 0, STREAM>>>(b.asym, b.ent, b.res, b.sym, rP.w, rT.w, rE.w, rC.w, y->v, T, C);
  }, [=, gP = &rP, gT = &rT, gE = &rE, gC = &rC](Node* y) {
    { FxScope fxs({{gP->g, gP->n}, {gT->g, gT->n}, {gE->g, gE->n}, {gC->g, gC->n}});
      if (gP->g || gT->g || gE->g || gC->g)
        relEmbBK<<<blocks(P * C), 256, 0, STREAM>>>(y->g, b.asym, b.ent, b.res, b.sym, gP->g, gT->g, gE->g, gC->g, T, C); }
  });
  Node* z = be2Linear(t, be2CatLn(t, zTrunk, rel, &W.get(SM + pc + "dim_pairwise_init_proj_0/weight"),
                                  W.opt(SM + pc + "dim_pairwise_init_proj_0/bias")),
                      W.get(SM + pc + "dim_pairwise_init_proj_1/weight"), nullptr, C);
  for (int i = 0; i < 2; ++i) z = transition(g, z, pc + "transitions_" + std::to_string(i) + "/", -1);
  x.z = z;
  // the per-layer biases
  const std::string ab = "layers/atom_block/transformer_layer/attention/attention_layer/pair_bias_attn/",
                    tb = "layers/token_block/attention/pair_bias_attn/";
  const int Ha = W.dim(SM + ab + "proj_z/weight", 1), Ht = W.dim(SM + tb + "proj_z/weight", 1);
  allPairBiases(g, x.p, ab, layers, N, Ha, true, x.wbias);
  allPairBiases(g, z, tb, layers, T, Ht, false, x.tbias);
  // the single conditioner's static half; a's trunk half
  const int Dt = W.dim(SM + sc + "single_embed/weight", 0);
  x.sc0 = be2Linear(t, be2CatLn(t, sTrunk, sInputs, &W.get(SM + sc + "norm_single/weight"), W.opt(SM + sc + "norm_single/bias")),
                    W.get(SM + sc + "single_embed/weight"), W.opt(SM + sc + "single_embed/bias"), Dt);
  x.a0 = be2Linear(t, be2Ln(t, sTrunk, &W.get(SM + "s_trunk_to_a_0/weight"), W.opt(SM + "s_trunk_to_a_0/bias")),
                   W.get(SM + "s_trunk_to_a_1/weight"), nullptr, Dt);
  return x;
}

// D(x, sigma): x [N, 3] a node -> den [N, 3]
inline Node* denoise(Graph& g, const Ctx& c, Node* x, double sigma, int layers) {
  Tape& t = g.t; Weights& W = g.W; const Batch& b = g.b;
  const int T = b.T, N = b.N, Ca = 128, Dt = 768, Dc = Dt + Ca;
  const double sd = 16;
  const double cIn = 1 / sqrt(sigma * sigma + sd * sd), tt = 0.25 * log(sigma / sd), cSkip = sd * sd / (sigma * sigma + sd * sd),
               cOut = sigma * sd / sqrt(sd * sd + sigma * sigma);
  Node* r = t.maskRows(t.scale(x, (real)cIn), b.atomPad);
  // the single conditioning: sc0 + fourier, two transitions on the T real rows, and a trailing zero row for padding atoms
  const std::string sc = "single_conditioner/";
  const int F = W.dim(SM + sc + "fourier_embed/proj/bias", 0);
  Param &fw = W.get(SM + sc + "fourier_embed/proj/weight"), &fb = W.get(SM + sc + "fourier_embed/proj/bias");
  Node* four = t.custom(1, F, [&](Node* y) { fourK<<<blocks(F), 256, 0, STREAM>>>(fw.w, fb.w, (real)tt, y->v, F); },
                        [=, pw = &fw, pb = &fb](Node* y) { if (pw->g || pb->g) fourBK<<<blocks(F), 256, 0, STREAM>>>(pw->w, pb->w, (real)tt, y->g, pw->g, pb->g, F); });
  four = be2Ln(t, four, &W.get(SM + sc + "norm_fourier/weight"), W.opt(SM + sc + "norm_fourier/bias"));
  Node* fr = be2Linear(t, four, W.get(SM + sc + "fourier_to_single/weight"), nullptr, Dt);
  Node* condTok = be2Add(t, c.sc0, fr);
  for (int i = 0; i < 2; ++i) condTok = transition(g, condTok, sc + "transitions_" + std::to_string(i) + "/", -1);
  // the two streams' initial states
  const Csr csrTok = makeCsr(b.atomTok, N, T), csrCond = makeCsr(b.atomRowCond, N, T + 1), csrCentre = makeCsr(b.centre, T, N);
  const std::string af = "atom_feature_embedder/";
  Node* q = be2Add(t, c.q0, be2Linear(t, r, W.get(SM + af + "r_to_q_trans/weight"), nullptr, Ca));
  Node* a = be2Add(t, c.a0, be2Linear(t, t.maskRows(csrGather(t, r, b.centre, T, csrCentre), b.tokPad),
                                      W.get(SM + "r_token_to_a/weight"), nullptr, Dt));
  if (layers > 0) {
    Node* cond = t.custom(T + 1, Dt, [=](Node* y) {
      GK(cudaMemcpyAsync(y->v, condTok->v, (size_t)T * Dt * sizeof(real), cudaMemcpyDeviceToDevice, STREAM));
      GK(cudaMemsetAsync(y->v + (size_t)T * Dt, 0, Dt * sizeof(real), STREAM));
    }, [=](Node* y) {
      tp::accK<<<blocks((size_t)T * Dt), 256, 0, STREAM>>>(condTok->g, y->g, (size_t)T * Dt);
    });
    real* invC = ARENA.get(T + 1);
    Node* cNorm = t.custom(T + 1, Dt, [=](Node* y) {
      Scratch scs;
      real* dummy = ARENA.get((size_t)(T + 1) * Dt);
      tp::lnFK<<<blocks(T + 1, 8), 256, 0, STREAM>>>(cond->v, dummy, y->v, invC, T + 1, Dt, nullptr, nullptr, (real)1e-5);
    }, [=](Node* y) {
      tp::lnBK<<<blocks(T + 1, 8), 256, 0, STREAM>>>(cond->g, y->g, y->v, invC, T + 1, Dt, nullptr);
    });
    const std::string L = "layers/", ab = "attention/attention_layer/pair_bias_attn/", tb = "attention/pair_bias_attn/";
    for (int l = 0; l < layers; ++l) {
      const std::string ap = L + "atom_block/transformer_layer/", tpf = L + "token_block/", cp = L + "coupling/";
      Node* condA = condFromXhat(t, cNorm, T + 1, W.get(SM + ap + "cond_0/weight", l), W.opt(SM + ap + "cond_0/bias", l),
                                 W.get(SM + ap + "cond_2/weight", l), W.opt(SM + ap + "cond_2/bias", l), 6 * Ca);
      q = conditioned(g, q, condA, ap, ab, l, c.wbias[l], AttnShape{true, N, 4, 32, WK, b.atomPad}, b.atomRowCond, &csrCond);
      Node* cT = condFromXhat(t, cNorm, T, W.get(SM + tpf + "cond_0/weight", l), W.opt(SM + tpf + "cond_0/bias", l),
                              W.get(SM + tpf + "cond_2/weight", l), W.opt(SM + tpf + "cond_2/bias", l), 6 * Dt);
      a = conditioned(g, a, cT, tpf, tb, l, c.tbias[l], AttnShape{false, T, 16, 48, T, b.tokPad});
      Node* qc = condFromXhat(t, cNorm, T + 1, W.get(SM + cp + "q_coupling_cond_0/weight", l), W.opt(SM + cp + "q_coupling_cond_0/bias", l),
                              W.get(SM + cp + "q_coupling_cond_2/weight", l), W.opt(SM + cp + "q_coupling_cond_2/bias", l), 2 * Dc + Ca);
      Node* scn = condFromXhat(t, cNorm, T, W.get(SM + cp + "s_coupling_cond_0/weight", l), W.opt(SM + cp + "s_coupling_cond_0/bias", l),
                               W.get(SM + cp + "s_coupling_cond_2/weight", l), W.opt(SM + cp + "s_coupling_cond_2/bias", l), 2 * Dc + Dt);
      Node* sToQ = swiglu(g, be2CatGatherAdaLn(t, a, b.atomTok, csrTok, q, qc, 0, Dc, b.atomRowCond, &csrCond), cp + "s_to_q_mixer/", l);
      Node* qToS = swiglu(g, be2CatGatherAdaLn(t, q, b.centre, csrCentre, a, scn, 0, Dc), cp + "q_to_s_mixer/", l);
      a = be2GatedAdd(t, a, qToS, scn, 2 * Dc);
      q = be2GatedAdd(t, q, sToQ, qc, 2 * Dc, b.atomRowCond, &csrCond);
    }
  }
  const std::string ro = "readout/";
  const int Hd = W.dim(SM + ro + "q_to_hidden/weight", 0);
  Node* h = be2Add(t, be2Linear(t, q, W.get(SM + ro + "q_to_hidden/weight"), nullptr, Hd),
                   csrGather(t, be2Linear(t, a, W.get(SM + ro + "s_to_hidden/weight"), nullptr, Hd), b.atomTok, N, csrTok));
  Node* out = be2Linear(t, be2Ln(t, h, &W.get(SM + ro + "to_out_0/weight"), nullptr), W.get(SM + ro + "to_out_1/weight"), nullptr, 3);
  return be2Add(t, t.scale(x, (real)cSkip), t.scale(out, (real)cOut));
}

}  // namespace be2
}  // namespace grad
