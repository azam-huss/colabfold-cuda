// OFold's MSA stack, trunk pass, coordinate denoiser, confidence head and distogram (colabfold-jax network/ofold.py).
#pragma once
#ifndef LF_OFOLD_MSA_ROWCHUNK
#define LF_OFOLD_MSA_ROWCHUNK 0
#endif
#ifndef LF_OFOLD_MSA_ROWCHUNK_MIB
#define LF_OFOLD_MSA_ROWCHUNK_MIB 256
#endif
#include "ofold_net.cuh"
#include "ofold_pairfuse80.cuh"

namespace ofo {

// ---------------------------------------------------------------- the MSA stack (MsaEncoder, OuterProductFirst blocks)
// m[s,t] = W[:, tok] + W[:, 72] clip(del, 0, 1) + W[:, 73] atan(del/3) 2/pi + query[t]
__global__ void msaEmbedK(float* m, const float* W, const int* tok, const int* del, const float* query, int S, int T, int C, int Wd) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)S * T * C) return;
  size_t q = t / C; int c = (int)(t % C); int tt = (int)(q % T);
  float d = (float)del[q];
  float f0 = fminf(fmaxf(d, 0.f), 1.f), f1 = atanf(d / 3.f) * (2.f / 3.14159265358979f);
  m[t] = W[(size_t)c * Wd + tok[q]] + (W[(size_t)c * Wd + Wd - 2] * f0 + W[(size_t)c * Wd + Wd - 1] * f1) + query[(size_t)tt * C + c];
}
inline int rowGateWidth(const L& g) {
  const int Hg = g.dim("msa_projection/weight", 0);
  if (Hg > 64) lfFailJob("OpenFold: the MSA row gate has more than 64 channels");      // (rowGateK pools 64)
  return Hg;
}
// MsaRowGate's per-row scores: pooled hidden (H wide) over the scoring columns and the four alignment statistics
__global__ void rowGateK(const float* hid, const int* tok, const int* del, const int* qtok, const float* scoreCol,
                         const float* tokMask, int S, int T, int H, const float* Ws, const float* bs, float* score) {
  const int s = blockIdx.x;
  __shared__ float red[4][64];
  __shared__ int4 counts[8];
  __shared__ float dels[8];
  // Both valid and columns count exactly the positions where scoreCol is set.
  int v = 0, cov = 0, cmp = 0, mat = 0; float ds = 0.f;
  for (int t = threadIdx.x; t < T; t += blockDim.x) {
    const bool sc = scoreCol[t] != 0.f;
    if (!sc) continue;
    const int k = tok[(size_t)s * T + t];
    v += 1;
    if (k != GAP) {
      cov += 1;
      const float d = (float)del[(size_t)s * T + t];
      ds += atanf(d / 3.f) * (2.f / 3.14159265358979f);
      if (qtok[t] != GAP) { cmp += 1; mat += k == qtok[t] ? 1 : 0; }
    }
  }
  // All 256 threads participate, including lanes with no scoring columns.
  // Sum deletion features in a fixed order so warp scheduling cannot change a row's score.
  auto count = [](int x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_add_sync(0xffffffffu, x);
#else
    for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffffu, x, d);
    return x;
#endif
  };
  v = count(v); cov = count(cov); cmp = count(cmp); mat = count(mat);
  for (int d = 16; d; d >>= 1) ds += __shfl_down_sync(0xffffffffu, ds, d);
  if ((threadIdx.x & 31) == 0) {
    counts[threadIdx.x >> 5] = make_int4(v, cov, cmp, mat);
    dels[threadIdx.x >> 5] = ds;
  }
  // pooled: thread (h, part)
  const int h = threadIdx.x % 64, part = threadIdx.x / 64;     // 256 threads: 4 parts
  float acc = 0.f;
  if (h < H)
    for (int t = part; t < T; t += 4) if (scoreCol[t] != 0.f) acc += hid[((size_t)s * T + t) * H + h];
  red[part][h] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    int4 cnt = counts[0];
    float dsum = dels[0];
    for (int w = 1; w < 8; ++w) {
      const int4 a = counts[w];
      cnt.x += a.x; cnt.y += a.y; cnt.z += a.z; cnt.w += a.w;
      dsum += dels[w];
    }
    const float valid = (float)cnt.x, covered = (float)cnt.y;
    const float columns = fmaxf(valid, 1.f);
    float out = bs[0];
    for (int k = 0; k < H; ++k) {
      float pooled = (red[0][k] + red[1][k] + red[2][k] + red[3][k]) / fmaxf(valid, 1.f);
      out += Ws[k] * pooled;
    }
    const float identity = (float)cnt.w / fmaxf((float)cnt.z, 1.f);
    const float coverage = covered / columns;
    const float gapf = (valid - covered) / fmaxf(valid, 1.f);
    const float dele = dsum / fmaxf(covered, 1.f);
    out += Ws[H] * identity + Ws[H + 1] * coverage + Ws[H + 2] * gapf + Ws[H + 3] * dele;
    score[s] = out;
  }
  (void)tokMask;
}
// the row weights: (floor + (1 - floor) n softmax(score)) over the S (valid) rows, then their square roots
__global__ void rowWeightsK(const float* score, float* root, int S, int anyScoring) {
  __shared__ float red[256];
  float mx = -INFINITY;
  for (int s = threadIdx.x; s < S; s += blockDim.x) mx = fmaxf(mx, anyScoring ? score[s] : 0.f);
  red[threadIdx.x] = mx; __syncthreads();
  for (int o = 128; o; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + o]); __syncthreads(); }
  mx = red[0]; __syncthreads();
  float sum = 0.f;
  for (int s = threadIdx.x; s < S; s += blockDim.x) sum += expf((anyScoring ? score[s] : 0.f) - mx);
  red[threadIdx.x] = sum; __syncthreads();
  for (int o = 128; o; o >>= 1) { if (threadIdx.x < o) red[threadIdx.x] += red[threadIdx.x + o]; __syncthreads(); }
  sum = red[0];
  for (int s = threadIdx.x; s < S; s += blockDim.x) {
    float prob = expf((anyScoring ? score[s] : 0.f) - mx) / sum;
    float w = 0.1f + 0.9f * (float)S * prob;
    root[s] = w > 0.f ? sqrtf(fmaxf(w, 1.17549435e-38f)) : 0.f;
  }
}
// outer[i (chunk), j, h*K + k] = O[(i*K + h), (j*K + k)], times 1 / (count[i, j] + eps) when count is given
__global__ void opmRearrangeK(float* out, const float* O, int ci, int T, int K, const float* count = nullptr, float eps = 0.f) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= (size_t)ci * T * K * K) return;
  int k = (int)(t % K); size_t r = t / K; int h = (int)(r % K); r /= K; int j = (int)(r % T); int i = (int)(r / T);
  const float v = O[((size_t)i * K + h) * ((size_t)T * K) + (size_t)j * K + k];
  out[t] = count ? v / (count[(size_t)i * T + j] + eps) : v;
}
// z[i, j] += y[i, j] + bias / (count[i, j] + eps): the default path's finish, its sum divided before the projection
template <class PT>
__global__ void opmFinishMeanK(PT* z, const float* y, const float* bias, const float* count, size_t P, int C, float eps) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= P * (size_t)C) return;
  z[t] = stf<PT>(ldf(z[t]) + y[t] + bias[t % C] / (count[t / C] + eps));
}
// z[i, j] += y[i, j] / (count[i, j] + eps)
template <class PT>
__global__ void opmFinishK(PT* z, const float* y, const float* count, size_t P, int C, float eps) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= P * (size_t)C) return;
  z[t] = stf<PT>(ldf(z[t]) + y[t] / (count[t / C] + eps));
}
// PostProjectionOuterProductMean: z += out(sum_s l[s,i] (x) r[s,j]) / (count + eps); mm the row-weighted mask [S, T]
template <class PT>
inline void opm(const L& p, const float* m, const float* mm, const float* count, PT* z, int S, int T, int Cm, int Cz) {
  const int K = p.dim("left_projection/weight", 0);
  const size_t R = (size_t)S * T;
#if LF_OFOLD_LIN80
  const Wp wL = p("left_projection/weight"), wR = p("right_projection/weight"), wO = p("output_projection/weight");
  if (!EXACT && wL.h && wR.h && wO.h) {
    if (const half* wLR = lin80::getConcat2Half(wL.h, K, wR.h, K, Cm)) {
#if LF_OFOLD_MSA_ROWCHUNK
      const size_t opmRowBytes = (size_t)T * (size_t)(Cm + 2 * K) * sizeof(half);
      const size_t opmBudget = (size_t)std::max(1, LF_OFOLD_MSA_ROWCHUNK_MIB) << 20;
      const int opmCs = (int)std::max<size_t>(1, std::min<size_t>((size_t)std::max(0, S), opmBudget / std::max<size_t>(1, opmRowBytes)));
      const bool opmSaves = opmCs < S &&
                            R * (size_t)(2 * K) + (size_t)opmCs * (size_t)T * (size_t)(Cm + 2 * K) <
                            R * (size_t)std::max(Cm + 2 * K, 4 * K);
      half *lH = nullptr, *rH = nullptr;
      if (opmSaves) {
        lH = tmp<half>(R * (size_t)K);
        rH = tmp<half>(R * (size_t)K);
        const size_t rSubMax = (size_t)opmCs * (size_t)T;
        half* xH = tmp<half>(rSubMax * (size_t)Cm);
        half* lrH = tmp<half>(rSubMax * (size_t)(2 * K));
        for (int s0 = 0; s0 < S; s0 += opmCs) {
          const int ns = std::min(opmCs, S - s0);
          const size_t rn = (size_t)ns * (size_t)T;
          ln(m + (size_t)s0 * (size_t)T * (size_t)Cm, xH, rn, Cm, p("msa_norm/weight"), p("msa_norm/bias"));
          lin80::gemmHalfOutRaw(xH, wLR, lrH, rn, Cm, 2 * K);
          lin80::scaleSplitToHalfK<<<blocks(rn * (size_t)K), 256, 0, STREAM>>>(
              lH + (size_t)s0 * (size_t)T * (size_t)K, rH + (size_t)s0 * (size_t)T * (size_t)K,
              lrH, mm + (size_t)s0 * (size_t)T, rn, K);
        }
        fr(xH); fr(lrH);
      } else {
        half* xH = tmp<half>(R * (size_t)Cm);
        half* lrH = tmp<half>(R * (size_t)(2 * K));
        ln(m, xH, R, Cm, p("msa_norm/weight"), p("msa_norm/bias"));
        lin80::gemmHalfOutRaw(xH, wLR, lrH, R, Cm, 2 * K);
        fr(xH);
        lH = tmp<half>(R * (size_t)K);
        rH = tmp<half>(R * (size_t)K);
        lin80::scaleSplitToHalfK<<<blocks(R * (size_t)K), 256, 0, STREAM>>>(lH, rH, lrH, mm, R, K);
        fr(lrH);
      }
#else
      half* xH = tmp<half>(R * (size_t)Cm);
      half* lrH = tmp<half>(R * (size_t)(2 * K));
      ln(m, xH, R, Cm, p("msa_norm/weight"), p("msa_norm/bias"));
      lin80::gemmHalfOutRaw(xH, wLR, lrH, R, Cm, 2 * K);
      fr(xH);
      half* lH = tmp<half>(R * (size_t)K);
      half* rH = tmp<half>(R * (size_t)K);
      lin80::scaleSplitToHalfK<<<blocks(R * (size_t)K), 256, 0, STREAM>>>(lH, rH, lrH, mm, R, K);
      fr(lrH);
#endif
      const size_t rowBytes = (size_t)K * (size_t)T * (size_t)K * 4;
      const int ci = (int)std::max<size_t>(1, std::min<size_t>(T, ((size_t)256 << 20) / rowBytes));
      float* O = tmpf((size_t)ci * (size_t)K * (size_t)T * (size_t)K);
      half* outerH = tmp<half>((size_t)ci * (size_t)T * (size_t)K * (size_t)K);
      float* y = tmpf((size_t)ci * (size_t)T * (size_t)Cz);
      for (int i0 = 0; i0 < T; i0 += ci) {
        const int n = std::min(ci, T - i0);
        lin80::gemmTN16(lH + (size_t)i0 * (size_t)K, rH, O, n * K, T * K, S, T * K, T * K, T * K);
        lin80::opmRearrangeToHalf(outerH, O, n, T, K, count + (size_t)i0 * (size_t)T, 1e-3f);
        lin(outerH, wO, y, (size_t)n * (size_t)T, K * K, Cz);
        opmFinishMeanK<<<blocks((size_t)n * (size_t)T * (size_t)Cz), 256, 0, STREAM>>>(
            z + (size_t)i0 * (size_t)T * (size_t)Cz, y, p("output_projection/bias"),
            count + (size_t)i0 * (size_t)T, (size_t)n * (size_t)T, Cz, 1e-3f);
      }
      fr(lH); fr(rH); fr(O); fr(outerH); fr(y);
      return;
    }
  }
#endif
  float* x = tmpf(R * Cm); float* l = tmpf(R * K); float* r = tmpf(R * K);
  ln(m, x, R, Cm, p("msa_norm/weight"), p("msa_norm/bias"));
  lin(x, p("left_projection/weight"), l, R, Cm, K); scaleRows(l, l, mm, R, K);
  lin(x, p("right_projection/weight"), r, R, Cm, K); scaleRows(r, r, mm, R, K);
  fr(x);
  const size_t rowBytes = (size_t)K * T * K * 4;
  const int ci = (int)std::max<size_t>(1, std::min<size_t>(T, ((size_t)256 << 20) / rowBytes));
  float* O = tmpf((size_t)ci * K * T * K); float* outer = tmpf((size_t)ci * T * K * K); float* y = tmpf((size_t)ci * T * Cz);
  for (int i0 = 0; i0 < T; i0 += ci) {
    const int n = std::min(ci, T - i0);
    gemmTN(l + (size_t)i0 * K, r, O, n * K, T * K, S, T * K, T * K, T * K);
    if (EXACT) {
      opmRearrangeK<<<blocks((size_t)n * T * K * K), 256, 0, STREAM>>>(outer, O, n, T, K);
      lin(outer, p("output_projection/weight"), y, (size_t)n * T, K * K, Cz, p("output_projection/bias"));
      opmFinishK<<<blocks((size_t)n * T * Cz), 256, 0, STREAM>>>(z + (size_t)i0 * T * Cz, y, count + (size_t)i0 * T, (size_t)n * T, Cz, 1e-3f);
    } else {   // the sum over rows divided by its count before the f16 product (a deep alignment's sum passes f16's 65504)
      opmRearrangeK<<<blocks((size_t)n * T * K * K), 256, 0, STREAM>>>(outer, O, n, T, K, count + (size_t)i0 * T, 1e-3f);
      lin(outer, p("output_projection/weight"), y, (size_t)n * T, K * K, Cz);
      opmFinishMeanK<<<blocks((size_t)n * T * Cz), 256, 0, STREAM>>>(z + (size_t)i0 * T * Cz, y, p("output_projection/bias"),
                                                                     count + (size_t)i0 * T, (size_t)n * T, Cz, 1e-3f);
    }
  }
  fr(l); fr(r); fr(O); fr(outer); fr(y);
}
// a generic 4-axis strided copy: dst contiguous (d0, d1, d2, d3)
__global__ void perm4K(float* dst, const float* src, long long d1, long long d2, long long d3, long long s0, long long s1,
                       long long s2, long long s3, size_t n) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n) return;
  long long i3 = t % d3, r = t / d3, i2 = r % d2; r /= d2; long long i1 = r % d1, i0 = r / d1;
  dst[t] = src[i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3];
}
inline void perm4(float* dst, const float* src, long long d0, long long d1, long long d2, long long d3, long long s0,
                  long long s1, long long s2, long long s3) {
  size_t n = (size_t)(d0 * d1 * d2 * d3);
  if (n) perm4K<<<blocks(n), 256, 0, STREAM>>>(dst, src, d1, d2, d3, s0, s1, s2, s3, n);
}
// MsaPairWeightedAveraging: m += out(gate(x) * sum_j softmax_j(pair logits[h,i,j]) v[s,j,h])
template <class PT>
inline void pairWeightedAverage(const L& p, float* m, const PT* z, const float* mask2, int S, int T, int Cm, int Cz) {
  using XT = typename XOf<PT>::T;
  const int H = p.dim("pair_projection/weight", 0), inner = p.dim("value_projection/weight", 0), hs = inner / H;
  const size_t R = (size_t)S * T, P = (size_t)T * T;
#if LF_OFOLD_LIN80
  const Wp wV = p("value_projection/weight"), wG = p("gate_projection/weight"), wO = p("output_projection/weight");
  if (!EXACT && wV.h && wG.h && wO.h) {
    // Finish the pair projection before allocating the MSA buffers.
    XT* zn = tmp<XT>(P * (size_t)Cz);
    float* lg = tmpf(P * (size_t)H);
    ln(z, zn, P, Cz, p("pair_norm/weight"), p("pair_norm/bias"));
    lin(zn, p("pair_projection/weight"), lg, P, Cz, H);
    fr(zn);
    float* w = tmpf(P * (size_t)H);
    perm(w, lg, H, T, T, 1, (long long)T * H, H);
    fr(lg);
    softmaxRows(w, (size_t)H * (size_t)T, T, mask2, T, -1e6f);
    half* wH = tmp<half>(P * (size_t)H);
    toHalfRowsK<float><<<blocks(P * (size_t)H), 256, 0, STREAM>>>(w, wH, P, H, H);
    fr(w);
#if LF_OFOLD_MSA_ROWCHUNK
    const size_t pwaRowBytes = (size_t)T * ((size_t)Cm * sizeof(half) + (size_t)inner * (2 * sizeof(float) + sizeof(half)));
    const size_t pwaBudget = (size_t)std::max(1, LF_OFOLD_MSA_ROWCHUNK_MIB) << 20;
    const int pwaCs = (int)std::max<size_t>(1, std::min<size_t>((size_t)std::max(0, S), pwaBudget / std::max<size_t>(1, pwaRowBytes)));
    bool wFreed = false;
    for (int s0 = 0; s0 < S; s0 += pwaCs) {
      const int ns = std::min(pwaCs, S - s0);
      const size_t Rn = (size_t)ns * (size_t)T;
      float* ms = m + (size_t)s0 * (size_t)T * (size_t)Cm;
      half* xH = tmp<half>(Rn * (size_t)Cm);
      float* v = tmpf(Rn * (size_t)inner);
      ln(ms, xH, Rn, Cm, p("msa_norm/weight"), p("msa_norm/bias"));
      lin(xH, wV, v, Rn, Cm, inner);
      half* vhH = tmp<half>(Rn * (size_t)inner);
#if LF_OFOLD_LIN80_PWA4
      // All operands are arena or cudaMalloc temporaries, aligned to 256 bytes.
      const size_t n4 = Rn * (size_t)inner / 4;
      const bool vec = hs > 0 && hs * H == inner && !(hs & 3) && n4 > 0 && n4 <= 0xffffffffu;
      if (vec) {
        lin80::pairHead4K<false><<<blocks(n4), 256, 0, STREAM>>>(vhH, v, nullptr, (unsigned)n4, ns, T, inner / 4, hs / 4);
        fr(v);
      } else
#endif
      {
        lin80::perm4ToHalfK<<<blocks(Rn * (size_t)inner), 256, 0, STREAM>>>(
            vhH, v, T, ns, hs, hs, inner, (long long)T * inner, 1, Rn * (size_t)inner);
      }
      float* oh = tmpf(Rn * (size_t)inner);
      bgemm16(wH, vhH, oh, T, ns * hs, T, H, (long long)P, (long long)T * ns * hs, (long long)T * ns * hs,
              false, false, T, ns * hs, ns * hs);
      if (s0 + ns >= S) { fr(wH); wFreed = true; }
      fr(vhH);
#if LF_OFOLD_LIN80_PWA4
      if (vec) std::swap(v, oh);  // v was released after packing, keep the batched buffer for the gate
      else
#endif
        perm4(v, oh, ns, T, H, hs, hs, (long long)ns * hs, (long long)T * ns * hs, 1);
      fr(oh);
      float* g = tmpf(Rn * (size_t)inner);
      lin(xH, wG, g, Rn, Cm, inner);
      fr(xH);
      half* vH = tmp<half>(Rn * (size_t)inner);
#if LF_OFOLD_LIN80_PWA4
      if (vec) lin80::pairHead4K<true><<<blocks(n4), 256, 0, STREAM>>>(vH, v, g, (unsigned)n4, ns, T, inner / 4, hs / 4);
      else
#endif
        lin80::gateSigToHalf(vH, g, v, Rn * (size_t)inner);
      fr(g); fr(v);
      lin(vH, wO, ms, Rn, inner, Cm, nullptr, 1.f);
      fr(vH);
    }
    if (!wFreed) fr(wH);
#else
    half* xH = tmp<half>(R * (size_t)Cm);
    float* v = tmpf(R * (size_t)inner);
    ln(m, xH, R, Cm, p("msa_norm/weight"), p("msa_norm/bias"));
    lin(xH, wV, v, R, Cm, inner);
    half* vhH = tmp<half>(R * (size_t)inner);
#if LF_OFOLD_LIN80_PWA4
    // All operands are arena or cudaMalloc temporaries, aligned to 256 bytes.
    const size_t n4 = R * (size_t)inner / 4;
    const bool vec = hs > 0 && hs * H == inner && !(hs & 3) && n4 > 0 && n4 <= 0xffffffffu;
    if (vec) {
      lin80::pairHead4K<false><<<blocks(n4), 256, 0, STREAM>>>(vhH, v, nullptr, (unsigned)n4, S, T, inner / 4, hs / 4);
      fr(v);
    } else
#endif
    {
      lin80::perm4ToHalfK<<<blocks(R * (size_t)inner), 256, 0, STREAM>>>(
          vhH, v, T, S, hs, hs, inner, (long long)T * inner, 1, R * (size_t)inner);
    }
    float* oh = tmpf(R * (size_t)inner);
    bgemm16(wH, vhH, oh, T, S * hs, T, H, (long long)P, (long long)T * S * hs, (long long)T * S * hs,
            false, false, T, S * hs, S * hs);
    fr(wH); fr(vhH);
#if LF_OFOLD_LIN80_PWA4
    if (vec) std::swap(v, oh);  // v was released after packing, keep the batched buffer for the gate
    else
#endif
      perm4(v, oh, S, T, H, hs, hs, (long long)S * hs, (long long)T * S * hs, 1);
    fr(oh);
    float* g = tmpf(R * (size_t)inner);
    lin(xH, wG, g, R, Cm, inner);
    fr(xH);
    half* vH = tmp<half>(R * (size_t)inner);
#if LF_OFOLD_LIN80_PWA4
    if (vec) lin80::pairHead4K<true><<<blocks(n4), 256, 0, STREAM>>>(vH, v, g, (unsigned)n4, S, T, inner / 4, hs / 4);
    else
#endif
      lin80::gateSigToHalf(vH, g, v, R * (size_t)inner);
    fr(g); fr(v);
    lin(vH, wO, m, R, inner, Cm, nullptr, 1.f);
    fr(vH);
#endif
    return;
  }
#endif
  float* x = tmpf(R * Cm); float* v = tmpf(R * inner); XT* zn = tmp<XT>(P * Cz); float* lg = tmpf(P * H); float* w = tmpf(P * H);
  ln(m, x, R, Cm, p("msa_norm/weight"), p("msa_norm/bias"));
  lin(x, p("value_projection/weight"), v, R, Cm, inner);
#if LF_OFOLD_PAIRFUSE80
  if (!pairfuse80::tryLnBf16ToHalf512(z, zn, P, Cz, p("pair_norm/weight"), p("pair_norm/bias")))
#endif
    ln(z, zn, P, Cz, p("pair_norm/weight"), p("pair_norm/bias"));
  lin(zn, p("pair_projection/weight"), lg, P, Cz, H);
  fr(zn);
  perm(w, lg, H, T, T, 1, (long long)T * H, H);            // [h][i][j]
  softmaxRows(w, (size_t)H * T, T, mask2, T, -1e6f);
  float* vh = tmpf(R * inner); float* oh = tmpf(R * inner);
  perm4(vh, v, H, T, S, hs, hs, inner, (long long)T * inner, 1);              // [h][j][s][d]
  bgemm(w, vh, oh, T, S * hs, T, H, P, (long long)T * S * hs, (long long)T * S * hs, false);
  perm4(v, oh, S, T, H, hs, hs, (long long)S * hs, (long long)T * S * hs, 1);  // avg [s][i][h][d]
  float* g = tmpf(R * inner);
  lin(x, p("gate_projection/weight"), g, R, Cm, inner);
  gate(v, g, v, R * inner, 0);
  lin(v, p("output_projection/weight"), m, R, inner, Cm, nullptr, 1.f);
  fr(x); fr(v); fr(lg); fr(w); fr(vh); fr(oh); fr(g);
}
// The query covers one [T,H] row. Add it to each hidden row at the
// original float rounding point before applying SiLU.
template <class V>
__global__ void msaQuerySiluK(V* __restrict__ hid, const V* __restrict__ q, size_t stride, unsigned rows) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= stride) return;
  const V b = q[i];
  for (size_t s = blockIdx.y; s < rows; s += gridDim.y) {
    const size_t j = s * stride + i;
    V v = hid[j];
    if constexpr (std::is_same_v<V, float>) {
      v = silu(__fadd_rn(v, b));
    } else {
      v.x = silu(__fadd_rn(v.x, b.x)); v.y = silu(__fadd_rn(v.y, b.y));
      v.z = silu(__fadd_rn(v.z, b.z)); v.w = silu(__fadd_rn(v.w, b.w));
    }
    hid[j] = v;
  }
}

// The embedding has consumed query. Both trunk paths can reuse it in place.
inline float* msaGateHidden(const Ctx& c, const L& g, float* query, const float* m, int S, int Cm, int H) {
  const int T = c.T;
  const size_t R = (size_t)S * T, row = (size_t)T * H;
  maskRows(query, query, c.polyMask, T, Cm);
  ln(query, query, T, Cm, g("query_norm/weight"), g("query_norm/bias"));
  float* q = tmpf(row);
  lin(query, g("query_projection/weight"), q, T, Cm, H);
  float* mz = tmpf(R * Cm);
  maskRows(mz, m, c.polyMask, R, Cm, T);
  ln(mz, mz, R, Cm, g("msa_norm/weight"), g("msa_norm/bias"));
  float* hid = tmpf(R * H);
  lin(mz, g("msa_projection/weight"), hid, R, Cm, H, g("msa_projection/bias"));
  fr(mz);
  if (S > 0 && row) {
    const unsigned gy = (unsigned)std::min(S, 65535);
#if LF_OFOLD_FUSE_ELEM
    if ((row & 3u) == 0 && isAligned16(q) && isAligned16(hid)) {
      msaQuerySiluK<<<dim3(blocks(row / 4), gy), 256, 0, STREAM>>>(
          reinterpret_cast<float4*>(hid), reinterpret_cast<const float4*>(q), row / 4, (unsigned)S);
    } else
#endif
    {
      msaQuerySiluK<<<dim3(blocks(row), gy), 256, 0, STREAM>>>(hid, q, row, (unsigned)S);
    }
  }
  fr(q);
  return hid;
}
__global__ void outerMaskK(float* mm, const float* root, const float* tokMask, int S, int T) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t < (size_t)S * T) mm[t] = tokMask[t % T] * root[t / T];
}
// the per-pass MSA: rows (S of the pool), drawn on the host
struct MsaPass { int S; int *tok, *del; int* groups; float* valid; };
#if LF_OFOLD_MSA_ROWCHUNK
inline void msaRowGate(const Ctx& c, const L& g, float* query, const float* m, const int* tok, const int* del,
                       int S, int T, int Cm, int Hg, float* score, float* root, bool freeQuery) {
  const size_t row = (size_t)T * (size_t)Hg;
  const size_t gRowBytes = (size_t)T * (size_t)(Cm + Hg) * sizeof(float);
  const size_t gBudget = (size_t)std::max(1, LF_OFOLD_MSA_ROWCHUNK_MIB) << 20;
  const int gCs = (int)std::max<size_t>(1, std::min<size_t>((size_t)std::max(0, S), gBudget / std::max<size_t>(1, gRowBytes)));
  if (gCs < S) {
    maskRows(query, query, c.polyMask, T, Cm);
    ln(query, query, T, Cm, g("query_norm/weight"), g("query_norm/bias"));
    float* q = tmpf(row);
    lin(query, g("query_projection/weight"), q, T, Cm, Hg);
    if (freeQuery) fr(query);
    const size_t rSubMax = (size_t)gCs * (size_t)T;
    float* mz = tmpf(rSubMax * (size_t)Cm);
    float* hid = tmpf(rSubMax * (size_t)Hg);
    for (int s0 = 0; s0 < S; s0 += gCs) {
      const int ns = std::min(gCs, S - s0);
      const size_t Rn = (size_t)ns * (size_t)T;
      maskRows(mz, m + (size_t)s0 * (size_t)T * (size_t)Cm, c.polyMask, Rn, Cm, T);
      ln(mz, mz, Rn, Cm, g("msa_norm/weight"), g("msa_norm/bias"));
      lin(mz, g("msa_projection/weight"), hid, Rn, Cm, Hg, g("msa_projection/bias"));
      if (ns > 0 && row) {
        const unsigned gy = (unsigned)std::min(ns, 65535);
#if LF_OFOLD_FUSE_ELEM
        if ((row & 3u) == 0 && isAligned16(q) && isAligned16(hid)) {
          msaQuerySiluK<<<dim3(blocks(row / 4), gy), 256, 0, STREAM>>>(
              reinterpret_cast<float4*>(hid), reinterpret_cast<const float4*>(q), row / 4, (unsigned)ns);
        } else
#endif
        {
          msaQuerySiluK<<<dim3(blocks(row), gy), 256, 0, STREAM>>>(hid, q, row, (unsigned)ns);
        }
      }
      rowGateK<<<ns, 256, 0, STREAM>>>(hid, tok + (size_t)s0 * T, del + (size_t)s0 * T,
                                       c.queryTok, c.polyMask, c.tokMask, ns, T, Hg,
                                       g("score_projection/weight"), g("score_projection/bias"), score + s0);
    }
    fr(mz); fr(hid); fr(q);
  } else {
    float* hid = msaGateHidden(c, g, query, m, S, Cm, Hg);
    if (freeQuery) fr(query);
    rowGateK<<<S, 256, 0, STREAM>>>(hid, tok, del, c.queryTok, c.polyMask, c.tokMask, S, T, Hg,
                                    g("score_projection/weight"), g("score_projection/bias"), score);
    fr(hid);
  }
  rowWeightsK<<<1, 256, 0, STREAM>>>(score, root, S, c.anyPolymer ? 1 : 0);
}
#endif
template <class PT>
inline void msaTrunk(const Ctx& c, const MsaPass& mp, PT* z, const float* emb, int Ce, int Cz, const float* mask2T) {
  const L p{"msa_trunk/"};
  const int Cm = p.dim("msa_projection/weight", 0), Wd = p.dim("msa_projection/weight", 1);
  const int S = mp.S, T = c.T;
  const size_t R = (size_t)S * T, P = (size_t)T * T;
  float* query = tmpf((size_t)T * Cm);
  lin(emb, p("token_projection/weight"), query, T, Ce, Cm);
  float* m = tmpf(R * Cm);
  msaEmbedK<<<blocks(R * Cm), 256, 0, STREAM>>>(m, p("msa_projection/weight"), mp.tok, mp.del, query, S, T, Cm, Wd);
  // the row gate (scoring columns: polymer tokens, token mask)
  const L g = p.sub("row_gate");
  const int Hg = rowGateWidth(g);
#if LF_OFOLD_MSA_ROWCHUNK
  float* score = tmpf(S); float* root = tmpf(S);
  msaRowGate(c, g, query, m, mp.tok, mp.del, S, T, Cm, Hg, score, root, true);
#else
  float* hid = msaGateHidden(c, g, query, m, S, Cm, Hg);
  fr(query);
  float* score = tmpf(S); float* root = tmpf(S);
  rowGateK<<<S, 256, 0, STREAM>>>(hid, mp.tok, mp.del, c.queryTok, c.polyMask, c.tokMask, S, T, Hg, g("score_projection/weight"),
                                  g("score_projection/bias"), score);
  rowWeightsK<<<1, 256, 0, STREAM>>>(score, root, S, c.anyPolymer ? 1 : 0);
  fr(hid);
#endif
  // the outer product mean's row-weighted mask and pair counts (the same for every block of the pass)
  float* mm = tmpf(R); float* count = tmpf(P);
  outerMaskK<<<blocks(R), 256, 0, STREAM>>>(mm, root, c.tokMask, S, T);
  gemmTN(mm, mm, count, T, T, S, T, T, T);
  const int nb = dimP("msa_trunk/blocks/outer_product_mean/msa_norm/weight", 0);
  for (int b = 0; b < nb; ++b) {
    const L lp{"msa_trunk/blocks/", b};
    opm(lp.sub("outer_product_mean"), m, mm, count, z, S, T, Cm, Cz);
    pairWeightedAverage(lp.sub("msa_update/msa_pair_weighted_averaging"), m, z, c.pairMask, S, T, Cm, Cz);
    moeTransition(lp.sub("msa_update/transition"), m, R, Cm, mp.groups, mp.valid);
#if LF_OFOLD_PAIRFUSE80
    if (!pairfuse80::tryPairUpdate(lp.sub("triangle_pair_update"), z, T, Cz, c.pairMask, mask2T, c.pairGroup, c.pairMask))
#endif
      pairUpdate(lp.sub("triangle_pair_update"), z, T, Cz, c.pairMask, mask2T, c.pairGroup, c.pairMask);
  }
  const L fp = p.sub("final_pair_update");
  opm(fp.sub("outer_product_mean"), m, mm, count, z, S, T, Cm, Cz);
#if LF_OFOLD_PAIRFUSE80
  if (!pairfuse80::tryPairUpdate(fp.sub("triangle_pair_update"), z, T, Cz, c.pairMask, mask2T, c.pairGroup, c.pairMask))
#endif
    pairUpdate(fp.sub("triangle_pair_update"), z, T, Cz, c.pairMask, mask2T, c.pairGroup, c.pairMask);
  fr(m); fr(score); fr(root); fr(mm); fr(count);
}

}  // namespace ofo
