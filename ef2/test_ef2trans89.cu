// Standalone verification for Ada (sm_89) single-pass zero-scratch C=256 SwiGLU pair transition (ef2trans12_tu.cu).
// Tests:
//   1. Exact bit-for-bit dyadic parity (0 mismatches, maxAbs=0) across I=64, 128, 1024 and P=139 (proving zero indexing/swizzle/sync errors).
//   2. Gaussian parity vs independent GPU reference implementing identical E4M3 quantization + tanh.approx + rsqrtf + FP32 accum
//      across partial tail blocks (P=1, 11, 17, 64, 65, 75, 193, 4096; including P%16 in 9..15 for mixed gr0/gr1 live masking),
//      non-default pack stream + caller-provided dTmp3, and NaN guard-row canaries past P.
//   3. Isolated pre-fmaxf !isfinite and overflow traps:
//      W1 NaN, W2 Inf, pair NaN (tail row), lnScale Inf, lnOffset NaN, SwiGLU-only !isfinite (W2=0, large invS1),
//      epilogue FP32 !isfinite, and epilogue BF16-only rounding-to-Inf (FP32 finite in [3.3962e38, 3.4028e38] -> BF16 0x7F80).
//   4. Clean execution under compute-sanitizer --tool memcheck --leak-check full and --tool racecheck.
// Build: nvcc -O2 -std=c++17 -arch=sm_89 -Ief2/src ef2/test_ef2trans89.cu ef2/src/ef2trans12_tu.cu -o /tmp/test_ef2trans89
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <vector>
#include <cuda_fp8.h>
#include "ef2trans12.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %d at line %d: %s\n", (int)e_, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

template <class T>
struct DevBuf {
  T* p = nullptr;
  explicit DevBuf(size_t n) { if (n) CK(cudaMalloc(&p, n * sizeof(T))); }
  ~DevBuf() { if (p) cudaFree(p); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
};

struct StreamGuard {
  cudaStream_t s = nullptr;
  StreamGuard() { CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
  ~StreamGuard() { if (s) cudaStreamDestroy(s); }
  StreamGuard(const StreamGuard&) = delete;
  StreamGuard& operator=(const StreamGuard&) = delete;
};

// Independent GPU reference matching ef2Trans1PE8_64_8WK's exact arithmetic (1 thread per row).
__global__ void refTrans1PK(const __nv_bfloat16* xIn, __nv_bfloat16* xOut,
                            const float* lnS, const float* lnO,
                            const half* W1, const half* W2,
                            float sc1, float sc2, size_t rows, int I) {
  constexpr int C = ef2tr12::C_WIDTH;
  const size_t r = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  float x[C], sum = 0.f;
  for (int c = 0; c < C; ++c) { x[c] = __bfloat162float(xIn[r * C + c]); sum += x[c]; }
  const float mean = sum * (1.f / (float)C);
  float qd = 0.f;
  for (int c = 0; c < C; ++c) { float d = x[c] - mean; qd = fmaf(d, d, qd); }
  const float inv = rsqrtf(qd * (1.f / (float)C) + 1e-5f);
  float xq[C];
  for (int c = 0; c < C; ++c) {
    float y = fmaf((x[c] - mean) * inv, lnS[c], lnO[c]);
    xq[c] = (float)__nv_fp8_e4m3(y);
  }
  const float invS1 = 1.f / sc1, invS2 = 1.f / sc2;
  float acc[C];
  for (int c = 0; c < C; ++c) acc[c] = 0.f;
  for (int i = 0; i < I; ++i) {
    float a = 0.f, b = 0.f;
    for (int k = 0; k < C; ++k) {
      float wa = (float)__nv_fp8_e4m3(__half2float(W1[(size_t)k * 2 * I + i]) * sc1);
      float wb = (float)__nv_fp8_e4m3(__half2float(W1[(size_t)k * 2 * I + I + i]) * sc1);
      a += xq[k] * wa;
      b += xq[k] * wb;
    }
    const float va = a * invS1, vb = b * invS1;
    float th;
    asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(0.5f * va));
    const float h = (float)__nv_fp8_e4m3(va * fmaf(0.5f, th, 0.5f) * vb);
    for (int c = 0; c < C; ++c) {
      float w2 = (float)__nv_fp8_e4m3(__half2float(W2[(size_t)i * C + c]) * sc2);
      acc[c] += h * w2;
    }
  }
  for (int c = 0; c < C; ++c) {
    xOut[r * C + c] = __float2bfloat16_rn(x[c] + acc[c] * invS2);
  }
}

static bool testDyadicExact(int I) {
  constexpr int C = ef2tr12::C_WIDTH;
  constexpr size_t P = 139;  // 139 % 16 == 11: exercises mixed gr0/gr1 live tail and 3 CTAs
  constexpr size_t GUARD = 128;

  std::vector<float> hS(C, 1.f), hO(C, 0.f);
  std::vector<half> hW1((size_t)C * 2 * I, __float2half(0.f)), hW2((size_t)I * C, __float2half(0.f));
  for (int col = 0; col < 2 * I; ++col) {
    const int k0 = (col * 17 + 3) % C;
    const int k1 = (col * 31 + 11) % C;
    hW1[(size_t)k0 * 2 * I + col] = __float2half((col & 1) ? 1.f : -1.f);
    hW1[(size_t)k1 * 2 * I + col] = __float2half(((col >> 1) & 1) ? 0.5f : -0.5f);
  }
  for (int i = 0; i < I; ++i) {
    const int c0 = (i * 13 + 5) % C;
    hW2[(size_t)i * C + c0] = __float2half((i & 1) ? 0.5f : -0.5f);
  }
  std::vector<__nv_bfloat16> hIn((P + GUARD) * C);
  for (size_t r = 0; r < P; ++r)
    for (int c = 0; c < C; ++c)
      hIn[r * C + c] = __float2bfloat16(((r + c) & 1) ? 1.f : -1.f);
  const __nv_bfloat16 nanBf = __float2bfloat16(std::numeric_limits<float>::quiet_NaN());
  for (size_t i = P * C; i < (P + GUARD) * C; ++i) hIn[i] = nanBf;

  StreamGuard ps;
  DevBuf<float> dS(C), dO(C);
  DevBuf<half> dW1(hW1.size()), dW2(hW2.size());
  DevBuf<uint8_t> dW1p((size_t)(I / 64) * 128 * C), dW2p((size_t)C * I);
  DevBuf<__nv_bfloat16> dPair((P + GUARD) * C), dIn(P * C), dRef(P * C);
  DevBuf<unsigned> dOvf(1);
  DevBuf<uint32_t> dTmp3(3);

  CK(cudaMemcpy(dS.p, hS.data(), C * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dO.p, hO.data(), C * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dW1.p, hW1.data(), hW1.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dW2.p, hW2.data(), hW2.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dPair.p, hIn.data(), (P + GUARD) * C * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dIn.p, hIn.data(), P * C * 2, cudaMemcpyHostToDevice));
  CK(cudaMemset(dOvf.p, 0, 4));
  CK(cudaStreamSynchronize(0));  // ensure stream-0 H2D uploads and memset complete before non-blocking pack stream reads them

  ef2tr12::PackedW pw{};
  if (!ef2tr12::packWeights(dW1.p, dW2.p, I, dW1p.p, dW2p.p, pw, dOvf.p, ps.s, dTmp3.p, true) || !pw.sm89) {
    fprintf(stderr, "packWeights failed in testDyadicExact I=%d\n", I);
    return false;
  }
  ef2tr12::launch(pw, dPair.p, dS.p, dO.p, P, dOvf.p, 0);
  CK(cudaGetLastError());
  refTrans1PK<<<(unsigned)((P + 63) / 64), 64, 0, 0>>>(dIn.p, dRef.p, dS.p, dO.p, dW1.p, dW2.p, 448.f, 896.f, P, I);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());

  unsigned hOvf = 0;
  CK(cudaMemcpy(&hOvf, dOvf.p, 4, cudaMemcpyDeviceToHost));
  std::vector<__nv_bfloat16> hGot((P + GUARD) * C), hRef(P * C);
  CK(cudaMemcpy(hGot.data(), dPair.p, (P + GUARD) * C * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hRef.data(), dRef.p, P * C * 2, cudaMemcpyDeviceToHost));

  const bool guardOk = (memcmp(hGot.data() + P * C, hIn.data() + P * C, GUARD * C * 2) == 0);
  const bool bitEq = (memcmp(hGot.data(), hRef.data(), P * C * 2) == 0);
  const bool ok = (hOvf == 0) && guardOk && bitEq;
  printf("  dyadic P=%-4zu I=%-4d: ovf=%u guard=%d bitEq=%d ok=%d\n", P, I, hOvf, (int)guardOk, (int)bitEq, (int)ok);
  return ok;
}

static bool testCase(size_t P, int I, std::mt19937& rng, bool useSideStream) {
  constexpr int C = ef2tr12::C_WIDTH;
  constexpr size_t GUARD = 128;
  std::normal_distribution<float> nd(0.f, 0.08f);
  std::uniform_real_distribution<float> ud(0.8f, 1.2f);

  std::vector<float> hLnS(C), hLnO(C);
  for (float& v : hLnS) v = ud(rng);
  for (float& v : hLnO) v = nd(rng);
  std::vector<half> hW1((size_t)C * 2 * I), hW2((size_t)I * C);
  float m1 = 0.f, m2 = 0.f;
  for (half& v : hW1) { v = __float2half(nd(rng)); m1 = std::max(m1, std::fabs(__half2float(v))); }
  for (half& v : hW2) { v = __float2half(nd(rng)); m2 = std::max(m2, std::fabs(__half2float(v))); }
  const float sc1 = m1 > 0.f ? 448.f / m1 : 1.f;
  const float sc2 = m2 > 0.f ? 448.f / m2 : 1.f;

  std::vector<__nv_bfloat16> hIn((P + GUARD) * C);
  for (size_t i = 0; i < P * C; ++i) hIn[i] = __float2bfloat16(nd(rng) * 8.f);
  const __nv_bfloat16 nanBf = __float2bfloat16(std::numeric_limits<float>::quiet_NaN());
  for (size_t i = P * C; i < (P + GUARD) * C; ++i) hIn[i] = nanBf;

  StreamGuard ps;
  DevBuf<float> dLnS(C), dLnO(C);
  DevBuf<half> dW1(hW1.size()), dW2(hW2.size());
  DevBuf<uint8_t> dW1p((size_t)(I / 64) * 128 * C), dW2p((size_t)C * I);
  DevBuf<__nv_bfloat16> dPair((P + GUARD) * C), dIn(P * C), dRef(P * C);
  DevBuf<unsigned> dOvf(1);
  DevBuf<uint32_t> dTmp3(3);

  CK(cudaMemcpy(dLnS.p, hLnS.data(), C * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dLnO.p, hLnO.data(), C * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dW1.p, hW1.data(), hW1.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dW2.p, hW2.data(), hW2.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dPair.p, hIn.data(), (P + GUARD) * C * 2, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dIn.p, hIn.data(), P * C * 2, cudaMemcpyHostToDevice));
  CK(cudaMemset(dOvf.p, 0, 4));
  CK(cudaStreamSynchronize(0));  // ensure stream-0 H2D uploads and memset complete before non-blocking pack stream reads them

  ef2tr12::PackedW pw{};
  const bool packOk = ef2tr12::packWeights(dW1.p, dW2.p, I, dW1p.p, dW2p.p, pw, dOvf.p,
                                           useSideStream ? ps.s : 0, useSideStream ? dTmp3.p : nullptr, true);
  if (!packOk || !pw.sm89) { fprintf(stderr, "packWeights failed for P=%zu I=%d\n", P, I); return false; }

  ef2tr12::launch(pw, dPair.p, dLnS.p, dLnO.p, P, dOvf.p, 0);
  CK(cudaGetLastError());
  refTrans1PK<<<(unsigned)((P + 63) / 64), 64, 0, 0>>>(dIn.p, dRef.p, dLnS.p, dLnO.p, dW1.p, dW2.p, sc1, sc2, P, I);
  CK(cudaGetLastError());
  CK(cudaDeviceSynchronize());

  unsigned hOvf = 0;
  CK(cudaMemcpy(&hOvf, dOvf.p, 4, cudaMemcpyDeviceToHost));
  std::vector<__nv_bfloat16> hGot((P + GUARD) * C), hRef(P * C);
  CK(cudaMemcpy(hGot.data(), dPair.p, (P + GUARD) * C * 2, cudaMemcpyDeviceToHost));
  CK(cudaMemcpy(hRef.data(), dRef.p, P * C * 2, cudaMemcpyDeviceToHost));

  const bool guardIntact = (memcmp(hGot.data() + P * C, hIn.data() + P * C, GUARD * C * 2) == 0);
  double s2 = 0.0, d2 = 0.0; float maxAbs = 0.f;
  for (size_t i = 0; i < P * C; ++i) {
    const float a = __bfloat162float(hRef[i]), b = __bfloat162float(hGot[i]);
    s2 += (double)a * a;
    d2 += (double)(a - b) * (a - b);
    maxAbs = std::max(maxAbs, fabsf(a - b));
  }
  const double rrms = s2 > 0.0 ? sqrt(d2 / s2) : sqrt(d2);
  // Random Gaussian inputs can land near E4M3 quantization midpoints between scalar FMA vs mma.m16n8k32
  // summation order (~5e-3 rrms at I=1024); bit-exactness is separately proven by testDyadicExact().
  const bool ok = (hOvf == 0) && guardIntact && (rrms < 1e-2);
  printf("  gauss  P=%-6zu I=%-4d side=%d: ovf=%u guard=%d rrms=%.3e maxAbs=%.3e ok=%d\n",
         P, I, (int)useSideStream, hOvf, (int)guardIntact, rrms, maxAbs, (int)ok);
  return ok;
}

static bool testTraps() {
  constexpr int C = ef2tr12::C_WIDTH, I = 128;
  constexpr size_t P = 75;  // 75 % 16 == 11 (gr0 all-live, gr1 mixed live/dead in final warp)
  DevBuf<float> dLnS(C), dLnO(C);
  DevBuf<half> dW1((size_t)C * 2 * I), dW2((size_t)I * C);
  DevBuf<uint8_t> dW1p((size_t)(I / 64) * 128 * C), dW2p((size_t)C * I);
  DevBuf<__nv_bfloat16> dPair(P * C);
  DevBuf<unsigned> dOvf(1);

  std::vector<float> hS(C, 1.f), hO(C, 0.f);
  std::vector<half> hW1((size_t)C * 2 * I, __float2half(0.05f)), hW2((size_t)I * C, __float2half(0.05f));
  // Alternating +/-1.f gives exact zero mean and unit variance so LN prologue is strictly finite and well-conditioned.
  std::vector<__nv_bfloat16> hP(P * C);
  for (size_t r = 0; r < P; ++r)
    for (int c = 0; c < C; ++c)
      hP[r * C + c] = __float2bfloat16(((r + c) & 1) ? 1.f : -1.f);

  auto uploadGood = [&] {
    CK(cudaMemcpy(dLnS.p, hS.data(), C * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dLnO.p, hO.data(), C * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dW1.p, hW1.data(), hW1.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dW2.p, hW2.data(), hW2.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dPair.p, hP.data(), P * C * 2, cudaMemcpyHostToDevice));
    CK(cudaMemset(dOvf.p, 0, 4));
  };

  bool allOk = true;
  // 1) NaN in W1 -> packWeights returns false & trips dOvf
  {
    uploadGood();
    const half nanH = __float2half(std::numeric_limits<float>::quiet_NaN());
    CK(cudaMemcpy(dW1.p + 17, &nanH, 2, cudaMemcpyHostToDevice));
    ef2tr12::PackedW pw{};
    const bool okPack = ef2tr12::packWeights(dW1.p, dW2.p, I, dW1p.p, dW2p.p, pw, dOvf.p, 0, nullptr, true);
    unsigned ovf = 0; CK(cudaMemcpy(&ovf, dOvf.p, 4, cudaMemcpyDeviceToHost));
    const bool ok = (!okPack && ovf == 1);
    printf("  trap W1 NaN: packOk=%d ovf=%u ok=%d\n", (int)okPack, ovf, (int)ok);
    allOk &= ok;
  }
  // 2) Inf in W2 -> packWeights returns false & trips dOvf
  {
    uploadGood();
    const half infH = __float2half(std::numeric_limits<float>::infinity());
    CK(cudaMemcpy(dW2.p + 31, &infH, 2, cudaMemcpyHostToDevice));
    ef2tr12::PackedW pw{};
    const bool okPack = ef2tr12::packWeights(dW1.p, dW2.p, I, dW1p.p, dW2p.p, pw, dOvf.p, 0, nullptr, true);
    unsigned ovf = 0; CK(cudaMemcpy(&ovf, dOvf.p, 4, cudaMemcpyDeviceToHost));
    const bool ok = (!okPack && ovf == 1);
    printf("  trap W2 Inf: packOk=%d ovf=%u ok=%d\n", (int)okPack, ovf, (int)ok);
    allOk &= ok;
  }
  // 3) NaN in pair input (tail row 74) -> LN prologue trips dOvf
  {
    uploadGood();
    ef2tr12::PackedW pw{};
    if (!ef2tr12::packWeights(dW1.p, dW2.p, I, dW1p.p, dW2p.p, pw, dOvf.p, 0, nullptr, true)) return false;
    const __nv_bfloat16 nanB = __float2bfloat16(std::numeric_limits<float>::quiet_NaN());
    CK(cudaMemcpy(dPair.p + 74 * C + 5, &nanB, 2, cudaMemcpyHostToDevice));
    ef2tr12::launch(pw, dPair.p, dLnS.p, dLnO.p, P, dOvf.p, 0);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    unsigned ovf = 0; CK(cudaMemcpy(&ovf, dOvf.p, 4, cudaMemcpyDeviceToHost));
    const bool ok = (ovf == 1);
    printf("  trap pair NaN (tail row 74): ovf=%u ok=%d\n", ovf, (int)ok);
    allOk &= ok;
  }
  // 4) Inf in lnScale -> LN prologue trips dOvf
  {
    uploadGood();
    ef2tr12::PackedW pw{};
    if (!ef2tr12::packWeights(dW1.p, dW2.p, I, dW1p.p, dW2p.p, pw, dOvf.p, 0, nullptr, true)) return false;
    const float infF = std::numeric_limits<float>::infinity();
    CK(cudaMemcpy(dLnS.p + 11, &infF, 4, cudaMemcpyHostToDevice));
    ef2tr12::launch(pw, dPair.p, dLnS.p, dLnO.p, P, dOvf.p, 0);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    unsigned ovf = 0; CK(cudaMemcpy(&ovf, dOvf.p, 4, cudaMemcpyDeviceToHost));
    const bool ok = (ovf == 1);
    printf("  trap lnScale Inf: ovf=%u ok=%d\n", ovf, (int)ok);
    allOk &= ok;
  }
  // 5) NaN in lnOffset -> LN prologue trips dOvf
  {
    uploadGood();
    ef2tr12::PackedW pw{};
    if (!ef2tr12::packWeights(dW1.p, dW2.p, I, dW1p.p, dW2p.p, pw, dOvf.p, 0, nullptr, true)) return false;
    const float nanF = std::numeric_limits<float>::quiet_NaN();
    CK(cudaMemcpy(dLnO.p + 19, &nanF, 4, cudaMemcpyHostToDevice));
    ef2tr12::launch(pw, dPair.p, dLnS.p, dLnO.p, P, dOvf.p, 0);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    unsigned ovf = 0; CK(cudaMemcpy(&ovf, dOvf.p, 4, cudaMemcpyDeviceToHost));
    const bool ok = (ovf == 1);
    printf("  trap lnOffset NaN: ovf=%u ok=%d\n", ovf, (int)ok);
    allOk &= ok;
  }
  // 6) Isolated SwiGLU !isfinite trap: W2=0 (epilogue residual strictly 0, cannot trip),
  //    finite LN prologue, non-zero W1 dot product (lnOffset=1.f), huge pw.invS1=1e25f -> silu(a*invS1)*(b*invS1) = +Inf.
  {
    uploadGood();
    std::vector<float> hO1(C, 1.f);
    std::vector<half> hW2Zero((size_t)I * C, __float2half(0.f));
    CK(cudaMemcpy(dLnO.p, hO1.data(), C * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dW2.p, hW2Zero.data(), hW2Zero.size() * 2, cudaMemcpyHostToDevice));
    ef2tr12::PackedW pw{};
    if (!ef2tr12::packWeights(dW1.p, dW2.p, I, dW1p.p, dW2p.p, pw, dOvf.p, 0, nullptr, true)) return false;
    // Control run with normal invS1 must NOT overflow
    ef2tr12::launch(pw, dPair.p, dLnS.p, dLnO.p, P, dOvf.p, 0);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    unsigned ovfCtrl = 0; CK(cudaMemcpy(&ovfCtrl, dOvf.p, 4, cudaMemcpyDeviceToHost));
    // Trigger SwiGLU overflow alone (W2 is all zero so epilogue cannot trip)
    CK(cudaMemcpy(dPair.p, hP.data(), P * C * 2, cudaMemcpyHostToDevice));
    CK(cudaMemset(dOvf.p, 0, 4));
    pw.invS1 = 1e25f;
    ef2tr12::launch(pw, dPair.p, dLnS.p, dLnO.p, P, dOvf.p, 0);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    unsigned ovf = 0; CK(cudaMemcpy(&ovf, dOvf.p, 4, cudaMemcpyDeviceToHost));
    const bool ok = (ovfCtrl == 0 && ovf == 1);
    printf("  trap SwiGLU-only Inf (W2=0): ctrl=%u ovf=%u ok=%d\n", ovfCtrl, ovf, (int)ok);
    allOk &= ok;
  }
  // 7) Isolated Epilogue BF16-only rounding-to-Inf trap:
  //    LN and SwiGLU are strictly finite (verified by control run with normal invS2 -> ovfCtrl=0);
  //    Choose pw.invS2 so v = x + acc * invS2 lands in [3.397e38f, 3.402e38f]: finite in FP32, rounds to BF16 +Inf (0x7F80)!
  {
    uploadGood();
    std::vector<float> hO1(C, 1.f);
    CK(cudaMemcpy(dLnO.p, hO1.data(), C * 4, cudaMemcpyHostToDevice));
    ef2tr12::PackedW pw{};
    if (!ef2tr12::packWeights(dW1.p, dW2.p, I, dW1p.p, dW2p.p, pw, dOvf.p, 0, nullptr, true)) return false;
    // Measure exact delta = out - x with pw.invS2 = 1.f to compute exact target invS2
    pw.invS2 = 1.f;
    ef2tr12::launch(pw, dPair.p, dLnS.p, dLnO.p, P, dOvf.p, 0);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    unsigned ovfCtrl = 0; CK(cudaMemcpy(&ovfCtrl, dOvf.p, 4, cudaMemcpyDeviceToHost));
    __nv_bfloat16 sampleOut{}; CK(cudaMemcpy(&sampleOut, dPair.p, 2, cudaMemcpyDeviceToHost));
    const float accVal = __bfloat162float(sampleOut) - __bfloat162float(hP[0]);
    // Target FP32 sum = 3.398e38f (strictly < FLT_MAX 3.4028235e38f, strictly > BF16 round-to-Inf threshold 3.396151e38f)
    const float targetInvS2 = (accVal != 0.f) ? (3.398e38f / accVal) : 0.f;
    CK(cudaMemcpy(dPair.p, hP.data(), P * C * 2, cudaMemcpyHostToDevice));
    CK(cudaMemset(dOvf.p, 0, 4));
    pw.invS2 = targetInvS2;
    ef2tr12::launch(pw, dPair.p, dLnS.p, dLnO.p, P, dOvf.p, 0);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    unsigned ovfBf = 0; CK(cudaMemcpy(&ovfBf, dOvf.p, 4, cudaMemcpyDeviceToHost));
    __nv_bfloat16 bfOut{}; CK(cudaMemcpy(&bfOut, dPair.p, 2, cudaMemcpyDeviceToHost));
    uint16_t bfBits = 0; memcpy(&bfBits, &bfOut, 2);
    const bool okBf = (ovfCtrl == 0 && std::isfinite(3.398e38f) && accVal > 0.f && (bfBits & 0x7fffu) == 0x7f80u && ovfBf == 1);
    printf("  trap epilogue BF16-only round-to-Inf: ctrl=%u acc=%.1f bfBits=0x%04x ovf=%u ok=%d\n",
           ovfCtrl, accVal, (unsigned)bfBits, ovfBf, (int)okBf);
    allOk &= okBf;

    // 8) Isolated Epilogue FP32 !isfinite trap (invS2 = 1e38f -> acc * invS2 = +Inf in FP32)
    CK(cudaMemcpy(dPair.p, hP.data(), P * C * 2, cudaMemcpyHostToDevice));
    CK(cudaMemset(dOvf.p, 0, 4));
    pw.invS2 = 1e38f;
    ef2tr12::launch(pw, dPair.p, dLnS.p, dLnO.p, P, dOvf.p, 0);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    unsigned ovfF32 = 0; CK(cudaMemcpy(&ovfF32, dOvf.p, 4, cudaMemcpyDeviceToHost));
    const bool okF32 = (ovfF32 == 1);
    printf("  trap epilogue FP32 Inf: ovf=%u ok=%d\n", ovfF32, (int)okF32);
    allOk &= okF32;
  }

  return allOk;
}

int main() {
  CK(cudaSetDevice(0));
  cudaDeviceProp prop{}; CK(cudaGetDeviceProperties(&prop, 0));
  printf("GPU: %s sm_%d%d (%d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
  if (prop.major * 10 + prop.minor != 89) {
    printf("Not sm_89: ready(true)=%d (SKIP)\n", (int)ef2tr12::ready(true));
    return ef2tr12::ready(true) ? 1 : 0;
  }
  if (!ef2tr12::ready(true)) {
    fprintf(stderr, "ef2tr12::ready(true) returned false on sm_89!\n");
    return 1;
  }
  std::mt19937 rng(12345);
  bool ok = true;
  ok &= testDyadicExact(64);
  ok &= testDyadicExact(128);
  ok &= testDyadicExact(1024);
  ok &= testCase(1,    64,   rng, false);
  ok &= testCase(11,   128,  rng, true);
  ok &= testCase(17,   128,  rng, false);
  ok &= testCase(64,   1024, rng, true);
  ok &= testCase(65,   1024, rng, false);
  ok &= testCase(75,   1024, rng, true);
  ok &= testCase(193,  1024, rng, true);
  ok &= testCase(4096, 1024, rng, false);
  ok &= testTraps();
  printf("ALL_TESTS_OK=%d\n", (int)ok);
  return ok ? 0 : 1;
}
