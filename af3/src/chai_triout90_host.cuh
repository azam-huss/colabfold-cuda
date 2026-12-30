// Host dispatch glue for Chai-1 shared-weight single-pass triOutDualTrans90{,F16}K.
// Included inside af3/src/pairtrack.cuh after ef2/src/pair90.cuh; active when LF_CHAI_SHARED_TRIOUT=1 (16b) or LF_CHAI_SHARED_TRIOUT8=1 (8b).
#pragma once
#if (LF_CHAI_SHARED_TRIOUT || LF_CHAI_SHARED_TRIOUT8) && defined(LF_AF3_MAIN_TU)

namespace chai_dt90 {

inline bool sharedWeightsOk(const std::string& Tn1, const std::string& Tn2) {
  using Key = std::tuple<int,
                         const float*, const float*, const float*, const float*,
                         const float*, const float*, const float*, const float*,
                         const half*,  const half*,  const half*,  const half*>;
  static LF_TLS std::map<Key, bool> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { cache.clear(); });
    hooked = true;
  }
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
  const float* gi1 = TRI90_F(Tn1 + "leftNormInputScale");
  const float* gi2 = TRI90_F(Tn2 + "leftNormInputScale");
  const float* bi1 = TRI90_F(Tn1 + "leftNormInputOffset");
  const float* bi2 = TRI90_F(Tn2 + "leftNormInputOffset");
  const float* go1 = TRI90_F(Tn1 + "centerNormScale");
  const float* go2 = TRI90_F(Tn2 + "centerNormScale");
  const float* bo1 = TRI90_F(Tn1 + "centerNormOffset");
  const float* bo2 = TRI90_F(Tn2 + "centerNormOffset");
  const half*  wg1 = TRI90_FH(Tn1 + "gatingLinear");
  const half*  wg2 = TRI90_FH(Tn2 + "gatingLinear");
  const half*  wo1 = TRI90_FH(Tn1 + "outputProjection");
  const half*  wo2 = TRI90_FH(Tn2 + "outputProjection");
  const Key key{dev, gi1, gi2, bi1, bi2, go1, go2, bo1, bo2, wg1, wg2, wo1, wo2};
  const auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  if (capturingNow()) return false;
  // The eager probe can borrow a scratch word until its D2H copy completes.
  auto* diff = scratch<uint32_t>("chai.dt90.diff." + std::to_string(dev), 1, false);
  if (!diff) return false;
  const bool ok = verifySharedDeviceWeights(gi1, gi2, bi1, bi2, go1, go2, bo1, bo2, wg1, wg2, wo1, wo2, diff, STREAM);
  cache[key] = ok;
  return ok;
}

#if LF_CHAI_SHARED_TRIOUT
inline bool triOutDualTrans16(const __nv_bfloat16* prod1, const __nv_bfloat16* prod2, float* pair, float* output,
                              int L, int Lp, const std::string& Tn1, const std::string& Tn2, const std::string& TrN) {
  if (!(LF_TRIOUT_DUAL_TRANS16 && PAIR16 && hopperKernels() && tri90::use(L) && tri90::smCount() >= 114 &&
        !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD)) return false;
  if (!sharedWeightsOk(Tn1, Tn2)) return false;
  if (!capturingNow()) (void)fl90::pvOvfDev();
  unsigned* pvOvf = fl90::pvOvfSlot();
  if (!pvOvf) return false;
  constexpr int TIK = 512;
  const tri90::TriOutW& tw = tri90::getTriOutW(Tn1, false);
  const tri90::TransW& trw = tri90::getTransW(TrN, TIK, false);
  const tri90::Grid gd = tri90::grid(L, Lp);
  if (!launch16(prod1, prod2, pair, output, tw.wp, trw.w1, trw.w2,
                TRI90_F(Tn1 + "leftNormInputScale"), TRI90_F(Tn1 + "leftNormInputOffset"),
                TRI90_F(Tn1 + "centerNormScale"), TRI90_F(Tn1 + "centerNormOffset"),
                TRI90_F(TrN + "inputLayerNormScale"), TRI90_F(TrN + "inputLayerNormOffset"),
                pvOvf, gd.nr, gd.nc, gd.pr, gd.pc, tri90::smCount(), STREAM))
    return false;
  fl90::PV_HACC_USED = true;
  return true;
}
#endif

#if LF_CHAI_SHARED_TRIOUT8
inline bool triOutDualTrans8(const __nv_bfloat16* prod1, const __nv_bfloat16* prod2, float* pair, float* output,
                             int L, int Lp, const std::string& Tn1, const std::string& Tn2, const std::string& TrN) {
  if (!(PAIR16 && fp8TriHopper() && tri90::outputMode(L) == 1 && tri90::smCount() >= 114 &&
        !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD)) return false;
  if (!sharedWeightsOk(Tn1, Tn2)) return false;
  if (!capturingNow()) (void)fl90::pvOvfDev();
  unsigned* pvOvf = fl90::pvOvfSlot();
  if (!pvOvf) return false;
  constexpr int TIK = 512;
  const tri90::TriOutW& tw = tri90::getTriOutW(Tn1, true);
  const tri90::TransW& trw = tri90::getTransW(TrN, TIK, true);
  const tri90::Grid gd = tri90::grid(L, Lp);
  if (!launch8(prod1, prod2, pair, output, tw.wp, tw.w8, trw.w1e, trw.w2e, tw.sg, trw.s1, trw.s2,
               TRI90_F(Tn1 + "leftNormInputScale"), TRI90_F(Tn1 + "leftNormInputOffset"),
               TRI90_F(Tn1 + "centerNormScale"), TRI90_F(Tn1 + "centerNormOffset"),
               TRI90_F(TrN + "inputLayerNormScale"), TRI90_F(TrN + "inputLayerNormOffset"),
               pvOvf, gd.nr, gd.nc, gd.pr, gd.pc, tri90::smCount(), STREAM))
    return false;
  fl90::PV_HACC_USED = true;
  return true;
}
#endif

}  // namespace chai_dt90
#endif
