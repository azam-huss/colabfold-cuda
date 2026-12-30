// Standalone TU for Chai-1 shared-weight single-pass dual triangle output + 512-wide pair transition (sm_90a).
// When outgoing and incoming triangle multiplications share bit-identical leftNormInput, centerNorm, gatingLinear,
// and outputProjection weights (verified on-device once per block pair on eager Pass 0), their parallel contributions
// factor algebraically:
//   sigm(LN_in(z) W_g) * (LN_c(prod1) W_o) + sigm(LN_in(z) W_g) * (LN_c(prod2) W_o)
//   = sigm(LN_in(z) W_g) * ((LN_c(prod1) + LN_c(prod2)) W_o),
// cutting Phase 1 WGMMA compute, gating/output weight TMA loads, and LN_in(z) work in half in both 16-bit and 8-bit.
#include "chai_triout90.h"

#if LF_CHAI_SHARED_TRIOUT || LF_CHAI_SHARED_TRIOUT8
#define LF_EF2_BUILD 1
#define LF_TRI90_KERNELS_ONLY 1
#include <mutex>
#include <set>
#include "tu_common.cuh"
#include "../../ef2/src/triin90.cuh"

namespace chai_dt90 {
using namespace tri90;

constexpr int BH = 64, TIK = 512;

#if LF_TRI90
T90_DEVI void sts128(uint32_t a, uint4 v) {
  asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n" :: "r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
T90_DEVI uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");
  return v;
}
T90_DEVI void sts64(uint32_t a, uint2 v) {
  asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n" :: "r"(a), "r"(v.x), "r"(v.y) : "memory");
}
T90_DEVI uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.b32 {%0,%1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
T90_DEVI float2 dt_lds64f(uint32_t a) {
  float2 v;
  asm volatile("ld.shared.v2.f32 {%0,%1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "r"(a) : "memory");
  return v;
}
T90_DEVI void dt_ldsm_x4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
T90_DEVI void ldsm_x4_t(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
T90_DEVI uint32_t h2_nonfinite(uint32_t h) {
  return (uint32_t)(((h & 0x7c00u) == 0x7c00u) || ((h & 0x7c000000u) == 0x7c000000u));
}
T90_DEVI float silu(float a) { return a * sigm(a); }
T90_DEVI uint32_t add_h2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("add.rn.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
T90_DEVI uint32_t h2_x16_to_e4m3x2(uint32_t hh) {
  uint32_t h16;
  const uint32_t c16 = 0x4c004c00u;
  asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(h16) : "r"(hh), "r"(c16));
  uint16_t e;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(h16));
  return (uint32_t)e;
}
T90_DEVI uint32_t cvt_e4m3x2_f32(float a, float b) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(a), "f"(b));
  return (uint32_t)r;
}
T90_DEVI uint64_t dt_evict_first() {
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
  return pol;
}
T90_DEVI uint64_t dt_evict_last() {
  uint64_t pol;
  asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
  return pol;
}
T90_DEVI void dt_tma_load_3d(void* dst, const CUtensorMap* m, uint64_t* b, int c0, int c1, int c2, uint64_t pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;\n"
               :: "r"(smem_u32(dst)), "l"(m), "r"(smem_u32(b)), "r"(c0), "r"(c1), "r"(c2), "l"(pol) : "memory");
}

template <int OFFA, int OFFB, int SD = 1>
T90_DEVI void mma64s_sd(float (&d)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
      "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, da, db, 0, 1, 1, 0, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
      "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, da, db, 1, 1, 1, 0, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}
template <int... Is>
T90_DEVI void chainSS0_(float (&acc)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi, std::integer_sequence<int, Is...>) {
  (mma64s_sd<(Is >> 2) * 16384 + (Is & 3) * 32, (Is >> 2) * 8192 + (Is & 3) * 32, Is ? 1 : 0>(acc, alo, ahi, blo, bhi), ...);
}
T90_DEVI void chainSS0(float (&acc)[32], uint64_t da, uint64_t db) {
  chainSS0_(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32), std::make_integer_sequence<int, KS>{});
}

template <int OFF, int SD = 1>
T90_DEVI void mma256r_sd(float (&d)[128], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %132, %134;\nmov.b64 ds, {l, %133};\n"
      "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, {%128, %129, %130, %131}, ds, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63]), "=f"(d[64]), "=f"(d[65]), "=f"(d[66]), "=f"(d[67]), "=f"(d[68]), "=f"(d[69]), "=f"(d[70]), "=f"(d[71]), "=f"(d[72]), "=f"(d[73]), "=f"(d[74]), "=f"(d[75]), "=f"(d[76]), "=f"(d[77]), "=f"(d[78]), "=f"(d[79]), "=f"(d[80]), "=f"(d[81]), "=f"(d[82]), "=f"(d[83]), "=f"(d[84]), "=f"(d[85]), "=f"(d[86]), "=f"(d[87]), "=f"(d[88]), "=f"(d[89]), "=f"(d[90]), "=f"(d[91]), "=f"(d[92]), "=f"(d[93]), "=f"(d[94]), "=f"(d[95]), "=f"(d[96]), "=f"(d[97]), "=f"(d[98]), "=f"(d[99]), "=f"(d[100]), "=f"(d[101]), "=f"(d[102]), "=f"(d[103]), "=f"(d[104]), "=f"(d[105]), "=f"(d[106]), "=f"(d[107]), "=f"(d[108]), "=f"(d[109]), "=f"(d[110]), "=f"(d[111]), "=f"(d[112]), "=f"(d[113]), "=f"(d[114]), "=f"(d[115]), "=f"(d[116]), "=f"(d[117]), "=f"(d[118]), "=f"(d[119]), "=f"(d[120]), "=f"(d[121]), "=f"(d[122]), "=f"(d[123]), "=f"(d[124]), "=f"(d[125]), "=f"(d[126]), "=f"(d[127])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    mma256r<OFF>(d, a, lo, hi);
  }
}

template <int OFFA, int OFFB, int SD>
T90_DEVI void mma128s8(float (&d)[64], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 0, 1, 1;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
        "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
        "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
        "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
        "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %64, %68;\nadd.u32 lb, %66, %69;\n"
      "mov.b64 da, {la, %65};\nmov.b64 db, {lb, %67};\n"
      "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
      "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
      "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, da, db, 1, 1, 1;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
        "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
        "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
        "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
        "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}
T90_DEVI void chainSS128_8(float (&d)[64], uint64_t da, uint64_t db) {
  const uint32_t alo = (uint32_t)da, ahi = (uint32_t)(da >> 32);
  const uint32_t blo = (uint32_t)db, bhi = (uint32_t)(db >> 32);
  mma128s8<0,     0,     0>(d, alo, ahi, blo, bhi);
  mma128s8<32,    32,    1>(d, alo, ahi, blo, bhi);
  mma128s8<64,    64,    1>(d, alo, ahi, blo, bhi);
  mma128s8<96,    96,    1>(d, alo, ahi, blo, bhi);
  mma128s8<16384, 16384, 1>(d, alo, ahi, blo, bhi);
  mma128s8<16416, 16416, 1>(d, alo, ahi, blo, bhi);
  mma128s8<16448, 16448, 1>(d, alo, ahi, blo, bhi);
  mma128s8<16480, 16480, 1>(d, alo, ahi, blo, bhi);
}

template <int OFF, int SD = 1>
T90_DEVI void mma32r(float (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
template <int OFF, int SD = 1>
T90_DEVI void mma32r8(float (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 0, 1, 1;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 1, 1, 1;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
template <int N, int... Is>
T90_DEVI void chain32_(float (&acc)[16], const uint32_t (&f)[N][4], uint32_t lo, uint32_t hi, std::integer_sequence<int, Is...>) {
  (mma32r<(Is >> 2) * 4096 + (Is & 3) * 32, Is ? 1 : 0>(acc, f[Is], lo, hi), ...);
}
T90_DEVI void chain32(float (&acc)[16], const uint32_t (&f)[KS][4], uint64_t d) {
  chain32_(acc, f, (uint32_t)d, (uint32_t)(d >> 32), std::make_integer_sequence<int, KS>{});
}
template <int... Is>
T90_DEVI void chain32e_(float (&acc)[16], const uint32_t (&f)[KS / 2][4], uint32_t lo, uint32_t hi, std::integer_sequence<int, Is...>) {
  (mma32r8<(Is >> 2) * 4096 + (Is & 3) * 32, Is ? 1 : 0>(acc, f[Is], lo, hi), ...);
}
T90_DEVI void chain32e(float (&acc)[16], const uint32_t (&f)[KS / 2][4], uint64_t d) {
  chain32e_(acc, f, (uint32_t)d, (uint32_t)(d >> 32), std::make_integer_sequence<int, KS / 2>{});
}
T90_DEVI void storeGated32(uint32_t base, int b, int lane, const uint32_t (&rA)[4], const uint32_t (&rB)[4],
                           const float (&ap)[16], const float (&ag)[16]) {
  const int m = lane >> 3, row = (lane & 7) + 8 * (m & 1);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    uint32_t r[4];
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int c = 2 * h + u;
      r[2 * u]     = pack_bf16(bflo(rA[c]) + ap[4 * c + 0] * ag[4 * c + 0], bfhi(rA[c]) + ap[4 * c + 1] * ag[4 * c + 1]);
      r[2 * u + 1] = pack_bf16(bflo(rB[c]) + ap[4 * c + 2] * ag[4 * c + 2], bfhi(rB[c]) + ap[4 * c + 3] * ag[4 * c + 3]);
    }
    const int col = 32 * (b & 1) + 16 * h + 8 * (m >> 1);
    stsm_x4(base + swz128((uint32_t)row, (uint32_t)(2 * col)), r[0], r[1], r[2], r[3]);
  }
}

T90_DEVI void ln_regs_ldg(uint32_t (&fa)[KS][4], const float* g, const float* b, int lane, float eps) {
  const int q = lane & 3;
  float sa = 0.f, sb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
    sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
  }
  const float mA = quad_sum(sa) * (1.f / CZ), mB = quad_sum(sb) * (1.f / CZ);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) fence_regs(fa[ks]);
  float va = 0.f, vb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    float d;
    d = bflo(fa[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][0]) - mA; va = fmaf(d, d, va);
    d = bflo(fa[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][2]) - mA; va = fmaf(d, d, va);
    d = bflo(fa[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][1]) - mB; vb = fmaf(d, d, vb);
    d = bflo(fa[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][3]) - mB; vb = fmaf(d, d, vb);
  }
  const float rA = rsqrtf_(quad_sum(va) * (1.f / CZ) + eps), rB = rsqrtf_(quad_sum(vb) * (1.f / CZ) + eps);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) fence_regs(fa[ks]);
  int q_op = q;
  asm volatile("" : "+r"(q_op));
#pragma unroll
  for (int grp = 0; grp < 4; ++grp) {
    asm volatile("" ::: "memory");
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int ks = 4 * grp + sub;
      const int k0 = 16 * ks + 2 * q_op;
      const float2 g0 = __ldg(reinterpret_cast<const float2*>(g + k0)),     c0 = __ldg(reinterpret_cast<const float2*>(b + k0));
      const float2 g1 = __ldg(reinterpret_cast<const float2*>(g + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(b + k0 + 8));
      fa[ks][0] = pack_h2(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, c0.y));
      fa[ks][1] = pack_h2(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, c0.y));
      fa[ks][2] = pack_h2(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, c1.y));
      fa[ks][3] = pack_h2(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, c1.y));
    }
  }
}
T90_DEVI void chai_ln_regs(uint32_t (&fa)[KS][4], const float* sG, const float* sB, int lane, float eps) {
  const int q = lane & 3;
  float sa = 0.f, sb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
    sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
  }
  const float mA = quad_sum(sa) * (1.f / CZ), mB = quad_sum(sb) * (1.f / CZ);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) fence_regs(fa[ks]);
  float va = 0.f, vb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    float d;
    d = bflo(fa[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][0]) - mA; va = fmaf(d, d, va);
    d = bflo(fa[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][2]) - mA; va = fmaf(d, d, va);
    d = bflo(fa[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][1]) - mB; vb = fmaf(d, d, vb);
    d = bflo(fa[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][3]) - mB; vb = fmaf(d, d, vb);
  }
  const float rA = rsqrtf_(quad_sum(va) * (1.f / CZ) + eps), rB = rsqrtf_(quad_sum(vb) * (1.f / CZ) + eps);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) fence_regs(fa[ks]);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k0 = 16 * ks + 2 * q;
    const float2 g0 = dt_lds64f(smem_u32(sG) + 4u * k0), c0 = dt_lds64f(smem_u32(sB) + 4u * k0);
    const float2 g1 = dt_lds64f(smem_u32(sG) + 4u * k0 + 32u), c1 = dt_lds64f(smem_u32(sB) + 4u * k0 + 32u);
    fa[ks][0] = pack_h2(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, c0.y));
    fa[ks][1] = pack_h2(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, c0.y));
    fa[ks][2] = pack_h2(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, c1.y));
    fa[ks][3] = pack_h2(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, c1.y));
  }
}
T90_DEVI void chai_ln_regs8(uint32_t (&fe)[KS / 2][4], uint32_t (&fa)[KS][4], const float* sG, const float* sB, int lane, float eps, float actScale = 16.f) {
  const int q = lane & 3;
  float sa = 0.f, sb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
    sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
  }
  const float mA = quad_sum(sa) * (1.f / CZ), mB = quad_sum(sb) * (1.f / CZ);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) fence_regs(fa[ks]);
  float va = 0.f, vb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    float d;
    d = bflo(fa[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][0]) - mA; va = fmaf(d, d, va);
    d = bflo(fa[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][2]) - mA; va = fmaf(d, d, va);
    d = bflo(fa[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][1]) - mB; vb = fmaf(d, d, vb);
    d = bflo(fa[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][3]) - mB; vb = fmaf(d, d, vb);
  }
  const float rA = actScale * rsqrtf_(quad_sum(va) * (1.f / CZ) + eps), rB = actScale * rsqrtf_(quad_sum(vb) * (1.f / CZ) + eps);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) fence_regs(fa[ks]);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k0 = 16 * ks + 2 * q;
    const float2 g0 = dt_lds64f(smem_u32(sG) + 4u * k0), c0 = dt_lds64f(smem_u32(sB) + 4u * k0);
    const float2 g1 = dt_lds64f(smem_u32(sG) + 4u * k0 + 32u), c1 = dt_lds64f(smem_u32(sB) + 4u * k0 + 32u);
    const uint32_t a = cvt_e4m3x2_f32(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, actScale * c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, actScale * c0.y)) |
                       (cvt_e4m3x2_f32(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, actScale * c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, actScale * c1.y)) << 16);
    const uint32_t b = cvt_e4m3x2_f32(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, actScale * c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, actScale * c0.y)) |
                       (cvt_e4m3x2_f32(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, actScale * c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, actScale * c1.y)) << 16);
    fe[ks >> 1][(ks & 1) * 2] = a; fe[ks >> 1][(ks & 1) * 2 + 1] = b;
  }
}
T90_DEVI uint32_t fxSlotOff16(int cw, int tidWg, int ks) {
  return ((uint32_t)(ks >> 2) * 16384u) + (uint32_t)(cw * 8192) + (uint32_t)(ks & 3) * 2048u + (uint32_t)(tidWg * 16);
}
T90_DEVI void ln_frag_ldg(uint32_t (&fa)[KS][4], uint32_t sA, int rho0, const float* g, const float* b, int lane, float eps) {
  const int mat = lane >> 3, r8 = lane & 7, row = rho0 + r8 + ((mat & 1) ? 8 : 0);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    dt_ldsm_x4(fa[ks], sA + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((mat & 2) ? 8 : 0)) * 2)));
  }
  ln_regs_ldg(fa, g, b, lane, eps);
}
#endif

// ---- On-device bitwise weight equality verification (1 CTA, 256 threads; runs once per pair on eager Pass 0)
__global__ void verifySharedWeightsK(const uint32_t* __restrict__ gi1, const uint32_t* __restrict__ gi2,
                                     const uint32_t* __restrict__ bi1, const uint32_t* __restrict__ bi2,
                                     const uint32_t* __restrict__ go1, const uint32_t* __restrict__ go2,
                                     const uint32_t* __restrict__ bo1, const uint32_t* __restrict__ bo2,
                                     const uint16_t* __restrict__ wg1, const uint16_t* __restrict__ wg2,
                                     const uint16_t* __restrict__ wo1, const uint16_t* __restrict__ wo2,
                                     uint32_t* __restrict__ dDiff) {
  const int tid = threadIdx.x;
  uint32_t diff = (gi1[tid] ^ gi2[tid]) | (bi1[tid] ^ bi2[tid]) | (go1[tid] ^ go2[tid]) | (bo1[tid] ^ bo2[tid]);
  for (int i = tid; i < CZ * CZ; i += 256) {
    diff |= (uint32_t)(wg1[i] ^ wg2[i]) | (uint32_t)(wo1[i] ^ wo2[i]);
  }
  // All 256 threads participate. One CTA owns the flag and always overwrites it.
  const int anyDiff = __syncthreads_or(diff != 0u);
  if (tid == 0) *dDiff = (uint32_t)anyDiff;
}

bool verifySharedDeviceWeights(const float* gi1, const float* gi2,
                               const float* bi1, const float* bi2,
                               const float* go1, const float* go2,
                               const float* bo1, const float* bo2,
                               const half* wg1, const half* wg2,
                               const half* wo1, const half* wo2,
                               uint32_t* dDiff, cudaStream_t s) {
  if (!gi1 || !gi2 || !bi1 || !bi2 || !go1 || !go2 || !bo1 || !bo2 || !wg1 || !wg2 || !wo1 || !wo2 || !dDiff) return false;
  if (gi1 == gi2 && bi1 == bi2 && go1 == go2 && bo1 == bo2 && wg1 == wg2 && wo1 == wo2) return true;
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
    cudaGetLastError();
    return false;
  }
  verifySharedWeightsK<<<1, 256, 0, s>>>(
      reinterpret_cast<const uint32_t*>(gi1), reinterpret_cast<const uint32_t*>(gi2),
      reinterpret_cast<const uint32_t*>(bi1), reinterpret_cast<const uint32_t*>(bi2),
      reinterpret_cast<const uint32_t*>(go1), reinterpret_cast<const uint32_t*>(go2),
      reinterpret_cast<const uint32_t*>(bo1), reinterpret_cast<const uint32_t*>(bo2),
      reinterpret_cast<const uint16_t*>(wg1), reinterpret_cast<const uint16_t*>(wg2),
      reinterpret_cast<const uint16_t*>(wo1), reinterpret_cast<const uint16_t*>(wo2),
      dDiff);
  uint32_t hDiff = 1u;
  if (cudaGetLastError() == cudaSuccess &&
      cudaMemcpyAsync(&hDiff, dDiff, sizeof(uint32_t), cudaMemcpyDeviceToHost, s) == cudaSuccess &&
      cudaStreamSynchronize(s) == cudaSuccess) {
    return hDiff == 0u;
  }
  cudaGetLastError();
  return false;
}

static lf_tu::TmaEncodeFn getTmaEncoder() {
  static const lf_tu::TmaEncodeFn fn = []() -> lf_tu::TmaEncodeFn {
    void* p = nullptr;
    cudaDriverEntryPointQueryResult q{};
#if CUDART_VERSION >= 12050
    cudaError_t e = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
#else
    cudaError_t e = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
#endif
    if (e != cudaSuccess || q != cudaDriverEntryPointSuccess || !p) {
      cudaGetLastError();
      return nullptr;
    }
    return reinterpret_cast<lf_tu::TmaEncodeFn>(p);
  }();
  return fn;
}

static bool encodeMap3p(CUtensorMap* m, CUtensorMapDataType t, const void* ptr,
                        std::array<uint64_t, 3> dims, std::array<uint64_t, 2> strides,
                        std::array<uint32_t, 3> box, CUtensorMapSwizzle sw,
                        CUtensorMapL2promotion l2 = CU_TENSOR_MAP_L2_PROMOTION_NONE) {
  lf_tu::TmaEncodeFn enc = getTmaEncoder();
  if (!enc || !ptr) return false;
  const cuuint32_t es[3] = {1, 1, 1};
  CUresult r = enc(m, t, 3, const_cast<void*>(ptr), dims.data(), strides.data(), box.data(), es,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS;
}

// ============================================================================
// 16-bit single-pass shared-weight dual triangle output + 512-wide transition
// ============================================================================
#if LF_CHAI_SHARED_TRIOUT
struct ChaiDualTrans16Params {
  CUtensorMap tm_x1, tm_x2, tm_z, tm_x1_p, tm_x2_p, tm_z_p, tm_w, tm_tw1, tm_tw2, tm_o, tm_o_p;
  const float *gi, *bi, *go, *bo, *gtr, *btr;
  unsigned* pvOvf;
  int nr, nc, full_j, full_tiles, num_tiles, pack;
  float eps;
};
constexpr size_t DT16_SMEM = 65536 + 65536 + 98304 + 256;
static_assert(DT16_SMEM <= 232448, "chaiTriOutDualTrans90F16K shared memory");

template <bool HAS_PACK>
__global__ void __launch_bounds__(NTHR, 1)
chaiTriOutDualTrans90F16K(const __grid_constant__ ChaiDualTrans16Params p) {
#if LF_TRI90
  constexpr int NHC = TIK / BH, SX_WG = 64 * CZ * 2, SX_BOX = 8192;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;               // 64 KB: src+d_shared -> dst (TMA store)
  uint8_t* sZ = sX + 65536;         // 64 KB: bf16 src -> in-place f16 LN_tr(src)
  uint8_t* sW = sZ + 65536;         // 96 KB: prod1/prod2[0..64K] <-> 3x32 KB W ring (triOut & trans512)
  uint64_t* bars = reinterpret_cast<uint64_t*>(sW + 98304);
  uint64_t *zFull = bars, *zEmpty = bars + 1;
  uint64_t *xFull = bars + 2, *xFree = bars + 3, *p1Start = bars + 4;
  uint64_t *p1Full = bars + 5, *p1Empty = bars + 8;
  uint64_t *wFull = bars + 11, *wEmpty = bars + 14;
  uint64_t *xProd1Done = bars + 17;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  if (tid == 0) {
    mbar_init(zFull, 1); mbar_init(zEmpty, 4 * NCWG);
    mbar_init(xFull, 1); mbar_init(xFree, 1); mbar_init(p1Start, 4 * NCWG);
    mbar_init(xProd1Done, 4 * NCWG);
    for (int s = 0; s < 3; ++s) {
      mbar_init(p1Full + s, 1); mbar_init(p1Empty + s, 4 * NCWG);
      mbar_init(wFull + s, 1);  mbar_init(wEmpty + s, 4 * NCWG);
    }
    fence_barrier_init();
    prefetch_map(&p.tm_x1); prefetch_map(&p.tm_x2); prefetch_map(&p.tm_z); prefetch_map(&p.tm_o);
    prefetch_map(&p.tm_w); prefetch_map(&p.tm_tw1); prefetch_map(&p.tm_tw2);
    if constexpr (HAS_PACK) {
      prefetch_map(&p.tm_x1_p); prefetch_map(&p.tm_x2_p); prefetch_map(&p.tm_z_p); prefetch_map(&p.tm_o_p);
    }
  }
  __syncthreads();
  auto decodeTile = [&](int tile, int& i0, int& j0, bool& packed) {
    if constexpr (HAS_PACK) {
      if (tile < p.full_tiles) {
        packed = false; i0 = (tile / p.full_j) * BI; j0 = (tile % p.full_j) * BJ;
      } else {
        packed = true; i0 = (tile - p.full_tiles) * (2 * p.pack); j0 = p.full_j * BJ;
      }
    } else {
      packed = false; i0 = (tile / p.full_j) * BI; j0 = (tile % p.full_j) * BJ;
    }
  };
  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        int i0, j0; bool packed; decodeTile((int)blockIdx.x + it * (int)gridDim.x, i0, j0, packed);
        if (it > 0) mbar_wait(zEmpty, (it - 1) & 1);
        mbar_expect(zFull, 4 * CHUNK_BYTES);
        if (!packed) {
          for (int kc = 0; kc < 4; ++kc) tma_load_3d(sZ + kc * CHUNK_BYTES, &p.tm_z, zFull, 64 * kc, j0, i0);
        } else {
          if constexpr (HAS_PACK) {
            for (int kc = 0; kc < 4; ++kc) {
              for (int c = 0; c < NCWG; ++c) {
                tma_load_3d(sZ + kc * CHUNK_BYTES + c * 8192, &p.tm_z_p, zFull, 64 * kc, j0, i0 + c * p.pack);
              }
            }
          }
        }
      }
    } else if (warp == 2 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        int i0, j0; bool packed; decodeTile((int)blockIdx.x + it * (int)gridDim.x, i0, j0, packed);
        if (it > 0) mbar_wait(xFree, (it - 1) & 1);
        mbar_expect(xFull, 2 * SX_WG);
        if (!packed) {
          for (int c = 0; c < NCWG; ++c) {
            for (int cb = 0; cb < 4; ++cb) {
              tma_load_3d(sW + c * SX_WG + cb * SX_BOX, &p.tm_x1, xFull, j0, i0 + c, 64 * cb);
            }
          }
        } else {
          if constexpr (HAS_PACK) {
            for (int c = 0; c < NCWG; ++c) {
              for (int cb = 0; cb < 4; ++cb) {
                tma_load_3d(sW + c * SX_WG + cb * SX_BOX, &p.tm_x1_p, xFull, j0, i0 + c * p.pack, 64 * cb);
              }
            }
          }
        }
        mbar_wait(xProd1Done, it & 1);
        mbar_expect(xFull, 2 * SX_WG);
        if (!packed) {
          for (int c = 0; c < NCWG; ++c) {
            for (int cb = 0; cb < 4; ++cb) {
              tma_load_3d(sW + c * SX_WG + cb * SX_BOX, &p.tm_x2, xFull, j0, i0 + c, 64 * cb);
            }
          }
        } else {
          if constexpr (HAS_PACK) {
            for (int c = 0; c < NCWG; ++c) {
              for (int cb = 0; cb < 4; ++cb) {
                tma_load_3d(sW + c * SX_WG + cb * SX_BOX, &p.tm_x2_p, xFull, j0, i0 + c * p.pack, 64 * cb);
              }
            }
          }
        }
      }
    } else if (warp == 1 && lane == 0) {
      uint32_t p1c = 0;
      for (int it = 0; it < nIter; ++it) {
        mbar_wait(p1Start, it & 1);
        for (uint32_t k = 0; k < 8u; ++k, ++p1c) {
          const uint32_t s = p1c % 3u, u = p1c / 3u;
          if (k >= 3u) mbar_wait(p1Empty + s, (u - 1u) & 1u);
          const int b4 = (int)(k >> 1), isP = (int)(k & 1u);
          uint8_t* dst = sW + s * 32768u;
          mbar_expect(p1Full + s, 32768);
#pragma unroll
          for (int kc = 0; kc < 4; ++kc) tma_load_3d(dst + kc * 8192, &p.tm_w, p1Full + s, 64 * kc, isP * CZ + 64 * b4, 0);
        }
        const uint32_t e5 = p1c - 3u, e6 = p1c - 2u, e7 = p1c - 1u;
        const uint32_t es5 = e5 % 3u, es6 = e6 % 3u;
        const uint32_t eu5 = (e5 / 3u) & 1u, eu6 = (e6 / 3u) & 1u, eu7 = (e7 / 3u) & 1u;
        const uint32_t ep0 = (es5 == 0u) ? eu5 : ((es6 == 0u) ? eu6 : eu7);
        const uint32_t ep1 = (es5 == 1u) ? eu5 : ((es6 == 1u) ? eu6 : eu7);
        const uint32_t ep2 = (es5 == 2u) ? eu5 : ((es6 == 2u) ? eu6 : eu7);
        for (int j = 0; j < NHC; ++j) {
          if (j == 0) mbar_wait(p1Empty + 0, ep0); else mbar_wait(wEmpty + 0, (j - 1) & 1);
          mbar_expect(wFull + 0, 32768);
#pragma unroll
          for (int kc = 0; kc < 4; ++kc) tma_load_3d(sW + kc * 8192, &p.tm_tw1, wFull + 0, 64 * kc, 64 * j, 0);
          if (j == 0) mbar_wait(p1Empty + 1, ep1); else mbar_wait(wEmpty + 1, (j - 1) & 1);
          mbar_expect(wFull + 1, 32768);
#pragma unroll
          for (int kc = 0; kc < 4; ++kc) tma_load_3d(sW + 32768 + kc * 8192, &p.tm_tw1, wFull + 1, 64 * kc, TIK + 64 * j, 0);
          if (j == 0) mbar_wait(p1Empty + 2, ep2); else mbar_wait(wEmpty + 2, (j - 1) & 1);
          mbar_expect(wFull + 2, 32768);
          tma_load_3d(sW + 65536, &p.tm_tw2, wFull + 2, 64 * j, 0, 0);
        }
        mbar_wait(wEmpty + 0, 1);
        mbar_wait(wEmpty + 1, 1);
        mbar_wait(wEmpty + 2, 1);
        if (it + 1 < nIter) mbar_arrive(xFree);
      }
    }
    __syncwarp();
    return;
  }
  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, m = lane >> 3, r8 = lane & 7, rho0 = 64 * cw + 16 * wiw, bar = 1 + cw;
  const int tidWg = (wiw << 5) | lane;
  const bool elect = (wiw == 0 && lane == 0);
  const uint32_t sX_u = smem_u32(sX), sZ_u = sX_u + 65536u, sW_u = sX_u + 131072u;
  const uint64_t dxa = smem_desc(sZ_u + (uint32_t)(cw * 8192));
  uint32_t p1c = 0;

  for (int t = 0; t < nIter; ++t) {
    const int tile = (int)blockIdx.x + t * (int)gridDim.x;
    const bool packed = HAS_PACK && (tile >= p.full_tiles);
    // ---- Phase 1 (single pass): stage LN_c(prod1) + LN_c(prod2) in disjoint cw slice of sX to prevent LN CSE spills
    {
      if (t > 0 && elect) tma_wait_read0();
      named_bar_sync(bar, 128);
#pragma unroll 1
      for (int ph = 0; ph < 2; ++ph) {
        uint32_t fxTmp[KS][4];
        mbar_wait(xFull, ph);
        if (!packed) {
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            const int ch = 16 * ks + 8 * (m >> 1) + r8; const uint32_t col = (2 * wiw + (m & 1)) * 16u;
            ldsm_x4_t(fxTmp[ks], sW_u + (uint32_t)(cw * SX_WG) + (uint32_t)(ch >> 6) * 8192u + swz128(ch & 63, col));
          }
        } else {
          if constexpr (HAS_PACK) {
#pragma unroll
            for (int ks = 0; ks < KS; ++ks) {
              const int ch = 16 * ks + 8 * (m >> 1) + r8; const uint32_t col = (2 * wiw + (m & 1)) * 16u;
              ldsm_x4_t(fxTmp[ks], sW_u + (uint32_t)(cw * SX_WG) + (uint32_t)(ch >> 6) * 8192u + (uint32_t)(ch & 63) * 128u + col);
            }
          }
        }
        fence_proxy_async(); __syncwarp(); if (lane == 0) mbar_arrive(ph ? p1Start : xProd1Done);
        ln_regs_ldg(fxTmp, p.go, p.bo, lane, p.eps);
        if (ph == 0) {
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            sts128(sX_u + fxSlotOff16(cw, tidWg, ks), make_uint4(fxTmp[ks][0], fxTmp[ks][1], fxTmp[ks][2], fxTmp[ks][3]));
          }
        } else {
          uint32_t ovfA = 0u, ovfB = 0u;
#pragma unroll
          for (int ks = 0; ks < KS; ++ks) {
            const uint32_t a = sX_u + fxSlotOff16(cw, tidWg, ks);
            const uint4 u = lds128(a);
            const uint32_t s0 = add_h2(u.x, fxTmp[ks][0]);
            const uint32_t s1 = add_h2(u.y, fxTmp[ks][1]);
            const uint32_t s2 = add_h2(u.z, fxTmp[ks][2]);
            const uint32_t s3 = add_h2(u.w, fxTmp[ks][3]);
            ovfA |= h2_nonfinite(s0) | h2_nonfinite(s2);
            ovfB |= h2_nonfinite(s1) | h2_nonfinite(s3);
            sts128(a, make_uint4(s0, s1, s2, s3));
          }
          int i0_, j0_; bool pk_; decodeTile(tile, i0_, j0_, pk_);
          const int rA = 16 * wiw + (lane >> 2), rB = rA + 8;
          bool vA, vB;
          if (!pk_) {
            vA = (i0_ + cw < p.nr) && (j0_ + rA < p.nc);
            vB = (i0_ + cw < p.nr) && (j0_ + rB < p.nc);
          } else {
            const int col = 64 / p.pack;
            vA = (i0_ + cw * p.pack + rA / col < p.nr) && (j0_ + (rA % col) < p.nc);
            vB = (i0_ + cw * p.pack + rB / col < p.nr) && (j0_ + (rB % col) < p.nc);
          }
          if (__any_sync(0xffffffffu, (vA && ovfA != 0u) || (vB && ovfB != 0u))) {
            if (lane == 0 && p.pvOvf) atomicOr(p.pvOvf, 1u);
          }
        }
      }
      mbar_wait(zFull, t & 1);
      uint32_t fz[KS][4];
      ln_frag_ldg(fz, sZ_u, rho0, p.gi, p.bi, lane, p.eps);
      uint32_t fx[KS][4];
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) {
        const uint4 u = lds128(sX_u + fxSlotOff16(cw, tidWg, ks));
        fx[ks][0] = u.x; fx[ks][1] = u.y; fx[ks][2] = u.z; fx[ks][3] = u.w;
      }
      named_bar_sync(bar, 128);
#pragma unroll 1
      for (int b = 0; b < 4; ++b) {
        float ag[32], ap[32];
        const int sg = (int)(p1c % 3u); const uint32_t ug = p1c / 3u; ++p1c;
        mbar_wait(p1Full + sg, ug & 1u);
        wgmma_fence(); chain64<0, KS>(ag, fz, smem_desc(sW_u + (uint32_t)sg * 32768u)); wgmma_commit();
        const int sp = (int)(p1c % 3u); const uint32_t up = p1c / 3u; ++p1c;
        mbar_wait(p1Full + sp, up & 1u);
        wgmma_fence(); chain64<0, KS>(ap, fx, smem_desc(sW_u + (uint32_t)sp * 32768u)); wgmma_commit();
        wgmma_wait1(); fence_regs(ag);
        __syncwarp(); if (lane == 0) mbar_arrive(p1Empty + sg);
#pragma unroll
        for (int e = 0; e < 32; ++e) ag[e] = fmaf(0.5f, tanhf_(ag[e] * 0.5f), 0.5f);
        wgmma_wait0(); fence_regs(ap);
        __syncwarp(); if (lane == 0) mbar_arrive(p1Empty + sp);
        const uint32_t row = (uint32_t)(rho0 + r8 + 8 * (m & 1));
        const uint32_t rbase = sZ_u + (uint32_t)b * CHUNK_BYTES;
        const uint32_t wbase = sX_u + (uint32_t)b * CHUNK_BYTES;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          uint32_t r[4];
          const uint32_t sw = swz128(row, (uint32_t)(32 * h + 16 * (m >> 1)));
          dt_ldsm_x4(r, rbase + sw);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int u = 8 * h + 2 * j;
            r[j] = pack_bf16(bflo(r[j]) + ap[u] * ag[u], bfhi(r[j]) + ap[u + 1] * ag[u + 1]);
          }
          stsm_x4(wbase + sw, r[0], r[1], r[2], r[3]);
        }
      }
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) { fence_regs(fz[ks]); fence_regs(fx[ks]); }
    }
    named_bar_sync(bar, 128);

    // ---- Phase 2a: 16-lane half-warp LayerNorm(sZ) in-place -> f16 sZ
    {
      constexpr int LANES = 16, ROWS = 2, CHANNELS = 16;
      int lane_tr = lane;
      asm volatile("" : "+r"(lane_tr));
      float gm[CHANNELS], bt[CHANNELS];
#pragma unroll
      for (int e = 0; e < CHANNELS; ++e) {
        const int c = 8 * (lane_tr % LANES) + (e % 8) + (e / 8) * (8 * LANES);
        gm[e] = __ldg(p.gtr + c); bt[e] = __ldg(p.btr + c);
      }
#pragma unroll
      for (int u4 = 0; u4 < 16; u4 += 4) {
        float v[4][8], s[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int trow = rho0 + u4 + (k % ROWS) * 2 + lane / LANES;
          const int col = (lane % LANES) + (k / ROWS) * LANES;
          const uint4 x = lds128(sZ_u + (uint32_t)(col >> 3) * 16384u + swz128((uint32_t)trow, (uint32_t)((col & 7) * 16)));
          v[k][0] = bflo(x.x); v[k][1] = bfhi(x.x); v[k][2] = bflo(x.y); v[k][3] = bfhi(x.y);
          v[k][4] = bflo(x.z); v[k][5] = bfhi(x.z); v[k][6] = bflo(x.w); v[k][7] = bfhi(x.w);
          s[k] = (v[k][0] + v[k][1]) + (v[k][2] + v[k][3]) + (v[k][4] + v[k][5]) + (v[k][6] + v[k][7]);
        }
        s[0] += s[2]; s[1] += s[3];
#pragma unroll
        for (int o = 8; o; o >>= 1) {
          s[0] += __shfl_xor_sync(0xffffffffu, s[0], o);
          s[1] += __shfl_xor_sync(0xffffffffu, s[1], o);
        }
        float mean[4], ss[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          mean[k] = s[k & 1] * (1.f / CZ);
#pragma unroll
          for (int e = 0; e < 8; ++e) { const float d = v[k][e] - mean[k]; ss[k] = fmaf(d, d, ss[k]); }
        }
        ss[0] += ss[2]; ss[1] += ss[3];
#pragma unroll
        for (int o = 8; o; o >>= 1) {
          ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o);
          ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o);
        }
        float r[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) r[k] = rsqrtf_(ss[k & 1] * (1.f / CZ) + p.eps);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int trow = rho0 + u4 + (k % ROWS) * 2 + lane / LANES;
          const int col = (lane % LANES) + (k / ROWS) * LANES;
          const int off = (k / ROWS) * 8;
          uint4 h;
          h.x = pack_h2(fmaf((v[k][0] - mean[k]) * r[k], gm[off + 0], bt[off + 0]), fmaf((v[k][1] - mean[k]) * r[k], gm[off + 1], bt[off + 1]));
          h.y = pack_h2(fmaf((v[k][2] - mean[k]) * r[k], gm[off + 2], bt[off + 2]), fmaf((v[k][3] - mean[k]) * r[k], gm[off + 3], bt[off + 3]));
          h.z = pack_h2(fmaf((v[k][4] - mean[k]) * r[k], gm[off + 4], bt[off + 4]), fmaf((v[k][5] - mean[k]) * r[k], gm[off + 5], bt[off + 5]));
          h.w = pack_h2(fmaf((v[k][6] - mean[k]) * r[k], gm[off + 6], bt[off + 6]), fmaf((v[k][7] - mean[k]) * r[k], gm[off + 7], bt[off + 7]));
          sts128(sZ_u + (uint32_t)(col >> 3) * 16384u + swz128((uint32_t)trow, (uint32_t)((col & 7) * 16)), h);
        }
      }
    }
    fence_proxy_async();
    named_bar_sync(bar, 128);

    // ---- Phase 2b: 16-bit SwiGLU W1a/W1b/W2 on 3-slot 96 KB sW ring -> in-place sX += out -> TMA store
    {
      float out[128];
      auto step = [&](int j, bool first) {
        float a[32], b[32];
        mbar_wait(wFull + 0, j & 1);
        wgmma_fence(); chainSS0(a, dxa, smem_desc(sW_u)); wgmma_commit();
        if (!first) {
          wgmma_wait1();
          __syncwarp(); if (lane == 0) mbar_arrive(wEmpty + 2);
        }
        mbar_wait(wFull + 1, j & 1);
        wgmma_fence(); chainSS0(b, dxa, smem_desc(sW_u + 32768u)); wgmma_commit();
        wgmma_wait1(); fence_regs(a);
        __syncwarp(); if (lane == 0) mbar_arrive(wEmpty + 0);
#pragma unroll
        for (int e = 0; e < 32; ++e) a[e] = silu(a[e]);
        wgmma_wait0(); fence_regs(b);
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(wEmpty + 1);
          if (j == NHC - 1) mbar_arrive(zEmpty);
        }
        uint32_t hf[4][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int c0 = 2 * s, c1 = 2 * s + 1;
          hf[s][0] = pack_h2(a[4 * c0 + 0] * b[4 * c0 + 0], a[4 * c0 + 1] * b[4 * c0 + 1]);
          hf[s][1] = pack_h2(a[4 * c0 + 2] * b[4 * c0 + 2], a[4 * c0 + 3] * b[4 * c0 + 3]);
          hf[s][2] = pack_h2(a[4 * c1 + 0] * b[4 * c1 + 0], a[4 * c1 + 1] * b[4 * c1 + 1]);
          hf[s][3] = pack_h2(a[4 * c1 + 2] * b[4 * c1 + 2], a[4 * c1 + 3] * b[4 * c1 + 3]);
        }
        mbar_wait(wFull + 2, j & 1);
        wgmma_fence();
        {
          const uint64_t d3 = smem_desc(sW_u + 65536u);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          if (first) { mma256r_sd<0, 0>(out, hf[0], lo, hi); } else { mma256r_sd<0, 1>(out, hf[0], lo, hi); }
          mma256r<32>(out, hf[1], lo, hi);
          mma256r<64>(out, hf[2], lo, hi);
          mma256r<96>(out, hf[3], lo, hi);
        }
        wgmma_commit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fence_regs(hf[s]);
      };
      step(0, true);
#pragma unroll 1
      for (int j = 1; j < NHC; ++j) step(j, false);
      wgmma_wait0(); fence_regs(out);
      __syncwarp(); if (lane == 0) mbar_arrive(wEmpty + 2);
      const uint32_t row = (uint32_t)(rho0 + r8 + 8 * (m & 1));
#pragma unroll
      for (int h = 0; h < 16; ++h) {
        const uint32_t col = (uint32_t)(16 * (h & 3) + 8 * (m >> 1));
        const uint32_t off = (uint32_t)(h >> 2) * CHUNK_BYTES + swz128(row, 2u * col);
        uint32_t r[4];
        dt_ldsm_x4(r, sX_u + off);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          r[j] = pack_bf16(bflo(r[j]) + out[8 * h + 2 * j], bfhi(r[j]) + out[8 * h + 2 * j + 1]);
        }
        stsm_x4(sX_u + off, r[0], r[1], r[2], r[3]);
      }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (elect) {
        int i0, j0; bool pk; decodeTile(tile, i0, j0, pk);
        if (!pk) {
#pragma unroll
          for (int sl = 0; sl < 4; ++sl) { tma_store_3d(&p.tm_o, sX + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + cw); }
        } else {
          if constexpr (HAS_PACK) {
#pragma unroll
            for (int sl = 0; sl < 4; ++sl) { tma_store_3d(&p.tm_o_p, sX + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + cw * p.pack); }
          }
        }
        tma_commit();
      }
    }
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}

static bool ensureSmemReady16(cudaStream_t s) {
  static std::mutex mu;
  static std::set<int> ready;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
  {
    std::lock_guard<std::mutex> lk(mu);
    if (ready.count(dev)) return true;
  }
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
    cudaGetLastError();
    return false;
  }
  std::lock_guard<std::mutex> lk(mu);
  if (ready.count(dev)) return true;
  if (cudaFuncSetAttribute(chaiTriOutDualTrans90F16K<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)DT16_SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(chaiTriOutDualTrans90F16K<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int)DT16_SMEM) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  ready.insert(dev);
  return true;
}

bool launch16(const __nv_bfloat16* prod1, const __nv_bfloat16* prod2, float* pair, float* output,
              const half* wp, const half* tw1, const half* tw2,
              const float* gi, const float* bi, const float* go, const float* bo,
              const float* gtr, const float* btr, unsigned* pvOvf,
              uint64_t nr, uint64_t nc, uint64_t pr, uint64_t pc, int sms, cudaStream_t s) {
  if (!prod1 || !prod2 || !pair || !output || !wp || !tw1 || !tw2 || !gi || !bi || !go || !bo || !gtr || !btr || !pvOvf || sms <= 0)
    return false;
  if (!ensureSmemReady16(s)) return false;
  const int tiles_j = (int)((nc + BJ - 1) / BJ);
  const int rem = (int)nc & 63, full_j_cand = (int)nc / BJ;
  int pack = 1;
  if (rem >= 1 && rem <= 16 && (int)pc >= full_j_cand * BJ + 16 && (int)pr >= ((int)nr + 7) / 8 * 8) pack = 4;
  else if (rem >= 17 && rem <= 32 && (int)pc >= full_j_cand * BJ + 32 && (int)pr >= ((int)nr + 3) / 4 * 4) pack = 2;
  const int full_j = (pack > 1) ? full_j_cand : tiles_j;
  const int full_tiles = (int)((nr + BI - 1) / BI) * full_j;
  const int edge_tiles = (pack > 1) ? (int)((nr + 2 * pack - 1) / (2 * pack)) : 0;
  ChaiDualTrans16Params p{};
  if (!encodeMap3p(&p.tm_x1, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod1, {pc, pr, (uint64_t)CZ}, {pc * 2, pc * pr * 2}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B)) return false;
  if (!encodeMap3p(&p.tm_x2, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod2, {pc, pr, (uint64_t)CZ}, {pc * 2, pc * pr * 2}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B)) return false;
  if (!encodeMap3p(&p.tm_z,  CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, nc, nr}, {(uint64_t)CZ * 2, nc * CZ * 2}, {64, BJ, BI},
                   CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
  if (!encodeMap3p(&p.tm_o,  CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, output, {(uint64_t)CZ, nc, nr}, {(uint64_t)CZ * 2, nc * CZ * 2}, {64, BJ, 1}, CU_TENSOR_MAP_SWIZZLE_128B)) return false;
  if (pack > 1) {
    const uint32_t col = (uint32_t)(64 / pack);
    if (!encodeMap3p(&p.tm_x1_p, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod1, {pc, pr, (uint64_t)CZ}, {pc * 2, pc * pr * 2}, {col, (uint32_t)pack, 64}, CU_TENSOR_MAP_SWIZZLE_NONE)) return false;
    if (!encodeMap3p(&p.tm_x2_p, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod2, {pc, pr, (uint64_t)CZ}, {pc * 2, pc * pr * 2}, {col, (uint32_t)pack, 64}, CU_TENSOR_MAP_SWIZZLE_NONE)) return false;
    if (!encodeMap3p(&p.tm_z_p,  CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, nc, nr}, {(uint64_t)CZ * 2, nc * CZ * 2}, {64, col, (uint32_t)pack},
                     CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
    if (!encodeMap3p(&p.tm_o_p,  CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, output, {(uint64_t)CZ, nc, nr}, {(uint64_t)CZ * 2, nc * CZ * 2}, {64, col, (uint32_t)pack}, CU_TENSOR_MAP_SWIZZLE_128B)) return false;
  }
  if (!encodeMap3p(&p.tm_w,   CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wp, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * CZ * CZ * 2}, {64, 64, 1},
                   CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
  if (!encodeMap3p(&p.tm_tw1, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tw1, {(uint64_t)CZ, (uint64_t)2 * TIK, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * TIK * CZ * 2}, {64, 64, 1},
                   CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
  if (!encodeMap3p(&p.tm_tw2, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, tw2, {(uint64_t)TIK, (uint64_t)CZ, 1}, {(uint64_t)TIK * 2, (uint64_t)CZ * TIK * 2}, {64, 256, 1},
                   CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
  p.gi = gi; p.bi = bi; p.go = go; p.bo = bo; p.gtr = gtr; p.btr = btr; p.pvOvf = pvOvf;
  p.nr = (int)nr; p.nc = (int)nc; p.full_j = full_j; p.full_tiles = full_tiles; p.num_tiles = full_tiles + edge_tiles; p.pack = pack;
  p.eps = 1e-5f;
  const unsigned gridSz = (unsigned)std::min(p.num_tiles, sms);
  if (pack > 1) chaiTriOutDualTrans90F16K<true><<<gridSz, NTHR, DT16_SMEM, s>>>(p);
  else          chaiTriOutDualTrans90F16K<false><<<gridSz, NTHR, DT16_SMEM, s>>>(p);
  return cudaGetLastError() == cudaSuccess;
}
#endif

// ============================================================================
// 8-bit (outputMode == 1) single-pass shared-weight dual triangle output + 512-wide transition
// ============================================================================
#if LF_CHAI_SHARED_TRIOUT8
struct ChaiDualTransParams {
  CUtensorMap tm_x1, tm_x2, tm_z, tm_x1_p, tm_x2_p, tm_z_p, tm_w, tm_w8, tm_tw1, tm_tw2, tm_o, tm_o_p;
  const float *gi, *bi, *go, *bo, *gtr, *btr;
  unsigned* pvOvf;
  int nr, nc, full_j, full_tiles, num_tiles, pack;
  float invG, invTr1, invTr2, eps;
};
constexpr size_t DT_LN_OFF = 65536 + 65536 + 32768 + 49152;
constexpr size_t DT_BARS_OFF = DT_LN_OFF + 6 * CZ * 4;     // 219,136 B
constexpr size_t DT_SFX_OFF = DT_BARS_OFF + 256u;          // 219,392 B (256B-aligned)
constexpr size_t DT_SMEM = DT_SFX_OFF + 12288u;            // 231,680 B <= 232,448 B (stages ks=12..14)
static_assert(DT_SMEM <= 232448u, "chaiTriOutDualTrans90K shared memory");

#if LF_TRI90
T90_DEVI void decodeTile8(int tile, int full_tiles, int full_j, int pack, int& i0, int& j0, bool& packed) {
  if (tile < full_tiles) {
    packed = false; i0 = (tile / full_j) * BI; j0 = (tile % full_j) * BJ;
  } else {
    packed = true; i0 = (tile - full_tiles) * (2 * pack); j0 = full_j * BJ;
  }
}
T90_DEVI uint32_t twAddr8(int s, uint32_t sZ_u, uint32_t sW_u) {
  return s == 0 ? sZ_u : (s == 1 ? sZ_u + 32768u : sW_u);
}
#endif

__global__ void __launch_bounds__(NTHR, 1)
chaiTriOutDualTrans90K(const __grid_constant__ ChaiDualTransParams p) {
#if LF_TRI90
  constexpr int WG_BYTES = 8192, PAIR_BYTES = 24576, SX_WG = 64 * CZ * 2, SX_BOX = 8192;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;               // 64 KB: prod1 -> prod2 -> src+d_shared -> dst
  uint8_t* sZ = sX + 65536;         // 64 KB: src -> trans W slots 0,1
  uint8_t* sTrX = sZ + 65536;       // 32 KB: LN_tr(src) e4m3
  uint8_t* sW = sTrX + 32768;       // 48 KB: fx[0..11] staging <-> 2x24KB (triOut) / trans W slot 2
  float* sGi = reinterpret_cast<float*>(smem + DT_LN_OFF);
  float *sBi = sGi + CZ, *sGo = sBi + CZ, *sBo = sGo + CZ;
  float *sGtr = sBo + CZ, *sBtr = sGtr + CZ;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + DT_BARS_OFF);
  uint64_t *xFull = bars, *xProd1Done = bars + 1, *xEmpty = bars + 2;
  uint64_t *zFull = bars + 3, *zEmpty = bars + 4, *szFree = bars + 5;
  uint64_t *wFull = bars + 6, *wEmpty = bars + 8;
  uint64_t *twFull = bars + 10, *twEmpty = bars + 13;
  uint64_t *p1Start = bars + 16;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = tid; i < CZ; i += NTHR) {
    sGi[i] = p.gi[i]; sBi[i] = p.bi[i]; sGo[i] = p.go[i]; sBo[i] = p.bo[i];
    sGtr[i] = p.gtr[i]; sBtr[i] = p.btr[i];
  }
  if (tid == 0) {
    mbar_init(xFull, 1); mbar_init(xProd1Done, 4 * NCWG); mbar_init(xEmpty, 4 * NCWG);
    mbar_init(zFull, 1); mbar_init(zEmpty, 4 * NCWG); mbar_init(szFree, 1);
    mbar_init(p1Start, 4 * NCWG);
    for (int s = 0; s < 2; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4 * NCWG); }
    for (int s = 0; s < 3; ++s) { mbar_init(twFull + s, 1); mbar_init(twEmpty + s, 4 * NCWG); }
    fence_barrier_init();
    prefetch_map(&p.tm_x1); prefetch_map(&p.tm_x2); prefetch_map(&p.tm_z); prefetch_map(&p.tm_o);
    prefetch_map(&p.tm_w); prefetch_map(&p.tm_w8); prefetch_map(&p.tm_tw1); prefetch_map(&p.tm_tw2);
    if (p.pack > 1) {
      prefetch_map(&p.tm_x1_p); prefetch_map(&p.tm_x2_p); prefetch_map(&p.tm_z_p); prefetch_map(&p.tm_o_p);
    }
  }
  __syncthreads();
  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 2 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        int i0, j0; bool packed; decodeTile8((int)blockIdx.x + it * (int)gridDim.x, p.full_tiles, p.full_j, p.pack, i0, j0, packed);
        const int rowStep = packed ? p.pack : 1;
#pragma unroll 1
        for (int ph = 0; ph < 2; ++ph) {
          if (ph == 0) {
            if (it > 0) mbar_wait(xEmpty, (it - 1) & 1);
          } else {
            mbar_wait(xProd1Done, it & 1);
          }
          mbar_expect(xFull, 2 * SX_WG);
          const CUtensorMap* mx = packed ? (ph ? &p.tm_x2_p : &p.tm_x1_p) : (ph ? &p.tm_x2 : &p.tm_x1);
          const uint64_t polFirst = dt_evict_first();
#pragma unroll 1
          for (int c = 0; c < NCWG; ++c) {
#pragma unroll 1
            for (int cb = 0; cb < 4; ++cb) {
              dt_tma_load_3d(sX + c * SX_WG + cb * SX_BOX, mx, xFull, j0, i0 + c * rowStep, 64 * cb, polFirst);
            }
          }
        }
      }
    } else if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        int i0, j0; bool packed; decodeTile8((int)blockIdx.x + it * (int)gridDim.x, p.full_tiles, p.full_j, p.pack, i0, j0, packed);
        if (it > 0) mbar_wait(szFree, (it - 1) & 1);
        mbar_expect(zFull, 4 * CHUNK_BYTES);
        if (!packed) {
#pragma unroll 1
          for (int kc = 0; kc < 4; ++kc) tma_load_3d(sZ + kc * CHUNK_BYTES, &p.tm_z, zFull, 64 * kc, j0, i0);
        } else {
#pragma unroll 1
          for (int kc = 0; kc < 4; ++kc) {
#pragma unroll 1
            for (int c = 0; c < NCWG; ++c) {
              tma_load_3d(sZ + kc * CHUNK_BYTES + c * 8192, &p.tm_z_p, zFull, 64 * kc, j0, i0 + c * p.pack);
            }
          }
        }
      }
    } else if (warp == 1 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        if (it > 0) mbar_wait(twEmpty + 2, (it - 1) & 1);
        mbar_wait(p1Start, it & 1);
#pragma unroll 1
        for (int b = 0; b < 8; ++b) {
          const int s = b & 1, u = b >> 1;
          if (u > 0) mbar_wait(wEmpty + s, (u - 1) & 1);
          uint8_t* dst = sW + s * PAIR_BYTES;
          mbar_expect(wFull + s, PAIR_BYTES);
          const uint64_t polLast = dt_evict_last();
#pragma unroll 1
          for (int kc = 0; kc < 2; ++kc) dt_tma_load_3d(dst + kc * 4096, &p.tm_w8, wFull + s, 128 * kc, 32 * b, 0, polLast);
#pragma unroll 1
          for (int kc = 0; kc < 4; ++kc) dt_tma_load_3d(dst + WG_BYTES + kc * 4096, &p.tm_w, wFull + s, 64 * kc, CZ + 32 * b, 0, polLast);
        }
        mbar_wait(zEmpty, it & 1);
#pragma unroll 1
        for (int w = 0; w < 16; ++w) {
          const int s = w % 3, q3 = w / 3;
          if (w == 2) {
            mbar_wait(wEmpty + 0, 1); mbar_wait(wEmpty + 1, 1);
          } else if (w >= 3) {
            mbar_wait(twEmpty + s, ((s ? it : 0) + q3 - 1) & 1);
          }
          const int j = w >> 1, h = w & 1;
          uint8_t* dst = (s == 0) ? sZ : ((s == 1) ? sZ + 32768 : sW);
          const uint64_t polLast = dt_evict_last();
          if (h == 0) {
            mbar_expect(twFull + s, 32768);
            dt_tma_load_3d(dst, &p.tm_tw1, twFull + s, 0, 128 * j, 0, polLast);
            dt_tma_load_3d(dst + 16384, &p.tm_tw1, twFull + s, 128, 128 * j, 0, polLast);
          } else {
            mbar_expect(twFull + s, 16384);
            dt_tma_load_3d(dst, &p.tm_tw2, twFull + s, BH * j, 0, 0, polLast);
          }
        }
        mbar_wait(twEmpty + 1, it & 1);
        mbar_wait(twEmpty + 0, 1);
        mbar_arrive(szFree);
      }
    }
    __syncwarp();
    return;
  }
  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, m = lane >> 3, r8 = lane & 7, rho0 = 64 * cw + 16 * wiw;
  const bool elect = (wiw == 0 && lane == 0);
  const uint32_t sX_u = smem_u32(sX), sZ_u = smem_u32(sZ), sTrX_u = smem_u32(sTrX), sW_u = smem_u32(sW);
  const uint32_t xb1 = sX_u + (uint32_t)(cw * SX_WG);
  const uint64_t dxa = smem_desc(sTrX_u + (uint32_t)(cw * 8192));
  const float hinv = 0.5f * p.invTr1, hsi = 2.f * p.invTr1 * p.invTr1;

  for (int t = 0; t < nIter; ++t) {
    int i0, j0; bool packed; decodeTile8((int)blockIdx.x + t * (int)gridDim.x, p.full_tiles, p.full_j, p.pack, i0, j0, packed);
    mbar_wait(zFull, t & 1);
    // Compute LN_tr(src) from sZ -> sTrX (32 KB e4m3) in 4-row batches (exact match to pair90.cuh)
    {
      float gm[8], bt[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) { gm[e] = sGtr[8 * lane + e]; bt[e] = sBtr[8 * lane + e]; }
#pragma unroll
      for (int u4 = 0; u4 < 16; u4 += 4) {
        float v[4][8], s[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint32_t trow = (uint32_t)(rho0 + u4 + k);
          const uint4 x = lds128(sZ_u + (uint32_t)(lane >> 3) * 16384u + swz128(trow, (uint32_t)((lane & 7) * 16)));
          v[k][0] = bflo(x.x); v[k][1] = bfhi(x.x); v[k][2] = bflo(x.y); v[k][3] = bfhi(x.y);
          v[k][4] = bflo(x.z); v[k][5] = bfhi(x.z); v[k][6] = bflo(x.w); v[k][7] = bfhi(x.w);
          s[k] = (v[k][0] + v[k][1]) + (v[k][2] + v[k][3]) + (v[k][4] + v[k][5]) + (v[k][6] + v[k][7]);
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
#pragma unroll
          for (int k = 0; k < 4; ++k) { s[k] += __shfl_xor_sync(0xffffffffu, s[k], o); }
        }
        float mean[4], ss[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          mean[k] = s[k] * (1.f / CZ);
#pragma unroll
          for (int e = 0; e < 8; ++e) { const float d = v[k][e] - mean[k]; ss[k] = fmaf(d, d, ss[k]); }
        }
#pragma unroll
        for (int o = 16; o; o >>= 1) {
#pragma unroll
          for (int k = 0; k < 4; ++k) { ss[k] += __shfl_xor_sync(0xffffffffu, ss[k], o); }
        }
        float r[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) { r[k] = rsqrtf_(ss[k] * (1.f / CZ) + p.eps); }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint32_t trow = (uint32_t)(rho0 + u4 + k);
          const uint32_t h0 = pack_h2(fmaf((v[k][0] - mean[k]) * r[k], gm[0], bt[0]), fmaf((v[k][1] - mean[k]) * r[k], gm[1], bt[1]));
          const uint32_t h1 = pack_h2(fmaf((v[k][2] - mean[k]) * r[k], gm[2], bt[2]), fmaf((v[k][3] - mean[k]) * r[k], gm[3], bt[3]));
          const uint32_t h2 = pack_h2(fmaf((v[k][4] - mean[k]) * r[k], gm[4], bt[4]), fmaf((v[k][5] - mean[k]) * r[k], gm[5], bt[5]));
          const uint32_t h3 = pack_h2(fmaf((v[k][6] - mean[k]) * r[k], gm[6], bt[6]), fmaf((v[k][7] - mean[k]) * r[k], gm[7], bt[7]));
          const uint32_t lo8 = h2_x16_to_e4m3x2(h0) | (h2_x16_to_e4m3x2(h1) << 16);
          const uint32_t hi8 = h2_x16_to_e4m3x2(h2) | (h2_x16_to_e4m3x2(h3) << 16);
          asm volatile("st.shared.v2.b32 [%0], {%1,%2};\n"
                       :: "r"(sTrX_u + (uint32_t)(lane >> 4) * 16384u + swz128(trow, (uint32_t)(((lane & 15) >> 1) * 16)) + (uint32_t)((lane & 1) * 8)),
                          "r"(lo8), "r"(hi8) : "memory");
        }
      }
    }
    // Phase 1 (single pass): ez = LN_in8(src), fx = LN_c(prod1) + LN_c(prod2) staged via sW (48 KB) + sFxTail (12 KB) + 4 regs
    {
      const float hinvG = 0.5f * p.invG;
      const int tidWg = (wiw << 5) | lane;
      const uint32_t sFxTail_u = sX_u + (uint32_t)DT_SFX_OFF;
      uint32_t ez[KS / 2][4];
      {
        const int row = rho0 + r8 + ((m & 1) ? 8 : 0);
        uint32_t fzTmp[KS][4];
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          dt_ldsm_x4(fzTmp[ks], sZ_u + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((m & 2) ? 8 : 0)) * 2)));
        }
        chai_ln_regs8(ez, fzTmp, sGi, sBi, lane, p.eps);
      }
      if (t > 0) named_bar_sync(5, 256);
      uint32_t fx15[4];
#pragma unroll 1
      for (int ph = 0; ph < 2; ++ph) {
        uint32_t fxTmp[KS][4];
        mbar_wait(xFull, ph);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const int ch = 16 * ks + 8 * (m >> 1) + r8; const uint32_t col = (2 * wiw + (m & 1)) * 16u;
          const uint32_t off = packed ? ((uint32_t)(ch & 63) * 128u + col) : swz128(ch & 63, col);
          ldsm_x4_t(fxTmp[ks], xb1 + (uint32_t)(ch >> 6) * 8192u + off);
        }
        if (ph == 0) {
          fence_proxy_async(); __syncwarp(); if (lane == 0) mbar_arrive(xProd1Done);
        } else {
          named_bar_sync(5, 256);
        }
        chai_ln_regs(fxTmp, sGo, sBo, lane, p.eps);
        if (ph == 0) {
#pragma unroll
          for (int ks = 0; ks < 12; ++ks) {
            sts128(sW_u + (uint32_t)(cw * 24576 + ks * 2048 + tidWg * 16),
                   make_uint4(fxTmp[ks][0], fxTmp[ks][1], fxTmp[ks][2], fxTmp[ks][3]));
          }
#pragma unroll
          for (int ks = 12; ks < 15; ++ks) {
            sts128(sFxTail_u + (uint32_t)(cw * 6144 + (ks - 12) * 2048 + tidWg * 16),
                   make_uint4(fxTmp[ks][0], fxTmp[ks][1], fxTmp[ks][2], fxTmp[ks][3]));
          }
#pragma unroll
          for (int j = 0; j < 4; ++j) fx15[j] = fxTmp[15][j];
        } else {
          uint32_t ovfA = 0u, ovfB = 0u;
#pragma unroll
          for (int ks = 0; ks < 12; ++ks) {
            const uint32_t a = sW_u + (uint32_t)(cw * 24576 + ks * 2048 + tidWg * 16);
            const uint4 u = lds128(a);
            const uint32_t s0 = add_h2(u.x, fxTmp[ks][0]);
            const uint32_t s1 = add_h2(u.y, fxTmp[ks][1]);
            const uint32_t s2 = add_h2(u.z, fxTmp[ks][2]);
            const uint32_t s3 = add_h2(u.w, fxTmp[ks][3]);
            ovfA |= h2_nonfinite(s0) | h2_nonfinite(s2);
            ovfB |= h2_nonfinite(s1) | h2_nonfinite(s3);
            sts128(a, make_uint4(s0, s1, s2, s3));
          }
#pragma unroll
          for (int ks = 12; ks < 15; ++ks) {
            const uint32_t a = sFxTail_u + (uint32_t)(cw * 6144 + (ks - 12) * 2048 + tidWg * 16);
            const uint4 u = lds128(a);
            const uint32_t s0 = add_h2(u.x, fxTmp[ks][0]);
            const uint32_t s1 = add_h2(u.y, fxTmp[ks][1]);
            const uint32_t s2 = add_h2(u.z, fxTmp[ks][2]);
            const uint32_t s3 = add_h2(u.w, fxTmp[ks][3]);
            ovfA |= h2_nonfinite(s0) | h2_nonfinite(s2);
            ovfB |= h2_nonfinite(s1) | h2_nonfinite(s3);
            sts128(a, make_uint4(s0, s1, s2, s3));
          }
          fx15[0] = add_h2(fx15[0], fxTmp[15][0]);
          fx15[1] = add_h2(fx15[1], fxTmp[15][1]);
          fx15[2] = add_h2(fx15[2], fxTmp[15][2]);
          fx15[3] = add_h2(fx15[3], fxTmp[15][3]);
          ovfA |= h2_nonfinite(fx15[0]) | h2_nonfinite(fx15[2]);
          ovfB |= h2_nonfinite(fx15[1]) | h2_nonfinite(fx15[3]);
          const int rA = 16 * wiw + (lane >> 2), rB = rA + 8;
          bool vA, vB;
          if (!packed) {
            vA = (i0 + cw < p.nr) && (j0 + rA < p.nc);
            vB = (i0 + cw < p.nr) && (j0 + rB < p.nc);
          } else {
            const int col = 64 / p.pack;
            vA = (i0 + cw * p.pack + rA / col < p.nr) && (j0 + (rA % col) < p.nc);
            vB = (i0 + cw * p.pack + rB / col < p.nr) && (j0 + (rB % col) < p.nc);
          }
          if (__any_sync(0xffffffffu, (vA && ovfA != 0u) || (vB && ovfB != 0u))) {
            if (lane == 0 && p.pvOvf) atomicOr(p.pvOvf, 1u);
          }
        }
      }
      uint32_t fx[KS][4];
#pragma unroll
      for (int ks = 0; ks < 12; ++ks) {
        const uint4 u = lds128(sW_u + (uint32_t)(cw * 24576 + ks * 2048 + tidWg * 16));
        fx[ks][0] = u.x; fx[ks][1] = u.y; fx[ks][2] = u.z; fx[ks][3] = u.w;
      }
      fence_proxy_async(); __syncwarp(); if (lane == 0) mbar_arrive(p1Start);
#pragma unroll
      for (int ks = 12; ks < 15; ++ks) {
        const uint4 u = lds128(sFxTail_u + (uint32_t)(cw * 6144 + (ks - 12) * 2048 + tidWg * 16));
        fx[ks][0] = u.x; fx[ks][1] = u.y; fx[ks][2] = u.z; fx[ks][3] = u.w;
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) fx[15][j] = fx15[j];
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fence_regs(fx[ks]);
#pragma unroll 1
      for (int b = 0; b < 8; ++b) {
        const int sw = b & 1, u = b >> 1;
        float ag[16], ap[16];
        const uint64_t dwg = smem_desc(sW_u + sw * PAIR_BYTES);
        const uint64_t dwp = smem_desc(sW_u + sw * PAIR_BYTES + WG_BYTES);
        mbar_wait(wFull + sw, u & 1);
        wgmma_fence(); chain32e(ag, ez, dwg); wgmma_commit();
        wgmma_fence(); chain32(ap, fx, dwp); wgmma_commit();
        uint32_t rA[4], rB[4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int col = 32 * b + 16 * h + 8 * (m >> 1), row = rho0 + r8 + 8 * (m & 1);
          uint32_t r4[4];
          dt_ldsm_x4(r4, sZ_u + (uint32_t)(col >> 6) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)((col & 63) * 2)));
          rA[2 * h] = r4[0]; rB[2 * h] = r4[1]; rA[2 * h + 1] = r4[2]; rB[2 * h + 1] = r4[3];
        }
        wgmma_wait1(); fence_regs(ag);
        float activated[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) activated[e] = fmaf(0.5f, tanhf_(ag[e] * hinvG), 0.5f);
        wgmma_wait0(); fence_regs(ap);
        __syncwarp(); if (lane == 0) mbar_arrive(wEmpty + sw);
        storeGated32(sX_u + (uint32_t)(b >> 1) * CHUNK_BYTES + (uint32_t)rho0 * 128u, b, lane, rA, rB, ap, activated);
      }
      fence_proxy_async(); __syncwarp(); if (lane == 0) mbar_arrive(zEmpty);
#pragma unroll
      for (int ks = 0; ks < KS / 2; ++ks) fence_regs(ez[ks]);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fence_regs(fx[ks]);
    }
    // Phase 2: Transition(512) from sTrX with 3-slot ring (sZ+0, sZ+32K, sW+0) + WG ping-pong
    fence_proxy_async();
    named_bar_sync(1 + cw, 128);
    float out[128];
#define CHAI_DT8_STEP(J_VAL, FIRST_LIT)                                                                               \
  do {                                                                                                                \
    const int w1 = 2 * (J_VAL), w2 = w1 + 1;                                                                          \
    const int s1 = w1 % 3, s2 = w2 % 3, sPrev = (w1 + 2) % 3;                                                         \
    const uint64_t dw1 = smem_desc(twAddr8(s1, sZ_u, sW_u));                                                          \
    float ab[64];                                                                                                     \
    if (cw || !(FIRST_LIT)) named_bar_sync(3 + cw, 256);                                                              \
    mbar_wait(twFull + s1, ((s1 ? t : 0) + w1 / 3) & 1);                                                              \
    wgmma_fence(); chainSS128_8(ab, dxa, dw1); wgmma_commit();                                                        \
    if (!cw || (J_VAL) + 1 < TIK / BH) asm volatile("barrier.cta.arrive %0, 256;" :: "r"(4 - cw) : "memory");         \
    wgmma_wait0(); fence_regs(ab);                                                                                    \
    __syncwarp();                                                                                                     \
    if (lane == 0) {                                                                                                  \
      if (!(FIRST_LIT)) mbar_arrive(twEmpty + sPrev);                                                                 \
      mbar_arrive(twEmpty + s1);                                                                                      \
    }                                                                                                                 \
    uint32_t hf[2][4];                                                                                                \
    _Pragma("unroll")                                                                                                 \
    for (int s = 0; s < 2; ++s) {                                                                                     \
      _Pragma("unroll")                                                                                               \
      for (int h = 0; h < 2; ++h) {                                                                                   \
        const int c0 = 4 * s + 2 * h, c1 = c0 + 1;                                                                    \
        const float a00 = ab[4 * c0 + 0], a01 = ab[4 * c0 + 1], a02 = ab[4 * c0 + 2], a03 = ab[4 * c0 + 3];           \
        const float a10 = ab[4 * c1 + 0], a11 = ab[4 * c1 + 1], a12 = ab[4 * c1 + 2], a13 = ab[4 * c1 + 3];           \
        hf[s][2 * h] = cvt_e4m3x2_f32(a00 * fmaf(hsi, tanhf_(a00 * hinv), hsi) * ab[32 + 4 * c0 + 0],                 \
                                      a01 * fmaf(hsi, tanhf_(a01 * hinv), hsi) * ab[32 + 4 * c0 + 1]) |               \
                       (cvt_e4m3x2_f32(a10 * fmaf(hsi, tanhf_(a10 * hinv), hsi) * ab[32 + 4 * c1 + 0],                \
                                       a11 * fmaf(hsi, tanhf_(a11 * hinv), hsi) * ab[32 + 4 * c1 + 1]) << 16);        \
        hf[s][2 * h + 1] = cvt_e4m3x2_f32(a02 * fmaf(hsi, tanhf_(a02 * hinv), hsi) * ab[32 + 4 * c0 + 2],             \
                                          a03 * fmaf(hsi, tanhf_(a03 * hinv), hsi) * ab[32 + 4 * c0 + 3]) |           \
                           (cvt_e4m3x2_f32(a12 * fmaf(hsi, tanhf_(a12 * hinv), hsi) * ab[32 + 4 * c1 + 2],            \
                                           a13 * fmaf(hsi, tanhf_(a13 * hinv), hsi) * ab[32 + 4 * c1 + 3]) << 16);    \
      }                                                                                                               \
    }                                                                                                                 \
    const uint64_t d3 = smem_desc64(twAddr8(s2, sZ_u, sW_u));                                                         \
    const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);                                                      \
    mbar_wait(twFull + s2, ((s2 ? t : 0) + w2 / 3) & 1);                                                              \
    wgmma_fence();                                                                                                    \
    if constexpr (FIRST_LIT) { mma256r8<0, 0>(out, hf[0], lo, hi); } else { mma256r8<0, 1>(out, hf[0], lo, hi); }     \
    mma256r8<32, 1>(out, hf[1], lo, hi);                                                                              \
    wgmma_commit();                                                                                                   \
    _Pragma("unroll")                                                                                                 \
    for (int s = 0; s < 2; ++s) { fence_regs(hf[s]); }                                                                \
  } while (0)
    CHAI_DT8_STEP(0, true);
#pragma unroll 1
    for (int j = 1; j < TIK / BH; ++j) { CHAI_DT8_STEP(j, false); }
#undef CHAI_DT8_STEP
    wgmma_wait0(); fence_regs(out);
    __syncwarp(); if (lane == 0) mbar_arrive(twEmpty + 0);
    const uint32_t row = (uint32_t)(rho0 + r8 + 8 * (m & 1));
#pragma unroll
    for (int h = 0; h < 16; ++h) {
      const uint32_t col = (uint32_t)(16 * (h & 3) + 8 * (m >> 1));
      const uint32_t off = (uint32_t)(h >> 2) * CHUNK_BYTES + swz128(row, 2u * col);
      uint32_t r[4];
      dt_ldsm_x4(r, sX_u + off);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        r[j] = pack_bf16(bflo(r[j]) + out[8 * h + 2 * j] * p.invTr2, bfhi(r[j]) + out[8 * h + 2 * j + 1] * p.invTr2);
      }
      stsm_x4(sX_u + off, r[0], r[1], r[2], r[3]);
    }
    fence_proxy_async();
    named_bar_sync(1 + cw, 128);
    if (elect) {
      if (!packed) {
#pragma unroll
        for (int sl = 0; sl < 4; ++sl) { tma_store_3d(&p.tm_o, sX + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + cw); }
      } else {
#pragma unroll
        for (int sl = 0; sl < 4; ++sl) { tma_store_3d(&p.tm_o_p, sX + sl * 16384 + cw * 8192, 64 * sl, j0, i0 + cw * p.pack); }
      }
      tma_commit();
      tma_wait_read0();
    }
    named_bar_sync(1 + cw, 128);
    if (lane == 0) mbar_arrive(xEmpty);
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}

static bool ensureSmemReady8(cudaStream_t s) {
  static std::mutex mu;
  static std::set<int> ready;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
  {
    std::lock_guard<std::mutex> lk(mu);
    if (ready.count(dev)) return true;
  }
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
    cudaGetLastError();
    return false;
  }
  std::lock_guard<std::mutex> lk(mu);
  if (ready.count(dev)) return true;
  if (cudaFuncSetAttribute(chaiTriOutDualTrans90K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)DT_SMEM) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  ready.insert(dev);
  return true;
}

bool launch8(const __nv_bfloat16* prod1, const __nv_bfloat16* prod2, float* pair, float* output,
             const half* wp, const uint8_t* w8, const uint8_t* tw1e, const uint8_t* tw2e,
             float sg, float trS1, float trS2,
             const float* gi, const float* bi, const float* go, const float* bo,
             const float* gtr, const float* btr, unsigned* pvOvf,
             uint64_t nr, uint64_t nc, uint64_t pr, uint64_t pc, int sms, cudaStream_t s) {
  if (!prod1 || !prod2 || !pair || !output || !wp || !w8 || !tw1e || !tw2e || !gi || !bi || !go || !bo || !gtr || !btr || !pvOvf || sms <= 0)
    return false;
  if (!ensureSmemReady8(s)) return false;
  const int tiles_j = (int)((nc + BJ - 1) / BJ);
  const int rem = (int)nc & 63, full_j_cand = (int)nc / BJ;
  int pack = 1;
  if (rem >= 1 && rem <= 16 && (int)pc >= full_j_cand * BJ + 16 && (int)pr >= ((int)nr + 7) / 8 * 8) pack = 4;
  else if (rem >= 17 && rem <= 32 && (int)pc >= full_j_cand * BJ + 32 && (int)pr >= ((int)nr + 3) / 4 * 4) pack = 2;
  const int full_j = (pack > 1) ? full_j_cand : tiles_j;
  const int full_tiles = (int)((nr + BI - 1) / BI) * full_j;
  const int edge_tiles = (pack > 1) ? (int)((nr + 2 * pack - 1) / (2 * pack)) : 0;
  ChaiDualTransParams p{};
  if (!encodeMap3p(&p.tm_x1, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod1, {pc, pr, (uint64_t)CZ}, {pc * 2, pc * pr * 2}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B)) return false;
  if (!encodeMap3p(&p.tm_x2, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod2, {pc, pr, (uint64_t)CZ}, {pc * 2, pc * pr * 2}, {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B)) return false;
  if (!encodeMap3p(&p.tm_z,  CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, nc, nr}, {(uint64_t)CZ * 2, nc * CZ * 2}, {64, BJ, BI}, CU_TENSOR_MAP_SWIZZLE_128B)) return false;
  if (!encodeMap3p(&p.tm_o,  CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, output, {(uint64_t)CZ, nc, nr}, {(uint64_t)CZ * 2, nc * CZ * 2}, {64, BJ, 1}, CU_TENSOR_MAP_SWIZZLE_128B)) return false;
  if (pack > 1) {
    const uint32_t col = (uint32_t)(64 / pack);
    if (!encodeMap3p(&p.tm_x1_p, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod1, {pc, pr, (uint64_t)CZ}, {pc * 2, pc * pr * 2}, {col, (uint32_t)pack, 64}, CU_TENSOR_MAP_SWIZZLE_NONE)) return false;
    if (!encodeMap3p(&p.tm_x2_p, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod2, {pc, pr, (uint64_t)CZ}, {pc * 2, pc * pr * 2}, {col, (uint32_t)pack, 64}, CU_TENSOR_MAP_SWIZZLE_NONE)) return false;
    if (!encodeMap3p(&p.tm_z_p,  CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, nc, nr}, {(uint64_t)CZ * 2, nc * CZ * 2}, {64, col, (uint32_t)pack}, CU_TENSOR_MAP_SWIZZLE_128B)) return false;
    if (!encodeMap3p(&p.tm_o_p,  CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, output, {(uint64_t)CZ, nc, nr}, {(uint64_t)CZ * 2, nc * CZ * 2}, {64, col, (uint32_t)pack}, CU_TENSOR_MAP_SWIZZLE_128B)) return false;
  }
  if (!encodeMap3p(&p.tm_w,   CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wp, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ * 2, (uint64_t)2 * CZ * CZ * 2}, {64, 32, 1}, CU_TENSOR_MAP_SWIZZLE_128B)) return false;
  if (!encodeMap3p(&p.tm_w8,  CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, {(uint64_t)CZ, (uint64_t)2 * CZ, 1}, {(uint64_t)CZ, (uint64_t)2 * CZ * CZ}, {128, 32, 1}, CU_TENSOR_MAP_SWIZZLE_128B)) return false;
  if (!encodeMap3p(&p.tm_tw1, CU_TENSOR_MAP_DATA_TYPE_UINT8, tw1e, {(uint64_t)CZ, (uint64_t)2 * TIK, 1}, {(uint64_t)CZ, (uint64_t)2 * TIK * CZ}, {128, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B)) return false;
  if (!encodeMap3p(&p.tm_tw2, CU_TENSOR_MAP_DATA_TYPE_UINT8, tw2e, {(uint64_t)TIK, (uint64_t)CZ, 1}, {(uint64_t)TIK, (uint64_t)CZ * TIK}, {64, 256, 1}, CU_TENSOR_MAP_SWIZZLE_64B)) return false;
  p.gi = gi; p.bi = bi; p.go = go; p.bo = bo; p.gtr = gtr; p.btr = btr; p.pvOvf = pvOvf;
  p.nr = (int)nr; p.nc = (int)nc; p.full_j = full_j; p.full_tiles = full_tiles; p.num_tiles = full_tiles + edge_tiles; p.pack = pack;
  p.invG = 1.f / (16.f * sg); p.invTr1 = 1.f / (16.f * trS1); p.invTr2 = 1.f / (4.f * trS2); p.eps = 1e-5f;
  chaiTriOutDualTrans90K<<<(unsigned)std::min(p.num_tiles, sms), NTHR, DT_SMEM, s>>>(p);
  return cudaGetLastError() == cudaSuccess;
}
#endif

}  // namespace chai_dt90
#endif
