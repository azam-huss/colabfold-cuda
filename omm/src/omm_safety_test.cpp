// Standalone pure-CPU regression tests for omm safety & correctness helpers (omm_safety.h).
#include "omm_safety.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <set>
#include <string>
#include <vector>

namespace {

int gFail = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        fprintf(stderr, "FAIL: %s\n", msg);
        gFail++;
    }
}

struct TestVec3 { double x, y, z; };
struct TestCluster { int atom[4]; int na, nc; int ca[3], cb[3]; float d2[3]; int water; double dOH, dHH; };

void testCliParsing() {
    std::string v;
    check(omm::matchFlag("--dt=0.002", "--dt=", v) && v == "0.002", "matchFlag valid");
    check(omm::matchFlag("--dt=", "--dt=", v) && v.empty(), "matchFlag empty value");
    check(!omm::matchFlag("--dtx=1", "--dt=", v), "matchFlag rejects prefix mismatch");

    double dv = -1.0;
    check(omm::parseDouble(nullptr, "--dt", "0.002", 0.0, true, dv) && std::fabs(dv - 0.002) < 1e-15, "parseDouble valid positive");
    check(!omm::parseDouble(nullptr, "--dt", "0", 0.0, true, dv), "parseDouble rejects 0 for strict > 0");
    check(!omm::parseDouble(nullptr, "--dt", "-0.002", 0.0, true, dv), "parseDouble rejects negative");
    check(!omm::parseDouble(nullptr, "--dt", "0.002fs", 0.0, true, dv), "parseDouble rejects trailing junk");
    check(!omm::parseDouble(nullptr, "--dt", " 0.002", 0.0, true, dv), "parseDouble rejects leading space");
    check(!omm::parseDouble(nullptr, "--dt", "", 0.0, true, dv), "parseDouble rejects empty");
    check(!omm::parseDouble(nullptr, "--dt", "nan", 0.0, true, dv), "parseDouble rejects nan");
    check(!omm::parseDouble(nullptr, "--dt", "inf", 0.0, true, dv), "parseDouble rejects inf");
    check(omm::parseDouble(nullptr, "--temperature", "0", 0.0, false, dv) && dv == 0.0, "parseDouble allows 0 for >= 0");
    check(omm::parseDouble(nullptr, "--friction", "0.0", 0.0, false, dv) && dv == 0.0, "parseDouble allows 0 friction (NVE)");
    check(!omm::parseDouble(nullptr, "--temperature", "-1e-9", 0.0, false, dv), "parseDouble rejects negative temperature");

    int iv = 0;
    check(omm::parseInt(nullptr, "--reps", "200", 1, INT_MAX, iv) && iv == 200, "parseInt valid reps");
    check(!omm::parseInt(nullptr, "--reps", "0", 1, INT_MAX, iv), "parseInt rejects reps=0");
    check(!omm::parseInt(nullptr, "--reps", "-5", 1, INT_MAX, iv), "parseInt rejects negative reps");
    check(!omm::parseInt(nullptr, "--reps", "5x", 1, INT_MAX, iv), "parseInt rejects trailing junk");
    check(!omm::parseInt(nullptr, "--reps", "999999999999", 1, INT_MAX, iv), "parseInt rejects overflow");

    long long llv = 0;
    check(omm::parseLL(nullptr, "--steps", "0", 0, llv) && llv == 0, "parseLL allows 0 steps");
    check(!omm::parseLL(nullptr, "--steps", "-1", 0, llv), "parseLL rejects negative steps");
    check(!omm::parseLL(nullptr, "--steps", "100abc", 0, llv), "parseLL rejects trailing junk");

    unsigned uv = 0;
    check(omm::parseUint(nullptr, "--seed", "0", uv) && uv == 0u, "parseUint allows 0");
    check(omm::parseUint(nullptr, "--seed", "4294967295", uv) && uv == 4294967295u, "parseUint allows UINT_MAX");
    check(!omm::parseUint(nullptr, "--seed", "-1", uv), "parseUint rejects negative");
    check(!omm::parseUint(nullptr, "--seed", "4294967296", uv), "parseUint rejects > UINT_MAX");
    check(!omm::parseUint(nullptr, "--seed", "12z", uv), "parseUint rejects trailing junk");
}

void testNbtestOutput() {
    namespace fs = std::filesystem;
    const fs::path tmpDir = fs::temp_directory_path();
    const fs::path badPath = tmpDir / "omm_nonexistent_dir_5272cca2" / "out.bin";
    const fs::path goodPath = tmpDir / "omm_nbtest_safety_out.bin";
    std::error_code ec;
    fs::remove(goodPath, ec);

    std::vector<double> F = {1.25, -2.5, 3.75, -4.0, 5.5, 6.25};
    // 1. Unwritable directory fails cleanly instead of dereferencing nullptr FILE*.
    check(!omm::writeNbtestOutput(badPath.string(), 2, F, -42.125, false), "writeNbtestOutput fails cleanly on unwritable path");
    // 2. Size mismatch rejected cleanly.
    check(!omm::writeNbtestOutput(goodPath.string(), 3, F, -42.125, false), "writeNbtestOutput rejects mismatched F size");
    // 3. Valid write round-trips exact binary layout (int32 n, 3n float64, 1 float64 energy).
    check(omm::writeNbtestOutput(goodPath.string(), 2, F, -42.125, false), "writeNbtestOutput succeeds on valid path");
    FILE* fi = std::fopen(goodPath.string().c_str(), "rb");
    check(fi != nullptr, "written nbtest file opens for read");
    if (fi) {
        int32_t rn = -1;
        std::vector<double> rF(6, 0.0);
        double ren = 0.0;
        check(std::fread(&rn, 4, 1, fi) == 1 && rn == 2, "nbtest round-trip n");
        check(std::fread(rF.data(), 8, 6, fi) == 6 && rF == F, "nbtest round-trip forces");
        check(std::fread(&ren, 8, 1, fi) == 1 && ren == -42.125, "nbtest round-trip energy");
        check(std::fgetc(fi) == EOF, "nbtest round-trip exact EOF");
        std::fclose(fi);
    }
    fs::remove(goodPath, ec);
}

void testComDofRelRms() {
    // 1. Massless virtual site velocity is untouched when removing COM momentum.
    std::vector<double> mass = {16.0, 1.0, 0.0};
    std::vector<TestVec3> vel = {{2.0, -1.0, 0.5}, {4.0, 3.0, -2.5}, {0.0, 0.0, 0.0}};
    const double totM = omm::computeTotalMassAndRemoveCom(3, mass.data(), vel.data());
    check(std::fabs(totM - 17.0) < 1e-15, "COM total mass");
    check(vel[2].x == 0.0 && vel[2].y == 0.0 && vel[2].z == 0.0, "massless virtual-site velocity untouched");
    double px = 0.0, py = 0.0, pz = 0.0;
    for (int i = 0; i < 3; i++) { px += mass[i] * vel[i].x; py += mass[i] * vel[i].y; pz += mass[i] * vel[i].z; }
    check(std::fabs(px) < 1e-13 && std::fabs(py) < 1e-13 && std::fabs(pz) < 1e-13, "COM momentum removed");

    // 2. All-massless system produces no NaN/Inf.
    std::vector<double> zeroMass = {0.0, 0.0};
    std::vector<TestVec3> zvel = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    const double zM = omm::computeTotalMassAndRemoveCom(2, zeroMass.data(), zvel.data());
    check(zM == 0.0 && std::isfinite(zvel[0].x) && zvel[0].x == 0.0, "all-massless COM safe");

    // 3. dof <= 0 temperature guard.
    const double kB = 0.00831446261815324;
    check(omm::kineticTemperature(10.0, 0, kB) == 0.0, "kineticTemperature dof=0 returns 0");
    check(omm::kineticTemperature(10.0, -2, kB) == 0.0, "kineticTemperature dof<0 returns 0");
    check(std::fabs(omm::kineticTemperature(3.0 * kB, 6, kB) - 1.0) < 1e-14, "kineticTemperature positive dof exact");

    // 4. relRms 0-bonded / 0-ref and NaN propagation.
    check(omm::relRms(0.0, 0.0) == 0.0, "relRms(0, 0) == 0");
    check(std::isinf(omm::relRms(1.0, 0.0)), "relRms(1, 0) == inf");
    check(std::isnan(omm::relRms(std::numeric_limits<double>::quiet_NaN(), 0.0)), "relRms propagates NaN");
    check(std::fabs(omm::relRms(4.0, 16.0) - 0.5) < 1e-15, "relRms(4, 16) == 0.5");
}

void testConstraintValidation() {
    std::vector<TestCluster> hc;
    std::string err;

    // 1. Self-constraint rejected.
    check(!omm::buildConstraintClusters(2, {16.0, 1.0}, {0}, {0}, {0.1}, hc, err), "reject self-constraint");

    // 2. Non-positive / NaN constraint distance rejected.
    check(!omm::buildConstraintClusters(2, {16.0, 1.0}, {0}, {1}, {0.0}, hc, err), "reject zero constraint distance");
    check(!omm::buildConstraintClusters(2, {16.0, 1.0}, {0}, {1}, {1e-30}, hc, err), "reject squared distance rounded to zero");
    check(!omm::buildConstraintClusters(2, {16.0, 1.0}, {0}, {1}, {1e30}, hc, err), "reject overflow in stored squared distance");
    check(!omm::buildConstraintClusters(2, {16.0, 1.0}, {0}, {1}, {-0.1}, hc, err), "reject negative constraint distance");
    check(!omm::buildConstraintClusters(2, {16.0, 1.0}, {0}, {1}, {std::numeric_limits<double>::quiet_NaN()}, hc, err), "reject NaN constraint distance");

    // 3. Duplicate-edge 3-atom non-triangle (deg = {2, 3, 1}) rejected (not misclassified as SETTLE water).
    check(!omm::buildConstraintClusters(3, {15.9994, 1.008, 1.008}, {0, 0, 1}, {1, 1, 2}, {0.09572, 0.09572, 0.15139}, hc, err),
          "reject duplicate-edge 3-atom non-triangle");

    // 4. Triangle inequality violations (dHH == 2*dOH and dHH > 2*dOH) rejected.
    check(!omm::buildConstraintClusters(3, {15.9994, 1.008, 1.008}, {0, 0, 1}, {1, 2, 2}, {0.1, 0.1, 0.2}, hc, err),
          "reject degenerate collinear water triangle dHH == 2*dOH");
    check(!omm::buildConstraintClusters(3, {15.9994, 1.008, 1.008}, {0, 0, 1}, {1, 2, 2}, {0.1, 0.1, 0.25}, hc, err),
          "reject impossible water triangle dHH > 2*dOH");

    // 5. Massless hydrogens in a 3-atom triangle rejected.
    check(!omm::buildConstraintClusters(3, {15.9994, 0.0, 0.0}, {0, 0, 1}, {1, 2, 2}, {0.09572, 0.09572, 0.15139}, hc, err),
          "reject massless H in SETTLE triangle");

    // 6. Valid TIP3P water accepted and re-indexed with oxygen at local 0.
    check(omm::buildConstraintClusters(3, {1.008, 15.9994, 1.008}, {0, 1, 0}, {1, 2, 2}, {0.09572, 0.09572, 0.15139}, hc, err),
          "accept valid TIP3P water");
    check(hc.size() == 1 && hc[0].water == 1 && hc[0].atom[0] == 1 && std::fabs(hc[0].dOH - 0.09572) < 1e-6 && std::fabs(hc[0].dHH - 0.15139) < 1e-6,
          "TIP3P water re-indexed with oxygen first");

    // 7. Valid 3-H star (CH3 group) accepted with carbon at local 0.
    check(omm::buildConstraintClusters(4, {1.008, 12.011, 1.008, 1.008}, {0, 1, 3}, {1, 2, 1}, {0.109, 0.109, 0.109}, hc, err),
          "accept valid CH3 star");
    check(hc.size() == 1 && hc[0].water == 0 && hc[0].na == 4 && hc[0].nc == 3 && hc[0].atom[0] == 1,
          "CH3 star centre at atom[0]");

    // 8. Non-finite/negative masses and dual-zero-mass constrained pairs rejected; single pinned (0-mass) + positive-mass accepted.
    const double infVal = std::numeric_limits<double>::infinity();
    check(!omm::buildConstraintClusters(3, {infVal, 1.008, 1.008}, {0, 0, 1}, {1, 2, 2}, {0.09572, 0.09572, 0.15139}, hc, err),
          "reject +inf oxygen mass in SETTLE water");
    check(!omm::buildConstraintClusters(2, {-1.0, 1.008}, {0}, {1}, {0.1}, hc, err),
          "reject negative mass on constrained atom");
    check(!omm::buildConstraintClusters(2, {0.0, 0.0}, {0}, {1}, {0.1}, hc, err),
          "reject dual-zero-mass star constraint");
    check(!omm::buildConstraintClusters(2, {0x1p-1024, 1.0}, {0}, {1}, {0.1}, hc, err),
          "reject subnormal positive mass whose reciprocal overflows to +inf");
    check(omm::buildConstraintClusters(2, {12.011, 0.0}, {0}, {1}, {0.1}, hc, err),
          "accept single pinned zero-mass atom paired with massive atom");
}

void testSharedRegistryLifecycle() {
    struct FakeShared { std::set<const void*> deviceForces; int tag = 0; };
    omm::SharedRegistry<FakeShared> reg;
    const int fakeCtx = 0;
    const int fakeForce = 0;

    {
        auto h1 = reg.acquire(&fakeCtx);
        auto h2 = reg.acquire(&fakeCtx);
        check(h1.get() == h2.get(), "same key returns same Shared instance");
        check(reg.size() == 1, "registry has 1 entry while alive");
        h1->deviceForces.insert(&fakeForce);
        h1->tag = 77;
        check(h2->deviceForces.count(&fakeForce) == 1, "deviceForces visible across holders");
        // Simulate force kernel destructor removing its entry before integrator drops.
        h1->deviceForces.erase(&fakeForce);
        check(h2->deviceForces.empty(), "deviceForces clean after erase");
        h1->deviceForces.insert(&fakeForce); // leave dirty before all holders drop to verify fresh reuse
    }
    check(reg.size() == 0, "registry entry erased once last holder drops");

    // Simulate a new Context allocated at the exact same address (&fakeCtx).
    auto h3 = reg.acquire(&fakeCtx);
    check(h3->tag == 0 && h3->deviceForces.empty(), "reused context address gets fresh Shared instance");
    h3.reset();
    check(reg.size() == 0, "registry clean after second context drops");
    std::shared_ptr<FakeShared> last;
    {
        omm::SharedRegistry<FakeShared> temporary;
        last = temporary.acquire(&fakeCtx);
    }
    last.reset();    // the release must not call back into a destroyed registry
}

void testBondedSingularities() {
    const float nanfVal = std::numeric_limits<float>::quiet_NaN();

    // 1. Zero-length bond returns 0 force scale instead of inf/NaN; normal bond exact; NaN propagates.
    check(omm::safeBondScale(1000.f, 0.f, 0.15f) == 0.f, "zero-length bond gives 0 scale");
    check(std::fabs(omm::safeBondScale(1000.f, 0.20f, 0.15f) - (-1000.f * (0.20f - 0.15f) / 0.20f)) < 1e-6f, "normal bond exact");
    check(std::isnan(omm::safeBondScale(1000.f, nanfVal, 0.15f)), "bond NaN propagates");

    // 2. Collinear torsion (m2 == 0 or n2 == 0) and zero central bond (lkj2 == 0) produce finite 0 instead of NaN.
    float im = 1.f, in_ = 1.f, p = 1.f, r = 1.f;
    omm::safeTorsionCoefs(10.f, 0.04f, 0.2f, 0.f, 0.01f, 0.02f, -0.01f, im, in_, p, r);
    check(im == 0.f && std::isfinite(in_) && std::isfinite(p) && std::isfinite(r), "collinear m2=0 gives im=0");
    omm::safeTorsionCoefs(10.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, im, in_, p, r);
    check(im == 0.f && in_ == 0.f && p == 0.f && r == 0.f, "zero central bond gives 0 coefs");
    check(omm::safeTorsionCos(0.f, 0.f, 0.01f) == 1.f, "collinear torsion cos returns 1");
    check(std::isnan(omm::safeTorsionCos(nanfVal, 1.f, 1.f)), "torsion cos propagates NaN");
    omm::safeTorsionCoefs(10.f, 0.04f, 0.2f, nanfVal, 0.01f, 0.02f, -0.01f, im, in_, p, r);
    check(std::isnan(im), "torsion coefs propagate NaN");

    // 3. Large/small/subnormal/collinear norms stay exact via double-precision sqrt(m2*n2); numerator NaNs preserved on 0/0.
    check(omm::safeTorsionCos(6.f, 6.f, 6.f) == 1.f, "safeTorsionCos exact +1 on collinear (6,6,6)");
    check(omm::safeTorsionCos(-6.f, 6.f, 6.f) == -1.f, "safeTorsionCos exact -1 on antiparallel (-6,6,6)");
    const float subD = 0x1p-148f;
    check(std::fabs(omm::safeTorsionCos(-subD, subD, 2.f * subD) - (-0.707106781f)) < 1e-6f,
          "safeTorsionCos accurate on subnormal norms");
    check(std::fabs(omm::safeTorsionCos(-1e20f, 1e20f, 1e20f) - (-1.f)) < 1e-6f, "safeTorsionCos avoids m2*n2 overflow");
    check(std::fabs(omm::safeTorsionCos(-1e-24f, 1e-24f, 1e-24f) - (-1.f)) < 1e-6f, "safeTorsionCos avoids m2*n2 underflow");
    check(std::isnan(omm::safeTorsionCos(nanfVal, 0.f, 1.f)), "safeTorsionCos propagates NaN dotMN when mn=0");
    check(std::isnan(omm::safeBondScale(nanfVal, 0.f, 0.15f)), "safeBondScale propagates NaN k when r=0");
    check(std::isnan(omm::safeBondScale(1000.f, 0.f, nanfVal)), "safeBondScale propagates NaN r0 when r=0");
    omm::safeTorsionCoefs(nanfVal, 0.f, 0.f, 0.f, 0.f, nanfVal, nanfVal, im, in_, p, r);
    check(std::isnan(im) && std::isnan(in_) && std::isnan(p) && std::isnan(r), "safeTorsionCoefs propagates numerator NaNs on 0/0");
}

void testLbfgsCompactCoefs() {
    constexpr int M = 6;
    double SY[M][M] = {}, YY[M][M] = {}, sg[M] = {}, yg[M] = {}, ys[M] = {};
    double coef[2 * M + 1] = {};

    // 1. Completely flat step (y = 0 => YY[0][0] = 0, SY[0][0] = 0, ys[0] = 0): falls back to steepest descent (gamma = 1, coefs = 0).
    for (int t = 0; t < M; t++) ys[t] = (t == 0) ? 0.0 : 1.0;
    sg[0] = -3.0; yg[0] = 0.0;
    omm::lbfgsCompactCoefs<M>(1, SY, YY, sg, yg, ys, coef);
    check(std::isfinite(coef[2 * M]) && coef[2 * M] == 1.0, "flat L-BFGS step sets gamma=1");
    for (int t = 0; t < 2 * M; t++) check(std::isfinite(coef[t]) && coef[t] == 0.0, "flat L-BFGS step zeroes pair coefs");

    // 2. Mixed history: newest slot t=0 valid, older slot t=1 flat (ys[1] == 0, nonzero SY[1][0]). Must not produce NaN.
    SY[0][0] = 2.0; SY[1][0] = 0.8; YY[0][0] = 4.0; ys[0] = 2.0; sg[0] = 1.5; yg[0] = 3.0;
    ys[1] = 0.0; sg[1] = 0.5; yg[1] = 0.0;
    omm::lbfgsCompactCoefs<M>(2, SY, YY, sg, yg, ys, coef);
    for (int t = 0; t <= 2 * M; t++) check(std::isfinite(coef[t]), "mixed flat-history L-BFGS step finite");
    check(coef[1] == 0.0 && coef[M + 1] == 0.0, "flat older slot contributes 0");

    // 3. Exact match against standard 2-loop L-BFGS recursion on a non-degenerate 2-pair 3D example.
    const std::array<double, 3> g = {1.2, -0.7, 0.5};
    const std::array<double, 3> s[2] = {{0.4, -0.2, 0.1}, {-0.1, 0.3, 0.5}};
    const std::array<double, 3> y[2] = {{1.5, -0.4, 0.3}, {-0.2, 0.9, 1.1}};
    auto dot3 = [](const std::array<double, 3>& a, const std::array<double, 3>& b) {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    };
    double SY2[M][M] = {}, YY2[M][M] = {}, sg2[M] = {}, yg2[M] = {}, ys2[M] = {};
    for (int t = 0; t < M; t++) ys2[t] = 1.0;
    for (int t = 0; t < 2; t++) {
        sg2[t] = dot3(s[t], g); yg2[t] = dot3(y[t], g); ys2[t] = dot3(s[t], y[t]);
        for (int u = 0; u < 2; u++) { SY2[t][u] = dot3(s[t], y[u]); YY2[t][u] = dot3(y[t], y[u]); }
    }
    omm::lbfgsCompactCoefs<M>(2, SY2, YY2, sg2, yg2, ys2, coef);
    std::array<double, 3> dCompact = {};
    for (int k = 0; k < 3; k++) {
        dCompact[k] = -coef[2 * M] * g[k];
        for (int t = 0; t < 2; t++) dCompact[k] += coef[t] * s[t][k] + coef[M + t] * y[t][k];
    }
    // Reference textbook two-loop recursion:
    std::array<double, 3> q = {-g[0], -g[1], -g[2]};
    double alRef[2] = {};
    for (int t = 0; t < 2; t++) {
        alRef[t] = dot3(s[t], q) / ys2[t];
        for (int k = 0; k < 3; k++) q[k] -= alRef[t] * y[t][k];
    }
    const double gammaRef = ys2[0] / YY2[0][0];
    for (int k = 0; k < 3; k++) q[k] *= gammaRef;
    for (int t = 1; t >= 0; t--) {
        const double beta = dot3(y[t], q) / ys2[t];
        for (int k = 0; k < 3; k++) q[k] += (alRef[t] - beta) * s[t][k];
    }
    for (int k = 0; k < 3; k++) check(std::fabs(dCompact[k] - q[k]) < 1e-13, "compact L-BFGS matches 2-loop reference");

    // 4. bound == 0 ignores stale SY[0][0]/YY[0][0] (gamma=1) and bound < M ignores NaN in unused slots u >= bound.
    {
        double SYu[M][M] = {}, YYu[M][M] = {}, sgu[M] = {}, ygu[M] = {}, ysu[M] = {};
        const double qnan = std::numeric_limits<double>::quiet_NaN();
        SYu[0][0] = 6.0; YYu[0][0] = 2.0; ysu[0] = 6.0; sgu[0] = 1.0; ygu[0] = 1.0;
        omm::lbfgsCompactCoefs<M>(0, SYu, YYu, sgu, ygu, ysu, coef);
        check(coef[2 * M] == 1.0, "bound=0 forces gamma=1");
        for (int t = 0; t < 2 * M; t++) check(coef[t] == 0.0, "bound=0 zeroes all pair coefs");

        YYu[0][1] = qnan; SYu[1][0] = qnan;
        omm::lbfgsCompactCoefs<M>(1, SYu, YYu, sgu, ygu, ysu, coef);
        check(std::isfinite(coef[0]) && std::isfinite(coef[M]) && coef[2 * M] == 3.0,
              "bound=1 ignores NaN in unused slot u >= bound");
    }

    // 5. NaN input in active slot propagates NaN.
    SY2[0][0] = std::numeric_limits<double>::quiet_NaN();
    omm::lbfgsCompactCoefs<M>(2, SY2, YY2, sg2, yg2, ys2, coef);
    check(std::isnan(coef[2 * M]), "L-BFGS propagates NaN");
}

}  // namespace

int main() {
    testCliParsing();
    testNbtestOutput();
    testComDofRelRms();
    testConstraintValidation();
    testSharedRegistryLifecycle();
    testBondedSingularities();
    testLbfgsCompactCoefs();
    if (gFail != 0) {
        fprintf(stderr, "FAILED %d checks\n", gFail);
        return 1;
    }
    printf("PASS omm_safety_test\n");
    return 0;
}
