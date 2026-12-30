// Pure-host (and __host__ __device__ math) safety helpers shared by omm drivers, OpenMM plugin, and relax kernels.
#pragma once
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <vector>

#ifdef __CUDACC__
#define OMM_HD __host__ __device__
#define OMM_UNROLL _Pragma("unroll")
#else
#define OMM_HD
#define OMM_UNROLL
#endif

namespace omm {

// ---- strict CLI flag matching and numeric parsing (no leading space, no trailing junk, finite/range checked)
inline bool matchFlag(const std::string& arg, const char* prefix, std::string& out) {
    const size_t m = std::strlen(prefix);
    if (arg.compare(0, m, prefix) != 0) return false;
    out = arg.substr(m);
    return true;
}

inline bool parseInt(const char* prog, const char* flag, const std::string& s, int minVal, int maxVal, int& out) {
    if (s.empty() || std::isspace((unsigned char)s[0])) {
        if (prog) fprintf(stderr, "Error: %s: %s takes an integer in [%d, %d], not '%s'\n", prog, flag, minVal, maxVal, s.c_str());
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE || v < (long long)minVal || v > (long long)maxVal) {
        if (prog) fprintf(stderr, "Error: %s: %s takes an integer in [%d, %d], not '%s'\n", prog, flag, minVal, maxVal, s.c_str());
        return false;
    }
    out = (int)v;
    return true;
}

inline bool parseLL(const char* prog, const char* flag, const std::string& s, long long minVal, long long& out) {
    if (s.empty() || std::isspace((unsigned char)s[0])) {
        if (prog) fprintf(stderr, "Error: %s: %s takes an integer >= %lld, not '%s'\n", prog, flag, minVal, s.c_str());
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const long long v = std::strtoll(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE || v < minVal) {
        if (prog) fprintf(stderr, "Error: %s: %s takes an integer >= %lld, not '%s'\n", prog, flag, minVal, s.c_str());
        return false;
    }
    out = v;
    return true;
}

inline bool parseUint(const char* prog, const char* flag, const std::string& s, unsigned& out) {
    if (s.empty() || std::isspace((unsigned char)s[0]) || s[0] == '-') {
        if (prog) fprintf(stderr, "Error: %s: %s takes an unsigned integer (0..%u), not '%s'\n", prog, flag, UINT_MAX, s.c_str());
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE || v > (unsigned long long)UINT_MAX) {
        if (prog) fprintf(stderr, "Error: %s: %s takes an unsigned integer (0..%u), not '%s'\n", prog, flag, UINT_MAX, s.c_str());
        return false;
    }
    out = (unsigned)v;
    return true;
}

inline bool parseDouble(const char* prog, const char* flag, const std::string& s, double minVal, bool strictMin, double& out) {
    if (s.empty() || std::isspace((unsigned char)s[0])) {
        if (prog) fprintf(stderr, "Error: %s: %s takes a finite number %s %g, not '%s'\n", prog, flag, strictMin ? ">" : ">=", minVal, s.c_str());
        return false;
    }
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    const bool inRange = strictMin ? (v > minVal) : (v >= minVal);
    if (end == s.c_str() || *end != '\0' || !std::isfinite(v) || !inRange) {
        if (prog) fprintf(stderr, "Error: %s: %s takes a finite number %s %g, not '%s'\n", prog, flag, strictMin ? ">" : ">=", minVal, s.c_str());
        return false;
    }
    out = v;
    return true;
}

// ---- nbtest binary output writer: checks fopen, fwrite, fclose and removes partial output on error
inline bool writeNbtestOutput(const std::string& path, int n, const std::vector<double>& F, double energy, bool reportError = true) {
    if (n < 0 || F.size() != 3 * (size_t)n) {
        if (reportError) fprintf(stderr, "Error: nbtest: force buffer size (%zu) does not match 3 * n (%d)\n", F.size(), n);
        return false;
    }
    FILE* fo = std::fopen(path.c_str(), "wb");
    if (!fo) {
        if (reportError) fprintf(stderr, "Error: nbtest: cannot open --out '%s': %s\n", path.c_str(), std::strerror(errno));
        return false;
    }
    const int32_t n32 = (int32_t)n;
    bool ok = std::fwrite(&n32, sizeof(n32), 1, fo) == 1;
    if (ok && !F.empty()) ok = std::fwrite(F.data(), sizeof(double), F.size(), fo) == F.size();
    if (ok) ok = std::fwrite(&energy, sizeof(double), 1, fo) == 1;
    const int writeErr = ok ? 0 : errno;
    const bool closeOk = std::fclose(fo) == 0;
    const int closeErr = closeOk ? 0 : errno;
    if (!ok || !closeOk) {
        std::remove(path.c_str());
        if (reportError) {
            const int errCode = !ok ? writeErr : closeErr;
            fprintf(stderr, "Error: nbtest: failed writing --out '%s': %s\n", path.c_str(), errCode ? std::strerror(errCode) : "short write");
        }
        return false;
    }
    return true;
}

// ---- MD host helpers: COM velocity removal (skipping massless sites), temperature, and relative RMS
template <class Vel>
inline double computeTotalMassAndRemoveCom(int n, const double* mass, Vel* vel) {
    double totalMass = 0.0, px = 0.0, py = 0.0, pz = 0.0;
    for (int i = 0; i < n; i++) {
        if (mass[i] > 0.0) {
            totalMass += mass[i];
            px += mass[i] * vel[i].x;
            py += mass[i] * vel[i].y;
            pz += mass[i] * vel[i].z;
        }
    }
    if (totalMass > 0.0) {
        const double cx = px / totalMass, cy = py / totalMass, cz = pz / totalMass;
        for (int i = 0; i < n; i++) {
            if (mass[i] > 0.0) { vel[i].x -= cx; vel[i].y -= cy; vel[i].z -= cz; }
        }
    }
    return totalMass;
}

inline double kineticTemperature(double ke, int dof, double kB) {
    if (dof <= 0 || !(kB > 0.0)) return 0.0;
    return 2.0 * ke / (dof * kB);
}

inline double relRms(double err2, double ref2) {
    if (std::isnan(err2) || std::isnan(ref2)) return std::numeric_limits<double>::quiet_NaN();
    if (ref2 > 0.0) return std::sqrt(err2 / ref2);
    return err2 == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
}

// ---- constraint cluster and SETTLE water topology builder/validator (used by omm-md)
template <class ClusterT>
inline bool buildConstraintClusters(int n, const std::vector<double>& mass,
                                    const std::vector<int>& ci, const std::vector<int>& cj,
                                    const std::vector<double>& cd,
                                    std::vector<ClusterT>& hc, std::string& err) {
    hc.clear();
    if (n < 0 || (int)mass.size() != n || ci.size() != cj.size() || ci.size() != cd.size()) {
        err = "inconsistent constraint or mass array sizes";
        return false;
    }
    for (size_t k = 0; k < ci.size(); k++) {
        if (ci[k] < 0 || ci[k] >= n || cj[k] < 0 || cj[k] >= n) {
            err = "constraint " + std::to_string(k) + " references out-of-range atom (" + std::to_string(ci[k]) + ", " + std::to_string(cj[k]) + ")";
            return false;
        }
        if (ci[k] == cj[k]) {
            err = "self-constraint on atom " + std::to_string(ci[k]);
            return false;
        }
        if (!std::isfinite(cd[k]) || !(cd[k] > 0.0)) {
            err = "non-positive or non-finite constraint distance on atoms (" + std::to_string(ci[k]) + ", " + std::to_string(cj[k]) + ")";
            return false;
        }
        const double mi = mass[ci[k]], mj = mass[cj[k]];
        if (!std::isfinite(mi) || mi < 0.0 || !std::isfinite(mj) || mj < 0.0 ||
            (mi > 0.0 && !std::isfinite(1.0 / mi)) || (mj > 0.0 && !std::isfinite(1.0 / mj))) {
            err = "non-finite, negative, or non-invertible mass on constrained atoms (" + std::to_string(ci[k]) + ", " + std::to_string(cj[k]) + ")";
            return false;
        }
        if (mi == 0.0 && mj == 0.0) {
            err = "both constrained atoms have zero mass (" + std::to_string(ci[k]) + ", " + std::to_string(cj[k]) + ")";
            return false;
        }
    }
    std::vector<int> parent(n);
    std::iota(parent.begin(), parent.end(), 0);
    std::function<int(int)> root = [&](int a) {
        while (parent[a] != a) a = parent[a] = parent[parent[a]];
        return a;
    };
    for (size_t k = 0; k < ci.size(); k++) parent[root(ci[k])] = root(cj[k]);
    std::vector<int> clusterOf(n, -1);
    for (size_t k = 0; k < ci.size(); k++) {
        const int r = root(ci[k]);
        if (clusterOf[r] < 0) {
            clusterOf[r] = (int)hc.size();
            ClusterT C{};
            C.na = 0;
            C.nc = 0;
            hc.push_back(C);
        }
        ClusterT& C = hc[clusterOf[r]];
        int p = -1, q = -1;
        auto local = [&](int a, int& idxOut) -> bool {
            for (int t = 0; t < C.na; t++) if (C.atom[t] == a) { idxOut = t; return true; }
            if (C.na == 4) {
                err = "a constraint cluster of more than 4 atoms (atom " + std::to_string(a) + ")";
                return false;
            }
            C.atom[C.na] = a;
            idxOut = C.na++;
            return true;
        };
        if (C.nc == 3) {
            err = "a constraint cluster of more than 3 constraints (atoms " + std::to_string(ci[k]) + ", " + std::to_string(cj[k]) + ")";
            return false;
        }
        if (!local(ci[k], p) || !local(cj[k], q)) return false;
        C.ca[C.nc] = p;
        C.cb[C.nc] = q;
        const double d2 = cd[k] * cd[k];
        if (d2 > std::numeric_limits<float>::max() || !((float)d2 > 0.f)) {
            err = "squared constraint distance is outside float range";
            return false;
        }
        C.d2[C.nc] = (float)d2;
        C.nc++;
    }
    // waters: three atoms, three constraints forming a simple triangle (deg == 2 for all 3), two of one length meeting at oxygen - SETTLE
    for (ClusterT& C : hc) {
        C.water = 0;
        if (C.na != 3 || C.nc != 3) continue;
        int deg[3] = {0, 0, 0};
        for (int k = 0; k < 3; k++) { deg[C.ca[k]]++; deg[C.cb[k]]++; }
        if (deg[0] != 2 || deg[1] != 2 || deg[2] != 2) continue;
        int o = -1;
        for (int t = 0; t < 3; t++) if (mass[C.atom[t]] > 10.0) o = t;
        if (o < 0) continue;
        double dOH = -1.0, dHH = -1.0;
        bool ok = true;
        for (int k = 0; k < 3; k++) {
            const double d = std::sqrt((double)C.d2[k]);
            if (C.ca[k] == o || C.cb[k] == o) {
                if (dOH < 0.0) dOH = d;
                else if (std::fabs(d - dOH) > 1e-9) ok = false;
            } else {
                dHH = d;
            }
        }
        const int h1 = (o + 1) % 3, h2 = (o + 2) % 3;
        const bool validTriangle = dOH > 0.0 && dHH > 0.0 && (dOH * dOH - 0.25 * dHH * dHH > 0.0);
        const bool validHMass = mass[C.atom[h1]] > 0.0 && mass[C.atom[h2]] > 0.0 && std::fabs(mass[C.atom[h1]] - mass[C.atom[h2]]) <= 1e-9;
        if (!ok || !validTriangle || !validHMass) continue;
        const int at[3] = {C.atom[o], C.atom[h1], C.atom[h2]};
        for (int k = 0; k < 3; k++) {
            auto rm = [&](int t) { return t == o ? 0 : (t == h1 ? 1 : 2); };
            C.ca[k] = rm(C.ca[k]);
            C.cb[k] = rm(C.cb[k]);
        }
        C.atom[0] = at[0]; C.atom[1] = at[1]; C.atom[2] = at[2];
        C.water = 1; C.dOH = dOH; C.dHH = dHH;
    }
    // every other cluster must be a STAR: one atom in all its bonds, local 0, bond k = (0, k+1)
    for (ClusterT& C : hc) {
        if (C.water) continue;
        int centre = -1;
        for (int t = 0; t < C.na && centre < 0; t++) {
            bool all = true;
            for (int k = 0; k < C.nc; k++) all &= (C.ca[k] == t || C.cb[k] == t);
            if (all) centre = t;
        }
        if (centre < 0 || C.na != C.nc + 1) {
            err = "a constraint cluster that is neither a water nor a star (atom " + std::to_string(C.atom[0]) + "): omm-md's integrator takes those two shapes";
            return false;
        }
        ClusterT S = C;
        int at[4];
        float d2[3];
        at[0] = C.atom[centre];
        for (int k = 0; k < C.nc; k++) {
            const int other = C.ca[k] == centre ? C.cb[k] : C.ca[k];
            at[k + 1] = C.atom[other];
            d2[k] = C.d2[k];
        }
        for (int t = 0; t < C.na; t++) S.atom[t] = at[t];
        for (int k = 0; k < C.nc; k++) { S.ca[k] = 0; S.cb[k] = k + 1; S.d2[k] = d2[k]; }
        C = S;
    }
    return true;
}

// Weak entries are pruned on lookup. Releasing an owner never needs the
// registry mutex and remains safe even after the registry itself is gone.
template <class T>
class SharedRegistry {
public:
    std::shared_ptr<T> acquire(const void* key) {
        std::lock_guard<std::mutex> l(mu_);
        prune();
        auto& wp = map_[key];
        if (auto sp = wp.lock()) return sp;
        auto sp = std::make_shared<T>();
        wp = sp;
        return sp;
    }
    size_t size() const {
        std::lock_guard<std::mutex> l(mu_);
        prune();
        return map_.size();
    }
    std::mutex& mutex() { return mu_; }
private:
    mutable std::mutex mu_;
    void prune() const {
        for (auto i = map_.begin(); i != map_.end();) {
            if (i->second.expired()) i = map_.erase(i);
            else ++i;
        }
    }
    mutable std::map<const void*, std::weak_ptr<T>> map_;
};

// ---- singularity-safe bonded & L-BFGS math helpers (guards exact 0/0 without swallowing NaN inputs)
OMM_HD inline bool isNaNF(float x) {
#ifdef __CUDA_ARCH__
    return (__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u;
#else
    return std::isnan(x);
#endif
}

OMM_HD inline float safeBondScale(float k, float r, float r0) {
    const float dr = r - r0;
    return (r == 0.f && !isNaNF(k) && !isNaNF(r0)) ? 0.f : -k * dr / r;
}

OMM_HD inline float safeTorsionCos(float dotMN, float m2, float n2) {
    const double prod = (double)m2 * (double)n2;
#ifdef __CUDA_ARCH__
    const double mn = sqrt(prod);
#else
    const double mn = std::sqrt(prod);
#endif
    const float c = (mn == 0.0 && !isNaNF(dotMN)) ? 1.f : (float)((double)dotMN / mn);
    return c < -1.f ? -1.f : (c > 1.f ? 1.f : c);
}

OMM_HD inline void safeTorsionCoefs(float dE, float lkj2, float lkj, float m2, float n2,
                                    float dotRijRkj, float dotRklRkj,
                                    float& im, float& in_, float& p, float& r) {
    const bool nanDE = isNaNF(dE) || isNaNF(lkj);
    im = (m2 == 0.f && !nanDE) ? 0.f : dE * lkj / m2;
    in_ = (n2 == 0.f && !nanDE) ? 0.f : dE * lkj / n2;
    p = (lkj2 == 0.f && !isNaNF(dotRijRkj)) ? 0.f : dotRijRkj / lkj2;
    r = (lkj2 == 0.f && !isNaNF(dotRklRkj)) ? 0.f : dotRklRkj / lkj2;
}

template <int M>
OMM_HD inline void lbfgsCompactCoefs(int bound, const double (&SY)[M][M], const double (&YY)[M][M],
                                     const double (&sg)[M], const double (&yg)[M], const double (&ys)[M],
                                     double* coef) {
    double al[M], c[M];
    OMM_UNROLL
    for (int t = 0; t < M; t++) {
        if (t < bound) {
            double v = -sg[t];
            OMM_UNROLL
            for (int u = 0; u < t; u++) v -= al[u] * SY[t][u];
            al[t] = (ys[t] == 0.0) ? 0.0 : v / ys[t];
        } else {
            al[t] = 0.0;
        }
    }
    const double gamma = (bound <= 0 || YY[0][0] == 0.0 || SY[0][0] == 0.0) ? 1.0 : SY[0][0] / YY[0][0];
    OMM_UNROLL
    for (int t = M - 1; t >= 0; t--) {
        if (t < bound) {
            double v = -yg[t];
            OMM_UNROLL
            for (int u = 0; u < M; u++) {
                if (u < bound) v -= al[u] * YY[t][u];
            }
            v *= gamma;
            OMM_UNROLL
            for (int u = t + 1; u < M; u++) {
                if (u < bound) v += c[u] * SY[u][t];
            }
            c[t] = (ys[t] == 0.0) ? 0.0 : al[t] - v / ys[t];
        } else {
            c[t] = 0.0;
        }
    }
    OMM_UNROLL
    for (int t = 0; t < M; t++) { coef[t] = c[t]; coef[M + t] = -gamma * al[t]; }
    coef[2 * M] = gamma;
}

}  // namespace omm
