#pragma once
// ---------------------------------------------------------------------
// Statistics of Mode "--novelty" (src/mode_novelty.cpp): behavioural
// equivalence / novelty testing of optimization methods.
//
// Pure C++17, no dependency on the rest of the framework, so that every
// function here can be validated in isolation (src/test_novelty_stats.cpp,
// against scipy.stats and against brute-force reference computations).
//
// 1) BEHAVIOUR: a classifier two-sample test on per-run behavioural
//    fingerprints (Friedman 2003; Lopez-Paz & Oquab, ICLR 2017), with the
//    k-nearest-neighbour "same-class share" statistic (Schilling, JASA
//    1986; Henze, Ann. Stat. 1988):
//
//      Two methods A and B, n runs each, paired by run index (A_i, B_i).
//      The runs of different methods use independent seed streams, so the
//      pairing carries no information; it only keeps the neighbour pool
//      balanced. For every run x (pair o), the pool is every run except
//      BOTH members of pair o, i.e. n-1 runs of each method, and
//          share(x) = fraction of the k nearest pool runs (z-scored
//                     Euclidean distance) that come from x's own method.
//          S = mean of share(x) over the 2n runs.
//      Under H0 (A and B produce runs from the same distribution) the
//      labels are exchangeable, the pool is balanced, so E[S] = 1/2
//      EXACTLY for every n and k (no small-sample bias, unlike the plain
//      leave-one-out statistic whose pool holds n-1 vs n runs). S -> 1 when
//      the two run sets are fully separated.
//      Separation = 2S - 1: 0 = indistinguishable, 1 = fully separated.
//
//      Ties in distance (e.g. identical fingerprints of deterministic
//      runs) are resolved by EXPECTATION over a random tie-break: when the
//      k-th neighbour falls inside a group of equidistant runs, that group
//      contributes its same-class weight times (slots left / group weight).
//      An index-order tie-break would be biased (with all distances 0 it
//      would pick the first indices, all of one method, and report S = 1).
//
//      DIFFERENCE test: permutation test of S (random balanced relabelling
//      with a random pairing), p = (1 + #{S* >= S}) / (B + 1).
//      EQUIVALENCE: percentile upper bound of the separation from a PAIR
//      bootstrap (pairs resampled with replacement; all copies of the held-
//      out run's pair are excluded from its pool, so a run is never its own
//      neighbour). Methods are declared equivalent when that upper bound is
//      below a margin (two-one-sided-test logic, Schuirmann 1987: absence
//      of evidence of a difference is NOT taken as evidence of equivalence).
//      The design was chosen by simulation (Gaussian fingerprints, n = 30):
//      the permutation test holds its level and the bootstrap upper bound
//      is conservative at the margin (see test_novelty_stats.cpp, which
//      repeats that simulation on this exact implementation).
//
// 2) PERFORMANCE: Brunner-Munzel test (Brunner & Munzel, Biom. J. 2000) on
//    the final errors, i.e. on the probability of superiority
//        A = P(err_a < err_b) + 0.5 P(err_a = err_b)
//    (Vargha-Delaney A), with its rank-based variance (handles ties and
//    unequal variances), and an equivalence test (TOST) of
//        0.5 - delta < A < 0.5 + delta.
//    Validated against scipy.stats.brunnermunzel.
// ---------------------------------------------------------------------
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace optimsolution {
namespace novelty {

// =====================================================================
// Special functions
// =====================================================================

// ln Gamma(x), x > 0 (Lanczos, g = 7, n = 9; relative error ~1e-15).
inline double lnGamma(double x) {
    static const double c[9] = {0.99999999999980993, 676.5203681218851, -1259.1392167224028,
                                771.32342877765313, -176.61502916214059, 12.507343278686905,
                                -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7};
    if (x < 0.5) {   // reflection
        const double pi = 3.14159265358979323846;
        return std::log(pi / std::fabs(std::sin(pi * x))) - lnGamma(1.0 - x);
    }
    x -= 1.0;
    double a = c[0];
    const double t = x + 7.5;
    for (int i = 1; i < 9; ++i) a += c[i] / (x + (double)i);
    return 0.5 * std::log(2.0 * 3.14159265358979323846) + (x + 0.5) * std::log(t) - t + std::log(a);
}

// Continued fraction of the regularized incomplete beta function (modified
// Lentz, Numerical Recipes 6.4).
inline double betaContinuedFraction(double a, double b, double x) {
    const int maxIt = 500;
    const double eps = 1e-15, fpmin = 1e-300;
    const double qab = a + b, qap = a + 1.0, qam = a - 1.0;
    double c = 1.0, d = 1.0 - qab * x / qap;
    if (std::fabs(d) < fpmin) d = fpmin;
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m <= maxIt; ++m) {
        const int m2 = 2 * m;
        double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d; if (std::fabs(d) < fpmin) d = fpmin;
        c = 1.0 + aa / c; if (std::fabs(c) < fpmin) c = fpmin;
        d = 1.0 / d; h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d; if (std::fabs(d) < fpmin) d = fpmin;
        c = 1.0 + aa / c; if (std::fabs(c) < fpmin) c = fpmin;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < eps) break;
    }
    return h;
}

// Regularized incomplete beta I_x(a, b), a, b > 0, 0 <= x <= 1.
inline double incompleteBeta(double a, double b, double x) {
    if (!(x > 0.0)) return 0.0;
    if (!(x < 1.0)) return 1.0;
    const double lbt = lnGamma(a + b) - lnGamma(a) - lnGamma(b) + a * std::log(x) + b * std::log1p(-x);
    const double bt = std::exp(lbt);
    if (x < (a + 1.0) / (a + b + 2.0)) return bt * betaContinuedFraction(a, b, x) / a;
    return 1.0 - bt * betaContinuedFraction(b, a, 1.0 - x) / b;
}

// Upper tail P(T > t) of Student's t with df > 0 degrees of freedom
// (df may be non-integer, as with the Welch-Satterthwaite df of the
// Brunner-Munzel test). df = +inf -> standard normal.
inline double studentTSf(double t, double df) {
    if (std::isnan(t) || std::isnan(df) || !(df > 0.0)) return std::numeric_limits<double>::quiet_NaN();
    if (std::isinf(t)) return t > 0.0 ? 0.0 : 1.0;
    if (std::isinf(df) || df > 1e7) return 0.5 * std::erfc(t / std::sqrt(2.0));
    const double x = df / (df + t * t);
    const double tail = 0.5 * incompleteBeta(0.5 * df, 0.5, x);   // P(|T| > |t|) / 2
    return t >= 0.0 ? tail : 1.0 - tail;
}

// log of the binomial coefficient C(n, k).
inline double lnChoose(int n, int k) {
    if (k < 0 || k > n) return -std::numeric_limits<double>::infinity();
    return lnGamma(n + 1.0) - lnGamma(k + 1.0) - lnGamma(n - k + 1.0);
}

// Average ranks (1-based; ties share the mean of their positions). NaN is
// treated as +infinity (worse than every real value) so that a diverged run
// still has a well-defined rank.
inline std::vector<double> midRanks(const std::vector<double>& v) {
    const size_t n = v.size();
    auto key = [&](size_t i) { return std::isnan(v[i]) ? std::numeric_limits<double>::infinity() : v[i]; };
    std::vector<size_t> idx(n);
    std::iota(idx.begin(), idx.end(), (size_t)0);
    std::stable_sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return key(a) < key(b); });
    std::vector<double> r(n);
    for (size_t i = 0; i < n;) {
        size_t j = i;
        while (j + 1 < n && key(idx[j + 1]) == key(idx[i])) ++j;
        const double avg = 0.5 * (double)(i + j) + 1.0;
        for (size_t t = i; t <= j; ++t) r[idx[t]] = avg;
        i = j + 1;
    }
    return r;
}

// =====================================================================
// Performance: Brunner-Munzel test + TOST on the probability of superiority
// =====================================================================
struct BrunnerMunzel {
    bool   valid = false;
    double A = std::numeric_limits<double>::quiet_NaN();   // P(x < y) + 0.5 P(x = y): x "smaller" (better) than y
    double se = std::numeric_limits<double>::quiet_NaN();  // standard error of A
    double df = std::numeric_limits<double>::quiet_NaN();
    double statistic = std::numeric_limits<double>::quiet_NaN();   // scipy's W (positive when x tends to be smaller)
    double pTwoSided = std::numeric_limits<double>::quiet_NaN();
    // degenerate zero-variance cases, handled exactly (scipy returns nan there)
    bool   allTied = false;        // every value of x and y identical
    bool   separated = false;      // complete separation, no overlap
};

// Brunner-Munzel test of H0: A = 1/2, two-sided, t approximation; statistic,
// df and p match scipy.stats.brunnermunzel(x, y, distribution="t").
//   A = P(X < Y) + 0.5 P(X = Y) = (mean pooled rank of y - (ny + 1)/2) / nx
//   statistic = (A - 1/2) / se,  se = sqrt(nx Sx + ny Sy) / (nx ny)
// (algebraically identical to scipy's  nx ny (Rbar_y - Rbar_x) /
// ((nx + ny) sqrt(nx Sx + ny Sy)), since Rbar_y - Rbar_x = (nx+ny)(A - 1/2)).
// The sign follows scipy: positive when x tends to be SMALLER than y. With
// errors to minimize, A > 1/2 means x is the better sample.
// scipy returns nan in the zero-variance cases; they are resolved exactly
// here (see below).
inline BrunnerMunzel brunnerMunzel(const std::vector<double>& x, const std::vector<double>& y) {
    BrunnerMunzel r;
    const size_t nx = x.size(), ny = y.size();
    if (nx < 2 || ny < 2) return r;
    std::vector<double> all(x);
    all.insert(all.end(), y.begin(), y.end());
    const std::vector<double> rc = midRanks(all);
    const std::vector<double> rx = midRanks(x), ry = midRanks(y);
    double mcx = 0.0, mcy = 0.0;
    for (size_t i = 0; i < nx; ++i) mcx += rc[i];
    for (size_t j = 0; j < ny; ++j) mcy += rc[nx + j];
    mcx /= (double)nx;
    mcy /= (double)ny;
    double Sx = 0.0, Sy = 0.0;
    for (size_t i = 0; i < nx; ++i) {
        const double d = rc[i] - rx[i] - mcx + 0.5 * ((double)nx + 1.0);
        Sx += d * d;
    }
    for (size_t j = 0; j < ny; ++j) {
        const double d = rc[nx + j] - ry[j] - mcy + 0.5 * ((double)ny + 1.0);
        Sy += d * d;
    }
    Sx /= (double)(nx - 1);
    Sy /= (double)(ny - 1);
    r.A = (mcy - 0.5 * ((double)ny + 1.0)) / (double)nx;
    const double dnx = (double)nx, dny = (double)ny;
    const double v = dnx * Sx + dny * Sy;
    r.valid = true;
    // Degenerate cases: with zero variance every x placement and every y
    // placement is constant, which only happens when all values are tied
    // (A = 1/2) or the samples are completely separated (A = 0 or 1).
    if (!(v > 0.0)) {
        r.se = 0.0;
        if (std::fabs(r.A - 0.5) < 1e-12) {
            r.allTied = true;
            r.statistic = 0.0;
            r.pTwoSided = 1.0;
        } else {
            r.separated = true;
            r.statistic = (r.A > 0.5 ? 1.0 : -1.0) * std::numeric_limits<double>::infinity();
            // exact permutation probability of a complete separation in the
            // observed direction, doubled (two-sided)
            r.pTwoSided = std::min(1.0, 2.0 * std::exp(-lnChoose((int)(nx + ny), (int)nx)));
        }
        return r;
    }
    r.se = std::sqrt(v) / (dnx * dny);
    r.statistic = (r.A - 0.5) / r.se;
    r.df = v * v / ((dnx * Sx) * (dnx * Sx) / (dnx - 1.0) + (dny * Sy) * (dny * Sy) / (dny - 1.0));
    r.pTwoSided = std::min(1.0, 2.0 * studentTSf(std::fabs(r.statistic), r.df));
    return r;
}

// TOST p-value for equivalence  0.5 - delta < A < 0.5 + delta  (delta in
// (0, 0.5)). Equivalence is concluded at level alpha when p < alpha.
inline double tostPValue(const BrunnerMunzel& b, double delta) {
    if (!b.valid) return std::numeric_limits<double>::quiet_NaN();
    if (b.allTied) return 0.0;      // identical samples: A = 1/2 with no uncertainty
    if (b.separated) return 1.0;    // completely separated: A = 0 or 1, never equivalent
    const double lo = 0.5 - delta, hi = 0.5 + delta;
    const double pLo = studentTSf((b.A - lo) / b.se, b.df);   // H01: A <= lo
    const double pHi = studentTSf((hi - b.A) / b.se, b.df);   // H02: A >= hi
    return std::max(pLo, pHi);
}

// =====================================================================
// Behaviour: balanced k-NN same-class share
// =====================================================================

// splitmix64: seed mixing for the deterministic, thread-independent RNG
// streams of the permutation / bootstrap replicates.
inline std::uint64_t splitmix64(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}
inline std::uint64_t fnv1a(const std::string& s) {
    std::uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ULL; }
    return h;
}

// Neighbour structure of 2n points: for every point the other points in
// increasing distance, grouped into runs of EXACTLY equal distance.
struct NeighbourIndex {
    int N = 0;                                   // number of points (2n)
    std::vector<std::vector<int>> order;         // order[i]: the other points, nearest first
    std::vector<std::vector<int>> groupEnd;      // groupEnd[i][g]: one past the last position of group g in order[i]
};

// Builds the z-scored Euclidean neighbour index of the rows of X (all rows
// the same length). Standardization uses the pooled mean / SD of the rows
// (label-blind, so permutation-invariant); constant columns are dropped.
// Returns the number of columns that were used (0 = every column constant:
// all distances are 0 and every point is tied with every other one).
inline int buildNeighbourIndex(const std::vector<std::vector<double>>& X, NeighbourIndex& nb) {
    const int N = (int)X.size();
    nb.N = N;
    nb.order.assign((size_t)N, {});
    nb.groupEnd.assign((size_t)N, {});
    if (N == 0) return 0;
    const size_t F = X[0].size();
    std::vector<double> mu(F, 0.0), sd(F, 0.0);
    for (const auto& r : X) for (size_t f = 0; f < F; ++f) mu[f] += r[f];
    for (auto& m : mu) m /= (double)N;
    for (const auto& r : X) for (size_t f = 0; f < F; ++f) { const double d = r[f] - mu[f]; sd[f] += d * d; }
    std::vector<size_t> cols;
    for (size_t f = 0; f < F; ++f) {
        sd[f] = std::sqrt(sd[f] / (double)N);
        // relative test: a column is constant when its spread is negligible
        // compared with its magnitude (round-off differences are not signal)
        if (sd[f] > 1e-12 * std::max(1.0, std::fabs(mu[f]))) cols.push_back(f);
    }
    std::vector<std::vector<double>> Z((size_t)N, std::vector<double>(cols.size()));
    for (int i = 0; i < N; ++i)
        for (size_t c = 0; c < cols.size(); ++c) Z[(size_t)i][c] = (X[(size_t)i][cols[c]] - mu[cols[c]]) / sd[cols[c]];
    std::vector<std::vector<double>> D((size_t)N, std::vector<double>((size_t)N, 0.0));
    for (int i = 0; i < N; ++i)
        for (int j = i + 1; j < N; ++j) {
            double s = 0.0;
            for (size_t c = 0; c < cols.size(); ++c) { const double d = Z[(size_t)i][c] - Z[(size_t)j][c]; s += d * d; }
            D[(size_t)i][(size_t)j] = D[(size_t)j][(size_t)i] = s;   // squared distance: same order, exact ties kept
        }
    for (int i = 0; i < N; ++i) {
        auto& o = nb.order[(size_t)i];
        o.reserve((size_t)N - 1);
        for (int j = 0; j < N; ++j) if (j != i) o.push_back(j);
        const auto& Di = D[(size_t)i];
        std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return Di[(size_t)a] < Di[(size_t)b]; });
        auto& g = nb.groupEnd[(size_t)i];
        for (size_t p = 0; p < o.size();) {
            size_t q = p;
            while (q + 1 < o.size() && Di[(size_t)o[q + 1]] == Di[(size_t)o[p]]) ++q;
            g.push_back((int)(q + 1));
            p = q + 1;
        }
    }
    return (int)cols.size();
}

// Same-class share statistic S.
//   label[i]  : 0/1 (method of point i)
//   pairId[i] : pair of point i (both members of a pair excluded from i's pool)
//   mult      : nullptr, or the multiplicity of every pair id (pair
//               bootstrap); a point's weight is mult[pairId[i]].
// Ties at the k-th neighbour are resolved by expectation (see the header).
// If the pool holds less than k weight, the share is taken over what there is.
inline double sameShare(const NeighbourIndex& nb, const std::vector<int>& label, const std::vector<int>& pairId,
                        const std::vector<int>* mult, int k) {
    const int N = nb.N;
    double num = 0.0, den = 0.0;
    for (int i = 0; i < N; ++i) {
        const double wi = mult ? (double)(*mult)[(size_t)pairId[(size_t)i]] : 1.0;
        if (wi <= 0.0) continue;
        const auto& o = nb.order[(size_t)i];
        const auto& ge = nb.groupEnd[(size_t)i];
        double need = (double)k, same = 0.0;
        size_t start = 0;
        for (size_t g = 0; g < ge.size() && need > 0.0; ++g) {
            const size_t end = (size_t)ge[g];
            double W = 0.0, Ws = 0.0;
            for (size_t p = start; p < end; ++p) {
                const int j = o[p];
                if (pairId[(size_t)j] == pairId[(size_t)i]) continue;
                const double wj = mult ? (double)(*mult)[(size_t)pairId[(size_t)j]] : 1.0;
                if (wj <= 0.0) continue;
                W += wj;
                if (label[(size_t)j] == label[(size_t)i]) Ws += wj;
            }
            start = end;
            if (W <= 0.0) continue;
            if (W <= need) { same += Ws; need -= W; }
            else { same += Ws * (need / W); need = 0.0; }
        }
        const double taken = (double)k - need;
        if (taken <= 0.0) continue;   // empty pool (cannot happen for n >= 2 without bootstrap)
        num += wi * (same / taken);
        den += wi;
    }
    return den > 0.0 ? num / den : std::numeric_limits<double>::quiet_NaN();
}

// Observed statistic and its permutation / bootstrap replicates for ONE
// two-sample comparison (points 0..n-1 = method A, n..2n-1 = method B,
// point i and point n+i form pair i).
struct BehaviourTest {
    bool   valid = false;
    int    n = 0, k = 0, columns = 0;
    double S = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> perm;   // S under B_perm random relabellings
    std::vector<double> boot;   // S under B_boot pair-bootstrap resamples
};

// Effective k: odd is not required (ties are handled exactly), but k must
// leave room in the pool (2n - 2 points); k >= 1.
inline int effectiveK(int k, int n) {
    return std::max(1, std::min(k, 2 * n - 2));
}

inline BehaviourTest behaviourTest(const std::vector<std::vector<double>>& A, const std::vector<std::vector<double>>& B,
                                   int k, int nPerm, int nBoot, std::uint64_t seed) {
    BehaviourTest t;
    const int n = (int)std::min(A.size(), B.size());
    if (n < 3) return t;
    std::vector<std::vector<double>> X;
    X.reserve(2 * (size_t)n);
    for (int i = 0; i < n; ++i) X.push_back(A[(size_t)i]);
    for (int i = 0; i < n; ++i) X.push_back(B[(size_t)i]);
    NeighbourIndex nb;
    t.columns = buildNeighbourIndex(X, nb);
    t.n = n;
    t.k = effectiveK(k, n);
    std::vector<int> label(2 * (size_t)n), pairId(2 * (size_t)n);
    for (int i = 0; i < n; ++i) { label[(size_t)i] = 0; label[(size_t)(n + i)] = 1; pairId[(size_t)i] = pairId[(size_t)(n + i)] = i; }
    t.S = sameShare(nb, label, pairId, nullptr, t.k);

    // permutation replicates: random order of the 2n points; the first n get
    // label 0 and pair ids 0..n-1, the last n label 1 and pair ids 0..n-1
    std::mt19937_64 rp(splitmix64(seed ^ 0x5045524DULL));
    std::vector<int> perm(2 * (size_t)n), lab(2 * (size_t)n), pid(2 * (size_t)n);
    std::iota(perm.begin(), perm.end(), 0);
    t.perm.reserve((size_t)std::max(0, nPerm));
    for (int b = 0; b < nPerm; ++b) {
        std::shuffle(perm.begin(), perm.end(), rp);
        for (int q = 0; q < n; ++q) {
            lab[(size_t)perm[(size_t)q]] = 0;       pid[(size_t)perm[(size_t)q]] = q;
            lab[(size_t)perm[(size_t)(n + q)]] = 1; pid[(size_t)perm[(size_t)(n + q)]] = q;
        }
        t.perm.push_back(sameShare(nb, lab, pid, nullptr, t.k));
    }
    // pair-bootstrap replicates
    std::mt19937_64 rb(splitmix64(seed ^ 0x424F4F54ULL));
    std::uniform_int_distribution<int> pick(0, n - 1);
    std::vector<int> mult((size_t)n);
    t.boot.reserve((size_t)std::max(0, nBoot));
    for (int b = 0; b < nBoot; ++b) {
        std::fill(mult.begin(), mult.end(), 0);
        for (int q = 0; q < n; ++q) ++mult[(size_t)pick(rb)];
        t.boot.push_back(sameShare(nb, label, pairId, &mult, t.k));
    }
    t.valid = true;
    return t;
}

// =====================================================================
// Graded behavioural distance: energy coefficient
// =====================================================================
// The k-NN statistic is the right TEST (exact level, interpretable margin),
// but it saturates: once two run sets can be told apart, S = 1 whatever the
// distance between them, so it cannot say HOW different two methods are.
// For that (distance matrix, clustering, nearest reference) the energy
// coefficient of homogeneity is used (Szekely & Rizzo, J. Stat. Plann.
// Inference 143, 2013):
//     H = E / (2 E|A - B|),   E = 2 E|A - B| - E|A - A'| - E|B - B'|
// H = 0 iff the two distributions are equal, H -> 1 as they separate; it
// keeps growing with the distance between the run sets long after the k-NN
// statistic has reached 1 (checked in test_novelty_stats.cpp: H increases
// strictly with the distance of two fully separated clusters while their S
// stays at 1). Unbiased (U-statistic) within-
// sample means, so H can be slightly negative for equal distributions.
// Distances are Euclidean after standardizing every column with the GIVEN
// mean / SD (the same scale for every pair, so H values are comparable
// across pairs); columns with sd <= 0 are ignored.
inline double energyCoefficient(const std::vector<std::vector<double>>& A, const std::vector<std::vector<double>>& B,
                                const std::vector<double>& mu, const std::vector<double>& sd) {
    const size_t na = A.size(), nb = B.size();
    if (na < 2 || nb < 2) return std::numeric_limits<double>::quiet_NaN();
    const size_t F = mu.size();
    auto dist = [&](const std::vector<double>& x, const std::vector<double>& y) {
        double s = 0.0;
        for (size_t f = 0; f < F; ++f) {
            if (!(sd[f] > 0.0)) continue;
            const double d = (x[f] - y[f]) / sd[f];
            s += d * d;
        }
        return std::sqrt(s);
    };
    double ab = 0.0, aa = 0.0, bb = 0.0;
    for (size_t i = 0; i < na; ++i) for (size_t j = 0; j < nb; ++j) ab += dist(A[i], B[j]);
    for (size_t i = 0; i < na; ++i) for (size_t j = i + 1; j < na; ++j) aa += dist(A[i], A[j]);
    for (size_t i = 0; i < nb; ++i) for (size_t j = i + 1; j < nb; ++j) bb += dist(B[i], B[j]);
    ab /= (double)(na * nb);
    aa /= 0.5 * (double)(na * (na - 1));
    bb /= 0.5 * (double)(nb * (nb - 1));
    if (!(ab > 0.0)) return 0.0;   // every point identical: no difference
    return (2.0 * ab - aa - bb) / (2.0 * ab);
}

// Column mean / SD (population) of a set of rows; used for the common scale
// of energyCoefficient().
inline void columnScale(const std::vector<const std::vector<double>*>& rows, size_t F,
                        std::vector<double>& mu, std::vector<double>& sd) {
    mu.assign(F, 0.0);
    sd.assign(F, 0.0);
    if (rows.empty()) return;
    for (const auto* r : rows) for (size_t f = 0; f < F; ++f) mu[f] += (*r)[f];
    for (auto& m : mu) m /= (double)rows.size();
    for (const auto* r : rows) for (size_t f = 0; f < F; ++f) { const double d = (*r)[f] - mu[f]; sd[f] += d * d; }
    for (size_t f = 0; f < F; ++f) {
        sd[f] = std::sqrt(sd[f] / (double)rows.size());
        if (!(sd[f] > 1e-12 * std::max(1.0, std::fabs(mu[f])))) sd[f] = 0.0;   // constant column
    }
}

// Separation (2S - 1) of the observed labelling only (no replicates): used
// for the per-feature profile of a pair.
inline double separationOnly(const std::vector<std::vector<double>>& A, const std::vector<std::vector<double>>& B, int k) {
    const int n = (int)std::min(A.size(), B.size());
    if (n < 3) return std::numeric_limits<double>::quiet_NaN();
    std::vector<std::vector<double>> X;
    for (int i = 0; i < n; ++i) X.push_back(A[(size_t)i]);
    for (int i = 0; i < n; ++i) X.push_back(B[(size_t)i]);
    NeighbourIndex nb;
    buildNeighbourIndex(X, nb);
    std::vector<int> label(2 * (size_t)n), pairId(2 * (size_t)n);
    for (int i = 0; i < n; ++i) { label[(size_t)i] = 0; label[(size_t)(n + i)] = 1; pairId[(size_t)i] = pairId[(size_t)(n + i)] = i; }
    return 2.0 * sameShare(nb, label, pairId, nullptr, effectiveK(k, n)) - 1.0;
}

// Permutation p-value of an observed statistic (one-sided, large = more
// separated). A small tolerance absorbs round-off in equal sums.
inline double permutationP(double obs, const std::vector<double>& reps) {
    if (std::isnan(obs) || reps.empty()) return std::numeric_limits<double>::quiet_NaN();
    size_t ge = 0;
    for (double v : reps) if (v >= obs - 1e-12) ++ge;
    return (1.0 + (double)ge) / (1.0 + (double)reps.size());
}

// Upper (1 - alpha) percentile of the replicates (order statistic
// ceil((1 - alpha) * B), 1-based).
inline double upperPercentile(std::vector<double> reps, double alpha) {
    if (reps.empty()) return std::numeric_limits<double>::quiet_NaN();
    std::sort(reps.begin(), reps.end());
    const double B = (double)reps.size();
    long long idx = (long long)std::ceil((1.0 - alpha) * B) - 1;
    idx = std::max(0LL, std::min((long long)reps.size() - 1, idx));
    return reps[(size_t)idx];
}
// Lower alpha percentile, the mirror order statistic of upperPercentile().
inline double lowerPercentile(std::vector<double> reps, double alpha) {
    if (reps.empty()) return std::numeric_limits<double>::quiet_NaN();
    std::sort(reps.begin(), reps.end());
    const long long B = (long long)reps.size();
    long long idx = B - (long long)std::ceil((1.0 - alpha) * (double)B);
    idx = std::max(0LL, std::min(B - 1, idx));
    return reps[(size_t)idx];
}

// Upper confidence bound of the SEPARATION (2S - 1) used for equivalence:
// the larger of the percentile bound and the basic ("reflected") bound
//     percentile:  2 q_{1-a}(S*) - 1
//     basic:       2 sepObs - (2 q_a(S*) - 1)
// Why both: when the two methods differ, the pair-bootstrap distribution of
// S is shifted DOWN (duplicated pairs leave fewer distinct neighbours), so the
// percentile bound alone can fall below the estimate itself. Simulated at the
// margin (Gaussian fingerprints, separation = margin, alpha = 0.05) the
// percentile bound alone claimed equivalence in 19% of the samples with
// n = 5 runs per method (<= 1% for n >= 10); the basic bound corrects the
// shift, and the larger of the two stays at the nominal rate (5.2% at n = 5,
// <= 0.5% at n >= 10). The mode additionally never claims equivalence with
// fewer than kMinRunsForEquivalence runs per method.
constexpr int kMinRunsForEquivalence = 10;
inline double separationUpperBound(double sObs, const std::vector<double>& bootS, double alpha) {
    if (std::isnan(sObs) || bootS.empty()) return std::numeric_limits<double>::quiet_NaN();
    const double sep = 2.0 * sObs - 1.0;
    const double pct = 2.0 * upperPercentile(bootS, alpha) - 1.0;
    const double basic = 2.0 * sep - (2.0 * lowerPercentile(bootS, alpha) - 1.0);
    // the separation cannot exceed 1 (the basic bound can); capping changes no
    // decision, since every margin is < 1
    return std::min(1.0, std::max(pct, basic));
}

} // namespace novelty
} // namespace optimsolution
