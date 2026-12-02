// Self-test of the statistics of Mode "--novelty" (include/novelty_stats.h).
//
//   1. Student t upper tail vs scipy.stats.t.sf (reference values below were
//      computed with scipy 1.18).
//   2. Brunner-Munzel statistic / p-value vs scipy.stats.brunnermunzel
//      (distribution="t"), with and without ties, plus the exact handling of
//      the two zero-variance cases scipy leaves as nan.
//   3. The same-class share S vs an independent brute-force computation
//      (Monte Carlo over random tie-breaks, on data with many exact ties).
//   4. Exact properties: identical fingerprints -> S = 1/2, separation 0;
//      fully separated clusters -> S = 1; the mean of S over ALL balanced
//      relabellings of any fixed geometry is exactly 1/2 (unbiased under H0).
//   5. Calibration by simulation on this exact implementation (Gaussian
//      fingerprints, 70 features, 5 informative; n = 10 -- the smallest run
//      count for which the mode claims equivalence -- and n = 30): under H0 the mean of S is
//      1/2 and the permutation test holds its level; at the equivalence
//      margin the bootstrap upper bound claims equivalence in at most
//      ~alpha of the samples (false-equivalence rate).
//
// Build: cmake -DOPTIMSOLUTION_BUILD_TESTS=ON ... (target novelty_stats_selftest).
// Run:   novelty_stats_selftest [--quick]   (exit code 0 = everything as expected)
#include "novelty_stats.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace optimsolution::novelty;

static int g_fail = 0;
static void check(bool ok, const char* what, double got, double want) {
    if (!ok) { ++g_fail; std::printf("  FAIL %-46s got %.12g want %.12g\n", what, got, want); }
}
static bool close(double a, double b, double rel, double abs_ = 1e-300) {
    return std::fabs(a - b) <= rel * std::max(std::fabs(a), std::fabs(b)) + abs_;
}

struct TRef { double t, df, sf; };
static const TRef kT[] = {
    {-3.0, 1.0, 0.89758361765043326},
    {-3.0, 2.5, 0.96371195222548411},
    {-3.0, 7.3, 0.99050972448843322},
    {-3.0, 30.0, 0.99730501796717408},
    {-3.0, 57.9, 0.99801165350744314},
    {-3.0, 1000.0, 0.99861664547788087},
    {-0.7, 1.0, 0.69440011221421472},
    {-0.7, 2.5, 0.72829752840522599},
    {-0.7, 7.3, 0.74719142990687082},
    {-0.7, 30.0, 0.75533977825016418},
    {-0.7, 57.9, 0.7566347704718368},
    {-0.7, 1000.0, 0.75795494300369881},
    {0.0, 1.0, 0.5},
    {0.0, 2.5, 0.5},
    {0.0, 7.3, 0.5},
    {0.0, 30.0, 0.5},
    {0.0, 57.9, 0.5},
    {0.0, 1000.0, 0.5},
    {0.3, 1.0, 0.40722642092225769},
    {0.3, 2.5, 0.39367118574759863},
    {0.3, 7.3, 0.38627026808985498},
    {0.3, 30.0, 0.38312305264217639},
    {0.3, 57.9, 0.38262579664777474},
    {0.3, 1000.0, 0.38211975208362203},
    {1.0, 1.0, 0.25000000000000006},
    {1.0, 2.5, 0.20203051363913682},
    {1.0, 7.3, 0.17464922822655723},
    {1.0, 30.0, 0.16265430771301509},
    {1.0, 57.9, 0.16073576302762613},
    {1.0, 1000.0, 0.15877620904233627},
    {1.96, 1.0, 0.15017144588801656},
    {1.96, 2.5, 0.081473782236407027},
    {1.96, 7.3, 0.044561436050009257},
    {1.96, 30.0, 0.029671156448025246},
    {1.96, 57.9, 0.027407260014821355},
    {1.96, 1000.0, 0.025136592477874368},
    {2.5, 1.0, 0.12111894159084341},
    {2.5, 2.5, 0.0522849815390777},
    {2.5, 7.3, 0.019825117332800214},
    {2.5, 30.0, 0.0090578245340333444},
    {2.5, 57.9, 0.0076371684364489921},
    {2.5, 1000.0, 0.0062892839005454036},
    {4.0, 1.0, 0.077979130377369324},
    {4.0, 2.5, 0.019506487920659125},
    {4.0, 7.3, 0.0023811835821635542},
    {4.0, 30.0, 0.00019092281804187819},
    {4.0, 57.9, 9.1000393792819089e-05},
    {4.0, 1000.0, 3.4004959604390817e-05},
    {8.0, 1.0, 0.039583424160565546},
    {8.0, 2.5, 0.0038283220655217234},
    {8.0, 7.3, 3.6309866040957217e-05},
    {8.0, 30.0, 3.1329112378503795e-09},
    {8.0, 57.9, 3.0974792460754282e-11},
    {8.0, 1000.0, 1.7133307411957489e-15},
};

struct BMRef { std::vector<double> x, y; double stat, p, A; };
static const std::vector<BMRef>& bmRefs() {
    static const std::vector<BMRef> r = {
        { {2.041,-2.556,0.418,-0.568,-0.453,-0.216,-2.02,-0.232,-0.865,3.323,0.226,-0.353}, {-0.063,-0.836,-1.61,-0.282,1.464,0.023,2.416,0.1,0.549,3.592,1.59,-0.51,0.134,1.581,4.37}, 1.6354563875495156, 0.11602338099880453, 0.67777777777777781 },
        { {1.0,2.0,2.0,3.0,3.0,3.0,4.0,5.0,5.0,9.0}, {2.0,3.0,3.0,4.0,4.0,6.0,6.0,6.0,7.0,8.0,8.0}, 1.7337449589838601, 0.10041845295600893, 0.70909090909090911 },
        { {0.5832,0.6144,7.4233,0.1698,0.558,5.842,3.1922,1.2009,3.8198,0.0035,7.7107,0.1467,0.0355,1.7383,4.0596,0.4108,0.1162,1.0536,0.8999,16.6298,4.4585,1.4735,9.2375,0.663,0.157,3.2159,3.2062,0.6507,0.209,1.5814}, {0.0152,8.8485,5.9461,0.0839,2.5161,0.3236,10.1193,0.0381,0.3574,9.1996,22.484,0.0297,0.8219,4.2889,0.6581,53.5856,0.2055,4.5225,0.2734,37.0373,2.1312,1.0571,0.0716,64.3059,10.0298,10.0455,21.6664,4.4748,0.6197,0.4491}, 1.0864019309780026, 0.28309891281644722, 0.58333333333333337 },
        { {1e-08,1e-08,1e-08,1e-08,1e-08,1e-08,1e-08,1e-08,1e-08,1e-08,1e-08,1e-08,1e-08,1e-08,1e-08,1e-08,1e-08,1e-08,1e-08,1e-08,0.5,0.7,1.2,3.0,0.1}, {1e-08,1e-08,1e-08,1e-08,1e-08,1e-08,1e-08,1e-08,1e-08,1e-08,1.36,0.737,1.179,1.339,1.338,1.046,1.109,0.396,0.99,0.251,0.961,1.072,1.548,0.787,0.039}, 3.0874930493110169, 0.0034034190398056631, 0.70720000000000005 },
    };
    return r;
}

// brute force S: random tie-breaking, averaged over many repetitions
static double bruteShare(const std::vector<std::vector<double>>& X, const std::vector<int>& label,
                         const std::vector<int>& pairId, int k, int reps, std::mt19937_64& rng) {
    const int N = (int)X.size();
    const size_t F = X[0].size();
    // z-score like buildNeighbourIndex
    std::vector<double> mu(F, 0.0), sd(F, 0.0);
    for (auto& r : X) for (size_t f = 0; f < F; ++f) mu[f] += r[f];
    for (auto& m : mu) m /= N;
    for (auto& r : X) for (size_t f = 0; f < F; ++f) sd[f] += (r[f] - mu[f]) * (r[f] - mu[f]);
    for (auto& s : sd) s = std::sqrt(s / N);
    auto dist = [&](int a, int b) {
        double s = 0.0;
        for (size_t f = 0; f < F; ++f) {
            if (!(sd[f] > 1e-12 * std::max(1.0, std::fabs(mu[f])))) continue;
            const double d = (X[a][f] - X[b][f]) / sd[f];
            s += d * d;
        }
        return s;
    };
    double tot = 0.0;
    for (int rep = 0; rep < reps; ++rep) {
        double S = 0.0;
        for (int i = 0; i < N; ++i) {
            std::vector<std::pair<double, double>> c;   // (distance, random key)
            std::vector<int> who;
            for (int j = 0; j < N; ++j) if (j != i && pairId[j] != pairId[i]) who.push_back(j);
            std::shuffle(who.begin(), who.end(), rng);
            std::stable_sort(who.begin(), who.end(), [&](int a, int b) { return dist(i, a) < dist(i, b); });
            int same = 0;
            for (int q = 0; q < k; ++q) if (label[who[q]] == label[i]) ++same;
            S += (double)same / k;
        }
        tot += S / N;
    }
    return tot / reps;
}

int main(int argc, char** argv) {
    const bool quick = (argc > 1 && std::strcmp(argv[1], "--quick") == 0);

    // ---- 1. Student t ----
    std::printf("[1] Student t upper tail vs scipy\n");
    double worst = 0.0;
    for (const auto& r : kT) {
        const double v = studentTSf(r.t, r.df);
        worst = std::max(worst, std::fabs(v - r.sf) / std::max(1e-300, std::fabs(r.sf)));
        check(close(v, r.sf, 1e-9), "t.sf", v, r.sf);
    }
    std::printf("    max relative error %.3g over %zu values\n", worst, sizeof(kT) / sizeof(kT[0]));

    // ---- 2. Brunner-Munzel ----
    std::printf("[2] Brunner-Munzel vs scipy\n");
    for (const auto& r : bmRefs()) {
        const BrunnerMunzel b = brunnerMunzel(r.x, r.y);
        std::printf("    W = %.12f (scipy %.12f)  p = %.12f (scipy %.12f)  A = %.6f (%.6f)\n",
                    b.statistic, r.stat, b.pTwoSided, r.p, b.A, r.A);
        check(close(b.statistic, r.stat, 1e-10), "BM statistic", b.statistic, r.stat);
        check(close(b.pTwoSided, r.p, 1e-8), "BM p-value", b.pTwoSided, r.p);
        check(close(b.A, r.A, 1e-12), "BM A", b.A, r.A);
    }
    {   // zero-variance cases
        const BrunnerMunzel same = brunnerMunzel({1e-8, 1e-8, 1e-8, 1e-8}, {1e-8, 1e-8, 1e-8});
        check(same.valid && same.allTied && same.pTwoSided == 1.0 && same.A == 0.5, "BM all tied", same.pTwoSided, 1.0);
        check(tostPValue(same, 0.1) == 0.0, "TOST all tied", tostPValue(same, 0.1), 0.0);
        const BrunnerMunzel sep = brunnerMunzel({1, 2, 3, 4, 5}, {6, 7, 8, 9, 10, 11});
        const double want = 2.0 / 462.0;   // 2 / C(11, 5)
        check(sep.valid && sep.separated && close(sep.pTwoSided, want, 1e-12) && sep.A == 1.0, "BM separated", sep.pTwoSided, want);
        check(tostPValue(sep, 0.4) == 1.0, "TOST separated", tostPValue(sep, 0.4), 1.0);
    }
    {   // TOST: equal-distribution large samples are equivalent, shifted ones are not
        std::mt19937_64 g(11);
        std::normal_distribution<double> N(0.0, 1.0);
        std::vector<double> a(400), b(400), c(400);
        for (auto& v : a) v = N(g);
        for (auto& v : b) v = N(g);
        for (auto& v : c) v = N(g) + 1.0;
        const double pe = tostPValue(brunnerMunzel(a, b), 0.1), pn = tostPValue(brunnerMunzel(a, c), 0.1);
        check(pe < 0.05, "TOST equal samples (n=400)", pe, 0.05);
        check(pn > 0.5, "TOST shifted samples", pn, 1.0);
    }

    // ---- 3. S vs brute force on data with exact ties ----
    std::printf("[3] same-class share vs brute force (ties)\n");
    {
        std::mt19937_64 g(5);
        std::uniform_int_distribution<int> I(0, 2);
        for (int trial = 0; trial < 4; ++trial) {
            const int n = 7 + trial;
            std::vector<std::vector<double>> X;
            for (int i = 0; i < 2 * n; ++i) {
                std::vector<double> r(3);
                for (auto& v : r) v = (double)I(g) + (i >= n && trial % 2 ? 0.5 * I(g) : 0.0);
                X.push_back(r);
            }
            std::vector<int> label(2 * n), pid(2 * n);
            for (int i = 0; i < n; ++i) { label[i] = 0; label[n + i] = 1; pid[i] = pid[n + i] = i; }
            NeighbourIndex nb;
            buildNeighbourIndex(X, nb);
            const int k = 3 + trial % 3;
            const double s = sameShare(nb, label, pid, nullptr, k);
            const double bf = bruteShare(X, label, pid, k, quick ? 2000 : 20000, g);
            std::printf("    n=%d k=%d  S=%.5f  brute=%.5f\n", n, k, s, bf);
            check(std::fabs(s - bf) < (quick ? 0.01 : 0.003), "S vs brute force", s, bf);
        }
    }

    // ---- 4. exact properties ----
    std::printf("[4] exact properties\n");
    {
        std::vector<std::vector<double>> A(10, std::vector<double>(6, 0.25)), B = A;
        BehaviourTest t = behaviourTest(A, B, 5, 199, 199, 1);
        check(t.valid && t.columns == 0 && std::fabs(t.S - 0.5) < 1e-15, "identical fingerprints: S = 1/2", t.S, 0.5);
        const double ub = separationUpperBound(t.S, t.boot, 0.05);
        check(std::fabs(ub) < 1e-12, "identical fingerprints: separation UB = 0", ub, 0.0);
        check(permutationP(t.S, t.perm) == 1.0, "identical fingerprints: p = 1", permutationP(t.S, t.perm), 1.0);
        for (auto& r : B) r[0] = 100.0;   // one column moves: fully separated
        t = behaviourTest(A, B, 5, 199, 199, 1);
        check(std::fabs(t.S - 1.0) < 1e-15, "separated clusters: S = 1", t.S, 1.0);
        check(permutationP(t.S, t.perm) <= 1.0 / 199.0, "separated clusters: p minimal", permutationP(t.S, t.perm), 0.005);
    }
    {   // E[S] = 1/2 EXACTLY under exchangeability: average of S over ALL
        // (2n)! balanced relabellings/pairings of a fixed random geometry
        std::mt19937_64 g(3);
        std::normal_distribution<double> N(0.0, 1.0);
        for (int F : {1, 70}) for (int k : {1, 2, 5}) {
            const int n = 4;
            std::vector<std::vector<double>> X(2 * n, std::vector<double>(F));
            for (auto& r : X) for (auto& v : r) v = N(g);
            NeighbourIndex nb;
            buildNeighbourIndex(X, nb);
            std::vector<int> p(2 * n), lab(2 * n), pid(2 * n);
            for (int i = 0; i < 2 * n; ++i) p[i] = i;
            long double s = 0.0L;
            long cnt = 0;
            do {
                for (int q = 0; q < n; ++q) { lab[p[q]] = 0; pid[p[q]] = q; lab[p[n + q]] = 1; pid[p[n + q]] = q; }
                s += sameShare(nb, lab, pid, nullptr, k);
                ++cnt;
            } while (std::next_permutation(p.begin(), p.end()));
            const double m = (double)(s / cnt);
            check(std::fabs(m - 0.5) < 1e-12, "mean of S over all relabellings = 1/2", m, 0.5);
        }
    }

    // ---- 4b. energy coefficient ----
    std::printf("[4b] energy coefficient\n");
    {
        // vs an independent numpy computation (U-statistic within, V between)
        const std::vector<std::vector<double>> A = {{0, 0}, {1, 0}, {0, 2}}, B = {{3, 1}, {4, 4}, {2, 2}, {5, 0}};
        const double h1 = energyCoefficient(A, B, {0.0, 0.0}, {1.0, 1.0});
        check(close(h1, 0.38320276166327005, 1e-12), "energy H vs numpy", h1, 0.38320276166327005);
        const double h2 = energyCoefficient(A, B, {0.0, 0.0}, {2.0, 0.5});
        check(close(h2, 0.05754125775934619, 1e-12), "energy H vs numpy (scaled columns)", h2, 0.05754125775934619);
        // equal distributions: H ~ 0; fully separated clusters: S stays at 1 while
        // H keeps increasing with the distance (the reason H is used for ranking)
        std::mt19937_64 g(17);
        std::normal_distribution<double> N(0.0, 1.0);
        const int n = 30, F = 10;
        std::vector<std::vector<double>> X(n, std::vector<double>(F)), Y = X, Z = X;
        for (auto& r : X) for (auto& v : r) v = N(g);
        for (auto& r : Y) for (auto& v : r) v = N(g);
        for (auto& r : Z) for (auto& v : r) v = N(g);
        const std::vector<double> mu(F, 0.0), sd(F, 1.0);
        const double h0 = energyCoefficient(X, Y, mu, sd);
        check(std::fabs(h0) < 0.03, "energy H of equal distributions ~ 0", h0, 0.0);
        double prev = -1.0;
        // every column shifted (a shift of ONE column out of 10 would not
        // separate the clusters for the k-NN test: its pooled standardization
        // bounds the contribution of any single column)
        for (double shift : {6.0, 12.0, 24.0}) {
            std::vector<std::vector<double>> W = Z;
            for (auto& r : W) for (auto& v : r) v += shift;
            const double sepW = separationOnly(X, W, 5), hW = energyCoefficient(X, W, mu, sd);
            std::printf("    shift %4.0f: separation %.3f  H %.4f\n", shift, sepW, hW);
            check(std::fabs(sepW - 1.0) < 1e-12, "separated clusters: separation saturates at 1", sepW, 1.0);
            check(hW > prev && hW < 1.0, "energy H increases with the distance", hW, prev);
            prev = hW;
        }
    }

    // ---- 5. calibration by simulation ----
    for (int n : quick ? std::vector<int>{30} : std::vector<int>{10, 30}) {
        std::printf("[5] calibration (Gaussian fingerprints, n = %d, 70 features, 5 informative)\n", n);
        const int F = 70, inf = 5, k = 5;
        const int reps = quick ? 60 : 400, B = quick ? 199 : 499;
        const double alpha = 0.05, margin = 0.2;   // separation margin
        std::mt19937_64 g(2024);
        std::normal_distribution<double> N(0.0, 1.0);
        auto sample = [&](double shift, std::vector<std::vector<double>>& A, std::vector<std::vector<double>>& Bm) {
            A.assign(n, std::vector<double>(F));
            Bm.assign(n, std::vector<double>(F));
            for (auto& r : A) for (auto& v : r) v = N(g);
            for (auto& r : Bm) { for (auto& v : r) v = N(g); for (int f = 0; f < inf; ++f) r[f] += shift; }
        };
        auto run = [&](double shift, double& meanSep, double& rejRate, double& eqRate) {
            double s = 0.0; int rej = 0, eq = 0;
            for (int r = 0; r < reps; ++r) {
                std::vector<std::vector<double>> A, Bm;
                sample(shift, A, Bm);
                BehaviourTest t = behaviourTest(A, Bm, k, B, B, 1000 + r);
                s += 2.0 * t.S - 1.0;
                if (permutationP(t.S, t.perm) < alpha) ++rej;
                if (separationUpperBound(t.S, t.boot, alpha) < margin) ++eq;
            }
            meanSep = s / reps; rejRate = (double)rej / reps; eqRate = (double)eq / reps;
        };
        double m0, r0, e0;
        run(0.0, m0, r0, e0);
        std::printf("    H0:        mean separation %+.4f  rejection rate %.3f  equivalence claims %.3f\n", m0, r0, e0);
        // mean separation is 0 with SD ~0.07/sqrt(reps)
        check(std::fabs(m0) < 4.0 * 0.07 / std::sqrt((double)reps), "H0: mean separation = 0", m0, 0.0);
        const double tol = 3.0 * std::sqrt(alpha * (1 - alpha) / reps);
        check(r0 <= alpha + tol, "H0: permutation test level", r0, alpha);
        // find the shift whose mean separation is the margin (bisection on a coarse grid)
        double lo = 0.5, hi = 2.0;
        for (int it = 0; it < (quick ? 5 : 8); ++it) {
            const double mid = 0.5 * (lo + hi);
            double s = 0.0;
            const int rr = quick ? 30 : 120;
            for (int r = 0; r < rr; ++r) {
                std::vector<std::vector<double>> A, Bm;
                sample(mid, A, Bm);
                BehaviourTest t = behaviourTest(A, Bm, k, 0, 0, 7);
                s += 2.0 * t.S - 1.0;
            }
            if (s / rr < margin) lo = mid; else hi = mid;
        }
        const double shift = 0.5 * (lo + hi);
        double mb, rb, eb;
        run(shift, mb, rb, eb);
        std::printf("    margin:    shift %.3f  mean separation %.4f  rejection rate %.3f  FALSE equivalence claims %.3f\n",
                    shift, mb, rb, eb);
        check(eb <= alpha + tol, "margin: false-equivalence rate <= alpha", eb, alpha);
    }

    if (g_fail) std::printf("novelty stats self-test: %d FAILURE(S)\n", g_fail);
    else std::printf("novelty stats self-test: all checks passed\n");
    return g_fail ? 1 : 0;
}
