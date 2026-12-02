// Simulation of the novelty test on Gaussian fingerprints (70 features, 5
// informative), with the statistics of OptimSolution (include/novelty_stats.h).
// For n runs per method it reports, under H0 (equal distributions) and at the
// margin (mean separation = 0.2), the rejection rate of the permutation test
// and the rate of equivalence claims with the percentile bound alone and with
// the bound of the mode (the larger of the percentile and the basic bound).
//
// Build: cmake -DOPTIMSOLUTION_BUILD_TESTS=ON (target novelty_bound_sim).
// Run:  novelty_bound_sim > bound_sim.csv        (about 20 s)
#include "novelty_stats.h"
#include <cstdio>
#include <random>
#include <vector>

using namespace optimsolution::novelty;

int main() {
    const int F = 70, informative = 5, k = 5, reps = 1000, B = 499;
    const double alpha = 0.05, margin = 0.2;
    std::printf("n,condition,shift,mean_separation,rejection_rate,equivalence_percentile,equivalence_combined,replicates\n");
    for (int n : {5, 10, 20, 30}) {
        std::mt19937_64 g(2024 + n);
        std::normal_distribution<double> N(0.0, 1.0);
        auto sample = [&](double shift, std::vector<std::vector<double>>& A, std::vector<std::vector<double>>& Bm) {
            A.assign(n, std::vector<double>(F));
            Bm.assign(n, std::vector<double>(F));
            for (auto& r : A) for (auto& v : r) v = N(g);
            for (auto& r : Bm) { for (auto& v : r) v = N(g); for (int f = 0; f < informative; ++f) r[f] += shift; }
        };
        // shift whose mean separation equals the margin (bisection)
        double lo = 0.3, hi = 3.0;
        for (int it = 0; it < 12; ++it) {
            const double mid = 0.5 * (lo + hi);
            double s = 0.0;
            for (int r = 0; r < 300; ++r) {
                std::vector<std::vector<double>> A, Bm;
                sample(mid, A, Bm);
                s += 2.0 * behaviourTest(A, Bm, k, 0, 0, 7 + r).S - 1.0;
            }
            if (s / 300 < margin) lo = mid; else hi = mid;
        }
        const double atMargin = 0.5 * (lo + hi);
        for (int c = 0; c < 2; ++c) {
            const double shift = c == 0 ? 0.0 : atMargin;
            double s = 0.0;
            int rej = 0, eqP = 0, eqC = 0;
            for (int r = 0; r < reps; ++r) {
                std::vector<std::vector<double>> A, Bm;
                sample(shift, A, Bm);
                const BehaviourTest t = behaviourTest(A, Bm, k, B, B, 1000 + r);
                s += 2.0 * t.S - 1.0;
                if (permutationP(t.S, t.perm) < alpha) ++rej;
                if (2.0 * upperPercentile(t.boot, alpha) - 1.0 < margin) ++eqP;
                if (separationUpperBound(t.S, t.boot, alpha) < margin) ++eqC;
            }
            std::printf("%d,%s,%.4f,%.4f,%.4f,%.4f,%.4f,%d\n", n, c == 0 ? "H0" : "margin", shift, s / reps,
                        (double)rej / reps, (double)eqP / reps, (double)eqC / reps, reps);
        }
    }
    return 0;
}
