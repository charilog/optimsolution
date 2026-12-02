#pragma once
// =============================================================================
//  CC-RDG3 / CBCC-RDG3 -- cooperative co-evolution with Recursive Differential
//  Grouping 3 and CMA-ES as the component optimizer
//
//  Reference:
//    Y. Sun, X. Li, A. Ernst, M. N. Omidvar, "Decomposition for large-scale
//    optimization problems with overlapping components", IEEE CEC 2019,
//    pp. 326-333 (doi:10.1109/CEC.2019.8790204). Winner of the CEC 2019 LSGO
//    competition (CEC 2013 LSGO benchmark, 3e6 evaluations).
//    Y. Sun, M. Kirley, S. K. Halgamuge, "A recursive decomposition method for
//    large scale continuous optimization", IEEE TEVC 22(5), 647-661, 2018 (RDG).
//  Authors' code (MATLAB, read only): bitbucket.org/yuans/rdg3, commit a57885bb:
//    CC-RDG3-Overlapping/cmaescc.m (round-robin CC: CC-RDG3, the method of the
//    paper's main CEC'2013 results and of the competition; DEFAULT here) and
//    CBCC-RDG3-CEC2013/cbcc.m (contribution-based CC: CBCC-RDG3, framework =
//    cbcc), with the shared cmaes.m, grouping.m, rdg3/RDG3.m, rdg3/INTERACT.m.
//  The code is followed where it is more specific than the paper.
//
//  1. Decomposition, RDG3 (RDG3.m, INTERACT.m), in init(). Starting from x1,
//     the set X1 grows by the variables of the rest that interact with it;
//     INTERACT tests X1 against a whole set X2 with 3 evaluations
//       x_ll = all at L,  x_ul = X1 at U,  x_lm / x_um = the same with X2 at
//       (L+U)/2;  interaction iff |(f_ll - f_ul) - (f_lm - f_um)| > eps,
//       eps = gamma(sqrt(D) + 2) (|f_ll| + |f_ul| + |f_lm| + |f_um|),
//       gamma(k) = k mu / (1 - k mu), mu = DBL_EPSILON / 2,
//     and halves X2 recursively while there is an interaction. X1 is closed
//     when a test adds nothing or when it reaches eps_n = 50 variables (this
//     breaks the chains of overlapping components). Singletons are separable;
//     they are cut, in the order found, into groups of sep_size = 100
//     (grouping.m), placed before the non-separable groups. The f_ll value
//     is evaluated once; every INTERACT call re-evaluates f_ul (3 evaluations
//     per call, as the code, so the decomposition cost matches the authors'
//     FEs exactly). RDG3 is deterministic.
//  2. Optimization (cbcc.m). Context vector and CMA-ES mean start at the box
//     centre; sigma is a per-variable vector 0.3 (U - L). Every group keeps its
//     own CMA-ES state (pc, ps, C, B, D, eigen/eval counters; the mean and the
//     sigma vector live in two shared D-vectors). One cycle = one call of
//     one_iteration():
//       cc (default, cmaescc.m): every group, in order, runs cc_generations = 1
//         CMA-ES generation (lambda evaluations);
//       cbcc (cbcc.m): the group(s) with the largest accumulated contribution
//         (all of them when tied, e.g. the first cycle) run CMA-ES
//         generations until >= cycle_evals = 1000 evaluations; the contribution
//         becomes (acc + (f_old - f_new) / f_old) / 2 after an improvement of
//         the context and acc / 2 otherwise.
//     CMA-ES (cmaes.m, purecmaes-style): lambda = 4 + floor(3 ln n), mu =
//     floor(lambda / 2) log weights, standard cs, cc, c1, cmu (min(1 - c1,
//     ...)), damps, chiN; samples m + sigma .* (B (D .* z)) clipped to the box;
//     each sample is evaluated in the context vector, which stays FIXED during
//     a call; after the call the best sample of the LAST generation (not of the
//     whole call) replaces the group's part of the context if it is better.
//     Eigendecomposition when counteval - eigeneval > lambda / (c1 + cmu) / n / 10
//     (Inf / NaN entries of C set to 0, D = sqrt(|eigenvalues|)).
//
//  Deviations from the code (none changes the algorithm on the CEC settings):
//   - Evaluations are counted as they happen and the run stops at max_evals
//     exactly. The code does not count the evaluation of the initial centre
//     and lets the last CMA-ES call finish its generations past the budget
//     (up to ~1000 extra evaluations); a generation cut by the budget is
//     evaluated for the remaining samples only and does not update CMA-ES.
//     The reported best is the best point ever evaluated; the code reports the
//     context vector, which can be slightly worse (the best samples of
//     earlier generations of a call are not kept by it).
//   - The decomposition runs inside the budget of the run, like the authors'
//     (they run RDG3 once, store it and subtract its FEs from 3e6).
//   - Box clipping uses each variable's own bound (cmaes.m indexes the bound
//     vector with group-local indices; identical when all bounds are equal,
//     as on CEC 2013).
//   - invsqrt(C) is applied as B diag(1/D) B^T v instead of being stored
//     (same product, O(n^2) per generation instead of O(n^3) per update);
//     eigenvalues returned unsorted (only the pairs (B_i, D_i) are used).
//   - The relative improvement divides by |f_old| (the code by f_old: same for
//     f >= 0, as on CEC 2013; for f < 0 the code's sign would invert the
//     contribution). f_old = 0 or not finite: contribution 1.
//   - D = sqrt(|eigenvalue|) is floored at 1e-300 (the code divides by 0 and
//     propagates Inf/NaN when C becomes singular).
//
//  Validation (CEC 2013 LSGO, 3e6 evaluations; reference: Table III of the
//  paper, mean +- std of the authors' MATLAB runs).
//   - RDG3: groups, their order and the decomposition FEs IDENTICAL to the
//     authors' stored results (rdg3/results/F01..F15.mat) on all 15 functions.
//   - CC-RDG3 (default), 3 runs (9 for F2, F8), mean ours / paper:
//       F1 8.1e-19 / 9.7e-19    F2 2.40e3 / 2.36e3    F4 1.17e4 / 1.61e4
//       F5 2.17e6 / 2.27e6      F6 9.96e5 / 9.96e5    F7 5.8e-4 / 1.0e-3
//       F8 1.71e7 / 1.24e7 (median 1.30e7; one run 4.1e7)
//       F9 1.73e8 / 1.45e8      F10 9.19e7 / 9.11e7   F11 1.23e4 / 9.71e3
//       F12 986 / 988           F13 7.64e3 / 8.24e3   F14 5.64e6 / 5.57e6
//       F15 2.23e6 (1 run) / 2.37e6      F3 not run (same code path as F15;
//       ~3.5 h per run; paper 20.4, the Ackley plateau)
//   - CBCC-RDG3 (framework = cbcc), 3 runs, mean ours / paper CBCC column:
//       F1 1.12e-18 / 1.14e-18  F4 3.3e4 / 4.3e4      F7 1.24e-21 / 1.71e-21
//       F8 8.4e3 / 7.1e3        F11 7.1e-15 / 2.2e-13 F12 634 / 700
//       F13 5.16e4 / 6.43e4     F14 3.4e9 / 1.65e9 (std 1.33e9)
//   Values at the floating-point floor (F1, F7) are slightly lower than the
//   paper's and equal to those of an independent run of RDG3 + CMA-ES on the
//   C++ benchmark (IRRG study, Komarnicki et al.): benchmark arithmetic, not
//   the algorithm. Unlike the MLSHADE-SPA package, the MATLAB benchmark used
//   here has the transformed Ackley, so F3 / F6 / F10 are comparable.
//
//  Cost: a group of n variables costs O(n^2 lambda) per generation and an O(n^3)
//  eigendecomposition every ~lambda/(c1+cmu)/(10 n) evaluations; for the fully
//  non-separable F3 / F15 (one group of 1000) that is ~1.4e4 decompositions of
//  1000 x 1000 (~0.8 s each with include/eigen_sym_fast.h), i.e. a few hours
//  per run, as for the authors (MATLAB eig).
// =============================================================================

#include "optimizer.h"

#include <random>
#include <string>
#include <vector>

namespace optimsolution {

class CCRDG3 : public Optimizer {
public:
    CCRDG3() = default;
    ~CCRDG3() override = default;

    std::string methodShortName() const override { return "ccrdg3"; }
    std::string methodFullName() const override {
        return "CBCC-RDG3 / CC-RDG3: cooperative co-evolution with RDG3 decomposition and CMA-ES (Sun, Li, Ernst & Omidvar, 2019)";
    }

    void setEndLocalFromGlobal(bool enable, const std::string& method) override {
        Optimizer::setEndLocalFromGlobal(enable, method);
        end_local_refine_ = finalLocalEnabled();
        end_local_method_ = finalLocalMethod();
    }

    void configure(const MethodConfig& mc) override;

    // decomposition result (valid after init)
    const std::vector<std::vector<int>>& groups() const { return groups_; }
    long long decompositionEvals() const { return dec_evals_; }

protected:
    void init() override;
    void one_iteration() override;
    void end() override;

private:
    struct Group {
        std::vector<int> idx;
        int n{0}, lambda{0}, mu{0};
        Vec w;
        double mueff{0}, cc{0}, cs{0}, c1{0}, cmu{0}, damps{0}, chiN{0};
        Vec pc, ps;
        std::vector<double> C;    // n x n, row-major
        std::vector<double> Zt;   // eigenvectors as rows (B^T), n x n
        Vec Dd;                   // sqrt of the eigenvalues
        long long eigeneval{0}, counteval{0};
    };

    bool   budgetLeft() const { return prob_ && prob_->calls() < max_evals_; }
    double eval(const Vec& x);

    // RDG3
    void rdg3(std::vector<int>& seps, std::vector<std::vector<int>>& nonseps);
    std::vector<int> interact(const std::vector<int>& sub1, const std::vector<int>& sub2,
                              const Vec& p1, double y1, std::vector<int>& xremain);

    void setupGroup(Group& g, const std::vector<int>& idx);
    // one CMA-ES call (cmaes.m); returns false if not a single sample could be evaluated
    bool cmaesCall(Group& g, bool byEvals, long long maxFE, int maxGen, Vec& newBest, double& newVal);
    void eigenUpdate(Group& g);

    // parameters
    std::string framework_{"cc"};
    int    eps_n_{50};
    int    sep_size_{100};
    long long cycle_evals_{1000};
    int    cc_generations_{1};
    double sigma0_{0.3};
    std::string dump_groups_{};

    bool        end_local_refine_{false};
    std::string end_local_method_{};

    // state
    int D_{0};
    long long dec_evals_{0};
    std::vector<std::vector<int>> groups_;
    std::vector<Group> G_;
    Vec xmean_, sigma_, xbest_;
    double bestval_{0};
    Vec acc_;
    long long cycle_{0};
    std::normal_distribution<double> N01_{0.0, 1.0};
};

} // namespace optimsolution
