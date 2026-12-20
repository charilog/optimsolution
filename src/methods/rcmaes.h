#pragma once
// ----------------------------------------------------------------------------
// IPOP-CMA-ES and BIPOP-CMA-ES -- CMA-ES with restarts
//   CMA-ES: N. Hansen, "The CMA evolution strategy: a tutorial",
//     arXiv:1604.00772 (2016) -- default parameters and update equations.
//   IPOP:   A. Auger, N. Hansen, "A restart CMA evolution strategy with
//     increasing population size", IEEE CEC 2005, 1769-1776,
//     doi:10.1109/CEC.2005.1554902.
//   BIPOP:  N. Hansen, "Benchmarking a BI-population CMA-ES on the BBOB-2009
//     function testbed", GECCO 2009 workshops, 2389-2396,
//     doi:10.1145/1570256.1570333.
//   Restart logic as in N. Hansen's pycma (cma.fmin, v4.x, "bipop" option).
//
// One CMA-ES run (Hansen 2016, Table 1, no active update, no mirroring):
//   lambda (default 4 + floor(3 ln n)), mu = floor(lambda/2), log weights,
//   CSA step size with h_sigma, rank-one + rank-mu covariance update, the
//   eigendecomposition refreshed every max(1, floor(1/(10 n (c1 + cmu))))
//   generations. Flat fitness (f_1 = f_ceil(0.1 + lambda/4)) multiplies sigma
//   by exp(0.2 + c_sigma/d_sigma) (tutorial).
// A run stops (and the next one starts) on any of (Hansen 2009 / pycma):
//   MaxIter 100 + 150 (n+3)^2 / sqrt(lambda); TolHistFun: range of the best
//   values of the last 10 + ceil(30 n / lambda) generations < 1e-12;
//   EqualFunVals / TolFun: range of these and the current values < 1e-11;
//   TolX: sigma max(|p_c|, sqrt(diag C)) < 1e-12 sigma0 in every coordinate;
//   TolUpSigma: sigma / sigma0 > 1e20 sqrt(max eig C); ConditionCov > 1e14;
//   NoEffectAxis; NoEffectCoord; Stagnation (Hansen 2009: medians of the 20
//   newest vs the 20 oldest of the last 20% of best and median values).
// Restarts (x0 uniform in the box for every run, sigma0 = 0.2 (ub - lb)):
//   ipop:  lambda doubles at every restart (incpopsize = 2).
//   bipop: the first run uses lambda_def; then, while the evaluations spent
//     in small-population runs are fewer than those spent in large ones, a
//     small run: lambda = floor(lambda_def m^(U^2)), sigma = sigma0 0.01^U,
//     MaxIter <= 0.5 (evaluations of large runs) / lambda; otherwise a large
//     run with lambda = lambda_def m, m = 2^(number of large runs so far).
//     (The first run is counted in the small budget, as in pycma.)
// Box constraints: the search is unconstrained; every sample is mapped into
// the box by periodic reflection before it is evaluated (a simplified form
// of pycma's BoundTransform without the quadratic smoothing).
// ----------------------------------------------------------------------------
#include "optimizer.h"
#include <vector>
#include <string>
#include <deque>

namespace optimsolution {

class RestartCMAES : public Optimizer {
public:
    explicit RestartCMAES(bool bipop) : bipop_(bipop) {}

    std::string methodShortName() const override { return bipop_ ? "bipopcmaes" : "ipopcmaes"; }
    std::string methodFullName()  const override {
        return bipop_ ? "BIPOP-CMA-ES (Hansen 2009)" : "IPOP-CMA-ES (Auger & Hansen 2005)";
    }

    void configure(const MethodConfig& mc) override;

protected:
    void init() override;
    void one_iteration() override;

private:
    void startRun(int lambda, double sigma, long maxiter);
    bool runShouldStop() const;
    void decompose();
    Vec  toBox(const Vec& x) const;

    bool bipop_;
    // settings
    double sigma0_frac_ = 0.2;
    int    lambda_cfg_ = 0;
    double incpop_ = 2.0;
    // restart bookkeeping
    int    lambda_def_ = 0;
    long   maxiter0_ = 0;
    int    irun_ = 0, runs_small_ = 0;
    bool   cur_small_ = true;
    long long evals_small_ = 0, evals_large_ = 0, run_start_evals_ = 0;
    double sigma0_ = 1.0;
    // one CMA-ES run
    int    n_ = 0, lambda_ = 0, mu_ = 0;
    std::vector<double> w_;
    double mueff_ = 0, cc_ = 0, cs_ = 0, c1_ = 0, cmu_ = 0, ds_ = 0, chiN_ = 0;
    Vec    m_, ps_, pc_, Dd_;
    std::vector<Vec> C_, B_;
    double sigma_ = 1.0;
    long   gen_ = 0, maxiter_ = 0, eigen_gen_ = 0;
    int    eigen_every_ = 1;
    std::deque<double> hist_best_;               // TolHistFun window
    std::vector<double> stag_best_, stag_med_;   // Stagnation history
    std::vector<double> last_f_;
    bool   stop_run_ = false;
    std::string local_method_;
    double      local_rate_ = 0.0;
};

} // namespace optimsolution
