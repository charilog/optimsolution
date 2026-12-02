#pragma once
// ----------------------------------------------------------------------------
// Success criterion shared by every run mode (single run, batch, sensitivity).
//
// A run is SUCCESSFUL when its final best value reaches the problem's known
// global optimum within [global] success_tol:
//
//       f_best - f*  <=  success_tol + globalOptimumPrecision()
//
// i.e. the usual "error <= 1e-8" convention of the CEC benchmarks (for the
// CEC suites f* includes the bias 100*k, so this is exactly the CEC error).
// globalOptimumPrecision() is non-zero only for problems whose f* is a
// rounded literature value (see Problem::setGlobalOptimumPrecision()).
//
// Problems without a known optimum have no success criterion: the success
// rate is reported as n/a (empty in the CSV files) instead of a number.
//
// For constrained problems (Problem::hasConstraints()) the best point must
// also be feasible: constraintViolation(x) <= kFeasibilityTol.
//
// BUGFIX: the single-run/batch path used to call a run "successful" when it
// was within 1e-9 (relative) of the best run *of the same method*, ignoring
// both f* and success_tol. The best run therefore always counted (rate
// >= 1/runs, e.g. the 3% = 1/30 seen almost everywhere in a batch) and a
// method stuck in the same local optimum in every run got 100%. The
// sensitivity mode used yet another rule (f <= success_tol, absolute),
// wrong for every problem whose optimum is not 0.
// ----------------------------------------------------------------------------
#include "problem.h"

#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace optimsolution {

// Largest normalized constraint violation still counted as feasible.
constexpr double kFeasibilityTol = 1e-6;

struct SuccessCriterion {
    bool   defined   = false;   // false: no known f*, success rate is n/a
    bool   constrained = false; // success also requires a feasible best point
    double fstar     = 0.0;
    double tol       = 0.0;     // success_tol + precision of f*
    double target    = std::numeric_limits<double>::infinity();  // fstar + tol

    bool isSuccess(double f, double violation = 0.0) const {
        return defined && std::isfinite(f) && f <= target &&
               (!constrained || violation <= kFeasibilityTol);
    }

    // Text for the console summary and the summary CSV (no commas).
    std::string describe() const {
        std::ostringstream ss;
        if (!defined) {
            ss << "n/a (no known optimum f*)";
        } else {
            ss << std::setprecision(6) << "f - f* <= " << tol
               << std::setprecision(15) << " (f* = " << fstar << ")";
            if (constrained) ss << std::setprecision(6) << " and feasible (violation <= " << kFeasibilityTol << ")";
        }
        return ss.str();
    }
};

inline SuccessCriterion makeSuccessCriterion(const Problem& p, double success_tol)
{
    SuccessCriterion c;
    if (!p.hasKnownGlobalOptimum() || !std::isfinite(p.globalOptimum())) return c;
    c.defined = true;
    c.constrained = p.hasConstraints();
    c.fstar   = p.globalOptimum();
    const double tol = (std::isfinite(success_tol) && success_tol >= 0.0) ? success_tol : 0.0;
    c.tol     = tol + p.globalOptimumPrecision();
    c.target  = c.fstar + c.tol;
    return c;
}

// Run statistics derived from the criterion and each run's hitting time.
struct SuccessStats {
    int    count = 0;                       // successful runs
    double ratePct = std::numeric_limits<double>::quiet_NaN();  // NaN if !defined
    // Mean / sd of the evaluations at which the target was first reached,
    // over the successful runs (NaN if there are none).
    double meanHitEvals = std::numeric_limits<double>::quiet_NaN();
    double sdHitEvals   = std::numeric_limits<double>::quiet_NaN();
    // Expected running time (Hansen et al., COCO): evaluations of all runs
    // until success, or until the end for unsuccessful runs, divided by the
    // number of successful runs. NaN if no run succeeded.
    double ert = std::numeric_limits<double>::quiet_NaN();
};

// finalF[i], totalEvals[i], hitEvals[i] (-1 = never reached) and, for
// constrained problems, violation[i] of the best point, for run i.
inline SuccessStats computeSuccessStats(const SuccessCriterion& c,
                                        const std::vector<double>& finalF,
                                        const std::vector<double>& totalEvals,
                                        const std::vector<double>& hitEvals,
                                        const std::vector<double>& violation = {})
{
    SuccessStats s;
    if (!c.defined || finalF.empty()) return s;
    std::vector<double> hits;
    double spent = 0.0;
    for (size_t i = 0; i < finalF.size(); ++i) {
        const bool ok = c.isSuccess(finalF[i], i < violation.size() ? violation[i] : 0.0);
        const double tot = (i < totalEvals.size() ? totalEvals[i] : 0.0);
        double hit = (i < hitEvals.size() ? hitEvals[i] : -1.0);
        if (ok) {
            ++s.count;
            // A success is always reached at some point of the run; if the
            // hitting time was not recorded (e.g. the target was reached only
            // by the end-of-run refinement), the run's total is used.
            if (!(hit >= 0.0)) hit = tot;
            hits.push_back(hit);
            spent += hit;
        } else {
            spent += tot;
        }
    }
    s.ratePct = 100.0 * (double)s.count / (double)finalF.size();
    if (!hits.empty()) {
        double m = 0.0;
        for (double h : hits) m += h;
        m /= (double)hits.size();
        s.meanHitEvals = m;
        double a = 0.0;
        for (double h : hits) a += (h - m) * (h - m);
        s.sdHitEvals = hits.size() > 1 ? std::sqrt(a / (double)(hits.size() - 1)) : 0.0;
        s.ert = spent / (double)s.count;
    }
    return s;
}

} // namespace optimsolution
