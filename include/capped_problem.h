#pragma once
// A forwarding problem that enforces an evaluation cap HARD.
//
// The local searches (src/localsearch.cpp) check their evaluation cap once
// per iteration, but one iteration can need several evaluations (a line
// search, a Nelder-Mead shrink of D points) and, with finite differences,
// 2*D more for a gradient -- so a search capped at the remaining budget
// could still end up to ~2*D evaluations over it. Wrapped in this class,
// an evaluation that would exceed the cap is not made (it returns +inf,
// which no search accepts) and a gradient that cannot be paid for in full
// is returned as zero (every gradient method stops on a zero gradient). The
// cost of a gradient is learned from the first one (about 2*D for finite
// differences, 0 for a problem with an analytic gradient).
//
// calls() reports the wrapped problem's own counter, so a cap expressed on
// that counter (as Optimizer::localSearch() does) keeps its meaning.
#include "problem.h"

#include <algorithm>
#include <limits>

namespace optimsolution {

class CappedProblem : public Problem {
public:
    // capCalls: the largest value inner->calls() may reach (<= 0: no cap).
    CappedProblem(Problem* inner, long long capCalls) : inner_(inner), cap_(capCalls) {}

    long long calls() const override { return inner_->calls(); }
    int dimension() const override { return inner_->dimension(); }
    const Vec& lb() const override { return inner_->lb(); }
    const Vec& ub() const override { return inner_->ub(); }

    double evaluate_core(const Vec& x) override {
        if (cap_ > 0 && inner_->calls() >= cap_) return std::numeric_limits<double>::infinity();
        return inner_->evaluate(x);
    }
    void gradient_core(const Vec& x, Vec& g) override {
        const long long expected = (gradCost_ >= 0) ? gradCost_ : 2LL * inner_->dimension();
        if (cap_ > 0 && inner_->calls() + expected > cap_) {
            g.assign(inner_->dimension(), 0.0);
            return;
        }
        const long long before = inner_->calls();
        g = inner_->gradient(x);
        gradCost_ = std::max(gradCost_, inner_->calls() - before);
    }

private:
    Problem* inner_;
    long long cap_;
    long long gradCost_{-1};
};

} // namespace optimsolution
