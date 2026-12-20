#pragma once
// ----------------------------------------------------------------------------
// DIRECT and DIRECT-L -- deterministic global search by recursive division of
// the box into hyperrectangles (no population, no random numbers).
//   direct:  D.R. Jones, C.D. Perttunen, B.E. Stuckman, J. Optim. Theory
//            Appl. 79 (1993) 157-181 (NLOPT_GN_DIRECT).
//   directl: J.M. Gablonsky, C.T. Kelley, J. Global Optim. 21 (2001) 27-37,
//            the locally biased form (NLOPT_GN_DIRECT_L).
// The search itself is direct_core.h, a port of NLopt's cdirect.c; this class
// maps the unit cube to the problem's box, counts the budget and reports the
// best point. One iteration = one "divide all potentially optimal
// rectangles" step. Parameter magic_eps: Jones' epsilon (1e-4 in the paper;
// NLopt's default is 0). Memory grows with the number of evaluations
// ((2n + 3) doubles per rectangle, one rectangle per evaluation).
// ----------------------------------------------------------------------------
#include "optimizer.h"
#include "direct_core.h"
#include <memory>
#include <string>

namespace optimsolution {

class DIRECT : public Optimizer {
public:
    explicit DIRECT(bool locallyBiased) : local_(locallyBiased) {}

    std::string methodShortName() const override { return local_ ? "directl" : "direct"; }
    std::string methodFullName()  const override {
        return local_ ? "DIRECT-L (Gablonsky & Kelley 2001)" : "DIRECT (Jones et al. 1993)";
    }

    void configure(const MethodConfig& mc) override;

protected:
    void init() override;
    void one_iteration() override;

private:
    bool local_;
    double eps_ = 1e-4;
    bool finished_ = false;
    std::unique_ptr<direct::Core> core_;
};

} // namespace optimsolution
