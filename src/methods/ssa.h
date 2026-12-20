#pragma once
// ----------------------------------------------------------------------------
// SSA - Salp Swarm Algorithm
//   S. Mirjalili, A.H. Gandomi, S.Z. Mirjalili, S. Saremi, H. Faris,
//   S.M. Mirjalili, "Salp Swarm Algorithm: A bio-inspired optimizer for
//   engineering design problems", Advances in Engineering Software 114 (2017)
//   163-191, doi:10.1016/j.advengsoft.2017.07.002.
//
//   Leaders  (Eq. 3.1): x_j = F_j + c1((ub_j - lb_j) c2 + lb_j)   if c3 <  0.5
//                       x_j = F_j - c1((ub_j - lb_j) c2 + lb_j)   if c3 >= 0.5
//   c1       (Eq. 3.2): c1 = 2 exp(-(4 l / L)^2), l = current iteration, L = max
//   Followers(Eq. 3.4): x_i = (x_i + x_{i-1}) / 2, in salp order, using the
//                       already updated x_{i-1}
//   F = food = best solution found so far; positions are clipped to the box
//   and always replaced (no greedy selection).
//
//   Checked against the EvoloPy port of the authors' code (H. Faris is a
//   co-author of the paper): same update order, c1 schedule, c3 split at 0.5,
//   clipping after the whole position update, food updated after evaluation.
//
//   Paper vs. authors' code -- [ssa] variant:
//     paper (default): one leader, the first salp (the text of Sec. 3).
//     code           : the first floor(N/2) salps are leaders, as in the
//                      authors' MATLAB code (i <= N/2).
//   The paper writes the switch of Eq. 3.1 as c3 >= 0 / c3 < 0, which is
//   always true for c3 in [0,1]; both variants use the 0.5 split of the code.
//   Note: (ub-lb)c2 + lb is not translation invariant (it depends on where
//   the box lies) -- kept as published.
// ----------------------------------------------------------------------------
#include "optimizer.h"
#include <vector>
#include <string>

namespace optimsolution {

class SSA : public Optimizer {
public:
    std::string methodShortName() const override { return "ssa"; }
    std::string methodFullName()  const override { return "Salp Swarm Algorithm (Mirjalili et al. 2017)"; }

    void configure(const MethodConfig& mc) override;

protected:
    void init() override;
    void one_iteration() override;

private:
    std::vector<Vec>    X_;
    std::vector<double> F_;
    long long L_ = 1;          // max iterations (initialisation = iteration 1)
    long long l_ = 1;          // current iteration
    int  N_ = 30;
    bool codeVariant_ = false;
    std::string local_method_;
    double      local_rate_ = 0.0;
};

} // namespace optimsolution
