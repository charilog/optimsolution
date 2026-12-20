#pragma once
// ----------------------------------------------------------------------------
// RIME - physics-based optimizer inspired by rime ice
//   H. Su, D. Zhao, A.A. Heidari, L. Liu, X. Zhang, M. Mafarja, H. Chen,
//   "RIME: A physics-based optimization", Neurocomputing 532 (2023) 183-214,
//   doi:10.1016/j.neucom.2023.02.010.
//
//   Implemented from the authors' MATLAB code, function-evaluation version
//   (RIME_FEs.m; aliasgharheidari.com), which matches a budget given in
//   evaluations. With p = FEs / MaxFEs at the start of each generation:
//     RimeFactor = (rand - 0.5) 2 cos(pi FEs / (MaxFEs / 10)) (1 - round(FEs W / MaxFEs) / W), W = 5
//     E = sqrt(p)                                                     (Eq. 6)
//     soft-rime search (Eq. 3), per particle (i, j):
//       if rand < E:  x_ij = x_best,j + RimeFactor ((ub_j - lb_j) rand + lb_j)
//     hard-rime puncture (Eq. 7):
//       if rand < F_i / ||F||_2 (normr of the fitness vector):  x_ij = x_best,j
//     positive greedy selection: the new agent replaces the old one if
//     better, and the best is updated.
//   x_best is fixed during a generation. The authors' brief describes the
//   same three mechanisms; its equations are embedded objects that could not
//   be read here, so the code is the reference (no "paper" variant).
//   Notes: (ub - lb) rand + lb depends on where the box lies (not
//   translation invariant); with negative fitness values the normalised
//   rates are negative and the puncture never fires -- both as published.
//   Population 30 as in the authors' main.m.
// ----------------------------------------------------------------------------
#include "optimizer.h"
#include <vector>
#include <string>

namespace optimsolution {

class RIME : public Optimizer {
public:
    std::string methodShortName() const override { return "rime"; }
    std::string methodFullName()  const override { return "RIME optimizer (Su et al. 2023)"; }

    void configure(const MethodConfig& mc) override;

protected:
    void init() override;
    void one_iteration() override;

private:
    std::vector<Vec>    X_;
    std::vector<double> F_;
    int    N_ = 30;
    double W_ = 5.0;
    std::string local_method_;
    double      local_rate_ = 0.0;
};

} // namespace optimsolution
