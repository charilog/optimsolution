#pragma once
// ----------------------------------------------------------------------------
// COA - Coyote optimization algorithm
//   J. Pierezan, L. dos Santos Coelho, "Coyote optimization algorithm: a new
//   metaheuristic for global optimization problems", Proc. IEEE Congress on
//   Evolutionary Computation (CEC), Rio de Janeiro, 2018, pp. 2633-2640,
//   https://ieeexplore.ieee.org/document/8477769.
//   (Not the coati optimization algorithm, which shares the acronym.)
//
//   Implemented from the authors' MATLAB code (COA.m of package coa v1.0.6).
//   N_p packs of N_c coyotes (defaults 20 x 5 = 100, COA.m), p_leave =
//   0.005 N_c^2, P_s = 1/D. Every "year", for each pack in turn:
//     sort the pack by cost; alpha = best coyote; tendency = median per dim
//     for each coyote c (in sorted order, updated in place):
//       rc1 != c, rc2 != c, rc1 != rc2 random pack members
//       x' = x_c + r1 (alpha - x_rc1) + r2 (tendency - x_rc2)   (r1, r2 scalars)
//       clip, evaluate, replace if better       (alpha / tendency are fixed)
//     birth of a pup: two random parents; one random dim from each parent
//       for sure, the others from parent 1 with prob. (1 - P_s)/2, from
//       parent 2 with the same prob., otherwise uniform in the box
//       (COA.m draws one r per dim: r < (1-P_s)/2 -> parent 1,
//        r > 1 - (1-P_s)/2 -> parent 2)
//     the pup replaces the oldest of the coyotes that are worse than it (age 0);
//     if none is worse it dies
//   then, with probability p_leave, two random coyotes of two random packs
//   swap packs, and all ages grow by one. Each pack costs N_c + 1
//   evaluations; the budget is checked before every evaluation.
//   For D = 1 the pup takes its single dimension from parent 1 (COA.m needs
//   D >= 2).
// ----------------------------------------------------------------------------
#include "optimizer.h"
#include <vector>
#include <string>

namespace optimsolution {

class COA : public Optimizer {
public:
    std::string methodShortName() const override { return "coa"; }
    std::string methodFullName()  const override { return "Coyote optimization algorithm (Pierezan & Coelho 2018)"; }

    void configure(const MethodConfig& mc) override;

protected:
    void init() override;
    void one_iteration() override;

private:
    std::vector<Vec>    X_;
    std::vector<double> F_;
    std::vector<long>   age_;
    std::vector<std::vector<int>> packs_;
    int    Np_ = 20, Nc_ = 5;
    std::string local_method_;
    double      local_rate_ = 0.0;
};

} // namespace optimsolution
