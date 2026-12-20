#pragma once
// ----------------------------------------------------------------------------
// DA - Dragonfly algorithm (single-objective, continuous)
//   S. Mirjalili, "Dragonfly algorithm: a new meta-heuristic optimization
//   technique for solving single-objective, discrete, and multi-objective
//   problems", Neural Computing and Applications (2016),
//   doi:10.1007/s00521-015-1920-1.
//
//   Implemented from the author's MATLAB code (DA.m, distance.m, Levy.m of
//   the toolbox dragonfly_algorithm v1.0.0). Iteration k = 1..T
//   (T = number of evaluation passes):
//     r  = (ub - lb)/4 + 2 (ub - lb) k/T          neighbourhood radius (per dim)
//     w  = 0.9 - 0.5 k/T,  c = max(0, 0.1 - 0.2 k/T)
//     s, a, c_w = 2 rand c (separation, alignment, cohesion), f = 2 rand, e = c
//     Food  = best position so far; Enemy = worst position so far among the
//             points strictly inside the box (neither is reset)
//     neighbours of i: all j with |x_j - x_i| <= r and != 0 in every dim
//     S = -sum(x_j - x_i), A = mean(dx_j), C = mean(x_j) - x_i   (if > 1 neighbour;
//         else S = 0, A = dx_i, C = 0)
//     F = Food - x_i   if |Food - x_i| <= r in every dim, else 0
//     E = Enemy + x_i  if |Enemy - x_i| <= r in every dim, else 0
//     if Food is outside the radius in some dim:
//        > 1 neighbour:  dx = w dx + rand A + rand C + rand S  (new rand per dim)
//        otherwise:      x = x + 0.01 levy(D) .* x,  dx = 0
//     else:              dx = (a A + c_w C + s S + f F + e E) + w dx
//     dx clamped to +-(ub - lb)/10, x = x + dx, x clipped to the box.
//   The step vectors dx start as random points of the box (DA.m's
//   initialization of DeltaX). The neighbour search costs O(N^2 D) per
//   iteration. Population 40 (DA main.m).
// ----------------------------------------------------------------------------
#include "optimizer.h"
#include <vector>
#include <string>

namespace optimsolution {

class DA : public Optimizer {
public:
    std::string methodShortName() const override { return "da"; }
    std::string methodFullName()  const override { return "Dragonfly algorithm (Mirjalili 2016)"; }

    void configure(const MethodConfig& mc) override;

protected:
    void init() override;
    void one_iteration() override;

private:
    void evaluateAll();

    std::vector<Vec>    X_, DX_;
    std::vector<double> F_;
    Vec    food_, enemy_;
    double ffood_ = 0.0, fenemy_ = 0.0;
    int    N_ = 40;
    long   k_ = 1;
    double T_ = 1.0;
    std::string local_method_;
    double      local_rate_ = 0.0;
};

} // namespace optimsolution
