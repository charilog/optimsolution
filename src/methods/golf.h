#pragma once
// ----------------------------------------------------------------------------
// GOA (golf) - Golf Optimization Algorithm, a game-based metaheuristic
//   (package golf_optimization v1.0.0; its README gives the abstract but no
//   reference or authors). Registered as "golf" so that it cannot be
//   confused with the Grasshopper (GOA) or Goat (GOA) algorithms.
//
//   Implemented from the authors' MATLAB code (GOA.m). Generation t = 1..T:
//     x_best = best position at the start of the generation
//     phase 1 (exploration), for every i:
//       with probability 1/2:  I in {1,2}, r scalar;  otherwise I, r vectors
//       x' = x_i + r .* (x_best - I .* x_i)                          (Eq. 4)
//       clip, evaluate, greedy replacement
//     phase 2 (exploitation), for every i, with lb_t = lb/t, ub_t = ub/t:
//       x' = x_i + (1 - 2 r1) (lb_t + r2 (ub_t - lb_t))   (r1, r2 scalars, Eq. 6)
//       local_box_clip = 1 (GOA.m): clip to [lb/t, ub/t], then to [lb, ub]
//       local_box_clip = 0:          clip to [lb, ub] only
//       evaluate, greedy replacement
//   Two evaluations per player and generation; t is the raw generation
//   counter (as GOA.m), so lb/t, ub/t do not depend on the budget.
//   Note: the box [lb/t, ub/t] shrinks towards the origin, so with
//   local_box_clip = 1 every phase-2 candidate from t >= 2 on lies in a
//   small box around x = 0 -- a strong origin bias of the code (visible in
//   --audit center); phase-1 moves are unaffected. Population 30 (main.m).
// ----------------------------------------------------------------------------
#include "optimizer.h"
#include <vector>
#include <string>

namespace optimsolution {

class GolfOA : public Optimizer {
public:
    std::string methodShortName() const override { return "golf"; }
    std::string methodFullName()  const override { return "Golf optimization algorithm (GOA.m)"; }

    void configure(const MethodConfig& mc) override;

protected:
    void init() override;
    void one_iteration() override;

private:
    void evalGreedy(int i, Vec& y);

    std::vector<Vec>    X_;
    std::vector<double> F_;
    int    N_ = 30;
    long   t_ = 1;
    bool   box_clip_ = true;
    std::string local_method_;
    double      local_rate_ = 0.0;
};

} // namespace optimsolution
