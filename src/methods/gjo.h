#pragma once
// ----------------------------------------------------------------------------
// GJO - Golden Jackal Optimization
//   N. Chopra, M. Mohsin Ansari, "Golden jackal optimization: A novel
//   nature-inspired optimizer for engineering applications", Expert Systems
//   with Applications (2022) 116924, doi:10.1016/j.eswa.2022.116924.
//
//   Implemented from the authors' MATLAB code (GJO.m, levy.m, v1.0.0).
//   Generation l = 0, 1, ..., T-1 (T = number of evaluation passes):
//     male  = best position found so far,
//     female = position of the best value f with f > f_male seen so far
//              (as GJO.m: neither is reset, so female is "second best ever"
//              only approximately),
//     E1 = 1.5 (1 - l/T), RL = 0.05 levy(N, D, 1.5) (Mantegna)
//     per (i, j):  E = E1 (2 rand - 1)
//       |E| <  1 (exploitation):  D_m = |RL_ij male_j   - x_ij|
//       |E| >= 1 (exploration):   D_m = |male_j - RL_ij x_ij|      (same for female)
//       Y1 = male_j - E D_m,  Y2 = female_j - E D_f,   x_ij = (Y1 + Y2) / 2
//   No greedy selection: every jackal moves; positions are clipped to the
//   box before evaluation (GJO.m). The female starts at the origin as in
//   GJO.m and stays there until a value worse than the male is met (with
//   N >= 2 this happens in the first pass in practice).
//   Population 50 as in the authors' main.m.
// ----------------------------------------------------------------------------
#include "optimizer.h"
#include <vector>
#include <string>

namespace optimsolution {

class GJO : public Optimizer {
public:
    std::string methodShortName() const override { return "gjo"; }
    std::string methodFullName()  const override { return "Golden jackal optimization (Chopra & Ansari 2022)"; }

    void configure(const MethodConfig& mc) override;

protected:
    void init() override;
    void one_iteration() override;

private:
    void evaluateAll();

    std::vector<Vec>    X_;
    std::vector<double> F_;
    Vec    male_, female_;
    double fmale_ = 0.0, ffemale_ = 0.0;
    int    N_ = 50;
    long   l_ = 0;
    double T_ = 1.0;
    std::string local_method_;
    double      local_rate_ = 0.0;
};

} // namespace optimsolution
