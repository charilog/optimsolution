#pragma once
// ----------------------------------------------------------------------------
// AVOA - African vultures optimization algorithm
//   B. Abdollahzadeh, F. Soleimanian Gharehchopogh, S. Mirjalili, "African
//   vultures optimization algorithm: A new nature-inspired metaheuristic
//   algorithm for global optimization problems", Computers & Industrial
//   Engineering (2021) 107408, doi:10.1016/j.cie.2021.107408.
//
//   Implemented from the authors' MATLAB code (AVOA.m, exploration.m,
//   exploitation.m, random_select.m, levyFlight.m; v1.0.2). Iteration
//   it = 0..T-1 (T = number of evaluation passes):
//     B1, B2 = best and "second best" vultures (B2: the best value f > f_B1
//       seen so far; neither is reset, as in AVOA.m)
//     a  = U(-2,2) (sin^gamma(pi/2 it/T) + cos(pi/2 it/T) - 1),   gamma = 2.5
//     P1 = (2 rand + 1)(1 - it/T) + a                     (once per iteration)
//     per vulture: F = P1 (2 rand - 1);  R = B1 with prob. alpha = 0.8, else B2
//     |F| >= 1 (exploration):
//       rand < p1 = 0.6:  x = R - |2 rand R - x| F
//       else:             x = R - F + rand ((ub - lb) rand + lb)
//     0.5 <= |F| < 1:
//       rand < p3 = 0.6:  x = |2 rand R - x| (F + rand) - (R - x)
//       else:  s1 = R .* (rand x / 2pi) .* cos(x),  s2 = R .* (rand x / 2pi) .* sin(x),
//              x = R - (s1 + s2)
//     |F| < 0.5:
//       rand < p2 = 0.4:  A = B1 - (B1 .* x) ./ (B1 - x.^2) F,  B = same with B2,
//                         x = (A + B) / 2
//       else:             x = R - |R - x| F .* levy(D)      (Mantegna, beta 1.5, no 0.01)
//   (each "rand" a new scalar.) No greedy selection: all vultures move, the
//   population is clipped to the box and evaluated. Components that come out
//   as NaN (0/0 in the |F| < 0.5 rule) are set to the box centre by the
//   framework's clipping (MATLAB would keep NaN). Population 30 (main.m).
// ----------------------------------------------------------------------------
#include "optimizer.h"
#include <vector>
#include <string>

namespace optimsolution {

class AVOA : public Optimizer {
public:
    std::string methodShortName() const override { return "avoa"; }
    std::string methodFullName()  const override { return "African vultures optimization algorithm (Abdollahzadeh et al. 2021)"; }

    void configure(const MethodConfig& mc) override;

protected:
    void init() override;
    void one_iteration() override;

private:
    void evaluateAll();

    std::vector<Vec>    X_;
    std::vector<double> F_;
    Vec    b1_, b2_;
    double fb1_ = 0.0, fb2_ = 0.0;
    int    N_ = 30;
    double p1_ = 0.6, p2_ = 0.4, p3_ = 0.6, alpha_ = 0.8, gamma_ = 2.5;
    long   it_ = 0;
    double T_ = 1.0;
    std::string local_method_;
    double      local_rate_ = 0.0;
};

} // namespace optimsolution
