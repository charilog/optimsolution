#pragma once
// ----------------------------------------------------------------------------
// NGO - Northern goshawk optimization
//   M. Dehghani, P. Trojovsky, S. Hubalovsky, "Northern goshawk optimization:
//   a new swarm-based algorithm for solving optimization problems", IEEE
//   Access (2021), https://ieeexplore.ieee.org/document/9638618.
//
//   Implemented from the authors' MATLAB code (NGO.m, v1.0.0), whose
//   comments carry the paper's equation numbers. Generation t = 1..T:
//     phase 1, prey identification (exploration), per goshawk i:
//       k uniform in 1..N (may be i), P = x_k                         (Eq. 3)
//       I = round(1 + rand) in {1, 2}
//       f_k < f_i:  x' = x_i + r .* (P - I x_i)    else  x' = x_i + r .* (x_i - P)   (Eq. 4)
//       clip, evaluate, greedy replacement                            (Eq. 5)
//     phase 2, chase (exploitation), right after phase 1 of the same i:
//       R = 0.02 (1 - t/T)                                            (Eq. 6)
//       x' = x_i + (-R + 2 R r) .* x_i                                (Eq. 7)
//       clip, evaluate, greedy replacement                            (Eq. 8)
//   r are uniform vectors. Two evaluations per goshawk, so
//   T = (budget - N) / (2N). Note: the Eq. 7 step is proportional to x_i
//   itself (a radius around x_i that scales with its distance from the
//   origin), so the method is not translation invariant -- as published.
//   Population 30 (NGO main.m).
// ----------------------------------------------------------------------------
#include "optimizer.h"
#include <vector>
#include <string>

namespace optimsolution {

class NGO : public Optimizer {
public:
    std::string methodShortName() const override { return "ngo"; }
    std::string methodFullName()  const override { return "Northern goshawk optimization (Dehghani et al. 2021)"; }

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
    double T_ = 1.0;
    std::string local_method_;
    double      local_rate_ = 0.0;
};

} // namespace optimsolution
