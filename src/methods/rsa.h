#pragma once
// ----------------------------------------------------------------------------
// RSA - Reptile search algorithm
//   L. Abualigah, M. Abd Elaziz, P. Sumari, Z.W. Geem, A.H. Gandomi,
//   "Reptile Search Algorithm (RSA): A nature-inspired meta-heuristic
//   optimizer", Expert Systems with Applications (2022) 116158,
//   doi:10.1016/j.eswa.2021.116158.
//
//   Checked against the paper (Eqs. 3-9) and the authors' MATLAB code (RSA.m,
//   v1.0.1). With t the generation (1..T), best = best solution so far:
//     P_ij   = alpha + (x_ij - mean(x_i)) / (best_j (ub_j - lb_j) + eps)    (Eqs. 7, 8)
//     eta_ij = best_j P_ij                                                 (Eq. 4)
//     R_ij   = (best_j - x_r2,j) / (best_j + eps)                          (Eq. 5)
//     ES     = 2 r3 (1 - t/T)                                              (Eq. 6)
//     t <= T/4   (high walking):   x' = best_j - eta beta - R rand        (Eq. 3, as RSA.m)
//     t <= T/2   (belly walking):  x' = best_j x_r1,j ES rand              (Eq. 3)
//     t <= 3T/4  (coordination):   x' = best_j P_ij rand                   (Eq. 9)
//     t >  3T/4  (cooperation):    x' = best_j - eta eps - R rand          (Eq. 9)
//     clip, evaluate, greedy replacement; best is updated after each solution.
//   variant = code (default): RSA.m, which produced the published results:
//     the first solution is never moved (loop i = 2:N), R = best_j -
//     x_r2,j / (best_j + eps) (operator precedence), r3 ~ N(0,1),
//     beta = 0.005, alpha = 0.1, eps = 2^-52.
//   variant = paper: every solution moves, R as Eq. 5, r3 a random integer in
//     {-1, 0, 1} (Sec. 2.3; Eq. 6 is printed with 1 - 1/T, read as 1 - t/T,
//     since the text says ES decreases from 2 to -2), beta = 0.1 (Sec. 2.3 and
//     Sec. 3.1.1), and the high-walking rule as printed,
//     x' = best_j (-eta) beta - R rand.
//   Notes: every rule is a product with best_j, which pulls the search
//   towards x = 0 (not translation invariant); the paper's literal
//   high-walking rule makes this stronger. The phase boundaries use the
//   generation count T = (budget - N) / (evaluations per generation).
//   Population 30 (paper, Sec. 3; RSA main.m uses 10).
// ----------------------------------------------------------------------------
#include "optimizer.h"
#include <vector>
#include <string>

namespace optimsolution {

class RSA : public Optimizer {
public:
    std::string methodShortName() const override { return "rsa"; }
    std::string methodFullName()  const override { return "Reptile search algorithm (Abualigah et al. 2022)"; }

    void configure(const MethodConfig& mc) override;

protected:
    void init() override;
    void one_iteration() override;

private:
    std::vector<Vec>    X_;
    std::vector<double> F_;
    Vec    best_;
    double fbest_ = 0.0;
    int    N_ = 30;
    bool   code_ = true;
    double alpha_ = 0.1, beta_ = 0.005;
    long   t_ = 1;
    double T_ = 1.0;
    std::string local_method_;
    double      local_rate_ = 0.0;
};

} // namespace optimsolution
