#pragma once
// ----------------------------------------------------------------------------
// RUN - Runge Kutta optimizer ("Beyond the metaphor")
//   I. Ahmadianfar, A.A. Heidari, A.H. Gandomi, X. Chu, H. Chen, "RUN beyond
//   the metaphor: An efficient optimization algorithm based on Runge Kutta
//   method", Expert Systems with Applications 181 (2021) 115079,
//   doi:10.1016/j.eswa.2021.115079.
//
//   Implemented from the authors' MATLAB code (RUN.m, RungeKutta.m;
//   aliasgharheidari.com) and checked against their "brief version" of the
//   method. Per iteration (p = it / MaxIt):
//     f = 20 exp(-12 p), SF_i = 2 (0.5 - rand) f                     (Eq. 17.5-6)
//     Xb / Xw = better / worse of x_i and a solution of a random triple;
//     Stp = rand .* ((x_best - rand Xavg) + gamma),
//     gamma = rand (x_i - rand .* (ub - lb)) exp(-4 p),  DelX = 2 rand .* |Stp|
//     SM = (K1 + 2K2 + 2K3 + K4) / 6 (RungeKutta.m)
//     Xc = L .* x_i + (1-L) .* x_A,  Xm = L .* x_best + (1-L) .* x_lbest (Eq. 17.3-4)
//     rand < 0.5: x' = (Xc + r SF g Xc) + SF SM + mu .* (Xm - Xc)
//     otherwise:  x' = (Xm + r SF g Xm) + SF SM + mu .* (x_A - x_B)
//       r = +-1 per dimension, g = 2 rand, mu = 0.5 + 0.1 randn per dimension
//     greedy; then, with probability 0.5, the enhanced solution quality (ESQ)
//     step (Eq. 19-20) with one more evaluation (two if x_new2 fails and
//     rand < w(randi(D))). x_best is updated after each solution.
//   The paper's brief differs from the code in places (k1..k4 divided by Dx,
//   SM multiplied by Dx; Eq. 5-3 and 6 with the terms swapped); its equations
//   do not pin down a version that could be implemented on their own, so the
//   code is followed.
//
//   [run] variant = code (default): RUN.m as published, including two slips:
//     - "[~, ind1] = min(Cost([A B C]))" gives a position 1..3 inside the
//       triple, which is then used as a population index (solutions 1, 2 or 3);
//     - the ESQ step overwrites Xavg with the mean of three random solutions,
//       and later solutions of the same iteration use that value in Stp.
//   [run] variant = fixed: the same with both slips corrected (the best of
//   A, B, C; Xavg = population mean for every solution of the iteration).
//   The schedules use the fraction of the evaluation budget (evaluations per
//   iteration vary with the ESQ step). Population 50 as in the authors' Main.m.
// ----------------------------------------------------------------------------
#include "optimizer.h"
#include <vector>
#include <string>

namespace optimsolution {

class RUN : public Optimizer {
public:
    std::string methodShortName() const override { return "run"; }
    std::string methodFullName()  const override { return "Runge Kutta optimizer RUN (Ahmadianfar et al. 2021)"; }

    void configure(const MethodConfig& mc) override;

protected:
    void init() override;
    void one_iteration() override;

private:
    Vec    rungeKutta(const Vec& XB, const Vec& XW, const Vec& DelX);
    void   triple(int i, int& A, int& B, int& C);
    double evalPoint(Vec& x);

    std::vector<Vec>    X_;
    std::vector<double> F_;
    int  N_ = 50;
    bool fixed_ = false;
    std::string local_method_;
    double      local_rate_ = 0.0;
};

} // namespace optimsolution
