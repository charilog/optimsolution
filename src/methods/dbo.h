#pragma once
// ----------------------------------------------------------------------------
// DBO - Dung beetle optimizer
//   J. Xue, B. Shen, "Dung beetle optimizer: a new meta-heuristic algorithm
//   for global optimization", The Journal of Supercomputing (2023),
//   doi:10.1007/s11227-022-04959-6.
//
//   Checked against the paper (Eqs. 1-7, Algorithms 1-4) and the authors'
//   MATLAB code (DBO.m, v1.0.0). Four groups with the paper's split for
//   N = 30 (6 ball-rolling, 6 brood balls, 7 small beetles, 11 thieves;
//   DBO.m hard-codes the indices 1..6, 7..12, 13..19, 20..N). For other N the
//   group ends are round(0.2 N), round(12 N / 30), round(19 N / 30).
//   With x_i(t) the beetle's best (pX in DBO.m), x_i(t-1) the previous one:
//     ball rolling, delta = rand:
//       delta < 0.9:  x = x_i(t) + alpha k x_i(t-1) + b |x_i(t) - X^w|    (Eq. 1)
//                     k = 0.1, b = 0.3, alpha = 1 if rand > lambda = 0.1 else -1 (Alg. 1)
//                     X^w = worst of the current positions
//       else (dance): theta = randi(180) degrees,
//                     x = x_i(t) + tan(theta) |x_i(t) - x_i(t-1)|          (Eq. 2)
//     X* = best of the current positions (after the rolling beetles moved),
//     R = 1 - t/T_max:
//       Lb* = max(X* (1-R), Lb), Ub* = min(X* (1+R), Ub)                  (Eq. 3)
//       brood ball:   B = X* + b1 .* (x_i(t) - Lb*) + b2 .* (x_i(t) - Ub*), kept in [Lb*, Ub*]   (Eq. 4)
//       Lb^b, Ub^b as Eq. 3 with the global best X^b                      (Eq. 5)
//       small beetle: x = x_i(t) + C1 (x_i(t) - Lb^b) + C2 .* (x_i(t) - Ub^b)   (Eq. 6)
//                     C1 ~ N(0,1) scalar, C2 ~ U(0,1) vector
//       thief:        x = X^b + S g .* (|x_i(t) - X*| + |x_i(t) - X^b|), S = 0.5, g ~ N(0,1)   (Eq. 7)
//     every beetle keeps its best (greedy), X^b = global best.
//   variant = paper (default): delta is drawn for every ball-rolling beetle
//     (Algorithm 4), and theta = 90 or 180 degrees leaves the beetle where it
//     is (Algorithm 2).
//   variant = code: DBO.m -- one delta per generation for all rolling
//     beetles, and the theta test is overwritten by the next line, so
//     theta = 90 degrees gives tan ~ 1.6e16 (clipped to the box).
//   Note: Eq. 3 and 5 scale X* and X^b by (1 -/+ R), i.e. they shrink towards
//   the origin; for a negative coordinate Lb* > Ub*, and the bounding then
//   returns Ub* (DBO.m's Bounds order) -- as published.
//   Population 30 (paper and DBO main.m).
// ----------------------------------------------------------------------------
#include "optimizer.h"
#include <vector>
#include <string>

namespace optimsolution {

class DBO : public Optimizer {
public:
    std::string methodShortName() const override { return "dbo"; }
    std::string methodFullName()  const override { return "Dung beetle optimizer (Xue & Shen 2023)"; }

    void configure(const MethodConfig& mc) override;

protected:
    void init() override;
    void one_iteration() override;

private:
    std::vector<Vec>    X_, PX_, XX_;
    std::vector<double> F_, PF_;
    Vec    gbest_;
    double fgbest_ = 0.0;
    int    N_ = 30;
    bool   code_ = false;
    double k_ = 0.1, b_ = 0.3, S_ = 0.5, lambda_ = 0.1;
    long   t_ = 1;
    double T_ = 1.0;
    std::string local_method_;
    double      local_rate_ = 0.0;
};

} // namespace optimsolution
