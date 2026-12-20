#pragma once
// ----------------------------------------------------------------------------
// AO - Aquila Optimizer
//   L. Abualigah, D. Yousri, M. Abd Elaziz, A.A. Ewees, M.A.A. Al-qaness,
//   A.H. Gandomi, "Aquila Optimizer: A novel meta-heuristic optimization
//   algorithm", Computers & Industrial Engineering 157 (2021) 107250,
//   doi:10.1016/j.cie.2021.107250.
//
//   Checked line by line against the published paper (PDF) and the authors'
//   MATLAB code AO.m ("AO 0.2", MathWorks File Exchange 89381).
//
//   t <= (2/3) T, rand <= 0.5  expanded exploration (Eq. 3, 4):
//       X1 = Xbest (1 - t/T) + (XM - Xbest * rand),   XM = population mean
//   t <= (2/3) T, otherwise    narrowed exploration (Eq. 5-12):
//       X2 = Xbest * Levy(D) + XR + (y - x) * rand
//       Levy(D) = s * u * sigma / |v|^(1/beta), s = 0.01, beta = 1.5 (Eq. 6, 7)
//       y = r cos(theta), x = r sin(theta), r = r1 + U D1,
//       theta = -omega D1 + 3 pi / 2, D1 = 1..Dim, U = 0.00565, omega = 0.005,
//       r1 "between 1 and 20" (10 in the code); XR = a random solution
//   t >  (2/3) T, rand <= 0.5  expanded exploitation (Eq. 13):
//       X3 = (Xbest - XM) * alpha - rand + ((UB - LB) * rand + LB) * delta
//   t >  (2/3) T, otherwise    narrowed exploitation (Eq. 14-17):
//       X4 = QF * Xbest - (G1 * X * rand) - G2 * Levy(D) + rand * G1
//       QF(t) = t^((2 rand - 1) / (1 - T)^2), G1 = 2 rand - 1, G2 = 2 (1 - t/T)
//   alpha = delta = 0.1; a new solution replaces X only if it is better, and
//   Xbest is updated at once when it is beaten (Algorithm 1, lines 14-18).
//
//   [ao] variant = paper: exactly the above, with XM, G1, QF and the
//   random numbers drawn again for every solution (Algorithm 1, lines 8-9).
//   [ao] variant = code (default -- the published results come from this
//   code): the authors' AO.m, which differs from the paper in:
//     - Eq. 3 uses mean(X(i,:)) -- the mean of the i-th solution's own
//       coordinates, a scalar -- and the form (mean - Xbest) * rand;
//     - U = 0.0265 instead of 0.00565;
//     - Levy(D) without the factor s = 0.01;
//     - G1, G2 and QF are drawn once per iteration, and Xbest is updated only
//       at the start of the next iteration.
//   Common to both: u, v of the Levy step are N(0,1) as in the code (the
//   paper's text says "random numbers between 0 and 1", which would make
//   every step positive); positions are clipped to the box before they are
//   evaluated (AO.m evaluates new positions unclipped and clips them only at
//   the next iteration -- the framework never evaluates outside the box);
//   AO.m re-evaluates the whole population at the start of every iteration,
//   which is skipped here (same values for a deterministic f), so an
//   iteration costs N evaluations. Explicit U, r1, levy_s override the
//   variant's values. Population 30 as in the paper's experiments.
// ----------------------------------------------------------------------------
#include "optimizer.h"
#include <vector>
#include <string>

namespace optimsolution {

class AO : public Optimizer {
public:
    std::string methodShortName() const override { return "ao"; }
    std::string methodFullName()  const override { return "Aquila Optimizer (Abualigah et al. 2021)"; }

    void configure(const MethodConfig& mc) override;

protected:
    void init() override;
    void one_iteration() override;

private:
    std::vector<Vec>    X_;
    std::vector<double> F_;
    long long T_ = 1, t_ = 0;
    int    N_ = 30;
    bool   code_ = false;
    double alpha_ = 0.1, delta_ = 0.1, U_ = 0.00565, omega_ = 0.005, r1_ = 10.0;
    double s_ = 0.01, beta_ = 1.5;
    std::string local_method_;
    double      local_rate_ = 0.0;
};

} // namespace optimsolution
