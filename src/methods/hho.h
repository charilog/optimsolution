#pragma once
// ----------------------------------------------------------------------------
// HHO - Harris Hawks Optimization
//   A.A. Heidari, S. Mirjalili, H. Faris, I. Aljarah, M. Mafarja, H. Chen,
//   "Harris hawks optimization: Algorithm and applications", Future
//   Generation Computer Systems 97 (2019) 849-872,
//   doi:10.1016/j.future.2019.02.028.
//
//   Checked line by line against the authors' "HHO brief.pdf" and their
//   MATLAB code HHO.m (aliasgharheidari.com / MathWorks File Exchange).
//
//   E1 = 2 (1 - t/T); for every hawk E0 = 2 rand - 1, E = E1 E0       (Eq. 3)
//   |E| >= 1, exploration (Eq. 1, 2), r1..r4, q scalars in (0,1):
//     q >= 0.5 : X = Xrand - r1 |Xrand - 2 r2 X|
//     q <  0.5 : X = (Xrabbit - Xm) - r3 (LB + r4 (UB - LB)),  Xm = mean of hawks
//   |E| <  1, r = rand, J = 2 (1 - r5):
//     r >= 0.5, |E| >= 0.5  soft besiege      (Eq. 4, 5): X = (Xrabbit - X) - E |J Xrabbit - X|
//     r >= 0.5, |E| <  0.5  hard besiege      (Eq. 6):    X = Xrabbit - E |Xrabbit - X|
//     r <  0.5, |E| >= 0.5  soft besiege with progressive rapid dives (Eq. 7-10):
//         Y = Xrabbit - E |J Xrabbit - X|;  Z = Y + S .* LF(D), S ~ U(0,1)^D
//         X = Y if F(Y) < F(X), else Z if F(Z) < F(X)  (Z only evaluated if Y fails)
//     r <  0.5, |E| <  0.5  hard besiege with progressive rapid dives (Eq. 11-13):
//         as above with Y = Xrabbit - E |J Xrabbit - Xm|
//   LF(D) = s * u * sigma / |v|^(1/beta), beta = 1.5                  (Eq. 9)
//   Positions are replaced unconditionally except in the two dive moves;
//   the rabbit (best so far) is fixed during an iteration and updated after
//   the hawks have been evaluated. No elitism.
//
//   [hho] variant = paper: s = 0.01 in LF (Eq. 9 of the brief);
//   Xm = mean of the hawks at the start of the iteration.
//   [hho] variant = code (default -- the published results come from this
//   code; with s = 0.01 the dives hardly move, cec2017f1 D = 30: 1.9e10
//   against 8.8e6): HHO.m -- LF without the factor 0.01, and Xm
//   recomputed from the partly updated population at each use (mean(X)).
//   Common to both:
//   * u, v of LF are N(0,1) as in HHO.m (the brief says "random values
//     inside (0,1)", which would make every dive step positive);
//   * Y and Z are clipped to the box before they are evaluated (HHO.m
//     evaluates them unclipped -- the framework never evaluates outside the
//     box); HHO.m re-evaluates F(X) for each dive comparison and the whole
//     population at the start of each iteration: here each point is
//     evaluated once (same values for a deterministic f);
//   * t/T is the fraction of the evaluation budget used, because the dives
//     make the number of evaluations per iteration variable.
//   Population 30 as in the paper's experiments.
//
//   The audit's translation-invariant ablation (methods/ablation/hho_ti.h)
//   is a subclass that sets ti_ = true: |Xrand - 2 r2 X| -> |2 r2 (Xrand - X)|,
//   (Xrabbit - Xm) - r3 (LB + r4 (UB - LB)) -> (LB + r4 (UB - LB)) + r3 (Xrabbit - Xm),
//   |J Xrabbit - X| -> |J (Xrabbit - X)|, |J Xrabbit - Xm| -> |J (Xrabbit - Xm)|.
// ----------------------------------------------------------------------------
#include "optimizer.h"
#include <vector>
#include <string>

namespace optimsolution {

class HHO : public Optimizer {
public:
    std::string methodShortName() const override { return "HHO"; }
    std::string methodFullName()  const override { return "Harris Hawks Optimization (Heidari et al. 2019)"; }

    void configure(const MethodConfig& mc) override;

protected:
    void init() override;
    void one_iteration() override;

    bool ti_ = false;          // translation-invariant ablation (audit)

private:
    double evalPoint(Vec& x);
    std::vector<Vec>    X_;
    std::vector<double> F_;
    int    N_ = 30;
    bool   code_ = false;
    double s_ = 0.01, beta_ = 1.5;
    std::string local_method_;
    double      local_rate_ = 0.0;
};

} // namespace optimsolution
