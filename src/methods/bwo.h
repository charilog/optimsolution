#pragma once
// ----------------------------------------------------------------------------
// BWO - Beluga whale optimization
//   C. Zhong, G. Li, Z. Meng, "Beluga whale optimization: A novel
//   nature-inspired metaheuristic algorithm", Knowledge-Based Systems
//   (2022) 109215, doi:10.1016/j.knosys.2022.109215.
//   FDB variant: S. Pacaci, "Improvement of beluga whale optimization
//   algorithm by distance balance selection method", Yalvac Akademi Dergisi
//   8(1) (2023) 125-144.
//
//   variant = code (default): the authors' BWO.m (v1.0.2). With tau = T/T_max:
//     WF = 0.1 - 0.05 tau,  B_i = (1 - tau/2) rand                (per whale)
//     B_i > 0.5, exploration (pair swim), r random partner != i:
//       if D <= N/5: two random dims p1, p2
//         x'_p1 = x_p1 + (x_r,p1 - x_p2)(r1+1) sin(360 r2)
//         x'_p2 = x_p2 + (x_r,p1 - x_p2)(r1+1) cos(360 r2)
//       else, with a random permutation p of the dims, j = 1..floor(D/2):
//         x'_{2j-1} = x_{p(2j-1)} + (x_r,p(1) - x_{p(2j-1)})(r1+1) sin(360 r2)
//         x'_{2j}   = x_{p(2j)}   + (x_r,p(1) - x_{p(2j)})  (r1+1) cos(360 r2)
//       (the argument 360 r2 is in radians, as MATLAB's sin; the left index is
//        2j-1, the right one p(2j-1), both as in BWO.m; for odd D the last
//        coordinate keeps its value)
//     B_i <= 0.5, exploitation (preying):
//         x' = r3 x_best - r4 x_i + C1 L (x_r - x_i),  C1 = 2 r4 (1 - tau),
//         L = 0.05 levy(D, 1.5)
//     greedy replacement, then whale fall for every i with B_i <= WF:
//         x' = r5 x_i - r6 x_r + r7 (ub - lb) exp(-C2 tau),  C2 = 2 N WF
//       (r uniform, may equal i), greedy replacement.
//     x_best is updated once per generation (BWO.m).
//   variant = fdb: BWOFdb.m (v1.0.1) of Pacaci: angle 2 pi r2, the two-dim /
//     all-dims choice is "rand < rand", tau = FE / maxFE, x_best updated after
//     every whale, and with fdb_case = 1 / 2 / 3 the partner of the
//     exploration / exploitation / whale-fall step is chosen by
//     fitness-distance-balance roulette (fdb_case = 0: uniform as BWO).
//   tau: the evaluation fraction. In BWO.m T counts generations; the expected
//   number of whale falls is exactly 0.1 N per generation (P(B_i <= WF) =
//   WF / (1 - tau/2) = 0.1), so T_max = (budget - N) / (1.1 N) is used and
//   tau = T / T_max (capped at 1). Population 50 (BWO main.m and BWOFdb.m).
// ----------------------------------------------------------------------------
#include "optimizer.h"
#include <vector>
#include <string>

namespace optimsolution {

class BWO : public Optimizer {
public:
    std::string methodShortName() const override { return "bwo"; }
    std::string methodFullName()  const override { return "Beluga whale optimization (Zhong et al. 2022)"; }

    void configure(const MethodConfig& mc) override;

protected:
    void init() override;
    void one_iteration() override;

private:
    int  partner(int i, bool fdbSel, bool avoidSelf);
    int  fdbRoulette();
    void evalGreedy(int i, Vec& y);

    std::vector<Vec>    X_;
    std::vector<double> F_;
    Vec    xbest_;
    double fbest_ = 0.0;
    int    N_ = 50;
    bool   fdb_ = false;
    int    fdb_case_ = 1;
    long   T_ = 0;
    double Tmax_ = 1.0;
    std::string local_method_;
    double      local_rate_ = 0.0;
};

} // namespace optimsolution
