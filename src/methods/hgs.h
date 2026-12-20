#pragma once
// ----------------------------------------------------------------------------
// HGS - Hunger Games Search
//   Y. Yang, H. Chen, A.A. Heidari, A.H. Gandomi, "Hunger games search:
//   Visions, conception, implementation, deep analysis, perspectives, and
//   towards performance shifts", Expert Systems with Applications 177 (2021)
//   114864, doi:10.1016/j.eswa.2021.114864.
//
//   Checked line by line against the authors' "Brief of Hunger Games Search
//   (HGS) section for papers" and their MATLAB code HGS.m (last update
//   02-17-2021, MathWorks File Exchange 88758, v1.0.3).
//
//   Position (Eq. 1):
//     r1 < l          : X = X * (1 + randn(1))
//     r1 > l, r2 > E  : X = W1 * Xb + R * W2 * |Xb - X|
//     r1 > l, r2 < E  : X = W1 * Xb - R * W2 * |Xb - X|
//   E  = sech(|F(i) - BF|)                                    (Eq. 2)
//   R  = 2 a rand - a,  a = 2 (1 - t / Max_iter)              (Eq. 3, 4)
//   W1 = hungry(i) N / SHungry * r4  if r3 < l,  else 1       (Eq. 5)
//   W2 = (1 - exp(-|hungry(i) - SHungry|)) * r5 * 2           (Eq. 6)
//   hungry(i) = 0 if F(i) == BF, else hungry(i) + H           (Eq. 7)
//   TH = (F(i) - BF) / (WF - BF) * r6 * 2 * (UB - LB)         (Eq. 8)
//   H  = LH (1 + r) if TH < LH, else TH                       (Eq. 9)
//   BF, WF: best and worst fitness "of the current iteration"; Xb: "a random
//   individual in all the optimal individuals"; SHungry: sum of all hungry.
//
//   [hgs] variant = paper (default): the equations above; r1, r2 one draw per
//   individual, R, W1, W2 one draw per dimension; positions always replaced.
//   [hgs] variant = code: HGS.m as published, which differs in that
//     - BF is the best fitness of the whole run (Destination_fitness), WF the
//       worst of the whole run (Worstest_fitness), and Xb is drawn from the
//       stored positions that reached BF (tempPosition, kept until BF improves);
//     - the same random number r decides the branch (r > E) and gives R;
//     - the weights are computed for dimensions 2..Dim only, so W1 = W2 = 1
//       in dimension 1;
//     - the first game sets EVERY coordinate to X(i,Dim) * (1 + randn)
//       (X(i,:) = X(i,j)*(1+randn(1)) with j = Dim left over from a loop).
//   The last two are evident slips in HGS.m; the code variant reproduces
//   them so that its results can be compared with the authors'.
//   Common to both:
//   * l = 0.03 and LH = 100, the values of HGS.m (VC2 = 0.03; "if c < 100,
//     b = 100 (1 + r)"). The brief says l was chosen by a parameter study
//     and gives no value for either; other ports use l = 0.08, LH = 10000.
//   * (UB - LB) in Eq. 8 is a vector: H uses its largest component, as HGS.m
//     does (max(b)).
//   * HGS.m evaluates at the start of each iteration; here the initial
//     population is evaluated in init() and each iteration ends with the
//     evaluation of the new positions -- the same sequence, N evaluations per
//     iteration. Population 30 as in HGS's main.m.
// ----------------------------------------------------------------------------
#include "optimizer.h"
#include <vector>
#include <string>

namespace optimsolution {

class HGS : public Optimizer {
public:
    std::string methodShortName() const override { return "hgs"; }
    std::string methodFullName()  const override { return "Hunger Games Search (Yang et al. 2021)"; }

    void configure(const MethodConfig& mc) override;

protected:
    void init() override;
    void one_iteration() override;

private:
    std::vector<Vec>    X_;
    std::vector<double> F_;
    std::vector<double> hungry_;
    // code variant state (HGS.m)
    std::vector<Vec>    W1_, W2_;      // weight4, weight3 (persist; column 1 stays 1)
    std::vector<Vec>    tempPos_;      // positions that reached Destination_fitness
    double              destF_ = 0.0, worstF_ = 0.0;
    long long T_ = 1, t_ = 0;
    int    N_ = 30;
    bool   code_ = false;
    double l_ = 0.03, LH_ = 100.0;
    std::string local_method_;
    double      local_rate_ = 0.0;
};

} // namespace optimsolution
