#pragma once
// ----------------------------------------------------------------------------
// INFO - weIghted meaN oF vectOrs
//   I. Ahmadianfar, A.A. Heidari, S. Noshadian, H. Chen, A.H. Gandomi,
//   "INFO: An efficient optimization algorithm based on weighted mean of
//   vectors", Expert Systems with Applications 195 (2022) 116516,
//   doi:10.1016/j.eswa.2022.116516.
//
//   Checked line by line against the authors' MATLAB code INFO.m and their
//   "brief version" of the method (aliasgharheidari.com).
//
//   Each generation g (alpha = 2 exp(-4 g / Maxg)), for every vector x_l:
//     sigma, delta = 2 alpha rand - alpha;  a1 != a2 != a3 != l random;
//     WM1 = delta (w1 (x_a1 - x_a2) + w2 (x_a1 - x_a3) + w3 (x_a2 - x_a3)) / (w1+w2+w3 + .) + eps rand
//       w_k = cos(dF_k + pi) exp(-dF_k / omega), omega = max f(x_a.)      (App. A 1.1-1.5)
//     WM2 = delta (w1 (x_bs - x_bt) + w2 (x_bs - x_ws) + w3 (x_bt - x_ws)) / (... + .) + eps rand
//       omega = f(x_ws) (largest of the three for minimisation)            (App. A 1.6-1.10)
//     MeanRule = r WM1 + (1 - r) WM2                                      (Eq. 3)
//     updating rule z1, z2 (Eq. 1) with the convergence-acceleration terms
//       randn (x_bs - x_a1) / (f(x_bs) - f(x_a1) + 1), ...
//     vector combining u (Eq. 5, mu = 0.05 randn), local search (Eq. 6)
//     with probability 0.5; greedy replacement; x_bs updated at once;
//     x_bt (a random one of ranks 2..5) and x_ws after the generation.
//
//   [info] variant = code (default): INFO.m as published --
//     WM1, WM2 divided by (w1 + w2 + w3 + 1); WM2 uses (f_bs - f_bt) for both
//     w1 and w2 (the brief: w2 from f_bs - f_ws); r ~ U(0.1, 0.5); z1, z2
//     use sigma (rand MeanRule).
//   [info] variant = paper: the brief -- denominators (w1 + w2 + w3 + eps),
//     w2 of WM2 from f_bs - f_ws, r ~ U(0, 0.5), z1, z2 use sigma MeanRule.
//   eps = 1e-25 as in INFO.m. Population 30 as in the authors' Main.m
//   (at least 5 vectors are needed: x_bt is drawn from ranks 2..5).
// ----------------------------------------------------------------------------
#include "optimizer.h"
#include <vector>
#include <string>

namespace optimsolution {

class INFO : public Optimizer {
public:
    std::string methodShortName() const override { return "info"; }
    std::string methodFullName()  const override { return "weIghted meaN oF vectOrs INFO (Ahmadianfar et al. 2022)"; }

    void configure(const MethodConfig& mc) override;

protected:
    void init() override;
    void one_iteration() override;

private:
    void rankPopulation();          // worst and better (ranks 2..5)
    std::vector<Vec>    X_;
    std::vector<double> F_;
    Vec    betterX_, worstX_;
    double betterF_ = 0.0, worstF_ = 0.0;
    long long T_ = 1, t_ = 0;
    int  N_ = 30;
    bool paper_ = false;
    std::string local_method_;
    double      local_rate_ = 0.0;
};

} // namespace optimsolution
