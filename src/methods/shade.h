#pragma once
// ----------------------------------------------------------------------------
// JADE, SHADE and L-SHADE -- the adaptive DE family that jSO, iL-SHADE,
// mLSHADE-RL, NL-SHADE-LBC, ... build on. One class, three method names.
//
//   jade:   J. Zhang, A.C. Sanderson, "JADE: Adaptive differential evolution
//           with optional external archive", IEEE Trans. Evol. Comput. 13(5)
//           (2009) 945-958, doi:10.1109/TEVC.2009.2014613.
//   shade:  R. Tanabe, A. Fukunaga, "Success-history based parameter
//           adaptation for differential evolution", IEEE CEC 2013, 71-78,
//           doi:10.1109/CEC.2013.6557555.
//   lshade: R. Tanabe, A.S. Fukunaga, "Improving the search performance of
//           SHADE using linear population size reduction", IEEE CEC 2014,
//           1658-1665, doi:10.1109/CEC.2014.6900380.
//
// Common to all three: DE/current-to-pbest/1/bin with an external archive A,
//   v = x_i + F (x_pbest - x_i) + F (x_r1 - x~_r2),
//   x_pbest uniform among the round(p NP) best (at least 2), r1 != i from P,
//   r2 != i, r1 from P u A; binomial crossover with j_rand; a mutant
//   component outside the box is set half-way between the bound and the
//   parent's component (JADE Sec. III; Tanabe's codes); the parents that
//   lose go to A, and A is trimmed by random removal.
//   F ~ Cauchy(mu_F, 0.1): regenerated while F <= 0, truncated to 1.
//   CR ~ N(mu_CR, 0.1), clipped to [0, 1].
//
// jade (defaults NP = 100, p = 0.05, c = 0.1, |A| <= NP):
//   one (mu_CR, mu_F), start 0.5;  after each generation with successes
//   mu_CR = (1-c) mu_CR + c mean_A(S_CR),  mu_F = (1-c) mu_F + c mean_L(S_F).
//   Replacement only if f(u) < f(x).
// shade (defaults NP = 100, H = 100, |A| <= NP):
//   H memory cells (M_CR, M_F) = 0.5; every individual uses a random cell;
//   p_i ~ U[2/NP, 0.2];  with w_k = |f(u_k) - f(x_k)| / sum:
//   M_CR,k = mean_WA(S_CR), M_F,k = mean_WL(S_F), k cycles 1..H.
//   Replacement if f(u) <= f(x); success (S, archive) if f(u) < f(x).
// lshade (defaults NP_init = round(18 D), NP_min = 4, H = 6, |A| <= 2.6 NP,
//   p = 0.11, the values of Table I of the paper):
//   as shade, but M_CR,k = mean_WL(S_CR); M_CR,k = "terminal" once it is
//   terminal or max(S_CR) = 0, and a terminal cell gives CR = 0; after each
//   generation NP = round(NP_init + (NP_min - NP_init) nfe / max_nfe), the
//   worst individuals are removed and A is trimmed to round(2.6 NP).
//   (Tanabe's CEC 2014 source is often quoted with |A| = 1.4 NP and H = 5;
//   archive_rate and memory_size in the cfg allow either setting.)
// mean_L / mean_WL are (weighted) Lehmer means sum w s^2 / sum w s.
// Every trial vector costs one evaluation; the budget is checked before each.
// ----------------------------------------------------------------------------
#include "optimizer.h"
#include <vector>
#include <string>

namespace optimsolution {

class SHADEFamily : public Optimizer {
public:
    enum class Kind { JADE, SHADE, LSHADE };
    explicit SHADEFamily(Kind k) : kind_(k) {}

    std::string methodShortName() const override {
        return kind_ == Kind::JADE ? "jade" : kind_ == Kind::SHADE ? "shade" : "lshade";
    }
    std::string methodFullName() const override {
        return kind_ == Kind::JADE  ? "JADE (Zhang & Sanderson 2009)"
             : kind_ == Kind::SHADE ? "SHADE (Tanabe & Fukunaga 2013)"
                                    : "L-SHADE (Tanabe & Fukunaga 2014)";
    }

    void configure(const MethodConfig& mc) override;

protected:
    void init() override;
    void one_iteration() override;

private:
    double cauchyF(double mu);
    double normalCR(double mu);

    Kind kind_;
    std::vector<Vec>    X_;
    std::vector<double> F_;
    std::vector<Vec>    A_;                 // external archive
    std::vector<double> MCR_, MF_;          // memory (one cell for JADE)
    int    k_ = 0;                          // next memory cell to update
    int    NP_ = 0, NPinit_ = 0, NPmin_ = 4, pop_cfg_ = 0;
    int    H_ = 0, H_cfg_ = 0;
    double arc_rate_ = 1.0;
    double p_ = 0.11, c_ = 0.1;
    std::string local_method_;
    double      local_rate_ = 0.0;
};

} // namespace optimsolution
