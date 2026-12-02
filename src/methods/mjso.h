#pragma once
// =============================================================================
//  MjSO -- Modified jSO
//  Shen, Y., Liang, Z., Kang, H., Sun, X., & Chen, Q. (2021). A modified jSO
//  algorithm for solving constrained engineering problems. Symmetry, 13(1), 63.
//  DOI: 10.3390/sym13010063
//
//  jSO (Brest et al. 2017) with the three modifications of the paper:
//   (1) symmetric parameter control (Eq. 25): F = 0.45 + 0.1*rand in the
//       first half of the budget, jSO's Cauchy(M_F, 0.1) in the second half;
//   (2) memory-update weights from the cosine similarity between each
//       successful trial vector u_k and its target x_k (Eq. 26) instead of
//       jSO's fitness-improvement weights;
//   (3) opposition-based learning restart (Algorithm 1, Eqs. 27-29): when
//       lambda = std(f)/|mean(f)| of the population falls below xi, every
//       individual gets the opposite point
//         OP_ij = a_j + b_j - (sigma*P_ij + (1-sigma)*P_i1j),
//       a_j, b_j = min / max of dimension j in the current population,
//       i1 != i random, sigma ~ U[0,1]; the fitter of the two is kept.
//  Memory initialised to 0.5 (Algorithm 2); last slot fixed at 0.9 (jSO);
//  p = p_min + (FES/MAXFES)*(p_max - p_min) (Eq. 20).
//  Settings of Table 2 of the paper: NPfin = 4, H = 5, M_F = M_CR = 0.5,
//  |A| = NP, xi = 1e-8, p_max = 0.25, p_min = p_max/2 (cfg: [mjso]).
// =============================================================================
#include "optimizer.h"

#include <vector>
#include <random>
#include <limits>
#include <string>
#include <algorithm>
#include <cmath>

namespace optimsolution {

class MJSO : public Optimizer {
public:
    MJSO() = default;
    ~MJSO() override = default;
    std::string methodShortName() const override { return "mjso"; }
    std::string methodFullName()  const override { return "Modified jSO (Shen et al. 2021)"; }

    // Opt-in to "[global] max_evals = <N>xD" (budget scales with the
    // problem's dimension) -- see options.h. Every other method is
    // unaffected by this override existing here.
    void setGeneralOptions(const GeneralOptions& g) override {
        Optimizer::setGeneralOptions(g);
        if (g.max_evals_per_dim > 0 && prob_) {
            max_evals_ = g.max_evals_per_dim * (long long)prob_->dimension();
        }
    }

    void configure(const MethodConfig& mc) override;
    void init() override;
    void one_iteration() override;
    void end() override;

    // Hook from the global layer for final local refinement.
    void setEndLocalFromGlobal(bool enable, const std::string& method) override {
        end_local_refine_ = enable;
        end_local_method_ = method;
    }

private:
    // Population (kept configurable by the framework / user settings).
    int pop_init_{0};
    int pop_min_{4};

    // Success-history memory for F/CR.
    int H_{5};
    double c_mem_{0.1}; // kept for backward compatibility; jSO update uses equal weighting.
    std::vector<double> MF_;
    std::vector<double> MCR_;
    int mem_idx_{0};

    // p-best range (jSO values: p_max = 0.25, p_min = p_max/2).
    double pmin_{0.125};
    double pmax_{0.25};   // Eq. 20: p grows linearly from p_min to p_max

    // Archive settings.
    double arc_rate_{1.0};

    // Parameters for sampling F/CR.
    double cauchy_scale_F_{0.1};
    double normal_std_CR_{0.1};

    // Internal population and archive.
    std::vector<Vec>    X_;
    std::vector<double> FX_;
    std::vector<Vec>    archive_;

    // In-run local search
    std::string local_method_{"none"};
    double      local_rate_{0.0};

    // Final local refinement at the end.
    bool        end_local_refine_{false};
    std::string end_local_method_;

    // MjSO-specific settings.
    double restart_xi_{1e-8};      // xi of Eq. 29, Table 2 of the paper: 1e-8 (cfg: restart_xi)
    double f_uniform_lo_{0.45};    // Eq. 25: F = lo + width * rand
    double f_uniform_width_{0.1};
    double f_switch_{0.5};         // FES/MAXFES where Eq. 25 hands over to Cauchy
    long long restarts_{0};

    void oblRestart();

    // Helpers.
    double eval(const Vec& x) {
        return prob_ ? prob_->evaluate(x) : std::numeric_limits<double>::infinity();
    }
    void ensureInBounds(Vec& x);
    bool isInBounds(const Vec& x) const;
    void trimArchive(int max_size);
};

} // namespace optimsolution
