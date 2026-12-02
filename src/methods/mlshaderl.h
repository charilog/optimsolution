#pragma once
// =============================================================================
//  mLSHADE-RL: multi-operator ensemble LSHADE with Restart and Local search
//
//  Reference:
//    D. Chauhan, A. Trivedi, Shivani, "A Multi-operator Ensemble LSHADE with
//    Restart and Local Search Mechanisms for Single-objective Optimization",
//    arXiv:2409.15994 (2024).
//  Base algorithm:
//    N. H. Awad, M. Z. Ali, P. N. Suganthan, "Ensemble sinusoidal differential
//    covariance matrix adaptation with Euclidean neighborhood for solving CEC2017
//    benchmark problems", IEEE CEC 2017 (LSHADE-cnEpSin).
//
//  Components (paper section / equation):
//    * LSHADE-cnEpSin parameter control: in the first half of the run F comes
//      from an ensemble of two sinusoidal schedules (Eq. 9-13), a decreasing one
//      with fixed frequency f_q and an increasing one whose frequency is
//      Cauchy(mu_freq, 0.1) from a frequency memory; the schedule is chosen
//      with equal probability for the first LP generations and then by its
//      success rate. In the second half F ~ Cauchy(mu_F, 0.1) (Eq. 23). CR ~
//      Normal(mu_CR, 0.1) throughout (Eq. 24). Memories M_F, M_CR, M_freq of
//      size H are updated with the weighted Lehmer mean (Eq. 25).
//    * Three mutation strategies chosen per individual with probabilities
//      P_MS1..P_MS3 (initially 1/3):
//        MS1 current-to-pbest-weight/1 with archive (Eq. 18)
//            v = x + Fw (x_pbest - x) + F (x_r1 - x_r2),  x_r2 from P u A
//        MS2 current-to-pbest/1 without archive (Eq. 19)
//            v = x + F (x_pbest - x + x_r1 - x_r3)
//        MS3 current-to-ordpbest-weight/1 (Eq. 20)
//            v = x + Fw (x_ordbest - x + x_ordm - x_ordw), the three vectors
//            (one from the top p, two from the population) ordered by fitness
//      Fw = 0.7F (nfes <= 0.2 max), 0.8F (<= 0.4 max), 1.2F otherwise (Eq. 21).
//      P_MSi = max(0.1, min(0.9, I_i / sum I)), I_i = sum of the improvements
//      of the individuals evolved by MSi divided by the sum of their parents'
//      fitness (Eq. 22); renormalised to sum 1 here so that it is a probability.
//    * Crossover: with probability Pc = 0.4 per generation the covariance-
//      matrix-learning crossover with Euclidean neighbourhood (CMLwithEN): the
//      Ps*NP individuals nearest (Euclidean) to the best one give a covariance
//      matrix C = B D B^T, parent and mutant are rotated by B^T, binomial
//      crossover is applied there and the trial is rotated back. Otherwise
//      binomial crossover.
//    * Linear population size reduction 18D -> 4 (Eq. 7); archive of size
//      round(1.4 NP) with random replacement.
//    * Restart (Alg. 3-4, Eq. 26-28): count(i) += 1 when the trial is worse,
//      reset otherwise; if count(i) > 2D and Vol < 0.001 the individual is
//      replaced by a horizontal (Eq. 27) or vertical (Eq. 28) crossover, chosen
//      with probability 1/2.
//    * Local search (Alg. 5): when nfes >= 0.85 nfes_max and rand < P_LS the
//      best solution is refined by a gradient-based bound-constrained quasi-
//      Newton method for at most nfes_LS evaluations; P_LS = 0.1 after an
//      improvement and 0.01 after a failure.
//
//  Values the paper does not state (defaults of LSHADE-cnEpSin, configurable):
//    p = 0.11, archive rate 1.4, f_q = 0.5, LP = 20, epsilon = 0.01.
//  Points where the paper is ambiguous (options; default = the paper text):
//    * vol = product (default): Vol = sqrt(Vol_pop / Vol_bnd), Vol_bnd =
//      sqrt(prod(ub-lb)), Vol_pop = sqrt(prod((max-min)/2)), i.e. a ratio of
//      volumes. Eq. 26 prints a SUM in Vol_pop (vol = paper); with the sum the
//      restart condition Vol < 0.001 is practically never met on [0,1]^D
//      (0 restarts in tests), so the product form is used.
//    * Local search: the paper uses SQP (MATLAB fmincon). It is DISABLED by
//      default here (ls_method = none), so that no solver of the study uses a
//      local search; it can be enabled with ls_method = lbfgsb (bound-
//      constrained quasi-Newton, the SQP equivalent for box constraints) and
//      ls_budget_frac (nfes_LS / nfes_max, not given in the paper).
//    * A restarted individual replaces its parent unconditionally (the paper
//      does not state an acceptance rule).
// =============================================================================
#include "optimizer.h"

#include <vector>
#include <random>
#include <limits>
#include <string>
#include <algorithm>
#include <cmath>
#include <deque>

namespace optimsolution {

class mLSHADE_RL : public Optimizer {
public:
    mLSHADE_RL() = default;
    ~mLSHADE_RL() override = default;
    std::string methodShortName() const override { return "mlshaderl"; }
    std::string methodFullName()  const override { return "Multi-operator ensemble LSHADE with Restart and Local search"; }

    void setEndLocalFromGlobal(bool enable, const std::string& method) override {
        Optimizer::setEndLocalFromGlobal(enable, method);
        end_local_refine_ = finalLocalEnabled();
        end_local_method_ = finalLocalMethod();
    }

    void configure(const MethodConfig& mc) override;

protected:
    void init() override;
    void one_iteration() override;
    void end() override;

private:
    double eval(const Vec& x) { return prob_->evaluate(x); }
    double sampleF(int rMem, int& config, double& freqUsed);
    double sampleCR(int rMem);
    void   repairBounds(Vec& v, const Vec& parent) const;
    double diversityVol() const;
    void   restart();
    void   localSearchPhase();
    void   updateBest();
    long long budgetLeft() const { return max_evals_ - prob_->calls(); }

private:
    // configuration
    int    pop_cfg_{-1};
    int    pop_init_{0};
    int    pop_min_{4};
    int    H_{5};
    double p_best_{0.11};
    double arc_rate_{1.4};
    double mu_init_{0.5};       // initial mu_F, mu_CR, mu_freq
    double freq_fixed_{0.5};    // f_q of the decreasing sinusoidal schedule
    int    LP_{20};             // learning period of the sinusoidal ensemble
    double eps_sr_{0.01};       // epsilon in the success rate of Eq. 13
    double pc_{0.4};            // probability of CMLwithEN crossover
    double ps_{0.5};            // neighbourhood fraction for CMLwithEN
    double pms_min_{0.1}, pms_max_{0.9};
    double restart_vol_{0.001};
    std::string vol_mode_{"product"};
    double ls_start_{0.85};
    double pls_success_{0.1}, pls_fail_{0.01}, pls_init_{0.1};
    double ls_budget_frac_{0.02};
    std::string ls_method_{"none"};

    // state
    std::vector<Vec>    X_;
    std::vector<double> FX_;
    std::vector<int>    count_;
    std::vector<Vec>    archive_;
    std::vector<double> MF_, MCR_, Mfreq_;
    int                 mem_idx_{0};
    double              PMS_[3]{1.0 / 3, 1.0 / 3, 1.0 / 3};
    double              pls_{0.1};
    int                 gen_{0};
    int                 Gmax_{1};
    std::deque<std::pair<int,int>> ns1_, ns2_;   // (successes, failures) per generation, configs 1/2

    bool        end_local_refine_{false};
    std::string end_local_method_{};
};

} // namespace optimsolution
