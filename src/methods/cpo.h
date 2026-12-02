#pragma once
// =============================================================================
//  Crested Porcupine Optimizer (CPO)
//
//  Reference:
//    M. Abdel-Basset, R. Mohamed, M. Abouhawwash, "Crested Porcupine Optimizer:
//    A new nature-inspired metaheuristic", Knowledge-Based Systems 284 (2024)
//    111257, doi:10.1016/j.knosys.2023.111257.
//  Reviewed in: H. Yu, A. As'arry, H. Ma et al., "A systematic review of the
//    crested porcupine optimizer: variants and applications", Applied
//    Intelligence 56, 422 (2026).
//
//  Sources of this transcription: the authors' MATLAB code CPO.m (as
//  republished; its parameter block N_min = round(0.8 N), T = 2, alpha = 0.2,
//  Tf = 0.8 checked against copies), and the line-by-line comparison of the
//  official code with the published equations in R. El Taani's repository
//  github.com/eltaani/Corrected-CPO-and-DSA-CPO (README, "CPO implementation").
//
//  Algorithm (iteration t = 0..Tmax, current population size P_t):
//    for each active porcupine i (personal best X_i, f_i):
//      U1 = rand(1,D) > rand (binary vector);
//      with probability 1/2 (rand < rand) exploration:
//        1st defence (sight), prob. 1/2:  y = (X_i + X_r)/2,
//            x = X_i + randn |2 rand x_best - y|
//        2nd defence (sound):  y = (X_i + X_r1)/2,
//            x = U1 .* X_i + (1-U1) .* (y + rand (X_r2 - X_r3))
//      else exploitation, gamma = 2 rand (1 - t/Tmax)^(t/Tmax), S = rand U2:
//        3rd defence (odour), prob. Tf:  St = exp(f_i / (sum f + eps)),
//            x = (1-U1) .* X_i + U1 .* (X_r1 + St (X_r2 - X_r3) - S gamma St)
//        4th defence (physical attack):  Mt = exp(f_i / (sum f + eps)),
//            F = rand(1,D) .* (Mt (X_r - X_i)),
//            x = x_best + (alpha (1-r2) + r2) (U2 .* x_best - X_i) - S .* gamma .* F
//      out-of-box coordinates re-drawn uniformly in [lb, ub];
//      x replaces X_i unless f_i < f(x) (ties accepted); x_best if f(x) <= f_best.
//    P_{t+1} = fix(N_min + (N - N_min)(1 - rem(t, Tmax/T) / Tmax / T))
//    (r, r1..r3 uniform in the active population, drawn separately; r2 one
//    rand per iteration; inactive porcupines keep position and fitness, and
//    their f still enters sum f.)
//
//  Corrections of the official code (default = corrected, as the paper):
//    The two programming errors of the official code found by El Taani's
//    line-by-line comparison are corrected by default; the code behaviour is
//    kept as an option for reproducing results obtained with CPO.m:
//    * u2: paper (default) -> delta = +1 if rand <= 0.5 else -1, one sign per
//          coordinate (paper eq. 7; also in the restatements of the equations
//          in the PMC/Biomimetics articles on CPO variants);
//          code -> U2 = rand(1,D) < 0.5*2-1, i.e. always 0 (0.5*2-1 = 0): the
//          odour/attack perturbations vanish and the attack becomes
//          x = x_best - (alpha(1-r2)+r2) X_i (a contraction towards the origin).
//    * reduction: paper (default) -> rem(t,Tmax/T)/(Tmax/T) (eq. 2: P_t cycles
//          from N to N_min, T times); code -> rem(t,Tmax/T)/Tmax/T (operator
//          precedence: divides by Tmax*T, so P_t stays near N).
//    * bounds: code (default; a design choice of the code, not an error) ->
//          uniform re-draw of an out-of-box coordinate; clip -> clip.
//  Remaining code-vs-paper points, kept as the code (statistically equivalent
//  or minor): the sound defence applies U1 to the other term (U1 is
//  symmetric); the odour defence draws three random members (the paper writes
//  x_r1 twice); the attack force omits the division by the iteration number
//  (Delta t) of the paper (El Taani's corrected code omits it too).
//  Recommended settings (code; also the CPO defaults reported by studies that
//  use it): N = 30, N_min = round(0.8 N) = 24, T = 2, alpha = 0.2, Tf = 0.8
//  (one restatement gives alpha = 0.1; the code has 0.2).
//  Other notes:
//    * t counts iterations, as the code (the paper calls t the evaluation
//      counter). Tmax is the smallest number of iterations whose evaluations
//      (N + sum of P_t) reach max_evals, so t/Tmax runs from 0 to 1 over the
//      budget; the run stops exactly at max_evals.
//    * A NaN trial coordinate (exp() overflow on very large f) is re-drawn as an
//      out-of-box one (the code would accept a NaN fitness).
//    * f_i / sum f assumes non-negative objective values, as the original.
//
//  Validation: D = 30, N = 30, 30030 evaluations, 25 runs, against an
//    independent Python transcription (medians, ours / reference):
//    defaults (corrected, u2 = reduction = paper): sphere 6.4e-41 / 8.2e-41,
//      rastrigin 8.8e-11 / 2.0e-10, rosenbrock 25.6 / 25.6, ackley 4.0e-15 /
//      4.0e-15, griewank 0 / 0;
//    code settings (u2 = reduction = code): sphere 1.1e-108 / 1.4e-113,
//      rastrigin 0 / 0, rosenbrock 23.3 / 23.3, ackley 4.4e-16 / 4.4e-16,
//      griewank 0 / 0.
//  Audit (optimsolution --audit): budget, bounds, reproducibility and result
//    consistency ok; centre bias towards the origin on 5/8 problems with the
//    defaults (7/8 with the code settings). With U2 = 0 the physical
//    attack is x = x_best - c X_i, a contraction towards the origin: the exact
//    zeros on rastrigin/griewank/ackley above come from it (optimum at 0).
//
//  Options ([cpo] in optimsolution.cfg): population (0 = 30), min_population
//    (0 = round(0.8 N)), cycles (T = 2), alpha (0.2), tf (0.8),
//    u2 (paper | code), reduction (paper | code), bounds (code | clip).
// =============================================================================
#include "optimizer.h"

#include <random>
#include <string>
#include <vector>

namespace optimsolution {

class CPO : public Optimizer {
public:
    CPO() = default;
    ~CPO() override = default;

    std::string methodShortName() const override { return "cpo"; }
    std::string methodFullName() const override {
        return "Crested Porcupine Optimizer (Abdel-Basset, Mohamed & Abouhawwash, 2024)";
    }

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
    bool   budgetLeft() const { return prob_ && prob_->calls() < max_evals_; }
    double eval(const Vec& x);
    double u01() { return U01_(rng_); }
    double gauss() { return N01_(rng_); }
    int    randInt(int n) { return std::uniform_int_distribution<int>(0, n - 1)(rng_); }
    int    nextSize(long long t, long long Tmax) const;   // P_{t+1}
    long long planTmax(long long budget) const;

    // parameters
    int    np_cfg_{0};          // 0 -> 30
    int    nmin_cfg_{0};        // 0 -> round(0.8 N)
    double cycles_{2.0};
    double alpha_{0.2};
    double tf_{0.8};
    bool   u2_paper_{true};     // corrected (paper eq. 7): delta in {-1,+1}
    bool   red_paper_{true};    // corrected (paper eq. 2): rem(t,Tmax/T)/(Tmax/T)
    bool   clip_{false};

    bool        end_local_refine_{false};
    std::string end_local_method_{};

    // state
    std::uniform_real_distribution<double> U01_{0.0, 1.0};
    std::normal_distribution<double>       N01_{0.0, 1.0};
    int D_{0}, N_{0}, Nmin_{0}, P_{0};
    long long t_{0}, Tmax_{1};
    std::vector<Vec> X_;
    Vec F_;
    Vec gb_;
    double gbf_{0.0};
};

} // namespace optimsolution
