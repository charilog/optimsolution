#pragma once
// =============================================================================
//  White Shark Optimizer (WSO)
//
//  Reference:
//    M. Braik, A. Hammouri, J. Atwan, M. A. Al-Betar, M. A. Awadallah,
//    "White Shark Optimizer: A novel bio-inspired meta-heuristic algorithm for
//    global optimization problems", Knowledge-Based Systems 243 (2022) 108457,
//    doi:10.1016/j.knosys.2022.108457.
//  Reviewed in: M. A. Awadallah, M. Braik, L. AlAkhras et al., "White Shark
//    Optimizer and its Applications: A Systematic Review", Archives of
//    Computational Methods in Engineering 33, 7965-8033 (2026).
//
//  Sources of this transcription: the authors' MATLAB code WSO.m (as
//  republished; the boundary flags a, b, wo = xor(a,b), the fishing-school
//  update and the global-best update were checked against two independent
//  copies), and the port in pyMetaheuristic 7.4.4 (wso.py) for the parameter
//  block.
//
//  Algorithm (iteration k = 1..K, N sharks, K = (max_evals - N) / N):
//    mu = 2 / |2 - tau - sqrt(tau^2 - 4 tau)|, tau = 4.11 (= 0.7188)
//    f  = f_min + (f_max - f_min) / (f_max + f_min), f_min = 0.07, f_max = 0.75
//    mv = 1 / (a0 + exp((K/2 - k) / a1)),  a0 = 6.25, a1 = 100
//    ss = |1 - exp(-a2 k / K)|,             a2 = 0.0005
//    velocity:  v_i = mu v_i + w (wbest_nu(i) - x_i),
//               w = |(2 rand - (rand + rand)) / r|, r ~ U(1,3),
//               nu(i) a random shark (personal best wbest)
//    position:  with probability mv, the coordinates outside the box are set
//               to the violated bound (the others stay); otherwise x_i += v_i / f
//    fishing school: each coordinate with probability ss:
//               D = |rand (gbest_j - x_ij)|, x' = gbest_j + rand D sign(rand - 0.5),
//               shark 1: x_1j = x'; shark i > 1: x_ij = (x' + x_{i-1,j}) / 2 * rand
//    evaluation: only a shark lying completely inside the box is evaluated; a
//               shark outside keeps its position and is not evaluated (its
//               personal best is unchanged). Personal best on strict
//               improvement; f_best on improvement of a personal best.
//
//  Correction of the official code (default = corrected):
//    * global best (gbest): WSO.m sets gbest = wbest(index,:) with the index of
//      the INITIAL best shark ([fmin0,index] = min(fit) before the loop), not of
//      the shark i that improved the best value: f_best is right but gbest is
//      the personal best of that one shark. gbest = fixed (default) sets
//      gbest = wbest(i,:); gbest = code keeps the error.
//  Paper vs code: the paper's velocity (eq. 5) is
//      v = mu [v + p1 (gbest - x) c1 + p2 (wbest_nu - x) c2]
//    with p1, p2 schedules, a random frequency per shark (eq. 14) and a
//    fish-school update divided by 2 rand (eq. 19); the authors' code uses
//    v = mu v + w (wbest_nu - x), a constant f and "/2*rand". The code is
//    followed (the published results were obtained with it); mealpy
//    (OriginalWSO, 2026) documents the same mismatch and implements the
//    paper form instead.
//  Recommended settings (code): fmin = 0.07, fmax = 0.75, tau = 4.11
//    (mu = 0.7188), a0 = 6.25, a1 = 100, a2 = 0.0005; population 30 (the
//    paper's population size could not be checked).
//    * p1, p2 and the commented velocity variant of the code are not used.
//    * The run is reported with the best evaluated point (= f_best).
//  Other notes:
//    * Sharks outside the box use no evaluation, so an iteration may cost
//      fewer than N evaluations; the run continues past K (k > K, the
//      schedules stay defined) until max_evals, and stops exactly there.
//    * A non-finite position coordinate is reset to the box centre (the code
//      would propagate it).
//
//  Validation: D = 30, N = 30, 30030 evaluations, 25 runs, against an
//    independent Python transcription of WSO.m (medians, ours / reference):
//    defaults (gbest = fixed): sphere 8.3 / 12.0, rastrigin 16.5 / 15.1,
//    ackley 3.05 / 3.54, rosenbrock 28.9 / 29.3, griewank 1.09 / 1.10;
//    gbest = code: sphere 9.4 / 14.8 (ranges 3.7-197 / 2.6-73), rastrigin
//    18.0 / 16.7, rosenbrock 29.0 / 29.2, ackley 3.45 / 3.73, griewank 1.08 / 1.12.
//    (Slow convergence is the original behaviour: the velocity follows only the
//    personal best of a random shark, and the fishing school, the only gbest
//    term, acts on a fraction ss <= 5e-4 of the coordinates.)
//  Audit (optimsolution --audit): budget, bounds, reproducibility and result
//    consistency ok, no centre bias; strong structural bias towards the centre
//    of the box (original operators).
//
//  Options ([wso] in optimsolution.cfg): population (0 = 30), fmin (0.07),
//    fmax (0.75), tau (4.11), a0 (6.25), a1 (100), a2 (0.0005),
//    gbest (fixed | code).
// =============================================================================
#include "optimizer.h"

#include <random>
#include <string>
#include <vector>

namespace optimsolution {

class WSO : public Optimizer {
public:
    WSO() = default;
    ~WSO() override = default;

    std::string methodShortName() const override { return "wso"; }
    std::string methodFullName() const override {
        return "White Shark Optimizer (Braik et al., 2022)";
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

    // parameters (WSO.m)
    int    np_cfg_{0};          // 0 -> 30
    double fmin_{0.07}, fmax_{0.75};
    double tau_{4.11};
    double a0_{6.25}, a1_{100.0}, a2_{0.0005};
    bool   gbest_fixed_{true};   // corrected: gbest = wbest(i,:)

    bool        end_local_refine_{false};
    std::string end_local_method_{};

    // state
    std::uniform_real_distribution<double> U01_{0.0, 1.0};
    int D_{0}, N_{0};
    long long K_{1}, k_{0};
    int index0_{0};
    double mu_{0.0};
    std::vector<Vec> X_, V_, W_;   // positions, velocities, personal bests
    Vec fitness_;                  // personal best values
    Vec gbest_;
    double fmin0_{0.0};
};

} // namespace optimsolution
