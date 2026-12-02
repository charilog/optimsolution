#pragma once
// =============================================================================
//  Snake Optimizer (SO)
//
//  Reference:
//    F. A. Hashim, A. G. Hussien, "Snake Optimizer: A novel meta-heuristic
//    optimization algorithm", Knowledge-Based Systems 242 (2022) 108320,
//    doi:10.1016/j.knosys.2022.108320.
//    Authors' MATLAB code: MATLAB File Exchange 106465 ("Snake Optimizer", SO.m).
//  Used in: H. Yang, Q. Diao, W. Chan, "A snake optimizer-based kernel extreme
//    learning machine for classification", IJOCTA 16(4) 1216-1232 (2026)
//    (SKELM: the original SO tunes C and sigma of a KELM).
//
//  Algorithm (as SO.m):
//    N snakes, split into Nm = round(N/2) males and Nf = N - Nm females.
//    Per iteration t = 1..T:
//      Temp = exp(-t/T)                         (eq. 4)
//      Q    = min(1, c1 exp((t-T)/T)), c1 = 0.5 (eq. 5, food quantity)
//      Q < 0.25  -> exploration (no food), per coordinate j:
//                   x_new = x_rand(j) +- c2 A ((ub-lb) rand + lb),
//                   A = exp(-f_rand / f_i), c2 = 0.05; the random snake and
//                   the sign are drawn for every coordinate (eq. 6-9)
//      Q >= 0.25, Temp > 0.6 -> exploitation, hot: move around the food
//                   x_new = x_food +- c3 Temp rand (x_food - x_i), c3 = 2 (eq. 10)
//      Q >= 0.25, Temp <= 0.6 -> cold: with probability 0.4 fight mode
//                   x_new = x_i + c3 F rand (Q x_best,other - x_i),
//                   F = exp(-f_best,other / f_i)           (eq. 11-14)
//                   else mating mode with the i-th snake of the other sex
//                   x_new = x_i + c3 rand M (Q x_other,i - x_i),
//                   M = exp(-f_other,i / f_i)              (eq. 15-18),
//                   then with probability 1/2 the worst male and the worst
//                   female are replaced by eggs lb + rand (ub - lb)  (eq. 19-20)
//    Every trial is clipped to the box, evaluated, and accepted only if better
//    (greedy). Food = best of the best male and the best female.
//    Phases over a run: exploration for t < 0.307 T, hot exploitation up to
//    t = 0.511 T, then fight / mating.
//
//  Faithfulness notes (deviations from SO.m, none active on even N and
//  finite values):
//    * The f_i + eps divisions of SO.m are kept (eps = 2.22e-16); the ratios
//      assume non-negative objective values, as the original.
//    * N odd: SO.m indexes the opposite sex with i <= Nm > Nf and stops with an
//      index error; here the partner index is min(i, Nf-1) (and min(i, Nm-1)).
//    * A trial coordinate that is NaN (inf * 0 in an exp() overflow) is set to
//      the current coordinate before clipping (SO.m would evaluate a NaN point
//      and reject it).
//    * The eggs use one scalar rand for all coordinates, as SO.m
//      (lb + rand*(ub-lb), a point on the box diagonal); egg = vector draws one
//      rand per coordinate.
//    * T = (max_evals - N) / N iterations (SO.m: T is an input, N evaluations
//      per iteration after N for the initial population). The run stops
//      exactly at max_evals, also inside an iteration.
//
//  Validation: D = 30, N = 30, T = 1000 (30030 evaluations), 25 runs, against an
//    independent Python transcription of SO.m (medians, ours / reference):
//    sphere 3.8e-193 / 4.6e-193, rastrigin 0 / 0, rosenbrock 0.093 / 0.045
//    (means 0.22 / 0.12, ranges overlap), ackley 4.0e-15 / 4.0e-15, griewank 0 / 0.
//    The structure (constants, phases, equations) also matches the port in
//    pyMetaheuristic 7.4.4 (so_snake.py) and the restatements of the paper
//    (c1 = 0.5, c2 = 0.05, c3 = 2, thresholds 0.25 / 0.6). Fight mode is
//    "rand > 0.6" (probability 0.4) as in SO.m and Algorithm 1 of the paper;
//    a 2026 survey that writes "rand < 0.6" is not followed.
//  Recommended settings: N = 30 (the usual setting with SO.m; restatements of
//    the paper report 30) and the constants
//    above. No programming error of SO.m needs a correction (the odd-N index
//    error is handled as described above).
//  Audit (optimsolution --audit): budget, bounds, reproducibility and result
//    consistency ok; centre bias towards the origin (4/8 problems) and moderate
//    structural bias towards the lower bound. Both come from the original
//    operators (Q x_best and Q x_other contract towards the origin, the
//    exploration step adds c2 A (rand (ub-lb) + lb)); on problems whose optimum
//    is at the origin SO is therefore favoured (e.g. 1e-193 on sphere).
//
//  Options ([snake] in optimsolution.cfg): population (0 = 30, as the paper),
//    c1, c2, c3, threshold (0.25), threshold2 (0.6), egg (scalar | vector).
// =============================================================================
#include "optimizer.h"

#include <random>
#include <string>
#include <vector>

namespace optimsolution {

class SnakeOptimizer : public Optimizer {
public:
    SnakeOptimizer() = default;
    ~SnakeOptimizer() override = default;

    std::string methodShortName() const override { return "snake"; }
    std::string methodFullName() const override {
        return "Snake Optimizer (Hashim & Hussien, 2022)";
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
    int    randInt(int n) { return std::uniform_int_distribution<int>(0, n - 1)(rng_); }
    double flag() { return (u01() < 0.5) ? 1.0 : -1.0; }    // vec_flag(floor(2*rand+1))
    void   bestOf(const Vec& f, int& idx) const;
    void   evaluateGroup(std::vector<Vec>& X, Vec& F, std::vector<Vec>& Xn);

    // parameters (SO.m)
    int    np_cfg_{0};            // 0 -> 30
    double c1_{0.5};
    double c2_{0.05};
    double c3_{2.0};
    double threshold_{0.25};
    double threshold2_{0.6};
    bool   egg_vector_{false};

    bool        end_local_refine_{false};
    std::string end_local_method_{};

    // state
    std::uniform_real_distribution<double> U01_{0.0, 1.0};
    int D_{0}, N_{0}, Nm_{0}, Nf_{0};
    long long T_{1}, t_{0};
    std::vector<Vec> Xm_, Xf_;
    Vec fm_, ff_;
    Vec xbest_m_, xbest_f_, xfood_;
    double fbest_m_{0.0}, fbest_f_{0.0};
};

} // namespace optimsolution
