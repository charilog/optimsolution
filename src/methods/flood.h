#pragma once
// =============================================================================
//  Flood Algorithm (FLA)
//
//  Reference:
//    M. Ghasemi, K. Golalipour, M. Zare, S. Mirjalili, P. Trojovsky,
//    L. Abualigah, R. Hemmati, "Flood algorithm (FLA): an efficient inspired
//    meta-heuristic for engineering optimization", The Journal of
//    Supercomputing 80, 22913-23017 (2024), doi:10.1007/s11227-024-06291-7.
//  Used in: A. Ebrahimzadeh, R. Khanduzi, A. Jajarmi, "Collocation method with
//    flood-based metaheuristic optimizer for optimal control on a multi-strain
//    COVID-19 model", IJOCTA 15(2) 294-310 (2025), where it is called FBMO
//    (eq. 53-58 of that paper restate the FLA equations).
//
//  Sources of this transcription: the FLA paper's equations (flood move with
//  (Pk)^randn / Iter, Pe_i squared, test "if rand > rand + Pe_i", Ne = 5 as the
//  best value of the paper's Ne study), the restatements in Mathematics 13(1)
//  19 (2025, eq. 19-25), Ebrahimzadeh et al. (2025, eq. 53-58) and Sci. Rep.
//  (2025, doi:10.1038/s41598-025-29231-8), and the port in pyMetaheuristic
//  7.4.4 (flood_a.py). The authors' MATLAB code (optim-app.com/projects/fla)
//  was not read.
//
//  Algorithm, iteration t = 1..T (T = (max_evals - N) / N):
//    PK = (1.2/t) [ sqrt(T t^2 + 1) + ln( sqrt(T t^2 + 1) + T/4 ) / ((T/4) t) ]^(-2/3)
//         (water-loss coefficient, eq. 54)
//    for every mass i (population N, default 30):
//      Pe_i = ((f_i - f_min) / (f_max - f_min))^2        (current population, eq. 56)
//      if rand > rand + Pe_i:                             (flood move)
//          x_new = x_i + (PK^randn / t) (rand .* (ub - lb) + lb)        (eq. 55)
//      else:                                              (regular move)
//          x_new = x_best + rand .* (x_j - x_i),  j != i random         (eq. 53)
//      clip to the box; replace x_i if better (greedy); update the best.
//    Pt = |sin(rand / t)|                                  (eq. 57)
//    if rand < Pt: the Ne worst masses evaporate and Ne new masses
//          x_e = x_best + rand (rand .* (ub - lb) + lb)  (scalar rand times a
//          uniform point of the box, clipped; eq. 58) replace them
//          unconditionally (Ne = 5).
//    Rand .* is a vector of independent U(0,1); randn is one N(0,1) per mass.
//
//  Points where the sources differ (options; defaults = the FLA paper):
//    * flood test (flood_test): uniform (default) -> "rand > rand + Pe_i", as
//      in the FLA paper itself and the port; gauss -> "randn > rand + Pe_i",
//      a misprint in Ebrahimzadeh et al. (kept only for comparison).
//      With the uniform test the best mass floods with probability 1/2 and the
//      worst never; with the Gaussian test 0.31 and 0.07.
//    * Pt: |sin(rand / t)| (Ebrahimzadeh et al., port); one extraction of
//      Mathematics 13(1) 19 reads sin(rand^Iter), of the same size (mean
//      about 0.5/t vs 1/(t+1)).
//    * logarithm in PK (pk_log): paper -> ln(sqrt(T t^2+1) + T/4) (all papers);
//      port -> ln(sqrt(T t^2+1) + (T/4) t). The two differ by < 1e-3 relative
//      for T >= 100 (the log term is divided by (T/4) t).
//  Other notes:
//    * f_max == f_min: Pe_i = 0.
//    * The flood and egg moves add a point of the box (not a difference of
//      positions), so they depend on where the box lies; this is the
//      original operator.
//    * The run stops exactly at max_evals, also inside an iteration.
//
//  Validation: D = 30, N = 30, T = 1000, 25 runs, against an independent Python
//    transcription of the equations above (medians, ours / reference):
//    sphere 6.3e-29 / 2.0e-29, rastrigin 94.5 / 86.6, rosenbrock 15.5 / 14.6,
//    ackley 6.4 / 7.4, griewank 14/25 runs at 0 (median 4.9e-15) / median 0.027
//    (means 0.021 / 0.027). flood_test = gauss: rastrigin 67.7, ackley 7.0.
//    Published FLA results could not be compared (paper and code not read).
//  Audit (optimsolution --audit): budget, bounds, reproducibility and result
//    consistency ok, no centre bias; strong structural bias towards the upper
//    bound: the flood move and the new masses add s (rand (ub-lb) + lb), which
//    is positive on a box such as [0,1]^D (original operator).
//
//  Recommended settings: Ne = 5 (the FLA paper's study of Ne); population:
//    the paper reports that the best size depends on the function type; 30 is
//    the value used with the FLA defaults in applications (Sci. Rep. 2025).
//
//  Options ([flood] in optimsolution.cfg): population (0 = 30), ne (5),
//    flood_test (uniform | gauss), pk_log (paper | port).
// =============================================================================
#include "optimizer.h"

#include <random>
#include <string>
#include <vector>

namespace optimsolution {

class FloodAlgorithm : public Optimizer {
public:
    FloodAlgorithm() = default;
    ~FloodAlgorithm() override = default;

    std::string methodShortName() const override { return "flood"; }
    std::string methodFullName() const override {
        return "Flood Algorithm FLA (Ghasemi et al., 2024)";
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
    void   clip(Vec& x) const;

    // parameters
    int  np_cfg_{0};          // 0 -> 30
    int  ne_{5};
    bool gauss_test_{false};  // false: rand > rand + Pe (port); true: randn > rand + Pe (Ebrahimzadeh et al.)
    bool pk_log_port_{false}; // false: ln(k + T/4) (papers); true: ln(k + (T/4) t) (port)

    bool        end_local_refine_{false};
    std::string end_local_method_{};

    // state
    std::uniform_real_distribution<double> U01_{0.0, 1.0};
    std::normal_distribution<double>       N01_{0.0, 1.0};
    int D_{0}, N_{0};
    long long T_{1}, t_{0};
    std::vector<Vec> X_;
    Vec F_;
    Vec xbest_;
    double fbest_{0.0};
};

} // namespace optimsolution
