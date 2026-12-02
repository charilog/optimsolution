#pragma once
// =============================================================================
//  SHADE-ILS -- SHADE with Iterative Local Search
//
//  Reference:
//    D. Molina, A. LaTorre, F. Herrera, "SHADE with Iterative Local Search
//    for Large-Scale Global Optimization", Proc. IEEE Congress on
//    Evolutionary Computation (CEC 2018, WCCI), Rio de Janeiro, 2018,
//    pp. 1252-1259. Winner of the CEC 2018 LSGO competition (CEC 2013 LSGO
//    benchmark, D = 1000, 3e6 evaluations).
//  Authors' code (Python): github.com/dmolina/shadeils -- shadeils.py
//    (ihshadels(), PoolLast, apply_localsearch(), reset_ls/reset_de),
//    SHADE.py (improve(), update_FCR(), shade_clip(), limit_memory()),
//    mts.py (mtsls(), _mtsls_improve_dim()).
//
//  Two variants (variant = code | paper). The authors' code differs from
//  the paper in several places, some of them through bugs; the published
//  results correspond to the CODE, run under Python 2 (see (*3) and
//  "Validation"), so variant = code is the default. variant only sets
//  defaults; every item can be set alone.
//
//                         code (repository, run as   paper (Table I and
//                         its README says)           Algorithm 1)
//    global LS            every iteration (*1)       once, at the start
//    FE_DE                min(50 D, 25000)           25000
//    FE_LS global         min(50 D, 25000)           25000
//    FE_LS local          min(10 D, 5000)            25000
//    threshold            0.01 (CLI default, *2)     0.05
//    ls_selection         best (*3)                  best
//    archive              code (*4)                  parent
//    inject               code (*5)                  fixed
//  Common: popsize 100, H = min(popsize, 100), restart after 3 bad
//  iterations, MTS initial step 0.2 * range, restart point = random member
//  + U(-0.01, 0.01) * range (the paper's text and formula disagree with
//  each other here; the code's rule is used in both variants).
//
//  (*1) `if not pool_global.is_empty()`: is_empty() compares dict_values
//       with 0, which is always False, so the global LS runs every time.
//  (*2) main() passes args.threshold, whose argparse default is 0.01; the
//       default of ihshadels() (0.05) is never used from the command line.
//  (*3) PoolLast.update_prob() returns the method at
//       np.argsort(dict.values())[-1].
//       ls_selection = best (default): under Python 2, values() is a list
//       and this is the paper's rule (Sec. III-B): the method with the
//       largest last improvement ratio, kept until it reports 0 or less
//       than its own previous value.
//       ls_selection = py3 (alias: code): under Python 3 (the README's
//       language) a dict_values object becomes a 0-d array, argsort gives
//       [0] and the FIRST method (mts) is returned: each pool tries every
//       method once, in random order (again after every restart), and
//       from then on always selects MTS-LS1.
//       The published results were obtained with the Python 2 behaviour:
//       (a) the all-zero branch of update_prob() calls
//       np.random.choice(dict.keys()), which works only on Python 2's
//       list (Python 3 raises ValueError), so the code was written for and
//       run under Python 2; (b) with best, F13 and F14 reproduce Table VII
//       (see "Validation"), while py3 ends far above the paper's worst run
//       on F13 (4 runs at 6e5: 2.8e8..8.7e8 vs 1.7e7..3.8e8; 3e6: 2.1e5 and
//       1.4e6 vs worst 3.3e5) and ~2x above on F14 at 6e5.
//  (*4) archive = code: SHADE.py appends population[i] -- a numpy VIEW of
//       row i -- to the archive and then overwrites that row in place with
//       the accepted trial, so the entry holds the NEW member, not the
//       replaced parent (checked with numpy). archive = parent: canonical
//       SHADE (Tanabe & Fukunaga), the replaced parent.
//  (*5) inject = code: ihshadels() computes bestId once, from the initial
//       population, and never updates it (SHADE's returned index goes to
//       another variable), so applySHADE() puts the current best into that
//       FIXED slot when it is better than the slot; SHADE.improve() then
//       also writes it into population[0] without updating its fitness.
//       inject = fixed: the current best replaces the population's best,
//       when better, with its true fitness.
//
//  One iteration (one_iteration()), as in ihshadels():
//    1. [global LS every iteration] LS on the current best, method from the
//       global pool, FE_LS_global evaluations, on the global MTS step sizes
//       SR_global (adapted in place). Otherwise this LS runs once, in init().
//    2. SR_local <- copy of SR_global (set_region_ls()); the local pool
//       picks this iteration's LS method.
//    3. SHADE for FE_DE evaluations on the persistent population, into
//       which the current best is injected; M_F / M_CR persist between calls.
//    4. LS on SHADE's best, FE_LS_local evaluations; the local pool is told
//       the improvement ratio I = (f_before - f_after) / |f_before|.
//    5. Restart test: r = (f_previous - f_now) / |f_previous|, f_previous =
//       fitness before step 1 (global LS every iteration) or before step 3.
//       r < threshold -> num_worse += 1 and, if this iteration's LS was
//       MTS-LS1, the MTS step sizes are reset; otherwise num_worse = 0.
//       num_worse >= restart_n -> restart: current best = random member +
//       U(-restart_perturb, restart_perturb) * range (clipped), new random
//       population, M_F = M_CR = 0.5, pools and MTS step sizes reset. The
//       best-ever solution is kept.
//
//  SHADE (SHADE.py, improve()), per generation, synchronous:
//    F_i ~ N(M_F[r], 0.1), CR_i ~ N(M_CR[r], 0.1), r uniform in [0, H)
//      (NORMAL distributions for both, no truncation or regeneration, as in
//      the code -- not the Cauchy F of Tanabe & Fukunaga),
//    p ~ U[2/NP, 0.2], pbest uniform among the int(p*NP) best,
//    v = x_i + F_i (x_pbest - x_i) + F_i (x_r1 - x_r2),
//      r1 from the population (!= i), r2 from the archive A (!= i, r1),
//    out-of-box components of v -> (x_i + bound) / 2 (shade_clip()),
//    binomial crossover u_j = v_j if U(0,1) < CR_i (no forced j_rand, as in
//      the code), selection f(u) <= f(x); strictly better -> archive entry
//      (see *4) and (F_i, CR_i, f(x) - f(u)) to the success sets,
//    A starts as a copy of the population at every SHADE call and is cut to
//      2 NP by a random subset after each generation (limit_memory()),
//    M_F[k] = weighted Lehmer mean of S_F, M_CR[k] = weighted mean of S_CR
//      (both clipped to [0,1]); k restarts at 0 at every SHADE call.
//
//  MTS-LS1 (mts.py): one pass over all dimensions in random order (x_i -=
//  SR_i; if worse, x_i += 0.5 SR_i from the original; no improvement ->
//  SR_i /= 2), then repeatedly on the dimension with the largest last
//  improvement until the LS budget is spent; finally SR_i < 1e-15 -> reset.
//  Verified bit-identical (x, f, SR, evaluations) against a transcription
//  of mts.py.
//
//  L-BFGS-B ("grad"): the code calls scipy.optimize.fmin_l_bfgs_b with a
//  forward-difference gradient (approx_grad, epsilon = 1e-8, m = 10,
//  factr = 1e7, pgtol = 1e-5, maxfun = LS budget). Ported here routine by
//  routine from L-BFGS-B 3.0 (the Fortran code scipy wraps): generalized
//  Cauchy point, direct primal subspace minimization with the v3.0
//  projection test, More-Thuente line search (dcsrch/dcstep; ftol 1e-3,
//  gtol 0.9, xtol 0.1, at most 20 trials), the same update-skipping and
//  stopping rules; forward-difference gradient with absolute step eps
//  (backward at the upper bound), 1 + D evaluations per f-and-g. Checked
//  against scipy 1.18 on bounded test problems (same iterates to 4-8
//  digits). The only intended difference: the evaluation cap is never
//  exceeded (scipy checks maxfun only after a completed iteration).
//
//  Other differences from the code (artefacts, no effect on the algorithm):
//   - Evaluation accounting: the code adds to its counter the evaluation at
//     which SHADE last improved (not the evaluations it spent), counts
//     MTS-LS1 as exactly maxevals and evaluates some points twice. Here
//     every real evaluation counts against max_evals. (The published
//     milestones were recorded by the benchmark itself, on real
//     evaluations, so they are comparable with this port.)
//   - Pool with all improvements 0: the code enters the debugger
//     (ipdb.set_trace()); here a method is drawn at random, as the line
//     after the breakpoint attempts.
//   - Improvement ratios divide by |f_before| (the code divides by
//     f_before, assuming f >= 0 as in the CEC LSGO suite; same there).
//   - For F13/F14 of CEC 2013 LSGO (D = 905) the code works in dim = 1000
//     (95 variables without effect); here the problem's own D is used.
//
//  Validation (CEC 2013 LSGO, D = 1000/905, 3e6 evaluations, 2 runs per
//  function, the defaults: variant = code, ls_selection = best): 87 of the
//  90 milestone values (15 functions x 3 milestones x 2 runs) lie inside
//  the paper's Table VII range (best..worst of 25 runs), all 30 values at
//  3e6 among them, close to the medians (e.g. F13 4.1e4 / 7.7e4 vs median
//  8.3e4, F14 6.2e6 / 5.6e6 vs 5.7e6, F12 3.99 / 3.99 vs 3.99); the other
//  three lie just outside at an early milestone (F1 at 1.2e5: 2.2e5 vs
//  worst 1.4e5; F9 at 1.2e5: 3.7e8 vs 3.5e8; F10 at 6e5: 9.40e7 vs 9.39e7).
//  (An earlier check of one run per function with ls_selection = py3 had
//  passed F13 by chance; 4 runs showed the gap described in (*3).)
//
//  Starting point: start = center (default; the midpoint of the box is
//  evaluated and replaces the population's best if better, as in the paper
//  and the code) | init (no midpoint). NOTE: start = center gives the
//  method a free hit on benchmarks whose optimum is at the centre of the
//  box (unshifted sphere, rastrigin, ...); use start = init there.
// =============================================================================

#include "optimizer.h"

#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace optimsolution {

namespace shadeils_detail {

using EvalFn   = std::function<double(const Vec&)>;
using BudgetFn = std::function<bool()>;   // true while the run budget is not spent

struct LSResult {
    Vec x;
    double f{std::numeric_limits<double>::infinity()};
    long long evals{0};
};

// MTS-LS1 (mts.py: mtsls). `firstOrder` is the random order of the first
// pass (a permutation of 0..D-1, supplied by the caller). SR is updated in
// place. Never returns a point worse than (x0, f0).
LSResult mtsls1(const EvalFn& f, const Vec& x0, double f0, const Vec& lb, const Vec& ub,
                long long maxevals, Vec& SR, const std::vector<int>& firstOrder,
                double srInitFrac, const BudgetFn& budget);

struct LbfgsbOptions {
    int    m     = 10;     // stored correction pairs (scipy default)
    double eps   = 1e-8;   // forward-difference step (scipy approx_grad default)
    double pgtol = 1e-5;   // projected-gradient tolerance (scipy default)
    double factr = 1e7;    // relative reduction tolerance factor (scipy default)
};

// L-BFGS-B 3.0 with forward-difference gradients (see header comment).
// Uses at most `maxevals` evaluations; never returns a point worse than
// (x0, f0).
LSResult lbfgsb(const EvalFn& f, const Vec& x0, double f0, const Vec& lb, const Vec& ub,
                long long maxevals, const LbfgsbOptions& opt, const BudgetFn& budget);

} // namespace shadeils_detail

class SHADEILS : public Optimizer {
public:
    SHADEILS() = default;
    ~SHADEILS() override = default;

    std::string methodShortName() const override { return "shadeils"; }
    std::string methodFullName() const override {
        return "SHADE-ILS: SHADE with Iterative Local Search (Molina, LaTorre & Herrera, CEC 2018)";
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
    enum LSMethod { kMTS = 0, kGrad = 1 };

    // PoolLast (shadeils.py): every method once, in random order; then the
    // method with the largest LAST improvement ratio, re-chosen only when the
    // current one reports 0 or less than its own previous value.
    struct PoolLast {
        std::vector<int> options;
        std::vector<int> first;       // still to try once (popped from the back)
        std::vector<double> imp;      // last improvement ratio, per option
        int current{-1};              // -1 = none ("self.new is None")
        bool codeSelection{false};    // true: ls_selection = py3 (see above)
        void reset(std::mt19937_64& rng);
        int  getNew(std::mt19937_64& rng);
        void improvement(int method, double ratio, std::mt19937_64& rng);
        int  update(std::mt19937_64& rng) const;
        int  indexOf(int method) const;
    };

    double eval(const Vec& x);          // budget-aware; tracks best_x_/best_f_
    bool   budgetLeft() const { return prob_ && prob_->calls() < max_evals_; }
    void   resetPopulation();           // reset_de(): random population, M_F = M_CR = 0.5
    void   resetLS();                   // reset_ls(): SR_global = sr_init * range
    void   runShade(long long fe);      // applySHADE() + SHADE.improve()
    shadeils_detail::LSResult applyLS(int method, const Vec& x, double fx,
                                      long long fe, Vec& SR);
    void   restart();
    double ratio(double before, double after) const;   // get_ratio_improvement()
    void   adoptBestOfPopulation();

    // ---- configuration ----
    std::string variant_{"code"};
    int    shade_H_cfg_{0};             // 0 -> min(population, 100)
    long long fe_de_cfg_{0}, fe_ls_global_cfg_{0}, fe_ls_local_cfg_{0};   // 0 -> variant default
    int    global_ls_every_iter_cfg_{-1};                                 // -1 -> variant default
    double threshold_cfg_{-1.0};        // < 0 -> variant default
    double threshold_{0.01};
    int    restart_n_{3};
    double restart_perturb_{0.01};
    double sr_init_frac_{0.2};
    std::string ls_methods_{"mts,grad"};
    std::string ls_selection_cfg_, archive_cfg_, inject_cfg_;   // "" -> variant default
    std::string ls_selection_{"best"};
    std::string archive_mode_{"code"};
    std::string inject_mode_{"code"};
    int inject_slot_{0};            // inject = code: bestId of the initial population
    std::string start_{"center"};
    shadeils_detail::LbfgsbOptions lbfgs_opt_{};
    bool        end_local_refine_{false};
    std::string end_local_method_{};

    // ---- resolved at init() ----
    long long fe_de_{25000}, fe_ls_global_{25000}, fe_ls_local_{5000};
    bool global_ls_every_iter_{true};
    std::vector<int> methods_;

    // ---- state ----
    std::vector<Vec> X_;
    Vec FX_;
    Vec memF_, memCR_;
    Vec cur_x_;
    double cur_f_{std::numeric_limits<double>::infinity()};
    Vec SR_global_, SR_local_;
    PoolLast pool_global_, pool_local_;
    int num_worse_{0};
    int num_restarts_{0};
};

} // namespace optimsolution
