#pragma once
// =============================================================================
//  GRACE -- Gradient-informed Relay with Adaptive Credit of Engines
//
//  A relay hybrid for large-scale global optimization (designed for, and
//  evaluated on, the CEC 2013 LSGO suite: D = 1000 / 905, 3e6 evaluations).
//  Four search engines work in turn on ONE shared incumbent (cur_x_) and one
//  shared DE population; the run budget is spent in slices of
//  B = min(50 D, 25000) evaluations, and EVERY slice goes to the engine drawn
//  by probability matching on the engines' credit (below). One iteration
//  (= one "epoch") is ls_per_epoch + 1 = 3 slices followed by the restart test.
//  (de_in_pool = 0 gives the alternative layout LS slice -> DE slice -> LS
//  slice, with a fixed DE share of 1/3; used for the ablation.)
//
//  Engines
//  -------
//  DE  : L-SHADE-style current-to-pbest/1 with an external archive and a
//        success-history memory (H = 6, |A| = 2.6 NP, p = 0.11; Tanabe &
//        Fukunaga 2014), NP = 100 fixed. Difference from SHADE/L-SHADE:
//        CREDIT-WEIGHTED CROSSOVER -- the binomial crossover probability of
//        dimension d is CR * w_d, with w_d in [1 - xw, 1 + xw] set by the
//        rank of d in the shared dimension score (see "Shared information");
//        the mean of w is 1, so the expected number of changed genes is
//        still CR * D. The incumbent replaces the WORST member (the
//        population's own best is kept).
//
//  CLS : coordinate search with per-dimension step s_d AND per-dimension
//        preferred direction sign_d. A try moves x_d by sign_d * s_d; on
//        success the step EXPANDS (s_d *= 2); otherwise x_d - sign_d s_d / 2
//        is tried and, on success, sign_d flips; if both fail s_d shrinks by
//        a RANDOM factor U(0.4, 0.6) (so the steps do not stay on one dyadic
//        lattice, which helps CLS cross the periodic basins of Rastrigin-type
//        functions). Step restart: when a whole pass over the dimensions
//        brings no gain, every collapsed step (< 1e-8 of the range) restarts
//        at U(0.02, 0.2) of the range (also any step below 1e-15).
//        Dimensions are visited greedily by score = max(last actual gain,
//        gradient-predicted gain), see below. First call (and after a
//        restart): one full sweep in random order. s_d starts at half of the
//        population's spread in d. (Related to MTS-LS1 / MMTS, which have
//        no direction memory, no step expansion and no gradient ordering.)
//
//  QN  : projected L-BFGS (two-loop recursion, m = 10 pairs) with a
//        forward-difference gradient (h_i = sqrt(eps) max(1, |x_i|)) and an
//        Armijo backtracking line search with safeguarded quadratic
//        interpolation (only f is evaluated at trial points; the gradient is
//        evaluated once per accepted step). The (s, y) memory PERSISTS
//        between calls (curvature is reused when the engine is selected
//        again); it is cleared on a failed line search and on restart.
//
//  ES  : (mu/mu_w, lambda)-ES around the incumbent, lambda = 4 + 3 ln D,
//        sampling from a SHARED DIRECTION MEMORY:
//            z = sqrt(1 - g) z0 + sqrt(g / l) sum_k z_k q_{j_k},  l = 4,
//        where the q's are recent successful displacements of ALL engines
//        (DE best-move, CLS call displacement, QN call displacement, ES
//        evolution path), each scaled to norm sqrt(D). Step size by the
//        median success rule (Ait Elhara, Auger & Hansen, GECCO 2013):
//        c = 0.3, d = 2 (D - 1) / D, quantile 0.3. sigma, the path and the
//        memory persist between calls; the mean restarts at the incumbent.
//
//  Shared information
//  ------------------
//   * Dimension score: after every QN gradient, the predicted gain of each
//     coordinate, |g_d| s_d / 2 (in f units, like the actual gains that CLS
//     records), is stored; score_d = max(actual gain, predicted gain). CLS
//     visits dimensions in score order; DE weights its crossover by the
//     score rank. The gradient therefore costs nothing extra to CLS/DE.
//   * Direction memory: see ES (capacity 2 ceil(sqrt(D)), FIFO).
//
//  Credit and engine selection
//  ---------------------------
//  r = log1p((f_before - f_after) / |f_after|) / evaluations   (scale-free;
//  equals log(f_before / f_after) per evaluation when f > 0), smoothed per
//  engine with an EMA (alpha = 0.5). Engine k is drawn with probability
//      p_k = floor_k + (1 - sum floor) q_k / sum q,
//  floor = 0.1 for CLS, QN and ES and 0.25 for DE (the explorer keeps at
//  least a quarter of the slices). Warm-up: every engine once, DE first.
//
//  Restart and elite return
//  ------------------------
//  If the incumbent improved by less than 0.1 % (relative) over the last 3
//  epochs, the run restarts: new population (with the [init] options), new
//  incumbent = its best, engine states and credits reset. The best-ever point
//  is kept (best_x_) together with the engine states it was found with.
//  ELITE RETURN: when 90 % of the budget is spent and the incumbent is worse
//  than the best-ever point, the incumbent goes back to the best-ever point
//  (with its saved engine states), so the end of the budget refines it.
//
//  Parameters ([grace] in optimsolution.cfg) are fixed for every problem;
//  none is set per function. All defaults come from the cited literature or
//  are stated as this method's choice above.
// =============================================================================

#include "optimizer.h"

#include <deque>
#include <limits>
#include <string>
#include <vector>

namespace optimsolution {

class GRACE : public Optimizer {
public:
    GRACE() = default;
    ~GRACE() override = default;

    std::string methodShortName() const override { return "grace"; }
    std::string methodFullName() const override {
        return "GRACE: Gradient-informed Relay with Adaptive Credit of Engines (large-scale)";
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
    enum Engine { kCLS = 0, kQN = 1, kES = 2, kDE = 3, kNumLS = 4 };

    // Saved states of the local engines (for elite return).
    struct LocalState {
        Vec clsStep, clsSign, clsGain, clsPred;
        std::deque<Vec> S, Y;
        double esSigma{0.0};
        Vec esPath;
        double esS{0.0};
        bool valid{false};
    };

    // ---- helpers ----
    double eval(const Vec& x);
    bool   budgetLeft() const { return prob_ && prob_->calls() < max_evals_; }
    long long calls() const { return prob_ ? prob_->calls() : 0; }
    void   clip(Vec& x) const;
    void   setIncumbent(const Vec& x, double f);
    void   pushDirection(const Vec& from, const Vec& to);
    double dimScore(int d) const { return std::max(cls_gain_[d], cls_pred_[d]); }
    int    chooseEngine();
    void   creditEngine(int k, double fBefore, double fAfter, long long used);
    double creditOf(double fBefore, double fAfter, long long used) const;
    void   newPopulation();
    void   resetLocalEngines();
    void   saveLocalState(LocalState& st) const;
    void   loadLocalState(const LocalState& st);
    Vec    populationSpread() const;

    // ---- engines (each spends about `budget` evaluations) ----
    void runDE(long long budget);
    void runCLS(long long budget);
    void runQN(long long budget);
    void runES(long long budget);
    void runLS(int engine, long long budget);
    bool fdGradient(const Vec& x, double fx, Vec& g, long long& used);

    void restart();
    void debugLine(const char* what, double before) const;

    // ---- configuration ----
    int    np_cfg_{100};
    int    H_{6};
    double arc_rate_{2.6};
    double pbest_rate_{0.11};
    double xw_{0.5};                 // crossover weight spread (0 = plain binomial)
    long long slice_cfg_{0};         // 0 -> min(50 D, 25000)
    int    ls_per_epoch_{2};
    double p_min_{0.1};
    double credit_alpha_{0.5};
    int    restart_window_{3};
    double restart_threshold_{0.001};
    double elite_return_at_{0.9};
    int    qn_m_{10};
    int    es_lmix_{4};
    bool   use_gradient_info_{true}; // ablation switch: QN gradient -> CLS/DE score
    bool   use_shared_dirs_{true};   // ablation switch: other engines feed ES memory
    std::string engines_{"cls,qn,es"};
    double de_floor_{0.25};          // selection floor of DE (< 0: credit_floor)
    bool   de_in_pool_{true};        // DE competes for slices by credit (else: one fixed DE slice per epoch)
    bool   cls_random_shrink_{true}; // CLS: random step shrink / restart (else: halves, restarts at 0.1 range)
    double cls_shrink_spread_{0.1};  // CLS: a failed step shrinks by U(0.5 - spread, 0.5 + spread)
    bool        end_local_refine_{false};
    std::string end_local_method_{};

    // ---- resolved at init() ----
    int D_{0};
    long long slice_{25000};
    Vec range_;
    std::vector<int> engines_on_;

    // ---- incumbent ----
    Vec    cur_x_;
    double cur_f_{std::numeric_limits<double>::infinity()};

    // ---- DE ----
    std::vector<Vec> X_;
    Vec FX_;
    std::vector<Vec> archive_;
    Vec memF_, memCR_;
    int memK_{0};

    // ---- CLS ----
    Vec cls_step_, cls_sign_, cls_gain_, cls_pred_;
    bool cls_sweep_pending_{true};

    // ---- QN ----
    std::deque<Vec> qnS_, qnY_;
    Vec qn_x_, qn_g_;
    double qn_f_{std::numeric_limits<double>::infinity()};
    bool qn_g_valid_{false};

    // ---- ES ----
    bool   es_init_{false};
    double es_sigma_{0.0};
    double es_s_{0.0};
    Vec    es_path_;
    long long es_gen_{0};
    std::deque<Vec> dirs_;
    int    dir_cap_{64};

    // ---- relay / restart ----
    Vec  credit_;
    std::vector<bool> credit_set_;
    std::vector<int> warmup_;
    std::deque<double> epoch_f_;     // incumbent value at the end of recent epochs
    LocalState elite_state_;
    bool elite_returned_{false};
    int  restarts_{0};
};

} // namespace optimsolution
