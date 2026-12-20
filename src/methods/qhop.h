#pragma once
// =============================================================================
//  QHOP -- Quadratic-gain scheduling, coordinate HOPping and dominant-block search,
//          for large-scale global optimization (CEC 2013 LSGO: D = 1000,
//          3e6 evaluations).
//
//  Skeleton (not claimed as new): every epoch is LS slice -> DE slot -> LS slice,
//  slices of B = min(50 D, 25000) evaluations, as in SHADE-ILS (Molina et al. 2018).
//  The LS slices go to coordinate search (CLS), L-BFGS-B 3.0 with forward
//  differences (fresh each call), a mixture ES, or the dominant-block engine DS,
//  drawn by probability matching on a log-improvement-per-evaluation credit
//  (floor 0.1). The DE slot (L-SHADE-style DE, Tanabe & Fukunaga 2014) runs with
//  probability max(0.25, credit_DE / best local credit). Return to the best-ever
//  point at 90 % of the budget; final precision phase from 95 % (L-BFGS with
//  central differences, then coordinate search with dyadic steps). No restarts by
//  default (restart_threshold = 0): on functions with a high floor (Ackley) the
//  relative stagnation test fired every few hundred thousand evaluations and
//  threw away converged coordinates and polished blocks.
//
//  Coordinate search move rules (engineering, chosen online, the same for all
//  problems). DS's screening also classifies the coupling of the leading variables
//  (interaction closure of 1 variable: separable; 2 .. ds_kmin-1: sparse, as in a
//  chain; a block; more than ds_kmax_frac * D variables: dense). Before the first
//  screening, and as long as neither a block nor dense coupling has been seen, CLS
//  uses the MTS-LS1 rule (Tseng & Chen 2008: probe x - SR, then x + SR/2; no
//  expansion); on a coupled curved valley (Rosenbrock) expanded steps overshoot
//  into the wrong branch of the valley. With blocks or dense coupling it uses the
//  QHOP rule (forward probe, half step back; the step doubles after a successful
//  forward probe): light blocks and long ill-conditioned directions need long moves.
//
//  MECHANISMS CLAIMED AS NEW (switches in [qhop]):
//
//  1. Quadratic-gain scheduling (quadratic_gain). The two probes that CLS already
//     evaluates per coordinate, with f(x), give the coordinate's quadratic model
//     at no extra cost; the next visit starts with its Newton step -g/h, calibrated
//     by the realized/predicted gain of past Newton steps (globally and per
//     coordinate). Whether a CLS call uses the Newton steps is chosen by credit.
//
//  2. Coordinate basin hopping with a free multimodality test (coordinate_hop).
//     The same probe fits give a scale-consistency test: the fitted curvature of a
//     smooth coordinate does not depend on the probe scale; that of a multimodal
//     one grows sharply as the scale shrinks below the basin size (factor > 4 at
//     an 8x smaller scale). Converged coordinates that fail the test hop k = 1 or 2
//     learned basin spacings, refine in 1-D and keep the result only if f
//     decreases. A converged coordinate held at a bound (its 1-D minimum is cut by
//     the box) walks inwards with growing steps until f, after rising out of the
//     cut basin, falls again, refines there, and keeps the point if better.
//
//  3. Dominant-block engine DS (engine "ds"; see the comment above dsScreen):
//     sensitivity screening by one-variable probes; interaction closure of the
//     most sensitive variable only (second differences, one evaluation per
//     candidate -- the differential-grouping test, used on demand instead of a full
//     decomposition); the block is polished on its variables by full BFGS if
//     mechanism 2 flags it multimodal, else by L-BFGS with min(k, 50) pairs (the
//     diagonal second derivatives that the central differences give for free serve
//     as the initial inverse Hessian) and, only if mechanism 2 flags most of its
//     variables multimodal, searched by CMA-ES on its variables: one local run
//     right after each stop of the block solver (it leaves saddles and kinks of the
//     cos terms where gradient steps stall), then wide IPOP runs (other basins).
//     Blocks are visited in rounds (a visit is capped; then the block waits until
//     the round is over; an option, off by default, takes it again at once if its
//     visit was cut by the cap and it is still ds_dominance times more sensitive
//     than every unvisited variable) and kept in a cache.
//
//  EXPERIMENTAL, OFF BY DEFAULT: metric basin hopping (metric_hop): hops drawn from
//  N(0, sigma^2 H), H the L-BFGS inverse-Hessian approximation, when the own L-BFGS
//  stalls (Zhang & Sutton 2011 sampler). It never triggered in the tests.
//
//  All parameters are fixed for every problem.
// =============================================================================

#include "optimizer.h"

#include <deque>
#include <limits>
#include <string>
#include <vector>

namespace optimsolution {

class QHOP : public Optimizer {
public:
    QHOP() = default;
    ~QHOP() override = default;

    std::string methodShortName() const override { return "qhop"; }
    std::string methodFullName() const override {
        return "QHOP: Quadratic-gain scheduling, coordinate HOPping and dominant-block search (large-scale)";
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
    enum Engine { kCLS = 0, kQN = 1, kES = 2, kDE = 3, kQBH = 4, kQB = 5, kDS = 6, kNumLS = 7 };

    // Saved states of the local engines (for elite return).
    struct LocalState {
        Vec clsStep, clsSign, clsGain, clsPred;
        Vec mg, mh, spacing;
        double qbhSigma{0.0};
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
    void runCLSmts(long long budget);
    // ---- Dominant-subspace engine (DS) ----
    struct SubCMA {
        int n = 0, lambda = 0, mu = 0;
        double mueff = 0, cs = 0, ds = 0, cc = 0, c1 = 0, cmu = 0, chiN = 0;
        Vec w, m, pc, ps, Dd;
        std::vector<Vec> C, B;
        double sigma = 0.0;
        long long gen = 0, eigenGen = 0;
        double runBest = 0.0;
        double bestMedian = 0.0;
        bool local = false;
        long long stall = 0;
        bool active = false;
    };
    void dsScreen();
    void dsMarkUnfinished(bool unfinished);
    void dsStart(bool restart);
    void dsEigen();
    bool dsLbfgs(Vec& x, double& f, long long budget);
    void runDS(long long budget);
    std::vector<int> ds_vars_;           // the current dominant subspace
    std::vector<char> ds_done_;          // variables of exhausted subspaces (skipped by the next screening)
    bool   ds_screened_{false};
    bool   ds_idle_{false};
    int    ds_lam_mul_{1};
    int    ds_fail_restarts_{0};
    bool   order_by_pred_{false};      // mtsq: order coordinates also by the predicted Newton gain
    int    ds_kmin_{5};                  // smallest block
    double ds_kmax_frac_{0.25};          // largest block, as a fraction of D
    int    ds_points_{2};                // screening passes
    double ds_probe_{0.05};              // screening probe: U(0.5, 1.5) * ds_probe * range
    double ds_sigma_local_{0.005};       // CMA-ES step of the local runs, fraction of the mean block range
    bool   ds_local_next_{true};
    double ds_sigma0_{0.2};              // CMA-ES initial step, fraction of the mean block range
    int    ds_fails_{3};
    bool   ds_precond_{true};            // block L-BFGS: H0 = diag(1 / f_jj) from the central differences
    int    ds_lam0_{4};                  // first CMA-ES population: ds_lambda_factor * (4 + 3 ln n), doubled per restart
    long long ds_visit_cap_{1000};       // block L-BFGS evaluations per visit, per block variable
    long long ds_visit_evals_{0};
    double ds_dominance_{0.0};           // OFF by default: an unfinished block (last visit cut by the cap) is taken again at once while it is this many times more sensitive than any unvisited variable (0: off)
    std::vector<char> ds_unfinished_;    // per block: its last visit was cut by the visit cap while the solver still gained
    std::vector<std::vector<int>> ds_blocks_;   // blocks found so far (the interaction structure is kept)
    std::vector<int> ds_block_of_;             // block of each variable (-1: none known)
    bool   ds_classified_{false};        // a screening has classified the coupling
    bool   ds_dense_{false};             // the last screening saw dense coupling (a closure of more than ds_kmax_frac * D variables)
    // cls_impl = auto: MTS-LS1 rule before the first screening and while no block and no
    // dense coupling has been seen (separable or sparsely coupled problems).
    bool   autoMts() const { return !ds_classified_ || (ds_blocks_.empty() && !ds_dense_); }
    double ds_lbfgs_tail_{1e-5};         // block solver stops when ds_lbfgs_window iterations gain < this share of the visit's gain
    double ds_revisit_{0.1};             // a capped visit that removed more than this share of f is followed by another visit
    double ds_visit_f0_{0.0};            // f at the start of the current visit
    double ds_visit_gain_{0.0};          // what the block solver itself removed from f in this visit
    int    ds_revisits_max_{0};          // at most this many extra visits in a row to one block (0: off)
    int    ds_revisit_count_{0};
    int    ds_cma_visit_{4};             // CMA-ES evaluations per visit: at most this many L-BFGS visit caps
    long long ds_cma_evals_{0};
    bool   ds_bfgs_{true};               // block solver on multimodal-flagged blocks: full BFGS (1) or L-BFGS (0)
    int    ds_tail_its_{20};             // block solver: iterations in the stopping window (ds_lbfgs_window)
    double cls_expand_{2.0};             // CLS (QHOP rule): step factor after a successful forward probe
    bool   cls_expand_blocks_{true};     // CLS (QHOP rule): steps expand only on block or dense coupling (cls_impl = auto)
    double cls_expand_min_rate_{0.0};    // CLS (QHOP rule): a coordinate expands while its expanded probes succeed at least this often (0: always)
    Vec    cls_exp_rate_;                // per coordinate: EMA of the success of probes made with an expanded step
    std::vector<char> cls_expanded_;     // per coordinate: the current step was just expanded
    double cls_fruitless_reset_{1e-8};   // CLS (QHOP rule): after a fruitless pass, steps below this share of the range restart wide                 // CMA-ES runs in a row without improvement before the block is set aside
    int    ds_phase_{0};                 // 0: block L-BFGS, 1: block CMA-ES
    bool   ds_cma_improved_{false};
    long long ds_last_screen_{0};
    long long ds_wait_{125000};
    Vec    ds_last_x_;                   // block coordinates of the incumbent at the end of the last DS call
    SubCMA ds_;
    const Vec& stepScale() const { return ((cls_impl_ == "mtsq" || cls_impl_ == "mts" || (cls_impl_ == "auto" && autoMts())) && (int)mts_SR_.size() == D_) ? mts_SR_ : cls_step_; }
    void runQN(long long budget, bool lbfgsb = false);
    void runES(long long budget);
    void runQBH(long long budget);
    // L-BFGS descent from (x, f); g/gValid: gradient at x (in/out); S, Y: curvature memory (in/out).
    // Spends at most `budget` evaluations and `maxIter` iterations; returns evaluations used.
    long long lbfgsRun(Vec& x, double& f, Vec& g, bool& gValid,
                       std::deque<Vec>& S, std::deque<Vec>& Y, long long budget, int maxIter);
    // u ~ N(0, H), H = the L-BFGS inverse-Hessian approximation of (S, Y), exact, O(mD).
    void sampleMetric(const std::deque<Vec>& S, const std::deque<Vec>& Y, Vec& u);
    // Coordinate model and hopping (inside CLS).
    void fitCoordinateModel(int i, double f0, double a, double fa, double b, double fb);
    double hopCoordinate(int i, Vec& x, double& f, long long& used);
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
    double restart_threshold_{0.0};
    double elite_return_at_{0.9};
    int    qn_m_{10};
    int    es_lmix_{4};
    bool   use_gradient_info_{true}; // ablation switch: QN gradient -> CLS/DE score
    bool   use_shared_dirs_{true};   // ablation switch: other engines feed ES memory
    std::string engines_{"cls,qn,es,ds"};
    bool   qgs_{true};               // quadratic-gain scheduling (coordinate model from the CLS probes)
    bool   hop_{true};               // coordinate basin hopping with learned spacing
    int    hop_refine_{6};           // evaluations of the 1-D refinement after a hop
    double metric_hop_rel_{1e-4};    // a QN slice that improves f by less than this (relative) counts as stalled
    std::string selection_{"pm"};    // engine selection: "pm" probability matching | "ap" adaptive pursuit (Thierens 2005)
    double ap_beta_{0.8};            // adaptive pursuit learning rate
    Vec    ap_P_;                    // adaptive pursuit probabilities over engines_on_
    std::string cls_impl_{"auto"};    // "auto": own on block or dense coupling, else mtsq | "mtsq": MTS-LS1 rules + Newton arm + hops | "mts": plain MTS-LS1 port | "own": QHOP rule | "both": own/mtsq arms by credit
    Vec    mts_SR_;
    std::vector<char> ownRule_;       // coordinate switched to the multimodal move rule (step in cls_step_)
    std::string qn_impl_{"lbfgsb"};  // "lbfgsb": L-BFGS-B 3.0 (framework port, fresh each call) | "own": projected L-BFGS with persistent memory
    bool   de_adaptive_{true};       // fixed-slot layout: the DE slot runs with probability max(0.25, credit_DE / best local credit)
    bool   qn_reset_on_move_{true};  // own L-BFGS: curvature memory kept only while no other engine moved the point
    Vec    qn_last_x_;
    double polish_at_{0.95};         // final precision phase from this fraction of the budget on
    bool   qgs_cfg_{true};           // quadratic_gain switch as configured
    bool   qgs_arm_{true};           // Newton use inside CLS chosen per call by credit (else: always qgs_)
    bool   metric_hop_{false};       // L-BFGS stalled at a local minimum -> hops drawn from N(0, sigma^2 H)
    int    qbh_iters_{3};            // L-BFGS iterations after each metric hop
    double qbh_target_{0.2};         // target acceptance rate of metric hops
    double de_floor_{0.25};          // selection floor of DE (< 0: credit_floor)
    bool   de_in_pool_{false};       // DE competes for slices by credit (else: one DE slot per epoch, LS -> DE -> LS)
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
    Vec mg_, mh_;                    // coordinate model: derivative and curvature
    std::vector<char> mvalid_;       // model usable for a Newton step
    Vec spacing_;                    // learned basin spacing per coordinate (0 = unknown)
    Vec hBig_, sBig_;                // curvature fitted at the largest probe scale so far, and that scale
    std::vector<char> multimodal_;   // curvature grows as the probe scale shrinks -> coordinate is multimodal
    std::vector<char> smooth_;       // curvature consistent across an 8x scale change -> coordinate is smooth
    double spacingAll_{0.0};         // shared spacing estimate (geometric mean of successes)
    double hopRate_{0.25};           // EMA of hop success
    double hopGain_{0.0}, tryGain_{0.0};   // EMA of relative gain per evaluation: hops vs ordinary tries
    double newtonRate_{0.5};         // EMA of Newton-step success
    Vec    trustCoord_;              // per-coordinate EMA of realized / predicted Newton gain
    double trustRatio_{1.0};         // EMA of realized / predicted gain of Newton steps, in [0.02, 1]
    long long hops_{0}, hopWins_{0};
    double qbh_sigma_{0.0};
    long long qbhHops_{0}, qbhWins_{0};
    bool lbfgs_stalled_{false};
    bool fd_central_{false};         // central differences (final phase)
    bool polishing_{false};
    int  polish_idle_{0};            // polish epochs that found nothing to evaluate
    double qgsCredit_[2] = {0.0, 0.0};
    double clsArmCredit_[2] = {0.0, 0.0};   // cls_impl = both: credit of the QHOP rule (0) and the MTS-LS1 rule (1)
    bool   clsArmSet_[2] = {false, false};
    bool   qgsCreditSet_[2] = {false, false};
    void runPolishEpoch();      // the last L-BFGS run stopped because no descent step was found
    void metricHops(Vec& x, double& f, long long budget);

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
