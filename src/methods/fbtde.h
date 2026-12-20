#pragma once
#include "optimizer.h"
#include <vector>
#include <random>
#include <limits>
#include <algorithm>
#include <string>
#include <cmath>
#include <cctype>
#include <fstream>
#include <memory>

namespace optimsolution {

// FBTDE -- Face-aware, Budget-sized Turnover Differential Evolution
//
// FBTDE is ATDE (atde.h: 1/5-rule age-based turnover, age-guided donors,
// success-rate F, Cr memory with a success-quantile entry, lineage switch,
// rebirth of a dead population; see that header for all five mechanisms)
// with two changes. Everything else, defaults included, is ATDE's.
//
// Change 1 -- the population is sized by the budget, not only by D.
//   ATDE starts with N = 18 D and shrinks it linearly to 4 (L-SHADE), so a
//   run has about 2 FE_max / N generations: about 1100 for the CEC budgets
//   (FE_max = 10000 D), but only about 330 for CEC 2013 LSGO (D = 1000,
//   FE_max = 3e6), where N = 18000. FBTDE caps N so that the run keeps at
//   least G = min_generations generations:
//       N = min(18 D, floor(2 FE_max / G) - N_min),    G = 1000 (ATDE: 100).
//   For FE_max = 10000 D the cap is 20 D - 4 > 18 D, so nothing changes on
//   CEC 2017 or on problems with the same budget ratio; on LSGO it gives
//   N = 5996 (about 6 D).
//   Evidence (CEC 2013 LSGO, D = 1000, FE_max = 3e6; ATDE with a fixed
//   N = m D; mean of best f, few runs): f1 7.26e6 (18 D), 4.11e5 (10 D),
//   1.75e4 (6 D), 39.8 (3 D); f4 3.67e9 / 1.46e9 / 7.69e8 (18 / 10 / 6 D);
//   f2 3191 (18 D, 10 runs) / 1041 (6 D) / 1078 (3 D); f5 5.12e5 (18 D) /
//   4.51e5 (6 D) / 5.16e5 (3 D). G = 1000 (6 D) was kept rather than 3 D
//   because 3 D lost a little on the Rastrigin-type f2 and f5.
//   Note: this is the min_generations cap that ATDE already has, with a
//   larger default; ATDE with min_generations = 1000 behaves the same.
//
// Change 2 -- face-aware bound repair.
//   ATDE re-samples a violated mutant component uniformly in its range
//   (LSRTDE / RDEx rule), which helps landscapes whose populations crowd the
//   faces of the box (CEC 2017 composition functions) but keeps members
//   away from an optimum that lies ON a face (dispatch problems: generators
//   at their limits). FBTDE decides per dimension, every generation: if the
//   best member lies within 1e-3 of the range from a face in dimension j, a
//   violated component in j is set half-way between the bound and the parent
//   value (RDE's midpoint rule, which approaches the face); otherwise it is
//   re-sampled uniformly as in ATDE. face_repair = 0 restores ATDE's rule.
//   Evidence (10 runs each, Mann-Whitney U at 5 %): CEC 2017 D = 30, 29
//   functions: 0 better / 0 worse / 29 ties against ATDE; real-world set
//   (eld1-eld5, ded1, antennaarray, fmsynth): 2 better (ded1, eld5) / 0 worse.
//
// Tried and dropped while building FBTDE (all against ATDE, CEC 2017 D = 30,
// 10 runs): Collatz-orbit patience for the turnover slot (0/4/25 to 1/12/16
// better / worse / ties), an external archive (1/5/23), elite-Gaussian trials
// in the spirit of LSHADE-SPACMA (0/26/3), a credit controller of the
// turnover share (no gain on the dispatch problems).

class FBTDE : public Optimizer {
public:
    FBTDE() = default;
    ~FBTDE() override = default;
    std::string methodShortName() const override { return "fbtde"; }
    std::string methodFullName()  const override { return "FBTDE (ATDE with budget-sized population and face-aware bound repair)"; }

    void setEndLocalFromGlobal(bool enable, const std::string& method) override {
        end_local_refine_ = enable;
        end_local_method_ = method;
    }

    // Settings from [fbtde] in the configuration file.
    void configure(const MethodConfig& mc) override {
        int fixedPop = mc.getInt("population", -1);
        if (fixedPop > 3) {
            fixed_population_ = fixedPop;
            this->setPopulation(fixedPop); // so StopController sees a sane size immediately
        }
        Nmax_mult_       = mc.getDbl("nmax_multiplier", Nmax_mult_);
        Nmin_            = mc.getInt("min_population", Nmin_);
        min_generations_ = mc.getInt("min_generations", min_generations_);
        H_               = mc.getInt("memory_size", H_);
        muCR0_           = mc.getDbl("mu_cr0", muCR0_);
        pbest_           = mc.getDbl("pbest", pbest_);
        use_qentry_      = mc.getBool("quantile_entry", use_qentry_);
        q_               = mc.getDbl("quantile", q_);
        use_turnover_    = mc.getBool("turnover", use_turnover_);
        {   // ablation only: which slot a born success takes (default: the stalest)
            std::string v;
            for (char ch : mc.getStr("turnover_slot", "age"))
                if (!std::isspace((unsigned char)ch)) v += (char)std::tolower((unsigned char)ch);
            slot_mode_ = (v == "random") ? 1 : (v == "cyclic") ? 2 : 0;
        }
        {   // ablation only: "adaptive" (1/5 rule, default) or a fixed share in [0, 1]
            std::string v;
            for (char ch : mc.getStr("turnover_pi", "adaptive"))
                if (!std::isspace((unsigned char)ch)) v += (char)std::tolower((unsigned char)ch);
            pi_fixed_ = -1.0;
            if (v != "adaptive" && !v.empty()) {
                try { pi_fixed_ = std::min(1.0, std::max(0.0, std::stod(v))); } catch (...) { pi_fixed_ = -1.0; }
            }
        }
        turnover_gain_   = mc.getDbl("turnover_gain", turnover_gain_);
        // target success rate of the controller of pi (0.2 = one-fifth rule of ATDE; other values for ablations)
        turnover_target_ = mc.getDbl("turnover_target", turnover_target_);
        use_age_         = mc.getBool("age_guidance", use_age_);
        muF0_            = mc.getDbl("mu_f0", muF0_);
        use_switch_      = mc.getBool("lineage_switch", use_switch_);
        switch_at_       = mc.getDbl("switch_at", switch_at_);
        switch_window_   = mc.getDbl("switch_window", switch_window_);
        switch_rate_     = mc.getDbl("switch_rate", switch_rate_);
        switch_share_    = mc.getDbl("switch_share", switch_share_);
        f_base_          = mc.getDbl("f_base", f_base_);
        f_range_         = mc.getDbl("f_range", f_range_);
        f_slope_         = mc.getDbl("f_slope", f_slope_);
        f_sigma_         = mc.getDbl("f_sigma", f_sigma_);
        sr0_             = mc.getDbl("sr0", sr0_);
        use_rebirth_     = mc.getBool("rebirth", use_rebirth_);
        face_repair_     = mc.getBool("face_repair", face_repair_);
        age_after_rebirth_ = mc.getBool("age_after_rebirth", age_after_rebirth_);
        rebirth_tol_     = mc.getDbl("rebirth_tol", rebirth_tol_);
        rebirth_spread_  = mc.getDbl("rebirth_spread", rebirth_spread_);
        {
            std::string b;
            for (char ch : mc.getStr("bound_handling", bound_random_ ? "random" : "midpoint"))
                if (!std::isspace((unsigned char)ch)) b += (char)std::tolower((unsigned char)ch);
            if (b == "random" || b == "reinit" || b == "uniform") bound_random_ = true;
            else if (b == "midpoint")                             bound_random_ = false;
        }

        if (Nmin_ < 4) Nmin_ = 4;
        if (H_ < 1) H_ = 1;
        pbest_ = std::min(std::max(pbest_, 0.0), 1.0);
        q_     = std::min(std::max(q_, 0.0), 1.0);
        if (turnover_gain_ < 0.0) turnover_gain_ = 0.0;
        if (!(turnover_target_ > 0.0 && turnover_target_ < 1.0)) turnover_target_ = 0.2;
        if (f_sigma_ < 0.0) f_sigma_ = 0.0;
        sr0_ = std::min(std::max(sr0_, 0.0), 1.0);
        if (!(rebirth_tol_ >= 0.0)) rebirth_tol_ = 0.0;
        if (!(rebirth_spread_ >= 0.0)) rebirth_spread_ = 0.0;

        // trace_dir: non-empty = write one CSV per run with the best value, the turnover
        // share pi, the success rate and the population spread of every generation
        // (for the figures of the article; no effect on the search)
        trace_dir_ = mc.getStr("trace_dir", "");
        while (!trace_dir_.empty() && std::isspace((unsigned char)trace_dir_.back())) trace_dir_.pop_back();
        local_method_ = mc.getStr("local_method", local_method_);
        for (auto& c : local_method_) c = (char)std::tolower((unsigned char)c);
        double lr = mc.getDbl("local_rate", local_rate_);
        if (lr < 0.0) lr = 0.0;
        if (lr > 1.0) lr = 1.0;
        local_rate_ = lr;
    }

protected:
    void init() override;
    void one_iteration() override;
    void end() override;

private:
    double eval(const Vec& x) { return prob_->evaluate(x); }
    double progress() const;
    double meanWL(const std::vector<double>& v, const std::vector<double>& w) const;
    double weightedQuantile(const std::vector<double>& v, const std::vector<double>& w) const;
    void   findLimits(Vec& x, const Vec& parent);
    double spread() const;          // sqrt of the mean variance per dimension / range^2
    void   traceRow();

private:
    std::vector<Vec>    X_;
    std::vector<double> FX_;

    // ---- parameters ----
    int    fixed_population_{-1};
    double Nmax_mult_{18.0};
    int    min_generations_{1000};   // ATDE: 100 (change 1)
    int    Nmin_{4};
    int    H_{5};
    double muCR0_{0.8};
    double pbest_{0.25};
    bool   use_qentry_{true};    // false: no quantile entry for Cr, for ablations
    double q_{0.95};             // quantile level of the extra Cr entry
    bool   use_turnover_{true};  // false: classic one-to-one replacement, for ablations
    double turnover_gain_{0.3};  // gain g of the 1/5-rule controller of the turnover share
    double turnover_target_{0.2}; // target success rate of that controller (1/5)
    int    last_succ_{0};        // trace: successful trials of the last generation
    int    last_turn_{0};        // trace: of these, the ones that took another member's slot
    int    slot_mode_{0};        // ablation: 0 = stalest slot (ATDE), 1 = random slot, 2 = cyclic slot
    double pi_fixed_{-1.0};      // ablation: < 0 = adaptive share (ATDE), else fixed turnover share
    size_t cyc_pos_{0};          // ablation: position of the cyclic slot pointer
    std::string trace_dir_;      // see configure(): per-generation trace, off when empty
    std::unique_ptr<std::ofstream> trace_;
    bool   use_age_{true};       // false: uniform pbest / r1 / r2, for ablations
    double muF0_{0.3};           // initial F memory (lineage mode)
    bool   use_switch_{true};    // false: never switch to lineage mode (UDE v4), for ablations
    double switch_at_{0.25};     // decision when this fraction of the budget is used
    double switch_window_{0.1};  // window (fraction of the budget) for the contraction rate
    double switch_rate_{4.0};    // switch if d ln(spread)/d(budget) < -switch_rate ...
    double switch_share_{0.5};   // ... and the turnover share >= switch_share
    double f_base_{0.4};         // F centre = f_base + f_range * tanh(f_slope * SR)  (LSRTDE)
    double f_range_{0.25};
    double f_slope_{5.0};
    double f_sigma_{0.02};       // F ~ N(centre, f_sigma)
    double sr0_{0.5};            // success rate assumed before the first generation
    bool   face_repair_{true};   // change 2: midpoint repair in dimensions where the best lies on a face
    std::vector<char> face_;     // per dimension, set every generation
    bool   bound_random_{true};  // true: violated components re-sampled uniformly (LSRTDE); false: midpoint (RDE)
    bool   use_rebirth_{true};   // false: no rebirth of a dead population, for ablations
    bool   age_after_rebirth_{false}; // true: keep the age guidance in reborn lives, for ablations
    double rebirth_tol_{1e-12};  // dead if max f - min f <= rebirth_tol * max(1, |min f|) ...
    double rebirth_spread_{1e-6};// ... and the spread (relative to the box) < rebirth_spread

    // ---- adaptive state ----
    int    Nmax_{0};
    std::vector<double> mem_CR_;
    std::vector<double> mem_F_;  // F memory (lineage mode)
    int    mem_pos_{0};
    double qCr_{0.8};            // success-quantile entry of Cr
    double qF_{0.3};             // success-quantile entry of F (lineage mode)
    bool   lineage_{false};      // switched to lineage mode
    std::vector<Vec> trail_;     // parents replaced in lineage mode
    std::vector<double> histT_, histS_, histP_;  // progress, log spread, turnover share per generation (until the decision)
    double sr_{0.5};             // success rate of the last generation
    double piT_{0.0};            // turnover share (1/5-rule controller)
    std::vector<int> age_;       // generations since each member's last success
    double life0_{0.0};          // progress at the birth of the current life (0 for the first)
    int    lives_{1};            // number of lives so far (1 + number of rebirths)

    std::string local_method_{"none"};
    double      local_rate_{0.0};
    bool        end_local_refine_{false};
    std::string end_local_method_{};
};

} // namespace optimsolution
