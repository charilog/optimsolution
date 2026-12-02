#pragma once
// ----------------------------------------------------------------------------
// MOS-CEC2013: Multiple Offspring Sampling hybrid of LaTorre, Muelas & Pena,
// "Large scale global optimization: experimental results with MOS-based
// hybrid algorithms", IEEE CEC 2013 (winner of the CEC 2013 LSGO competition).
//
// Transcribed from the authors' GAEDALib code ("mos2" algorithm, files
// MOSEA2.cc, MOSTechnique*.cc, MOSParticipationFunction.cc,
// MOSQualityFunction.cc, MOSTechniqueSet.cc, GARealOps.cc, solis.cc,
// RLImprovPerDimManager.cc) and its shipped cec2013.cfg / techs_cec2013.cfg.
//
// High-level relay hybrid (HRH). The run is split into steps of step_evals
// evaluations (36000). In each step the participation ratios are updated
// from the previous step's qualities, the step budget is split between the
// techniques in proportion to them, and the techniques run one after the
// other on one shared population (N = 400), in this order:
//   1. GA  : BLX-0.5 crossover (p = 0.9), Gaussian mutation (pmut*D genes,
//            N(0,1)*range, resampled inside the box), binary tournament,
//            (N + offspring) elitist replacement.
//   2. SW  : Solis & Wets on the population best (or on its own current
//            solution if that is not worse), persistent delta/bias.
//   3. MTS : MTS-LS1-Reduced on the population best: one pass over the
//            dimensions that hold search_prob of the recent per-dimension
//            improvement (EMA, alpha 0.7) plus min_prob*D random others.
//   The LS result replaces the population best.
// Quality of a technique = average relative fitness increment per
// evaluation (fitIncAvg). Dynamic participation: every non-best technique
// gives part*0.05*(Q_best-Q)/Q_best of its ratio to the best one(s), never
// going below min_part (0.2).
//
// Faithful to the reference code, including three of its quirks (each can
// be switched off, see [mos] in optimsolution.cfg):
//   * improvement override (ref_override = 1): after step 10, when the best
//     techniques by quality and by "improvement ratio" (times improved /
//     (1500 * part)) differ, the ratio is used as quality. The constant 1500
//     is hard-coded in MOSTechnique.h (the default step size) and is kept.
//     The GA never counts improvements, so its ratio is 0.
//   * MTS pass length (mts_finish_pass = 1): the reference casts
//     MTS_LS1_Reduced_Dims to a LocalSearch pointer with one extra argument,
//     so its evaluation limit receives a pointer value and never triggers:
//     every call completes its pass over the selected dimensions, and the
//     technique can overrun its share of the step by up to one pass. The
//     run budget max_evals is always respected.
//   * all-zero improvement vector: probabilities (i+1)/D in integer
//     arithmetic (only the last dimension non-zero). It cannot occur after
//     initialisation (unexplored dimensions get max+1), kept for fidelity.
// Simplifications (no effect on the algorithm's logic):
//   * crossed GA children take SR/improve (MTS state) from the first
//     parent, uncrossed ones are copies of their parent; in the reference
//     a crossed child keeps the state of the recycled genome object.
//   * ties in the per-dimension ranking are broken at random (the
//     reference's quicksort order on ties is arbitrary).
//   * a GA call that creates fewer than N children merges them with the
//     current population only (the reference also re-adds stale copies).
// Parameter presets (preset = shipped | tuned):
//   shipped: values the shipped cec2013.cfg actually uses (the SW/MTS keys
//            are commented out there, so GAEDAConfig defaults apply).
//   tuned  : the commented-out values of that file, which match one value
//            of each tuning set in Table I of the paper (selected values
//            were in bold and could not be recovered). MTS factors are
//            given in the code's multiplicative convention.
// ----------------------------------------------------------------------------
#include "optimizer.h"
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace optimsolution {

class MOS : public Optimizer {
public:
    MOS() = default;
    ~MOS() override = default;

    std::string methodShortName() const override { return "mos"; }
    std::string methodFullName() const override {
        return "MOS-CEC2013: Multiple Offspring Sampling (GA + Solis-Wets + MTS-LS1-Reduced; LaTorre et al., CEC 2013)";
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
    enum { kGA = 0, kSW = 1, kMTS = 2, kTechs = 3 };

    struct Ind {
        Vec    x;
        double f{std::numeric_limits<double>::infinity()};
        double sr{0.0};       // MTS search range (travels with the solution)
        bool   improve{true}; // MTS: improved in its last pass
    };

    // --- helpers ---
    bool   budgetLeft() const { return prob_ && prob_->calls() < max_evals_; }
    double eval(const Vec& x);                 // budget-aware, tracks best_x_/best_f_
    static double relInc(double newF, double oldF);   // computeFitnessIncrement()
    void   sortPop();
    int    tournament();
    double techQuality(int t) const;           // getQuality() (override-aware)
    double ratioImproved(int t) const;
    std::vector<int> bestTechniqueIds();        // MOSTechniqueSet::getBestTechniqueIds()
    void   updateParticipation();              // DynamicParticipation::update()

    // --- techniques (each returns the step quality, as MOSTechnique::evolve) ---
    double evolveGA (long long maxEvals);
    double evolveSW (long long maxEvals);
    double evolveMTS(long long maxEvals);
    void   gaChildren(long long maxEvals, long long& used, std::vector<Ind>& kids, double& incSum);
    long long swApply(Ind& s, long long maxeval, double& incSum, long long& improvements);
    long long mtsPass(Ind& g, long long maxeval, double& incSum, long long& improvements);
    void   selectDims(std::vector<int>& dims);  // getDimsWhichProbSumAThreshold()
    void   updateDimValue(int d, double v);     // RLImprovPerDimManager::updateValue()
    void   replaceBest(const Ind& g);           // LSElitism

    // --- parameters ---
    std::string preset_{"shipped"};
    int    pop_cfg_{0};            // 0 -> 400
    long long step_evals_{36000};
    double min_part_{0.2};
    double adjust_{0.05};
    bool   ref_override_{true};
    double override_ref_evals_{1500.0};
    int    tour_size_{2};
    double ga_pcx_{0.9};
    double ga_pmut_{0.01};
    double blx_alpha_{0.5};
    int    sw_max_success_{5};
    int    sw_max_failed_{3};
    double sw_adjust_success_{2.0};
    double sw_adjust_failed_{0.5};
    double sw_delta_{1.2};
    double mts_adjust_failed_{0.5};
    double mts_adjust_min_{0.4};
    double mts_move_left_{1.0};
    double mts_move_right_{0.5};
    double mts_search_prob_{0.9};
    double mts_min_prob_{0.05};
    double mts_alpha_{0.7};
    double mts_sr_min_{1e-14};
    bool   mts_finish_pass_{true};

    bool        end_local_refine_{false};
    std::string end_local_method_{};

    // --- state ---
    std::vector<Ind> P_;           // shared population, sorted best first
    double part_[kTechs]{};
    double quality_[kTechs]{};
    double improved_[kTechs]{};    // times improved in the last step
    bool   override_{false};       // MOSTechnique::improvement_override (static there)
    int    stepNo_{0};             // alg.generation()
    double width_{1.0};            // range used for SR (mean box width)

    bool   swHasCur_{false};
    Ind    swCur_;
    bool   swInit_{false};
    double swDelta_{0.0};
    Vec    swBias_;
    int    swSucc_{0}, swFail_{0};

    bool   mtsHasCur_{false};
    Ind    mtsCur_;
    Vec    dimVal_;
    std::vector<char> dimExplored_;
    bool   allExplored_{false};
};

} // namespace optimsolution
