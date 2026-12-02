#pragma once
// =============================================================================
//  MLSHADE-SPA -- memetic LSHADE-SPA framework for large-scale optimization
//
//  Reference:
//    A. A. Hadi, A. W. Mohamed, K. M. Jambi, "LSHADE-SPA memetic framework for
//    solving large-scale optimization problems", Complex & Intelligent Systems
//    5(1), 25-40, 2019 (doi:10.1007/s40747-018-0086-8). Runner-up of the CEC 2018
//    LSGO competition (CEC 2013 LSGO benchmark, D = 1000, 3e6 evaluations).
//  Authors' code (MATLAB/Octave, read only): MLSHADE_SPA.m, CC_LSHADESPA.m,
//    CC_ANDE.m, CC_EADE.m, MMTS.m, Cr_Adaptation.m, updateArchive.m,
//    boundConstraint.m, gnR1R2.m, Gen_R.m, genR_EADE.m (Algorithms-ELSGO
//    repository of the UGR TFG on LSGO). Where the paper text and the code
//    differ, the CODE is followed: the paper reports the published results
//    and the code is what produced them (the authors' per-run results shipped
//    with the code reproduce the paper's table exactly).
//
//  Structure (MLSHADE_SPA.m). The budget is cut into `rounds` (50) rounds of
//  CC_nfes = max_evals / rounds evaluations. A round has five stages, each of
//  which is one call of one_iteration():
//    1. LSHADE-SPA on ALL variables, 1/4 of CC_nfes;
//    2. the variables are split at random into three groups; LSHADE-SPA works
//       on group 1, 3. ANDE on group 2, 4. EADE on group 3 -- one component
//       per group, all sharing the one population (the other variables stay
//       as they are). The 1/2 * EA_nfes = 1/4 of CC_nfes given to the three
//       is split 1/3 each in the first round and afterwards
//         nfes_k = 0.9 nfes_k(previous round) + 0.1 * (1/4 CC_nfes) * share_k,
//       share_k = improvement per evaluation of component k in the previous
//       round, normalised, with a floor of 0.1 for the two smaller ones;
//    5. MMTS (modified MTS-LS1) on the best individual, 1/2 of CC_nfes.
//  After each round the population shrinks linearly from N_init = 250 to
//  N_min = 20, reached at half of the budget (the worst individuals go).
//  Every stage is cut to a multiple of the current population size.
//
//  Components (all on the group of variables they are given, binomial
//  crossover with a forced j_rand, greedy selection `<=`, out-of-box components
//  as the code does for each one):
//    LSHADE-SPA  (CC_LSHADESPA.m: JADE-style) current-to-pbest/1 with p = 0.1
//                (at least 2 individuals), r2 from population + external
//                archive (replaced parents, full vectors, exact duplicates
//                removed, random subset to the population size), F memory of
//                5 slots updated with the weighted Lehmer mean; F is
//                0.45 + 0.1 U(0,1) in the first half of every call and
//                Cauchy(memory, 0.1) (resampled while <= 0, at most 1) in the
//                second half; out of box -> midpoint with the parent.
//    ANDE        (CC_ANDE.m) three distinct random individuals sorted by
//                fitness (best, better, worst); weights proportional to
//                (1, 0.75 + 0.25 U, 0.5 + 0.25 U); v = w1 xb + w2 xm + w3 xw
//                + 2 F (xb - xw), F = 0.2 + 0.6 U drawn per component;
//                out of box -> midpoint with the parent.
//    EADE        (CC_EADE.m) with probability 1/2 v = xmid + F1 (xbest - xmid)
//                + F2 (xmid - xworst) (best / worst = best / worst 10 % of the
//                population, mid = the rest), otherwise DE/rand/1 with
//                F = U(0,1), negated when > 0.5; out of box -> uniform random
//                value in the box.
//    CR (Cr_Adaptation.m, shared by the three): each individual keeps its own
//                CR from the pool A = {0.05, 0.1, 0.2, ..., 0.9, 0.95} (the pool
//                grows during the first 10 % of the budget); an individual whose
//                last trial failed draws a new CR every generation during the
//                first 10 % and afterwards at every 21st failure (the counter is
//                reset only when it reaches 21, not by a success); an
//                individual whose last trial succeeded takes the CR value with
//                the largest accumulated relative improvement (CRRatio).
//    MMTS        (MMTS.m) on the best individual: per variable, in random
//                order, steps of k * SR with k = 1, 2, 3, ... while the value
//                does not get worse (`<=`), first to the right and, if the
//                first step fails, to the left; SR_d = rand * (population
//                extent in d), at most 0.2 (U - L); multiplied by rand after
//                every sweep without improvement.
//
//  Deviations from the code (with the default options none changes the
//  algorithm on the competition settings; they are guards for situations in
//  which the MATLAB code errors or produces NaN):
//   - Evaluations are counted as they happen. The code adds the allocated
//     numbers, which differ from the real ones by at most one evaluation per
//     MMTS call, and its last generation of a call truncated by the budget
//     is evaluated and discarded; here the generation is evaluated for the
//     remaining individuals only and accepted. The best value is the best
//     ever evaluated (the code reports min(Fit) of a stale vector when the
//     budget ends inside the group stages).
//   - Memory update with all differences zero (0/0 = NaN in MATLAB): skipped.
//   - CR_Imp: first maximum of |CRRatio| among the current pool (MATLAB
//     errors or mismatches sizes when the maximum is not unique).
//   - A negative or zero allocation (EADE share = 0.5 EA - L - A) is 0.
//   - MMTS bound test: the variable's own bound U[d] / L[d] (the code uses the
//     bound of position i instead of dim(i); identical on CEC 2013, where all
//     bounds are equal).
//   - Option mmts_zero_step = skip (NOT the default): MMTS does not evaluate a
//     step that does not move the variable (SR = 0 or below the precision of
//     x). The code (default "code") evaluates the unchanged point, accepts the
//     tie and keeps stepping, which can use up the rest of the MMTS budget.
//     This DOES change the algorithm: on F1 the late MMTS calls end early,
//     the saved evaluations become ~24 extra rounds and the final error drops
//     by about two orders of magnitude, away from the published results.
//   - Small-budget safeguard (inactive at the competition's 3e6): a round
//     never has fewer than 12 N evaluations (N = current population size), so
//     a run with a small max_evals still advances (the code would not).
//   - MMTS stops after a sweep that made no evaluation at all (possible only
//     with mmts_zero_step = skip).
//   - Fewer than three variables: a group may stay empty and its component is
//     skipped (the code's regrouping loop would never end).
//
//  Parameters not given in the paper, taken from the code: NP = 250, N_min = 20,
//  H = 5, p = 0.1, 21 failures, pool of 11 CR values, EADE band 10 %.
//  Validation (CEC 2013 LSGO, D = 1000, 3e6 evaluations, 3 runs per function,
//  against the 27 runs per function shipped with the authors' code, whose
//  statistics are those of the paper's table). Mean at 3e6, ours / theirs:
//    F1 1.7e-22 / 1.9e-22   F2 78.9 / 78.9       F4 8.3e8 / 6.9e8
//    F5 1.94e6 / 1.80e6     F7 4.3e4 / 5.3e4     F8 1.26e13 / 9.8e12
//    F9 1.46e8 / 1.61e8     F11 6.0e7 / 4.0e7    F12 108 / 104
//    F13 2.9e7 / 7.2e7      F14 1.21e7 / 1.52e7  F15 2.87e7 / 2.76e7
//  33 of the 36 final values inside the authors' min..max range, the other 3
//  just outside (F5 +0.6 %, F11 +0.1 %, F14 -3.5 %); with 27 reference runs a
//  new run falls outside with probability 2/28, i.e. ~2.6 of 36 expected.
//  Intermediate values agree as well (71 of 72 inside their range at ~1.3e5
//  and ~6.1e5; F8 at 1.3e5 +2 %), PROVIDED
//  they are compared at the same evaluation count: the authors' curve has a
//  row only after the all-variable LSHADE-SPA stage and a stale one after the
//  EADE stage (min of a Fit not yet updated), nothing after MMTS, so their
//  value "at 1.2e5" is the state at ~7.5e4. F3, F6 and F10 are not comparable:
//  the authors' benchmark evaluates Ackley without the T_osz / T_asy /
//  Lambda transformations of the technical report.
// =============================================================================

#include "optimizer.h"

#include <limits>
#include <random>
#include <string>
#include <vector>

namespace optimsolution {

class MLSHADESPA : public Optimizer {
public:
    MLSHADESPA() = default;
    ~MLSHADESPA() override = default;

    std::string methodShortName() const override { return "mlshadespa"; }
    std::string methodFullName() const override {
        return "MLSHADE-SPA: memetic LSHADE-SPA + ANDE + EADE + MMTS (Hadi, Mohamed & Jambi, 2019)";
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
    enum Stage { kAll = 0, kLshade = 1, kAnde = 2, kEade = 3, kMmts = 4 };
    enum Comp  { kCompLshade = 0, kCompAnde = 1, kCompEade = 2 };

    // --- helpers ---
    bool   budgetLeft() const { return prob_ && prob_->calls() < max_evals_; }
    double eval(const Vec& x);
    double u01() { return U01_(rng_); }
    int    randInt(int n) { return std::uniform_int_distribution<int>(0, n - 1)(rng_); }
    std::vector<int> sortedIdx() const;                     // ascending fitness, stable

    void   startRound();
    void   crAdaptation();                                  // Cr_Adaptation.m
    void   runStage(Comp comp, const std::vector<int>& g, long long alloc);        // CC_*.m
    void   generation(Comp comp, const std::vector<int>& g, int m, long long used, long long alloc);
    void   updateArchive(std::vector<const Vec*>& add);     // updateArchive.m
    void   runMmts(long long alloc);                        // MMTS.m
    void   planAllocations();                               // after stage 1 of a round
    void   updateShares();                                  // end of the EA part
    void   reducePopulation();                              // LPSR, end of a round
    long long cutCap(long long a) const;                    // multiple of NP, capped by the budget left

    // --- parameters (defaults of the code) ---
    int    np_cfg_{0};            // 0 -> 250
    int    min_np_{20};
    int    rounds_{50};
    double alpha_{0.1};           // smoothing of the CC allocations
    double min_share_{0.1};
    double pbest_{0.1};
    int    mem_size_{5};
    double lpsr_end_{0.5};        // fraction of max_evals at which N reaches N_min
    double mmts_sr_max_{0.2};
    int    stagnation_{21};
    bool   mmts_skip_zero_{false};   // false = code: a step that does not move the variable is evaluated (tie accepted)
    double f_lo_{0.45}, f_width_{0.1}, f_scale_{0.1};
    double ande_f_lo_{0.2}, ande_f_width_{0.6};

    bool        end_local_refine_{false};
    std::string end_local_method_{};

    // --- state ---
    std::uniform_real_distribution<double> U01_{0.0, 1.0};
    int  NP_{0}, maxNP_{0}, D_{0};
    std::vector<Vec> X_;
    Vec FX_;
    std::vector<int>  stg_;         // failures since the last redraw (Par.stgCount; a success does not reset it)
    std::vector<char> newFlag_;     // last trial succeeded (Par.CRNewFlags)
    Vec  CR_;                       // Par.CR
    Vec  CRRatio_;                  // 11 entries
    Vec  curA_;                     // CR pool of the current generation
    double genRatio_{0.0};
    Vec  memSF_;
    int  memPos_{0};
    std::vector<Vec> arch_;
    int  archNP_{0};

    Stage stage_{kAll};
    bool  firstRound_{true};
    long long eaRound_{0}, algFit_{0}, mmtsAlloc_{0};
    long long lsPrev_{0}, anPrev_{0};
    long long rawL_{0}, rawA_{0}, rawE_{0};
    long long allocL_{0}, allocA_{0}, allocE_{0};
    double share_[3]{1.0 / 3, 1.0 / 3, 1.0 / 3};
    std::vector<int> grp_;
    Vec fitBefore_, fitLs_, fitAn_;

    // scratch
    std::vector<Vec> T_;
    Vec full_;
};

} // namespace optimsolution
