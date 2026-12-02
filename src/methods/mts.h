#pragma once
// =============================================================================
//  MTS -- Multiple Trajectory Search
//
//  Reference:
//    L.-Y. Tseng, C. Chen, "Multiple Trajectory Search for Large Scale Global
//    Optimization", Proc. IEEE Congress on Evolutionary Computation (CEC
//    2008, WCCI), Hong Kong, 2008, pp. 3052-3059. Winner of the CEC 2008
//    LSGO competition. (MTS-LS1 of this paper is the local search used by
//    MOS and SHADE-ILS.)
//  No source code of the authors is available. Implemented from the paper's
//  pseudocode (procedures "Multiple Trajectory Search", "Local Search 1/2/3"
//  and the simulated orthogonal array); two public ports (NonconvexSearch.jl
//  src/mts.jl, NiaPy algorithms/other/mts.py) were read for comparison --
//  both deviate from the paper in places (noted below) and were NOT followed
//  there.
//
//  Algorithm (paper, Sec. II):
//    * M initial solutions from a simulated orthogonal array SOA(M, N) with M
//      levels: X_i[j] = l_j + (u_j - l_j) * SOA[i][j] / (M - 1); each column
//      of the SOA is a random arrangement of the levels 0..M-1. Search range
//      SR_i = (UPPER - LOWER) / 2 for every solution; all enabled, Improve =
//      TRUE.
//    * Each iteration:
//        for each ENABLED X_i:
//          GradeX_i = 0; test grades of LS1, LS2, LS3 = 0;
//          for j = 1..#ofLocalSearchTest (3): run LS1, LS2, LS3 on X_i, each
//            adding its returned grade to its own test grade;
//          the LS with the best test grade (ties -> the first) is run
//            #ofLocalSearch (100) times on X_i, its grades summed in GradeX_i;
//        LS1 is run #ofLocalSearchBest (150) times on the best solution;
//        all solutions are disabled and the #ofForeground (3) with the best
//          GradeX enabled (the grades of solutions that were not enabled this
//          iteration keep their old value, as in the paper).
//    * Grades: BONUS1 (10) for a point better than the best solution so far,
//      BONUS2 (1) for a point better than the solution being searched.
//
//  Local Search 1 (one dimension at a time, i = 1..N in order):
//    if Improve[k] == FALSE: SR /= 2, and SR < 1e-15 -> SR = 0.4 (UPPER -
//    LOWER); Improve[k] = FALSE; for each i: X[i] -= SR; equal value ->
//    restore; worse -> restore and X[i] += 0.5 SR, kept only if better;
//    better -> kept (BONUS2, Improve[k] = TRUE).
//  Local Search 2 (like LS1 on random subsets), for l = 1..N: r_i uniform in
//    {0,1,2,3}, D_i uniform in {-1,+1}; every i with r_i = 0 moves by
//    -SR D_i; equal -> restore; worse -> restore and move by +0.5 SR D_i,
//    kept only if better; better -> kept. Same SR prologue as LS1.
//    (NiaPy draws D_i continuously in [-1,1]; the paper uses {-1,1}.)
//  Local Search 3 (no SR): for i = 1..N: X1 = X + 0.1 e_i, Y1 = X - 0.1 e_i,
//    X2 = X + 0.2 e_i (absolute offsets, as in the paper); BONUS1 for each
//    one better than the best; D1 = F(X) - F(X1), D2 = F(X) - F(Y1),
//    D3 = F(X) - F(X2), BONUS2 for each positive D; a ~ U[0.4,0.5],
//    b ~ U[0.1,0.3], c ~ U[0,1]; X[i] += a (D1 - D2) + b (D3 - 2 D1) + c.
//    After the loop, X is kept only if F(X) improved on the starting value
//    (BONUS2), otherwise restored. (NonconvexSearch.jl accepts if any D was
//    positive; NiaPy evaluates and accepts per dimension; the paper
//    evaluates once at the end.)
//
//  Points the paper leaves open, decided here:
//   - F(X) inside LS3 refers to the progressively modified X; it is
//     re-evaluated at every dimension (3 + 1 evaluations per dimension).
//   - Bounds (bound_mode): the paper gives no rule -- the CEC 2008 functions
//     are defined everywhere and the original apparently let moves leave the
//     box. Here no point outside the box is ever evaluated:
//       reject (default) -- a move that would leave the box counts as a
//         failed move without being evaluated (LS1/LS2 then try the half
//         step the other way, as for a worse point; an LS3 probe outside
//         gives D = 0; an LS3 update outside keeps the coordinate). This
//         reproduces the unconstrained behaviour: shifted Rosenbrock
//         (CEC 2013 LSGO F12, D = 1000, 3e6 evaluations) ends at 2.1e2-2.8e2
//         with reject, 2.1e2-3.4e2 when evaluating outside the box, versus
//         ~3.4e2 reported for MTS on the CEC 2008 shifted Rosenbrock (5e6).
//       clip -- clip to the bound (both public ports). Traps LS1: at a bound
//         the move -SR is clipped to the same point, the value is equal, and
//         the inward half step is never tried; F12 then ends at ~1e11 and
//         F1 at ~5e9.
//       midpoint -- (old + bound)/2; F12 at ~2e9.
//   - LS1 on the best solution works on a separate copy (BestSolution) with
//     its own search range (initially (UPPER - LOWER)/2) and Improve flag;
//     the copy follows the best solution whenever another search improves
//     it, and nothing is written back into the X_i.
//   - SR is one scalar per solution, as in the paper ("SR", never "SR[i]");
//     on boxes with different ranges per variable the step in variable j is
//     SR_frac * (u_j - l_j), SR_frac starting at 0.5 and reset to 0.4.
//   - The run stops when max_evals is reached, also in the middle of a local
//     search (later candidates are not evaluated).
//
//  Verification: LS1/LS2/LS3 bit-identical (x, f, grades, evaluations, SR,
//  Improve, best) to an independent transcription of the paper's
//  pseudocode, with the same random draws, for bound_mode reject and clip.
//
//  Parameters (paper, Sec. III): M = 5, #ofForeground = 3,
//  #ofLocalSearchTest = 3, #ofLocalSearch = 100, #ofLocalSearchBest = 150,
//  BONUS1 = 10, BONUS2 = 1. The paper's budgets were 5000 * D evaluations
//  (CEC 2008 LSGO).
//
//  Iterations: one framework iteration (one progress line) per enabled
//  solution processed, plus one for the LS1 phase on the best solution and
//  the foreground selection.
// =============================================================================

#include "optimizer.h"

#include <limits>
#include <random>
#include <string>
#include <vector>

namespace optimsolution {

class MTS : public Optimizer {
public:
    MTS() = default;
    ~MTS() override = default;

    std::string methodShortName() const override { return "mts"; }
    std::string methodFullName() const override {
        return "MTS: Multiple Trajectory Search (Tseng & Chen, CEC 2008)";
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
    // One searched solution: the point, its value, its search range (as a
    // fraction of the box range) and its Improve flag.
    struct Trajectory {
        Vec x;
        double f{std::numeric_limits<double>::infinity()};
        double srFrac{0.5};
        bool improve{true};
    };

    double eval(Vec& x);                  // clips x to the box, evaluates, tracks the best
    double repair(double v, double old, int i) const;   // bound handling of a move old -> v
    bool   outside(double v, int i) const;               // bound_mode = reject: v leaves the box
    bool   budgetLeft() const { return prob_ && prob_->calls() < max_evals_; }
    void   srPrologue(Trajectory& t);     // LS1/LS2: halve SR if no improvement, reset if tiny
    double localSearch1(Trajectory& t);
    double localSearch2(Trajectory& t);
    double localSearch3(Trajectory& t);
    double runLS(int which, Trajectory& t);
    void   noteBest(const Vec& x, double f, double& grade);   // BONUS1 test + best update
    void   processSolution(int i);
    void   bestPhaseAndSelection();

    // ---- configuration ----
    int    foreground_{3};
    int    ls_test_{3};
    int    ls_runs_{100};
    int    ls_best_{150};
    double bonus1_{10.0};
    double bonus2_{1.0};
    double sr_init_{0.5};
    double sr_reset_{0.4};
    std::string init_mode_{"soa"};
    std::string bound_mode_{"reject"};
    bool        end_local_refine_{false};
    std::string end_local_method_{};

    // ---- state ----
    std::vector<Trajectory> X_;
    std::vector<bool> enabled_;
    Vec gradeX_;
    Trajectory bestT_;          // BestSolution searched by LS1 (#ofLocalSearchBest)
    double mtsBestF_{std::numeric_limits<double>::infinity()};   // best for BONUS1
    Vec    mtsBestX_;
    std::vector<int> queue_;    // enabled solutions still to process this iteration
    size_t queuePos_{0};
};

} // namespace optimsolution
