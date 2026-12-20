#pragma once
// ----------------------------------------------------------------------------
// ALO - Ant Lion Optimizer
//   S. Mirjalili, "The Ant Lion Optimizer", Advances in Engineering Software
//   83 (2015) 80-98, doi:10.1016/j.advengsoft.2015.01.010.
//
//   Checked line by line against the author's MATLAB code (ALO.m,
//   Random_walk_around_antlion.m, RouletteWheelSelection.m; MathWorks
//   "Ant Lion Optimizer (ALO)" 1.0.0 -- the GUI toolbox package contains the
//   same algorithm).
//
//   Iterations t = 2..T (the initial antlions count as iteration 1, T =
//   max_evals / N). Each iteration, for every ant:
//     antlion j chosen by roulette wheel on the weights 1/f (sorted antlions);
//     R_A = random walk around antlion j, R_E = random walk around the elite;
//     ant = (R_A(t) + R_E(t)) / 2                                   (Eq. 2.13)
//   Random walk around a point A (Eq. 2.1, 2.7-2.11), per dimension:
//     X = [0, cumsum(2 (rand > 0.5) - 1)] over T steps, a = min X, b = max X,
//     value at iteration t:  c + (X_t - a)(d - c)/(b - a)
//     with c = A + lb / I, d = A + ub / I and the shrinking ratio
//     I = 10^w t/T, w = 2, 3, 4, 5, 6 when t > 0.1T, 0.5T, 0.75T, 0.9T, 0.95T
//     (I = 1 before 0.1T).
//   Ants are clipped and evaluated; antlions = best N of (antlions + ants);
//   the elite is the best antlion found so far (kept in place 1).
//
//   [alo] variant = code (default): Random_walk_around_antlion.m --
//   I = 1 + 10^w t/T, and the signs of lb/I and ub/I are flipped at random
//   (one coin each per call): c = A +- lb/I, d = A +- ub/I.
//   [alo] variant = paper: I and c, d exactly as written in the paper. With a
//   box that is not symmetric about 0 (e.g. [-5, 10]) the window
//   [A + lb/I, A + ub/I] is off-centre, so every walk drifts the same way
//   (rotated Rosenbrock on [-5,10]^30: median 4.5e5 against 20 for the code
//   variant). The code's random signs remove that drift, which is why the
//   code variant is the default here, unlike the other methods.
//   Common to both:
//   * roulette = inverse (default): weights 1/f as in ALO.m, with MATLAB's
//     IEEE behaviour (f = 0 -> Inf -> the first antlion; negative or NaN
//     weights -> "no index" -> the first antlion). The paper does not define
//     the weights; roulette = rank uses 1/rank, which is well defined for
//     any sign of f.
//   * The walks are exact (length T, read at step t - 1 as in RWs(t,:)),
//     simulated 16 steps at a time with lookup tables (identical results to a
//     step-by-step walk). Their cost grows with T: 2 N D T steps per iteration.
//     walk_steps = L > 0 uses walks of L steps read at the same fraction
//     (t-1)/T of their length -- an approximation (the min-max normalised walk
//     has the same limit shape), for long runs; 0 = exact (default).
//   * Population 40 as in the author's main.m.
// ----------------------------------------------------------------------------
#include "optimizer.h"
#include <vector>
#include <string>
#include <cstdint>

namespace optimsolution {

class ALO : public Optimizer {
public:
    std::string methodShortName() const override { return "ALO"; }
    std::string methodFullName()  const override { return "Ant Lion Optimizer (Mirjalili 2015)"; }

    void configure(const MethodConfig& mc) override;

protected:
    void init() override;
    void one_iteration() override;

private:
    double walkAt(long long k, long long steps, double c, double d);
    void   walkAround(const Vec& A, long long t, Vec& out);
    int    roulette();

    std::vector<Vec>    AL_;      // antlions, sorted best first
    std::vector<double> FAL_;
    Vec    elite_;
    double eliteF_ = 0.0;
    long long T_ = 2, t_ = 1;
    int    N_ = 40;
    long long walkSteps_ = 0;
    bool   code_ = false, rankRoulette_ = false;
    std::string local_method_;
    double      local_rate_ = 0.0;
};

} // namespace optimsolution
