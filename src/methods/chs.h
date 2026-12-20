#pragma once
// ----------------------------------------------------------------------------
// CHS - Collatz Hailstone Search (new method of this framework, 2026)
//
// Idea. The Collatz map  h -> h/2 (h even),  h -> 3h + 1 (h odd)  sends every
// tested integer to the cycle 4 -> 2 -> 1 (the conjecture says: every
// integer). Its orbits ("hailstone sequences") rise and fall irregularly,
// with about one odd step in three, reach a peak a few bits above the seed
// and always end with a pure halving run 2^k -> ... -> 1. In the classical
// heuristic of Lagarias (1985) the base-2 log of h is a random walk with
// steps +log2(3) (prob. 1/3) and -1 (prob. 2/3), i.e. with negative drift.
// CHS uses each orbit as an individual, self-terminating exploration /
// exploitation schedule ("a flight"): every agent carries its own hailstone,
// so the population runs many heterogeneous schedules at once, and every
// flight ends with a monotone annealing tail.
//
// State of agent i: position x_i, value f_i, hailstone orbit h_i(0..L_i) with
// peak P_i (computed when the flight starts), position t_i in the orbit.
// One generation, for every agent (one evaluation each):
//   step the orbit: t_i += 1, parity = the step was 3h+1 (ascent) or h/2 (descent)
//   height s_i = log2 h_i(t_i) / log2 P_i  in [0, 1]   (1 at the peak, 0 at landing)
//   F_i = F_min + (F_max - F_min) s_i
//   ascent  (3h+1, "updraft"):  v = x_i + F_i (x_r1 - x_i) + F_i (x_r2 - x~_r3)   current-to-rand/1
//   descent (h/2,  "fall"):     v = x_i + F_i (x_pb - x_i) + F_i (x_r1 - x~_r2)   current-to-pbest/1
//     x_pb uniform among the round(p_i N) best, p_i = p_min + (p_max - p_min) s_i
//     x~ from population u archive, r's distinct and != i
//   binomial crossover with CR_i ~ N(mu_CR, 0.1) clipped to [0,1]
//     (mu_CR: JADE's rule, mu_CR = (1-c) mu_CR + c mean(S_CR), c = 0.1)
//   midpoint repair of out-of-box components, greedy selection (<=),
//   replaced parents go to the archive (|A| <= N).
// Landing (h = 1): a new flight starts from a seed uniform in
//   [2^(b-1), 2^b) (default b = 16: about 110 generations per flight, s.d. 50).
//   Landings are also the only moments when the population shrinks: if
//   N > N_target = round(N_init + (N_min - N_init) nfe / max_nfe), the worst
//   agent leaves (linear schedule as in L-SHADE, but timed by the flights).
//
// Ablation, schedule = stochastic: the orbits are replaced by Lagarias'
// random-walk model (log2 h moves +log2 3 with prob. 1/3, -1 otherwise,
// from b bits until it falls to 0); everything else is unchanged. It tells
// whether the arithmetic structure of the real orbits matters or only their
// statistics.
// Ablation, schedule = flat: no schedule at all -- every move is the descent
// move with the mid values F = (F_min + F_max)/2, p = (p_min + p_max)/2; the
// flights (random-walk model) only time the population reduction.
//
// ascent_move = pbest: ascents use the descent move as well (only F and p
// follow the orbit).
//
// What the experiments showed (CEC 2017, D = 30, 10 functions -- f1, f3, f4,
// f5, f7, f10, f12, f17, f22, f26 -- 25 runs each, 300 000 evaluations,
// Mann-Whitney U at 5 %, errors below 1e-8 counted as 0):
//   collatz vs stochastic          0 better / 1 worse / 9 ties
//   collatz vs flat                0 / 2 / 8   (flat wins on f3 and f12)
//   ascent_move rand vs pbest      0 / 0 / 10
//   CHS vs JADE                    3 / 4 / 3
//   CHS vs L-SHADE                 1 / 8 / 1
// So the real Collatz arithmetic behaves like its random-walk model (as
// Lagarias' heuristic predicts), and the orbit-driven schedule does not beat
// fixed mid values; CHS performs like JADE. A variant that modulated an
// adaptive F by the orbit height (F = mu_F 2^(kappa (s - 1/2))) was worse on
// every function and was not kept. Keep this in mind before calling the
// Collatz component an improvement.
//
// Borrowed parts, stated plainly: the two DE moves, the archive, midpoint
// repair (JADE / SHADE), the mu_CR rule (JADE) and the linear population
// schedule (L-SHADE). New: Collatz orbits as per-agent parameter and move
// schedules, and landing-timed population reduction.
// All moves use differences of positions only, so the method is translation
// invariant (no pull towards x = 0); the orbits use exact 64-bit integers
// (seeds below 2^40; an orbit that would overflow is re-drawn).
// ----------------------------------------------------------------------------
#include "optimizer.h"
#include <vector>
#include <string>
#include <cstdint>

namespace optimsolution {

class CHS : public Optimizer {
public:
    std::string methodShortName() const override { return "chs"; }
    std::string methodFullName()  const override { return "Collatz hailstone search (CHS)"; }

    void configure(const MethodConfig& mc) override;

protected:
    void init() override;
    void one_iteration() override;

private:
    struct Flight {
        std::vector<float> logh;     // log2 h along the orbit, logh[0] = seed
        std::vector<char>  up;       // up[t] = 1 if step t-1 -> t was 3h+1
        float  logpeak = 1.0f;
        size_t t = 0;
    };
    void newFlight(Flight& fl);
    void removeAgent(int k);

    std::vector<Vec>    X_;
    std::vector<double> F_;
    std::vector<Flight> fl_;
    std::vector<Vec>    A_;
    double muCR_ = 0.5;
    int    Ninit_ = 0, Nmin_ = 4, pop_cfg_ = 0;
    int    bits_ = 16;
    bool   stochastic_ = false;
    bool   flat_ = false;          // ablation: no schedule at all
    bool   ascent_rand_ = true;    // ascent move: current-to-rand/1 (else the descent move)
    bool   reduce_ = true;
    double Fmin_ = 0.3, Fmax_ = 0.9, pmin_ = 0.05, pmax_ = 0.3, c_ = 0.1;
    double ratio_ = 10.0;
    std::string local_method_;
    double      local_rate_ = 0.0;
};

} // namespace optimsolution
