#pragma once
#include <vector>
#include <limits>
#include "options.h"

namespace optimsolution {

// Population-based stopping rules ([stop] rule = ...). updateAndCheck() is
// called once per iteration (Optimizer::updateStop()) with the fitness values
// of the current population and returns true when the rule says "stop".
//
//   bss       best value unchanged (|delta| <= eps) for `sim` consecutive iterations
//   wss       worst value unchanged ...
//   tss       sum of the best  K = ceil(sumRate * n) values unchanged ...
//   boss      sum of the worst K values unchanged ...
//   srs       range (worst - best) unchanged ...
//   irs       difference between the improvements of the worst and of the best
//             value (q_k = |(w_{k-1}-w_k) - (b_{k-1}-b_k)|) unchanged ...
//   doublebox Lagaris & Tsoulos (2008): sigma^2(k) = variance of the best-so-far
//             value over the iterations so far; stop when k >= sim and
//             sigma^2(k) <= sigma^2(k_last)/2, k_last = last iteration that
//             improved the best-so-far value
//   all       stop as soon as ANY of the rules above says stop
//
// BUGFIXES (rewrite):
//  * tss/boss read K = ceil(sumRate * population) values, with the population
//    taken BEFORE init(); for methods that shrink their population (jSO,
//    L-SHADE family, ...) K exceeded the vector size -> out-of-bounds read.
//    K is now computed from the size of the vector actually passed.
//  * all: the rules shared ONE "stable iterations" counter and one set of
//    "previous" values, so they incremented/reset each other's state (e.g.
//    the run stopped after 2 iterations with sim = 3).
//    Every rule now has its own state.
//  * irs never updated the previous best/worst it compares against (only bss
//    did), so it measured "improvement" against 0 and practically never
//    stopped; it also compared an absolute value with a signed one.
//  * doublebox used the variance of the POPULATION instead of the variance
//    of the best-so-far value of the original rule, and stopped immediately
//    when that variance was 0.
//  * the first iteration compared against an initial "previous value" of 0
//    (a problem whose values start near 0 counted as "stable" at once).
class StopController {
public:
    StopController() = default;
    // `population` is kept for compatibility; the rules use the size of the
    // vector passed to updateAndCheck().
    void configure(const TerminationOptions& to, int population);
    void reset();

    bool updateAndCheck(const std::vector<double>& fx);

private:
    // "value unchanged for sim consecutive iterations" state of one rule
    struct Stable {
        bool   has_last = false;
        double last     = 0.0;
        int    count    = 0;
        void   clear() { has_last = false; last = 0.0; count = 0; }
        bool   update(double v, double eps, int sim);
    };

    struct Doublebox {
        long long k = 0;              // iterations seen
        double mean = 0.0, m2 = 0.0;  // Welford running mean / sum of squares of best-so-far
        double best = std::numeric_limits<double>::infinity();
        double var_at_last_improvement = 0.0;
        void   clear() { *this = Doublebox(); }
        bool   update(double cur_best, int min_iters);
    };

    bool checkRule(StopRule r, const std::vector<double>& sorted);

    TerminationOptions opt_;

    Stable bss_, wss_, tss_, boss_, srs_, irs_;
    bool   irs_has_prev_ = false;
    double irs_prev_best_ = 0.0, irs_prev_worst_ = 0.0;
    Doublebox dbox_;
};

} // namespace optimsolution
