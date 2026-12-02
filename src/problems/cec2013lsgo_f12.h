#pragma once
#include "problem.h"
#include "cec2013lsgo_common.h"

namespace optimsolution {

/**
 * CEC 2013 LSGO F12 - Shifted Rosenbrock's Function.
 *
 * Reference: X. Li, K. Tang, M. N. Omidvar, Z. Yang, K. Qin, "Benchmark
 * Functions for the CEC'2013 Special Session and Competition on Large-Scale
 * Global Optimization", Technical Report, RMIT University, 2013.
 *
 *   f(x) = sum_{i=1}^{D-1} [ 100 (z_i^2 - z_{i+1})^2 + (z_i - 1)^2 ],   z = x - o
 *
 *   - Multimodal (for large D), fully non-separable (chain coupling of
 *     neighbouring variables), no T_osz / T_asy / Lambda / rotation.
 *   - Search domain: [-100, 100]^D
 *   - Global minimum: f = 0 at x* = o + 1, NOT at x = o: there is no "+1"
 *     inside z, neither in the official F12.cpp nor in the report, which
 *     states the optimum as f12(x_opt + 1) = 0. (f(o) = 999 = D - 1.)
 *     Note that the official o itself has 2 component(s) outside the box
 *     (min -100.6118652565114), while x* = o + 1 lies inside it
 *     (components in [-99.6119, 99.9503]).
 *     Because (o_i + 1) - o_i is not always exactly 1 in floating point,
 *     f(x*) evaluates to a round-off-level value (5.7e-26), not exactly 0.
 *
 * Data note: o is the EXACT OFFICIAL data, cdatafiles/F12-xopt.txt of the
 * official CEC 2013 LSGO C++ package, embedded verbatim; verified byte
 * identical across six independent distributions (see cec2013lsgo_f4.h).
 * The evaluation follows F12.cpp + Benchmarks::rosenbrock() term for term
 * (include/cec2013lsgo_common.h).
 *
 * Supported dimension: D = 1000 only (init() throws otherwise).
 * Recommended budget (competition rules): 3e6 evaluations.
 */
class CEC2013LSGOF12 : public Problem {
public:
    CEC2013LSGOF12();
    void init(int dim) override;

protected:
    double evaluate_core(const Vec& x) override;
    void gradient_core(const Vec& x, Vec& g) override;

private:
    Vec shift_;   // o
};

} // namespace optimsolution
