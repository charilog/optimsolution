#pragma once
#include "problem.h"
#include "cec2013lsgo_common.h"

namespace optimsolution {

/**
 * CEC 2013 LSGO F1 - Shifted Elliptic Function.
 *
 * Reference: X. Li, K. Tang, M. N. Omidvar, Z. Yang, K. Qin, "Benchmark
 * Functions for the CEC'2013 Special Session and Competition on Large-Scale
 * Global Optimization", Technical Report, RMIT University, 2013.
 *
 *   f(x) = sum_{i=1}^{D} 10^{6 (i-1)/(D-1)} z_i^2,   z = T_osz(x - o)
 *
 *   Unimodal, fully separable, ill-conditioned (condition number 1e6)
 *   with the T_osz oscillation transform (local irregularities).
 *   - Search domain: [-100, 100]^D
 *   - Global minimum: f(x*) = 0 at x* = o (the shift vector); no f_bias
 *     (the LSGO 2013 suite reports errors f(x) - 0 directly).
 *   - Separability: fully separable (no permutation / rotation).
 *
 * Data note: the shift vector o is the EXACT OFFICIAL data,
 * cdatafiles/F1-xopt.txt of the official CEC 2013 LSGO C++ package
 * (as redistributed in github.com/dmolina/cec2013lsgo), embedded verbatim
 * (same decimal text -> same doubles as the reference's stod()). The
 * evaluation follows F1.cpp + Benchmarks::elliptic()
 * term for term (see cec2013lsgo_common.h).
 *
 * Supported dimension: D = 1000 only (the suite is defined at D = 1000;
 * init() throws std::invalid_argument otherwise, as the CEC2017 classes
 * do). Registered as fixed-dimension in fixed_dims.h.
 * Recommended budget (competition rules): 3e6 evaluations.
 */
class CEC2013LSGOF1 : public Problem {
public:
    CEC2013LSGOF1();
    void init(int dim) override;

protected:
    double evaluate_core(const Vec& x) override;
    void gradient_core(const Vec& x, Vec& g) override;

private:
    Vec shift_;                    // D shift values (o)
    cec2013lsgo::Tables tables_;   // index-dependent factors, read-only after init()
};

} // namespace optimsolution
