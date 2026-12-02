#pragma once
#include "problem.h"
#include "cec2013lsgo_common.h"

namespace optimsolution {

/**
 * CEC 2013 LSGO F2 - Shifted Rastrigin Function.
 *
 * Reference: X. Li, K. Tang, M. N. Omidvar, Z. Yang, K. Qin, "Benchmark
 * Functions for the CEC'2013 Special Session and Competition on Large-Scale
 * Global Optimization", Technical Report, RMIT University, 2013.
 *
 *   f(x) = sum_{i=1}^{D} [ z_i^2 - 10 cos(2 pi z_i) + 10 ],
 *   z = Lambda^{10} T_asy^{0.2}( T_osz(x - o) )
 *
 *   Multimodal (huge number of regularly spaced local optima),
 *   fully separable, with T_osz + T_asy^{0.2} (asymmetry) and
 *   Lambda^{10} (condition number 10) transforms.
 *   - Search domain: [-5, 5]^D
 *   - Global minimum: f(x*) = 0 at x* = o (the shift vector); no f_bias
 *     (the LSGO 2013 suite reports errors f(x) - 0 directly).
 *   - Separability: fully separable (no permutation / rotation).
 *
 * Data note: the shift vector o is the EXACT OFFICIAL data,
 * cdatafiles/F2-xopt.txt of the official CEC 2013 LSGO C++ package
 * (as redistributed in github.com/dmolina/cec2013lsgo), embedded verbatim
 * (same decimal text -> same doubles as the reference's stod()). The
 * evaluation follows F2.cpp + Benchmarks::rastrigin(double*, int)
 * term for term (see cec2013lsgo_common.h).
 *
 * Supported dimension: D = 1000 only (the suite is defined at D = 1000;
 * init() throws std::invalid_argument otherwise, as the CEC2017 classes
 * do). Registered as fixed-dimension in fixed_dims.h.
 * Recommended budget (competition rules): 3e6 evaluations.
 */
class CEC2013LSGOF2 : public Problem {
public:
    CEC2013LSGOF2();
    void init(int dim) override;

protected:
    double evaluate_core(const Vec& x) override;
    void gradient_core(const Vec& x, Vec& g) override;

private:
    Vec shift_;                    // D shift values (o)
    cec2013lsgo::Tables tables_;   // index-dependent factors, read-only after init()
};

} // namespace optimsolution
