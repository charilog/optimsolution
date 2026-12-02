#pragma once
#include "problem.h"
#include "cec2013lsgo_common.h"

namespace optimsolution {

/**
 * CEC 2013 LSGO F15 - Shifted Schwefel's Function 1.2 (fully non-separable).
 *
 * Reference: X. Li, K. Tang, M. N. Omidvar, Z. Yang, K. Qin, "Benchmark
 * Functions for the CEC'2013 Special Session and Competition on Large-Scale
 * Global Optimization", Technical Report, RMIT University, 2013.
 *
 *   f(x) = sum_{i=1}^{D} ( sum_{j=1}^{i} z_j )^2,   z = T_asy^{0.2}( T_osz(x - o) )
 *
 *   - Unimodal, fully non-separable (every variable interacts with all the
 *     previous ones through the partial sums), smooth local irregularities.
 *     (The report prints the inner sum as x_i; the code -- and the standard
 *     definition -- use z_j.)
 *   - Search domain: [-100, 100]^D
 *   - Global minimum: f(x*) = 0 at x* = o.
 *
 * Data note: the data are the EXACT OFFICIAL files of the CEC 2013 LSGO C++
 * package (cdatafiles/F15-xopt.txt), embedded verbatim; verified byte identical across six
 * independent distributions (dmolina/cec2013lsgo, PyPI cec2013lsgo 0.1 and
 * 2.2, UDC-GAC/scala-lsgo-benchmarks taken from the Task Force's
 * lsgo_2013_benchmarks_original.zip, kb2623/cec2013lsgo,
 * rkhosrowshahi/cec2013lsgo).
 * The evaluation follows F15.cpp + Benchmarks::schwefel() term for term
 * (include/cec2013lsgo_common.h).
 *
 * Supported dimension: D = 1000 only (init() throws otherwise).
 * Recommended budget (competition rules): 3e6 evaluations.
 */
class CEC2013LSGOF15 : public Problem {
public:
    CEC2013LSGOF15();
    void init(int dim) override;

protected:
    double evaluate_core(const Vec& x) override;
    void gradient_core(const Vec& x, Vec& g) override;

private:
    Vec shift_;                    // o
    cec2013lsgo::Tables tables_;   // index-dependent factors, read-only after init()
};

} // namespace optimsolution
