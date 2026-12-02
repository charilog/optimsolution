#pragma once
#include "problem.h"
#include "cec2013lsgo_common.h"

namespace optimsolution {

/**
 * CEC 2013 LSGO F14 - Shifted Schwefel's Function 1.2 with Conflicting Overlapping Subcomponents.
 *
 * Reference: X. Li, K. Tang, M. N. Omidvar, Z. Yang, K. Qin, "Benchmark
 * Functions for the CEC'2013 Special Session and Competition on Large-Scale
 * Global Optimization", Technical Report, RMIT University, 2013.
 *
 *   P = permutation of 1..905, o_i = per-group shift vectors (|S_i| values each)
 *   f(x) = sum_{i=1}^{20} w_i f_schwefel1.2( z_i ),
 *   z_i = T_asy^{0.2}( T_osz( R_i ( x[ P[C_{i-1} - (i-1)m + 1 .. C_i - (i-1)m] ] - o_i ) ) )
 *
 *   - The shift is applied per group, AFTER the permutation; the official
 *     xopt file holds the 20 sub-vectors o_i back to back (1000 values,
 *     o_i = xopt[C_{i-1} .. C_i - 1], Benchmarks::readOvectorVec()).
 *   - "Conflicting": each of the 95 shared variables is asked to take two
 *     DIFFERENT values by its two groups (in the official data the two
 *     targets differ by 0.38 .. 177.8), so f(x) > 0 everywhere.
 *
 *   - 20 rotated groups of sizes 50, 50, 25, 25, 100, 100, 25, 25, 50, 25, 100, 25, 100, 50, 25, 25, 25, 100, 50, 25
 *     (sum 1000), consecutive groups overlapping by m = 5 variables:
 *     D = 1000 - 5*19 = 905.
 *   - Unimodal, non-separable, overlapping, smooth local irregularities.
 *   - Search domain: [-100, 100]^D
 *   - Global minimum: NOT KNOWN, and > 0. The report states
 *     "f14(x_opt) = 0", but x_opt has 1000 components while x has 905, and
 *     the conflicts make 0 unattainable. Therefore no known optimum is set
 *     (hasKnownGlobalOptimum() == false: success rates are reported as n/a).
 *     For comparison with the published LSGO results, which report the
 *     error as f(x) - 0, use the raw f(x) value.
 *
 * Data note: the data are the EXACT OFFICIAL files of the CEC 2013 LSGO C++
 * package (cdatafiles/F14-xopt/-p/-s/-w/-R25/-R50/-R100.txt), embedded verbatim; verified byte identical across six
 * independent distributions (dmolina/cec2013lsgo, PyPI cec2013lsgo 0.1 and
 * 2.2, UDC-GAC/scala-lsgo-benchmarks taken from the Task Force's
 * lsgo_2013_benchmarks_original.zip, kb2623/cec2013lsgo,
 * rkhosrowshahi/cec2013lsgo).
 * The evaluation follows F14.cpp / Benchmarks::rotateVectorConflict() /
 * Benchmarks::multiply() / Benchmarks::schwefel() term for term
 * (include/cec2013lsgo_common.h).
 *
 * Supported dimension: D = 905 only (init() throws otherwise).
 * Recommended budget (competition rules): 3e6 evaluations.
 */
class CEC2013LSGOF14 : public Problem {
public:
    CEC2013LSGOF14();
    void init(int dim) override;

protected:
    double evaluate_core(const Vec& x) override;
    void gradient_core(const Vec& x, Vec& g) override;

private:
    Vec shift_;                         // o (1000 values)
    cec2013lsgo::PartialSep layout_;    // points into the embedded data
    cec2013lsgo::SizeTables tables_;    // read-only after init()
};

} // namespace optimsolution
