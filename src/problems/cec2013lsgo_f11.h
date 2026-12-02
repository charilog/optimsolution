#pragma once
#include "problem.h"
#include "cec2013lsgo_common.h"

namespace optimsolution {

/**
 * CEC 2013 LSGO F11 - 20-nonseparable Shifted Schwefel's Function 1.2.
 *
 * Reference: X. Li, K. Tang, M. N. Omidvar, Z. Yang, K. Qin, "Benchmark
 * Functions for the CEC'2013 Special Session and Competition on Large-Scale
 * Global Optimization", Technical Report, RMIT University, 2013.
 *
 *   y = x - o,  P = permutation of 1..D
 *   f(x) = sum_{i=1}^{20} w_i f_schwefel1.2( R_i y[P_i] )
 *
 *   - 20 rotated (non-separable) groups of sizes 50, 50, 25, 25, 100, 100, 25, 25, 50, 25, 100, 25, 100, 50, 25, 25, 25, 100, 50, 25
 *     (1000 variables), each with its own weight w_i; the groups cover all D variables (no separable part).
 *   - Transformations: T_osz, T_asy^{0.2} (no Lambda); applied with the
 *     group's own size (as the reference passes s_i as the dimension).
 *   NOTE (search domain): the official F11.cpp constructor sets
 *   minX/maxX = -32/32, but these members are never used in the evaluation
 *   (the F9-F11 constructors are shifted by one function). The technical
 *   report, the official Python wrapper's get_info() and
 *   scala-lsgo-benchmarks all give [-100, 100], and every component of the
 *   official shift vector lies inside it. Domain used: [-100, 100]^D.
 *
 *   - Unimodal, partially separable.
 *   - Search domain: [-100, 100]^D
 *   - Global minimum: f(x*) = 0 at x* = o (the shift vector).
 *
 * Data note: o, P, s, w and R_25, R_50, R_100 are the EXACT OFFICIAL data
 * (cdatafiles/F11-xopt/-p/-s/-w/-R25/-R50/-R100.txt of the official CEC 2013
 * LSGO C++ package), embedded verbatim. Cross-checked byte for byte across
 * six independent distributions: dmolina/cec2013lsgo (GitHub), PyPI
 * cec2013lsgo 0.1 and 2.2, UDC-GAC/scala-lsgo-benchmarks (taken from the
 * Task Force's lsgo_2013_benchmarks_original.zip), kb2623/cec2013lsgo and
 * rkhosrowshahi/cec2013lsgo -- all identical. The evaluation follows
 * F11.cpp / Benchmarks::rotateVector() / Benchmarks::multiply() /
 * Benchmarks::schwefel() term for term (include/cec2013lsgo_common.h).
 *
 * Supported dimension: D = 1000 only (init() throws otherwise).
 * Recommended budget (competition rules): 3e6 evaluations.
 */
class CEC2013LSGOF11 : public Problem {
public:
    CEC2013LSGOF11();
    void init(int dim) override;

protected:
    double evaluate_core(const Vec& x) override;
    void gradient_core(const Vec& x, Vec& g) override;

private:
    Vec shift_;                         // o
    cec2013lsgo::PartialSep layout_;    // points into the embedded data
    cec2013lsgo::SizeTables tables_;    // read-only after init()
};

} // namespace optimsolution
