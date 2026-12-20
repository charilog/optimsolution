#pragma once
// ----------------------------------------------------------------------------
// CLONALG - Clonal Selection Algorithm, optimisation version
//   L.N. de Castro, F.J. Von Zuben, "Learning and optimization using the
//   clonal selection principle", IEEE Transactions on Evolutionary
//   Computation 6(3) (2002) 239-251, doi:10.1109/TEVC.2002.1011539.
//
//   Antibodies are bitstrings (Hamming shape space): L bits per variable,
//   decoded base 2 -> base 10 and mapped linearly onto [lb, ub] (as in the
//   paper). Each generation:
//   1. affinity f* in [0,1] from the objective (1 = best of the population);
//   2. every antibody is selected (n = N, the optimisation version) and
//      produces the same number of clones, Nc = round(beta N);
//   3. hypermutation: each bit of a clone flips with probability
//      alpha = exp(-rho f*) -- inversely proportional to the affinity;
//   4. re-selection (see below);
//   5. receptor editing: the d worst antibodies are replaced by random ones.
//
//   Sources and choices (see the [clonalg] section of optimsolution.cfg):
//   * Steps 1-5, n = N, equal clone counts, binary encoding and the decode:
//     the paper (Sec. VI-B, Fig. 7). Several symbols of the paper could not
//     be read from the copy available here, so the concrete parameters and
//     the re-selection rule follow the reference implementation in
//     J. Brownlee, "Clever Algorithms" (2011): N = 100, beta = 0.1 (10 clones
//     each), rho = 2.5, d = 2, L = 16 bits per variable, and selection =
//     merge (the best N of antibodies + clones). selection = parent keeps,
//     for each antibody, the best of itself and its own clones (the
//     multimodal form). The paper studies d between 0 % and 20 % of N.
//   * Affinity is normalised as (f_max - f) / (f_max - f_min) over the
//     current population (Brownlee divides by the range without
//     subtracting f_min; the paper asks for a value in [0,1]).
//   * The initial population (framework [init]) is encoded to the nearest
//     bitstrings.
// ----------------------------------------------------------------------------
#include "optimizer.h"
#include <vector>
#include <string>
#include <cstdint>

namespace optimsolution {

class CLONALG : public Optimizer {
public:
    std::string methodShortName() const override { return "clonalg"; }
    std::string methodFullName()  const override { return "Clonal Selection Algorithm CLONALG (de Castro & Von Zuben 2002)"; }

    void configure(const MethodConfig& mc) override;

protected:
    void init() override;
    void one_iteration() override;

private:
    using Bits = std::vector<uint8_t>;
    void encode(const Vec& x, Bits& b) const;
    void decode(const Bits& b, Vec& x) const;
    void randomBits(Bits& b);
    double evalBits(const Bits& b, Vec& x);

    std::vector<Bits>   A_;     // antibodies
    std::vector<Vec>    X_;     // decoded
    std::vector<double> F_;
    int    N_ = 100, d_ = 2, L_ = 16;
    double beta_ = 0.1, rho_ = 2.5;
    bool   parentSel_ = false;
    std::string local_method_;
    double      local_rate_ = 0.0;
};

} // namespace optimsolution
