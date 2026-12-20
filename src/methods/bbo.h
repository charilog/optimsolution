#pragma once
// ----------------------------------------------------------------------------
// BBO - Biogeography-Based Optimization
//   D. Simon, "Biogeography-Based Optimization", IEEE Transactions on
//   Evolutionary Computation 12(6) (2008) 702-713, doi:10.1109/TEVC.2008.919004.
//
//   Checked line by line against D. Simon's MATLAB BBO.m (book "Evolutionary
//   Optimization Algorithms", Wiley 2013, chapter 14 code,
//   academic.csuohio.edu/simon-daniel/?p=83).
//
//   Population sorted best first, i = 1..N (GetLambdaMu):
//     linear     : mu_i = (N - i) / N
//     sinusoidal : mu_i = (1 + cos(i pi / N)) / 2
//     lambda_i = 1 - mu_i
//   Each generation:
//     1. the `keep` best habitats are saved (ElitePop);
//     2. migration: for every habitat k and variable j, with probability
//        lambda_k, an emigrating habitat s is chosen by roulette on mu and
//        x_kj = blending * x_kj + (1 - blending) * x_sj   (from the population
//        at the start of the generation; blending = 0 is standard BBO);
//     3. mutation: every variable is redrawn uniformly in [lb, ub] with
//        probability p_mutate;
//     4. ClearDups: a habitat equal to an earlier one of the new population
//        is replaced by a uniformly random habitat (ClearDups.m);
//     5. the new habitats are evaluated, merged with the elites, sorted, and
//        the best N are kept (PopSort([Population, ElitePop]); first popsize).
//
//   Defaults from Simon's Init.m (common routines of the book code):
//   popsize = 100, pmutate = 0.01, clearDups = true, Keep = 2.
//   Notes:
//   * ClearDups compares habitats exactly (OrderDependent = true, as Simon's
//     benchmark files set for problems where the order of the variables
//     matters); for permutation-symmetric problems some of his benchmark
//     files compare sorted vectors -- not done here.
//   * ClearDups.m evaluates a replaced habitat and BBO.m then evaluates the
//     whole population again; here each habitat is evaluated once (same
//     values for a deterministic f, N evaluations per generation).
//   * Constraint handling (PopSort's ConstrMethod) is the framework's own.
// ----------------------------------------------------------------------------
#include "optimizer.h"
#include <vector>
#include <string>

namespace optimsolution {

class BBO : public Optimizer {
public:
    std::string methodShortName() const override { return "bbo"; }
    std::string methodFullName()  const override { return "Biogeography-Based Optimization (Simon 2008)"; }

    void configure(const MethodConfig& mc) override;

protected:
    void init() override;
    void one_iteration() override;

private:
    void sortPopulation();
    std::vector<Vec>    X_;
    std::vector<double> F_;
    int    N_ = 100, keep_ = 2;
    double pmut_ = 0.01, blend_ = 0.0;
    bool   sinusoidal_ = false;
    bool   clearDups_ = true;
    std::string local_method_;
    double      local_rate_ = 0.0;
};

} // namespace optimsolution
