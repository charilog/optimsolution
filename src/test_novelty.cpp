// End-to-end self-test of Mode "--novelty" (src/mode_novelty.cpp) on
// synthetic methods whose relations are known in advance.
//
// References: rs (the built-in uniform random search) and es, a (1+1)-ES
// with a 1/5-success step-size rule. Candidates:
//   rs_b      random search written differently (other batch size, the
//             coordinates drawn in reverse order): the SAME algorithm
//             -> must be behaviour-equivalent to rs
//   es_meta   es "re-skinned": a hunter/prey metaphor, the mutation written
//             as best - sigma * (-z), the step update as one formula, the
//             normals drawn in another order: the SAME algorithm
//             -> must be behaviour-equivalent to es
//   es_big    (1+1)-ES with a large CONSTANT step: a different algorithm
//             -> must be distinct from es and from rs
//   es_fast   es with a 3x faster step adaptation (same 1/5 equilibrium):
//             a small change -> must be distinct from rs; printed vs es
// Null controls (rs~null, es~null: the references with other seed streams)
// must not come out distinct.
//
// Every verdict is a statistical decision, so the experiment is repeated with
// 20 seed bases and the test checks RATES (false 'distinct' <= alpha,
// equivalence shown for most same-algorithm pairs, every different pair
// distinct), not single outcomes.
//
// Build: cmake -DOPTIMSOLUTION_BUILD_TESTS=ON ... (target novelty_selftest).
// Run:   novelty_selftest [n_seeds = 20]   (exit code 0 = everything as expected)
#include "optimizer.h"
#include "problem.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace optimsolution {
void setNoveltyMethodFactoryForTesting(std::unique_ptr<Optimizer> (*f)(const std::string&));
int runNoveltyCli(int argc, char** argv, const std::string& cfgFile);
}
using namespace optimsolution;

// random search, other batch size, coordinates drawn in reverse order
class RandomSearchB : public Optimizer {
public:
    std::string methodShortName() const override { return "rs_b"; }
protected:
    void init() override { best_f_ = std::numeric_limits<double>::infinity(); best_x_.clear(); }
    void one_iteration() override {
        const int D = prob_->dimension();
        std::uniform_real_distribution<double> U(0.0, 1.0);
        std::vector<double> fx;
        for (int b = 0; b < 37 && prob_->calls() < max_evals_; ++b) {
            Vec x((size_t)D);
            for (int j = D - 1; j >= 0; --j) x[(size_t)j] = prob_->lb()[(size_t)j] + U(rng_) * (prob_->ub()[(size_t)j] - prob_->lb()[(size_t)j]);
            const double f = prob_->evaluate(x);
            fx.push_back(f);
            if (f < best_f_) { best_f_ = f; best_x_ = x; }
        }
        updateStop(fx);
        printBest();
    }
};

enum EsKind { ES, ES_META, ES_BIG, ES_FAST };

class OnePlusOneES : public Optimizer {
public:
    OnePlusOneES(EsKind k, std::string n) : k_(k), n_(std::move(n)) {}
    std::string methodShortName() const override { return n_; }
protected:
    void init() override {
        const int D = prob_->dimension();
        std::uniform_real_distribution<double> U(0.0, 1.0);
        best_x_.assign((size_t)D, 0.0);
        for (int j = 0; j < D; ++j) best_x_[(size_t)j] = prob_->lb()[(size_t)j] + U(rng_) * (prob_->ub()[(size_t)j] - prob_->lb()[(size_t)j]);
        best_f_ = prob_->evaluate(best_x_);
        sigma_ = (k_ == ES_BIG) ? 0.3 : 0.2;   // fraction of the range
    }
    void one_iteration() override {
        const int D = prob_->dimension();
        std::normal_distribution<double> N(0.0, 1.0);
        std::vector<double> fx;
        for (int b = 0; b < 10 && prob_->calls() < max_evals_; ++b) {
            Vec x((size_t)D);
            if (k_ == ES_META) {
                // "the hunter roars and the prey jumps": prey = hunter - roar * (-z)
                Vec z((size_t)D);
                for (int j = D - 1; j >= 0; --j) z[(size_t)j] = -N(rng_);
                for (int j = 0; j < D; ++j) {
                    const double r = prob_->ub()[(size_t)j] - prob_->lb()[(size_t)j];
                    x[(size_t)j] = best_x_[(size_t)j] - (sigma_ * r) * z[(size_t)j];
                }
            } else {
                for (int j = 0; j < D; ++j) {
                    const double r = prob_->ub()[(size_t)j] - prob_->lb()[(size_t)j];
                    x[(size_t)j] = best_x_[(size_t)j] + sigma_ * r * N(rng_);
                }
            }
            for (int j = 0; j < D; ++j) x[(size_t)j] = std::min(prob_->ub()[(size_t)j], std::max(prob_->lb()[(size_t)j], x[(size_t)j]));
            const double f = prob_->evaluate(x);
            fx.push_back(f);
            const bool success = f < best_f_;
            if (success) { best_f_ = f; best_x_ = x; }
            switch (k_) {
            case ES:      sigma_ *= success ? std::exp(0.2) : std::exp(-0.05); break;
            case ES_META: sigma_ *= std::exp(0.05 * (5.0 * (success ? 1.0 : 0.0) - 1.0)); break;   // the same rule
            case ES_FAST: sigma_ *= success ? std::exp(0.6) : std::exp(-0.15); break;
            case ES_BIG:  break;
            }
            sigma_ = std::min(1.0, std::max(1e-12, sigma_));
        }
        updateStop(fx);
        printBest();
    }
private:
    EsKind k_;
    std::string n_;
    double sigma_ = 0.2;
};

std::unique_ptr<Optimizer> synthFactory(const std::string& n) {
    if (n == "rs_b") return std::make_unique<RandomSearchB>();
    if (n == "es") return std::make_unique<OnePlusOneES>(ES, n);
    if (n == "es_meta") return std::make_unique<OnePlusOneES>(ES_META, n);
    if (n == "es_big") return std::make_unique<OnePlusOneES>(ES_BIG, n);
    if (n == "es_fast") return std::make_unique<OnePlusOneES>(ES_FAST, n);
    return nullptr;   // "rs" = the mode's built-in reference
}

static std::vector<std::string> splitCsv(const std::string& line) {
    std::vector<std::string> out;
    std::string cur;
    bool q = false;
    for (char c : line) {
        if (c == '"') q = !q;
        else if (c == ',' && !q) { out.push_back(cur); cur.clear(); }
        else cur += c;
    }
    out.push_back(cur);
    return out;
}

int main(int argc, char** argv) {
    // Each verdict is a statistical decision: an "equivalent by construction"
    // pair comes out distinct with probability <= alpha. One seed therefore
    // cannot validate anything; the test repeats the whole experiment with
    // `nSeeds` seed bases and checks RATES, with bounds chosen so that a
    // correct implementation fails with negligible probability (binomial
    // tails below 0.5%), while a broken one (biased statistic, wrong
    // pairing, a dependence between the methods' seeds, ...) fails clearly.
    setNoveltyMethodFactoryForTesting(&synthFactory);
    const int nSeeds = (argc > 1) ? std::max(1, std::atoi(argv[1])) : 20;
    const std::string cfg = "novelty_selftest.cfg";

    // H0 pairs: the same algorithm (re-written or re-seeded)
    const std::vector<std::pair<std::string, std::string>> same = {
        {"rs_b", "rs"}, {"es_meta", "es"}, {"rs~null", "rs"}, {"es~null", "es"}};
    // different algorithms
    const std::vector<std::pair<std::string, std::string>> diff = {
        {"es_big", "es"}, {"es_big", "rs"}, {"es_fast", "rs"}, {"es", "rs"}, {"es_fast", "es"}};
    std::map<std::pair<std::string, std::string>, int> nDistinct, nEquivalent;
    std::map<std::string, std::map<std::string, int>> verdictCount;

    for (int s = 0; s < nSeeds; ++s) {
        {
            std::ofstream c(cfg);
            c << "[global]\nmax_evals = 10000\nend_local_refine = 0\nseed_base = " << (1 + 7919 * s)
              << "\nsuccess_tol = 1e-8\n[stop]\nrule = maxevals\n";
        }
        std::vector<std::string> a = {"novelty_selftest", "--novelty",
            "--methods", "rs_b,es_meta,es_big,es_fast", "--references", "rs,es",
            "--problems", "rosenbrock:5,rastrigin:5,ackley:5", "--evals-per-dim", "300", "--runs", "30",
            "--permutations", "999", "--bootstrap", "1999", "--out-prefix", "novelty_selftest", "--config", cfg};
        std::vector<char*> av;
        for (auto& x : a) av.push_back(&x[0]);
        if (runNoveltyCli((int)av.size(), av.data(), cfg) != 0) return 2;

        std::ifstream in("novelty_selftest_pairs.csv");
        std::string line;
        std::getline(in, line);
        while (std::getline(in, line)) {
            const auto f = splitCsv(line);
            if (f.size() < 23 || f[3] != "pooled") continue;
            // pairs are stored in one orientation (e.g. reference-reference as
            // (first, second) in --references order): count both orientations
            const auto key = std::make_pair(std::min(f[0], f[1]), std::max(f[0], f[1]));
            if (f[13].rfind("distinct", 0) == 0) ++nDistinct[key];
            if (f[13].rfind("equivalent", 0) == 0) ++nEquivalent[key];
        }
        std::ifstream rep("novelty_selftest_report.csv");
        std::getline(rep, line);
        while (std::getline(rep, line)) {
            const auto f = splitCsv(line);
            if (f.size() >= 2) ++verdictCount[f[0]][f[1]];
        }
    }

    int failures = 0;
    std::printf("\n=== novelty self-test over %d seed bases ===\n", nSeeds);
    int h0Distinct = 0, h0Equivalent = 0, h0Total = 0;
    for (const auto& p : same) {
        const auto key = std::make_pair(std::min(p.first, p.second), std::max(p.first, p.second));
        const int d = nDistinct[key], e = nEquivalent[key];
        h0Distinct += d; h0Equivalent += e; h0Total += nSeeds;
        std::printf("same algorithm   %-8s vs %-4s: distinct %2d/%d  equivalent %2d/%d\n", p.first.c_str(), p.second.c_str(),
                    d, nSeeds, e, nSeeds);
    }
    // false "distinct" rate <= alpha (expected <= 5%; bound 12.5% + 1)
    const int maxDistinct = (int)std::floor(0.125 * h0Total) + 1;
    const bool okD = h0Distinct <= maxDistinct;
    std::printf("  false 'distinct' (type I) rate: %d/%d = %.3f  (alpha = 0.05; bound %d)  %s\n", h0Distinct, h0Total,
                (double)h0Distinct / h0Total, maxDistinct, okD ? "OK" : "FAIL");
    if (!okD) ++failures;
    // equivalence shown for at least 80% of the H0 pairs (observed ~96% while developing)
    const bool okE = h0Equivalent >= (int)std::ceil(0.8 * h0Total);
    std::printf("  equivalence shown: %d/%d = %.3f  (bound >= 0.80)  %s\n", h0Equivalent, h0Total,
                (double)h0Equivalent / h0Total, okE ? "OK" : "FAIL");
    if (!okE) ++failures;
    for (const auto& p : diff) {
        const int d = nDistinct[std::make_pair(std::min(p.first, p.second), std::max(p.first, p.second))];
        const bool ok = d == nSeeds;   // large effects: power ~1
        std::printf("different        %-8s vs %-4s: distinct %2d/%d  %s\n", p.first.c_str(), p.second.c_str(), d, nSeeds,
                    ok ? "OK" : "FAIL");
        if (!ok) ++failures;
    }
    auto share = [&](const std::string& m, const std::vector<std::string>& cats) {
        int c = 0;
        for (const auto& k : cats) c += verdictCount[m][k];
        return c;
    };
    const int vRs = share("rs_b", {"duplicate:rs", "behaviour-equivalent:rs"});
    const int vEs = share("es_meta", {"duplicate:es", "behaviour-equivalent:es"});
    const int vBig = share("es_big", {"distinct"});
    std::printf("verdict rs_b    = equivalent to rs : %2d/%d\n", vRs, nSeeds);
    std::printf("verdict es_meta = equivalent to es : %2d/%d\n", vEs, nSeeds);
    std::printf("verdict es_big  = distinct         : %2d/%d\n", vBig, nSeeds);
    const int minEq = (int)std::ceil(0.7 * nSeeds);
    if (vRs < minEq || vEs < minEq) { ++failures; std::printf("  FAIL: equivalence verdicts below 70%%\n"); }
    if (vBig != nSeeds) { ++failures; std::printf("  FAIL: es_big not always distinct\n"); }

    if (failures) std::printf("novelty self-test: %d FAILURE(S)\n", failures);
    else std::printf("novelty self-test: all checks behave as expected\n");
    return failures ? 1 : 0;
}
