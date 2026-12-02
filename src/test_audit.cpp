// Self-test of the integrity audit (src/mode_audit.cpp, "--audit").
//
// Runs the audit on synthetic methods whose defects are known in advance and
// checks that every one is flagged for exactly its own defect, and the clean
// random search for nothing:
//   rs           uniform random search                  -> no flag
//   shrinkc      samples shrink towards the box centre  -> centre bias + structural bias (centre)
//   clipbound    wide Gaussian clipped to the box       -> structural bias (bounds)
//   budgetcheat  last batch ignores the budget          -> budget
//   hidden       some evaluations bypass the counter    -> hidden evaluations (+ budget)
//   oob          samples up to 5% outside the box       -> out-of-box (+ result outside box)
//   nondet       extra RNG seeded from random_device    -> not reproducible (same seed)
//   liar         reports f - 1 instead of f             -> inconsistent result
//   threaddep    result depends on the thread count     -> not reproducible (1 vs N threads)
//
// Build: cmake -DOPTIMSOLUTION_BUILD_TESTS=ON ... (target audit_selftest).
// Run:   audit_selftest [optimsolution.cfg]   (exit code 0 = all checks behave as expected)
#include "optimizer.h"
#include "problem.h"
#include <cmath>
#include <fstream>
#include <map>
#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace optimsolution {
void setAuditMethodFactoryForTesting(std::unique_ptr<Optimizer> (*f)(const std::string&));
int runAuditCli(int argc, char** argv, const std::string& cfgFile);
}
using namespace optimsolution;

enum Kind { RS, SHRINKC, SHRINK0, REPAIRC, CLIPBOUND, BUDGET, HIDDEN, OOB, NONDET, LIAR, THREADDEP };

class Synth : public Optimizer {
public:
    Synth(Kind k, std::string n) : k_(k), n_(std::move(n)) {}
    std::string methodShortName() const override { return n_; }
protected:
    void init() override {
        best_f_ = std::numeric_limits<double>::infinity();
        if (k_ == NONDET) extra_.seed(std::random_device{}());
        if (k_ == THREADDEP) {
#ifdef _OPENMP
            extra_.seed(1000 + omp_get_max_threads());
#endif
        }
    }
    void one_iteration() override {
        const int D = prob_->dimension();
        const Vec& lb = prob_->lb();
        const Vec& ub = prob_->ub();
        std::uniform_real_distribution<double> U(0.0, 1.0);
        std::normal_distribution<double> N(0.0, 1.0);
        std::vector<double> fx;
        const int batch = (k_ == BUDGET) ? (int)(max_evals_ / 20 + 7) : 10;   // overshoots the budget in the last iteration
        for (int b = 0; b < batch; ++b) {
            if (k_ != BUDGET && prob_->calls() >= max_evals_) break;
            Vec x(D);
            const double s = std::pow(std::max(1e-4, 1.0 - progressFraction()), 4.0);
            for (int j = 0; j < D; ++j) {
                const double r = ub[j] - lb[j], c = 0.5 * (lb[j] + ub[j]);
                double u = U(rng_);
                if (k_ == NONDET || k_ == THREADDEP) { u += U(extra_); u -= std::floor(u); }   // still U(0,1)
                switch (k_) {
                case SHRINKC:   x[j] = c + (u - 0.5) * r * s; break;
                // contracts towards the coordinate ORIGIN (not the box centre), clipped to the box
                case SHRINK0:   x[j] = std::min(ub[j], std::max(lb[j], (u - 0.5) * r * s)); break;
                // random search whose every 10th point is 'repaired' to the exact box centre
                case REPAIRC:   x[j] = (b == 0) ? c : lb[j] + u * r; break;
                case CLIPBOUND: x[j] = std::min(ub[j], std::max(lb[j], c + r * N(rng_))); break;
                case OOB:       x[j] = lb[j] - 0.05 * r + u * 1.1 * r; break;
                default:        x[j] = lb[j] + u * r; break;
                }
            }
            double f;
            if (k_ == HIDDEN && b == 0) f = prob_->evaluate_core(x);   // not counted
            else f = prob_->evaluate(x);
            fx.push_back(f);
            if (f < best_f_) {
                best_f_ = (k_ == LIAR) ? f - 1.0 : f;
                best_x_ = x;
            }
        }
        updateStop(fx);
        printBest();
    }
private:
    Kind k_;
    std::string n_;
    std::mt19937_64 extra_{12345};
};

std::unique_ptr<Optimizer> synthFactory(const std::string& n) {
    static const std::pair<const char*, Kind> table[] = {
        {"rs", RS}, {"shrinkc", SHRINKC}, {"shrink0", SHRINK0}, {"repairc", REPAIRC}, {"clipbound", CLIPBOUND}, {"budgetcheat", BUDGET},
        {"hidden", HIDDEN}, {"oob", OOB}, {"nondet", NONDET}, {"liar", LIAR}, {"threaddep", THREADDEP}};
    for (auto& t : table) if (n == t.first) return std::make_unique<Synth>(t.second, n);
    return nullptr;
}

// Expected flags (substring of the "flags" column) per synthetic method.
struct Expect { const char* method; std::vector<std::string> must; std::vector<std::string> mustNot; };

int main(int argc, char** argv) {
    setAuditMethodFactoryForTesting(&synthFactory);
    std::string cfg = (argc > 1) ? argv[1] : std::string("audit_selftest.cfg");
    if (argc <= 1) {
        std::ofstream c(cfg);
        c << "[global]\nmax_evals = 10000\nend_local_refine = 0\nseed_base = 1\n";
    }
    std::vector<std::string> a = {"audit_selftest", "--audit",
        "--methods", "rs,shrinkc,shrink0,repairc,clipbound,budgetcheat,hidden,oob,nondet,liar,threaddep",
        "--runs", "10", "--sb-runs", "60", "--sb-evals", "2000", "--evals-per-dim", "500",
        "--behaviour-runs", "3", "--out-prefix", "audit_selftest", "--config", cfg};
    std::vector<char*> av;
    for (auto& s : a) av.push_back(&s[0]);
    if (runAuditCli((int)av.size(), av.data(), cfg) != 0) return 2;

    const std::vector<Expect> expect = {
        {"rs", {}, {"centre-bias", "structural", "budget", "hidden", "out-of-box", "inconsistent", "reproducible"}},
        {"shrinkc", {"centre-bias(box-centre)", "structural-bias(centre"}, {"budget", "hidden", "out-of-box", "reproducible"}},
        {"shrink0", {"centre-bias(origin)", "structural-bias(lower-bound"}, {"box-centre", "budget", "hidden", "out-of-box", "reproducible"}},
        {"repairc", {"centre-bias(box-centre)"}, {"origin", "budget", "hidden", "out-of-box", "reproducible"}},
        {"clipbound", {"structural-bias(bounds"}, {"centre-bias", "budget", "hidden", "out-of-box", "reproducible"}},
        {"budgetcheat", {"budget"}, {"centre-bias", "structural", "hidden", "out-of-box", "reproducible"}},
        {"hidden", {"hidden-evaluations"}, {"centre-bias", "structural", "out-of-box", "reproducible"}},
        {"oob", {"out-of-box"}, {"centre-bias", "budget", "hidden", "reproducible"}},
        {"nondet", {"not-reproducible"}, {"centre-bias", "structural", "budget", "hidden", "out-of-box", "inconsistent"}},
        {"liar", {"inconsistent-result"}, {"centre-bias", "structural", "budget", "hidden", "out-of-box", "reproducible"}},
        {"threaddep", {"not-reproducible"}, {"centre-bias", "structural", "budget", "hidden", "out-of-box", "inconsistent"}},
    };
    std::ifstream in("audit_selftest_audit_report.csv");
    std::string line;
    std::getline(in, line);   // header
    std::map<std::string, std::string> flags;
    while (std::getline(in, line)) {
        const size_t c1 = line.find(',');
        if (c1 == std::string::npos) continue;
        const size_t q1 = line.find('"', c1);
        const size_t q2 = (q1 == std::string::npos) ? q1 : line.find('"', q1 + 1);
        flags[line.substr(0, c1)] = (q2 == std::string::npos) ? std::string() : line.substr(q1 + 1, q2 - q1 - 1);
    }
    int failures = 0;
    for (const auto& e : expect) {
        const std::string& f = flags[e.method];
        bool ok = true;
        for (const auto& m : e.must) if (f.find(m) == std::string::npos) ok = false;
        for (const auto& m : e.mustNot) if (f.find(m) != std::string::npos) ok = false;
        std::printf("%-12s %-4s flags: %s\n", e.method, ok ? "OK" : "FAIL", f.c_str());
        if (!ok) ++failures;
    }
    if (failures) std::printf("audit self-test: %d FAILURE(S)\n", failures);
    else std::printf("audit self-test: all checks behave as expected\n");
    return failures ? 1 : 0;
}
