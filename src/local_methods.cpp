#include "local_methods.h"
#include "localsearch.h"
#include "init.h"
#include "capped_problem.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <limits>
#include <utility>

namespace optimsolution {

namespace {

// Forwards every call to the real problem (so its evaluation / gradient
// counters stay authoritative) and records the best-so-far trajectory.
class TrajectoryProblem : public Problem {
public:
    struct Point { long long evals; double f; Vec x; };

    explicit TrajectoryProblem(Problem* inner) : inner_(inner), start_(inner->calls()) {}

    // Evaluations of the wrapped problem since this proxy was created --
    // including those of finite-difference gradients, which are spent (and
    // counted) inside the wrapped problem. The local search caps its work on
    // this counter, so the cap really is the remaining budget.
    long long calls() const override { return inner_->calls() - start_; }

    int dimension() const override { return inner_->dimension(); }
    const Vec& lb() const override { return inner_->lb(); }
    const Vec& ub() const override { return inner_->ub(); }

    double evaluate_core(const Vec& x) override {
        double f = inner_->evaluate(x);
        if (std::isfinite(f) && f < best_f_) {
            best_f_ = f;
            trace_.push_back({ inner_->calls(), f, x });
        }
        return f;
    }
    void gradient_core(const Vec& x, Vec& g) override { g = inner_->gradient(x); }

    const std::vector<Point>& trace() const { return trace_; }

private:
    Problem* inner_;
    long long start_{0};
    double best_f_{ std::numeric_limits<double>::infinity() };
    std::vector<Point> trace_;
};

std::string lower(std::string s)
{
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

} // namespace

const std::vector<std::string>& LocalMethod::names()
{
    static const std::vector<std::string> n = { "gd", "lbfgs", "bfgs", "nm", "cg", "ncg", "adam", "mtsls1", "sw", "lbfgsb",
                                                  "hj", "powell", "rosen", "cma11", "bobyqa" };
    return n;
}

bool LocalMethod::isLocalName(const std::string& name)
{
    const std::string l = lower(name);
    for (const auto& n : names()) if (n == l) return true;
    return false;
}

LocalMethod::LocalMethod(std::string name) : name_(lower(std::move(name))) {}

std::string LocalMethod::methodFullName() const
{
    if (name_ == "gd")    return "Gradient Descent (Local Method)";
    if (name_ == "lbfgs") return "L-BFGS (Local Method)";
    if (name_ == "bfgs")  return "BFGS (Local Method)";
    if (name_ == "nm")    return "Nelder-Mead (Local Method)";
    if (name_ == "cg")    return "Nonlinear Conjugate Gradient (Local Method)";
    if (name_ == "ncg")   return "Truncated Newton / Newton-CG (Local Method)";
    if (name_ == "adam")  return "Adam (Local Method)";
    if (name_ == "mtsls1") return "MTS-LS1, Tseng & Chen 2008 (Local Method)";
    if (name_ == "sw")     return "Solis-Wets, Solis & Wets 1981 (Local Method)";
    if (name_ == "lbfgsb") return "L-BFGS-B 3.0, derivative-free via finite differences (Local Method)";
    if (name_ == "hj")     return "Hooke-Jeeves pattern search, 1961 (Local Method)";
    if (name_ == "powell") return "Powell conjugate directions + Brent line search, 1964 (Local Method)";
    if (name_ == "rosen")  return "Rosenbrock rotating coordinates, 1960 (Local Method)";
    if (name_ == "cma11")  return "(1+1)-CMA-ES, Igel, Suttorp & Hansen 2006 (Local Method)";
    if (name_ == "bobyqa") return "BOBYQA, Powell 2009 (Local Method)";
    return name_;
}

void LocalMethod::configure(const MethodConfig& mc)
{
    // Single search point: population is 1 whatever [global] says.
    pop_ = 1;
    // Keep this method's own section values (the settings-file values plus
    // any in-memory changes, e.g. a sensitivity sweep) to overlay onto what
    // the local search reads; keys it does not know are simply ignored.
    overrides_.clear();
    for (const auto& kv : mc.kv) overrides_[lower(kv.first)] = kv.second;
}

void LocalMethod::writeProgressLine(int iter, long long evals, double f, const Vec& x) const
{
    // Same format as Optimizer::printBest(); parsed into the convergence CSV.
    emitProgressLine(iter, evals, f);
    if (landscape_os_ && x.size() == 2) {
        (*landscape_os_) << run_index_ << "," << iter << "," << evals << ","
                         << std::setprecision(15) << f << "," << x[0] << "," << x[1] << "\n";
    }
}

void LocalMethod::init()
{
    max_iters_ = 0;   // the run() loop never executes: the whole search happens here
    pop_ = 1;
    best_x_.clear();
    best_f_ = std::numeric_limits<double>::infinity();
    if (!prob_) return;

    const long long start_calls = prob_->calls();
    const long long budget = max_evals_ - start_calls;
    if (budget <= 0) return;

    // Starting point: one sample from the [init] distribution.
    Initializer initSampler;
    initSampler.configure(initopt_);
    auto pts = initSampler.samplePopulation(*prob_, rng_, 1);
    Vec x0;
    if (!pts.empty()) {
        x0 = pts[0];
    } else {
        const auto& L = prob_->lb();
        const auto& U = prob_->ub();
        x0.assign(prob_->dimension(), 0.0);
        for (size_t d = 0; d < x0.size(); ++d)
            if (std::isfinite(L[d]) && std::isfinite(U[d])) x0[d] = 0.5 * (L[d] + U[d]);
    }

    // BUGFIX (budget): the local searches check their cap once per
    // iteration, but an iteration can need several evaluations (line search,
    // Nelder-Mead shrink) plus 2*D for a finite-difference gradient, so they
    // ended up to ~2*D evaluations over max_evals (gd on rosenbrock D=10:
    // 3010 of 3000; found by the --audit mode). CappedProblem enforces the
    // budget on every single evaluation (include/capped_problem.h).
    CappedProblem capped(prob_, start_calls + budget);
    TrajectoryProblem proxy(&capped);
    std::pair<Vec, double> res;
    profiler_.startIter();
    {
        ScopedLocalSearchOverride scoped(name_, overrides_);
        // The proxy's own counter starts at 0, so the cap is the remaining budget.
        res = runLocalSearch(name_, &proxy, rng_, x0, -1, budget);
    }
    profiler_.endIter(prob_->calls());

    // Best point actually evaluated (all evaluations go through the proxy).
    const auto& tr = proxy.trace();
    if (!tr.empty()) {
        best_x_ = tr.back().x;
        best_f_ = tr.back().f;
    }
    if (std::isfinite(res.second) && res.second < best_f_ && !res.first.empty()) {
        best_x_ = res.first;
        best_f_ = res.second;
    }
    if (best_x_.empty()) best_x_ = x0;

    // Hitting time of the success target, from the exact trajectory (the
    // generic per-iteration check of Optimizer::run() would only see the end
    // of the whole search, which happens inside this single init()).
    if (has_success_target_) {
        for (const auto& pt : tr) {
            if (pt.f <= success_target_) { hit_evals_ = pt.evals; break; }
        }
    }

    // Progress lines from the recorded trajectory, thinned to <= ~2000 lines.
    const long long used = std::max<long long>(1, prob_->calls() - start_calls);
    const long long step = std::max<long long>(1, used / 2000);
    long long last_emitted = -1;
    int iter = 0;
    for (size_t k = 0; k < tr.size(); ++k) {
        const bool last = (k + 1 == tr.size());
        if (!last && last_emitted >= 0 && tr[k].evals - last_emitted < step) continue;
        writeProgressLine(iter++, tr[k].evals, tr[k].f, tr[k].x);
        last_emitted = tr[k].evals;
    }
    if (tr.empty()) writeProgressLine(iter++, prob_->calls(), best_f_, best_x_);
    // Final line at the total evaluation count (the search may continue past
    // its last improvement before it stops).
    if (prob_->calls() > last_emitted && !tr.empty())
        writeProgressLine(iter++, prob_->calls(), best_f_, best_x_);
    iters_ = iter;
}

} // namespace optimsolution
