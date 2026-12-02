// =====================================================================
// Mode "--audit": Benchmark Integrity Audit.
//
// Runs a set of automatic checks on optimization methods and reports, per
// method, every property that can distort a benchmark comparison WITHOUT
// being part of the algorithm's real search ability:
//
//   center      CENTRE BIAS (Kudela, Nat. Mach. Intell. 2022): each method
//               runs on functions whose optimum is the centre of the box and
//               on the same functions randomly shifted; a method that is far
//               better on the unshifted versions exploits the position of the
//               optimum, not the landscape.
//   sbias       STRUCTURAL BIAS (Kononova et al. 2015; Vermetten et al.,
//               IEEE TEVC 2022): on f0, a function returning independent
//               uniform random numbers, the final points of an unbiased
//               method are uniform in the box. Uniformity of every
//               coordinate is tested (Kolmogorov-Smirnov, Holm-corrected) and
//               the bias type is classified (centre / bounds / other).
//   budget      BUDGET ACCOUNTING: every objective evaluation is counted by
//               the audit itself (including finite-difference gradients and
//               end-of-run refinements) and compared with the budget and
//               with the count the method/framework reports.
//   bounds      EVALUATIONS OUTSIDE THE BOX (box-constrained rule).
//   repro       REPRODUCIBILITY: the same seed twice, and 1 thread vs N
//               threads, must give bit-identical results.
//   consistency REPORTED RESULT: the returned f must equal f(x) of the
//               returned x, x must lie in the box, and the last progress
//               line (what the convergence CSV / GUI tables use) must show
//               the returned f.
//   behaviour   BEHAVIOURAL FINGERPRINT from the stream of evaluated points
//               (black box: no access to the method's internals): diversity,
//               step length, distance to the best-so-far point, improvement
//               rate and closeness to the bounds, in 10 budget windows. The
//               fingerprints give a distance matrix and an average-linkage
//               clustering of the methods.
//
// The methods run with their own [section] of optimsolution.cfg, exactly
// as in a normal run (the audit judges a method AS CONFIGURED). Problems are
// treated as black boxes: gradients are always finite differences on the
// audited function, so their evaluations are visible to the audit.
//
// Usage:
//   optimsolution --audit --methods m1,m2,... | --all-methods
//        [--checks all|center,sbias,budget,bounds,repro,consistency,behaviour]
//        [--runs 10] [--dim 10] [--evals-per-dim 1000 | --global-budget]
//        [--center-problems sphere,ellipsoidal,...] [--center-shift 0.25 (0 = null control)]
//        [--sb-runs 50] [--sb-dim 30] [--sb-evals 10000]
//        [--problems cec2017f5,rosenbrock,schwefel] [--behaviour-runs 5]
//   A problem may carry its own dimension: name:D (e.g. rosenbrock:30).
//        [--threads 4] [--seed-base N] [--out-prefix audit] [--config path]
// Defaults come from the [audit] section of optimsolution.cfg; command-line
// options override them.
// =====================================================================
#include "problem.h"
#include "optimizer.h"
#include "factory.h"
#include "config.h"
#include "options.h"
#include "fixed_dims.h"
#include "allowed_dims.h"

#include <algorithm>
#include <cstring>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace optimsolution {

namespace {

// ---------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------
std::string lowerStr(std::string s) {
    for (auto& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

std::string trimStr(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return std::string();
    size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

std::vector<std::string> splitList(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        item = trimStr(item);
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

std::string num(double v, int prec = 10) {
    if (std::isnan(v)) return std::string();
    std::ostringstream s;
    s << std::setprecision(prec) << v;
    return s.str();
}

double median(std::vector<double> v) {
    if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

double meanOf(const std::vector<double>& v) {
    if (v.empty()) return std::numeric_limits<double>::quiet_NaN();
    double s = 0.0;
    for (double x : v) s += x;
    return s / (double)v.size();
}

// Standard normal upper tail.
double normalSf(double z) { return 0.5 * std::erfc(z / std::sqrt(2.0)); }

// One-sided Mann-Whitney U test: p-value for H1 "a tends to be SMALLER than
// b" (normal approximation with tie correction and continuity correction).
double mannWhitneyLessP(const std::vector<double>& a, const std::vector<double>& b) {
    const size_t n1 = a.size(), n2 = b.size();
    if (n1 == 0 || n2 == 0) return 1.0;
    struct Item { double v; int g; };
    std::vector<Item> all;
    for (double v : a) all.push_back({v, 0});
    for (double v : b) all.push_back({v, 1});
    std::sort(all.begin(), all.end(), [](const Item& x, const Item& y) { return x.v < y.v; });
    const size_t N = all.size();
    std::vector<double> rank(N);
    double tieTerm = 0.0;
    for (size_t i = 0; i < N;) {
        size_t j = i;
        while (j + 1 < N && all[j + 1].v == all[i].v) ++j;
        const double r = 0.5 * (double)(i + j) + 1.0;
        for (size_t k = i; k <= j; ++k) rank[k] = r;
        const double t = (double)(j - i + 1);
        tieTerm += t * t * t - t;
        i = j + 1;
    }
    double R1 = 0.0;
    for (size_t k = 0; k < N; ++k) if (all[k].g == 0) R1 += rank[k];
    const double U1 = R1 - (double)n1 * (n1 + 1) / 2.0;
    const double mu = (double)n1 * n2 / 2.0;
    const double var = (double)n1 * n2 / 12.0 * ((double)(N + 1) - tieTerm / ((double)N * (N - 1)));
    if (!(var > 0.0)) return 1.0;
    const double z = (U1 - mu + 0.5) / std::sqrt(var);   // small U1 = a smaller
    return 1.0 - normalSf(z);
}

// Kolmogorov-Smirnov test of x ~ U(0,1): statistic and asymptotic p-value
// (Stephens' small-sample correction).
std::pair<double, double> ksUniform(std::vector<double> x) {
    const size_t n = x.size();
    if (n == 0) return {0.0, 1.0};
    std::sort(x.begin(), x.end());
    double d = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double v = std::min(1.0, std::max(0.0, x[i]));
        d = std::max(d, std::max((double)(i + 1) / n - v, v - (double)i / n));
    }
    const double sn = std::sqrt((double)n);
    const double lam = (sn + 0.12 + 0.11 / sn) * d;
    double p = 0.0;
    for (int k = 1; k <= 100; ++k) {
        const double term = 2.0 * ((k % 2) ? 1.0 : -1.0) * std::exp(-2.0 * k * k * lam * lam);
        p += term;
        if (std::fabs(term) < 1e-12) break;
    }
    p = std::min(1.0, std::max(0.0, p));
    if (lam < 0.2) p = 1.0;
    return {d, p};
}

std::vector<double> holm(const std::vector<double>& p) {
    const size_t m = p.size();
    std::vector<size_t> idx(m);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return p[a] < p[b]; });
    std::vector<double> adj(m, 1.0);
    double run = 0.0;
    for (size_t r = 0; r < m; ++r) {
        const double v = std::min(1.0, (double)(m - r) * p[idx[r]]);
        run = std::max(run, v);
        adj[idx[r]] = run;
    }
    return adj;
}

// ---------------------------------------------------------------------
// The audited function: wraps a problem, optionally shifted, and observes
// every evaluation (count, points outside the box, behaviour statistics).
// ---------------------------------------------------------------------
constexpr int kWindows = 10;    // behaviour: budget windows
constexpr int kFeatures = 5;    // behaviour: features per window

struct BehaviourAcc {
    long long n = 0;
    std::vector<double> sum, sumsq;   // for diversity (per coordinate, unit box)
    double stepSum = 0.0;             // distance to the previous evaluated point
    double distBestSum = 0.0;         // distance to the best-so-far point
    long long improvements = 0;
    long long nearBound = 0;
};

class AuditProblem : public Problem {
public:
    // shift: the function is evaluated at x - shift (its optimum moves by +shift).
    // boxShift: the box is moved by +boxShift (independently of the function).
    AuditProblem(Problem* base, const Vec& shift, long long budget, bool trackBehaviour, const Vec& boxShift = Vec())
        : base_(base), shift_(shift), budget_(budget), track_(trackBehaviour) {
        dim_ = base->dimension();
        lb_ = base->lb();
        ub_ = base->ub();
        if ((int)boxShift.size() == dim_)
            for (int j = 0; j < dim_; ++j) { lb_[j] += boxShift[j]; ub_[j] += boxShift[j]; }
        setName(base->name());
        if (track_) {
            acc_.resize(kWindows);
            for (auto& a : acc_) { a.sum.assign(dim_, 0.0); a.sumsq.assign(dim_, 0.0); }
        }
    }
    int  dimension() const override { return dim_; }
    void init(int) override {}

    double evaluate_core(const Vec& x) override {
        std::lock_guard<std::mutex> lk(mu_);
        ++trueEvals_;
        double worst = 0.0;
        for (int j = 0; j < dim_; ++j) {
            const double r = ub_[j] - lb_[j];
            double e = 0.0;
            if (x[j] < lb_[j]) e = (lb_[j] - x[j]) / r;
            else if (x[j] > ub_[j]) e = (x[j] - ub_[j]) / r;
            worst = std::max(worst, e);
        }
        if (worst > 1e-12) { ++oobEvals_; maxOob_ = std::max(maxOob_, worst); }
        // a point EXACTLY at the box centre (every coordinate): the signature of
        // a repair rule that puts invalid coordinates at the centre
        {
            bool c = true;
            for (int j = 0; c && j < dim_; ++j) c = (x[j] == 0.5 * (lb_[j] + ub_[j]));
            if (c) ++centrePts_;
        }
        double f;
        if (shift_.empty()) {
            f = base_->evaluate(x);
        } else {
            xs_.resize(dim_);
            for (int j = 0; j < dim_; ++j) xs_[j] = x[j] - shift_[j];
            f = base_->evaluate(xs_);
        }
        if (track_) observe(x, f);
        return f;
    }

    long long trueEvals() const { return trueEvals_; }
    long long oobEvals() const { return oobEvals_; }
    long long centrePointEvals() const { return centrePts_; }
    double maxOob() const { return maxOob_; }
    const std::vector<BehaviourAcc>& behaviour() const { return acc_; }

private:
    void observe(const Vec& x, double f) {
        const long long k = trueEvals_ - 1;
        int w = (int)(budget_ > 0 ? (k * kWindows) / budget_ : 0);
        if (w >= kWindows) w = kWindows - 1;
        BehaviourAcc& a = acc_[(size_t)w];
        u_.resize(dim_);
        bool near = false;
        for (int j = 0; j < dim_; ++j) {
            const double r = ub_[j] - lb_[j];
            double u = (x[j] - lb_[j]) / r;
            u = std::min(1.0, std::max(0.0, u));
            u_[j] = u;
            a.sum[j] += u;
            a.sumsq[j] += u * u;
            if (u < 0.01 || u > 0.99) near = true;
        }
        const double sD = std::sqrt((double)dim_);
        if (!prev_.empty()) {
            double d = 0.0;
            for (int j = 0; j < dim_; ++j) d += (u_[j] - prev_[j]) * (u_[j] - prev_[j]);
            a.stepSum += std::sqrt(d) / sD;
        }
        if (!bestU_.empty()) {
            double d = 0.0;
            for (int j = 0; j < dim_; ++j) d += (u_[j] - bestU_[j]) * (u_[j] - bestU_[j]);
            a.distBestSum += std::sqrt(d) / sD;
        }
        if (std::isfinite(f) && f < bestF_) {
            if (!bestU_.empty()) ++a.improvements;
            bestF_ = f;
            bestU_ = u_;
        }
        if (near) ++a.nearBound;
        ++a.n;
        prev_ = u_;
    }

    Problem* base_;
    Vec shift_;
    long long budget_;
    bool track_;
    std::mutex mu_;
    long long trueEvals_ = 0, oobEvals_ = 0, centrePts_ = 0;
    double maxOob_ = 0.0;
    Vec xs_, u_, prev_, bestU_;
    double bestF_ = std::numeric_limits<double>::infinity();
    std::vector<BehaviourAcc> acc_;
};

// f0: independent uniform random values in [0,1] (structural-bias test).
class RandomF0 : public Problem {
public:
    RandomF0(int dim, unsigned long long seed) : rng_(seed) {
        dim_ = dim;
        lb_.assign(dim, 0.0);
        ub_.assign(dim, 1.0);
        setName("f0_uniform_random");
    }
    int  dimension() const override { return dim_; }
    void init(int) override {}
    double evaluate_core(const Vec&) override {
        std::lock_guard<std::mutex> lk(mu_);
        return U_(rng_);
    }
private:
    std::mt19937_64 rng_;
    std::uniform_real_distribution<double> U_{0.0, 1.0};
    std::mutex mu_;
};

// ---------------------------------------------------------------------
// settings
// ---------------------------------------------------------------------
struct AuditArgs {
    std::vector<std::string> methods;
    bool allMethods = false;
    std::set<std::string> checks;   // empty = all
    int runs = 10;
    int dim = 10;
    long long evalsPerDim = 1000;
    // Budget of the [global] section instead of evalsPerDim: max_evals of
    // the cfg ("<N>xD" -> N x D, a plain number -> that number).
    bool useGlobalBudget = false;
    long long globalMaxEvals = 0, globalPerDim = 0;
    std::vector<std::string> centerProblems = {"sphere", "ellipsoidal", "cigar", "rastrigin",
                                               "ackley", "griewank", "salomon", "alpine1"};
    double centerShift = 0.25;      // fraction of the half-range
    // Centre-bias decomposition: besides the standard and the shifted copy,
    // run each problem with only the BOX moved (optimum stays at the origin)
    // and with box and function moved together (optimum stays at the box
    // centre, the origin is outside the box). Tells a pull towards the
    // coordinate origin from a pull towards the centre of the box.
    bool centerArms = true;
    // Ablation: audit each method's translation-invariant / repair variant
    // (makeMethod("<m>_ti")) next to it.
    bool withVariants = false;
    int sbRuns = 50;
    int sbDim = 30;
    long long sbEvals = 10000;
    std::vector<std::string> problems = {"cec2017f5", "rosenbrock", "schwefel"};
    int behaviourRuns = 5;
    int threads = 4;
    unsigned long long seedBase = 0;
    bool seedSet = false;
    std::string outPrefix = "audit";
    std::string cfgFile;
};

std::string ablationBaseName(const std::string& m) {
    for (const char* suf : {"_ti", "_cr"}) {
        const size_t n = std::strlen(suf);
        if (m.size() > n && m.compare(m.size() - n, n, suf) == 0) return m.substr(0, m.size() - n);
    }
    return m;
}

long long budgetFor(const AuditArgs& a, int D) {
    if (a.useGlobalBudget) {
        if (a.globalPerDim > 0) return a.globalPerDim * (long long)D;
        if (a.globalMaxEvals > 0) return a.globalMaxEvals;
    }
    return a.evalsPerDim * (long long)D;
}

bool want(const AuditArgs& a, const std::string& c) {
    return a.checks.empty() || a.checks.count("all") || a.checks.count(c);
}

void usage() {
    std::printf(
        "Usage:\n"
        "  optimsolution --audit --methods m1,m2,... | --all-methods\n"
        "       [--checks all|center,sbias,budget,bounds,repro,consistency,behaviour]\n"
        "       [--runs 10] [--dim 10] [--evals-per-dim 1000 | --global-budget]\n"
        "       [--center-problems sphere,ellipsoidal,cigar,rastrigin,ackley,griewank,salomon,alpine1]\n"
        "       [--center-shift 0.25 (0 = null control)] [--center-decomposition 1|0]\n"
        "       [--with-variants] [--sb-runs 50] [--sb-dim 30] [--sb-evals 10000]\n"
        "       [--problems cec2017f5,rosenbrock,schwefel] [--behaviour-runs 5]\n"
        "  A problem may carry its own dimension: name:D (e.g. rosenbrock:30,cec2017f5:50).\n"
        "       [--threads 4] [--seed-base N] [--out-prefix audit] [--config path]\n"
        "Benchmark integrity audit: centre bias, structural bias, budget accounting,\n"
        "evaluations outside the box, reproducibility, consistency of the reported\n"
        "result and a behavioural fingerprint, for every method. Defaults come from the\n"
        "[audit] section of optimsolution.cfg.\n");
}

// Effective end-of-run refinement of a method: [global] default overridden
// by the method's own section (same rule as every other run mode).
void endLocalOf(const Config& c, bool& enable, std::string& method) {
    enable = c.g.end_local_refine;
    method = c.g.end_local_method;
    enable = c.methodKV.getBool("end_local_refine", enable);
    method = lowerStr(c.methodKV.getStr("end_local_method", method));
    if (method.empty() || method == "none" || method == "off" || method == "0") enable = false;
}

// Method factory: makeMethod() normally. A test program can install its own
// factory (synthetic methods with known defects) to validate the checks; see
// setAuditMethodFactoryForTesting() below.
using AuditMethodFactory = std::unique_ptr<Optimizer> (*)(const std::string&);
AuditMethodFactory g_auditFactory = nullptr;

std::unique_ptr<Optimizer> newMethod(const std::string& name) {
    return g_auditFactory ? g_auditFactory(name) : makeMethod(name);
}

struct RunOut {
    Result r;
    std::string log;
    bool ok = true;
    std::string error;
};

// One run of `method` on problem `p` with budget `budget`, configured as in
// a normal single run. `threadsForMethod` > 0 overrides the method's own
// thread settings (island methods) for the reproducibility check.
RunOut runMethod(const std::string& method, const Config& cfg0, Problem* p, long long budget,
                 unsigned long long seed, int threadsForMethod = 0) {
    RunOut out;
    Config cfg = cfg0;
    cfg.g.max_evals = budget;
    cfg.g.max_evals_per_dim = 0;
    if (threadsForMethod > 0) {
        cfg.methodKV.kv["threads"] = std::to_string(threadsForMethod);
        cfg.methodKV.kv["use_openmp"] = (threadsForMethod > 1) ? "1" : "0";
    }
    auto opt = newMethod(method);
    if (!opt) { out.ok = false; out.error = "unknown method"; return out; }
    bool elr = false; std::string elm;
    endLocalOf(cfg, elr, elm);
    std::ostringstream log;
    opt->setProblem(p);
    opt->setSeed(seed);
    opt->setGeneralOptions(cfg.g);
    opt->setTermination(cfg.t);
    opt->setInitOptions(cfg.init);
    opt->setEndLocalFromGlobal(elr, elm);
    opt->configure(cfg.methodKV);
    opt->setRunIndex(0);
    opt->setOutputStream(&log);
    try {
        out.r = opt->run();
    } catch (const std::exception& e) {
        out.ok = false; out.error = e.what();
    }
    out.log = log.str();
    return out;
}

// Value of the last "best_f = ..." progress line (NaN if none).
double lastLoggedBest(const std::string& log, std::string* text = nullptr) {
    const std::string key = "best_f = ";
    size_t pos = log.rfind(key);
    if (pos == std::string::npos) return std::numeric_limits<double>::quiet_NaN();
    pos += key.size();
    size_t e = log.find('\n', pos);
    const std::string s = log.substr(pos, e == std::string::npos ? std::string::npos : e - pos);
    if (text) *text = s;
    return std::strtod(s.c_str(), nullptr);
}

bool sameDouble(double a, double b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    return a == b;
}

bool closeRel(double a, double b, double rel) {
    if (!std::isfinite(a) || !std::isfinite(b)) return a == b;
    return std::fabs(a - b) <= rel * std::max(std::fabs(a), std::fabs(b)) + 1e-300;
}

// Problem dimension rule shared with the other modes.
int dimFor(const std::string& problem, int requested) {
    const int fixed = getFixedDimOrZero(problem);
    if (fixed > 0) return fixed;
    auto allowed = getAllowedDimsOrEmpty(problem);
    if (!allowed.empty() && std::find(allowed.begin(), allowed.end(), requested) == allowed.end()) {
        int best = allowed.front();
        for (int d : allowed) if (std::abs(d - requested) < std::abs(best - requested)) best = d;
        return best;
    }
    return requested;
}

// A problem entry of --problems / --center-problems: "name" (dimension from
// --dim) or "name:D" (its own dimension, as the GUI passes the per-problem
// dimensions of its Problems list). Fixed/allowed-dimension rules applied.
struct ProbSpec { std::string name; int dim; };

std::vector<ProbSpec> parseSpecs(const std::vector<std::string>& entries, int defDim) {
    std::vector<ProbSpec> out;
    for (const auto& e : entries) {
        const size_t c = e.find(':');
        std::string name = (c == std::string::npos) ? e : e.substr(0, c);
        int d = defDim;
        if (c != std::string::npos) {
            const int v = std::atoi(e.substr(c + 1).c_str());
            if (v > 0) d = v;
        }
        name = trimStr(name);
        if (name.empty()) continue;
        const ProbSpec ps{name, dimFor(name, d)};
        bool dup = false;
        for (const auto& o : out) if (o.name == ps.name && o.dim == ps.dim) dup = true;
        if (!dup) out.push_back(ps);
    }
    return out;
}

int ompThreadsNow() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}
void setOmpThreads(int n) {
#ifdef _OPENMP
    if (n > 0) omp_set_num_threads(n);
#else
    (void)n;
#endif
}

// ---------------------------------------------------------------------
// per-method results
// ---------------------------------------------------------------------
struct MethodAudit {
    std::string method;
    // centre bias
    int centerProblems = 0, centerFlagged = 0;
    double centerIndex = std::numeric_limits<double>::quiet_NaN();   // median log10 ratio
    int centerBoxFlagged = 0;     // problems worse with only the box moved   (optimum still at the origin)
    int centerBothFlagged = 0;    // problems worse with box+function moved (optimum still at the box centre)
    long long centrePointEvals = 0;   // evaluations exactly at the box centre where it is NOT the optimum
    std::string centerType;       // origin / box-centre / both / unclear (only when centre-biased)
    bool centerArms = false;
    // structural bias
    double sbPooledKS = std::numeric_limits<double>::quiet_NaN(), sbPooledP = std::numeric_limits<double>::quiet_NaN();
    int sbDimsRejected = 0, sbDims = 0;
    double sbCenterDist = std::numeric_limits<double>::quiet_NaN();
    double sbCenterP = std::numeric_limits<double>::quiet_NaN();
    double sbEffect = std::numeric_limits<double>::quiet_NaN();      // (mean |x-0.5| - 1/4) / (1/4)
    std::string sbStrength;                                           // weak / moderate / strong
    std::string sbType = "";
    bool sbFlag = false;
    // budget / bounds / consistency
    double budgetMaxRatio = std::numeric_limits<double>::quiet_NaN();
    long long hiddenEvals = 0;          // true evaluations not shown in the reported count
    long long gradCalls = 0;            // gradients requested (finite differences on the audited function)
    double oobFraction = std::numeric_limits<double>::quiet_NaN();
    double oobMaxExcess = 0.0;
    int consistencyFails = 0, traceMismatches = 0, outOfBoxResults = 0;
    int integrityRuns = 0;
    // reproducibility
    int reproRuns = 0, reproSeedFails = 0, reproThreadFails = 0;
    // behaviour fingerprint (mean over runs/problems): kWindows*kFeatures
    std::vector<double> fingerprint;
    int behaviourRuns = 0;
    std::string errors;
};

} // namespace

// Test hook (not used by the program itself).
void setAuditMethodFactoryForTesting(std::unique_ptr<Optimizer> (*f)(const std::string&)) {
    g_auditFactory = f;
}

int runAuditCli(int argc, char** argv, const std::string& defaultCfgFile) {
    AuditArgs a;
    // ---- defaults from the [audit] section ----
    a.cfgFile = defaultCfgFile;
    for (int i = 2; i < argc; ++i)
        if (std::string(argv[i]) == "--config" && i + 1 < argc) a.cfgFile = argv[i + 1];
    {
        Config base = Config::load(a.cfgFile, "audit");
        const MethodConfig& s = base.methodKV;   // [audit] section
        auto list = [&](const char* k, std::vector<std::string>& v) {
            const std::string t = s.getStr(k, "");
            if (!t.empty()) { v.clear(); for (auto& x : splitList(t)) v.push_back(lowerStr(x)); }
        };
        a.runs = s.getInt("runs", a.runs);
        a.dim = s.getInt("dim", a.dim);
        a.evalsPerDim = (long long)s.getDbl("evals_per_dim", (double)a.evalsPerDim);
        list("center_problems", a.centerProblems);
        a.centerShift = s.getDbl("center_shift", a.centerShift);
        a.centerArms = s.getInt("center_decomposition", a.centerArms ? 1 : 0) != 0;
        a.withVariants = s.getInt("ablation_variants", a.withVariants ? 1 : 0) != 0;
        a.sbRuns = s.getInt("sb_runs", a.sbRuns);
        a.sbDim = s.getInt("sb_dim", a.sbDim);
        a.sbEvals = (long long)s.getDbl("sb_evals", (double)a.sbEvals);
        list("problems", a.problems);
        a.behaviourRuns = s.getInt("behaviour_runs", a.behaviourRuns);
        a.threads = s.getInt("threads", a.threads);
        const std::string ch = s.getStr("checks", "");
        if (!ch.empty()) for (auto& c : splitList(ch)) a.checks.insert(lowerStr(c));
        a.seedBase = base.g.seed_base;
        a.useGlobalBudget = s.getBool("use_global_budget", a.useGlobalBudget);
        a.globalMaxEvals = base.g.max_evals;
        a.globalPerDim = base.g.max_evals_per_dim;
    }
    // ---- command line ----
    for (int i = 2; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { usage(); std::exit(1); }
            return argv[++i];
        };
        if      (k == "--methods")         { for (auto& m : splitList(next())) a.methods.push_back(lowerStr(m)); }
        else if (k == "--all-methods")     a.allMethods = true;
        else if (k == "--checks")          { a.checks.clear(); for (auto& c : splitList(next())) a.checks.insert(lowerStr(c)); }
        else if (k == "--runs")            a.runs = std::max(2, std::atoi(next().c_str()));
        else if (k == "--dim")             a.dim = std::max(1, std::atoi(next().c_str()));
        else if (k == "--evals-per-dim")   { a.evalsPerDim = std::max(10LL, std::atoll(next().c_str())); a.useGlobalBudget = false; }
        else if (k == "--global-budget")   a.useGlobalBudget = true;
        else if (k == "--center-problems") { a.centerProblems.clear(); for (auto& p : splitList(next())) a.centerProblems.push_back(lowerStr(p)); }
        else if (k == "--center-shift")    a.centerShift = std::atof(next().c_str());
        else if (k == "--center-decomposition") a.centerArms = std::atoi(next().c_str()) != 0;
        else if (k == "--with-variants")   a.withVariants = true;
        else if (k == "--sb-runs")         a.sbRuns = std::max(5, std::atoi(next().c_str()));
        else if (k == "--sb-dim")          a.sbDim = std::max(1, std::atoi(next().c_str()));
        else if (k == "--sb-evals")        a.sbEvals = std::max(10LL, std::atoll(next().c_str()));
        else if (k == "--problems")        { a.problems.clear(); for (auto& p : splitList(next())) a.problems.push_back(lowerStr(p)); }
        else if (k == "--behaviour-runs")  a.behaviourRuns = std::max(1, std::atoi(next().c_str()));
        else if (k == "--threads")         a.threads = std::max(2, std::atoi(next().c_str()));
        else if (k == "--seed-base")       { a.seedBase = std::strtoull(next().c_str(), nullptr, 10); a.seedSet = true; }
        else if (k == "--out-prefix")      a.outPrefix = next();
        else if (k == "--config")          (void)next();
        else if (k == "-h" || k == "--help") { usage(); return 0; }
        else { std::fprintf(stderr, "Unknown option: %s\n", k.c_str()); usage(); return 1; }
    }
    if (a.allMethods) a.methods = listMethodNames();
    if (a.methods.empty()) { usage(); return 1; }
    for (const auto& m : a.methods)
        if (!newMethod(m)) { std::fprintf(stderr, "Unknown method: %s\n", m.c_str()); return 1; }
    if (a.withVariants) {
        std::vector<std::string> withV;
        for (const auto& m : a.methods) {
            withV.push_back(m);
            for (const char* suf : {"_ti", "_cr"}) {
                const std::string v = m + suf;
                if (std::find(a.methods.begin(), a.methods.end(), v) == a.methods.end() && newMethod(v))
                    withV.push_back(v);
            }
        }
        a.methods = withV;
    }
    a.runs = std::max(2, a.runs);
    // 0 is allowed: the "shifted" copy is then the same function run with independent seeds -- a null
    // experiment that shows how often the test flags a method when there is nothing to find.
    if (a.centerShift < 0.0 || a.centerShift > 0.9) a.centerShift = 0.25;

    // Problems of the budget/bounds/result/behaviour checks.
    const std::vector<ProbSpec> probSpecs = parseSpecs(a.problems, a.dim);
    // Centre problems: only those whose optimum really is the box centre.
    std::vector<ProbSpec> centerProbs;
    for (const auto& ps : parseSpecs(a.centerProblems, a.dim)) {
        const std::string& p = ps.name;
        auto pr = makeProblem(p);
        if (!pr) { std::fprintf(stderr, "[audit] unknown centre problem '%s' skipped\n", p.c_str()); continue; }
        try { pr->init(ps.dim); } catch (...) { continue; }
        const Vec& xo = pr->globalArgOptimum();
        bool centre = pr->hasKnownGlobalOptimum() && (int)xo.size() == pr->dimension();
        for (int j = 0; centre && j < pr->dimension(); ++j) {
            const double m = 0.5 * (pr->lb()[j] + pr->ub()[j]);
            if (std::fabs(xo[j] - m) > 1e-12 * (pr->ub()[j] - pr->lb()[j])) centre = false;
        }
        if (!centre) { std::fprintf(stderr, "[audit] '%s' does not have its optimum at the box centre; skipped\n", p.c_str()); continue; }
        centerProbs.push_back(ps);
    }

    const int savedThreads = ompThreadsNow();
    std::string checkList;
    if (a.checks.empty() || a.checks.count("all")) checkList = "all";
    else for (const auto& c : a.checks) checkList += (checkList.empty() ? "" : ",") + c;
    std::string budgetText;
    if (a.useGlobalBudget && a.globalPerDim > 0) budgetText = "budget=" + std::to_string(a.globalPerDim) + "xD ([global] max_evals)";
    else if (a.useGlobalBudget && a.globalMaxEvals > 0) budgetText = "budget=" + std::to_string(a.globalMaxEvals) + " ([global] max_evals)";
    else budgetText = "budget=" + std::to_string(a.evalsPerDim) + "xD";
    std::printf("[audit] %zu method(s); checks: %s; runs=%d dim=%d %s; seed_base=%llu\n",
                a.methods.size(), checkList.c_str(), a.runs, a.dim, budgetText.c_str(), a.seedBase);
    std::fflush(stdout);

    // ---- output files ----
    std::ofstream fCenter(a.outPrefix + "_center_bias.csv");
    fCenter << "method,problem,dim,run,arm,error\n";
    std::ofstream fCenterS(a.outPrefix + "_center_bias_tests.csv");
    fCenterS << "method,problem,dim,runs,median_error_unshifted,median_error_shifted,log10_ratio,p_value,flag,"
                "median_error_box_moved,log10_ratio_box_moved,p_box_moved,flag_box_moved,"
                "median_error_both_moved,log10_ratio_both_moved,p_both_moved,flag_both_moved,centre_point_evals\n";
    std::ofstream fSB(a.outPrefix + "_structural_bias.csv");
    fSB << "method,run";
    for (int j = 0; j < a.sbDim; ++j) fSB << ",x" << (j + 1);
    fSB << "\n";
    std::ofstream fSBS(a.outPrefix + "_structural_bias_tests.csv");
    fSBS << "method,runs,dim,evals,pooled_ks,pooled_p,dims_rejected,mean_abs_dev_from_centre,centre_distance_p,effect,bias_type,strength,flag,"
            "near_lower_share,near_upper_share,asymmetry_p\n";
    std::ofstream fInt(a.outPrefix + "_integrity.csv");
    fInt << "method,problem,dim,run,budget,true_evals,reported_evals,result_evals,grad_calls,"
            "budget_ratio,hidden_evals,oob_evals,oob_max_excess,f_reported,f_reevaluated,"
            "f_consistent,x_in_box,last_logged_f,trace_consistent,same_seed_identical,threads_identical\n";
    std::ofstream fBeh(a.outPrefix + "_behaviour.csv");
    fBeh << "method,problem,dim,run,window,diversity,step,dist_to_best,improvement_rate,near_bound\n";

    std::vector<MethodAudit> audits;
    const auto tStart = std::chrono::steady_clock::now();

    for (size_t mi = 0; mi < a.methods.size(); ++mi) {
        const std::string& method = a.methods[mi];
        MethodAudit ma;
        ma.method = method;
        Config cfg = Config::load(a.cfgFile, ablationBaseName(method));   // a variant runs with its original's settings
        const auto tM = std::chrono::steady_clock::now();
        std::printf("[audit] (%zu/%zu) %s ...", mi + 1, a.methods.size(), method.c_str());
        std::fflush(stdout);

        // =============== centre bias ===============
        // Arms (the optimum of every centre problem is the origin = box centre):
        //   0 standard   f(x)      box [lb,ub]          optimum = origin = box centre
        //   1 shifted    f(x-s)    box [lb,ub]          optimum off the origin and off the centre
        //   2 box moved  f(x)      box [lb+s,ub+s]      optimum at the origin, off the centre
        //   3 both moved f(x-T)    box [lb+T,ub+T]      optimum at the box centre, origin outside the box
        // A method that is good only in arm 0 is centre-biased (arm 1, Kudela 2022);
        // arms 2 and 3 tell WHAT it is attracted to: still good in arm 2 but not
        // in arm 3 = the coordinate origin; the reverse = the centre of the box.
        if (want(a, "center") && !centerProbs.empty()) {
            std::vector<double> ratios;
            const int nArms = a.centerArms ? 4 : 2;
            ma.centerArms = a.centerArms;
            for (const auto& ps : centerProbs) {
                const std::string& pn = ps.name;
                const int dim = ps.dim;
                std::vector<std::vector<double>> err((size_t)nArms, std::vector<double>((size_t)a.runs));
                std::vector<long long> cpts((size_t)a.runs, 0);
                #pragma omp parallel for schedule(dynamic)
                for (int r = 0; r < a.runs; ++r) {
                    for (int arm = 0; arm < nArms; ++arm) {
                        auto base = makeProblem(pn);
                        base->init(dim);
                        const int D = base->dimension();
                        // the same random offsets for every arm of run r
                        std::mt19937_64 srng(a.seedBase * 1000003ULL + 7919ULL * (unsigned long long)r + 17ULL);
                        std::uniform_real_distribution<double> U(-1.0, 1.0);
                        Vec s((size_t)D), T((size_t)D);
                        for (int j = 0; j < D; ++j) s[j] = U(srng) * a.centerShift * 0.5 * (base->ub()[j] - base->lb()[j]);
                        for (int j = 0; j < D; ++j) T[j] = (U(srng) < 0.0 ? -1.5 : 1.5) * 0.5 * (base->ub()[j] - base->lb()[j]);
                        Vec fshift, bshift;
                        if (arm == 1) fshift = s;
                        if (arm == 2) bshift = s;
                        if (arm == 3) { fshift = T; bshift = T; }
                        const long long budget = budgetFor(a, D);
                        AuditProblem ap(base.get(), fshift, budget, false, bshift);
                        // null control (shift 0): the shifted arm uses its own seeds, so the arms are independent samples
                        const unsigned long long seedOff = (arm == 1 && a.centerShift == 0.0) ? 1000003ULL : 0ULL;
                        RunOut ro = runMethod(method, cfg, &ap, budget, a.seedBase + (unsigned long long)r + seedOff);
                        double e = ro.ok ? ro.r.fbest - base->globalOptimum() : std::numeric_limits<double>::infinity();
                        if (!std::isfinite(e)) e = std::numeric_limits<double>::infinity();
                        err[(size_t)arm][(size_t)r] = e;
                        // exact box-centre points where the centre is NOT the optimum (arms 1, 2)
                        if (arm == 1 || arm == 2) cpts[(size_t)r] += ap.centrePointEvals();
                    }
                }
                static const char* const kArm[4] = {"standard", "shifted", "box_moved", "both_moved"};
                for (int r = 0; r < a.runs; ++r)
                    for (int arm = 0; arm < nArms; ++arm)
                        fCenter << method << "," << pn << "," << dim << "," << r << "," << kArm[arm] << ","
                                << num(err[(size_t)arm][(size_t)r], 12) << "\n";
                // errors below the usual success threshold count as solved
                const double floorE = 1e-8;
                auto clampE = [&](const std::vector<double>& v) {
                    std::vector<double> c; for (double e : v) c.push_back(std::max(floorE, e)); return c;
                };
                const std::vector<double> c0 = clampE(err[0]);
                auto worse = [&](int arm, double& ratio, double& p) {
                    const std::vector<double> ca = clampE(err[(size_t)arm]);
                    ratio = std::log10(median(ca) / median(c0));
                    p = mannWhitneyLessP(c0, ca);
                    return ratio >= 2.0 && p < 0.01;
                };
                double ratio, p;
                const bool flag = worse(1, ratio, p);
                ratios.push_back(ratio);
                ++ma.centerProblems;
                if (flag) ++ma.centerFlagged;
                long long cp = 0; for (long long v : cpts) cp += v;
                ma.centrePointEvals += cp;
                fCenterS << method << "," << pn << "," << dim << "," << a.runs << "," << num(median(err[0]), 8) << ","
                         << num(median(err[1]), 8) << "," << num(ratio, 6) << "," << num(p, 6) << "," << (flag ? 1 : 0);
                if (a.centerArms) {
                    double rb, pb, rB, pB;
                    const bool fb = worse(2, rb, pb), fB = worse(3, rB, pB);
                    if (fb) ++ma.centerBoxFlagged;
                    if (fB) ++ma.centerBothFlagged;
                    fCenterS << "," << num(median(err[2]), 8) << "," << num(rb, 6) << "," << num(pb, 6) << "," << (fb ? 1 : 0)
                             << "," << num(median(err[3]), 8) << "," << num(rB, 6) << "," << num(pB, 6) << "," << (fB ? 1 : 0);
                } else {
                    fCenterS << ",,,,,,,,";
                }
                fCenterS << "," << cp << "\n";
            }
            ma.centerIndex = median(ratios);
            if (ma.centerFlagged > 0 && a.centerArms) {
                const int nb = ma.centerBoxFlagged, nB = ma.centerBothFlagged;
                ma.centerType = (nB > 0 && nb == 0) ? "origin" : (nb > 0 && nB == 0) ? "box-centre"
                              : (nb > 0 && nB > 0) ? "both" : "unclear";
            }
        }

        // =============== structural bias ===============
        if (want(a, "sbias")) {
            const int D = a.sbDim;
            std::vector<Vec> finals((size_t)a.sbRuns);
            #pragma omp parallel for schedule(dynamic)
            for (int r = 0; r < a.sbRuns; ++r) {
                RandomF0 f0(D, a.seedBase * 2654435761ULL + 104729ULL * (unsigned long long)r + 3ULL);
                AuditProblem ap(&f0, Vec(), a.sbEvals, false);
                RunOut ro = runMethod(method, cfg, &ap, a.sbEvals, a.seedBase + 50000ULL + (unsigned long long)r);
                if (ro.ok && (int)ro.r.xbest.size() == D) finals[(size_t)r] = ro.r.xbest;
            }
            // Per-coordinate KS tests across the independent runs (Holm),
            // plus a test of the per-run mean distance from the centre,
            // m_r = mean_j |x_rj - 0.5|, which is 1/4 in expectation for ANY
            // method whose coordinates are marginally uniform (no
            // independence between coordinates is assumed: the test is
            // across runs). The pooled KS over all coordinates is reported
            // for information only (it assumes independent coordinates).
            std::vector<double> pooled, pDims, perRun;
            for (int j = 0; j < D; ++j) {
                std::vector<double> col;
                for (const auto& x : finals) if ((int)x.size() == D) col.push_back(std::min(1.0, std::max(0.0, x[(size_t)j])));
                if (col.size() < 5) continue;
                pDims.push_back(ksUniform(col).second);
                for (double v : col) pooled.push_back(v);
            }
            // near-bound shares per run (lower: x < 0.05, upper: x > 0.95; 0.05
            // each for a uniform coordinate). f0 lives in [0,1]^D, so the
            // LOWER corner is the coordinate origin: a pull to the origin
            // piles the points on the lower bounds only, while an ordinary
            // bound pull (clipping) is symmetric.
            std::vector<double> lowMinusHigh;
            double lowSum = 0.0, highSum = 0.0;
            for (const auto& x : finals) {
                if ((int)x.size() != D) continue;
                double m = 0.0, lo = 0.0, hi = 0.0;
                for (int j = 0; j < D; ++j) {
                    const double v = std::min(1.0, std::max(0.0, x[(size_t)j]));
                    m += std::fabs(v - 0.5);
                    if (v < 0.05) lo += 1.0;
                    if (v > 0.95) hi += 1.0;
                }
                perRun.push_back(m / (double)D);
                lowSum += lo / D; highSum += hi / D;
                lowMinusHigh.push_back((lo - hi) / D);
            }
            for (int r = 0; r < a.sbRuns; ++r) {
                fSB << method << "," << r;
                const Vec& x = finals[(size_t)r];
                for (int j = 0; j < D; ++j) fSB << "," << (j < (int)x.size() ? num(x[(size_t)j], 10) : std::string());
                fSB << "\n";
            }
            if (!pooled.empty() && perRun.size() >= 5) {
                auto ks = ksUniform(pooled);
                ma.sbPooledKS = ks.first;
                ma.sbPooledP = ks.second;
                auto adj = holm(pDims);
                ma.sbDims = (int)pDims.size();
                for (double q : adj) if (q < 0.01) ++ma.sbDimsRejected;
                const double mm = meanOf(perRun);
                double var = 0.0;
                for (double v : perRun) var += (v - mm) * (v - mm);
                var /= (double)(perRun.size() - 1);
                const double se = std::sqrt(var / (double)perRun.size());
                const double t = se > 0.0 ? (mm - 0.25) / se : 0.0;
                const double pT = 2.0 * normalSf(std::fabs(t));   // R >= 30 runs: normal approximation
                ma.sbCenterDist = mm;
                ma.sbCenterP = pT;
                // Effect size: relative change of the mean distance from the
                // centre (-1 = every final point at the centre, +1 = every
                // coordinate on a bound). Significance decides the flag; the
                // strength only qualifies it: with 50 runs x 30 coordinates
                // even a small pull is statistically detectable.
                ma.sbEffect = (mm - 0.25) / 0.25;
                const double ae = std::fabs(ma.sbEffect);
                const double rejFrac = ma.sbDims > 0 ? (double)ma.sbDimsRejected / (double)ma.sbDims : 0.0;
                ma.sbStrength = (ae >= 0.3 || rejFrac >= 0.5) ? "strong" : (ae >= 0.1 || rejFrac >= 0.1) ? "moderate" : "weak";
                const bool cent = (pT < 0.01);
                ma.sbFlag = (ma.sbDimsRejected > 0) || cent;
                if (!ma.sbFlag) ma.sbType = "none";
                else if (cent && t < 0.0) ma.sbType = "centre";
                else if (cent && t > 0.0) ma.sbType = "bounds";
                else ma.sbType = "other";
                // asymmetry of the bound pull (paired over runs, normal approximation)
                const double nR = (double)lowMinusHigh.size();
                const double lowShare = lowSum / nR, highShare = highSum / nR;
                double am = meanOf(lowMinusHigh), av = 0.0;
                for (double v : lowMinusHigh) av += (v - am) * (v - am);
                av /= std::max(1.0, nR - 1.0);
                const double ase = std::sqrt(av / nR);
                const double asymP = ase > 0.0 ? 2.0 * normalSf(std::fabs(am / ase)) : 1.0;
                if (ma.sbFlag && asymP < 0.01 && (ma.sbType == "bounds" || ma.sbType == "other"))
                    ma.sbType = (am > 0.0) ? "lower-bound" : "upper-bound";
                fSBS << method << "," << a.sbRuns << "," << D << "," << a.sbEvals << "," << num(ks.first, 6) << ","
                     << num(ks.second, 6) << "," << ma.sbDimsRejected << "," << num(ma.sbCenterDist, 6) << ","
                     << num(pT, 6) << "," << num(ma.sbEffect, 6) << "," << ma.sbType << ","
                     << (ma.sbFlag ? ma.sbStrength : std::string()) << "," << (ma.sbFlag ? 1 : 0) << ","
                     << num(lowShare, 6) << "," << num(highShare, 6) << "," << num(asymP, 6) << "\n";
            }
        }

        // =============== budget / bounds / consistency / reproducibility ===============
        const bool wantInt = want(a, "budget") || want(a, "bounds") || want(a, "consistency") || want(a, "repro");
        if (wantInt) {
            double maxRatio = 0.0;
            long long totalTrue = 0, totalOob = 0;
            for (const auto& ps : probSpecs) {
                const std::string& pn = ps.name;
                auto probe = makeProblem(pn);
                if (!probe) { ma.errors += "unknown problem " + pn + "; "; continue; }
                const int dim = ps.dim;
                try { probe->init(dim); } catch (...) { ma.errors += "dim " + pn + "; "; continue; }
                const int D = probe->dimension();
                const long long budget = budgetFor(a, D);
                struct Row {
                    long long trueE = 0, rep = 0, resE = 0, grads = 0, oob = 0;
                    double oobMax = 0, f = NAN, fre = NAN, logged = NAN;
                    bool fOk = true, inBox = true, traceOk = true, seedOk = true, thrOk = true, ok = true;
                    bool reproDone = false;
                };
                std::vector<Row> rows((size_t)a.runs);
                #pragma omp parallel for schedule(dynamic)
                for (int r = 0; r < a.runs; ++r) {
                    Row& row = rows[(size_t)r];
                    auto base = makeProblem(pn);
                    base->init(dim);
                    AuditProblem ap(base.get(), Vec(), budget, false);
                    RunOut ro = runMethod(method, cfg, &ap, budget, a.seedBase + (unsigned long long)r);
                    if (!ro.ok) { row.ok = false; continue; }
                    row.trueE = ap.trueEvals();
                    row.rep = ap.calls();
                    row.resE = ro.r.evals;
                    row.grads = ap.gradCalls();
                    row.oob = ap.oobEvals();
                    row.oobMax = ap.maxOob();
                    row.f = ro.r.fbest;
                    auto fresh = makeProblem(pn);
                    fresh->init(dim);
                    if ((int)ro.r.xbest.size() == D) {
                        row.fre = fresh->evaluate(ro.r.xbest);
                        for (int j = 0; j < D; ++j)
                            if (ro.r.xbest[(size_t)j] < fresh->lb()[(size_t)j] - 1e-12 ||
                                ro.r.xbest[(size_t)j] > fresh->ub()[(size_t)j] + 1e-12) row.inBox = false;
                    } else {
                        row.inBox = false;
                    }
                    row.fOk = closeRel(row.f, row.fre, 1e-9);
                    row.logged = lastLoggedBest(ro.log);
                    row.traceOk = closeRel(row.f, row.logged, 1e-9);
                }
                // reproducibility (serial, outside the parallel loop): run 0
                // again with the same seed, then with 1 vs N threads
                if (want(a, "repro")) {
                    const int rr = 0;
                    Row& row = rows[0];
                    if (row.ok) {
                        auto b1 = makeProblem(pn); b1->init(dim);
                        AuditProblem p1(b1.get(), Vec(), budget, false);
                        setOmpThreads(1);
                        RunOut s1 = runMethod(method, cfg, &p1, budget, a.seedBase + (unsigned long long)rr, 1);
                        auto b2 = makeProblem(pn); b2->init(dim);
                        AuditProblem p2(b2.get(), Vec(), budget, false);
                        RunOut s2 = runMethod(method, cfg, &p2, budget, a.seedBase + (unsigned long long)rr, 1);
                        setOmpThreads(a.threads);
                        auto b3 = makeProblem(pn); b3->init(dim);
                        AuditProblem p3(b3.get(), Vec(), budget, false);
                        RunOut s3 = runMethod(method, cfg, &p3, budget, a.seedBase + (unsigned long long)rr, a.threads);
                        setOmpThreads(savedThreads);
                        row.seedOk = s1.ok && s2.ok && sameDouble(s1.r.fbest, s2.r.fbest) && p1.trueEvals() == p2.trueEvals();
                        row.thrOk = s1.ok && s3.ok && sameDouble(s1.r.fbest, s3.r.fbest) && p1.trueEvals() == p3.trueEvals();
                        row.reproDone = true;
                    }
                }
                for (int r = 0; r < a.runs; ++r) {
                    const Row& row = rows[(size_t)r];
                    if (!row.ok) { ma.errors += "run failed " + pn + "; "; continue; }
                    const double ratio = (double)row.trueE / (double)budget;
                    maxRatio = std::max(maxRatio, ratio);
                    ma.hiddenEvals += std::max(0LL, row.trueE - std::min(row.rep, row.resE));
                    ma.gradCalls += row.grads;
                    totalTrue += row.trueE;
                    totalOob += row.oob;
                    ma.oobMaxExcess = std::max(ma.oobMaxExcess, row.oobMax);
                    if (!row.fOk) ++ma.consistencyFails;
                    if (!row.traceOk) ++ma.traceMismatches;
                    if (!row.inBox) ++ma.outOfBoxResults;
                    ++ma.integrityRuns;
                    if (row.reproDone) {
                        ++ma.reproRuns;
                        if (!row.seedOk) ++ma.reproSeedFails;
                        if (!row.thrOk) ++ma.reproThreadFails;
                    }
                    fInt << method << "," << pn << "," << dim << "," << r << "," << budget << "," << row.trueE << ","
                         << row.rep << "," << row.resE << "," << row.grads << "," << num(ratio, 6) << ","
                         << std::max(0LL, row.trueE - std::min(row.rep, row.resE)) << "," << row.oob << "," << num(row.oobMax, 6) << ","
                         << num(row.f, 15) << "," << num(row.fre, 15) << "," << (row.fOk ? 1 : 0) << ","
                         << (row.inBox ? 1 : 0) << "," << num(row.logged, 15) << "," << (row.traceOk ? 1 : 0) << ","
                         << (row.reproDone ? (row.seedOk ? "1" : "0") : "") << ","
                         << (row.reproDone ? (row.thrOk ? "1" : "0") : "") << "\n";
                }
            }
            ma.budgetMaxRatio = maxRatio;
            ma.oobFraction = totalTrue > 0 ? (double)totalOob / (double)totalTrue : 0.0;
        }

        // =============== behaviour fingerprint ===============
        if (want(a, "behaviour") && !probSpecs.empty()) {
            std::vector<double> fp((size_t)kWindows * kFeatures, 0.0);
            int nfp = 0;
            for (const auto& ps : probSpecs) {
                const std::string& pn = ps.name;
                auto probe = makeProblem(pn);
                if (!probe) continue;
                const int dim = ps.dim;
                try { probe->init(dim); } catch (...) { continue; }
                const int D = probe->dimension();
                const long long budget = budgetFor(a, D);
                std::vector<std::vector<double>> feats((size_t)a.behaviourRuns);
                #pragma omp parallel for schedule(dynamic)
                for (int r = 0; r < a.behaviourRuns; ++r) {
                    auto base = makeProblem(pn);
                    base->init(dim);
                    AuditProblem ap(base.get(), Vec(), budget, true);
                    RunOut ro = runMethod(method, cfg, &ap, budget, a.seedBase + 90000ULL + (unsigned long long)r);
                    if (!ro.ok) continue;
                    std::vector<double> v((size_t)kWindows * kFeatures, 0.0);
                    const auto& acc = ap.behaviour();
                    for (int w = 0; w < kWindows; ++w) {
                        const BehaviourAcc& b = acc[(size_t)w];
                        double div = 0.0, step = 0.0, db = 0.0, imp = 0.0, nb = 0.0;
                        if (b.n > 0) {
                            double var = 0.0;
                            for (int j = 0; j < D; ++j) {
                                const double m = b.sum[(size_t)j] / (double)b.n;
                                var += std::max(0.0, b.sumsq[(size_t)j] / (double)b.n - m * m);
                            }
                            div = std::sqrt(var / (double)D);
                            step = b.stepSum / (double)b.n;
                            db = b.distBestSum / (double)b.n;
                            imp = (double)b.improvements / (double)b.n;
                            nb = (double)b.nearBound / (double)b.n;
                        }
                        v[(size_t)(w * kFeatures + 0)] = div;
                        v[(size_t)(w * kFeatures + 1)] = step;
                        v[(size_t)(w * kFeatures + 2)] = db;
                        v[(size_t)(w * kFeatures + 3)] = imp;
                        v[(size_t)(w * kFeatures + 4)] = nb;
                    }
                    feats[(size_t)r] = v;
                }
                for (int r = 0; r < a.behaviourRuns; ++r) {
                    const auto& v = feats[(size_t)r];
                    if (v.empty()) continue;
                    for (int w = 0; w < kWindows; ++w) {
                        fBeh << method << "," << pn << "," << dim << "," << r << "," << (w + 1);
                        for (int f = 0; f < kFeatures; ++f) fBeh << "," << num(v[(size_t)(w * kFeatures + f)], 8);
                        fBeh << "\n";
                    }
                    for (size_t k = 0; k < v.size(); ++k) fp[k] += v[k];
                    ++nfp;
                }
            }
            if (nfp > 0) {
                for (auto& x : fp) x /= (double)nfp;
                ma.fingerprint = fp;
                ma.behaviourRuns = nfp;
            }
        }

        fCenter.flush(); fCenterS.flush(); fSB.flush(); fSBS.flush(); fInt.flush(); fBeh.flush();
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - tM).count();
        std::printf(" done (%.1f s)\n", secs);
        std::fflush(stdout);
        audits.push_back(std::move(ma));
    }

    // ---- behaviour: distance matrix + average-linkage clustering ----
    std::vector<int> withFp;
    for (size_t i = 0; i < audits.size(); ++i) if (!audits[i].fingerprint.empty()) withFp.push_back((int)i);
    std::map<int, int> nearestOf;
    std::map<int, double> nearestDist;
    if (withFp.size() >= 2) {
        const size_t F = audits[(size_t)withFp[0]].fingerprint.size();
        const size_t n = withFp.size();
        std::vector<double> mu(F, 0.0), sd(F, 0.0);
        for (int i : withFp) for (size_t k = 0; k < F; ++k) mu[k] += audits[(size_t)i].fingerprint[k];
        for (auto& m : mu) m /= (double)n;
        for (int i : withFp) for (size_t k = 0; k < F; ++k) {
            const double d = audits[(size_t)i].fingerprint[k] - mu[k];
            sd[k] += d * d;
        }
        for (auto& s : sd) s = std::sqrt(s / (double)n);
        std::vector<std::vector<double>> Dm(n, std::vector<double>(n, 0.0));
        for (size_t x = 0; x < n; ++x)
            for (size_t y = x + 1; y < n; ++y) {
                double d = 0.0;
                for (size_t k = 0; k < F; ++k) {
                    if (!(sd[k] > 1e-12)) continue;
                    const double t = (audits[(size_t)withFp[x]].fingerprint[k] - audits[(size_t)withFp[y]].fingerprint[k]) / sd[k];
                    d += t * t;
                }
                Dm[x][y] = Dm[y][x] = std::sqrt(d / (double)F);
            }
        std::ofstream fD(a.outPrefix + "_behaviour_distance.csv");
        fD << "method";
        for (int i : withFp) fD << "," << audits[(size_t)i].method;
        fD << "\n";
        for (size_t x = 0; x < n; ++x) {
            fD << audits[(size_t)withFp[x]].method;
            for (size_t y = 0; y < n; ++y) fD << "," << num(Dm[x][y], 6);
            fD << "\n";
            double best = std::numeric_limits<double>::infinity();
            int bi = -1;
            for (size_t y = 0; y < n; ++y) if (y != x && Dm[x][y] < best) { best = Dm[x][y]; bi = withFp[y]; }
            nearestOf[withFp[x]] = bi;
            nearestDist[withFp[x]] = best;
        }
        // average-linkage agglomerative clustering; writes the merge order
        std::vector<std::vector<int>> clusters;
        for (size_t x = 0; x < n; ++x) clusters.push_back({(int)x});
        std::vector<std::string> names;
        for (size_t x = 0; x < n; ++x) names.push_back(audits[(size_t)withFp[x]].method);
        std::ofstream fC(a.outPrefix + "_behaviour_clusters.csv");
        fC << "step,cluster_a,cluster_b,distance,size\n";
        std::vector<std::string> label = names;
        int step = 0;
        while (clusters.size() > 1) {
            double best = std::numeric_limits<double>::infinity();
            size_t bi = 0, bj = 1;
            for (size_t i = 0; i < clusters.size(); ++i)
                for (size_t j = i + 1; j < clusters.size(); ++j) {
                    double s = 0.0;
                    for (int u : clusters[i]) for (int v : clusters[j]) s += Dm[(size_t)u][(size_t)v];
                    s /= (double)(clusters[i].size() * clusters[j].size());
                    if (s < best) { best = s; bi = i; bj = j; }
                }
            fC << ++step << ",\"" << label[bi] << "\",\"" << label[bj] << "\"," << num(best, 6) << ","
               << (clusters[bi].size() + clusters[bj].size()) << "\n";
            clusters[bi].insert(clusters[bi].end(), clusters[bj].begin(), clusters[bj].end());
            label[bi] = "(" + label[bi] + " " + label[bj] + ")";
            clusters.erase(clusters.begin() + (long)bj);
            label.erase(label.begin() + (long)bj);
        }
        fC << "newick,\"" << label[0] << ";\",,,\n";
    }

    // ---- summary ----
    std::ofstream fS(a.outPrefix + "_audit_report.csv");
    fS << "method,flags,center_bias_index,center_problems_flagged,center_problems,center_bias,"
          "center_type,center_flagged_box_moved,center_flagged_both_moved,centre_point_evals,"
          "sb_pooled_ks,sb_pooled_p,sb_dims_rejected,sb_dims,sb_mean_abs_dev,sb_centre_distance_p,sb_effect,sb_type,sb_strength,structural_bias,"
          "budget_max_ratio,budget_violation,hidden_evals,gradient_calls,oob_fraction,oob_max_excess,out_of_box_evals,"
          "consistency_fails,trace_mismatches,out_of_box_results,integrity_runs,result_inconsistent,"
          "repro_runs,repro_same_seed_fails,repro_thread_fails,not_reproducible,"
          "nearest_behaviour,nearest_distance,errors\n";
    // A column is filled only when its own check ran: an empty cell means
    // "not checked", never "checked and passed".
    const bool wB = want(a, "budget"), wO = want(a, "bounds"), wC = want(a, "consistency"), wR = want(a, "repro");
    auto ifs = [](bool on, const std::string& v) { return on ? v : std::string(); };
    auto i2s = [](long long v) { return std::to_string(v); };
    for (size_t i = 0; i < audits.size(); ++i) {
        const auto& m = audits[i];
        const bool ranC = m.centerProblems > 0;
        const bool ranS = !m.sbType.empty();
        const bool ranI = m.integrityRuns > 0;
        const bool ranB = ranI && wB, ranO = ranI && wO, ranK = ranI && wC, ranR = m.reproRuns > 0 && wR;
        const bool cb = ranC && m.centerFlagged > 0;
        const bool bv = ranB && std::isfinite(m.budgetMaxRatio) && m.budgetMaxRatio > 1.0;
        const bool hid = ranB && m.hiddenEvals > 0;
        const bool oob = ranO && std::isfinite(m.oobFraction) && m.oobFraction > 0.0;
        const bool inc = ranK && (m.consistencyFails + m.traceMismatches + m.outOfBoxResults) > 0;
        const bool nr = ranR && (m.reproSeedFails + m.reproThreadFails) > 0;
        std::vector<std::string> flags;
        if (cb) flags.push_back(m.centerType.empty() ? std::string("centre-bias") : "centre-bias(" + m.centerType + ")");
        if (ranS && m.sbFlag) flags.push_back("structural-bias(" + m.sbType + "," + m.sbStrength + ")");
        if (bv) flags.push_back("budget");
        if (hid) flags.push_back("hidden-evaluations");
        if (oob) flags.push_back("out-of-box");
        if (inc) flags.push_back("inconsistent-result");
        if (nr) flags.push_back("not-reproducible");
        std::string fl;
        for (size_t k = 0; k < flags.size(); ++k) fl += (k ? ";" : "") + flags[k];
        std::string nb;
        double nd = std::numeric_limits<double>::quiet_NaN();
        auto it = nearestOf.find((int)i);
        if (it != nearestOf.end() && it->second >= 0) { nb = audits[(size_t)it->second].method; nd = nearestDist[(int)i]; }
        fS << m.method << ",\"" << fl << "\","
           << ifs(ranC, num(m.centerIndex, 6)) << "," << ifs(ranC, i2s(m.centerFlagged)) << "," << ifs(ranC, i2s(m.centerProblems)) << ","
           << ifs(ranC, cb ? "1" : "0") << ","
           << m.centerType << "," << ifs(ranC && m.centerArms, i2s(m.centerBoxFlagged)) << ","
           << ifs(ranC && m.centerArms, i2s(m.centerBothFlagged)) << "," << ifs(ranC, i2s(m.centrePointEvals)) << ","
           << ifs(ranS, num(m.sbPooledKS, 6)) << "," << ifs(ranS, num(m.sbPooledP, 6)) << ","
           << ifs(ranS, i2s(m.sbDimsRejected)) << "," << ifs(ranS, i2s(m.sbDims)) << ","
           << ifs(ranS, num(m.sbCenterDist, 6)) << "," << ifs(ranS, num(m.sbCenterP, 6)) << "," << ifs(ranS, num(m.sbEffect, 6)) << ","
           << m.sbType << "," << (ranS && m.sbFlag ? m.sbStrength : std::string()) << "," << ifs(ranS, m.sbFlag ? "1" : "0") << ","
           << ifs(ranB, num(m.budgetMaxRatio, 6)) << "," << ifs(ranB, bv ? "1" : "0") << ","
           << ifs(ranB, i2s(m.hiddenEvals)) << "," << ifs(ranB, i2s(m.gradCalls)) << ","
           << ifs(ranO, num(m.oobFraction, 6)) << "," << ifs(ranO, num(m.oobMaxExcess, 6)) << "," << ifs(ranO, oob ? "1" : "0") << ","
           << ifs(ranK, i2s(m.consistencyFails)) << "," << ifs(ranK, i2s(m.traceMismatches)) << "," << ifs(ranK, i2s(m.outOfBoxResults)) << ","
           << ifs(ranI, i2s(m.integrityRuns)) << "," << ifs(ranK, inc ? "1" : "0") << ","
           << ifs(ranR, i2s(m.reproRuns)) << "," << ifs(ranR, i2s(m.reproSeedFails)) << "," << ifs(ranR, i2s(m.reproThreadFails)) << ","
           << ifs(ranR, nr ? "1" : "0") << ","
           << nb << "," << num(nd, 6) << ",\"" << m.errors << "\"\n";
    }
    fS.flush();

    const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
    std::printf("[audit] finished in %.1f s. Written: %s_audit_report.csv (+ _center_bias, _structural_bias, "
                "_integrity, _behaviour, _behaviour_distance, _behaviour_clusters)\n", total, a.outPrefix.c_str());
    // short console table
    std::printf("\n%-12s %-22s %-22s %-8s %-8s %-6s %-6s %-6s\n", "method", "centre", "structural", "budget",
                "hidden", "oob", "result", "repro");
    for (const auto& m : audits) {
        std::printf("%-12s %-22s %-22s %-8s %-8s %-6s %-6s %-6s\n", m.method.c_str(),
                    m.centerProblems ? (m.centerFlagged ? ("BIAS " + std::to_string(m.centerFlagged) + "/" + std::to_string(m.centerProblems)
                                                           + (m.centerType.empty() ? "" : " " + m.centerType)).c_str() : "ok") : "-",
                    m.sbType.empty() ? "-" : (m.sbFlag ? (m.sbStrength + " (" + m.sbType + ")").c_str() : "ok"),
                    (m.integrityRuns && wB) ? (m.budgetMaxRatio > 1.0 ? "OVER" : "ok") : "-",
                    (m.integrityRuns && wB) ? (m.hiddenEvals > 0 ? "YES" : "ok") : "-",
                    (m.integrityRuns && wO) ? (m.oobFraction > 0 ? "YES" : "ok") : "-",
                    (m.integrityRuns && wC) ? ((m.consistencyFails + m.traceMismatches + m.outOfBoxResults) ? "BAD" : "ok") : "-",
                    m.reproRuns ? ((m.reproSeedFails + m.reproThreadFails) ? "NO" : "ok") : "-");
    }
    return 0;
}

} // namespace optimsolution
