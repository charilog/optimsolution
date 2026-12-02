// =====================================================================
// Mode "--novelty": behavioural NOVELTY / EQUIVALENCE testing of methods.
//
// QUESTION
// --------
// Is a (new, often metaphor-based) method really a new search procedure,
// or does it behave like an established one -- a "re-skinned" PSO, DE,
// GA, CMA-ES, simulated annealing or plain random search? (Sorensen, ITOR
// 2015; Camacho-Villalon, Dorigo & Stutzle, ITOR 2023; Kudela, Nat. Mach.
// Intell. 2022.) The literature argues this case by case, by reading the
// update equations. This mode answers it EMPIRICALLY and STATISTICALLY, on
// black-box runs, with a test that can conclude three things -- distinct,
// equivalent, or "not enough evidence" -- instead of only "significantly
// different or not".
//
// WHAT IS MEASURED
// ----------------
// Every method (candidates, references, and the null-control twins of the
// references) runs `runs` times on every problem, each (method, problem,
// run) with its OWN independent seed stream, so that runs of different
// methods and runs on different problems are independent samples (see
// seedOf()). Every evaluation goes through a wrapper (black
// box: no access to the method's internals) that records, in 10 windows of
// the evaluation budget, a behavioural fingerprint of the stream of points:
//   diversity         sqrt(mean per-coordinate variance) of the points (unit box)
//   dist_to_best      distance of a point to the best-so-far point / sqrt(D)
//   improvement_rate  share of evaluations that improve the best-so-far value
//   near_bound        share of points with a coordinate within 1% of a bound
//   dist_to_centre    RMS distance from the box centre (1 = uniform sampling)
//   best_coord_share  share of coordinates copied EXACTLY from the best point
//                     (crossover/attraction-to-elite signature)
//   move_dim          participation ratio of x - best (1 = isotropic move,
//                     1/D = one-coordinate move): coordinate-wise vs rotation-
//                     invariant variation operators
//   step              distance to the previously evaluated point (OPTIONAL,
//                     not in the default set: it depends on the order in which
//                     a method happens to evaluate the members of a population,
//                     an implementation detail, not a search property)
// Except through the best-so-far ordering the fingerprint does not use f,
// so it is invariant to every monotone transformation of the objective.
// PERFORMANCE is measured separately, on the best value the method actually
// EVALUATED within the budget (counted by the wrapper, not the value it
// reports), as the error to the known optimum.
//
// HOW IT IS TESTED (include/novelty_stats.h)
// ------------------------------------------
// For a pair of methods (A, B) and a problem, the runs of both are pooled and
// a balanced k-nearest-neighbour two-sample statistic is computed: for each
// run, the share of its k nearest runs (z-scored fingerprint) that belong to
// the same method. S = mean share; separation = 2S - 1 (0 = the two methods
// produce indistinguishable runs, 1 = every run can be told apart). E[S] is
// exactly 1/2 under H0 for every n and k.
//   * distinct   : permutation test (Holm over the problems + the pooled test)
//   * equivalent : not distinct AND the bootstrap upper bound of the pooled
//                  separation (mean over problems) is below the margin
//                  (TOST logic: equivalence must be SHOWN, not assumed from a
//                  non-significant difference); the bound is the larger of
//                  the percentile and the basic bootstrap bound, and
//                  equivalence is never claimed with fewer than 10 runs per
//                  method (see separationUpperBound() for the simulation)
//   * inconclusive otherwise (typically: too few runs for the margin).
// The bootstrap level is Bonferroni-corrected over the number of references
// (a candidate is declared equivalent to "one of m references"), so the
// family-wise rate of false equivalence claims per candidate is <= alpha.
// Performance: Brunner-Munzel test on the final errors (Holm over problems)
// and its TOST for 0.5 - delta < A < 0.5 + delta, with A the probability that
// A's error is lower than B's (Vargha-Delaney); equivalence requires every
// problem (intersection-union test).
//
// HOW DIFFERENT (graded, descriptive)
// -----------------------------------
// The k-NN separation is the right TEST but it saturates: real methods are
// usually told apart in every run (separation ~1), whatever their distance.
// To RANK distinct methods (nearest reference, distance matrix, clustering)
// the energy coefficient H (Szekely & Rizzo 2013) is used, on a scale common
// to every pair (column mean / SD over the runs of all references and
// candidates on that problem): 0 = same distribution, -> 1 as the run sets
// move apart, and it keeps growing after the k-NN separation has reached 1.
// The same H computed with one feature at a time (its 10 windows) gives the
// feature profile of a pair: WHAT makes a method different from its nearest
// reference (column main_differences of the report).
//
// OUTPUT (--out-prefix p)
// -----------------------
//   p_report.csv             one row per candidate: verdict, nearest reference (by H), H,
//                            separation + upper bound, performance vs nearest, main differences
//   p_pairs.csv              one row per pair x problem + one "pooled" row per pair: tests and H
//   p_feature_profile.csv    H of every feature alone, per pair x problem (+ pooled)
//   p_runs.csv               one row per run: seed, evaluations, best value, error, anytime error
//   p_fingerprints.csv       the fingerprint of every run (all 8 features x 10 windows)
//   with all_pairs = 1 also:
//   p_separation_matrix.csv  pooled k-NN separation of every pair of methods
//   p_distance_matrix.csv    pooled energy H of every pair of methods
//   p_clusters.csv           average-linkage clustering on H (merge steps + Newick tree)
//   p_classes.csv            connected components of the "behaviour-equivalent" graph
//
// CONTROLS
// --------
// null_control = 1: every reference R is also run as "R~null", the same
// method with a different seed stream. (R~null, R) pairs must not come out
// "distinct" more often than alpha: this checks the calibration of the whole
// pipeline on the REAL methods, not only on simulated data. The rate is
// printed at the end and the rows are in <prefix>_pairs.csv.
//
// VERDICT PER CANDIDATE (<prefix>_report.csv)
// -------------------------------------------
//   duplicate:<R>               behaviour AND performance equivalent to R
//   behaviour-equivalent:<R>    behaviour equivalent to R, performance not shown equivalent
//   distinct                    behaviour distinct from EVERY reference
//   inconclusive                none of the above (nearest reference reported)
// "distinct" means "not a re-run of any reference under this fingerprint", not
// "a valuable contribution"; "equivalent" means "no k-NN test on this
// fingerprint can tell the runs apart beyond the margin", not "identical code".
//
// WHAT TO KEEP FIXED
// ------------------
// Methods run with their own [section] of optimsolution.cfg (as configured).
// --population N gives every method the same population size, which removes
// the most obvious confounder of a behavioural comparison. Methods are run
// single-threaded (their own island threads off) so that the order of the
// evaluations -- and therefore the fingerprint -- is reproducible; the
// independent runs are parallelized instead.
//
// Usage:
//   optimsolution --novelty --methods m1,m2,... [--references rs,de,pso,ga,cmaes,sa]
//        [--problems cec2017f1,cec2017f5,cec2017f10,cec2017f13] [--dim 10]
//        [--evals-per-dim 1000 | --global-budget] [--runs 30] [--population N]
//        [--k 5] [--permutations 999] [--bootstrap 2999] [--alpha 0.05]
//        [--separation-margin 0.2] [--performance-margin 0.14]
//        [--features default|all|name,name,...] [--null-control 1|0] [--all-pairs 1|0]
//        [--threads N] [--seed-base N] [--out-prefix novelty] [--config path]
//   A problem may carry its own dimension: name:D. "rs" (uniform random
//   search) is built into this mode as a reference.
// Defaults come from the [novelty] section of optimsolution.cfg.
// =====================================================================
#include "problem.h"
#include "optimizer.h"
#include "factory.h"
#include "config.h"
#include "options.h"
#include "fixed_dims.h"
#include "allowed_dims.h"
#include "stats.h"
#include "novelty_stats.h"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

using novelty::fnv1a;
using novelty::splitmix64;

const double kNaN = std::numeric_limits<double>::quiet_NaN();
const double kInf = std::numeric_limits<double>::infinity();

// ---------------------------------------------------------------------
// small helpers (same conventions as src/mode_audit.cpp)
// ---------------------------------------------------------------------
std::string lowerStr(std::string s) {
    for (auto& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

std::string trimStr(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return std::string();
    const size_t b = s.find_last_not_of(" \t\r\n");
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

// Number for the CSV files: empty cell for NaN ("not computed").
std::string num(double v, int prec = 10) {
    if (std::isnan(v)) return std::string();
    std::ostringstream s;
    s << std::setprecision(prec) << v;
    return s.str();
}

double meanOf(const std::vector<double>& v) {
    if (v.empty()) return kNaN;
    double s = 0.0;
    for (double x : v) s += x;
    return s / (double)v.size();
}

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

struct ProbSpec { std::string name; int dim; };

std::vector<ProbSpec> parseSpecs(const std::vector<std::string>& entries, int defDim) {
    std::vector<ProbSpec> out;
    for (const auto& e : entries) {
        const size_t c = e.find(':');
        std::string name = trimStr(c == std::string::npos ? e : e.substr(0, c));
        int d = defDim;
        if (c != std::string::npos) {
            const int v = std::atoi(e.substr(c + 1).c_str());
            if (v > 0) d = v;
        }
        if (name.empty()) continue;
        const ProbSpec ps{lowerStr(name), dimFor(lowerStr(name), d)};
        bool dup = false;
        for (const auto& o : out) if (o.name == ps.name && o.dim == ps.dim) dup = true;
        if (!dup) out.push_back(ps);
    }
    return out;
}

// "<m>_ti" / "<m>_cr" ablation variants run with their original's section.
std::string ablationBaseName(const std::string& m) {
    for (const char* suf : {"_ti", "_cr"}) {
        const size_t n = std::strlen(suf);
        if (m.size() > n && m.compare(m.size() - n, n, suf) == 0) return m.substr(0, m.size() - n);
    }
    return m;
}

// Null-control twin: "<m>~null" runs method m with another seed stream.
const std::string kNullSuffix = "~null";
bool isNullTwin(const std::string& m) {
    return m.size() > kNullSuffix.size() && m.compare(m.size() - kNullSuffix.size(), kNullSuffix.size(), kNullSuffix) == 0;
}
std::string algorithmOf(const std::string& m) {
    return isNullTwin(m) ? m.substr(0, m.size() - kNullSuffix.size()) : m;
}

// ---------------------------------------------------------------------
// Built-in reference: uniform random search. The "zero" of search behaviour:
// a method indistinguishable from it does not search.
// ---------------------------------------------------------------------
class RandomSearchReference : public Optimizer {
public:
    std::string methodShortName() const override { return "rs"; }
    std::string methodFullName() const override { return "Uniform random search (novelty reference)"; }
protected:
    void init() override {
        best_f_ = kInf;
        best_x_.clear();
    }
    void one_iteration() override {
        const int D = prob_->dimension();
        const Vec& lb = prob_->lb();
        const Vec& ub = prob_->ub();
        std::uniform_real_distribution<double> U(0.0, 1.0);
        std::vector<double> fx;
        for (int b = 0; b < 100 && prob_->calls() < max_evals_; ++b) {
            Vec x((size_t)D);
            for (int j = 0; j < D; ++j) x[(size_t)j] = lb[(size_t)j] + U(rng_) * (ub[(size_t)j] - lb[(size_t)j]);
            const double f = prob_->evaluate(x);
            fx.push_back(f);
            if (f < best_f_) { best_f_ = f; best_x_ = x; }
        }
        updateStop(fx);
        printBest();
    }
};

// Method factory; a test program can install its own (synthetic methods with
// known relations), see setNoveltyMethodFactoryForTesting() below.
using NoveltyMethodFactory = std::unique_ptr<Optimizer> (*)(const std::string&);
NoveltyMethodFactory g_noveltyFactory = nullptr;

std::unique_ptr<Optimizer> newMethod(const std::string& nameWithTwin) {
    const std::string name = algorithmOf(nameWithTwin);
    if (g_noveltyFactory) {
        auto m = g_noveltyFactory(name);
        if (m) return m;
    }
    if (name == "rs") return std::make_unique<RandomSearchReference>();
    return makeMethod(name);
}

// ---------------------------------------------------------------------
// Behavioural fingerprint
// ---------------------------------------------------------------------
constexpr int kWindows = 10;
enum Feature { F_DIVERSITY = 0, F_DIST_BEST, F_IMPROVE, F_NEAR_BOUND, F_DIST_CENTRE, F_BEST_COPY, F_MOVE_DIM, F_STEP, kNumFeatures };
const char* const kFeatureName[kNumFeatures] = {"diversity", "dist_to_best", "improvement_rate", "near_bound",
                                                 "dist_to_centre", "best_coord_share", "move_dim", "step"};

struct WindowAcc {
    long long n = 0;
    std::vector<double> sum, sumsq;            // per coordinate, unit box (diversity)
    double distBest = 0.0;   long long nBest = 0;      // dist_to_best, best_coord_share (need a best point)
    double bestCopy = 0.0;
    long long improvements = 0, nImprovable = 0;
    long long nearBound = 0;
    double distCentre = 0.0;
    double moveDim = 0.0;    long long nMove = 0;      // only when x != best
    double step = 0.0;       long long nStep = 0;
    double bestEnd = kNaN;                     // best f (within budget) at the end of the window
    bool   hasBestEnd = false;
};

class NoveltyProblem : public Problem {
public:
    NoveltyProblem(Problem* base, long long budget) : base_(base), budget_(budget) {
        dim_ = base->dimension();
        lb_ = base->lb();
        ub_ = base->ub();
        setName(base->name());
        acc_.resize(kWindows);
        for (auto& a : acc_) { a.sum.assign((size_t)dim_, 0.0); a.sumsq.assign((size_t)dim_, 0.0); }
    }
    int  dimension() const override { return dim_; }
    void init(int) override {}

    double evaluate_core(const Vec& x) override {
        std::lock_guard<std::mutex> lk(mu_);
        const double f = base_->evaluate(x);
        observe(x, f);
        return f;
    }

    long long trueEvals() const { return trueEvals_; }
    double bestWithinBudget() const { return bestInBudget_; }
    const std::vector<WindowAcc>& windows() const { return acc_; }

private:
    void observe(const Vec& x, double f) {
        const long long k = trueEvals_++;
        int w = (int)(budget_ > 0 ? (k * kWindows) / budget_ : 0);
        if (w >= kWindows) w = kWindows - 1;
        if (w < 0) w = 0;
        WindowAcc& a = acc_[(size_t)w];
        const int D = dim_;
        u_.resize((size_t)D);
        bool near = false;
        double c2 = 0.0;
        for (int j = 0; j < D; ++j) {
            const double r = ub_[(size_t)j] - lb_[(size_t)j];
            double u = (r > 0.0) ? (x[(size_t)j] - lb_[(size_t)j]) / r : 0.5;
            if (!std::isfinite(u)) u = 0.5;
            u = std::min(1.0, std::max(0.0, u));
            u_[(size_t)j] = u;
            a.sum[(size_t)j] += u;
            a.sumsq[(size_t)j] += u * u;
            if (u < 0.01 || u > 0.99) near = true;
            c2 += (u - 0.5) * (u - 0.5);
        }
        const double sD = std::sqrt((double)D);
        a.distCentre += std::sqrt(c2 / (double)D) * std::sqrt(12.0);
        if (near) ++a.nearBound;
        if (!prevU_.empty()) {
            double d = 0.0;
            for (int j = 0; j < D; ++j) d += (u_[(size_t)j] - prevU_[(size_t)j]) * (u_[(size_t)j] - prevU_[(size_t)j]);
            a.step += std::sqrt(d) / sD;
            ++a.nStep;
        }
        if (!bestU_.empty()) {
            double s2 = 0.0, s4 = 0.0;
            int copies = 0;
            for (int j = 0; j < D; ++j) {
                const double d = u_[(size_t)j] - bestU_[(size_t)j];
                s2 += d * d;
                s4 += d * d * d * d;
                if (x[(size_t)j] == bestX_[(size_t)j]) ++copies;
            }
            a.distBest += std::sqrt(s2) / sD;
            a.bestCopy += (double)copies / (double)D;
            ++a.nBest;
            if (s2 > 0.0 && s4 > 0.0) {
                a.moveDim += (s2 * s2) / (s4 * (double)D);
                ++a.nMove;
            }
            ++a.nImprovable;
            if (f < bestF_) ++a.improvements;   // NaN compares false: never an improvement
        }
        // best-so-far point: the first non-NaN point starts it (even +inf),
        // then every strictly better value replaces it
        if (!std::isnan(f) && (bestU_.empty() || f < bestF_)) {
            bestF_ = f;
            bestU_ = u_;
            bestX_ = x;
        }
        if (k < budget_ && !std::isnan(f) && f < bestInBudget_) bestInBudget_ = f;
        a.bestEnd = bestInBudget_;
        a.hasBestEnd = true;
        ++a.n;
        prevU_ = u_;
    }

    Problem* base_;
    long long budget_;
    std::mutex mu_;
    long long trueEvals_ = 0;
    double bestF_ = kInf, bestInBudget_ = kInf;
    Vec u_, prevU_, bestU_, bestX_;
    std::vector<WindowAcc> acc_;
};

// Per-window feature values of one run (kWindows x kNumFeatures, row-major
// by window). A feature without any sample in a window (empty window after
// an early stop, or no point different from the best) takes the value of the
// previous window that has one (the next one for leading gaps; 0 if none).
std::vector<double> fingerprintOf(const std::vector<WindowAcc>& acc, int D) {
    std::vector<double> v((size_t)kWindows * kNumFeatures, kNaN);
    for (int w = 0; w < kWindows; ++w) {
        const WindowAcc& a = acc[(size_t)w];
        double* r = &v[(size_t)w * kNumFeatures];
        if (a.n > 0) {
            double var = 0.0;
            for (int j = 0; j < D; ++j) {
                const double m = a.sum[(size_t)j] / (double)a.n;
                var += std::max(0.0, a.sumsq[(size_t)j] / (double)a.n - m * m);
            }
            r[F_DIVERSITY] = std::sqrt(var / (double)D);
            r[F_NEAR_BOUND] = (double)a.nearBound / (double)a.n;
            r[F_DIST_CENTRE] = a.distCentre / (double)a.n;
        }
        if (a.nBest > 0) {
            r[F_DIST_BEST] = a.distBest / (double)a.nBest;
            r[F_BEST_COPY] = a.bestCopy / (double)a.nBest;
        }
        if (a.nImprovable > 0) r[F_IMPROVE] = (double)a.improvements / (double)a.nImprovable;
        if (a.nMove > 0) r[F_MOVE_DIM] = a.moveDim / (double)a.nMove;
        if (a.nStep > 0) r[F_STEP] = a.step / (double)a.nStep;
    }
    for (int f = 0; f < kNumFeatures; ++f) {
        double last = kNaN;
        for (int w = 0; w < kWindows; ++w) {
            double& x = v[(size_t)w * kNumFeatures + f];
            if (std::isnan(x)) x = last; else last = x;
        }
        double next = kNaN;
        for (int w = kWindows - 1; w >= 0; --w) {
            double& x = v[(size_t)w * kNumFeatures + f];
            if (std::isnan(x)) x = next; else next = x;
        }
        for (int w = 0; w < kWindows; ++w) {
            double& x = v[(size_t)w * kNumFeatures + f];
            if (std::isnan(x)) x = 0.0;
        }
    }
    return v;
}

// ---------------------------------------------------------------------
// settings
// ---------------------------------------------------------------------
struct NoveltyArgs {
    std::vector<std::string> methods;      // candidates
    std::vector<std::string> references = {"rs", "de", "pso", "ga", "cmaes", "sa"};
    std::vector<std::string> problems = {"cec2017f1", "cec2017f5", "cec2017f10", "cec2017f13"};
    int dim = 10;
    long long evalsPerDim = 1000;
    bool useGlobalBudget = false;
    long long globalMaxEvals = 0, globalPerDim = 0;
    int runs = 30;
    int population = 0;                    // 0 = as configured
    int k = 5;
    int permutations = 999;
    int bootstrap = 2999;
    double alpha = 0.05;
    double sepMargin = 0.2;
    double perfMargin = 0.14;
    std::vector<int> features;             // selected Feature indices
    bool nullControl = true;
    bool allPairs = true;
    int threads = 0;
    unsigned long long seedBase = 0;
    std::string outPrefix = "novelty";
    std::string cfgFile;
};

std::vector<int> defaultFeatures() {
    return {F_DIVERSITY, F_DIST_BEST, F_IMPROVE, F_NEAR_BOUND, F_DIST_CENTRE, F_BEST_COPY, F_MOVE_DIM};
}

// "default", "all", or a list of feature names. Returns false on an unknown name.
bool parseFeatures(const std::string& s, std::vector<int>& out) {
    const std::string t = lowerStr(trimStr(s));
    out.clear();
    if (t.empty() || t == "default") { out = defaultFeatures(); return true; }
    if (t == "all") { for (int f = 0; f < kNumFeatures; ++f) out.push_back(f); return true; }
    for (const auto& n : splitList(t)) {
        int found = -1;
        for (int f = 0; f < kNumFeatures; ++f) if (n == kFeatureName[f]) found = f;
        if (found < 0) { std::fprintf(stderr, "[novelty] unknown feature '%s'\n", n.c_str()); return false; }
        if (std::find(out.begin(), out.end(), found) == out.end()) out.push_back(found);
    }
    std::sort(out.begin(), out.end());
    return !out.empty();
}

long long budgetFor(const NoveltyArgs& a, int D) {
    if (a.useGlobalBudget) {
        if (a.globalPerDim > 0) return a.globalPerDim * (long long)D;
        if (a.globalMaxEvals > 0) return a.globalMaxEvals;
    }
    return a.evalsPerDim * (long long)D;
}

void usage() {
    std::printf(
        "Usage:\n"
        "  optimsolution --novelty --methods m1,m2,... [--references rs,de,pso,ga,cmaes,sa]\n"
        "       [--problems cec2017f1,cec2017f5,cec2017f10,cec2017f13] [--dim 10]\n"
        "       [--evals-per-dim 1000 | --global-budget] [--runs 30] [--population N (0 = as configured)]\n"
        "       [--k 5] [--permutations 999] [--bootstrap 2999] [--alpha 0.05]\n"
        "       [--separation-margin 0.2] [--performance-margin 0.14]\n"
        "       [--features default|all|diversity,dist_to_best,improvement_rate,near_bound,\n"
        "                   dist_to_centre,best_coord_share,move_dim,step]\n"
        "       [--null-control 1|0] [--all-pairs 1|0] [--threads N (0 = all cores)]\n"
        "       [--seed-base N] [--out-prefix novelty] [--config path]\n"
        "  A problem may carry its own dimension: name:D. 'rs' = built-in uniform random search.\n"
        "Behavioural novelty / equivalence test: is each method distinguishable from the\n"
        "reference methods (k-NN two-sample test on behavioural fingerprints of its runs,\n"
        "with an equivalence margin), and does it perform the same (Brunner-Munzel + TOST)?\n"
        "Defaults come from the [novelty] section of optimsolution.cfg.\n");
}

// ---------------------------------------------------------------------
// running the methods
// ---------------------------------------------------------------------
struct RunRec {
    bool ok = false;
    std::string error;
    unsigned long long seed = 0;
    long long evals = 0, budget = 0;
    double bestF = kNaN;          // best value evaluated within the budget
    double reportedF = kNaN;      // what the method reported (for reference)
    double error_ = kNaN;         // performance measure (see errorOf)
    double anytime = kNaN;        // mean over windows of the log10 error at the window end
    std::vector<double> fp;       // kWindows x kNumFeatures
};

// Seed of run r of method m on problem p: an independent stream per
// (method, problem, run).
//  * per METHOD (the null-control twin "<m>~null" has its own): the runs of
//    different methods must be independent samples, as the two-sample tests
//    require. Common random numbers would give e.g. two methods with the same
//    initializer the same initial population in run r: dependent pairs.
//  * per PROBLEM: the pooled tests combine the per-problem statistics with
//    INDEPENDENT per-problem permutations / bootstraps, which is exact only if
//    the problems' statistics are independent. With one seed per run for all
//    problems they are not: uniform random search then draws the very same
//    unit-box points on every problem, its fingerprints coincide across
//    problems, and the pooled permutation test rejected a true H0 in ~10% of
//    the cases at alpha = 5% (found by the null-control simulation; the
//    per-problem tests were exact). The problem key is its name and
//    dimension, so seeds do not depend on the order of --problems.
unsigned long long seedOf(unsigned long long seedBase, const std::string& m, const ProbSpec& p, int r) {
    const std::uint64_t key = splitmix64(fnv1a(m)) ^ splitmix64(fnv1a(p.name + ":" + std::to_string(p.dim)) + 0x9E37ULL);
    return splitmix64(splitmix64(seedBase ^ key) + 0x632BE59BD9B4E019ULL * (unsigned long long)(r + 1));
}

// Performance measure of a best value: error to the known optimum, floored
// at success_tol (errors below it are "solved" and tie); without a known
// optimum the value itself (the tests are rank-based). Non-finite -> +inf.
double errorOf(double f, bool hasOpt, double fopt, double floorE) {
    if (std::isnan(f) || !std::isfinite(f)) return kInf;
    if (!hasOpt) return f;
    return std::max(floorE, f - fopt);
}
double anytimeTerm(double e, bool hasOpt) {
    if (!std::isfinite(e)) return kInf;
    return hasOpt ? std::log10(e) : e;
}

RunRec runOne(const std::string& method, const Config& cfg0, const ProbSpec& ps, long long budget,
              unsigned long long seed, int population, double floorE) {
    RunRec rec;
    rec.seed = seed;
    rec.budget = budget;
    std::unique_ptr<Problem> base;
    try {
        base = makeProblem(ps.name);
        if (!base) { rec.error = "unknown problem"; return rec; }
        base->init(ps.dim);
    } catch (const std::exception& e) {
        rec.error = std::string("problem init: ") + e.what();
        return rec;
    }
    const bool hasOpt = base->hasKnownGlobalOptimum();
    const double fopt = base->globalOptimum();
    NoveltyProblem np(base.get(), budget);

    Config cfg = cfg0;
    cfg.g.max_evals = budget;
    cfg.g.max_evals_per_dim = 0;
    // single-threaded method: reproducible evaluation order (see the header)
    cfg.methodKV.kv["threads"] = "1";
    cfg.methodKV.kv["use_openmp"] = "0";
    if (population > 0) {
        cfg.g.population = population;
        cfg.methodKV.kv["population"] = std::to_string(population);
    }
    auto opt = newMethod(method);
    if (!opt) { rec.error = "unknown method"; return rec; }
    bool elr = false;
    std::string elm;
    effectiveEndLocal(cfg, elr, elm);
    std::ostream sink(nullptr);   // progress lines discarded
    try {
        opt->setProblem(&np);
        opt->setSeed(seed);
        opt->setGeneralOptions(cfg.g);
        opt->setTermination(cfg.t);
        opt->setInitOptions(cfg.init);
        opt->setEndLocalFromGlobal(elr, elm);
        opt->configure(cfg.methodKV);
        opt->setRunIndex(0);
        opt->setOutputStream(&sink);
        const Result r = opt->run();
        rec.reportedF = r.fbest;
    } catch (const std::exception& e) {
        rec.error = std::string("run: ") + e.what();
        return rec;
    }
    rec.evals = np.trueEvals();
    if (rec.evals == 0) { rec.error = "no evaluation"; return rec; }
    rec.bestF = np.bestWithinBudget();
    rec.error_ = errorOf(rec.bestF, hasOpt, fopt, floorE);
    double s = 0.0;
    const auto& w = np.windows();
    double last = kInf;
    for (int i = 0; i < kWindows; ++i) {
        if (w[(size_t)i].hasBestEnd) last = w[(size_t)i].bestEnd;
        s += anytimeTerm(errorOf(last, hasOpt, fopt, floorE), hasOpt);
    }
    rec.anytime = s / (double)kWindows;
    rec.fp = fingerprintOf(w, np.dimension());
    rec.ok = true;
    return rec;
}

// ---------------------------------------------------------------------
// pair analysis
// ---------------------------------------------------------------------
enum class PairType { CandidateReference, NullControl, CandidateCandidate, ReferenceReference };
const char* pairTypeName(PairType t) {
    switch (t) {
    case PairType::CandidateReference: return "candidate-reference";
    case PairType::NullControl:        return "null-control";
    case PairType::CandidateCandidate: return "candidate-candidate";
    case PairType::ReferenceReference: return "reference-reference";
    }
    return "?";
}

struct ProblemResult {
    bool behValid = false;
    int n = 0, k = 0, columns = 0;
    double S = kNaN, sep = kNaN, sepUB = kNaN, pPerm = kNaN, qHolm = kNaN;
    // performance (final error) and anytime
    int nA = 0, nB = 0;
    novelty::BrunnerMunzel bm, bmAny;
    double pTost = kNaN, qBM = kNaN;
    // graded distance (common scale) and per-feature separation profile
    double energyH = kNaN;
    std::vector<double> featureSep;   // energy H of each selected feature alone (NaN = not computed)
};

struct PairResult {
    int a = -1, b = -1;
    PairType type = PairType::CandidateReference;
    std::vector<ProblemResult> perProblem;
    int problemsUsed = 0;
    double sep = kNaN, sepUB = kNaN, pPerm = kNaN, qHolm = kNaN;   // pooled over problems
    double energyH = kNaN;                                         // mean over the problems
    std::vector<double> featureSep;                                // mean over the problems
    bool behDistinct = false, behEquivalent = false, behEquivalentAll = false;
    std::string behVerdict = "n/a";
    bool perfDistinct = false, perfEquivalent = false;
    std::string perfVerdict = "n/a";
};

// Common scale of the fingerprint columns on one problem (mean / SD over the
// runs of every reference and candidate; see energyCoefficient()).
struct ColumnScale { std::vector<double> mu, sd; };

void analysePair(PairResult& pr, const std::vector<std::string>& names,
                 const std::vector<std::vector<std::vector<RunRec>>>& runs,   // [method][problem][run]
                 const std::vector<ProbSpec>& probs, const NoveltyArgs& a, double alphaEq,
                 const std::vector<ColumnScale>& scale) {
    const int P = (int)probs.size();
    pr.perProblem.assign((size_t)P, ProblemResult());
    std::vector<std::vector<double>> permByProblem, bootByProblem;
    std::vector<double> Sobs;
    std::vector<double> pForHolm;          // pooled first, then the valid problems
    std::vector<int> holmProblem;          // problem index of pForHolm[1..]
    for (int p = 0; p < P; ++p) {
        ProblemResult& r = pr.perProblem[(size_t)p];
        const auto& ra = runs[(size_t)pr.a][(size_t)p];
        const auto& rb = runs[(size_t)pr.b][(size_t)p];
        // behaviour: the valid runs of each method in run order, truncated to
        // the same count (balanced design)
        std::vector<std::vector<double>> A, B;
        auto select = [&](const RunRec& rr) {
            std::vector<double> v;
            v.reserve((size_t)kWindows * a.features.size());
            for (int w = 0; w < kWindows; ++w)
                for (int f : a.features) v.push_back(rr.fp[(size_t)w * kNumFeatures + (size_t)f]);
            return v;
        };
        std::vector<double> ea, eb, ya, yb;
        for (const auto& rr : ra) if (rr.ok) { A.push_back(select(rr)); ea.push_back(rr.error_); ya.push_back(rr.anytime); }
        for (const auto& rr : rb) if (rr.ok) { B.push_back(select(rr)); eb.push_back(rr.error_); yb.push_back(rr.anytime); }
        const size_t n = std::min(A.size(), B.size());
        A.resize(n);
        B.resize(n);
        const std::uint64_t seed = splitmix64(splitmix64(a.seedBase ^ fnv1a(names[(size_t)pr.a])) ^
                                              splitmix64(fnv1a(names[(size_t)pr.b]) + (std::uint64_t)p));
        if (n >= 5) {
            novelty::BehaviourTest t = novelty::behaviourTest(A, B, a.k, a.permutations, a.bootstrap, seed);
            if (t.valid) {
                r.behValid = true;
                r.n = t.n; r.k = t.k; r.columns = t.columns;
                r.S = t.S;
                r.sep = 2.0 * t.S - 1.0;
                r.pPerm = novelty::permutationP(t.S, t.perm);
                r.sepUB = novelty::separationUpperBound(t.S, t.boot, alphaEq);
                permByProblem.push_back(std::move(t.perm));
                bootByProblem.push_back(std::move(t.boot));
                Sobs.push_back(t.S);
                holmProblem.push_back(p);
            }
            r.energyH = novelty::energyCoefficient(A, B, scale[(size_t)p].mu, scale[(size_t)p].sd);
            // per-feature profile: the energy distance with ONE feature (its 10
            // windows) at a time, on the common scale. (The k-NN separation of a
            // single feature saturates at 1 as well, so it cannot rank them.)
            const size_t nf = a.features.size();
            r.featureSep.assign(nf, kNaN);
            for (size_t fi = 0; fi < nf; ++fi) {
                std::vector<std::vector<double>> Af(n), Bf(n);
                std::vector<double> muF, sdF;
                for (int w = 0; w < kWindows; ++w) {
                    muF.push_back(scale[(size_t)p].mu[(size_t)w * nf + fi]);
                    sdF.push_back(scale[(size_t)p].sd[(size_t)w * nf + fi]);
                }
                for (size_t i = 0; i < n; ++i)
                    for (int w = 0; w < kWindows; ++w) {
                        Af[i].push_back(A[i][(size_t)w * nf + fi]);
                        Bf[i].push_back(B[i][(size_t)w * nf + fi]);
                    }
                r.featureSep[fi] = novelty::energyCoefficient(Af, Bf, muF, sdF);
            }
        }
        // performance: every valid run of each method
        r.nA = (int)ea.size();
        r.nB = (int)eb.size();
        if (r.nA >= 2 && r.nB >= 2) {
            r.bm = novelty::brunnerMunzel(ea, eb);
            r.bmAny = novelty::brunnerMunzel(ya, yb);
            r.pTost = novelty::tostPValue(r.bm, a.perfMargin);
        }
    }

    // ---- behaviour: pooled over the problems with a valid test ----
    const int V = (int)Sobs.size();
    pr.problemsUsed = V;
    {
        std::vector<double> h;
        std::vector<std::vector<double>> fs(a.features.size());
        for (int p : holmProblem) {
            const ProblemResult& r = pr.perProblem[(size_t)p];
            if (!std::isnan(r.energyH)) h.push_back(r.energyH);
            for (size_t fi = 0; fi < r.featureSep.size(); ++fi)
                if (!std::isnan(r.featureSep[fi])) fs[fi].push_back(r.featureSep[fi]);
        }
        pr.energyH = meanOf(h);
        pr.featureSep.assign(a.features.size(), kNaN);
        for (size_t fi = 0; fi < fs.size(); ++fi) pr.featureSep[fi] = meanOf(fs[fi]);
    }
    if (V > 0) {
        const double Sp = meanOf(Sobs);
        auto pooled = [&](const std::vector<std::vector<double>>& reps) {
            const size_t B = reps[0].size();
            std::vector<double> out(B, 0.0);
            for (size_t b = 0; b < B; ++b) {
                double s = 0.0;
                for (int v = 0; v < V; ++v) s += reps[(size_t)v][b];
                out[b] = s / (double)V;
            }
            return out;
        };
        pr.sep = 2.0 * Sp - 1.0;
        pr.pPerm = novelty::permutationP(Sp, pooled(permByProblem));
        pr.sepUB = novelty::separationUpperBound(Sp, pooled(bootByProblem), alphaEq);
        // Holm over {pooled, every valid problem}
        pForHolm.push_back(pr.pPerm);
        for (int p : holmProblem) pForHolm.push_back(pr.perProblem[(size_t)p].pPerm);
        const std::vector<double> q = stats::holmAdjust(pForHolm);
        pr.qHolm = q[0];
        double qmin = q[0];
        for (size_t i = 0; i < holmProblem.size(); ++i) {
            pr.perProblem[(size_t)holmProblem[i]].qHolm = q[i + 1];
            qmin = std::min(qmin, q[i + 1]);
        }
        pr.behDistinct = qmin < a.alpha;
        // equivalence needs enough runs on EVERY problem used (see
        // kMinRunsForEquivalence in novelty_stats.h: with very few runs the
        // bootstrap bound is not reliable)
        bool enoughRuns = true;
        for (int p : holmProblem) if (pr.perProblem[(size_t)p].n < novelty::kMinRunsForEquivalence) enoughRuns = false;
        pr.behEquivalent = enoughRuns && !pr.behDistinct && pr.sepUB < a.sepMargin;
        bool all = pr.behEquivalent;
        for (int p : holmProblem) if (!(pr.perProblem[(size_t)p].sepUB < a.sepMargin)) all = false;
        pr.behEquivalentAll = all;
        pr.behVerdict = pr.behDistinct ? "distinct" : (pr.behEquivalent ? "equivalent" : "inconclusive");
    }

    // ---- performance: Holm over the problems; equivalence = every problem (IUT) ----
    std::vector<double> pb;
    std::vector<int> pbIdx;
    for (int p = 0; p < P; ++p)
        if (pr.perProblem[(size_t)p].bm.valid) { pb.push_back(pr.perProblem[(size_t)p].bm.pTwoSided); pbIdx.push_back(p); }
    if (!pb.empty()) {
        const std::vector<double> q = stats::holmAdjust(pb);
        int better = 0, worse = 0;
        bool equiv = true;
        for (size_t i = 0; i < pbIdx.size(); ++i) {
            ProblemResult& r = pr.perProblem[(size_t)pbIdx[i]];
            r.qBM = q[i];
            if (q[i] < a.alpha) { if (r.bm.A > 0.5) ++better; else ++worse; }
            if (!(r.pTost < alphaEq)) equiv = false;
        }
        pr.perfDistinct = (better + worse) > 0;
        pr.perfEquivalent = !pr.perfDistinct && equiv && (int)pbIdx.size() == P;
        if (pr.perfDistinct) pr.perfVerdict = (better && worse) ? "mixed" : (better ? "better" : "worse");
        else pr.perfVerdict = pr.perfEquivalent ? "equivalent" : "inconclusive";
    }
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

} // namespace

// Test hook (not used by the program itself).
void setNoveltyMethodFactoryForTesting(std::unique_ptr<Optimizer> (*f)(const std::string&)) {
    g_noveltyFactory = f;
}

int runNoveltyCli(int argc, char** argv, const std::string& defaultCfgFile) {
    NoveltyArgs a;
    a.features = defaultFeatures();
    a.cfgFile = defaultCfgFile;
    for (int i = 2; i < argc; ++i)
        if (std::string(argv[i]) == "--config" && i + 1 < argc) a.cfgFile = argv[i + 1];
    double floorE = 1e-8;
    // ---- defaults from the [novelty] section ----
    {
        Config base = Config::load(a.cfgFile, "novelty");
        const MethodConfig& s = base.methodKV;
        auto list = [&](const char* k, std::vector<std::string>& v) {
            const std::string t = s.getStr(k, "");
            if (!t.empty()) { v.clear(); for (auto& x : splitList(t)) v.push_back(lowerStr(x)); }
        };
        list("methods", a.methods);
        list("references", a.references);
        list("problems", a.problems);
        a.dim = s.getInt("dim", a.dim);
        a.evalsPerDim = (long long)s.getDbl("evals_per_dim", (double)a.evalsPerDim);
        a.useGlobalBudget = s.getBool("use_global_budget", a.useGlobalBudget);
        a.runs = s.getInt("runs", a.runs);
        a.population = s.getInt("population", a.population);
        a.k = s.getInt("k", a.k);
        a.permutations = s.getInt("permutations", a.permutations);
        a.bootstrap = s.getInt("bootstrap", a.bootstrap);
        a.alpha = s.getDbl("alpha", a.alpha);
        a.sepMargin = s.getDbl("separation_margin", a.sepMargin);
        a.perfMargin = s.getDbl("performance_margin", a.perfMargin);
        const std::string fs = s.getStr("features", "");
        if (!fs.empty() && !parseFeatures(fs, a.features)) return 1;
        a.nullControl = s.getBool("null_control", a.nullControl);
        a.allPairs = s.getBool("all_pairs", a.allPairs);
        a.threads = s.getInt("threads", a.threads);
        a.seedBase = base.g.seed_base;
        a.globalMaxEvals = base.g.max_evals;
        a.globalPerDim = base.g.max_evals_per_dim;
        if (base.g.success_tol > 0.0) floorE = base.g.success_tol;
    }
    // ---- command line ----
    for (int i = 2; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { usage(); std::exit(1); }
            return argv[++i];
        };
        if      (k == "--methods")            { a.methods.clear(); for (auto& m : splitList(next())) a.methods.push_back(lowerStr(m)); }
        else if (k == "--references")         { a.references.clear(); for (auto& m : splitList(next())) a.references.push_back(lowerStr(m)); }
        else if (k == "--problems")           { a.problems.clear(); for (auto& p : splitList(next())) a.problems.push_back(lowerStr(p)); }
        else if (k == "--dim")                a.dim = std::max(1, std::atoi(next().c_str()));
        else if (k == "--evals-per-dim")      { a.evalsPerDim = std::max(10LL, std::atoll(next().c_str())); a.useGlobalBudget = false; }
        else if (k == "--global-budget")      a.useGlobalBudget = true;
        else if (k == "--runs")               a.runs = std::atoi(next().c_str());
        else if (k == "--population")         a.population = std::max(0, std::atoi(next().c_str()));
        else if (k == "--k")                  a.k = std::atoi(next().c_str());
        else if (k == "--permutations")       a.permutations = std::atoi(next().c_str());
        else if (k == "--bootstrap")          a.bootstrap = std::atoi(next().c_str());
        else if (k == "--alpha")              a.alpha = std::atof(next().c_str());
        else if (k == "--separation-margin")  a.sepMargin = std::atof(next().c_str());
        else if (k == "--performance-margin") a.perfMargin = std::atof(next().c_str());
        else if (k == "--features")           { if (!parseFeatures(next(), a.features)) return 1; }
        else if (k == "--null-control")       a.nullControl = std::atoi(next().c_str()) != 0;
        else if (k == "--all-pairs")          a.allPairs = std::atoi(next().c_str()) != 0;
        else if (k == "--threads")            a.threads = std::max(0, std::atoi(next().c_str()));
        else if (k == "--seed-base")          a.seedBase = std::strtoull(next().c_str(), nullptr, 10);
        else if (k == "--out-prefix")         a.outPrefix = next();
        else if (k == "--config")             (void)next();
        else if (k == "-h" || k == "--help")  { usage(); return 0; }
        else { std::fprintf(stderr, "Unknown option: %s\n", k.c_str()); usage(); return 1; }
    }

    // ---- validation ----
    auto bad = [](const char* what) { std::fprintf(stderr, "[novelty] invalid %s\n", what); usage(); return 1; };
    if (a.runs < 5) return bad("--runs (at least 5)");
    if (a.k < 1) return bad("--k (at least 1)");
    if (a.permutations < 99) return bad("--permutations (at least 99)");
    if (a.bootstrap < 199) return bad("--bootstrap (at least 199)");
    if (!(a.alpha > 0.0 && a.alpha < 0.5)) return bad("--alpha (0 < alpha < 0.5)");
    if (!(a.sepMargin > 0.0 && a.sepMargin < 1.0)) return bad("--separation-margin (0 < margin < 1)");
    if (!(a.perfMargin > 0.0 && a.perfMargin < 0.5)) return bad("--performance-margin (0 < margin < 0.5)");
    if (a.references.empty()) return bad("--references (at least one)");
    // references first, then the candidates that are not references
    std::vector<std::string> refs, cands;
    for (const auto& r : a.references)
        if (std::find(refs.begin(), refs.end(), r) == refs.end()) refs.push_back(r);
    for (const auto& m : a.methods) {
        if (std::find(refs.begin(), refs.end(), m) != refs.end()) {
            std::fprintf(stderr, "[novelty] '%s' is a reference; it is not also tested as a candidate\n", m.c_str());
            continue;
        }
        if (std::find(cands.begin(), cands.end(), m) == cands.end()) cands.push_back(m);
    }
    if (cands.empty()) { std::fprintf(stderr, "[novelty] no candidate method (--methods)\n"); usage(); return 1; }
    for (const auto& m : refs) if (isNullTwin(m) || !newMethod(m)) { std::fprintf(stderr, "Unknown method: %s\n", m.c_str()); return 1; }
    for (const auto& m : cands) if (isNullTwin(m) || !newMethod(m)) { std::fprintf(stderr, "Unknown method: %s\n", m.c_str()); return 1; }
    const std::vector<ProbSpec> probs = [&] {
        std::vector<ProbSpec> ok;
        for (const auto& ps : parseSpecs(a.problems, a.dim)) {
            try {
                auto p = makeProblem(ps.name);
                if (!p) { std::fprintf(stderr, "[novelty] unknown problem '%s' skipped\n", ps.name.c_str()); continue; }
                p->init(ps.dim);
                if (p->isMultiObjective()) { std::fprintf(stderr, "[novelty] '%s' is multi-objective; skipped\n", ps.name.c_str()); continue; }
                ok.push_back({ps.name, p->dimension()});
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[novelty] problem '%s' (D=%d) skipped: %s\n", ps.name.c_str(), ps.dim, e.what());
            }
        }
        return ok;
    }();
    if (probs.empty()) { std::fprintf(stderr, "[novelty] no usable problem\n"); return 1; }

    // all methods to run: references, candidates, null-control twins
    std::vector<std::string> names;
    std::vector<std::string> role;
    for (const auto& r : refs) { names.push_back(r); role.push_back("reference"); }
    for (const auto& c : cands) { names.push_back(c); role.push_back("candidate"); }
    if (a.nullControl)
        for (const auto& r : refs) { names.push_back(r + kNullSuffix); role.push_back("null-control"); }
    const int M = (int)names.size();
    const int nRef = (int)refs.size(), nCand = (int)cands.size();
    // equivalence level: Bonferroni over the references (see the header)
    const double alphaEq = a.alpha / (double)nRef;
    if ((double)a.bootstrap * alphaEq < 10.0)
        std::fprintf(stderr, "[novelty] warning: bootstrap = %d is small for the equivalence level %.4g "
                             "(fewer than 10 replicates beyond the bound); consider --bootstrap %d\n",
                     a.bootstrap, alphaEq, (int)std::ceil(20.0 / alphaEq));

    const int savedThreads = ompThreadsNow();
    if (a.threads > 0) setOmpThreads(a.threads);
    std::string featText;
    for (int f : a.features) featText += (featText.empty() ? "" : ",") + std::string(kFeatureName[f]);
    std::string budgetText;
    if (a.useGlobalBudget && a.globalPerDim > 0) budgetText = std::to_string(a.globalPerDim) + "xD ([global] max_evals)";
    else if (a.useGlobalBudget && a.globalMaxEvals > 0) budgetText = std::to_string(a.globalMaxEvals) + " ([global] max_evals)";
    else budgetText = std::to_string(a.evalsPerDim) + "xD";
    std::printf("[novelty] %d candidate(s), %d reference(s)%s; %zu problem(s); runs=%d budget=%s population=%s\n",
                nCand, nRef, a.nullControl ? " + null controls" : "", probs.size(), a.runs, budgetText.c_str(),
                a.population > 0 ? std::to_string(a.population).c_str() : "as configured");
    std::printf("[novelty] k=%d permutations=%d bootstrap=%d alpha=%g (equivalence level %.4g) "
                "separation margin=%g performance margin=%g; features: %s; seed_base=%llu\n",
                a.k, a.permutations, a.bootstrap, a.alpha, alphaEq, a.sepMargin, a.perfMargin,
                featText.c_str(), a.seedBase);
    std::fflush(stdout);

    // ================= 1. run every method =================
    const auto tStart = std::chrono::steady_clock::now();
    const int P = (int)probs.size();
    std::vector<std::vector<std::vector<RunRec>>> runs((size_t)M,
        std::vector<std::vector<RunRec>>((size_t)P, std::vector<RunRec>((size_t)a.runs)));
    for (int m = 0; m < M; ++m) {
        const std::string& name = names[(size_t)m];
        const Config cfg = Config::load(a.cfgFile, ablationBaseName(algorithmOf(name)));
        const auto tM = std::chrono::steady_clock::now();
        // Progress lines (parsed by the GUI, which reads whole lines only): the
        // start line ends with a newline so that the GUI knows at once which
        // method is running; the end line repeats "(k/N) <name> ... done".
        std::printf("[novelty] (%d/%d) %s ...\n", m + 1, M, name.c_str());
        std::fflush(stdout);
        // the GKLS generator keeps global state: its problems run serially
        std::vector<std::pair<int, int>> par, ser;
        for (int p = 0; p < P; ++p)
            for (int r = 0; r < a.runs; ++r)
                (probs[(size_t)p].name.rfind("gkls", 0) == 0 ? ser : par).push_back({p, r});
        auto task = [&](const std::pair<int, int>& t) {
            const ProbSpec& ps = probs[(size_t)t.first];
            runs[(size_t)m][(size_t)t.first][(size_t)t.second] =
                runOne(name, cfg, ps, budgetFor(a, ps.dim), seedOf(a.seedBase, name, ps, t.second), a.population, floorE);
        };
        #pragma omp parallel for schedule(dynamic)
        for (long long t = 0; t < (long long)par.size(); ++t) task(par[(size_t)t]);
        for (const auto& t : ser) task(t);
        int fails = 0;
        for (int p = 0; p < P; ++p) for (const auto& rr : runs[(size_t)m][(size_t)p]) if (!rr.ok) ++fails;
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - tM).count();
        if (fails) std::printf("[novelty] (%d/%d) %s ... done (%.1f s, %d failed run(s))\n", m + 1, M, name.c_str(), secs, fails);
        else std::printf("[novelty] (%d/%d) %s ... done (%.1f s)\n", m + 1, M, name.c_str(), secs);
        std::fflush(stdout);
    }

    // per-run outputs
    {
        std::ofstream fR(a.outPrefix + "_runs.csv");
        fR << "method,role,problem,dim,run,seed,ok,budget,evals,best_f_within_budget,reported_f,error,anytime_log10_error,message\n";
        std::ofstream fF(a.outPrefix + "_fingerprints.csv");
        fF << "method,role,problem,dim,run,window";
        for (int f = 0; f < kNumFeatures; ++f) fF << "," << kFeatureName[f];
        fF << "\n";
        for (int m = 0; m < M; ++m)
            for (int p = 0; p < P; ++p)
                for (int r = 0; r < a.runs; ++r) {
                    const RunRec& rr = runs[(size_t)m][(size_t)p][(size_t)r];
                    fR << names[(size_t)m] << "," << role[(size_t)m] << "," << probs[(size_t)p].name << ","
                       << probs[(size_t)p].dim << "," << r << "," << rr.seed << "," << (rr.ok ? 1 : 0) << ","
                       << rr.budget << "," << rr.evals << "," << num(rr.bestF, 15) << "," << num(rr.reportedF, 15) << ","
                       << num(rr.error_, 15) << "," << num(rr.anytime, 10) << ",\"" << rr.error << "\"\n";
                    if (!rr.ok) continue;
                    for (int w = 0; w < kWindows; ++w) {
                        fF << names[(size_t)m] << "," << role[(size_t)m] << "," << probs[(size_t)p].name << ","
                           << probs[(size_t)p].dim << "," << r << "," << (w + 1);
                        for (int f = 0; f < kNumFeatures; ++f) fF << "," << num(rr.fp[(size_t)w * kNumFeatures + f], 8);
                        fF << "\n";
                    }
                }
    }

    // ================= 2. pairs =================
    std::vector<PairResult> pairs;
    auto addPair = [&](int x, int y, PairType t) { PairResult p; p.a = x; p.b = y; p.type = t; pairs.push_back(p); };
    // candidate (index nRef + c) vs reference (index r)
    for (int c = 0; c < nCand; ++c) for (int r = 0; r < nRef; ++r) addPair(nRef + c, r, PairType::CandidateReference);
    if (a.nullControl) for (int r = 0; r < nRef; ++r) addPair(nRef + nCand + r, r, PairType::NullControl);
    if (a.allPairs) {
        for (int x = 0; x < nRef; ++x) for (int y = x + 1; y < nRef; ++y) addPair(x, y, PairType::ReferenceReference);
        for (int x = 0; x < nCand; ++x) for (int y = x + 1; y < nCand; ++y) addPair(nRef + x, nRef + y, PairType::CandidateCandidate);
    }
    // common scale per problem for the graded distance: every valid run of the
    // references and candidates (the null-control twins excluded: they would
    // count the references twice)
    std::vector<ColumnScale> scale((size_t)P);
    {
        const size_t F = (size_t)kWindows * a.features.size();
        for (int p = 0; p < P; ++p) {
            std::vector<std::vector<double>> rowsStore;
            for (int m = 0; m < nRef + nCand; ++m)
                for (const auto& rr : runs[(size_t)m][(size_t)p]) {
                    if (!rr.ok) continue;
                    std::vector<double> v;
                    v.reserve(F);
                    for (int w = 0; w < kWindows; ++w)
                        for (int f : a.features) v.push_back(rr.fp[(size_t)w * kNumFeatures + (size_t)f]);
                    rowsStore.push_back(std::move(v));
                }
            std::vector<const std::vector<double>*> rows;
            for (const auto& r : rowsStore) rows.push_back(&r);
            novelty::columnScale(rows, F, scale[(size_t)p].mu, scale[(size_t)p].sd);
        }
    }
    std::printf("[novelty] testing %zu pair(s) ...\n", pairs.size());
    std::fflush(stdout);
    const auto tP = std::chrono::steady_clock::now();
    #pragma omp parallel for schedule(dynamic)
    for (long long i = 0; i < (long long)pairs.size(); ++i) analysePair(pairs[(size_t)i], names, runs, probs, a, alphaEq, scale);
    std::printf("[novelty] pair tests done (%.1f s)\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - tP).count());

    // per pair x problem (+ pooled row)
    {
        std::ofstream f(a.outPrefix + "_pairs.csv");
        f << "method_a,method_b,pair_type,problem,dim,runs_used,k,fingerprint_columns,same_share,separation,"
             "separation_upper,p_permutation,q_holm,behaviour,"
             "runs_a,runs_b,A_final,p_brunner_munzel,q_holm_perf,p_tost,A_anytime,p_anytime,performance,energy_H\n";
        for (const auto& pr : pairs) {
            const std::string& na = names[(size_t)pr.a];
            const std::string& nb = names[(size_t)pr.b];
            for (int p = 0; p < P; ++p) {
                const ProblemResult& r = pr.perProblem[(size_t)p];
                std::string beh;
                if (r.behValid) beh = !std::isnan(r.qHolm) && r.qHolm < a.alpha ? "distinct"
                                    : (r.sepUB < a.sepMargin && r.n >= novelty::kMinRunsForEquivalence ? "within-margin" : "inconclusive");
                std::string perf;
                if (r.bm.valid) perf = (r.qBM < a.alpha) ? (r.bm.A > 0.5 ? "better" : "worse")
                                     : (r.pTost < alphaEq ? "equivalent" : "inconclusive");
                f << na << "," << nb << "," << pairTypeName(pr.type) << "," << probs[(size_t)p].name << ","
                  << probs[(size_t)p].dim << "," << (r.behValid ? std::to_string(r.n) : "") << ","
                  << (r.behValid ? std::to_string(r.k) : "") << "," << (r.behValid ? std::to_string(r.columns) : "") << ","
                  << num(r.S, 8) << "," << num(r.sep, 8) << "," << num(r.sepUB, 8) << "," << num(r.pPerm, 6) << ","
                  << num(r.qHolm, 6) << "," << beh << "," << r.nA << "," << r.nB << ","
                  << num(r.bm.A, 8) << "," << num(r.bm.pTwoSided, 6) << "," << num(r.qBM, 6) << "," << num(r.pTost, 6) << ","
                  << num(r.bmAny.A, 8) << "," << num(r.bmAny.pTwoSided, 6) << "," << perf << "," << num(r.energyH, 6) << "\n";
            }
            // pooled row (24 columns, like the per-problem rows): problem = "pooled",
            // dim/runs_used/k/fingerprint_columns empty, the behaviour block, then
            // the per-problem performance columns empty and the overall performance verdict
            f << na << "," << nb << "," << pairTypeName(pr.type) << ",pooled"
              << ",,,,"                                                      // dim, runs_used, k, fingerprint_columns
              << "," << num(0.5 * (pr.sep + 1.0), 8) << "," << num(pr.sep, 8) << "," << num(pr.sepUB, 8)
              << "," << num(pr.pPerm, 6) << "," << num(pr.qHolm, 6)
              << "," << pr.behVerdict << (pr.behEquivalentAll ? " (every problem)" : "")
              << ",,,,,,,,"                                                  // runs_a .. p_anytime (8 columns)
              << "," << pr.perfVerdict << "," << num(pr.energyH, 6) << "\n";
        }
    }

    // per-feature profile (energy H of each feature alone): WHAT tells two methods apart
    {
        std::ofstream f(a.outPrefix + "_feature_profile.csv");
        f << "method_a,method_b,pair_type,problem";
        for (int fi : a.features) f << "," << kFeatureName[fi];
        f << "\n";
        for (const auto& pr : pairs) {
            for (int p = 0; p <= P; ++p) {
                const std::vector<double>& v = (p < P) ? pr.perProblem[(size_t)p].featureSep : pr.featureSep;
                f << names[(size_t)pr.a] << "," << names[(size_t)pr.b] << "," << pairTypeName(pr.type) << ","
                  << (p < P ? probs[(size_t)p].name : std::string("pooled"));
                for (size_t fi = 0; fi < a.features.size(); ++fi) f << "," << (fi < v.size() ? num(v[fi], 6) : std::string());
                f << "\n";
            }
        }
    }

    // ================= 3. verdict per candidate =================
    auto findPair = [&](int x, int y) -> const PairResult* {
        for (const auto& p : pairs) if ((p.a == x && p.b == y) || (p.a == y && p.b == x)) return &p;
        return nullptr;
    };
    struct Verdict {
        std::string method, category, nearest, equivalentTo, perfNearest, differences;
        double sep = kNaN, ub = kNaN, energyH = kNaN;
        int distinctRefs = 0;
    };
    std::vector<Verdict> verdicts;
    for (int c = 0; c < nCand; ++c) {
        const int ci = nRef + c;
        Verdict v;
        v.method = names[(size_t)ci];
        // nearest reference = smallest graded distance (energy H); the k-NN
        // separation saturates at 1 and cannot rank distinct references
        int nearest = -1, bestEq = -1;
        double nearestH = kInf, bestEqUB = kInf;
        for (int r = 0; r < nRef; ++r) {
            const PairResult* p = findPair(ci, r);
            if (!p || p->problemsUsed == 0) continue;
            const double h = std::isnan(p->energyH) ? kInf : p->energyH;
            if (nearest < 0 || h < nearestH) { nearestH = h; nearest = r; }
            if (p->behDistinct) ++v.distinctRefs;
            if (p->behEquivalent) {
                v.equivalentTo += (v.equivalentTo.empty() ? "" : ";") + names[(size_t)r];
                if (p->sepUB < bestEqUB) { bestEqUB = p->sepUB; bestEq = r; }
            }
        }
        const int shown = bestEq >= 0 ? bestEq : nearest;
        if (shown >= 0) {
            const PairResult* p = findPair(ci, shown);
            v.nearest = names[(size_t)shown];
            v.sep = p->sep;
            v.ub = p->sepUB;
            v.energyH = p->energyH;
            v.perfNearest = p->perfVerdict;
            // the features that separate it most from that reference
            std::vector<std::pair<double, int>> fs;
            for (size_t fi = 0; fi < p->featureSep.size(); ++fi)
                if (!std::isnan(p->featureSep[fi])) fs.push_back({p->featureSep[fi], a.features[fi]});
            std::sort(fs.begin(), fs.end(), [](const std::pair<double, int>& x, const std::pair<double, int>& y) {
                return x.first > y.first || (x.first == y.first && x.second < y.second);
            });
            for (size_t q = 0; q < fs.size() && q < 3; ++q)
                v.differences += (q ? ";" : "") + std::string(kFeatureName[fs[q].second]) + "=" + num(fs[q].first, 3);
        }
        if (bestEq >= 0) v.category = (findPair(ci, bestEq)->perfEquivalent ? "duplicate:" : "behaviour-equivalent:") + names[(size_t)bestEq];
        else if (nearest >= 0 && v.distinctRefs == nRef) v.category = "distinct";
        else if (nearest >= 0) v.category = "inconclusive";
        else v.category = "n/a";
        verdicts.push_back(v);
    }
    {
        std::ofstream f(a.outPrefix + "_report.csv");
        f << "method,verdict,nearest_reference,energy_H,separation,separation_upper,performance_vs_nearest,"
             "references_distinct,references,equivalent_references,main_differences\n";
        for (const auto& v : verdicts)
            f << v.method << "," << v.category << "," << v.nearest << "," << num(v.energyH, 6) << "," << num(v.sep, 6) << ","
              << num(v.ub, 6) << "," << v.perfNearest << "," << v.distinctRefs << "," << nRef << ",\"" << v.equivalentTo
              << "\",\"" << v.differences << "\"\n";
    }

    // ================= 4. matrices, clustering, equivalence classes =================
    // over the real methods (references + candidates) when all pairs were tested:
    //   _separation_matrix.csv  k-NN separation (what the tests use; saturates at 1)
    //   _distance_matrix.csv    energy coefficient H (graded; used for the clustering)
    if (a.allPairs) {
        const int R = nRef + nCand;
        std::vector<std::vector<double>> Sm((size_t)R, std::vector<double>((size_t)R, 0.0)), Dm = Sm;
        std::vector<std::vector<int>> eq((size_t)R);
        for (int x = 0; x < R; ++x)
            for (int y = x + 1; y < R; ++y) {
                const PairResult* p = findPair(x, y);
                const bool ok = p && p->problemsUsed > 0;
                Sm[(size_t)x][(size_t)y] = Sm[(size_t)y][(size_t)x] = ok ? p->sep : kNaN;
                // H < 0 (equal distributions, U-statistic noise) is a distance of 0
                Dm[(size_t)x][(size_t)y] = Dm[(size_t)y][(size_t)x] = (ok && !std::isnan(p->energyH)) ? std::max(0.0, p->energyH) : kNaN;
                if (p && p->behEquivalent) { eq[(size_t)x].push_back(y); eq[(size_t)y].push_back(x); }
            }
        auto writeMatrix = [&](const std::string& file, const std::vector<std::vector<double>>& Mx) {
            std::ofstream f(file);
            f << "method";
            for (int x = 0; x < R; ++x) f << "," << names[(size_t)x];
            f << "\n";
            for (int x = 0; x < R; ++x) {
                f << names[(size_t)x];
                for (int y = 0; y < R; ++y) f << "," << num(Mx[(size_t)x][(size_t)y], 6);
                f << "\n";
            }
        };
        writeMatrix(a.outPrefix + "_separation_matrix.csv", Sm);
        writeMatrix(a.outPrefix + "_distance_matrix.csv", Dm);
        {   // average-linkage clustering of the energy distance (NaN pairs skipped)
            std::vector<std::vector<int>> cl;
            std::vector<std::string> label;
            for (int x = 0; x < R; ++x) { cl.push_back({x}); label.push_back(names[(size_t)x]); }
            std::ofstream f(a.outPrefix + "_clusters.csv");
            f << "step,cluster_a,cluster_b,energy_H,size\n";
            int step = 0;
            while (cl.size() > 1) {
                double best = kInf;
                size_t bi = 0, bj = 1;
                for (size_t i = 0; i < cl.size(); ++i)
                    for (size_t j = i + 1; j < cl.size(); ++j) {
                        double s = 0.0; int cnt = 0;
                        for (int u : cl[i]) for (int v : cl[j]) {
                            const double d = Dm[(size_t)u][(size_t)v];
                            if (!std::isnan(d)) { s += d; ++cnt; }
                        }
                        const double avg = cnt ? s / cnt : kInf;
                        if (avg < best) { best = avg; bi = i; bj = j; }
                    }
                f << ++step << ",\"" << label[bi] << "\",\"" << label[bj] << "\"," << num(best, 6) << ","
                  << (cl[bi].size() + cl[bj].size()) << "\n";
                cl[bi].insert(cl[bi].end(), cl[bj].begin(), cl[bj].end());
                label[bi] = "(" + label[bi] + "," + label[bj] + ")";
                cl.erase(cl.begin() + (long)bj);
                label.erase(label.begin() + (long)bj);
            }
            f << "newick,\"" << label[0] << ";\",,,\n";
        }
        {   // connected components of the "behaviour-equivalent" graph. Equivalence
            // within a margin is NOT transitive: a component is a chain of
            // equivalent pairs, its ends need not be equivalent to each other
            // (column all_pairs_equivalent says whether every pair inside is).
            std::vector<int> comp((size_t)R, -1);
            int nc = 0;
            for (int s = 0; s < R; ++s) {
                if (comp[(size_t)s] >= 0) continue;
                std::vector<int> stack = {s};
                comp[(size_t)s] = nc;
                while (!stack.empty()) {
                    const int u = stack.back(); stack.pop_back();
                    for (int v : eq[(size_t)u]) if (comp[(size_t)v] < 0) { comp[(size_t)v] = nc; stack.push_back(v); }
                }
                ++nc;
            }
            std::ofstream f(a.outPrefix + "_classes.csv");
            f << "class,size,members,all_pairs_equivalent\n";
            for (int c = 0; c < nc; ++c) {
                std::vector<int> mem;
                for (int x = 0; x < R; ++x) if (comp[(size_t)x] == c) mem.push_back(x);
                if (mem.size() < 2) continue;
                bool all = true;
                for (size_t i = 0; i < mem.size(); ++i)
                    for (size_t j = i + 1; j < mem.size(); ++j) {
                        const PairResult* p = findPair(mem[i], mem[j]);
                        if (!p || !p->behEquivalent) all = false;
                    }
                std::string ms;
                for (int x : mem) ms += (ms.empty() ? "" : ";") + names[(size_t)x];
                f << c << "," << mem.size() << ",\"" << ms << "\"," << (all ? 1 : 0) << "\n";
            }
        }
    }

    // ================= 5. console summary =================
    const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
    std::printf("[novelty] finished in %.1f s. Written: %s_report.csv (+ _pairs, _feature_profile, _runs, _fingerprints%s)\n",
                total, a.outPrefix.c_str(), a.allPairs ? ", _separation_matrix, _distance_matrix, _clusters, _classes" : "");
    if (a.nullControl) {
        int distinct = 0, equivalent = 0, n = 0;
        double s = 0.0;
        for (const auto& p : pairs)
            if (p.type == PairType::NullControl && p.problemsUsed > 0) {
                ++n; s += p.sep;
                if (p.behDistinct) ++distinct;
                if (p.behEquivalent) ++equivalent;
            }
        if (n > 0)
            std::printf("[novelty] null control (reference vs itself, other seeds): %d/%d distinct (expected <= alpha = %g), "
                        "%d/%d shown equivalent, mean separation %+.4f\n", distinct, n, a.alpha, equivalent, n, s / n);
    }
    std::printf("\n%-14s %-28s %-10s %-8s %-10s %-8s %-12s %-9s %s\n", "method", "verdict", "nearest", "H", "separation",
                "upper", "performance", "distinct", "main differences (vs nearest)");
    for (const auto& v : verdicts) {
        std::printf("%-14s %-28s %-10s %-8s %-10s %-8s %-12s %d/%-7d %s\n", v.method.c_str(), v.category.c_str(),
                    v.nearest.c_str(), num(v.energyH, 3).c_str(), num(v.sep, 3).c_str(), num(v.ub, 3).c_str(),
                    v.perfNearest.c_str(), v.distinctRefs, nRef, v.differences.c_str());
    }
    std::fflush(stdout);
    setOmpThreads(savedThreads);
    return 0;
}

} // namespace optimsolution
