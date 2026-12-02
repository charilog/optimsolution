#include "mts.h"
#include "init.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <numeric>

namespace optimsolution {

void MTS::configure(const MethodConfig& mc) {
    // population = M, the number of solutions (paper: M = 5).
    const int popCfg = mc.getInt("population", 0);
    pop_ = (popCfg > 0) ? popCfg : 5;
    foreground_ = mc.getInt("foreground", foreground_);
    ls_test_    = mc.getInt("ls_test", ls_test_);
    ls_runs_    = mc.getInt("ls_runs", ls_runs_);
    ls_best_    = mc.getInt("ls_best", ls_best_);
    bonus1_     = mc.getDbl("bonus1", bonus1_);
    bonus2_     = mc.getDbl("bonus2", bonus2_);
    sr_init_    = mc.getDbl("sr_init", sr_init_);
    sr_reset_   = mc.getDbl("sr_reset", sr_reset_);
    bound_mode_ = mc.getStr("bound_mode", bound_mode_);
    for (char& c : bound_mode_) c = (char)std::tolower((unsigned char)c);
    if (bound_mode_ != "midpoint" && bound_mode_ != "none" && bound_mode_ != "clip") bound_mode_ = "reject";
    init_mode_  = mc.getStr("init", init_mode_);
    for (char& c : init_mode_) c = (char)std::tolower((unsigned char)c);
    if (init_mode_ != "init") init_mode_ = "soa";
    if (pop_ < 1) pop_ = 1;
    foreground_ = std::max(1, std::min(foreground_, pop_));
    ls_test_ = std::max(1, ls_test_);
    ls_runs_ = std::max(0, ls_runs_);
    ls_best_ = std::max(0, ls_best_);
}

double MTS::repair(double v, double old, int i) const {
    const double l = prob_->lb()[i], u = prob_->ub()[i];
    if (v >= l && v <= u) return v;
    if (bound_mode_ == "none" || bound_mode_ == "reject") return v;  // reject: caller does not evaluate
    if (bound_mode_ == "midpoint") return (v < l) ? 0.5 * (old + l) : 0.5 * (old + u);
    return (v < l) ? l : u;                                           // clip
}

bool MTS::outside(double v, int i) const {
    return bound_mode_ == "reject" && (v < prob_->lb()[i] || v > prob_->ub()[i]);
}

double MTS::eval(Vec& x) {
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    if (bound_mode_ != "none" && bound_mode_ != "reject")
        for (size_t j = 0; j < x.size(); ++j) x[j] = std::min(std::max(x[j], L[j]), U[j]);
    if (!budgetLeft()) return std::numeric_limits<double>::infinity();
    double f = prob_->evaluate(x);
    if (!std::isfinite(f)) f = std::numeric_limits<double>::infinity();
    if (f < best_f_) { best_f_ = f; best_x_ = x; }
    return f;
}

void MTS::noteBest(const Vec& x, double f, double& grade) {
    if (f < mtsBestF_) {
        grade += bonus1_;
        mtsBestF_ = f;
        mtsBestX_ = x;
    }
}

void MTS::srPrologue(Trajectory& t) {
    if (!t.improve) {
        t.srFrac /= 2.0;
        // "If SR < 1e-15, SR = (UPPER_BOUND - LOWER_BOUND) * 0.4"
        double minRange = std::numeric_limits<double>::infinity();
        for (size_t j = 0; j < t.x.size(); ++j)
            minRange = std::min(minRange, prob_->ub()[j] - prob_->lb()[j]);
        if (t.srFrac * minRange < 1e-15) t.srFrac = sr_reset_;
    }
    t.improve = false;
}

double MTS::localSearch1(Trajectory& t) {
    srPrologue(t);
    double grade = 0.0;
    const int N = (int)t.x.size();
    for (int i = 0; i < N && budgetLeft(); ++i) {
        const double range = prob_->ub()[i] - prob_->lb()[i];
        const double sr = t.srFrac * range;
        const double xi = t.x[i];
        double f;
        if (outside(xi - sr, i)) {
            f = std::numeric_limits<double>::infinity();                 // reject: an out-of-box move fails
        } else {
            t.x[i] = repair(xi - sr, xi, i);
            f = eval(t.x);
            noteBest(t.x, f, grade);
        }
        if (f == t.f) {
            t.x[i] = xi;
        } else if (f > t.f) {
            if (outside(xi + 0.5 * sr, i)) {
                f = std::numeric_limits<double>::infinity();
            } else {
                t.x[i] = repair(xi + 0.5 * sr, xi, i);
                f = eval(t.x);
                noteBest(t.x, f, grade);
            }
            if (f >= t.f) {
                t.x[i] = xi;
            } else {
                grade += bonus2_;
                t.improve = true;
                t.f = f;
            }
        } else {
            grade += bonus2_;
            t.improve = true;
            t.f = f;
        }
    }
    return grade;
}

double MTS::localSearch2(Trajectory& t) {
    srPrologue(t);
    double grade = 0.0;
    const int N = (int)t.x.size();
    std::uniform_int_distribution<int> R4(0, 3);
    std::uniform_int_distribution<int> R2(0, 1);
    std::vector<int> idx;
    Vec dsign, saved;
    for (int l = 0; l < N && budgetLeft(); ++l) {
        idx.clear(); dsign.clear(); saved.clear();
        for (int i = 0; i < N; ++i) {
            const int r = R4(rng_);
            const double D = R2(rng_) ? 1.0 : -1.0;
            if (r == 0) { idx.push_back(i); dsign.push_back(D); saved.push_back(t.x[i]); }
        }
        auto restore = [&]() { for (size_t q = 0; q < idx.size(); ++q) t.x[idx[q]] = saved[q]; };
        bool out = false;
        for (size_t q = 0; q < idx.size(); ++q) {
            const int i = idx[q];
            const double v = saved[q] - t.srFrac * (prob_->ub()[i] - prob_->lb()[i]) * dsign[q];
            if (outside(v, i)) out = true;
            t.x[i] = repair(v, saved[q], i);
        }
        double f = std::numeric_limits<double>::infinity();
        if (!out) { f = eval(t.x); noteBest(t.x, f, grade); }
        if (f == t.f) {
            restore();
        } else if (f > t.f) {
            restore();
            out = false;
            for (size_t q = 0; q < idx.size(); ++q) {
                const int i = idx[q];
                const double v = saved[q] + 0.5 * t.srFrac * (prob_->ub()[i] - prob_->lb()[i]) * dsign[q];
                if (outside(v, i)) out = true;
                t.x[i] = repair(v, saved[q], i);
            }
            f = std::numeric_limits<double>::infinity();
            if (!out) { f = eval(t.x); noteBest(t.x, f, grade); }
            if (f >= t.f) {
                restore();
            } else {
                grade += bonus2_;
                t.improve = true;
                t.f = f;
            }
        } else {
            grade += bonus2_;
            t.improve = true;
            t.f = f;
        }
    }
    return grade;
}

double MTS::localSearch3(Trajectory& t) {
    double grade = 0.0;
    const int N = (int)t.x.size();
    std::uniform_real_distribution<double> Ua(0.4, 0.5), Ub(0.1, 0.3), Uc(0.0, 1.0);

    Vec X = t.x;            // progressively modified; t keeps the original
    double fX = t.f;
    bool dirty = false;     // X changed since fX was computed
    Vec T = X;
    auto finiteOr0 = [](double d) { return std::isfinite(d) ? d : 0.0; };
    for (int i = 0; i < N && budgetLeft(); ++i) {
        if (dirty) {
            T = X;
            fX = eval(T);
            double unused = 0.0;
            noteBest(T, fX, unused);   // keeps the best up to date (no bonus in the paper)
            dirty = false;
        }
        T = X;
        double f1 = std::numeric_limits<double>::infinity();
        if (!outside(X[i] + 0.1, i)) {
            T[i] = repair(X[i] + 0.1, X[i], i);
            f1 = eval(T);
            noteBest(T, f1, grade);
        }
        double f2 = std::numeric_limits<double>::infinity();
        if (!outside(X[i] - 0.1, i)) {
            T[i] = repair(X[i] - 0.1, X[i], i);
            f2 = eval(T);
            noteBest(T, f2, grade);
        }
        double f3 = std::numeric_limits<double>::infinity();
        if (!outside(X[i] + 0.2, i)) {
            T[i] = repair(X[i] + 0.2, X[i], i);
            f3 = eval(T);
            noteBest(T, f3, grade);
        }
        const double D1 = finiteOr0(fX - f1), D2 = finiteOr0(fX - f2), D3 = finiteOr0(fX - f3);
        if (D1 > 0) grade += bonus2_;
        if (D2 > 0) grade += bonus2_;
        if (D3 > 0) grade += bonus2_;
        const double a = Ua(rng_), b = Ub(rng_), c = Uc(rng_);
        const double old = X[i];
        double nx = X[i] + a * (D1 - D2) + b * (D3 - 2.0 * D1) + c;
        if (!std::isfinite(nx)) nx = old;
        X[i] = outside(nx, i) ? old : repair(nx, old, i);   // reject: keep the coordinate
        if (X[i] != old) dirty = true;
    }
    // "If F(X) has not been improved, restore X to its original value;
    //  else grade = grade + BONUS2."
    if (dirty && budgetLeft()) {
        fX = eval(X);
        double unused = 0.0;
        noteBest(X, fX, unused);
    } else if (dirty) {
        fX = std::numeric_limits<double>::infinity();
    }
    if (fX < t.f) {
        t.x = X;
        t.f = fX;
        grade += bonus2_;
    }
    return grade;
}

double MTS::runLS(int which, Trajectory& t) {
    switch (which) {
    case 0:  return localSearch1(t);
    case 1:  return localSearch2(t);
    default: return localSearch3(t);
    }
}

void MTS::processSolution(int i) {
    Trajectory& t = X_[i];
    gradeX_[i] = 0.0;
    double testGrade[3] = {0.0, 0.0, 0.0};
    for (int j = 0; j < ls_test_ && budgetLeft(); ++j) {
        testGrade[0] += localSearch1(t);
        testGrade[1] += localSearch2(t);
        testGrade[2] += localSearch3(t);
    }
    int k = 0;                                // best test grade; ties -> the first
    for (int m = 1; m < 3; ++m) if (testGrade[m] > testGrade[k]) k = m;
    for (int r = 0; r < ls_runs_ && budgetLeft(); ++r) gradeX_[i] += runLS(k, t);
}

void MTS::bestPhaseAndSelection() {
    // LS1 on the best solution (#ofLocalSearchBest times).
    if (mtsBestF_ < bestT_.f) { bestT_.x = mtsBestX_; bestT_.f = mtsBestF_; }
    for (int r = 0; r < ls_best_ && budgetLeft(); ++r) {
        double unused = 0.0;
        unused += localSearch1(bestT_);
        (void)unused;
    }
    // Foreground: the #ofForeground solutions with the best GradeX.
    std::vector<int> order(X_.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return gradeX_[a] > gradeX_[b]; });
    std::fill(enabled_.begin(), enabled_.end(), false);
    for (int q = 0; q < foreground_ && q < (int)order.size(); ++q) enabled_[order[q]] = true;
}

void MTS::init() {
    if (!prob_) return;
    const int N = prob_->dimension();
    if (N <= 0) return;
    const int M = pop_;
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();

    best_x_.clear();
    best_f_ = std::numeric_limits<double>::infinity();
    mtsBestF_ = std::numeric_limits<double>::infinity();
    mtsBestX_.clear();

    // ---- initial solutions ----
    std::vector<Vec> P;
    if (init_mode_ == "soa") {
        // Simulated orthogonal array SOA(M, N) with M levels: every column is
        // a random arrangement of the levels 0..M-1 over the M rows.
        P.assign(M, Vec(N, 0.0));
        std::vector<int> levels(M), rows(M);
        for (int j = 0; j < N; ++j) {
            std::iota(levels.begin(), levels.end(), 0);
            std::iota(rows.begin(), rows.end(), 0);
            std::shuffle(levels.begin(), levels.end(), rng_);
            std::shuffle(rows.begin(), rows.end(), rng_);
            for (int p = 0; p < M; ++p) {
                const double lev = (M > 1) ? (double)levels[p % M] / (double)(M - 1) : 0.5;
                P[rows[p]][j] = L[j] + (U[j] - L[j]) * lev;
            }
        }
    } else {
        Initializer initSampler;
        initSampler.configure(initopt_);
        P = initSampler.samplePopulation(*prob_, rng_, M);
    }

    X_.assign(M, Trajectory{});
    for (int i = 0; i < M; ++i) {
        X_[i].x = P[i];
        X_[i].f = eval(X_[i].x);
        X_[i].srFrac = sr_init_;          // (UPPER_BOUND - LOWER_BOUND) / 2
        X_[i].improve = true;
        double unused = 0.0;
        noteBest(X_[i].x, X_[i].f, unused);
    }
    enabled_.assign(M, true);
    gradeX_.assign(M, 0.0);
    bestT_.x = mtsBestX_;
    bestT_.f = mtsBestF_;
    bestT_.srFrac = sr_init_;
    bestT_.improve = true;

    queue_.clear();
    for (int i = 0; i < M; ++i) queue_.push_back(i);
    queuePos_ = 0;

    Vec fx(M);
    for (int i = 0; i < M; ++i) fx[i] = X_[i].f;
    updateStop(fx);
    printBest();
}

void MTS::one_iteration() {
    if (!prob_ || !budgetLeft() || X_.empty()) return;

    if (queuePos_ < queue_.size()) {
        processSolution(queue_[queuePos_++]);
    } else {
        bestPhaseAndSelection();
        queue_.clear();
        for (int i = 0; i < (int)X_.size(); ++i) if (enabled_[i]) queue_.push_back(i);
        queuePos_ = 0;
    }

    Vec fx(X_.size());
    for (size_t i = 0; i < X_.size(); ++i) fx[i] = X_[i].f;
    updateStop(fx);
    printBest();
}

void MTS::end() {
    if (!end_local_refine_ || !prob_ || end_local_method_.empty() || best_x_.empty()) return;
    auto refinement = localSearch(end_local_method_, best_x_);
    if (refinement.second < best_f_) {
        best_f_ = refinement.second;
        best_x_ = refinement.first;
    }
    printBest();
}

} // namespace optimsolution
