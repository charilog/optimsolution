#include "wso.h"
#include "init.h"
#include "options.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace optimsolution {

namespace {
const double kInf = std::numeric_limits<double>::infinity();
inline double msign(double x) { return (x > 0.0) ? 1.0 : ((x < 0.0) ? -1.0 : 0.0); }   // MATLAB sign
}

void WSO::configure(const MethodConfig& mc) {
    np_cfg_ = mc.getInt("population", np_cfg_);
    fmin_   = mc.getDbl("fmin", fmin_);
    fmax_   = mc.getDbl("fmax", fmax_);
    tau_    = mc.getDbl("tau", tau_);
    a0_     = mc.getDbl("a0", a0_);
    a1_     = mc.getDbl("a1", a1_);
    a2_     = mc.getDbl("a2", a2_);
    gbest_fixed_ = (mc.getStr("gbest", gbest_fixed_ ? "fixed" : "code") == "fixed");
}

double WSO::eval(const Vec& x) {
    if (!budgetLeft()) return kInf;
    double f = prob_->evaluate(x);
    if (!std::isfinite(f)) f = kInf;
    if (f < best_f_) { best_f_ = f; best_x_ = x; }
    return f;
}

void WSO::init() {
    best_x_.clear();
    best_f_ = kInf;
    if (!prob_) return;
    D_ = prob_->dimension();
    N_ = (np_cfg_ >= 2) ? np_cfg_ : 30;
    setPopulation(N_);

    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    Initializer initSampler;
    initSampler.configure(initopt_);
    auto X0 = initSampler.samplePopulation(*prob_, rng_, N_);
    X_.clear();
    fitness_.clear();
    for (int i = 0; i < N_ && i < (int)X0.size(); ++i) {
        Vec x = X0[i];
        for (int j = 0; j < D_; ++j) x[j] = std::min(std::max(x[j], L[j]), U[j]);
        fitness_.push_back(eval(x));
        X_.push_back(std::move(x));
    }
    if ((int)X_.size() < N_) { X_.clear(); fitness_.clear(); return; }

    V_.assign(N_, Vec(D_, 0.0));
    W_ = X_;
    index0_ = 0;                                        // [fmin0,index] = min(fit)
    for (int i = 1; i < N_; ++i) if (fitness_[i] < fitness_[index0_]) index0_ = i;
    fmin0_ = fitness_[index0_];
    gbest_ = X_[index0_];

    mu_ = 2.0 / std::fabs(2.0 - tau_ - std::sqrt(tau_ * tau_ - 4.0 * tau_));
    K_ = std::max(1LL, (long long)((max_evals_ - N_) / N_));
    k_ = 0;
    updateStop(fitness_);
    printBest();
}

void WSO::one_iteration() {
    if (!prob_ || X_.empty() || !budgetLeft()) return;
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    ++k_;
    const double k = (double)k_, K = (double)K_;
    const double mv = 1.0 / (a0_ + std::exp((K / 2.0 - k) / a1_));
    const double ss = std::fabs(1.0 - std::exp(-a2_ * k / K));

    // ---- velocity
    std::vector<int> nu(N_);
    for (int i = 0; i < N_; ++i) nu[i] = std::min(N_ - 1, (int)std::floor(N_ * u01()));
    for (int i = 0; i < N_; ++i) {
        const double rr = 1.0 + u01() * (3.0 - 1.0);
        const double r1 = u01(), r2 = u01(), r3 = u01();
        const double wr = std::fabs(((2.0 * r1) - (1.0 * r2 + r3)) / rr);
        for (int j = 0; j < D_; ++j)
            V_[i][j] = mu_ * V_[i][j] + wr * (W_[nu[i]][j] - X_[i][j]);
    }

    // ---- position (wavy motion or return of the violated coordinates)
    const double f = fmin_ + (fmax_ - fmin_) / (fmax_ + fmin_);
    for (int i = 0; i < N_; ++i) {
        if (u01() < mv) {
            for (int j = 0; j < D_; ++j) {
                const bool a = X_[i][j] > U[j], b = X_[i][j] < L[j];
                if (a != b) X_[i][j] = a ? U[j] : L[j];        // X.*(~wo) + ub.*a + lb.*b
            }
        } else {
            for (int j = 0; j < D_; ++j) X_[i][j] += V_[i][j] / f;
        }
    }

    // ---- fishing school
    for (int i = 0; i < N_; ++i)
        for (int j = 0; j < D_; ++j) {
            if (!(u01() < ss)) continue;
            const double Dist = std::fabs(u01() * (gbest_[j] - 1.0 * X_[i][j]));
            const double r = u01();
            const double p = gbest_[j] + r * Dist * msign(u01() - 0.5);
            if (i == 0) X_[i][j] = p;
            else        X_[i][j] = (p + X_[i - 1][j]) / 2.0 * u01();
        }

    // ---- evaluation of the sharks inside the box
    for (int i = 0; i < N_; ++i) {
        bool inside = true;
        for (int j = 0; j < D_; ++j) {
            if (!std::isfinite(X_[i][j]) || !std::isfinite(V_[i][j])) {
                X_[i][j] = 0.5 * (L[j] + U[j]);
                V_[i][j] = 0.0;
            }
            if (!(X_[i][j] >= L[j] && X_[i][j] <= U[j])) inside = false;
        }
        if (!inside) continue;
        if (!budgetLeft()) break;
        const double fit = eval(X_[i]);
        if (fit < fitness_[i]) { W_[i] = X_[i]; fitness_[i] = fit; }
        if (fitness_[i] < fmin0_) {
            fmin0_ = fitness_[i];
            gbest_ = W_[gbest_fixed_ ? i : index0_];       // code: wbest(index,:)
        }
    }

    updateStop(fitness_);
    printBest();
}

void WSO::end() {
    if (!end_local_refine_ || !prob_ || end_local_method_.empty() || best_x_.empty()) return;
    auto res = localSearch(end_local_method_, best_x_);
    if (!res.first.empty() && std::isfinite(res.second) && res.second < best_f_) {
        best_f_ = res.second;
        best_x_ = res.first;
    }
    printBest();
}

} // namespace optimsolution
