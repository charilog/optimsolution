#include "golf.h"
#include "nature_common.h"
#include "init.h"
#include <limits>

namespace optimsolution {

void GolfOA::configure(const MethodConfig& mc)
{
    const int p = mc.getInt("population", 0);
    N_ = (p >= 2) ? p : 30;                               // GOA main.m: SearchAgents = 30
    setPopulation(N_);
    box_clip_ = mc.getInt("local_box_clip", 1) != 0;
    local_method_ = nature::lower(mc.getStr("local_method", ""));
    if (local_method_ == "none") local_method_.clear();
    local_rate_ = std::min(1.0, std::max(0.0, mc.getDbl("local_rate", 0.0)));
}

void GolfOA::init()
{
    if (!prob_) return;
    const int D = prob_->dimension();
    setPopulation(N_);
    Initializer ini; ini.configure(initopt_);
    X_ = ini.samplePopulation(*prob_, rng_, N_);
    F_.assign(N_, std::numeric_limits<double>::infinity());
    best_f_ = std::numeric_limits<double>::infinity();
    best_x_.assign(D, 0.0);
    for (int i = 0; i < N_ && prob_->calls() < max_evals_; ++i) {
        nature::clip(X_[i], *prob_);
        F_[i] = nature::finiteOr(prob_->evaluate(X_[i]));
        if (F_[i] < best_f_) { best_f_ = F_[i]; best_x_ = X_[i]; }
    }
    t_ = 1;
    printBest();
}

void GolfOA::evalGreedy(int i, Vec& y)
{
    nature::clip(y, *prob_);
    const double f = nature::finiteOr(prob_->evaluate(y));
    if (f < F_[i]) {
        F_[i] = f; X_[i] = y;
        if (f < best_f_) { best_f_ = f; best_x_ = y; }
    }
}

void GolfOA::one_iteration()
{
    if (!prob_ || X_.empty()) return;
    const int D = prob_->dimension();
    const int N = (int)X_.size();
    const Vec& lb = prob_->lb();
    const Vec& ub = prob_->ub();
    std::uniform_real_distribution<double> U01(0.0, 1.0);

    int b = 0;
    for (int i = 1; i < N; ++i) if (F_[i] < F_[b]) b = i;
    const Vec xb = X_[b];                                           // Xbest of this generation

    Vec y(D);
    for (int i = 0; i < N; ++i) {                                   // phase 1
        if (prob_->calls() >= max_evals_) break;
        if (U01(rng_) < 0.5) {
            const double I = std::round(1.0 + U01(rng_)), r = U01(rng_);
            for (int j = 0; j < D; ++j) y[j] = X_[i][j] + r * (xb[j] - I * X_[i][j]);
        } else {
            for (int j = 0; j < D; ++j) {
                const double I = std::round(1.0 + U01(rng_));
                y[j] = X_[i][j] + U01(rng_) * (xb[j] - I * X_[i][j]);    // Eq. 4
            }
        }
        evalGreedy(i, y);
    }
    const double t = (double)t_;
    for (int i = 0; i < N; ++i) {                                   // phase 2
        if (prob_->calls() >= max_evals_) break;
        const double r1 = U01(rng_), r2 = U01(rng_);
        for (int j = 0; j < D; ++j) {
            const double lt = lb[j] / t, ut = ub[j] / t;
            y[j] = X_[i][j] + (1.0 - 2.0 * r1) * (lt + r2 * (ut - lt));   // Eq. 6
            if (box_clip_) y[j] = std::min(std::max(y[j], lt), ut);
        }
        evalGreedy(i, y);
    }
    ++t_;

    if (local_rate_ > 0.0 && !local_method_.empty() && prob_->calls() < max_evals_ &&
        U01(rng_) < local_rate_) {
        auto res = localSearch(local_method_, best_x_);
        if (std::isfinite(res.second) && res.second < best_f_) { best_f_ = res.second; best_x_ = res.first; }
    }
    printBest();
    updateStop(F_);
}

} // namespace optimsolution
