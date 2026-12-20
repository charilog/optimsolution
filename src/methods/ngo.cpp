#include "ngo.h"
#include "nature_common.h"
#include "init.h"
#include <limits>

namespace optimsolution {

void NGO::configure(const MethodConfig& mc)
{
    const int p = mc.getInt("population", 0);
    N_ = (p >= 2) ? p : 30;                               // NGO main.m: SearchAgents = 30
    setPopulation(N_);
    local_method_ = nature::lower(mc.getStr("local_method", ""));
    if (local_method_ == "none") local_method_.clear();
    local_rate_ = std::min(1.0, std::max(0.0, mc.getDbl("local_rate", 0.0)));
}

void NGO::init()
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
    T_ = std::max(1.0, (double)(max_evals_ - N_) / (2.0 * N_));
    printBest();
}

void NGO::evalGreedy(int i, Vec& y)
{
    nature::clip(y, *prob_);
    const double f = nature::finiteOr(prob_->evaluate(y));
    if (f < F_[i]) {
        F_[i] = f; X_[i] = y;
        if (f < best_f_) { best_f_ = f; best_x_ = y; }
    }
}

void NGO::one_iteration()
{
    if (!prob_ || X_.empty()) return;
    const int D = prob_->dimension();
    const int N = (int)X_.size();
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    std::uniform_int_distribution<int> UI(0, N - 1);

    const double R = 0.02 * (1.0 - std::min(1.0, (double)t_ / T_));   // Eq. 6
    Vec y(D);
    for (int i = 0; i < N; ++i) {
        if (prob_->calls() >= max_evals_) break;
        // phase 1: prey identification
        const double I = std::round(1.0 + U01(rng_));
        const int k = UI(rng_);
        const Vec P = X_[k];                                        // Eq. 3
        const double FP = F_[k];
        if (F_[i] > FP) for (int j = 0; j < D; ++j) y[j] = X_[i][j] + U01(rng_) * (P[j] - I * X_[i][j]);
        else            for (int j = 0; j < D; ++j) y[j] = X_[i][j] + U01(rng_) * (X_[i][j] - P[j]);   // Eq. 4
        evalGreedy(i, y);
        if (prob_->calls() >= max_evals_) break;
        // phase 2: chase and escape
        for (int j = 0; j < D; ++j) y[j] = X_[i][j] + (-R + 2.0 * R * U01(rng_)) * X_[i][j];   // Eq. 7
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
