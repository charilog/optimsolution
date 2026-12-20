#include "ssa.h"
#include "nature_common.h"
#include "init.h"
#include <limits>

namespace optimsolution {

void SSA::configure(const MethodConfig& mc)
{
    // population = 0: 30 search agents, the setting of the paper's experiments.
    const int p = mc.getInt("population", 0);
    N_ = (p >= 4) ? p : 30;
    setPopulation(N_);
    const std::string v = nature::lower(mc.getStr("variant", "paper"));
    codeVariant_ = (v == "code");
    local_method_ = nature::lower(mc.getStr("local_method", ""));
    if (local_method_ == "none") local_method_.clear();
    local_rate_ = std::min(1.0, std::max(0.0, mc.getDbl("local_rate", 0.0)));
}

void SSA::init()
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
    // Max_iter of the reference code counts the initialisation as iteration 1
    // and runs l = 2..Max_iter, each iteration costing N evaluations.
    L_ = std::max<long long>(2, max_evals_ / std::max(1, N_));
    l_ = 1;
    printBest();
}

void SSA::one_iteration()
{
    if (!prob_ || X_.empty()) return;
    const int D = prob_->dimension();
    const int N = (int)X_.size();
    const Vec& lb = prob_->lb();
    const Vec& ub = prob_->ub();
    std::uniform_real_distribution<double> U01(0.0, 1.0);

    ++l_;
    const double ratio = (double)std::min(l_, L_) / (double)L_;
    const double c1 = 2.0 * std::exp(-(4.0 * ratio) * (4.0 * ratio));      // Eq. 3.2

    const int nLead = codeVariant_ ? std::max(1, N / 2) : 1;
    const Vec food = best_x_;
    for (int i = 0; i < N; ++i) {
        if (i < nLead) {                                                      // Eq. 3.1
            for (int j = 0; j < D; ++j) {
                const double c2 = U01(rng_);
                const double c3 = U01(rng_);
                const double step = c1 * ((ub[j] - lb[j]) * c2 + lb[j]);
                X_[i][j] = (c3 < 0.5) ? food[j] + step : food[j] - step;
            }
        } else {                                                              // Eq. 3.4
            for (int j = 0; j < D; ++j) X_[i][j] = 0.5 * (X_[i][j] + X_[i - 1][j]);
        }
    }
    for (int i = 0; i < N; ++i) {
        if (prob_->calls() >= max_evals_) break;
        nature::clip(X_[i], *prob_);
        F_[i] = nature::finiteOr(prob_->evaluate(X_[i]));
        if (F_[i] < best_f_) { best_f_ = F_[i]; best_x_ = X_[i]; }
    }
    // Optional framework extension (not in the paper): local search on the food.
    if (local_rate_ > 0.0 && !local_method_.empty() && prob_->calls() < max_evals_ &&
        U01(rng_) < local_rate_) {
        auto r = localSearch(local_method_, best_x_);
        if (std::isfinite(r.second) && r.second < best_f_) { best_f_ = r.second; best_x_ = r.first; }
    }
    printBest();
    updateStop(F_);
}

} // namespace optimsolution
