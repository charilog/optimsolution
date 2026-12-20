#include "rime.h"
#include "nature_common.h"
#include "init.h"
#include <limits>

namespace optimsolution {

void RIME::configure(const MethodConfig& mc)
{
    const int p = mc.getInt("population", 0);
    N_ = (p >= 4) ? p : 30;                               // RIME main.m: N = 30
    setPopulation(N_);
    W_ = mc.getDbl("W", 5.0);                             // soft-rime parameter (Sec. 4.3.1)
    if (!(W_ > 0.0)) W_ = 5.0;
    local_method_ = nature::lower(mc.getStr("local_method", ""));
    if (local_method_ == "none") local_method_.clear();
    local_rate_ = std::min(1.0, std::max(0.0, mc.getDbl("local_rate", 0.0)));
}

void RIME::init()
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
    printBest();
}

void RIME::one_iteration()
{
    if (!prob_ || X_.empty()) return;
    const int D = prob_->dimension();
    const int N = (int)X_.size();
    const Vec& lb = prob_->lb();
    const Vec& ub = prob_->ub();
    const double PI = 3.141592653589793238462643383279502884;
    std::uniform_real_distribution<double> U01(0.0, 1.0);

    const double FEs = (double)prob_->calls(), MaxFEs = (double)max_evals_;
    const double RimeFactor = (U01(rng_) - 0.5) * 2.0 * std::cos(PI * FEs / (MaxFEs / 10.0)) *
                              (1.0 - std::round(FEs * W_ / MaxFEs) / W_);
    const double E = std::sqrt(std::min(1.0, FEs / MaxFEs));                 // Eq. 6
    double nrm = 0.0;
    for (double f : F_) nrm += f * f;
    nrm = std::sqrt(nrm);                                                    // normr

    const Vec best = best_x_;
    std::vector<Vec> NX = X_;
    for (int i = 0; i < N; ++i) {
        const double ni = (nrm > 0.0) ? F_[i] / nrm : 0.0;
        for (int j = 0; j < D; ++j) {
            if (U01(rng_) < E) NX[i][j] = best[j] + RimeFactor * ((ub[j] - lb[j]) * U01(rng_) + lb[j]);   // Eq. 3
            if (U01(rng_) < ni) NX[i][j] = best[j];                                                       // Eq. 7
        }
    }
    for (int i = 0; i < N; ++i) {
        if (prob_->calls() >= max_evals_) break;
        nature::clip(NX[i], *prob_);
        const double f = nature::finiteOr(prob_->evaluate(NX[i]));
        if (f < F_[i]) {                                                     // positive greedy selection
            F_[i] = f; X_[i] = NX[i];
            if (f < best_f_) { best_f_ = f; best_x_ = X_[i]; }
        }
    }
    if (local_rate_ > 0.0 && !local_method_.empty() && prob_->calls() < max_evals_ &&
        U01(rng_) < local_rate_) {
        auto res = localSearch(local_method_, best_x_);
        if (std::isfinite(res.second) && res.second < best_f_) { best_f_ = res.second; best_x_ = res.first; }
    }
    printBest();
    updateStop(F_);
}

} // namespace optimsolution
