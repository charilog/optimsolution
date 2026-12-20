#include "gjo.h"
#include "nature_common.h"
#include "init.h"
#include <limits>

namespace optimsolution {

void GJO::configure(const MethodConfig& mc)
{
    const int p = mc.getInt("population", 0);
    N_ = (p >= 2) ? p : 50;                               // GJO main.m: SearchAgents_no = 50
    setPopulation(N_);
    local_method_ = nature::lower(mc.getStr("local_method", ""));
    if (local_method_ == "none") local_method_.clear();
    local_rate_ = std::min(1.0, std::max(0.0, mc.getDbl("local_rate", 0.0)));
}

// One pass of GJO.m's evaluation loop: clip, evaluate, update male / female.
void GJO::evaluateAll()
{
    for (int i = 0; i < (int)X_.size(); ++i) {
        if (prob_->calls() >= max_evals_) break;
        nature::clip(X_[i], *prob_);
        const double f = nature::finiteOr(prob_->evaluate(X_[i]));
        F_[i] = f;
        if (f < fmale_) { fmale_ = f; male_ = X_[i]; }
        if (f > fmale_ && f < ffemale_) { ffemale_ = f; female_ = X_[i]; }
        if (f < best_f_) { best_f_ = f; best_x_ = X_[i]; }
    }
}

void GJO::init()
{
    if (!prob_) return;
    const int D = prob_->dimension();
    setPopulation(N_);
    Initializer ini; ini.configure(initopt_);
    X_ = ini.samplePopulation(*prob_, rng_, N_);
    F_.assign(N_, std::numeric_limits<double>::infinity());
    const double inf = std::numeric_limits<double>::infinity();
    male_.assign(D, 0.0);   fmale_ = inf;                 // GJO.m: zeros(1,dim), inf
    female_.assign(D, 0.0); ffemale_ = inf;
    best_f_ = inf;
    best_x_.assign(D, 0.0);
    l_ = 0;
    T_ = std::max(1.0, (double)max_evals_ / (double)N_);  // evaluation passes (Max_iter)
    evaluateAll();
    printBest();
}

void GJO::one_iteration()
{
    if (!prob_ || X_.empty()) return;
    const int D = prob_->dimension();
    const int N = (int)X_.size();
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    const double sigma = nature::mantegnaSigma(1.5);

    const double E1 = 1.5 * (1.0 - std::min(1.0, (double)l_ / T_));
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < D; ++j) {
            const double RL = 0.05 * nature::levyStep(rng_, 1.5, sigma);   // RL(i,j)
            const double E = E1 * (2.0 * U01(rng_) - 1.0);                // evading energy
            const double x = X_[i][j];
            double Dm, Df;
            if (std::fabs(E) < 1.0) {                                     // exploitation
                Dm = std::fabs(RL * male_[j] - x);
                Df = std::fabs(RL * female_[j] - x);
            } else {                                                      // exploration
                Dm = std::fabs(male_[j] - RL * x);
                Df = std::fabs(female_[j] - RL * x);
            }
            const double Y1 = male_[j] - E * Dm;
            const double Y2 = female_[j] - E * Df;
            X_[i][j] = 0.5 * (Y1 + Y2);
        }
    }
    ++l_;
    evaluateAll();

    if (local_rate_ > 0.0 && !local_method_.empty() && prob_->calls() < max_evals_ &&
        U01(rng_) < local_rate_) {
        auto res = localSearch(local_method_, best_x_);
        if (std::isfinite(res.second) && res.second < best_f_) { best_f_ = res.second; best_x_ = res.first; }
    }
    printBest();
    updateStop(F_);
}

} // namespace optimsolution
