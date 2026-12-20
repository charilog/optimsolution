#include "rsa.h"
#include "nature_common.h"
#include "init.h"
#include <limits>

namespace optimsolution {

void RSA::configure(const MethodConfig& mc)
{
    const int p = mc.getInt("population", 0);
    N_ = (p >= 2) ? p : 30;                               // paper Sec. 3: 30 crocodiles
    setPopulation(N_);
    code_ = nature::lower(mc.getStr("variant", "code")) != "paper";
    alpha_ = mc.getDbl("alpha", 0.1);                     // paper and RSA.m
    beta_  = code_ ? 0.005 : 0.1;                         // RSA.m 0.005, paper 0.1
    if (!mc.getStr("beta", "").empty()) beta_ = mc.getDbl("beta", beta_);
    local_method_ = nature::lower(mc.getStr("local_method", ""));
    if (local_method_ == "none") local_method_.clear();
    local_rate_ = std::min(1.0, std::max(0.0, mc.getDbl("local_rate", 0.0)));
}

void RSA::init()
{
    if (!prob_) return;
    const int D = prob_->dimension();
    setPopulation(N_);
    Initializer ini; ini.configure(initopt_);
    X_ = ini.samplePopulation(*prob_, rng_, N_);
    const double inf = std::numeric_limits<double>::infinity();
    F_.assign(N_, inf);
    best_.assign(D, 0.0); fbest_ = inf;
    best_f_ = inf;
    best_x_.assign(D, 0.0);
    for (int i = 0; i < N_ && prob_->calls() < max_evals_; ++i) {
        nature::clip(X_[i], *prob_);
        F_[i] = nature::finiteOr(prob_->evaluate(X_[i]));
        if (F_[i] < fbest_) { fbest_ = F_[i]; best_ = X_[i]; }
    }
    best_f_ = fbest_; best_x_ = best_;
    t_ = 1;
    const int perGen = code_ ? std::max(1, N_ - 1) : N_;
    T_ = std::max(1.0, (double)(max_evals_ - N_) / (double)perGen);
    printBest();
}

void RSA::one_iteration()
{
    if (!prob_ || X_.empty()) return;
    const int D = prob_->dimension();
    const int N = (int)X_.size();
    const Vec& lb = prob_->lb();
    const Vec& ub = prob_->ub();
    const double eps = std::numeric_limits<double>::epsilon();   // MATLAB eps
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    std::normal_distribution<double> N01(0.0, 1.0);
    std::uniform_int_distribution<int> UI(0, N - 1);
    std::uniform_int_distribution<int> U3(-1, 1);

    const double t = (double)t_, T = T_;
    const double r3 = code_ ? N01(rng_) : (double)U3(rng_);
    const double ES = 2.0 * r3 * (1.0 - std::min(1.0, t / T));   // Eq. 6

    Vec y(D);
    for (int i = code_ ? 1 : 0; i < N; ++i) {                 // RSA.m: for i = 2:N
        if (prob_->calls() >= max_evals_) break;
        double m = 0.0;
        for (int j = 0; j < D; ++j) m += X_[i][j];
        m /= D;                                                // Eq. 8
        for (int j = 0; j < D; ++j) {
            const double bj = best_[j];
            const double xr2 = X_[UI(rng_)][j];
            const double R = code_ ? bj - xr2 / (bj + eps)     // RSA.m (precedence)
                                   : (bj - xr2) / (bj + eps);  // Eq. 5
            const double P = alpha_ + (X_[i][j] - m) / (bj * (ub[j] - lb[j]) + eps);   // Eq. 7
            const double Eta = bj * P;                         // Eq. 4
            if (t < T / 4.0)
                y[j] = code_ ? bj - Eta * beta_ - R * U01(rng_)
                             : bj * (-Eta) * beta_ - R * U01(rng_);                // Eq. 3 (high walking)
            else if (t < 2.0 * T / 4.0)
                y[j] = bj * X_[UI(rng_)][j] * ES * U01(rng_);                     // Eq. 3 (belly walking)
            else if (t < 3.0 * T / 4.0)
                y[j] = bj * P * U01(rng_);                                         // Eq. 9 (coordination)
            else
                y[j] = bj - Eta * eps - R * U01(rng_);                             // Eq. 9 (cooperation)
        }
        nature::clip(y, *prob_);
        const double f = nature::finiteOr(prob_->evaluate(y));
        if (f < F_[i]) { F_[i] = f; X_[i] = y; }
        if (F_[i] < fbest_) { fbest_ = F_[i]; best_ = X_[i]; }
        if (f < best_f_) { best_f_ = f; best_x_ = y; }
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
