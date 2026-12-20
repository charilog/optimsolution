#include "ao.h"
#include "nature_common.h"
#include "init.h"
#include <limits>

namespace optimsolution {

void AO::configure(const MethodConfig& mc)
{
    const int p = mc.getInt("population", 0);
    N_ = (p >= 4) ? p : 30;                               // paper: 30 search agents
    setPopulation(N_);
    code_ = nature::lower(mc.getStr("variant", "code")) != "paper";   // default: AO.m
    // variant defaults: paper (U = 0.00565, s = 0.01) / AO.m (u = .0265, no s)
    U_ = code_ ? 0.0265 : 0.00565;
    s_ = code_ ? 1.0    : 0.01;
    r1_ = 10.0;
    alpha_ = mc.getDbl("alpha", 0.1);
    delta_ = mc.getDbl("delta", 0.1);
    omega_ = mc.getDbl("omega", 0.005);
    beta_  = mc.getDbl("levy_beta", 1.5);
    if (!(beta_ > 0.0 && beta_ < 2.0)) beta_ = 1.5;
    if (!mc.getStr("U", "").empty())      U_  = mc.getDbl("U", U_);
    if (!mc.getStr("r1", "").empty())     r1_ = mc.getDbl("r1", r1_);
    if (!mc.getStr("levy_s", "").empty()) s_  = mc.getDbl("levy_s", s_);
    local_method_ = nature::lower(mc.getStr("local_method", ""));
    if (local_method_ == "none") local_method_.clear();
    local_rate_ = std::min(1.0, std::max(0.0, mc.getDbl("local_rate", 0.0)));
}

void AO::init()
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
    T_ = std::max<long long>(2, (max_evals_ - N_) / std::max(1, N_));   // N evaluations per iteration
    t_ = 0;
    printBest();
}

void AO::one_iteration()
{
    if (!prob_ || X_.empty()) return;
    const int D = prob_->dimension();
    const int N = (int)X_.size();
    const Vec& lb = prob_->lb();
    const Vec& ub = prob_->ub();
    const double PI = 3.141592653589793238462643383279502884;
    std::uniform_real_distribution<double> U01(0.0, 1.0);

    ++t_;
    const double t = (double)std::min(t_, T_), T = (double)T_;
    const double G2 = 2.0 * (1.0 - t / T);                                   // Eq. 17
    const double sigma = nature::mantegnaSigma(beta_);
    auto drawQF = [&]() { return std::pow(t, (2.0 * U01(rng_) - 1.0) / ((1.0 - T) * (1.0 - T))); };  // Eq. 15
    auto levy = [&]() { return s_ * nature::levyStep(rng_, beta_, sigma); };                         // Eq. 6

    // spiral (Eq. 8-12), one value per dimension D1 = 1..Dim
    Vec sx(D), sy(D);
    for (int j = 0; j < D; ++j) {
        const double D1 = (double)(j + 1);
        const double r = r1_ + U_ * D1;
        const double th = -omega_ * D1 + 3.0 * PI / 2.0;
        sx[j] = r * std::sin(th);
        sy[j] = r * std::cos(th);
    }
    auto populationMean = [&]() {                                            // Eq. 4
        Vec m(D, 0.0);
        for (int i = 0; i < N; ++i) for (int j = 0; j < D; ++j) m[j] += X_[i][j];
        for (int j = 0; j < D; ++j) m[j] /= N;
        return m;
    };

    // code variant: G1 and QF once per iteration, Xbest fixed for the iteration
    double G1 = 2.0 * U01(rng_) - 1.0;                                       // Eq. 16
    double QF = drawQF();
    const Vec XbIter = best_x_;

    Vec xn(D);
    for (int i = 0; i < N; ++i) {
        if (prob_->calls() >= max_evals_) break;
        if (!code_) { G1 = 2.0 * U01(rng_) - 1.0; QF = drawQF(); }          // Algorithm 1, line 9
        const Vec& Xb = code_ ? XbIter : best_x_;
        if (t <= (2.0 / 3.0) * T) {
            if (U01(rng_) < 0.5) {                                           // Eq. 3
                const double r = U01(rng_);
                if (code_) {
                    double mi = 0.0;
                    for (int j = 0; j < D; ++j) mi += X_[i][j];
                    mi /= D;                                                 // mean(X(i,:)) in AO.m
                    for (int j = 0; j < D; ++j) xn[j] = Xb[j] * (1.0 - t / T) + (mi - Xb[j]) * r;
                } else {
                    const Vec XM = populationMean();
                    for (int j = 0; j < D; ++j) xn[j] = Xb[j] * (1.0 - t / T) + (XM[j] - Xb[j] * r);
                }
            } else {                                                         // Eq. 5
                const int R = std::min(N - 1, (int)std::floor(N * U01(rng_)));
                const Vec XR = X_[R];
                const double r = U01(rng_);
                for (int j = 0; j < D; ++j) xn[j] = Xb[j] * levy() + XR[j] + (sy[j] - sx[j]) * r;
            }
        } else {
            if (U01(rng_) < 0.5) {                                           // Eq. 13
                const Vec XM = populationMean();
                const double ra = U01(rng_), rb = U01(rng_);
                for (int j = 0; j < D; ++j)
                    xn[j] = (Xb[j] - XM[j]) * alpha_ - ra + ((ub[j] - lb[j]) * rb + lb[j]) * delta_;
            } else {                                                         // Eq. 14
                const double ra = U01(rng_), rb = U01(rng_);
                for (int j = 0; j < D; ++j)
                    xn[j] = QF * Xb[j] - (G1 * X_[i][j] * ra) - G2 * levy() + rb * G1;
            }
        }
        nature::clip(xn, *prob_);
        const double fn = nature::finiteOr(prob_->evaluate(xn));
        if (fn < F_[i]) {                                                    // greedy (Algorithm 1)
            X_[i] = xn; F_[i] = fn;
            if (fn < best_f_) { best_f_ = fn; best_x_ = xn; }
        }
    }
    if (local_rate_ > 0.0 && !local_method_.empty() && prob_->calls() < max_evals_ &&
        U01(rng_) < local_rate_) {
        auto r = localSearch(local_method_, best_x_);
        if (std::isfinite(r.second) && r.second < best_f_) { best_f_ = r.second; best_x_ = r.first; }
    }
    printBest();
    updateStop(F_);
}

} // namespace optimsolution
