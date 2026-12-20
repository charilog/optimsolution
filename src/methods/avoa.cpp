#include "avoa.h"
#include "nature_common.h"
#include "init.h"
#include <limits>

namespace optimsolution {

void AVOA::configure(const MethodConfig& mc)
{
    const int p = mc.getInt("population", 0);
    N_ = (p >= 2) ? p : 30;                               // AVOA main.m: pop_size = 30
    setPopulation(N_);
    p1_    = mc.getDbl("p1", 0.6);
    p2_    = mc.getDbl("p2", 0.4);
    p3_    = mc.getDbl("p3", 0.6);
    alpha_ = mc.getDbl("alpha", 0.8);                     // P(R = best vulture 1); betha = 1 - alpha
    gamma_ = mc.getDbl("gamma", 2.5);
    local_method_ = nature::lower(mc.getStr("local_method", ""));
    if (local_method_ == "none") local_method_.clear();
    local_rate_ = std::min(1.0, std::max(0.0, mc.getDbl("local_rate", 0.0)));
}

void AVOA::evaluateAll()
{
    for (int i = 0; i < (int)X_.size(); ++i) {
        if (prob_->calls() >= max_evals_) break;
        nature::clip(X_[i], *prob_);                            // boundaryCheck
        const double f = nature::finiteOr(prob_->evaluate(X_[i]));
        F_[i] = f;
        if (f < fb1_) { fb1_ = f; b1_ = X_[i]; }
        if (f > fb1_ && f < fb2_) { fb2_ = f; b2_ = X_[i]; }
        if (f < best_f_) { best_f_ = f; best_x_ = X_[i]; }
    }
}

void AVOA::init()
{
    if (!prob_) return;
    const int D = prob_->dimension();
    setPopulation(N_);
    Initializer ini; ini.configure(initopt_);
    X_ = ini.samplePopulation(*prob_, rng_, N_);
    const double inf = std::numeric_limits<double>::infinity();
    F_.assign(N_, inf);
    b1_.assign(D, 0.0); fb1_ = inf;                          // AVOA.m: zeros, inf
    b2_.assign(D, 0.0); fb2_ = inf;
    best_f_ = inf;
    best_x_.assign(D, 0.0);
    it_ = 0;
    T_ = std::max(1.0, (double)max_evals_ / (double)N_);
    evaluateAll();
    printBest();
}

void AVOA::one_iteration()
{
    if (!prob_ || X_.empty()) return;
    const int D = prob_->dimension();
    const int N = (int)X_.size();
    const Vec& lb = prob_->lb();
    const Vec& ub = prob_->ub();
    const double PI = 3.141592653589793238462643383279502884;
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    const double sigma = nature::mantegnaSigma(1.5);

    const double q = std::min(1.0, (double)it_ / T_);
    const double a = (-2.0 + 4.0 * U01(rng_)) *
                     (std::pow(std::sin(PI / 2.0 * q), gamma_) + std::cos(PI / 2.0 * q) - 1.0);
    const double P1 = (2.0 * U01(rng_) + 1.0) * (1.0 - q) + a;

    for (int i = 0; i < N; ++i) {
        Vec& x = X_[i];
        const double F = P1 * (2.0 * U01(rng_) - 1.0);
        const Vec& R = (U01(rng_) <= alpha_) ? b1_ : b2_;      // random_select (roulette [alpha, betha])
        if (std::fabs(F) >= 1.0) {                              // exploration.m
            if (U01(rng_) < p1_) {
                const double r = 2.0 * U01(rng_);
                for (int j = 0; j < D; ++j) x[j] = R[j] - std::fabs(r * R[j] - x[j]) * F;
            } else {
                const double r1 = U01(rng_), r2 = U01(rng_);
                for (int j = 0; j < D; ++j) x[j] = R[j] - F + r1 * ((ub[j] - lb[j]) * r2 + lb[j]);
            }
        } else if (std::fabs(F) < 0.5) {                        // exploitation.m, |F| < 0.5
            if (U01(rng_) < p2_) {
                for (int j = 0; j < D; ++j) {
                    const double A = b1_[j] - (b1_[j] * x[j]) / (b1_[j] - x[j] * x[j]) * F;
                    const double B = b2_[j] - (b2_[j] * x[j]) / (b2_[j] - x[j] * x[j]) * F;
                    x[j] = 0.5 * (A + B);
                }
            } else {
                for (int j = 0; j < D; ++j)
                    x[j] = R[j] - std::fabs(R[j] - x[j]) * F * nature::levyStep(rng_, 1.5, sigma);
            }
        } else {                                                // exploitation.m, |F| >= 0.5
            if (U01(rng_) < p3_) {
                const double r = 2.0 * U01(rng_), r2 = U01(rng_);
                for (int j = 0; j < D; ++j) x[j] = std::fabs(r * R[j] - x[j]) * (F + r2) - (R[j] - x[j]);
            } else {
                const double ra = U01(rng_), rb = U01(rng_);
                for (int j = 0; j < D; ++j) {
                    const double s1 = R[j] * (ra * x[j] / (2.0 * PI)) * std::cos(x[j]);
                    const double s2 = R[j] * (rb * x[j] / (2.0 * PI)) * std::sin(x[j]);
                    x[j] = R[j] - (s1 + s2);
                }
            }
        }
    }
    ++it_;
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
