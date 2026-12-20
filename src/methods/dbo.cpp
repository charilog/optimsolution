#include "dbo.h"
#include "nature_common.h"
#include "init.h"
#include <limits>

namespace optimsolution {

void DBO::configure(const MethodConfig& mc)
{
    const int p = mc.getInt("population", 0);
    N_ = (p >= 4) ? p : 30;                               // paper and DBO main.m: 30
    setPopulation(N_);
    code_ = nature::lower(mc.getStr("variant", "paper")) == "code";
    k_      = mc.getDbl("k", 0.1);                        // Eq. 1, recommended (Sec. 3.5)
    b_      = mc.getDbl("b", 0.3);
    S_      = mc.getDbl("S", 0.5);                        // Eq. 7
    lambda_ = mc.getDbl("lambda", 0.1);                   // Algorithm 1 (DBO.m: a > 0.1)
    local_method_ = nature::lower(mc.getStr("local_method", ""));
    if (local_method_ == "none") local_method_.clear();
    local_rate_ = std::min(1.0, std::max(0.0, mc.getDbl("local_rate", 0.0)));
}

void DBO::init()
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
    PX_ = X_; PF_ = F_; XX_ = PX_;
    gbest_ = best_x_; fgbest_ = best_f_;
    t_ = 1;
    T_ = std::max(1.0, (double)(max_evals_ - N_) / (double)N_);
    printBest();
}

// DBO.m's Bounds(): lower first, then upper (so Lb > Ub returns Ub).
static inline double boundsMat(double s, double L, double U)
{
    if (s < L) s = L;
    if (s > U) s = U;
    return s;
}

void DBO::one_iteration()
{
    if (!prob_ || X_.empty()) return;
    const int D = prob_->dimension();
    const int N = (int)X_.size();
    const Vec& lb = prob_->lb();
    const Vec& ub = prob_->ub();
    const double PI = 3.141592653589793238462643383279502884;
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    std::normal_distribution<double> N01(0.0, 1.0);
    std::uniform_int_distribution<int> Udeg(1, 180);              // randperm(180,1)

    const int pNum = std::max(1, (int)std::lround(0.2 * N));
    const int e1 = std::max(pNum, (int)std::lround(12.0 * N / 30.0));
    const int e2 = std::max(e1, (int)std::lround(19.0 * N / 30.0));

    int w = 0;
    for (int i = 1; i < N; ++i) if (F_[i] > F_[w]) w = i;
    const Vec worse = X_[w];                                      // X^w

    std::vector<char> done(N, 0);
    auto evalAt = [&](int i) {
        nature::clip(X_[i], *prob_);
        F_[i] = nature::finiteOr(prob_->evaluate(X_[i]));
        done[i] = 1;
    };

    // ball-rolling beetles
    const double deltaGen = U01(rng_);                            // DBO.m: one r2 per generation
    for (int i = 0; i < pNum; ++i) {
        if (prob_->calls() >= max_evals_) break;
        const double delta = code_ ? deltaGen : U01(rng_);        // Algorithm 4: per beetle
        if (delta < 0.9) {
            const double alpha = (U01(rng_) > lambda_) ? 1.0 : -1.0;          // Algorithm 1
            for (int j = 0; j < D; ++j)
                X_[i][j] = PX_[i][j] + b_ * std::fabs(PX_[i][j] - worse[j]) + alpha * k_ * XX_[i][j];   // Eq. 1
        } else {
            const int aaa = Udeg(rng_);
            if (!code_ && (aaa == 90 || aaa == 180)) {
                X_[i] = PX_[i];                                   // Algorithm 2: not updated
            } else {
                const double tn = std::tan(aaa * PI / 180.0);
                for (int j = 0; j < D; ++j)
                    X_[i][j] = PX_[i][j] + tn * std::fabs(PX_[i][j] - XX_[i][j]);   // Eq. 2
            }
        }
        evalAt(i);
    }

    int bi = 0;
    for (int i = 1; i < N; ++i) if (F_[i] < F_[bi]) bi = i;
    const Vec bestXX = X_[bi];                                    // X*
    const double R = 1.0 - std::min(1.0, (double)t_ / T_);
    Vec L1(D), U1(D), L2(D), U2(D);
    for (int j = 0; j < D; ++j) {
        L1[j] = boundsMat(bestXX[j] * (1.0 - R), lb[j], ub[j]);   // Eq. 3
        U1[j] = boundsMat(bestXX[j] * (1.0 + R), lb[j], ub[j]);
        L2[j] = boundsMat(gbest_[j] * (1.0 - R), lb[j], ub[j]);   // Eq. 5
        U2[j] = boundsMat(gbest_[j] * (1.0 + R), lb[j], ub[j]);
    }
    for (int i = pNum; i < e1; ++i) {                             // brood balls, Eq. 4
        if (prob_->calls() >= max_evals_) break;
        for (int j = 0; j < D; ++j) {
            const double v = bestXX[j] + U01(rng_) * (PX_[i][j] - L1[j]) + U01(rng_) * (PX_[i][j] - U1[j]);
            X_[i][j] = boundsMat(v, L1[j], U1[j]);
        }
        evalAt(i);
    }
    for (int i = e1; i < e2; ++i) {                               // small beetles, Eq. 6
        if (prob_->calls() >= max_evals_) break;
        const double C1 = N01(rng_);
        for (int j = 0; j < D; ++j)
            X_[i][j] = PX_[i][j] + C1 * (PX_[i][j] - L2[j]) + U01(rng_) * (PX_[i][j] - U2[j]);
        evalAt(i);
    }
    for (int i = e2; i < N; ++i) {                                // thieves, Eq. 7
        if (prob_->calls() >= max_evals_) break;
        for (int j = 0; j < D; ++j)
            X_[i][j] = gbest_[j] + S_ * N01(rng_) *
                       (std::fabs(PX_[i][j] - bestXX[j]) + std::fabs(PX_[i][j] - gbest_[j]));
        evalAt(i);
    }

    XX_ = PX_;
    for (int i = 0; i < N; ++i) {
        if (!done[i]) continue;                                   // budget ran out before it was evaluated
        if (F_[i] < PF_[i]) { PF_[i] = F_[i]; PX_[i] = X_[i]; }
        if (PF_[i] < fgbest_) { fgbest_ = PF_[i]; gbest_ = PX_[i]; }
        if (F_[i] < best_f_) { best_f_ = F_[i]; best_x_ = X_[i]; }
    }
    for (int i = 0; i < N; ++i) if (!done[i]) F_[i] = PF_[i];    // keep (x, f) pairs consistent
    for (int i = 0; i < N; ++i) if (!done[i]) X_[i] = PX_[i];
    ++t_;

    if (local_rate_ > 0.0 && !local_method_.empty() && prob_->calls() < max_evals_ &&
        U01(rng_) < local_rate_) {
        auto res = localSearch(local_method_, best_x_);
        if (std::isfinite(res.second) && res.second < best_f_) { best_f_ = res.second; best_x_ = res.first; }
    }
    printBest();
    updateStop(PF_);
}

} // namespace optimsolution
