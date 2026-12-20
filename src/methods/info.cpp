#include "info.h"
#include "nature_common.h"
#include "init.h"
#include <limits>
#include <numeric>

namespace optimsolution {

void INFO::configure(const MethodConfig& mc)
{
    const int p = mc.getInt("population", 0);
    N_ = (p >= 5) ? p : 30;                               // INFO Main.m: nP = 30
    setPopulation(N_);
    paper_ = nature::lower(mc.getStr("variant", "code")) == "paper";
    local_method_ = nature::lower(mc.getStr("local_method", ""));
    if (local_method_ == "none") local_method_.clear();
    local_rate_ = std::min(1.0, std::max(0.0, mc.getDbl("local_rate", 0.0)));
}

void INFO::rankPopulation()
{
    const int N = (int)X_.size();
    std::vector<int> ind(N); std::iota(ind.begin(), ind.end(), 0);
    std::stable_sort(ind.begin(), ind.end(), [&](int a, int b) { return F_[a] < F_[b]; });
    worstX_ = X_[ind[N - 1]]; worstF_ = F_[ind[N - 1]];
    const int I = std::uniform_int_distribution<int>(2, std::min(5, N))(rng_);   // randi([2 5])
    betterX_ = X_[ind[I - 1]]; betterF_ = F_[ind[I - 1]];
}

void INFO::init()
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
    rankPopulation();
    T_ = std::max<long long>(1, (max_evals_ - N_) / std::max(1, N_));   // MaxIt
    t_ = 0;
    printBest();
}

void INFO::one_iteration()
{
    if (!prob_ || X_.empty()) return;
    const int D = prob_->dimension();
    const int N = (int)X_.size();
    const double PI = 3.141592653589793238462643383279502884;
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    std::normal_distribution<double> N01(0.0, 1.0);

    ++t_;
    const double alpha = 2.0 * std::exp(-4.0 * (double)std::min(t_, T_) / (double)T_);   // Eq. 2.1
    const double Mbest = best_f_, Mbetter = betterF_, Mworst = worstF_;
    const double e = 1e-25;

    for (int i = 0; i < N; ++i) {
        if (prob_->calls() >= max_evals_) break;
        const double del  = 2.0 * U01(rng_) * alpha - alpha;
        const double sigm = 2.0 * U01(rng_) * alpha - alpha;
        int a, b, c;
        {
            std::vector<int> q(N); std::iota(q.begin(), q.end(), 0);
            std::shuffle(q.begin(), q.end(), rng_);
            int got[3], k = 0;
            for (int v : q) { if (v == i) continue; got[k++] = v; if (k == 3) break; }
            a = got[0]; b = got[1]; c = got[2];
        }
        const double epsi = e * U01(rng_);
        const Vec& Xb = best_x_;
        // WM1 (App. A 1.1-1.5)
        Vec WM1(D), WM2(D);
        {
            const double omg = std::max(F_[a], std::max(F_[b], F_[c]));
            const double MM[3] = { F_[a] - F_[b], F_[a] - F_[c], F_[b] - F_[c] };
            double W[3], Wt = 0.0;
            for (int k = 0; k < 3; ++k) { W[k] = std::cos(MM[k] + PI) * std::exp(-MM[k] / omg); Wt += W[k]; }
            const double den = paper_ ? Wt + e : Wt + 1.0;
            for (int j = 0; j < D; ++j)
                WM1[j] = del * (W[0] * (X_[a][j] - X_[b][j]) + W[1] * (X_[a][j] - X_[c][j]) + W[2] * (X_[b][j] - X_[c][j])) / den + epsi;
        }
        // WM2 (App. A 1.6-1.10)
        {
            const double omg = std::max(Mbest, std::max(Mbetter, Mworst));
            const double MM[3] = { Mbest - Mbetter, paper_ ? Mbest - Mworst : Mbest - Mbetter, Mbetter - Mworst };
            double W[3], Wt = 0.0;
            for (int k = 0; k < 3; ++k) { W[k] = std::cos(MM[k] + PI) * std::exp(-MM[k] / omg); Wt += W[k]; }
            const double den = paper_ ? Wt + e : Wt + 1.0;
            for (int j = 0; j < D; ++j)
                WM2[j] = del * (W[0] * (Xb[j] - betterX_[j]) + W[1] * (Xb[j] - worstX_[j]) + W[2] * (betterX_[j] - worstX_[j])) / den + epsi;
        }
        const double r = paper_ ? 0.5 * U01(rng_) : 0.1 + 0.4 * U01(rng_);    // unifrnd(0.1, 0.5)
        Vec MR(D);
        for (int j = 0; j < D; ++j) MR[j] = r * WM1[j] + (1.0 - r) * WM2[j];   // Eq. 3

        // updating rule (Eq. 1); MATLAB: each rand/randn is one scalar per expression
        Vec z1(D), z2(D);
        const double s1 = paper_ ? 1.0 : U01(rng_), n1 = N01(rng_);
        const double s2 = paper_ ? 1.0 : U01(rng_), n2 = N01(rng_);
        if (U01(rng_) < 0.5) {
            for (int j = 0; j < D; ++j) {
                z1[j] = X_[i][j] + sigm * (s1 * MR[j]) + n1 * (Xb[j] - X_[a][j]) / (Mbest - F_[a] + 1.0);
                z2[j] = Xb[j]    + sigm * (s2 * MR[j]) + n2 * (X_[a][j] - X_[b][j]) / (F_[a] - F_[b] + 1.0);
            }
        } else {
            for (int j = 0; j < D; ++j) {
                z1[j] = X_[a][j]    + sigm * (s1 * MR[j]) + n1 * (X_[b][j] - X_[c][j]) / (F_[b] - F_[c] + 1.0);
                z2[j] = betterX_[j] + sigm * (s2 * MR[j]) + n2 * (X_[a][j] - X_[b][j]) / (F_[a] - F_[b] + 1.0);
            }
        }
        // vector combining (Eq. 5)
        Vec u(D);
        for (int j = 0; j < D; ++j) {
            const double mu = 0.05 * N01(rng_);
            if (U01(rng_) < 0.5) u[j] = (U01(rng_) < 0.5 ? z1[j] : z2[j]) + mu * std::fabs(z1[j] - z2[j]);
            else                 u[j] = X_[i][j];
        }
        // local search (Eq. 6)
        if (U01(rng_) < 0.5) {
            const bool L = U01(rng_) < 0.5;
            const double v1 = L ? 1.0 : 2.0 * U01(rng_);
            const double v2 = L ? U01(rng_) : 1.0;
            const double phi = U01(rng_);
            Vec Xavg(D), Xrnd(D);
            for (int j = 0; j < D; ++j) {
                Xavg[j] = (X_[a][j] + X_[b][j] + X_[c][j]) / 3.0;
                Xrnd[j] = phi * Xavg[j] + (1.0 - phi) * (phi * betterX_[j] + (1.0 - phi) * Xb[j]);
            }
            const double nScalar = N01(rng_);
            const double nk = N01(rng_);
            const bool first = U01(rng_) < 0.5;
            for (int j = 0; j < D; ++j) {
                const double Rn = L ? N01(rng_) : nScalar;
                u[j] = first ? Xb[j] + Rn * (MR[j] + nk * (Xb[j] - X_[a][j]))
                             : Xrnd[j] + Rn * (MR[j] + nk * (v1 * Xb[j] - v2 * Xrnd[j]));
            }
        }
        nature::clip(u, *prob_);
        const double fu = nature::finiteOr(prob_->evaluate(u));
        if (fu < F_[i]) {
            X_[i] = u; F_[i] = fu;
            if (fu < best_f_) { best_f_ = fu; best_x_ = u; }
        }
    }
    rankPopulation();
    if (local_rate_ > 0.0 && !local_method_.empty() && prob_->calls() < max_evals_ &&
        U01(rng_) < local_rate_) {
        auto res = localSearch(local_method_, best_x_);
        if (std::isfinite(res.second) && res.second < best_f_) { best_f_ = res.second; best_x_ = res.first; }
    }
    printBest();
    updateStop(F_);
}

} // namespace optimsolution
