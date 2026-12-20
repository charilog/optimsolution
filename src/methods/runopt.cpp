#include "runopt.h"
#include "nature_common.h"
#include "init.h"
#include <limits>
#include <numeric>

namespace optimsolution {

void RUN::configure(const MethodConfig& mc)
{
    const int p = mc.getInt("population", 0);
    N_ = (p >= 5) ? p : 50;                               // RUN Main.m: nP = 50 (needs >= 4)
    setPopulation(N_);
    fixed_ = nature::lower(mc.getStr("variant", "code")) == "fixed";
    local_method_ = nature::lower(mc.getStr("local_method", ""));
    if (local_method_ == "none") local_method_.clear();
    local_rate_ = std::min(1.0, std::max(0.0, mc.getDbl("local_rate", 0.0)));
}

double RUN::evalPoint(Vec& x)
{
    nature::clip(x, *prob_);
    const double f = nature::finiteOr(prob_->evaluate(x));
    if (f < best_f_) { best_f_ = f; best_x_ = x; }
    return f;
}

// RndX: three distinct indices different from i
void RUN::triple(int i, int& A, int& B, int& C)
{
    const int N = (int)X_.size();
    std::vector<int> q(N); std::iota(q.begin(), q.end(), 0);
    std::shuffle(q.begin(), q.end(), rng_);
    int got[3], k = 0;
    for (int v : q) { if (v == i) continue; got[k++] = v; if (k == 3) break; }
    A = got[0]; B = got[1]; C = got[2];
}

// RungeKutta.m
Vec RUN::rungeKutta(const Vec& XB, const Vec& XW, const Vec& DelX)
{
    const int D = (int)XB.size();
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    const double C = (U01(rng_) < 0.5 ? 1.0 : 2.0) * (1.0 - U01(rng_));   // randi([1 2]) * (1 - rand)
    Vec r1(D), r2(D);
    for (int j = 0; j < D; ++j) { r1[j] = U01(rng_); r2[j] = U01(rng_); }
    Vec K1(D), K2(D), K3(D), K4(D), SM(D);
    double q = U01(rng_);
    for (int j = 0; j < D; ++j) K1[j] = 0.5 * (q * XW[j] - C * XB[j]);
    q = U01(rng_);
    for (int j = 0; j < D; ++j) K2[j] = 0.5 * (q * (XW[j] + r2[j] * K1[j] * DelX[j] / 2) - (C * XB[j] + r1[j] * K1[j] * DelX[j] / 2));
    q = U01(rng_);
    for (int j = 0; j < D; ++j) K3[j] = 0.5 * (q * (XW[j] + r2[j] * K2[j] * DelX[j] / 2) - (C * XB[j] + r1[j] * K2[j] * DelX[j] / 2));
    q = U01(rng_);
    for (int j = 0; j < D; ++j) K4[j] = 0.5 * (q * (XW[j] + r2[j] * K3[j] * DelX[j]) - (C * XB[j] + r1[j] * K3[j] * DelX[j]));
    for (int j = 0; j < D; ++j) SM[j] = (K1[j] + 2.0 * K2[j] + 2.0 * K3[j] + K4[j]) / 6.0;
    return SM;
}

void RUN::init()
{
    if (!prob_) return;
    const int D = prob_->dimension();
    setPopulation(N_);
    Initializer ini; ini.configure(initopt_);
    X_ = ini.samplePopulation(*prob_, rng_, N_);
    F_.assign(N_, std::numeric_limits<double>::infinity());
    best_f_ = std::numeric_limits<double>::infinity();
    best_x_.assign(D, 0.0);
    for (int i = 0; i < N_ && prob_->calls() < max_evals_; ++i) F_[i] = evalPoint(X_[i]);
    printBest();
}

void RUN::one_iteration()
{
    if (!prob_ || X_.empty()) return;
    const int D = prob_->dimension();
    const int N = (int)X_.size();
    const Vec& lb = prob_->lb();
    const Vec& ub = prob_->ub();
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    std::normal_distribution<double> N01(0.0, 1.0);

    const double p = progressFraction();                                     // it / MaxIt
    const double f = 20.0 * std::exp(-12.0 * p);                             // Eq. 17.6
    Vec Xavg(D, 0.0);
    for (int i = 0; i < N; ++i) for (int j = 0; j < D; ++j) Xavg[j] += X_[i][j];
    for (int j = 0; j < D; ++j) Xavg[j] /= N;
    std::vector<double> SF(N);
    for (int i = 0; i < N; ++i) SF[i] = 2.0 * (0.5 - U01(rng_)) * f;        // Eq. 17.5

    for (int i = 0; i < N; ++i) {
        if (prob_->calls() >= max_evals_) break;
        const Vec Bi = best_x_;                            // Best_X is updated only after solution i (RUN.m)
        int il = 0; for (int k = 1; k < N; ++k) if (F_[k] < F_[il]) il = k;
        const Vec lBest = X_[il];
        int A, B, C; triple(i, A, B, C);
        int ind1;
        {
            const int tri[3] = { A, B, C };
            int k = 0; for (int q = 1; q < 3; ++q) if (F_[tri[q]] < F_[tri[k]]) k = q;
            ind1 = fixed_ ? tri[k] : k;                    // RUN.m uses the position 1..3 as an index
        }
        const double rg = U01(rng_);
        const double eg = std::exp(-4.0 * p);
        Vec DelX(D);
        {
            const double rs = U01(rng_);
            for (int j = 0; j < D; ++j) {
                const double gama = rg * (X_[i][j] - U01(rng_) * (ub[j] - lb[j])) * eg;
                const double Stp  = U01(rng_) * ((Bi[j] - rs * Xavg[j]) + gama);
                DelX[j] = 2.0 * U01(rng_) * std::fabs(Stp);
            }
        }
        const bool iBetter = F_[i] < F_[ind1];
        const Vec Xb = iBetter ? X_[i] : X_[ind1];
        const Vec Xw = iBetter ? X_[ind1] : X_[i];
        const Vec SM = rungeKutta(Xb, Xw, DelX);
        Vec Xc(D), Xm(D);
        for (int j = 0; j < D; ++j) {
            const bool L = U01(rng_) < 0.5;
            Xc[j] = L ? X_[i][j] : X_[A][j];                                  // Eq. 17.3
            Xm[j] = L ? Bi[j] : lBest[j];                                // Eq. 17.4
        }
        const double g = 2.0 * U01(rng_);
        Vec xn(D);
        const bool expl = U01(rng_) < 0.5;
        for (int j = 0; j < D; ++j) {
            const double r = (std::floor(2.0 * U01(rng_) + 1.0) == 1.0) ? 1.0 : -1.0;
            const double mu = 0.5 + 0.1 * N01(rng_);
            xn[j] = expl ? (Xc[j] + r * SF[i] * g * Xc[j]) + SF[i] * SM[j] + mu * (Xm[j] - Xc[j])
                         : (Xm[j] + r * SF[i] * g * Xm[j]) + SF[i] * SM[j] + mu * (X_[A][j] - X_[B][j]);
        }
        double fn = evalPoint(xn);
        if (fn < F_[i]) { X_[i] = xn; F_[i] = fn; }

        // ESQ (Eq. 19-20)
        if (U01(rng_) < 0.5 && prob_->calls() < max_evals_) {
            const double EXP = std::exp(-5.0 * U01(rng_) * p);
            const double rr = std::floor(-1.0 + 3.0 * U01(rng_));            // floor(Unifrnd(-1,2)) in {-1,0,1}
            Vec u(D), w(D);
            for (int j = 0; j < D; ++j) { u[j] = 2.0 * U01(rng_); w[j] = 2.0 * U01(rng_) * EXP; }
            int A2, B2, C2; triple(i, A2, B2, C2);
            Vec Xa3(D);
            for (int j = 0; j < D; ++j) Xa3[j] = (X_[A2][j] + X_[B2][j] + X_[C2][j]) / 3.0;   // Eq. 19-2
            if (!fixed_) Xavg = Xa3;                       // RUN.m overwrites Xavg here
            Vec x1(D), x2(D);
            for (int j = 0; j < D; ++j) { const double be = U01(rng_); x1[j] = be * Bi[j] + (1.0 - be) * Xa3[j]; }
            for (int j = 0; j < D; ++j) {
                if (w[j] < 1.0) x2[j] = x1[j] + rr * w[j] * std::fabs((x1[j] - Xa3[j]) + N01(rng_));
                else            x2[j] = (x1[j] - Xa3[j]) + rr * w[j] * std::fabs((u[j] * x1[j] - Xa3[j]) + N01(rng_));
            }
            const double f2 = evalPoint(x2);
            if (f2 < F_[i]) { X_[i] = x2; F_[i] = f2; }
            else if (U01(rng_) < w[std::uniform_int_distribution<int>(0, D - 1)(rng_)] && prob_->calls() < max_evals_) {
                const Vec SM2 = rungeKutta(X_[i], x2, DelX);
                const double rx = U01(rng_);
                Vec x3(D);
                for (int j = 0; j < D; ++j)
                    x3[j] = (x2[j] - rx * x2[j]) + SF[i] * (SM2[j] + (2.0 * U01(rng_) * Bi[j] - x2[j]));   // Eq. 20
                const double f3 = evalPoint(x3);
                if (f3 < F_[i]) { X_[i] = x3; F_[i] = f3; }
            }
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
