#include "hho.h"
#include "nature_common.h"
#include "init.h"
#include <limits>

namespace optimsolution {

void HHO::configure(const MethodConfig& mc)
{
    const int p = mc.getInt("population", 0);
    N_ = (p >= 4) ? p : 30;                               // paper: 30 hawks
    setPopulation(N_);
    code_ = nature::lower(mc.getStr("variant", "code")) != "paper";   // default: HHO.m
    s_ = code_ ? 1.0 : 0.01;                              // LF factor: brief Eq. 9 / HHO.m
    if (!mc.getStr("levy_s", "").empty()) s_ = mc.getDbl("levy_s", s_);
    beta_ = mc.getDbl("beta", 1.5);
    if (!(beta_ > 0.0 && beta_ < 2.0)) beta_ = 1.5;
    local_method_ = nature::lower(mc.getStr("local_method", ""));
    if (local_method_ == "none") local_method_.clear();
    local_rate_ = std::min(1.0, std::max(0.0, mc.getDbl("local_rate", 0.0)));
}

double HHO::evalPoint(Vec& x)
{
    nature::clip(x, *prob_);
    const double f = nature::finiteOr(prob_->evaluate(x));
    if (f < best_f_) { best_f_ = f; best_x_ = x; }
    return f;
}

void HHO::init()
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

void HHO::one_iteration()
{
    if (!prob_ || X_.empty()) return;
    const int D = prob_->dimension();
    const int N = (int)X_.size();
    const Vec& lb = prob_->lb();
    const Vec& ub = prob_->ub();
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    const double sigma = nature::mantegnaSigma(beta_);

    const double E1 = 2.0 * (1.0 - progressFraction());                    // Eq. 3
    const Vec rabbit = best_x_;                                              // fixed for the iteration

    auto meanX = [&]() {                                                     // Eq. 2
        Vec m(D, 0.0);
        for (int i = 0; i < N; ++i) for (int j = 0; j < D; ++j) m[j] += X_[i][j];
        for (int j = 0; j < D; ++j) m[j] /= N;
        return m;
    };
    const Vec XmStart = meanX();
    auto Xm = [&]() { return code_ ? meanX() : XmStart; };

    std::vector<char> evaluated(N, 1);                                       // F_[i] valid for X_[i]
    for (int i = 0; i < N; ++i) {
        if (prob_->calls() >= max_evals_) break;
        const double E = E1 * (2.0 * U01(rng_) - 1.0);
        Vec& X = X_[i];
        if (std::fabs(E) >= 1.0) {                                           // exploration, Eq. 1
            const double q = U01(rng_);
            if (q < 0.5) {
                const Vec Xr = X_[std::min(N - 1, (int)std::floor(N * U01(rng_)))];
                const double r1 = U01(rng_), r2 = U01(rng_);
                for (int j = 0; j < D; ++j)
                    X[j] = ti_ ? Xr[j] - r1 * std::fabs(2.0 * r2 * (Xr[j] - X[j]))
                               : Xr[j] - r1 * std::fabs(Xr[j] - 2.0 * r2 * X[j]);
            } else {
                const Vec m = Xm();
                const double r3 = U01(rng_), r4 = U01(rng_);
                for (int j = 0; j < D; ++j)
                    X[j] = ti_ ? (lb[j] + r4 * (ub[j] - lb[j])) + r3 * (rabbit[j] - m[j])
                               : (rabbit[j] - m[j]) - r3 * ((ub[j] - lb[j]) * r4 + lb[j]);
            }
            evaluated[i] = 0;
            continue;
        }
        const double r = U01(rng_);
        if (r >= 0.5 && std::fabs(E) < 0.5) {                                // hard besiege, Eq. 6
            for (int j = 0; j < D; ++j) X[j] = rabbit[j] - E * std::fabs(rabbit[j] - X[j]);
            evaluated[i] = 0;
        } else if (r >= 0.5) {                                               // soft besiege, Eq. 4
            const double J = 2.0 * (1.0 - U01(rng_));
            for (int j = 0; j < D; ++j)
                X[j] = (rabbit[j] - X[j]) - E * (ti_ ? std::fabs(J * (rabbit[j] - X[j]))
                                                     : std::fabs(J * rabbit[j] - X[j]));
            evaluated[i] = 0;
        } else {                                                             // rapid dives, Eq. 7-13
            const double J = 2.0 * (1.0 - U01(rng_));
            const bool hard = std::fabs(E) < 0.5;
            const Vec ref = hard ? Xm() : X;
            Vec Y(D);
            for (int j = 0; j < D; ++j)
                Y[j] = rabbit[j] - E * (ti_ ? std::fabs(J * (rabbit[j] - ref[j]))
                                            : std::fabs(J * rabbit[j] - ref[j]));
            Vec Z(D);
            for (int j = 0; j < D; ++j)
                Z[j] = Y[j] + U01(rng_) * s_ * nature::levyStep(rng_, beta_, sigma);
            const double fY = evalPoint(Y);
            if (fY < F_[i]) { X = Y; F_[i] = fY; }
            else if (prob_->calls() < max_evals_) {
                const double fZ = evalPoint(Z);
                if (fZ < F_[i]) { X = Z; F_[i] = fZ; }
            }
        }
    }
    // evaluate the hawks that moved without an evaluation
    for (int i = 0; i < N; ++i) {
        if (evaluated[i]) continue;
        if (prob_->calls() >= max_evals_) break;
        F_[i] = evalPoint(X_[i]);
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
