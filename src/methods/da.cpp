#include "da.h"
#include "nature_common.h"
#include "init.h"
#include <limits>

namespace optimsolution {

void DA::configure(const MethodConfig& mc)
{
    const int p = mc.getInt("population", 0);
    N_ = (p >= 2) ? p : 40;                               // DA main.m: SearchAgents_no = 40
    setPopulation(N_);
    local_method_ = nature::lower(mc.getStr("local_method", ""));
    if (local_method_ == "none") local_method_.clear();
    local_rate_ = std::min(1.0, std::max(0.0, mc.getDbl("local_rate", 0.0)));
}

void DA::evaluateAll()
{
    const Vec& lb = prob_->lb();
    const Vec& ub = prob_->ub();
    const int D = prob_->dimension();
    for (int i = 0; i < (int)X_.size(); ++i) {
        if (prob_->calls() >= max_evals_) break;
        nature::clip(X_[i], *prob_);
        const double f = nature::finiteOr(prob_->evaluate(X_[i]));
        F_[i] = f;
        if (f < ffood_) { ffood_ = f; food_ = X_[i]; }
        if (f > fenemy_) {
            bool inside = true;
            for (int j = 0; j < D && inside; ++j) inside = (X_[i][j] < ub[j] && X_[i][j] > lb[j]);
            if (inside) { fenemy_ = f; enemy_ = X_[i]; }
        }
        if (f < best_f_) { best_f_ = f; best_x_ = X_[i]; }
    }
}

void DA::init()
{
    if (!prob_) return;
    const int D = prob_->dimension();
    setPopulation(N_);
    Initializer ini; ini.configure(initopt_);
    X_ = ini.samplePopulation(*prob_, rng_, N_);
    {   // DA.m: DeltaX = initialization(...), i.e. uniform points of the box
        std::uniform_real_distribution<double> U01(0.0, 1.0);
        DX_.assign(N_, Vec(D));
        for (int i = 0; i < N_; ++i)
            for (int j = 0; j < D; ++j)
                DX_[i][j] = prob_->lb()[j] + U01(rng_) * (prob_->ub()[j] - prob_->lb()[j]);
    }
    const double inf = std::numeric_limits<double>::infinity();
    F_.assign(N_, inf);
    food_.assign(D, 0.0);  ffood_ = inf;
    enemy_.assign(D, 0.0); fenemy_ = -inf;
    best_f_ = inf;
    best_x_.assign(D, 0.0);
    k_ = 1;
    T_ = std::max(1.0, (double)max_evals_ / (double)N_);
    evaluateAll();
    printBest();
}

void DA::one_iteration()
{
    if (!prob_ || X_.empty()) return;
    const int D = prob_->dimension();
    const int N = (int)X_.size();
    const Vec& lb = prob_->lb();
    const Vec& ub = prob_->ub();
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    const double sigma = nature::mantegnaSigma(1.5);

    const double q = std::min(1.0, (double)k_ / T_);
    Vec r(D), dmax(D);
    for (int j = 0; j < D; ++j) {
        r[j] = (ub[j] - lb[j]) / 4.0 + (ub[j] - lb[j]) * q * 2.0;
        dmax[j] = (ub[j] - lb[j]) / 10.0;
    }
    const double w = 0.9 - q * (0.9 - 0.4);
    const double my_c = std::max(0.0, 0.1 - q * 0.2);
    const double s = 2.0 * U01(rng_) * my_c;                 // separation
    const double a = 2.0 * U01(rng_) * my_c;                 // alignment
    const double c = 2.0 * U01(rng_) * my_c;                 // cohesion
    const double f = 2.0 * U01(rng_);                        // food attraction
    const double e = my_c;                                   // enemy distraction

    Vec S(D), A(D), C(D), Fv(D), Ev(D);
    std::vector<int> nb;
    nb.reserve(N);
    for (int i = 0; i < N; ++i) {
        Vec& x = X_[i];
        nb.clear();
        for (int j = 0; j < N; ++j) {
            bool ok = true;
            for (int d = 0; d < D && ok; ++d) {
                const double dist = std::fabs(x[d] - X_[j][d]);
                ok = (dist <= r[d] && dist != 0.0);
            }
            if (ok) nb.push_back(j);
        }
        const int nn = (int)nb.size();
        for (int d = 0; d < D; ++d) {
            double sx = 0.0, sdx = 0.0;
            for (int j : nb) { sx += X_[j][d]; sdx += DX_[j][d]; }
            S[d] = (nn > 1) ? -(sx - nn * x[d]) : 0.0;
            A[d] = (nn > 1) ? sdx / nn : DX_[i][d];
            C[d] = (nn > 1) ? sx / nn - x[d] : 0.0;
        }
        bool foodNear = true, enemyNear = true;
        for (int d = 0; d < D; ++d) {
            if (std::fabs(x[d] - food_[d]) > r[d]) foodNear = false;
            if (std::fabs(x[d] - enemy_[d]) > r[d]) enemyNear = false;
        }
        for (int d = 0; d < D; ++d) {
            Fv[d] = foodNear ? food_[d] - x[d] : 0.0;
            Ev[d] = enemyNear ? enemy_[d] + x[d] : 0.0;
        }
        for (int d = 0; d < D; ++d) {                        // DA.m's wrap-around check
            if (x[d] > ub[d]) { x[d] = lb[d]; DX_[i][d] = U01(rng_); }
            if (x[d] < lb[d]) { x[d] = ub[d]; DX_[i][d] = U01(rng_); }
        }
        if (!foodNear) {
            if (nn > 1) {
                for (int d = 0; d < D; ++d) {
                    double v = w * DX_[i][d] + U01(rng_) * A[d] + U01(rng_) * C[d] + U01(rng_) * S[d];
                    v = std::min(std::max(v, -dmax[d]), dmax[d]);
                    DX_[i][d] = v;
                    x[d] += v;
                }
            } else {
                for (int d = 0; d < D; ++d) {
                    x[d] += 0.01 * nature::levyStep(rng_, 1.5, sigma) * x[d];   // Levy flight
                    DX_[i][d] = 0.0;
                }
            }
        } else {
            for (int d = 0; d < D; ++d) {
                double v = (a * A[d] + c * C[d] + s * S[d] + f * Fv[d] + e * Ev[d]) + w * DX_[i][d];
                v = std::min(std::max(v, -dmax[d]), dmax[d]);
                DX_[i][d] = v;
                x[d] += v;
            }
        }
        nature::clip(x, *prob_);
    }
    ++k_;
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
