#include "bbo.h"
#include "nature_common.h"
#include "init.h"
#include <limits>
#include <numeric>

namespace optimsolution {

void BBO::configure(const MethodConfig& mc)
{
    const int p = mc.getInt("population", 0);
    N_ = (p >= 4) ? p : 100;                              // BBO.m: popsize = 100
    setPopulation(N_);
    keep_ = mc.getInt("keep", 2);                                     // Init.m: Keep = 2
    if (keep_ < 0) keep_ = 0;
    pmut_ = mc.getDbl("p_mutate", 0.01);                              // Init.m: pmutate = 0.01
    if (!(pmut_ >= 0.0 && pmut_ <= 1.0)) pmut_ = 0.01;
    blend_ = mc.getDbl("blending", 0.0);
    if (!(blend_ >= 0.0 && blend_ <= 1.0)) blend_ = 0.0;
    sinusoidal_ = nature::lower(mc.getStr("migration", "linear")) == "sinusoidal";
    clearDups_ = mc.getInt("clear_dups", 1) != 0;                     // Init.m: clearDups = true
    local_method_ = nature::lower(mc.getStr("local_method", ""));
    if (local_method_ == "none") local_method_.clear();
    local_rate_ = std::min(1.0, std::max(0.0, mc.getDbl("local_rate", 0.0)));
}

void BBO::sortPopulation()
{
    std::vector<int> o(X_.size());
    std::iota(o.begin(), o.end(), 0);
    std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return F_[a] < F_[b]; });
    std::vector<Vec> X2; std::vector<double> F2;
    X2.reserve(o.size()); F2.reserve(o.size());
    for (int k : o) { X2.push_back(std::move(X_[k])); F2.push_back(F_[k]); }
    X_.swap(X2); F_.swap(F2);
}

void BBO::init()
{
    if (!prob_) return;
    const int D = prob_->dimension();
    setPopulation(N_);
    keep_ = std::min(keep_, N_);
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
    sortPopulation();
    printBest();
}

void BBO::one_iteration()
{
    if (!prob_ || X_.empty()) return;
    const int D = prob_->dimension();
    const int N = (int)X_.size();
    const Vec& lb = prob_->lb();
    const Vec& ub = prob_->ub();
    const double PI = 3.141592653589793238462643383279502884;
    std::uniform_real_distribution<double> U01(0.0, 1.0);

    // GetLambdaMu (population sorted best first, i = 1..N)
    std::vector<double> mu(N), lambda(N);
    double muSum = 0.0;
    for (int k = 0; k < N; ++k) {
        const double i = (double)(k + 1);
        mu[k] = sinusoidal_ ? (1.0 + std::cos(i * PI / N)) / 2.0 : (N - i) / N;
        lambda[k] = 1.0 - mu[k];
        muSum += mu[k];
    }
    // 1. elites
    std::vector<Vec> eliteX(X_.begin(), X_.begin() + keep_);
    std::vector<double> eliteF(F_.begin(), F_.begin() + keep_);

    // 2. migration from the population at the start of the generation
    std::vector<Vec> Z = X_;
    for (int k = 0; k < N; ++k) {
        for (int j = 0; j < D; ++j) {
            if (U01(rng_) < lambda[k]) {
                const double r = U01(rng_) * muSum;
                double sel = mu[0];
                int s = 0;
                while (r > sel && s < N - 1) { ++s; sel += mu[s]; }
                Z[k][j] = blend_ * X_[k][j] + (1.0 - blend_) * X_[s][j];
            }
        }
    }
    // 3. mutation
    for (int k = 0; k < N; ++k)
        for (int j = 0; j < D; ++j)
            if (pmut_ > U01(rng_)) Z[k][j] = lb[j] + (ub[j] - lb[j]) * U01(rng_);

    // 4. ClearDups (exact comparison, OrderDependent = true)
    if (clearDups_) {
        for (int i = 0; i < N; ++i)
            for (int k = i + 1; k < N; ++k)
                if (Z[i] == Z[k])
                    for (int j = 0; j < D; ++j) Z[k][j] = lb[j] + (ub[j] - lb[j]) * U01(rng_);
    }

    // 5. evaluation, merge with the elites, keep the best N
    std::vector<double> FZ(N, std::numeric_limits<double>::infinity());
    int evaluated = 0;
    for (int k = 0; k < N; ++k) {
        if (prob_->calls() >= max_evals_) break;
        nature::clip(Z[k], *prob_);
        FZ[k] = nature::finiteOr(prob_->evaluate(Z[k]));
        if (FZ[k] < best_f_) { best_f_ = FZ[k]; best_x_ = Z[k]; }
        ++evaluated;
    }
    Z.resize(evaluated); FZ.resize(evaluated);        // only habitats that were evaluated
    if (evaluated < N) {                               // budget ran out: keep the old ones too
        for (int k = 0; k < N; ++k) { Z.push_back(X_[k]); FZ.push_back(F_[k]); }
    }
    for (int e = 0; e < keep_; ++e) { Z.push_back(eliteX[e]); FZ.push_back(eliteF[e]); }
    X_.swap(Z); F_.swap(FZ);
    sortPopulation();
    X_.resize(N); F_.resize(N);

    if (local_rate_ > 0.0 && !local_method_.empty() && prob_->calls() < max_evals_ &&
        U01(rng_) < local_rate_) {
        auto r = localSearch(local_method_, best_x_);
        if (std::isfinite(r.second) && r.second < best_f_) {
            best_f_ = r.second; best_x_ = r.first;
            X_[N - 1] = best_x_; F_[N - 1] = best_f_;
            sortPopulation();
        }
    }
    printBest();
    updateStop(F_);
}

} // namespace optimsolution
