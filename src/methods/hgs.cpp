#include "hgs.h"
#include "nature_common.h"
#include "init.h"
#include <limits>

namespace optimsolution {

namespace {
inline double sech(double x)
{
    x = std::fabs(x);
    return (x > 700.0) ? 0.0 : 2.0 / (std::exp(x) + std::exp(-x));
}
} // namespace

void HGS::configure(const MethodConfig& mc)
{
    const int p = mc.getInt("population", 0);
    N_ = (p >= 4) ? p : 30;                               // HGS main.m: N = 30
    setPopulation(N_);
    code_ = nature::lower(mc.getStr("variant", "paper")) == "code";
    l_  = mc.getDbl("l", 0.03);
    LH_ = mc.getDbl("LH", 100.0);
    if (!(l_ >= 0.0 && l_ <= 1.0)) l_ = 0.03;
    if (!(LH_ > 0.0)) LH_ = 100.0;
    local_method_ = nature::lower(mc.getStr("local_method", ""));
    if (local_method_ == "none") local_method_.clear();
    local_rate_ = std::min(1.0, std::max(0.0, mc.getDbl("local_rate", 0.0)));
}

void HGS::init()
{
    if (!prob_) return;
    const int D = prob_->dimension();
    setPopulation(N_);
    Initializer ini; ini.configure(initopt_);
    X_ = ini.samplePopulation(*prob_, rng_, N_);
    F_.assign(N_, std::numeric_limits<double>::infinity());
    hungry_.assign(N_, 0.0);
    W1_.assign(N_, Vec(D, 1.0));
    W2_.assign(N_, Vec(D, 1.0));
    tempPos_.clear();
    destF_  = std::numeric_limits<double>::infinity();
    worstF_ = -std::numeric_limits<double>::infinity();
    best_f_ = std::numeric_limits<double>::infinity();
    best_x_.assign(D, 0.0);
    for (int i = 0; i < N_ && prob_->calls() < max_evals_; ++i) {
        nature::clip(X_[i], *prob_);
        F_[i] = nature::finiteOr(prob_->evaluate(X_[i]));
        if (F_[i] < best_f_) { best_f_ = F_[i]; best_x_ = X_[i]; }
    }
    T_ = std::max<long long>(2, (max_evals_ - N_) / std::max(1, N_));
    t_ = 0;
    printBest();
}

void HGS::one_iteration()
{
    if (!prob_ || X_.empty()) return;
    const int D = prob_->dimension();
    const int N = (int)X_.size();
    const Vec& lb = prob_->lb();
    const Vec& ub = prob_->ub();
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    std::normal_distribution<double> N01(0.0, 1.0);

    ++t_;
    const double t = (double)std::min(t_, T_), T = (double)T_;
    const double a = 2.0 * (1.0 - t / T);                                    // Eq. 4 (shrink)
    double maxWidth = 0.0;
    for (int j = 0; j < D; ++j) maxWidth = std::max(maxWidth, ub[j] - lb[j]);

    // best / worst of the current population
    int ib = 0, iw = 0;
    for (int i = 1; i < N; ++i) { if (F_[i] < F_[ib]) ib = i; if (F_[i] > F_[iw]) iw = i; }

    // H (Eq. 8, 9) with the largest component of (UB - LB), as max(b) in HGS.m
    auto hungerStep = [&](double Fi, double BF, double WF) {
        const double r = U01(rng_);
        const double TH = (WF > BF) ? (Fi - BF) / (WF - BF) * r * 2.0 * maxWidth : 0.0;
        return (TH < LH_) ? LH_ * (1.0 + r) : TH;
    };

    if (!code_) {
        // ---------------- paper ----------------
        const double BF = F_[ib], WF = F_[iw];
        std::vector<int> ties;
        for (int i = 0; i < N; ++i) if (F_[i] == BF) ties.push_back(i);
        const Vec Xb = X_[ties[std::uniform_int_distribution<int>(0, (int)ties.size() - 1)(rng_)]];
        for (int i = 0; i < N; ++i) {                                        // Eq. 7
            if (F_[i] == BF) hungry_[i] = 0.0;
            else             hungry_[i] += hungerStep(F_[i], BF, WF);
        }
        double SH = 0.0;
        for (double h : hungry_) SH += h;
        for (int i = 0; i < N; ++i) {
            const double E = sech(F_[i] - BF);                               // Eq. 2
            if (U01(rng_) < l_) {                                            // Eq. 1, r1 < l
                const double g = 1.0 + N01(rng_);
                for (int j = 0; j < D; ++j) X_[i][j] *= g;
                continue;
            }
            const bool plus = U01(rng_) > E;                                 // r2 > E
            const double w2 = 1.0 - std::exp(-std::fabs(hungry_[i] - SH));
            for (int j = 0; j < D; ++j) {
                const double W1 = (U01(rng_) < l_ && SH > 0.0) ? hungry_[i] * N / SH * U01(rng_) : 1.0;  // Eq. 5
                const double W2 = w2 * U01(rng_) * 2.0;                                                    // Eq. 6
                const double R  = 2.0 * a * U01(rng_) - a;                                                 // Eq. 3
                const double dist = std::fabs(Xb[j] - X_[i][j]);
                X_[i][j] = plus ? W1 * Xb[j] + R * W2 * dist : W1 * Xb[j] - R * W2 * dist;
            }
        }
    } else {
        // ---------------- HGS.m ----------------
        if (F_[ib] < destF_) { destF_ = F_[ib]; tempPos_.clear(); }         // count = 0
        if (F_[iw] > worstF_) worstF_ = F_[iw];
        std::vector<double> VC1(N);
        double SH = 0.0;
        for (int i = 0; i < N; ++i) {
            VC1[i] = sech(F_[i] - destF_);
            if (F_[i] == destF_) { hungry_[i] = 0.0; tempPos_.push_back(X_[i]); }
            else { hungry_[i] += hungerStep(F_[i], destF_, worstF_); SH += hungry_[i]; }
        }
        for (int i = 0; i < N; ++i)
            for (int j = 1; j < D; ++j) {                                    // j = 2:dim
                W2_[i][j] = (1.0 - std::exp(-std::fabs(hungry_[i] - SH))) * U01(rng_) * 2.0;   // weight3
                W1_[i][j] = (U01(rng_) < l_) ? (SH > 0.0 ? hungry_[i] * N / SH * U01(rng_) : 1.0) : 1.0;  // weight4
            }
        for (int i = 0; i < N; ++i) {
            if (U01(rng_) < l_) {
                const double v = X_[i][D - 1] * (1.0 + N01(rng_));          // X(i,:) = X(i,j)*(1+randn), j = dim
                for (int j = 0; j < D; ++j) X_[i][j] = v;
                continue;
            }
            const Vec& Xb = tempPos_[std::uniform_int_distribution<int>(0, (int)tempPos_.size() - 1)(rng_)];
            for (int j = 0; j < D; ++j) {
                const double r = U01(rng_);
                const double vb = 2.0 * a * r - a;
                const double dist = std::fabs(Xb[j] - X_[i][j]);
                X_[i][j] = (r > VC1[i]) ? W1_[i][j] * Xb[j] + vb * W2_[i][j] * dist
                                        : W1_[i][j] * Xb[j] - vb * W2_[i][j] * dist;
            }
        }
    }

    for (int i = 0; i < N; ++i) {
        if (prob_->calls() >= max_evals_) break;
        nature::clip(X_[i], *prob_);
        F_[i] = nature::finiteOr(prob_->evaluate(X_[i]));
        if (F_[i] < best_f_) { best_f_ = F_[i]; best_x_ = X_[i]; }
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
