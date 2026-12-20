#include "coa.h"
#include "nature_common.h"
#include "init.h"
#include <limits>
#include <numeric>

namespace optimsolution {

void COA::configure(const MethodConfig& mc)
{
    Np_ = mc.getInt("packs", 20);                         // COA.m: n_packs = 20
    Nc_ = mc.getInt("coyotes", 5);                        // COA.m: n_coy = 5 (at least 3)
    if (Np_ < 1) Np_ = 20;
    if (Nc_ < 3) Nc_ = 5;
    setPopulation(Np_ * Nc_);
    local_method_ = nature::lower(mc.getStr("local_method", ""));
    if (local_method_ == "none") local_method_.clear();
    local_rate_ = std::min(1.0, std::max(0.0, mc.getDbl("local_rate", 0.0)));
}

void COA::init()
{
    if (!prob_) return;
    const int D = prob_->dimension();
    const int P = Np_ * Nc_;
    setPopulation(P);
    Initializer ini; ini.configure(initopt_);
    X_ = ini.samplePopulation(*prob_, rng_, P);
    F_.assign(P, std::numeric_limits<double>::infinity());
    age_.assign(P, 0);
    best_f_ = std::numeric_limits<double>::infinity();
    best_x_.assign(D, 0.0);
    for (int i = 0; i < P && prob_->calls() < max_evals_; ++i) {
        nature::clip(X_[i], *prob_);
        F_[i] = nature::finiteOr(prob_->evaluate(X_[i]));
        if (F_[i] < best_f_) { best_f_ = F_[i]; best_x_ = X_[i]; }
    }
    std::vector<int> perm(P);                             // packs = reshape(randperm(pop_total), n_packs, [])
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng_);
    packs_.assign(Np_, std::vector<int>(Nc_));
    for (int k = 0; k < P; ++k) packs_[k % Np_][k / Np_] = perm[k];
    printBest();
}

void COA::one_iteration()
{
    if (!prob_ || X_.empty()) return;
    const int D = prob_->dimension();
    const Vec& lb = prob_->lb();
    const Vec& ub = prob_->ub();
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    std::uniform_int_distribution<int> UC(0, Nc_ - 1);
    const double Ps = 1.0 / D;
    const double p_leave = 0.005 * Nc_ * Nc_;

    auto eval = [&](Vec& y) {
        nature::clip(y, *prob_);
        const double f = nature::finiteOr(prob_->evaluate(y));
        if (f < best_f_) { best_f_ = f; best_x_ = y; }
        return f;
    };

    bool out = false;
    for (int p = 0; p < Np_ && !out; ++p) {
        const std::vector<int>& slot = packs_[p];
        const int n = (int)slot.size();
        std::vector<int> ord(n);
        std::iota(ord.begin(), ord.end(), 0);
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return F_[slot[a]] < F_[slot[b]]; });
        std::vector<Vec> cx(n); std::vector<double> cf(n); std::vector<long> ca(n);
        for (int k = 0; k < n; ++k) { cx[k] = X_[slot[ord[k]]]; cf[k] = F_[slot[ord[k]]]; ca[k] = age_[slot[ord[k]]]; }

        const Vec alpha = cx[0];                                  // alpha coyote
        Vec tend(D);                                              // social tendency: median per dim
        std::vector<double> col(n);
        for (int j = 0; j < D; ++j) {
            for (int k = 0; k < n; ++k) col[k] = cx[k][j];
            std::sort(col.begin(), col.end());
            tend[j] = (n % 2) ? col[n / 2] : 0.5 * (col[n / 2 - 1] + col[n / 2]);
        }
        for (int c = 0; c < n; ++c) {                             // social condition update
            if (prob_->calls() >= max_evals_) { out = true; break; }
            int rc1 = c; while (rc1 == c) rc1 = UC(rng_);
            int rc2 = c; while (rc2 == c || rc2 == rc1) rc2 = UC(rng_);
            const double r1 = U01(rng_), r2 = U01(rng_);
            Vec y(D);
            for (int j = 0; j < D; ++j)
                y[j] = cx[c][j] + r1 * (alpha[j] - cx[rc1][j]) + r2 * (tend[j] - cx[rc2][j]);
            const double f = eval(y);
            if (f < cf[c]) { cf[c] = f; cx[c] = y; }
        }
        if (!out && prob_->calls() < max_evals_) {                // birth of a pup
            int pa = UC(rng_), pb = UC(rng_);
            while (pb == pa) pb = UC(rng_);
            std::vector<int> pdr(D);
            std::iota(pdr.begin(), pdr.end(), 0);
            std::shuffle(pdr.begin(), pdr.end(), rng_);
            const double prob1 = (1.0 - Ps) / 2.0, prob2 = prob1;
            Vec pup(D);
            for (int q = 0; q < D; ++q) {
                const int j = pdr[q];
                int src;                                          // 0: parent 1, 1: parent 2, 2: random
                if (q == 0) src = 0;
                else if (q == 1) src = 1;
                else {
                    const double r = U01(rng_);
                    const bool s1 = r < prob1, s2 = r > 1.0 - prob2;
                    src = s1 ? 0 : (s2 ? 1 : 2);                  // p1 and p2 cannot both hold
                }
                pup[j] = (src == 0) ? cx[pa][j] : (src == 1) ? cx[pb][j] : lb[j] + U01(rng_) * (ub[j] - lb[j]);
            }
            const double fp = eval(pup);
            int which = -1;
            long oldest = -1;
            for (int k = 0; k < n; ++k)                           // oldest among the worse ones (first on ties)
                if (fp < cf[k] && ca[k] > oldest) { oldest = ca[k]; which = k; }
            if (which >= 0) { cx[which] = pup; cf[which] = fp; ca[which] = 0; }
        } else {
            out = true;
        }
        for (int k = 0; k < n; ++k) { X_[slot[k]] = cx[k]; F_[slot[k]] = cf[k]; age_[slot[k]] = ca[k]; }
    }
    if (!out && Np_ > 1 && U01(rng_) < p_leave) {                // a coyote leaves its pack
        std::uniform_int_distribution<int> UP(0, Np_ - 1);
        int a = UP(rng_), b = UP(rng_);
        while (b == a) b = UP(rng_);
        const int ia = UC(rng_), ib = UC(rng_);
        std::swap(packs_[a][ia], packs_[b][ib]);
    }
    for (auto& g : age_) ++g;

    if (local_rate_ > 0.0 && !local_method_.empty() && prob_->calls() < max_evals_ &&
        U01(rng_) < local_rate_) {
        auto res = localSearch(local_method_, best_x_);
        if (std::isfinite(res.second) && res.second < best_f_) { best_f_ = res.second; best_x_ = res.first; }
    }
    printBest();
    updateStop(F_);
}

} // namespace optimsolution
