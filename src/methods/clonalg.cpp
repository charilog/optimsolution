#include "clonalg.h"
#include "nature_common.h"
#include "init.h"
#include <limits>
#include <numeric>

namespace optimsolution {

void CLONALG::configure(const MethodConfig& mc)
{
    const int p = mc.getInt("population", 0);
    N_ = (p >= 4) ? p : 100;
    setPopulation(N_);
    beta_ = mc.getDbl("beta", beta_);
    if (!(beta_ > 0.0)) beta_ = 0.1;
    rho_ = mc.getDbl("rho", rho_);
    if (!(rho_ > 0.0)) rho_ = 2.5;
    d_ = mc.getInt("d", d_);
    if (d_ < 0) d_ = 0;
    L_ = mc.getInt("bits", L_);
    if (L_ < 2 || L_ > 30) L_ = 16;
    parentSel_ = nature::lower(mc.getStr("selection", "merge")) == "parent";
    local_method_ = nature::lower(mc.getStr("local_method", ""));
    if (local_method_ == "none") local_method_.clear();
    local_rate_ = std::min(1.0, std::max(0.0, mc.getDbl("local_rate", 0.0)));
}

void CLONALG::encode(const Vec& x, Bits& b) const
{
    const int D = (int)x.size();
    const double maxInt = std::ldexp(1.0, L_) - 1.0;
    b.assign((size_t)D * L_, 0);
    for (int j = 0; j < D; ++j) {
        const double lo = prob_->lb()[j], hi = prob_->ub()[j];
        double v = (hi > lo) ? (x[j] - lo) / (hi - lo) : 0.0;
        v = std::min(1.0, std::max(0.0, v));
        unsigned long long k = (unsigned long long)std::llround(v * maxInt);
        for (int q = L_ - 1; q >= 0; --q) { b[(size_t)j * L_ + q] = (uint8_t)(k & 1ULL); k >>= 1; }
    }
}

void CLONALG::decode(const Bits& b, Vec& x) const
{
    const int D = prob_->dimension();
    const double maxInt = std::ldexp(1.0, L_) - 1.0;
    x.resize(D);
    for (int j = 0; j < D; ++j) {
        unsigned long long k = 0;
        for (int q = 0; q < L_; ++q) k = (k << 1) | b[(size_t)j * L_ + q];   // base 2 -> base 10
        const double lo = prob_->lb()[j], hi = prob_->ub()[j];
        x[j] = lo + (hi - lo) * ((double)k / maxInt);                       // onto [lb, ub]
    }
}

void CLONALG::randomBits(Bits& b)
{
    std::bernoulli_distribution coin(0.5);
    b.resize((size_t)prob_->dimension() * L_);
    for (auto& bit : b) bit = coin(rng_) ? 1 : 0;
}

double CLONALG::evalBits(const Bits& b, Vec& x)
{
    decode(b, x);
    nature::clip(x, *prob_);
    const double f = nature::finiteOr(prob_->evaluate(x));
    if (f < best_f_) { best_f_ = f; best_x_ = x; }
    return f;
}

void CLONALG::init()
{
    if (!prob_) return;
    const int D = prob_->dimension();
    setPopulation(N_);
    Initializer ini; ini.configure(initopt_);
    std::vector<Vec> X0 = ini.samplePopulation(*prob_, rng_, N_);
    A_.assign(N_, Bits());
    X_.assign(N_, Vec(D, 0.0));
    F_.assign(N_, std::numeric_limits<double>::infinity());
    best_f_ = std::numeric_limits<double>::infinity();
    best_x_.assign(D, 0.0);
    for (int i = 0; i < N_; ++i) {
        nature::clip(X0[i], *prob_);
        encode(X0[i], A_[i]);
        if (prob_->calls() < max_evals_) F_[i] = evalBits(A_[i], X_[i]);
        else decode(A_[i], X_[i]);
    }
    printBest();
}

void CLONALG::one_iteration()
{
    if (!prob_ || A_.empty()) return;
    const int N = (int)A_.size();
    std::uniform_real_distribution<double> U01(0.0, 1.0);

    // 1. normalised affinity, 1 = best
    double fmin = F_[0], fmax = F_[0];
    for (double f : F_) { fmin = std::min(fmin, f); fmax = std::max(fmax, f); }
    const int Nc = std::max(1, (int)std::lround(beta_ * N));               // equal clone counts (n = N)

    std::vector<Bits> CA; std::vector<Vec> CX; std::vector<double> CF; std::vector<int> parent;
    CA.reserve((size_t)N * Nc); CX.reserve((size_t)N * Nc); CF.reserve((size_t)N * Nc); parent.reserve((size_t)N * Nc);
    for (int i = 0; i < N; ++i) {
        const double aff = (fmax > fmin) ? (fmax - F_[i]) / (fmax - fmin) : 1.0;
        const double alpha = std::exp(-rho_ * aff);                         // 3. hypermutation rate
        for (int c = 0; c < Nc; ++c) {
            if (prob_->calls() >= max_evals_) break;
            Bits b = A_[i];
            for (auto& bit : b) if (U01(rng_) < alpha) bit ^= 1;
            Vec x;
            const double f = evalBits(b, x);
            CA.push_back(std::move(b)); CX.push_back(std::move(x)); CF.push_back(f); parent.push_back(i);
        }
    }

    // 4. re-selection
    if (parentSel_) {
        for (size_t c = 0; c < CF.size(); ++c) {
            const int i = parent[c];
            if (CF[c] < F_[i]) { A_[i] = CA[c]; X_[i] = CX[c]; F_[i] = CF[c]; }
        }
    } else {
        std::vector<int> idx(N + CF.size());
        std::iota(idx.begin(), idx.end(), 0);
        auto fOf = [&](int k) { return k < N ? F_[k] : CF[k - N]; };
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return fOf(a) < fOf(b); });
        std::vector<Bits> A2; std::vector<Vec> X2; std::vector<double> F2;
        for (int q = 0; q < N; ++q) {
            const int k = idx[q];
            if (k < N) { A2.push_back(A_[k]); X2.push_back(X_[k]); F2.push_back(F_[k]); }
            else       { A2.push_back(CA[k - N]); X2.push_back(CX[k - N]); F2.push_back(CF[k - N]); }
        }
        A_.swap(A2); X_.swap(X2); F_.swap(F2);
    }

    // 5. receptor editing: the d worst are replaced by random antibodies
    if (d_ > 0) {
        std::vector<int> idx(N);
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return F_[a] > F_[b]; });
        for (int q = 0; q < std::min(d_, N - 1); ++q) {
            if (prob_->calls() >= max_evals_) break;
            const int k = idx[q];
            randomBits(A_[k]);
            F_[k] = evalBits(A_[k], X_[k]);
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
