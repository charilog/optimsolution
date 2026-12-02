#include "cpo.h"
#include "init.h"
#include "options.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace optimsolution {

namespace {
const double kInf = std::numeric_limits<double>::infinity();
const double kEps = 2.220446049250313e-16;   // MATLAB eps
}

void CPO::configure(const MethodConfig& mc) {
    np_cfg_   = mc.getInt("population", np_cfg_);
    nmin_cfg_ = mc.getInt("min_population", nmin_cfg_);
    cycles_   = mc.getDbl("cycles", cycles_);
    if (!(cycles_ > 0.0)) cycles_ = 2.0;
    alpha_    = mc.getDbl("alpha", alpha_);
    tf_       = mc.getDbl("tf", tf_);
    u2_paper_  = (mc.getStr("u2", u2_paper_ ? "paper" : "code") == "paper");
    red_paper_ = (mc.getStr("reduction", red_paper_ ? "paper" : "code") == "paper");
    clip_      = (mc.getStr("bounds", clip_ ? "clip" : "code") == "clip");
}

double CPO::eval(const Vec& x) {
    if (!budgetLeft()) return kInf;
    double f = prob_->evaluate(x);
    if (!std::isfinite(f)) f = kInf;
    if (f < best_f_) { best_f_ = f; best_x_ = x; }
    return f;
}

// Pop_size = fix(N_min + (N - N_min) * (1 - frac)), evaluated after iteration t
int CPO::nextSize(long long t, long long Tmax) const {
    const double cyc = (double)Tmax / cycles_;                 // Tmax/T
    const double r = std::fmod((double)t, cyc);                // rem(t, Tmax/T)
    const double frac = red_paper_ ? r / cyc                   // paper
                                   : r / (double)Tmax / cycles_;   // code: rem(...)/Tmax/T
    int p = (int)std::trunc(Nmin_ + (N_ - Nmin_) * (1.0 - frac));
    return std::min(std::max(p, std::min(Nmin_, N_)), N_);
}

// smallest Tmax with N + sum_{t=0..Tmax} P_t >= budget (iterations t = 0..Tmax)
long long CPO::planTmax(long long budget) const {
    auto total = [&](long long Tm) {
        long long s = N_, P = N_;
        for (long long t = 0; t <= Tm && s < budget; ++t) {
            s += P;
            P = nextSize(t, Tm);
        }
        return s;
    };
    long long lo = 1, hi = std::max(1LL, budget / std::max(1, Nmin_) + 2);
    if (total(hi) < budget) return hi;
    while (lo < hi) {
        const long long mid = lo + (hi - lo) / 2;
        if (total(mid) >= budget) hi = mid; else lo = mid + 1;
    }
    return lo;
}

void CPO::init() {
    best_x_.clear();
    best_f_ = kInf;
    if (!prob_) return;
    D_ = prob_->dimension();
    N_ = (np_cfg_ >= 2) ? np_cfg_ : 30;
    Nmin_ = (nmin_cfg_ >= 1) ? std::min(nmin_cfg_, N_) : (int)std::lround(0.8 * N_);
    Nmin_ = std::max(1, std::min(Nmin_, N_));
    setPopulation(N_);

    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    Initializer initSampler;
    initSampler.configure(initopt_);
    auto X0 = initSampler.samplePopulation(*prob_, rng_, N_);
    X_.clear();
    F_.clear();
    for (int i = 0; i < N_ && i < (int)X0.size(); ++i) {
        Vec x = X0[i];
        for (int j = 0; j < D_; ++j) x[j] = std::min(std::max(x[j], L[j]), U[j]);
        F_.push_back(eval(x));
        X_.push_back(std::move(x));
    }
    if ((int)X_.size() < N_) { X_.clear(); F_.clear(); return; }

    int b = 0;                                                 // [Gb_Fit,index] = min(fitness)
    for (int i = 1; i < N_; ++i) if (F_[i] < F_[b]) b = i;
    gb_ = X_[b];
    gbf_ = F_[b];

    P_ = N_;
    t_ = 0;
    Tmax_ = planTmax(max_evals_);
    updateStop(F_);
    printBest();
}

void CPO::one_iteration() {
    if (!prob_ || X_.empty() || !budgetLeft()) return;
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    const double tn = std::min(1.0, (double)t_ / (double)Tmax_);     // t/Tmax

    const double r2 = u01();
    std::vector<char> U1(D_);
    Vec U2(D_), xn(D_);
    for (int i = 0; i < P_; ++i) {
        if (!budgetLeft()) break;
        const double thr = u01();
        for (int j = 0; j < D_; ++j) U1[j] = (u01() > thr) ? 1 : 0;     // U1 = rand(1,dim) > rand
        const Vec& xi = X_[i];

        if (u01() < u01()) {
            // ---------------- exploration
            if (u01() < u01()) {
                // first defence (sight)
                const Vec& xr = X_[randInt(P_)];
                const double rn = gauss();
                const double r = u01();
                for (int j = 0; j < D_; ++j) {
                    const double y = 0.5 * (xi[j] + xr[j]);
                    xn[j] = xi[j] + rn * std::fabs(2.0 * r * gb_[j] - y);
                }
            } else {
                // second defence (sound)
                const Vec& x1 = X_[randInt(P_)];
                const double r = u01();
                const Vec& x2 = X_[randInt(P_)];
                const Vec& x3 = X_[randInt(P_)];
                for (int j = 0; j < D_; ++j) {
                    const double y = 0.5 * (xi[j] + x1[j]);
                    xn[j] = U1[j] ? xi[j] : (y + r * (x2[j] - x3[j]));
                }
            }
        } else {
            // ---------------- exploitation
            const double Yt = 2.0 * u01() * std::pow(1.0 - tn, tn);
            for (int j = 0; j < D_; ++j)
                U2[j] = u2_paper_ ? ((u01() < 0.5) ? 1.0 : -1.0) : 0.0;   // code: rand < 0.5*2-1 -> 0
            const double rs = u01();                                     // S = rand * U2
            double sumf = 0.0;
            for (double f : F_) sumf += f;                               // sum(fitness), all N
            if (u01() < tf_) {
                // third defence (odour)
                const double St = std::exp(F_[i] / (sumf + kEps));
                const Vec& x1 = X_[randInt(P_)];
                const Vec& x2 = X_[randInt(P_)];
                const Vec& x3 = X_[randInt(P_)];
                for (int j = 0; j < D_; ++j) {
                    const double S = rs * U2[j] * Yt * St;
                    xn[j] = U1[j] ? (x1[j] + St * (x2[j] - x3[j]) - S) : xi[j];
                }
            } else {
                // fourth defence (physical attack)
                const double Mt = std::exp(F_[i] / (sumf + kEps));
                const Vec& vp = X_[randInt(P_)];
                const double c = alpha_ * (1.0 - r2) + r2;
                for (int j = 0; j < D_; ++j) {
                    const double Ft = u01() * (Mt * (-xi[j] + vp[j]));
                    const double S = rs * U2[j] * Yt * Ft;
                    xn[j] = (gb_[j] + c * (U2[j] * gb_[j] - xi[j])) - S;
                }
            }
        }

        // bounds: the code re-draws an out-of-box coordinate
        for (int j = 0; j < D_; ++j) {
            const bool bad = std::isnan(xn[j]) || xn[j] > U[j] || xn[j] < L[j];
            if (!bad) continue;
            if (clip_ && !std::isnan(xn[j])) xn[j] = std::min(std::max(xn[j], L[j]), U[j]);
            else xn[j] = L[j] + u01() * (U[j] - L[j]);
        }

        const double nF = eval(xn);
        if (!(F_[i] < nF)) {                       // accept unless strictly worse (ties accepted)
            X_[i] = xn;
            F_[i] = nF;
            if (F_[i] <= gbf_) { gb_ = X_[i]; gbf_ = F_[i]; }
        }
    }

    P_ = nextSize(t_, Tmax_);
    ++t_;
    updateStop(F_);
    printBest();
}

void CPO::end() {
    if (!end_local_refine_ || !prob_ || end_local_method_.empty() || best_x_.empty()) return;
    auto res = localSearch(end_local_method_, best_x_);
    if (!res.first.empty() && std::isfinite(res.second) && res.second < best_f_) {
        best_f_ = res.second;
        best_x_ = res.first;
    }
    printBest();
}

} // namespace optimsolution
