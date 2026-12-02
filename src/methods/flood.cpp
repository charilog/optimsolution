#include "flood.h"
#include "init.h"
#include "options.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace optimsolution {

namespace {
const double kInf = std::numeric_limits<double>::infinity();
}

void FloodAlgorithm::configure(const MethodConfig& mc) {
    np_cfg_ = mc.getInt("population", np_cfg_);
    ne_     = std::max(0, mc.getInt("ne", ne_));
    std::string ft = mc.getStr("flood_test", gauss_test_ ? "gauss" : "uniform");
    gauss_test_ = (ft == "gauss");
    std::string pl = mc.getStr("pk_log", pk_log_port_ ? "port" : "paper");
    pk_log_port_ = (pl == "port");
}

double FloodAlgorithm::eval(const Vec& x) {
    if (!budgetLeft()) return kInf;
    double f = prob_->evaluate(x);
    if (!std::isfinite(f)) f = kInf;
    if (f < best_f_) { best_f_ = f; best_x_ = x; }
    return f;
}

void FloodAlgorithm::clip(Vec& x) const {
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    for (int j = 0; j < D_; ++j) {
        if (std::isnan(x[j])) x[j] = 0.5 * (L[j] + U[j]);
        x[j] = std::min(std::max(x[j], L[j]), U[j]);
    }
}

void FloodAlgorithm::init() {
    best_x_.clear();
    best_f_ = kInf;
    if (!prob_) return;
    D_ = prob_->dimension();
    N_ = (np_cfg_ >= 2) ? np_cfg_ : 30;
    setPopulation(N_);
    if (ne_ >= N_) ne_ = N_ - 1;

    Initializer initSampler;
    initSampler.configure(initopt_);
    auto X0 = initSampler.samplePopulation(*prob_, rng_, N_);
    X_.clear();
    F_.clear();
    for (int i = 0; i < N_ && i < (int)X0.size(); ++i) {
        Vec x = X0[i];
        clip(x);
        F_.push_back(eval(x));
        X_.push_back(std::move(x));
    }
    if ((int)X_.size() < N_) { X_.clear(); F_.clear(); return; }

    int b = 0;
    for (int i = 1; i < N_; ++i) if (F_[i] < F_[b]) b = i;
    xbest_ = X_[b];
    fbest_ = F_[b];

    T_ = std::max(1LL, (long long)((max_evals_ - N_) / N_));
    t_ = 0;
    updateStop(F_);
    printBest();
}

void FloodAlgorithm::one_iteration() {
    if (!prob_ || X_.empty() || !budgetLeft()) return;
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    ++t_;
    const double t = (double)t_, T = (double)T_;

    // water-loss coefficient, eq. (54)
    const double k = std::sqrt(T * t * t + 1.0);
    const double q = T / 4.0;
    const double lg = std::log(k + (pk_log_port_ ? q * t : q));
    const double PK = std::pow(k + lg / (q * t), -2.0 / 3.0) * (1.2 / t);

    // ---- regular and flood movement
    for (int i = 0; i < N_; ++i) {
        if (!budgetLeft()) break;
        const auto mm = std::minmax_element(F_.begin(), F_.end());
        const double fmin = *mm.first, fmax = *mm.second;
        double Pe = 0.0;
        if (fmax > fmin && std::isfinite(fmax - fmin)) {
            Pe = (F_[i] - fmin) / (fmax - fmin);
            Pe *= Pe;                                               // eq. (56)
        }
        int a = randInt(N_ - 1);                                    // random mass j != i
        if (a >= i) ++a;

        Vec xn(D_);
        const double lhs = gauss_test_ ? gauss() : u01();
        if (lhs > u01() + Pe) {
            // flood movement, eq. (55)
            const double s = std::pow(PK, gauss()) / t;
            for (int j = 0; j < D_; ++j)
                xn[j] = X_[i][j] + s * (u01() * (U[j] - L[j]) + L[j]);
        } else {
            // regular movement towards the best, eq. (53)
            for (int j = 0; j < D_; ++j)
                xn[j] = xbest_[j] + u01() * (X_[a][j] - X_[i][j]);
        }
        clip(xn);
        const double fn = eval(xn);
        if (fn < F_[i]) { F_[i] = fn; X_[i] = std::move(xn); }
        if (F_[i] < fbest_) { fbest_ = F_[i]; xbest_ = X_[i]; }
    }

    // ---- increase / decrease of the water: Ne worst masses replaced, eq. (57)-(58)
    const double Pt = std::fabs(std::sin(u01() / t));
    if (ne_ > 0 && u01() < Pt && budgetLeft()) {
        std::vector<int> idx(N_);
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int p, int r) { return F_[p] < F_[r]; });
        for (int e = 0; e < ne_; ++e) {
            if (!budgetLeft()) break;
            const int w = idx[N_ - 1 - e];
            const double r = u01();
            Vec xn(D_);
            for (int j = 0; j < D_; ++j)
                xn[j] = xbest_[j] + r * (u01() * (U[j] - L[j]) + L[j]);
            clip(xn);
            F_[w] = eval(xn);
            X_[w] = std::move(xn);
            if (F_[w] < fbest_) { fbest_ = F_[w]; xbest_ = X_[w]; }
        }
    }

    updateStop(F_);
    printBest();
}

void FloodAlgorithm::end() {
    if (!end_local_refine_ || !prob_ || end_local_method_.empty() || best_x_.empty()) return;
    auto res = localSearch(end_local_method_, best_x_);
    if (!res.first.empty() && std::isfinite(res.second) && res.second < best_f_) {
        best_f_ = res.second;
        best_x_ = res.first;
    }
    printBest();
}

} // namespace optimsolution
