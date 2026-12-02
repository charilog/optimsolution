#include "snake.h"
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

void SnakeOptimizer::configure(const MethodConfig& mc) {
    np_cfg_     = mc.getInt("population", np_cfg_);
    c1_         = mc.getDbl("c1", c1_);
    c2_         = mc.getDbl("c2", c2_);
    c3_         = mc.getDbl("c3", c3_);
    threshold_  = mc.getDbl("threshold", threshold_);
    threshold2_ = mc.getDbl("threshold2", threshold2_);
    std::string e = mc.getStr("egg", egg_vector_ ? "vector" : "scalar");
    egg_vector_ = (e == "vector");
}

double SnakeOptimizer::eval(const Vec& x) {
    if (!budgetLeft()) return kInf;
    double f = prob_->evaluate(x);
    if (!std::isfinite(f)) f = kInf;
    if (f < best_f_) { best_f_ = f; best_x_ = x; }
    return f;
}

void SnakeOptimizer::bestOf(const Vec& f, int& idx) const {
    idx = 0;                                       // [~,idx] = min(f): first minimum
    for (int i = 1; i < (int)f.size(); ++i)
        if (f[i] < f[idx]) idx = i;
}

void SnakeOptimizer::init() {
    best_x_.clear();
    best_f_ = kInf;
    if (!prob_) return;
    D_ = prob_->dimension();
    N_ = (np_cfg_ >= 2) ? np_cfg_ : 30;
    setPopulation(N_);
    Nm_ = (int)std::lround(N_ / 2.0);              // MATLAB round(N/2)
    if (Nm_ >= N_) Nm_ = N_ - 1;
    Nf_ = N_ - Nm_;

    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    Initializer initSampler;
    initSampler.configure(initopt_);
    auto X0 = initSampler.samplePopulation(*prob_, rng_, N_);
    std::vector<Vec> X;
    Vec F;
    for (int i = 0; i < N_ && i < (int)X0.size(); ++i) {
        Vec x = X0[i];
        for (int j = 0; j < D_; ++j) x[j] = std::min(std::max(x[j], L[j]), U[j]);
        F.push_back(eval(x));
        X.push_back(std::move(x));
    }
    if ((int)X.size() < N_) return;                // budget smaller than the population

    Xm_.assign(X.begin(), X.begin() + Nm_);
    Xf_.assign(X.begin() + Nm_, X.end());
    fm_.assign(F.begin(), F.begin() + Nm_);
    ff_.assign(F.begin() + Nm_, F.end());
    int bm, bf;
    bestOf(fm_, bm);
    bestOf(ff_, bf);
    xbest_m_ = Xm_[bm]; fbest_m_ = fm_[bm];
    xbest_f_ = Xf_[bf]; fbest_f_ = ff_[bf];
    xfood_ = (fbest_m_ < fbest_f_) ? xbest_m_ : xbest_f_;   // SO.m: Xfood = X(gbest) (same point)

    T_ = std::max(1LL, (long long)((max_evals_ - N_) / N_));
    t_ = 0;
    updateStop(F);
    printBest();
}

void SnakeOptimizer::evaluateGroup(std::vector<Vec>& X, Vec& F, std::vector<Vec>& Xn) {
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    for (size_t i = 0; i < X.size(); ++i) {
        if (!budgetLeft()) return;
        Vec& x = Xn[i];
        for (int j = 0; j < D_; ++j) {
            if (std::isnan(x[j])) x[j] = X[i][j];
            x[j] = std::min(std::max(x[j], L[j]), U[j]);
        }
        double y = eval(x);
        if (y < F[i]) { F[i] = y; X[i] = x; }
    }
}

void SnakeOptimizer::one_iteration() {
    if (!prob_ || Xm_.empty() || Xf_.empty() || !budgetLeft()) return;
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    ++t_;
    const double t = (double)t_, T = (double)T_;
    const double Temp = std::exp(-(t / T));                       // eq. (4)
    double Q = c1_ * std::exp((t - T) / T);                       // eq. (5)
    if (Q > 1.0) Q = 1.0;

    std::vector<Vec> Xnm(Nm_, Vec(D_)), Xnf(Nf_, Vec(D_));

    if (Q < threshold_) {
        // ---- exploration phase (no food), eq. (6)-(9)
        for (int i = 0; i < Nm_; ++i)
            for (int j = 0; j < D_; ++j) {
                const int r = randInt(Nm_);
                const double Fl = flag();
                const double Am = std::exp(-fm_[r] / (fm_[i] + kEps));
                Xnm[i][j] = Xm_[r][j] + Fl * c2_ * Am * ((U[j] - L[j]) * u01() + L[j]);
            }
        for (int i = 0; i < Nf_; ++i)
            for (int j = 0; j < D_; ++j) {
                const int r = randInt(Nf_);
                const double Fl = flag();
                const double Af = std::exp(-ff_[r] / (ff_[i] + kEps));
                Xnf[i][j] = Xf_[r][j] + Fl * c2_ * Af * ((U[j] - L[j]) * u01() + L[j]);
            }
    } else if (Temp > threshold2_) {
        // ---- exploitation, hot: around the food, eq. (10)
        for (int i = 0; i < Nm_; ++i) {
            const double Fl = flag();
            for (int j = 0; j < D_; ++j)
                Xnm[i][j] = xfood_[j] + c3_ * Fl * Temp * u01() * (xfood_[j] - Xm_[i][j]);
        }
        for (int i = 0; i < Nf_; ++i) {
            const double Fl = flag();
            for (int j = 0; j < D_; ++j)
                Xnf[i][j] = xfood_[j] + Fl * c3_ * Temp * u01() * (xfood_[j] - Xf_[i][j]);
        }
    } else if (u01() > 0.6) {
        // ---- cold, fight mode, eq. (11)-(14)
        for (int i = 0; i < Nm_; ++i) {
            const double FM = std::exp(-fbest_f_ / (fm_[i] + kEps));
            for (int j = 0; j < D_; ++j)
                Xnm[i][j] = Xm_[i][j] + c3_ * FM * u01() * (Q * xbest_f_[j] - Xm_[i][j]);
        }
        for (int i = 0; i < Nf_; ++i) {
            const double FF = std::exp(-fbest_m_ / (ff_[i] + kEps));
            for (int j = 0; j < D_; ++j)
                Xnf[i][j] = Xf_[i][j] + c3_ * FF * u01() * (Q * xbest_m_[j] - Xf_[i][j]);
        }
    } else {
        // ---- cold, mating mode, eq. (15)-(18)
        for (int i = 0; i < Nm_; ++i) {
            const int k = std::min(i, Nf_ - 1);
            const double Mm = std::exp(-ff_[k] / (fm_[i] + kEps));
            for (int j = 0; j < D_; ++j)
                Xnm[i][j] = Xm_[i][j] + c3_ * u01() * Mm * (Q * Xf_[k][j] - Xm_[i][j]);
        }
        for (int i = 0; i < Nf_; ++i) {
            const int k = std::min(i, Nm_ - 1);
            const double Mf = std::exp(-fm_[k] / (ff_[i] + kEps));
            for (int j = 0; j < D_; ++j)
                Xnf[i][j] = Xf_[i][j] + c3_ * u01() * Mf * (Q * Xm_[k][j] - Xf_[i][j]);
        }
        // eggs hatch: replace the trials of the worst male and female, eq. (19)-(20)
        if (flag() == 1.0) {
            auto egg = [&](Vec& x) {
                const double r = u01();
                for (int j = 0; j < D_; ++j)
                    x[j] = L[j] + (egg_vector_ ? u01() : r) * (U[j] - L[j]);
            };
            int wm = 0, wf = 0;                                    // [~,i] = max(f): first maximum
            for (int i = 1; i < Nm_; ++i) if (fm_[i] > fm_[wm]) wm = i;
            for (int i = 1; i < Nf_; ++i) if (ff_[i] > ff_[wf]) wf = i;
            egg(Xnm[wm]);
            egg(Xnf[wf]);
        }
    }

    // clip, evaluate, greedy selection (males first, as SO.m)
    evaluateGroup(Xm_, fm_, Xnm);
    evaluateGroup(Xf_, ff_, Xnf);

    int bm, bf;
    bestOf(fm_, bm);
    bestOf(ff_, bf);
    if (fm_[bm] < fbest_m_) { xbest_m_ = Xm_[bm]; fbest_m_ = fm_[bm]; }
    if (ff_[bf] < fbest_f_) { xbest_f_ = Xf_[bf]; fbest_f_ = ff_[bf]; }
    xfood_ = (fbest_m_ < fbest_f_) ? xbest_m_ : xbest_f_;

    Vec all(fm_);
    all.insert(all.end(), ff_.begin(), ff_.end());
    updateStop(all);
    printBest();
}

void SnakeOptimizer::end() {
    if (!end_local_refine_ || !prob_ || end_local_method_.empty() || best_x_.empty()) return;
    auto res = localSearch(end_local_method_, best_x_);
    if (!res.first.empty() && std::isfinite(res.second) && res.second < best_f_) {
        best_f_ = res.second;
        best_x_ = res.first;
    }
    printBest();
}

} // namespace optimsolution
