#include "mfo.h"
#include "init.h"
#include <cstdio>
#include <cmath>
#include <limits>

namespace optimsolution {

static constexpr double kPI = 3.141592653589793238462643383279502884;

void MFO::ensureBounds(Vec& v){
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    for (size_t j=0; j<v.size(); ++j){
        double lo = (j < L.size() ? L[j] : -1.0);
        double hi = (j < U.size() ? U[j] :  1.0);
        if (lo > hi) std::swap(lo, hi);
        if (!std::isfinite(v[j])) v[j] = 0.5*(lo + hi);
        if (v[j] < lo) v[j] = lo;   // same clipping as the reference code
        if (v[j] > hi) v[j] = hi;   // (Flag4ub / Flag4lb)
    }
}

void MFO::init(){
    if (!prob_) return;

    const int D = prob_->dimension();
    // population = 0 (or unset): 30 moths, as in the experiments of
    // Mirjalili (2015).
    const int N = std::max(4, (pop_override_ >= 4 ? pop_override_ : 30));
    this->setPopulation(N);

    X_.clear(); FX_.clear(); flames_.clear(); FF_.clear();

    Initializer initSampler;
    initSampler.configure(initopt_);
    X_ = initSampler.samplePopulation(*prob_, rng_, N);

    FX_.assign(N, std::numeric_limits<double>::infinity());
    best_f_ = std::numeric_limits<double>::infinity();
    best_x_.assign(D, 0.0);

    for (int i=0; i<N; ++i){
        if (prob_->calls() >= max_evals_) break;
        ensureBounds(X_[i]);
        FX_[i] = eval(X_[i]);
        if (FX_[i] < best_f_) { best_f_ = FX_[i]; best_x_ = X_[i]; }
    }

    // Max_iteration T: the initial population uses N evaluations, each
    // iteration uses N more.
    T_ = std::max<long long>(1, (max_evals_ - (long long)N) / std::max(1, N));

    iter_ = 0;

    if (debug_mfo_) {
        std::string lm  = (local_method_.empty() ? std::string("none") : local_method_);
        std::string fem = (end_local_method_.empty() ? std::string("none") : end_local_method_);
        std::fprintf(stdout,
            "[mfo] cfg -> N=%d (population() now=%d, override=%d), T=%lld, b=%.4f, in-run: %s @ %.4f, final@end: %s (%s)\n",
            N, population(), pop_override_, T_, b_, lm.c_str(), local_rate_,
            end_local_refine_ ? "on" : "off", fem.c_str());
        std::fflush(stdout);
    }

    printBest();
}

void MFO::one_iteration(){
    if (!prob_) return;
    const int D = prob_->dimension();
    const int N = (int)X_.size();
    if (N <= 0) return;

    // Iteration counter l = 1..T as in the paper / reference code.
    const double l    = (double)(iter_ + 1);
    const double prog = std::min(1.0, l / (double)T_);

    // eq. (3.14): flame_no = round(N - l*(N-1)/T)
    int flame_no = (int)std::lround((double)N - prog * (double)(N - 1));
    if (flame_no < 1) flame_no = 1;
    if (flame_no > N) flame_no = N;

    // r (called 'a' in the reference code): linearly from -1 to -2
    const double r = -1.0 - prog;

    // ---- Update flames: best N of (previous flames U current moths) -------
    {
        std::vector<const Vec*>  pool;  pool.reserve(2*N);
        std::vector<double>      fpool; fpool.reserve(2*N);
        for (int i=0; i<N; ++i){ pool.push_back(&X_[i]); fpool.push_back(FX_[i]); }
        for (size_t k=0; k<flames_.size(); ++k){ pool.push_back(&flames_[k]); fpool.push_back(FF_[k]); }

        std::vector<int> idx(pool.size());
        std::iota(idx.begin(), idx.end(), 0);
        const int keep = std::min<int>(N, (int)idx.size());
        std::partial_sort(idx.begin(), idx.begin() + keep, idx.end(),
                          [&](int a, int b){ return fpool[a] < fpool[b]; });

        std::vector<Vec>    newF;  newF.reserve(keep);
        std::vector<double> newFF; newFF.reserve(keep);
        for (int k=0; k<keep; ++k){ newF.push_back(*pool[idx[k]]); newFF.push_back(fpool[idx[k]]); }
        flames_.swap(newF);
        FF_.swap(newFF);
    }

    // Optional framework extension (not in the paper): local search on the
    // best flame. Works on the memory only, so moth dynamics are unchanged.
    if (local_rate_ > 0.0 && !local_method_.empty() && prob_->calls() < max_evals_){
        std::uniform_real_distribution<double> Uls(0.0, 1.0);
        if (Uls(rng_) < local_rate_){
            auto [xloc, floc] = localSearch(local_method_, flames_[0]);
            if (std::isfinite(floc) && floc < FF_[0]){
                flames_[0] = std::move(xloc);
                FF_[0]     = floc;
            }
        }
    }

    if (FF_[0] < best_f_) { best_f_ = FF_[0]; best_x_ = flames_[0]; }

    // ---- Move moths around their flames (eq. 3.12 - 3.13) ------------------
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    for (int i=0; i<N; ++i){
        if (prob_->calls() >= max_evals_) break;

        // moth i -> flame i; moths beyond flame_no use the last flame
        const int jfl = std::min(i, flame_no - 1);
        const Vec& F = flames_[jfl];

        for (int j=0; j<D; ++j){
            const double dist = std::fabs(F[j] - X_[i][j]);
            const double t    = (r - 1.0) * U01(rng_) + 1.0;   // t ~ U[r, 1]
            X_[i][j] = dist * std::exp(b_ * t) * std::cos(2.0 * kPI * t) + F[j];
        }

        ensureBounds(X_[i]);
        FX_[i] = eval(X_[i]);                 // always accepted (no greedy selection)

        if (FX_[i] < best_f_){
            best_f_ = FX_[i];
            best_x_ = X_[i];
        }
    }

    iter_++;

    printBest();
    updateStop(FX_);
}

void MFO::end(){
    if (!end_local_refine_ || !prob_) return;
    if (end_local_method_.empty())     return;

    // Framework extension (not in the paper): refine the best solution found.
    auto [xloc, floc] = localSearch(end_local_method_, best_x_);
    if (std::isfinite(floc) && floc < best_f_) {
        best_f_ = floc;
        best_x_ = std::move(xloc);
        if (!flames_.empty()) { flames_[0] = best_x_; FF_[0] = best_f_; }
    }

    printBest();
}

} // namespace optimsolution
