#include "rcmaes.h"
#include "nature_common.h"
#include "eigen_sym.h"
#include <limits>
#include <numeric>

namespace optimsolution {

void RestartCMAES::configure(const MethodConfig& mc)
{
    sigma0_frac_ = mc.getDbl("sigma0", 0.2);           // fraction of (ub - lb)
    if (!(sigma0_frac_ > 0.0)) sigma0_frac_ = 0.2;
    lambda_cfg_  = mc.getInt("lambda", 0);              // 0 = 4 + floor(3 ln n)
    incpop_      = mc.getDbl("incpopsize", 2.0);
    if (!(incpop_ >= 1.0)) incpop_ = 2.0;
    local_method_ = nature::lower(mc.getStr("local_method", ""));
    if (local_method_ == "none") local_method_.clear();
    local_rate_ = std::min(1.0, std::max(0.0, mc.getDbl("local_rate", 0.0)));
}

// periodic reflection into [lb, ub]
Vec RestartCMAES::toBox(const Vec& x) const
{
    const Vec& lb = prob_->lb();
    const Vec& ub = prob_->ub();
    Vec y(x.size());
    for (size_t j = 0; j < x.size(); ++j) {
        const double w = ub[j] - lb[j];
        if (!(w > 0.0) || !std::isfinite(x[j])) { y[j] = std::min(std::max(x[j], lb[j]), ub[j]); continue; }
        double t = std::fmod(x[j] - lb[j], 2.0 * w);
        if (t < 0.0) t += 2.0 * w;
        y[j] = lb[j] + (t <= w ? t : 2.0 * w - t);
    }
    return y;
}

void RestartCMAES::decompose()
{
    // enforce symmetry, then C = B diag(D^2) B^T
    for (int i = 0; i < n_; ++i)
        for (int j = 0; j < i; ++j) C_[i][j] = C_[j][i] = 0.5 * (C_[i][j] + C_[j][i]);
    std::vector<double> ev;
    symmetricEigen(C_, B_, ev);
    Dd_.assign(n_, 0.0);
    for (int i = 0; i < n_; ++i) Dd_[i] = std::sqrt(std::max(ev[i], 1e-300));
    eigen_gen_ = gen_;
}

void RestartCMAES::startRun(int lambda, double sigma, long maxiter)
{
    const int n = n_;
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    lambda_ = std::max(2, lambda);
    mu_ = lambda_ / 2;
    w_.assign(mu_, 0.0);
    double sw = 0.0, sw2 = 0.0;
    for (int i = 0; i < mu_; ++i) { w_[i] = std::log((lambda_ + 1) / 2.0) - std::log(i + 1.0); sw += w_[i]; }
    for (int i = 0; i < mu_; ++i) { w_[i] /= sw; sw2 += w_[i] * w_[i]; }
    mueff_ = 1.0 / sw2;
    cc_  = (4.0 + mueff_ / n) / (n + 4.0 + 2.0 * mueff_ / n);
    cs_  = (mueff_ + 2.0) / (n + mueff_ + 5.0);
    c1_  = 2.0 / ((n + 1.3) * (n + 1.3) + mueff_);
    cmu_ = std::min(1.0 - c1_, 2.0 * (mueff_ - 2.0 + 1.0 / mueff_) / ((n + 2.0) * (n + 2.0) + mueff_));
    ds_  = 1.0 + 2.0 * std::max(0.0, std::sqrt((mueff_ - 1.0) / (n + 1.0)) - 1.0) + cs_;
    chiN_ = std::sqrt((double)n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n));
    eigen_every_ = std::max(1, (int)std::floor(1.0 / (10.0 * n * (c1_ + cmu_))));

    const Vec& lb = prob_->lb();
    const Vec& ub = prob_->ub();
    m_.assign(n, 0.0);
    for (int j = 0; j < n; ++j) m_[j] = lb[j] + U01(rng_) * (ub[j] - lb[j]);   // x0 uniform in the box
    ps_.assign(n, 0.0);
    pc_.assign(n, 0.0);
    C_.assign(n, Vec(n, 0.0));
    B_.assign(n, Vec(n, 0.0));
    Dd_.assign(n, 1.0);
    for (int j = 0; j < n; ++j) { C_[j][j] = 1.0; B_[j][j] = 1.0; }
    sigma_ = sigma;
    gen_ = 0; eigen_gen_ = 0;
    maxiter_ = std::max(1L, maxiter);
    hist_best_.clear(); stag_best_.clear(); stag_med_.clear(); last_f_.clear();
    stop_run_ = false;
    run_start_evals_ = prob_->calls();
    setPopulation(lambda_);
}

void RestartCMAES::init()
{
    if (!prob_) return;
    n_ = prob_->dimension();
    const Vec& lb = prob_->lb();
    const Vec& ub = prob_->ub();
    double wmean = 0.0;
    for (int j = 0; j < n_; ++j) wmean += ub[j] - lb[j];
    wmean /= std::max(1, n_);
    sigma0_ = sigma0_frac_ * wmean;   // the run works in x; the box width is the same scale in every dim for the benchmarks
    lambda_def_ = (lambda_cfg_ >= 2) ? lambda_cfg_ : 4 + (int)std::floor(3.0 * std::log((double)n_));
    maxiter0_ = (long)(100 + 150.0 * (n_ + 3.0) * (n_ + 3.0) / std::sqrt((double)lambda_def_));
    irun_ = 0; runs_small_ = 0;
    evals_small_ = evals_large_ = 0;
    cur_small_ = true;                                  // pycma: the first run counts as small
    best_f_ = std::numeric_limits<double>::infinity();
    best_x_.assign(n_, 0.0);
    startRun(lambda_def_, sigma0_, maxiter0_);
}

bool RestartCMAES::runShouldStop() const
{
    if (stop_run_) return true;
    const int n = n_;
    if (gen_ >= maxiter_) return true;                                          // MaxIter
    // TolHistFun / TolFun
    const size_t histLen = 10 + (size_t)std::ceil(30.0 * n / lambda_);
    if (hist_best_.size() >= histLen) {
        const auto mm = std::minmax_element(hist_best_.begin(), hist_best_.end());
        const double rh = *mm.second - *mm.first;
        if (rh < 1e-12) return true;
        double lo = *mm.first, hi = *mm.second;
        for (double f : last_f_) { lo = std::min(lo, f); hi = std::max(hi, f); }
        if (hi - lo < 1e-11) return true;
    }
    // TolX
    bool tolx = true;
    for (int j = 0; j < n && tolx; ++j)
        if (sigma_ * std::max(std::fabs(pc_[j]), std::sqrt(C_[j][j])) >= 1e-12 * sigma0_) tolx = false;
    if (tolx) return true;
    // TolUpSigma
    const double dmax = *std::max_element(Dd_.begin(), Dd_.end());
    const double dmin = *std::min_element(Dd_.begin(), Dd_.end());
    if (sigma_ / sigma0_ > 1e20 * dmax) return true;
    // ConditionCov
    if ((dmax / dmin) * (dmax / dmin) > 1e14) return true;
    // NoEffectAxis
    {
        const int i = (int)(gen_ % n);
        bool same = true;
        for (int j = 0; j < n && same; ++j)
            if (m_[j] + 0.1 * sigma_ * Dd_[i] * B_[j][i] != m_[j]) same = false;
        if (same) return true;
    }
    // NoEffectCoord
    for (int j = 0; j < n; ++j)
        if (m_[j] + 0.2 * sigma_ * std::sqrt(C_[j][j]) == m_[j]) return true;
    // Stagnation (Hansen 2009)
    const size_t minLen = 120 + (size_t)std::ceil(30.0 * n / lambda_);
    if (stag_best_.size() > minLen) {
        size_t L = std::max(minLen, (size_t)(0.2 * stag_best_.size()));
        L = std::min(L, std::min((size_t)20000, stag_best_.size()));
        if (L >= 40) {
            auto med20 = [](std::vector<double> v) {
                std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
                return v[v.size() / 2];
            };
            const size_t s0 = stag_best_.size() - L;
            std::vector<double> ob(stag_best_.begin() + s0, stag_best_.begin() + s0 + 20);
            std::vector<double> nb(stag_best_.end() - 20, stag_best_.end());
            std::vector<double> om(stag_med_.begin() + s0, stag_med_.begin() + s0 + 20);
            std::vector<double> nm(stag_med_.end() - 20, stag_med_.end());
            if (med20(nb) >= med20(ob) && med20(nm) >= med20(om)) return true;
        }
    }
    return false;
}

void RestartCMAES::one_iteration()
{
    if (!prob_ || n_ == 0) return;
    if (prob_->calls() >= max_evals_) return;
    const int n = n_;
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    std::normal_distribution<double> N01(0.0, 1.0);

    if (runShouldStop()) {                                               // restart
        const long long spent = prob_->calls() - run_start_evals_;
        if (cur_small_) evals_small_ += spent; else evals_large_ += spent;
        ++irun_;
        int lam; double sig = sigma0_; long mi = maxiter0_;
        if (!bipop_) {
            lam = (int)std::lround(lambda_def_ * std::pow(incpop_, irun_));
            mi = (long)(100 + 150.0 * (n + 3.0) * (n + 3.0) / std::sqrt((double)lam));
            cur_small_ = false;
        } else if (evals_small_ < std::max(1LL, evals_large_)) {
            ++runs_small_;
            cur_small_ = true;
            const double mult = std::pow(incpop_, irun_ - runs_small_);
            const double u = U01(rng_);
            lam = (int)(lambda_def_ * std::pow(mult, u * u));
            sig = sigma0_ * std::pow(0.01, U01(rng_));
            mi = (long)std::min((double)maxiter0_, 0.5 * (double)evals_large_ / std::max(1, lam));
        } else {
            cur_small_ = false;
            const double mult = std::pow(incpop_, irun_ - runs_small_);
            lam = (int)std::lround(lambda_def_ * mult);
            mi = maxiter0_;
        }
        startRun(lam, sig, mi);
    }

    // sample and evaluate
    std::vector<Vec> Z(lambda_, Vec(n)), Y(lambda_, Vec(n)), X(lambda_, Vec(n));
    std::vector<double> fit(lambda_, std::numeric_limits<double>::infinity());
    int got = 0;
    for (int k = 0; k < lambda_; ++k) {
        if (prob_->calls() >= max_evals_) break;
        for (int i = 0; i < n; ++i) Z[k][i] = N01(rng_);
        for (int j = 0; j < n; ++j) {
            double s = 0.0;
            for (int i = 0; i < n; ++i) s += B_[j][i] * Dd_[i] * Z[k][i];
            Y[k][j] = s;
            X[k][j] = m_[j] + sigma_ * s;
        }
        const Vec xb = toBox(X[k]);
        fit[k] = nature::finiteOr(prob_->evaluate(xb));
        if (fit[k] < best_f_) { best_f_ = fit[k]; best_x_ = xb; }
        ++got;
    }
    if (got < lambda_) { printBest(); return; }                   // budget exhausted mid-generation

    std::vector<int> idx(lambda_);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return fit[a] < fit[b]; });

    // mean
    Vec yw(n, 0.0), zw(n, 0.0);
    for (int r = 0; r < mu_; ++r)
        for (int j = 0; j < n; ++j) { yw[j] += w_[r] * Y[idx[r]][j]; zw[j] += w_[r] * Z[idx[r]][j]; }
    for (int j = 0; j < n; ++j) m_[j] += sigma_ * yw[j];

    // step-size path: ps = (1-cs) ps + sqrt(cs(2-cs) mueff) B zw   (C^{-1/2} yw = B zw)
    const double csn = std::sqrt(cs_ * (2.0 - cs_) * mueff_);
    for (int j = 0; j < n; ++j) {
        double s = 0.0;
        for (int i = 0; i < n; ++i) s += B_[j][i] * zw[i];
        ps_[j] = (1.0 - cs_) * ps_[j] + csn * s;
    }
    double psn = 0.0;
    for (int j = 0; j < n; ++j) psn += ps_[j] * ps_[j];
    psn = std::sqrt(psn);
    ++gen_;
    const double hsig = (psn / std::sqrt(1.0 - std::pow(1.0 - cs_, 2.0 * gen_)) < (1.4 + 2.0 / (n + 1.0)) * chiN_) ? 1.0 : 0.0;
    const double ccn = std::sqrt(cc_ * (2.0 - cc_) * mueff_);
    for (int j = 0; j < n; ++j) pc_[j] = (1.0 - cc_) * pc_[j] + hsig * ccn * yw[j];

    // covariance
    const double dh = (1.0 - hsig) * cc_ * (2.0 - cc_);
    const double a = 1.0 + c1_ * dh - c1_ - cmu_;               // sum w = 1
    for (int i = 0; i < n; ++i)
        for (int j = 0; j <= i; ++j) {
            double rmu = 0.0;
            for (int r = 0; r < mu_; ++r) rmu += w_[r] * Y[idx[r]][i] * Y[idx[r]][j];
            C_[i][j] = a * C_[i][j] + c1_ * pc_[i] * pc_[j] + cmu_ * rmu;
            C_[j][i] = C_[i][j];
        }

    // step size
    sigma_ *= std::exp(std::min(1.0, (cs_ / ds_) * (psn / chiN_ - 1.0)));
    const int iq = std::min(lambda_ - 1, (int)std::ceil(0.1 + lambda_ / 4.0));
    if (fit[idx[0]] == fit[idx[iq]]) sigma_ *= std::exp(0.2 + cs_ / ds_);   // flat fitness
    if (!std::isfinite(sigma_) || !(sigma_ > 0.0)) stop_run_ = true;

    if (gen_ - eigen_gen_ >= eigen_every_) decompose();
    for (double v : Dd_) if (!std::isfinite(v)) stop_run_ = true;

    // histories for the termination tests
    const size_t histLen = 10 + (size_t)std::ceil(30.0 * n / lambda_);
    hist_best_.push_back(fit[idx[0]]);
    while (hist_best_.size() > histLen) hist_best_.pop_front();
    last_f_ = fit;
    stag_best_.push_back(fit[idx[0]]);
    stag_med_.push_back(fit[idx[lambda_ / 2]]);

    if (local_rate_ > 0.0 && !local_method_.empty() && prob_->calls() < max_evals_ &&
        U01(rng_) < local_rate_) {
        auto res = localSearch(local_method_, best_x_);
        if (std::isfinite(res.second) && res.second < best_f_) { best_f_ = res.second; best_x_ = res.first; }
    }
    printBest();
    updateStop(fit);
}

} // namespace optimsolution
