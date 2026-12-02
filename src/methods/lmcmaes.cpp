#include "lmcmaes.h"
#include "init.h"
#include "options.h"

#include <numeric>   // iota, accumulate
#include <cassert>

namespace optimsolution {

// =========================================================================
//  configure
// =========================================================================
void LMCMAES::configure(const MethodConfig& mc)
{
    lambda_cfg_ = mc.getInt("lambda",     lambda_cfg_);
    pop_cfg_    = mc.getInt("population", pop_cfg_);

    sigma0_ = mc.getDbl("sigma0", sigma0_);
    if (sigma0_ <= 0.0) sigma0_ = 0.3;

    int mcfg = mc.getInt("m_vectors", -1);
    if (mcfg > 0) m_vec_ = mcfg;

    // PSR parameters
    c_sigma_ = mc.getDbl("c_sigma", c_sigma_);
    {
        double d_cfg = mc.getDbl("d_sigma", -1.0);
        if (d_cfg > 0.0) { d_sigma_ = d_cfg; d_sigma_from_cfg_ = true; }
    }
    zstar_ = mc.getDbl("zstar", zstar_);
    c_c_cfg_    = mc.getDbl("c_c", c_c_cfg_);
    nsteps_cfg_ = mc.getInt("n_steps", nsteps_cfg_);
    mirrored_   = mc.getBool("mirrored", mirrored_);

    // in-run local search
    local_method_ = mc.getStr("local_method", local_method_);
    local_rate_   = mc.getDbl("local_rate",   local_rate_);
    if (local_rate_ < 0.0) local_rate_ = 0.0;
    if (local_rate_ > 1.0) local_rate_ = 1.0;

    // final local refinement
    end_local_refine_ = mc.getBool("end_local_refine", end_local_refine_);
    end_local_method_ = mc.getStr("end_local_method",  end_local_method_);
}

// =========================================================================
//  init
// =========================================================================
void LMCMAES::init()
{
    if (!prob_) return;
    const int D = prob_->dimension();
    if (D <= 0) return;

    iter_     = 0;
    n_stored_ = 0;
    s_        = 0.0;

    // ---- population size ----
    const int lambda_auto =
        std::max(4, 4 + static_cast<int>(3.0 * std::log(static_cast<double>(D))));

    if      (lambda_cfg_ > 0) lambda_ = lambda_cfg_;
    else if (pop_cfg_    > 0) lambda_ = pop_cfg_;
    else                      lambda_ = lambda_auto;
    if (lambda_ < 4) lambda_ = 4;

    mu_ = lambda_ / 2;
    if (mu_ < 1) mu_ = 1;

    // ---- weights: w_i = (ln(mu+1) - ln(i)) / (mu*ln(mu+1) - Σln(j))
    //   Loshchilov 2014, Algorithm 6 ----
    w_.resize(mu_);
    {
        // CMA-ES default recombination weights (Hansen 2016; PyPop7 ES base):
        // w_i ~ ln((lambda+1)/2) - ln(i), i = 1..mu, normalised to sum 1.
        double wsum = 0.0;
        for (int i = 1; i <= mu_; ++i) {
            w_[i-1] = std::log(0.5 * (lambda_ + 1.0)) - std::log((double)i);
            wsum += w_[i-1];
        }
        for (double& wi : w_) wi /= wsum;
    }
    {
        double wsq = 0.0;
        for (double wi : w_) wsq += wi * wi;
        mu_eff_ = 1.0 / wsq;
    }

    // ---- algorithm parameters (Algorithm 7, Loshchilov 2017) ----
    if (m_vec_ <= 0) m_vec_ = lambda_auto;   // m = 4 + floor(3 ln n)
    m_vec_ = std::min(m_vec_, D);
    if (m_vec_ <  1) m_vec_ = 1;

    // nsteps_: temporal target distance between stored vectors.
    // 2014 paper: nsteps = m_vec.  2017 paper: nsteps = n (problem dimension).
    // Using D gives much better temporal diversity, especially for small D.
    // AUDIT FIX: Loshchilov (2014) / PyPop7 defaults: n_steps = m, c_c = 1/m.
    // The previous code used n_steps = D and c_c = sqrt(0.5/D), a mix of
    // settings from different papers that never matched each other.
    nsteps_ = (nsteps_cfg_ > 0) ? nsteps_cfg_ : m_vec_;
    c_c_    = (c_c_cfg_ > 0.0 && c_c_cfg_ <= 1.0) ? c_c_cfg_ : 1.0 / (double)m_vec_;

    c1_  = 1.0 / (10.0 * std::log(static_cast<double>(D) + 1.0));
    a_   = std::sqrt(1.0 - c1_);

    // d_sigma_: PSR damping. Paper: 1.0 (both editions).
    if (!d_sigma_from_cfg_) {
        d_sigma_ = 1.0;
    }

    setPopulation(lambda_);

    // ---- mean initialization ----
    const auto& L = prob_->lb();
    const auto& U = prob_->ub();
    m_.assign(D, 0.0);
    const bool have_bounds = (static_cast<int>(L.size()) == D &&
                              static_cast<int>(U.size()) == D);
    // BUGFIX (centre bias): the mean used to start at the CENTRE of the box.
    // Many classical benchmarks (sphere, rastrigin, ackley, griewank, ...)
    // have their optimum exactly there, so this method evaluated the global
    // optimum with its very first samples (rastrigin, D=10: f = 0 within 200
    // evaluations) while every population method had to find it. The mean
    // is now one point drawn with the [init] options (a different start for
    // every run seed), like the initial population of the other methods.
    (void)have_bounds;
    {
        Initializer initSampler;
        initSampler.configure(initopt_);
        auto X0 = initSampler.samplePopulation(*prob_, rng_, 1);
        if (!X0.empty() && static_cast<int>(X0[0].size()) == D)
            m_ = X0[0];
    }

    // ---- initial sigma ----
    if (have_bounds) {
        double avg_range = 0.0;
        for (int j = 0; j < D; ++j) avg_range += U[j] - L[j];
        avg_range /= static_cast<double>(D);
        if (avg_range <= 0.0) avg_range = 1.0;
        sigma_ = sigma0_ * avg_range;
    } else {
        sigma_ = sigma0_;
    }
    sigma_init_ = sigma_;

    // ---- direction-vector ring buffer ----
    P_.assign(m_vec_, Vec(D, 0.0));
    V_.assign(m_vec_, Vec(D, 0.0));
    b_.assign(m_vec_, 0.0);
    d_.assign(m_vec_, 0.0);
    // j_[i] will be valid only for i < n_stored_.
    // Pre-fill j_ sequentially so az/ainvz can rely on j_[0..n_stored_-1].
    j_.resize(m_vec_);
    l_.assign(m_vec_, -1);  // -1 = slot not yet written
    for (int k = 0; k < m_vec_; ++k) j_[k] = k;

    // ---- evolution path ----
    pc_.assign(D, 0.0);

    // ---- previous generation FX ----
    FX_prev_.clear();
    prev_sampled_ = 0;

    // ---- evaluate initial mean ----
    best_x_ = m_;
    best_f_ = safeEval(best_x_);   // uses safeEval so best is set correctly

    FX_.assign(1, best_f_);
    updateStop(FX_);
    printBest();
}

// =========================================================================
//  safeEval
//  Evaluates the problem and IMMEDIATELY updates best_f_ / best_x_.
//  Always returns a finite double (NaN/inf → +inf).
//  BUG FIX: sanitize before best comparison, not after.
// =========================================================================
double LMCMAES::safeEval(const Vec& x)
{
    double f = prob_->evaluate(x);
    if (!std::isfinite(f)) f = std::numeric_limits<double>::infinity();
    if (f < best_f_) {
        best_f_ = f;
        best_x_ = x;
    }
    return f;
}

// =========================================================================
//  Az (Algorithm 3, Loshchilov 2014): x = A z, A rebuilt from the n_stored_
//  pairs (p, v), oldest first. Every dot product uses the ORIGINAL z.
// =========================================================================
LMCMAES::Vec LMCMAES::az(const Vec& z) const
{
    const int D = (int)z.size();
    Vec x = z;
    for (int t = 0; t < n_stored_; ++t) {
        const int jt = j_[t];
        const Vec& v = V_[jt];
        const Vec& p = P_[jt];
        double k = 0.0;
        for (int q = 0; q < D; ++q) k += v[q] * z[q];
        k *= b_[jt];
        for (int q = 0; q < D; ++q) x[q] = a_ * x[q] + k * p[q];
    }
    return x;
}

// =========================================================================
//  Ainvz (Algorithm 4): x = A_i^{-1} v using the first i stored vectors.
//  Here the dot product uses the RUNNING x (inverse factors are applied in
//  sequence), exactly as in the paper / PyPop7.
// =========================================================================
LMCMAES::Vec LMCMAES::ainvz(const Vec& vin, int i) const
{
    const int D = (int)vin.size();
    const double c = 1.0 / a_;
    Vec x = vin;
    for (int t = 0; t < i; ++t) {
        const int jt = j_[t];
        const Vec& v = V_[jt];
        double k = 0.0;
        for (int q = 0; q < D; ++q) k += v[q] * x[q];
        k *= d_[jt];
        for (int q = 0; q < D; ++q) x[q] = c * x[q] - k * v[q];
    }
    return x;
}

// =========================================================================
//  updateSet (Algorithm 5 "UpdateSet"): choose which stored vector to drop
//  so that the stored generations stay roughly n_steps apart. Returns i_min,
//  the first position in j_ whose v-vector has to be recomputed.
// =========================================================================
int LMCMAES::updateSet(int t)
{
    int i_min = 1;
    if (t < m_vec_) {
        j_[t] = t;
    } else {
        int d_min = l_[j_[1]] - l_[j_[0]];
        for (int j = 2; j < m_vec_; ++j) {
            const int d_cur = l_[j_[j]] - l_[j_[j - 1]];
            if (d_cur < d_min) { d_min = d_cur; i_min = j; }
        }
        if (d_min >= nsteps_) i_min = 0;   // all gaps big enough: drop the oldest
        const int upd = j_[i_min];
        for (int j = i_min; j < m_vec_ - 1; ++j) j_[j] = j_[j + 1];
        j_[m_vec_ - 1] = upd;
    }
    n_stored_ = std::min(t + 1, m_vec_);
    l_[j_[n_stored_ - 1]] = t;
    return i_min;
}

// =========================================================================
//  Population success rule (Loshchilov 2014, Sec. 3.3), on the RAW (unsorted)
//  fitness of the current and previous generations, both of size lambda.
// =========================================================================
void LMCMAES::updateSigmaPSR()
{
    const int lam = lambda_;
    if ((int)FX_prev_.size() != lam || (int)FX_.size() != lam) return;
    std::vector<int> idx(2 * lam);
    std::iota(idx.begin(), idx.end(), 0);
    auto val = [&](int k) { return (k < lam) ? FX_[k] : FX_prev_[k - lam]; };
    std::stable_sort(idx.begin(), idx.end(), [&](int p, int q) { return val(p) < val(q); });
    // rank r (0 = best) scores 2*lam-1-r, as PyPop7's rr = arange(2*lam,0,-1)-1
    double zsum = 0.0;
    for (int r = 0; r < 2 * lam; ++r) {
        const double score = (double)(2 * lam - 1 - r);
        zsum += (idx[r] < lam) ? score : -score;
    }
    const double z_psr = zsum / ((double)lam * (double)lam) - zstar_;
    s_ = (1.0 - c_sigma_) * s_ + c_sigma_ * z_psr;
    sigma_ *= std::exp(s_ / d_sigma_);
}

void LMCMAES::ensureBounds(Vec& x)
{
    const auto& L = prob_->lb();
    const auto& U = prob_->ub();
    const int D = prob_->dimension();
    const int m = std::min(D, static_cast<int>(x.size()));
    const bool have = (static_cast<int>(L.size()) == D &&
                       static_cast<int>(U.size()) == D);
    if (!have) {
        for (auto& v : x) if (!std::isfinite(v)) v = 0.0;
        return;
    }
    for (int j = 0; j < m; ++j) {
        if (!std::isfinite(x[j])) x[j] = 0.5 * (L[j] + U[j]);
        if (x[j] < L[j]) x[j] = L[j];
        if (x[j] > U[j]) x[j] = U[j];
    }
}

// =========================================================================
//  one_iteration: one LM-CMA-ES generation (Loshchilov 2014; PyPop7 LMCMAES)
// =========================================================================
void LMCMAES::one_iteration()
{
    if (!prob_) return;
    if (prob_->calls() >= max_evals_) return;
    const int D = prob_->dimension();

    // 1. Sample lambda offspring  x_k = m + s_k sigma A z  (mirrored pairs)
    std::normal_distribution<double> N01(0.0, 1.0);
    X_.assign(lambda_, Vec());
    std::vector<double> F(lambda_, std::numeric_limits<double>::infinity());
    int sign = 1;
    Vec Az;
    for (int k = 0; k < lambda_; ++k) {
        if (prob_->calls() >= max_evals_) {   // budget exhausted mid-generation:
            updateStop(FX_);                  // no distribution update (as PyPop7)
            printBest();
            return;
        }
        if (sign == 1 || !mirrored_) {
            Vec z(D);
            for (int q = 0; q < D; ++q) z[q] = N01(rng_);
            Az = az(z);
        }
        const double sg = mirrored_ ? (double)sign : 1.0;
        Vec x(D);
        for (int q = 0; q < D; ++q) x[q] = m_[q] + sg * sigma_ * Az[q];
        ensureBounds(x);
        F[k] = safeEval(x);
        X_[k] = std::move(x);
        sign = -sign;
    }

    // 2. Recombination (mu best, weighted)
    std::vector<int> order(lambda_);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int p, int q) { return F[p] < F[q]; });
    Vec m_new(D, 0.0);
    for (int i = 0; i < mu_; ++i) {
        const Vec& xi = X_[order[i]];
        for (int q = 0; q < D; ++q) m_new[q] += w_[i] * xi[q];
    }

    // 3. Evolution path
    const double pc2 = std::sqrt(c_c_ * (2.0 - c_c_) * mu_eff_);
    for (int q = 0; q < D; ++q)
        pc_[q] = (1.0 - c_c_) * pc_[q] + pc2 * (m_new[q] - m_[q]) / sigma_;

    // 4. Store p_c, recompute every v that depends on a replaced vector
    //    (AUDIT FIX: v = A^{-1} p, NOT v = p as before).
    const int i_min = updateSet(iter_);
    P_[j_[n_stored_ - 1]] = pc_;
    const double bd1 = std::sqrt(1.0 - c1_);
    const double bd2 = c1_ / (1.0 - c1_);
    for (int i = (i_min == 1 ? 0 : i_min); i < n_stored_; ++i) {
        const int ji = j_[i];
        V_[ji] = ainvz(P_[ji], i);
        double vn = 0.0;
        for (double v : V_[ji]) vn += v * v;
        if (!(vn > 0.0) || !std::isfinite(vn)) { b_[ji] = 0.0; d_[ji] = 0.0; continue; }
        const double bd3 = std::sqrt(1.0 + bd2 * vn);
        b_[ji] = bd1 / vn * (bd3 - 1.0);
        d_[ji] = 1.0 / (bd1 * vn) * (1.0 - 1.0 / bd3);
    }

    // 5. Step size: population success rule (needs the previous generation)
    FX_ = F;
    if (iter_ > 0) updateSigmaPSR();
    FX_prev_ = F;
    prev_sampled_ = lambda_;
    m_ = m_new;
    // AUDIT FIX: no artificial sigma floor/ceiling (the old 1e-8*sigma0 floor
    // stopped convergence at ~1e-7 on cigar). Only guard against breakdown.
    if (!std::isfinite(sigma_) || sigma_ <= 0.0) sigma_ = sigma_init_;

    // 6. Optional in-run local search
    if (!local_method_.empty() && local_rate_ > 0.0 &&
        prob_->calls() < max_evals_) {
        std::uniform_real_distribution<double> U01(0.0, 1.0);
        if (U01(rng_) < local_rate_) {
            auto res = localSearch(local_method_, best_x_);
            const Vec& xloc = res.first;
            const double floc = res.second;
            if (!xloc.empty() &&
                static_cast<int>(xloc.size()) == D &&
                std::isfinite(floc) && floc < best_f_) {
                best_f_ = floc;
                best_x_ = xloc;
            }
        }
    }

    updateStop(FX_);
    printBest();
    ++iter_;
}

// =========================================================================
//  end
// =========================================================================
void LMCMAES::end()
{
    if (!prob_) return;
    const int D = prob_->dimension();
    if (D <= 0) return;

    if (end_local_refine_ && !end_local_method_.empty() && !best_x_.empty()) {
        auto res = localSearch(end_local_method_, best_x_);
        const Vec& xloc = res.first;
        const double floc = res.second;
        if (!xloc.empty() &&
            static_cast<int>(xloc.size()) == D &&
            std::isfinite(floc) && floc < best_f_) {
            best_f_ = floc;
            best_x_ = xloc;
        }
        printBest();
    }

    if (!FX_.empty()) updateStop(FX_);
}

} // namespace optimsolution
