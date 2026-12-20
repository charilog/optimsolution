// GRACE -- Gradient-informed Relay with Adaptive Credit of Engines.
// Design and parameters: see grace.h.
#include "grace.h"
#include "init.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <numeric>
#include <sstream>
#include <cstdio>
#include <cstdlib>

namespace optimsolution {

namespace {

inline double gdot(const Vec& a, const Vec& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

inline double gnorm2(const Vec& a) { return std::sqrt(gdot(a, a)); }

constexpr double kPi = 3.14159265358979323846;

std::string lowerNoSpace(std::string v) {
    for (char& c : v) c = (char)std::tolower((unsigned char)c);
    v.erase(std::remove_if(v.begin(), v.end(), [](unsigned char c) { return std::isspace(c); }), v.end());
    return v;
}

} // namespace

// =============================================================================
//  Configuration
// =============================================================================
void GRACE::configure(const MethodConfig& mc) {
    const int popCfg = mc.getInt("population", 0);
    np_cfg_ = (popCfg > 3) ? popCfg : 100;
    pop_ = np_cfg_;
    H_                 = std::max(1, mc.getInt("memory_size", H_));
    arc_rate_          = std::max(0.0, mc.getDbl("archive_rate", arc_rate_));
    pbest_rate_        = std::min(1.0, std::max(0.0, mc.getDbl("pbest_rate", pbest_rate_)));
    xw_                = std::min(1.0, std::max(0.0, mc.getDbl("crossover_weight", xw_)));
    slice_cfg_         = (long long)mc.getDbl("slice", 0.0);
    ls_per_epoch_      = std::max(1, mc.getInt("ls_per_epoch", ls_per_epoch_));
    p_min_             = std::min(0.25, std::max(0.0, mc.getDbl("credit_floor", p_min_)));
    credit_alpha_      = std::min(1.0, std::max(0.01, mc.getDbl("credit_alpha", credit_alpha_)));
    restart_window_    = std::max(1, mc.getInt("restart_window", restart_window_));
    restart_threshold_ = mc.getDbl("restart_threshold", restart_threshold_);
    elite_return_at_   = mc.getDbl("elite_return", elite_return_at_);
    qn_m_              = std::max(1, mc.getInt("qn_memory", qn_m_));
    es_lmix_           = std::max(1, mc.getInt("es_mixing", es_lmix_));
    use_gradient_info_ = mc.getInt("gradient_info", use_gradient_info_ ? 1 : 0) != 0;
    use_shared_dirs_   = mc.getInt("shared_directions", use_shared_dirs_ ? 1 : 0) != 0;
    engines_           = lowerNoSpace(mc.getStr("engines", engines_));
    de_floor_          = mc.getDbl("de_floor", de_floor_);
    de_in_pool_        = mc.getInt("de_in_pool", de_in_pool_ ? 1 : 0) != 0;
    cls_random_shrink_ = mc.getInt("cls_random_shrink", cls_random_shrink_ ? 1 : 0) != 0;
    cls_shrink_spread_ = std::min(0.45, std::max(0.0, mc.getDbl("cls_shrink_spread", cls_shrink_spread_)));
}

// =============================================================================
//  Helpers
// =============================================================================
double GRACE::eval(const Vec& x) {
    if (!budgetLeft()) return std::numeric_limits<double>::infinity();
    double f = prob_->evaluate(x);
    if (!std::isfinite(f)) f = std::numeric_limits<double>::infinity();
    if (f < best_f_) { best_f_ = f; best_x_ = x; }
    return f;
}

void GRACE::clip(Vec& x) const {
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    for (int i = 0; i < D_; ++i) {
        if (x[i] < L[i]) x[i] = L[i];
        else if (x[i] > U[i]) x[i] = U[i];
    }
}

void GRACE::setIncumbent(const Vec& x, double f) {
    if (f < cur_f_) { cur_x_ = x; cur_f_ = f; }
}

void GRACE::pushDirection(const Vec& from, const Vec& to) {
    if ((int)from.size() != D_ || (int)to.size() != D_) return;
    Vec v(D_);
    for (int i = 0; i < D_; ++i) v[i] = to[i] - from[i];
    const double n = gnorm2(v);
    if (!(n > 0.0) || !std::isfinite(n)) return;
    const double sc = std::sqrt((double)D_) / n;
    for (double& c : v) c *= sc;
    dirs_.push_back(std::move(v));
    while ((int)dirs_.size() > dir_cap_) dirs_.pop_front();
}

Vec GRACE::populationSpread() const {
    Vec sd(D_, 0.0);
    const int NP = (int)X_.size();
    if (NP < 2) { for (int i = 0; i < D_; ++i) sd[i] = 0.25 * range_[i]; return sd; }
    for (int d = 0; d < D_; ++d) {
        double m = 0.0;
        for (int i = 0; i < NP; ++i) m += X_[i][d];
        m /= NP;
        double v = 0.0;
        for (int i = 0; i < NP; ++i) { const double e = X_[i][d] - m; v += e * e; }
        sd[d] = std::sqrt(v / (NP - 1));
    }
    return sd;
}

double GRACE::creditOf(double fBefore, double fAfter, long long used) const {
    if (!std::isfinite(fBefore) || !std::isfinite(fAfter) || !(fAfter < fBefore) || used <= 0) return 0.0;
    const double denom = std::max(std::fabs(fAfter), 1e-300);
    double r = std::log1p((fBefore - fAfter) / denom);
    if (!std::isfinite(r)) r = 700.0;
    return r / (double)used;
}

void GRACE::creditEngine(int k, double fBefore, double fAfter, long long used) {
    const double r = creditOf(fBefore, fAfter, used);
    if (!credit_set_[k]) { credit_[k] = r; credit_set_[k] = true; }
    else credit_[k] = (1.0 - credit_alpha_) * credit_[k] + credit_alpha_ * r;
}

int GRACE::chooseEngine() {
    if (!warmup_.empty()) { const int k = warmup_.front(); warmup_.erase(warmup_.begin()); return k; }
    const int K = (int)engines_on_.size();
    if (K == 1) return engines_on_[0];
    double sum = 0.0;
    for (int k : engines_on_) sum += std::max(0.0, credit_[k]);
    std::vector<double> p(K), floor(K, p_min_);
    double floorSum = 0.0;
    for (int i = 0; i < K; ++i) {
        if (engines_on_[i] == kDE && de_floor_ >= 0.0) floor[i] = de_floor_;
        floorSum += floor[i];
    }
    const double free = std::max(0.0, 1.0 - floorSum);
    for (int i = 0; i < K; ++i) {
        const double share = (sum > 0.0) ? std::max(0.0, credit_[engines_on_[i]]) / sum : 1.0 / K;
        p[i] = floor[i] + free * share;
    }
    std::uniform_real_distribution<double> U(0.0, 1.0);
    double u = U(rng_) * std::accumulate(p.begin(), p.end(), 0.0);
    for (int i = 0; i < K; ++i) { if (u < p[i]) return engines_on_[i]; u -= p[i]; }
    return engines_on_[K - 1];
}

void GRACE::newPopulation() {
    Initializer initSampler;
    initSampler.configure(initopt_);
    X_ = initSampler.samplePopulation(*prob_, rng_, np_cfg_);
    for (auto& x : X_) clip(x);
    FX_.assign(X_.size(), std::numeric_limits<double>::infinity());
    for (size_t i = 0; i < X_.size(); ++i) FX_[i] = eval(X_[i]);
    archive_.clear();
    memF_.assign(H_, 0.5);
    memCR_.assign(H_, 0.5);
    memK_ = 0;
}

void GRACE::resetLocalEngines() {
    // CLS: step = half of the population spread (bounded), random signs.
    const Vec sd = populationSpread();
    cls_step_.assign(D_, 0.0);
    cls_sign_.assign(D_, -1.0);
    std::bernoulli_distribution coin(0.5);
    for (int d = 0; d < D_; ++d) {
        cls_step_[d] = std::min(0.5 * range_[d], std::max(1e-6 * range_[d], 0.5 * sd[d]));
        cls_sign_[d] = coin(rng_) ? 1.0 : -1.0;
    }
    cls_gain_.assign(D_, 0.0);
    cls_pred_.assign(D_, 0.0);
    cls_sweep_pending_ = true;
    // QN
    qnS_.clear(); qnY_.clear();
    qn_g_valid_ = false;
    // ES
    es_init_ = false;
    es_path_.assign(D_, 0.0);
    es_s_ = 0.0;
    dirs_.clear();
    // relay
    credit_.assign(kNumLS, 0.0);
    credit_set_.assign(kNumLS, false);
    // Warm-up: every engine once; in pool mode the explorer (DE) goes first.
    warmup_ = engines_on_;
    auto it = std::find(warmup_.begin(), warmup_.end(), (int)kDE);
    if (it != warmup_.end()) { warmup_.erase(it); warmup_.insert(warmup_.begin(), (int)kDE); }
}

void GRACE::saveLocalState(LocalState& st) const {
    st.clsStep = cls_step_; st.clsSign = cls_sign_;
    st.clsGain = cls_gain_; st.clsPred = cls_pred_;
    st.S = qnS_; st.Y = qnY_;
    st.esSigma = es_init_ ? es_sigma_ : 0.0;
    st.esPath = es_path_; st.esS = es_s_;
    st.valid = true;
}

void GRACE::loadLocalState(const LocalState& st) {
    if (!st.valid) return;
    cls_step_ = st.clsStep; cls_sign_ = st.clsSign;
    cls_gain_ = st.clsGain; cls_pred_ = st.clsPred;
    cls_sweep_pending_ = false;
    qnS_ = st.S; qnY_ = st.Y;
    qn_g_valid_ = false;
    if (st.esSigma > 0.0) { es_init_ = true; es_sigma_ = st.esSigma; es_path_ = st.esPath; es_s_ = st.esS; }
}

// =============================================================================
//  DE engine: L-SHADE-style current-to-pbest/1, credit-weighted crossover
// =============================================================================
void GRACE::runDE(long long budget) {
    const int NP = (int)X_.size();
    if (NP < 4) return;
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();

    // Incumbent replaces the worst member (if it is not already better there).
    {
        const int w = (int)(std::max_element(FX_.begin(), FX_.end()) - FX_.begin());
        const int b = (int)(std::min_element(FX_.begin(), FX_.end()) - FX_.begin());
        if (cur_f_ < FX_[b]) { X_[w] = cur_x_; FX_[w] = cur_f_; }
    }

    // Crossover weights from the rank of the dimension score.
    Vec wcx(D_, 1.0);
    if (xw_ > 0.0) {
        std::vector<int> idx(D_);
        std::iota(idx.begin(), idx.end(), 0);
        bool any = false;
        for (int d = 0; d < D_; ++d) if (dimScore(d) > 0.0) { any = true; break; }
        if (any && D_ > 1) {
            std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return dimScore(a) < dimScore(b); });
            for (int r = 0; r < D_; ++r)
                wcx[idx[r]] = 1.0 - xw_ + 2.0 * xw_ * (double)r / (double)(D_ - 1);
        }
    }

    const int arcMax = std::max(0, (int)std::lround(arc_rate_ * NP));
    const int nPbest = std::max(2, (int)std::lround(pbest_rate_ * NP));
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    std::normal_distribution<double> N01(0.0, 1.0);
    std::uniform_int_distribution<int> UH(0, H_ - 1);
    std::uniform_int_distribution<int> UD(0, D_ - 1);

    const long long start = calls();
    const Vec bestBefore = X_[std::min_element(FX_.begin(), FX_.end()) - FX_.begin()];
    std::vector<Vec> trial(NP, Vec(D_));
    Vec ftrial(NP), Fs(NP), CRs(NP);
    std::vector<int> order(NP);

    while (calls() - start < budget && budgetLeft()) {
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return FX_[a] < FX_[b]; });
        const int poolSize = NP + (int)archive_.size();

        for (int i = 0; i < NP; ++i) {
            const int r = UH(rng_);
            double F;
            do { F = memF_[r] + 0.1 * std::tan(kPi * (U01(rng_) - 0.5)); } while (F <= 0.0);
            F = std::min(F, 1.0);
            double CR = std::min(1.0, std::max(0.0, memCR_[r] + 0.1 * N01(rng_)));
            Fs[i] = F; CRs[i] = CR;

            const int pb = order[std::uniform_int_distribution<int>(0, nPbest - 1)(rng_)];
            int r1;
            do { r1 = std::uniform_int_distribution<int>(0, NP - 1)(rng_); } while (r1 == i);
            int r2;
            do { r2 = std::uniform_int_distribution<int>(0, poolSize - 1)(rng_); } while (r2 == i || r2 == r1);
            const Vec& xr2 = (r2 < NP) ? X_[r2] : archive_[r2 - NP];
            const Vec& xi = X_[i];
            const Vec& xp = X_[pb];
            const Vec& x1 = X_[r1];
            Vec& u = trial[i];
            const int jr = UD(rng_);
            for (int j = 0; j < D_; ++j) {
                if (j == jr || U01(rng_) < CR * wcx[j]) {
                    double v = xi[j] + F * (xp[j] - xi[j]) + F * (x1[j] - xr2[j]);
                    if (v < L[j]) v = 0.5 * (L[j] + xi[j]);
                    else if (v > U[j]) v = 0.5 * (U[j] + xi[j]);
                    u[j] = v;
                } else {
                    u[j] = xi[j];
                }
            }
            ftrial[i] = eval(u);
        }

        // Selection and memory update.
        Vec SF, SCR, dF;
        for (int i = 0; i < NP; ++i) {
            if (ftrial[i] <= FX_[i]) {
                if (ftrial[i] < FX_[i]) {
                    if (arcMax > 0) archive_.push_back(X_[i]);
                    SF.push_back(Fs[i]); SCR.push_back(CRs[i]);
                    dF.push_back(FX_[i] - ftrial[i]);
                }
                X_[i].swap(trial[i]);
                FX_[i] = ftrial[i];
            }
        }
        while ((int)archive_.size() > arcMax) {
            const int k = std::uniform_int_distribution<int>(0, (int)archive_.size() - 1)(rng_);
            archive_[k].swap(archive_.back());
            archive_.pop_back();
        }
        if (!SF.empty()) {
            double sw = 0.0;
            for (double v : dF) sw += v;
            if (sw > 0.0 && std::isfinite(sw)) {
                double num = 0.0, den = 0.0, cr = 0.0;
                for (size_t k = 0; k < SF.size(); ++k) {
                    const double w = dF[k] / sw;
                    num += w * SF[k] * SF[k];
                    den += w * SF[k];
                    cr  += w * SCR[k];
                }
                memF_[memK_]  = (den > 0.0) ? num / den : 0.5;
                memCR_[memK_] = cr;
                memK_ = (memK_ + 1) % H_;
            }
        }
    }

    const int b = (int)(std::min_element(FX_.begin(), FX_.end()) - FX_.begin());
    if (FX_[b] < cur_f_) {
        if (use_shared_dirs_) pushDirection(bestBefore, X_[b]);
        setIncumbent(X_[b], FX_[b]);
    }
}

// =============================================================================
//  CLS engine: coordinate search with step/direction memory, score order
// =============================================================================
void GRACE::runCLS(long long budget) {
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    Vec x = cur_x_;
    double f = cur_f_;
    const Vec x0 = x;
    long long used = 0;
    std::uniform_real_distribution<double> shrink(0.5 - cls_shrink_spread_, 0.5 + cls_shrink_spread_), reset(0.02, 0.2);

    auto tryDim = [&](int i) -> double {
        const long long usedAtStart = used;
        const double xi = x[i];
        double t = xi + cls_sign_[i] * cls_step_[i];
        t = std::min(U[i], std::max(L[i], t));
        if (t != xi) {
            x[i] = t;
            const double ft = eval(x);
            ++used;
            if (ft < f) {
                const double g = f - ft;
                f = ft;
                cls_step_[i] = std::min(cls_step_[i] * 2.0, range_[i]);
                return g;
            }
        }
        t = xi - 0.5 * cls_sign_[i] * cls_step_[i];
        t = std::min(U[i], std::max(L[i], t));
        if (t != xi) {
            x[i] = t;
            const double ft = eval(x);
            ++used;
            if (ft < f) {
                const double g = f - ft;
                f = ft;
                cls_sign_[i] = -cls_sign_[i];
                return g;
            }
        }
        x[i] = xi;
        cls_step_[i] *= cls_random_shrink_ ? shrink(rng_) : 0.5;
        if (cls_step_[i] < 1e-15)                                      // exhausted: start again wide
            cls_step_[i] = cls_random_shrink_ ? reset(rng_) * range_[i] : 0.1 * range_[i];
        if (used == usedAtStart) ++used;                               // both moves blocked by the box
        return 0.0;
    };

    if (cls_sweep_pending_) {
        std::vector<int> perm(D_);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng_);
        for (int i : perm) {
            if (!budgetLeft()) break;
            cls_gain_[i] = tryDim(i);
            cls_pred_[i] = 0.0;
        }
        cls_sweep_pending_ = false;
    }

    std::vector<int> order(D_);
    auto resort = [&]() {
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return dimScore(a) > dimScore(b); });
    };
    resort();
    int pos = 0;
    int fruitless = 0;           // consecutive tries without a gain
    while (used < budget && budgetLeft()) {
        const int i = order[pos];
        const double g = tryDim(i);
        cls_gain_[i] = g;
        cls_pred_[i] = 0.0;      // the prediction is consumed by the try
        fruitless = (g > 0.0) ? 0 : fruitless + 1;
        if (fruitless >= D_) {
            // A whole pass without any gain: the collapsed steps start again
            // wide instead of shrinking on to 1e-15 one failure at a time.
            for (int d = 0; d < D_; ++d)
                if (cls_step_[d] < 1e-8 * range_[d])
                    cls_step_[d] = (cls_random_shrink_ ? reset(rng_) : 0.1) * range_[d];
            fruitless = 0;
        }
        if (g > 0.0) {
            const int nxt = order[(pos + 1) % D_];
            if (dimScore(i) < dimScore(nxt)) { resort(); pos = 0; }
        } else {
            pos = (pos + 1) % D_;
            if (pos == 0) resort();
        }
    }

    if (f < cur_f_) {
        if (use_shared_dirs_) pushDirection(x0, x);
        setIncumbent(x, f);
    }
}

// =============================================================================
//  QN engine: projected L-BFGS with persistent curvature memory
// =============================================================================
bool GRACE::fdGradient(const Vec& x, double fx, Vec& g, long long& used) {
    const Vec& U = prob_->ub();
    static const double kSqrtEps = std::sqrt(std::numeric_limits<double>::epsilon());
    g.assign(D_, 0.0);
    Vec xt = x;
    for (int i = 0; i < D_; ++i) {
        if (!budgetLeft()) return false;
        double h = kSqrtEps * std::max(1.0, std::fabs(x[i]));
        if (x[i] + h > U[i]) h = -h;
        xt[i] = x[i] + h;
        h = xt[i] - x[i];                       // exactly representable step
        const double fi = eval(xt);
        ++used;
        xt[i] = x[i];
        if (!std::isfinite(fi) || h == 0.0) return false;
        g[i] = (fi - fx) / h;
    }
    return true;
}

void GRACE::runQN(long long budget) {
    Vec x = cur_x_;
    double f = cur_f_;
    const Vec x0 = x;
    long long used = 0;
    Vec g;

    if (qn_g_valid_ && qn_x_ == x && qn_f_ == f) g = qn_g_;
    else if (!fdGradient(x, f, g, used)) { qn_g_valid_ = false; return; }

    // Typical coordinate step (for the first, unscaled iteration).
    Vec steps = cls_step_;
    std::nth_element(steps.begin(), steps.begin() + D_ / 2, steps.end());
    const double sbar = std::max(steps[D_ / 2], 1e-12);

    int failures = 0;
    while (used + D_ + 2 <= budget && budgetLeft()) {
        // ---- direction: two-loop recursion ----
        Vec d(D_);
        for (int i = 0; i < D_; ++i) d[i] = -g[i];
        const int m = (int)qnS_.size();
        if (m > 0) {
            Vec alpha(m), rho(m);
            for (int k = m - 1; k >= 0; --k) {
                rho[k] = 1.0 / gdot(qnY_[k], qnS_[k]);
                alpha[k] = rho[k] * gdot(qnS_[k], d);
                for (int i = 0; i < D_; ++i) d[i] -= alpha[k] * qnY_[k][i];
            }
            const double gamma = gdot(qnS_[m - 1], qnY_[m - 1]) / gdot(qnY_[m - 1], qnY_[m - 1]);
            for (double& v : d) v *= gamma;
            for (int k = 0; k < m; ++k) {
                const double beta = rho[k] * gdot(qnY_[k], d);
                for (int i = 0; i < D_; ++i) d[i] += (alpha[k] - beta) * qnS_[k][i];
            }
        }
        double gd = gdot(g, d);
        if (!(gd < 0.0) || !std::isfinite(gd)) {        // not a descent direction
            qnS_.clear(); qnY_.clear();
            for (int i = 0; i < D_; ++i) d[i] = -g[i];
            gd = gdot(g, d);
            if (!(gd < 0.0)) break;                       // zero gradient
        }

        // ---- step length ----
        double t = 1.0;
        const bool unscaled = qnS_.empty();
        if (unscaled) {
            double dinf = 0.0;
            for (double v : d) dinf = std::max(dinf, std::fabs(v));
            t = (dinf > 0.0) ? sbar / dinf : 1.0;
        }

        // ---- Armijo backtracking (projected), quadratic interpolation ----
        Vec xt(D_), dx(D_);
        double ft = f;
        bool ok = false;
        for (int trial = 0; trial < 20 && budgetLeft(); ++trial) {
            for (int i = 0; i < D_; ++i) xt[i] = x[i] + t * d[i];
            clip(xt);
            for (int i = 0; i < D_; ++i) dx[i] = xt[i] - x[i];
            const double gdx = gdot(g, dx);
            if (!(gdx < 0.0)) break;
            ft = eval(xt);
            ++used;
            if (ft <= f + 1e-4 * gdx) { ok = true; break; }
            // safeguarded quadratic interpolation of phi(t) = f(x + t d)
            const double denom = 2.0 * (ft - f - gdx);
            double tq = (denom > 0.0 && std::isfinite(denom)) ? -gdx * t / denom : 0.5 * t;
            t = std::min(0.5 * t, std::max(0.1 * t, tq));
        }
        // Expansion while the first, unscaled step keeps improving.
        if (ok && unscaled) {
            for (int e = 0; e < 10 && budgetLeft() && used + D_ + 2 <= budget; ++e) {
                Vec xe(D_);
                const double te = 4.0 * t;
                for (int i = 0; i < D_; ++i) xe[i] = x[i] + te * d[i];
                clip(xe);
                const double fe = eval(xe);
                ++used;
                if (fe < ft) { ft = fe; xt = xe; t = te; } else break;
            }
            for (int i = 0; i < D_; ++i) dx[i] = xt[i] - x[i];
        }
        if (!ok) {
            ++failures;
            if (!qnS_.empty() && failures < 3) { qnS_.clear(); qnY_.clear(); continue; }
            break;
        }
        failures = 0;

        // ---- new gradient, curvature pair ----
        Vec gn;
        const bool gok = fdGradient(xt, ft, gn, used);
        x = xt; f = ft;
        if (!gok) { qn_g_valid_ = false; g.clear(); break; }
        Vec y(D_);
        for (int i = 0; i < D_; ++i) y[i] = gn[i] - g[i];
        const double sy = gdot(dx, y);
        if (sy > 1e-10 * gnorm2(dx) * gnorm2(y) && std::isfinite(sy)) {
            qnS_.push_back(dx);
            qnY_.push_back(std::move(y));
            while ((int)qnS_.size() > qn_m_) { qnS_.pop_front(); qnY_.pop_front(); }
        }
        g.swap(gn);
    }

    if (!g.empty() && (int)g.size() == D_) {
        qn_x_ = x; qn_f_ = f; qn_g_ = g; qn_g_valid_ = true;
        if (use_gradient_info_)
            for (int d = 0; d < D_; ++d) cls_pred_[d] = 0.5 * std::fabs(g[d]) * cls_step_[d];
    } else {
        qn_g_valid_ = false;
    }
    if (f < cur_f_) {
        if (use_shared_dirs_) pushDirection(x0, x);
        setIncumbent(x, f);
    }
}

// =============================================================================
//  ES engine: mixture sampling from the shared direction memory, MSR step size
// =============================================================================
void GRACE::runES(long long budget) {
    const int lambda = 4 + (int)std::floor(3.0 * std::log((double)D_));
    const int mu = lambda / 2;
    Vec w(mu);
    for (int i = 0; i < mu; ++i) w[i] = std::log(mu + 0.5) - std::log(i + 1.0);
    const double sw = std::accumulate(w.begin(), w.end(), 0.0);
    double sw2 = 0.0;
    for (double& v : w) { v /= sw; sw2 += v * v; }
    const double mueff = 1.0 / sw2;
    const double cc = 1.0 / std::sqrt((double)D_);
    const int T = std::max(1, (int)std::ceil(1.0 / cc));
    const double cs = 0.3;
    const double ds = 2.0 * (D_ - 1.0) / std::max(1.0, (double)D_);
    const int jq = std::max(0, (int)std::floor(0.3 * lambda) - 1);

    if (!es_init_) {
        // Initial sigma: the median CLS step (a measured local scale).
        Vec steps = cls_step_;
        std::nth_element(steps.begin(), steps.begin() + D_ / 2, steps.end());
        es_sigma_ = std::max(steps[D_ / 2], 1e-12);
        es_path_.assign(D_, 0.0);
        es_s_ = 0.0;
        es_init_ = true;
    }

    std::normal_distribution<double> N01(0.0, 1.0);
    Vec mean = cur_x_;
    double bestF = cur_f_;
    Vec bestX = cur_x_;
    const Vec x0 = cur_x_;
    std::vector<Vec> P(lambda, Vec(D_));
    std::vector<Vec> Z(lambda, Vec(D_));
    Vec fit(lambda);
    Vec prevSorted;
    std::vector<int> idx(lambda);
    long long used = 0;

    while (used + lambda <= budget && budgetLeft()) {
        const int nd = (int)dirs_.size();
        const int l = std::min(es_lmix_, nd);
        const double gam = (nd > 0) ? std::min(0.5, 1.0 - std::pow(1.0 - 4.0 / D_, (double)nd)) : 0.0;
        const double a0 = std::sqrt(1.0 - gam);
        const double ak = (l > 0) ? std::sqrt(gam / l) : 0.0;
        for (int k = 0; k < lambda; ++k) {
            Vec& z = Z[k];
            for (int j = 0; j < D_; ++j) z[j] = a0 * N01(rng_);
            for (int q = 0; q < l; ++q) {
                const Vec& dv = dirs_[std::uniform_int_distribution<int>(0, nd - 1)(rng_)];
                const double c = ak * N01(rng_);
                for (int j = 0; j < D_; ++j) z[j] += c * dv[j];
            }
            Vec& xk = P[k];
            for (int j = 0; j < D_; ++j) xk[j] = mean[j] + es_sigma_ * z[j];
            clip(xk);
            fit[k] = eval(xk);
            ++used;
            if (fit[k] < bestF) { bestF = fit[k]; bestX = xk; }
        }
        ++es_gen_;
        std::iota(idx.begin(), idx.end(), 0);
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return fit[a] < fit[b]; });

        Vec nm(D_, 0.0);
        for (int i = 0; i < mu; ++i)
            for (int j = 0; j < D_; ++j) nm[j] += w[i] * P[idx[i]][j];
        const double pc = std::sqrt(cc * (2.0 - cc) * mueff);
        for (int j = 0; j < D_; ++j) es_path_[j] = (1.0 - cc) * es_path_[j] + pc * (nm[j] - mean[j]) / es_sigma_;
        mean.swap(nm);
        if (es_gen_ % T == 0) {
            const Vec zero(D_, 0.0);
            pushDirection(zero, es_path_);
        }

        // Median success rule.
        Vec sorted(lambda);
        for (int k = 0; k < lambda; ++k) sorted[k] = fit[idx[k]];
        if (!prevSorted.empty()) {
            int K = 0;
            for (int k = 0; k < lambda; ++k) if (sorted[k] < prevSorted[jq]) ++K;
            const double z = (2.0 / lambda) * (K - (lambda + 1) / 2.0);
            es_s_ = (1.0 - cs) * es_s_ + cs * z;
            es_sigma_ *= std::exp(es_s_ / ds);
            if (!(es_sigma_ >= 1e-300)) es_sigma_ = 1e-300;
            double maxR = 0.0;
            for (double r : range_) maxR = std::max(maxR, r);
            es_sigma_ = std::min(es_sigma_, maxR);
        }
        prevSorted.swap(sorted);
    }

    if (bestF < cur_f_) {
        if (use_shared_dirs_) pushDirection(x0, bestX);
        setIncumbent(bestX, bestF);
    }
}

void GRACE::runLS(int engine, long long budget) {
    const double before = cur_f_;
    const long long start = calls();
    switch (engine) {
        case kCLS: runCLS(budget); break;
        case kQN:  runQN(budget);  break;
        case kES:  runES(budget);  break;
        default:   runDE(budget);  break;
    }
    creditEngine(engine, before, cur_f_, calls() - start);
    debugLine(engine == kCLS ? "CLS" : engine == kQN ? "QN" : engine == kES ? "ES" : "DEp", before);
}

void GRACE::debugLine(const char* what, double before) const {
    static const bool on = (std::getenv("GRACE_DEBUG") != nullptr);
    if (!on) return;
    std::fprintf(stderr, "%lld %s %.6g -> %.6g best %.6g cred %.3g %.3g %.3g restarts %d\n",
                 calls(), what, before, cur_f_, best_f_, credit_[0], credit_[1], credit_[2], restarts_);
}

// =============================================================================
//  Restart
// =============================================================================
void GRACE::restart() {
    debugLine("RESTART", cur_f_);
    if (cur_f_ <= best_f_) saveLocalState(elite_state_);
    ++restarts_;
    newPopulation();
    const int b = (int)(std::min_element(FX_.begin(), FX_.end()) - FX_.begin());
    cur_x_ = X_[b];
    cur_f_ = FX_[b];
    resetLocalEngines();
    epoch_f_.clear();
}

// =============================================================================
//  Optimizer interface
// =============================================================================
void GRACE::init() {
    D_ = prob_->dimension();
    pop_ = np_cfg_;
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    range_.assign(D_, 1.0);
    for (int i = 0; i < D_; ++i) range_[i] = std::max(U[i] - L[i], 1e-12);
    slice_ = (slice_cfg_ > 0) ? slice_cfg_ : std::min<long long>(50LL * D_, 25000LL);
    dir_cap_ = std::max(2, 2 * (int)std::ceil(std::sqrt((double)D_)));

    engines_on_.clear();
    {
        std::stringstream ss(engines_);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            if (tok == "cls" && std::find(engines_on_.begin(), engines_on_.end(), kCLS) == engines_on_.end()) engines_on_.push_back(kCLS);
            if (tok == "qn"  && std::find(engines_on_.begin(), engines_on_.end(), kQN)  == engines_on_.end()) engines_on_.push_back(kQN);
            if (tok == "es"  && std::find(engines_on_.begin(), engines_on_.end(), kES)  == engines_on_.end()) engines_on_.push_back(kES);
        }
        if (engines_on_.empty()) engines_on_ = {kCLS, kQN, kES};
        if (de_in_pool_) engines_on_.push_back(kDE);
    }

    best_x_.clear();
    best_f_ = std::numeric_limits<double>::infinity();
    cur_f_ = std::numeric_limits<double>::infinity();
    elite_state_ = LocalState{};
    elite_returned_ = false;
    restarts_ = 0;
    es_gen_ = 0;
    epoch_f_.clear();

    newPopulation();
    const int b = (int)(std::min_element(FX_.begin(), FX_.end()) - FX_.begin());
    cur_x_ = X_[b];
    cur_f_ = FX_[b];
    resetLocalEngines();
    printBest();
}

void GRACE::one_iteration() {
    if (!prob_ || !budgetLeft()) return;

    if (de_in_pool_) {
        for (int k = 0; k < ls_per_epoch_ + 1 && budgetLeft(); ++k) { runLS(chooseEngine(), slice_); printBest(); }
    } else {
        const int half = ls_per_epoch_ / 2;
        for (int k = 0; k < ls_per_epoch_ - half && budgetLeft(); ++k) { runLS(chooseEngine(), slice_); printBest(); }
        if (budgetLeft()) { const double b0 = cur_f_; runDE(slice_); debugLine("DE", b0); printBest(); }
        for (int k = 0; k < half && budgetLeft(); ++k) { runLS(chooseEngine(), slice_); printBest(); }
    }

    // Restart test over the last restart_window_ epochs.
    epoch_f_.push_back(cur_f_);
    while ((int)epoch_f_.size() > restart_window_ + 1) epoch_f_.pop_front();
    if ((int)epoch_f_.size() == restart_window_ + 1 && budgetLeft()) {
        const double fOld = epoch_f_.front();
        const double rel = (fOld == 0.0) ? 0.0
                          : (std::isfinite(fOld) ? (fOld - cur_f_) / std::fabs(fOld) : 1.0);
        if (rel < restart_threshold_ && progressFraction() < elite_return_at_) restart();
    }

    // Elite return.
    if (!elite_returned_ && progressFraction() >= elite_return_at_ && budgetLeft()) {
        elite_returned_ = true;
        if (best_f_ < cur_f_ && !best_x_.empty()) {
            cur_x_ = best_x_;
            cur_f_ = best_f_;
            loadLocalState(elite_state_);
            const int w = (int)(std::max_element(FX_.begin(), FX_.end()) - FX_.begin());
            X_[w] = cur_x_; FX_[w] = cur_f_;
            epoch_f_.clear();
            debugLine("ELITE", cur_f_);
        }
    }

    updateStop(FX_);
    printBest();
}

void GRACE::end() {
    if (!end_local_refine_ || !prob_ || end_local_method_.empty() || best_x_.empty()) return;
    auto refinement = localSearch(end_local_method_, best_x_);
    if (refinement.second < best_f_) {
        best_f_ = refinement.second;
        best_x_ = refinement.first;
    }
    printBest();
}

} // namespace optimsolution
