// QHOP -- Quadratic-gain scheduling, coordinate HOPping and dominant-block search.
// Design and parameters: see qhop.h.
#include "qhop.h"
#include "shadeils.h"
#include "eigen_sym.h"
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
void QHOP::configure(const MethodConfig& mc) {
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
    qgs_               = mc.getInt("quadratic_gain", qgs_ ? 1 : 0) != 0;
    qgs_cfg_           = qgs_;
    hop_               = mc.getInt("coordinate_hop", hop_ ? 1 : 0) != 0;
    hop_refine_        = std::max(3, mc.getInt("hop_refine", hop_refine_));
    metric_hop_        = mc.getInt("metric_hop", metric_hop_ ? 1 : 0) != 0;
    metric_hop_rel_    = std::max(0.0, mc.getDbl("metric_hop_stall", metric_hop_rel_));
    polish_at_         = mc.getDbl("polish_at", polish_at_);
    qn_impl_           = lowerNoSpace(mc.getStr("qn_impl", qn_impl_));
    cls_impl_          = lowerNoSpace(mc.getStr("cls_impl", cls_impl_));
    selection_         = lowerNoSpace(mc.getStr("selection", selection_));
    ds_probe_          = std::min(0.5, std::max(1e-4, mc.getDbl("ds_probe", ds_probe_)));
    ds_sigma0_         = std::min(0.5, std::max(1e-4, mc.getDbl("ds_sigma0", ds_sigma0_)));
    ds_dominance_      = std::max(0.0, mc.getDbl("ds_dominance", ds_dominance_));
    ds_sigma_local_    = std::min(0.5, std::max(0.0, mc.getDbl("ds_sigma_local", ds_sigma_local_)));
    ds_fails_          = std::max(1, mc.getInt("ds_fails", ds_fails_));
    ds_lbfgs_tail_     = std::max(0.0, mc.getDbl("ds_lbfgs_tail", ds_lbfgs_tail_));
    ds_tail_its_       = std::max(2, mc.getInt("ds_lbfgs_window", ds_tail_its_));
    ds_bfgs_           = mc.getInt("ds_bfgs", ds_bfgs_ ? 1 : 0) != 0;
    ds_revisit_        = std::max(0.0, mc.getDbl("ds_revisit", ds_revisit_));
    ds_revisits_max_   = std::max(0, mc.getInt("ds_revisits", ds_revisits_max_));
    ds_cma_visit_      = std::max(1, mc.getInt("ds_cma_visit", ds_cma_visit_));
    ds_lam0_           = std::max(1, mc.getInt("ds_lambda_factor", ds_lam0_));
    ds_precond_        = mc.getInt("ds_precondition", ds_precond_ ? 1 : 0) != 0;
    ds_visit_cap_      = (long long)std::max(10.0, mc.getDbl("ds_visit", (double)ds_visit_cap_));
    cls_expand_        = std::max(1.0, mc.getDbl("cls_expand", cls_expand_));
    cls_expand_min_rate_ = std::min(1.0, std::max(0.0, mc.getDbl("cls_expand_rate", cls_expand_min_rate_)));
    cls_expand_blocks_ = mc.getInt("cls_expand_blocks", cls_expand_blocks_ ? 1 : 0) != 0;
    cls_fruitless_reset_ = std::max(0.0, mc.getDbl("cls_fruitless_reset", cls_fruitless_reset_));
    order_by_pred_     = mc.getInt("order_by_prediction", order_by_pred_ ? 1 : 0) != 0;
    ds_kmin_           = std::max(2, mc.getInt("ds_kmin", ds_kmin_));
    ds_kmax_frac_      = std::min(0.5, std::max(0.01, mc.getDbl("ds_kmax_frac", ds_kmax_frac_)));
    ds_points_         = std::max(1, mc.getInt("ds_points", ds_points_));
    ap_beta_           = std::min(1.0, std::max(0.01, mc.getDbl("ap_beta", ap_beta_)));
    de_adaptive_       = mc.getInt("de_adaptive", de_adaptive_ ? 1 : 0) != 0;
    qn_reset_on_move_  = mc.getInt("qn_reset_on_move", qn_reset_on_move_ ? 1 : 0) != 0;
    qgs_arm_           = mc.getInt("quadratic_gain_arm", qgs_arm_ ? 1 : 0) != 0;
    qbh_iters_         = std::max(1, mc.getInt("metric_hop_iters", qbh_iters_));
    qbh_target_        = std::min(0.5, std::max(0.05, mc.getDbl("metric_hop_target", qbh_target_)));
    de_floor_          = mc.getDbl("de_floor", de_floor_);
    de_in_pool_        = mc.getInt("de_in_pool", de_in_pool_ ? 1 : 0) != 0;
    cls_random_shrink_ = mc.getInt("cls_random_shrink", cls_random_shrink_ ? 1 : 0) != 0;
    cls_shrink_spread_ = std::min(0.45, std::max(0.0, mc.getDbl("cls_shrink_spread", cls_shrink_spread_)));
}

// =============================================================================
//  Helpers
// =============================================================================
double QHOP::eval(const Vec& x) {
    if (!budgetLeft()) return std::numeric_limits<double>::infinity();
    double f = prob_->evaluate(x);
    if (!std::isfinite(f)) f = std::numeric_limits<double>::infinity();
    if (f < best_f_) { best_f_ = f; best_x_ = x; }
    return f;
}

void QHOP::clip(Vec& x) const {
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    for (int i = 0; i < D_; ++i) {
        if (x[i] < L[i]) x[i] = L[i];
        else if (x[i] > U[i]) x[i] = U[i];
    }
}

void QHOP::setIncumbent(const Vec& x, double f) {
    if (f < cur_f_) { cur_x_ = x; cur_f_ = f; }
}

void QHOP::pushDirection(const Vec& from, const Vec& to) {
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

Vec QHOP::populationSpread() const {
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

double QHOP::creditOf(double fBefore, double fAfter, long long used) const {
    if (!std::isfinite(fBefore) || !std::isfinite(fAfter) || !(fAfter < fBefore) || used <= 0) return 0.0;
    const double denom = std::max(std::fabs(fAfter), 1e-300);
    double r = std::log1p((fBefore - fAfter) / denom);
    if (!std::isfinite(r)) r = 700.0;
    return r / (double)used;
}

void QHOP::creditEngine(int k, double fBefore, double fAfter, long long used) {
    const double r = creditOf(fBefore, fAfter, used);
    if (!credit_set_[k]) { credit_[k] = r; credit_set_[k] = true; }
    else credit_[k] = (1.0 - credit_alpha_) * credit_[k] + credit_alpha_ * r;
}

int QHOP::chooseEngine() {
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
    if (selection_ == "ap") {
        // Adaptive pursuit (Thierens 2005): the engine with the highest credit is pursued
        // towards p_max = 1 - sum of the other floors, the others towards their floors.
        if ((int)ap_P_.size() != K) ap_P_.assign(K, 1.0 / K);
        int best = 0;
        for (int i = 1; i < K; ++i) if (credit_[engines_on_[i]] > credit_[engines_on_[best]]) best = i;
        for (int i = 0; i < K; ++i) {
            const double target = (i == best) ? (floor[i] + free) : floor[i];
            ap_P_[i] += ap_beta_ * (target - ap_P_[i]);
            p[i] = ap_P_[i];
        }
    } else {
        for (int i = 0; i < K; ++i) {
            const double share = (sum > 0.0) ? std::max(0.0, credit_[engines_on_[i]]) / sum : 1.0 / K;
            p[i] = floor[i] + free * share;
        }
    }
    std::uniform_real_distribution<double> U(0.0, 1.0);
    double u = U(rng_) * std::accumulate(p.begin(), p.end(), 0.0);
    for (int i = 0; i < K; ++i) { if (u < p[i]) return engines_on_[i]; u -= p[i]; }
    return engines_on_[K - 1];
}

void QHOP::newPopulation() {
    Initializer initSampler;
    initSampler.configure(initopt_);
    X_ = initSampler.samplePopulation(*prob_, rng_, np_cfg_);
    for (auto& x : X_) clip(x);
    if (const char* fx0 = std::getenv("QHOP_INITX")) {
        // Diagnostics only: start from a given point (one value per line).
        Vec x0;
        if (FILE* fp = std::fopen(fx0, "r")) { double v; while (std::fscanf(fp, "%lf", &v) == 1) x0.push_back(v); std::fclose(fp); }
        if ((int)x0.size() == D_ && !X_.empty()) X_[0] = x0;
    }
    FX_.assign(X_.size(), std::numeric_limits<double>::infinity());
    for (size_t i = 0; i < X_.size(); ++i) FX_[i] = eval(X_[i]);
    archive_.clear();
    memF_.assign(H_, 0.5);
    memCR_.assign(H_, 0.5);
    memK_ = 0;
}

void QHOP::resetLocalEngines() {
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
    cls_exp_rate_.assign(D_, 0.5);
    cls_expanded_.assign(D_, 0);
    cls_sweep_pending_ = true;
    mg_.assign(D_, 0.0);
    mh_.assign(D_, 0.0);
    mvalid_.assign(D_, 0);
    if ((int)spacing_.size() != D_) spacing_.assign(D_, 0.0);   // spacing is a property of the landscape: kept on restart
    qbh_sigma_ = 1.0;
    mts_SR_.clear();
    ownRule_.clear();
    ap_P_.clear();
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

void QHOP::saveLocalState(LocalState& st) const {
    st.clsStep = cls_step_; st.clsSign = cls_sign_;
    st.clsGain = cls_gain_; st.clsPred = cls_pred_;
    st.mg = mg_; st.mh = mh_; st.spacing = spacing_; st.qbhSigma = qbh_sigma_;
    st.S = qnS_; st.Y = qnY_;
    st.esSigma = es_init_ ? es_sigma_ : 0.0;
    st.esPath = es_path_; st.esS = es_s_;
    st.valid = true;
}

void QHOP::loadLocalState(const LocalState& st) {
    if (!st.valid) return;
    cls_step_ = st.clsStep; cls_sign_ = st.clsSign;
    cls_gain_ = st.clsGain; cls_pred_ = st.clsPred;
    mg_ = st.mg; mh_ = st.mh;
    mvalid_.assign(D_, 0);
    if (st.qbhSigma > 0.0) qbh_sigma_ = st.qbhSigma;
    cls_sweep_pending_ = false;
    qnS_ = st.S; qnY_ = st.Y;
    qn_g_valid_ = false;
    if (st.esSigma > 0.0) { es_init_ = true; es_sigma_ = st.esSigma; es_path_ = st.esPath; es_s_ = st.esS; }
}

// =============================================================================
//  DE engine: L-SHADE-style current-to-pbest/1, credit-weighted crossover
// =============================================================================
void QHOP::runDE(long long budget) {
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
// Quadratic through (0, f0), (a, fa), (b, fb): derivative g and curvature h at 0.
static bool quadAt0(double f0, double a, double fa, double b, double fb, double& g, double& h) {
    if (!(a != 0.0 && b != 0.0 && a != b) || !std::isfinite(fa) || !std::isfinite(fb)) return false;
    const double d0a = (fa - f0) / a;        // f[0, a]
    const double db0 = (f0 - fb) / (-b);     // f[b, 0]
    const double d2  = (d0a - db0) / (a - b);// f[b, 0, a]
    h = 2.0 * d2;
    g = db0 - d2 * b;                        // p'(0) of the Newton form on b, 0, a
    return std::isfinite(g) && std::isfinite(h);
}

void QHOP::fitCoordinateModel(int i, double f0, double a, double fa, double b, double fb) {
    mvalid_[i] = 0;
    double g, h;
    if (!quadAt0(f0, a, fa, b, fb, g, h)) return;
    // Scale-consistency test: on a smooth coordinate the fitted curvature does not
    // depend on the probe scale; on a multimodal one it grows as the scale shrinks
    // below the basin size (or is <= 0 at large scale and > 0 at small scale).
    const double s = std::max(std::fabs(a), std::fabs(b));
    if (s >= sBig_[i]) { sBig_[i] = s; hBig_[i] = h; }
    else if (s <= sBig_[i] / 8.0 && h > 0.0) {
        if (hBig_[i] <= 0.0 || h > 4.0 * hBig_[i]) multimodal_[i] = 1;
        else smooth_[i] = 1;
    }
    if (!(h > 0.0)) return;
    mg_[i] = g;
    mh_[i] = h;
    mvalid_[i] = 1;
    if (qgs_ && trustCoord_[i] >= 0.25) cls_pred_[i] = trustRatio_ * 0.5 * g * g / h;   // predicted Newton gain, calibrated
}

double QHOP::hopCoordinate(int i, Vec& x, double& f, long long& used) {
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    auto clampI = [&](double t) { return std::min(U[i], std::max(L[i], t)); };
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    std::normal_distribution<double> N01(0.0, 1.0);
    const double xi = x[i];
    const double ell = (spacing_[i] > 0.0) ? spacing_[i]
                     : (spacingAll_ > 0.0 ? spacingAll_ : 0.05 * range_[i]);
    const int k = (U01(rng_) < 0.75) ? 1 : 2;
    // A coordinate held at a bound hops inwards (its 1-D minimum is cut by the box).
    const bool atBound = (xi <= L[i] || xi >= U[i]);
    const double dir = (xi <= L[i]) ? 1.0 : (xi >= U[i]) ? -1.0 : ((U01(rng_) < 0.5) ? 1.0 : -1.0);
    if (atBound) {
        // Leaving a bound: walk inwards with steps growing by 1.5 until f, after
        // rising out of the cut basin at the bound, falls again (the next basin), then
        // refine there by dyadic 1-D steps; kept only if better than the bound point.
        ++hops_;
        double s = std::max((int)mts_SR_.size() == D_ ? std::min(cls_step_[i], mts_SR_[i]) : cls_step_[i], 1e-9 * range_[i]);
        double fPrev = f, bt = xi, bf = std::numeric_limits<double>::infinity();
        bool climbed = false, found = false;
        for (int k2 = 0; k2 < 80 && budgetLeft(); ++k2, s *= 1.5) {
            const double t = clampI(xi + dir * s);
            if (t == xi || (t <= L[i] || t >= U[i])) break;
            x[i] = t;
            const double ft = eval(x); ++used;
            if (ft > fPrev) climbed = true;
            else if (climbed && ft < fPrev) { bt = t; bf = ft; found = true; break; }
            fPrev = ft;
        }
        if (found) {
            for (double h = 0.25 * s; h > 1e-13 * range_[i] && budgetLeft(); h *= 0.5) {
                for (int rep = 0, moved = 1; moved && rep < 8 && budgetLeft(); ++rep) {
                    moved = 0;
                    for (int sg = -1; sg <= 1; sg += 2) {
                        const double t = clampI(bt + sg * h);
                        if (t == bt) continue;
                        x[i] = t;
                        const double ft = eval(x); ++used;
                        if (ft < bf) { bf = ft; bt = t; moved = 1; break; }
                    }
                }
            }
        }
        if (found && bf < f) {
            const double gain = f - bf;
            x[i] = bt; f = bf;
            cls_step_[i] = std::max(1e-12 * range_[i], 1e-15);
            if ((int)mts_SR_.size() == D_) mts_SR_[i] = cls_step_[i];
            mvalid_[i] = 0;
            ++hopWins_;
            return gain;
        }
        x[i] = xi;
        return 0.0;
    }
    const double t0 = clampI(xi + dir * k * ell * std::exp(0.15 * N01(rng_)));
    if (t0 == xi || !budgetLeft()) return 0.0;
    ++hops_;
    // Land, then refine in 1-D: three-point quadratic steps on a shrinking stencil.
    double bt = t0;
    x[i] = t0;
    double bf = eval(x); ++used;
    double delta = 0.25 * ell;
    int left = hop_refine_ - 1;
    // While the landing basin is still converging (the last round gained) but not yet
    // better than the start, the refinement may go on for up to 2 * hop_refine more
    // evaluations (3x for a coordinate leaving a bound).
    int extra = atBound ? 3 * hop_refine_ : 2 * hop_refine_;
    double bfRound = bf;
    while (budgetLeft()) {
        if (left < 2) {
            if (!(bf >= f) || !(bfRound > bf) || extra < 3) break;
            left += 3; extra -= 3;
        }
        bfRound = bf;
        const double tl = clampI(bt - delta), tr = clampI(bt + delta);
        double fl = std::numeric_limits<double>::infinity(), fr = fl;
        // Both stencil points equal bt (delta fell below the spacing of doubles, or bt sits
        // at a bound and delta is below its spacing): no evaluation is possible any more, so
        // stop. Without this test the loop spins without evaluating when left >= 2.
        if (tl == bt && tr == bt) break;
        if (tl != bt) { x[i] = tl; fl = eval(x); ++used; --left; }
        if (tr != bt) { x[i] = tr; fr = eval(x); ++used; --left; }
        double g, h;
        const double c = bt, fc = bf;
        if (fl < bf) { bf = fl; bt = tl; }
        if (fr < bf) { bf = fr; bt = tr; }
        if (left >= 1 && quadAt0(fc, tr - c, fr, tl - c, fl, g, h) && h > 0.0) {
            const double tq = clampI(c - g / h);
            if (tq != bt && tq > tl && tq < tr) {
                x[i] = tq; const double fq = eval(x); ++used; --left;
                if (fq < bf) { bf = fq; bt = tq; }
            }
        }
        delta *= 0.25;
    }
    if (bf < f) {
        const double gain = f - bf;
        const double sep = std::fabs(bt - xi) / k;
        if (sep > 0.0) {
            spacing_[i] = (spacing_[i] > 0.0) ? std::sqrt(spacing_[i] * sep) : sep;
            spacingAll_ = (spacingAll_ > 0.0) ? std::exp(0.9 * std::log(spacingAll_) + 0.1 * std::log(sep)) : sep;
        }
        x[i] = bt;
        f = bf;
        cls_step_[i] = std::max(delta, 1e-15);
        if ((int)mts_SR_.size() == D_) mts_SR_[i] = std::max(delta, 1e-15);
        mvalid_[i] = 0;
        hopRate_ = 0.9 * hopRate_ + 0.1;
        ++hopWins_;
        return gain;
    }
    x[i] = xi;
    hopRate_ = 0.9 * hopRate_;
    return 0.0;
}

// =============================================================================
//  DS: dominant-block engine.
//  1. Sensitivity screening: every candidate variable is moved alone by a random
//     probe of 2.5 - 7.5 % of its range (ds_points passes); its sensitivity is the
//     largest |f change| seen. On partially separable problems with weighted
//     blocks the variables of the heaviest block lead this ranking.
//  2. Interaction closure of the leading variable a: with the first-pass probes
//     d_a, d_j, the second difference f(x+d_a+d_j) - f(x+d_a) - f(x+d_j) + f(x)
//     is zero (up to rounding) exactly when a and j do not interact; the block is
//     a together with every j that interacts with it (one evaluation per
//     candidate). A block of fewer than ds_kmin or more than ds_kmax_frac * D
//     variables is no block (separable or fully non-separable problem).
//  3. The block is polished on its variables only, by full BFGS (ds_bfgs) when
//     mechanism 2 flags most of them multimodal, else by L-BFGS with min(k, 50)
//     pairs. Gradients by central differences, which with f(x) also give the
//     diagonal second derivatives, whose inverses are the initial inverse Hessian.
//     It stops when ds_lbfgs_window iterations gained less than ds_lbfgs_tail of the
//     visit's gain (Ackley-type blocks gain in bursts), or after ds_visit
//     evaluations per block variable. If the coordinate test (mechanism 2) flags
//     most of its variables multimodal, it is then searched by CMA-ES (Hansen 2016
//     defaults; a run ends when the median of its generations stops improving) on
//     its variables, the others fixed. The first run after each stop of the block
//     solver is local (step ds_sigma_local, at most 400 evaluations per variable):
//     it leaves saddles and kinks of the cos terms where gradient steps stall. The
//     others are wide (step ds_sigma0) with IPOP population doubling. Every run that
//     improves the incumbent is followed by a new block-solver polish. After
//     ds_fails runs in a row without improvement the block is set aside.
//  4. Rounds: the CMA-ES search of a visit is capped at ds_cma_visit visit caps. A
//     visited block waits until no unvisited block is left (then all variables
//     are candidates again). Two immediate revisits are in the code but off: by the
//     share of f removed (ds_revisits) and, for a block whose visit was cut by the
//     cap, by sensitivity (ds_dominance: 10 helped F8 five times, hurt F11/F13).
//     Found
//     blocks are cached (no new closure).
//  The screening also classifies the coupling seen (used by the move-rule choice of
//  CLS): no interaction, sparse (2 .. ds_kmin-1 variables), block, or (nearly) all.
//  With no block found, the next screening waits 5, 10, 20, 40 slices.
// =============================================================================
// Records how the visit of the current block ended (true: cut by the visit cap while
// the block solver was still gaining), for the dominance check of dsScreen.
void QHOP::dsMarkUnfinished(bool unfinished) {
    if (ds_unfinished_.size() < ds_blocks_.size()) ds_unfinished_.resize(ds_blocks_.size(), 0);
    for (int v : ds_vars_)
        if (v >= 0 && v < (int)ds_block_of_.size() && ds_block_of_[v] >= 0)
            ds_unfinished_[ds_block_of_[v]] = unfinished ? 1 : 0;
}

void QHOP::dsScreen() {
    ds_screened_ = true;
    ds_last_screen_ = calls();
    ds_vars_.clear();
    ds_.active = false;
    ds_phase_ = 0;
    ds_fail_restarts_ = 0;
    ds_lam_mul_ = 1;
    ds_idle_ = true;
    if ((int)ds_done_.size() != D_) ds_done_.assign(D_, 0);
    std::vector<int> C;
    for (int i = 0; i < D_; ++i) if (!ds_done_[i]) C.push_back(i);
    if ((int)C.size() < 2 * ds_kmin_) {
        std::fill(ds_done_.begin(), ds_done_.end(), 0);
        C.resize(D_);
        std::iota(C.begin(), C.end(), 0);
    }
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    const Vec x0 = cur_x_;
    const double f0 = cur_f_;
    if (!std::isfinite(f0)) return;
    Vec x = x0;
    Vec s(D_, 0.0), v1(D_, 0.0), f1(D_, std::numeric_limits<double>::quiet_NaN());
    Vec xb;
    double fb = f0;
    for (int p = 0; p < ds_points_; ++p) {
        for (int i : C) {
            if (!budgetLeft()) break;
            double d = ds_probe_ * range_[i] * (0.5 + U01(rng_));
            if (U01(rng_) < 0.5) d = -d;
            double v = x0[i] + d;
            if (v < L[i] || v > U[i]) v = x0[i] - d;
            v = std::min(U[i], std::max(L[i], v));
            if (v == x0[i]) continue;
            x[i] = v;
            const double f = eval(x);
            if (std::isfinite(f)) {
                s[i] = std::max(s[i], std::fabs(f - f0));
                if (p == 0) { v1[i] = v; f1[i] = f; }
                if (f < fb) { fb = f; xb = x; }
            }
            x[i] = x0[i];
        }
    }
    std::sort(C.begin(), C.end(), [&](int a, int b) { return s[a] > s[b]; });
    const int kmax = std::max(ds_kmin_, (int)std::floor(ds_kmax_frac_ * D_));
    std::vector<int> G;
    int maxClosure = 0;
    if ((int)ds_block_of_.size() != D_) ds_block_of_.assign(D_, -1);
    // Dominance check: the variables of visited blocks whose last visit was cut by the
    // visit cap while the block solver was still gaining get one probe too. If the
    // most sensitive of them still exceeds ds_dominance times the most sensitive
    // unvisited variable, its block is taken again at once (a heavy unfinished block
    // does not wait for the round). Blocks whose visit ended because the solver
    // converged or CMA-ES gave up are not taken: a high sensitivity there is the
    // curvature of a local minimum (a Rastrigin block), not room to improve.
    if (ds_dominance_ > 0.0 && !C.empty() && s[C[0]] > 0.0 && budgetLeft()) {
        if (ds_unfinished_.size() < ds_blocks_.size()) ds_unfinished_.resize(ds_blocks_.size(), 0);
        int top = -1;
        double sTop = 0.0;
        for (int i = 0; i < D_ && budgetLeft(); ++i) {
            if (!ds_done_[i] || ds_block_of_[i] < 0 || !ds_unfinished_[ds_block_of_[i]]) continue;
            double d = ds_probe_ * range_[i] * (0.5 + U01(rng_));
            if (U01(rng_) < 0.5) d = -d;
            double v = x0[i] + d;
            if (v < L[i] || v > U[i]) v = x0[i] - d;
            v = std::min(U[i], std::max(L[i], v));
            if (v == x0[i]) continue;
            x[i] = v;
            const double f = eval(x);
            x[i] = x0[i];
            if (!std::isfinite(f)) continue;
            if (f < fb) { fb = f; xb = x; xb[i] = v; }
            if (std::fabs(f - f0) > sTop) { sTop = std::fabs(f - f0); top = i; }
        }
        if (top >= 0 && sTop > ds_dominance_ * s[C[0]]) {
            ds_unfinished_[ds_block_of_[top]] = 0;
            G = ds_blocks_[ds_block_of_[top]];
            for (int v : G) ds_done_[v] = 0;
            maxClosure = (int)G.size();
            if (std::getenv("QHOP_DEBUG"))
                std::fprintf(stderr, "%lld DSDOMINANT var %d s %.3g vs %.3g block %d\n", calls(), top, sTop, s[C[0]], (int)G.size());
        }
    }
    for (int t = 0; t < 3 && t < (int)C.size() && budgetLeft() && G.empty(); ++t) {
        const int a = C[t];
        if (!std::isfinite(f1[a]) || !(s[a] > 0.0)) continue;
        if (ds_block_of_[a] >= 0) {
            // Known block (the interaction structure does not change): no new closure.
            G.clear();
            for (int v : ds_blocks_[ds_block_of_[a]]) if (!ds_done_[v]) G.push_back(v);
            maxClosure = std::max(maxClosure, (int)ds_blocks_[ds_block_of_[a]].size());
            if ((int)G.size() >= ds_kmin_) break;
            G.clear();
            continue;
        }
        G.assign(1, a);
        x = x0;
        x[a] = v1[a];
        for (int j : C) {
            if (j == a || !std::isfinite(f1[j])) continue;
            if (!budgetLeft()) break;
            x[j] = v1[j];
            const double fij = eval(x);
            if (std::isfinite(fij)) {
                const double delta = std::fabs(fij - f1[a] - f1[j] + f0);
                const double tol = 1e-12 * (std::fabs(fij) + std::fabs(f1[a]) + std::fabs(f1[j]) + std::fabs(f0));
                if (delta > tol) G.push_back(j);
                if (fij < fb) { fb = fij; xb = x; }
            }
            x[j] = x0[j];
        }
        maxClosure = std::max(maxClosure, (int)G.size());
        if ((int)G.size() >= ds_kmin_ && (int)G.size() <= kmax) {
            ds_blocks_.push_back(G);
            for (int v : G) if (ds_block_of_[v] < 0) ds_block_of_[v] = (int)ds_blocks_.size() - 1;
        }
        if ((int)G.size() >= ds_kmin_) break;
        G.clear();
    }
    if (fb < f0 && !xb.empty()) setIncumbent(xb, fb);
    // Coupling class seen by this screening: none (separable) or sparse (each leading
    // variable interacts with fewer than ds_kmin others, e.g. a chain such as
    // Rosenbrock's), weighted blocks, or dense (more than ds_kmax_frac * D variables).
    ds_dense_ = !G.empty() && (int)G.size() > kmax;
    ds_classified_ = true;
    if (std::getenv("QHOP_DEBUG")) {
        std::fprintf(stderr, "%lld DSSCREEN cand %d block %d maxclosure %d dense %d top", calls(), (int)C.size(), (int)G.size(), maxClosure, (int)ds_dense_);
        for (int q = 0; q < std::min(6, (int)C.size()); ++q) std::fprintf(stderr, " %d:%.3g", C[q], s[C[q]]);
        std::fprintf(stderr, " | block");
        for (int q = 0; q < (int)G.size(); ++q) std::fprintf(stderr, " %d", G[q]);
        std::fprintf(stderr, "\n");
    }
    if ((int)G.size() < ds_kmin_ || (int)G.size() > kmax) {
        if (std::find(ds_done_.begin(), ds_done_.end(), 1) != ds_done_.end()) {
            // Every block has had its visit: the next screening ranks all variables again.
            std::fill(ds_done_.begin(), ds_done_.end(), 0);
            ds_idle_ = false;
            ds_screened_ = false;
        }
        return;
    }
    std::sort(G.begin(), G.end());
    ds_vars_ = G;
    ds_idle_ = false;
    ds_wait_ = 5 * slice_;
    ds_visit_evals_ = 0;
    ds_visit_gain_ = 0.0;
    ds_cma_evals_ = 0;
    ds_local_next_ = ds_sigma_local_ > 0.0;
    ds_visit_f0_ = cur_f_;
    ds_revisit_count_ = 0;
    ds_lam_mul_ = ds_lam0_;
}

void QHOP::dsEigen() {
    symmetricEigen(ds_.C, ds_.B, ds_.Dd);
    for (double& v : ds_.Dd) v = std::sqrt(std::max(v, 1e-300));
}

void QHOP::dsStart(bool restart) {
    (void)restart;
    const int n = (int)ds_vars_.size();
    SubCMA& c = ds_;
    c.n = n;
    c.lambda = (4 + (int)std::floor(3.0 * std::log((double)n))) * ds_lam_mul_;
    c.mu = c.lambda / 2;
    c.w.assign(c.mu, 0.0);
    double sw = 0.0, sw2 = 0.0;
    for (int i = 0; i < c.mu; ++i) { c.w[i] = std::log(c.mu + 0.5) - std::log(i + 1.0); sw += c.w[i]; }
    for (double& v : c.w) { v /= sw; sw2 += v * v; }
    c.mueff = 1.0 / sw2;
    c.cs = (c.mueff + 2.0) / (n + c.mueff + 5.0);
    c.ds = 1.0 + 2.0 * std::max(0.0, std::sqrt((c.mueff - 1.0) / (n + 1.0)) - 1.0) + c.cs;
    c.cc = (4.0 + c.mueff / n) / (n + 4.0 + 2.0 * c.mueff / n);
    c.c1 = 2.0 / ((n + 1.3) * (n + 1.3) + c.mueff);
    c.cmu = std::min(1.0 - c.c1, 2.0 * (c.mueff - 2.0 + 1.0 / c.mueff) / ((n + 2.0) * (n + 2.0) + c.mueff));
    c.chiN = std::sqrt((double)n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n));
    c.m.assign(n, 0.0);
    double rm = 0.0;
    for (int j = 0; j < n; ++j) { c.m[j] = cur_x_[ds_vars_[j]]; rm += range_[ds_vars_[j]]; }
    rm /= n;
    // The first CMA-ES run after each stop of the block solver is local
    // (ds_sigma_local: it leaves points where the gradient solver stopped without a
    // minimum -- saddles and kinks of the cos terms); the other runs are wide
    // (ds_sigma0: other basins), with IPOP population doubling.
    c.sigma = (ds_local_next_ ? ds_sigma_local_ : ds_sigma0_) * rm;
    c.local = ds_local_next_;
    ds_local_next_ = false;
    c.pc.assign(n, 0.0);
    c.ps.assign(n, 0.0);
    c.C.assign(n, Vec(n, 0.0));
    for (int j = 0; j < n; ++j) c.C[j][j] = 1.0;
    c.B = c.C;
    c.Dd.assign(n, 1.0);
    c.gen = 0;
    c.eigenGen = 0;
    c.runBest = std::numeric_limits<double>::infinity();
    c.bestMedian = std::numeric_limits<double>::infinity();
    c.stall = 0;
    c.active = true;
    ds_cma_improved_ = false;
}

// L-BFGS on the block variables only (others fixed), central differences.
// Returns true when it stopped on its own (converged or no descent), false when
// the budget ran out first.
bool QHOP::dsLbfgs(Vec& x, double& f, long long budget) {
    const long long start = calls();
    const int k = (int)ds_vars_.size();
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    auto left = [&]() { return calls() - start < budget && budgetLeft(); };
    // Central differences give, with f(x), the diagonal second derivatives for free;
    // their inverses (where positive) precondition L-BFGS (H0 = diag(1 / f_jj)).
    Vec pre(k, 0.0);
    auto grad = [&](const Vec& xx, double fx, Vec& g) -> bool {
        g.assign(k, 0.0);
        Vec y = xx, dh(k, 0.0);
        for (int j = 0; j < k; ++j) {
            const int v = ds_vars_[j];
            const double h = 1e-7 * range_[v];
            const double xp = std::min(U[v], xx[v] + h), xm = std::max(L[v], xx[v] - h);
            if (!(xp > xm)) continue;
            if (!budgetLeft()) return false;
            y[v] = xp;
            const double fp = eval(y);
            y[v] = xm;
            const double fm = eval(y);
            y[v] = xx[v];
            if (!std::isfinite(fp) || !std::isfinite(fm)) return false;
            g[j] = (fp - fm) / (xp - xm);
            const double hp = xp - xx[v], hm = xx[v] - xm;
            if (hp > 0.0 && hm > 0.0) dh[j] = 2.0 * (hm * fp + hp * fm - (hp + hm) * fx) / (hp * hm * (hp + hm));
        }
        if (ds_precond_) {
            Vec pos;
            for (double v : dh) if (v > 0.0 && std::isfinite(v)) pos.push_back(1.0 / v);
            if (!pos.empty()) {
                std::nth_element(pos.begin(), pos.begin() + pos.size() / 2, pos.end());
                const double med = pos[pos.size() / 2];
                for (int j = 0; j < k; ++j) pre[j] = (dh[j] > 0.0 && std::isfinite(dh[j])) ? 1.0 / dh[j] : med;
            } else {
                std::fill(pre.begin(), pre.end(), 0.0);
            }
        }
        return budgetLeft();
    };
    std::deque<Vec> S, Y;
    // Blocks are small: keep up to min(k, 50) curvature pairs (close to full BFGS).
    const int ds_mem = std::max(qn_m_, std::min(k, 50));
    Vec g, gn, d(k), xn;
    if (!grad(x, f, g)) return false;
    int slow = 0;
    static const bool dsdbg = std::getenv("QHOP_DSDEBUG") != nullptr;
    // Stop on the block's own convergence: the last 5 iterations together gained less
    // than ds_lbfgs_tail of what this visit gained so far (or nothing measurable).
    const double fVisit = f;
    std::deque<double> hist;
    // ds_bfgs: full inverse-Hessian BFGS on the block (k <= ds_kmax_frac * D, so k^2 is small).
    // Full BFGS on blocks that the coordinate test flags multimodal (Ackley- or
    // Rastrigin-type: gains in bursts, where full curvature pays); L-BFGS with
    // min(k, 50) pairs on smooth blocks.
    int mmb = 0;
    for (int v : ds_vars_) mmb += (multimodal_.size() == (size_t)D_ && multimodal_[v]) ? 1 : 0;
    const bool ds_bfgs_ = this->ds_bfgs_ && 2 * mmb >= k;
    std::vector<Vec> H;
    auto resetH = [&]() {
        H.assign(k, Vec(k, 0.0));
        const bool up = ds_precond_ && *std::max_element(pre.begin(), pre.end()) > 0.0;
        for (int j = 0; j < k; ++j) H[j][j] = up ? pre[j] : 0.0;
    };
    bool hInit = false;
    while (left()) {
        if (ds_bfgs_) {
            if (!hInit) { resetH(); hInit = true; }
            const bool haveH = H[0][0] > 0.0 || ds_precond_;
            for (int r = 0; r < k; ++r) {
                double acc = 0.0;
                if (haveH) for (int j = 0; j < k; ++j) acc += H[r][j] * g[j];
                else acc = g[r];
                d[r] = -acc;
            }
            if (!(gdot(g, d) < 0.0)) { resetH(); for (int j = 0; j < k; ++j) d[j] = -g[j] * (H[j][j] > 0.0 ? H[j][j] : 1.0); }
            if (!(gdot(g, d) < 0.0)) return true;
        }
        Vec q = g;
        const int m = (int)S.size();
        std::vector<double> al(m), rho(m);
        for (int i = m - 1; i >= 0; --i) {
            rho[i] = 1.0 / gdot(Y[i], S[i]);
            al[i] = rho[i] * gdot(S[i], q);
            for (int j = 0; j < k; ++j) q[j] -= al[i] * Y[i][j];
        }
        const bool usePre = ds_precond_ && *std::max_element(pre.begin(), pre.end()) > 0.0;
        if (usePre) {
            for (int j = 0; j < k; ++j) q[j] *= pre[j];
        } else if (m > 0) {
            const double gam = gdot(S[m - 1], Y[m - 1]) / std::max(gdot(Y[m - 1], Y[m - 1]), 1e-300);
            for (double& v : q) v *= gam;
        }
        for (int i = 0; i < m; ++i) {
            const double be = rho[i] * gdot(Y[i], q);
            for (int j = 0; j < k; ++j) q[j] += S[i][j] * (al[i] - be);
        }
        if (!ds_bfgs_) {
            for (int j = 0; j < k; ++j) d[j] = -q[j];
            if (!(gdot(g, d) < 0.0)) {
                S.clear(); Y.clear();
                for (int j = 0; j < k; ++j) d[j] = -g[j];
                if (!(gdot(g, d) < 0.0)) return true;
            }
        }
        double a = 1.0;
        {
            // First step without curvature pairs: at most 1e-3 of the range per variable
            // (0.1 with the diagonal preconditioner, whose step is already Newton-scaled).
            double dm = 0.0;
            for (int j = 0; j < k; ++j) dm = std::max(dm, std::fabs(d[j]) / range_[ds_vars_[j]]);
            const bool fresh = ds_bfgs_ ? !(H[0][0] > 0.0 && !S.empty()) : S.empty();
            const double lim = usePre ? 0.1 : (fresh ? 1e-3 : 1e300);
            if (dm > 0.0) a = std::min(1.0, lim / dm);
        }
        bool ok = false;
        double fn = f;
        for (int t = 0; t < 40 && budgetLeft(); ++t) {
            xn = x;
            double sg = 0.0;
            for (int j = 0; j < k; ++j) {
                const int v = ds_vars_[j];
                xn[v] = std::min(U[v], std::max(L[v], x[v] + a * d[j]));
                sg += (xn[v] - x[v]) * g[j];
            }
            if (!(sg < 0.0)) break;
            fn = eval(xn);
            if (fn < f && fn <= f + 1e-4 * sg) { ok = true; break; }
            a *= 0.3;
        }
        if (!ok) {
            if (dsdbg) std::fprintf(stderr, "   linesearch failed a %.3g mem %d |g| %.3g\n", a, (int)S.size(), gnorm2(g));
            if (!S.empty()) { S.clear(); Y.clear(); if (ds_bfgs_) resetH(); continue; }
            return budgetLeft();
        }
        const double rel = (f - fn) / std::max(std::fabs(f), 1e-300);
        Vec sv(k), yv(k);
        const bool gok = grad(xn, fn, gn);
        for (int j = 0; j < k; ++j) sv[j] = xn[ds_vars_[j]] - x[ds_vars_[j]];
        x = xn;
        f = fn;
        if (!gok) return false;
        for (int j = 0; j < k; ++j) yv[j] = gn[j] - g[j];
        const double sy = gdot(sv, yv);
        if (sy > 1e-12 * gnorm2(sv) * gnorm2(yv)) {
            S.push_back(sv); Y.push_back(yv);
            if ((int)S.size() > ds_mem) { S.pop_front(); Y.pop_front(); }
            if (ds_bfgs_) {
                if (!(H[0][0] > 0.0) && !ds_precond_) {
                    // first pair without a preconditioner: H0 = (s'y / y'y) I
                    const double gam = sy / std::max(gdot(yv, yv), 1e-300);
                    for (int j = 0; j < k; ++j) H[j][j] = gam;
                }
                Vec Hy(k, 0.0);
                for (int r = 0; r < k; ++r) for (int j = 0; j < k; ++j) Hy[r] += H[r][j] * yv[j];
                const double yHy = gdot(yv, Hy);
                for (int r = 0; r < k; ++r)
                    for (int j = 0; j < k; ++j)
                        H[r][j] += ((sy + yHy) * sv[r] * sv[j]) / (sy * sy) - (Hy[r] * sv[j] + sv[r] * Hy[j]) / sy;
            }
        }
        g = gn;
        hist.push_back(f);
        if ((int)hist.size() > ds_tail_its_ + 1) hist.pop_front();
        if (dsdbg) std::fprintf(stderr, "   it f %.12g rel %.3g a %.3g |g| %.3g mem %d\n", f, rel, a, gnorm2(g), (int)S.size());
        if (rel < 1e-13) { if (++slow >= 3) return true; } else slow = 0;
        if ((int)hist.size() == ds_tail_its_ + 1 && hist.front() - hist.back() < ds_lbfgs_tail_ * (fVisit - f)) return true;
    }
    return false;
}

void QHOP::runDS(long long budget) {
    const long long start = calls();
    if (ds_idle_) {
        if (calls() - ds_last_screen_ < ds_wait_) return;
        ds_screened_ = false;
    }
    if (!ds_screened_) {
        dsScreen();
        if (ds_idle_) { ds_wait_ = std::min<long long>(2 * ds_wait_, 40 * slice_); return; }
    }
    if (ds_vars_.empty()) return;
    const Vec x0 = cur_x_;
    SubCMA& c = ds_;
    if (c.active && (int)ds_last_x_.size() == (int)ds_vars_.size()) {
        // Other engines may have moved the block since the last call: the CMA-ES mean
        // moves with the incumbent (its offset from the incumbent is kept).
        for (int j = 0; j < (int)ds_vars_.size(); ++j) c.m[j] += cur_x_[ds_vars_[j]] - ds_last_x_[j];
    }
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    std::normal_distribution<double> N01(0.0, 1.0);
    double rm = 0.0;
    for (int v : ds_vars_) rm += range_[v];
    rm /= (double)ds_vars_.size();

    while (calls() - start < budget && budgetLeft()) {
        if (ds_phase_ == 0) {
            Vec x = cur_x_;
            double f = cur_f_;
            const double fb0 = f;
            const long long e0 = calls();
            const long long cap = ds_visit_cap_ * (long long)ds_vars_.size();   // evaluations per block variable and visit
            const bool done = dsLbfgs(x, f, std::min(budget - (calls() - start), std::max(1LL, cap - ds_visit_evals_)));
            ds_visit_evals_ += calls() - e0;
            if (f < fb0) ds_visit_gain_ += fb0 - f;      // DS's own gain in this visit
            if (f < cur_f_) setIncumbent(x, f);
            if (std::getenv("QHOP_DEBUG"))
                std::fprintf(stderr, "%lld DSLBFGS k %d %.10g -> %.10g done %d visit %lld\n", calls(), (int)ds_vars_.size(), fb0, f, (int)done, ds_visit_evals_);
            if (!done && ds_visit_evals_ >= cap) {
                // Visit budget spent. A block whose solver itself removed more than
                // ds_revisit of f during the visit gets another visit at once (at most
                // ds_revisits in a row); else it waits for the next round of blocks.
                const double vg = ds_visit_gain_;
                if (ds_revisit_count_ < ds_revisits_max_ &&
                    vg > ds_revisit_ * std::fabs(ds_visit_f0_)) {
                    ++ds_revisit_count_;
                    ds_visit_evals_ = 0;
                    ds_visit_gain_ = 0.0;
                    ds_visit_f0_ = cur_f_;
                    break;
                }
                ds_revisit_count_ = 0;
                dsMarkUnfinished(true);
                for (int v : ds_vars_) ds_done_[v] = 1;
                ds_screened_ = false;
                ds_vars_.clear();
                break;
            }
            if (!done) break;
            // CMA-ES only on blocks whose variables the coordinate test found multimodal.
            int mm = 0;
            for (int v : ds_vars_) mm += (multimodal_.size() == (size_t)D_ && multimodal_[v]) ? 1 : 0;
            const int kmaxCma = std::max(ds_kmin_, (int)std::floor(ds_kmax_frac_ * D_));
            if (2 * mm < (int)ds_vars_.size() || (int)ds_vars_.size() > kmaxCma) {
                dsMarkUnfinished(false);
                for (int v : ds_vars_) ds_done_[v] = 1;
                ds_screened_ = false;
                ds_vars_.clear();
                break;
            }
            ds_phase_ = 1;
            ds_local_next_ = ds_sigma_local_ > 0.0;
            c.active = false;
            continue;
        }
        if (!c.active) dsStart(true);
        const long long cmaE0 = calls();
        const int n = c.n, lam = c.lambda;
        std::vector<Vec> Z(lam, Vec(n)), Yv(lam, Vec(n));
        Vec fit(lam, std::numeric_limits<double>::infinity());
        Vec x = cur_x_;
        for (int k = 0; k < lam && budgetLeft(); ++k) {
            Vec& z = Z[k];
            Vec& y = Yv[k];
            for (int j = 0; j < n; ++j) z[j] = N01(rng_);
            for (int r = 0; r < n; ++r) {
                double acc = 0.0;
                for (int j = 0; j < n; ++j) acc += c.B[r][j] * c.Dd[j] * z[j];
                y[r] = acc;
            }
            x = cur_x_;
            for (int j = 0; j < n; ++j) {
                const int v = ds_vars_[j];
                x[v] = std::min(U[v], std::max(L[v], c.m[j] + c.sigma * y[j]));
            }
            fit[k] = eval(x);
            if (fit[k] < c.runBest) {
                if (!std::isfinite(c.runBest) || c.runBest - fit[k] > 1e-9 * std::fabs(c.runBest)) c.stall = 0;
                c.runBest = fit[k];
            }
            if (fit[k] < cur_f_) { setIncumbent(x, fit[k]); ds_cma_improved_ = true; c.stall = 0; }
        }
        ds_cma_evals_ += calls() - cmaE0;
        if (!budgetLeft()) break;
        ++c.gen;
        ++c.stall;
        std::vector<int> ord(lam);
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](int a, int b) { return fit[a] < fit[b]; });
        {
            // A run is still converging while the median of its generations improves.
            const double med = fit[ord[lam / 2]];
            if (!std::isfinite(c.bestMedian) || med < c.bestMedian - 1e-9 * std::fabs(c.bestMedian)) { c.bestMedian = med; c.stall = 0; }
        }
        Vec yw(n, 0.0);
        for (int i = 0; i < c.mu; ++i)
            for (int j = 0; j < n; ++j) yw[j] += c.w[i] * Yv[ord[i]][j];
        for (int j = 0; j < n; ++j) c.m[j] += c.sigma * yw[j];
        Vec t(n, 0.0), cinv(n, 0.0);
        for (int j = 0; j < n; ++j) { double acc = 0.0; for (int r = 0; r < n; ++r) acc += c.B[r][j] * yw[r]; t[j] = acc / c.Dd[j]; }
        for (int r = 0; r < n; ++r) { double acc = 0.0; for (int j = 0; j < n; ++j) acc += c.B[r][j] * t[j]; cinv[r] = acc; }
        const double csf = std::sqrt(c.cs * (2.0 - c.cs) * c.mueff);
        double psn = 0.0;
        for (int j = 0; j < n; ++j) { c.ps[j] = (1.0 - c.cs) * c.ps[j] + csf * cinv[j]; psn += c.ps[j] * c.ps[j]; }
        psn = std::sqrt(psn);
        const double hsig = (psn / std::sqrt(1.0 - std::pow(1.0 - c.cs, 2.0 * c.gen)) / c.chiN < 1.4 + 2.0 / (n + 1.0)) ? 1.0 : 0.0;
        const double ccf = std::sqrt(c.cc * (2.0 - c.cc) * c.mueff);
        for (int j = 0; j < n; ++j) c.pc[j] = (1.0 - c.cc) * c.pc[j] + hsig * ccf * yw[j];
        const double a = 1.0 - c.c1 - c.cmu + (1.0 - hsig) * c.c1 * c.cc * (2.0 - c.cc);
        for (int r = 0; r < n; ++r)
            for (int j = 0; j <= r; ++j) {
                double rank = 0.0;
                for (int i = 0; i < c.mu; ++i) rank += c.w[i] * Yv[ord[i]][r] * Yv[ord[i]][j];
                const double v = a * c.C[r][j] + c.c1 * c.pc[r] * c.pc[j] + c.cmu * rank;
                c.C[r][j] = v;
                c.C[j][r] = v;
            }
        c.sigma *= std::exp((c.cs / c.ds) * (psn / c.chiN - 1.0));
        if (!(c.sigma > 0.0) || !std::isfinite(c.sigma)) c.sigma = 1e-12 * rm;
        c.sigma = std::min(c.sigma, 0.5 * rm);
        if (c.gen - c.eigenGen > std::max(1.0, 1.0 / (10.0 * n * (c.c1 + c.cmu)))) { dsEigen(); c.eigenGen = c.gen; }
        double dmax = 0.0, dmin = 1e300;
        for (double v : c.Dd) { dmax = std::max(dmax, v); dmin = std::min(dmin, v); }
        const bool tolX = c.sigma * dmax < 1e-12 * rm;
        const bool cond = dmax / std::max(dmin, 1e-300) > 1e7;
        const bool flat = fit[ord[0]] == fit[ord[std::min(lam - 1, (int)(0.7 * lam))]];
        const bool stalled = c.stall > std::max(30LL, 10 + (long long)std::ceil(30.0 * n / lam));
        const bool localDone = c.local && (long long)c.gen * lam > 400LL * n;   // a local run gets at most 400 evaluations per block variable
        if (tolX || cond || flat || stalled || localDone) {
            if (std::getenv("QHOP_DEBUG"))
                std::fprintf(stderr, "%lld DSCMA end local %d tolX %d cond %d flat %d stall %d gen %lld lam %d sigma %.3g runBest %.10g cur %.10g improved %d\n",
                             calls(), (int)c.local, (int)tolX, (int)cond, (int)flat, (int)stalled, c.gen, c.lambda, c.sigma, c.runBest, cur_f_, (int)ds_cma_improved_);
            c.active = false;
            if (!c.local) ds_lam_mul_ = std::min(ds_lam_mul_ * 2, 4 * ds_lam0_);
            // The CMA-ES search of one visit is capped too (ds_cma_visit L-BFGS caps), so
            // that a block whose runs keep finding small gains does not hold DS for good.
            const bool cmaCapped = ds_cma_evals_ >= (long long)ds_cma_visit_ * ds_visit_cap_ * (long long)ds_vars_.size();
            if (ds_cma_improved_ && !cmaCapped) { ds_fail_restarts_ = 0; ds_phase_ = 0; }
            else if (cmaCapped || ++ds_fail_restarts_ >= ds_fails_) {
                dsMarkUnfinished(false);
                for (int v : ds_vars_) ds_done_[v] = 1;
                ds_screened_ = false;
                ds_idle_ = false;
                ds_vars_.clear();
                break;
            }
        }
    }
    ds_last_x_.assign(ds_vars_.size(), 0.0);
    for (int j = 0; j < (int)ds_vars_.size(); ++j) ds_last_x_[j] = cur_x_[ds_vars_[j]];
    if (use_shared_dirs_ && !(cur_x_ == x0)) pushDirection(x0, cur_x_);
}


// =============================================================================
//  CLS with MTS-LS1 move rules (Tseng & Chen 2008, as in SHADE-ILS): probe
//  x_i - SR_i, then x_i + SR_i/2 if strictly worse; no expansion on success;
//  SR_i halves when the coordinate brings nothing; exhausted ranges restart at
//  0.2 of the range at the end of the call; every call starts with one pass over
//  all coordinates in random order, then stays on improving coordinates.
//  Added (QHOP): the coordinate Newton step from the probe-fitted model (arm
//  chosen per call by credit) and basin hops on coordinates that fail the
//  curvature scale-consistency test.
// =============================================================================
void QHOP::runCLSmts(long long budget) {
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    if ((int)mts_SR_.size() != D_) {
        mts_SR_.resize(D_);
        for (int d = 0; d < D_; ++d) mts_SR_[d] = 0.2 * range_[d];
    }
    Vec x = cur_x_;
    double f = cur_f_;
    const Vec x0 = x;
    long long used = 0;
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    std::uniform_real_distribution<double> shrinkOwn(0.5 - cls_shrink_spread_, 0.5 + cls_shrink_spread_), wideOwn(0.02, 0.2);
    if ((int)ownRule_.size() != D_) ownRule_.assign(D_, 0);
    auto clampI = [&](int i, double t) { return std::min(U[i], std::max(L[i], t)); };

    auto improveDim = [&](int i) -> double {
        const long long usedAtStart = used;
        const double xi = x[i];
        // (1) Newton step of the coordinate model (arm-gated, trust-gated).
        if (qgs_ && mvalid_[i] && (trustCoord_[i] < 0.25 || !(U01(rng_) < std::max(0.1, newtonRate_)))) {
            mvalid_[i] = 0;
            cls_pred_[i] = 0.0;
        }
        if (qgs_ && mvalid_[i]) {
            mvalid_[i] = 0;
            cls_pred_[i] = 0.0;
            const double step = -mg_[i] / mh_[i];
            const double predicted = 0.5 * mg_[i] * mg_[i] / mh_[i];
            const double t = clampI(i, xi + step);
            if (std::isfinite(step) && t != xi) {
                x[i] = t;
                const double ft = eval(x);
                ++used;
                if (predicted > 0.0 && std::isfinite(predicted)) {
                    const double ratio = std::min(1.0, std::max(0.0, (f - ft) / predicted));
                    trustRatio_ = std::min(1.0, std::max(0.02, 0.9 * trustRatio_ + 0.1 * ratio));
                    trustCoord_[i] = 0.5 * trustCoord_[i] + 0.5 * ratio;
                }
                if (ft < f) {
                    const double g = f - ft;
                    f = ft;
                    newtonRate_ = 0.95 * newtonRate_ + 0.05;
                    return g;
                }
                newtonRate_ = 0.95 * newtonRate_;
                x[i] = xi;
            }
        }
        // Move rule per coordinate, chosen by the scale-consistency test: a coordinate
        // that is multimodal or not yet classified uses direction memory, expansion on
        // success and random shrink (2a); a coordinate classified smooth uses the
        // MTS-LS1 rule (2b). The step carries over when the rule changes.
        const bool wantOwn = hop_ && (multimodal_[i] || !smooth_[i]);
        if (wantOwn && !ownRule_[i]) { ownRule_[i] = 1; cls_step_[i] = std::max(mts_SR_[i], 1e-15); }
        else if (!wantOwn && ownRule_[i]) { ownRule_[i] = 0; mts_SR_[i] = std::max(cls_step_[i], 1e-15); }
        // (2a)
        if (ownRule_[i]) {
            double a = 0.0, fa = 0.0, b = 0.0, fb = 0.0;
            double t = clampI(i, xi + cls_sign_[i] * cls_step_[i]);
            if (t != xi) {
                x[i] = t; const double ft = eval(x); ++used; a = t - xi; fa = ft;
                if (ft < f) {
                    const double g = f - ft; f = ft;
                    cls_step_[i] = std::min(cls_step_[i] * 2.0, range_[i]);
                    mvalid_[i] = 0; cls_pred_[i] = 0.0;
                    return g;
                }
            }
            t = clampI(i, xi - 0.5 * cls_sign_[i] * cls_step_[i]);
            if (t != xi) {
                x[i] = t; const double ft = eval(x); ++used; b = t - xi; fb = ft;
                if (ft < f) {
                    const double g = f - ft; f = ft;
                    cls_sign_[i] = -cls_sign_[i];
                    mvalid_[i] = 0; cls_pred_[i] = 0.0;
                    return g;
                }
            }
            x[i] = xi;
            if (a != 0.0 && b != 0.0) fitCoordinateModel(i, f, a, fa, b, fb);
            cls_step_[i] *= (cls_random_shrink_ && !polishing_) ? shrinkOwn(rng_) : 0.5;
            if (cls_step_[i] < 1e-15 && !polishing_) cls_step_[i] = wideOwn(rng_) * range_[i];
            const bool atBoundO = (x[i] <= L[i] || x[i] >= U[i]);
            if (hop_ && (multimodal_[i] || atBoundO) && cls_step_[i] < 1e-3 * range_[i]) {
                const double share = (hopGain_ + tryGain_ > 0.0) ? hopGain_ / (hopGain_ + tryGain_) : 0.25;
                if (atBoundO || U01(rng_) < std::min(0.5, std::max(0.02, share))) {
                    const double fBefore = f;
                    const long long u0 = used;
                    const double g = hopCoordinate(i, x, f, used);
                    const double r = (fBefore > f) ? (fBefore - f) / std::max(std::fabs(fBefore), 1e-300) : 0.0;
                    hopGain_ = 0.97 * hopGain_ + 0.03 * r / std::max<long long>(1, used - u0);
                    if (g > 0.0) return g;
                }
            }
            if (used == usedAtStart) ++used;
            return 0.0;
        }
        // (2b) Smooth coordinate: MTS-LS1 probes.
        double a = 0.0, fa = 0.0, b = 0.0, fb = 0.0;
        double t = clampI(i, xi - mts_SR_[i]);
        double ft = f;
        if (t != xi) { x[i] = t; ft = eval(x); ++used; a = t - xi; fa = ft; }
        if (ft < f) {
            const double g = f - ft;
            f = ft;
            mvalid_[i] = 0; cls_pred_[i] = 0.0;
            return g;
        }
        x[i] = xi;
        if (ft > f) {
            t = clampI(i, xi + 0.5 * mts_SR_[i]);
            if (t != xi) {
                x[i] = t; ft = eval(x); ++used; b = t - xi; fb = ft;
                if (ft < f) {
                    const double g = f - ft;
                    f = ft;
                    mvalid_[i] = 0; cls_pred_[i] = 0.0;
                    return g;
                }
                x[i] = xi;
            }
        }
        // (3) Both probes failed: the coordinate's quadratic model and the multimodality test.
        if (a != 0.0 && b != 0.0) fitCoordinateModel(i, f, a, fa, b, fb);
        // (4) Hop of a converged, multimodal coordinate.
        const bool atBoundM = (x[i] <= L[i] || x[i] >= U[i]);
        if (hop_ && (multimodal_[i] || atBoundM) && mts_SR_[i] < 1e-3 * range_[i]) {
            const double share = (hopGain_ + tryGain_ > 0.0) ? hopGain_ / (hopGain_ + tryGain_) : 0.25;
            if (atBoundM || U01(rng_) < std::min(0.5, std::max(0.02, share))) {
                const double fBefore = f;
                const long long u0 = used;
                const double g = hopCoordinate(i, x, f, used);
                const double r = (fBefore > f) ? (fBefore - f) / std::max(std::fabs(fBefore), 1e-300) : 0.0;
                hopGain_ = 0.97 * hopGain_ + 0.03 * r / std::max<long long>(1, used - u0);
                if (g > 0.0) return g;
            }
        }
        if (used == usedAtStart) ++used;     // both probes blocked: count a step so the loop advances
        return 0.0;
    };
    auto tracked = [&](int i) -> double {
        const double fBefore = f;
        const long long u0 = used;
        const double g = improveDim(i);
        const double r = (fBefore > f) ? (fBefore - f) / std::max(std::fabs(fBefore), 1e-300) : 0.0;
        tryGain_ = 0.97 * tryGain_ + 0.03 * r / std::max<long long>(1, used - u0);
        cls_gain_[i] = g;
        return g;
    };
    // Coordinates are ordered by their realized gain (as in MTS-LS1); the coordinate
    // model only proposes the step of a coordinate when it is visited.
    auto score = [&](int i) { return (qgs_ && order_by_pred_) ? std::max(cls_gain_[i], cls_pred_[i]) : cls_gain_[i]; };

    // First pass: every coordinate once, in random order (not cut by the slice).
    std::vector<int> perm(D_);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng_);
    std::uniform_real_distribution<double> shrink(0.5 - cls_shrink_spread_, 0.5 + cls_shrink_spread_), wide(0.02, 0.2);
    // A coordinate that failed the scale-consistency test (multimodal) shrinks by a
    // random factor (its probes then do not stay on one dyadic lattice); a smooth
    // coordinate halves, as in MTS-LS1.
    auto shrinkSR = [&](int i) {
        if (!ownRule_[i]) mts_SR_[i] *= 0.5;    // coordinates on the own rule shrink cls_step_ themselves
    };
    for (int i : perm) {
        if (!budgetLeft()) break;
        const double g = tracked(i);
        if (!(g > 0.0)) shrinkSR(i);
    }
    std::vector<int> order(D_);
    auto resort = [&]() {
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int p, int q) { return score(p) < score(q); });
        std::reverse(order.begin(), order.end());
    };
    resort();
    int d = 0;
    int fruitless = 0;
    while (used < budget && budgetLeft()) {
        const int i = order[d];
        const double g = tracked(i);
        const int nextD = (d + 1) % D_;
        if (g > 0.0) {
            fruitless = 0;
            if (score(i) < score(order[nextD])) resort();
        } else {
            shrinkSR(i);
            d = nextD;
            // A whole pass without gain: collapsed multimodal coordinates restart wide
            // (smooth coordinates keep their small ranges, as in MTS-LS1).
            if (++fruitless >= D_ && hop_ && cls_random_shrink_ && !polishing_) {
                for (int k = 0; k < D_; ++k)
                    if (ownRule_[k] && cls_step_[k] < 1e-8 * range_[k]) cls_step_[k] = wide(rng_) * range_[k];
                fruitless = 0;
            }
        }
    }
    if (!polishing_)
        for (int k = 0; k < D_; ++k)
            if (mts_SR_[k] < 1e-15) mts_SR_[k] = 0.2 * range_[k];

    if (f < cur_f_) {
        if (use_shared_dirs_) pushDirection(x0, x);
        setIncumbent(x, f);
    }
}

void QHOP::runCLS(long long budget) {
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    Vec x = cur_x_;
    double f = cur_f_;
    const Vec x0 = x;
    long long used = 0;
    std::uniform_real_distribution<double> shrink(0.5 - cls_shrink_spread_, 0.5 + cls_shrink_spread_), reset(0.02, 0.2), U01(0.0, 1.0);
    auto clampI = [&](int i, double t) { return std::min(U[i], std::max(L[i], t)); };

    auto tryDim = [&](int i) -> double {
        const long long usedAtStart = used;
        const double xi = x[i];
        // (1) Newton step of the coordinate model (quadratic-gain scheduling).
        if (qgs_ && mvalid_[i] && (trustCoord_[i] < 0.25 || !(U01(rng_) < std::max(0.1, newtonRate_)))) {
            mvalid_[i] = 0;                               // gate closed: drop the model, probe instead
            cls_pred_[i] = 0.0;
        }
        if (qgs_ && mvalid_[i]) {
            mvalid_[i] = 0;
            cls_pred_[i] = 0.0;
            const double step = -mg_[i] / mh_[i];
            const double predicted = 0.5 * mg_[i] * mg_[i] / mh_[i];
            const double t = clampI(i, xi + step);
            if (std::isfinite(step) && t != xi) {
                x[i] = t;
                const double ft = eval(x);
                ++used;
                if (predicted > 0.0 && std::isfinite(predicted)) {
                    const double ratio = std::min(1.0, std::max(0.0, (f - ft) / predicted));
                    trustRatio_ = std::min(1.0, std::max(0.02, 0.9 * trustRatio_ + 0.1 * ratio));
                    trustCoord_[i] = 0.5 * trustCoord_[i] + 0.5 * ratio;
                }
                if (ft < f) {
                    const double g = f - ft;
                    f = ft;
                    cls_sign_[i] = (step > 0.0) ? 1.0 : -1.0;   // the probe scale is kept
                    newtonRate_ = 0.95 * newtonRate_ + 0.05;
                    return g;
                }
                newtonRate_ = 0.95 * newtonRate_;
                x[i] = xi;
            }
        }
        // (2) Probe pair: forward step (expands on success), then half a step back.
        double a = 0.0, fa = 0.0, b = 0.0, fb = 0.0;
        double t = clampI(i, xi + cls_sign_[i] * cls_step_[i]);
        if (t != xi) {
            x[i] = t;
            const double ft = eval(x);
            ++used;
            a = t - xi; fa = ft;
            const bool success = ft < f;
            if (cls_expanded_[i]) {
                // Self-adaptive expansion: the outcome of the probe made with an expanded
                // step updates the coordinate's expansion success rate.
                cls_exp_rate_[i] = 0.7 * cls_exp_rate_[i] + 0.3 * (success ? 1.0 : 0.0);
                cls_expanded_[i] = 0;
            }
            if (success) {
                const double g = f - ft;
                f = ft;
                // The step expands while expanded probes of this coordinate keep succeeding
                // (a coordinate still far from its optimum); otherwise it is kept, with an
                // occasional expansion to test again.
                if (cls_expand_ > 1.0 && (!cls_expand_blocks_ || !autoMts()) &&
                    (cls_exp_rate_[i] >= cls_expand_min_rate_ || U01(rng_) < 0.1)) {
                    cls_step_[i] = std::min(cls_step_[i] * cls_expand_, range_[i]);
                    cls_expanded_[i] = 1;
                }
                mvalid_[i] = 0; cls_pred_[i] = 0.0;        // the coordinate moved: its model is stale
                return g;
            }
        }
        t = clampI(i, xi - 0.5 * cls_sign_[i] * cls_step_[i]);
        if (t != xi) {
            x[i] = t;
            const double ft = eval(x);
            ++used;
            b = t - xi; fb = ft;
            if (ft < f) {
                const double g = f - ft;
                f = ft;
                cls_sign_[i] = -cls_sign_[i];
                mvalid_[i] = 0; cls_pred_[i] = 0.0;
                return g;
            }
        }
        x[i] = xi;
        // (3) Both probes failed: they and f(x) give the coordinate's quadratic model.
        if (a != 0.0 && b != 0.0) fitCoordinateModel(i, f, a, fa, b, fb);
        cls_step_[i] *= cls_random_shrink_ ? shrink(rng_) : 0.5;
        if (cls_step_[i] < 1e-15 && !polishing_) cls_step_[i] = (cls_random_shrink_ ? reset(rng_) : 0.1) * range_[i];
        // (4) A converged coordinate may hop to a neighbouring basin.
        const bool atBound = (x[i] <= L[i] || x[i] >= U[i]);
        if (hop_ && (multimodal_[i] || atBound) && cls_step_[i] < 1e-3 * range_[i]) {
            // Hop with a probability set by what hops earn per evaluation compared
            // with ordinary tries (both relative to |f|), between 2 % and 50 %;
            // a converged coordinate held at a bound always tries to leave it.
            const double share = (hopGain_ + tryGain_ > 0.0) ? hopGain_ / (hopGain_ + tryGain_) : 0.25;
            if (atBound || U01(rng_) < std::min(0.5, std::max(0.02, share))) {
                const double fBefore = f;
                const long long u0 = used;
                const double g = hopCoordinate(i, x, f, used);
                const double r = (fBefore > f) ? (fBefore - f) / std::max(std::fabs(fBefore), 1e-300) : 0.0;
                hopGain_ = 0.97 * hopGain_ + 0.03 * r / std::max<long long>(1, used - u0);
                if (g > 0.0) return g;
            }
        }
        if (used == usedAtStart) ++used;                               // both moves blocked by the box
        return 0.0;
    };

    if (cls_sweep_pending_) {
        std::vector<int> perm(D_);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng_);
        for (int i : perm) {
            if (!budgetLeft() || used >= budget) break;
            cls_gain_[i] = tryDim(i);
        }
        cls_sweep_pending_ = false;
    }

    std::vector<int> order(D_);
    auto resort = [&]() {
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int p, int q) { return dimScore(p) > dimScore(q); });
    };
    resort();
    int pos = 0;
    int fruitless = 0;
    while (used < budget && budgetLeft()) {
        const int i = order[pos];
        const double fBefore = f;
        const long long u0 = used;
        const double g = tryDim(i);
        {
            const double r = (fBefore > f) ? (fBefore - f) / std::max(std::fabs(fBefore), 1e-300) : 0.0;
            tryGain_ = 0.97 * tryGain_ + 0.03 * r / std::max<long long>(1, used - u0);
        }
        cls_gain_[i] = g;
        if (!mvalid_[i]) cls_pred_[i] = 0.0;
        fruitless = (g > 0.0) ? 0 : fruitless + 1;
        if (fruitless >= D_ && !polishing_) {
            for (int d = 0; d < D_; ++d)
                if (cls_step_[d] < cls_fruitless_reset_ * range_[d])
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
bool QHOP::fdGradient(const Vec& x, double fx, Vec& g, long long& used) {
    const Vec& U = prob_->ub();
    static const double kSqrtEps = std::sqrt(std::numeric_limits<double>::epsilon());
    g.assign(D_, 0.0);
    Vec xt = x;
    const Vec& Lb = prob_->lb();
    if (fd_central_) {
        static const double kCbrtEps = std::cbrt(std::numeric_limits<double>::epsilon());
        for (int i = 0; i < D_; ++i) {
            if (!budgetLeft()) return false;
            const double h0 = kCbrtEps * std::max(1.0, std::fabs(x[i]));
            const double xp = std::min(U[i], x[i] + h0), xm = std::max(Lb[i], x[i] - h0);
            xt[i] = xp; const double fp = (xp != x[i]) ? eval(xt) : fx; if (xp != x[i]) ++used;
            xt[i] = xm; const double fm = (xm != x[i]) ? eval(xt) : fx; if (xm != x[i]) ++used;
            xt[i] = x[i];
            if (!std::isfinite(fp) || !std::isfinite(fm) || xp == xm) return false;
            g[i] = (fp - fm) / (xp - xm);
        }
        return true;
    }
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

long long QHOP::lbfgsRun(Vec& x, double& f, Vec& g, bool& gValid,
                         std::deque<Vec>& S, std::deque<Vec>& Y, long long budget, int maxIter) {
    long long used = 0;
    lbfgs_stalled_ = false;
    if (!gValid) {
        if (!fdGradient(x, f, g, used)) { gValid = false; return used; }
        gValid = true;
    }
    Vec steps = stepScale();      // the coordinate search's current step scale
    std::nth_element(steps.begin(), steps.begin() + D_ / 2, steps.end());
    const double sbar = std::max(steps[D_ / 2], 1e-12);

    int failures = 0, iter = 0;
    Vec d(D_), xt(D_), dx(D_);
    while (iter < maxIter && used + D_ + 2 <= budget && budgetLeft()) {
        ++iter;
        for (int i = 0; i < D_; ++i) d[i] = -g[i];
        const int m = (int)S.size();
        if (m > 0) {
            Vec alpha(m), rho(m);
            for (int k = m - 1; k >= 0; --k) {
                rho[k] = 1.0 / gdot(Y[k], S[k]);
                alpha[k] = rho[k] * gdot(S[k], d);
                for (int i = 0; i < D_; ++i) d[i] -= alpha[k] * Y[k][i];
            }
            const double gamma = gdot(S[m - 1], Y[m - 1]) / gdot(Y[m - 1], Y[m - 1]);
            for (double& v : d) v *= gamma;
            for (int k = 0; k < m; ++k) {
                const double beta = rho[k] * gdot(Y[k], d);
                for (int i = 0; i < D_; ++i) d[i] += (alpha[k] - beta) * S[k][i];
            }
        }
        double gd = gdot(g, d);
        if (!(gd < 0.0) || !std::isfinite(gd)) {
            S.clear(); Y.clear();
            for (int i = 0; i < D_; ++i) d[i] = -g[i];
            gd = gdot(g, d);
            if (!(gd < 0.0)) { lbfgs_stalled_ = true; break; }
        }
        double t = 1.0;
        const bool unscaled = S.empty();
        if (unscaled) {
            double dinf = 0.0;
            for (double v : d) dinf = std::max(dinf, std::fabs(v));
            t = (dinf > 0.0) ? sbar / dinf : 1.0;
        }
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
            const double denom = 2.0 * (ft - f - gdx);
            const double tq = (denom > 0.0 && std::isfinite(denom)) ? -gdx * t / denom : 0.5 * t;
            t = std::min(0.5 * t, std::max(0.1 * t, tq));
        }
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
            if (!S.empty() && failures < 3) { S.clear(); Y.clear(); continue; }
            lbfgs_stalled_ = true;
            break;
        }
        failures = 0;
        Vec gn;
        const bool gok = fdGradient(xt, ft, gn, used);
        x = xt; f = ft;
        if (!gok) { gValid = false; return used; }
        Vec y(D_);
        for (int i = 0; i < D_; ++i) y[i] = gn[i] - g[i];
        const double sy = gdot(dx, y);
        if (sy > 1e-10 * gnorm2(dx) * gnorm2(y) && std::isfinite(sy)) {
            S.push_back(dx);
            Y.push_back(std::move(y));
            while ((int)S.size() > qn_m_) { S.pop_front(); Y.pop_front(); }
        }
        g.swap(gn);
    }
    return used;
}

void QHOP::runQN(long long budget, bool lbfgsb) {
    Vec x = cur_x_;
    double f = cur_f_;
    const Vec x0 = x;
    if ((lbfgsb || qn_impl_ == "lbfgsb") && !polishing_) {   // the final phase uses the own L-BFGS with central differences
        // L-BFGS-B 3.0 (Byrd, Lu, Nocedal & Zhu) as ported in the framework: More-Thuente
        // line search, bound handling, fresh memory each call (scipy defaults).
        shadeils_detail::LbfgsbOptions opt;
        opt.m = qn_m_;
        if (fd_central_) opt.eps = 1e-8;
        auto fe = [this](const Vec& y) { return eval(y); };
        auto bud = [this]() { return budgetLeft(); };
        const auto r = shadeils_detail::lbfgsb(fe, x, f, prob_->lb(), prob_->ub(), budget, opt, bud);
        qn_g_valid_ = false;
        if (r.f < cur_f_) {
            if (use_shared_dirs_) pushDirection(x0, r.x);
            setIncumbent(r.x, r.f);
        }
        return;
    }
    Vec g;
    bool gValid = false;
    if (qn_reset_on_move_ && !polishing_ && !(qn_last_x_ == x)) { qnS_.clear(); qnY_.clear(); }
    if (qn_g_valid_ && qn_x_ == x && qn_f_ == f) { g = qn_g_; gValid = true; }
    const double f0 = f;
    const long long used = lbfgsRun(x, f, g, gValid, qnS_, qnY_, budget, std::numeric_limits<int>::max());
    // A stalled descent (no descent step, or no relative progress) sits in a local
    // minimum: the rest of the slice goes to hops in the quasi-Newton metric.
    const bool noProgress = !(f < f0) || (std::fabs(f0) > 0.0 && (f0 - f) / std::fabs(f0) < metric_hop_rel_);
    if (metric_hop_ && !polishing_ && (lbfgs_stalled_ || noProgress) && !qnS_.empty() && budget - used > 2LL * D_) {
        const double fb = f;
        metricHops(x, f, budget - used);
        if (f < fb) { gValid = qn_g_valid_ && qn_x_ == x; if (gValid) g = qn_g_; }
    }
    if (gValid && (int)g.size() == D_) {
        qn_x_ = x; qn_f_ = f; qn_g_ = g; qn_g_valid_ = true;
        if (use_gradient_info_) {
            // The gradient feeds the coordinate model: with a known curvature the
            // coordinate's Newton gain g^2/(2h) is predicted, else |g| s / 2.
            // The gradient orders the coordinates by |g| s / 2; Newton models come only
            // from a coordinate's own probes (a curvature fitted elsewhere is stale).
            for (int d = 0; d < D_; ++d) {
                mvalid_[d] = 0;
                cls_pred_[d] = 0.5 * std::fabs(g[d]) * cls_step_[d];
            }
        }
    } else {
        qn_g_valid_ = false;
    }
    if (f < cur_f_) {
        if (use_shared_dirs_) pushDirection(x0, x);
        setIncumbent(x, f);
    }
    qn_last_x_ = cur_x_;
}

// =============================================================================
//  Metric basin hopping: perturbation u ~ N(0, sigma^2 H) with H the L-BFGS
//  inverse-Hessian approximation, then a short L-BFGS descent, accept if better.
// =============================================================================
void QHOP::sampleMetric(const std::deque<Vec>& S, const std::deque<Vec>& Y, Vec& u) {
    // H_0 = gamma I;  H_{k+1} = V_k^T H_k V_k + rho_k s_k s_k^T,  V_k = I - rho_k y_k s_k^T.
    // If u ~ N(0, H_k) then V_k^T u + sqrt(rho_k) xi s_k ~ N(0, H_{k+1}),  xi ~ N(0, 1).
    std::normal_distribution<double> N01(0.0, 1.0);
    const int m = (int)S.size();
    double gamma = 1.0;
    if (m > 0) {
        gamma = gdot(S[m - 1], Y[m - 1]) / gdot(Y[m - 1], Y[m - 1]);
        if (!(gamma > 0.0) || !std::isfinite(gamma)) gamma = 1.0;
    }
    const double sg = std::sqrt(gamma);
    u.resize(D_);
    for (int i = 0; i < D_; ++i) u[i] = sg * N01(rng_);
    for (int k = 0; k < m; ++k) {
        const double rho = 1.0 / gdot(Y[k], S[k]);
        if (!(rho > 0.0) || !std::isfinite(rho)) continue;
        const double c = -rho * gdot(Y[k], u) + std::sqrt(rho) * N01(rng_);
        for (int i = 0; i < D_; ++i) u[i] += c * S[k][i];
    }
}

void QHOP::runQBH(long long budget) {
    // Kept for the engines list ("qbh"): a QN slice whose stall test is skipped.
    Vec x = cur_x_;
    double f = cur_f_;
    const Vec x0 = x;
    if (qnS_.empty()) { runQN(budget); return; }
    metricHops(x, f, budget);
    if (f < cur_f_) {
        if (use_shared_dirs_) pushDirection(x0, x);
        setIncumbent(x, f);
    }
}

void QHOP::metricHops(Vec& x, double& f, long long budget) {
    long long used = 0;
    if (!(qbh_sigma_ > 0.0)) qbh_sigma_ = 1.0;
    const double down = std::pow(2.0, -qbh_target_ / (1.0 - qbh_target_));   // stationary at the target rate
    const long long perHop = (long long)qbh_iters_ * (D_ + 4) + 2LL * D_ + 40;
    Vec u, y, g;
    while (used + perHop / 2 <= budget && budgetLeft()) {
        sampleMetric(qnS_, qnY_, u);
        y = x;
        for (int i = 0; i < D_; ++i) y[i] += qbh_sigma_ * u[i];
        clip(y);
        double fy = eval(y);
        ++used;
        ++qbhHops_;
        std::deque<Vec> S2 = qnS_, Y2 = qnY_;
        bool gv = false;
        used += lbfgsRun(y, fy, g, gv, S2, Y2, std::min(perHop, budget - used), qbh_iters_);
        if (fy < f) {
            x = y; f = fy;
            qnS_.swap(S2); qnY_.swap(Y2);
            if (gv) { qn_x_ = x; qn_f_ = f; qn_g_ = g; qn_g_valid_ = true; }
            else qn_g_valid_ = false;
            qbh_sigma_ = std::min(qbh_sigma_ * 2.0, 1e8);
            ++qbhWins_;
        } else {
            qbh_sigma_ = std::max(qbh_sigma_ * down, 1e-12);
        }
    }
}

// =============================================================================
//  ES engine: mixture sampling from the shared direction memory, MSR step size
// =============================================================================
void QHOP::runES(long long budget) {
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
        Vec steps = stepScale();  // initial sigma: median step of the coordinate search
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

void QHOP::runLS(int engine, long long budget) {
    const double before = cur_f_;
    const long long start = calls();
    int qgsMode = -1;
    int clsArm = -1;
    switch (engine) {
        case kCLS:
            if (qgs_cfg_ && qgs_arm_) {
                // Two arms: CLS with and without the coordinate Newton steps, chosen by
                // probability matching on their own credit (floor 0.2; each tried once first).
                if (!qgsCreditSet_[1]) qgsMode = 1;
                else if (!qgsCreditSet_[0]) qgsMode = 0;
                else {
                    const double s = std::max(0.0, qgsCredit_[0]) + std::max(0.0, qgsCredit_[1]);
                    const double p1 = 0.2 + 0.6 * ((s > 0.0) ? std::max(0.0, qgsCredit_[1]) / s : 0.5);
                    qgsMode = (std::uniform_real_distribution<double>(0.0, 1.0)(rng_) < p1) ? 1 : 0;
                }
                qgs_ = (qgsMode == 1);
            }
            if (cls_impl_ == "both") {
                // Two move-rule arms, chosen by probability matching on their own credit
                // (floor 0.2; each tried once first): 0 = QHOP rule, 1 = MTS-LS1 rule.
                if (!clsArmSet_[0]) clsArm = 0;
                else if (!clsArmSet_[1]) clsArm = 1;
                else {
                    const double s = std::max(0.0, clsArmCredit_[0]) + std::max(0.0, clsArmCredit_[1]);
                    const double p1 = 0.2 + 0.6 * ((s > 0.0) ? std::max(0.0, clsArmCredit_[1]) / s : 0.5);
                    clsArm = (std::uniform_real_distribution<double>(0.0, 1.0)(rng_) < p1) ? 1 : 0;
                }
                if (clsArm == 1) runCLSmts(budget); else runCLS(budget);
            } else if (cls_impl_ == "mtsq" || (cls_impl_ == "auto" && autoMts())) {
                runCLSmts(budget);
            } else if (cls_impl_ == "auto") {
                runCLS(budget);
            } else if (cls_impl_ == "mts" && !polishing_) {
                if ((int)mts_SR_.size() != D_) { mts_SR_.resize(D_); for (int d = 0; d < D_; ++d) mts_SR_[d] = 0.2 * range_[d]; }
                std::vector<int> perm(D_);
                std::iota(perm.begin(), perm.end(), 0);
                std::shuffle(perm.begin(), perm.end(), rng_);
                auto fe = [this](const Vec& y) { return eval(y); };
                auto bud = [this]() { return budgetLeft(); };
                const Vec x0 = cur_x_;
                const auto r = shadeils_detail::mtsls1(fe, cur_x_, cur_f_, prob_->lb(), prob_->ub(), budget, mts_SR_, perm, 0.2, bud);
                if (r.f < cur_f_) { if (use_shared_dirs_) pushDirection(x0, r.x); setIncumbent(r.x, r.f); }
            } else {
                runCLS(budget);
            }
            break;
        case kQN:  runQN(budget);  break;
        case kES:  runES(budget);  break;
        case kQBH: runQBH(budget); break;
        case kQB:  runQN(budget, true); break;
        case kDS:  runDS(budget); break;
        default:   runDE(budget);  break;
    }
    creditEngine(engine, before, cur_f_, calls() - start);
    if (clsArm >= 0) {
        const double r = creditOf(before, cur_f_, calls() - start);
        if (!clsArmSet_[clsArm]) { clsArmCredit_[clsArm] = r; clsArmSet_[clsArm] = true; }
        else clsArmCredit_[clsArm] = (1.0 - credit_alpha_) * clsArmCredit_[clsArm] + credit_alpha_ * r;
    }
    if (qgsMode >= 0) {
        const double r = creditOf(before, cur_f_, calls() - start);
        if (!qgsCreditSet_[qgsMode]) { qgsCredit_[qgsMode] = r; qgsCreditSet_[qgsMode] = true; }
        else qgsCredit_[qgsMode] = (1.0 - credit_alpha_) * qgsCredit_[qgsMode] + credit_alpha_ * r;
    }
    debugLine(engine == kCLS ? (clsArm == 1 ? (qgsMode == 1 ? "CLSmq" : "CLSm") : (qgsMode == 1 ? "CLSq" : "CLS")) : engine == kQN ? "QN" : engine == kES ? "ES" : engine == kQBH ? "QBH" : engine == kQB ? "QB" : engine == kDS ? "DS" : "DEp", before);
}

void QHOP::debugLine(const char* what, double before) const {
    static const bool on = (std::getenv("QHOP_DEBUG") != nullptr);
    if (!on) return;
    std::fprintf(stderr, "%lld %s %.6g -> %.6g best %.6g cred cls %.3g qn %.3g es %.3g de %.3g qb %.3g restarts %d hops %lld/%lld mm %d sp %.3g qbh %lld/%lld sig %.3g newton %.2f ds %.3g k %d lam %d\n",
                 calls(), what, before, cur_f_, best_f_, credit_[0], credit_[1], credit_[2], credit_[3], credit_[5],
                 restarts_, hopWins_, hops_, (int)std::count(multimodal_.begin(), multimodal_.end(), 1),
                 spacingAll_, qbhWins_, qbhHops_, qbh_sigma_, newtonRate_, credit_[kDS], (int)ds_vars_.size(), ds_.lambda);
}

// =============================================================================
//  Restart
// =============================================================================
void QHOP::restart() {
    debugLine("RESTART", cur_f_);
    ds_.active = false;
    ds_vars_.clear();
    std::fill(ds_done_.begin(), ds_done_.end(), 0);
    ds_screened_ = false;
    ds_idle_ = false;
    ds_phase_ = 0;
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
void QHOP::init() {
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
            if (tok == "qbh" && std::find(engines_on_.begin(), engines_on_.end(), kQBH) == engines_on_.end()) engines_on_.push_back(kQBH);
            if (tok == "qb"  && std::find(engines_on_.begin(), engines_on_.end(), kQB)  == engines_on_.end()) engines_on_.push_back(kQB);
            if (tok == "ds"  && std::find(engines_on_.begin(), engines_on_.end(), kDS)  == engines_on_.end()) engines_on_.push_back(kDS);
        }
        if (engines_on_.empty()) engines_on_ = {kCLS, kQN, kES, kDS};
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
    spacing_.assign(D_, 0.0);
    spacingAll_ = 0.0;
    ds_vars_.clear();
    ds_done_.assign(D_, 0);
    ds_screened_ = false;
    ds_idle_ = false;
    ds_.active = false;
    ds_lam_mul_ = 1;
    ds_fail_restarts_ = 0;
    ds_phase_ = 0;
    ds_last_screen_ = 0;
    ds_wait_ = 5 * slice_;
    ds_blocks_.clear();
    ds_unfinished_.clear();
    ds_block_of_.assign(D_, -1);
    ds_visit_evals_ = 0;
    ds_dense_ = false;
    ds_classified_ = false;
    hBig_.assign(D_, 0.0);
    trustCoord_.assign(D_, 1.0);
    sBig_.assign(D_, 0.0);
    multimodal_.assign(D_, 0);
    smooth_.assign(D_, 0);
    hopRate_ = 0.25;
    hopGain_ = tryGain_ = 0.0;
    polishing_ = false;
    polish_idle_ = 0;
    fd_central_ = false;
    qgsCredit_[0] = qgsCredit_[1] = 0.0;
    qgsCreditSet_[0] = qgsCreditSet_[1] = false;
    clsArmCredit_[0] = clsArmCredit_[1] = 0.0;
    clsArmSet_[0] = clsArmSet_[1] = false;
    newtonRate_ = 0.5;
    trustRatio_ = 1.0;
    hops_ = hopWins_ = qbhHops_ = qbhWins_ = 0;

    newPopulation();
    const int b = (int)(std::min_element(FX_.begin(), FX_.end()) - FX_.begin());
    cur_x_ = X_[b];
    cur_f_ = FX_[b];
    resetLocalEngines();
    printBest();
}

void QHOP::runPolishEpoch() {
    // Final precision phase: L-BFGS with central differences, then coordinate search
    // with dyadic steps and no step restarts (steps go down to the spacing of doubles).
    const long long e0 = calls();
    const bool rs = cls_random_shrink_, hp = hop_, qg = qgs_;
    if (budgetLeft()) { const double b0 = cur_f_; runQN(slice_); debugLine("PQN", b0); printBest(); }
    cls_random_shrink_ = false; hop_ = false; qgs_ = false;
    if (budgetLeft()) {
        const double b0 = cur_f_;
        const bool useMts = (cls_impl_ == "mtsq") || (cls_impl_ == "auto" && autoMts()) ||
                            (cls_impl_ == "both" && clsArmSet_[1] && clsArmCredit_[1] > clsArmCredit_[0]);
        if (useMts) runCLSmts(slice_); else runCLS(slice_);
        debugLine("PCLS", b0);
        printBest();
    }
    cls_random_shrink_ = rs; hop_ = hp; qgs_ = qg;
    if (calls() == e0 && budgetLeft()) {
        // Every step fell below the spacing of doubles and L-BFGS found no descent:
        // the dyadic steps start again from 1e-6 of the range (else no evaluation
        // would ever be spent and the run would not end).
        for (int d = 0; d < D_; ++d) cls_step_[d] = 1e-6 * range_[d];
        if ((int)mts_SR_.size() == D_) for (int d = 0; d < D_; ++d) mts_SR_[d] = 1e-6 * range_[d];
        qn_g_valid_ = false;
        if (++polish_idle_ > 3) runES(slice_);     // still nothing: the ES always evaluates
    }
}

void QHOP::one_iteration() {
    if (!prob_ || !budgetLeft()) return;

    if (!polishing_ && progressFraction() >= polish_at_) {
        polishing_ = true;
        fd_central_ = true;
        if (best_f_ < cur_f_ && !best_x_.empty()) { cur_x_ = best_x_; cur_f_ = best_f_; }
        qn_g_valid_ = false;
        debugLine("POLISH", cur_f_);
    }
    if (polishing_) {
        runPolishEpoch();
        updateStop(FX_);
        printBest();
        return;
    }

    if (de_in_pool_) {
        for (int k = 0; k < ls_per_epoch_ + 1 && budgetLeft(); ++k) { runLS(chooseEngine(), slice_); printBest(); }
    } else {
        const int half = ls_per_epoch_ / 2;
        for (int k = 0; k < ls_per_epoch_ - half && budgetLeft(); ++k) { runLS(chooseEngine(), slice_); printBest(); }
        // DE slot. Adaptive: it runs with probability max(de_floor, credit_DE / best local
        // credit); a skipped slot goes to a local engine instead.
        bool runDe = true;
        if (de_adaptive_ && credit_set_[kDE]) {
            double bestLs = 0.0;
            for (int k : engines_on_) bestLs = std::max(bestLs, credit_[k]);
            const double p = (bestLs > 0.0) ? std::min(1.0, std::max(std::max(0.0, de_floor_), credit_[kDE] / bestLs)) : 1.0;
            runDe = std::uniform_real_distribution<double>(0.0, 1.0)(rng_) < p;
        }
        if (budgetLeft()) {
            if (runDe) {
                const double b0 = cur_f_;
                const long long s0 = calls();
                runDE(slice_);
                creditEngine(kDE, b0, cur_f_, calls() - s0);
                debugLine("DE", b0);
            } else {
                runLS(chooseEngine(), slice_);
            }
            printBest();
        }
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

void QHOP::end() {
    if (const char* dump = std::getenv("QHOP_DUMPX")) {
        if (FILE* fp = std::fopen(dump, "w")) {
            for (double v : best_x_) std::fprintf(fp, "%.17g\n", v);
            std::fclose(fp);
        }
    }
    if (!end_local_refine_ || !prob_ || end_local_method_.empty() || best_x_.empty()) return;
    auto refinement = localSearch(end_local_method_, best_x_);
    if (refinement.second < best_f_) {
        best_f_ = refinement.second;
        best_x_ = refinement.first;
    }
    printBest();
}

} // namespace optimsolution
