#include "mlshaderl.h"
#include "init.h"
#include "eigen_sym.h"
#include "capped_problem.h"
#include "localsearch.h"

#include <numeric>
#include <cctype>

namespace optimsolution {

namespace {
const double kPi = 3.14159265358979323846;
}

void mLSHADE_RL::configure(const MethodConfig& mc)
{
    pop_cfg_ = mc.getInt("population", pop_cfg_);
    if (pop_cfg_ <= 3) pop_cfg_ = -1;
    if (pop_cfg_ > 0) Optimizer::setPopulation(pop_cfg_);

    pop_min_  = std::max(4, mc.getInt("np_min", pop_min_));
    H_        = std::max(1, mc.getInt("H", H_));
    p_best_   = mc.getDbl("p_best", p_best_);
    if (!(p_best_ > 0.0) || p_best_ > 1.0) p_best_ = 0.11;
    arc_rate_ = std::max(0.0, mc.getDbl("arc_rate", arc_rate_));
    mu_init_  = mc.getDbl("mu_init", mu_init_);
    freq_fixed_ = mc.getDbl("freq", freq_fixed_);
    LP_       = std::max(1, mc.getInt("lp", LP_));
    eps_sr_   = std::max(0.0, mc.getDbl("eps_sr", eps_sr_));
    pc_       = std::min(1.0, std::max(0.0, mc.getDbl("pc", pc_)));
    ps_       = std::min(1.0, std::max(0.0, mc.getDbl("ps", ps_)));
    pms_min_  = mc.getDbl("pms_min", pms_min_);
    pms_max_  = mc.getDbl("pms_max", pms_max_);
    restart_vol_ = mc.getDbl("restart_vol", restart_vol_);
    vol_mode_ = mc.getStr("vol", vol_mode_);
    ls_start_ = mc.getDbl("ls_start", ls_start_);
    pls_init_ = mc.getDbl("pls_init", pls_init_);
    pls_success_ = mc.getDbl("pls_success", pls_success_);
    pls_fail_ = mc.getDbl("pls_fail", pls_fail_);
    ls_budget_frac_ = std::max(0.0, mc.getDbl("ls_budget_frac", ls_budget_frac_));
    ls_method_ = mc.getStr("ls_method", ls_method_);
    for (auto& c : ls_method_) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    for (auto& c : vol_mode_)  c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
}

void mLSHADE_RL::init()
{
    if (!prob_) return;
    const int D = prob_->dimension();
    pop_init_ = (pop_cfg_ > 0) ? std::max(4, pop_cfg_) : std::max(4, 18 * D);
    if (pop_min_ > pop_init_) pop_min_ = pop_init_;
    Optimizer::setPopulation(pop_init_);

    Initializer initSampler;
    initSampler.configure(initopt_);
    X_ = initSampler.samplePopulation(*prob_, rng_, pop_init_);
    FX_.assign(X_.size(), std::numeric_limits<double>::infinity());
    count_.assign(X_.size(), 0);
    archive_.clear();

    best_x_.assign(D, 0.0);
    best_f_ = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < X_.size(); ++i) {
        if (prob_->calls() >= max_evals_) break;
        FX_[i] = eval(X_[i]);
    }
    updateBest();

    MF_.assign(H_, mu_init_);
    MCR_.assign(H_, mu_init_);
    Mfreq_.assign(H_, mu_init_);
    mem_idx_ = 0;
    PMS_[0] = PMS_[1] = PMS_[2] = 1.0 / 3.0;
    pls_ = pls_init_;
    gen_ = 0;
    ns1_.clear();
    ns2_.clear();

    // Maximum number of generations under the linear population size
    // reduction (as computed in the LSHADE-EpSin / cnEpSin code).
    {
        long long nf = pop_init_;
        int g = 0;
        int np = pop_init_;
        while (nf < max_evals_ && g < 100000000) {
            ++g;
            np = (int)std::lround(pop_init_ + (double)(pop_min_ - pop_init_) * (double)nf / (double)max_evals_);
            np = std::max(np, pop_min_);
            nf += np;
        }
        Gmax_ = std::max(1, g);
    }

    updateStop(FX_);
    printBest();
}

void mLSHADE_RL::updateBest()
{
    for (size_t i = 0; i < X_.size(); ++i)
        if (FX_[i] < best_f_) { best_f_ = FX_[i]; best_x_ = X_[i]; }
}

double mLSHADE_RL::sampleF(int rMem, int& config, double& freqUsed)
{
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    config = 0;
    freqUsed = std::numeric_limits<double>::quiet_NaN();
    const bool firstHalf = (double)prob_->calls() < 0.5 * (double)max_evals_;
    if (firstHalf) {
        // ensemble of the two sinusoidal schedules (Eq. 9-13)
        double p1 = 0.5;
        if (gen_ > LP_) {
            long long s1 = 0, f1 = 0, s2 = 0, f2 = 0;
            for (auto& q : ns1_) { s1 += q.first; f1 += q.second; }
            for (auto& q : ns2_) { s2 += q.first; f2 += q.second; }
            const double S1 = (s1 + f1 > 0 ? (double)s1 / (double)(s1 + f1) : 0.0) + eps_sr_;
            const double S2 = (s2 + f2 > 0 ? (double)s2 / (double)(s2 + f2) : 0.0) + eps_sr_;
            p1 = (S1 + S2 > 0.0) ? S1 / (S1 + S2) : 0.5;
        }
        const double G = (double)gen_, Gm = (double)Gmax_;
        if (U01(rng_) < p1) {
            config = 1;   // decreasing, fixed frequency
            return 0.5 * (std::sin(2.0 * kPi * freq_fixed_ * G + kPi) * (Gm - G) / Gm + 1.0);
        }
        config = 2;       // increasing, adaptive frequency
        std::cauchy_distribution<double> cf(Mfreq_[rMem], 0.1);
        double fr;
        int guard = 0;
        do { fr = cf(rng_); } while (fr <= 0.0 && ++guard < 1000);
        if (fr <= 0.0) fr = 1e-3;
        if (fr > 1.0) fr = 1.0;
        freqUsed = fr;
        return 0.5 * (std::sin(2.0 * kPi * fr * G + kPi) * G / Gm + 1.0);
    }
    std::cauchy_distribution<double> cauchy(MF_[rMem], 0.1);
    double F;
    int guard = 0;
    do { F = cauchy(rng_); } while (F <= 0.0 && ++guard < 1000);
    if (F <= 0.0) F = 1e-3;
    if (F > 1.0) F = 1.0;
    return F;
}

double mLSHADE_RL::sampleCR(int rMem)
{
    if (MCR_[rMem] < 0.0) return 0.0;     // terminal value of LSHADE
    std::normal_distribution<double> nd(MCR_[rMem], 0.1);
    return std::min(1.0, std::max(0.0, nd(rng_)));
}

void mLSHADE_RL::repairBounds(Vec& v, const Vec& parent) const
{
    // LSHADE rule: midpoint between the violated bound and the parent
    const auto& L = prob_->lb();
    const auto& U = prob_->ub();
    for (size_t j = 0; j < v.size(); ++j) {
        if (!std::isfinite(v[j])) v[j] = parent[j];
        if (v[j] < L[j]) v[j] = 0.5 * (L[j] + parent[j]);
        if (v[j] > U[j]) v[j] = 0.5 * (U[j] + parent[j]);
    }
}

double mLSHADE_RL::diversityVol() const
{
    // Eq. 26 in log space: Vol = sqrt(Vol_pop / Vol_bnd)
    const int D = prob_->dimension();
    const auto& L = prob_->lb();
    const auto& U = prob_->ub();
    double logBnd = 0.0;
    for (int j = 0; j < D; ++j) logBnd += std::log(std::max(U[j] - L[j], 1e-300));
    logBnd *= 0.5;
    double logPop;
    if (vol_mode_ == "product") {
        double s = 0.0;
        for (int j = 0; j < D; ++j) {
            double mn = X_[0][j], mx = X_[0][j];
            for (auto& x : X_) { mn = std::min(mn, x[j]); mx = std::max(mx, x[j]); }
            const double r = 0.5 * (mx - mn);
            if (r <= 0.0) return 0.0;
            s += std::log(r);
        }
        logPop = 0.5 * s;
    } else {
        double s = 0.0;
        for (int j = 0; j < D; ++j) {
            double mn = X_[0][j], mx = X_[0][j];
            for (auto& x : X_) { mn = std::min(mn, x[j]); mx = std::max(mx, x[j]); }
            s += 0.5 * (mx - mn);
        }
        if (s <= 0.0) return 0.0;
        logPop = 0.5 * std::log(s);
    }
    return std::exp(0.5 * (logPop - logBnd));
}

void mLSHADE_RL::restart()
{
    const int D = prob_->dimension();
    const int N = (int)X_.size();
    if (N < 2 || D < 1) return;
    bool any = false;
    for (int i = 0; i < N; ++i) if (count_[i] > 2 * D) { any = true; break; }
    if (!any) return;
    if (diversityVol() >= restart_vol_) return;

    std::uniform_real_distribution<double> U01(0.0, 1.0);
    std::uniform_real_distribution<double> Um11(-1.0, 1.0);
    const auto& L = prob_->lb();
    const auto& U = prob_->ub();
    for (int i = 0; i < N; ++i) {
        if (count_[i] <= 2 * D) continue;
        if (prob_->calls() >= max_evals_) return;
        Vec y = X_[i];
        if (U01(rng_) > 0.5 || D < 2) {
            // horizontal crossover (Eq. 27) with a random other individual
            int i2 = std::uniform_int_distribution<int>(0, N - 2)(rng_);
            if (i2 >= i) ++i2;
            for (int j = 0; j < D; ++j) {
                const double rd1 = U01(rng_);
                y[j] = rd1 * X_[i][j] + (1.0 - rd1) * X_[i2][j] + Um11(rng_) * (X_[i][j] - X_[i2][j]);
            }
        } else {
            // vertical crossover (Eq. 28) between two dimensions
            const int d1 = std::uniform_int_distribution<int>(0, D - 1)(rng_);
            int d2 = std::uniform_int_distribution<int>(0, D - 2)(rng_);
            if (d2 >= d1) ++d2;
            const double rd1 = U01(rng_);
            y[d1] = rd1 * X_[i][d1] + (1.0 - rd1) * X_[i][d2];
        }
        for (int j = 0; j < D; ++j) y[j] = std::min(U[j], std::max(L[j], y[j]));
        X_[i]  = y;
        FX_[i] = eval(y);
        count_[i] = 0;
    }
}

void mLSHADE_RL::localSearchPhase()
{
    if ((double)prob_->calls() < ls_start_ * (double)max_evals_) return;
    if (ls_method_.empty() || ls_method_ == "none" || ls_budget_frac_ <= 0.0) return;
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    if (!(U01(rng_) < pls_)) return;
    if (budgetLeft() <= 1) return;

    int ib = 0;
    for (int i = 1; i < (int)FX_.size(); ++i) if (FX_[i] < FX_[ib]) ib = i;
    const long long nls = std::max<long long>(1, (long long)std::ceil(ls_budget_frac_ * (double)max_evals_));
    const long long cap = std::min<long long>(max_evals_, prob_->calls() + nls);
    std::pair<Vec, double> res;
    {
        CappedProblem capped(prob_, cap);
        res = runLocalSearch(ls_method_, &capped, rng_, X_[ib], -1, cap);
    }
    if (!res.first.empty() && std::isfinite(res.second) && res.second < FX_[ib]) {
        X_[ib] = res.first;
        FX_[ib] = res.second;
        count_[ib] = 0;
        pls_ = pls_success_;
    } else {
        pls_ = pls_fail_;
    }
}

void mLSHADE_RL::one_iteration()
{
    if (!prob_ || X_.empty()) return;
    if (prob_->calls() >= max_evals_) return;

    const int D = prob_->dimension();
    const int N = (int)X_.size();
    ++gen_;

    std::uniform_real_distribution<double> U01(0.0, 1.0);
    std::uniform_int_distribution<int> Umem(0, H_ - 1);
    std::uniform_int_distribution<int> Udim(0, D - 1);

    std::vector<int> order(N);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return FX_[a] < FX_[b]; });
    const int pNum = std::min(N, std::max(2, (int)std::lround(p_best_ * N)));

    // ---- CMLwithEN: rotation from the Euclidean neighbourhood of the best
    const bool useCML = (U01(rng_) < pc_);
    std::vector<std::vector<double>> B;   // B[r][c]: column c = eigenvector c
    if (useCML) {
        const Vec& xb = X_[order[0]];
        std::vector<std::pair<double,int>> dist(N);
        for (int i = 0; i < N; ++i) {
            double s = 0.0;
            for (int j = 0; j < D; ++j) { const double d = X_[i][j] - xb[j]; s += d * d; }
            dist[i] = {s, i};
        }
        std::sort(dist.begin(), dist.end());
        const int m = std::min(N, std::max(2, (int)std::lround(ps_ * N)));
        Vec mean(D, 0.0);
        for (int k = 0; k < m; ++k) for (int j = 0; j < D; ++j) mean[j] += X_[dist[k].second][j];
        for (int j = 0; j < D; ++j) mean[j] /= m;
        std::vector<std::vector<double>> C(D, std::vector<double>(D, 0.0));
        for (int k = 0; k < m; ++k) {
            const Vec& x = X_[dist[k].second];
            for (int a = 0; a < D; ++a) {
                const double da = x[a] - mean[a];
                for (int b = a; b < D; ++b) C[a][b] += da * (x[b] - mean[b]);
            }
        }
        const double nrm = (m > 1) ? 1.0 / (m - 1) : 1.0;
        for (int a = 0; a < D; ++a)
            for (int b = a; b < D; ++b) { C[a][b] *= nrm; C[b][a] = C[a][b]; }
        std::vector<double> evals;
        symmetricEigen(C, B, evals);
    }
    auto rotT = [&](const Vec& x) {        // B^T x
        Vec y(D, 0.0);
        for (int c = 0; c < D; ++c) { double s = 0.0; for (int r = 0; r < D; ++r) s += B[r][c] * x[r]; y[c] = s; }
        return y;
    };
    auto rot = [&](const Vec& y) {         // B y
        Vec x(D, 0.0);
        for (int r = 0; r < D; ++r) { double s = 0.0; for (int c = 0; c < D; ++c) s += B[r][c] * y[c]; x[r] = s; }
        return x;
    };

    const double ratio = (double)prob_->calls() / (double)max_evals_;
    const double wF = (ratio <= 0.2) ? 0.7 : (ratio <= 0.4 ? 0.8 : 1.2);

    std::vector<Vec>    U(N);
    std::vector<double> FU(N, std::numeric_limits<double>::infinity());
    std::vector<double> Fv(N), CRv(N), freqv(N);
    std::vector<int>    cfg(N, 0), ms(N, 0);
    std::vector<char>   evaluated(N, 0);

    auto pickPop = [&](std::initializer_list<int> avoid) {
        int r;
        int guard = 0;
        do {
            r = std::uniform_int_distribution<int>(0, N - 1)(rng_);
            bool bad = false;
            for (int a : avoid) if (r == a) { bad = true; break; }
            if (!bad) return r;
        } while (++guard < 1000);
        return r;
    };

    for (int i = 0; i < N; ++i) {
        if (prob_->calls() >= max_evals_) break;
        const int rMem = Umem(rng_);
        int config; double fr;
        const double F  = sampleF(rMem, config, fr);
        const double CR = sampleCR(rMem);
        const double Fw = wF * F;
        Fv[i] = F; CRv[i] = CR; cfg[i] = config; freqv[i] = fr;

        const double r = U01(rng_);
        const int s = (r < PMS_[0]) ? 0 : (r < PMS_[0] + PMS_[1] ? 1 : 2);
        ms[i] = s;

        const Vec& x = X_[i];
        const int pb = order[std::uniform_int_distribution<int>(0, pNum - 1)(rng_)];
        Vec v(D);
        if (s == 0) {
            // MS1: current-to-pbest-weight/1 with archive
            const int r1 = pickPop({i, pb});
            const int NA = (int)archive_.size();
            int r2;
            int guard = 0;
            do { r2 = std::uniform_int_distribution<int>(0, N + NA - 1)(rng_); }
            while ((r2 == i || r2 == r1) && ++guard < 1000);
            const Vec& x2 = (r2 < N) ? X_[r2] : archive_[r2 - N];
            for (int j = 0; j < D; ++j)
                v[j] = x[j] + Fw * (X_[pb][j] - x[j]) + F * (X_[r1][j] - x2[j]);
        } else if (s == 1) {
            // MS2: current-to-pbest/1 without archive
            const int r1 = pickPop({i, pb});
            const int r3 = pickPop({i, pb, r1});
            for (int j = 0; j < D; ++j)
                v[j] = x[j] + F * (X_[pb][j] - x[j] + X_[r1][j] - X_[r3][j]);
        } else {
            // MS3: current-to-ordpbest-weight/1
            const int r1 = pickPop({i, pb});
            const int r2 = pickPop({i, pb, r1});
            int t[3] = {pb, r1, r2};
            std::sort(t, t + 3, [&](int a, int b) { return FX_[a] < FX_[b]; });
            for (int j = 0; j < D; ++j)
                v[j] = x[j] + Fw * (X_[t[0]][j] - x[j] + X_[t[1]][j] - X_[t[2]][j]);
        }
        repairBounds(v, x);

        Vec u(D);
        const int jr = Udim(rng_);
        if (useCML) {
            const Vec xr = rotT(x), vr = rotT(v);
            Vec ur(D);
            for (int j = 0; j < D; ++j) ur[j] = (U01(rng_) < CR || j == jr) ? vr[j] : xr[j];
            u = rot(ur);
            repairBounds(u, x);
        } else {
            for (int j = 0; j < D; ++j) u[j] = (U01(rng_) < CR || j == jr) ? v[j] : x[j];
        }
        U[i] = u;
        FU[i] = eval(u);
        evaluated[i] = 1;
    }

    // ---- selection, success history, archive, strategy rewards, counters
    std::vector<double> SF, SCR, SW, Sfreq, SWfreq;
    double impr[3] = {0, 0, 0}, base[3] = {0, 0, 0};
    int s1 = 0, f1 = 0, s2 = 0, f2 = 0;
    const size_t arcMax = (size_t)std::lround(arc_rate_ * N);
    for (int i = 0; i < N; ++i) {
        if (!evaluated[i]) continue;
        const double fo = FX_[i], fn = FU[i];
        impr[ms[i]] += std::max(0.0, fo - fn);
        base[ms[i]] += std::fabs(fo);
        if (fn < fo) {
            if (arcMax > 0) {
                if (archive_.size() < arcMax) archive_.push_back(X_[i]);
                else archive_[std::uniform_int_distribution<size_t>(0, archive_.size() - 1)(rng_)] = X_[i];
            }
            SF.push_back(Fv[i]); SCR.push_back(CRv[i]); SW.push_back(fo - fn);
            if (cfg[i] == 2) { Sfreq.push_back(freqv[i]); SWfreq.push_back(fo - fn); }
            if (cfg[i] == 1) ++s1; else if (cfg[i] == 2) ++s2;
        } else {
            if (cfg[i] == 1) ++f1; else if (cfg[i] == 2) ++f2;
        }
        if (fn > fo) ++count_[i]; else count_[i] = 0;
        if (fn <= fo) { X_[i] = U[i]; FX_[i] = fn; }
    }
    ns1_.push_back({s1, f1}); ns2_.push_back({s2, f2});
    while ((int)ns1_.size() > LP_) ns1_.pop_front();
    while ((int)ns2_.size() > LP_) ns2_.pop_front();

    // ---- memory update (weighted Lehmer mean, Eq. 25)
    auto lehmer = [](const std::vector<double>& S, const std::vector<double>& W) {
        double sw = 0.0; for (double w : W) sw += w;
        double num = 0.0, den = 0.0;
        for (size_t k = 0; k < S.size(); ++k) { const double w = W[k] / sw; num += w * S[k] * S[k]; den += w * S[k]; }
        return den > 0.0 ? num / den : 0.0;
    };
    if (!SF.empty()) {
        MF_[mem_idx_] = lehmer(SF, SW);
        const double maxCR = *std::max_element(SCR.begin(), SCR.end());
        if (MCR_[mem_idx_] < 0.0 || maxCR <= 0.0) MCR_[mem_idx_] = -1.0;
        else MCR_[mem_idx_] = lehmer(SCR, SW);
        if (!Sfreq.empty()) Mfreq_[mem_idx_] = lehmer(Sfreq, SWfreq);
        mem_idx_ = (mem_idx_ + 1) % H_;
    }

    // ---- strategy probabilities (Eq. 22)
    double I[3], sumI = 0.0;
    for (int k = 0; k < 3; ++k) { I[k] = (base[k] > 0.0) ? impr[k] / base[k] : 0.0; sumI += I[k]; }
    if (sumI > 0.0) {
        double s = 0.0;
        for (int k = 0; k < 3; ++k) { PMS_[k] = std::max(pms_min_, std::min(pms_max_, I[k] / sumI)); s += PMS_[k]; }
        for (int k = 0; k < 3; ++k) PMS_[k] /= s;
    }

    updateBest();

    // ---- restart (Alg. 3-4)
    restart();

    // ---- linear population size reduction (Eq. 7) and archive size
    {
        const int Nnew = std::max(pop_min_, (int)std::lround(pop_init_ + (double)(pop_min_ - pop_init_) *
                                     (double)prob_->calls() / (double)max_evals_));
        if (Nnew < (int)X_.size()) {
            std::vector<int> idx(X_.size());
            std::iota(idx.begin(), idx.end(), 0);
            std::sort(idx.begin(), idx.end(), [&](int a, int b) { return FX_[a] < FX_[b]; });
            std::vector<Vec> nx; std::vector<double> nf; std::vector<int> nc;
            for (int k = 0; k < Nnew; ++k) { nx.push_back(X_[idx[k]]); nf.push_back(FX_[idx[k]]); nc.push_back(count_[idx[k]]); }
            X_.swap(nx); FX_.swap(nf); count_.swap(nc);
        }
        const size_t am = (size_t)std::lround(arc_rate_ * X_.size());
        while (archive_.size() > am)
            archive_.erase(archive_.begin() + (long)std::uniform_int_distribution<size_t>(0, archive_.size() - 1)(rng_));
    }

    // ---- local search (Alg. 5)
    localSearchPhase();

    updateBest();
    updateStop(FX_);
    printBest();
}

void mLSHADE_RL::end()
{
    if (!prob_) return;
    if (end_local_refine_ && !end_local_method_.empty() && !best_x_.empty()) {
        auto res = localSearch(end_local_method_, best_x_);
        if (!res.first.empty() && std::isfinite(res.second) && res.second < best_f_) {
            best_x_ = std::move(res.first);
            best_f_ = res.second;
        }
        printBest();
    }
    updateStop(FX_);
}

} // namespace optimsolution
