#include "ea4eig.h"
#include "init.h"
#include "options.h"
#include "eigen_sym.h"

#include <numeric>
#include <cctype>
#include <cmath>

namespace optimsolution {

static constexpr double EA4EIG_PI = 3.14159265358979323846;

// ─────────────────────────────────────────────────────────────────────────────
// FIX (omission): the eigen crossover — the defining component of EA4Eig
// ("Evolutionary Algorithms with EIGen crossover", Bujok & Kolenovsky 2022) —
// was entirely missing from this port. The knobs peig_ (probability of eigen
// crossover) and CBps_ (portion of best individuals whose covariance defines
// the eigen basis, as in CoBiDE) were read in configure() but never used, and
// B_ / ceig_ stayed at their init() identity/false values forever, so the
// method silently degenerated into a plain binomial-crossover ensemble.
// The helpers below implement it: a cyclic Jacobi eigendecomposition of the
// covariance matrix of the best ⌈CBps_·N⌉ individuals provides the basis B;
// with probability peig_ the binomial crossover is performed in that basis
// (y' = Bᵀy) and the trial is rotated back (y = B y').
// ─────────────────────────────────────────────────────────────────────────────

// Cyclic Jacobi for symmetric A (row-major D×D). Eigenvectors returned as the
// COLUMNS of V. Returns false if it fails to converge.
static bool ea4eigJacobi(std::vector<double> A, int D, std::vector<double>& V,
                         int maxSweeps = 32)
{
    V.assign((size_t)D * D, 0.0);
    for (int i = 0; i < D; ++i) V[(size_t)i * D + i] = 1.0;
    if (D <= 1) return true;

    for (int sweep = 0; sweep < maxSweeps; ++sweep) {
        double off = 0.0;
        for (int p = 0; p < D; ++p)
            for (int q = p + 1; q < D; ++q)
                off += A[(size_t)p * D + q] * A[(size_t)p * D + q];
        if (off < 1e-20) return true;

        for (int p = 0; p < D - 1; ++p) {
            for (int q = p + 1; q < D; ++q) {
                const double apq = A[(size_t)p * D + q];
                if (std::fabs(apq) < 1e-18) continue;
                const double app = A[(size_t)p * D + p];
                const double aqq = A[(size_t)q * D + q];
                const double theta = 0.5 * (aqq - app) / apq;
                double t = 1.0 / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                if (theta < 0.0) t = -t;
                const double cth = 1.0 / std::sqrt(t * t + 1.0);
                const double sth = t * cth;

                for (int k = 0; k < D; ++k) {
                    const double akp = A[(size_t)k * D + p];
                    const double akq = A[(size_t)k * D + q];
                    A[(size_t)k * D + p] = cth * akp - sth * akq;
                    A[(size_t)k * D + q] = sth * akp + cth * akq;
                }
                for (int k = 0; k < D; ++k) {
                    const double apk = A[(size_t)p * D + k];
                    const double aqk = A[(size_t)q * D + k];
                    A[(size_t)p * D + k] = cth * apk - sth * aqk;
                    A[(size_t)q * D + k] = sth * apk + cth * aqk;
                }
                for (int k = 0; k < D; ++k) {
                    const double vkp = V[(size_t)k * D + p];
                    const double vkq = V[(size_t)k * D + q];
                    V[(size_t)k * D + p] = cth * vkp - sth * vkq;
                    V[(size_t)k * D + q] = sth * vkp + cth * vkq;
                }
            }
        }
    }
    return false;
}

// Builds the eigen basis (columns of B) from the covariance of the best
// ⌈ps·N⌉ individuals (CoBiDE-style covariance matrix learning).
static bool ea4eigBuildBasis(const std::vector<std::vector<double>>& X,
                             const std::vector<double>& FX,
                             double ps, int D,
                             std::vector<double>& B)
{
    const int N = (int)X.size();
    // Guard: the O(D³) Jacobi is meant for benchmark-scale dimensions.
    if (N < 3 || D < 2 || D > 100) return false;

    std::vector<int> order(N);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return FX[a] < FX[b]; });

    int k = std::max(2, (int)std::llround(ps * N));
    if (k > N) k = N;

    std::vector<double> mean(D, 0.0);
    for (int i = 0; i < k; ++i)
        for (int j = 0; j < D; ++j)
            mean[j] += X[order[i]][j] / (double)k;

    std::vector<double> C((size_t)D * D, 0.0);
    for (int i = 0; i < k; ++i) {
        const auto& x = X[order[i]];
        for (int a = 0; a < D; ++a) {
            const double da = x[a] - mean[a];
            for (int b = a; b < D; ++b) {
                C[(size_t)a * D + b] += da * (x[b] - mean[b]) / (double)(k - 1);
            }
        }
    }
    for (int a = 0; a < D; ++a)
        for (int b = 0; b < a; ++b)
            C[(size_t)a * D + b] = C[(size_t)b * D + a];

    for (double v : C) if (!std::isfinite(v)) return false;
    return ea4eigJacobi(C, D, B);
}

// Binomial crossover performed in the eigen coordinate system:
// x' = Bᵀx, v' = Bᵀv, binomial(x', v') → y', y = B y'.
template <typename RandU, typename RandInt>
static std::vector<double> ea4eigEigenCrossover(
        const std::vector<double>& x, const std::vector<double>& v,
        double CR, const std::vector<double>& B, int D,
        RandU&& randU, RandInt&& randInt)
{
    std::vector<double> xp(D, 0.0), vp(D, 0.0), yp(D, 0.0), y(D, 0.0);
    for (int r = 0; r < D; ++r) {
        double sx = 0.0, sv = 0.0;
        for (int j = 0; j < D; ++j) {
            const double brj = B[(size_t)j * D + r]; // column r of B
            sx += brj * x[j];
            sv += brj * v[j];
        }
        xp[r] = sx; vp[r] = sv;
    }
    const int jrand = randInt(0, D - 1);
    for (int r = 0; r < D; ++r)
        yp[r] = (randU() < CR || r == jrand) ? vp[r] : xp[r];
    for (int j = 0; j < D; ++j) {
        double s = 0.0;
        for (int r = 0; r < D; ++r)
            s += B[(size_t)j * D + r] * yp[r];
        y[j] = s;
    }
    return y;
}

void EA4Eig::configure(const MethodConfig& mc)
{
    // population
    int p = mc.getInt("population", pop_init_);
    if (p > 3) {
        pop_init_ = p;
        Optimizer::setPopulation(pop_init_);
    }
    pop_min_ = mc.getInt("np_min", pop_min_);
    if (pop_min_ < 4) pop_min_ = 4;

    // cobide / jSO eigen controls
    CBps_ = mc.getDbl("cb_ps", CBps_);
    if (CBps_ <= 0.0 || CBps_ >= 1.0) CBps_ = 0.5;

    peig_ = mc.getDbl("peig", peig_);
    if (peig_ < 0.0) peig_ = 0.0;
    if (peig_ > 1.0) peig_ = 0.4;

    // in–run local search
    local_method_ = mc.getStr("local_method", local_method_);
    for (auto& c : local_method_)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    double lr = mc.getDbl("local_rate", local_rate_);
    if (lr < 0.0) lr = 0.0;
    if (lr > 1.0) lr = 1.0;
    local_rate_ = lr;

    // Final local refinement (if not present in the block, the global value is kept)
    end_local_refine_ = mc.getBool("end_local_refine", end_local_refine_);
    end_local_method_ = mc.getStr("end_local_method", end_local_method_);
}

void EA4Eig::init()
{
    if (!prob_) return ;
    const int D = prob_->dimension();

    Optimizer::setPopulation(pop_init_);

    Initializer initSampler;
    initSampler.configure(initopt_);

    X_.clear();
    FX_.clear();
    X_ = initSampler.samplePopulation(*prob_, rng_, pop_init_);

    N_ = static_cast<int>(X_.size());
    if (N_ < 4) return;

    FX_.assign(N_, std::numeric_limits<double>::infinity());
    best_x_.assign(D, 0.0);
    best_f_ = std::numeric_limits<double>::infinity();

    for (int i = 0; i < N_; ++i) {
        FX_[i] = eval(X_[i]);
        if (FX_[i] < best_f_) {
            best_f_ = FX_[i];
            best_x_ = X_[i];
        }
        if (prob_->calls() >= max_evals_) break;
    }

    N_init_run_ = N_;

    if (pop_min_ <= 0) pop_min_ = 10;
    pop_min_ = std::max(pop_min_, 10);

    // roulette
    h_      = 4;
    n0_     = 2;
    delta_  = 1.0 / (5.0 * h_);
    ni_.assign(h_, static_cast<double>(n0_));
    cni_.assign(h_, 0.0);
    success_.assign(h_, 0);
    nrst_ = 0;

    // IDE schedule
    g_    = 0;
    gmax_ = std::max(1, (int)std::round((double)max_evals_ / std::max(N_, 1)));
    T_    = gmax_ / 10.0;
    GT_   = gmax_ / 2;
    gt_   = GT_;
    Tcurr_= 0;
    SRT_  = 0.0;

    // cobide parameters per individual
    CBF_.assign(N_, 0.0);
    CBCR_.assign(N_, 0.0);
    for (int i = 0; i < N_; ++i) {
        double F;
        if (randU() < 0.5)
            F = cauchy(0.65, 0.1);
        else
            F = cauchy(1.0, 0.1);
        while (F < 0.0) {
            if (randU() < 0.5)
                F = cauchy(0.65, 0.1);
            else
                F = cauchy(1.0, 0.1);
        }
        if (F > 1.0) F = 1.0;
        CBF_[i] = F;

        double CR;
        if (randU() < 0.5)
            CR = cauchy(0.1, 0.1);
        else
            CR = cauchy(0.95, 0.1);
        if (CR > 1.0) CR = 1.0;
        if (CR < 0.0) CR = 0.0;
        CBCR_[i] = CR;
    }

    // CMA-ES strategy (Hansen's purecmaes, as used by the EA4eig reference
    // code): full covariance matrix C = B diag(D^2) B^T, sigma = range/2.
    const auto& L = prob_->lb();
    const auto& U = prob_->ub();
    double range0 = (D > 0) ? (U[0] - L[0]) : 1.0;
    if (!std::isfinite(range0) || range0 <= 0.0) range0 = 1.0;
    sigma_ = range0 / 2.0;
    myeps_ = 1e-6;

    mu_ = 0;                       // forces setupCMAParams() below
    setupCMAParams(N_, D);
    resetCMAState(D);

    oldPop_.clear();
    oldPop_.resize(N_);
    for (int i = 0; i < N_; ++i)
        oldPop_[i] = X_[i];

    // jSO memory / archive
    Asize_max_ = (int)std::round(N_ * 1.4);
    if (Asize_max_ < 0) Asize_max_ = 0;
    Asize_     = 0;
    A_.clear();
    H_jso_ = 5;
    MF_.assign(H_jso_, 0.3);
    MCR_.assign(H_jso_, 0.8);
    MF_.back()  = 0.9;
    MCR_.back() = 0.9;
    k_mem_ = 0;
    pmax_  = 0.25;
    pmin_  = 0.05;

    updateStop(FX_);
    printBest();
}

void EA4Eig::ensureBounds(Vec& x)
{
    const auto& L = prob_->lb();
    const auto& U = prob_->ub();
    const int D   = (int)x.size();
    for (int j = 0; j < D; ++j) {
        if (!std::isfinite(x[j]))
            x[j] = 0.5 * (L[j] + U[j]);
        // mirror (zrcad)
        while (x[j] < L[j] || x[j] > U[j]) {
            if (x[j] > U[j])
                x[j] = 2.0 * U[j] - x[j];
            else if (x[j] < L[j])
                x[j] = 2.0 * L[j] - x[j];
        }
    }
}

int EA4Eig::randInt(int lo, int hi)
{
    std::uniform_int_distribution<int> dist(lo, hi);
    return dist(rng_);
}

double EA4Eig::randU()
{
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    return dist(rng_);
}

double EA4Eig::randN01()
{
    std::normal_distribution<double> dist(0.0, 1.0);
    return dist(rng_);
}

double EA4Eig::cauchy(double loc, double scale)
{
    std::cauchy_distribution<double> dist(loc, scale);
    return dist(rng_);
}

void EA4Eig::sampleDistinct(int N, int k, std::vector<int>& out)
{
    out.clear();
    out.reserve(k);
    if (N <= 0 || k <= 0) return;
    if (k >= N) {
        out.resize(N);
        std::iota(out.begin(), out.end(), 0);
        return;
    }
    std::vector<int> idx(N);
    std::iota(idx.begin(), idx.end(), 0);
    for (int i = 0; i < k; ++i) {
        std::uniform_int_distribution<int> dist(i, N - 1);
        int r = dist(rng_);
        std::swap(idx[i], idx[r]);
        out.push_back(idx[i]);
    }
}

void EA4Eig::sampleDistinctExcluding(int N, int k,
                                     const std::vector<int>& exclude,
                                     std::vector<int>& out)
{
    out.clear();
    out.reserve(k);
    if (N <= 0 || k <= 0) return;
    std::vector<int> candidates;
    candidates.reserve(N);
    for (int i = 0; i < N; ++i) {
        if (std::find(exclude.begin(), exclude.end(), i) == exclude.end())
            candidates.push_back(i);
    }

    if (candidates.empty()) {
        out.clear();
        return;
    }

    if ((int)candidates.size() <= k) {
        out = candidates;
        return;
    }
    for (int i = 0; i < k; ++i) {
        std::uniform_int_distribution<int> dist(i, (int)candidates.size() - 1);
        int r = dist(rng_);
        std::swap(candidates[i], candidates[r]);
        out.push_back(candidates[i]);
    }
}

std::pair<int,double> EA4Eig::rouletteSelect() const
{
    const int h = h_;
    if (h <= 0) return {0, 0.0};

    double sumni = 0.0;
    for (int i = 0; i < h; ++i) sumni += ni_[i];

    auto* self = const_cast<EA4Eig*>(this);

    if (sumni <= 0.0) {
        std::uniform_int_distribution<int> dist(0, h - 1);
        int idx = dist(self->rng_);
        double p = 1.0 / h;
        return {idx, p};
    }

    std::vector<double> p(h);
    double pmin = 1.0;
    for (int i = 0; i < h; ++i) {
        p[i] = ni_[i] / sumni;
        if (p[i] < pmin) pmin = p[i];
    }

    std::uniform_real_distribution<double> dist(0.0, 1.0);
    double r = dist(self->rng_);
    double acc = 0.0;
    for (int i = 0; i < h; ++i) {
        acc += p[i];
        if (r <= acc) return {i, pmin};
    }
    return {h - 1, pmin};
}

void EA4Eig::sortByFitness()
{
    const int N = N_;
    std::vector<int> idx(N);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(),
              [&](int a, int b) { return FX_[a] < FX_[b]; });
    std::vector<Vec> newX(N);
    std::vector<double> newF(N);
    for (int i = 0; i < N; ++i) {
        newX[i] = std::move(X_[idx[i]]);
        newF[i] = FX_[idx[i]];
    }
    X_.swap(newX);
    FX_.swap(newF);
}

void EA4Eig::shrinkPopulation(int newN)
{
    if (newN >= N_) return;
    if (newN < pop_min_) newN = pop_min_;
    if (newN >= N_) return;
    sortByFitness();
    X_.resize(newN);
    FX_.resize(newN);
    N_ = newN;
}

void EA4Eig::addToArchive(const Vec& x)
{
    if (Asize_max_ <= 0) return;
    if (Asize_ < Asize_max_) {
        A_.push_back(x);
        ++Asize_;
    } else if (!A_.empty()) {
        int idx = randInt(0, Asize_ - 1);
        A_[idx] = x;
    }
}

// ---------------- cobide ----------------
void EA4Eig::stepCobide()
{
    if (!prob_) return;
    const int D = prob_->dimension();
    const int N = N_;
    if (N < 4) return;

    // FIX (omission): CoBiDE-style eigen basis from the covariance of the
    // best ⌈CBps_·N⌉ individuals; ceig_ flags whether the basis is usable.
    ceig_ = (peig_ > 0.0) && ea4eigBuildBasis(X_, FX_, CBps_, D, B_);

    std::vector<Vec> Q(N, Vec(D));
    std::vector<double> QF(N, std::numeric_limits<double>::infinity());

    for (int i = 0; i < N; ++i) {
        std::vector<int> idx;
        sampleDistinctExcluding(N, 3, {i}, idx);
        if ((int)idx.size() < 3) continue;

        int r1 = idx[0], r2 = idx[1], r3 = idx[2];

        const Vec& x1 = X_[r1];
        const Vec& x2 = X_[r2];
        const Vec& x3 = X_[r3];

        double F = CBF_[i];
        Vec v(D);
        for (int j = 0; j < D; ++j)
            v[j] = x1[j] + F * (x2[j] - x3[j]);
        ensureBounds(v);

        Vec y;
        double CR = CBCR_[i];
        // FIX (omission): with probability peig_ the crossover is performed in
        // the eigen coordinate system (this is the "Eig" of EA4Eig).
        if (ceig_ && randU() < peig_) {
            y = ea4eigEigenCrossover(X_[i], v, CR, B_, D,
                                     [&]{ return randU(); },
                                     [&](int lo, int hi){ return randInt(lo, hi); });
        } else {
            y = X_[i];
            int jrand = randInt(0, D - 1);
            for (int j = 0; j < D; ++j) {
                if (randU() < CR || j == jrand)
                    y[j] = v[j];
            }
        }
        ensureBounds(y);
        double fy = eval(y);

        Q[i]  = std::move(y);
        QF[i] = fy;
        if (prob_->calls() >= max_evals_) break;
    }

    for (int i = 0; i < N; ++i) {
        if (QF[i] <= FX_[i]) {
            // FIX (inconsistency): the roulette success counters must count
            // STRICT improvements only, as stepJSO and stepCMAES already do.
            // Counting ties (<=) inflated ni_[0] on plateaus and biased the
            // roulette toward CoBiDE without any actual progress.
            if (QF[i] < FX_[i]) {
                success_[0] += 1;
                ni_[0] += 1.0;
            }
            X_[i]  = Q[i];
            FX_[i] = QF[i];
            if (FX_[i] < best_f_) {
                best_f_ = FX_[i];
                best_x_ = X_[i];
            }
        } else {
            double F;
            if (randU() < 0.5)
                F = cauchy(0.65, 0.1);
            else
                F = cauchy(1.0, 0.1);
            while (F < 0.0) {
                if (randU() < 0.5)
                    F = cauchy(0.65, 0.1);
                else
                    F = cauchy(1.0, 0.1);
            }
            if (F > 1.0) F = 1.0;
            CBF_[i] = F;

            double CR;
            if (randU() < 0.5)
                CR = cauchy(0.1, 0.1);
            else
                CR = cauchy(0.95, 0.1);
            if (CR > 1.0) CR = 1.0;
            if (CR < 0.0) CR = 0.0;
            CBCR_[i] = CR;
        }
    }
}

// --------------- IDE -----------------
void EA4Eig::stepIDE()
{
    if (!prob_) return;
    const int D = prob_->dimension();
    const int N = N_;
    if (N < 4) return;

    ++g_;
    if (g_ > gmax_) g_ = gmax_;

    sortByFitness();
    std::vector<Vec> Q(N, Vec(D));
    std::vector<double> QF(N, std::numeric_limits<double>::infinity());

    double IDEps = 0.1 + 0.9 * std::pow(10.0, 5.0 * ((double)g_ / (double)gmax_ - 1.0));
    double SRT = (g_ < gt_) ? 0.0 : 0.1;

    for (int i = 0; i < N; ++i) {
        std::vector<int> idx;
        sampleDistinctExcluding(N, 4, {i}, idx);
        if ((int)idx.size() < 4) continue;
        int o  = idx[0];
        int r1 = idx[1];
        int r2 = idx[2];
        int r3 = idx[3];

        const Vec& xo = X_[o];

        const Vec* xr1ptr = nullptr;

        if (g_ <= gt_) {
            double probSup = 0.9 * IDEps;
            if (randU() < probSup) {
                int high_ind_S = std::max(2, (int)std::round(IDEps * N));
                if (high_ind_S > N) high_ind_S = N;
                std::uniform_int_distribution<int> dist(0, high_ind_S - 1);
                int pick = dist(rng_);
                xr1ptr = &X_[pick];
            } else {
                xr1ptr = &X_[r1];
            }
        } else {
            int high_ind_S = std::max(2, (int)std::round(IDEps * N));
            if (high_ind_S > N) high_ind_S = N;
            if (randU() < 0.5) {
                std::uniform_int_distribution<int> dist(0, high_ind_S - 1);
                int pick = dist(rng_);
                xr1ptr = &X_[pick];
            } else {
                xr1ptr = &X_[r1];
            }
        }

        const Vec& xr1 = *xr1ptr;
        const Vec& xr2 = X_[r2];
        const Vec& xr3 = X_[r3];

        double Fo = CBF_[i];
        Vec v(D);
        if (g_ > gt_ && randU() < 0.5) {
            for (int j = 0; j < D; ++j)
                v[j] = X_[i][j] + Fo * (xr1[j] - xo[j]) + Fo * (xr2[j] - xr3[j]);
        } else {
            for (int j = 0; j < D; ++j)
                v[j] = xo[j] + Fo * (xr1[j] - xo[j]) + Fo * (xr2[j] - xr3[j]);
        }
        ensureBounds(v);
        Q[i] = v;
    }

    // FIX (omission): the eigen crossover applies to the IDE member as well.
    // The basis is rebuilt here because the population was just re-sorted.
    ceig_ = (peig_ > 0.0) && ea4eigBuildBasis(X_, FX_, CBps_, D, B_);

    for (int i = 0; i < N; ++i) {
        const Vec& v = Q[i];
        double CR = CBCR_[i];
        Vec y;
        if (ceig_ && randU() < peig_) {
            y = ea4eigEigenCrossover(X_[i], v, CR, B_, D,
                                     [&]{ return randU(); },
                                     [&](int lo, int hi){ return randInt(lo, hi); });
        } else {
            y = X_[i];
            int jrand = randInt(0, D - 1);
            for (int j = 0; j < D; ++j) {
                if (randU() < CR || j == jrand)
                    y[j] = v[j];
            }
        }
        ensureBounds(y);
        Q[i] = y;
    }

    for (int i = 0; i < N; ++i) {
        double fy = eval(Q[i]);
        QF[i] = fy;
        if (prob_->calls() >= max_evals_) break;
    }

    std::vector<int> indsucc;
    int strict_ide = 0;
    for (int i = 0; i < N; ++i) {
        if (QF[i] <= FX_[i]) {
            indsucc.push_back(i);
            // FIX (inconsistency): roulette credit only for strict
            // improvements (same rule as stepJSO / stepCMAES); ties still
            // replace the parent but must not inflate ni_[1].
            if (QF[i] < FX_[i]) ++strict_ide;
        }
    }
    success_[1] += strict_ide;
    ni_[1]      += (double)strict_ide;

    double SR = (N > 0) ? ((double)indsucc.size() / (double)N) : 0.0;
    if (g_ < gt_) {
        if (SR <= SRT) ++Tcurr_;
        else Tcurr_ = 0;
        if (Tcurr_ >= T_) {
            gt_ = g_;
        }
    }

    for (int idx : indsucc) {
        X_[idx]  = Q[idx];
        FX_[idx] = QF[idx];
        if (FX_[idx] < best_f_) {
            best_f_ = FX_[idx];
            best_x_ = X_[idx];
        }
    }
    sortByFitness();
}

// --------------- CMA-ES (simple, with dynamic mu_) ---------------
// Strategy parameters of CMA-ES for lambda = N offspring and mu = floor(N/2)
// parents (default settings of Hansen's purecmaes). Recomputed whenever the
// population size changes, since EA4eig samples one offspring per member and
// forms the mean from the better half of the CURRENT population.
void EA4Eig::setupCMAParams(int N, int D)
{
    const int mu = std::max(1, N / 2);
    if (mu == mu_ && (int)weights_.size() == mu) return;
    mu_ = mu;
    weights_.assign(mu_, 0.0);
    double sw = 0.0;
    for (int i = 0; i < mu_; ++i) {
        weights_[i] = std::log(mu_ + 0.5) - std::log((double)(i + 1));
        sw += weights_[i];
    }
    if (sw <= 0.0) sw = 1.0;
    double sw2 = 0.0;
    for (double& w : weights_) { w /= sw; sw2 += w * w; }
    // FIX: mueff = (sum w)^2 / sum w^2 with NORMALISED weights, i.e. 1/sum w^2.
    // The port used the UNnormalised sum in the numerator, which inflated
    // mueff (and thereby cs, cc, cmu and damps) by a large factor.
    mueff_ = 1.0 / sw2;

    const double Dd = (double)D;
    cc_ = (4.0 + mueff_ / Dd) / (Dd + 4.0 + 2.0 * mueff_ / Dd);
    cs_ = (mueff_ + 2.0) / (Dd + mueff_ + 5.0);
    c1_ = 2.0 / (std::pow(Dd + 1.3, 2.0) + mueff_);
    cmu_ = std::min(1.0 - c1_,
                    2.0 * (mueff_ - 2.0 + 1.0 / mueff_) /
                        (std::pow(Dd + 2.0, 2.0) + mueff_));
    damps_ = 1.0 + 2.0 *
        std::max(0.0, std::sqrt((mueff_ - 1.0) / (Dd + 1.0)) - 1.0) + cs_;
    chiN_ = std::sqrt(Dd) *
            (1.0 - 1.0 / (4.0 * Dd) + 1.0 / (21.0 * Dd * Dd));
}

void EA4Eig::resetCMAState(int D)
{
    pc_.assign(D, 0.0);
    ps_.assign(D, 0.0);
    B_.assign((size_t)D * D, 0.0);
    diagD_.assign(D, 1.0);
    C_.assign((size_t)D * D, 0.0);
    invsqrtC_.assign((size_t)D * D, 0.0);
    for (int i = 0; i < D; ++i) {
        B_[(size_t)i * D + i]        = 1.0;
        C_[(size_t)i * D + i]        = 1.0;
        invsqrtC_[(size_t)i * D + i] = 1.0;
    }
    eigeneval_ = (int)std::min<long long>(prob_ ? prob_->calls() : 0,
                                          std::numeric_limits<int>::max());
}

// C = B diag(D^2) B^T, invsqrtC = B diag(1/D) B^T (purecmaes). Returns false
// when the decomposition is not usable (non-finite or non-positive spectrum).
bool EA4Eig::decomposeC(int D)
{
    std::vector<std::vector<double>> A(D, std::vector<double>(D, 0.0)), V;
    std::vector<double> ev;
    for (int i = 0; i < D; ++i)
        for (int j = 0; j < D; ++j)
            A[i][j] = 0.5 * (C_[(size_t)i * D + j] + C_[(size_t)j * D + i]);
    symmetricEigen(A, V, ev);
    for (int i = 0; i < D; ++i)
        if (!std::isfinite(ev[i]) || ev[i] <= 0.0) return false;
    for (int i = 0; i < D; ++i) {
        diagD_[i] = std::sqrt(ev[i]);
        for (int k = 0; k < D; ++k) B_[(size_t)k * D + i] = V[k][i];
    }
    for (int a = 0; a < D; ++a)
        for (int b = 0; b < D; ++b) {
            double s = 0.0, c = 0.0;
            for (int i = 0; i < D; ++i) {
                const double bai = B_[(size_t)a * D + i], bbi = B_[(size_t)b * D + i];
                s += bai * bbi / diagD_[i];
                c += bai * bbi * ev[i];
            }
            invsqrtC_[(size_t)a * D + b] = s;
            C_[(size_t)a * D + b]        = c;      // exactly symmetric
        }
    return true;
}

// --------------- CMA-ES -----------------
// One generation of CMA-ES (Hansen & Ostermeier 2001; update equations of
// Hansen's purecmaes) inside EA4eig:
//   * the mean xold is the weighted mean of the better half of the current
//     population (as in the EA4eig reference code);
//   * N offspring y_k = xold + sigma * B (D .* z_k), z_k ~ N(0, I); a
//     coordinate outside the box is set to the midpoint between the bound and
//     the corresponding coordinate of the previous CMA-ES offspring;
//   * the best offspring replaces the worst member if it is better (and then
//     counts as a success of this component in the roulette);
//   * p_sigma, p_c, C and sigma are updated with the standard rules; B, D and
//     invsqrtC are refreshed every lambda/(c1+cmu)/D/10 evaluations.
// FIX: the previous port sampled with C = I and never adapted C, so the
// component was an isotropic (1, lambda)-ES with step-size control only.
void EA4Eig::stepCMAES()
{
    if (!prob_) return;
    const int D = prob_->dimension();
    const int N = N_;
    if (N < 4) return;

    setupCMAParams(N, D);
    if ((int)C_.size() != D * D) resetCMAState(D);
    if ((int)oldPop_.size() < N) {
        const size_t old = oldPop_.size();
        oldPop_.resize(N);
        for (size_t k = old; k < (size_t)N; ++k) oldPop_[k] = X_[k];
    }

    sortByFitness();
    const auto& L = prob_->lb();
    const auto& U = prob_->ub();

    Vec xold(D, 0.0);
    for (int i = 0; i < mu_ && i < N; ++i)
        for (int j = 0; j < D; ++j)
            xold[j] += X_[i][j] * weights_[i];

    std::vector<Vec> Pop(N, Vec(D));
    std::vector<double> PopFit(N, std::numeric_limits<double>::infinity());
    Vec z(D), bdz(D);
    for (int k = 0; k < N; ++k) {
        for (int j = 0; j < D; ++j) z[j] = diagD_[j] * randN01();
        for (int a = 0; a < D; ++a) {
            double s = 0.0;
            for (int i = 0; i < D; ++i) s += B_[(size_t)a * D + i] * z[i];
            bdz[a] = s;
        }
        Vec y(D);
        for (int j = 0; j < D; ++j) {
            y[j] = xold[j] + sigma_ * bdz[j];
            if (y[j] < L[j]) y[j] = 0.5 * (oldPop_[k][j] + L[j]);
            if (y[j] > U[j]) y[j] = 0.5 * (oldPop_[k][j] + U[j]);
        }
        ensureBounds(y);
        PopFit[k] = eval(y);
        Pop[k] = std::move(y);
        if (prob_->calls() >= max_evals_) break;
    }

    // Offspring not evaluated (budget exhausted mid-sampling) keep the
    // previous anchors and take no part in the update.
    int nEval = 0;
    for (int k = 0; k < N; ++k) {
        if (std::isfinite(PopFit[k])) ++nEval;
        else if (k < (int)oldPop_.size()) Pop[k] = oldPop_[k];
    }

    int bestIdx = 0;
    for (int k = 1; k < N; ++k)
        if (PopFit[k] < PopFit[bestIdx]) bestIdx = k;
    int worstIdx = 0;
    for (int k = 1; k < N; ++k)
        if (FX_[k] > FX_[worstIdx]) worstIdx = k;

    if (PopFit[bestIdx] < FX_[worstIdx]) {
        X_[worstIdx]  = Pop[bestIdx];
        FX_[worstIdx] = PopFit[bestIdx];
        success_[2] += 1;
        ni_[2]      += 1.0;
        if (PopFit[bestIdx] < best_f_) {
            best_f_ = PopFit[bestIdx];
            best_x_ = X_[worstIdx];
        }
    }

    oldPop_ = Pop;
    if (nEval < mu_) return;           // budget exhausted: no model update

    std::vector<int> idx(N);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(),
              [&](int a, int b) { return PopFit[a] < PopFit[b]; });

    const double sig = std::max(sigma_, 1e-300);
    Vec xnew(D, 0.0);
    for (int i = 0; i < mu_; ++i)
        for (int j = 0; j < D; ++j)
            xnew[j] += Pop[idx[i]][j] * weights_[i];

    Vec diff(D);                       // (xmean - xold) / sigma
    for (int j = 0; j < D; ++j) diff[j] = (xnew[j] - xold[j]) / sig;

    // ps = (1-cs) ps + sqrt(cs(2-cs)mueff) invsqrtC (xmean-xold)/sigma
    const double cps = std::sqrt(cs_ * (2.0 - cs_) * mueff_);
    for (int a = 0; a < D; ++a) {
        double s = 0.0;
        for (int b = 0; b < D; ++b) s += invsqrtC_[(size_t)a * D + b] * diff[b];
        ps_[a] = (1.0 - cs_) * ps_[a] + cps * s;
    }
    double ps_norm = 0.0;
    for (double v : ps_) ps_norm += v * v;
    ps_norm = std::sqrt(ps_norm);

    const double counteval = (double)prob_->calls();
    const double lambda    = (double)N;
    const double hsDen = std::sqrt(std::max(1e-300,
        1.0 - std::pow(1.0 - cs_, 2.0 * counteval / lambda)));
    const bool hsig = (ps_norm / hsDen / chiN_) < (1.4 + 2.0 / (D + 1.0));

    const double cpc = std::sqrt(cc_ * (2.0 - cc_) * mueff_);
    for (int j = 0; j < D; ++j)
        pc_[j] = (1.0 - cc_) * pc_[j] + (hsig ? cpc * diff[j] : 0.0);

    // C = (1-c1-cmu) C + c1 (pc pc' + (1-hsig) cc(2-cc) C) + cmu artmp W artmp'
    std::vector<Vec> art(mu_, Vec(D));
    for (int i = 0; i < mu_; ++i)
        for (int j = 0; j < D; ++j)
            art[i][j] = (Pop[idx[i]][j] - xold[j]) / sig;
    const double keep = 1.0 - c1_ - cmu_ +
                        (hsig ? 0.0 : c1_ * cc_ * (2.0 - cc_));
    for (int a = 0; a < D; ++a)
        for (int b = a; b < D; ++b) {
            double rmu = 0.0;
            for (int i = 0; i < mu_; ++i) rmu += weights_[i] * art[i][a] * art[i][b];
            const double v = keep * C_[(size_t)a * D + b] +
                             c1_ * pc_[a] * pc_[b] + cmu_ * rmu;
            C_[(size_t)a * D + b] = v;
            C_[(size_t)b * D + a] = v;
        }

    sigma_ *= std::exp((cs_ / damps_) * (ps_norm / chiN_ - 1.0));

    // B, D and invsqrtC from C (lazy update, purecmaes schedule).
    bool ok = std::isfinite(sigma_) && sigma_ > 1e-12 && sigma_ < 1e6;
    if (ok && counteval - eigeneval_ > lambda / (c1_ + cmu_) / D / 10.0) {
        eigeneval_ = (int)std::min<double>(counteval, std::numeric_limits<int>::max());
        ok = decomposeC(D);
    }
    for (int i = 0; ok && i < D * D; ++i) ok = std::isfinite(C_[i]);
    if (!ok) {
        // Numerical safeguard (not in purecmaes): restart the search
        // distribution of this component.
        sigma_ = (U[0] - L[0]) / 2.0;
        resetCMAState(D);
    }
}

// --------------- jSO -----------------
void EA4Eig::stepJSO()
{
    if (!prob_) return;
    const int D = prob_->dimension();
    const int N = N_;
    if (N < 4) return;

    const auto& L = prob_->lb();
    const auto& U = prob_->ub();
    const double maxFES = static_cast<double>(std::max<long long>(max_evals_, 1));

    auto trimArchive = [&](int max_size) {
        if (max_size < 0) max_size = 0;
        while ((int)A_.size() > max_size) {
            int idx = randInt(0, (int)A_.size() - 1);
            A_.erase(A_.begin() + idx);
        }
        Asize_ = (int)A_.size();
        Asize_max_ = max_size;
    };

    auto isInBounds = [&](const Vec& x) -> bool {
        if ((int)x.size() != D) return false;
        for (int j = 0; j < D; ++j) {
            if (!std::isfinite(x[j])) return false;
            if (x[j] < L[j] || x[j] > U[j]) return false;
        }
        return true;
    };

    auto clampInBounds = [&](Vec& x) {
        for (int j = 0; j < D; ++j) {
            if (!std::isfinite(x[j])) x[j] = 0.5 * (L[j] + U[j]);
            if (x[j] < L[j]) x[j] = L[j];
            if (x[j] > U[j]) x[j] = U[j];
        }
    };

    trimArchive((int)std::round(1.4 * N));

    // FIX (omission): the eigen crossover applies to the jSO member as well.
    ceig_ = (peig_ > 0.0) && ea4eigBuildBasis(X_, FX_, CBps_, D, B_);

    double nfes = static_cast<double>(prob_->calls());
    double fes_ratio = nfes / maxFES;
    if (fes_ratio < 0.0) fes_ratio = 0.0;
    if (fes_ratio > 1.0) fes_ratio = 1.0;

    double p = pmax_ - (pmax_ - pmin_) * fes_ratio;
    if (p < pmin_) p = pmin_;
    if (p > pmax_) p = pmax_;

    int p_best_size = (int)std::round(p * N);
    if (p_best_size < 2) p_best_size = 2;
    if (p_best_size > N) p_best_size = N;

    std::vector<int> idx_sorted(N);
    std::iota(idx_sorted.begin(), idx_sorted.end(), 0);
    std::sort(idx_sorted.begin(), idx_sorted.end(),
              [&](int a, int b) { return FX_[a] < FX_[b]; });

    std::vector<Vec>    newPop = X_;
    std::vector<double> newFit = FX_;

    std::vector<double> SF;
    std::vector<double> SCR;
    std::vector<double> dF;
    SF.reserve(N);
    SCR.reserve(N);
    dF.reserve(N);

    int strict_successes = 0;

    std::uniform_int_distribution<int> Ui_dim(0, D - 1);
    std::uniform_int_distribution<int> Ui_mem(0, H_jso_ - 1);

    auto samplePopIndex = [&](int avoid1, int avoid2, int avoid3) {
        int idx = 0;
        do {
            idx = randInt(0, N - 1);
        } while (idx == avoid1 || idx == avoid2 || idx == avoid3);
        return idx;
    };

    auto sampleR2 = [&](int avoid1, int avoid2, int avoid3, Vec& xr2) -> bool {
        const int total = N + (int)A_.size();
        if (total <= 0) return false;

        for (int tries = 0; tries < 128; ++tries) {
            int pick = randInt(0, total - 1);
            if (pick < N) {
                if (pick == avoid1 || pick == avoid2 || pick == avoid3) continue;
                xr2 = X_[pick];
                return true;
            }
            xr2 = A_[pick - N];
            return true;
        }

        int r2 = samplePopIndex(avoid1, avoid2, avoid3);
        xr2 = X_[r2];
        return true;
    };

    for (int i = 0; i < N; ++i) {
        if (prob_->calls() >= max_evals_) break;

        const int r_mem = Ui_mem(rng_);
        const double muF  = (H_jso_ > 0 && r_mem == H_jso_ - 1) ? 0.9 : MF_[r_mem];
        const double muCR = (H_jso_ > 0 && r_mem == H_jso_ - 1) ? 0.9 : MCR_[r_mem];

        double Fi = -1.0;
        do {
            Fi = cauchy(muF, 0.1);
        } while (Fi <= 0.0);
        if (Fi > 1.0) Fi = 1.0;

        double CRi = muCR + 0.1 * randN01();
        if (CRi < 0.0) CRi = 0.0;
        if (CRi > 1.0) CRi = 1.0;

        const double g_ratio = static_cast<double>(prob_->calls()) / maxFES;
        if (g_ratio < 0.25) {
            if (CRi < 0.7) CRi = 0.7;
        } else if (g_ratio < 0.5) {
            if (CRi < 0.6) CRi = 0.6;
        }
        if (g_ratio < 0.6 && Fi > 0.7) {
            Fi = 0.7;
        }

        double Fw;
        if (g_ratio < 0.2) {
            Fw = 0.7 * Fi;
        } else if (g_ratio < 0.4) {
            Fw = 0.8 * Fi;
        } else {
            Fw = 1.2 * Fi;
        }

        const Vec& xi = X_[i];

        Vec ui(D);
        bool feasible = false;
        for (int repeat = 0; repeat < 64 && !feasible; ++repeat) {
            int p_pick = randInt(0, p_best_size - 1);
            int p_idx = idx_sorted[p_pick];
            const Vec& xp = X_[p_idx];

            int r1 = samplePopIndex(i, p_idx, -1);
            const Vec& xr1 = X_[r1];

            Vec xr2;
            if (!sampleR2(i, p_idx, r1, xr2)) {
                break;
            }

            // FIX (omission): the donor is now built in full so that the
            // crossover can also be performed in the eigen coordinate system
            // (previously mutation and binomial crossover were fused in one
            // loop, which made the eigen variant impossible).
            Vec vi(D);
            for (int j = 0; j < D; ++j) {
                vi[j] = xi[j]
                      + Fw * (xp[j] - xi[j])
                      + Fi * (xr1[j] - xr2[j]);
            }

            if (ceig_ && randU() < peig_) {
                ui = ea4eigEigenCrossover(xi, vi, CRi, B_, D,
                                          [&]{ return randU(); },
                                          [&](int lo, int hi){ return randInt(lo, hi); });
            } else {
                int jrand = Ui_dim(rng_);
                for (int j = 0; j < D; ++j) {
                    if (randU() < CRi || j == jrand) {
                        ui[j] = vi[j];
                    } else {
                        ui[j] = xi[j];
                    }
                }
            }

            feasible = isInBounds(ui);
        }

        if (!feasible) {
            clampInBounds(ui);
        }

        const double f_old = FX_[i];
        const double f_new = eval(ui);
        const bool accepted = (f_new <= f_old);

        if (accepted) {
            newPop[i] = ui;
            newFit[i] = f_new;

            if (f_new < f_old) {
                ++strict_successes;
                A_.push_back(xi);
                SF.push_back(Fi);
                SCR.push_back(CRi);
                dF.push_back(f_old - f_new);
            }

            if (f_new < best_f_) {
                best_f_ = f_new;
                best_x_ = newPop[i];
            }
        }
    }

    X_.swap(newPop);
    FX_.swap(newFit);
    trimArchive((int)std::round(1.4 * (int)X_.size()));

    if (!SF.empty()) {
        double sum_dF = 0.0;
        for (double v : dF) sum_dF += v;
        if (sum_dF <= 0.0) sum_dF = 1.0;

        double sum_wF = 0.0;
        double sum_wF2 = 0.0;
        double sum_wCR = 0.0;
        double sum_w = 0.0;

        for (size_t k = 0; k < SF.size(); ++k) {
            const double wk = dF[k] / sum_dF;
            const double Fk = SF[k];
            const double CRk = SCR[k];
            sum_w += wk;
            sum_wF += wk * Fk;
            sum_wF2 += wk * Fk * Fk;
            sum_wCR += wk * CRk;
        }

        if (sum_w > 0.0 && sum_wF > 0.0 && H_jso_ > 1) {
            const double meanF_Lehmer = sum_wF2 / sum_wF;
            const double meanCR = sum_wCR / sum_w;

            MF_[k_mem_]  = 0.5 * (MF_[k_mem_]  + meanF_Lehmer);
            MCR_[k_mem_] = 0.5 * (MCR_[k_mem_] + meanCR);

            ++k_mem_;
            if (k_mem_ >= H_jso_ - 1) k_mem_ = 0;
        }
    }

    if (H_jso_ > 0) {
        MF_[H_jso_ - 1]  = 0.9;
        MCR_[H_jso_ - 1] = 0.9;
    }

    success_[3] += strict_successes;
    ni_[3]      += (double)strict_successes;
}

// --------------- main iteration ---------------
void EA4Eig::one_iteration()
{
    if (!prob_) return;
    if (prob_->calls() >= max_evals_) return;
    if (X_.empty()) return;

    int N = N_;

    // linear population size reduction
    double evals_now = (double)prob_->calls();
    double maxE      = (double)std::max<long long>(max_evals_, 1);
    int targetN = (int)std::round(pop_init_ -
                                  (pop_init_ - pop_min_) * (evals_now / maxE));
    if (targetN < pop_min_) targetN = pop_min_;
    if (targetN < N) {
        shrinkPopulation(targetN);
        N = N_;
    }

    // roulette-based heuristic selection
    auto sel = rouletteSelect();
    int    hh   = sel.first;
    double pmin = sel.second;

    if (pmin < delta_) {
        for (int i = 0; i < h_; ++i)
            cni_[i] += ni_[i] - (double)n0_;
        ni_.assign(h_, (double)n0_);
        ++nrst_;
    }

    switch (hh) {
        case 0: stepCobide(); break;
        case 1: stepIDE();    break;
        case 2: stepCMAES();  break;
        case 3:
        default: stepJSO();   break;
    }

    // optional in–run local search
    if (!local_method_.empty() && local_rate_ > 0.0) {
        for (int i = 0; i < N_ && prob_->calls() < max_evals_; ++i) {
            if (randU() < local_rate_) {
                auto res = localSearch(local_method_, X_[i]);
                if (!res.first.empty() && std::isfinite(res.second) &&
                    res.second < FX_[i]) {
                    X_[i]  = std::move(res.first);
                    FX_[i] = res.second;
                    if (res.second < best_f_) {
                        best_f_ = res.second;
                        best_x_ = X_[i];
                    }
                }
            }
        }
    }

    updateStop(FX_);
    printBest();
}

void EA4Eig::end()
{
    if (!prob_) return;

    if (end_local_refine_ && !end_local_method_.empty() && !best_x_.empty()) {
        auto res = localSearch(end_local_method_, best_x_);
        if (!res.first.empty() && std::isfinite(res.second) &&
            res.second < best_f_) {
            best_x_ = std::move(res.first);
            best_f_ = res.second;
        }

        if (!X_.empty()) {
            int worst = 0;
            double fw = FX_[0];
            for (int i = 1; i < (int)FX_.size(); ++i) {
                if (FX_[i] > fw) {
                    fw = FX_[i];
                    worst = i;
                }
            }
            X_[worst]  = best_x_;
            FX_[worst] = best_f_;
        }

        printBest();
    }

    updateStop(FX_);
}

} // namespace optimsolution
