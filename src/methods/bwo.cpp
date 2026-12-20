#include "bwo.h"
#include "nature_common.h"
#include "init.h"
#include <limits>
#include <numeric>

namespace optimsolution {

void BWO::configure(const MethodConfig& mc)
{
    const int p = mc.getInt("population", 0);
    N_ = (p >= 3) ? p : 50;                               // BWO main.m: Npop = 50
    setPopulation(N_);
    fdb_ = nature::lower(mc.getStr("variant", "code")) == "fdb";
    fdb_case_ = mc.getInt("fdb_case", 1);                 // BWOFdb main.m: fdbCase = 1
    if (fdb_case_ < 0 || fdb_case_ > 3) fdb_case_ = 1;
    local_method_ = nature::lower(mc.getStr("local_method", ""));
    if (local_method_ == "none") local_method_.clear();
    local_rate_ = std::min(1.0, std::max(0.0, mc.getDbl("local_rate", 0.0)));
}

void BWO::init()
{
    if (!prob_) return;
    const int D = prob_->dimension();
    setPopulation(N_);
    Initializer ini; ini.configure(initopt_);
    X_ = ini.samplePopulation(*prob_, rng_, N_);
    F_.assign(N_, std::numeric_limits<double>::infinity());
    best_f_ = std::numeric_limits<double>::infinity();
    best_x_.assign(D, 0.0);
    for (int i = 0; i < N_ && prob_->calls() < max_evals_; ++i) {
        nature::clip(X_[i], *prob_);
        F_[i] = nature::finiteOr(prob_->evaluate(X_[i]));
        if (F_[i] < best_f_) { best_f_ = F_[i]; best_x_ = X_[i]; }
    }
    xbest_ = best_x_; fbest_ = best_f_;
    T_ = 1;
    Tmax_ = std::max(1.0, (double)(max_evals_ - N_) / (1.1 * N_));
    printBest();
}

// rouletteFitnessDistanceBalance.m (Pacaci): score = normalised fitness
// (1 = best) + normalised Manhattan distance to the best; roulette on it.
int BWO::fdbRoulette()
{
    const int N = (int)X_.size();
    const int D = prob_->dimension();
    std::uniform_int_distribution<int> UI(0, N - 1);
    int b = 0;
    double fmin = F_[0], fmax = F_[0], fsum = 0.0;
    for (int i = 0; i < N; ++i) {
        if (F_[i] < fmin) { fmin = F_[i]; b = i; }
        fmax = std::max(fmax, F_[i]);
        fsum += F_[i];
    }
    if (fmin == fmax || !(fsum < std::numeric_limits<double>::infinity())) return UI(rng_);
    std::vector<double> dist(N, 0.0);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < D; ++j) dist[i] += std::fabs(X_[b][j] - X_[i][j]);
    const double dmin = *std::min_element(dist.begin(), dist.end());
    const double dmax = *std::max_element(dist.begin(), dist.end());
    std::vector<double> s(N);
    double tot = 0.0;
    for (int i = 0; i < N; ++i) {
        const double nf = 1.0 - (F_[i] - fmin) / (fmax - fmin);
        const double nd = (dmax > dmin) ? (dist[i] - dmin) / (dmax - dmin)
                                     : std::numeric_limits<double>::quiet_NaN();   // 0/0 as in MATLAB
        s[i] = nf + nd;
        tot += s[i];
    }
    if (!std::isfinite(tot) || !(tot > 0.0)) return UI(rng_);   // MATLAB's find() would return empty here
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    const double r = U01(rng_) * tot;
    double c = 0.0;
    for (int i = 0; i < N; ++i) { c += s[i]; if (r <= c) return i; }
    return N - 1;
}

int BWO::partner(int i, bool fdbSel, bool avoidSelf)
{
    const int N = (int)X_.size();
    std::uniform_int_distribution<int> UI(0, N - 1);
    int r = fdbSel ? fdbRoulette() : UI(rng_);
    if (avoidSelf) while (r == i) r = UI(rng_);               // "while RJ == i: RJ = ceil(Npop*rand)"
    return r;
}

void BWO::evalGreedy(int i, Vec& y)
{
    nature::clip(y, *prob_);
    const double f = nature::finiteOr(prob_->evaluate(y));
    if (f < F_[i]) { F_[i] = f; X_[i] = y; }
    if (f < best_f_) { best_f_ = f; best_x_ = y; }
    if (fdb_ && F_[i] < fbest_) { fbest_ = F_[i]; xbest_ = X_[i]; }   // BWOFdb.m: best after every whale
}

void BWO::one_iteration()
{
    if (!prob_ || X_.empty()) return;
    const int D = prob_->dimension();
    const int N = (int)X_.size();
    const Vec& lb = prob_->lb();
    const Vec& ub = prob_->ub();
    const double PI = 3.141592653589793238462643383279502884;
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    std::normal_distribution<double> N01(0.0, 1.0);
    const double sigma = nature::mantegnaSigma(1.5);

    const double tau = fdb_ ? std::min(1.0, (double)prob_->calls() / (double)max_evals_)
                            : std::min(1.0, (double)T_ / Tmax_);
    const double WF = 0.1 - 0.05 * tau;                            // whale-fall probability
    std::vector<double> kk(N);
    for (int i = 0; i < N; ++i) kk[i] = (1.0 - 0.5 * tau) * U01(rng_);
    const double angle = fdb_ ? 2.0 * PI : 360.0;                  // BWO.m: sin(r2*360) (radians)

    std::vector<int> perm(D);
    for (int i = 0; i < N; ++i) {
        if (prob_->calls() >= max_evals_) break;
        Vec y = X_[i];
        if (kk[i] > 0.5) {                                         // exploration
            const double r1 = U01(rng_), r2 = U01(rng_);
            const int RJ = partner(i, fdb_ && fdb_case_ == 1, true);
            const double sn = std::sin(r2 * angle), cs = std::cos(r2 * angle);
            const bool two = fdb_ ? (U01(rng_) < U01(rng_)) : (D <= N / 5.0);
            std::iota(perm.begin(), perm.end(), 0);
            std::shuffle(perm.begin(), perm.end(), rng_);          // randperm(nD) (first two = randperm(nD,2))
            if (two && D >= 2) {
                const int p1 = perm[0], p2 = perm[1];
                const double d = X_[RJ][p1] - X_[i][p2];
                y[p1] = X_[i][p1] + d * (r1 + 1.0) * sn;
                y[p2] = X_[i][p2] + d * (r1 + 1.0) * cs;
            } else if (!two) {
                for (int j = 0; j < D / 2; ++j) {
                    const int a = perm[2 * j], b = perm[2 * j + 1];
                    y[2 * j]     = X_[i][a] + (X_[RJ][perm[0]] - X_[i][a]) * (r1 + 1.0) * sn;
                    y[2 * j + 1] = X_[i][b] + (X_[RJ][perm[0]] - X_[i][b]) * (r1 + 1.0) * cs;
                }
            }
        } else {                                                   // exploitation
            const double r3 = U01(rng_), r4 = U01(rng_);
            const double C1 = 2.0 * r4 * (1.0 - tau);
            const int RJ = partner(i, fdb_ && fdb_case_ == 2, true);
            const Vec& xb = xbest_;                                // BWO.m: best of the previous generation
            for (int j = 0; j < D; ++j) {
                const double L = 0.05 * nature::levyStep(rng_, 1.5, sigma);
                y[j] = r3 * xb[j] - r4 * X_[i][j] + C1 * L * (X_[RJ][j] - X_[i][j]);
            }
        }
        evalGreedy(i, y);
    }
    for (int i = 0; i < N; ++i) {                                  // whale fall
        if (prob_->calls() >= max_evals_) break;
        if (kk[i] > WF) continue;
        const int RJ = partner(i, fdb_ && fdb_case_ == 3, false);
        const double r5 = U01(rng_), r6 = U01(rng_), r7 = U01(rng_);
        const double C2 = 2.0 * N * WF;
        const double e = std::exp(-C2 * tau);
        Vec y(D);
        for (int j = 0; j < D; ++j)
            y[j] = (r5 * X_[i][j] - r6 * X_[RJ][j]) + r7 * (ub[j] - lb[j]) * e;
        evalGreedy(i, y);
    }
    for (int i = 0; i < N; ++i)                                    // end of generation
        if (F_[i] < fbest_) { fbest_ = F_[i]; xbest_ = X_[i]; }
    ++T_;

    if (local_rate_ > 0.0 && !local_method_.empty() && prob_->calls() < max_evals_ &&
        U01(rng_) < local_rate_) {
        auto res = localSearch(local_method_, best_x_);
        if (std::isfinite(res.second) && res.second < best_f_) { best_f_ = res.second; best_x_ = res.first; }
    }
    printBest();
    updateStop(F_);
}

} // namespace optimsolution
