#include "alo.h"
#include "nature_common.h"
#include "init.h"
#include <limits>
#include <numeric>
#include <array>

namespace optimsolution {

namespace {
// For every 16-bit word (bit k = step k+1, 1 -> +1, 0 -> -1): the sum of the
// 16 steps and the minimum / maximum of the partial sums p_1..p_16 (p_0 = 0
// is handled by the caller).
struct Chunk { int8_t sum, mn, mx; };
const std::array<Chunk, 65536>& chunkTable()
{
    static const std::array<Chunk, 65536> T = [] {
        std::array<Chunk, 65536> t{};
        for (int w = 0; w < 65536; ++w) {
            int p = 0, mn = 1 << 30, mx = -(1 << 30);
            for (int k = 0; k < 16; ++k) {
                p += ((w >> k) & 1) ? 1 : -1;
                mn = std::min(mn, p); mx = std::max(mx, p);
            }
            t[w] = Chunk{ (int8_t)p, (int8_t)mn, (int8_t)mx };
        }
        return t;
    }();
    return T;
}
} // namespace

void ALO::configure(const MethodConfig& mc)
{
    const int p = mc.getInt("population", 0);
    N_ = (p >= 4) ? p : 40;                               // ALO main.m: 40 search agents
    setPopulation(N_);
    code_ = nature::lower(mc.getStr("variant", "code")) != "paper";   // default: ALO.m
    walkSteps_ = std::max(0, mc.getInt("walk_steps", 0));
    rankRoulette_ = nature::lower(mc.getStr("roulette", "inverse")) == "rank";
    local_method_ = nature::lower(mc.getStr("local_method", ""));
    if (local_method_ == "none") local_method_.clear();
    local_rate_ = std::min(1.0, std::max(0.0, mc.getDbl("local_rate", 0.0)));
}

// One exact +-1 random walk of `steps` steps (X_0 = 0); returns the value at
// index k, normalised from [min X, max X] onto [c, d] (Eq. 2.7).
double ALO::walkAt(long long k, long long steps, double c, double d)
{
    const auto& tab = chunkTable();
    long long pos = 0, mn = 0, mx = 0, Xk = 0, done = 0;
    bool haveK = (k == 0);
    uint64_t word = 0; int left = 0;
    while (done < steps) {
        if (left == 0) { word = rng_(); left = 4; }
        const unsigned w16 = (unsigned)(word & 0xFFFFu);
        word >>= 16; --left;
        const long long n = std::min<long long>(16, steps - done);
        if (n == 16 && (haveK || k > done + 16)) {
            const Chunk& ch = tab[w16];
            mn = std::min(mn, pos + ch.mn);
            mx = std::max(mx, pos + ch.mx);
            pos += ch.sum;
            done += 16;
        } else {
            for (long long q = 0; q < n; ++q) {
                pos += ((w16 >> q) & 1u) ? 1 : -1;
                ++done;
                if (pos < mn) mn = pos;
                if (pos > mx) mx = pos;
                if (!haveK && done == k) { Xk = pos; haveK = true; }
            }
        }
        if (!haveK && done == k) { Xk = pos; haveK = true; }
    }
    if (mx == mn) return c;
    return c + (double)(Xk - mn) * (d - c) / (double)(mx - mn);
}

// Random_walk_around_antlion(..., A, t)(t, :) for every dimension.
void ALO::walkAround(const Vec& A, long long t, Vec& out)
{
    const int D = (int)A.size();
    const Vec& lb = prob_->lb();
    const Vec& ub = prob_->ub();
    const double T = (double)T_, tt = (double)t;
    double I = 1.0;
    const double base = code_ ? 1.0 : 0.0;
    if (tt > T / 10.0)       I = base + 1e2 * (tt / T);
    if (tt > T / 2.0)        I = base + 1e3 * (tt / T);
    if (tt > T * 0.75)       I = base + 1e4 * (tt / T);
    if (tt > T * 0.9)        I = base + 1e5 * (tt / T);
    if (tt > T * 0.95)       I = base + 1e6 * (tt / T);
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    const double sl = (!code_ || U01(rng_) < 0.5) ? 1.0 : -1.0;     // lb = lb + A  /  -lb + A
    const double su = (!code_ || U01(rng_) >= 0.5) ? 1.0 : -1.0;    // ub = ub + A  /  -ub + A
    // RWs(t,:) = X after t-1 of T steps (exact), or the same fraction of a shorter walk
    long long steps = T_, k = t - 1;
    if (walkSteps_ > 0 && walkSteps_ < T_) {
        steps = walkSteps_;
        k = std::llround((double)(t - 1) * (double)steps / (double)T_);
    }
    out.resize(D);
    for (int j = 0; j < D; ++j) {
        const double c = sl * lb[j] / I + A[j];
        const double d = su * ub[j] / I + A[j];
        out[j] = walkAt(k, steps, c, d);
    }
}

int ALO::roulette()
{
    const int N = (int)FAL_.size();
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    std::vector<double> acc(N);
    double s = 0.0;
    for (int k = 0; k < N; ++k) {
        s += rankRoulette_ ? 1.0 / (k + 1) : 1.0 / FAL_[k];     // IEEE: 1/0 = Inf
        acc[k] = s;
    }
    const double p = U01(rng_) * acc[N - 1];
    for (int k = 0; k < N; ++k) if (acc[k] > p) return k;       // NaN compares false
    return 0;                                                    // chosen_index = -1 -> 1
}

void ALO::init()
{
    if (!prob_) return;
    const int D = prob_->dimension();
    setPopulation(N_);
    Initializer ini; ini.configure(initopt_);
    AL_ = ini.samplePopulation(*prob_, rng_, N_);
    FAL_.assign(N_, std::numeric_limits<double>::infinity());
    best_f_ = std::numeric_limits<double>::infinity();
    best_x_.assign(D, 0.0);
    for (int i = 0; i < N_ && prob_->calls() < max_evals_; ++i) {
        nature::clip(AL_[i], *prob_);
        FAL_[i] = nature::finiteOr(prob_->evaluate(AL_[i]));
        if (FAL_[i] < best_f_) { best_f_ = FAL_[i]; best_x_ = AL_[i]; }
    }
    std::vector<int> o(N_); std::iota(o.begin(), o.end(), 0);
    std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return FAL_[a] < FAL_[b]; });
    std::vector<Vec> A2; std::vector<double> F2;
    for (int k : o) { A2.push_back(AL_[k]); F2.push_back(FAL_[k]); }
    AL_.swap(A2); FAL_.swap(F2);
    elite_ = AL_[0]; eliteF_ = FAL_[0];
    T_ = std::max<long long>(2, max_evals_ / std::max(1, N_));   // Max_iter; init = iteration 1
    t_ = 1;
    printBest();
}

void ALO::one_iteration()
{
    if (!prob_ || AL_.empty()) return;
    const int N = (int)AL_.size();
    ++t_;
    const long long t = std::min(t_, T_);

    std::vector<Vec> ants; std::vector<double> fants;
    Vec RA, RE;
    for (int i = 0; i < N; ++i) {
        if (prob_->calls() >= max_evals_) break;
        const int j = roulette();
        walkAround(AL_[j], t, RA);
        walkAround(elite_, t, RE);
        Vec ant(RA.size());
        for (size_t d = 0; d < ant.size(); ++d) ant[d] = 0.5 * (RA[d] + RE[d]);   // Eq. 2.13
        nature::clip(ant, *prob_);
        const double f = nature::finiteOr(prob_->evaluate(ant));
        if (f < best_f_) { best_f_ = f; best_x_ = ant; }
        ants.push_back(std::move(ant)); fants.push_back(f);
    }
    // antlions = best N of antlions + ants
    std::vector<Vec> P = AL_; std::vector<double> FP = FAL_;
    for (size_t k = 0; k < ants.size(); ++k) { P.push_back(std::move(ants[k])); FP.push_back(fants[k]); }
    std::vector<int> o(P.size()); std::iota(o.begin(), o.end(), 0);
    std::stable_sort(o.begin(), o.end(), [&](int a, int b) { return FP[a] < FP[b]; });
    for (int k = 0; k < N; ++k) { AL_[k] = P[o[k]]; FAL_[k] = FP[o[k]]; }
    if (FAL_[0] < eliteF_) { elite_ = AL_[0]; eliteF_ = FAL_[0]; }
    AL_[0] = elite_; FAL_[0] = eliteF_;

    std::uniform_real_distribution<double> U01(0.0, 1.0);
    if (local_rate_ > 0.0 && !local_method_.empty() && prob_->calls() < max_evals_ &&
        U01(rng_) < local_rate_) {
        auto r = localSearch(local_method_, elite_);
        if (std::isfinite(r.second) && r.second < eliteF_) {
            elite_ = r.first; eliteF_ = r.second; AL_[0] = elite_; FAL_[0] = eliteF_;
            if (eliteF_ < best_f_) { best_f_ = eliteF_; best_x_ = elite_; }
        }
    }
    printBest();
    updateStop(FAL_);
}

} // namespace optimsolution
