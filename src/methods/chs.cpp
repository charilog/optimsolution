#include "chs.h"
#include "nature_common.h"
#include "init.h"
#include <limits>
#include <numeric>

namespace optimsolution {

void CHS::configure(const MethodConfig& mc)
{
    pop_cfg_ = mc.getInt("population", 0);                // 0 = round(ratio D)
    ratio_   = mc.getDbl("population_ratio", 10.0);
    if (!(ratio_ > 0.0)) ratio_ = 10.0;
    Nmin_    = std::max(4, mc.getInt("population_min", 4));
    reduce_  = mc.getInt("reduction", 1) != 0;
    bits_    = std::min(40, std::max(3, mc.getInt("seed_bits", 16)));
    {
        const std::string sch = nature::lower(mc.getStr("schedule", "collatz"));
        stochastic_ = (sch == "stochastic" || sch == "flat");
        flat_ = (sch == "flat");
    }
    Fmin_ = mc.getDbl("f_min", 0.3);
    Fmax_ = mc.getDbl("f_max", 0.9);
    pmin_ = mc.getDbl("p_min", 0.05);
    pmax_ = mc.getDbl("p_max", 0.3);
    c_    = std::min(1.0, std::max(0.0, mc.getDbl("c", 0.1)));
    ascent_rand_ = nature::lower(mc.getStr("ascent_move", "rand")) != "pbest";
    local_method_ = nature::lower(mc.getStr("local_method", ""));
    if (local_method_ == "none") local_method_.clear();
    local_rate_ = std::min(1.0, std::max(0.0, mc.getDbl("local_rate", 0.0)));
    if (pop_cfg_ >= 4) setPopulation(pop_cfg_);
}

// A new flight: the whole orbit of a fresh seed (or of the random-walk model).
void CHS::newFlight(Flight& fl)
{
    const double LOG2_3 = 1.5849625007211562;
    fl.logh.clear(); fl.up.clear(); fl.t = 0;
    if (!stochastic_) {
        const std::uint64_t lo = std::uint64_t(1) << (bits_ - 1);
        std::uniform_int_distribution<std::uint64_t> U(lo, 2 * lo - 1);
        const std::uint64_t LIM = (std::numeric_limits<std::uint64_t>::max() - 1) / 3;
        for (;;) {
            std::uint64_t h = U(rng_);
            fl.logh.assign(1, (float)std::log2((double)h));
            fl.up.assign(1, 0);
            bool ok = true;
            while (h != 1) {
                if (h & 1) {
                    if (h > LIM) { ok = false; break; }           // would overflow: draw again
                    h = 3 * h + 1; fl.up.push_back(1);
                } else {
                    h >>= 1;       fl.up.push_back(0);
                }
                fl.logh.push_back((float)std::log2((double)h));
            }
            if (ok) break;
        }
    } else {
        // Lagarias' heuristic model: log2 h is a random walk, +log2 3 w.p. 1/3, -1 w.p. 2/3
        std::uniform_real_distribution<double> U01(0.0, 1.0);
        double y = (bits_ - 1) + U01(rng_);
        fl.logh.assign(1, (float)y);
        fl.up.assign(1, 0);
        while (y > 0.0 && fl.logh.size() < 100000) {
            const bool up = U01(rng_) < 1.0 / 3.0;
            y = up ? y + LOG2_3 : y - 1.0;
            fl.up.push_back(up ? 1 : 0);
            fl.logh.push_back((float)std::max(0.0, y));
        }
        fl.logh.back() = 0.0f;
    }
    fl.logpeak = std::max(1e-6f, *std::max_element(fl.logh.begin(), fl.logh.end()));
}

void CHS::removeAgent(int k)
{
    const int last = (int)X_.size() - 1;
    if (k != last) { X_[k].swap(X_[last]); std::swap(F_[k], F_[last]); std::swap(fl_[k], fl_[last]); }
    X_.pop_back(); F_.pop_back(); fl_.pop_back();
}

void CHS::init()
{
    if (!prob_) return;
    const int D = prob_->dimension();
    Ninit_ = (pop_cfg_ >= 4) ? pop_cfg_ : std::max(Nmin_ + 1, (int)std::lround(ratio_ * D));
    Ninit_ = std::max(Ninit_, 6);
    setPopulation(Ninit_);
    Initializer ini; ini.configure(initopt_);
    X_ = ini.samplePopulation(*prob_, rng_, Ninit_);
    F_.assign(Ninit_, std::numeric_limits<double>::infinity());
    best_f_ = std::numeric_limits<double>::infinity();
    best_x_.assign(D, 0.0);
    for (int i = 0; i < Ninit_ && prob_->calls() < max_evals_; ++i) {
        nature::clip(X_[i], *prob_);
        F_[i] = nature::finiteOr(prob_->evaluate(X_[i]));
        if (F_[i] < best_f_) { best_f_ = F_[i]; best_x_ = X_[i]; }
    }
    fl_.assign(Ninit_, Flight{});
    for (auto& fl : fl_) newFlight(fl);
    // start the flights at random points of their orbits, so that the agents
    // do not land in step
    for (auto& fl : fl_) fl.t = std::uniform_int_distribution<size_t>(0, fl.logh.size() - 2)(rng_);
    A_.clear();
    muCR_ = 0.5;
    printBest();
}

void CHS::one_iteration()
{
    if (!prob_ || X_.empty()) return;
    const int D = prob_->dimension();
    const int N = (int)X_.size();
    const Vec& lb = prob_->lb();
    const Vec& ub = prob_->ub();
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    std::uniform_int_distribution<int> UN(0, N - 1);
    std::uniform_int_distribution<int> UD(0, D - 1);
    std::normal_distribution<double> NCR(0.0, 0.1);

    std::vector<int> order(N);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return F_[a] < F_[b]; });

    std::vector<Vec>    U(N, Vec(D));
    std::vector<double> FU(N, std::numeric_limits<double>::infinity()), CR(N, 0.0);
    std::vector<char>   done(N, 0);
    const int PA = N + (int)A_.size();
    auto pickDistinct = [&](int range, std::initializer_list<int> avoid) {
        std::uniform_int_distribution<int> R(0, range - 1);
        for (;;) {
            const int r = R(rng_);
            bool clash = false;
            for (int a : avoid) if (r == a) { clash = true; break; }
            if (!clash) return r;
        }
    };

    for (int i = 0; i < N; ++i) {
        if (prob_->calls() >= max_evals_) break;
        Flight& fl = fl_[i];
        fl.t = std::min(fl.t + 1, fl.logh.size() - 1);                 // one Collatz step
        const bool up = flat_ ? false : (fl.up[fl.t] != 0);
        const double s = flat_ ? 0.5 : std::min(1.0, std::max(0.0, (double)fl.logh[fl.t] / fl.logpeak));
        const double Fi = Fmin_ + (Fmax_ - Fmin_) * s;
        CR[i] = std::min(1.0, std::max(0.0, muCR_ + NCR(rng_)));
        const Vec& x = X_[i];
        Vec v(D);
        if (up && ascent_rand_) {                                       // ascent: current-to-rand/1
            const int r1 = pickDistinct(N, {i});
            const int r2 = pickDistinct(N, {i, r1});
            const int r3 = pickDistinct(PA, {i, r1, r2});
            const Vec& x3 = (r3 < N) ? X_[r3] : A_[r3 - N];
            for (int j = 0; j < D; ++j) v[j] = x[j] + Fi * (X_[r1][j] - x[j]) + Fi * (X_[r2][j] - x3[j]);
        } else {                                                        // descent: current-to-pbest/1
            const double p = pmin_ + (pmax_ - pmin_) * s;
            const int pnum = std::min(N, std::max(2, (int)std::lround(p * N)));
            const int pb = order[std::uniform_int_distribution<int>(0, pnum - 1)(rng_)];
            const int r1 = pickDistinct(N, {i});
            const int r2 = pickDistinct(PA, {i, r1});
            const Vec& x2 = (r2 < N) ? X_[r2] : A_[r2 - N];
            for (int j = 0; j < D; ++j) v[j] = x[j] + Fi * (X_[pb][j] - x[j]) + Fi * (X_[r1][j] - x2[j]);
        }
        const int jr = UD(rng_);
        for (int j = 0; j < D; ++j) {
            double u = (j == jr || U01(rng_) < CR[i]) ? v[j] : x[j];
            if (u < lb[j]) u = 0.5 * (lb[j] + x[j]);                    // midpoint repair
            if (u > ub[j]) u = 0.5 * (ub[j] + x[j]);
            U[i][j] = u;
        }
        FU[i] = nature::finiteOr(prob_->evaluate(U[i]));
        done[i] = 1;
        if (FU[i] < best_f_) { best_f_ = FU[i]; best_x_ = U[i]; }
    }

    // selection, archive, mu_CR
    double sCR = 0.0; int nS = 0;
    for (int i = 0; i < N; ++i) {
        if (!done[i]) continue;
        if (FU[i] <= F_[i]) {
            if (FU[i] < F_[i]) {
                if ((int)A_.size() < N) A_.push_back(X_[i]);
                else A_[std::uniform_int_distribution<int>(0, (int)A_.size() - 1)(rng_)] = X_[i];
                sCR += CR[i]; ++nS;
            }
            X_[i] = U[i]; F_[i] = FU[i];
        }
    }
    if (nS > 0) muCR_ = (1.0 - c_) * muCR_ + c_ * (sCR / nS);

    // landings: new flights, landing-timed population reduction
    const double nfe = (double)prob_->calls();
    const int Ntarget = reduce_ ? std::max(Nmin_, (int)std::lround(Ninit_ + (Nmin_ - Ninit_) * nfe / (double)max_evals_))
                                : (int)X_.size();
    std::vector<int> landed;
    for (int i = 0; i < (int)X_.size(); ++i)
        if (done[i] && fl_[i].t + 1 >= fl_[i].logh.size()) landed.push_back(i);
    int leave = std::max(0, (int)X_.size() - Ntarget);
    leave = std::min(leave, (int)landed.size());                        // only as many as have landed
    for (int i : landed) newFlight(fl_[i]);
    for (int q = 0; q < leave; ++q) {                                   // the worst agents leave
        int w = 0;
        for (int i = 1; i < (int)X_.size(); ++i) if (F_[i] > F_[w]) w = i;
        removeAgent(w);
    }
    if (leave > 0) setPopulation((int)X_.size());
    while ((int)A_.size() > (int)X_.size()) {
        const int r = std::uniform_int_distribution<int>(0, (int)A_.size() - 1)(rng_);
        A_[r] = A_.back(); A_.pop_back();
    }

    if (local_rate_ > 0.0 && !local_method_.empty() && prob_->calls() < max_evals_ &&
        U01(rng_) < local_rate_) {
        auto res = localSearch(local_method_, best_x_);
        if (std::isfinite(res.second) && res.second < best_f_) { best_f_ = res.second; best_x_ = res.first; }
    }
    printBest();
    updateStop(F_);
}

} // namespace optimsolution
