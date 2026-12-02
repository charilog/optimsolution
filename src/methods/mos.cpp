#include "mos.h"
#include "init.h"
#include "options.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace optimsolution {

// ============================================================================
//  configuration
// ============================================================================
void MOS::configure(const MethodConfig& mc) {
    preset_ = mc.getStr("preset", preset_);
    for (char& c : preset_) c = (char)std::tolower((unsigned char)c);
    if (preset_ == "tuned") {
        // Commented-out values of the shipped cec2013.cfg (one value of each
        // tuning set of Table I). MTS factors in the code's convention:
        // paper adjustFailed 2 -> x0.5, paper adjustMin 10 -> x0.1.
        sw_max_success_    = 5;
        sw_max_failed_     = 5;
        sw_adjust_success_ = 4.0;
        sw_adjust_failed_  = 0.75;
        sw_delta_          = 2.4;
        mts_adjust_failed_ = 0.5;
        mts_adjust_min_    = 0.1;
        mts_move_left_     = 0.25;
        mts_move_right_    = 0.5;
        mts_search_prob_   = 0.9;
        mts_min_prob_      = 0.025;
    } else {
        preset_ = "shipped";
    }

    pop_cfg_     = mc.getInt("population", pop_cfg_);
    step_evals_  = (long long)mc.getDbl("step_evals", (double)step_evals_);
    min_part_    = mc.getDbl("min_part", min_part_);
    adjust_      = mc.getDbl("adjust", adjust_);
    ref_override_       = mc.getBool("ref_override", ref_override_);
    override_ref_evals_ = mc.getDbl("override_ref_evals", override_ref_evals_);
    tour_size_   = mc.getInt("tournament", tour_size_);
    ga_pcx_      = mc.getDbl("ga_pcx", ga_pcx_);
    ga_pmut_     = mc.getDbl("ga_pmut", ga_pmut_);
    blx_alpha_   = mc.getDbl("blx_alpha", blx_alpha_);
    sw_max_success_    = mc.getInt("sw_max_success", sw_max_success_);
    sw_max_failed_     = mc.getInt("sw_max_failed", sw_max_failed_);
    sw_adjust_success_ = mc.getDbl("sw_adjust_success", sw_adjust_success_);
    sw_adjust_failed_  = mc.getDbl("sw_adjust_failed", sw_adjust_failed_);
    sw_delta_          = mc.getDbl("sw_delta", sw_delta_);
    mts_adjust_failed_ = mc.getDbl("mts_adjust_failed", mts_adjust_failed_);
    mts_adjust_min_    = mc.getDbl("mts_adjust_min", mts_adjust_min_);
    mts_move_left_     = mc.getDbl("mts_move_left", mts_move_left_);
    mts_move_right_    = mc.getDbl("mts_move_right", mts_move_right_);
    mts_search_prob_   = mc.getDbl("mts_search_prob", mts_search_prob_);
    mts_min_prob_      = mc.getDbl("mts_min_prob", mts_min_prob_);
    mts_alpha_         = mc.getDbl("mts_alpha", mts_alpha_);
    mts_sr_min_        = mc.getDbl("mts_sr_min", mts_sr_min_);
    mts_finish_pass_   = mc.getBool("mts_finish_pass", mts_finish_pass_);

    if (step_evals_ < 1) step_evals_ = 36000;
    if (tour_size_ < 2) tour_size_ = 2;
    min_part_ = std::min(std::max(min_part_, 0.0), 1.0 / kTechs);
    adjust_   = (adjust_ < 0.0 || adjust_ > 1.0) ? 0.05 : adjust_;   // as DynamicParticipation
    ga_pcx_   = std::min(std::max(ga_pcx_, 0.0), 1.0);
    ga_pmut_  = std::min(std::max(ga_pmut_, 0.0), 1.0);
    mts_alpha_ = (mts_alpha_ > 0.0 && mts_alpha_ <= 1.0) ? mts_alpha_ : 0.7;
    if (override_ref_evals_ <= 0.0) override_ref_evals_ = 1500.0;
}

// ============================================================================
//  helpers
// ============================================================================
double MOS::eval(const Vec& x) {
    if (!budgetLeft()) return std::numeric_limits<double>::infinity();
    double f = prob_->evaluate(x);
    if (!std::isfinite(f)) f = std::numeric_limits<double>::infinity();
    if (f < best_f_) { best_f_ = f; best_x_ = x; }
    return f;
}

// GAGenome::computeFitnessIncrement(): |(new-old)/old| if new is better, else 0.
// (old == 0 would divide by zero there; the absolute increment is used then.)
double MOS::relInc(double newF, double oldF) {
    if (!(newF < oldF)) return 0.0;
    if (!std::isfinite(oldF)) return 0.0;
    if (oldF == 0.0) return std::fabs(newF - oldF);
    return std::fabs((newF - oldF) / oldF);
}

void MOS::sortPop() {
    std::stable_sort(P_.begin(), P_.end(), [](const Ind& a, const Ind& b) { return a.f < b.f; });
}

// GATournamentSelector over GAUniformSelector (unif_tournament:k).
int MOS::tournament() {
    std::uniform_int_distribution<int> U(0, (int)P_.size() - 1);
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    int picked = U(rng_);
    for (int k = 0; k < tour_size_ - 1; ++k) {
        const int t = U(rng_);
        if (P_[t].f == P_[picked].f) picked = (U01(rng_) < 0.5) ? picked : t;
        else if (P_[t].f < P_[picked].f) picked = t;
    }
    return picked;
}

double MOS::ratioImproved(int t) const {
    const double den = override_ref_evals_ * part_[t];
    return (den > 0.0) ? improved_[t] / den : 0.0;
}

double MOS::techQuality(int t) const {
    return (ref_override_ && override_) ? ratioImproved(t) : quality_[t];
}

// MOSTechniqueSet::getBestTechniqueIds(); also sets the override flag.
std::vector<int> MOS::bestTechniqueIds() {
    double bestQ = 0.0, bestImp = 0.0;
    std::vector<int> bestTechs, mostImproved;
    for (int t = 0; t < kTechs; ++t) {
        const double q = techQuality(t);
        if (q == bestQ) bestTechs.push_back(t);
        if (q > bestQ) { bestTechs.clear(); bestTechs.push_back(t); bestQ = q; }
    }
    for (int t = 0; t < kTechs; ++t) {
        const double r = ratioImproved(t);
        if (r == bestImp) mostImproved.push_back(t);
        if (r > bestImp) { mostImproved.clear(); mostImproved.push_back(t); bestImp = r; }
    }
    if (!ref_override_) { override_ = false; return bestTechs; }
    const int gen = stepNo_;
    if (bestTechs.size() != mostImproved.size() && gen > 10) {
        override_ = true;
        return mostImproved;
    }
    bool equal = true;
    for (size_t i = 0; i < bestTechs.size() && i < mostImproved.size(); ++i)
        equal = equal && bestTechs[i] == mostImproved[i];
    if (bestTechs.size() != mostImproved.size()) equal = false;
    if (equal || gen <= 10) { override_ = false; return bestTechs; }
    override_ = true;
    return mostImproved;
}

// DynamicParticipation::update() (adjust = 0.05, base quality 0 for fitIncAvg).
void MOS::updateParticipation() {
    std::vector<int> best = bestTechniqueIds();
    if (best.empty() || (int)best.size() == kTechs) return;
    const double bestQ = techQuality(best[0]);
    const double base = 0.0;
    for (int t = 0; t < kTechs; ++t) {
        if (std::find(best.begin(), best.end(), t) != best.end()) continue;
        const double diff = (bestQ - base != 0.0) ? (bestQ - techQuality(t)) / (bestQ - base) : 0.0;
        const double cur = part_[t];
        const double ratioInc = cur * adjust_ * diff;
        if (cur - ratioInc > min_part_) {
            const double share = ratioInc / (double)best.size();
            for (int b : best) part_[b] += share;
            part_[t] -= ratioInc;
        } else if (cur > min_part_) {
            const double share = (cur - min_part_) / (double)best.size();
            for (int b : best) part_[b] += share;
            part_[t] = min_part_;
        }
    }
    for (int t = 0; t < kTechs; ++t) part_[t] = std::min(std::max(part_[t], 0.0), 1.0);
    override_ = false;
}

void MOS::replaceBest(const Ind& g) {
    // LSElitism: the LS result takes the place of individual 0 (the best).
    P_[0] = g;
    sortPop();
}

// ============================================================================
//  init / step
// ============================================================================
void MOS::init() {
    best_x_.clear();
    best_f_ = std::numeric_limits<double>::infinity();
    if (!prob_) return;
    const int D = prob_->dimension();
    const int N = (pop_cfg_ > 1) ? pop_cfg_ : 400;
    setPopulation(N);

    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    width_ = 0.0;
    int cnt = 0;
    for (int j = 0; j < D; ++j)
        if (std::isfinite(L[j]) && std::isfinite(U[j])) { width_ += U[j] - L[j]; ++cnt; }
    width_ = (cnt > 0 && width_ > 0.0) ? width_ / cnt : 1.0;

    Initializer initSampler;
    initSampler.configure(initopt_);
    auto X0 = initSampler.samplePopulation(*prob_, rng_, N);
    P_.clear();
    P_.reserve(N);
    for (int i = 0; i < N && i < (int)X0.size(); ++i) {
        Ind a;
        a.x = X0[i];
        for (int j = 0; j < D; ++j) a.x[j] = std::min(std::max(a.x[j], L[j]), U[j]);
        a.f = eval(a.x);
        a.sr = width_ / 2.0;      // GA1DArrayAlleleGenome: (upper-lower)/2
        a.improve = true;
        P_.push_back(std::move(a));
    }
    if (P_.empty()) return;
    sortPop();

    for (int t = 0; t < kTechs; ++t) { part_[t] = 1.0 / kTechs; quality_[t] = 0.0; improved_[t] = 0.0; }
    override_ = false;
    stepNo_ = 0;

    swHasCur_ = false; swInit_ = false; swDelta_ = sw_delta_; swBias_.assign(D, 0.0);
    swSucc_ = swFail_ = 0;
    mtsHasCur_ = false;
    dimVal_.assign(D, 1.0);
    dimExplored_.assign(D, 0);
    allExplored_ = false;

    Vec fx(P_.size());
    for (size_t i = 0; i < P_.size(); ++i) fx[i] = P_[i].f;
    updateStop(fx);
    printBest();
}

void MOS::one_iteration() {
    if (!prob_ || P_.empty() || !budgetLeft()) return;

    // MOSEA2::step()
    const long long left  = max_evals_ - prob_->calls();
    const long long share = std::min(step_evals_, left);
    updateParticipation();

    double sum = 0.0;
    for (int t = 0; t < kTechs; ++t) sum += part_[t];
    long long ev[kTechs];
    long long tot = 0;
    for (int t = 0; t < kTechs; ++t) {
        ev[t] = (sum > 0.0) ? (long long)(part_[t] * (double)share / sum) : share / kTechs;
        tot += ev[t];
    }
    while (tot < share) { (*std::min_element(ev, ev + kTechs))++; ++tot; }

    quality_[kGA]  = evolveGA (ev[kGA]);
    quality_[kSW]  = evolveSW (ev[kSW]);
    quality_[kMTS] = evolveMTS(ev[kMTS]);
    ++stepNo_;

    Vec fx(P_.size());
    for (size_t i = 0; i < P_.size(); ++i) fx[i] = P_[i].f;
    updateStop(fx);
    printBest();
}

// ============================================================================
//  GA (MOSTechniqueGA, PopElitism)
// ============================================================================
void MOS::gaChildren(long long maxEvals, long long& used, std::vector<Ind>& kids, double& incSum) {
    const int D = prob_->dimension();
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    const long long N = (long long)P_.size();
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    std::normal_distribution<double> N01(0.0, 1.0);
    std::uniform_int_distribution<int> Idx(0, D - 1);

    auto blxGene = [&](double a, double b, int j) {
        const double dist = std::fabs(a - b);
        double lo = std::min(a, b) - blx_alpha_ * dist;
        double hi = std::max(a, b) + blx_alpha_ * dist;
        if (lo < L[j]) lo = L[j];
        if (hi > U[j]) hi = U[j];
        return lo + (hi - lo) * U01(rng_);       // GARandomDouble(lo, hi)
    };
    // RealGaussianMutator: pmut*D genes (stochastic rounding), chosen with
    // replacement, x + N(0,1)*range resampled until inside the box.
    auto mutate = [&](Vec& x) -> int {
        if (ga_pmut_ <= 0.0) return 0;
        double nMut = ga_pmut_ * (double)D;
        if (U01(rng_) < nMut - std::floor(nMut)) nMut += 1.0;
        const int n = (int)nMut;
        for (int k = 0; k < n; ++k) {
            const int j = Idx(rng_);
            const double range = U[j] - L[j];
            double v = x[j];
            int tries = 0;
            do { v = x[j] + N01(rng_) * range; } while ((v > U[j] || v < L[j]) && ++tries < 1000);
            if (v > U[j] || v < L[j]) v = std::min(std::max(v, L[j]), U[j]);
            x[j] = v;
        }
        return n;
    };
    auto finish = [&](Ind& c, bool changed, double bestParentF) {
        if (changed) {
            c.f = eval(c.x);
            incSum += relInc(c.f, bestParentF);
        }
        kids.push_back(std::move(c));
    };

    long long size;
    if (maxEvals >= N) size = (N % 2 == 0) ? N : N - 1;
    else               size = (maxEvals % 2 == 0) ? maxEvals : maxEvals - 1;

    long long i = 0;
    for (; i < size && used < maxEvals && budgetLeft(); i += 2, used += 2) {
        const Ind& mom = P_[tournament()];
        const Ind& dad = P_[tournament()];
        const double bestParentF = (dad.f < mom.f) ? dad.f : mom.f;
        Ind c1 = mom, c2 = dad;              // inherit (genes, f, MTS state)
        bool ch1 = false, ch2 = false;
        if (U01(rng_) < ga_pcx_) {
            for (int j = 0; j < D; ++j) {
                c1.x[j] = blxGene(mom.x[j], dad.x[j], j);
                c2.x[j] = blxGene(mom.x[j], dad.x[j], j);
            }
            c2.sr = mom.sr; c2.improve = mom.improve;
            ch1 = ch2 = true;
        }
        if (mutate(c1.x) > 0) ch1 = true;
        if (mutate(c2.x) > 0) ch2 = true;
        finish(c1, ch1, bestParentF);
        finish(c2, ch2, bestParentF);
    }
    if (used < maxEvals && used < N && budgetLeft()) {
        const Ind& dad = P_[tournament()];
        const Ind& mom = P_[tournament()];
        const double bestParentF = (dad.f < mom.f) ? dad.f : mom.f;
        Ind c1;
        bool ch = false;
        if (U01(rng_) < ga_pcx_) {
            c1 = mom;
            for (int j = 0; j < D; ++j) c1.x[j] = blxGene(mom.x[j], dad.x[j], j);
            ch = true;
        } else {
            c1 = (U01(rng_) < 0.5) ? mom : dad;
        }
        if (mutate(c1.x) > 0) ch = true;
        finish(c1, ch, bestParentF);
        used += 1;
    }
}

double MOS::evolveGA(long long maxEvals) {
    long long total = 0;
    int iters = 0;
    double qualAcum = 0.0;
    const size_t N = P_.size();
    while (total < maxEvals && budgetLeft()) {
        long long used = 0;
        double incSum = 0.0;
        std::vector<Ind> kids;
        gaChildren(maxEvals - total, used, kids, incSum);
        if (used == 0) break;
        total += used;
        qualAcum += incSum / (double)used;     // fitIncAvg: sum / usedEvals
        ++iters;
        // PopElitism: old population + offspring, keep the N best.
        for (auto& k : kids) P_.push_back(std::move(k));
        sortPop();
        P_.resize(N);
    }
    improved_[kGA] = 0.0;                      // the GA technique never counts improvements
    return (iters > 0) ? qualAcum / iters : 0.0;
}

// ============================================================================
//  Solis & Wets (MOSTechniqueLSObj + solis.cc)
// ============================================================================
long long MOS::swApply(Ind& s, long long maxeval, double& incSum, long long& improvements) {
    const int D = prob_->dimension();
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    std::normal_distribution<double> N01(0.0, 1.0);
    Vec dif(D), y(D);
    long long numEval = 0;
    while (numEval < maxeval && budgetLeft()) {
        for (int j = 0; j < D; ++j) {
            dif[j] = swDelta_ * N01(rng_);
            y[j] = std::min(std::max(s.x[j] + swBias_[j] + dif[j], L[j]), U[j]);
        }
        double fy = eval(y);
        ++numEval;
        incSum += relInc(fy, s.f);
        if (fy < s.f) {
            s.x = y; s.f = fy;
            ++improvements;
            for (int j = 0; j < D; ++j) swBias_[j] = 0.2 * swBias_[j] + 0.4 * (dif[j] + swBias_[j]);
            ++swSucc_; swFail_ = 0;
        } else if (numEval < maxeval) {
            for (int j = 0; j < D; ++j)
                y[j] = std::min(std::max(s.x[j] - swBias_[j] - dif[j], L[j]), U[j]);
            fy = eval(y);
            ++numEval;
            incSum += relInc(fy, s.f);
            if (fy < s.f) {
                s.x = y; s.f = fy;
                ++improvements;
                for (int j = 0; j < D; ++j) swBias_[j] = swBias_[j] - 0.4 * (dif[j] + swBias_[j]);
                ++swSucc_; swFail_ = 0;
            } else {
                for (int j = 0; j < D; ++j) swBias_[j] *= 0.5;
                ++swFail_; swSucc_ = 0;
            }
        }
        if (swSucc_ >= sw_max_success_)      { swSucc_ = 0; swDelta_ *= sw_adjust_success_; }
        else if (swFail_ >= sw_max_failed_)  { swFail_ = 0; swDelta_ *= sw_adjust_failed_; }
    }
    return numEval;
}

double MOS::evolveSW(long long maxEvals) {
    // Start from the population best unless the technique's own current
    // solution is at least as good (MOSTechniqueLSObj::offspring).
    Ind g = P_[0];
    if (swHasCur_ && !(P_[0].f < swCur_.f)) g = swCur_;
    if (!swInit_) {                       // getInitOptions(): once per run
        swInit_ = true;
        swDelta_ = sw_delta_;
        std::fill(swBias_.begin(), swBias_.end(), 0.0);
        swSucc_ = swFail_ = 0;
    }
    long long used = 0, impr = 0;
    double incSum = 0.0;
    do {
        const long long e = swApply(g, maxEvals - used, incSum, impr);
        used += e;
        if (e == 0) break;
    } while (used < maxEvals && budgetLeft());
    replaceBest(g);
    swCur_ = g; swHasCur_ = true;
    improved_[kSW] = (double)impr;
    return (used > 0) ? incSum / (double)used : 0.0;
}

// ============================================================================
//  MTS-LS1-Reduced (MOSTechniqueLS + GARealOps.cc MTS_LS1_Reduced_Dims)
// ============================================================================
void MOS::updateDimValue(int d, double v) {
    // RLImprovPerDimManager::updateValue (alpha = 0.7)
    dimVal_[d] = dimExplored_[d] ? dimVal_[d] * mts_alpha_ + (1.0 - mts_alpha_) * v : v;
    dimExplored_[d] = 1;
    if (!allExplored_) {
        allExplored_ = true;
        for (char e : dimExplored_) if (!e) { allExplored_ = false; break; }
    }
}

void MOS::selectDims(std::vector<int>& sel) {
    // ImprovPerDimManager::getDimsWhichProbSumAThreshold(sel, search_prob, D*min_prob)
    const int D = (int)dimVal_.size();
    sel.clear();
    int numOther = (int)((double)D * mts_min_prob_);
    if (numOther == 0) numOther = 1;

    // dimPerfValues(): unexplored dimensions get max + 1
    Vec v = dimVal_;
    if (!allExplored_) {
        double mx = v[0];
        for (int i = 1; i < D; ++i) mx = std::max(mx, v[i]);
        for (int i = 0; i < D; ++i) if (!dimExplored_[i]) v[i] = mx + 1.0;
    }
    double sum = 0.0;
    for (double a : v) sum += a;
    Vec prob(D, 0.0);
    if (sum > 0.0) for (int i = 0; i < D; ++i) prob[i] = v[i] / sum;
    else           for (int i = 0; i < D; ++i) prob[i] = (double)((i + 1) / D);   // integer division (reference)

    // ascending order of probability, ties at random
    std::vector<int> dims(D);
    std::iota(dims.begin(), dims.end(), 0);
    std::shuffle(dims.begin(), dims.end(), rng_);
    std::stable_sort(dims.begin(), dims.end(), [&](int a, int b) { return prob[a] < prob[b]; });

    double acc = 0.0;
    int pos;
    for (pos = D - 1; pos >= 0; --pos) {
        sel.push_back(dims[pos]);
        acc += prob[dims[pos]];
        if (acc > mts_search_prob_) break;
    }
    if (pos < 0) pos = 0;
    if (numOther > 0 && pos > 0) {
        if (pos < numOther) numOther = pos;
        std::shuffle(dims.begin(), dims.begin() + pos, rng_);
        for (int i = 0; i < numOther; ++i) sel.push_back(dims[i]);
    }
    std::sort(sel.begin(), sel.end());   // explored in ascending order
}

long long MOS::mtsPass(Ind& g, long long maxeval, double& incSum, long long& improvements) {
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    if (!g.improve) {
        g.sr *= mts_adjust_failed_;
        if (g.sr < mts_sr_min_) g.sr = width_ * mts_adjust_min_;
    }
    g.improve = false;
    std::vector<int> dims;
    selectDims(dims);

    long long evals = 0;
    for (int d : dims) {
        if (evals >= maxeval || !budgetLeft()) return evals;
        const double old = g.x[d];
        const double oldF = g.f;
        double newF = oldF;
        const bool atMin = (old == L[d]);
        if (!atMin) {
            g.x[d] = std::max(old - mts_move_left_ * g.sr, L[d]);
            newF = eval(g.x);
            ++evals;
            incSum += relInc(newF, oldF);
            if (newF < oldF) ++improvements;
        }
        if (!atMin && newF == oldF) {
            g.x[d] = old; g.f = oldF;
        } else if (atMin || newF > oldF) {
            g.x[d] = old; g.f = oldF;
            if (evals >= maxeval) return evals;
            if (old != U[d] && budgetLeft()) {
                g.x[d] = std::min(old + mts_move_right_ * g.sr, U[d]);
                newF = eval(g.x);
                ++evals;
                incSum += relInc(newF, oldF);
                if (newF < oldF) ++improvements;
                if (!(newF < oldF)) { g.x[d] = old; g.f = oldF; }
                else                { g.f = newF; g.improve = true; }
            }
        } else {                               // left move improved
            g.f = newF; g.improve = true;
        }
        updateDimValue(d, (newF < oldF) ? std::fabs(newF - oldF) : 0.0);
    }
    return evals;
}

double MOS::evolveMTS(long long maxEvals) {
    Ind g = P_[0];
    if (mtsHasCur_ && !(P_[0].f < mtsCur_.f)) g = mtsCur_;
    long long used = 0, impr = 0;
    double incSum = 0.0;
    const long long unlimited = std::numeric_limits<long long>::max() / 4;
    do {
        const long long lim = mts_finish_pass_ ? unlimited : (maxEvals - used);
        const long long e = mtsPass(g, lim, incSum, impr);
        used += e;
        if (e == 0) break;
    } while (used < maxEvals && budgetLeft());
    replaceBest(g);
    mtsCur_ = g; mtsHasCur_ = true;
    improved_[kMTS] = (double)impr;
    return (used > 0) ? incSum / (double)used : 0.0;
}

// ============================================================================
//  end
// ============================================================================
void MOS::end() {
    if (!end_local_refine_ || !prob_ || end_local_method_.empty() || best_x_.empty()) return;
    auto res = localSearch(end_local_method_, best_x_);
    if (!res.first.empty() && std::isfinite(res.second) && res.second < best_f_) {
        best_f_ = res.second;
        best_x_ = res.first;
    }
    printBest();
}

} // namespace optimsolution
