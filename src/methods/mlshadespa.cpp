#include "mlshadespa.h"
#include "init.h"
#include "options.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace optimsolution {

namespace {
const double kPool[11] = {0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95};
const double kInf = std::numeric_limits<double>::infinity();
const double kPi  = 3.14159265358979323846;   // M_PI is not defined by MSVC without _USE_MATH_DEFINES
}

// ============================================================================
//  configuration
// ============================================================================
void MLSHADESPA::configure(const MethodConfig& mc) {
    np_cfg_      = mc.getInt("population", np_cfg_);
    min_np_      = std::max(8, mc.getInt("min_population", min_np_));
    rounds_      = std::max(1, mc.getInt("rounds", rounds_));
    alpha_       = mc.getDbl("alpha", alpha_);
    min_share_   = mc.getDbl("min_share", min_share_);
    pbest_       = mc.getDbl("pbest", pbest_);
    mem_size_    = std::max(1, mc.getInt("memory_size", mem_size_));
    lpsr_end_    = mc.getDbl("lpsr_end", lpsr_end_);
    mmts_sr_max_ = mc.getDbl("mmts_sr_max", mmts_sr_max_);
    stagnation_  = std::max(1, mc.getInt("stagnation", stagnation_));
    std::string z = mc.getStr("mmts_zero_step", mmts_skip_zero_ ? "skip" : "code");
    for (char& c : z) c = (char)std::tolower((unsigned char)c);
    mmts_skip_zero_ = (z == "skip");
}

double MLSHADESPA::eval(const Vec& x) {
    if (!budgetLeft()) return kInf;
    double f = prob_->evaluate(x);
    if (!std::isfinite(f)) f = kInf;
    if (f < best_f_) { best_f_ = f; best_x_ = x; }
    return f;
}

std::vector<int> MLSHADESPA::sortedIdx() const {
    std::vector<int> idx(NP_);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return FX_[a] < FX_[b]; });
    return idx;
}

long long MLSHADESPA::cutCap(long long a) const {
    if (a < 0) a = 0;
    a -= a % NP_;
    const long long left = max_evals_ - (prob_ ? prob_->calls() : 0);
    if (a > left) a = left;
    return a;
}

// ============================================================================
//  init
// ============================================================================
void MLSHADESPA::init() {
    best_x_.clear();
    best_f_ = kInf;
    if (!prob_) return;
    D_ = prob_->dimension();
    maxNP_ = (np_cfg_ > 3) ? np_cfg_ : 250;
    min_np_ = std::min(min_np_, maxNP_);
    NP_ = maxNP_;
    setPopulation(NP_);

    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    Initializer initSampler;
    initSampler.configure(initopt_);
    auto X0 = initSampler.samplePopulation(*prob_, rng_, NP_);
    X_.clear();
    FX_.clear();
    for (int i = 0; i < NP_ && i < (int)X0.size(); ++i) {
        Vec x = X0[i];
        for (int j = 0; j < D_; ++j) x[j] = std::min(std::max(x[j], L[j]), U[j]);
        FX_.push_back(eval(x));
        X_.push_back(std::move(x));
    }
    NP_ = (int)X_.size();
    if (NP_ == 0) return;

    stg_.assign(NP_, 0);
    newFlag_.assign(NP_, 0);
    CR_.assign(NP_, 0.0);
    CRRatio_.assign(11, 0.0);
    curA_.clear();
    memSF_.assign(mem_size_, 0.5);
    memPos_ = 0;
    arch_.clear();
    archNP_ = NP_;
    stage_ = kAll;
    firstRound_ = true;
    lsPrev_ = anPrev_ = 0;
    share_[0] = share_[1] = share_[2] = 1.0 / 3;
    genRatio_ = 0.0;
    full_.assign(D_, 0.0);

    updateStop(FX_);
    printBest();
}

// ============================================================================
//  Cr_Adaptation.m
// ============================================================================
void MLSHADESPA::crAdaptation() {
    int len = 11;
    const double g = genRatio_;
    if (g <= 0.1) {
        if (g <= 1.0 / 60) len = 2;
        else if (g <= 1.0 / 40) len = 4;
        else if (g <= 1.0 / 30) len = 6;
        else if (g <= 1.0 / 24) len = 8;
        else if (g <= 1.0 / 20) len = 10;
        else len = 11;
    }
    curA_.assign(kPool, kPool + len);

    for (int i = 0; i < NP_; ++i) {
        if (newFlag_[i] == 0) {
            if (g <= 0.1) {
                CR_[i] = curA_[randInt(len)];
            } else {
                ++stg_[i];
                if (stg_[i] == stagnation_) {
                    CR_[i] = curA_[randInt(len)];
                    stg_[i] = 0;
                }
            }
        }
    }
    // individuals whose last trial succeeded: CR with the largest accumulated relative improvement
    int arg = 0;
    double mx = -1.0;
    for (int j = 0; j < len; ++j) {
        const double v = std::fabs(CRRatio_[j]);
        if (v > mx) { mx = v; arg = j; }
    }
    for (int i = 0; i < NP_; ++i)
        if (newFlag_[i] == 1) CR_[i] = curA_[arg];
}

// ============================================================================
//  updateArchive.m
// ============================================================================
void MLSHADESPA::updateArchive(std::vector<const Vec*>& add) {
    if (archNP_ == 0 || add.empty()) return;
    std::vector<const Vec*> all;
    all.reserve(arch_.size() + add.size());
    for (const Vec& a : arch_) all.push_back(&a);
    for (const Vec* a : add) all.push_back(a);
    std::stable_sort(all.begin(), all.end(), [](const Vec* a, const Vec* b) {
        return std::lexicographical_compare(a->begin(), a->end(), b->begin(), b->end());
    });
    all.erase(std::unique(all.begin(), all.end(), [](const Vec* a, const Vec* b) { return *a == *b; }), all.end());
    std::vector<Vec> next;
    if ((int)all.size() <= archNP_) {
        next.reserve(all.size());
        for (const Vec* a : all) next.push_back(*a);
    } else {
        std::vector<int> pos(all.size());
        std::iota(pos.begin(), pos.end(), 0);
        std::shuffle(pos.begin(), pos.end(), rng_);
        next.reserve(archNP_);
        for (int k = 0; k < archNP_; ++k) next.push_back(*all[pos[k]]);
    }
    arch_.swap(next);
}

// ============================================================================
//  CC_LSHADESPA.m / CC_ANDE.m / CC_EADE.m: one stage
// ============================================================================
void MLSHADESPA::runStage(Comp comp, const std::vector<int>& g, long long alloc) {
    if (g.empty()) return;
    long long used = 0;
    while (used < alloc && budgetLeft()) {
        const long long left = max_evals_ - prob_->calls();
        const int m = (int)std::min<long long>(std::min<long long>(NP_, alloc - used), left);
        if (m <= 0) break;
        generation(comp, g, m, used, alloc);
        used += m;
    }
}

void MLSHADESPA::generation(Comp comp, const std::vector<int>& g, int m, long long used, long long alloc) {
    const int NP = NP_;
    const int G = (int)g.size();
    const Vec& Lb = prob_->lb();
    const Vec& Ub = prob_->ub();

    crAdaptation();

    T_.assign(NP, Vec(G));
    Vec sf;                              // LSHADE-SPA: scale factors, for the memory update
    std::vector<int> sorted;
    if (comp == kCompLshade) {
        sf.assign(NP, 0.0);
        sorted = sortedIdx();
        const int NP2 = NP + (int)arch_.size();
        const int pNP = std::max((int)std::llround(pbest_ * NP), 2);
        const bool uniformF = (double)used <= (double)alloc / 2.0;
        for (int i = 0; i < NP; ++i) {
            const double mu = memSF_[randInt(mem_size_)];
            double F;
            if (uniformF) {
                F = f_lo_ + f_width_ * u01();
            } else {
                do { F = mu + f_scale_ * std::tan(kPi * (u01() - 0.5)); } while (F <= 0.0);
            }
            F = std::min(F, 1.0);
            sf[i] = F;
            int r1;
            do { r1 = randInt(NP); } while (r1 == i);
            int r2;
            do { r2 = randInt(NP2); } while (r2 == r1 || r2 == i);
            int ri = (int)std::ceil(u01() * pNP);
            ri = std::min(std::max(ri, 1), std::min(pNP, NP));
            const Vec& pb = X_[sorted[ri - 1]];
            const Vec& xi = X_[i];
            const Vec& x1 = X_[r1];
            const Vec& x2 = (r2 < NP) ? X_[r2] : arch_[r2 - NP];
            Vec& t = T_[i];
            for (int k = 0; k < G; ++k) {
                const int d = g[k];
                double v = xi[d] + F * (pb[d] - xi[d] + x1[d] - x2[d]);
                if (v < Lb[d]) v = (xi[d] + Lb[d]) / 2.0;
                else if (v > Ub[d]) v = (xi[d] + Ub[d]) / 2.0;
                t[k] = v;
            }
        }
    } else if (comp == kCompAnde) {
        for (int i = 0; i < NP; ++i) {
            int r[3];
            for (int a = 0; a < 3; ++a) {
                bool ok;
                do {
                    r[a] = randInt(NP);
                    ok = (r[a] != i);
                    for (int b = 0; b < a; ++b) if (r[b] == r[a]) ok = false;
                } while (!ok);
            }
            std::stable_sort(r, r + 3, [&](int a, int b) { return FX_[a] < FX_[b]; });
            const double p1 = 1.0, p2 = 0.75 + 0.25 * u01(), p3 = 0.5 + 0.25 * u01();
            const double ps = p1 + p2 + p3;
            const double w1 = p1 / ps, w2 = p2 / ps, w3 = p3 / ps;
            const Vec& xi = X_[i];
            const Vec& xb = X_[r[0]];
            const Vec& xm = X_[r[1]];
            const Vec& xw = X_[r[2]];
            Vec& t = T_[i];
            for (int k = 0; k < G; ++k) {
                const int d = g[k];
                const double F = ande_f_lo_ + ande_f_width_ * u01();
                double v = w1 * xb[d] + w2 * xm[d] + w3 * xw[d] + 2.0 * F * (xb[d] - xw[d]);
                if (v < Lb[d]) v = (xi[d] + Lb[d]) / 2.0;
                else if (v > Ub[d]) v = (xi[d] + Ub[d]) / 2.0;
                t[k] = v;
            }
        }
    } else {  // EADE
        sorted = sortedIdx();
        const int T = (int)std::ceil(NP / 10.0);
        std::vector<int> best(sorted.begin(), sorted.begin() + T);
        std::vector<int> worst(sorted.end() - T, sorted.end());
        std::vector<int> mid(sorted.begin() + T, sorted.end() - T);
        if (mid.empty()) mid = sorted;
        for (int i = 0; i < NP; ++i) {
            const bool both = (u01() <= 0.5);
            Vec& t = T_[i];
            if (both) {
                const Vec& x2 = X_[best[randInt((int)best.size())]];
                const Vec& x3 = X_[worst[randInt((int)worst.size())]];
                const Vec& x4 = X_[mid[randInt((int)mid.size())]];
                const double F1 = u01(), F2 = u01();
                for (int k = 0; k < G; ++k) {
                    const int d = g[k];
                    t[k] = x4[d] + F1 * (x2[d] - x4[d]) + F2 * (x4[d] - x3[d]);
                }
            } else {
                int r[3];
                for (int a = 0; a < 3; ++a) {
                    bool ok;
                    do {
                        r[a] = randInt(NP);
                        ok = (r[a] != i);
                        for (int b = 0; b < a; ++b) if (r[b] == r[a]) ok = false;
                    } while (!ok);
                }
                double F = u01();
                if (F > 0.5) F = -F;
                const Vec& x2 = X_[r[0]];
                const Vec& x3 = X_[r[1]];
                const Vec& x4 = X_[r[2]];
                for (int k = 0; k < G; ++k) {
                    const int d = g[k];
                    t[k] = x4[d] + F * (x2[d] - x3[d]);
                }
            }
        }
    }

    // binomial crossover with forced j_rand
    for (int i = 0; i < NP; ++i) {
        const int jr = randInt(G);
        const Vec& xi = X_[i];
        Vec& t = T_[i];
        for (int k = 0; k < G; ++k) {
            const bool fromParent = (u01() > CR_[i]) && (k != jr);
            if (fromParent) t[k] = xi[g[k]];
        }
        if (comp == kCompEade) {
            for (int k = 0; k < G; ++k) {
                const int d = g[k];
                if (t[k] < Lb[d] || t[k] > Ub[d]) t[k] = Lb[d] + u01() * (Ub[d] - Lb[d]);
            }
        }
    }

    // evaluation + greedy selection (ties accepted)
    Vec sucF, sucDif;
    std::vector<Vec> parents;
    for (int i = 0; i < m; ++i) {
        full_ = X_[i];
        for (int k = 0; k < G; ++k) full_[g[k]] = T_[i][k];
        const double c = eval(full_);
        const double f = FX_[i];
        if (c <= f) {
            if (comp == kCompLshade) {
                sucF.push_back(sf[i]);
                sucDif.push_back(std::fabs(f - c));
                parents.push_back(X_[i]);
            }
            double val = 0.0;
            if (std::isfinite(f) && f != 0.0 && std::isfinite(c)) val = 1.0 - c / f;
            for (int j = 0; j < (int)curA_.size(); ++j)
                if (curA_[j] == CR_[i]) CRRatio_[j] += val;
            newFlag_[i] = 1;
            X_[i] = full_;
            FX_[i] = c;
        } else {
            newFlag_[i] = 0;
        }
    }

    if (comp == kCompLshade && !sucF.empty()) {
        std::vector<const Vec*> add;
        add.reserve(parents.size());
        for (const Vec& p : parents) add.push_back(&p);
        updateArchive(add);

        double sum = 0.0;
        for (double d : sucDif) sum += d;
        if (sum > 0.0 && std::isfinite(sum)) {
            double num = 0.0, den = 0.0;
            for (size_t s = 0; s < sucF.size(); ++s) {
                const double w = sucDif[s] / sum;
                num += w * sucF[s] * sucF[s];
                den += w * sucF[s];
            }
            if (den > 0.0) {
                memSF_[memPos_] = num / den;
                memPos_ = (memPos_ + 1) % mem_size_;
            }
        }
    }
}

// ============================================================================
//  MMTS.m
// ============================================================================
void MLSHADESPA::runMmts(long long alloc) {
    if (alloc <= 0 || NP_ == 0) return;
    const Vec& Lb = prob_->lb();
    const Vec& Ub = prob_->ub();
    const int D = D_;
    int bi = 0;
    for (int i = 1; i < NP_; ++i) if (FX_[i] < FX_[bi]) bi = i;   // first minimum, as sort() does
    Vec cur = X_[bi];
    double curF = FX_[bi];

    Vec SR(D);
    for (int d = 0; d < D; ++d) {
        double mx = X_[0][d], mn = X_[0][d];
        for (int i = 1; i < NP_; ++i) { mx = std::max(mx, X_[i][d]); mn = std::min(mn, X_[i][d]); }
        SR[d] = std::min((mx - mn) * u01(), mmts_sr_max_ * (Ub[d] - Lb[d]));
    }
    std::vector<int> dim(D);
    std::iota(dim.begin(), dim.end(), 0);
    std::shuffle(dim.begin(), dim.end(), rng_);

    long long used = 0;
    bool impFlag = true, stop = false;

    // one directional line search along d; sign = +1 / -1; returns number of attempts k
    auto line = [&](int d, double sign) -> int {
        int k = 0;
        while (true) {
            ++k;
            const double old = cur[d];
            const double nv = old + sign * k * SR[d];
            if (sign > 0 ? (nv > Ub[d]) : (nv < Lb[d])) break;
            if (mmts_skip_zero_ && nv == old) break;     // option "skip": a step that does not move is not evaluated
            if (used >= alloc || !budgetLeft()) { stop = true; break; }
            cur[d] = nv;
            const double f = eval(cur);
            ++used;
            if (f <= curF) { curF = f; }
            else { cur[d] = old; break; }
        }
        return k;
    };

    while (!stop && used < alloc && budgetLeft()) {
        const double last = curF;
        const long long usedStart = used;
        if (!impFlag) for (int d = 0; d < D; ++d) SR[d] *= u01();
        for (int i = 0; i < D && !stop; ++i) {
            const int d = dim[i];
            const int k = line(d, +1.0);
            if (k <= 1 && !stop) line(d, -1.0);
        }
        if (used == usedStart) break;                    // a sweep without any evaluation (only possible with "skip")
        impFlag = !(last <= curF);
    }
    X_[bi] = cur;
    FX_[bi] = curF;
}

// ============================================================================
//  round planning
// ============================================================================
void MLSHADESPA::startRound() {
    genRatio_ = (double)prob_->calls() / (double)max_evals_;
    long long cc = max_evals_ / rounds_;
    cc = std::max(cc, 12LL * NP_);
    long long ea = std::llround(cc / 2.0);
    ea -= ea % NP_;
    eaRound_ = ea;
    mmtsAlloc_ = ea;
    long long a = std::llround(0.5 * ea);
    a -= a % NP_;
    algFit_ = cutCap(a);
}

void MLSHADESPA::planAllocations() {
    const double alg = 0.5 * (double)eaRound_;
    if (firstRound_) {
        rawL_ = std::llround(alg / 3.0);
        rawA_ = rawL_;
        firstRound_ = false;
    } else {
        rawL_ = std::llround((1.0 - alpha_) * (double)lsPrev_ + alpha_ * alg * share_[0]);
        rawA_ = std::llround((1.0 - alpha_) * (double)anPrev_ + alpha_ * alg * share_[1]);
    }
    const double e = alg - (double)(rawL_ + rawA_);
    rawE_ = (e > 0.0) ? (long long)e : 0;

    // random split of the variables into three non-empty groups
    grp_.assign(D_, 0);
    for (int tries = 0;; ++tries) {
        int cnt[3] = {0, 0, 0};
        for (int d = 0; d < D_; ++d) { grp_[d] = randInt(3); ++cnt[grp_[d]]; }
        if (cnt[0] && cnt[1] && cnt[2]) break;
        if (D_ < 3 || tries > 1000) break;               // cannot (or practically cannot) be satisfied
    }
}

void MLSHADESPA::updateShares() {
    double imp[3] = {0, 0, 0};
    for (int i = 0; i < NP_; ++i) {
        imp[0] += fitBefore_[i] - fitLs_[i];
        imp[1] += fitLs_[i] - fitAn_[i];
        imp[2] += fitAn_[i] - FX_[i];
    }
    for (double& v : imp) { v /= NP_; if (!std::isfinite(v)) v = 0.0; }
    const long long al[3] = {allocL_, allocA_, allocE_};
    if (std::max(imp[0], std::max(imp[1], imp[2])) != 0.0) {
        double s = 0.0;
        for (int c = 0; c < 3; ++c) { imp[c] = (al[c] > 0) ? imp[c] / (double)al[c] : 0.0; s += imp[c]; }
        if (s > 0.0) {
            for (double& v : imp) v /= s;
            int idx[3] = {0, 1, 2};
            std::stable_sort(idx, idx + 3, [&](int a, int b) { return imp[a] < imp[b]; });
            double sm = 0.0;
            for (int c = 0; c < 2; ++c) { imp[idx[c]] = std::max(imp[idx[c]], min_share_); sm += imp[idx[c]]; }
            imp[idx[2]] = 1.0 - sm;
        } else {
            imp[0] = imp[1] = imp[2] = 1.0 / 3;
        }
    } else {
        imp[0] = imp[1] = imp[2] = 1.0 / 3;
    }
    for (int c = 0; c < 3; ++c) share_[c] = imp[c];
}

void MLSHADESPA::reducePopulation() {
    const long long nfes = prob_->calls();
    const double plan = std::round(((double)(min_np_ - maxNP_) / (lpsr_end_ * (double)max_evals_)) * (double)nfes + (double)maxNP_);
    const long long planNP = (long long)plan;
    if (NP_ <= planNP) return;
    long long red = NP_ - planNP;
    if (NP_ - red < min_np_) red = NP_ - min_np_;
    if (red <= 0) return;
    for (long long r = 0; r < red; ++r) {
        int w = 0;
        for (int i = 1; i < NP_; ++i) if (FX_[i] >= FX_[w]) w = i;   // last index among equal worst values
        X_.erase(X_.begin() + w);
        FX_.erase(FX_.begin() + w);
        stg_.erase(stg_.begin() + w);
        newFlag_.erase(newFlag_.begin() + w);
        CR_.erase(CR_.begin() + w);
        --NP_;
    }
    archNP_ = NP_;
    if ((int)arch_.size() > archNP_) {
        std::vector<int> pos(arch_.size());
        std::iota(pos.begin(), pos.end(), 0);
        std::shuffle(pos.begin(), pos.end(), rng_);
        std::vector<Vec> next;
        for (int k = 0; k < archNP_; ++k) next.push_back(std::move(arch_[pos[k]]));
        arch_.swap(next);
    }
    setPopulation(NP_);
}

// ============================================================================
//  one stage per call
// ============================================================================
void MLSHADESPA::one_iteration() {
    if (!prob_ || NP_ == 0 || !budgetLeft()) return;

    switch (stage_) {
    case kAll: {
        startRound();
        std::vector<int> all(D_);
        std::iota(all.begin(), all.end(), 0);
        runStage(kCompLshade, all, algFit_);
        fitBefore_ = FX_;
        stage_ = kLshade;
        break;
    }
    case kLshade: {
        planAllocations();
        allocL_ = cutCap(rawL_);
        lsPrev_ = allocL_;
        std::vector<int> g;
        for (int d = 0; d < D_; ++d) if (grp_[d] == 0) g.push_back(d);
        runStage(kCompLshade, g, allocL_);
        fitLs_ = FX_;
        stage_ = kAnde;
        break;
    }
    case kAnde: {
        allocA_ = cutCap(rawA_);
        anPrev_ = allocA_;
        std::vector<int> g;
        for (int d = 0; d < D_; ++d) if (grp_[d] == 1) g.push_back(d);
        runStage(kCompAnde, g, allocA_);
        fitAn_ = FX_;
        stage_ = kEade;
        break;
    }
    case kEade: {
        allocE_ = cutCap(rawE_);
        std::vector<int> g;
        for (int d = 0; d < D_; ++d) if (grp_[d] == 2) g.push_back(d);
        runStage(kCompEade, g, allocE_);
        if (budgetLeft()) updateShares();
        stage_ = kMmts;
        break;
    }
    case kMmts: {
        long long a = std::min<long long>(mmtsAlloc_, max_evals_ - prob_->calls());
        runMmts(a);
        if (budgetLeft()) reducePopulation();
        stage_ = kAll;
        break;
    }
    }

    updateStop(FX_);
    printBest();
}

// ============================================================================
//  end
// ============================================================================
void MLSHADESPA::end() {
    if (!end_local_refine_ || !prob_ || end_local_method_.empty() || best_x_.empty()) return;
    auto res = localSearch(end_local_method_, best_x_);
    if (!res.first.empty() && std::isfinite(res.second) && res.second < best_f_) {
        best_f_ = res.second;
        best_x_ = res.first;
    }
    printBest();
}

} // namespace optimsolution
