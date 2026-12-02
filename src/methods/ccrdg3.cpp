#include "ccrdg3.h"
#include "eigen_sym_fast.h"
#include "options.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <fstream>
#include <limits>
#include <numeric>

namespace optimsolution {

namespace {
const double kInf = std::numeric_limits<double>::infinity();

std::vector<int> sortedUnion(const std::vector<int>& a, const std::vector<int>& b) {
    std::vector<int> r;
    r.reserve(a.size() + b.size());
    std::set_union(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(r));
    return r;
}
}

// ============================================================================
//  configuration
// ============================================================================
void CCRDG3::configure(const MethodConfig& mc) {
    framework_ = mc.getStr("framework", framework_);
    for (char& c : framework_) c = (char)std::tolower((unsigned char)c);
    if (framework_ != "cbcc") framework_ = "cc";
    eps_n_          = std::max(1, mc.getInt("eps_n", eps_n_));
    sep_size_       = std::max(1, mc.getInt("sep_size", sep_size_));
    cycle_evals_    = std::max(1LL, (long long)mc.getDbl("cycle_evals", (double)cycle_evals_));
    cc_generations_ = std::max(1, mc.getInt("cc_generations", cc_generations_));
    sigma0_         = mc.getDbl("sigma0", sigma0_);
    dump_groups_    = mc.getStr("dump_groups", dump_groups_);
}

double CCRDG3::eval(const Vec& x) {
    if (!budgetLeft()) return kInf;
    double f = prob_->evaluate(x);
    if (std::isnan(f)) f = kInf;
    if (f < best_f_) { best_f_ = f; best_x_ = x; }
    return f;
}

// ============================================================================
//  RDG3.m / INTERACT.m
// ============================================================================
std::vector<int> CCRDG3::interact(const std::vector<int>& sub1, const std::vector<int>& sub2,
                                  const Vec& p1, double y1, std::vector<int>& xremain) {
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    Vec p2 = p1;
    for (int i : sub1) p2[i] = U[i];
    const double y2 = eval(p2);
    const double delta1 = y1 - y2;

    Vec p3 = p1, p4 = p2;
    for (int i : sub2) {
        const double mid = (U[i] + L[i]) / 2.0;
        p3[i] = mid;
        p4[i] = mid;
    }
    const double y3 = eval(p3);
    const double y4 = eval(p4);
    const double delta2 = y3 - y4;

    const double muM = DBL_EPSILON / 2.0;
    const double k = std::sqrt((double)D_) + 2.0;
    const double gamma = (k * muM) / (1.0 - k * muM);
    const double epsilon = gamma * (std::fabs(y1) + std::fabs(y2) + std::fabs(y3) + std::fabs(y4));

    if (std::fabs(delta1 - delta2) > epsilon) {
        if (sub2.size() == 1) return sortedUnion(sub1, sub2);
        const size_t h = sub2.size() / 2;
        std::vector<int> s21(sub2.begin(), sub2.begin() + h);
        std::vector<int> s22(sub2.begin() + h, sub2.end());
        std::vector<int> r1 = interact(sub1, s21, p1, y1, xremain);
        std::vector<int> r2 = interact(sub1, s22, p1, y1, xremain);
        return sortedUnion(r1, r2);
    }
    xremain.insert(xremain.end(), sub2.begin(), sub2.end());
    return sub1;
}

void CCRDG3::rdg3(std::vector<int>& seps, std::vector<std::vector<int>>& nonseps) {
    seps.clear();
    nonseps.clear();
    const Vec p1 = prob_->lb();
    const double y1 = eval(p1);

    std::vector<int> xremain(D_);
    std::iota(xremain.begin(), xremain.end(), 0);
    std::vector<int> sub1{0};
    std::vector<int> sub2(xremain.begin() + 1, xremain.end());

    while (!xremain.empty()) {
        xremain.clear();
        std::vector<int> sub1a = interact(sub1, sub2, p1, y1, xremain);
        if (sub1a.size() != sub1.size() && (int)sub1a.size() < eps_n_) {
            sub1 = sub1a;
            sub2 = xremain;
            if (xremain.empty()) { nonseps.push_back(sub1); break; }
        } else {
            if (sub1a.size() == 1) seps.push_back(sub1a[0]);
            else nonseps.push_back(sub1a);
            if (xremain.size() > 1) {
                sub1.assign(1, xremain[0]);
                xremain.erase(xremain.begin());
                sub2 = xremain;
            } else if (xremain.size() == 1) {
                seps.push_back(xremain[0]);
                break;
            }
        }
    }
}

// ============================================================================
//  CMA-ES (cmaes.m)
// ============================================================================
void CCRDG3::setupGroup(Group& g, const std::vector<int>& idx) {
    g.idx = idx;
    const int n = (int)idx.size();
    g.n = n;
    g.lambda = 4 + (int)std::floor(3.0 * std::log((double)n));
    const double muRaw = g.lambda / 2.0;
    g.mu = (int)std::floor(muRaw);
    g.w.assign(g.mu, 0.0);
    double s = 0.0;
    for (int i = 0; i < g.mu; ++i) { g.w[i] = std::log(muRaw + 0.5) - std::log((double)(i + 1)); s += g.w[i]; }
    double s2 = 0.0;
    for (double& v : g.w) { v /= s; s2 += v * v; }
    g.mueff = 1.0 / s2;
    const double N = n;
    g.cc = (4.0 + g.mueff / N) / (N + 4.0 + 2.0 * g.mueff / N);
    g.cs = (g.mueff + 2.0) / (N + g.mueff + 5.0);
    g.c1 = 2.0 / ((N + 1.3) * (N + 1.3) + g.mueff);
    g.cmu = std::min(1.0 - g.c1, 2.0 * (g.mueff - 2.0 + 1.0 / g.mueff) / ((N + 2.0) * (N + 2.0) + g.mueff));
    g.damps = 1.0 + 2.0 * std::max(0.0, std::sqrt((g.mueff - 1.0) / (N + 1.0)) - 1.0) + g.cs;
    g.chiN = std::sqrt(N) * (1.0 - 1.0 / (4.0 * N) + 1.0 / (21.0 * N * N));
    g.pc.assign(n, 0.0);
    g.ps.assign(n, 0.0);
    g.C.assign((size_t)n * n, 0.0);
    g.Zt.assign((size_t)n * n, 0.0);
    for (int i = 0; i < n; ++i) { g.C[(size_t)i * n + i] = 1.0; g.Zt[(size_t)i * n + i] = 1.0; }
    g.Dd.assign(n, 1.0);
    g.eigeneval = 0;
    g.counteval = 0;
}

void CCRDG3::eigenUpdate(Group& g) {
    const int n = g.n;
    g.eigeneval = g.counteval;
    // C = triu(C) + triu(C,1)'; C(Inf) = 0; C(NaN) = 0
    for (int i = 0; i < n; ++i)
        for (int j = i; j < n; ++j) {
            double v = g.C[(size_t)i * n + j];
            if (std::isinf(v) && v > 0) v = 0.0;      // C(C==Inf) = 0 (only +Inf, as the code)
            if (std::isnan(v)) v = 0.0;
            g.C[(size_t)i * n + j] = v;
            g.C[(size_t)j * n + i] = v;
        }
    std::vector<double> A = g.C, d, Zt;
    if (!fasteig::symEig(A, n, d, Zt)) return;      // QL did not converge: keep the previous B, D
    g.Zt.swap(Zt);
    for (int i = 0; i < n; ++i) g.Dd[i] = std::max(std::sqrt(std::fabs(d[i])), 1e-300);
}

bool CCRDG3::cmaesCall(Group& g, bool byEvals, long long maxFE, int maxGen, Vec& newBest, double& newVal) {
    const int n = g.n, lam = g.lambda, mu = g.mu;
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    Vec xm(n), sg(n);
    for (int j = 0; j < n; ++j) { xm[j] = xmean_[g.idx[j]]; sg[j] = sigma_[g.idx[j]]; }

    Vec x = xbest_;                              // context vector, fixed during the call
    std::vector<Vec> subx(lam, Vec(n));
    Vec val(lam), z(n), y(n), dz(n);
    std::vector<int> order(lam);
    Vec lastSub;
    double lastVal = kInf;
    bool any = false;
    long long FECount = 0;
    int GenCount = 0;

    while (byEvals ? (FECount < maxFE) : (GenCount < maxGen)) {
        if (!budgetLeft()) break;
        ++GenCount;
        int m = 0;
        for (int k = 0; k < lam; ++k) {
            if (!budgetLeft()) break;
            for (int i = 0; i < n; ++i) dz[i] = g.Dd[i] * N01_(rng_);
            std::fill(y.begin(), y.end(), 0.0);
            for (int i = 0; i < n; ++i) {              // y = B (D .* z)
                const double c = dz[i];
                const double* zi = &g.Zt[(size_t)i * n];
                for (int j = 0; j < n; ++j) y[j] += zi[j] * c;
            }
            Vec& s = subx[k];
            for (int j = 0; j < n; ++j) {
                const int d = g.idx[j];
                double v = xm[j] + sg[j] * y[j];
                if (v > U[d]) v = U[d];
                if (v < L[d]) v = L[d];
                s[j] = v;
                x[d] = v;
            }
            val[k] = eval(x);
            ++FECount;
            ++g.counteval;
            ++m;
        }
        if (m == 0) break;
        if (m < lam) {                               // generation cut by the budget: no update
            int b = 0;
            for (int k = 1; k < m; ++k) if (val[k] < val[b]) b = k;
            lastSub = subx[b];
            lastVal = val[b];
            any = true;
            break;
        }
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return val[a] < val[b]; });
        lastSub = subx[order[0]];
        lastVal = val[order[0]];
        any = true;

        // recombination
        Vec xold = xm;
        for (int j = 0; j < n; ++j) {
            double s = 0.0;
            for (int r = 0; r < mu; ++r) s += g.w[r] * subx[order[r]][j];
            xm[j] = s;
        }
        Vec dm(n);
        for (int j = 0; j < n; ++j) dm[j] = (xm[j] - xold[j]) / sg[j];
        // ps = (1-cs) ps + sqrt(cs(2-cs)mueff) invsqrtC dm,  invsqrtC = B diag(1/D) B^T
        Vec t(n, 0.0), r(n, 0.0);
        for (int i = 0; i < n; ++i) {
            const double* zi = &g.Zt[(size_t)i * n];
            double s = 0.0;
            for (int j = 0; j < n; ++j) s += zi[j] * dm[j];
            t[i] = s / g.Dd[i];
        }
        for (int i = 0; i < n; ++i) {
            const double* zi = &g.Zt[(size_t)i * n];
            const double c = t[i];
            for (int j = 0; j < n; ++j) r[j] += zi[j] * c;
        }
        const double csf = std::sqrt(g.cs * (2.0 - g.cs) * g.mueff);
        double psn2 = 0.0;
        for (int j = 0; j < n; ++j) { g.ps[j] = (1.0 - g.cs) * g.ps[j] + csf * r[j]; psn2 += g.ps[j] * g.ps[j]; }
        const double hsigDen = 1.0 - std::pow(1.0 - g.cs, 2.0 * (double)g.counteval / (double)lam);
        const bool hsig = (psn2 / hsigDen / (double)n) < (2.0 + 4.0 / (n + 1.0));
        const double ccf = std::sqrt(g.cc * (2.0 - g.cc) * g.mueff);
        for (int j = 0; j < n; ++j) g.pc[j] = (1.0 - g.cc) * g.pc[j] + (hsig ? ccf * dm[j] : 0.0);

        // C = (1-c1-cmu) C + c1 (pc pc' + (1-hsig) cc (2-cc) C) + cmu * artmp diag(w) artmp'
        std::vector<Vec> art(mu, Vec(n));
        for (int q = 0; q < mu; ++q)
            for (int j = 0; j < n; ++j) art[q][j] = (subx[order[q]][j] - xold[j]) / sg[j];
        const double keep = (1.0 - g.c1 - g.cmu) + (hsig ? 0.0 : g.c1 * g.cc * (2.0 - g.cc));
        for (int i = 0; i < n; ++i) {
            double* Ci = &g.C[(size_t)i * n];
            for (int j = i; j < n; ++j) {
                double s = 0.0;
                for (int q = 0; q < mu; ++q) s += g.w[q] * art[q][i] * art[q][j];
                Ci[j] = keep * Ci[j] + g.c1 * g.pc[i] * g.pc[j] + g.cmu * s;
            }
        }
        for (int i = 0; i < n; ++i)
            for (int j = i + 1; j < n; ++j) g.C[(size_t)j * n + i] = g.C[(size_t)i * n + j];

        // sigma = sigma * exp((cs/damps)(||ps||/chiN - 1))
        const double fac = std::exp((g.cs / g.damps) * (std::sqrt(psn2) / g.chiN - 1.0));
        for (int j = 0; j < n; ++j) sg[j] *= fac;

        if ((double)(g.counteval - g.eigeneval) > (double)lam / (g.c1 + g.cmu) / (double)n / 10.0)
            eigenUpdate(g);
    }

    for (int j = 0; j < n; ++j) { xmean_[g.idx[j]] = xm[j]; sigma_[g.idx[j]] = sg[j]; }
    if (!any) return false;
    newBest = xbest_;
    for (int j = 0; j < n; ++j) newBest[g.idx[j]] = lastSub[j];
    newVal = lastVal;
    return true;
}

// ============================================================================
//  init: decomposition + CC initialisation (cbcc.m / cmaescc.m)
// ============================================================================
void CCRDG3::init() {
    best_x_.clear();
    best_f_ = kInf;
    if (!prob_) return;
    D_ = prob_->dimension();
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();

    const long long c0 = prob_->calls();
    std::vector<int> seps;
    std::vector<std::vector<int>> nonseps;
    rdg3(seps, nonseps);
    dec_evals_ = prob_->calls() - c0;

    // grouping.m: separable variables in chunks of sep_size, before the non-separable groups
    groups_.clear();
    for (size_t s = 0; s < seps.size(); s += (size_t)sep_size_) {
        const size_t e = std::min(seps.size(), s + (size_t)sep_size_);
        groups_.emplace_back(seps.begin() + s, seps.begin() + e);
    }
    for (auto& g : nonseps) groups_.push_back(g);

    if (!dump_groups_.empty()) {
        std::ofstream os(dump_groups_);
        if (os) {
            os << "# ccrdg3 decomposition: " << groups_.size() << " groups, " << dec_evals_ << " evaluations\n";
            for (auto& g : groups_) {
                for (size_t i = 0; i < g.size(); ++i) os << (i ? " " : "") << (g[i] + 1);
                os << "\n";
            }
        }
    }

    G_.assign(groups_.size(), Group());
    int maxLam = 0;
    for (size_t i = 0; i < groups_.size(); ++i) {
        setupGroup(G_[i], groups_[i]);
        maxLam = std::max(maxLam, G_[i].lambda);
    }
    setPopulation(std::max(4, maxLam));

    xmean_.assign(D_, 0.0);
    sigma_.assign(D_, 0.0);
    for (int d = 0; d < D_; ++d) {
        xmean_[d] = L[d] + (U[d] - L[d]) / 2.0;
        sigma_[d] = sigma0_ * (U[d] - L[d]);
    }
    xbest_ = xmean_;
    bestval_ = eval(xbest_);
    acc_.assign(groups_.size(), 0.0);
    cycle_ = 0;

    Vec fx{best_f_};
    updateStop(fx);
    printBest();
}

// ============================================================================
//  one cycle per call
// ============================================================================
void CCRDG3::one_iteration() {
    if (!prob_ || G_.empty() || !budgetLeft()) return;
    ++cycle_;
    Vec nb;
    double nv = kInf;

    if (framework_ == "cbcc") {
        const double mx = *std::max_element(acc_.begin(), acc_.end());
        std::vector<int> idx;
        for (int i = 0; i < (int)acc_.size(); ++i) if (acc_[i] == mx) idx.push_back(i);
        for (int i : idx) {
            if (!budgetLeft()) break;
            if (!cmaesCall(G_[i], true, cycle_evals_, 0, nb, nv)) break;
            if (nv < bestval_) {
                double fitimp = 1.0;
                if (std::isfinite(bestval_) && bestval_ != 0.0) fitimp = (bestval_ - nv) / std::fabs(bestval_);
                acc_[i] = (acc_[i] + fitimp) / 2.0;
                xbest_ = nb;
                bestval_ = nv;
            } else {
                acc_[i] = acc_[i] / 2.0;
            }
        }
    } else {
        for (size_t i = 0; i < G_.size(); ++i) {
            if (!budgetLeft()) break;
            if (!cmaesCall(G_[i], false, 0, cc_generations_, nb, nv)) break;
            if (nv < bestval_) { xbest_ = nb; bestval_ = nv; }
        }
    }

    Vec fx{best_f_};
    updateStop(fx);
    printBest();
}

// ============================================================================
//  end
// ============================================================================
void CCRDG3::end() {
    if (!end_local_refine_ || !prob_ || end_local_method_.empty() || best_x_.empty()) return;
    auto res = localSearch(end_local_method_, best_x_);
    if (!res.first.empty() && std::isfinite(res.second) && res.second < best_f_) {
        best_f_ = res.second;
        best_x_ = res.first;
    }
    printBest();
}

} // namespace optimsolution
