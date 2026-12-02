#include "shadeils.h"
#include "init.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <deque>
#include <numeric>
#include <sstream>

namespace optimsolution {

// =============================================================================
//  Components
// =============================================================================
namespace shadeils_detail {

namespace {

inline void clipTo(Vec& x, const Vec& lb, const Vec& ub) {
    for (size_t i = 0; i < x.size(); ++i) {
        if (x[i] < lb[i]) x[i] = lb[i];
        if (x[i] > ub[i]) x[i] = ub[i];
    }
}

// numpy: improvement.argsort()[::-1] (ascending sort, reversed). A stable
// ascending sort is used, so ties come out in decreasing index order.
std::vector<int> argsortDesc(const Vec& v) {
    std::vector<int> idx(v.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return v[a] < v[b]; });
    std::reverse(idx.begin(), idx.end());
    return idx;
}

} // namespace

// mts.py: _mtsls_improve_dim() + mtsls()
LSResult mtsls1(const EvalFn& f, const Vec& x0, double f0, const Vec& lb, const Vec& ub,
                long long maxevals, Vec& SR, const std::vector<int>& firstOrder,
                double srInitFrac, const BudgetFn& budget) {
    const int D = (int)x0.size();
    LSResult cur{x0, f0, 0};
    Vec improvement(D, 0.0);

    // _mtsls_improve_dim(): returns the evaluations used; updates cur when
    // a strictly better point is found.
    auto improveDim = [&](int i) -> int {
        Vec ns = cur.x;
        ns[i] -= SR[i];
        clipTo(ns, lb, ub);
        double fn = f(ns);
        int ev = 1;
        if (fn < cur.f) {
            cur.f = fn;
            cur.x = ns;
        } else if (fn > cur.f) {
            ns = cur.x;
            ns[i] += 0.5 * SR[i];
            clipTo(ns, lb, ub);
            fn = f(ns);
            ++ev;
            if (fn < cur.f) {
                cur.f = fn;
                cur.x = ns;
            }
        }
        return ev;
    };

    long long total = 0;
    std::vector<int> dimSorted;
    int d = 0;
    if (total < maxevals && D > 0) {
        // First pass: every dimension once, in random order. As in the
        // reference this pass is not cut by the LS budget (it needs at most
        // 2 D evaluations); it does stop when the run budget is spent.
        for (int i : firstOrder) {
            if (!budget()) break;
            const double before = cur.f;
            total += improveDim(i);
            const double imp = std::max(before - cur.f, 0.0);
            improvement[i] = imp;
            if (!(imp > 0.0)) SR[i] /= 2;
        }
        dimSorted = argsortDesc(improvement);
        d = 0;
    }

    while (total < maxevals && D > 0 && budget()) {
        const int i = dimSorted[d];
        const double before = cur.f;
        total += improveDim(i);
        const double imp = std::max(before - cur.f, 0.0);
        improvement[i] = imp;
        const int nextD = (d + 1) % D;
        const int nextI = dimSorted[nextD];
        if (imp > 0.0) {
            if (improvement[i] < improvement[nextI]) dimSorted = argsortDesc(improvement);
        } else {
            SR[i] /= 2;
            d = nextD;
        }
    }

    // "Check lower value": exhausted step sizes go back to the initial one.
    for (int i = 0; i < D; ++i)
        if (SR[i] < 1e-15) SR[i] = srInitFrac * (ub[i] - lb[i]);

    cur.evals = total;
    return cur;
}

// -----------------------------------------------------------------------------
// L-BFGS-B (Byrd, Lu, Nocedal & Zhu, SIAM J. Sci. Comput. 16(5), 1995;
// version 3.0 subspace step of Morales & Nocedal, ACM TOMS 38(1), 2011), as
// called by the reference through scipy.optimize.fmin_l_bfgs_b with
// approx_grad = 1. Followed routine by routine (lbfgsb.f): cauchy() --
// generalized Cauchy point; cmprlb()/subsm() -- direct primal subspace
// minimization with the projection test of v3.0 and the v2.1 backtracking
// fallback; lnsrlb()/dcsrch()/dcstep() -- More-Thuente line search (ftol =
// 1e-3, gtol = 0.9, xtol = 0.1, at most 20 trials), stpmax = 1 at the first
// iteration; matupd() -- update skipped when s'y <= epsmch * (-g_old's);
// stopping tests sbgnrm <= pgtol and (f_old - f) <= factr*epsmch*max(|f_old|,
// |f|, 1); line-search failure -> memory refresh (or stop with no memory).
// All variables are bounded on both sides (box problems). The compact
// representation B = theta I - W M W' with W = [Y, theta S] is used with
// explicit 2k x 2k matrices (k <= m) instead of the Fortran code's
// Cholesky-factored middle matrices -- the same quantities, computed
// directly. Gradient: forward differences with absolute step eps
// (scipy approx_derivative '2-point' with abs_step = epsilon; backward where
// x + eps would leave the box); every f-and-g evaluation costs 1 + D
// evaluations, as in scipy. Unlike scipy (which checks maxfun only after a
// completed iteration) the evaluation cap is never exceeded.
// -----------------------------------------------------------------------------
namespace {

// Solve A x = b (n x n, row-major) by Gaussian elimination with partial
// pivoting; returns false when A is (numerically) singular.
bool solveDense(std::vector<double> A, std::vector<double>& b, int n) {
    for (int c = 0; c < n; ++c) {
        int piv = c;
        for (int r = c + 1; r < n; ++r)
            if (std::fabs(A[(size_t)r * n + c]) > std::fabs(A[(size_t)piv * n + c])) piv = r;
        const double a = A[(size_t)piv * n + c];
        if (!(std::fabs(a) > 0.0) || !std::isfinite(a)) return false;
        if (piv != c) {
            for (int j = 0; j < n; ++j) std::swap(A[(size_t)c * n + j], A[(size_t)piv * n + j]);
            std::swap(b[c], b[piv]);
        }
        for (int r = c + 1; r < n; ++r) {
            const double fct = A[(size_t)r * n + c] / a;
            if (fct == 0.0) continue;
            for (int j = c; j < n; ++j) A[(size_t)r * n + j] -= fct * A[(size_t)c * n + j];
            b[r] -= fct * b[c];
        }
    }
    for (int r = n - 1; r >= 0; --r) {
        double s = b[r];
        for (int j = r + 1; j < n; ++j) s -= A[(size_t)r * n + j] * b[j];
        b[r] = s / A[(size_t)r * n + r];
    }
    return true;
}

// MINPACK-2 dcstep (More & Thuente, ACM TOMS 20(3), 1994).
void dcstep(double& stx, double& fx, double& dx, double& sty, double& fy, double& dy,
            double& stp, double fp, double dp, bool& brackt, double stpmin, double stpmax) {
    const double p66 = 0.66;
    const double sgnd = dp * (dx / std::fabs(dx));
    double stpf;
    if (fp > fx) {
        const double theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
        const double s = std::max({std::fabs(theta), std::fabs(dx), std::fabs(dp)});
        double gamma = s * std::sqrt((theta / s) * (theta / s) - (dx / s) * (dp / s));
        if (stp < stx) gamma = -gamma;
        const double p = (gamma - dx) + theta;
        const double q = ((gamma - dx) + gamma) + dp;
        const double r = p / q;
        const double stpc = stx + r * (stp - stx);
        const double stpq = stx + ((dx / ((fx - fp) / (stp - stx) + dx)) / 2.0) * (stp - stx);
        if (std::fabs(stpc - stx) < std::fabs(stpq - stx)) stpf = stpc;
        else stpf = stpc + (stpq - stpc) / 2.0;
        brackt = true;
    } else if (sgnd < 0.0) {
        const double theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
        const double s = std::max({std::fabs(theta), std::fabs(dx), std::fabs(dp)});
        double gamma = s * std::sqrt((theta / s) * (theta / s) - (dx / s) * (dp / s));
        if (stp > stx) gamma = -gamma;
        const double p = (gamma - dp) + theta;
        const double q = ((gamma - dp) + gamma) + dx;
        const double r = p / q;
        const double stpc = stp + r * (stx - stp);
        const double stpq = stp + (dp / (dp - dx)) * (stx - stp);
        if (std::fabs(stpc - stp) > std::fabs(stpq - stp)) stpf = stpc;
        else stpf = stpq;
        brackt = true;
    } else if (std::fabs(dp) < std::fabs(dx)) {
        const double theta = 3.0 * (fx - fp) / (stp - stx) + dx + dp;
        const double s = std::max({std::fabs(theta), std::fabs(dx), std::fabs(dp)});
        double gamma = s * std::sqrt(std::max(0.0, (theta / s) * (theta / s) - (dx / s) * (dp / s)));
        if (stp > stx) gamma = -gamma;
        const double p = (gamma - dp) + theta;
        const double q = (gamma + (dx - dp)) + gamma;
        const double r = p / q;
        double stpc;
        if (r < 0.0 && gamma != 0.0) stpc = stp + r * (stx - stp);
        else if (stp > stx) stpc = stpmax;
        else stpc = stpmin;
        const double stpq = stp + (dp / (dp - dx)) * (stx - stp);
        if (brackt) {
            if (std::fabs(stpc - stp) < std::fabs(stpq - stp)) stpf = stpc;
            else stpf = stpq;
            if (stp > stx) stpf = std::min(stp + p66 * (sty - stp), stpf);
            else stpf = std::max(stp + p66 * (sty - stp), stpf);
        } else {
            if (std::fabs(stpc - stp) > std::fabs(stpq - stp)) stpf = stpc;
            else stpf = stpq;
            stpf = std::min(stpmax, stpf);
            stpf = std::max(stpmin, stpf);
        }
    } else {
        if (brackt) {
            const double theta = 3.0 * (fp - fy) / (sty - stp) + dy + dp;
            const double s = std::max({std::fabs(theta), std::fabs(dy), std::fabs(dp)});
            double gamma = s * std::sqrt((theta / s) * (theta / s) - (dy / s) * (dp / s));
            if (stp > sty) gamma = -gamma;
            const double p = (gamma - dp) + theta;
            const double q = ((gamma - dp) + gamma) + dy;
            const double r = p / q;
            stpf = stp + r * (sty - stp);
        } else if (stp > stx) {
            stpf = stpmax;
        } else {
            stpf = stpmin;
        }
    }
    if (fp > fx) {
        sty = stp; fy = fp; dy = dp;
    } else {
        if (sgnd < 0.0) { sty = stx; fy = fx; dy = dx; }
        stx = stp; fx = fp; dx = dp;
    }
    stp = stpf;
}

// MINPACK-2 dcsrch, as a small state machine: start() once, then step()
// after every function/derivative evaluation at stp.
struct Dcsrch {
    double ftol, gtol, xtol, stpmin, stpmax;
    bool brackt{false};
    int stage{1};
    double finit{0}, ginit{0}, gtest{0}, width{0}, width1{0};
    double stx{0}, fx{0}, gx{0}, sty{0}, fy{0}, gy{0}, stmin{0}, stmax{0};

    void start(double f, double g, double stp) {
        brackt = false; stage = 1;
        finit = f; ginit = g; gtest = ftol * ginit;
        width = stpmax - stpmin; width1 = width / 0.5;
        stx = 0.0; fx = finit; gx = ginit;
        sty = 0.0; fy = finit; gy = ginit;
        stmin = 0.0; stmax = stp + 4.0 * stp;
    }
    // Returns true when the search is finished (convergence or a warning);
    // otherwise stp holds the next trial step.
    bool step(double f, double g, double& stp) {
        const double xtrapl = 1.1, xtrapu = 4.0;
        const double ftest = finit + stp * gtest;
        if (stage == 1 && f <= ftest && g >= 0.0) stage = 2;
        if (brackt && (stp <= stmin || stp >= stmax)) return true;              // rounding errors
        if (brackt && stmax - stmin <= xtol * stmax) return true;               // xtol test
        if (stp == stpmax && f <= ftest && g <= gtest) return true;             // stp = stpmax
        if (stp == stpmin && (f > ftest || g >= gtest)) return true;            // stp = stpmin
        if (f <= ftest && std::fabs(g) <= gtol * (-ginit)) return true;         // convergence
        if (stage == 1 && f <= fx && f > ftest) {
            double fm = f - stp * gtest, fxm = fx - stx * gtest, fym = fy - sty * gtest;
            double gm = g - gtest, gxm = gx - gtest, gym = gy - gtest;
            dcstep(stx, fxm, gxm, sty, fym, gym, stp, fm, gm, brackt, stmin, stmax);
            fx = fxm + stx * gtest; fy = fym + sty * gtest;
            gx = gxm + gtest; gy = gym + gtest;
        } else {
            dcstep(stx, fx, gx, sty, fy, gy, stp, f, g, brackt, stmin, stmax);
        }
        if (brackt) {
            if (std::fabs(sty - stx) >= 0.66 * width1) stp = stx + 0.5 * (sty - stx);
            width1 = width;
            width = std::fabs(sty - stx);
        }
        if (brackt) {
            stmin = std::min(stx, sty); stmax = std::max(stx, sty);
        } else {
            stmin = stp + xtrapl * (stp - stx); stmax = stp + xtrapu * (stp - stx);
        }
        stp = std::max(stp, stpmin);
        stp = std::min(stp, stpmax);
        if ((brackt && (stp <= stmin || stp >= stmax)) || (brackt && stmax - stmin <= xtol * stmax))
            stp = stx;
        return false;
    }
};

} // namespace

LSResult lbfgsb(const EvalFn& f, const Vec& x0, double f0, const Vec& lb, const Vec& ub,
                long long maxevals, const LbfgsbOptions& opt, const BudgetFn& budget) {
    const int n = (int)x0.size();
    const double epsmch = std::numeric_limits<double>::epsilon();
    const double tol = opt.factr * epsmch;
    long long evals = 0;
    auto canEval = [&]() { return evals < maxevals && budget(); };

    // Best point with a known value, returned at the end.
    Vec bestX = x0;
    double bestF = f0;
    auto consider = [&](const Vec& x, double fv) { if (fv < bestF) { bestF = fv; bestX = x; } };

    // f and forward-difference g at x; false if the budget ran out.
    auto funcGrad = [&](const Vec& x, double& fv, Vec& g, bool fKnown) -> bool {
        if (!fKnown) {
            if (!canEval()) return false;
            ++evals;
            fv = f(x);
            if (!std::isfinite(fv)) return false;
            consider(x, fv);
        }
        g.assign(n, 0.0);
        Vec xt = x;
        for (int i = 0; i < n; ++i) {
            if (!canEval()) return false;
            double h = opt.eps;
            if (x[i] + h > ub[i]) h = -h;
            xt[i] = x[i] + h;
            ++evals;
            const double fi = f(xt);
            xt[i] = x[i];
            if (!std::isfinite(fi)) return false;
            g[i] = (fi - fv) / h;
        }
        return true;
    };
    auto dot = [](const Vec& a, const Vec& b) {
        double s = 0.0;
        for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
        return s;
    };

    // ---- initial point (projected onto the box, as in active()) ----
    Vec x = x0;
    clipTo(x, lb, ub);
    double fx = f0;
    const bool f0Valid = (x == x0) && std::isfinite(f0);
    Vec g;
    if (!funcGrad(x, fx, g, f0Valid)) return {bestX, bestF, evals};

    auto projGradNorm = [&](const Vec& xc, const Vec& gc) {   // projgr()
        double s = 0.0;
        for (int i = 0; i < n; ++i) {
            double gi = gc[i];
            if (gi < 0.0) gi = std::max(xc[i] - ub[i], gi);
            else          gi = std::min(xc[i] - lb[i], gi);
            s = std::max(s, std::fabs(gi));
        }
        return s;
    };
    if (projGradNorm(x, g) <= opt.pgtol) return {bestX, bestF, evals};

    std::deque<Vec> S, Y;
    double theta = 1.0;
    int iter = 0;

    while (canEval()) {
        const int k = (int)S.size();
        const int k2 = 2 * k;

        // ---- middle matrix M = [[-D, L'], [L, theta S'S]]^{-1} ----
        std::vector<double> M((size_t)k2 * k2, 0.0);
        if (k > 0) {
            std::vector<double> Minv((size_t)k2 * k2, 0.0);
            for (int a = 0; a < k; ++a) {
                for (int b = 0; b < k; ++b) {
                    const double sy = dot(S[a], Y[b]);
                    if (a == b) Minv[(size_t)a * k2 + b] = -sy;               // -D
                    if (a > b) {                                               // L_ab = s_a'y_b, a > b
                        Minv[(size_t)(k + a) * k2 + b] = sy;                   // L
                        Minv[(size_t)b * k2 + (k + a)] = sy;                   // L'
                    }
                    Minv[(size_t)(k + a) * k2 + (k + b)] = theta * dot(S[a], S[b]);
                }
            }
            bool ok = true;
            for (int c = 0; c < k2 && ok; ++c) {
                std::vector<double> e(k2, 0.0);
                e[c] = 1.0;
                ok = solveDense(Minv, e, k2);
                for (int r = 0; r < k2; ++r) M[(size_t)r * k2 + c] = e[r];
            }
            if (!ok) { S.clear(); Y.clear(); theta = 1.0; continue; }
        }
        auto wrow = [&](int i, Vec& w) {          // row i of W = [Y, theta S]
            w.resize(k2);
            for (int j = 0; j < k; ++j) { w[j] = Y[j][i]; w[k + j] = theta * S[j][i]; }
        };
        auto Mmul = [&](const Vec& v) {
            Vec r(k2, 0.0);
            for (int a = 0; a < k2; ++a) {
                double s = 0.0;
                for (int b = 0; b < k2; ++b) s += M[(size_t)a * k2 + b] * v[b];
                r[a] = s;
            }
            return r;
        };

        // ---- generalized Cauchy point (cauchy()) ----
        Vec xc = x, d(n, 0.0), p(k2, 0.0), c(k2, 0.0), wb;
        std::vector<int> iwhere(n, 0);
        std::vector<std::pair<double, int>> brk;
        double f1 = 0.0;
        bool anyMove = false;
        for (int i = 0; i < n; ++i) {
            const double neggi = -g[i];
            const double tl = x[i] - lb[i], tu = ub[i] - x[i];
            const bool xlower = tl <= 0.0, xupper = tu <= 0.0;
            int iw = 0;
            if (xlower) { if (neggi <= 0.0) iw = 1; }
            else if (xupper) { if (neggi >= 0.0) iw = 2; }
            else if (std::fabs(neggi) <= 0.0) iw = -3;
            iwhere[i] = iw;
            if (iw != 0 && iw != -1) { d[i] = 0.0; continue; }
            d[i] = neggi;
            f1 -= neggi * neggi;
            if (k > 0) { wrow(i, wb); for (int j = 0; j < k2; ++j) p[j] += wb[j] * neggi; }
            if (neggi < 0.0) brk.push_back({tl / (-neggi), i});
            else if (neggi > 0.0) brk.push_back({tu / neggi, i});
            if (neggi != 0.0) anyMove = true;
        }
        if (anyMove) {
            double f2 = -theta * f1;
            const double f2org = f2;
            if (k > 0) { const Vec Mp = Mmul(p); f2 -= dot(p, Mp); }
            if (!(f2 > 0.0)) f2 = std::max(epsmch * f2org, 1e-300);
            double dtm = -f1 / f2, tsum = 0.0, tj0 = 0.0;
            std::stable_sort(brk.begin(), brk.end(),
                             [](const std::pair<double, int>& a, const std::pair<double, int>& b) { return a.first < b.first; });
            int nleft = (int)brk.size();
            const int nbreak = nleft;
            bool allFixed = false;
            for (int t = 0; t < nbreak; ++t) {
                const double tj = brk[t].first;
                const int ibp = brk[t].second;
                const double dt = tj - tj0;
                if (dtm < dt) break;
                tsum += dt;
                --nleft;
                const double dibp = d[ibp];
                d[ibp] = 0.0;
                double zibp;
                if (dibp > 0.0) { zibp = ub[ibp] - x[ibp]; xc[ibp] = ub[ibp]; iwhere[ibp] = 2; }
                else            { zibp = lb[ibp] - x[ibp]; xc[ibp] = lb[ibp]; iwhere[ibp] = 1; }
                if (nleft == 0 && nbreak == n) { dtm = dt; allFixed = true; break; }
                const double dibp2 = dibp * dibp;
                f1 = f1 + dt * f2 + dibp2 - theta * dibp * zibp;
                f2 = f2 - theta * dibp2;
                if (k > 0) {
                    for (int j = 0; j < k2; ++j) c[j] += dt * p[j];
                    wrow(ibp, wb);
                    const Vec v = Mmul(wb);
                    const double wmc = dot(c, v), wmp = dot(p, v), wmw = dot(wb, v);
                    for (int j = 0; j < k2; ++j) p[j] -= dibp * wb[j];
                    f1 += dibp * wmc;
                    f2 += 2.0 * dibp * wmp - dibp2 * wmw;
                }
                f2 = std::max(epsmch * f2org, f2);
                tj0 = tj;
                if (nleft > 0) dtm = -f1 / f2;
                else dtm = 0.0;   // box problem: every moving variable had a breakpoint
            }
            if (!allFixed) {
                if (dtm <= 0.0) dtm = 0.0;
                tsum += dtm;
                for (int i = 0; i < n; ++i) if (d[i] != 0.0) xc[i] = x[i] + tsum * d[i];
            }
            if (k > 0) for (int j = 0; j < k2; ++j) c[j] += dtm * p[j];
        }

        // ---- subspace minimization (cmprlb(), subsm()) ----
        Vec xbar = xc;
        if (k > 0) {
            std::vector<int> fr;
            for (int i = 0; i < n; ++i) if (iwhere[i] <= 0) fr.push_back(i);
            if (!fr.empty()) {
                const Vec Mc = Mmul(c);
                // reduced gradient rhat = Z'(g + theta (xc - x) - W M c)
                Vec rhat(fr.size());
                Vec Wu(k2, 0.0);
                std::vector<double> A((size_t)k2 * k2, 0.0);
                for (size_t t = 0; t < fr.size(); ++t) {
                    const int i = fr[t];
                    wrow(i, wb);
                    rhat[t] = g[i] + theta * (xc[i] - x[i]) - dot(wb, Mc);
                    for (int a = 0; a < k2; ++a) {
                        Wu[a] += wb[a] * rhat[t];
                        for (int b = 0; b < k2; ++b) A[(size_t)a * k2 + b] += wb[a] * wb[b];
                    }
                }
                // d_u = -(1/theta) rhat - (1/theta^2) Z'W (I - (1/theta) M W'ZZ'W)^{-1} M W'Z rhat
                Vec rhs = Mmul(Wu);
                std::vector<double> N((size_t)k2 * k2, 0.0);
                for (int a = 0; a < k2; ++a)
                    for (int b = 0; b < k2; ++b) {
                        double s = 0.0;
                        for (int q = 0; q < k2; ++q) s += M[(size_t)a * k2 + q] * A[(size_t)q * k2 + b];
                        N[(size_t)a * k2 + b] = (a == b ? 1.0 : 0.0) - s / theta;
                    }
                if (solveDense(N, rhs, k2)) {
                    Vec du(fr.size());
                    for (size_t t = 0; t < fr.size(); ++t) {
                        wrow(fr[t], wb);
                        du[t] = -rhat[t] / theta - dot(wb, rhs) / (theta * theta);
                    }
                    // v3.0: try the projection of the Newton point.
                    bool hit = false;
                    for (size_t t = 0; t < fr.size(); ++t) {
                        const int i = fr[t];
                        double xi = std::max(lb[i], xc[i] + du[t]);
                        xi = std::min(ub[i], xi);
                        xbar[i] = xi;
                        if (xi == lb[i] || xi == ub[i]) hit = true;
                    }
                    if (hit) {
                        double ddp = 0.0;
                        for (int i = 0; i < n; ++i) ddp += (xbar[i] - x[i]) * g[i];
                        if (ddp > 0.0) {
                            // v2.1 backtracking to the feasible region.
                            xbar = xc;
                            double alpha = 1.0, temp1 = alpha;
                            int ibd = -1;
                            for (size_t t = 0; t < fr.size(); ++t) {
                                const int i = fr[t];
                                const double dk = du[t];
                                if (dk < 0.0) {
                                    const double temp2 = lb[i] - xbar[i];
                                    if (temp2 >= 0.0) temp1 = 0.0;
                                    else if (dk * alpha < temp2) temp1 = temp2 / dk;
                                } else if (dk > 0.0) {
                                    const double temp2 = ub[i] - xbar[i];
                                    if (temp2 <= 0.0) temp1 = 0.0;
                                    else if (dk * alpha > temp2) temp1 = temp2 / dk;
                                }
                                if (temp1 < alpha) { alpha = temp1; ibd = (int)t; }
                            }
                            if (alpha < 1.0 && ibd >= 0) {
                                const int i = fr[ibd];
                                if (du[ibd] > 0.0) xbar[i] = ub[i];
                                else if (du[ibd] < 0.0) xbar[i] = lb[i];
                                du[ibd] = 0.0;
                            }
                            for (size_t t = 0; t < fr.size(); ++t) xbar[fr[t]] += alpha * du[t];
                        }
                    }
                }
            }
        }

        // ---- line search along d = xbar - x (lnsrlb()) ----
        Vec dir(n);
        bool nonzero = false;
        for (int i = 0; i < n; ++i) { dir[i] = xbar[i] - x[i]; if (dir[i] != 0.0) nonzero = true; }
        const double gdold = dot(g, dir);
        if (!nonzero || !(gdold < 0.0)) {     // no descent direction (info = -4)
            if (k == 0) break;
            S.clear(); Y.clear(); theta = 1.0;
            continue;
        }
        double stpmx = 1e10;
        if (iter == 0) {
            stpmx = 1.0;
        } else {
            for (int i = 0; i < n; ++i) {
                const double a1 = dir[i];
                if (a1 < 0.0) {
                    const double a2 = lb[i] - x[i];
                    if (a2 >= 0.0) stpmx = 0.0;
                    else if (a1 * stpmx < a2) stpmx = a2 / a1;
                } else if (a1 > 0.0) {
                    const double a2 = ub[i] - x[i];
                    if (a2 <= 0.0) stpmx = 0.0;
                    else if (a1 * stpmx > a2) stpmx = a2 / a1;
                }
            }
        }
        double stp = std::min(1.0, stpmx);   // box problem: stp = 1
        Dcsrch ls{1e-3, 0.9, 0.1, 0.0, stpmx};
        ls.start(fx, gdold, stp);
        Vec xt(n), gt;
        double ft = fx, gdt = gdold;
        bool done = false, failed = false, outOfBudget = false;
        for (int trial = 0; trial < 20; ++trial) {
            for (int i = 0; i < n; ++i) xt[i] = (stp == 1.0) ? xbar[i] : stp * dir[i] + x[i];
            if (!funcGrad(xt, ft, gt, false)) { outOfBudget = true; break; }
            gdt = dot(gt, dir);
            if (ls.step(ft, gdt, stp)) { done = true; break; }
        }
        if (outOfBudget) break;
        if (!done) failed = true;
        if (failed) {   // restore the previous iterate; refresh or stop
            if (k == 0) break;
            S.clear(); Y.clear(); theta = 1.0;
            continue;
        }

        // ---- new iterate ----
        ++iter;
        const double fold = fx;
        Vec s(n), y(n);
        for (int i = 0; i < n; ++i) { s[i] = xt[i] - x[i]; y[i] = gt[i] - g[i]; }
        x = xt; fx = ft; g = gt;
        if (projGradNorm(x, g) <= opt.pgtol) break;
        const double ddum = std::max({std::fabs(fold), std::fabs(fx), 1.0});
        if ((fold - fx) <= tol * ddum) break;
        // matupd(): skip unless s'y > epsmch * (-g_old's)
        const double rr = dot(y, y);
        const double dr = (gdt - gdold) * stp;
        const double dd = -gdold * stp;
        if (dr > epsmch * dd) {
            if ((int)S.size() == opt.m) { S.pop_front(); Y.pop_front(); }
            S.push_back(std::move(s));
            Y.push_back(std::move(y));
            theta = rr / dr;
        }
    }

    consider(x, fx);
    return {bestX, bestF, evals};
}

} // namespace shadeils_detail

using shadeils_detail::LSResult;

// =============================================================================
//  PoolLast
// =============================================================================
void SHADEILS::PoolLast::reset(std::mt19937_64& rng) {
    first = options;
    std::shuffle(first.begin(), first.end(), rng);   // permutation(...).tolist()
    imp.assign(options.size(), 0.0);
    current = -1;
}

int SHADEILS::PoolLast::indexOf(int method) const {
    for (size_t k = 0; k < options.size(); ++k)
        if (options[k] == method) return (int)k;
    return -1;
}

int SHADEILS::PoolLast::update(std::mt19937_64& rng) const {
    bool allZero = true;
    for (double v : imp) if (v != 0.0) { allZero = false; break; }
    if (allZero) {   // deviation (b): the reference breaks into ipdb here
        std::uniform_int_distribution<int> U(0, (int)options.size() - 1);
        return options[U(rng)];
    }
    // ls_selection = py3: np.argsort(dict_values) is argsort of a 0-d array
    // under Python 3 -> [0] -> always the first method of the list.
    if (codeSelection) return options[0];
    // ls_selection = best: argsort(values)[-1], the largest; among equal
    // maxima the last one.
    int best = 0;
    for (int k = 1; k < (int)imp.size(); ++k)
        if (imp[k] >= imp[best]) best = k;
    return options[best];
}

int SHADEILS::PoolLast::getNew(std::mt19937_64& rng) {
    if (!first.empty()) {
        const int m = first.back();
        first.pop_back();
        return m;
    }
    if (current < 0) current = update(rng);
    return current;
}

void SHADEILS::PoolLast::improvement(int method, double r, std::mt19937_64& rng) {
    if (r < 0.0) return;
    const int k = indexOf(method);
    if (k < 0) return;
    const double previous = imp[k];
    imp[k] = r;
    if (!first.empty()) return;
    if (current < 0) current = update(rng);
    else if (r == 0.0 || r < previous) current = update(rng);
}

// =============================================================================
//  SHADEILS
// =============================================================================
void SHADEILS::configure(const MethodConfig& mc) {
    // population = 0 (or unset): the paper's popsize = 100 (Table I).
    const int popCfg = mc.getInt("population", 0);
    pop_ = (popCfg > 3) ? popCfg : 100;

    variant_ = mc.getStr("variant", variant_);
    for (char& c : variant_) c = (char)std::tolower((unsigned char)c);
    if (variant_ != "paper") variant_ = "code";

    shade_H_cfg_              = mc.getInt("shade_H", shade_H_cfg_);
    fe_de_cfg_                = (long long)mc.getDbl("fe_de", (double)fe_de_cfg_);
    fe_ls_global_cfg_         = (long long)mc.getDbl("fe_ls_global", (double)fe_ls_global_cfg_);
    fe_ls_local_cfg_          = (long long)mc.getDbl("fe_ls_local", (double)fe_ls_local_cfg_);
    global_ls_every_iter_cfg_ = mc.getInt("global_ls_every_iter", global_ls_every_iter_cfg_);
    threshold_cfg_            = mc.getDbl("threshold", threshold_cfg_);
    restart_n_                = std::max(1, mc.getInt("restart_n", restart_n_));
    restart_perturb_          = mc.getDbl("restart_perturb", restart_perturb_);
    sr_init_frac_             = mc.getDbl("mts_sr_init", sr_init_frac_);
    ls_methods_               = mc.getStr("ls_methods", ls_methods_);
    auto lowerStr = [&](const char* key) {
        std::string v = mc.getStr(key, "");
        for (char& ch : v) ch = (char)std::tolower((unsigned char)ch);
        v.erase(std::remove_if(v.begin(), v.end(), [](unsigned char ch) { return std::isspace(ch); }), v.end());
        return v;
    };
    ls_selection_cfg_ = lowerStr("ls_selection");
    inject_cfg_       = lowerStr("inject");
    archive_cfg_      = lowerStr("archive");
    start_                    = mc.getStr("start", start_);
    for (char& c : start_) c = (char)std::tolower((unsigned char)c);
    lbfgs_opt_.m              = std::max(1, mc.getInt("lbfgs_m", lbfgs_opt_.m));
    lbfgs_opt_.eps            = mc.getDbl("lbfgs_eps", lbfgs_opt_.eps);
    lbfgs_opt_.pgtol          = mc.getDbl("lbfgs_pgtol", lbfgs_opt_.pgtol);
    lbfgs_opt_.factr          = mc.getDbl("lbfgs_factr", lbfgs_opt_.factr);
}

double SHADEILS::eval(const Vec& x) {
    // Budget guard (same convention as CCDG2::safeEval()): once max_evals is
    // spent, candidates are not evaluated and count as +inf (rejected).
    if (!budgetLeft()) return std::numeric_limits<double>::infinity();
    double f = prob_->evaluate(x);
    if (!std::isfinite(f)) f = std::numeric_limits<double>::infinity();
    if (f < best_f_) { best_f_ = f; best_x_ = x; }
    return f;
}

double SHADEILS::ratio(double before, double after) const {
    // get_ratio_improvement(); |before| instead of before, see deviation (e).
    if (before == 0.0 || !std::isfinite(before) || !std::isfinite(after)) return 0.0;
    return (before - after) / std::fabs(before);
}

void SHADEILS::resetLS() {
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    const int D = prob_->dimension();
    SR_global_.assign(D, 0.0);
    for (int i = 0; i < D; ++i) SR_global_[i] = sr_init_frac_ * (U[i] - L[i]);
    SR_local_ = SR_global_;
}

void SHADEILS::resetPopulation() {
    const int NP = pop_;
    Initializer initSampler;
    initSampler.configure(initopt_);
    X_ = initSampler.samplePopulation(*prob_, rng_, NP);
    FX_.assign(NP, std::numeric_limits<double>::infinity());
    for (int i = 0; i < NP; ++i) FX_[i] = eval(X_[i]);
    const int H = (int)memF_.size();
    memF_.assign(H, 0.5);
    memCR_.assign(H, 0.5);
}

void SHADEILS::adoptBestOfPopulation() {
    const int b = (int)(std::min_element(FX_.begin(), FX_.end()) - FX_.begin());
    cur_x_ = X_[b];
    cur_f_ = FX_[b];
}

void SHADEILS::runShade(long long fe) {
    const int NP = (int)X_.size();
    const int D = prob_->dimension();
    const int H = (int)memF_.size();
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();

    // applySHADE(): the current best replaces the population's best if it is
    // better (deviation (c): SHADE.improve()'s write into population[0]
    // without its fitness is not reproduced).
    if (inject_mode_ == "code") {
        // As the code: the FIXED slot bestId (index of the initial
        // population's best; ihshadels() never updates it) receives the
        // current best when it is better than that slot, and SHADE.improve()
        // then also writes it into population[0] without its fitness.
        const int b = (inject_slot_ >= 0 && inject_slot_ < NP) ? inject_slot_ : 0;
        if (cur_f_ < FX_[b]) { X_[b] = cur_x_; FX_[b] = cur_f_; }
        X_[0] = cur_x_;
    } else {
        // inject = fixed: the current best replaces the population's best
        // when better, with its true fitness.
        const int b = (int)(std::min_element(FX_.begin(), FX_.end()) - FX_.begin());
        if (cur_f_ < FX_[b]) { X_[b] = cur_x_; FX_[b] = cur_f_; }
    }

    std::vector<Vec> archive = X_;            // memory = population.tolist()
    const size_t memorySize = 2 * (size_t)NP;
    const double pmin = 2.0 / NP;
    const bool archiveParent = (archive_mode_ == "parent");
    int k = 0;                                 // restarts at 0 at every call (as the code)

    std::uniform_real_distribution<double> U01(0.0, 1.0);
    std::normal_distribution<double> N01(0.0, 1.0);
    std::uniform_int_distribution<int> UH(0, H - 1);

    std::vector<Vec> trial(NP, Vec(D));
    Vec Fv(NP), CRv(NP);
    std::vector<int> order(NP);
    Vec v(D);

    long long used = 0;
    while (used < fe && budgetLeft()) {
        // Ranking of the generation-start population (fitness is not
        // changed while the trials are built).
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return FX_[a] < FX_[b]; });

        for (int i = 0; i < NP; ++i) {
            const int r = UH(rng_);
            const double Fi  = memF_[r]  + 0.1 * N01(rng_);   // np.random.normal(meanF, 0.1)
            const double CRi = memCR_[r] + 0.1 * N01(rng_);   // np.random.normal(meanCR, 0.1)
            const double p = U01(rng_) * (0.2 - pmin) + pmin;

            int r1;
            {
                std::uniform_int_distribution<int> UR(0, NP - 2);
                r1 = UR(rng_);
                if (r1 >= i) ++r1;                             // uniform over [0,NP) \ {i}
            }
            int r2;
            {
                const int A = (int)archive.size();
                // uniform over [0,A) \ {i, r1}
                const int lo = std::min(i, r1), hi = std::max(i, r1);
                const int excluded = (lo < A ? 1 : 0) + (hi < A && hi != lo ? 1 : 0);
                std::uniform_int_distribution<int> UA(0, A - 1 - excluded);
                r2 = UA(rng_);
                if (lo < A && r2 >= lo) ++r2;
                if (hi < A && hi != lo && r2 >= hi) ++r2;
            }
            int maxbest = (int)(p * NP);
            if (maxbest < 1) maxbest = 1;
            std::uniform_int_distribution<int> UB(0, maxbest - 1);
            const int pbest = order[UB(rng_)];

            const Vec& xi = X_[i];
            const Vec& xb = X_[pbest];
            const Vec& x1 = X_[r1];
            const Vec& x2 = archive[r2];
            for (int j = 0; j < D; ++j) {
                v[j] = xi[j] + Fi * (xb[j] - xi[j]) + Fi * (x1[j] - x2[j]);
                // shade_clip(): out-of-box component -> midpoint with the parent
                if (v[j] < L[j]) v[j] = (xi[j] + L[j]) / 2.0;
                else if (v[j] > U[j]) v[j] = (xi[j] + U[j]) / 2.0;
            }
            Vec& u = trial[i];
            for (int j = 0; j < D; ++j) u[j] = (U01(rng_) < CRi) ? v[j] : xi[j];
            Fv[i] = Fi;
            CRv[i] = CRi;
        }

        Vec SF, SCR, W;
        for (int i = 0; i < NP; ++i) {
            const double fu = eval(trial[i]);
            if (fu <= FX_[i]) {
                if (fu < FX_[i]) {
                    // archive = code: the accepted trial (numpy view aliasing
                    // in SHADE.py, see shadeils.h); parent: the replaced parent.
                    archive.push_back(archiveParent ? X_[i] : trial[i]);
                    SF.push_back(Fv[i]);
                    SCR.push_back(CRv[i]);
                    W.push_back(FX_[i] - fu);
                }
                X_[i] = trial[i];
                FX_[i] = fu;
            }
        }
        used += NP;

        // limit_memory(): random subset of size 2 NP.
        if (archive.size() > memorySize) {
            std::shuffle(archive.begin(), archive.end(), rng_);
            archive.resize(memorySize);
        }

        // update_FCR(): weighted Lehmer mean (F) and weighted mean (CR).
        if (!SF.empty()) {
            double total = 0.0;
            for (double w : W) total += w;
            if (total > 0.0 && std::isfinite(total)) {
                double num = 0.0, den = 0.0, cr = 0.0;
                for (size_t t = 0; t < SF.size(); ++t) {
                    const double w = W[t] / total;
                    num += w * SF[t] * SF[t];
                    den += w * SF[t];
                    cr  += w * SCR[t];
                }
                double Fnew = (den != 0.0) ? num / den : memF_[k];
                Fnew = std::min(1.0, std::max(0.0, Fnew));
                cr = std::min(1.0, std::max(0.0, cr));
                memF_[k] = Fnew;
                memCR_[k] = cr;
                k = (k + 1) % H;
            }
        }
    }

    adoptBestOfPopulation();
}

LSResult SHADEILS::applyLS(int method, const Vec& x, double fx, long long fe, Vec& SR) {
    auto f = [this](const Vec& y) { return eval(y); };
    auto budget = [this]() { return budgetLeft(); };
    LSResult r;
    if (method == kMTS) {
        std::vector<int> perm(x.size());
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin(), perm.end(), rng_);
        r = shadeils_detail::mtsls1(f, x, fx, prob_->lb(), prob_->ub(), fe, SR, perm,
                                    sr_init_frac_, budget);
    } else {
        r = shadeils_detail::lbfgsb(f, x, fx, prob_->lb(), prob_->ub(), fe, lbfgs_opt_, budget);
    }
    // apply_localsearch(): keep the LS result only if it is not worse.
    if (!(r.f <= fx)) { r.x = x; r.f = fx; }
    return r;
}

void SHADEILS::restart() {
    const int NP = (int)X_.size();
    const int D = prob_->dimension();
    const Vec& L = prob_->lb();
    const Vec& U = prob_->ub();
    std::uniform_int_distribution<int> UP(0, NP - 1);
    std::uniform_real_distribution<double> UPert(-restart_perturb_, restart_perturb_);
    Vec xn = X_[UP(rng_)];
    for (int j = 0; j < D; ++j) {
        xn[j] += UPert(rng_) * (U[j] - L[j]);
        xn[j] = std::min(std::max(xn[j], L[j]), U[j]);
    }
    cur_x_ = xn;
    cur_f_ = eval(xn);

    resetPopulation();
    pool_global_.reset(rng_);
    pool_local_.reset(rng_);
    resetLS();
    num_worse_ = 0;
    ++num_restarts_;
}

void SHADEILS::init() {
    if (!prob_) return;
    const int D = prob_->dimension();
    if (D <= 0) return;

    best_x_.clear();
    best_f_ = std::numeric_limits<double>::infinity();
    num_worse_ = 0;
    num_restarts_ = 0;

    // ---- resolve the variant defaults ----
    const bool paper = (variant_ == "paper");
    const long long d50 = std::min<long long>(50LL * D, 25000LL);
    const long long d10 = std::min<long long>(10LL * D, 5000LL);
    fe_de_        = (fe_de_cfg_ > 0)        ? fe_de_cfg_        : (paper ? 25000LL : d50);
    fe_ls_global_ = (fe_ls_global_cfg_ > 0) ? fe_ls_global_cfg_ : (paper ? 25000LL : d50);
    fe_ls_local_  = (fe_ls_local_cfg_ > 0)  ? fe_ls_local_cfg_  : (paper ? 25000LL : d10);
    global_ls_every_iter_ = (global_ls_every_iter_cfg_ >= 0) ? (global_ls_every_iter_cfg_ != 0) : !paper;
    threshold_ = (threshold_cfg_ >= 0.0) ? threshold_cfg_ : (paper ? 0.05 : 0.01);
    // ls_selection: best (default, both variants -- the rule the published
    // results were obtained with, see shadeils.h (*3)) | py3 (alias: code).
    ls_selection_ = (ls_selection_cfg_ == "py3" || ls_selection_cfg_ == "code") ? "py3" : "best";
    archive_mode_ = (archive_cfg_ == "parent" || archive_cfg_ == "code") ? archive_cfg_ : (paper ? "parent" : "code");
    inject_mode_  = (inject_cfg_ == "fixed" || inject_cfg_ == "code") ? inject_cfg_ : (paper ? "fixed" : "code");

    // ---- LS methods ----
    methods_.clear();
    {
        std::string s = ls_methods_;
        for (char& c : s) c = (char)std::tolower((unsigned char)c);
        std::stringstream ss(s);
        std::string tok;
        while (std::getline(ss, tok, ',')) {
            tok.erase(std::remove_if(tok.begin(), tok.end(), [](unsigned char c) { return std::isspace(c); }), tok.end());
            int m = -1;
            if (tok == "mts" || tok == "mtsls1" || tok == "mts-ls1") m = kMTS;
            else if (tok == "grad" || tok == "lbfgsb" || tok == "l-bfgs-b" || tok == "lbfgs") m = kGrad;
            if (m >= 0 && std::find(methods_.begin(), methods_.end(), m) == methods_.end()) methods_.push_back(m);
        }
        if (methods_.empty()) methods_ = {kMTS, kGrad};
    }
    pool_global_.options = methods_;
    pool_local_.options = methods_;
    pool_global_.codeSelection = (ls_selection_ == "py3");
    pool_local_.codeSelection = (ls_selection_ == "py3");
    pool_global_.reset(rng_);
    pool_local_.reset(rng_);

    // ---- SHADE memory, MTS step sizes, population ----
    const int H = (shade_H_cfg_ > 0) ? shade_H_cfg_ : std::min(pop_, 100);
    memF_.assign(H, 0.5);
    memCR_.assign(H, 0.5);
    resetLS();
    resetPopulation();

    // Midpoint of the box (paper Alg. 1 line 2; code: initial_sol).
    if (start_ != "init") {
        Vec mid(D);
        for (int j = 0; j < D; ++j) mid[j] = 0.5 * (prob_->lb()[j] + prob_->ub()[j]);
        const double fm = eval(mid);
        const int b = (int)(std::min_element(FX_.begin(), FX_.end()) - FX_.begin());
        if (fm < FX_[b]) { X_[b] = mid; FX_[b] = fm; }
    }
    adoptBestOfPopulation();
    inject_slot_ = (int)(std::min_element(FX_.begin(), FX_.end()) - FX_.begin());

    // variant = paper: the LS on the initial solution, once (Alg. 1, line 3).
    if (!global_ls_every_iter_ && budgetLeft()) {
        const int mg = pool_global_.getNew(rng_);
        const double before = cur_f_;
        LSResult r = applyLS(mg, cur_x_, cur_f_, fe_ls_global_, SR_global_);
        pool_global_.improvement(mg, ratio(before, r.f), rng_);
        cur_x_ = std::move(r.x);
        cur_f_ = r.f;
    }

    updateStop(FX_);
    printBest();
}

void SHADEILS::one_iteration() {
    if (!prob_ || !budgetLeft() || X_.empty()) return;

    double previous = cur_f_;

    // 1. Global LS (variant = code: every iteration).
    if (global_ls_every_iter_) {
        previous = cur_f_;
        const int mg = pool_global_.getNew(rng_);
        LSResult r = applyLS(mg, cur_x_, cur_f_, fe_ls_global_, SR_global_);
        pool_global_.improvement(mg, ratio(previous, r.f), rng_);
        cur_x_ = std::move(r.x);
        cur_f_ = r.f;
    }
    if (!budgetLeft()) { updateStop(FX_); printBest(); return; }

    // 2. Local step sizes from the global ones; method of this iteration.
    SR_local_ = SR_global_;
    const int method = pool_local_.getNew(rng_);
    if (!global_ls_every_iter_) previous = cur_f_;

    // 3. SHADE.
    runShade(fe_de_);

    // 4. Local search on SHADE's best.
    if (budgetLeft()) {
        const double before = cur_f_;
        LSResult r = applyLS(method, cur_x_, cur_f_, fe_ls_local_, SR_local_);
        cur_x_ = std::move(r.x);
        cur_f_ = r.f;
        pool_local_.improvement(method, ratio(before, cur_f_), rng_);
    }

    // 5. Restart test.
    const double rimp = (previous == 0.0) ? 1.0
                       : (std::isfinite(previous) && std::isfinite(cur_f_)
                              ? (previous - cur_f_) / std::fabs(previous) : 0.0);
    if (rimp >= threshold_) {
        num_worse_ = 0;
    } else {
        ++num_worse_;
        if (method == kMTS) resetLS();   // reset_ls(dim, lower, upper, method)
    }
    if (num_worse_ >= restart_n_ && budgetLeft()) restart();

    updateStop(FX_);
    printBest();
}

void SHADEILS::end() {
    if (!end_local_refine_ || !prob_ || end_local_method_.empty() || best_x_.empty()) return;
    auto refinement = localSearch(end_local_method_, best_x_);
    if (refinement.second < best_f_) {
        best_f_ = refinement.second;
        best_x_ = refinement.first;
    }
    printBest();
}

} // namespace optimsolution
