#pragma once
// ----------------------------------------------------------------------------
// DIRECT / DIRECT-L core -- a C++ port of S. G. Johnson's cdirect.c from
// NLopt (MIT licence, see src/third_party/nlopt_cdirect/LICENSE.md):
//   D.R. Jones, C.D. Perttunen, B.E. Stuckman, "Lipschitzian optimization
//   without the Lipschitz constant", J. Optim. Theory Appl. 79 (1993) 157-181.
//   J.M. Gablonsky, C.T. Kelley, "A locally-biased form of the DIRECT
//   algorithm", J. Global Optim. 21 (2001) 27-37.
//
// The search runs in the unit cube [0,1]^n (cdirect() scaling). Rectangles
// are kept sorted by (diameter, f, age) -- std::set in place of NLopt's
// red-black tree, with the same comparison -- and every step follows
// cdirect.c: rect_diameter (rounded to float), divide_rect (EQUAL_SIDE_TOL =
// 5e-2, trisection of the longest sides in increasing order of
// min(f(c - d e_i), f(c + d e_i))), convex_hull (Andrew's monotone chain with
// the same handling of equal points and the same "performance hack"),
// divide_good_rects (Jones' epsilon test, the retry with epsilon = 0 and the
// fallback "largest rectangle with smallest f").
//   which_alg = which_diam + 3 which_div + 9 which_opt (NLopt numbering):
//     0  = NLOPT_GN_DIRECT    (Jones diameter, Jones division, all hull points)
//     13 = NLOPT_GN_DIRECT_L  (Gablonsky diameter and division, one point per
//                              group of equal points)
//   The randomised options (which_div = 2, which_opt = 2) are not ported.
// The objective callback returns false when the evaluation budget is used up;
// like NLopt's FUNCTION_EVAL macro the search then stops at once.
// Header-only so that the reference test can use it without the framework.
// ----------------------------------------------------------------------------
#include <vector>
#include <set>
#include <deque>
#include <cmath>
#include <functional>
#include <limits>
#include <algorithm>
#include <numeric>

namespace optimsolution {
namespace direct {

class Core {
public:
    // f(x_unit, &value) -> false = stop (budget reached after this evaluation)
    using Fun = std::function<bool(const std::vector<double>&, double&)>;

    Core(int n, int which_alg, double magic_eps, Fun f)
        : n_(n), L_(2 * n + 3), eps_(magic_eps), f_(std::move(f)),
          rects_(Cmp{})
    {
        which_diam_ = which_alg % 3;
        which_div_  = (which_alg / 3) % 3;
        which_opt_  = (which_alg / 9) % 3;
        fv_.assign(2 * n_, 0.0);
        isort_.assign(n_, 0);
        xmin_.assign(n_, 0.5);
    }

    // cdirect_unscaled(): centre, first division. Returns false if stopped.
    bool start()
    {
        double* r = alloc();
        for (int i = 0; i < n_; ++i) { r[3 + i] = 0.5; r[3 + n_ + i] = 1.0; }
        r[0] = diameter(r + 3 + n_);
        if (!eval(r + 3, r[1])) { r[2] = age_++; rects_.insert(r); return false; }
        r[2] = age_++;
        rects_.insert(r);
        return divideRect(r);
    }

    // one call of divide_good_rects(). Returns false if stopped.
    bool step() { return divideGoodRects(); }

    double minf() const { return minf_; }
    const std::vector<double>& xmin() const { return xmin_; }
    size_t numRects() const { return rects_.size(); }

private:
    struct Cmp {   // cdirect_hyperrect_compare
        bool operator()(const double* a, const double* b) const {
            if (a[0] != b[0]) return a[0] < b[0];
            if (a[1] != b[1]) return a[1] < b[1];
            if (a[2] != b[2]) return a[2] < b[2];
            return a < b;
        }
    };
    using Set = std::set<double*, Cmp>;

    double* alloc() { store_.emplace_back(L_, 0.0); return store_.back().data(); }

    double diameter(const double* w) const
    {
        if (which_diam_ == 0) {
            double s = 0.0;
            for (int i = 0; i < n_; ++i) s += w[i] * w[i];
            return (double)(float)(std::sqrt(s) * 0.5);
        }
        double mx = 0.0;
        for (int i = 0; i < n_; ++i) if (w[i] > mx) mx = w[i];
        return (double)(float)(mx * 0.5);
    }

    bool eval(const double* x, double& fx)
    {
        xbuf_.assign(x, x + n_);
        const bool go = f_(xbuf_, fx);
        if (fx < minf_) { minf_ = fx; xmin_ = xbuf_; }
        return go;
    }

    // re-insert a rectangle whose key changed (nlopt_rb_tree_resort)
    void resort(double* r, double d, double age)
    {
        auto it = rects_.find(r);
        if (it != rects_.end()) rects_.erase(it);
        r[0] = d; r[2] = age;
        rects_.insert(r);
    }

    bool divideRect(double* rdiv)
    {
        const double THIRD = 0.3333333333333333333333;
        const double EQUAL_SIDE_TOL = 5e-2;
        double* c = rdiv + 3;
        double* w = c + n_;
        double wmax = w[0];
        int imax = 0, nlongest = 0;
        for (int i = 1; i < n_; ++i) if (w[i] > wmax) wmax = w[imax = i];
        for (int i = 0; i < n_; ++i) if (wmax - w[i] <= wmax * EQUAL_SIDE_TOL) ++nlongest;

        if (which_div_ == 1 || (which_div_ == 0 && nlongest == n_)) {
            for (int i = 0; i < n_; ++i) {
                if (wmax - w[i] <= wmax * EQUAL_SIDE_TOL) {
                    const double cs = c[i];
                    c[i] = cs - w[i] * THIRD;
                    if (!eval(c, fv_[2 * i]))     { c[i] = cs; return false; }
                    c[i] = cs + w[i] * THIRD;
                    if (!eval(c, fv_[2 * i + 1])) { c[i] = cs; return false; }
                    c[i] = cs;
                } else {
                    fv_[2 * i] = fv_[2 * i + 1] = HUGE_VAL;
                }
            }
            std::iota(isort_.begin(), isort_.end(), 0);   // sort_fv (qsort: order of ties unspecified)
            std::stable_sort(isort_.begin(), isort_.end(), [&](int a, int b) {
                return std::min(fv_[2 * a], fv_[2 * a + 1]) < std::min(fv_[2 * b], fv_[2 * b + 1]);
            });
            for (int q = 0; q < nlongest; ++q) {
                const int k = isort_[q];
                w[k] *= THIRD;
                resort(rdiv, diameter(w), age_++);
                for (int s = 0; s <= 1; ++s) {
                    double* rn = alloc();
                    std::copy(rdiv, rdiv + L_, rn);
                    rn[3 + k] += w[k] * (2 * s - 1);
                    rn[1] = fv_[2 * k + s];
                    rn[2] = age_++;
                    rects_.insert(rn);
                }
            }
        } else {
            const int i = imax;
            w[i] *= THIRD;
            resort(rdiv, diameter(w), age_++);
            for (int s = 0; s <= 1; ++s) {
                double* rn = alloc();
                std::copy(rdiv, rdiv + L_, rn);
                rn[3 + i] += w[i] * (2 * s - 1);
                const bool go = eval(rn + 3, rn[1]);
                rn[2] = age_++;
                rects_.insert(rn);
                if (!go) return false;
            }
        }
        return true;
    }

    // first element with key > (x, -inf, -inf) (nlopt_rb_tree_find_gt)
    Set::iterator findGt(double x)
    {
        key_[0] = x; key_[1] = -HUGE_VAL; key_[2] = -HUGE_VAL;
        return rects_.upper_bound(key_);
    }

    int convexHull(bool allow_dups)
    {
        hull_.clear();
        if (rects_.empty()) return 0;
        auto it = rects_.begin();
        auto itmax = std::prev(rects_.end());
        const double xmin = (*it)[0], yminmin = (*it)[1];
        const double xmax = (*itmax)[0];
        if (allow_dups) {
            do { hull_.push_back(*it); ++it; }
            while (it != rects_.end() && (*it)[0] == xmin && (*it)[1] == yminmin);
        } else {
            hull_.push_back(*it);
        }
        if (xmin == xmax) return (int)hull_.size();
        auto nmax = findGt(xmax * (1 - 1e-13));
        const double ymaxmin = (*nmax)[1];
        const double minslope = (ymaxmin - yminmin) / (xmax - xmin);
        it = findGt(xmin * (1 + 1e-13));
        for (; it != nmax; ++it) {
            double* k = *it;
            if (k[1] > yminmin + (k[0] - xmin) * minslope) continue;
            if (!hull_.empty() && k[0] == hull_.back()[0]) {
                if (k[1] > hull_.back()[1]) {
                    it = std::prev(findGt(k[0] * (1 + 1e-13)));
                    continue;
                } else {
                    if (allow_dups) hull_.push_back(k);
                    continue;
                }
            }
            while (hull_.size() > 1) {
                double* t1 = hull_.back();
                double* t2;
                int it2 = (int)hull_.size() - 2;
                do { t2 = hull_[it2--]; } while (it2 >= 0 && t2[0] == t1[0] && t2[1] == t1[1]);
                if (it2 < 0) break;
                if ((t1[0] - t2[0]) * (k[1] - t2[1]) - (t1[1] - t2[1]) * (k[0] - t2[0]) >= 0) break;
                hull_.pop_back();
            }
            hull_.push_back(k);
        }
        if (allow_dups) {
            do { hull_.push_back(*nmax); ++nmax; }
            while (nmax != rects_.end() && (*nmax)[0] == xmax && (*nmax)[1] == ymaxmin);
        } else {
            hull_.push_back(*nmax);
        }
        return (int)hull_.size();
    }

    bool divideGoodRects()
    {
        double magic_eps = eps_;
        bool divided_some = false;
        const int nhull = convexHull(which_opt_ != 1);
        std::vector<double*> hull = hull_;     // pointers; their keys may change while dividing (as in NLopt)
        for (;;) {
            for (int i = 0; i < nhull; ++i) {
                double K1 = -HUGE_VAL, K2 = -HUGE_VAL;
                int im, ip;
                for (im = i - 1; im >= 0 && hull[im][0] == hull[i][0]; --im) ;
                for (ip = i + 1; ip < nhull && hull[ip][0] == hull[i][0]; ++ip) ;
                if (im >= 0) K1 = (hull[i][1] - hull[im][1]) / (hull[i][0] - hull[im][0]);
                if (ip < nhull) K2 = (hull[i][1] - hull[ip][1]) / (hull[i][0] - hull[ip][0]);
                const double K = std::max(K1, K2);
                if (hull[i][1] - K * hull[i][0] <= minf_ - magic_eps * std::fabs(minf_) || ip == nhull) {
                    divided_some = true;
                    if (!divideRect(hull[i])) return false;
                }
                if (which_opt_ == 1) i = ip - 1;
            }
            if (divided_some) return true;
            if (magic_eps != 0) { magic_eps = 0; continue; }
            // divide the largest rectangle with the smallest f
            auto mx = std::prev(rects_.end());
            const double wmax = (*mx)[0];
            auto pred = mx;
            for (;;) {
                mx = pred;
                if (pred == rects_.begin()) break;
                pred = std::prev(pred);
                if ((*pred)[0] != wmax) break;
            }
            return divideRect(*mx);
        }
    }

    int n_, L_;
    double eps_;
    Fun f_;
    int which_diam_ = 0, which_div_ = 0, which_opt_ = 0;
    std::deque<std::vector<double>> store_;   // stable storage of the rectangles
    Set rects_;
    std::vector<double*> hull_;
    std::vector<double> fv_;
    std::vector<int> isort_;
    double key_[3] = {0, 0, 0};
    double age_ = 0;
    double minf_ = HUGE_VAL;
    std::vector<double> xmin_, xbuf_;
};

} // namespace direct
} // namespace optimsolution
