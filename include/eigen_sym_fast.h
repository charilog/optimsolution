#pragma once
// (eigen_sym_fast.h) Cache-friendly variant of eigen_sym.h for large matrices; same
// algorithm (tred2 + implicit QL), contiguous row-major storage, eigenvectors
// returned as ROWS. About 3-4x faster than eigen_sym.h at n = 1000 (0.75-0.95 s
// instead of 3.2 s), reconstruction error ~1e-14 relative. Used by ccrdg3.

// Symmetric eigendecomposition A = V diag(d) V^T (Householder tridiagonalisation +
// implicit QL, i.e. tred2/tqli), on a contiguous row-major n x n array.
// Output: d[i] eigenvalues (unsorted), Zt[i*n + k] = k-th component of the i-th
// eigenvector (eigenvectors are the ROWS of Zt), so the Givens rotations of the QL
// sweep and all later products run over contiguous memory.
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <vector>

namespace optimsolution {
namespace fasteig {

inline double pythag(double a, double b) {
    const double aa = std::fabs(a), ab = std::fabs(b);
    if (aa > ab) { const double r = ab / aa; return aa * std::sqrt(1.0 + r * r); }
    if (ab == 0.0) return 0.0;
    const double r = aa / ab;
    return ab * std::sqrt(1.0 + r * r);
}

// A is overwritten. Returns false if the QL iteration did not converge.
inline bool symEig(std::vector<double>& A, int n, std::vector<double>& d, std::vector<double>& Zt) {
    d.assign(n, 0.0);
    std::vector<double> e(n, 0.0), p(n, 0.0), g(n, 0.0);
    double* a = A.data();
    auto at = [&](int i, int j) -> double& { return a[(size_t)i * n + j]; };

    // ---- tred2 (only the lower triangle a[i][k], k <= i, is read) ----
    for (int i = n - 1; i > 0; --i) {
        const int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            double* ai = &at(i, 0);
            for (int k = 0; k <= l; ++k) scale += std::fabs(ai[k]);
            if (scale == 0.0) {
                e[i] = ai[l];
            } else {
                for (int k = 0; k <= l; ++k) { ai[k] /= scale; h += ai[k] * ai[k]; }
                double f = ai[l];
                double gg = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
                e[i] = scale * gg;
                h -= f * gg;
                ai[l] = f - gg;
                // p = A_sub * u (A_sub symmetric, lower triangle stored), u = ai[0..l]
                std::fill(p.begin(), p.begin() + l + 1, 0.0);
                for (int j = 0; j <= l; ++j) {
                    const double* aj = &at(j, 0);
                    const double uj = ai[j];
                    double s = 0.0;
                    for (int k = 0; k < j; ++k) { s += aj[k] * ai[k]; p[k] += aj[k] * uj; }
                    p[j] += s + aj[j] * uj;
                }
                f = 0.0;
                for (int j = 0; j <= l; ++j) {
                    at(j, i) = ai[j] / h;          // stored for the accumulation phase
                    e[j] = p[j] / h;
                    f += e[j] * ai[j];
                }
                const double hh = f / (h + h);
                for (int j = 0; j <= l; ++j) e[j] -= hh * ai[j];
                for (int j = 0; j <= l; ++j) {
                    const double fj = ai[j], gj = e[j];
                    double* aj = &at(j, 0);
                    for (int k = 0; k <= j; ++k) aj[k] -= (fj * e[k] + gj * ai[k]);
                }
            }
        } else {
            e[i] = at(i, l);
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;
    // ---- accumulate the transformations: Q (n x n) in a ----
    for (int i = 0; i < n; ++i) {
        const int l = i - 1;
        if (d[i] != 0.0 && l >= 0) {
            const double* ai = &at(i, 0);
            std::fill(g.begin(), g.begin() + l + 1, 0.0);
            for (int k = 0; k <= l; ++k) {
                const double u = ai[k];
                if (u == 0.0) continue;
                const double* ak = &at(k, 0);
                for (int j = 0; j <= l; ++j) g[j] += u * ak[j];
            }
            for (int k = 0; k <= l; ++k) {
                double* ak = &at(k, 0);
                const double v = ak[i];
                if (v == 0.0) continue;
                for (int j = 0; j <= l; ++j) ak[j] -= g[j] * v;
            }
        }
        d[i] = at(i, i);
        at(i, i) = 1.0;
        for (int j = 0; j <= l; ++j) { at(j, i) = 0.0; at(i, j) = 0.0; }
    }
    // ---- transpose: Zt[i][k] = Q[k][i] ----
    Zt.assign((size_t)n * n, 0.0);
    for (int k = 0; k < n; ++k)
        for (int i = 0; i < n; ++i) Zt[(size_t)i * n + k] = at(k, i);

    // ---- tqli ----
    for (int i = 1; i < n; ++i) e[i - 1] = e[i];
    if (n > 0) e[n - 1] = 0.0;
    for (int l = 0; l < n; ++l) {
        int iter = 0, m;
        do {
            for (m = l; m < n - 1; ++m) {
                const double dd = std::fabs(d[m]) + std::fabs(d[m + 1]);
                if (std::fabs(e[m]) <= DBL_EPSILON * dd) break;
            }
            if (m != l) {
                if (iter++ == 100) return false;
                double gg = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = pythag(gg, 1.0);
                gg = d[m] - d[l] + e[l] / (gg + (gg >= 0.0 ? std::fabs(r) : -std::fabs(r)));
                double s = 1.0, c = 1.0, pp = 0.0;
                int i;
                for (i = m - 1; i >= l; --i) {
                    double f = s * e[i];
                    const double b = c * e[i];
                    e[i + 1] = (r = pythag(f, gg));
                    if (r == 0.0) { d[i + 1] -= pp; e[m] = 0.0; break; }
                    s = f / r;
                    c = gg / r;
                    gg = d[i + 1] - pp;
                    r = (d[i] - gg) * s + 2.0 * c * b;
                    d[i + 1] = gg + (pp = s * r);
                    gg = c * r - b;
                    double* z0 = &Zt[(size_t)i * n];
                    double* z1 = &Zt[(size_t)(i + 1) * n];
                    for (int k = 0; k < n; ++k) {
                        f = z1[k];
                        z1[k] = s * z0[k] + c * f;
                        z0[k] = c * z0[k] - s * f;
                    }
                }
                if (r == 0.0 && i >= l) continue;
                d[l] -= pp;
                e[l] = gg;
                e[m] = 0.0;
            }
        } while (m != l);
    }
    return true;
}

} // namespace fasteig
} // namespace optimsolution
