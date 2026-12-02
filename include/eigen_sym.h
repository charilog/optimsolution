#pragma once
// ----------------------------------------------------------------------------
// Eigen-decomposition of a real symmetric matrix:
//     A = V * diag(d) * V^T
// Householder reduction to tridiagonal form followed by the implicit QL
// algorithm (tred2/tql2 of EISPACK, in the public-domain form of JAMA --
// the same routine used by the reference CMA-ES implementations).
// O(n^3), numerically stable, independent of the scale of A.
//
// Output: d[i] eigenvalues in ascending order; V[k][i] = k-th component of
// the eigenvector of d[i] (i.e. the eigenvectors are the COLUMNS of V).
//
// Introduced because two methods (cmaes, lracmaes) used a classical Jacobi
// iteration with a full O(n^2) search for the largest off-diagonal element
// per rotation, up to 50 n^2 rotations and an ABSOLUTE tolerance of 1e-12:
// O(n^4) per decomposition -- a single cmaes/lracmaes run on a 120-
// dimensional problem took many minutes to hours -- and, for matrices of
// small scale (lracmaes decomposes sigma^2 * C), it stopped before any
// rotation and returned the diagonal as the eigenvalues.
// ----------------------------------------------------------------------------
#include <vector>
#include <cmath>
#include <algorithm>

namespace optimsolution {

inline void symmetricEigen(const std::vector<std::vector<double>>& A,
                           std::vector<std::vector<double>>& V,
                           std::vector<double>& d)
{
    const int n = (int)A.size();
    V.assign(n, std::vector<double>(n, 0.0));
    d.assign(n, 0.0);
    if (n == 0) return;
    // symmetric copy
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            V[i][j] = 0.5 * (A[i][j] + A[j][i]);
    std::vector<double> e(n, 0.0);

    // ---- tred2: Householder tridiagonalization ----
    for (int j = 0; j < n; ++j) d[j] = V[n - 1][j];
    for (int i = n - 1; i > 0; --i) {
        double scale = 0.0, h = 0.0;
        for (int k = 0; k < i; ++k) scale += std::fabs(d[k]);
        if (scale == 0.0) {
            e[i] = d[i - 1];
            for (int j = 0; j < i; ++j) {
                d[j] = V[i - 1][j];
                V[i][j] = 0.0;
                V[j][i] = 0.0;
            }
        } else {
            for (int k = 0; k < i; ++k) { d[k] /= scale; h += d[k] * d[k]; }
            double f = d[i - 1];
            double g = std::sqrt(h);
            if (f > 0) g = -g;
            e[i] = scale * g;
            h = h - f * g;
            d[i - 1] = f - g;
            for (int j = 0; j < i; ++j) e[j] = 0.0;
            for (int j = 0; j < i; ++j) {
                f = d[j];
                V[j][i] = f;
                g = e[j] + V[j][j] * f;
                for (int k = j + 1; k <= i - 1; ++k) {
                    g += V[k][j] * d[k];
                    e[k] += V[k][j] * f;
                }
                e[j] = g;
            }
            f = 0.0;
            for (int j = 0; j < i; ++j) { e[j] /= h; f += e[j] * d[j]; }
            const double hh = f / (h + h);
            for (int j = 0; j < i; ++j) e[j] -= hh * d[j];
            for (int j = 0; j < i; ++j) {
                f = d[j];
                g = e[j];
                for (int k = j; k <= i - 1; ++k) V[k][j] -= (f * e[k] + g * d[k]);
                d[j] = V[i - 1][j];
                V[i][j] = 0.0;
            }
        }
        d[i] = h;
    }
    for (int i = 0; i < n - 1; ++i) {
        V[n - 1][i] = V[i][i];
        V[i][i] = 1.0;
        const double h = d[i + 1];
        if (h != 0.0) {
            for (int k = 0; k <= i; ++k) d[k] = V[k][i + 1] / h;
            for (int j = 0; j <= i; ++j) {
                double g = 0.0;
                for (int k = 0; k <= i; ++k) g += V[k][i + 1] * V[k][j];
                for (int k = 0; k <= i; ++k) V[k][j] -= g * d[k];
            }
        }
        for (int k = 0; k <= i; ++k) V[k][i + 1] = 0.0;
    }
    for (int j = 0; j < n; ++j) { d[j] = V[n - 1][j]; V[n - 1][j] = 0.0; }
    V[n - 1][n - 1] = 1.0;
    e[0] = 0.0;

    // ---- tql2: implicit QL on the tridiagonal matrix ----
    for (int i = 1; i < n; ++i) e[i - 1] = e[i];
    e[n - 1] = 0.0;
    double f = 0.0, tst1 = 0.0;
    const double eps = std::pow(2.0, -52.0);
    for (int l = 0; l < n; ++l) {
        tst1 = std::max(tst1, std::fabs(d[l]) + std::fabs(e[l]));
        int m = l;
        while (m < n) {
            if (std::fabs(e[m]) <= eps * tst1) break;
            ++m;
        }
        if (m == n) m = n - 1;
        if (m > l) {
            int iter = 0;
            do {
                if (++iter > 60) break;   // safety: never loop forever on NaN input
                double g = d[l];
                double p = (d[l + 1] - g) / (2.0 * e[l]);
                double r = std::hypot(p, 1.0);
                if (p < 0) r = -r;
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                const double dl1 = d[l + 1];
                double h = g - d[l];
                for (int i = l + 2; i < n; ++i) d[i] -= h;
                f += h;
                p = d[m];
                double c = 1.0, c2 = c, c3 = c;
                const double el1 = e[l + 1];
                double s = 0.0, s2 = 0.0;
                for (int i = m - 1; i >= l; --i) {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[i];
                    h = c * p;
                    r = std::hypot(p, e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    for (int k = 0; k < n; ++k) {
                        h = V[k][i + 1];
                        V[k][i + 1] = s * V[k][i] + c * h;
                        V[k][i] = c * V[k][i] - s * h;
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
            } while (std::fabs(e[l]) > eps * tst1);
        }
        d[l] = d[l] + f;
        e[l] = 0.0;
    }
    // ascending order
    for (int i = 0; i < n - 1; ++i) {
        int k = i;
        double p = d[i];
        for (int j = i + 1; j < n; ++j) if (d[j] < p) { k = j; p = d[j]; }
        if (k != i) {
            d[k] = d[i];
            d[i] = p;
            for (int j = 0; j < n; ++j) std::swap(V[j][i], V[j][k]);
        }
    }
}

} // namespace optimsolution
