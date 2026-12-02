#pragma once
// ---------------------------------------------------------------------------
// Shared building blocks for the CEC 2013 Large-Scale Global Optimization
// (LSGO) benchmark suite (cec2013lsgo_f*.cpp).
//
// Reference: X. Li, K. Tang, M. N. Omidvar, Z. Yang, K. Qin, "Benchmark
// Functions for the CEC'2013 Special Session and Competition on Large-Scale
// Global Optimization", Technical Report, RMIT University, 2013.
// Official C++ code/data (as redistributed in github.com/dmolina/cec2013lsgo,
// files Benchmarks.cpp, F1.cpp ... F15.cpp, cdatafiles/F*.txt). The data
// files were verified byte-identical (all 75 files) across six independent
// distributions, including UDC-GAC/scala-lsgo-benchmarks, which took them
// from the IEEE Task Force's lsgo_2013_benchmarks_original.zip.
//
// Used by: F1-F3 (fully separable: elliptic/rastrigin/ackley on all D),
//          F4-F7 (7 rotated groups + separable remainder),
//          F8-F11 (20 rotated groups, no remainder) -- partially_separable(),
//          F12 (Shifted Rosenbrock on all D, no transformation),
//          F13-F14 (20 rotated groups overlapping by m = 5, D = 905):
//                   overlapping_conforming() / overlapping_conflicting(),
//          F15 (Schwefel 1.2 on all D).
//
// Location: include/ (shared header, like eigen_sym.h); src/problems/ holds
// only the two files of each problem.
//
// Every helper below follows the official Benchmarks.cpp term for term,
// INCLUDING the order of the summation loops (some run i = D-1 .. 0, some
// i = 0 .. D-1), so that results match the reference to full double
// precision. The only change is that the pow() factors which depend only on
// the index i (elliptic weights, T_asy exponent coefficient, Lambda) are
// computed once per dimension in Tables::build() instead of on every
// evaluation -- same expressions, same bits, ~3 pow() calls per coordinate
// fewer per evaluation (at D = 1000 that is the dominant cost).
//
// Thread safety: evaluate_core() may be called from inside
// "#pragma omp parallel for" (ppso, pde, pga, psioa). The helpers therefore
// work on caller-owned scratch buffers and the Tables are read-only after
// init(); no mutable state is shared between evaluations.
// ---------------------------------------------------------------------------
#include <cmath>
#include <vector>

namespace optimsolution {
namespace cec2013lsgo {

// Same literals as the official Benchmarks.h (#define PI / #define E).
constexpr double kPi = 3.141592653589793238462643383279;
constexpr double kE  = 2.718281828459045235360287471352;

inline int sign(double x) { return (x > 0) ? 1 : ((x < 0) ? -1 : 0); }
inline double hat(double x) { return (x == 0) ? 0.0 : std::log(std::fabs(x)); }
inline double c1(double x) { return (x > 0) ? 10.0 : 5.5; }
inline double c2(double x) { return (x > 0) ? 7.9 : 3.1; }

// Index-dependent factors for one (sub)problem size `dim`.
struct Tables {
    int dim = 0;
    std::vector<double> elliptic_w;  // pow(1e6, i/(dim-1))
    std::vector<double> asy02;       // 0.2*i/(dim-1)   (T_asy^{0.2} coefficient)
    std::vector<double> lambda10;    // pow(10, 0.5*i/(dim-1))  (Lambda^{10})

    void build(int d) {
        dim = d;
        elliptic_w.resize(d);
        asy02.resize(d);
        lambda10.resize(d);
        const double den = (double)(d - 1);
        for (int i = 0; i < d; ++i) {
            // Expressions copied from Benchmarks.cpp, evaluated left to right
            // exactly as there.
            elliptic_w[i] = std::pow(1.0e6, i / den);
            asy02[i]      = 0.2 * i / den;
            lambda10[i]   = std::pow(10.0, 0.5 * i / den);
        }
    }
};

// T_osz (Benchmarks::transform_osz)
inline void transform_osz(double* z, int dim) {
    for (int i = 0; i < dim; ++i) {
        const double h = hat(z[i]);
        z[i] = sign(z[i]) * std::exp(h + 0.049 * (std::sin(c1(z[i]) * h) + std::sin(c2(z[i]) * h)));
    }
}

// T_asy^{beta} with precomputed coefficient beta*i/(dim-1)
// (Benchmarks::transform_asy)
inline void transform_asy(double* z, const double* coef, int dim) {
    for (int i = 0; i < dim; ++i) {
        if (z[i] > 0) z[i] = std::pow(z[i], 1 + coef[i] * std::sqrt(z[i]));
    }
}

// Lambda^{alpha} with precomputed factors (Benchmarks::Lambda)
inline void lambda(double* z, const double* fac, int dim) {
    for (int i = 0; i < dim; ++i) z[i] = z[i] * fac[i];
}

// Benchmarks::elliptic(double*, int): T_osz, then ascending weighted sum.
inline double elliptic(double* z, int dim, const Tables& t) {
    transform_osz(z, dim);
    double result = 0.0;
    for (int i = 0; i < dim; ++i) result += t.elliptic_w[i] * z[i] * z[i];
    return result;
}

// Benchmarks::rastrigin(double*, int): T_osz, T_asy^0.2, Lambda^10,
// then descending sum.
inline double rastrigin(double* z, int dim, const Tables& t) {
    transform_osz(z, dim);
    transform_asy(z, t.asy02.data(), dim);
    lambda(z, t.lambda10.data(), dim);
    double sum = 0.0;
    for (int i = dim - 1; i >= 0; --i)
        sum += z[i] * z[i] - 10.0 * std::cos(2 * kPi * z[i]) + 10.0;
    return sum;
}

// Benchmarks::ackley(double*, int): T_osz, T_asy^0.2, Lambda^10,
// then descending sums.
inline double ackley(double* z, int dim, const Tables& t) {
    transform_osz(z, dim);
    transform_asy(z, t.asy02.data(), dim);
    lambda(z, t.lambda10.data(), dim);
    double sum1 = 0.0, sum2 = 0.0;
    for (int i = dim - 1; i >= 0; --i) {
        sum1 += z[i] * z[i];
        sum2 += std::cos(2.0 * kPi * z[i]);
    }
    return -20.0 * std::exp(-0.2 * std::sqrt(sum1 / dim)) - std::exp(sum2 / dim) + 20.0 + kE;
}

// Benchmarks::schwefel(double*, int) (Schwefel's Problem 1.2):
// T_osz, T_asy^0.2 (no Lambda), then ascending partial sums.
inline double schwefel(double* z, int dim, const Tables& t) {
    transform_osz(z, dim);
    transform_asy(z, t.asy02.data(), dim);
    double s1 = 0, s2 = 0;
    for (int j = 0; j < dim; ++j) {
        s1 += z[j];
        s2 += (s1 * s1);
    }
    return s2;
}

// Benchmarks::sphere(double*, int): NO transformation, descending sum of
// pow(x, 2) (kept as pow() for bit-identity with the reference).
inline double sphere(const double* z, int dim) {
    double sum = 0;
    for (int i = dim - 1; i >= 0; --i) sum += std::pow(z[i], 2);
    return sum;
}

// Benchmarks::rosenbrock(double*, int) (F12): NO transformation, no "+1" in
// z (the optimum is therefore at x = o + 1, as the report states:
// f12(x_opt + 1) = 0); descending loop j = dim-2 .. 0.
inline double rosenbrock(const double* x, int dim) {
    double s = 0.0;
    for (int j = dim - 2; j >= 0; --j) {
        const double oz = x[j + 1];
        double t = ((x[j] * x[j]) - oz);
        s += (100.0 * t * t);
        t = (x[j] - 1.0);
        s += (t * t);
    }
    return s;
}

// ---------------------------------------------------------------------------
// Partially separable functions (F4-F11)
// ---------------------------------------------------------------------------

// Benchmarks::multiply(double*, double**, int):
//   out[i] = sum_{j = n-1 .. 0} z[j] * R[i][j]    (R row-major, n x n)
// Same loop order (i and j descending) as the reference, so same rounding.
inline void rotate(const double* z, const double* R, int n, double* out) {
    for (int i = n - 1; i >= 0; --i) {
        double acc = 0;
        const double* row = R + (size_t)i * n;
        for (int j = n - 1; j >= 0; --j) acc += z[j] * row[j];
        out[i] = acc;
    }
}

enum class Base { Elliptic, Rastrigin, Ackley, Schwefel, Sphere };

inline double base_eval(Base b, double* z, int n, const Tables& t) {
    switch (b) {
    case Base::Elliptic:  return elliptic(z, n, t);
    case Base::Rastrigin: return rastrigin(z, n, t);
    case Base::Ackley:    return ackley(z, n, t);
    case Base::Schwefel:  return schwefel(z, n, t);
    case Base::Sphere:    return sphere(z, n);
    }
    return 0.0;
}

// Read-only description of one partially separable instance (embedded data).
struct PartialSep {
    int s_size = 0;              // number of rotated groups
    const int* s = nullptr;      // group sizes (each 25, 50 or 100)
    const double* w = nullptr;   // group weights
    const int* perm = nullptr;   // 0-based permutation of 0..D-1
    const double* R25 = nullptr; // 25x25 row-major
    const double* R50 = nullptr; // 50x50
    const double* R100 = nullptr;// 100x100
};

// Index-dependent tables for every sub-problem size the instance uses.
struct SizeTables {
    Tables t25, t50, t100, rest;
    void build(int restSize) {
        t25.build(25); t50.build(50); t100.build(100);
        if (restSize > 0) rest.build(restSize);
    }
    const Tables& forSize(int n) const {
        return (n == 25) ? t25 : (n == 50) ? t50 : (n == 100) ? t100 : rest;
    }
};

inline const double* rotation_for(const PartialSep& ps, int n) {
    return (n == 25) ? ps.R25 : (n == 50) ? ps.R50 : (n == 100) ? ps.R100 : nullptr;
}

// Layout of F4-F11 (official F4.cpp ... F11.cpp compute()):
//   y = x - o;  for each group i (consecutive slices of the permutation):
//     result += w[i] * groupBase( R_{s_i} * y[perm[c .. c+s_i-1]] )
//   if c < D:  result += restBase( y[perm[c .. D-1]] )   (unweighted, unrotated)
// F4-F6: restBase == groupBase; F7: groupBase = Schwefel 1.2, restBase =
// Sphere; F8-F11: the groups cover all D variables, so no remainder term
// is added (as in F8.cpp ... F11.cpp). Each base function applies its
// transformations with the group's OWN size (Tables of size s_i / D-c),
// exactly as the reference passes s[i] as dim.
inline double partially_separable(Base groupBase, Base restBase, const double* y, int D,
                                  const PartialSep& ps, const SizeTables& st) {
    std::vector<double> buf(D), rot(100);
    double result = 0.0;
    int c = 0;
    for (int g = 0; g < ps.s_size; ++g) {
        const int n = ps.s[g];
        for (int j = 0; j < n; ++j) buf[j] = y[ps.perm[c + j]];
        rotate(buf.data(), rotation_for(ps, n), n, rot.data());
        result += ps.w[g] * base_eval(groupBase, rot.data(), n, st.forSize(n));
        c += n;
    }
    const int rest = D - c;
    if (rest > 0) {
        for (int j = 0; j < rest; ++j) buf[j] = y[ps.perm[c + j]];
        result += base_eval(restBase, buf.data(), rest, st.rest);
    }
    return result;
}

// F4-F6: same base function for the groups and the remainder.
inline double partially_separable(Base b, const double* y, int D,
                                  const PartialSep& ps, const SizeTables& st) {
    return partially_separable(b, b, y, D, ps, st);
}

// ---------------------------------------------------------------------------
// Overlapping subcomponents (F13, F14): D = sum(s) - m*(|S|-1) = 905, m = 5.
// Group i uses the permutation slice
//     perm[ C_{i-1} - i*m  ..  C_{i-1} + s_i - i*m - 1 ]     (0-based i)
// where C_{i-1} = s_0 + ... + s_{i-1}, so consecutive groups share m
// variables (Benchmarks::rotateVectorConform / rotateVectorConflict).
// Base function: Schwefel 1.2 (T_osz, T_asy^{0.2}) with the group's own size.
// ---------------------------------------------------------------------------

// F13 (conforming): one shift o (905 values), y = x - o; the shared variables
// have the SAME optimum in both groups, so f(o) = 0.
inline double overlapping_conforming(const double* y, int m,
                                     const PartialSep& ps, const SizeTables& st) {
    std::vector<double> buf(100), rot(100);
    double result = 0.0;
    int c = 0;
    for (int g = 0; g < ps.s_size; ++g) {
        const int n = ps.s[g];
        const int lo = c - g * m;
        for (int j = 0; j < n; ++j) buf[j] = y[ps.perm[lo + j]];
        rotate(buf.data(), rotation_for(ps, n), n, rot.data());
        result += ps.w[g] * schwefel(rot.data(), n, st.forSize(n));
        c += n;
    }
    return result;
}

// F14 (conflicting): every group has its OWN shift o_i (|S_i| values; the
// official xopt file holds the 20 sub-vectors back to back, 1000 values, group
// i starting at C_{i-1} -- Benchmarks::readOvectorVec()), applied AFTER the
// permutation: y_i[k] = x[perm[lo + k]] - o_i[k]. The shared variables are
// asked to take different values by the two groups, so the minimum is > 0
// and not known.
inline double overlapping_conflicting(const double* x, const double* shiftVec, int m,
                                      const PartialSep& ps, const SizeTables& st) {
    std::vector<double> buf(100), rot(100);
    double result = 0.0;
    int c = 0;
    for (int g = 0; g < ps.s_size; ++g) {
        const int n = ps.s[g];
        const int lo = c - g * m;
        const double* og = shiftVec + c;   // o_i = xopt[C_{i-1} .. C_{i-1}+s_i-1]
        for (int j = 0; j < n; ++j) buf[j] = x[ps.perm[lo + j]] - og[j];
        rotate(buf.data(), rotation_for(ps, n), n, rot.data());
        result += ps.w[g] * schwefel(rot.data(), n, st.forSize(n));
        c += n;
    }
    return result;
}

} // namespace cec2013lsgo
} // namespace optimsolution
