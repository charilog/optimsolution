#pragma once
// ----------------------------------------------------------------------------
// Small helpers shared by bbo, clonalg, ssa, ao and hgs (2026). Header-only.
// ----------------------------------------------------------------------------
#include "optimizer.h"
#include <cmath>
#include <random>
#include <string>
#include <algorithm>
#include <cctype>

namespace optimsolution {
namespace nature {

// Clamp x into the box (the reference codes of all five methods clip:
// "Flag4ub/Flag4lb"); a non-finite coordinate goes to the box centre.
inline void clip(Vec& x, const Problem& p)
{
    const Vec& L = p.lb();
    const Vec& U = p.ub();
    for (size_t j = 0; j < x.size(); ++j) {
        double lo = L[j], hi = U[j];
        if (lo > hi) std::swap(lo, hi);
        if (!std::isfinite(x[j])) x[j] = 0.5 * (lo + hi);
        if (x[j] < lo) x[j] = lo;
        if (x[j] > hi) x[j] = hi;
    }
}

// Mantegna's sigma_u for a Levy-stable step of index beta.
inline double mantegnaSigma(double beta)
{
    const double PI = 3.141592653589793238462643383279502884;
    return std::pow(std::tgamma(1.0 + beta) * std::sin(PI * beta / 2.0) /
                    (std::tgamma((1.0 + beta) / 2.0) * beta * std::pow(2.0, (beta - 1.0) / 2.0)),
                    1.0 / beta);
}

// One Levy step u*sigma/|v|^(1/beta), u,v ~ N(0,1) (Mantegna 1994).
inline double levyStep(std::mt19937_64& rng, double beta, double sigma)
{
    std::normal_distribution<double> N01(0.0, 1.0);
    const double u = N01(rng) * sigma;
    double v = std::fabs(N01(rng));
    if (v < 1e-300) v = 1e-300;
    return u / std::pow(v, 1.0 / beta);
}

inline std::string lower(std::string s)
{
    for (auto& c : s) c = (char)std::tolower((unsigned char)c);
    while (!s.empty() && std::isspace((unsigned char)s.back())) s.pop_back();
    size_t a = 0; while (a < s.size() && std::isspace((unsigned char)s[a])) ++a;
    return s.substr(a);
}

// f(x) with non-finite values mapped to 1e100, as the other methods of the
// framework do.
inline double finiteOr(double f) { return std::isfinite(f) ? f : 1e100; }

} // namespace nature
} // namespace optimsolution
