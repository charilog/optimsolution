#include "threebartruss.h"
#include <cmath>
#include <algorithm>

namespace optimsolution {

// Penalty weight. BUGFIX: it was 1e6; with a quadratic penalty the best
// penalized point then lay clearly OUTSIDE the feasible region (pressure
// vessel: violation 3.6e-3 and f = 5864.7 < f* = 5885.3; speed reducer 6.9e-4;
// three-bar truss 6.6e-5), so the "best" results were infeasible designs.
// With 1e12 the best penalized point is feasible to ~1e-9 and equals the
// known optimum.
ThreeBarTruss::ThreeBarTruss()
    : l_(100.0), P_(2.0), sigma_(2.0), w_pen_(1.0e12)
{
    setName("threebartruss");
    setFullName("Three-Bar Truss Design");
    setModality("multimodal");
    setSeparability("non-separable");
    setCategory("mechanical engineering design benchmark");

    setKnownGlobalOptimum(263.8958433721);
    setGlobalOptimumPrecision(1e-7);
}

void ThreeBarTruss::init(int /*dim*/) {
    Problem::init(2);

    Vec lo = {1e-4, 1e-4};
    Vec hi = {1.0,  1.0};
    setBounds(lo, hi);

    // CORRECTION: f* was the rounded 263.8958 (below the true minimum 263.8958434).

    Vec xopt = {0.788675136493, 0.408248285009};
    setKnownGlobalOptimum(263.8958433721, xopt);
    setGlobalOptimumPrecision(1e-7);
}

// The penalized objective (see evaluateParts()).
double ThreeBarTruss::evaluate_core(const Vec& x) {
    double v = 0.0;
    return evaluateParts(x, v);
}

// Largest (normalized) violation of the original constraints at x, i.e. the
// largest term of the penalty; 0 = feasible. Counts no evaluation.
double ThreeBarTruss::constraintViolation(const Vec& x) {
    double v = 0.0;
    evaluateParts(x, v);
    return v;
}

double ThreeBarTruss::evaluateParts(const Vec& x, double& maxViol) const {
    maxViol = 0.0;
    const double x0 = clampd(x[0], 1e-4, 1.0);
    const double x1 = clampd(x[1], 1e-4, 1.0);
    const double sq2 = std::sqrt(2.0);

    const double cost = l_ * (2.0 * sq2 * x0 + x1);

    const double denom = std::max(1e-9, sq2 * x0 * x0 + 2.0 * x0 * x1);

    const double g1 = ((sq2 * x0 + x1) / denom) * P_ - sigma_;
    const double g2 = (x1 / denom) * P_ - sigma_;
    const double g3 = (1.0 / std::max(1e-9, x0 + sq2 * x1)) * P_ - sigma_;

    auto pos = [](double v) { return v > 0.0 ? v : 0.0; };
    double penalty = 0.0;
    auto addV = [&](double v) { penalty += v * v; if (v > maxViol) maxViol = v; };
    addV(pos(g1));
    addV(pos(g2));
    addV(pos(g3));

    double f = cost + w_pen_ * penalty;
    if (!std::isfinite(f)) f = 1e12;
    return f;
}

void ThreeBarTruss::gradient_core(const Vec& x, Vec& g) {
    // Central finite differences with a relative, bounds-aware step (see
    // Problem::finiteDifferenceGradient()). The previous hand-written
    // difference used a fixed step, which gave wrong gradients when |f| is
    // large (round-off ~ eps*|f|/h, e.g. ~3 percent error on CEC 2017 F11).
    finiteDifferenceGradient(x, g);
}

} // namespace optimsolution
