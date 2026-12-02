#include "cantileverbeam.h"
#include <cmath>
#include <algorithm>

namespace optimsolution {

// Penalty weight. BUGFIX: it was 1e6; with a quadratic penalty the best
// penalized point then lay clearly OUTSIDE the feasible region (pressure
// vessel: violation 3.6e-3 and f = 5864.7 < f* = 5885.3; speed reducer 6.9e-4;
// three-bar truss 6.6e-5), so the "best" results were infeasible designs.
// With 1e12 the best penalized point is feasible to ~1e-9 and equals the
// known optimum.
CantileverBeam::CantileverBeam()
    : w_pen_(1.0e12)
{
    setName("cantileverbeam");
    setFullName("Cantilever Beam Design");
    setModality("unimodal");
    setSeparability("non-separable");
    setCategory("mechanical engineering design benchmark");

    setKnownGlobalOptimum(1.339956360599);
    setGlobalOptimumPrecision(1e-9);
}

void CantileverBeam::init(int /*dim*/) {
    Problem::init(5);

    Vec lo(5, 0.01), hi(5, 100.0);
    setBounds(lo, hi);

    // CORRECTION: f* was the rounded 1.33996, and the old x* violated the constraint (f(x*) = 1.68 with the penalty).

    Vec xopt = {6.01601588563, 5.30917385159, 4.49432959788, 3.50147495413, 2.15266533576};
    setKnownGlobalOptimum(1.339956360599, xopt);
    setGlobalOptimumPrecision(1e-9);
}

// The penalized objective (see evaluateParts()).
double CantileverBeam::evaluate_core(const Vec& x) {
    double v = 0.0;
    return evaluateParts(x, v);
}

// Largest (normalized) violation of the original constraints at x, i.e. the
// largest term of the penalty; 0 = feasible. Counts no evaluation.
double CantileverBeam::constraintViolation(const Vec& x) {
    double v = 0.0;
    evaluateParts(x, v);
    return v;
}

double CantileverBeam::evaluateParts(const Vec& x, double& maxViol) const {
    maxViol = 0.0;
    double xs[5];
    for (int i = 0; i < 5; ++i) xs[i] = clampd(x[i], 0.01, 100.0);

    double cost = 0.0;
    for (int i = 0; i < 5; ++i) cost += xs[i];
    cost *= 0.0624;

    const double coeff[5] = {61.0, 37.0, 19.0, 7.0, 1.0};
    double g1 = -1.0;
    for (int i = 0; i < 5; ++i) g1 += coeff[i] / (xs[i] * xs[i] * xs[i]);

    auto pos = [](double v) { return v > 0.0 ? v : 0.0; };
    double penalty = 0.0;
    auto addV = [&](double v) { penalty += v * v; if (v > maxViol) maxViol = v; };
    addV(pos(g1));

    double f = cost + w_pen_ * penalty;
    if (!std::isfinite(f)) f = 1e12;
    return f;
}

void CantileverBeam::gradient_core(const Vec& x, Vec& g) {
    // Central finite differences with a relative, bounds-aware step (see
    // Problem::finiteDifferenceGradient()). The previous hand-written
    // difference used a fixed step, which gave wrong gradients when |f| is
    // large (round-off ~ eps*|f|/h, e.g. ~3 percent error on CEC 2017 F11).
    finiteDifferenceGradient(x, g);
}

} // namespace optimsolution
