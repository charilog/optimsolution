#include "springdesign.h"
#include <cmath>
#include <algorithm>

namespace optimsolution {

// Penalty weight. BUGFIX: it was 1e6; with a quadratic penalty the best
// penalized point then lay clearly OUTSIDE the feasible region (pressure
// vessel: violation 3.6e-3 and f = 5864.7 < f* = 5885.3; speed reducer 6.9e-4;
// three-bar truss 6.6e-5), so the "best" results were infeasible designs.
// With 1e12 the best penalized point is feasible to ~1e-9 and equals the
// known optimum.
SpringDesign::SpringDesign()
    : w_pen_(1.0e12)
{
    setName("springdesign");
    setFullName("Tension/Compression Spring Design");
    setModality("multimodal");
    setSeparability("non-separable");
    setCategory("mechanical engineering design benchmark");

    setKnownGlobalOptimum(0.01266523278832);
    setGlobalOptimumPrecision(1e-12);
}

void SpringDesign::init(int /*dim*/) {
    Problem::init(3);

    Vec lo = {0.05, 0.25, 2.0};
    Vec hi = {2.0,  1.3,  15.0};
    setBounds(lo, hi);

    // CORRECTION: f* was the rounded 0.012665 (below the true minimum 0.0126652328, so no run could reach it).

    Vec xopt = {0.0516890610582, 0.356717739208, 11.2889657863};
    setKnownGlobalOptimum(0.01266523278832, xopt);
    setGlobalOptimumPrecision(1e-12);
}

// The penalized objective (see evaluateParts()).
double SpringDesign::evaluate_core(const Vec& x) {
    double v = 0.0;
    return evaluateParts(x, v);
}

// Largest (normalized) violation of the original constraints at x, i.e. the
// largest term of the penalty; 0 = feasible. Counts no evaluation.
double SpringDesign::constraintViolation(const Vec& x) {
    double v = 0.0;
    evaluateParts(x, v);
    return v;
}

double SpringDesign::evaluateParts(const Vec& x, double& maxViol) const {
    maxViol = 0.0;
    const double d = clampd(x[0], 0.05, 2.0);
    const double D = clampd(x[1], 0.25, 1.3);
    const double N = clampd(x[2], 2.0,  15.0);

    const double cost = (N + 2.0) * D * d * d;

    auto pos = [](double v) { return v > 0.0 ? v : 0.0; };

    const double g1 = 1.0 - (D * D * D * N) / (71785.0 * std::pow(d, 4.0));
    const double denom2 = 12566.0 * (D * d * d * d - std::pow(d, 4.0));
    const double g2 = (4.0 * D * D - d * D) / std::max(1e-9, denom2)
                     + 1.0 / (5108.0 * d * d) - 1.0;
    const double g3 = 1.0 - (140.45 * d) / (D * D * N);
    const double g4 = (d + D) / 1.5 - 1.0;

    double penalty = 0.0;
    auto addV = [&](double v) { penalty += v * v; if (v > maxViol) maxViol = v; };
    addV(pos(g1));
    addV(pos(g2));
    addV(pos(g3));
    addV(pos(g4));

    double f = cost + w_pen_ * penalty;
    if (!std::isfinite(f)) f = 1e12;
    return f;
}

void SpringDesign::gradient_core(const Vec& x, Vec& g) {
    // Central finite differences with a relative, bounds-aware step (see
    // Problem::finiteDifferenceGradient()). The previous hand-written
    // difference used a fixed step, which gave wrong gradients when |f| is
    // large (round-off ~ eps*|f|/h, e.g. ~3 percent error on CEC 2017 F11).
    finiteDifferenceGradient(x, g);
}

} // namespace optimsolution
