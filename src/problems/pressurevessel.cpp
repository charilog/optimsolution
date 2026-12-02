#include "pressurevessel.h"
#include <cmath>
#include <algorithm>

namespace optimsolution {

namespace { constexpr double PV_PI = 3.141592653589793238462643383279502884; }

// Penalty weight. BUGFIX: it was 1e6; with a quadratic penalty the best
// penalized point then lay clearly OUTSIDE the feasible region (pressure
// vessel: violation 3.6e-3 and f = 5864.7 < f* = 5885.3; speed reducer 6.9e-4;
// three-bar truss 6.6e-5), so the "best" results were infeasible designs.
// With 1e12 the best penalized point is feasible to ~1e-9 and equals the
// known optimum.
PressureVessel::PressureVessel()
    : w_pen_(1.0e12)
{
    setName("pressurevessel");
    setFullName("Pressure Vessel Design");
    setModality("multimodal");
    setSeparability("non-separable");
    setCategory("mechanical engineering design benchmark");

    setKnownGlobalOptimum(5885.3327736);
    setGlobalOptimumPrecision(1e-6);
}

void PressureVessel::init(int /*dim*/) {
    Problem::init(4);

    Vec lo = {0.0, 0.0, 10.0, 10.0};
    Vec hi = {99.0, 99.0, 200.0, 200.0};
    setBounds(lo, hi);

    // CORRECTION: f* used to be 6059.71 at (0.8125, 0.4375, 42.0984,
    // 176.6366) -- the optimum of the DISCRETE classic version (Ts, Th
    // multiples of 0.0625). This implementation is the continuous relaxation
    // (see pressurevessel.h), whose optimum is lower: 5885.3327736 at the
    // point below (L on its upper bound 200), so runs regularly finished
    // "below the global optimum".
    Vec xopt = {0.7781686412897, 0.3846491626706, 40.319618724, 200.0};
    setKnownGlobalOptimum(5885.3327736, xopt);
    setGlobalOptimumPrecision(1e-6);
}

// The penalized objective (see evaluateParts()).
double PressureVessel::evaluate_core(const Vec& x) {
    double v = 0.0;
    return evaluateParts(x, v);
}

// Largest (normalized) violation of the original constraints at x, i.e. the
// largest term of the penalty; 0 = feasible. Counts no evaluation.
double PressureVessel::constraintViolation(const Vec& x) {
    double v = 0.0;
    evaluateParts(x, v);
    return v;
}

double PressureVessel::evaluateParts(const Vec& x, double& maxViol) const {
    maxViol = 0.0;
    const double Ts = clampd(x[0], 0.0, 99.0);
    const double Th = clampd(x[1], 0.0, 99.0);
    const double R  = clampd(x[2], 10.0, 200.0);
    const double L  = clampd(x[3], 10.0, 200.0);

    const double cost = 0.6224 * Ts * R * L
                       + 1.7781 * Th * R * R
                       + 3.1661 * Ts * Ts * L
                       + 19.84  * Ts * Ts * R;

    auto pos = [](double v) { return v > 0.0 ? v : 0.0; };

    const double g1 = -Ts + 0.0193 * R;
    const double g2 = -Th + 0.00954 * R;
    const double g3 = -PV_PI * R * R * L - (4.0 / 3.0) * PV_PI * R * R * R + 1296000.0;
    const double g4 = L - 240.0;

    double penalty = 0.0;
    auto addV = [&](double v) { penalty += v * v; if (v > maxViol) maxViol = v; };
    addV(pos(g1));
    addV(pos(g2));
    addV(pos(g3) / 1.0e6); // g3 has huge magnitude; normalize
    addV(pos(g4));

    double f = cost + w_pen_ * penalty;
    if (!std::isfinite(f)) f = 1e12;
    return f;
}

void PressureVessel::gradient_core(const Vec& x, Vec& g) {
    // Central finite differences with a relative, bounds-aware step (see
    // Problem::finiteDifferenceGradient()). The previous hand-written
    // difference used a fixed step, which gave wrong gradients when |f| is
    // large (round-off ~ eps*|f|/h, e.g. ~3 percent error on CEC 2017 F11).
    finiteDifferenceGradient(x, g);
}

} // namespace optimsolution
