#include "speedreducer.h"
#include <cmath>
#include <algorithm>

namespace optimsolution {

// Penalty weight. BUGFIX: it was 1e6; with a quadratic penalty the best
// penalized point then lay clearly OUTSIDE the feasible region (pressure
// vessel: violation 3.6e-3 and f = 5864.7 < f* = 5885.3; speed reducer 6.9e-4;
// three-bar truss 6.6e-5), so the "best" results were infeasible designs.
// With 1e12 the best penalized point is feasible to ~1e-9 and equals the
// known optimum.
SpeedReducer::SpeedReducer()
    : w_pen_(1.0e12)
{
    setName("speedreducer");
    setFullName("Speed Reducer (Gearbox) Design");
    setModality("multimodal");
    setSeparability("non-separable");
    setCategory("mechanical engineering design benchmark");

    setKnownGlobalOptimum(2994.471065);
    setGlobalOptimumPrecision(1e-6);
}

void SpeedReducer::init(int /*dim*/) {
    Problem::init(7);

    Vec lo = {2.6, 0.7, 17.0, 7.3, 7.3, 2.9, 5.0};
    Vec hi = {3.6, 0.8, 28.0, 8.3, 8.3, 3.9, 5.5};
    setBounds(lo, hi);

    // CORRECTION: f* was the rounded 2994.47; the optimum of this (Golinski) formulation is 2994.471065 (verified, feasible to 1e-9).

    Vec xopt = {3.5, 0.7, 17.0, 7.3, 7.71531990969, 3.35021466594, 5.28665446396};
    setKnownGlobalOptimum(2994.471065, xopt);
    setGlobalOptimumPrecision(1e-6);
}

// The penalized objective (see evaluateParts()).
double SpeedReducer::evaluate_core(const Vec& x) {
    double v = 0.0;
    return evaluateParts(x, v);
}

// Largest (normalized) violation of the original constraints at x, i.e. the
// largest term of the penalty; 0 = feasible. Counts no evaluation.
double SpeedReducer::constraintViolation(const Vec& x) {
    double v = 0.0;
    evaluateParts(x, v);
    return v;
}

double SpeedReducer::evaluateParts(const Vec& x, double& maxViol) const {
    maxViol = 0.0;
    const double x0 = clampd(x[0], 2.6, 3.6);
    const double x1 = clampd(x[1], 0.7, 0.8);
    const double x2 = clampd(x[2], 17.0, 28.0);
    const double x3 = clampd(x[3], 7.3, 8.3);
    const double x4 = clampd(x[4], 7.3, 8.3);
    const double x5 = clampd(x[5], 2.9, 3.9);
    const double x6 = clampd(x[6], 5.0, 5.5);

    const double cost =
          0.7854 * x0 * x1 * x1 * (3.3333 * x2 * x2 + 14.9334 * x2 - 43.0934)
        - 1.508 * x0 * (x5 * x5 + x6 * x6)
        + 7.4777 * (x5 * x5 * x5 + x6 * x6 * x6)
        + 0.7854 * (x3 * x5 * x5 + x4 * x6 * x6);

    auto pos = [](double v) { return v > 0.0 ? v : 0.0; };

    const double g1 = 27.0 / (x0 * x1 * x1 * x2) - 1.0;
    const double g2 = 397.5 / (x0 * x1 * x1 * x2 * x2) - 1.0;
    const double g3 = (1.93 * x3 * x3 * x3) / (x1 * x2 * std::pow(x5, 4.0)) - 1.0;
    const double g4 = (1.93 * x4 * x4 * x4) / (x1 * x2 * std::pow(x6, 4.0)) - 1.0;
    const double t5 = std::sqrt(std::pow(745.0 * x3 / (x1 * x2), 2.0) + 16.9e6);
    const double g5 = t5 / (110.0 * x5 * x5 * x5) - 1.0;
    const double t6 = std::sqrt(std::pow(745.0 * x4 / (x1 * x2), 2.0) + 157.5e6);
    const double g6 = t6 / (85.0 * x6 * x6 * x6) - 1.0;
    const double g7 = (x1 * x2) / 40.0 - 1.0;
    const double g8 = (5.0 * x1) / x0 - 1.0;
    const double g9 = x0 / (12.0 * x1) - 1.0;
    const double g10 = (1.5 * x5 + 1.9) / x3 - 1.0;
    // NOTE: the source paper (Peng et al., Eq. 16) prints this constraint's
    // coefficient as 1.5 (matching g10's coefficient exactly), but that
    // makes the constraint unsatisfiable near the known optimum (and near
    // the box's upper bound on x4/x6, no feasible point exists at all).
    // The standard Golinski speed-reducer formulation (e.g. arXiv:2202.06017)
    // uses coefficient 1.1 here; with 1.1 this constraint becomes active
    // (approximately 0) at the literature optimum, confirming it is correct.
    const double g11 = (1.1 * x6 + 1.9) / x4 - 1.0;

    double penalty = 0.0;
    auto addV = [&](double v) { penalty += v * v; if (v > maxViol) maxViol = v; };
    addV(pos(g1));
    addV(pos(g2));
    addV(pos(g3));
    addV(pos(g4));
    addV(pos(g5));
    addV(pos(g6));
    addV(pos(g7));
    addV(pos(g8));
    addV(pos(g9));
    addV(pos(g10));
    addV(pos(g11));

    double f = cost + w_pen_ * penalty;
    if (!std::isfinite(f)) f = 1e12;
    return f;
}

void SpeedReducer::gradient_core(const Vec& x, Vec& g) {
    // Central finite differences with a relative, bounds-aware step (see
    // Problem::finiteDifferenceGradient()). The previous hand-written
    // difference used a fixed step, which gave wrong gradients when |f| is
    // large (round-off ~ eps*|f|/h, e.g. ~3 percent error on CEC 2017 F11).
    finiteDifferenceGradient(x, g);
}

} // namespace optimsolution
