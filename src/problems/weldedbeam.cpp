#include "weldedbeam.h"
#include <cmath>
#include <algorithm>

namespace optimsolution {

// Penalty weight. BUGFIX: it was 1e6; with a quadratic penalty the best
// penalized point then lay clearly OUTSIDE the feasible region (pressure
// vessel: violation 3.6e-3 and f = 5864.7 < f* = 5885.3; speed reducer 6.9e-4;
// three-bar truss 6.6e-5), so the "best" results were infeasible designs.
// With 1e12 the best penalized point is feasible to ~1e-9 and equals the
// known optimum.
WeldedBeam::WeldedBeam()
    : P_(6000.0), L_(14.0), E_(30.0e6), G_(12.0e6),
      tau_max_(13600.0), sigma_max_(30000.0), delta_max_(0.25),
      w_pen_(1.0e12)
{
    setName("weldedbeam");
    setFullName("Welded Beam Design");
    setModality("multimodal");
    setSeparability("non-separable");
    setCategory("mechanical engineering design benchmark");

    setKnownGlobalOptimum(1.695247165);
    setGlobalOptimumPrecision(1e-9);
}

void WeldedBeam::init(int /*dim*/) {
    Problem::init(4);

    Vec lo = {0.1, 0.1, 0.1, 0.1};
    Vec hi = {2.0, 10.0, 10.0, 2.0};
    setBounds(lo, hi);

    // CORRECTION: f* used to be 1.72485 at (0.2057, 3.4705, 9.0366, 0.2057), the optimum of a DIFFERENT welded-beam variant; with the deflection 4PL^3/(E b t^3) and the buckling load of this implementation the optimum is 1.695247165 (verified: lsrtde/jso/de, feasible to 1e-12) -- the value usually reported for this variant.

    Vec xopt = {0.205729639788, 3.25312004071, 9.03662391036, 0.205729639786};
    setKnownGlobalOptimum(1.695247165, xopt);
    setGlobalOptimumPrecision(1e-9);
}

// The penalized objective (see evaluateParts()).
double WeldedBeam::evaluate_core(const Vec& x) {
    double v = 0.0;
    return evaluateParts(x, v);
}

// Largest (normalized) violation of the original constraints at x, i.e. the
// largest term of the penalty; 0 = feasible. Counts no evaluation.
double WeldedBeam::constraintViolation(const Vec& x) {
    double v = 0.0;
    evaluateParts(x, v);
    return v;
}

double WeldedBeam::evaluateParts(const Vec& x, double& maxViol) const {
    maxViol = 0.0;
    const double h = clampd(x[0], 0.1, 2.0);
    const double l = clampd(x[1], 0.1, 10.0);
    const double t = clampd(x[2], 0.1, 10.0);
    const double b = clampd(x[3], 0.1, 2.0);

    const double cost = 1.10471 * h * h * l + 0.04811 * t * b * (14.0 + l);

    // Weld-shear stress tau(x)
    const double tau1 = P_ / (std::sqrt(2.0) * h * l);
    const double M    = P_ * (L_ + l / 2.0);
    const double R    = std::sqrt(l * l / 4.0 + ((h + t) / 2.0) * ((h + t) / 2.0));
    const double J    = 2.0 * std::sqrt(2.0) * h * l * (l * l / 4.0 + ((h + t) / 2.0) * ((h + t) / 2.0));
    const double tau2 = (J > 1e-12) ? (M * R / J) : 0.0;
    const double tau  = std::sqrt(tau1 * tau1 + 2.0 * tau1 * tau2 * (l / (2.0 * std::max(R, 1e-12))) + tau2 * tau2);

    // Bending stress sigma(x) -- standard sigma = M_bend*c/I = 6PL/(b t^2)
    const double sigma = (6.0 * P_ * L_) / (b * t * t);

    // Tip deflection delta(x) -- standard cantilever deflection PL^3/(3EI)
    // with I = b*t^3/12 gives delta = 4PL^3/(E*b*t^3). (The paper's Eq.(17)
    // prints this with a leading "6" rather than "4"; 4 matches the standard
    // cantilever-beam formula and the widely reproduced literature version
    // of this benchmark, so it is used here.)
    const double delta = (4.0 * P_ * L_ * L_ * L_) / (E_ * b * t * t * t);

    // Buckling load capacity Pc(x). (The paper's Eq.(17) prints an exponent
    // pattern using "w6", but only x0..x3 exist for this problem -- the
    // standard literature formula uses t^2 * b^6, i.e. x2^2 * x3^6, which is
    // used here.)
    const double inner = std::max(0.0, (t * t * std::pow(b, 6.0)) / 36.0);
    const double Pc = (4.013 * E_ * std::sqrt(inner) / (L_ * L_))
                     * (1.0 - (t / (2.0 * L_)) * std::sqrt(E_ / (4.0 * G_)));

    auto pos = [](double v) { return v > 0.0 ? v : 0.0; };

    double penalty = 0.0;
    auto addV = [&](double v) { penalty += v * v; if (v > maxViol) maxViol = v; };
    addV(pos(tau - tau_max_)   / tau_max_);
    addV(pos(sigma - sigma_max_) / sigma_max_);
    addV(pos(h - b) / 2.0);
    addV(pos(cost - 5.0) / 5.0);
    addV(pos(0.125 - h) / 0.125);
    addV(pos(delta - delta_max_) / delta_max_);
    addV(pos(P_ - Pc) / P_);

    double f = cost + w_pen_ * penalty;
    if (!std::isfinite(f)) f = 1e12;
    return f;
}

void WeldedBeam::gradient_core(const Vec& x, Vec& g) {
    // Central finite differences with a relative, bounds-aware step (see
    // Problem::finiteDifferenceGradient()). The previous hand-written
    // difference used a fixed step, which gave wrong gradients when |f| is
    // large (round-off ~ eps*|f|/h, e.g. ~3 percent error on CEC 2017 F11).
    finiteDifferenceGradient(x, g);
}

} // namespace optimsolution
