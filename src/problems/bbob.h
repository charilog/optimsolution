#pragma once
#include "problem.h"
#include <string>

namespace optimsolution {

/**
 * BBOB noiseless test suite, functions f1-f24 (problem names bbobf1 ... bbobf24).
 *
 * Reference: N. Hansen, S. Finck, R. Ros, A. Auger, "Real-parameter black-box
 * optimization benchmarking 2009: Noiseless functions definitions", INRIA
 * Research Report RR-6829, 2009; N. Hansen, A. Auger, R. Ros, O. Mersmann,
 * T. Tusar, D. Brockhoff, "COCO: a platform for comparing continuous
 * optimizers in a black-box setting", Optim. Methods Softw. 36 (2021) 114-144.
 *
 * The functions are evaluated by the official COCO code (src/problems/coco/,
 * coco-experiment 2.8.4, unmodified), not by a re-implementation.
 *
 *   - Search domain [-5, 5]^D, any D >= 2 (COCO uses D = 2, 3, 5, 10, 20, 40).
 *   - Run r (0-based) is solved on instance r + 1 (setRunIndex), so
 *     runs = 15 gives instances 1-15, one run each, as in the BBOB protocol.
 *   - The returned value is the error f(x) - f_opt of the instance, so the
 *     known optimum is 0 for every instance and the success target of
 *     [global] success_tol is the usual BBOB target 1e-8.
 */
class BBOB : public Problem {
public:
    explicit BBOB(int function);
    ~BBOB() override;
    BBOB(const BBOB&) = delete;
    BBOB& operator=(const BBOB&) = delete;

    void init(int dim) override;
    void setRunIndex(int r) override { instance_ = 1 + (r > 0 ? r : 0); }

    int function() const { return function_; }
    int instance() const { return instance_; }

protected:
    double evaluate_core(const Vec& x) override;

private:
    int function_;
    int instance_;
    double fopt_ = 0.0;
    void* coco_ = nullptr;
};

} // namespace optimsolution
