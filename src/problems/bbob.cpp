#include "bbob.h"
#include <mutex>
#include <stdexcept>

extern "C" {
void*  optim_bbob_new(size_t function, size_t dimension, size_t instance);
double optim_bbob_fopt(const void* problem);
double optim_bbob_eval(void* problem, const double* x);
void   optim_bbob_free(void* problem);
}

namespace optimsolution {

namespace {
// Creating a COCO problem touches COCO's global state (error/log handling);
// runs that start in parallel threads create their problems one at a time.
std::mutex& cocoMutex() { static std::mutex m; return m; }

const char* kNames[25] = {
    "", "Sphere", "Separable Ellipsoidal", "Rastrigin", "Bueche-Rastrigin",
    "Linear Slope", "Attractive Sector", "Step Ellipsoidal", "Rosenbrock",
    "Rosenbrock rotated", "Ellipsoidal", "Discus", "Bent Cigar", "Sharp Ridge",
    "Different Powers", "Rastrigin rotated", "Weierstrass", "Schaffers F7",
    "Schaffers F7 ill-conditioned", "Composite Griewank-Rosenbrock F8F2",
    "Schwefel x*sin(x)", "Gallagher 101 peaks", "Gallagher 21 peaks",
    "Katsuura", "Lunacek bi-Rastrigin"};
}

BBOB::BBOB(int function) : function_(function), instance_(1) {
    if (function < 1 || function > 24) throw std::invalid_argument("BBOB: function must be 1..24");
    setName("bbobf" + std::to_string(function));
    setFullName(std::string("BBOB f") + std::to_string(function) + " " + kNames[function]);
    setCategory("continuous benchmark");
    setModality(function <= 14 ? "unimodal" : "multimodal");
    setSeparability(function <= 5 ? "separable" : "non-separable");
    setKnownGlobalOptimum(0.0);
}

BBOB::~BBOB() {
    if (coco_) { std::lock_guard<std::mutex> lk(cocoMutex()); optim_bbob_free(coco_); }
}

void BBOB::init(int dim) {
    const int d = (dim >= 2 ? dim : 2);
    lb_.assign(d, -5.0);
    ub_.assign(d,  5.0);
    Problem::init(d);
    std::lock_guard<std::mutex> lk(cocoMutex());
    if (coco_) optim_bbob_free(coco_);
    coco_ = optim_bbob_new((size_t)function_, (size_t)d, (size_t)instance_);
    fopt_ = optim_bbob_fopt(coco_);
}

double BBOB::evaluate_core(const Vec& x) {
    return optim_bbob_eval(coco_, x.data()) - fopt_;
}

} // namespace optimsolution
