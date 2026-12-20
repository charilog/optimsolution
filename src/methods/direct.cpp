#include "direct.h"
#include "nature_common.h"
#include <limits>

namespace optimsolution {

void DIRECT::configure(const MethodConfig& mc)
{
    eps_ = mc.getDbl("magic_eps", 1e-4);                // Jones et al.: 1e-4
    if (!(eps_ >= 0.0)) eps_ = 1e-4;
}

void DIRECT::init()
{
    if (!prob_) return;
    const int n = prob_->dimension();
    best_f_ = std::numeric_limits<double>::infinity();
    best_x_.assign(n, 0.0);
    finished_ = false;
    auto f = [this, n](const std::vector<double>& u, double& fx) {
        const Vec& lb = prob_->lb();
        const Vec& ub = prob_->ub();
        Vec x(n);
        for (int i = 0; i < n; ++i) x[i] = std::min(ub[i], std::max(lb[i], lb[i] + u[i] * (ub[i] - lb[i])));
        fx = nature::finiteOr(prob_->evaluate(x));
        if (fx < best_f_) { best_f_ = fx; best_x_ = x; }
        return prob_->calls() < max_evals_;
    };
    core_ = std::make_unique<direct::Core>(n, local_ ? 13 : 0, eps_, f);
    if (prob_->calls() >= max_evals_ || !core_->start()) finished_ = true;
    printBest();
}

void DIRECT::one_iteration()
{
    if (!core_ || finished_) { updateStop({best_f_}); return; }
    if (!core_->step()) finished_ = true;
    printBest();
    updateStop({best_f_});
}

} // namespace optimsolution
