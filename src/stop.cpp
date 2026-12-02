#include "stop.h"
#include <algorithm>
#include <numeric>
#include <cmath>

using namespace optimsolution;

void StopController::configure(const TerminationOptions& to, int /*population*/){
    opt_ = to;
    reset();
}

void StopController::reset(){
    bss_.clear(); wss_.clear(); tss_.clear(); boss_.clear(); srs_.clear(); irs_.clear();
    irs_has_prev_ = false;
    irs_prev_best_ = irs_prev_worst_ = 0.0;
    dbox_.clear();
}

// Counts the consecutive iterations in which the monitored value changed by
// at most eps; the iteration that starts a stable stretch counts as 1.
bool StopController::Stable::update(double v, double eps, int sim){
    if (has_last && std::isfinite(v) && std::isfinite(last) && std::fabs(v - last) <= eps) ++count;
    else count = 1;
    last = v;
    has_last = true;
    return count >= std::max(1, sim);
}

bool StopController::Doublebox::update(double cur_best, int min_iters){
    ++k;
    const bool improved = (cur_best < best);
    if (improved) best = cur_best;
    if (!std::isfinite(best)) return false;
    // Welford update with the best-so-far value of this iteration
    const double d = best - mean;
    mean += d / (double)k;
    m2   += d * (best - mean);
    const double var = (k > 1) ? m2 / (double)(k - 1) : 0.0;
    if (improved) var_at_last_improvement = var;
    return k >= (long long)std::max(1, min_iters) && var <= 0.5 * var_at_last_improvement;
}

bool StopController::checkRule(StopRule r, const std::vector<double>& sorted){
    const int n = (int)sorted.size();
    const double best  = sorted.front();
    const double worst = sorted.back();
    const int K = std::min(n, std::max(1, (int)std::ceil(n * opt_.sumRate)));
    switch (r){
        case StopRule::BSS: return bss_.update(best,  opt_.eps, opt_.sim);
        case StopRule::WSS: return wss_.update(worst, opt_.eps, opt_.sim);
        case StopRule::TSS: {
            double s = 0.0; for (int i = 0; i < K; ++i) s += sorted[i];           // best K
            return tss_.update(s, opt_.eps, opt_.sim);
        }
        case StopRule::BOSS: {
            double s = 0.0; for (int i = 0; i < K; ++i) s += sorted[n - 1 - i];   // worst K
            return boss_.update(s, opt_.eps, opt_.sim);
        }
        case StopRule::SRS: return srs_.update(worst - best, opt_.eps, opt_.sim);
        case StopRule::IRS: {
            bool stop = false;
            if (irs_has_prev_) {
                const double impr_best  = irs_prev_best_  - best;
                const double impr_worst = irs_prev_worst_ - worst;
                stop = irs_.update(std::fabs(impr_worst - impr_best), opt_.eps, opt_.sim);
            }
            irs_prev_best_ = best; irs_prev_worst_ = worst; irs_has_prev_ = true;
            return stop;
        }
        case StopRule::DOUBLEBOX: return dbox_.update(best, opt_.sim);
        case StopRule::MAXEVALS:  return false;
        default:                  return false;
    }
}

bool StopController::updateAndCheck(const std::vector<double>& fx){
    if (opt_.rule == StopRule::NONE || opt_.rule == StopRule::MAXEVALS) return false;
    if (fx.empty()) return false;
    std::vector<double> sorted;
    sorted.reserve(fx.size());
    for (double v : fx) sorted.push_back(std::isnan(v) ? std::numeric_limits<double>::infinity() : v);
    std::sort(sorted.begin(), sorted.end());

    if (opt_.rule == StopRule::ALL){
        // Every rule is updated every iteration (own state), then any may stop.
        static const StopRule rules[] = {StopRule::BSS, StopRule::WSS, StopRule::TSS, StopRule::BOSS,
                                         StopRule::SRS, StopRule::IRS, StopRule::DOUBLEBOX};
        bool stop = false;
        for (auto r : rules) stop = checkRule(r, sorted) || stop;
        return stop;
    }
    return checkRule(opt_.rule, sorted);
}
