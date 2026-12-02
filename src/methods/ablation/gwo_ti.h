// ABLATION VARIANT of gwo (translation-invariant ablation), generated for the integrity audit
// (optimsolution --audit --with-variants). Not listed among the methods; identical to
// gwo.cpp except for the line(s) marked below. See README, Integrity audit.
//   was: std::fabs(C1 * Xa[j] - X_[i][j])
//   now: std::fabs(C1 * (Xa[j] - X_[i][j]))
//   was: std::fabs(C2 * Xb[j] - X_[i][j])
//   now: std::fabs(C2 * (Xb[j] - X_[i][j]))
//   was: std::fabs(C3 * Xd[j] - X_[i][j])
//   now: std::fabs(C3 * (Xd[j] - X_[i][j]))
#pragma once
#include "optimizer.h"
#include <vector>
#include <string>

namespace optimsolution {

// Grey Wolf Optimizer (baseline)
class GWO_TI : public Optimizer {
public:
    GWO_TI() = default;
    ~GWO_TI() override = default;
	std::string methodShortName() const override { return "gwo_ti"; }
	std::string methodFullName()  const override { return "Grey Wolf Optimizer [translation-invariant ablation]"; }

    // Opt-in to "[global] max_evals = <N>xD" (budget scales with the
    // problem's dimension) -- see options.h. Every other method is
    // unaffected by this override existing here.
    void setGeneralOptions(const GeneralOptions& g) override {
        Optimizer::setGeneralOptions(g);
        if (g.max_evals_per_dim > 0 && prob_) {
            max_evals_ = g.max_evals_per_dim * (long long)prob_->dimension();
        }
    }

    // Settings from [gwo]
    void configure(const MethodConfig& mc) override {
        // population=0 (or unset): literature default (Mirjalili, Mirjalili &
        // Lewis, "Grey Wolf Optimizer," Adv. Eng. Softw. 69 (2014)) -- the
        // paper's own benchmark experiments use 30 search agents throughout,
        // and this has become the near-universal convention for GWO_TI in the
        // follow-up literature. Previously population=0 silently fell back to
        // whatever [global] population was (default 100), not GWO_TI's own
        // default -- fixed here.
        int pop_override = mc.getInt("population", 0);
        pop_ = (pop_override > 0) ? pop_override : 30;

        a_start_ = mc.getDbl("a_start", a_start_);
        a_end_   = mc.getDbl("a_end",   a_end_);
        if (a_start_ < 0.0) a_start_ = 0.0;
        if (a_end_   < 0.0) a_end_   = 0.0;

        jitter_sigma_ = mc.getDbl("jitter_sigma", jitter_sigma_);
        if (jitter_sigma_ < 0.0) jitter_sigma_ = 0.0;

        local_method_ = mc.getStr("local_method", local_method_);
        for (auto& c: local_method_) c = (char)std::tolower((unsigned char)c);
        double lr = mc.getDbl("local_rate", local_rate_);
        if (lr < 0.0) lr = 0.0; if (lr > 1.0) lr = 1.0;
        local_rate_ = lr;
    }

    // Enable/disable final local refinement from [global]
    void setEndLocalFromGlobal(bool enable, const std::string& method) override {
        end_local_refine_ = enable;
        end_local_method_ = method;
    }

protected:
    void init() override;
    void one_iteration() override;
    void end() override;

private:
    using Vec = std::vector<double>;

    double eval(const Vec& x) { return prob_->evaluate(x); }
    void   ensureBounds(Vec& x);
    void   elitismInject();              // Keeps the best solution inside FX_/X_ (replaces the worst).
    double progress01() const;           // calls/max_evals clamped

    void   computeLeaders(int& a, int& b, int& c) const; // indices alpha,beta,delta

private:
    // population
    std::vector<Vec> X_;
    std::vector<double> FX_;

    // params
    double a_start_{2.0};
    double a_end_{0.0};
    double jitter_sigma_{0.0};

    // in-run local
    std::string local_method_{"lbfgs"};
    double      local_rate_{0.0};

    // final local
    bool        end_local_refine_{false};
    std::string end_local_method_{};
};

} // namespace optimsolution
