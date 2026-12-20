#pragma once
#include "optimizer.h"
#include <vector>
#include <random>
#include <limits>
#include <numeric>
#include <algorithm>
#include <string>
#include <cctype>
#include <cmath>

namespace optimsolution {

// Moth-Flame Optimization -- faithful to
//   S. Mirjalili, "Moth-flame optimization algorithm: A novel nature-inspired
//   heuristic paradigm", Knowledge-Based Systems 89 (2015) 228-249,
//   doi:10.1016/j.knosys.2015.07.006, and the author's reference MATLAB code.
//
//   * spiral  S(M_i,F_j) = D_i * e^{b t} * cos(2 pi t) + F_j,  D_i = |F_j - M_i|  (eq. 3.12-3.13)
//   * t ~ U[r, 1], r decreasing linearly from -1 to -2                            (Sec. 3.1)
//   * flame_no = round(N - l (N-1)/T)                                            (eq. 3.14)
//   * flames = best N of (previous flames U current moths) every iteration
//   * moths always take their new position (no greedy selection, no elitism)
//
// The in-run / end-of-run local search hooks are framework extensions that are
// NOT part of the paper; they are off by default (local_rate = 0). In-run local
// search is applied to the flame memory so the moth dynamics stay as published.
class MFO : public Optimizer {
public:
    MFO() = default;
    ~MFO() override = default;

    std::string methodShortName() const override { return "MFO"; }
    std::string methodFullName()  const override { return "Moth-Flame Optimization"; }

    void setEndLocalFromGlobal(bool enable, const std::string& method) override {
        end_local_refine_ = enable;
        end_local_method_ = method;
    }

    void configure(const MethodConfig& mc) override {
        // helpers
        auto to_lower = [](std::string s){ for (auto &c: s) c = (char)std::tolower((unsigned char)c); return s; };
        auto trim = [](std::string s){
            size_t a = 0, b = s.size();
            while (a < b && std::isspace((unsigned char)s[a])) ++a;
            while (b > a && std::isspace((unsigned char)s[b-1])) --b;
            return s.substr(a, b-a);
        };
        auto parse_bool = [&](std::string s, bool fb)->bool{
            s = to_lower(trim(s));
            if (s=="1"||s=="true"||s=="on"||s=="yes") return true;
            if (s=="0"||s=="false"||s=="off"||s=="no") return false;
            return fb;
        };
        auto parse_int = [&](std::string s, int fb)->int{
            s = trim(s); if (s.empty()) return fb;
            try{ size_t pos=0; long v=std::stol(s,&pos); if(pos==s.size()) return (int)v; }catch(...) {}
            return fb;
        };
        auto parse_double = [&](std::string s, double fb)->double{
            s = trim(s); if (s.empty()) return fb;
            try{ size_t pos=0; double v=std::stod(s,&pos); if(pos==s.size() && std::isfinite(v)) return v; }catch(...) {}
            return fb;
        };

        // spiral constant b
        b_ = mc.getDbl("b", b_);
        b_ = parse_double(mc.getStr("b", std::to_string(b_)), b_);
        if (!std::isfinite(b_) || b_ <= 0.0) b_ = 1.0;

        // In-run local (aliases)
        std::string lm = mc.getStr("local_method",
                         mc.getStr("local.method",
                         mc.getStr("inrun_local",
                         local_method_)));
        lm = to_lower(trim(lm));

        double lr = mc.getDbl("local_rate",
                      mc.getDbl("local.rate",
                      mc.getDbl("inrun_rate",
                      local_rate_)));
        lr = parse_double(mc.getStr("local_rate",
                   mc.getStr("local.rate",
                   mc.getStr("inrun_rate", std::to_string(lr)))), lr);

        if (lr < 0.0) lr = 0.0;
        if (lr > 1.0) lr = 1.0;
        if (lm == "none" || lm == "off" || lm == "0") {
            local_method_.clear();
            local_rate_ = 0.0;
        } else {
            local_method_ = lm;
            local_rate_   = lr;
        }

        // Population override from [mfo]
        int p = -1;
        p = mc.getInt("population",
            mc.getInt("Population",
            mc.getInt("pop",
            mc.getInt("Pop", -1))));
        if (p < 0) p = parse_int(mc.getStr("population", ""), -1);
        if (p < 0) p = parse_int(mc.getStr("Population", ""), -1);
        if (p < 0) p = parse_int(mc.getStr("pop", ""), -1);
        if (p < 0) p = parse_int(mc.getStr("Pop", ""), -1);
        if (p >= 4) {
            pop_override_ = p;
            this->setPopulation(pop_override_);
        }

        // Final local at end (aliases; also accepts typo end_local_refin)
        int flg = mc.getInt("end_local_refine",
                  mc.getInt("final_local",
                  mc.getInt("final.local",
                  end_local_refine_ ? 1 : 0)));
        flg = mc.getInt("end_local_refin", flg);
        std::string flg_s = mc.getStr("end_local_refine",
                            mc.getStr("final_local",
                            mc.getStr("final.local",
                            mc.getStr("end_local_refin", std::string{}))));
        bool fl_enable = parse_bool(flg_s, flg != 0);

        std::string flm = mc.getStr("end_local_method",
                          mc.getStr("final_local_method",
                          mc.getStr("final.method",
                          end_local_method_)));
        flm = to_lower(trim(flm));

        end_local_refine_ = fl_enable;
        end_local_method_ = flm;

        debug_mfo_ = mc.getInt("debug_mfo", debug_mfo_);
        debug_mfo_ = parse_int(mc.getStr("debug_mfo", std::to_string(debug_mfo_)), debug_mfo_);
    }

    void init() override;
    void one_iteration() override;
    void end() override;

private:
    using Vec = std::vector<double>;
    void ensureBounds(Vec& v);
    inline double eval(const Vec& v){
        double f = prob_->evaluate(v);
        if (!std::isfinite(f)) f = 1e100;
        return f;
    }

private:
    // Moths (current positions, always replaced: no greedy selection).
    std::vector<Vec>    X_;
    std::vector<double> FX_;
    // Flames: the N best solutions found so far, sorted (memory, eq. 3.14 / Fig. 7).
    std::vector<Vec>    flames_;
    std::vector<double> FF_;
    // Number of iterations T of the run, derived from the evaluation budget.
    long long           T_ = 1;

    std::string local_method_ = "lbfgs";
    double      local_rate_   = 0.0;

    bool        end_local_refine_ = false;
    std::string end_local_method_;

    int         debug_mfo_ = 0;
    int         pop_override_ = -1;

    double      b_ = 1.0;
    long long   iter_ = 0;
};

} // namespace optimsolution
