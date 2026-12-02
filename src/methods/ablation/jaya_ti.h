// ABLATION VARIANT of jaya (translation-invariant ablation), generated for the integrity audit
// (optimsolution --audit --with-variants). Not listed among the methods; identical to
// jaya.cpp except for the line(s) marked below. See README, Integrity audit.
//   was: const double ref = use_abs_ ? std::abs(xij) : xij;
//   now: const double ref = xij;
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

class JAYA_TI : public Optimizer {
public:
    JAYA_TI() = default;
    ~JAYA_TI() override = default;

    std::string methodShortName() const override { return "JAYA_TI"; }
    std::string methodFullName()  const override { return "JAYA_TI (Jaya Optimization Algorithm) [translation-invariant ablation]"; }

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

        // Population override from [jaya] (aliases & robust parsing)
        int p = -1;
        p = mc.getInt("population",
            mc.getInt("Population",
            mc.getInt("pop",
            mc.getInt("Pop", -1))));
        if (p < 0) p = parse_int(mc.getStr("population", ""), -1);
        if (p < 0) p = parse_int(mc.getStr("Population", ""), -1);
        if (p < 0) p = parse_int(mc.getStr("pop", ""), -1);
        if (p < 0) p = parse_int(mc.getStr("Pop", ""), -1);
        if (p >= 3) {
            pop_override_ = p;
            // base value is updated immediately so it is printed correctly in the header
            this->setPopulation(pop_override_);
        }

        // JAYA_TI option: whether to use |x| in update (as in the original Rao 2016 definition)
        {
            int ua = mc.getInt("use_abs",
                     mc.getInt("useabs",
                     mc.getInt("abs", use_abs_ ? 1 : 0)));
            std::string uas = mc.getStr("use_abs",
                              mc.getStr("useabs",
                              mc.getStr("abs", std::string{})));
            use_abs_ = parse_bool(uas, ua != 0);
        }

        // Final local at end (aliases; also accepts the typo end_local_refin)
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

        // Optional echo flag
        debug_jaya_ = mc.getInt("debug_jaya", debug_jaya_);
        debug_jaya_ = parse_int(mc.getStr("debug_jaya", std::to_string(debug_jaya_)), debug_jaya_);
    }

protected:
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
    std::vector<Vec>    X_;
    std::vector<double> FX_;

    std::string local_method_ = "lbfgs";
    double      local_rate_   = 0.0;

    bool        use_abs_ = true;

    bool        end_local_refine_ = false;
    std::string end_local_method_;

    int         debug_jaya_ = 0;
    int         pop_override_ = -1;
};

} // namespace optimsolution
