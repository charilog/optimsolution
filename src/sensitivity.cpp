#ifdef OPTIM_HAVE_OPENMP
#include <omp.h>
#endif
#include "sensitivity.h"
#include "factory.h"
#include "optimizer.h"
#include "utils.h"
#include "success.h"
#include <fstream>
#include <sstream>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <cctype>

namespace optimsolution
{

    static std::string to_lower_copy(std::string s)
    {
        std::transform(s.begin(), s.end(), s.begin(),
                       [](unsigned char c)
                       { return (char)std::tolower(c); });
        return s;
    }
    static std::string to_upper_copy(std::string s)
    {
        std::transform(s.begin(), s.end(), s.begin(),
                       [](unsigned char c)
                       { return (char)std::toupper(c); });
        return s;
    }

    static double meanv(const std::vector<double> &v)
    {
        if (v.empty())
            return 0.0;
        double s = std::accumulate(v.begin(), v.end(), 0.0);
        return s / (double)v.size();
    }
    static double stdevv(const std::vector<double> &v)
    {
        if (v.size() < 2)
            return 0.0;
        double m = meanv(v);
        double acc = 0.0;
        for (double x : v)
        {
            double d = x - m;
            acc += d * d;
        }
        return std::sqrt(acc / (double)(v.size() - 1));
    }

    // Parameter value as text for MethodConfig: shortest exact form
    // (std::to_string used "%f", so e.g. 5e-7 became "0.000000").
    // Integer values are written without decimals so that integer and
    // boolean parameters (e.g. "1", "0") are read correctly.
    static std::string paramValueStr(double v)
    {
        if (std::isfinite(v) && v == std::floor(v) && std::fabs(v) < 1e15) {
            std::ostringstream s; s << (long long)v; return s.str();
        }
        std::ostringstream s; s << std::setprecision(17) << v; return s.str();
    }
    static std::string numStr(double v)
    {
        std::ostringstream s; s << std::setprecision(12) << v; return s.str();
    }

    // Helper to enumerate the cartesian grid of parameter values
    static void enumerate_grid(const std::vector<std::string> &params,
                               const std::unordered_map<std::string, std::vector<double>> &values,
                               std::vector<std::unordered_map<std::string, double>> &out)
    {
        if (params.empty())
        {
            out.push_back({});
            return;
        }
        // recursive product
        std::vector<size_t> idx(params.size(), 0);
        std::vector<size_t> sizes(params.size(), 0);
        for (size_t i = 0; i < params.size(); ++i)
        {
            auto it = values.find(params[i]);
            if (it == values.end() || it->second.empty())
                return;
            sizes[i] = it->second.size();
        }
        // total combinations
        size_t total = 1;
        for (size_t s : sizes)
            total *= s;
        out.reserve(out.size() + total);

        for (size_t t = 0; t < total; ++t)
        {
            std::unordered_map<std::string, double> comb;
            size_t carry = t;
            for (size_t i = 0; i < params.size(); ++i)
            {
                size_t sz = sizes[i];
                size_t pos = carry % sz;
                carry /= sz;
                comb[params[i]] = values.at(params[i])[pos];
            }
            out.push_back(std::move(comb));
        }
    }

    int run_sensitivity(const std::string &method,
                        const std::string &problem,
                        int dim,
                        const Config &cfg)
    {
        if (!cfg.sens.enabled)
        {
            std::cerr << "[sensitivity] Not enabled. Nothing to do.\n";
            return 0;
        }
        if (cfg.sens.params.empty())
        {
            std::cerr << "[sensitivity] No params specified (sensitivity.params). Nothing to do.\n";
            return 1;
        }

        // Build parameter combinations.
        //   grid           : every combination of the listed values;
        //   one-at-a-time  : (also "oat") one parameter varies over its
        //                    values while the others stay at their baseline
        //                    -- the value in the method's own section, or
        //                    the first listed value when the section does
        //                    not set it. (This mode used to be documented
        //                    but silently ran the grid.)
        std::vector<std::unordered_map<std::string, double>> combos;
        const std::string smode = to_lower_copy(cfg.sens.mode);
        if (smode == "one-at-a-time" || smode == "oat" || smode == "one_at_a_time")
        {
            std::unordered_map<std::string, double> base;
            for (const auto &p : cfg.sens.params)
            {
                auto it = cfg.sens.values.find(p);
                if (it == cfg.sens.values.end() || it->second.empty()) continue;
                base[p] = cfg.methodKV.getDbl(p, it->second.front());
            }
            combos.push_back(base);                       // the baseline itself
            for (const auto &p : cfg.sens.params)
            {
                auto it = cfg.sens.values.find(p);
                if (it == cfg.sens.values.end()) continue;
                for (double v : it->second)
                {
                    if (v == base[p]) continue;          // already the baseline
                    auto c = base;
                    c[p] = v;
                    combos.push_back(std::move(c));
                }
            }
        }
        else
        {
            if (smode != "grid")
                std::cerr << "[sensitivity] note: unknown mode '" << cfg.sens.mode
                          << "' (grid | one-at-a-time); running the full grid.\n";
            enumerate_grid(cfg.sens.params, cfg.sens.values, combos);
        }
        if (combos.empty())
        {
            std::cerr << "[sensitivity] No valid combinations.\n";
            return 2;
        }

        std::ofstream ofs(cfg.sens.output_csv);
        if (!ofs)
        {
            std::cerr << "[sensitivity] Cannot open output CSV: " << cfg.sens.output_csv << "\n";
            return 3;
        }

        // Success criterion (known f* + success_tol), the same as in the
        // single-run mode; see include/success.h.
        SuccessCriterion succ;
        {
            auto p0 = makeProblem(problem);
            if (p0) { p0->init(dim); succ = makeSuccessCriterion(*p0, cfg.g.success_tol); }
        }
        // End-of-run refinement exactly as in the single-run mode (it used to
        // be skipped here, so the same settings gave different results).
        bool        eff_end_refine = false;
        std::string eff_end_method;
        effectiveEndLocal(cfg, eff_end_refine, eff_end_method);

        // Warn about swept parameters the method never reads (a typo, or a
        // key of another method): such a sweep silently produced identical
        // rows. Detected by recording the keys configure() asks for. The
        // local methods read their settings through the local-search
        // section instead, so they are not checked.
        {
            static const char* kLocal[] = {"gd","lbfgs","bfgs","nm","cg","ncg","adam","mtsls1","sw","lbfgsb","hj","powell","rosen","cma11","bobyqa"};
            bool isLocal = false;
            for (const char* l : kLocal) if (to_lower_copy(method) == l) isLocal = true;
            auto p0 = makeProblem(problem);
            auto o0 = makeMethod(method);
            if (!isLocal && p0 && o0) {
                p0->init(dim);
                std::unordered_set<std::string> keys;
                MethodConfig traced = cfg.methodKV;
                traced.accessed = &keys;
                o0->setProblem(p0.get());
                o0->setGeneralOptions(cfg.g);
                o0->setEndLocalFromGlobal(eff_end_refine, eff_end_method);
                o0->configure(traced);
                for (const auto& prm : cfg.sens.params) {
                    if (!keys.count(to_lower_copy(prm))) {
                        std::cerr << "[sensitivity] warning: method '" << method << "' does not read parameter '"
                                  << prm << "' -- its values will not change the results.\n";
                    }
                }
            }
        }

        // CSV header
        ofs << "method,problem,dim";
        for (const auto &p : cfg.sens.params)
            ofs << "," << p;
        ofs << ",runs,mean_f,stdev_f,min_f,mean_evals,stdev_evals,success_rate\n";

        std::cout << "\n=== Sensitivity Analysis (" << method << " on " << problem
                  << ", D=" << dim << ") ===\n";

        for (const auto &comb : combos)
        {
            // Prepare a copy of methodKV with overrides
            MethodConfig methodKV = cfg.methodKV;
            for (const auto &kv : comb)
            {
                const std::string k_l = to_lower_copy(kv.first);
                const std::string k_u = to_upper_copy(kv.first);
                const std::string val = paramValueStr(kv.second);

                
                methodKV.kv[kv.first] = val; // (lower names)
                methodKV.kv[k_l] = val;      // lower
                methodKV.kv[k_u] = val;      // UPPER
            }

            const int RUNS = cfg.g.runs;
            std::vector<double> best_vals((size_t)RUNS, 0.0);
            std::vector<double> eval_counts((size_t)RUNS, 0.0);
            std::vector<double> hit_counts((size_t)RUNS, -1.0);
            std::vector<double> viol((size_t)RUNS, 0.0);
            int success = 0;

            int effective_pop = -1;
            int sens_error = 0; // 4 = unknown problem, 5 = unknown method

            // One sensitivity run: fully independent (own Problem, own
            // optimizer, deterministic per-run seed). Results are written
            // into index-addressed slots so serial and OpenMP-parallel
            // execution produce identical numbers.
            auto runOne = [&](int r, std::ostream* sink) -> int {
                auto prob = makeProblem(problem);
                if (!prob) return 4;
                prob->init(dim);
                prob->setMaxEvaluations(cfg.g.max_evals);

                auto opt = makeMethod(method);
                if (!opt) return 5;

                opt->setProblem(prob.get());
                opt->setSeed(cfg.g.seed_base + (unsigned long long)r);
                opt->setGeneralOptions(cfg.g);
                opt->setTermination(cfg.t);
                opt->setInitOptions(cfg.init);
                opt->setEndLocalFromGlobal(eff_end_refine, eff_end_method);
                opt->configure(methodKV);
                opt->setSuccessTarget(succ.defined, succ.target);
                // In parallel mode each run writes its progress lines into a
                // private discarded buffer so console output cannot interleave;
                // serial mode keeps the historical live output on stdout.
                if (sink) opt->setOutputStream(sink);

                auto res = opt->run();
                if (r == 0) effective_pop = opt->initialPopulation();
                best_vals[(size_t)r]   = res.fbest;
                eval_counts[(size_t)r] = (double)res.evals;
                hit_counts[(size_t)r]  = (double)res.hitEvals;
                viol[(size_t)r] = (prob->hasConstraints() && !res.xbest.empty()) ? prob->constraintViolation(res.xbest) : 0.0;
                return succ.isSuccess(res.fbest, viol[(size_t)r]) ? -1 : 0; // -1 marks success
            };

#ifdef OPTIM_HAVE_OPENMP
            const bool par = cfg.g.parallel_runs && RUNS > 1 && (problem.rfind("gkls", 0) != 0);
#else
            const bool par = false;
#endif
            if (!par)
            {
                for (int r = 0; r < RUNS; ++r)
                {
                    int rc = runOne(r, nullptr);
                    if (rc > 0)
                    {
                        std::cerr << (rc == 4 ? "Unknown problem: " + problem
                                              : "Unknown method: "  + method) << "\n";
                        return rc;
                    }
                    if (rc == -1) ++success;
                }
            }
#ifdef OPTIM_HAVE_OPENMP
            else
            {
                if (cfg.g.omp_threads > 0) omp_set_num_threads(cfg.g.omp_threads);
                int succ_count = 0;
                #pragma omp parallel for schedule(dynamic) reduction(+:succ_count)
                for (int r = 0; r < RUNS; ++r)
                {
                    std::ostringstream sink; // discarded per-run progress text
                    int rc = runOne(r, &sink);
                    if (rc > 0)
                    {
                        #pragma omp critical(optim_sens_error)
                        { if (sens_error == 0) sens_error = rc; }
                    }
                    else if (rc == -1) ++succ_count;
                }
                if (sens_error != 0)
                {
                    std::cerr << (sens_error == 4 ? "Unknown problem: " + problem
                                                  : "Unknown method: "  + method) << "\n";
                    return sens_error;
                }
                success = succ_count;
            }
#endif

            double m_f = meanv(best_vals);
            double sd_f = stdevv(best_vals);
            double min_f = best_vals.empty() ? 0.0 : *std::min_element(best_vals.begin(), best_vals.end());
            double m_e = meanv(eval_counts);
            double sd_e = stdevv(eval_counts);
            const double succ_rate = computeSuccessStats(succ, best_vals, eval_counts, hit_counts, viol).ratePct;
            (void)success; // same count as computeSuccessStats(); kept for the serial/parallel bookkeeping
            (void)effective_pop;

            // Console row
            std::ostringstream tag;
            bool first = true;
            for (const auto &p : cfg.sens.params)
            {
                auto it = comb.find(p);
                if (!first)
                    tag << ", ";
                tag << p << "=" << numStr(it == comb.end() ? 0.0 : it->second);
                first = false;
            }
            // BUGFIX: "std::fixed" used to stick to std::cout / the CSV after
            // the first row, so from the second row on every small value
            // (mean_f, min_f, parameter values below 1e-3, ...) was written
            // as 0.0000000000. Numbers are now formatted without touching
            // the stream state.
            std::ostringstream sr;
            if (succ.defined) sr << std::fixed << std::setprecision(1) << succ_rate << "%";
            else sr << "n/a";
            std::cout << "  [" << tag.str() << "]  "
                      << "mean=" << numStr(m_f)
                      << "  min=" << numStr(min_f)
                      << "  evals=" << (long long)m_e
                      << "  succ=" << sr.str() << "\n";

            // CSV row
            ofs << method << "," << problem << "," << dim;
            for (const auto &p : cfg.sens.params)
            {
                auto it = comb.find(p);
                ofs << "," << numStr(it == comb.end() ? 0.0 : it->second);
            }
            ofs << "," << RUNS
                << "," << numStr(m_f)
                << "," << numStr(sd_f)
                << "," << numStr(min_f)
                << "," << numStr(m_e)
                << "," << numStr(sd_e)
                << "," << (succ.defined ? numStr(succ_rate) : std::string())
                << "\n";
        }

        std::cout << "\nSaved sensitivity CSV to: " << cfg.sens.output_csv << "\n";
        return 0;
    }

} // namespace optimsolution
