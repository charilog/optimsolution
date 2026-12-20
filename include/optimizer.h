#pragma once

#include "capped_problem.h"
#include <random>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <limits>
#include <utility>
#include <string>
#include <cctype>
#include <sstream>

#include "problem.h"
#include "stop.h"
#include "options.h"
#include "localsearch.h"
#include "profiler.h"

namespace optimsolution
{

    struct Result
    {
        Vec xbest;
        double fbest{std::numeric_limits<double>::infinity()};
        long long evals{0};
        double seconds{0.0};
        int iters{0};
        // Evaluations used when best_f first reached the success target (see
        // Optimizer::setSuccessTarget()): the number of the evaluation that
        // first reached it (Problem::firstHitCall()); -1 = target never
        // reached or no target set.
        long long hitEvals{-1};
        // How many local searches actually ran in this run (in-run, i.e.
        // local_rate, and end-of-run refinement).
        long long inrunLocalSearches{0};
        long long endLocalSearches{0};
    };

    class Optimizer
    {
    public:
        Optimizer() = default;
        virtual ~Optimizer() = default;
		
		virtual std::string methodShortName() const { return "unknown"; }
		virtual std::string methodFullName()  const { return methodShortName(); }

        const Profiler &profiler() const { return profiler_; }

        void setProblem(Problem *p) { prob_ = p; }
        void setSeed(unsigned long long s) { rng_.seed(s); }
        void setPopulation(int n) { pop_ = (n > 3 ? n : 50); }
        int  population() const { return pop_; }

        // The population size actually in effect once init() has resolved it
        // (e.g. a method-specific, dimension-dependent default computed once
        // the problem is known). Captured right after init() in run(), i.e.
        // before any population-size-reduction schedule (NLPSR/LPSR) has had
        // a chance to shrink pop_. Reporting code should read this instead of
        // population() when it needs the *initial* population size, since
        // population() alone reflects whatever configure() set (which, for
        // methods that defer sizing to init(), is still the global/default
        // value at that point).
        int  initialPopulation() const { return init_population_; }

        // Reporting code (e.g. the batch summary CSV) should read this
        // instead of GeneralOptions::max_evals when it needs the *actual*
        // per-run budget: when "[global] max_evals = <N>xD" is used,
        // max_evals_ ends up scaled by the problem's dimension for every
        // method uniformly (see setGeneralOptions() below), while
        // GeneralOptions::max_evals stays the raw, unscaled config value
        // (N) for every method uniformly.
        long long maxEvaluations() const { return max_evals_; }

        virtual void setGeneralOptions(const GeneralOptions &g)
        {
            pop_       = g.population;
            max_iters_ = g.max_iters;
            max_evals_ = g.max_evals;
            // BUGFIX: "[global] max_evals = <N>xD" (per-dimension budget)
            // used to be honored only by the handful of methods that
            // individually re-implemented this same check in their own
            // setGeneralOptions() override (jso, cmaes, lmcmaes, ea4eig,
            // pso, gwo, sparq, acor, rde, sa) -- every other method simply
            // inherited this base implementation and silently kept the raw
            // "N" from "NxD" (the "xD" suffix was dropped), instead of
            // N * dimension. Applying the same scaling here, once, makes
            // every method honor "NxD" the same way. This runs BEFORE any
            // per-method override's own body (each override calls
            // Optimizer::setGeneralOptions(g) first), so for the 10
            // methods above this is a harmless no-op recomputation of the
            // exact same value; their own override code is left untouched.
            if (g.max_evals_per_dim > 0 && prob_) {
                max_evals_ = g.max_evals_per_dim * (long long)prob_->dimension();
            }
        }

        void setTermination(const TerminationOptions &t) { topt_ = t; }
        void setInitOptions(const InitOptions &io)       { initopt_ = io; }

        // Success target (f* + success_tol, see include/success.h). When set,
        // run() records in Result::hitEvals the evaluations used by the end of
        // the iteration in which best_f first reached it. Purely a
        // measurement: it never changes how a method searches or stops.
        void setSuccessTarget(bool enabled, double target)
        {
            has_success_target_ = enabled;
            success_target_     = target;
        }

        // method-specific options (e.g.: [de], [bho], [nm], [lbfgs]...)
        virtual void configure(const MethodConfig &) {}

        // --- Final local @ end (GLOBAL hook) ---
     
        virtual void setEndLocalFromGlobal(bool enable, const std::string& method)
        {
            std::string m  = method;
            std::string ml = m;
            for (auto &c : ml) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));

            if (ml.empty() || ml == "none" || ml == "off" || ml == "0") {
                final_local_enabled_ = false;
                final_local_method_.clear();
            } else {
                final_local_enabled_ = enable;
                if (!final_local_enabled_) final_local_method_.clear();
                else final_local_method_ = m;
            }
        }

        // Getters 
        bool finalLocalEnabled() const        { return final_local_enabled_; }
        const std::string& finalLocalMethod() const { return final_local_method_; }

        
        void setRunIndex(int r) { run_index_ = r; }

        // Output stream for per-iteration progress lines (printBest).
        // Defaults to std::cout. In OpenMP parallel-runs mode each run is
        // given its own buffer so console output never interleaves between
        // threads; buffered text is replayed in run order afterwards.
        void setOutputStream(std::ostream* os) { out_ = (os ? os : &std::cout); }

        // Optional: when set, the best-so-far (x1, x2) trajectory is appended to this
        // stream once per iteration (only when the problem is 2D). Used by the GUI's
        // "Landscape" tab to animate exploration -> exploitation over a 2D contour.
        // Never owned by the Optimizer.
        void setLandscapeStream(std::ostream* os) { landscape_os_ = os; }
        std::ostream& out() const { return *out_; }

        Result run()
        {
            stop_.configure(topt_, pop_);
            profiler_.startRun(prob_ ? prob_->calls() : 0);
            hit_evals_ = -1;
            if (prob_) prob_->setHitTarget(has_success_target_, success_target_);
            ls_inrun_calls_ = 0;
            ls_end_calls_ = 0;
            printed_any_ = false;

            init();
            // Snapshot the population right after initialization, before any
            // population-size-reduction schedule can shrink it. This is the
            // value that should be reported as "the population used", for
            // methods (jSO, mLSHADE-RL, NL-SHADE-LBC, LM-CMA-ES, ...)
            // that only resolve their literature-recommended, dimension-
            // dependent default inside init() rather than in configure().
            init_population_ = pop_;
            logLandscapePoint();
            recordSuccessHit();

            while (!terminated())
            {
                profiler_.startIter();
                one_iteration();
                profiler_.endIter(prob_ ? prob_->calls() : 0);
                logLandscapePoint();
                recordSuccessHit();
                if (terminated()) break;
            }

            // From here on localSearch() is the optional end-of-run refinement
            // ([global]/[method] end_local_refine), which by design runs after
            // the main budget; see localSearch() below.
            in_end_phase_ = true;
            end();
            // BUGFIX (end-of-run refinement silently skipped): a handful of
            // methods (arq, arq2, sparq, ...) have no end() code
            // for it, so end_local_refine = 1 did nothing for them while the
            // run summary still reported "Local search (in-end): lbfgs". When
            // the refinement is enabled for this method (see
            // setEndLocalFromGlobal()) and its own end() did not run one, it
            // is applied here, once, to the final best point -- exactly what
            // the other methods do in their end().
            if (final_local_enabled_ && !final_local_method_.empty() &&
                ls_end_calls_ == 0 && prob_ && !best_x_.empty())
            {
                auto res = localSearch(final_local_method_, best_x_);
                if (!res.first.empty() && std::isfinite(res.second) && res.second < best_f_)
                {
                    best_f_ = res.second;
                    best_x_ = res.first;
                }
            }
            in_end_phase_ = false;
            recordSuccessHit();

            // BUGFIX (convergence trace one step behind): some methods (bho,
            // psao, sao, ...) improved best_f after their last progress line,
            // so the last value of *_convergence.csv -- which the GUI batch
            // tables use as the run's result -- was worse than the value the
            // run actually returned. One closing line is written whenever the
            // last line does not show the final best_f / evaluation count.
            if (prob_ && (!printed_any_ || !(last_print_f_ == best_f_) ||
                          last_print_evals_ != prob_->calls()))
            {
                printBest();
            }

            profiler_.endRun(prob_ ? prob_->calls() : 0);

            Result r;
            r.xbest  = best_x_;
            r.fbest  = best_f_;
            r.evals  = (prob_ ? prob_->calls() : 0);
            r.seconds= profiler_.runSeconds();
            r.iters  = iters_;
            r.hitEvals = hit_evals_;
            r.inrunLocalSearches = ls_inrun_calls_;
            r.endLocalSearches   = ls_end_calls_;
            return r;
        }

    protected:
        virtual void init() = 0;
        virtual void one_iteration() = 0;

        
        virtual void end() {}

        // Fraction of the run budget already used, in [0,1]: the larger of
        // iterations/max_iters and evaluations/max_evals. Schedules (inertia,
        // step sizes, ...) must use this rather than iters_/max_iters_ alone:
        // max_iters is normally just a large safety cap (5,000,000 in the
        // default cfg) while the real budget is max_evals, so iters_/max_iters_
        // stays ~0 for the whole run and the schedule never advances.
        double progressFraction() const
        {
            double p = 0.0;
            if (max_iters_ > 0) p = std::max(p, (double)iters_ / (double)max_iters_);
            if (max_evals_ > 0 && prob_) p = std::max(p, (double)prob_->calls() / (double)max_evals_);
            return std::min(1.0, std::max(0.0, p));
        }

        bool terminated() const
        {
            if (!prob_) return true;
            if (prob_->calls() >= max_evals_) return true;
            if (iters_ >= max_iters_) return true;
            return stopReached_;
        }

        void updateStop(const std::vector<double> &fx)
        {
            stopReached_ = stop_.updateAndCheck(fx);
            ++iters_;
        }

        
        void printBest() const
        {
            emitProgressLine(iters_, prob_ ? prob_->calls() : 0, best_f_);
        }

        // One progress line "[Run r | iter i | evals e] best_f = f". These
        // lines are parsed into *_convergence.csv, whose last value per run is
        // what the GUI batch tables (Value/Mean/SD, rankings, Wilcoxon) use.
        //
        // BUGFIX (precision): f used to be written as std::fixed with 12
        // decimals, so every value below 5e-13 became 0 (a method reaching
        // 1e-30 tied with one stopping at 1e-13) and other values kept only 12
        // decimals. f is now written with 15 significant digits, in
        // scientific notation when needed, formatted in a private buffer so
        // that the stream's own flags are left untouched (std::fixed used to
        // stick to std::cout after the first progress line).
        void emitProgressLine(int iter, long long evals, double f) const
        {
            std::ostringstream fs;
            fs << std::setprecision(15) << f;
            std::ostream& os = *out_;
            os << "[";
            if (run_index_ >= 0) {
                os << "Run " << (run_index_ + 1) << " | ";
            }
            os << "iter " << iter
               << " | evals " << evals
               << "] best_f = " << fs.str() << "\n";
            printed_any_      = true;
            last_print_f_     = f;
            last_print_evals_ = evals;
        }

        // See setSuccessTarget(): first time best_f reaches the target.
        void recordSuccessHit()
        {
            if (has_success_target_ && hit_evals_ < 0 && prob_)
            {
                // the evaluation that first reached the target, counted by the
                // problem itself; otherwise (e.g. a point evaluated outside
                // evaluate()) the end of the iteration in which best_f reached it
                const long long h = prob_->firstHitCall();
                if (h >= 0) hit_evals_ = h;
                else if (std::isfinite(best_f_) && best_f_ <= success_target_)
                    hit_evals_ = prob_->calls();
            }
        }

        // Appends one row (run,iter,evals,best_f,x1,x2) to the landscape stream, if set
        // and the problem is exactly 2D. No-op otherwise.
        void logLandscapePoint() const
        {
            if (!landscape_os_ || best_x_.size() != 2) return;
            (*landscape_os_) << run_index_ << "," << iters_ << ","
                             << (prob_ ? prob_->calls() : 0) << ","
                             << std::setprecision(15) << best_f_ << ","
                             << best_x_[0] << "," << best_x_[1] << "\n";
        }

        
        std::pair<Vec, double> localSearch(const std::string &localName, const Vec &x0)
        {
            std::string s = localName;
            for (auto &c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (s.empty() || s == "none" || s == "off" || s == "0")
            {
                // No local search: report x0's value without spending an
                // evaluation beyond the budget.
                double f = std::numeric_limits<double>::infinity();
                if (prob_ && (in_end_phase_ || prob_->calls() < max_evals_)) f = prob_->evaluate(x0);
                return { x0, f };
            }
            // BUGFIX: in-run local searches (local_rate > 0) used to run with no
            // evaluation cap, so a method could exceed max_evals by an arbitrary
            // amount. They are now capped at the run budget. The end-of-run
            // refinement (called from end()) keeps its previous, uncapped
            // behaviour, since it is an explicit post-budget option.
            const long long cap = in_end_phase_ ? -1LL : max_evals_;
            if (!in_end_phase_ && prob_ && prob_->calls() >= max_evals_) {
                double f = std::numeric_limits<double>::infinity();
                return { x0, f };
            }
            // Island methods call this from inside "#pragma omp parallel for";
            // the local searches use the shared rng_ (Nelder-Mead), so they are
            // serialised to avoid a data race on it.
            std::pair<Vec, double> res;
#ifdef _OPENMP
#pragma omp critical(optimsolution_local_search)
#endif
            {
                if (cap > 0) {
                    // Hard cap (see include/capped_problem.h): the search
                    // cannot overshoot the budget inside one iteration.
                    CappedProblem capped(prob_, cap);
                    res = runLocalSearch(localName, &capped, rng_, x0, -1, cap);
                } else {
                    res = runLocalSearch(localName, prob_, rng_, x0, -1, cap);
                }
                // Counted so that the run summary reports what really ran
                // (some methods have no in-run local search at all).
                if (in_end_phase_) ++ls_end_calls_; else ++ls_inrun_calls_;
            }
            return res;
        }

        
        Problem *prob_{nullptr};
        std::mt19937_64 rng_{std::random_device{}()};

        int        pop_{100};
        int        init_population_{0}; // pop_ snapshotted right after init(), see run()
        int        max_iters_{1000};
        long long  max_evals_{150000};

        StopController      stop_;
        TerminationOptions  topt_;
        bool                stopReached_{false};
        int                 iters_{0};

        InitOptions         initopt_;

        Vec    best_x_;
        double best_f_{std::numeric_limits<double>::infinity()};

        Profiler profiler_;

        // --- effective final-local  ---
        bool        final_local_enabled_{false};
        std::string final_local_method_;

        // --- NEW: index of run for logging ---
        int         run_index_{-1};

        // --- output sink for progress lines (never owned) ---
        std::ostream* out_{&std::cout};

        // --- true while end() runs (end-of-run local refinement) ---
        bool          in_end_phase_{false};

        // --- optional landscape trajectory log sink (never owned) ---
        std::ostream* landscape_os_{nullptr};

        // --- success target / hitting time (see setSuccessTarget()) ---
        bool        has_success_target_{false};
        double      success_target_{0.0};
        long long   hit_evals_{-1};

        // --- local searches actually run in the current run ---
        long long   ls_inrun_calls_{0};
        long long   ls_end_calls_{0};

        // --- last progress line written (see emitProgressLine()) ---
        mutable bool      printed_any_{false};
        mutable double    last_print_f_{0.0};
        mutable long long last_print_evals_{-1};
    };

} // namespace optimsolution
