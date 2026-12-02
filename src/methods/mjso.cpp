// MjSO -- Modified jSO (Shen et al., Symmetry 2021, 13(1), 63); see mjso.h.
#include "mjso.h"
#include "init.h"

#include <numeric>
#include <cctype>

namespace optimsolution {

void MJSO::configure(const MethodConfig& mc)
{
    // If a population is provided in [mjso], it takes precedence.
    int pop_override = mc.getInt("population", 0);
    if (pop_override > 3) {
        pop_init_ = pop_override;
    } else {
        // population=0 (or unset): defer to the literature-recommended
        // default, resolved once the problem dimension is known in init().
        pop_init_ = 0;
    }

    // The Optimizer is also configured to appear correctly in the summary.
    setPopulation(pop_init_);

    // np_min
    pop_min_ = mc.getInt("np_min", pop_min_);
    if (pop_min_ < 4) pop_min_ = 4;
    if (pop_min_ > pop_init_) pop_min_ = pop_init_;

    // H (memory size)
    H_ = mc.getInt("H", H_);
    if (H_ < 1) H_ = 1;

    c_mem_ = mc.getDbl("c_mem", c_mem_);
    if (c_mem_ <= 0.0 || c_mem_ > 1.0) c_mem_ = 0.1;

    // p_min / p_max.
    // "pmin"/"pmax" accepted as aliases (older optimsolution.cfg spelling,
    // which was silently ignored before).
    pmin_ = mc.getDbl("p_min", mc.getDbl("pmin", pmin_));
    pmax_ = mc.getDbl("p_max", mc.getDbl("pmax", pmax_));
    if (pmin_ <= 0.0) pmin_ = 0.05;
    if (pmax_ <= pmin_) pmax_ = std::max(2.0 * pmin_, 0.25);

    arc_rate_ = mc.getDbl("arc_rate", arc_rate_);
    if (arc_rate_ < 0.0) arc_rate_ = 0.0;

    cauchy_scale_F_ = mc.getDbl("cauchy_scale_F", cauchy_scale_F_);
    if (cauchy_scale_F_ <= 0.0) cauchy_scale_F_ = 0.1;

    normal_std_CR_ = mc.getDbl("normal_std_CR", normal_std_CR_);
    if (normal_std_CR_ <= 0.0) normal_std_CR_ = 0.1;

    // MjSO keys.
    restart_xi_ = mc.getDbl("restart_xi", restart_xi_);
    if (!(restart_xi_ >= 0.0)) restart_xi_ = 0.0;   // 0 disables the restart
    f_uniform_lo_    = mc.getDbl("f_uniform_lo", f_uniform_lo_);
    f_uniform_width_ = mc.getDbl("f_uniform_width", f_uniform_width_);
    if (f_uniform_width_ < 0.0) f_uniform_width_ = 0.0;
    f_switch_ = mc.getDbl("f_switch", f_switch_);
    if (f_switch_ < 0.0) f_switch_ = 0.0;
    if (f_switch_ > 1.0) f_switch_ = 1.0;

    // In-run local search
    local_method_ = mc.getStr("local_method", local_method_);
    for (auto& c : local_method_) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }

    double lr = mc.getDbl("local_rate", local_rate_);
    if (lr < 0.0) lr = 0.0;
    if (lr > 1.0) lr = 1.0;
    local_rate_ = lr;
}

void MJSO::init()
{
    if (!prob_) return;
    const int D = prob_->dimension();
    if (D <= 0) return;

    // population=0 (or missing): literature-recommended default
    // (Brest et al. 2017), NPinit = ceil(25*sqrt(D)*ln(D)).
    if (pop_init_ <= 0) {
        pop_init_ = static_cast<int>(std::ceil(25.0 * std::sqrt(static_cast<double>(D)) * std::log(static_cast<double>(D))));
        if (pop_init_ < 4) pop_init_ = 4;
        setPopulation(pop_init_);
    }

    if (pop_min_ < 4) pop_min_ = 4;
    if (pop_min_ > pop_init_) pop_min_ = pop_init_;

    Initializer initSampler;
    initSampler.configure(initopt_);

    X_.clear();
    FX_.clear();
    archive_.clear();

    X_ = initSampler.samplePopulation(*prob_, rng_, pop_init_);
    FX_.assign(X_.size(), std::numeric_limits<double>::infinity());

    best_x_.assign(D, 0.0);
    best_f_ = std::numeric_limits<double>::infinity();

    for (size_t i = 0; i < X_.size(); ++i) {
        FX_[i] = eval(X_[i]);
        if (FX_[i] < best_f_) {
            best_f_ = FX_[i];
            best_x_ = X_[i];
        }
        if (prob_->calls() >= max_evals_) break;
    }

    // MjSO memory initialization (Algorithm 2: all entries 0.5).
    MF_.assign(H_, 0.5);
    MCR_.assign(H_, 0.5);
    if (H_ > 0) {
        MF_[H_ - 1]  = 0.9;
        MCR_[H_ - 1] = 0.9;
    }
    mem_idx_ = 0;
    restarts_ = 0;

    updateStop(FX_);
    printBest();
}

void MJSO::ensureInBounds(Vec& x)
{
    const auto& L = prob_->lb();
    const auto& U = prob_->ub();
    for (size_t j = 0; j < x.size(); ++j) {
        if (!std::isfinite(x[j])) x[j] = 0.5 * (L[j] + U[j]);
        if (x[j] < L[j]) x[j] = L[j];
        if (x[j] > U[j]) x[j] = U[j];
    }
}

bool MJSO::isInBounds(const Vec& x) const
{
    if (!prob_) return false;
    const auto& L = prob_->lb();
    const auto& U = prob_->ub();
    if (x.size() != L.size() || x.size() != U.size()) return false;
    for (size_t j = 0; j < x.size(); ++j) {
        if (!std::isfinite(x[j])) return false;
        if (x[j] < L[j] || x[j] > U[j]) return false;
    }
    return true;
}

void MJSO::trimArchive(int max_size)
{
    if (max_size < 0) max_size = 0;
    while ((int)archive_.size() > max_size) {
        std::uniform_int_distribution<int> Ui_arc(0, (int)archive_.size() - 1);
        archive_.erase(archive_.begin() + Ui_arc(rng_));
    }
}

void MJSO::one_iteration()
{
    if (!prob_) return;
    if (X_.empty()) return;
    if (prob_->calls() >= max_evals_) return;

    const int D = prob_->dimension();
    int N = static_cast<int>(X_.size());
    if (N < 4) return;

    const double maxFES = static_cast<double>(std::max<long long>(max_evals_, 1));
    double nfes = static_cast<double>(prob_->calls());

    // --- Linear population size reduction (kept as configured) ---
    int targetN = static_cast<int>(
        std::round(pop_init_ - (pop_init_ - pop_min_) * (nfes / maxFES))
    );
    if (targetN < pop_min_)  targetN = pop_min_;
    if (targetN > pop_init_) targetN = pop_init_;

    if (targetN < N) {
        std::vector<int> idx(N);
        std::iota(idx.begin(), idx.end(), 0);
        std::sort(idx.begin(), idx.end(),
                  [&](int a, int b) { return FX_[a] < FX_[b]; });

        std::vector<Vec>    newX;
        std::vector<double> newF;
        newX.reserve(targetN);
        newF.reserve(targetN);

        for (int k = 0; k < targetN; ++k) {
            newX.push_back(X_[idx[k]]);
            newF.push_back(FX_[idx[k]]);
        }
        X_.swap(newX);
        FX_.swap(newF);
        N = targetN;
    }

    if (N < 4) return;

    trimArchive(static_cast<int>(std::round(arc_rate_ * N)));

    // Algorithm 2: after the memory update and LPSR comes the OBL restart
    // (Algorithm 1), then the p update. In this loop LPSR runs at the start
    // of a generation, so the restart is called right after it.
    oblRestart();
    if (prob_->calls() >= max_evals_) { updateStop(FX_); printBest(); return; }

    // --- p-best size, Eq. 20: p = p_min + (FES/MAXFES)(p_max - p_min) ---
    nfes = static_cast<double>(prob_->calls());
    double fes_ratio = nfes / maxFES;
    if (fes_ratio < 0.0) fes_ratio = 0.0;
    if (fes_ratio > 1.0) fes_ratio = 1.0;

    double p = pmin_ + (pmax_ - pmin_) * fes_ratio;
    if (p < pmin_) p = pmin_;
    if (p > pmax_) p = pmax_;

    int p_best_size = static_cast<int>(std::round(p * N));
    if (p_best_size < 2) p_best_size = 2;
    if (p_best_size > N) p_best_size = N;

    // Indices sorted by fitness.
    std::vector<int> idx_sorted(N);
    std::iota(idx_sorted.begin(), idx_sorted.end(), 0);
    std::sort(idx_sorted.begin(), idx_sorted.end(),
              [&](int a, int b) { return FX_[a] < FX_[b]; });

    // Start from the current population/fitness so untouched individuals remain valid.
    std::vector<Vec>    newPop = X_;
    std::vector<double> newFit = FX_;

    std::vector<double> SF;
    std::vector<double> SCR;
    std::vector<double> cosW;   // cosine similarity cos(u_k, x_k) of each success (Eq. 26)
    SF.reserve(N);
    SCR.reserve(N);
    cosW.reserve(N);

    std::uniform_real_distribution<double> U01(0.0, 1.0);
    std::uniform_int_distribution<int> Ui_dim(0, D - 1);
    std::uniform_int_distribution<int> Ui_mem(0, H_ - 1);

    auto samplePopIndex = [&](int avoid1, int avoid2, int avoid3) {
        std::uniform_int_distribution<int> Ui_pop(0, N - 1);
        int idx;
        do {
            idx = Ui_pop(rng_);
        } while (idx == avoid1 || idx == avoid2 || idx == avoid3);
        return idx;
    };

    auto sampleR2 = [&](int avoid1, int avoid2, int avoid3, Vec& xr2) {
        const int total = N + static_cast<int>(archive_.size());
        if (total <= 0) return false;

        std::uniform_int_distribution<int> Ui_union(0, total - 1);
        for (int tries = 0; tries < 128; ++tries) {
            int pick = Ui_union(rng_);
            if (pick < N) {
                if (pick == avoid1 || pick == avoid2 || pick == avoid3) continue;
                xr2 = X_[pick];
                return true;
            }
            xr2 = archive_[pick - N];
            return true;
        }

        int r2 = samplePopIndex(avoid1, avoid2, avoid3);
        xr2 = X_[r2];
        return true;
    };

    for (int i = 0; i < N; ++i) {
        if (prob_->calls() >= max_evals_) break;

        // --- memory selection for F/CR ---
        const int r_mem = Ui_mem(rng_);
        const double muF  = (H_ > 0 && r_mem == H_ - 1) ? 0.9 : MF_[r_mem];
        const double muCR = (H_ > 0 && r_mem == H_ - 1) ? 0.9 : MCR_[r_mem];

        // --- F: symmetric parameter control (Eq. 25) ---
        // first part of the budget: F = 0.45 + 0.1 * rand();
        // afterwards jSO's Cauchy(M_F, 0.1) with regeneration (Eq. 7).
        double Fi;
        const double ratio_F = static_cast<double>(prob_->calls()) / maxFES;
        if (ratio_F < f_switch_) {
            Fi = f_uniform_lo_ + f_uniform_width_ * U01(rng_);
        } else {
            std::cauchy_distribution<double> cauchy(muF, cauchy_scale_F_);
            int guard = 0;
            do {
                Fi = cauchy(rng_);
            } while (Fi <= 0.0 && ++guard < 1000);
            if (Fi <= 0.0) Fi = 0.5;
            if (Fi > 1.0) Fi = 1.0;
        }

        // --- CR sampled from Normal(muCR, std) ---
        double CRi;
        if (muCR < 0.0) {
            CRi = 0.0;
        } else {
            std::normal_distribution<double> normal(muCR, normal_std_CR_);
            CRi = normal(rng_);
        }
        if (CRi < 0.0) CRi = 0.0;
        if (CRi > 1.0) CRi = 1.0;

        // --- Early-stage CR/F adjustments ---
        const double g_ratio = static_cast<double>(prob_->calls()) / maxFES;
        if (g_ratio < 0.25) {
            if (CRi < 0.7) CRi = 0.7;
        } else if (g_ratio < 0.5) {
            if (CRi < 0.6) CRi = 0.6;
        }
        if (g_ratio < 0.6 && Fi > 0.7) {
            Fi = 0.7;
        }

        // --- Weighted F_w ---
        const double fes_ratio_now = static_cast<double>(prob_->calls()) / maxFES;
        double Fw;
        if (fes_ratio_now < 0.2) {
            Fw = 0.7 * Fi;
        } else if (fes_ratio_now < 0.4) {
            Fw = 0.8 * Fi;
        } else {
            Fw = 1.2 * Fi;
        }

        const Vec& xi = X_[i];

        // Repeat mechanism for out-of-bounds trial vectors.
        Vec ui(D);
        bool feasible = false;
        for (int repeat = 0; repeat < 64 && !feasible; ++repeat) {
            std::uniform_int_distribution<int> Ui_pbest(0, p_best_size - 1);
            const int p_idx = idx_sorted[Ui_pbest(rng_)];
            const Vec& xp = X_[p_idx];

            const int r1 = samplePopIndex(i, p_idx, -1);
            const Vec& xr1 = X_[r1];

            Vec xr2;
            if (!sampleR2(i, p_idx, r1, xr2)) {
                break;
            }

            const int jrand = Ui_dim(rng_);
            for (int j = 0; j < D; ++j) {
                if (U01(rng_) < CRi || j == jrand) {
                    ui[j] = xi[j]
                          + Fw * (xp[j] - xi[j])
                          + Fi * (xr1[j] - xr2[j]);
                } else {
                    ui[j] = xi[j];
                }
            }
            feasible = isInBounds(ui);
        }

        if (!feasible) {
            ensureInBounds(ui);
        }

        const double f_old = FX_[i];
        const double f_new = eval(ui);
        const bool accepted = (f_new <= f_old);

        if (accepted) {
            newPop[i] = ui;
            newFit[i] = f_new;

            // In-run local search with probability local_rate_.
            if (local_rate_ > 0.0 && !local_method_.empty() && prob_->calls() < max_evals_) {
                const double ru = U01(rng_);
                if (ru < local_rate_) {
                    auto res = localSearch(local_method_, newPop[i]);
                    if (!res.first.empty() &&
                        std::isfinite(res.second) &&
                        res.second < newFit[i]) {
                        newPop[i] = std::move(res.first);
                        newFit[i] = res.second;
                    }
                }
            }

            const double accepted_f = newFit[i];
            const bool strict_success = (accepted_f < f_old);
            if (strict_success) {
                if (arc_rate_ > 0.0) {
                    archive_.push_back(xi);
                }
                SF.push_back(Fi);
                SCR.push_back(CRi);
                // Eq. 26: cos between the trial vector and its target.
                double dot = 0.0, nu = 0.0, nx = 0.0;
                for (int j = 0; j < D; ++j) {
                    dot += ui[j] * xi[j];
                    nu  += ui[j] * ui[j];
                    nx  += xi[j] * xi[j];
                }
                const double den = std::sqrt(nu) * std::sqrt(nx);
                cosW.push_back(den > 0.0 ? dot / den : 1.0);
            }

            if (accepted_f < best_f_) {
                best_f_ = accepted_f;
                best_x_ = newPop[i];
            }
        }
    }

    X_.swap(newPop);
    FX_.swap(newFit);
    trimArchive(static_cast<int>(std::round(arc_rate_ * static_cast<int>(X_.size()))));

    // --- MF/MCR memory update ---
    if (!SF.empty()) {
        // Eq. 26: w_k = cos_k / sum_m cos_m over the successful individuals.
        // A negative cosine would give a negative weight (undefined for the
        // Lehmer mean), so negative values are clipped to 0; if every
        // cosine is <= 0 the weights fall back to equal weights.
        double sum_c = 0.0;
        for (double& v : cosW) { if (!(v > 0.0)) v = 0.0; sum_c += v; }
        if (sum_c <= 0.0) { for (double& v : cosW) v = 1.0; sum_c = (double)cosW.size(); }

        double sum_wF = 0.0;
        double sum_wF2 = 0.0;
        double sum_wCR = 0.0;
        double sum_w = 0.0;

        for (size_t k = 0; k < SF.size(); ++k) {
            const double wk = cosW[k] / sum_c;
            const double Fk = SF[k];
            const double CRk = SCR[k];
            sum_w += wk;
            sum_wF += wk * Fk;
            sum_wF2 += wk * Fk * Fk;
            sum_wCR += wk * CRk;
        }

        if (sum_w > 0.0 && sum_wF > 0.0) {
            const double meanF_Lehmer = sum_wF2 / sum_wF;
            const double meanCR = sum_wCR / sum_w;

            if (H_ > 1) {
                MF_[mem_idx_]  = 0.5 * (MF_[mem_idx_]  + meanF_Lehmer);
                MCR_[mem_idx_] = 0.5 * (MCR_[mem_idx_] + meanCR);
                ++mem_idx_;
                if (mem_idx_ >= H_ - 1) mem_idx_ = 0;
            }
        }
    }

    // Keep the last memory slot frozen as in jSO/iL-SHADE.
    if (H_ > 0) {
        MF_[H_ - 1]  = 0.9;
        MCR_[H_ - 1] = 0.9;
    }

    updateStop(FX_);
    printBest();
}

void MJSO::oblRestart()
{
    if (restart_xi_ <= 0.0) return;
    const int N = static_cast<int>(X_.size());
    if (N < 2 || prob_->calls() >= max_evals_) return;
    const int D = prob_->dimension();

    // Eq. 28: lambda = f_std / f_mean (|f_mean| so that negative objective
    // values do not make lambda negative).
    double mean = 0.0;
    for (double f : FX_) mean += f;
    mean /= N;
    double var = 0.0;
    for (double f : FX_) var += (f - mean) * (f - mean);
    const double sd = std::sqrt(var / N);
    const double am = std::fabs(mean);
    if (!std::isfinite(sd) || !std::isfinite(am) || am <= 0.0) return;
    const double lambda = sd / am;
    if (!(lambda < restart_xi_)) return;               // Eq. 29

    // Dynamic bounds a_j(t), b_j(t) of the current population.
    Vec a(D, std::numeric_limits<double>::infinity());
    Vec b(D, -std::numeric_limits<double>::infinity());
    for (const auto& x : X_)
        for (int j = 0; j < D; ++j) { a[j] = std::min(a[j], x[j]); b[j] = std::max(b[j], x[j]); }

    std::uniform_real_distribution<double> U01(0.0, 1.0);
    std::uniform_int_distribution<int> Ui_pop(0, N - 1);
    ++restarts_;
    for (int i = 0; i < N; ++i) {
        if (prob_->calls() >= max_evals_) break;
        int i1;
        do { i1 = Ui_pop(rng_); } while (i1 == i);
        const double sigma = U01(rng_);
        Vec op(D);
        for (int j = 0; j < D; ++j) {
            op[j] = a[j] + b[j] - (sigma * X_[i][j] + (1.0 - sigma) * X_[i1][j]);   // Eq. 27
            if (op[j] < a[j] || op[j] > b[j])
                op[j] = a[j] + (b[j] - a[j]) * U01(rng_);
        }
        ensureInBounds(op);
        const double fo = eval(op);
        if (fo < FX_[i]) {
            X_[i] = op;
            FX_[i] = fo;
            if (fo < best_f_) { best_f_ = fo; best_x_ = op; }
        }
    }
}

void MJSO::end()
{
    if (!prob_) return;
    if (!end_local_refine_) return;
    if (end_local_method_.empty()) return;
    if (best_x_.empty()) return;

    auto res = localSearch(end_local_method_, best_x_);
    if (!res.first.empty() &&
        std::isfinite(res.second) &&
        res.second < best_f_) {

        best_x_ = std::move(res.first);
        best_f_ = res.second;

        // Replace the worst individual with the polished best.
        if (!X_.empty()) {
            int worst = 0;
            double fw = FX_[0];
            for (int i = 1; i < (int)FX_.size(); ++i) {
                if (FX_[i] > fw) { fw = FX_[i]; worst = i; }
            }
            X_[worst]  = best_x_;
            FX_[worst] = best_f_;
        }
    }

    updateStop(FX_);
    printBest();
}

} // namespace optimsolution
