#include "shade.h"
#include "nature_common.h"
#include "init.h"
#include <limits>
#include <numeric>

namespace optimsolution {

static constexpr double kTerminal = -1.0;   // L-SHADE's terminal value for M_CR

void SHADEFamily::configure(const MethodConfig& mc)
{
    pop_cfg_ = mc.getInt("population", 0);               // 0 = method default
    H_cfg_   = mc.getInt("memory_size", 0);              // 0 = method default
    switch (kind_) {
    case Kind::JADE:   arc_rate_ = 1.0; p_ = 0.05; break;
    case Kind::SHADE:  arc_rate_ = 1.0; p_ = 0.2;  break;  // p_i ~ U[2/NP, 0.2]
    case Kind::LSHADE: arc_rate_ = 2.6; p_ = 0.11; break;
    }
    arc_rate_ = std::max(0.0, mc.getDbl("archive_rate", arc_rate_));
    p_        = std::min(1.0, std::max(1e-6, mc.getDbl("p", p_)));
    c_        = std::min(1.0, std::max(0.0, mc.getDbl("c", 0.1)));   // JADE only
    NPmin_    = std::max(4, mc.getInt("population_min", 4));        // L-SHADE only
    local_method_ = nature::lower(mc.getStr("local_method", ""));
    if (local_method_ == "none") local_method_.clear();
    local_rate_ = std::min(1.0, std::max(0.0, mc.getDbl("local_rate", 0.0)));
    if (pop_cfg_ >= 4) setPopulation(pop_cfg_);
}

double SHADEFamily::cauchyF(double mu)
{
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    const double PI = 3.141592653589793238462643383279502884;
    double F;
    do { F = mu + 0.1 * std::tan(PI * (U01(rng_) - 0.5)); } while (!(F > 0.0));
    return std::min(F, 1.0);
}

double SHADEFamily::normalCR(double mu)
{
    if (mu == kTerminal) return 0.0;
    std::normal_distribution<double> N(mu, 0.1);
    return std::min(1.0, std::max(0.0, N(rng_)));
}

void SHADEFamily::init()
{
    if (!prob_) return;
    const int D = prob_->dimension();
    if (pop_cfg_ >= 4) NPinit_ = pop_cfg_;
    else if (kind_ == Kind::LSHADE) NPinit_ = std::max(4, (int)std::lround(18.0 * D));
    else if (kind_ == Kind::JADE)   NPinit_ = (D <= 10) ? 30 : (D <= 30) ? 100 : 400;   // JADE Sec. V
    else                            NPinit_ = 100;
    NP_ = NPinit_;
    setPopulation(NP_);
    H_ = (H_cfg_ >= 1) ? H_cfg_ : (kind_ == Kind::JADE ? 1 : kind_ == Kind::SHADE ? NP_ : 6);
    if (kind_ == Kind::JADE) H_ = 1;
    MCR_.assign(H_, 0.5);
    MF_.assign(H_, 0.5);
    k_ = 0;
    A_.clear();

    Initializer ini; ini.configure(initopt_);
    X_ = ini.samplePopulation(*prob_, rng_, NP_);
    F_.assign(NP_, std::numeric_limits<double>::infinity());
    best_f_ = std::numeric_limits<double>::infinity();
    best_x_.assign(D, 0.0);
    for (int i = 0; i < NP_ && prob_->calls() < max_evals_; ++i) {
        nature::clip(X_[i], *prob_);
        F_[i] = nature::finiteOr(prob_->evaluate(X_[i]));
        if (F_[i] < best_f_) { best_f_ = F_[i]; best_x_ = X_[i]; }
    }
    printBest();
}

void SHADEFamily::one_iteration()
{
    if (!prob_ || X_.empty()) return;
    const int D = prob_->dimension();
    const int NP = (int)X_.size();
    const Vec& lb = prob_->lb();
    const Vec& ub = prob_->ub();
    std::uniform_real_distribution<double> U01(0.0, 1.0);
    std::uniform_int_distribution<int> UNP(0, NP - 1);
    std::uniform_int_distribution<int> UH(0, H_ - 1);
    std::uniform_int_distribution<int> UD(0, D - 1);

    std::vector<int> order(NP);                                   // rank for pbest
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return F_[a] < F_[b]; });

    std::vector<Vec>    U(NP, Vec(D));
    std::vector<double> FU(NP, std::numeric_limits<double>::infinity());
    std::vector<double> Fi(NP), CRi(NP);
    std::vector<char>   done(NP, 0);

    for (int i = 0; i < NP; ++i) {
        if (prob_->calls() >= max_evals_) break;
        const int r = UH(rng_);
        Fi[i]  = cauchyF(MF_[r]);
        CRi[i] = normalCR(MCR_[r]);
        double p = p_;
        if (kind_ == Kind::SHADE) {
            const double pmin = 2.0 / NP;
            p = pmin + U01(rng_) * (std::max(pmin, p_) - pmin);    // p_i ~ U[2/NP, 0.2]
        }
        int pnum = (int)std::lround(p * NP);
        pnum = std::min(NP, std::max(2, pnum));
        const int pb = order[std::uniform_int_distribution<int>(0, pnum - 1)(rng_)];
        int r1;
        do { r1 = UNP(rng_); } while (r1 == i);
        const int PA = NP + (int)A_.size();
        int r2;
        do { r2 = std::uniform_int_distribution<int>(0, PA - 1)(rng_); } while (r2 == i || r2 == r1);
        const Vec& xr2 = (r2 < NP) ? X_[r2] : A_[r2 - NP];

        const int jr = UD(rng_);
        const Vec& x = X_[i];
        for (int j = 0; j < D; ++j) {
            if (j == jr || U01(rng_) < CRi[i]) {
                double v = x[j] + Fi[i] * (X_[pb][j] - x[j]) + Fi[i] * (X_[r1][j] - xr2[j]);
                if (v < lb[j]) v = 0.5 * (lb[j] + x[j]);           // midpoint repair
                if (v > ub[j]) v = 0.5 * (ub[j] + x[j]);
                U[i][j] = v;
            } else {
                U[i][j] = x[j];
            }
        }
        FU[i] = nature::finiteOr(prob_->evaluate(U[i]));
        done[i] = 1;
        if (FU[i] < best_f_) { best_f_ = FU[i]; best_x_ = U[i]; }
    }

    // selection, archive, success sets
    std::vector<double> SF, SCR, W;
    const int arcMax = std::max(0, (int)std::lround(arc_rate_ * NP));
    for (int i = 0; i < NP; ++i) {
        if (!done[i]) continue;
        if (FU[i] < F_[i]) {
            if (arcMax > 0) {
                if ((int)A_.size() < arcMax) A_.push_back(X_[i]);
                else A_[std::uniform_int_distribution<int>(0, (int)A_.size() - 1)(rng_)] = X_[i];
            }
            SF.push_back(Fi[i]); SCR.push_back(CRi[i]); W.push_back(F_[i] - FU[i]);
            X_[i] = U[i]; F_[i] = FU[i];
        } else if (FU[i] == F_[i] && kind_ != Kind::JADE) {     // SHADE / L-SHADE: replace on ties
            X_[i] = U[i]; F_[i] = FU[i];
        }
    }

    // parameter adaptation
    if (!SF.empty()) {
        if (kind_ == Kind::JADE) {
            double sF = 0.0, sF2 = 0.0, sC = 0.0;
            for (size_t k = 0; k < SF.size(); ++k) { sF += SF[k]; sF2 += SF[k] * SF[k]; sC += SCR[k]; }
            MCR_[0] = (1.0 - c_) * MCR_[0] + c_ * (sC / SF.size());       // mean_A
            MF_[0]  = (1.0 - c_) * MF_[0]  + c_ * (sF2 / sF);             // mean_L
        } else {
            double wsum = 0.0;
            for (double w : W) wsum += w;
            if (!(wsum > 0.0) || !std::isfinite(wsum)) { wsum = (double)W.size(); std::fill(W.begin(), W.end(), 1.0); }
            double nF = 0.0, dF = 0.0, nC = 0.0, dC = 0.0, aC = 0.0, maxC = 0.0;
            for (size_t k = 0; k < SF.size(); ++k) {
                const double w = W[k] / wsum;
                nF += w * SF[k] * SF[k];  dF += w * SF[k];
                nC += w * SCR[k] * SCR[k]; dC += w * SCR[k];
                aC += w * SCR[k];
                maxC = std::max(maxC, SCR[k]);
            }
            MF_[k_] = nF / dF;                                             // mean_WL(S_F)
            if (kind_ == Kind::SHADE) {
                MCR_[k_] = aC;                                             // mean_WA(S_CR)
            } else {
                if (MCR_[k_] == kTerminal || maxC == 0.0) MCR_[k_] = kTerminal;
                else MCR_[k_] = nC / dC;                                   // mean_WL(S_CR)
            }
            k_ = (k_ + 1) % H_;
        }
    }

    // linear population size reduction (L-SHADE)
    if (kind_ == Kind::LSHADE) {
        const double nfe = (double)prob_->calls();
        int NPnew = (int)std::lround((double)(NPmin_ - NPinit_) / (double)max_evals_ * nfe + NPinit_);
        NPnew = std::max(NPmin_, std::min(NP, NPnew));
        if (NPnew < NP) {
            std::vector<int> ord(NP);
            std::iota(ord.begin(), ord.end(), 0);
            std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return F_[a] < F_[b]; });
            std::vector<Vec> X2; std::vector<double> F2;
            for (int q = 0; q < NPnew; ++q) { X2.push_back(X_[ord[q]]); F2.push_back(F_[ord[q]]); }
            X_.swap(X2); F_.swap(F2);
            NP_ = NPnew;
            setPopulation(NP_);
        }
    }
    const int arcLimit = std::max(0, (int)std::lround(arc_rate_ * (int)X_.size()));
    while ((int)A_.size() > arcLimit) {                                // random removal
        const int r = std::uniform_int_distribution<int>(0, (int)A_.size() - 1)(rng_);
        A_[r] = A_.back(); A_.pop_back();
    }

    if (local_rate_ > 0.0 && !local_method_.empty() && prob_->calls() < max_evals_ &&
        U01(rng_) < local_rate_) {
        auto res = localSearch(local_method_, best_x_);
        if (std::isfinite(res.second) && res.second < best_f_) { best_f_ = res.second; best_x_ = res.first; }
    }
    printBest();
    updateStop(F_);
}

} // namespace optimsolution
