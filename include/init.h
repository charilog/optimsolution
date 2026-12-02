#pragma once
#include <string>
#include <vector>
#include <random>
#include <unordered_map>
#include "problem.h"
#include "options.h"

namespace optimsolution {


class Initializer {
public:
    void configure(const InitOptions& opt) { opt_ = opt; }

    // sampler
    std::vector<Vec> samplePopulation(const Problem& prob, std::mt19937_64& rng, int NP);

private:
    InitOptions opt_;

    // helpers 
    void sample_uniform (const Problem& prob, std::mt19937_64& rng, int NP, std::vector<Vec>& X);
    void sample_normal  (const Problem& prob, std::mt19937_64& rng, int NP, std::vector<Vec>& X, double mu, double sigma);
    void sample_cauchy  (const Problem& prob, std::mt19937_64& rng, int NP, std::vector<Vec>& X, double gamma);
    void sample_laplace (const Problem& prob, std::mt19937_64& rng, int NP, std::vector<Vec>& X, double mu, double b);
    void sample_lognorm (const Problem& prob, std::mt19937_64& rng, int NP, std::vector<Vec>& X, double mu, double sigma);
    void sample_expon   (const Problem& prob, std::mt19937_64& rng, int NP, std::vector<Vec>& X, double lambda);
    void sample_beta    (const Problem& prob, std::mt19937_64& rng, int NP, std::vector<Vec>& X, double a, double b);
    void sample_levy    (const Problem& prob, std::mt19937_64& rng, int NP, std::vector<Vec>& X, double c);
    void sample_lhs     (const Problem& prob, std::mt19937_64& rng, int NP, std::vector<Vec>& X);
    void sample_halton  (const Problem& prob, std::mt19937_64& rng, int NP, std::vector<Vec>& X);

    void sample_oppositional(const Problem& prob, std::mt19937_64& rng, int NP, std::vector<Vec>& X);

    // utilities
    static double clamp(double v, double lo, double hi) { return v<lo?lo:(v>hi?hi:v); }

    // Draws from draw() until the value falls inside [lo, hi] (truncated
    // distribution); after 100 misses, a uniform value in [lo, hi].
    // BUGFIX: the non-uniform samplers used to CLAMP out-of-box values to the
    // bounds, which put a point mass exactly on the bounds (with cauchy,
    // ~30% of the coordinates; with levy and normal, a sizeable fraction),
    // biasing the initial populations -- and the ELA samples of --features
    // -- towards the box faces.
    template <class Draw>
    static double truncated(Draw draw, double lo, double hi, std::mt19937_64& rng) {
        if (!(hi > lo)) return lo;
        for (int k = 0; k < 100; ++k) {
            const double x = draw();
            if (x >= lo && x <= hi) return x;
        }
        std::uniform_real_distribution<double> U(lo, hi);
        return U(rng);
    }
    static double box_muller(std::mt19937_64& rng);
    static double cauchy(std::mt19937_64& rng, double gamma);
    static double laplace(std::mt19937_64& rng, double mu, double b);
    static double levy_mantegna(std::mt19937_64& rng, double c); // scale c

    static void scale01_to_bounds(const Problem& prob, std::vector<Vec>& X01, std::vector<Vec>& Xout);

    // Halton helpers
    static double halton_index(int index, int base);
    static std::vector<int> first_primes(int k);
};

} // namespace optimsolution
