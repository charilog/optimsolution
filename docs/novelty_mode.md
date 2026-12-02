# Mode `--novelty`: behavioural novelty / equivalence of optimization methods

## Question

Is a (new, often metaphor-based) method a new search procedure, or does it
behave like an established one, i.e. a "re-skinned" PSO, DE, GA, CMA-ES,
simulated annealing or random search? (Sörensen, ITOR 2015;
Camacho-Villalón, Dorigo & Stützle, ITOR 2023; Kudela, Nat. Mach. Intell.
2022.) The literature usually argues this case by case, by reading the update
equations. This mode answers it **empirically, on black-box runs**, with a
test that has **three outcomes**: *distinct*, *equivalent*, or
*inconclusive* (not enough evidence). An ordinary significance test can only
say "different" or "not shown different".

## Method

### 1. Behavioural fingerprint (black box)

Every evaluation of every run goes through a wrapper that sees only the
evaluated points and their values. In 10 windows of the evaluation budget it
records:

| feature | meaning |
|---|---|
| `diversity` | sqrt(mean per-coordinate variance) of the points (unit box) |
| `dist_to_best` | distance of a point to the best-so-far point / sqrt(D) |
| `improvement_rate` | share of evaluations that improve the best-so-far value |
| `near_bound` | share of points with a coordinate within 1% of a bound |
| `dist_to_centre` | RMS distance from the box centre (1 = uniform sampling) |
| `best_coord_share` | share of coordinates copied **exactly** from the best point (crossover / attraction-to-elite signature) |
| `move_dim` | participation ratio of x − best: 1 = isotropic move, 1/D = one-coordinate move |
| `step` (optional) | distance to the previously evaluated point; left out of the default set because it depends on the order in which a population is evaluated, which is an implementation detail |

Apart from the best-so-far ordering, the fingerprint never uses f, so it is
invariant to every monotone transformation of the objective. Performance is
measured separately, on the best value the method actually **evaluated
within the budget**, as counted by the wrapper (not the value the method
reports).

Every (method, problem, run) has its own independent seed stream. Runs of
different methods, and runs on different problems, are therefore independent
samples, as the tests require (see *Validation* for what goes wrong without
this).

### 2. Test: balanced k-NN two-sample statistic

For two methods A and B with n runs each, paired by run index, every run x
gets a neighbour pool made of all runs except *both members of its pair*,
that is, n−1 runs of each method:

    share(x) = fraction of the k nearest pool runs (z-scored fingerprint) from x's own method
    S = mean share,   separation = 2S − 1   (0 = indistinguishable, 1 = every run told apart)

Because the pool is balanced, **E[S] = 1/2 exactly under H0 for every n and
k**. The self-test verifies this by enumerating all (2n)! relabellings. Ties
in distance (deterministic methods) are resolved by expectation over a random
tie-break. A plain index-order tie-break would report S = 1 for identical
fingerprints.

* **distinct**: permutation test (random balanced relabelling and pairing),
  with Holm correction over {pooled, every problem}.
* **equivalent**: not distinct, and the upper confidence bound of the pooled
  separation is below the margin (default 0.2, i.e. S < 0.6). This is
  two-one-sided-test logic: equivalence must be *shown*, not assumed from a
  non-significant difference. The bound is the larger of the percentile and
  the basic pair-bootstrap bounds (copies of the held-out pair excluded from
  its pool), at level α / (number of references). The Bonferroni correction
  keeps the family-wise rate of false "equivalent to some reference" claims
  per candidate at or below α. Equivalence is never claimed with fewer than
  10 runs per method.
* **inconclusive**: otherwise.

### 3. Performance

Brunner–Munzel test on the final errors, with the probability of superiority
A = P(err_a < err_b) + ½P(=) (Vargha–Delaney), Holm over the problems. The
TOST for 0.5 − δ < A < 0.5 + δ (default δ = 0.14) tests equivalence, which
must hold on every problem (intersection–union test). The zero-variance cases
(all tied, complete separation), which scipy leaves as NaN, are resolved
exactly.

### 4. How different (graded, descriptive)

The k-NN separation is the right *test*, but it saturates. Real methods are
told apart in almost every run (separation ≈ 1), so it cannot rank them. For
ranking (nearest reference, distance matrix, clustering) the mode uses the
**energy coefficient** H = E / (2E|A−B|) (Székely & Rizzo 2013). It is
computed on a scale common to every pair: column mean and SD over all runs of
all references and candidates on that problem. H is 0 for equal
distributions and keeps growing after the separation has reached 1. Computed
with one feature at a time, H gives the **feature profile**: *what* makes a
method different from its nearest reference.

### 5. Verdict per candidate

| verdict | meaning |
|---|---|
| `duplicate:R` | behaviour **and** performance equivalent to reference R |
| `behaviour-equivalent:R` | behaviour equivalent to R; performance not shown equivalent |
| `distinct` | behaviour distinct from **every** reference |
| `inconclusive` | none of the above (nearest reference still reported) |

*Distinct* means "not a re-run of any reference under this fingerprint". It
does not mean "a valuable contribution". *Equivalent* means "no k-NN test on
this fingerprint tells the runs apart beyond the margin". It does not mean
"identical code".

## Validation (all reproducible with the self-tests)

`novelty_stats_selftest` (statistics in isolation):

* Student t tail vs `scipy.stats.t.sf`: max relative error 1.1e-12 (54 values).
* Brunner–Munzel vs `scipy.stats.brunnermunzel`: statistic, p and A agree to all 12 printed digits, with and without ties.
* S vs a brute-force Monte Carlo over random tie-breaks, on data with many ties: agreement to 1e-4.
* Mean of S over **all** 40,320 relabellings of fixed random geometries = 0.500000000000000 (exact unbiasedness).
* Energy H vs numpy: 1e-12. H grows strictly with distance while the separation stays at 1.
* Gaussian simulation (70 features, 5 informative), at n = 10 and n = 30 runs:

| n | H0: rejection rate | H0: equivalence shown | at the margin: **false** equivalence |
|---|---|---|---|
| 10 | 0.055 | 0.28 | 0.003 |
| 30 | 0.025 | 0.61 | 0.010 |

`novelty_selftest` (end to end, synthetic methods with known relations,
repeated over 20 seed bases):

* Same algorithm written differently (random search with another batch size
  and coordinate order; a (1+1)-ES "re-skinned" with a hunter/prey metaphor),
  plus null controls: false "distinct" 3/80 = 3.7% (α = 5%), equivalence
  shown 73/80 = 91%.
* Different algorithms (constant-step ES, 3× faster step adaptation, ES vs
  random search): distinct 100/100.

A finding during development: with **one seed per run for all problems**,
random search draws the same unit-box points on every problem. The problems'
statistics then become dependent, and the pooled permutation test rejected a
true H0 in 9.7% of 300 null-control experiments at α = 5% (per-problem tests
were exact). With a seed per (method, problem, run) the rate is 3.0%, and
false "distinct" verdicts are 2/300.

Bootstrap bound: with only 5 runs per method the percentile bound alone gave
19% false equivalence at the margin. The larger of the percentile and basic
bounds gives 5.2% (≤ 0.5% for n ≥ 10). Hence the max of the two bounds and
the minimum of 10 runs for any equivalence claim.

Output is bit-identical with 1 and 8 threads (methods run single-threaded,
runs and pair tests are parallelized, and every random stream is derived from
names, not from scheduling).

## Usage

    optimsolution --novelty --methods gwo,woa,eo,... [--references rs,de,pso,ga,cmaes,sa]
         [--problems cec2017f1,cec2017f5,cec2017f10,cec2017f13] [--dim 10]
         [--evals-per-dim 1000 | --global-budget] [--runs 30] [--population N]
         [--k 5] [--permutations 999] [--bootstrap 2999] [--alpha 0.05]
         [--separation-margin 0.2] [--performance-margin 0.14]
         [--features default|all|name,...] [--null-control 1|0] [--all-pairs 1|0]
         [--threads N] [--seed-base N] [--out-prefix novelty] [--config path]

Defaults come from the `[novelty]` section of `optimsolution.cfg`. `rs`
(uniform random search) is built into the mode. A problem may carry its own
dimension (`name:D`). The default run (21 candidates, 6 references + null
controls, 4 CEC 2017 problems, D = 10, 30 runs, 1000·D evaluations) takes
about 30 s on a 2-core machine.

Self-tests: `cmake -DOPTIMSOLUTION_BUILD_TESTS=ON`, then
`novelty_stats_selftest` (about 6 s) and `novelty_selftest` (about 9 s).
Exit code 0 means everything behaves as expected.

## GUI (tab "Novelty")

* **Methods list** = the candidates; **Problems list** (with per-problem
  dimensions, as in Batch run) = the problems; **Reference methods** list
  (beside them) = the references. `rs` is the built-in uniform random search.
  A method selected in both lists counts as a reference only.
* **Novelty / equivalence settings**: runs, evaluations per dimension (or
  `[global] max_evals`), population (*as configured* or the same for every
  method), k, permutations, bootstrap, α, the two equivalence margins, the
  fingerprint features, null control, all pairs, threads. The values are kept
  in the `[novelty]` section of the settings file.
* **Ablation variants** (Analysis row): lists the ablation variants
  (`<m>_ti`: the origin-dependent operator rewritten on differences of
  positions) in the Methods and Reference methods lists, so that a variant
  can be tested against its original (e.g. the variants as candidates and
  their originals as references). Kept as `[novelty] ablation_variants`; the
  Integrity audit's own *Ablation variants* box lists them as well.
* **Run novelty**: the progress bar shows "Method k/N (name)", then a busy bar
  during the pair tests.
* **Result tabs**: Verdicts (red = equivalent to a reference, green =
  distinct, amber = inconclusive; the summary line also reports the null
  control), Pairs (pooled rows in bold), Feature profile, Distance matrix and
  Separation matrix (heat maps), Clusters, Equivalence classes, Run Log. Every
  table has *Export table...*.
* **Load experiment CSV...** in the Novelty tab: pick any `<prefix>_*.csv` of
  a finished run and the whole run is rebuilt.

## Output (`--out-prefix p`)

| file | content |
|---|---|
| `p_report.csv` | one row per candidate: verdict, nearest reference (by H), H, separation and upper bound, performance vs nearest, `main_differences` (top-3 features of the profile) |
| `p_pairs.csv` | one row per pair × problem and one `pooled` row per pair: n, k, S, separation, bound, p, Holm q, behaviour; A, Brunner–Munzel p, TOST p, anytime A, performance; H |
| `p_feature_profile.csv` | H of every feature alone, per pair × problem (+ pooled) |
| `p_runs.csv` | per run: seed, budget, evaluations, best value within budget, reported value, error, anytime log10 error |
| `p_fingerprints.csv` | the fingerprint of every run (8 features × 10 windows), for your own analyses |
| `p_separation_matrix.csv`, `p_distance_matrix.csv` | pooled separation / H for every pair (with `all_pairs = 1`) |
| `p_clusters.csv` | average-linkage clustering on H (merge steps + Newick tree) |
| `p_classes.csv` | connected components of the "behaviour-equivalent" graph (equivalence within a margin is not transitive: column `all_pairs_equivalent`) |

## First results (default configuration, seed_base 4242)

* Null controls: 0/6 distinct, 6/6 shown equivalent: the pipeline is calibrated on the real methods.
* All 21 candidates are **distinct** from all 6 references *as configured*. No method is a plain re-run of a reference.
* The graded distance shows structure: GWO and EO are each nearest to PSO and form the cluster `(pso,(gwo,eo))`. With the population equalized (`--population 30`) the cluster persists and GWO–EO is the closest pair of the whole experiment (H = 0.11). CS is nearest to DE.

## Limitations (to state in a paper)

* The verdict holds for this fingerprint, these problems, this budget and
  these settings. Methods are judged **as configured** (`--population`
  removes one confounder).
* "Distinct" says nothing about quality. "Equivalent" does not mean
  identical code, only indistinguishable runs beyond the margin.
* The margin is a choice. The simulations above show what it implies (error
  rates and power); report it.
* With saturated separation (≈1 for every real pair), the ranking rests on H,
  which is descriptive (no test).
