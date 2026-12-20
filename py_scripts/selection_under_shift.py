#!/usr/bin/env python3
"""
selection_under_shift.py
------------------------
Experiment E16 of the integrity-audit article: landscape-based algorithm
selection under the origin bias.

Inputs (all produced by OptimSolution):
  * ela_features.csv   -- extract_ela_features.py over the --features samples
                          of the eight centre-test functions, original and
                          shifted (columns problem, shift_run, seed, ...);
  * the folder of the main audit (exp1), whose *_center_bias.csv gives the
    error of every method, function, run and arm, and whose
    *_audit_report.csv says which methods were flagged for centre bias.

Protocol (Section 4.6 of the article):
  * labels: median error (floored at 1e-8) of every method on every function,
    in the "standard" and the "shifted" arm of exp1;
  * features: ELA features of each function and arm, averaged over the
    samples (one per audit run); timing columns (costs_*) are left out;
  * leave one function out: a selector is trained on seven functions and
    chooses one method for the eighth, in its original and shifted version;
  * selectors: random forest (300 trees) predicting the log10 median error
    of every method; nearest neighbour in the standardized feature space
    (the best method of the nearest training function; methods tied there,
    e.g. at the 1e-8 floor, are separated by their mean rank on the training
    functions);
    single best solver (best mean rank on the training functions);
  * training conditions: original functions; original functions with the
    methods flagged for centre bias removed (audited portfolio); shifted
    functions.

Outputs in <out_dir>:
  selection_lopo.csv    one row per condition, selector, held-out function, test arm
  table12_selection.csv medians per condition, selector and test arm (Table 12)
  features_by_arm.csv   ELA features averaged per function and arm
  selection_rf_seeds.csv choices of the random forest with ten seeds

Usage:
  python selection_under_shift.py <ela_features.csv> <exp1_dir> <out_dir>
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

EXCLUDED = {"imspsodni"}        # run in the experiments, not reported in the article
FLOOR = 1e-8                    # success threshold: smaller errors are set to it
N_TREES = 300


def latest(folder, suffix):
    files = sorted(glob.glob(os.path.join(folder, "*" + suffix)))
    if not files:
        raise SystemExit("No *%s file in %s" % (suffix, folder))
    return files[-1]


def is_reported(m):
    m = str(m)
    return not (m.endswith("_ti") or m.endswith("_cr") or m in EXCLUDED)


def main(ela_csv, exp1_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    # ---- labels from the audit (exp1) ----------------------------------------
    cb = pd.read_csv(latest(exp1_dir, "_center_bias.csv"))
    cb = cb[cb.method.map(is_reported) & cb.arm.isin(["standard", "shifted"])].copy()
    cb["error"] = cb["error"].clip(lower=FLOOR)
    med = cb.groupby(["method", "problem", "arm"])["error"].median().unstack(["arm"])
    logerr = {"orig": np.log10(med["standard"].unstack("problem")),
              "shift": np.log10(med["shifted"].unstack("problem"))}
    methods = list(logerr["orig"].index)

    rep = pd.read_csv(latest(exp1_dir, "_audit_report.csv"))
    rep = rep[rep.method.map(is_reported)]
    flagged = set(rep.loc[rep.center_bias == 1, "method"])
    print("methods: %d; flagged for centre bias in exp1: %d (%s)"
          % (len(methods), len(flagged), ", ".join(sorted(flagged))))

    # ---- features ---------------------------------------------------------------
    ela = pd.read_csv(ela_csv)
    ela["arm"] = np.where(ela["shift_run"] >= 0, "shift", "orig")
    meta = {"problem", "dim", "n_samples", "modality", "separability", "seed",
            "shift_fraction", "shift_run", "source_file", "arm"}
    feats = [c for c in ela.columns if c not in meta and "costs" not in c
             and pd.api.types.is_numeric_dtype(ela[c])]
    Fm = ela.groupby(["problem", "arm"])[feats].mean()
    keep = [c for c in feats if Fm[c].notna().all() and np.isfinite(Fm[c]).all()]
    Fm = Fm[keep]
    Fm.to_csv(os.path.join(out_dir, "features_by_arm.csv"))
    problems = sorted(set(logerr["orig"].columns) & set(Fm.index.get_level_values(0)))
    print("functions: %d; features used: %d" % (len(problems), len(keep)))
    if "ela_meta.lin_simple.adj_r2" in Fm.columns:
        print("adjusted R2 of the linear model by function and arm:")
        print(Fm["ela_meta.lin_simple.adj_r2"].unstack("arm").round(3).to_string())

    def choose(train, train_arm, test, test_arm, portfolio, kind, seed=0):
        Xtr = Fm.loc[[(q, train_arm) for q in train]].values
        sc = StandardScaler().fit(Xtr)
        Y = logerr[train_arm].loc[portfolio, train]
        if kind == "SBS":
            return Y.rank(axis=0).mean(axis=1).idxmin()
        x = sc.transform(Fm.loc[[(test, test_arm)]].values)
        if kind == "1NN":
            j = int(np.argmin(np.linalg.norm(sc.transform(Xtr) - x, axis=1)))
            col = Y.iloc[:, j]
            tied = col.index[col == col.min()]          # often several methods reach the 1e-8 floor
            return Y.loc[tied].rank(axis=0).mean(axis=1).idxmin() if len(tied) > 1 else tied[0]
        rf = RandomForestRegressor(n_estimators=N_TREES, random_state=seed)
        rf.fit(sc.transform(Xtr), Y.T.values)
        return portfolio[int(np.argmin(rf.predict(x)[0]))]

    conditions = [("trained on original", "orig", methods),
                  ("trained on original, audited portfolio", "orig", [m for m in methods if m not in flagged]),
                  ("trained on shifted", "shift", methods)]
    rows = []
    for name, tarm, port in conditions:
        for kind in ("RF", "1NN", "SBS"):
            for p in problems:
                train = [q for q in problems if q != p]
                for test_arm in ("orig", "shift"):
                    ch = choose(train, tarm, p, test_arm, port, kind)
                    col = logerr[test_arm][p]
                    rows.append(dict(scenario=name, selector=kind, test_problem=p, test_arm=test_arm,
                                     chosen=ch, origin_biased=int(ch in flagged),
                                     rank_of_all=float(col.rank(method="average")[ch]),
                                     log10_regret=float(col[ch] - col.min())))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(out_dir, "selection_lopo.csv"), index=False)
    tab = (res.groupby(["selector", "scenario", "test_arm"], sort=False)
              .agg(median_rank=("rank_of_all", "median"),
                   median_log10_regret=("log10_regret", "median"),
                   origin_biased_choices=("origin_biased", "sum"))
              .reset_index())
    tab.to_csv(os.path.join(out_dir, "table12_selection.csv"), index=False)
    print(tab.round(2).to_string(index=False))

    seeds = [dict(seed=s, test_problem=p, test_arm=a,
                  chosen=choose([q for q in problems if q != p], "orig", p, a, methods, "RF", s))
             for s in range(10) for p in problems for a in ("orig", "shift")]
    seeds = pd.DataFrame(seeds)
    seeds.to_csv(os.path.join(out_dir, "selection_rf_seeds.csv"), index=False)
    print("random forest trained on the original functions, 10 seeds:",
          seeds.chosen.value_counts().to_dict())


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
