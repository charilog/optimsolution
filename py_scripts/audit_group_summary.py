#!/usr/bin/env python3
"""
audit_group_summary.py
----------------------
Section 4.5 (Table 11) of the integrity-audit article: the audit results of
exp1, exp2 and exp14 by group of methods (adaptive parameter or operator
control, distribution-learning evolution strategies, hybrids, fixed
parameters, surrogate-assisted).

Inputs (all produced by OptimSolution --audit): the folders of exp1, exp2 and
exp14, each with its *_audit_report.csv; exp1 also with its *_center_bias.csv,
from which the mean ranks on the original and shifted functions are computed
(median error floored at 1e-8, ranked per function, ties averaged).

Outputs in <out_dir>: table11_groups.csv, method_groups.csv

Usage:
  python audit_group_summary.py <exp1_dir> <exp2_dir> <exp14_dir> <out_dir>
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

EXCLUDED = {"imspsodni"}
GROUPS = {
    "Adaptive parameter or operator control": ["jde", "sade", "jso", "nlshadelbc", "lsrtde", "ea4eig", "mlshaderl",
                                               "rde", "rdex", "sfcde", "ude3", "arq", "arq2", "sparq", "atde", "apso"],
    "Distribution-learning ES": ["cmaes", "lmcmaes", "lmmaes", "lracmaes", "vkdcmaes", "rmes", "mmes"],
    "Hybrid": ["gahs", "emscso"],
}
INTEGRITY = ["budget_violation", "hidden_evals", "out_of_box_evals", "result_inconsistent", "not_reproducible"]


def latest(folder, suffix):
    files = sorted(glob.glob(os.path.join(folder, "*" + suffix)))
    if not files:
        raise SystemExit("No *%s file in %s" % (suffix, folder))
    return files[-1]


def reported(df):
    m = df.method.astype(str)
    return df[~(m.str.endswith("_ti") | m.str.endswith("_cr") | m.isin(EXCLUDED))].drop_duplicates("method")


def group_of(m):
    for g, ms in GROUPS.items():
        if m in ms:
            return g
    return "Fixed parameters or schedules"


def main(exp1, exp2, exp14, out):
    os.makedirs(out, exist_ok=True)
    r1 = reported(pd.read_csv(latest(exp1, "_audit_report.csv"))).set_index("method")
    r2 = reported(pd.read_csv(latest(exp2, "_audit_report.csv"))).set_index("method")
    r14 = reported(pd.read_csv(latest(exp14, "_audit_report.csv"))).set_index("method")

    cb = pd.read_csv(latest(exp1, "_center_bias.csv"))
    cb = cb[~(cb.method.astype(str).str.endswith("_ti") | cb.method.astype(str).str.endswith("_cr")
                              | cb.method.isin(EXCLUDED)) & cb.arm.isin(["standard", "shifted"])].copy()
    cb["error"] = cb["error"].clip(lower=1e-8)
    med = cb.groupby(["method", "problem", "arm"])["error"].median().reset_index()
    med["rank"] = med.groupby(["problem", "arm"])["error"].rank(method="average")
    mr = med.groupby(["method", "arm"])["rank"].mean().unstack("arm")

    d = r1.copy()
    d["group"] = [group_of(m) for m in d.index]
    d["center_bias_exp2"] = r2["center_bias"].reindex(d.index)
    d["mean_rank_original"] = mr["standard"].reindex(d.index)
    d["mean_rank_shifted"] = mr["shifted"].reindex(d.index)
    top_o = set(d["mean_rank_original"].nsmallest(10).index)
    top_s = set(d["mean_rank_shifted"].nsmallest(10).index)
    s14 = r14.copy()
    s14["group"] = "Surrogate-assisted (exp14)"
    both = pd.concat([d, s14])

    def summ(g):
        sb = g["sb_type"].fillna("none")
        return pd.Series({
            "n": len(g),
            "centre_biased_exp1": int(g["center_bias"].sum()),
            "centre_biased_exp2": int(g["center_bias_exp2"].sum()) if g["center_bias_exp2"].notna().any() else np.nan,
            "origin_type": int((g["center_type"] == "origin").sum()),
            "sb_none": int((sb == "none").sum()), "sb_centre": int((sb == "centre").sum()),
            "sb_bounds": int((sb == "bounds").sum()), "sb_lower_bound": int((sb == "lower-bound").sum()),
            "sb_upper_bound": int((sb == "upper-bound").sum()),
            "integrity_violations": int(g[INTEGRITY].sum().sum()),
            "mean_rank_original": round(g["mean_rank_original"].mean(), 1) if g["mean_rank_original"].notna().any() else np.nan,
            "mean_rank_shifted": round(g["mean_rank_shifted"].mean(), 1) if g["mean_rank_shifted"].notna().any() else np.nan,
            "top10_original": int(g.index.isin(list(top_o)).sum()),
            "top10_shifted": int(g.index.isin(list(top_s)).sum()),
        })

    order = list(GROUPS) + ["Fixed parameters or schedules", "Surrogate-assisted (exp14)"]
    tab = both.groupby("group").apply(summ).reindex(order)
    tab.to_csv(os.path.join(out, "table11_groups.csv"))
    d[["group", "center_bias", "center_type", "sb_type", "sb_strength", "mean_rank_original",
       "mean_rank_shifted"]].to_csv(os.path.join(out, "method_groups.csv"))
    print(tab.to_string())


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
