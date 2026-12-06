#!/usr/bin/env python3
"""
fig_trace.py -- Figure of the article on ATDE: how the best error, the turnover
share pi and the population spread evolve during a run, on four CEC 2017
functions in 30 dimensions (median and interquartile range of the 30 runs).

Input: the per-generation traces that ATDE writes when its configuration has
    trace_dir = atde_trace
in the [atde] section (files atde_<problem>_d<D>_run<r>_trace.csv, columns
evals,best_f,pi,sr,spread,pop,lineage,life). See the folder 'trace' of
OptimSolution for the configuration and the batch file.

Usage:
    python fig_trace.py TRACE_DIR [--out atde_trace.png] [--dim 30]
"""
import argparse
import csv
import glob
import os
import re

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FUNCS = [(5, "F5 (Rastrigin)"), (10, "F10 (Schwefel)"), (20, "F20 (hybrid)"), (26, "F26 (composition)")]
FLOOR = 1e-8                    # errors at or below 1e-8 count as 0 (CEC 2017); drawn at the floor
GRID = np.linspace(0.0, 1.0, 401)
COLOR = "#1f5fa8"


def load(trace_dir, k, dim):
    """matrix runs x GRID of error, pi and spread (value of the last generation at or before each point)"""
    pat = os.path.join(trace_dir, f"atde_cec2017f{k}_d{dim}_run*_trace.csv")
    files = sorted(glob.glob(pat), key=lambda p: int(re.search(r"_run(\d+)_", p).group(1)))
    if not files:
        raise SystemExit(f"no traces {pat}")
    budget = 10000 * dim
    err, pi, spr = [], [], []
    for fn in files:
        with open(fn, newline="") as f:
            rows = list(csv.DictReader(f))
        t = np.array([float(r["evals"]) for r in rows]) / budget
        idx = np.clip(np.searchsorted(t, GRID, side="right") - 1, 0, len(rows) - 1)
        e = np.array([float(r["best_f"]) for r in rows]) - 100.0 * k
        err.append(np.maximum(e[idx], FLOOR))
        pi.append(np.array([float(r["pi"]) for r in rows])[idx])
        spr.append(np.array([float(r["spread"]) for r in rows])[idx])
    return np.array(err), np.array(pi), np.array(spr), len(files)


def band(ax, y):
    q1, med, q3 = np.percentile(y, [25, 50, 75], axis=0)
    ax.fill_between(GRID, q1, q3, color=COLOR, alpha=0.22, lw=0)
    ax.plot(GRID, med, color=COLOR, lw=1.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_dir")
    ap.add_argument("--out", default="atde_trace.png")
    ap.add_argument("--dim", type=int, default=30)
    a = ap.parse_args()

    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "legend.fontsize": 8, "axes.spines.top": False,
        "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
        "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight",
        "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.4), sharex=True)
    fig.subplots_adjust(hspace=0.18, wspace=0.42)
    for c, (k, name) in enumerate(FUNCS):
        err, pi, spr, n = load(a.trace_dir, k, a.dim)
        ax = axes[0, c]
        band(ax, err)
        ax.set_yscale("log")
        ax.set_title(name)
        ax = axes[1, c]
        band(ax, pi)
        ax.set_ylim(-0.04, 1.04)
        ax = axes[2, c]
        band(ax, spr)
        ax.set_yscale("log")
        axes[2, c].set_xlabel("Fraction of budget")
        for r in range(3):
            axes[r, c].set_xlim(0, 1)
            axes[r, c].set_xticks([0, 0.5, 1])
            axes[r, c].set_xticklabels(["0", "0.5", "1"])
    axes[0, 0].set_ylabel("Best error")
    axes[1, 0].set_ylabel(r"Turnover share $\pi$")
    axes[2, 0].set_ylabel("Population spread")
    for r, letter in enumerate("abc"):
        axes[r, 0].text(-0.42, 1.02, letter, transform=axes[r, 0].transAxes,
                        fontsize=10, fontweight="bold", va="bottom", ha="left")
    fig.savefig(a.out)
    return fig


if __name__ == "__main__":
    main()
