#!/usr/bin/env python3
"""
analyze_results.py -- run-level analysis of OptimSolution results on CEC 2017
and on the BBOB noiseless suite.

Reads the result files of any number of folders (old and new OptimSolution
versions alike) and computes, for every method, function and dimension, the
final error of every run and two DIFFERENT rates:

  hit_rate          percentage of runs whose final error relative to the
                    KNOWN optimum is at most the common threshold
                        f_best - f*  <=  1e-8        (CEC convention)
                    f* = 100*k for CEC 2017 function F_k; for BBOB (problems
                    bbobf1 ... bbobf24) OptimSolution already reports
                    f - f_opt of the instance, so f* = 0.
                    It is called "hit rate" to keep it apart from the success
                    rate SR of the trials of one generation used by ATDE.

  consistency_rate  percentage of runs whose final value lies within
                        max(1e-12, 1e-9*|f_b|)
                    of the best value f_b found by the SAME method in its own
                    runs. It measures how consistently a method reaches its
                    own best result, not whether it reaches the optimum.

Input files (searched recursively):
  *_runs.csv         (newer versions) one row per run with the final best_f
                     and its unrounded 'error'. Used when present.
  *_convergence.csv  (all versions) progress trace; the last best_f of each
                     run is its final value. Used when no *_runs.csv exists
                     for that method/problem/dimension. The older versions
                     print best_f with 12 decimals, which is far below the
                     1e-8 threshold.
  *_summary.csv      (older result folders) used only when neither of the
                     above exists; it gives the mean (and best, sd) of the
                     runs, enough for the ranks and the tests on mean errors,
                     but not the hit or consistency rate.
  If one method/problem/dimension appears in several files (repeated
  experiments), the most recent file (timestamp in the file name) is used and
  a warning is printed.

Outputs (folder given with --out, default ./analysis):
  runs_long.csv      method, function, dim, run, final_f, error  (unrounded)
  summary.csv        per method/function/dim: n_runs, best, median, worst,
                     mean, sd of the error, hit_rate, consistency_rate
  table_D<dim>.csv   wide tables (one row per function, three columns per
                     method: Mean, Hit %, Consistency %)
  comparison.csv     only with --ref: for every other method, per dimension
                     and over all problems, the W/T/L counts of the reference
                     against it, the Wilcoxon signed-rank p-value and the
                     Holm-adjusted p-value
  ranks.csv          mean Friedman-type ranks of the mean errors per dimension
                     and over all problems

Conventions (documented so that the tables can be reproduced):
  * Error = f_best - f*. With --cec-zero (default on), errors <= 1e-8 are
    recorded as 0, as in the CEC 2017 protocol.
  * The mean error of a method on a problem is the mean over its runs.
  * W/T/L and ranks compare these mean errors. Two means are tied when
    |a - b| <= max(1e-12, 1e-9 * max(|a|, |b|, 1))  (same tolerance as the
    OptimSolution GUI; --tie-tol changes the relative part).
  * Wilcoxon signed-rank test on the paired mean errors (one pair per
    problem), zero differences (ties) dropped, average ranks for equal
    |differences|, normal approximation with tie and continuity correction,
    two-sided. Holm correction over the comparisons of one dimension (or of
    the pooled set).

Alternatively, --from-long FILE reads the final values of all runs from one
CSV file in the format of runs_long.csv (method, function, dim, run, final_f,
error), e.g. the file atde_cec2017_runs.csv distributed with OptimSolution, so
that the tables can be reproduced without the original result folders.

Usage:
  python analyze_results.py RESULTS_DIR [MORE_DIRS ...] --out analysis --ref atde
  python analyze_results.py --from-long atde_cec2017_runs.csv --out analysis --ref atde
  ablation study of ATDE (mean errors compared with a relative tolerance of 1e-6):
  python analyze_results.py --from-long atde_cec2017_runs.csv "no_switch=noswitch" "no_turnover=noturnover" "slot_random=slot_random" "slot_cyclic=slot_cyclic" "pi_fixed=pi_fixed" --methods atde,noswitch,noturnover,slot_random,slot_cyclic,pi_fixed --ref atde --zero-mean --tie-relative --tie-tol 1e-6 --out ablation
  python analyze_results.py old_runs new_runs --out analysis --ref atde --methods atde,jso,lsrtde,...

Only the Python standard library is needed.
"""
import argparse
import csv
import math
import os
import re
import sys
from collections import defaultdict

FNAME = re.compile(r'^(?P<method>.+?)_(?P<problem>(?P<suite>cec2017|bbob)f(?P<k>\d+))_d(?P<dim>\d+)_'
                   r'(?:(?P<stamp>\d{8}-\d{6})_)?(?P<kind>runs|convergence|summary)\.csv$', re.I)
SUCCESS_THR = 1e-8


SUITE = None     # 'cec2017' or 'bbob', from the file names or --suite
USED_EVALS = {}  # (trace file, run) -> evaluations at the last row of the trace


def fstar_of(problem_k):
    return 0.0 if SUITE == 'bbob' else 100.0 * problem_k


def scan(dirs):
    """{(method, k, dim): {'runs': [(stamp, path)], 'convergence': [...]}}

    A folder may be given as FOLDER=LABEL: its results are then reported
    under the name LABEL (LABEL_method if the folder holds several methods),
    e.g. to compare ablation variants that were all run as 'atde'."""
    found = defaultdict(lambda: {'runs': [], 'convergence': [], 'summary': []})
    suites = set()
    for d in dirs:
        label = None
        if '=' in d and not os.path.isdir(d):
            d, label = d.rsplit('=', 1)
            label = label.strip().lower()
        hits = []
        for root, _, files in os.walk(d):
            for fn in files:
                m = FNAME.match(fn)
                if m:
                    hits.append((root, fn, m))
        methods_here = {m.group('method').lower() for _, _, m in hits}
        for root, fn, m in hits:
                method = m.group('method').lower()
                if label:
                    method = label if len(methods_here) == 1 else f'{label}_{method}'
                key = (method, int(m.group('k')), int(m.group('dim')))
                suites.add(m.group('suite').lower())
                found[key][m.group('kind').lower()].append((m.group('stamp') or '', os.path.join(root, fn)))
    if len(suites) > 1:
        sys.exit('the folders mix CEC 2017 and BBOB results: analyse each suite separately')
    return found, (suites.pop() if suites else None)


def read_runs_csv(path, k, hits=None, hits_lo=None):
    out = {}
    with open(path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            r = int(row['run'])
            fb = float(row['best_f'])
            out[r] = fb
            if hits is not None and 'hit_evals' in row:
                h = (row.get('hit_evals') or '').strip()
                hits[r] = float(h) if h not in ('', '-1') else None
                if hits_lo is not None:
                    hits_lo[r] = hits[r]
    return out


def read_convergence_csv(path, fstar=None, hits=None, hits_lo=None):
    """last best_f of every run; with fstar and hits, also the evaluations at which
    the error best_f - fstar first fell to 1e-8 or below (None = never). The trace
    has one row per iteration, so this is the end of the iteration in which the
    target was reached; hits_lo receives the start of that iteration (the
    evaluations of the previous row, 0 for the first), so the true first hit lies
    in (hits_lo, hits]."""
    last = {}
    prev = {}
    with open(path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            r = int(row['run'])
            fb = float(row['best_f'])
            ev = float(row['evals'])
            last[r] = fb                        # rows are in order: keep the last
            USED_EVALS[(path, r)] = ev
            if hits is not None:
                if r not in hits:
                    hits[r] = None
                    if hits_lo is not None:
                        hits_lo[r] = None
                if hits[r] is None and fb - fstar <= SUCCESS_THR:
                    hits[r] = ev
                    if hits_lo is not None:
                        hits_lo[r] = prev.get(r, 0.0)
            prev[r] = ev
    return last


def read_summary_csv(path):
    """older result folders may hold only *_summary.csv: returns (n_runs, min_f, mean_f, sd_f)"""
    with open(path, newline='', encoding='utf-8') as f:
        row = next(csv.DictReader(f))
    return int(row['runs']), float(row['min_f']), float(row['mean_f']), float(row['sd_f'])


def pick(lst, what, key):
    lst = sorted(lst)
    if len(lst) > 1:
        print(f"warning: {len(lst)} {what} files for {key}; using the most recent "
              f"({os.path.basename(lst[-1][1])})", file=sys.stderr)
    return lst[-1][1]


def mean(v):
    return sum(v) / len(v)


def sd(v):
    if len(v) < 2:
        return 0.0
    m = mean(v)
    return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))


def median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def tied(a, b, rel):
    return abs(a - b) <= max(1e-12, rel * max(abs(a), abs(b), 1.0))


def avg_ranks(vals, rel):
    """ranks 1..k (smaller value = better), ties (within tolerance) share the average rank"""
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and tied(vals[order[j + 1]], vals[order[i]], rel):
            j += 1
        r = 0.5 * ((i + 1) + (j + 1))
        for t in range(i, j + 1):
            ranks[order[t]] = r
        i = j + 1
    return ranks


def norm_sf(z):
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def wilcoxon(x, y, rel):
    """two-sided signed-rank test of x vs y (paired); returns p (nan if < 2 non-tied pairs)"""
    d = [a - b for a, b in zip(x, y) if not tied(a, b, rel)]
    n = len(d)
    if n < 2:
        return float('nan')
    absd = [abs(v) for v in d]
    order = sorted(range(n), key=lambda i: absd[i])
    ranks = [0.0] * n
    tie_term = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and absd[order[j + 1]] == absd[order[i]]:
            j += 1
        r = 0.5 * ((i + 1) + (j + 1))
        for t in range(i, j + 1):
            ranks[order[t]] = r
        g = j - i + 1
        tie_term += g ** 3 - g
        i = j + 1
    wplus = sum(r for r, v in zip(ranks, d) if v > 0)
    mu = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - tie_term / 48.0
    if var <= 0:
        return float('nan')
    z = (abs(wplus - mu) - 0.5) / math.sqrt(var)
    return min(1.0, 2.0 * norm_sf(max(z, 0.0)))


def holm(ps):
    idx = [i for i, p in enumerate(ps) if not math.isnan(p)]
    adj = [float('nan')] * len(ps)
    m = len(idx)
    run = 0.0
    for rank, i in enumerate(sorted(idx, key=lambda i: ps[i])):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dirs', nargs='*', help='folders with OptimSolution result files (searched recursively)')
    ap.add_argument('--from-long', default=None, help='read the final values of all runs from one runs_long.csv-style file')
    ap.add_argument('--out', default='analysis', help='output folder (default: analysis)')
    ap.add_argument('--ref', default=None, help='reference method for W/T/L, Wilcoxon and Holm (e.g. atde)')
    ap.add_argument('--methods', default=None, help='comma-separated methods to keep (default: all found)')
    ap.add_argument('--runs', type=int, default=None, help='expected runs per problem (default 30 for CEC 2017, 15 for BBOB)')
    ap.add_argument('--suite', choices=['cec2017', 'bbob'], default=None,
                    help='benchmark suite (default: from the file names; cec2017 for --from-long alone)')
    ap.add_argument('--no-cec-zero', action='store_true', help='do not record errors <= 1e-8 as 0')
    ap.add_argument('--tie-tol', type=float, default=1e-9, help='relative tolerance for ties of mean errors (default 1e-9)')
    ap.add_argument('--tie-relative', action='store_true',
                    help='tie only when |a-b| < tie_tol*max(|a|,|b|) (no absolute floor); with --tie-tol 1e-6 this is the rule of the ablation study of ATDE')
    ap.add_argument('--uscore', action='store_true',
                    help='also compare speed and accuracy with the trial-based dominance (U-score) of Price, Kumar and Suganthan (2023); '
                         'needs the time to the target of every run (from *_convergence.csv, the hit_evals column of *_runs.csv or of --from-long)')
    ap.add_argument('--hit-time', choices=['end', 'start'], default='end',
                    help='for --uscore with times read from *_convergence.csv: end (default) or start of the iteration '
                         'in which the target was reached; the true first hit lies between the two')
    ap.add_argument('--exact-hits', action='store_true',
                    help='for --uscore: take the time to the target from the hit_evals column of *_runs.csv '
                         '(the exact evaluation, OptimSolution 59 and later) even when a convergence trace exists')
    ap.add_argument('--zero-mean', action='store_true',
                    help='do not zero single runs; average the raw errors and record a MEAN error <= 1e-8 as 0 (rule of the ablation study)')
    a = ap.parse_args()
    if a.tie_relative:
        global tied
        tied = lambda x, y, rel: x == y or abs(x - y) < rel * max(abs(x), abs(y))
    if a.zero_mean:
        a.no_cec_zero = True

    if not a.dirs and not a.from_long:
        ap.error('give result folders or --from-long FILE')
    found, suite_found = scan(a.dirs) if a.dirs else ({}, None)
    global SUITE
    if a.suite and suite_found and a.suite != suite_found:
        sys.exit(f'--suite {a.suite} but the folders hold {suite_found} results')
    SUITE = a.suite or suite_found or 'cec2017'
    if a.runs is None:
        a.runs = 15 if SUITE == 'bbob' else 30
    keep = set(m.strip().lower() for m in a.methods.split(',')) if a.methods else None
    long_finals = defaultdict(dict)
    long_hits = defaultdict(dict)
    long_hits_lo = defaultdict(dict)
    if a.from_long:
        with open(a.from_long, newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                key = (row['method'].lower(), int(row['function'].lstrip('Ff')), int(row['dim']))
                long_finals[key][int(row['run'])] = float(row['final_f'])
                if 'hit_evals' in row:
                    h = (row.get('hit_evals') or '').strip()
                    long_hits[key][int(row['run'])] = float(h) if h else None
                    hl = (row.get('hit_evals_lo') or '').strip() if 'hit_evals_lo' in row else h
                    long_hits_lo[key][int(row['run'])] = float(hl) if hl else None
    os.makedirs(a.out, exist_ok=True)

    errors = {}      # (method, k, dim) -> [errors by run]
    hit_times = {}   # (method, k, dim) -> [evaluations to reach error <= 1e-8, None = never] by run
    hit_lo = {}      # (method, k, dim) -> [start of the iteration of that hit (trace) or the hit itself] by run
    used = {}        # (method, k, dim) -> evaluations used by each run (last row of the trace)
    sum_only = {}    # (method, k, dim) -> (n_runs, best, mean, sd) from *_summary.csv only
    finals = {}
    for key in sorted(set(found) | set(long_finals)):
        method, k, dim = key
        if keep and method not in keep:
            continue
        src = found.get(key, {'runs': [], 'convergence': [], 'summary': []})
        hts = {}
        hlo = {}
        if key in long_finals:
            fin = long_finals[key]
            hts = long_hits.get(key, {})
            hlo = long_hits_lo.get(key, {})
        elif not src['runs'] and not src['convergence'] and src['summary']:
            n, mn, me, sdv = read_summary_csv(pick(src['summary'], 'summary', key))
            fs = fstar_of(k)
            em = me - fs
            if a.zero_mean or not a.no_cec_zero:
                em = 0.0 if em <= SUCCESS_THR else em
            sum_only[key] = (n, max(0.0, mn - fs), em, sdv)
            continue
        elif src['runs']:
            fin = read_runs_csv(pick(src['runs'], 'runs', key), k, hts, hlo)
            if src['convergence'] and a.uscore and not a.exact_hits:
                # time to the target from the convergence trace, with the same resolution
                # (one point per generation) as for the methods that have only a trace
                hts, hlo = {}, {}
                cp = pick(src['convergence'], 'convergence', key)
                read_convergence_csv(cp, fstar_of(k), hts, hlo)
                used[key] = [v for (pp, rr), v in USED_EVALS.items() if pp == cp]
        elif src['convergence']:
            cp = pick(src['convergence'], 'convergence', key)
            fin = read_convergence_csv(cp, fstar_of(k), hts, hlo)
            used[key] = [v for (pp, rr), v in USED_EVALS.items() if pp == cp]
        else:
            continue
        if len(fin) != a.runs:
            print(f"warning: {key} has {len(fin)} runs (expected {a.runs})", file=sys.stderr)
        fs = fstar_of(k)
        runs = [fin[r] for r in sorted(fin)]
        err = [fb - fs for fb in runs]
        if not a.no_cec_zero:
            err = [0.0 if e <= SUCCESS_THR else e for e in err]
        finals[key] = runs
        errors[key] = err
        if hts and all(r in hts for r in fin):
            hit_times[key] = [hts[r] for r in sorted(fin)]
            hit_lo[key] = [hlo.get(r, hts[r]) for r in sorted(fin)]

    if not errors and not sum_only:
        sys.exit('no result files found')

    allkeys = set(errors) | set(sum_only)
    methods = sorted({m for m, _, _ in allkeys})
    dims = sorted({d for _, _, d in allkeys})
    funcs = sorted({k for _, k, _ in allkeys})

    # ---- runs_long.csv
    with open(os.path.join(a.out, 'runs_long.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        hdr = ['method', 'function', 'dim', 'run', 'final_f', 'error']
        with_hits = bool(hit_times)
        w.writerow(hdr + (['hit_evals', 'hit_evals_lo'] if with_hits else []))
        for key in sorted(errors):
            m, k, d = key
            ht = hit_times.get(key)
            for r, (fb, e) in enumerate(zip(finals[key], errors[key])):
                row = [m, f'F{k}', d, r, repr(fb), repr(e)]
                if with_hits:
                    h = ht[r] if ht else None
                    hl = hit_lo[key][r] if key in hit_lo else h
                    row.append('' if h is None else f'{h:.0f}')
                    row.append('' if hl is None else f'{hl:.0f}')
                w.writerow(row)

    # ---- summary.csv
    summ = {}
    with open(os.path.join(a.out, 'summary.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'function', 'dim', 'n_runs', 'best_error', 'median_error', 'worst_error',
                    'mean_error', 'sd_error', 'hit_rate_pct', 'consistency_rate_pct'])
        for key in sorted(errors):
            m, k, d = key
            e = errors[key]
            fb_all = finals[key]
            fb = min(fb_all)
            tol = max(1e-12, 1e-9 * abs(fb))
            succ = 100.0 * sum(1 for x in e if x <= SUCCESS_THR) / len(e)
            cons = 100.0 * sum(1 for x in fb_all if x - fb <= tol) / len(fb_all)
            me = mean(e)
            if a.zero_mean:
                me = 0.0 if me <= SUCCESS_THR else me
            summ[key] = (me, succ, cons)
            w.writerow([m, f'F{k}', d, len(e), repr(min(e)), repr(median(e)), repr(max(e)),
                        repr(me), repr(sd(e)), f'{succ:.2f}', f'{cons:.2f}'])
        # cells known only from *_summary.csv: no run-level values, so no median,
        # worst, hit or consistency rate; the mean error enters ranks and tests
        for key in sorted(sum_only):
            m, k, d = key
            n, best, me, sdv = sum_only[key]
            summ[key] = (me, float('nan'), float('nan'))
            w.writerow([m, f'F{k}', d, n, repr(best), '', '', repr(me), repr(sdv), '', ''])

    # ---- wide tables
    for d in dims:
        with open(os.path.join(a.out, f'table_D{d}.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            hdr = ['function']
            for m in methods:
                hdr += [f'{m} Mean', f'{m} Hit %', f'{m} Consistency %']
            w.writerow(hdr)
            for k in funcs:
                row = [f'F{k}']
                for m in methods:
                    s = summ.get((m, k, d))
                    row += ([f'{s[0]:.6e}', '' if s[1] != s[1] else f'{s[1]:.0f}', '' if s[2] != s[2] else f'{s[2]:.0f}'] if s else ['', '', ''])
                w.writerow(row)

    # ---- ranks.csv (complete problems only: every method present)
    groups = {d: [k for k in funcs if all((m, k, d) in summ for m in methods)] for d in dims}
    with open(os.path.join(a.out, 'ranks.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method'] + [f'D{d}' for d in dims] + ['all'])
        allr = defaultdict(list)
        per = defaultdict(dict)
        for d in dims:
            rs = defaultdict(list)
            for k in groups[d]:
                vals = [summ[(m, k, d)][0] for m in methods]
                for m, r in zip(methods, avg_ranks(vals, a.tie_tol)):
                    rs[m].append(r)
                    allr[m].append(r)
            for m in methods:
                per[m][d] = mean(rs[m]) if rs[m] else float('nan')
        for m in sorted(methods, key=lambda m: mean(allr[m]) if allr[m] else 1e9):
            w.writerow([m] + [f'{per[m][d]:.3f}' for d in dims] + [f'{mean(allr[m]):.3f}' if allr[m] else ''])

    # ---- comparison.csv
    if a.ref:
        ref = a.ref.lower()
        if ref not in methods:
            sys.exit(f'reference method {ref} not found')
        others = [m for m in methods if m != ref]
        with open(os.path.join(a.out, 'comparison.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['dim', 'method', 'n_problems', 'wins', 'ties', 'losses', 'p_wilcoxon', 'p_holm'])
            for d in dims + ['all']:
                rows, ps = [], []
                for m in others:
                    keys = ([(k, d) for k in groups[d]] if d != 'all'
                            else [(k, dd) for dd in dims for k in groups[dd]])
                    x = [summ[(ref, k, dd)][0] for k, dd in keys]
                    y = [summ[(m, k, dd)][0] for k, dd in keys]
                    win = sum(1 for p, q in zip(x, y) if not tied(p, q, a.tie_tol) and p < q)
                    los = sum(1 for p, q in zip(x, y) if not tied(p, q, a.tie_tol) and p > q)
                    tie = len(x) - win - los
                    p = wilcoxon(x, y, a.tie_tol)
                    rows.append([d, m, len(x), win, tie, los])
                    ps.append(p)
                for row, p, ph in zip(rows, ps, holm(ps)):
                    w.writerow(row + [f'{p:.6g}', f'{ph:.6g}'])


    # ---- trial-based dominance (U-score; Price, Kumar & Suganthan, Swarm Evol. Comput. 78, 101287, 2023)
    if a.uscore:
        miss = [key for key in errors if key not in hit_times]
        if miss:
            sys.exit(f'--uscore: no time to the target for {len(miss)} cells, e.g. {miss[0]} '
                     '(needs *_convergence.csv, or hit_evals in *_runs.csv / --from-long)')

        hsrc = hit_lo if a.hit_time == 'start' else hit_times

        def trial_keys(key):
            # smaller = better: a trial that reached the target (error <= 1e-8) beats one that did not;
            # two that reached it are ordered by the evaluations they needed, two that did not by the final error
            return [(0, h) if h is not None else (1, e) for h, e in zip(hsrc[key], errors[key])]

        def u_pair(x, y):
            """U of trials x against trials y: wins + ties/2"""
            u = 0.0
            for p in x:
                for q in y:
                    u += 1.0 if p < q else 0.5 if p == q else 0.0
            return u

        # per problem: every method's trials pooled with those of all others; U = rank sum - n(n+1)/2
        per_u = {}
        for d in dims:
            for k in groups[d]:
                tk = {m: trial_keys((m, k, d)) for m in methods}
                for m in methods:
                    rest = [t for mm in methods if mm != m for t in tk[mm]]
                    per_u[(m, k, d)] = u_pair(tk[m], rest)
        with open(os.path.join(a.out, 'uscore.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['method'] + [f'rank_D{d}' for d in dims] + ['rank_all'] + [f'U_D{d}' for d in dims] + ['U_all'])
            rk = defaultdict(lambda: defaultdict(list))
            usum = defaultdict(lambda: defaultdict(float))
            for d in dims:
                for k in groups[d]:
                    vals = [-per_u[(m, k, d)] for m in methods]      # larger U = better -> rank 1
                    for m, rr in zip(methods, avg_ranks(vals, 0.0)):
                        rk[m][d].append(rr)
                        rk[m]['all'].append(rr)
                    for m in methods:
                        usum[m][d] += per_u[(m, k, d)]
                        usum[m]['all'] += per_u[(m, k, d)]
            for m in sorted(methods, key=lambda m: mean(rk[m]['all'])):
                w.writerow([m] + [f'{mean(rk[m][d]):.3f}' for d in dims + ['all']]
                           + [f'{usum[m][d]:.1f}' for d in dims + ['all']])
        # pairwise: on each problem the share of trial pairs that the reference method wins (ties count 1/2);
        # 0.5 = no difference. W/T/L and Wilcoxon signed-rank test with Holm correction across problems
        if a.ref:
            with open(os.path.join(a.out, 'uscore_comparison.csv'), 'w', newline='') as f:
                w = csv.writer(f)
                w.writerow(['dim', 'method', 'n_problems', 'wins', 'ties', 'losses', 'p_wilcoxon', 'p_holm'])
                for d in dims + ['all']:
                    rows, ps = [], []
                    keys = ([(k, d) for k in groups[d]] if d != 'all'
                            else [(k, dd) for dd in dims for k in groups[dd]])
                    for m in others:
                        sh = []
                        for k, dd in keys:
                            x, y = trial_keys((ref, k, dd)), trial_keys((m, k, dd))
                            sh.append(u_pair(x, y) / (len(x) * len(y)))
                        win = sum(1 for v in sh if v > 0.5)
                        los = sum(1 for v in sh if v < 0.5)
                        p = wilcoxon([1.0 - v for v in sh], sh, 0.0)
                        rows.append([d, m, len(sh), win, len(sh) - win - los, los])
                        ps.append(p)
                    for row, p, ph in zip(rows, ps, holm(ps)):
                        w.writerow(row + [f'{p:.6g}', f'{ph:.6g}'])

    if used:
        # evaluations used against the budget 10000*D, per method (from the convergence traces)
        with open(os.path.join(a.out, 'budget_check.csv'), 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['method', 'runs', 'runs_over_budget', 'max_over', 'runs_under_budget', 'max_under'])
            for m in methods:
                diffs = [v - 10000 * d for (mm, k, d), vs in used.items() if mm == m for v in vs]
                if diffs:
                    w.writerow([m, len(diffs), sum(1 for x in diffs if x > 0), max(0, max(diffs)),
                                sum(1 for x in diffs if x < 0), max(0, -min(diffs))])
    print(f'{len(allkeys)} method/function/dimension cells ({len(sum_only)} from summary files only), methods: {", ".join(methods)}')
    print(f'results written to {os.path.abspath(a.out)}')


if __name__ == '__main__':
    main()
