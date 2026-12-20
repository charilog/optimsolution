#!/usr/bin/env python3
"""CEC 2013 LSGO report table from optimsolution *_convergence.csv files.

The CEC 2013 LSGO protocol (Li et al., 2013) reports, for each function, the
best, median, worst, mean and standard deviation of the 25 runs at three
checkpoints: 1.2e5, 6.0e5 and 3.0e6 evaluations.

For each run the value at a checkpoint is the best-so-far value of the last
progress line written at or below that number of evaluations (a method that
writes coarse progress lines is therefore reported conservatively).

usage:
    python lsgo_milestones.py OUT.csv file1_convergence.csv [file2 ...]
    python lsgo_milestones.py OUT.csv "optimsolution_gui_run/*_convergence.csv"
"""
import csv
import glob
import statistics
import sys
from collections import defaultdict

CHECKPOINTS = (120000, 600000, 3000000)


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    out = sys.argv[1]
    files = []
    for pat in sys.argv[2:]:
        files += sorted(glob.glob(pat)) or [pat]

    # (method, problem) -> run -> list of (evals, best_f)
    traces = defaultdict(lambda: defaultdict(list))
    for fn in files:
        with open(fn, newline='') as fh:
            for row in csv.DictReader(fh):
                try:
                    key = (row['method'], row['problem'])
                    traces[key][int(row['run'])].append((int(row['evals']), float(row['best_f'])))
                except (KeyError, ValueError):
                    continue

    rows = []
    for (method, problem), runs in sorted(traces.items()):
        for cp in CHECKPOINTS:
            vals = []
            for pts in runs.values():
                below = [f for e, f in sorted(pts) if e <= cp]
                if below:
                    vals.append(below[-1])
            if not vals:
                continue
            vals.sort()
            rows.append({
                'method': method, 'problem': problem, 'checkpoint': cp, 'runs': len(vals),
                'best': vals[0], 'median': statistics.median(vals), 'worst': vals[-1],
                'mean': statistics.fmean(vals),
                'std': statistics.stdev(vals) if len(vals) > 1 else 0.0,
            })
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=['method', 'problem', 'checkpoint', 'runs',
                                           'best', 'median', 'worst', 'mean', 'std'])
        w.writeheader()
        w.writerows(rows)
    print('wrote %d rows to %s' % (len(rows), out))


if __name__ == '__main__':
    main()
