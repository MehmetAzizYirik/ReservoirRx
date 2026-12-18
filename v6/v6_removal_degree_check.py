"""Node removal in the signalling pathways: is the larger loss on feedback cycles explained by degree?
Reads removal_nodes.csv (one row per node: pathway, degree, on_cycle, loss) and compares nodes on a
cycle with nodes off any cycle that have the same degree in the same pathway.
    python v6_removal_degree_check.py path/to/removal_nodes.csv
"""
import sys, csv
from collections import defaultdict
import numpy as np
from scipy import stats

R = list(csv.DictReader(open(sys.argv[1])))
strata = defaultdict(lambda: {0: [], 1: []})
for r in R:
    strata[(r["pathway"], int(r["degree"]))][int(r["on_cycle"])].append(float(r["loss"]))
per_path = defaultdict(list); covered = 0
for (p, d), g in strata.items():
    if g[0] and g[1]:
        per_path[p].append((np.mean(g[1]) - np.mean(g[0]), len(g[1]))); covered += len(g[1])
diffs = [np.average([x for x, _ in v], weights=[w for _, w in v]) for v in per_path.values()]
on = [r for r in R if int(r["on_cycle"])]; off = [r for r in R if not int(r["on_cycle"])]
print("median degree on a cycle %.0f, off any cycle %.0f" % (np.median([int(r["degree"]) for r in on]), np.median([int(r["degree"]) for r in off])))
print("pathways with a degree-matched comparison: %d, nodes on a cycle covered: %d of %d" % (len(diffs), covered, len(on)))
print("matched difference in loss: median %.3f, positive in %d of %d pathways, Wilcoxon P = %.1e" % (
    np.median(diffs), sum(d > 0 for d in diffs), len(diffs), stats.wilcoxon(diffs).pvalue))
for lo, hi in ((1, 1), (2, 2), (3, 4), (5, 999)):
    a = [float(r["loss"]) for r in on if lo <= int(r["degree"]) <= hi]; b = [float(r["loss"]) for r in off if lo <= int(r["degree"]) <= hi]
    print("degree %d to %d: on a cycle n = %d, median loss %.4f; off any cycle n = %d, median loss %.4f" % (lo, min(hi, 99), len(a), np.median(a), len(b), np.median(b)))
