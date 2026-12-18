"""Overlap check for the network set (Supplementary Text S1, section 1).
The macaque enters as two data sets and E. coli metabolism as two KEGG maps and iJO1366.
Reads S2_Table_results.csv and recomputes the class comparison without the overlapping networks.
    python v6_overlap_check.py path/to/S2_Table_results.csv
"""
import sys, csv
import numpy as np
from scipy import stats

DROP = ["macaque_brain", "kegg_ecoli_glycolysis", "kegg_ecoli_tca"]
rows = list(csv.DictReader(open(sys.argv[1])))

def table(skip):
    out = {}
    for n in (16, 32, 64, 128):
        cl = {}
        for r in rows:
            if int(r["size"]) == n and r["network"] not in skip:
                cl.setdefault(r["class"], []).append(float(r["MC_bio_norank_over_random"]))
        out[n] = ({c: float(np.median(v)) for c, v in cl.items()}, float(stats.kruskal(*cl.values()).pvalue))
    return out

full, red = table([]), table(DROP)
worst = 0.0
for n in full:
    for c in full[n][0]:
        d = abs(full[n][0][c] - red[n][0][c]); worst = max(worst, d)
        print(f"{n:4d} {c:10s} median {full[n][0][c]:.3f} -> {red[n][0][c]:.3f}")
    print(f"{n:4d} Kruskal-Wallis P {full[n][1]:.4f} -> {red[n][1]:.4f}")
print(f"largest change of a class median: {worst:.3f}")
print(f"largest Kruskal-Wallis P without the overlapping networks: {max(v[1] for v in red.values()):.4f}")
