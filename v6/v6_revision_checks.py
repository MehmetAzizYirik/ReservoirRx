"""Recomputations requested by the internal review (no new simulations).
1. arm12: points scored unscaled (acyclic, 'nilpotent') and the endpoint test without them.
2. arm7: native-size ratio vs network size (the -0.74 of S1 Text section 6).
3. which v7 networks carry graded weights (more than two distinct |w| values).
4. Bio(rank)/random medians restricted to graded-weight networks (arm10 rows).
"""
import os, sys, json, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6_common import np, ROOT
from scipy.stats import spearmanr, wilcoxon
out = {}
# 1
P = sorted(glob.glob(os.path.join(ROOT, "biorc_v6_arm12_causal_v7", "parts", "*.json")))
npts = nnil = 0; ups = []; ups_clean = []
for p in P:
    d = json.load(open(p))
    for s, pts in d["sizes"].items():
        npts += len(pts); nnil += sum(x["nilpotent"] for x in pts)
        med = lambda q, clean: np.median([x["mc_ratio"] for x in pts if x["q"] == q and not (clean and x["nilpotent"])] or [np.nan])
        a, b = med(0.01, False), med(0.5, False); ups.append(b - a)
        a2, b2 = med(0.01, True), med(0.5, True)
        if np.isfinite(a2) and np.isfinite(b2): ups_clean.append(b2 - a2)
by_q = {}
for p in P:
    for s, pts in json.load(open(p))["sizes"].items():
        for x in pts:
            by_q.setdefault(str(x["q"]), [0, 0]); by_q[str(x["q"])][0] += 1; by_q[str(x["q"])][1] += int(x["nilpotent"])
out["arm12"] = {"points": npts, "nilpotent_points": nnil, "nilpotent_by_q": by_q,
                "cases": len(ups), "up_all": int(np.sum(np.array(ups) > 0)),
                "cases_clean": len(ups_clean), "up_clean": int(np.sum(np.array(ups_clean) > 0)),
                "wilcoxon_clean_p": float(wilcoxon(ups_clean).pvalue)}
# 2
P7 = sorted(glob.glob(os.path.join(ROOT, "biorc_v6_arm7_native", "parts", "*.json")))
rat, N = [], []
for p in P7:
    d = json.load(open(p)); A = d["damicelli"]
    mc = lambda c: np.mean([np.nansum([v if v is not None else np.nan for v in cur][4:]) for cur in A[c]["mc_curve"]])
    rat.append(mc("bio_norank") / mc("rnd_density")); N.append(d["N"])
r = spearmanr(N, rat); out["arm7_native_ratio_vs_N"] = {"n": len(N), "rho": float(r[0]), "p": float(r[1])}
# 3
from v6_v7set import load_networks_v7
nets = load_networks_v7(verbose=False)
graded = {}
for n, (dom, net) in nets.items():
    w = np.abs(net.adjacency[net.adjacency != 0]); graded[n] = (dom, int(len(np.unique(np.round(w, 12)))))
out["graded_weight_networks"] = {n: v for n, v in graded.items() if v[1] > 2}
out["n_graded_by_class"] = {}
for n, (dom, k) in graded.items():
    out["n_graded_by_class"].setdefault(dom, [0, 0]); out["n_graded_by_class"][dom][1] += 1
    if k > 2: out["n_graded_by_class"][dom][0] += 1
# 4
rows = json.load(open(os.path.join(ROOT, "biorc_v6_analysis", "v6_arm10_summary.json")))["rows"]
res = {}
for n in (16, 32, 64, 128):
    R = [r for r in rows if r["n"] == n and graded.get(r["name"], ("", 0))[1] > 2]
    for c in sorted({r["domain"] for r in R}):
        L = [r for r in R if r["domain"] == c]
        res[f"{c}|{n}"] = {"n": len(L), "rank_median": float(np.median([r["rank"] for r in L])),
                           "norank_median": float(np.median([r["mc"] for r in L])),
                           "n_rank_below_norank": int(sum(r["rank"] < r["mc"] for r in L))}
out["bio_rank_graded_only"] = res
json.dump(out, open(os.path.join(ROOT, "biorc_v6_analysis", "v6_revision_checks.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in out.items() if k != "graded_weight_networks"}, indent=1))
print("graded:", sorted(out["graded_weight_networks"].items(), key=lambda x: x[1][0]))
