"""Summary of arm 10 (expanded v7 set): size-matched class comparison and
recurrence. Medians throughout. Writes ../biorc_v6_analysis/v6_arm10_summary.json.
"""
import os, json, glob
import numpy as np
from scipy.stats import kruskal, mannwhitneyu, spearmanr, rankdata, t as tdist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "biorc_v6_arm10_v7")
CL = ["brain", "crn", "signaling", "grn"]


def pspear(x, y, z):
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    M = np.vstack([rz, np.ones_like(rz)]).T
    res = lambda a: a - M @ np.linalg.lstsq(M, a, rcond=None)[0]
    r = np.corrcoef(res(rx), res(ry))[0, 1]; n = len(x)
    tt = r * np.sqrt((n - 3) / max(1e-12, 1 - r * r))
    return float(r), float(2 * tdist.sf(abs(tt), n - 3))


rows = []
for p in sorted(glob.glob(os.path.join(D, "parts", "*.json"))):
    d = json.load(open(p))
    F = json.load(open(os.path.join(D, "features", os.path.basename(p))))
    for s, v in d["sizes"].items():
        C = v["conds"]
        if not C["rnd_density"]["mc"] or s not in F:
            continue
        ref = np.median(C["rnd_density"]["mc"]); refs = np.median(C["rnd_density"]["sr"])
        rows.append({"name": d["name"], "domain": d["domain"], "n": int(s),
                     "mc": float(np.median(C["bio_norank"]["mc"]) / ref),
                     "sr": float(np.median(C["bio_norank"]["sr"]) / refs) if refs > 0 else np.nan,
                     "rank": float(np.median(C["bio_rank"]["mc"]) / ref), **F[s]})
out = {"by_size": {}, "recurrence": {}}
for n in sorted({r["n"] for r in rows}):
    R = [r for r in rows if r["n"] == n]
    o = {}
    for key in ["mc", "sr", "rank"]:
        g = {c: [r[key] for r in R if r["domain"] == c and np.isfinite(r[key])] for c in CL}
        multi = {c: v for c, v in g.items() if len(v) >= 2}
        o[key] = {"n": {c: len(v) for c, v in g.items()},
                  "median": {c: (float(np.median(v)) if v else None) for c, v in g.items()},
                  "n_above_1": {c: int(sum(x > 1 for x in v)) for c, v in g.items()},
                  "kruskal_p": float(kruskal(*multi.values()).pvalue) if len(multi) >= 2 else None,
                  "brain_vs": {c: float(mannwhitneyu(g["brain"], g[c], method="exact" if len(g["brain"]) + len(g[c]) < 30 else "asymptotic").pvalue)
                               for c in multi if c != "brain" and len(g["brain"]) >= 2}}
    o["cyc_frac_median"] = {c: (float(np.median([r["cyc_frac"] for r in R if r["domain"] == c]))
                                if any(r["domain"] == c for r in R) else None) for c in CL}
    out["by_size"][str(n)] = o
    if len(R) >= 8:
        y = np.array([r["mc"] for r in R]); dens = np.array([r["density"] for r in R])
        out["recurrence"][str(n)] = {k: {"rho": float(spearmanr([r[k] for r in R], y)[0]),
                                         "p": float(spearmanr([r[k] for r in R], y)[1]),
                                         "partial_density": pspear(np.array([r[k] for r in R]), y, dens) if k != "density" else None}
                                     for k in ["cyc_frac", "scc_frac", "reciprocity", "density"]}
        out["recurrence"][str(n)]["N"] = len(R)
yr, xr = [], []
for n in sorted({r["n"] for r in rows}):
    R = [r for r in rows if r["n"] == n]
    if len(R) >= 8:
        yr += list(rankdata([r["mc"] for r in R]) / len(R)); xr += list(rankdata([r["cyc_frac"] for r in R]) / len(R))
out["recurrence"]["pooled_cyc_frac"] = {"rho": float(spearmanr(xr, yr)[0]), "p": float(spearmanr(xr, yr)[1]), "n": len(xr)}
out["rows"] = rows
os.makedirs(os.path.join(ROOT, "biorc_v6_analysis"), exist_ok=True)  # release: ensure output dir
json.dump(out, open(os.path.join(ROOT, "biorc_v6_analysis", "v6_arm10_summary.json"), "w"), indent=1)
for n, o in out["by_size"].items():
    m = o["mc"]
    print(f"n={n:>3} N/class {m['n']}  above1 {m['n_above_1']}")
    for key in ["mc", "sr"]:
        q = o[key]
        print(f"   {key:3s} " + "  ".join(f"{c} {v:.2f}" for c, v in q["median"].items() if v is not None)
              + f" | KW {q['kruskal_p']:.2g}" + f" brain_vs {({c: round(p, 3) for c, p in q['brain_vs'].items()})}")
    print("   cyc_frac", {c: (round(v, 2) if v is not None else None) for c, v in o["cyc_frac_median"].items()})
for n, v in out["recurrence"].items():
    if n == "pooled_cyc_frac":
        print("pooled cyc_frac:", v)
    else:
        print(f"recurrence n={n} N={v['N']}: " + "  ".join(
            f"{k} {v[k]['rho']:+.2f} (p {v[k]['p']:.2g}" + (f", partial {v[k]['partial_density'][0]:+.2f})" if v[k]['partial_density'] else ")")
            for k in ["cyc_frac", "scc_frac", "reciprocity", "density"]))
