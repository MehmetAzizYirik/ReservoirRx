"""Summary of arm 8 (size-matched class comparison). Medians throughout.
Writes ../biorc_v6_analysis/v6_arm8_summary.json.
Per network and size: ratio = median MC(condition) / median MC(rnd_density)
(same for sequence recall). Per size: class medians, n per class,
Kruskal-Wallis across classes with >= 2 networks, brain vs each class
(exact Mann-Whitney).
"""
import os, json, glob
import numpy as np
from scipy.stats import kruskal, mannwhitneyu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = sorted(glob.glob(os.path.join(ROOT, "biorc_v6_arm8_sizecurve", "parts", "*.json")))
CL = ["brain", "crn", "grn", "signaling", "synthetic"]
rows = {}
for p in P:
    d = json.load(open(p))
    for s, v in d["sizes"].items():
        C = v["conds"]
        if not C["rnd_density"]["mc"]:
            continue
        ref_mc = np.median(C["rnd_density"]["mc"]); ref_sr = np.median(C["rnd_density"]["sr"])
        rows.setdefault(s, {})[d["name"]] = {
            "domain": d["domain"],
            "mc_norank": float(np.median(C["bio_norank"]["mc"]) / ref_mc),
            "mc_rank": float(np.median(C["bio_rank"]["mc"]) / ref_mc),
            "mc_vs_diag": float(np.median(C["bio_norank"]["mc"]) / np.median(C["rnd_density_diag"]["mc"])),
            "mc_vs_deg": float(np.median(C["bio_norank"]["mc"]) / np.median(C["deg_rewired"]["mc"])),
            "sr_norank": float(np.median(C["bio_norank"]["sr"]) / ref_sr) if ref_sr > 0 else np.nan,
            "n_fail": v["n_fail_acyclic"]}
out = {}
for s in sorted(rows, key=int):
    R = rows[s]; o = {}
    for key in ["mc_norank", "mc_rank", "mc_vs_diag", "sr_norank"]:
        g = {c: [r[key] for r in R.values() if r["domain"] == c and np.isfinite(r[key])] for c in CL}
        multi = {c: v for c, v in g.items() if len(v) >= 2}
        kw = float(kruskal(*multi.values()).pvalue) if len(multi) >= 2 else None
        bvs = {c: float(mannwhitneyu(g["brain"], g[c], method="exact").pvalue)
               for c in multi if c != "brain" and len(g["brain"]) >= 2}
        o[key] = {"n": {c: len(v) for c, v in g.items()},
                  "median": {c: (float(np.median(v)) if v else None) for c, v in g.items()},
                  "kruskal_p": kw, "brain_vs": bvs,
                  "n_below_1": {c: int(sum(x < 1 for x in v)) for c, v in g.items()}}
    out[s] = o
os.makedirs(os.path.join(ROOT, "biorc_v6_analysis"), exist_ok=True)  # release: ensure output dir
json.dump({"by_size": out, "per_network": rows},
          open(os.path.join(ROOT, "biorc_v6_analysis", "v6_arm8_summary.json"), "w"), indent=1)
for s, o in out.items():
    m = o["mc_norank"]
    print(f"n={s:>3}  n/class {m['n']}")
    for key in ["mc_norank", "sr_norank", "mc_rank"]:
        q = o[key]
        print(f"   {key:10s} " + "  ".join(f"{c} {v:.2f}" for c, v in q["median"].items() if v is not None)
              + f" | KW {q['kruskal_p'] if q['kruskal_p'] is None else round(q['kruskal_p'],3)}"
              + f" brain_vs {({c: round(p,3) for c,p in q['brain_vs'].items()})}"
              + f" below1 {q['n_below_1']}")
