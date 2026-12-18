"""Summary of arm 4 (signed male-CNS fly connectome).

Release addition. In the original tree this block lived inside v6_analyze.py,
which also summarises arms 1-3 (not part of this paper). The code below is
that arm-4 block unchanged; it writes ../biorc_v6_analysis/v6_arm4_summary.json
with the same content as the "fly" entry of v6_results.json.

  arm2        per variant: mean NRMSE of the biological reservoir per task, and
              CCI(null) = mean over tasks of mean NRMSE(null) / mean NRMSE(bio)
              (3-task battery without Lorenz, and 4-task battery)
  paired_bio  fly_signed against fly_positive and fly_signshuf (raw and log
              magnitudes), per task: means, fraction of repeats where signed
              is better, Wilcoxon signed-rank p
  arm1        Damicelli protocol on fly_signed and fly_positive: mean MC
              (lags 5..100) and mean sequence-recall R2 per condition
"""
import os, json, glob
import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "biorc_v6_analysis")
T3 = ["NARMA-10", "Mackey-Glass", "Channel-EQ"]
T4 = T3 + ["Lorenz"]
nulls2 = ["er_paper", "er_guard", "er_sign", "er_sign_diag", "deg", "wshuf"]
conds1 = ["bio_rank", "bio_norank", "rnd_density", "rnd_k", "rnd_full",
          "rnd_density_diag", "deg_rewired"]


def load(d):
    return {json.load(open(p))["name"]: json.load(open(p))
            for p in sorted(glob.glob(os.path.join(d, "parts", "*.json")))}


def mean_ok(v):
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else np.nan


def main():
    os.makedirs(OUT, exist_ok=True)
    f2 = load(os.path.join(ROOT, "biorc_v6_arm4_fly", "arm2"))
    fly = {}
    for v, d in f2.items():
        fly[v] = {"bio_nrmse": {t: mean_ok(d["nrmse"]["bio"][t]) for t in T4},
                  "cci": {f"{nl}|{b}": float(np.mean([mean_ok(d["nrmse"][nl][t]) / mean_ok(d["nrmse"]["bio"][t]) for t in tt]))
                          for nl in nulls2 for b, tt in (("3task", T3), ("4task", T4))}}
    paired = {}
    for tag in ["", "_log"]:
        for other in ["positive", "signshuf"]:
            s, o = f2[f"fly_signed{tag}"], f2[f"fly_{other}{tag}"]
            res = {}
            for t in T4:
                a = np.array([x for x in s["nrmse"]["bio"][t]], float)
                b = np.array([x for x in o["nrmse"]["bio"][t]], float)
                res[t] = {"signed_mean": float(a.mean()), f"{other}_mean": float(b.mean()),
                          "signed_better_frac": float(np.mean(a < b)),
                          "wilcoxon_p": float(wilcoxon(a, b).pvalue)}
            paired[f"signed{tag}_vs_{other}{tag}"] = res
    f1 = load(os.path.join(ROOT, "biorc_v6_arm4_fly", "arm1"))
    fly1 = {}
    for base in ["fly_signed", "fly_positive"]:
        ch = [d for n, d in f1.items() if n.startswith(base + "#")]
        fly1[base] = {c: {"MC": float(np.mean([np.nansum([x if x is not None else np.nan for x in cur][4:])
                                               for d in ch for cur in d["conditions"][c]["mc_curve"]])),
                          "SR": float(np.mean([mean_ok(v) for d in ch for v in d["conditions"][c]["seq_r2"].values()]))}
                      for c in conds1}
    R = {"arm2": fly, "paired_bio": paired, "arm1": fly1}
    with open(os.path.join(OUT, "v6_arm4_summary.json"), "w") as f:
        json.dump(R, f, indent=1, default=float)
    print("written", os.path.join(OUT, "v6_arm4_summary.json"))
    for k, v in paired.items():
        print(k, {t: round(r["signed_better_frac"], 2) for t, r in v.items()})
    for b, v in fly1.items():
        print(b, {c: round(v[c]["MC"], 2) for c in ("bio_norank", "rnd_density")})


if __name__ == "__main__":
    main()
