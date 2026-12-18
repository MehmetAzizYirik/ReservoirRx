"""Summary of arm 11 (E/I titration on v7, size-matched). Medians throughout."""
import os, json, glob
import numpy as np
from scipy.stats import wilcoxon
from collections import defaultdict
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = ["NARMA-10", "Mackey-Glass", "Lorenz", "Channel-EQ"]
cases = []
for p in sorted(glob.glob(os.path.join(ROOT, "biorc_v6_arm11_ei_v7", "parts", "*.json"))):
    d = json.load(open(p))
    for s, v in d["sizes"].items():
        D = v["damicelli_mc"]; B = v["battery"]
        if not D["0.0"]:
            continue
        med = lambda x: float(np.median([y for y in x if y is not None]))
        err = {k: float(np.mean([med(B[k][t]) / med(B["0.0"][t]) for t in T])) for k in B}
        cases.append({"name": d["name"], "domain": d["domain"], "n": int(s),
                      "mc": {k: float(np.median(x)) for k, x in D.items()}, "err": err})
summ = {"cases": len(cases)}
mc_up = np.array([c["mc"]["0.5"] - c["mc"]["0.0"] for c in cases])
er = np.array([c["err"]["0.5"] for c in cases])
summ["mc_improved"] = int((mc_up > 0).sum()); summ["mc_wilcoxon_p"] = float(wilcoxon(mc_up).pvalue)
summ["battery_improved"] = int((er < 1).sum()); summ["battery_wilcoxon_p"] = float(wilcoxon(er - 1).pvalue)
by = defaultdict(list)
for c in cases:
    by[c["domain"]].append(c)
summ["by_domain"] = {dom: {"cases": len(L),
                           "mc_median": {k: float(np.median([c["mc"][k] for c in L])) for k in ["0.0", "0.25", "0.5"]},
                           "err_median": {k: float(np.median([c["err"][k] for c in L])) for k in ["0.25", "0.5", "native"]},
                           "mc_improved": int(sum(c["mc"]["0.5"] > c["mc"]["0.0"] for c in L)),
                           "battery_improved": int(sum(c["err"]["0.5"] < 1 for c in L))} for dom, L in by.items()}
os.makedirs(os.path.join(ROOT, "biorc_v6_analysis"), exist_ok=True)  # release: ensure output dir
json.dump({"summary": summ, "cases": cases}, open(os.path.join(ROOT, "biorc_v6_analysis", "v6_arm11_summary.json"), "w"), indent=1)
print({k: v for k, v in summ.items() if k != "by_domain"})
for dom, v in summ["by_domain"].items():
    print(f"{dom:10s} cases {v['cases']:3d}  MC {v['mc_median']}  improved MC {v['mc_improved']}/{v['cases']}  "
          f"battery err {v['err_median']} improved {v['battery_improved']}/{v['cases']}")
