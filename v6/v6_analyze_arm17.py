"""Summary of arm 17: the direction-redrawing test under six settings."""
import os, sys, json, glob
import numpy as np
from scipy.stats import spearmanr, wilcoxon
from collections import defaultdict
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "biorc_v6_arm17_feedback_settings")
QS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
P = sorted(glob.glob(os.path.join(OUT, "parts", "*.json")))
keys = ["0.99_1", "0.99_0", "0.95_1", "0.95_0", "0.9_1", "0.9_0"]; summ = {}
for key in keys:
    up, rho, px, py = [], [], [], []; by = defaultdict(list); nets = set()
    for p in P:
        d = json.load(open(p))
        for s, pts in d["sizes"].items():
            med = {}
            for q in QS:
                sel = [x for x in pts if x["q"] == q]
                if sel: med[q] = (np.median([x["cyc_frac"] for x in sel]), np.median([x["mc"][key] / x["ref"][key] for x in sel]))
            if len(med) < len(QS): continue
            cyc = np.array([med[q][0] for q in QS]); r = np.array([med[q][1] for q in QS])
            up.append(r[-1] - r[0]); rho.append(spearmanr(QS, r)[0]); by[d["domain"]].append(r); nets.add(d["name"])
            if np.ptp(cyc) > 0.05:
                px += list(cyc - cyc.mean()); py += list(np.log(r) - np.log(r).mean())
    up = np.array(up); rr = spearmanr(px, py)
    summ[key] = {"cases": len(up), "networks": len(nets), "n_ratio_up": int((up > 0).sum()), "wilcoxon_p": float(wilcoxon(up).pvalue),
                 "median_rho_q": float(np.median(rho)), "n_rho_pos": int((np.array(rho) > 0).sum()),
                 "pooled_cyc_vs_logratio": {"rho": float(rr[0]), "p": float(rr[1]), "n": len(px)},
                 "by_domain": {dom: {"n": len(L), "ratio_q0.01": float(np.median([x[0] for x in L])),
                                     "ratio_q0.5": float(np.median([x[-1] for x in L]))} for dom, L in sorted(by.items())}}
    v = summ[key]
    print(f"{key:7s} up {v['n_ratio_up']}/{v['cases']}  P {v['wilcoxon_p']:.1e}  rho_q {v['median_rho_q']:.2f}  pooled rho {rr[0]:.2f}  "
          + "  ".join(f"{dom} {x['ratio_q0.01']:.2f}->{x['ratio_q0.5']:.2f}" for dom, x in v["by_domain"].items()))
json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
