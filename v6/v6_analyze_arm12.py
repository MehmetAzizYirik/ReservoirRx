"""Summary of arm 12 (arm-9 manipulation on v7) (within-network recurrence manipulation)."""
import os, json, glob
import numpy as np
from scipy.stats import spearmanr, wilcoxon
from collections import defaultdict
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = sorted(glob.glob(os.path.join(ROOT, "biorc_v6_arm12_causal_v7", "parts", "*.json")))
QS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
out = {}; within = []; up = []; px = []; py = []
for p in P:
    d = json.load(open(p))
    for s, pts in d["sizes"].items():
        med = {}
        for q in QS:
            sel = [x for x in pts if x["q"] == q]
            if sel:
                med[q] = (np.median([x["cyc_frac"] for x in sel]), np.median([x["mc_ratio"] for x in sel]))
        if len(med) < len(QS):
            continue
        cyc = np.array([med[q][0] for q in QS]); r = np.array([med[q][1] for q in QS])
        rho = spearmanr(QS, r)[0]; within.append(rho); up.append(r[-1] - r[0])
        if np.ptp(cyc) > 0.05:
            px += list(cyc - cyc.mean()); py += list(np.log(r) - np.log(r).mean())
        out["%s|%s" % (d["name"], s)] = {"domain": d["domain"], "cyc": cyc.round(3).tolist(),
                                         "ratio": r.round(4).tolist(), "rho_q": float(rho)}
within = np.array(within); up = np.array(up)
summ = {"cases": len(within), "n_ratio_up": int((up > 0).sum()), "wilcoxon_p": float(wilcoxon(up).pvalue),
        "median_rho_q": float(np.median(within)), "n_rho_pos": int((within > 0).sum())}
rr = spearmanr(px, py); summ["pooled_within_cyc_vs_logratio"] = {"rho": float(rr[0]), "p": float(rr[1]), "n": len(px)}
by = defaultdict(list)
for k, v in out.items():
    by[v["domain"]].append(v)
summ["by_domain"] = {dom: {"n": len(L),
                           "median_ratio_by_q": [float(np.median([x["ratio"][i] for x in L])) for i in range(len(QS))],
                           "median_cyc_by_q": [float(np.median([x["cyc"][i] for x in L])) for i in range(len(QS))]}
                     for dom, L in by.items()}
os.makedirs(os.path.join(ROOT, "biorc_v6_analysis"), exist_ok=True)  # release: ensure output dir
json.dump({"summary": summ, "cases": out}, open(os.path.join(ROOT, "biorc_v6_analysis", "v6_arm12_summary.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in summ.items() if k != "by_domain"}))
for dom, v in summ["by_domain"].items():
    print("%-9s n=%2d ratio %s cyc %s" % (dom, v["n"], [round(x, 2) for x in v["median_ratio_by_q"]], [round(x, 2) for x in v["median_cyc_by_q"]]))
