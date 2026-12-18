"""Summary of arm 16 (second set of control runs of the pre-submission review). Writes summary.json.
    python v6_analyze_arm16.py
"""
import os, json, glob
import numpy as np
from scipy.stats import wilcoxon, kruskal, mannwhitneyu

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = os.path.join(ROOT, "biorc_v6_arm16_review_checks2")
CL = ["brain", "crn", "signaling", "grn"]; TASKS = ["NARMA-10", "Mackey-Glass", "Lorenz", "Channel-EQ"]
load = lambda part: {os.path.basename(p)[:-5]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(D, "parts", part, "*.json")))}
old = lambda d, n: json.load(open(os.path.join(ROOT, d, "parts", n + ".json")))
med = lambda x: float(np.median([v for v in x if v is not None])) if any(v is not None for v in x) else float("nan")
S = {}

# ---------------------------------------------------------------- E: nonlinear tasks, scale factor
E = load("E"); dev = 0.0; rows = []
for nm, e in E.items():
    o = old("biorc_v6_arm11_ei_v7", nm)
    for n, recs in e["sizes"].items():
        for i, r in enumerate(recs):
            for t in TASKS:
                for f in ("0.0", "0.25", "0.5"):
                    a, b = r["own"][t][f], o["sizes"][n]["battery"][f][t][i]
                    if a is not None and b is not None: dev = max(dev, abs(a - b))
        full = [r for r in recs if r["scale_of_all_positive"]]
        if not full or e["domain"] not in CL: continue
        base = {t: med([r["own"][t]["0.0"] for r in full]) for t in TASKS}
        own = float(np.mean([med([r["own"][t]["0.5"] for r in full]) / base[t] for t in TASKS]))
        c0 = float(np.mean([med([r["scale_of_all_positive"][t]["0.5"] for r in full]) / base[t] for t in TASKS]))
        c5 = float(np.mean([med([r["own"][t]["0.5"] for r in full]) / med([r["scale_of_half_negative"][t]["0.0"] for r in full]) for t in TASKS]))
        rows.append({"name": nm, "domain": e["domain"], "n": int(n), "own": own, "scale_of_all_positive": c0, "scale_of_half_negative": c5,
                     "radius_of_half_negative_at_common_scale": med([0.9 * r["rho"]["0.5"] / r["rho"]["0.0"] for r in full]),
                     "radius_of_all_positive_at_common_scale": med([0.9 * r["rho"]["0.0"] / r["rho"]["0.5"] for r in full])})
se = {"max_abs_deviation_from_arm11": dev, "cases": len(rows), "networks": len({r["name"] for r in rows}), "comparisons": {}}
for k in ("own", "scale_of_all_positive", "scale_of_half_negative"):
    v = np.array([r[k] for r in rows]); ok = np.isfinite(v); by = {}
    for r in rows:
        if np.isfinite(r[k]): by.setdefault(r["name"], []).append(r[k])
    net = np.array([np.mean(x) for x in by.values()])
    se["comparisons"][k] = {"cases_with_value": int(ok.sum()), "error_lower_with_half_negative": int((v[ok] < 1).sum()), "networks": len(net), "networks_lower": int((net < 1).sum()),
                            "median_ratio": float(np.median(v[ok])), "wilcoxon_p_networks": float(wilcoxon(net - 1).pvalue),
                            "by_class": {c: {"n": int(sum(r["domain"] == c and np.isfinite(r[k]) for r in rows)), "median_ratio": float(np.median([r[k] for r in rows if r["domain"] == c and np.isfinite(r[k])])),
                                             "lower": int(sum(r[k] < 1 for r in rows if r["domain"] == c and np.isfinite(r[k])))} for c in CL}}
se["median_radius_at_common_scale"] = {c: {"half_negative_with_scale_of_all_positive": med([r["radius_of_half_negative_at_common_scale"] for r in rows if r["domain"] == c]),
                                           "all_positive_with_scale_of_half_negative": med([r["radius_of_all_positive_at_common_scale"] for r in rows if r["domain"] == c])} for c in CL}
S["E_nonlinear_tasks"] = se

# ---------------------------------------------------------------- F: fly sign shuffles
F = load("F"); dev = 0.0
for tag, o_ in (("signed", "fly_signed"), ("positive", "fly_positive"), ("shuffle_of_the_paper", "fly_signshuf")):
    o = json.load(open(os.path.join(ROOT, "biorc_v6_arm4_fly", "arm2", "parts", o_ + ".json")))
    dev = max(dev, max(abs(x - y) for t in TASKS for x, y in zip(F[tag]["nrmse"][t], o["nrmse"]["bio"][t])))
rel = lambda tag, t: float(np.mean(F[tag]["nrmse"][t]) / np.mean(F["positive"]["nrmse"][t]))
sf = {"max_abs_deviation_from_arm4": dev, "negative_share_of_links": {"signed": F["signed"]["negative_share_of_links"], "signed_per_source": F["signed_per_source"]["negative_share_of_links"],
      "source_shuffles_range": [min(F[k]["negative_share_of_links"] for k in F if k.startswith("source_shuffle")), max(F[k]["negative_share_of_links"] for k in F if k.startswith("source_shuffle"))]}, "tasks": {}}
for t in TASKS:
    ls = [rel(k, t) for k in sorted(F) if k.startswith("link_shuffle")]; ns = [rel(k, t) for k in sorted(F) if k.startswith("source_shuffle")]
    sf["tasks"][t] = {"predicted_signs": rel("signed", t), "shuffle_of_the_paper": rel("shuffle_of_the_paper", t),
                      "link_shuffles": {"n": len(ls), "mean": float(np.mean(ls)), "min": min(ls), "max": max(ls), "shuffles_with_lower_error_than_predicted": int(sum(x < rel("signed", t) for x in ls))},
                      "predicted_signs_per_source": rel("signed_per_source", t),
                      "source_shuffles": {"n": len(ns), "mean": float(np.mean(ns)), "min": min(ns), "max": max(ns), "shuffles_with_lower_error_than_predicted_per_source": int(sum(x < rel("signed_per_source", t) for x in ns)),
                                          "shuffles_with_lower_error_than_predicted": int(sum(x < rel("signed", t) for x in ns))}}
S["F_fly_signs"] = sf

# ---------------------------------------------------------------- G: class comparison under other settings
G = load("G"); dev = 0.0; sg = {}
for nm, g in G.items():
    o = old("biorc_v6_arm10_v7", nm)
    for n, v in g["sizes"].items():
        for c in v: dev = max([dev] + [abs(x - y) for x, y in zip(v[c]["0.99_1"], o["sizes"][n]["conds"][c]["mc"])])
keys = list(next(iter(G.values()))["sizes"]["16"]["bio_norank"].keys()) if G else []
for k in keys:
    sg[k] = {}
    for n in ("16", "32", "64", "128"):
        g = {c: [] for c in CL}
        for nm, d in G.items():
            if n in d["sizes"] and d["domain"] in CL and d["sizes"][n]["rnd_density"][k]:
                g[d["domain"]].append(float(np.median(d["sizes"][n]["bio_norank"][k]) / np.median(d["sizes"][n]["rnd_density"][k])))
        multi = {c: v for c, v in g.items() if len(v) >= 2}; m = {c: (float(np.median(v)) if v else None) for c, v in g.items()}
        sg[k][n] = {"median": m, "kruskal_p": float(kruskal(*multi.values()).pvalue), "grn_lowest": bool(m["grn"] == min(x for x in m.values() if x is not None)),
                    "brain_vs_grn_p": float(mannwhitneyu(g["brain"], g["grn"], method="exact" if len(g["brain"]) + len(g["grn"]) < 30 else "asymptotic").pvalue),
                    "random_reference_median_mc": float(np.median([np.median(d["sizes"][n]["rnd_density"][k]) for d in G.values() if n in d["sizes"] and d["domain"] in CL and d["sizes"][n]["rnd_density"][k]]))}
S["G_settings"] = {"max_abs_deviation_from_arm10_at_paper_setting": dev, "settings_radius_bias": sg}

# ---------------------------------------------------------------- H: pharmacy illustration
h = load("H")["pharma"]; rr = h.pop("r2_random_reservoirs")
S["H_pharmacy"] = {**{k: v for k, v in h.items() if k not in ("name", "seconds")}, "random_reservoirs": {"n": len(rr), "median": float(np.median(rr)), "min": min(rr), "max": max(rr), "above_pathway": int(sum(x > h["r2_pathway"] for x in rr))}}
json.dump(S, open(os.path.join(D, "summary.json"), "w"), indent=1)
