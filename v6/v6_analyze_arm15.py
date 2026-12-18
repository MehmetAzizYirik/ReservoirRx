"""Summary of arm 15 (control runs of the pre-submission review). Medians throughout.
Checks first that every part reproduces the stored outputs it repeats, then writes summary.json.
    python v6_analyze_arm15.py
"""
import os, json, glob
import numpy as np
from scipy.stats import wilcoxon, kruskal, mannwhitneyu, spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); D = os.path.join(ROOT, "biorc_v6_arm15_review_checks")
CL = ["brain", "crn", "signaling", "grn"]
load = lambda part: {os.path.basename(p)[:-5]: json.load(open(p)) for p in sorted(glob.glob(os.path.join(D, "parts", part, "*.json")))}
old = lambda d, n: json.load(open(os.path.join(ROOT, d, "parts", n + ".json")))
med = lambda x: float(np.median(x)) if len(x) else None
def wil(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(wilcoxon(x).pvalue) if len(x) > 5 and np.any(x != 0) else None
S = {}

# ---------------------------------------------------------------- A: inhibition
A = load("A"); dev = 0.0; rows = []
for nm, a in A.items():
    o = old("biorc_v6_arm11_ei_v7", nm)
    for n, recs in a["sizes"].items():
        ok = [r for r in recs if not r.get("nilpotent")]
        for i, r in enumerate(recs):          # arm 11 stored one value per subgraph that could be drawn
            if r.get("nilpotent"): continue
            for f in ("0.0", "0.25", "0.5"):
                dev = max(dev, abs(r[f]["own_b1"]["mc"] - o["sizes"][n]["damicelli_mc"][f][i]))
        if not ok or a["domain"] not in CL: continue
        g = lambda f, k, key="mc": med([r[f][k][key] for r in ok])
        conv = lambda f, k: [r[f][k]["conv"] for r in ok]
        rows.append({"name": nm, "domain": a["domain"], "n": int(n),
                     "rho0": med([r["rho"]["0.0"] for r in ok]), "rho5": med([r["rho"]["0.5"] for r in ok]),
                     "paper": (g("0.0", "own_b1"), g("0.5", "own_b1")),
                     "scale_of_all_positive": (g("0.0", "own_b1"), g("0.5", "c0_b1")),
                     "scale_of_half_negative": (g("0.0", "c5_b1"), g("0.5", "own_b1")),
                     "bias0": (g("0.0", "own_b0"), g("0.5", "own_b0")),
                     "bias0_scale_of_all_positive": (g("0.0", "own_b0"), g("0.5", "c0_b0")),
                     "sat": {"b1_f0": g("0.0", "own_b1", "sat"), "b1_f5": g("0.5", "own_b1", "sat"), "b0_f0": g("0.0", "own_b0", "sat"), "b0_f5": g("0.5", "own_b0", "sat")},
                     "mean_abs": {"b1_f0": g("0.0", "own_b1", "mean_abs"), "b1_f5": g("0.5", "own_b1", "mean_abs")},
                     "not_converged": {k: int(sum(c is None for c in conv(f, kk))) for k, (f, kk) in
                                       {"b1_f0": ("0.0", "own_b1"), "b1_f5": ("0.5", "own_b1"), "b0_f0": ("0.0", "own_b0"), "b0_f5": ("0.5", "own_b0"),
                                        "c5_b1_f0": ("0.0", "c5_b1"), "c0_b1_f5": ("0.5", "c0_b1")}.items()},
                     "instances": len(ok)})
CMP = ["paper", "scale_of_all_positive", "scale_of_half_negative", "bias0", "bias0_scale_of_all_positive"]
sa = {"max_abs_deviation_from_arm11": dev, "cases": len(rows), "networks": len({r["name"] for r in rows}), "comparisons": {}}
for k in CMP:
    lr = np.array([np.log(r[k][1] / r[k][0]) for r in rows])
    by_net = {}
    for r, v in zip(rows, lr): by_net.setdefault(r["name"], []).append(v)
    net = np.array([np.mean(v) for v in by_net.values()])
    sa["comparisons"][k] = {"improved_cases": int((lr > 0).sum()), "cases": len(lr), "improved_networks": int((net > 0).sum()), "networks": len(net),
                            "wilcoxon_p_networks": wil(net), "median_gain": float(np.exp(np.median(lr))),
                            "by_class": {c: {"n": int(sum(r["domain"] == c for r in rows)),
                                             "median_all_positive": med([r[k][0] for r in rows if r["domain"] == c]),
                                             "median_half_negative": med([r[k][1] for r in rows if r["domain"] == c]),
                                             "median_gain": float(np.exp(np.median([np.log(r[k][1] / r[k][0]) for r in rows if r["domain"] == c]))),
                                             "improved": int(sum(r[k][1] > r[k][0] for r in rows if r["domain"] == c))} for c in CL}}
sa["raw_radius"] = {c: {"all_positive": med([r["rho0"] for r in rows if r["domain"] == c]), "half_negative": med([r["rho5"] for r in rows if r["domain"] == c])} for c in CL}
sa["share_of_states_above_0.95"] = {k: med([r["sat"][k] for r in rows]) for k in ("b1_f0", "b1_f5", "b0_f0", "b0_f5")}
sa["mean_abs_state"] = {k: med([r["mean_abs"][k] for r in rows]) for k in ("b1_f0", "b1_f5")}
tot = sum(r["instances"] for r in rows)
sa["not_converged_in_3000_steps"] = {k: [int(sum(r["not_converged"][k] for r in rows)), tot] for k in rows[0]["not_converged"]}
S["A_inhibition"] = sa

# ---------------------------------------------------------------- B: delays and rejected subgraphs
B = load("B"); dev = 0.0; rows = []
for nm, b in B.items():
    o = old("biorc_v6_arm10_v7", nm)
    for n, v in b["sizes"].items():
        C_ = v["conds"]
        for c in C_:
            for x, y in zip(C_[c]["mc"], o["sizes"][n]["conds"][c]["mc"]): dev = max(dev, abs(x - y))
        if not C_["rnd_density"]["mc"] or b["domain"] not in CL: continue
        tot_ = lambda c: np.array(C_[c]["mc"]) + np.array(C_[c]["mc14"])
        rows.append({"name": nm, "domain": b["domain"], "n": int(n),
                     "r5": float(np.median(C_["bio_norank"]["mc"]) / np.median(C_["rnd_density"]["mc"])),
                     "r1": float(np.median(tot_("bio_norank")) / np.median(tot_("rnd_density"))),
                     "bio5": med(C_["bio_norank"]["mc"]), "rnd5": med(C_["rnd_density"]["mc"]),
                     "bio14": med(C_["bio_norank"]["mc14"]), "rnd14": med(C_["rnd_density"]["mc14"]),
                     "acyclic": v["rejected_acyclic"], "small": v["rejected_too_small"], "fail": v["n_fail"], "accepted": len(C_["bio_norank"]["mc"]),
                     "ref_redraws": v["random_reference_redraws"]})
sb = {"max_abs_deviation_from_arm10": dev, "by_size": {}}
for n in (16, 32, 64, 128):
    R = [r for r in rows if r["n"] == n]; o = {"networks": len(R)}
    for key, lab in (("r5", "delays_5_to_100"), ("r1", "delays_1_to_100")):
        g = {c: [r[key] for r in R if r["domain"] == c] for c in CL}; multi = {c: v for c, v in g.items() if len(v) >= 2}
        o[lab] = {"median": {c: med(v) for c, v in g.items()}, "kruskal_p": float(kruskal(*multi.values()).pvalue),
                  "brain_vs": {c: float(mannwhitneyu(g["brain"], g[c], method="exact" if len(g["brain"]) + len(g[c]) < 30 else "asymptotic").pvalue) for c in multi if c != "brain"}}
    o["absolute"] = {c: {k: med([r[k] for r in R if r["domain"] == c]) for k in ("bio5", "rnd5", "bio14", "rnd14")} for c in CL}
    o["rejected_acyclic"] = {c: {"draws_rejected": int(sum(r["acyclic"] for r in R if r["domain"] == c)), "draws_accepted": int(sum(r["accepted"] for r in R if r["domain"] == c)),
                                 "networks_with_rejections": int(sum(r["acyclic"] > 0 for r in R if r["domain"] == c)), "networks": int(sum(r["domain"] == c for r in R)),
                                 "failed_draws": int(sum(r["fail"] for r in R if r["domain"] == c))} for c in CL}
    sb["by_size"][str(n)] = o
S["B_delays"] = sb

# ---------------------------------------------------------------- C: node removal
Cc = load("C"); dev = 0.0; lz, ld, on, path = [], [], [], []
for nm, c in Cc.items():
    o = old("biorc_signor_ko", nm); dr = [r for r in c["draws"] if "zeroed" in r]
    for r in dr:
        s = o["arms"]["random"][r["draw"]]
        dev = max(dev, abs(r["intact"] - s["intact"]), max(abs(x - y) for x, y in zip(r["zeroed"], s["fixed"])))
    it = np.array([r["intact"] for r in dr])[:, None]
    lz += list(np.median(1 - np.array([r["zeroed"] for r in dr]) / it, axis=0)); ld += list(np.median(1 - np.array([r["deleted"] for r in dr]) / it, axis=0))
    on += [x["on_cycle"] for x in o["nodes"]]; path += [nm] * c["n"]
lz, ld, on, path = np.array(lz), np.array(ld), np.array(on, bool), np.array(path)
def per_path(l):
    d = [l[(path == p) & on].mean() - l[(path == p) & ~on].mean() for p in sorted(set(path)) if ((path == p) & on).any() and ((path == p) & ~on).any()]
    return {"pathways": len(d), "positive": int(sum(x > 0 for x in d)), "wilcoxon_p": wil(d)}
S["C_node_removal"] = {"max_abs_deviation_from_stored": dev, "nodes": int(len(lz)), "on_cycle": int(on.sum()),
                       "links_zeroed": {"median_loss_on_cycle": med(lz[on]), "median_loss_off_cycle": med(lz[~on]), **per_path(lz)},
                       "node_deleted": {"median_loss_on_cycle": med(ld[on]), "median_loss_off_cycle": med(ld[~on]), **per_path(ld)},
                       "spearman_between_the_two": float(spearmanr(lz, ld)[0]), "pearson": float(np.corrcoef(lz, ld)[0, 1]),
                       "median_abs_difference": med(np.abs(lz - ld)), "max_abs_difference": float(np.abs(lz - ld).max())}

# ---------------------------------------------------------------- D: direction redrawing and fixed degrees
Dd = load("D"); same = True; tops = []; rows = []
for nm, d in Dd.items():
    o = old("biorc_v6_arm12_causal_v7", nm)
    for n, v in d["sizes"].items():
        same &= all(x["cyc_frac"] == y["cyc_frac"] and x["links"] == y["links"] and x["inst"] == y["inst"] and x["q"] == y["q"] for x, y in zip(v["topologies"], o["sizes"][n])) \
                and len(v["topologies"]) == len(o["sizes"][n])
        if d["domain"] not in CL: continue
        L0 = {t["inst"]: t["links"] for t in v["topologies"] if t["q"] == "orig"}
        for t in v["topologies"]: tops.append({**t, "domain": d["domain"], "link_share": t["links"] / L0[t["inst"]]})
        sw = v["swaps"]
        if sw:
            m = lambda mode, key: med([r["ver"][mode][key] for r in sw])
            rows.append({"name": nm, "domain": d["domain"], "n": int(n), "bound": med([r["cyc_bound"] for r in sw]),
                         "degrees_kept": all(r["ver"][k]["degrees_kept"] for r in sw for k in r["ver"]),
                         **{f"cyc_{k}": m(k, "cyc_frac") for k in ("orig", "rand", "ff", "min", "max")},
                         **{f"mc_{k}": med([r["ver"][k]["mc"] / r["ref_mc"] for r in sw]) for k in ("orig", "rand", "ff", "min", "max")}})
sd = {"topologies_identical_to_arm12": bool(same), "by_q": {}}
for q in ["orig", 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]:
    T = [t for t in tops if t["q"] == q]
    sd["by_q"][str(q)] = {c: {k: med([t[k] for t in T if t["domain"] == c]) for k in ("cyc_frac", "sd_in", "sd_out", "zero_in", "zero_out", "reciprocity", "rho", "link_share")} for c in CL}
fx = {"cases": len(rows), "degrees_kept_everywhere": all(r["degrees_kept"] for r in rows),
      "by_class": {c: {k: med([r[k] for r in rows if r["domain"] == c]) for k in ("bound", "cyc_orig", "cyc_rand", "cyc_ff", "cyc_min", "cyc_max", "mc_orig", "mc_rand", "mc_ff", "mc_min", "mc_max")} | {"n": int(sum(r["domain"] == c for r in rows))} for c in CL}}
for a_, b_ in (("ff", "orig"), ("ff", "rand"), ("min", "orig"), ("max", "orig"), ("rand", "orig")):
    dc = np.array([r[f"cyc_{a_}"] - r[f"cyc_{b_}"] for r in rows]); dm = np.array([np.log(r[f"mc_{a_}"] / r[f"mc_{b_}"]) for r in rows])
    mv = np.abs(dc) >= 0.1; sgn = np.sign(dc[mv]) * dm[mv]
    fx[f"{a_}_vs_{b_}"] = {"cases_where_cycle_share_moved_by_0.1": int(mv.sum()), "memory_moved_the_same_way": int((sgn > 0).sum()),
                            "wilcoxon_p": wil(sgn), "median_cycle_change": med(dc[mv]) if mv.any() else None,
                            "median_memory_ratio": float(np.exp(np.median(dm[mv]))) if mv.any() else None,
                            "spearman_all_cases": [float(x) for x in spearmanr(dc, dm)] if np.any(dc != 0) else None,
                            "median_memory_ratio_all_cases": float(np.exp(np.median(dm)))}
sd["fixed_degrees"] = fx; S["D_direction"] = sd
json.dump(S, open(os.path.join(D, "summary.json"), "w"), indent=1)
print(json.dumps(S, indent=1))
