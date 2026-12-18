"""Pre-specified analysis of the node-removal run (see SIGNOR_KO_PLAN.md)."""
import argparse
import os, json, glob
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, default=Path(ROOT) / "v6_results/reference/signor_ko")
parser.add_argument("--out", type=Path, default=Path("reproduced/signor_ko_analysis.json"))
args = parser.parse_args()
OUT = args.source
args.out.parent.mkdir(parents=True, exist_ok=True)
TARGETS = json.load(open(os.path.join(OUT, "signor_chembl_targets.json")))["targets"]
PATHWAYS = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, "parts", "*.json")))]


def rows(arm, scaling):
    out = []
    for p in PATHWAYS:
        draws = [d for d in p["arms"][arm] if "intact" in d]
        intact = np.array([d["intact"] for d in draws])
        after = np.array([d[scaling] for d in draws])
        loss = np.median(1 - after / intact[:, None], axis=0)
        for node, value in zip(p["nodes"], loss):
            acc = node["id"].split("-")[0]
            out.append(dict(node, pathway=p["slug"], loss=float(value),
                            degree=node["in_degree"] + node["out_degree"],
                            is_protein=node["type"] == "protein",
                            is_target=node["type"] == "protein" and acc in TARGETS))
    return out


def signed_rank(values):
    v = np.asarray(values, float)
    if len(v) < 3 or not np.any(v != 0):
        return {"pathways": len(v), "median": float(np.median(v)) if len(v) else None, "p": None}
    return {"pathways": len(v), "median": float(np.median(v)), "mean": float(np.mean(v)),
            "above_zero": int((v > 0).sum()), "below_zero": int((v < 0).sum()),
            "p": float(wilcoxon(v).pvalue)}


def degree_matched(table, field="loss"):
    """Mean difference between targets and degree-matched non-targets, one value per pathway."""
    per_pathway = {}
    for name in sorted({r["pathway"] for r in table}):
        proteins = [r for r in table if r["pathway"] == name and r["is_protein"]]
        targets = [r for r in proteins if r["is_target"]]
        others = [r for r in proteins if not r["is_target"]]
        diffs = []
        for t in targets:
            pool = [o for o in others if o["degree"] == t["degree"]]
            if not pool:
                pool = [o for o in others if abs(o["degree"] - t["degree"]) <= 1]
            if pool:
                diffs.append(float(t[field]) - float(np.mean([float(o[field]) for o in pool])))
        if diffs:
            per_pathway[name] = float(np.mean(diffs))
    return per_pathway


def permutation(table, rounds=10000, seed=1):
    rng = np.random.default_rng(seed)
    strata = {}
    for r in table:
        if r["is_protein"]:
            strata.setdefault((r["pathway"], r["degree"]), []).append(r)
    usable = [(k[0], np.array([r["loss"] for r in v]), np.array([r["is_target"] for r in v]))
              for k, v in strata.items() if 0 < sum(r["is_target"] for r in v) < len(v)]
    def statistic(labels):
        by_path = {}
        for (name, loss, _), lab in zip(usable, labels):
            by_path.setdefault(name, []).append(loss[lab].mean() - loss[~lab].mean())
        return float(np.mean([np.mean(v) for v in by_path.values()]))
    observed = statistic([u[2] for u in usable])
    hits = sum(abs(statistic([rng.permutation(u[2]) for u in usable])) >= abs(observed) - 1e-12
               for _ in range(rounds))
    return {"strata": len(usable), "pathways": len({u[0] for u in usable}),
            "observed": observed, "p": (hits + 1) / (rounds + 1)}


main = rows("random", "fixed")
proteins = [r for r in main if r["is_protein"]]
targets = [r for r in proteins if r["is_target"]]
others = [r for r in proteins if not r["is_target"]]
result = {}
result["counts"] = {"pathways": len(PATHWAYS), "nodes": len(main), "protein_nodes": len(proteins),
                    "target_nodes": len(targets), "unique_targets": len({r["id"].split("-")[0] for r in targets}),
                    "pathways_with_a_target": len({r["pathway"] for r in targets})}
result["descriptive"] = {
    "target_median_loss": float(np.median([r["loss"] for r in targets])),
    "other_median_loss": float(np.median([r["loss"] for r in others])),
    "target_median_degree": float(np.median([r["degree"] for r in targets])),
    "other_median_degree": float(np.median([r["degree"] for r in others])),
    "target_share_on_cycle": float(np.mean([r["on_cycle"] for r in targets])),
    "other_share_on_cycle": float(np.mean([r["on_cycle"] for r in others]))}
result["primary_degree_matched"] = signed_rank(list(degree_matched(main).values()))
result["secondary_permutation"] = permutation(main)

cycle_diff = []
for name in sorted({r["pathway"] for r in main}):
    on = [r["loss"] for r in main if r["pathway"] == name and r["on_cycle"]]
    off = [r["loss"] for r in main if r["pathway"] == name and not r["on_cycle"]]
    if on and off:
        cycle_diff.append(np.mean(on) - np.mean(off))
result["secondary_cycle_vs_noncycle"] = signed_rank(cycle_diff)
result["secondary_cycle_medians"] = {
    "on_cycle": float(np.median([r["loss"] for r in main if r["on_cycle"]])),
    "off_cycle": float(np.median([r["loss"] for r in main if not r["on_cycle"]])),
    "n_on": int(sum(r["on_cycle"] for r in main)), "n_off": int(sum(not r["on_cycle"] for r in main))}
for r in main:
    r["cycle_flag"] = float(r["on_cycle"])
result["secondary_are_targets_on_cycles"] = signed_rank(list(degree_matched(main, "cycle_flag").values()))
result["secondary_other_arms"] = {f"{a}/{s}": signed_rank(list(degree_matched(rows(a, s)).values()))
                                  for a, s in (("signor", "fixed"), ("random", "rescaled"), ("signor", "rescaled"))}
ranked = sorted(main, key=lambda r: -r["loss"])[:12]
result["largest_losses"] = [{k: r[k] for k in ("pathway", "name", "type", "degree", "on_cycle", "is_target", "loss")}
                            for r in ranked]
json.dump(result, args.out.open("w"), indent=1)
print(json.dumps(result, indent=1)[:4200])
