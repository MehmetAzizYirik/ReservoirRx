"""Recompute the class and cycle statistics in manuscript Sections 3.6, 3.8, 4.2 and 4.3."""
import argparse
import json
from pathlib import Path

from v6_common import np
from scipy.stats import kruskal, mannwhitneyu, rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]


def holm(p_values):
    ordered = sorted(p_values, key=p_values.get)
    adjusted, maximum = {}, 0.0
    for i, key in enumerate(ordered):
        maximum = max(maximum, min(1.0, (len(ordered) - i) * p_values[key]))
        adjusted[key] = maximum
    return adjusted


def statistics(rows):
    result = {}
    for size in sorted({r["n"] for r in rows}):
        group = [r for r in rows if r["n"] == size]
        domains = sorted({r["domain"] for r in group})
        by_class = {c: [r["mc"] for r in group if r["domain"] == c] for c in domains}
        p_values = {}
        for c in domains:
            if c == "brain":
                continue
            brain, other = by_class["brain"], by_class[c]
            method = "exact" if len(brain) + len(other) < 30 else "asymptotic"
            p_values[c] = float(mannwhitneyu(brain, other, method=method).pvalue)
        x, y, density = np.asarray([[r["cyc_frac"], r["mc"], r["density"]] for r in group]).T
        xy = rankdata(np.column_stack((x, y)), axis=0)
        design = np.column_stack((np.ones(len(group)), rankdata(density)))
        class_indicators = [[r["domain"] == c for r in group] for c in domains[1:]]
        full_design = np.column_stack((design, *class_indicators))

        def partial(controls):
            residuals = xy - controls @ np.linalg.lstsq(controls, xy, rcond=None)[0]
            return float(np.corrcoef(residuals.T)[0, 1])

        keep = [r["domain"] != "grn" for r in group]
        rho, p = spearmanr(x, y)
        rho_subset, p_subset = spearmanr(x[keep], y[keep])
        result[size] = {
            "capacity_medians": {c: float(np.median(v)) for c, v in by_class.items()},
            "kruskal_wallis_p": float(kruskal(*by_class.values()).pvalue),
            "connectome_pairwise_p": p_values, "connectome_pairwise_holm_p": holm(p_values),
            "cycle_spearman_rho": float(rho), "cycle_spearman_p": float(p),
            "cycle_partial_density": partial(design),
            "cycle_partial_density_and_class": partial(full_design),
            "cycle_spearman_without_grn": {"rho": float(rho_subset), "p": float(p_subset)},
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "v6_results/v6_arm10_summary.json")
    parser.add_argument("--out", type=Path, default=Path("reproduced/manuscript_statistics.json"))
    args = parser.parse_args()
    result = statistics(json.loads(args.input.read_text())["rows"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {args.out}")
