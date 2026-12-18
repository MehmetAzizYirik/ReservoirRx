"""Damicelli 5-condition protocol, at the target sizes used by run_size_curve.py.

Doubles as the repo's ESN harness: `run_esn`, `scale_sr`, `make_bio_homo` and
`make_random_density_matched` are imported by ~17 other run_*/analyze_* scripts,
so this module is shared infrastructure, not only an executable.

For every network (brain + curated + database) at sizes [50, 100, 200]:
  1. bio_hetero      — scaled topology, real weights
  2. bio_homo        — same topology, uniform weights, sign preserved
  3. surr_degree     — degree-preserving rewire of the scaled topology
  4. surr_weight     — scaled topology, weights shuffled
  5. random_matched  — random ESN, same size and density

run_size_curve.py evaluates a single control (density-matched random) at
[50, 100, 200]; this evaluates five controls at the same sizes. The shared
x-axis means the two sets of results compose directly.

Outputs:
  biorc_damicelli_aligned/damicelli_aligned.json
  biorc_damicelli_aligned/figures/conditions_by_size.png
  biorc_damicelli_aligned/figures/brain_focus.png
"""
from __future__ import annotations
import os, sys, json, time, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from run_fair_strategies import load_all_networks, scale_to_target
from run_damicelli import (
    make_surrogate_degree_preserving, make_surrogate_weight_shuffled,
)
from networks.biological import BioNetwork
from reservoir import EchoStateNetwork, ReservoirConfig
from tasks.benchmarks import (
    generate_narma10, generate_mackey_glass,
    generate_lorenz, generate_channel_equalization,
    compute_metrics,
)


def scale_sr(W: np.ndarray, target: float) -> np.ndarray:
    ev = np.linalg.eigvals(W)
    cur = np.max(np.abs(ev))
    if cur < 1e-10:
        return W.copy()
    return W * (target / cur)


def make_bio_homo(net: BioNetwork) -> BioNetwork:
    """Same topology, every weight set to the mean |w|, sign preserved."""
    W = net.adjacency.copy()
    mask = W != 0
    if not mask.any():
        return net
    mean_abs = float(np.abs(W[mask]).mean())
    W_homo = np.where(mask, np.sign(W) * mean_abs, 0.0)
    return BioNetwork(
        name=f"{net.name}_homo", category=net.category,
        adjacency=W_homo, node_names=net.node_names,
        description=f"homogeneous weights of {net.name}",
        source=net.source, directed=getattr(net, "directed", True),
        signed=getattr(net, "signed", True),
    )


def make_random_density_matched(n: int, density: float, rng) -> np.ndarray:
    W = rng.uniform(-1, 1, (n, n))
    mask = rng.uniform(0, 1, (n, n)) < density
    np.fill_diagonal(mask, False)
    return W * mask


def run_esn(W: np.ndarray, W_in: np.ndarray, task,
            sr: float = 0.9, leak: float = 0.3,
            ridge: float = 1e-6, washout: int = 100,
            activation: str = "tanh") -> float:
    cfg = ReservoirConfig(reservoir_size=W.shape[0], spectral_radius=sr,
                          leak_rate=leak, activation=activation,
                          ridge_alpha=ridge, seed=0, washout=washout)
    esn = EchoStateNetwork(cfg)
    try:
        esn.W_res = scale_sr(W, sr)
    except Exception:
        return float("nan")
    esn.W_in = W_in.copy()
    esn.W_bias = np.zeros(W.shape[0])
    esn.n_reservoir = W.shape[0]
    esn._is_initialized = True
    try:
        esn.fit(task.train_input, task.train_target)
        pred = esn.predict(task.test_input)
        tgt = task.test_target[washout:]
        ml = min(len(pred), len(tgt))
        return float(compute_metrics(pred[:ml], tgt[:ml])["NRMSE"])
    except Exception:
        return float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_repeats", type=int, default=50)
    parser.add_argument("--n_samples", type=int, default=3000)
    parser.add_argument("--sr", type=float, default=0.9)
    parser.add_argument("--leak", type=float, default=0.3)
    parser.add_argument("--ridge", type=float, default=1e-6)
    parser.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 200])
    parser.add_argument("--activations", type=str, nargs="+",
                        default=["tanh", "hill"],
                        help="ESN activations to evaluate; runs each separately")
    parser.add_argument("--tasks", type=str, nargs="+",
                        default=["narma10", "mackey", "lorenz", "channel"],
                        help="Subset of {narma10, mackey, lorenz, channel}")
    parser.add_argument("--skip_databases", action="store_true")
    parser.add_argument("--skip_brain", action="store_true")
    parser.add_argument("--output_dir", type=str,
                        default="./biorc_damicelli_aligned")
    args = parser.parse_args()

    SIZES, REPS, NSAMP = args.sizes, args.n_repeats, args.n_samples
    SR, LEAK = args.sr, args.leak

    fig_dir = os.path.join(args.output_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    print("=" * 70)
    print("  DAMICELLI 5-CONDITION PROTOCOL  (size-aligned with size_curve)")
    print(f"  sizes={SIZES}   repeats={REPS}   samples={NSAMP}")
    print("=" * 70)

    print("\n[1] Loading networks (brain + curated + database)")
    all_nets = load_all_networks(
        skip_databases=args.skip_databases,
        skip_brain=args.skip_brain, min_size=10)
    print(f"  Loaded {len(all_nets)} networks")

    task_factory = {
        "narma10": ("NARMA-10",     lambda: generate_narma10(NSAMP, seed=42)),
        "mackey":  ("Mackey-Glass", lambda: generate_mackey_glass(NSAMP, seed=42)),
        "lorenz":  ("Lorenz",       lambda: generate_lorenz(NSAMP, seed=42)),
        "channel": ("Channel-EQ",   lambda: generate_channel_equalization(NSAMP, seed=42)),
    }
    tasks = {}
    for key in args.tasks:
        if key not in task_factory:
            print(f"  unknown task '{key}' — skipping", flush=True)
            continue
        tname, mk = task_factory[key]
        tasks[tname] = mk()
    if not tasks:
        raise SystemExit("no valid tasks selected")
    conditions = ["bio_hetero", "bio_homo", "surr_degree",
                  "surr_weight", "random_matched"]
    activations = list(args.activations)
    print(f"  tasks={list(tasks.keys())}   activations={activations}")

    # results[act][name][size][task][cond] = [nrmse, ...]
    results = defaultdict(lambda: defaultdict(lambda: defaultdict(
        lambda: defaultdict(lambda: defaultdict(list)))))
    nets_meta = {name: dom for name, (dom, _, _) in all_nets.items()}

    total = (len(activations) * len(all_nets) * len(SIZES) * REPS *
             len(conditions) * len(tasks))
    count = 0
    t0 = time.time()

    print(f"\n[2] Running {total} experiments")
    for idx, (name, (dom, net, raw)) in enumerate(all_nets.items()):
        for size in SIZES:
            for rep in range(REPS):
                seed_r = 42 + rep * 1000 + size
                rng = np.random.default_rng(seed_r)
                try:
                    scaled = scale_to_target(net, size, rng)
                    Wb = scaled.adjacency
                except Exception as e:
                    print(f"  scale fail: {name}@{size}: {e}", flush=True)
                    continue
                n_eff = Wb.shape[0]
                density = float((Wb != 0).sum() / (n_eff * n_eff))

                # The 5 condition matrices and the input weights are built once
                # per repeat and reused across activations, so tanh and hill see
                # the identical reservoir.
                W_in = rng.uniform(-1, 1, (n_eff, 1))
                cond_W = {}
                cond_W["bio_hetero"] = Wb
                try:
                    cond_W["bio_homo"] = make_bio_homo(scaled).adjacency
                except Exception:
                    cond_W["bio_homo"] = Wb
                try:
                    cond_W["surr_degree"] = make_surrogate_degree_preserving(
                        scaled, np.random.default_rng(seed_r + 1)).adjacency
                except Exception:
                    cond_W["surr_degree"] = Wb
                try:
                    cond_W["surr_weight"] = make_surrogate_weight_shuffled(
                        scaled, np.random.default_rng(seed_r + 2)).adjacency
                except Exception:
                    cond_W["surr_weight"] = Wb
                cond_W["random_matched"] = make_random_density_matched(
                    n_eff, density, np.random.default_rng(seed_r + 3))

                for act in activations:
                    for tname, tdata in tasks.items():
                        for cond in conditions:
                            nrmse = run_esn(cond_W[cond], W_in, tdata,
                                            sr=SR, leak=LEAK,
                                            ridge=args.ridge,
                                            activation=act)
                            results[act][name][size][tname][cond].append(nrmse)
                            count += 1
                            if count % 2000 == 0:
                                el = time.time() - t0
                                eta = el / (count / total) - el if count > 0 else 0
                                print(f"  [{count}/{total}] {count/total*100:.0f}%  "
                                      f"ETA {eta/60:.1f}min", flush=True)
        if (idx + 1) % 5 == 0:
            print(f"  ...{idx+1}/{len(all_nets)} networks done", flush=True)

    elapsed = time.time() - t0
    print(f"\n[3] Done {count} runs in {elapsed/60:.1f} min")

    print("\n[4] Computing per-activation CCI (vs random_matched)")
    cci_all = {}     # cci_all[act][name][size][cond]
    dom_med_all = {} # dom_med_all[act][dom][size][cond]
    dom_iqr_all = {}

    bio_conds_eval = [c for c in conditions if c != "random_matched"]
    for act in activations:
        cci_a = defaultdict(lambda: defaultdict(dict))
        for name in results[act]:
            for size in SIZES:
                for cond in bio_conds_eval:
                    ratios = []
                    for tname in tasks:
                        b = np.nanmean(results[act][name][size][tname][cond])
                        r = np.nanmean(results[act][name][size][tname]["random_matched"])
                        if b > 0 and not np.isnan(b) and not np.isnan(r):
                            ratios.append(r / b)
                    cci_a[name][size][cond] = (
                        float(np.nanmean(ratios)) if ratios else float("nan"))
        dom_med_a = defaultdict(lambda: defaultdict(dict))
        dom_iqr_a = defaultdict(lambda: defaultdict(dict))
        for size in SIZES:
            for cond in bio_conds_eval:
                by_dom = defaultdict(list)
                for name, dom in nets_meta.items():
                    v = cci_a.get(name, {}).get(size, {}).get(cond, float("nan"))
                    if not np.isnan(v):
                        by_dom[dom].append(v)
                for dom, lst in by_dom.items():
                    dom_med_a[dom][size][cond] = float(np.median(lst))
                    dom_iqr_a[dom][size][cond] = float(
                        np.percentile(lst, 75) - np.percentile(lst, 25))
        cci_all[act] = {n: dict(cci_a[n]) for n in cci_a}
        dom_med_all[act] = {d: {s: dict(dom_med_a[d][s]) for s in dom_med_a[d]}
                             for d in dom_med_a}
        dom_iqr_all[act] = {d: {s: dict(dom_iqr_a[d][s]) for s in dom_iqr_a[d]}
                             for d in dom_iqr_a}

    print("\n[5] Domain median CCI tables")
    for act in activations:
        print(f"\n  ╞══ activation: {act} ══╡")
        for cond in bio_conds_eval:
            print(f"\n    ── condition: {cond} ──")
            print(f"    {'domain':<10}", *[f"{s:>10}" for s in SIZES])
            for dom in sorted(dom_med_all[act]):
                row = []
                for s in SIZES:
                    v = dom_med_all[act][dom].get(s, {}).get(cond, float("nan"))
                    row.append(f"{v:>9.3f}" if not np.isnan(v) else "      NaN")
                print(f"    {dom:<10}", *[f"{c:>10}" for c in row])

    out = {
        "meta": {
            "sizes": SIZES, "n_repeats": REPS, "n_samples": NSAMP,
            "sr": SR, "leak": LEAK,
            "conditions": conditions,
            "activations": activations,
            "tasks": list(tasks.keys()),
            "control": "random_matched (density-matched)",
            "note": "size-aligned with run_size_curve.py for direct comparison",
        },
        "network_domain": nets_meta,
        "cci_per_activation": cci_all,
        "domain_median_per_activation": dom_med_all,
        "domain_iqr_per_activation": dom_iqr_all,
        "raw_nrmse_per_activation": {
            act: {
                n: {s: {t: {c: results[act][n][s][t][c] for c in conditions}
                        for t in tasks} for s in SIZES}
                for n in results[act]
            } for act in activations
        },
    }
    out_path = os.path.join(args.output_dir, "damicelli_aligned.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Wrote {out_path}")

    domains_order = ["brain", "crn", "grn", "signaling", "synthetic"]
    colors = {"brain": "#E11D48", "crn": "#10B981", "grn": "#8B5CF6",
              "signaling": "#F59E0B", "synthetic": "#3B82F6"}
    bio_conds = bio_conds_eval
    # Figures show the first activation only; the JSON carries all of them.
    primary_act = activations[0]
    dom_med = dom_med_all[primary_act]
    dom_iqr = dom_iqr_all[primary_act]

    # Fig 1: per-condition × per-size × domain grid
    fig, axes = plt.subplots(1, len(bio_conds), figsize=(4.2 * len(bio_conds), 5),
                             sharey=True)
    for ax, cond in zip(axes, bio_conds):
        for dom in domains_order:
            if dom not in dom_med:
                continue
            ys = [dom_med[dom].get(s, {}).get(cond, np.nan) for s in SIZES]
            es = [dom_iqr[dom].get(s, {}).get(cond, 0) / 2 for s in SIZES]
            n_d = sum(1 for v in nets_meta.values() if v == dom)
            ax.errorbar(SIZES, ys, yerr=es, marker="o", lw=2, capsize=4,
                        color=colors.get(dom, "grey"),
                        label=f"{dom} (n={n_d})")
        ax.axhline(1.0, ls="--", color="grey", lw=1, alpha=0.6)
        ax.set_xlabel("Reservoir size")
        ax.set_xscale("log")
        ax.set_title(cond.replace("_", " "), fontsize=11, fontweight="bold")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Median CCI (vs density-matched random) ± IQR/2")
    axes[-1].legend(fontsize=8, loc="best")
    fig.suptitle("Damicelli 5-condition protocol at size_curve-aligned sizes",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    p1 = os.path.join(fig_dir, "conditions_by_size.png")
    plt.savefig(p1, dpi=140); plt.close()
    print(f"  Wrote {p1}")

    # Fig 2: brain only, all conditions on one axis.
    if "brain" in dom_med:
        fig, ax = plt.subplots(figsize=(9, 5.5))
        cond_styles = {
            "bio_hetero":  ("#10B981", "o", "-"),
            "bio_homo":    ("#F97316", "s", "--"),
            "surr_degree": ("#8B5CF6", "^", "-."),
            "surr_weight": ("#EC4899", "v", ":"),
        }
        for cond in bio_conds:
            c, m, ls = cond_styles[cond]
            ys = [dom_med["brain"].get(s, {}).get(cond, np.nan) for s in SIZES]
            es = [dom_iqr["brain"].get(s, {}).get(cond, 0) / 2 for s in SIZES]
            ax.errorbar(SIZES, ys, yerr=es, marker=m, lw=2, ls=ls,
                        color=c, capsize=4, label=cond.replace("_", " "))
        ax.axhline(1.0, ls="--", color="grey", lw=1, alpha=0.6,
                   label="random_matched baseline")
        ax.set_xlabel("Reservoir size")
        ax.set_ylabel("Brain median CCI ± IQR/2")
        ax.set_title("Brain across all 5 conditions — does any condition beat density-matched random?")
        ax.set_xscale("log")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        p2 = os.path.join(fig_dir, "brain_focus.png")
        plt.savefig(p2, dpi=140); plt.close()
        print(f"  Wrote {p2}")

    print("\n  All outputs in:", args.output_dir)
    print("=" * 70)


if __name__ == "__main__":
    main()
