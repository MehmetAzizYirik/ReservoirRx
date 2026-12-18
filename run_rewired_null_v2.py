"""Rewired-null comparison (V2) — the alternative null model, following the
Damicelli precedent.

The density-matched ER control is replaced by a degree-preserving rewired
control: each repeat rewires the bio adjacency by edge swaps that hold every
node's in- and out-degree fixed, randomising only which nodes are connected.
This is the rewired null of Damicelli (2022), example1_sims.py, where
`Conn.randomize` calls `randmio_dir_connected`.

The point is null-robustness. If the connectome still ranks last against this
stricter null, the brain-lowest claim does not depend on the null; if the
ranking moves between the rewired and density-matched nulls, the paper has to
report both.

Same 36 networks × 4 SRs × 10 repeats as the Damicelli-parity V2 sweep; task =
Damicelli-parity MC. Writes biorc_rewired_null_v2/rewired_null.json.

Usage:
    nohup python run_rewired_null_v2.py > rewired_null_v2.log 2>&1 &
"""
from __future__ import annotations
import os, sys, json, time, argparse
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from run_fair_strategies import load_all_networks, scale_to_target
from run_damicelli_aligned import scale_sr
from run_damicelli_parity_setup import memory_capacity_damicelli
from brain_loader_fixed import load_brain_nets_corrected


def degree_preserving_rewire(W: np.ndarray, n_swaps: int = 10,
                             rng: np.random.Generator = None) -> np.ndarray:
    """Degree-preserving rewiring by edge swaps. Each swap takes two edges
    (a,b) and (c,d) and rewires them to (a,d) and (c,b), which leaves the in-
    and out-degree of all four nodes unchanged. A swap is skipped if it would
    create a self-loop or a duplicate edge.

    n_swaps is the number of swap attempts per edge, so the total number of
    attempts is n_swaps * n_edges."""
    if rng is None:
        rng = np.random.default_rng()
    W = W.copy()
    rows, cols = np.nonzero(W)
    n_edges = len(rows)
    if n_edges < 2:
        return W
    n_attempts = max(1, n_swaps * n_edges)
    edges = list(zip(rows.tolist(), cols.tolist()))
    edge_set = set(edges)

    for _ in range(n_attempts):
        if len(edges) < 2:
            break
        i, j = rng.integers(0, len(edges), 2)
        if i == j:
            continue
        a, b = edges[i]
        c, d = edges[j]
        # a==d or c==b would give a self-loop; an existing (a,d) or (c,b)
        # would collapse two edges into one and change the degrees.
        if a == d or c == b:
            continue
        if (a, d) in edge_set or (c, b) in edge_set:
            continue
        # (a,b) + (c,d) -> (a,d) + (c,b), carrying the weights across
        w1 = W[a, b]; w2 = W[c, d]
        W[a, b] = 0; W[c, d] = 0
        W[a, d] = w1; W[c, b] = w2
        edge_set.discard((a, b)); edge_set.discard((c, d))
        edge_set.add((a, d)); edge_set.add((c, b))
        edges[i] = (a, d); edges[j] = (c, b)
    return W


def load_all_networks_v2(skip_databases=False, target_size=200, seed=42):
    nets = load_all_networks(seed=seed, skip_databases=skip_databases,
                             skip_brain=True, min_size=10)
    brain_nets = load_brain_nets_corrected(target_size=target_size,
                                           seed=seed, verbose=False)
    for name, bio in brain_nets.items():
        nets[name] = ('brain', bio, bio)
    return nets


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--srs", type=float, nargs="+",
                   default=[0.5, 0.9, 1.1, 1.3])
    p.add_argument("--size", type=int, default=200)
    p.add_argument("--n_repeats", type=int, default=10)
    p.add_argument("--seq_length", type=int, default=3000)
    p.add_argument("--max_delay", type=int, default=50)
    p.add_argument("--input_gain", type=float, default=1e-4)
    p.add_argument("--ridge", type=float, default=1e-6)
    p.add_argument("--washout", type=int, default=100)
    p.add_argument("--n_swaps", type=int, default=10)
    p.add_argument("--skip_databases", action="store_true")
    p.add_argument("--output_dir", type=str,
                   default="./biorc_rewired_null_v2")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 70)
    print("  REWIRED-NULL COMPARISON (Damicelli-style degree-preserving)")
    print(f"  SRs        = {args.srs}")
    print(f"  size       = {args.size}  repeats = {args.n_repeats}")
    print(f"  n_swaps    = {args.n_swaps} attempts per edge")
    print(f"  task       = MemoryCapacity (Damicelli-parity)")
    print("=" * 70, flush=True)

    print("\n[1] Loading networks", flush=True)
    all_nets = load_all_networks_v2(skip_databases=args.skip_databases,
                                    target_size=args.size, seed=42)
    domain_map = {n: dom for n, (dom, _, _) in all_nets.items()}

    results = defaultdict(lambda: defaultdict(
        lambda: {"bio": [], "rewired": []}))
    total = len(all_nets) * len(args.srs) * args.n_repeats * 2
    print(f"\n[2] Running {total} MC evaluations", flush=True)
    count = 0
    t0 = time.time()

    for idx, (name, (dom, net, raw)) in enumerate(all_nets.items()):
        for sr in args.srs:
            for rep in range(args.n_repeats):
                seed_r = 42 + rep * 1000 + int(sr * 1000)
                rng = np.random.default_rng(seed_r)
                try:
                    scaled = scale_to_target(net, args.size, rng)
                    Wb = scaled.adjacency
                except Exception as e:
                    print(f"  scale fail {name}@sr={sr}: {e}", flush=True)
                    continue
                Wn = degree_preserving_rewire(
                    Wb, n_swaps=args.n_swaps,
                    rng=np.random.default_rng(seed_r + 1))

                mc_b = memory_capacity_damicelli(
                    Wb, max_delay=args.max_delay,
                    seq_length=args.seq_length, sr=sr,
                    input_gain=args.input_gain, ridge=args.ridge,
                    washout=args.washout, seed=seed_r + 2)
                mc_n = memory_capacity_damicelli(
                    Wn, max_delay=args.max_delay,
                    seq_length=args.seq_length, sr=sr,
                    input_gain=args.input_gain, ridge=args.ridge,
                    washout=args.washout, seed=seed_r + 3)

                results[name][sr]["bio"].append(mc_b)
                results[name][sr]["rewired"].append(mc_n)
                count += 2
                if count % 200 == 0:
                    el = time.time() - t0
                    eta = el / (count / total) - el if count else 0
                    print(f"  [{count}/{total}] {count/total*100:.0f}%  "
                          f"ETA {eta/60:.1f}min", flush=True)
        if (idx + 1) % 5 == 0:
            print(f"  ...{idx+1}/{len(all_nets)} networks done", flush=True)

    elapsed = time.time() - t0
    print(f"\n[3] Done {count} MC runs in {elapsed/60:.1f} min", flush=True)

    print("\n[4] CCI_rewired = MC(bio) / MC(rewired) per (net, SR)",
          flush=True)
    cci_table = {}
    by_dom = defaultdict(lambda: defaultdict(list))
    for name, by_sr in results.items():
        dom = domain_map[name]
        cci_table[name] = {"domain": dom, "cci_at_sr": {}}
        for sr, vals in by_sr.items():
            bio_med = float(np.nanmedian(vals["bio"]))
            rew_med = float(np.nanmedian(vals["rewired"]))
            cci = bio_med / rew_med if rew_med > 1e-9 else float("nan")
            cci_table[name]["cci_at_sr"][f"{sr:g}"] = {
                "bio_med": bio_med, "rewired_med": rew_med, "cci": cci,
                "bio": vals["bio"], "rewired": vals["rewired"],
            }
            if not np.isnan(cci):
                by_dom[dom][sr].append(cci)

    print("\n[5] Per-domain median CCI_rewired vs SR", flush=True)
    print(f"  {'SR':>5s} | " + " | ".join(
        f"{d:>10s}" for d in sorted(by_dom)), flush=True)
    summary = defaultdict(dict)
    for sr in args.srs:
        row = [f"  {sr:>5.2f}"]
        for dom in sorted(by_dom):
            vals = by_dom[dom].get(sr, [])
            if vals:
                med = float(np.median(vals))
                summary[dom][f"{sr:g}"] = {
                    "median_cci": med, "n_networks": len(vals),
                    "values": list(map(float, vals)),
                }
                row.append(f"{med:>10.3f}")
            else:
                row.append(f"{'NA':>10s}")
        print(" | ".join(row), flush=True)

    out_path = os.path.join(args.output_dir, "rewired_null.json")
    with open(out_path, "w") as f:
        json.dump({
            "config": {
                "null_model": ("degree-preserving rewiring via edge swaps "
                               f"(n_swaps={args.n_swaps} per edge)"),
                "srs": args.srs, "size": args.size,
                "n_repeats": args.n_repeats,
                "task": "MemoryCapacity (Damicelli-parity)",
                "leak": "None (≡ leak=1.0)",
                "input_gain": args.input_gain, "ridge": args.ridge,
                "cci_formula": "MC(bio) / MC(rewired)",
                "brain_loader": "brain_loader_fixed (corrected human)",
            },
            "per_domain_per_sr_median_cci": dict(summary),
            "per_network": cci_table,
            "elapsed_minutes": elapsed / 60.0,
        }, f, indent=2)
    print(f"\n  wrote {out_path}", flush=True)
    print("\n[DONE] Rewired-null comparison complete.", flush=True)


if __name__ == "__main__":
    main()
