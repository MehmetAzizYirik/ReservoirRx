"""Damicelli-parity sweep: cross-domain CCI under Damicelli's own ESN settings.

Also a shared library: `memory_capacity_damicelli()` is imported by
run_damicelli_parity_v2, run_rewired_null_v2, run_edge_deletion_v2,
run_weight_permuted_v2 and run_nonevolved_v3.

The ESN configuration is that of Damicelli et al. (2022) / conn2res
example1_sims.py:

    * leak_rate = None, equivalent to our leak = 1.0, so no leaky integration
    * spectral radius swept (Damicelli sweeps α ∈ [0.05, 2.0] in 41 steps; a
      coarser 9-point grid here, for runtime)
    * input_gain = 0.0001, Damicelli's value, which holds the reservoir in the
      near-linear regime where memory capacity peaks
    * task: memory capacity (MC), summed across delays 1..50
    * the same 36 networks as run_damicelli_aligned.py (brain + curated + db)

The question it settles: is the brain-lowest-CCI result we reported at leak=0.3
an artifact of the leak hyperparameter, or does it survive Damicelli's setup?

Per network and spectral radius,
    CCI(net, SR) = MC(bio, SR) / MC(random_density_matched, SR)

so CCI > 1 means the bio reservoir beats a size- and density-matched random one
at that radius. Per-domain median CCI against SR gives the comparison curves; if
brain peaks above 1 anywhere in the sweep, the earlier "brain lowest" claim does
not survive, otherwise it is confirmed under Damicelli's own hyperparameters.

Additive by design: imports primitives from run_fair_strategies and
run_damicelli_aligned without modifying them, and overwrites no existing output.
The earlier (leak, ridge) grid in ./biorc_hyperparam_sweep is left intact.

Usage:
    python run_damicelli_parity_setup.py --output_dir ./biorc_damicelli_parity
    nohup python run_damicelli_parity_setup.py > damicelli_parity.log 2>&1 &
"""
from __future__ import annotations
import os, sys, json, time, argparse
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from run_fair_strategies import load_all_networks, scale_to_target
from run_damicelli_aligned import make_random_density_matched, scale_sr
from reservoir import EchoStateNetwork, ReservoirConfig


def memory_capacity_damicelli(W: np.ndarray, max_delay: int = 50,
                              seq_length: int = 3000, sr: float = 0.9,
                              input_gain: float = 1e-4, ridge: float = 1e-6,
                              washout: int = 100, seed: int = 0) -> float:
    """Linear memory capacity under the Damicelli-parity setup: leak=None (no
    integration), small input gain, tanh activation, spectral-radius-scaled W.

    Returns total MC = sum_{k=1..max_delay} max(0, 1 - var(pred-y)/var(y)).
    """
    n = W.shape[0]
    rng = np.random.default_rng(seed)

    try:
        W_s = scale_sr(W, sr)
    except Exception:
        return float("nan")
    W_in = rng.uniform(-1, 1, (n, 1)) * input_gain
    u = rng.uniform(-1, 1, (seq_length, 1))

    s = np.zeros(n)
    states = np.zeros((seq_length, n))
    for t in range(seq_length):
        pre = W_s @ s + W_in[:, 0] * u[t, 0]
        s = np.tanh(pre)
        states[t] = s

    X = states[washout:]
    total_mc = 0.0
    for k in range(1, max_delay + 1):
        if k >= len(X):
            continue
        Xk = X[k:]
        yk = u[washout:-k, 0]
        m = min(len(Xk), len(yk))
        Xk = Xk[:m]; yk = yk[:m]
        try:
            A = Xk.T @ Xk + ridge * np.eye(Xk.shape[1])
            w = np.linalg.solve(A, Xk.T @ yk)
            pred = Xk @ w
            num = float(np.var(pred - yk))
            den = float(np.var(yk))
            mc_k = max(0.0, 1.0 - num / den) if den > 1e-12 else 0.0
        except Exception:
            mc_k = 0.0
        total_mc += mc_k
    return total_mc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--srs", type=float, nargs="+",
                   default=[0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7])
    p.add_argument("--size", type=int, default=200)
    p.add_argument("--n_repeats", type=int, default=10)
    p.add_argument("--seq_length", type=int, default=3000)
    p.add_argument("--max_delay", type=int, default=50)
    p.add_argument("--input_gain", type=float, default=1e-4)
    p.add_argument("--ridge", type=float, default=1e-6)
    p.add_argument("--washout", type=int, default=100)
    p.add_argument("--skip_databases", action="store_true")
    p.add_argument("--skip_brain", action="store_true")
    p.add_argument("--output_dir", type=str, default="./biorc_damicelli_parity")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 70)
    print("  DAMICELLI-PARITY SWEEP (leak=None, swept SR, MC task)")
    print(f"  SRs        = {args.srs}")
    print(f"  size       = {args.size}")
    print(f"  repeats    = {args.n_repeats}")
    print(f"  seq_length = {args.seq_length}  max_delay = {args.max_delay}")
    print(f"  input_gain = {args.input_gain}  ridge = {args.ridge}")
    print("=" * 70, flush=True)

    print("\n[1] Loading networks (cached)", flush=True)
    all_nets = load_all_networks(skip_databases=args.skip_databases,
                                 skip_brain=args.skip_brain, min_size=10)
    print(f"  Loaded {len(all_nets)} networks", flush=True)

    results = defaultdict(lambda: defaultdict(lambda: {"bio": [], "rand": []}))
    domain_map = {n: dom for n, (dom, _, _) in all_nets.items()}

    total = len(all_nets) * len(args.srs) * args.n_repeats * 2
    print(f"\n[2] Running {total} MC evaluations (Damicelli parity)", flush=True)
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
                n_eff = Wb.shape[0]
                density = float((Wb != 0).sum() / (n_eff * n_eff))
                Wr = make_random_density_matched(
                    n_eff, density, np.random.default_rng(seed_r + 1))

                mc_b = memory_capacity_damicelli(
                    Wb, max_delay=args.max_delay,
                    seq_length=args.seq_length, sr=sr,
                    input_gain=args.input_gain, ridge=args.ridge,
                    washout=args.washout, seed=seed_r + 2)
                mc_r = memory_capacity_damicelli(
                    Wr, max_delay=args.max_delay,
                    seq_length=args.seq_length, sr=sr,
                    input_gain=args.input_gain, ridge=args.ridge,
                    washout=args.washout, seed=seed_r + 3)

                results[name][sr]["bio"].append(mc_b)
                results[name][sr]["rand"].append(mc_r)
                count += 2
                if count % 200 == 0:
                    el = time.time() - t0
                    eta = el / (count / total) - el if count else 0
                    print(f"  [{count}/{total}] {count/total*100:.0f}%  "
                          f"ETA {eta/60:.1f}min", flush=True)
        if (idx + 1) % 5 == 0:
            print(f"  ...{idx+1}/{len(all_nets)} networks done",
                  flush=True)

    elapsed = time.time() - t0
    print(f"\n[3] Done {count} MC runs in {elapsed/60:.1f} min", flush=True)

    print("\n[4] Computing CCI = MC(bio) / MC(random_matched) per (net, SR)",
          flush=True)
    cci_by_dom_sr = defaultdict(lambda: defaultdict(list))
    cci_table = {}
    for name, by_sr in results.items():
        dom = domain_map[name]
        cci_table[name] = {"domain": dom, "cci_at_sr": {}}
        for sr, vals in by_sr.items():
            bio = np.array(vals["bio"], dtype=float)
            rnd = np.array(vals["rand"], dtype=float)
            bio_med = float(np.nanmedian(bio))
            rnd_med = float(np.nanmedian(rnd))
            if rnd_med < 1e-9:
                cci = float("nan")
            else:
                cci = bio_med / rnd_med
            cci_table[name]["cci_at_sr"][f"{sr:g}"] = {
                "bio_med": bio_med, "rand_med": rnd_med, "cci": cci,
                "bio": bio.tolist(), "rand": rnd.tolist(),
            }
            if not np.isnan(cci):
                cci_by_dom_sr[dom][sr].append(cci)

    print("\n[5] Per-domain median CCI vs SR (Damicelli parity)", flush=True)
    print(f"  {'SR':>5s} | " + " | ".join(f"{d:>12s}" for d in sorted(cci_by_dom_sr)),
          flush=True)
    print(f"  {'-'*5} | " + " | ".join("-"*12 for _ in cci_by_dom_sr), flush=True)
    summary = defaultdict(dict)
    for sr in args.srs:
        row = [f"  {sr:>5.2f}"]
        for dom in sorted(cci_by_dom_sr):
            vals = cci_by_dom_sr[dom].get(sr, [])
            if vals:
                med = float(np.median(vals))
                summary[dom][f"{sr:g}"] = {
                    "median_cci": med, "n_networks": len(vals),
                    "values": list(map(float, vals)),
                }
                row.append(f"{med:>12.3f}")
            else:
                row.append(f"{'NA':>12s}")
        print(" | ".join(row), flush=True)

    print("\n[6] Brain ranking at each SR", flush=True)
    brain_peak_sr, brain_peak_cci = None, -float("inf")
    rows = []
    for sr in args.srs:
        if "brain" not in cci_by_dom_sr or sr not in cci_by_dom_sr["brain"]:
            continue
        brain_vals = cci_by_dom_sr["brain"][sr]
        brain_med = float(np.median(brain_vals))
        other = {d: float(np.median(cci_by_dom_sr[d][sr]))
                 for d in cci_by_dom_sr if d != "brain" and sr in cci_by_dom_sr[d]}
        rank = sorted(list(other.items()) + [("brain", brain_med)],
                      key=lambda kv: -kv[1])
        brain_pos = [i for i, (d, _) in enumerate(rank) if d == "brain"][0] + 1
        rows.append({"sr": sr, "brain_cci": brain_med, "other": other,
                     "rank_among_domains": brain_pos,
                     "n_domains": len(rank)})
        if brain_med > brain_peak_cci:
            brain_peak_cci = brain_med; brain_peak_sr = sr
        loc = "HIGHEST" if brain_pos == 1 else "LOWEST" if brain_pos == len(rank) \
              else f"#{brain_pos}/{len(rank)}"
        oth_str = "  ".join(f"{d}={v:.3f}" for d, v in sorted(other.items()))
        print(f"  SR={sr:.2f}: brain={brain_med:.3f} ({loc})  {oth_str}",
              flush=True)

    print(f"\n  brain peak CCI = {brain_peak_cci:.3f} at SR = {brain_peak_sr}",
          flush=True)
    if brain_peak_cci >= 1.0:
        print(f"  → brain BEATS random at SR = {brain_peak_sr} (CCI > 1)",
              flush=True)
        print(f"  → previous 'brain LOWEST CCI' was a leak=0.3 artifact",
              flush=True)
    else:
        print(f"  → brain still does NOT beat random anywhere (CCI < 1 everywhere)",
              flush=True)
        print(f"  → previous result CONFIRMED under Damicelli setup", flush=True)

    out_path = os.path.join(args.output_dir, "damicelli_parity.json")
    with open(out_path, "w") as f:
        json.dump({
            "config": {
                "srs": args.srs, "size": args.size,
                "n_repeats": args.n_repeats,
                "seq_length": args.seq_length, "max_delay": args.max_delay,
                "input_gain": args.input_gain, "ridge": args.ridge,
                "leak": "None (≡ leak=1.0, no integration; Damicelli setup)",
                "activation": "tanh",
            },
            "per_domain_per_sr_median_cci": dict(summary),
            "brain_ranking_per_sr": rows,
            "brain_peak_cci": brain_peak_cci,
            "brain_peak_sr": brain_peak_sr,
            "per_network": cci_table,
            "elapsed_minutes": elapsed / 60.0,
        }, f, indent=2)
    print(f"\n  wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
