"""Data-based checks of two choices: the nonlinear setting and the number of draws."""
import os, sys, json, glob
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6_common import np, scale_to_sr, ROOT

SRS = [0.7, 0.8, 0.9, 0.95, 0.99]; LEAKS = [0.1, 0.3, 0.5, 0.7, 1.0]; N = 64; DENS = 0.1; DRAWS = 10
TD = None


def cell(a):
    from run_damicelli_aligned import run_esn
    sr, leak = a; out = {}
    for t, td in TD.items():
        v = []
        for d in range(DRAWS):
            rng = np.random.default_rng(9000 + d)
            W = np.where(rng.random((N, N)) < DENS, rng.uniform(-1, 1, (N, N)), 0.0)
            wi = rng.uniform(-1, 1, (N, td.train_input.shape[1]))
            v.append(run_esn(W, wi, td, sr=sr, leak=leak, ridge=1e-6, washout=100))
        out[t] = float(np.nanmedian(v))
    return sr, leak, out


def boot(x, y, rng, B=500):
    x, y = np.array(x), np.array(y); r = []
    for _ in range(B):
        r.append(np.median(rng.choice(x, len(x))) / np.median(rng.choice(y, len(y))))
    return np.percentile(r, [2.5, 97.5])


if __name__ == "__main__":
    from tasks.benchmarks import (generate_narma10, generate_mackey_glass, generate_lorenz, generate_channel_equalization)
    TD = {"NARMA-10": generate_narma10(3000, seed=42), "Mackey-Glass": generate_mackey_glass(3000, seed=42),
          "Lorenz": generate_lorenz(3000, seed=42), "Channel-EQ": generate_channel_equalization(3000, seed=42)}
    with Pool(5) as p:
        R = p.map(cell, [(s, l) for s in SRS for l in LEAKS])
    tasks = list(TD); best = {t: min(r[2][t] for r in R) for t in tasks}
    grid = [{"sr": s, "leak": l, "rel_to_best": float(np.mean([o[t] / best[t] for t in tasks])), **o} for s, l, o in R]
    grid.sort(key=lambda g: g["rel_to_best"])
    out = {"grid": grid, "chosen_rank": [i + 1 for i, g in enumerate(grid) if g["sr"] == 0.9 and g["leak"] == 0.3][0], "cells": len(grid)}
    # stability of the per-network ratio with the number of draws
    rng = np.random.default_rng(1); W = {20: [], 10: []}; files = {}
    for d in ("biorc_v6_arm8_sizecurve", "biorc_v6_arm10_v7"):
        for f in glob.glob(os.path.join(ROOT, d, "parts", "*.json")):
            files[os.path.basename(f)] = f
    # Reproduce the original order of draws from the shared bootstrap RNG.
    # Directory iteration order is not portable across filesystems.
    with open(os.path.join(ROOT, "v6", "bootstrap_order.txt")) as stream:
        order = stream.read().splitlines()
    if set(order) != set(files) or len(order) != len(files):
        raise ValueError("Unexpected input set for the bootstrap. Run Arms 8, 8 fly and 10 first. "
                         f"Missing: {sorted(set(order) - set(files))}. Extra: {sorted(set(files) - set(order))}")
    for name in order:
        f = files[name]
        P = json.load(open(f))
        for n, s in P.get("sizes", {}).items():
            C = s.get("conds")
            if not C or len(C["bio_norank"]["mc"]) < 20:
                continue
            a, b = C["bio_norank"]["mc"], C["rnd_density"]["mc"]; med = np.median(a) / np.median(b)
            lo, hi = boot(a, b, rng); W[20].append((hi - lo) / 2 / abs(med))
            lo, hi = boot(a[:10], b[:10], rng); W[10].append((hi - lo) / 2 / abs(med))
    out["draws"] = {str(k): {"cases": len(v), "median_rel_halfwidth": float(np.median(v))} for k, v in W.items()}
    json.dump(out, open(os.path.join(ROOT, "biorc_v6_analysis", "v6_param_checks.json"), "w"), indent=1)
    print("[params] DONE", flush=True)
