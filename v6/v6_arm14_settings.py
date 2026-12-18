"""v6 ARM 14 - does the inhibition result depend on the nonlinear setting? Arm 11 subgraphs and
signs, error at f = 0 and f = 0.5, repeated for settings across the grid of v6_param_checks."""
import argparse, os, sys, json
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6_common import np, stable_seed, ROOT
import v6_arm8_sizecurve as A8
from v6_v7set import load_networks_v7
from v6_arm11_ei_v7 import signed, SIZES, INST, TASKS
SET = [(0.9, 0.3), (0.7, 1.0), (0.9, 1.0), (0.99, 0.3)]
NETS = TD = None


def job(name):
    from run_damicelli_aligned import run_esn
    dom, net = NETS[name]; W0 = net.adjacency; out = []
    for n in SIZES:
        if len(W0) < n:
            continue
        E = {s: {f: {t: [] for t in TASKS} for f in (0.0, 0.5)} for s in SET}
        for inst in range(INST):
            rng = np.random.default_rng(stable_seed(name, 70_000 * n + inst))
            B = A8.random_connected_subgraph(W0, n, rng)
            if B is None:
                continue
            r_, c_ = np.nonzero(B); order = rng.permutation(len(r_))
            rng.uniform(-1, 1, B.shape); rng.uniform(-1, 1, (n, 1))
            W1 = rng.uniform(-1, 1, (n, 1)); W2 = rng.uniform(-1, 1, (n, 2))
            for f in (0.0, 0.5):
                Wm = signed(np.abs(B), f, order)
                for t, td in TD.items():
                    wi = W2 if td.train_input.shape[1] == 2 else W1
                    for s in SET:
                        E[s][f][t].append(run_esn(Wm, wi, td, sr=s[0], leak=s[1], ridge=1e-6, washout=100))
        row = {"name": name, "domain": dom, "n": n}
        for s in SET:
            rel = [np.nanmedian(E[s][0.5][t]) / np.nanmedian(E[s][0.0][t]) for t in TASKS]
            row[f"{s[0]}_{s[1]}"] = float(np.mean(rel))
        out.append(row)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    from tasks.benchmarks import (generate_narma10, generate_mackey_glass, generate_lorenz, generate_channel_equalization)
    TD = {"NARMA-10": generate_narma10(3000, seed=42), "Mackey-Glass": generate_mackey_glass(3000, seed=42),
          "Lorenz": generate_lorenz(3000, seed=42), "Channel-EQ": generate_channel_equalization(3000, seed=42)}
    NETS = {k: v for k, v in load_networks_v7(verbose=False).items() if len(v[1].adjacency) >= 16}
    with Pool(args.workers) as p:
        rows = [r for L in p.imap_unordered(job, sorted(NETS)) for r in L]
    S = {}
    for s in SET:
        k = f"{s[0]}_{s[1]}"; v = [r[k] for r in rows]
        S[k] = {"cases": len(v), "improved": int(sum(x < 1 for x in v)), "median": float(np.median(v)),
                "by_class": {c: float(np.median([r[k] for r in rows if r["domain"] == c])) for c in {r["domain"] for r in rows}}}
    json.dump({"summary": S, "rows": rows}, open(os.path.join(ROOT, "biorc_v6_analysis", "v6_arm14_settings.json"), "w"))
    print(json.dumps(S, indent=0)); print("[arm14] DONE", flush=True)
