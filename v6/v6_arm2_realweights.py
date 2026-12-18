"""v6 ARM 2 — the published nonlinear battery, real weights, corrected nulls.

Same harness, settings and seeds as biorc_damicelli_aligned_v2 (run_esn:
tanh, spectral radius 0.9, leak 0.3, ridge 1e-6, washout 100, 3000 samples,
50 repeats, N=200), so the er_paper column reproduces the published values.

Fixes against the published run:
  * Lorenz gets a 2-column W_in (it was all-NaN: 1-column W_in, error swallowed)
  * NaNs are counted per condition and task, never silently averaged away
  * nulls whose spectral radius is ~0 are redrawn (er_guard and the new nulls)

Conditions:
  bio           scaled network, real weights
  er_paper      density-matched ER, weights U(-1,1), no self-loops — as published
  er_guard      same, redrawn while acyclic
  er_sign       er_guard mask, weights resampled from the network's own nonzero
                weights (sign- and magnitude-matched)
  er_sign_diag  as er_sign, but with the network's own number of self-loops and
                off-diagonal links
  deg           degree-preserving surrogate, weights carried (as published)
  wshuf         topology kept, weights shuffled (as published)
"""
from __future__ import annotations
import os, sys, json, time, argparse
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6_common import (np, load_networks_v6, scale_to_sr, spectral_radius,
                       SR_EPS, file_md5, ROOT)

CONDS = ["bio", "er_paper", "er_guard", "er_sign", "er_sign_diag", "deg", "wshuf"]
TASKS = ["NARMA-10", "Mackey-Glass", "Lorenz", "Channel-EQ"]
NETS = None
ARGS = None
TASKDATA = None


def acyclic(W):
    return spectral_radius(W) < SR_EPS


def er_guard(n, dens, seed):
    from run_damicelli_aligned import make_random_density_matched
    k = 0
    W = make_random_density_matched(n, dens, np.random.default_rng(seed))
    while acyclic(W) and k < 200:
        k += 1
        W = make_random_density_matched(n, dens,
                                        np.random.default_rng(seed + 7919 * k))
    return W, k


def resample_weights(mask, bw, rng):
    out = np.zeros(mask.shape)
    out[mask] = rng.choice(bw, int(mask.sum()), replace=True) if bw.size else 0
    return out


def sign_diag(B, bw, rng):
    n = len(B)
    k = 0
    while True:
        n_diag = int((np.diag(B) != 0).sum())
        n_off = int((B != 0).sum()) - n_diag
        mask = np.zeros((n, n), bool)
        if n_diag:
            d = rng.choice(n, n_diag, replace=False); mask[d, d] = True
        off = np.flatnonzero(~np.eye(n, dtype=bool))
        mask.ravel()[rng.choice(off, n_off, replace=False)] = True
        W = resample_weights(mask, bw, rng)
        if not acyclic(W) or k >= 200:
            return W, k
        k += 1


def run_network(name):
    from run_fair_strategies import scale_to_target
    from run_damicelli_aligned import make_random_density_matched, run_esn
    from run_damicelli import (make_surrogate_degree_preserving,
                               make_surrogate_weight_shuffled)
    dom, net = NETS[name]
    out_path = os.path.join(ARGS.out, "parts", f"{name}.json")
    if os.path.exists(out_path):
        return name, "skip"
    t0 = time.time()
    res = {c: {t: [] for t in TASKS} for c in CONDS}
    nan = {c: {t: 0 for t in TASKS} for c in CONDS}
    redraws = {c: 0 for c in CONDS}
    meta = []
    for rep in range(ARGS.repeats):
        seed_r = 42 + rep * 1000 + 200            # as damicelli_aligned_v2
        rng = np.random.default_rng(seed_r)
        scaled = scale_to_target(net, 200, rng)
        B = scaled.adjacency
        n = B.shape[0]
        dens = float((B != 0).sum() / (n * n))
        W_in1 = rng.uniform(-1, 1, (n, 1))        # same draw order as v2
        W_in2 = np.random.default_rng(seed_r + 99).uniform(-1, 1, (n, 2))
        bw = B[B != 0]
        Wd = make_surrogate_degree_preserving(
            scaled, np.random.default_rng(seed_r + 1)).adjacency
        Ww = make_surrogate_weight_shuffled(
            scaled, np.random.default_rng(seed_r + 2)).adjacency
        Wp = make_random_density_matched(n, dens, np.random.default_rng(seed_r + 3))
        Wg, kg = er_guard(n, dens, seed_r + 3)
        Ws = resample_weights(Wg != 0, bw, np.random.default_rng(seed_r + 77))
        Wsd, ksd = sign_diag(B, bw, np.random.default_rng(seed_r + 78))
        redraws["er_guard"] += kg; redraws["er_sign"] += kg
        redraws["er_sign_diag"] += ksd
        C = {"bio": B, "er_paper": Wp, "er_guard": Wg, "er_sign": Ws,
             "er_sign_diag": Wsd, "deg": Wd, "wshuf": Ww}
        meta.append({"density": dens, "self_loops": int((np.diag(B) != 0).sum()),
                     "neg_frac": float((bw < 0).mean()) if bw.size else 0.0,
                     "acyclic": {c: bool(acyclic(W)) for c, W in C.items()}})
        for tname, td in TASKDATA.items():
            wi = W_in2 if td.train_input.shape[1] == 2 else W_in1
            for c, W in C.items():
                v = run_esn(W, wi, td, sr=0.9, leak=0.3, ridge=1e-6,
                            washout=100, activation="tanh")
                nan[c][tname] += int(np.isnan(v))
                res[c][tname].append(None if np.isnan(v) else v)
    out = {"name": name, "domain": dom, "nrmse": res, "nan": nan,
           "redraws": redraws, "rep_meta": meta,
           "seconds": round(time.time() - t0, 1)}
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f)
    os.replace(tmp, out_path)
    return name, f"{time.time() - t0:.0f}s"


def main():
    global NETS, ARGS, TASKDATA
    p = argparse.ArgumentParser()
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--out", default=os.path.join(ROOT, "biorc_v6_arm2_realweights"))
    ARGS = p.parse_args()
    os.makedirs(os.path.join(ARGS.out, "parts"), exist_ok=True)
    from tasks.benchmarks import (generate_narma10, generate_mackey_glass,
                                  generate_lorenz, generate_channel_equalization)
    TASKDATA = {"NARMA-10": generate_narma10(3000, seed=42),
                "Mackey-Glass": generate_mackey_glass(3000, seed=42),
                "Lorenz": generate_lorenz(3000, seed=42),
                "Channel-EQ": generate_channel_equalization(3000, seed=42)}
    NETS = load_networks_v6()
    names = sorted(NETS) if not ARGS.only else ARGS.only
    with open(os.path.join(ARGS.out, "meta.json"), "w") as f:
        json.dump({"script": os.path.basename(__file__),
                   "md5": file_md5(os.path.abspath(__file__)),
                   "params": {**vars(ARGS), "sr": 0.9, "leak": 0.3,
                              "ridge": 1e-6, "washout": 100, "n_samples": 3000,
                              "size": 200, "input_gain": 1.0},
                   "conditions": CONDS, "tasks": TASKS,
                   "networks": {n: NETS[n][0] for n in names},
                   "started": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
    names.sort(key=lambda n: -int((NETS[n][1].adjacency != 0).sum()))
    t0 = time.time()
    with Pool(ARGS.workers) as pool:
        for i, (n, msg) in enumerate(pool.imap_unordered(run_network, names), 1):
            print(f"[arm2] {i:2d}/{len(names)} {n:32s} {msg}  "
                  f"total {(time.time()-t0)/60:.1f} min", flush=True)
    print("[arm2] DONE", flush=True)


if __name__ == "__main__":
    main()
