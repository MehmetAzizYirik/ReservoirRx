"""v6 ARM 7 — native-size, de-duplicated robustness check (v6_native_set.py).

Each network runs at its own size: no replication, no random subsampling.
Networks without any feedback cycle (spectral radius 0) cannot act as
recurrent reservoirs and are excluded and reported (kegg_nfkb_human,
kegg_pi3k_akt at native size).

Part A  Damicelli protocol, the same seven conditions as arm 1 (k = min(10, N-1)
        links per node for rnd_k), 30 instances, MC lags 1..100, sequence
        recall L = 5, 11, 17, 23, 29.
Part B  E/I titration on the network's own topology: f in {0, .25, .5} of
        edges negative, plus the native signs.
          battery   published harness, real magnitudes, 20 repeats
          damicelli MC with |U(-1,1)| magnitudes, 20 instances
"""
from __future__ import annotations
import os, sys, json, time, argparse
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6_common import (np, stable_seed, scale_to_sr, spectral_radius, SR_EPS,
                       mc_data, seq_data, memory_capacity, sequence_recall_r2,
                       file_md5, ROOT)
import v6_arm1_damicelli as A1
from v6_native_set import load_networks_native

FR = [0.0, 0.25, 0.5]
TASKS = ["NARMA-10", "Mackey-Glass", "Lorenz", "Channel-EQ"]
NETS = ARGS = TASKDATA = None


def match_k_safe(W, k, rng):
    n = len(W)
    flat = W.ravel().copy()
    keep = rng.choice(flat.size, size=min(n * min(k, n - 1), flat.size), replace=False)
    out = np.zeros_like(flat); out[keep] = flat[keep]
    return out.reshape(W.shape)


A1.match_k = match_k_safe


def signed(M, f, order):
    r, c = np.nonzero(M)
    S = M.copy(); sel = order[: int(round(f * len(r)))]
    S[r[sel], c[sel]] *= -1
    return S


def run_network(name):
    from run_damicelli_aligned import run_esn
    dom, net = NETS[name]
    out_path = os.path.join(ARGS.out, "parts", f"{name}.json")
    if os.path.exists(out_path):
        return name, "skip"
    t0 = time.time()
    B = net.adjacency
    N = len(B)
    # ---- Part A: Damicelli ----
    drng = np.random.default_rng(stable_seed(name, 1))
    mcd = mc_data(drng)
    seqd = {L: seq_data(drng, L, 1000) for L in ARGS.lengths}
    A = {c: {"mc_curve": [], "seq_r2": {str(L): [] for L in ARGS.lengths}} for c in A1.CONDS}
    flags = {c: {"nilpotent_kept": 0, "redraws": 0} for c in A1.CONDS}
    for inst in range(ARGS.instances):
        rng = np.random.default_rng(stable_seed(name, 100 + inst))
        W = rng.uniform(-1, 1, B.shape)
        Win1 = rng.uniform(-1, 1, (N, 1)); Win2 = rng.uniform(-1, 1, (N, 2))
        for c in A1.CONDS:
            Wc = A1.build(c, B, W, rng); Ws, nil = scale_to_sr(Wc, 0.99); k = 0
            while nil and c in A1.NULL_REDRAW and k < 200:
                k += 1; Wc = A1.build(c, B, W, rng); Ws, nil = scale_to_sr(Wc, 0.99)
            flags[c]["redraws"] += k; flags[c]["nilpotent_kept"] += int(nil)
            cur = memory_capacity(Ws, Win1, mcd, 1e-5)
            A[c]["mc_curve"].append([None if np.isnan(v) else float(v) for v in cur])
            for L in ARGS.lengths:
                r = sequence_recall_r2(Ws, Win2, seqd[L], 1e-5)
                A[c]["seq_r2"][str(L)].append(None if np.isnan(r) else r)
    # ---- Part B: E/I titration ----
    keys = [str(f) for f in FR] + ["native"]
    bat = {k: {t: [] for t in TASKS} for k in keys}
    mag = np.abs(B); r_, c_ = np.nonzero(mag)
    for rep in range(ARGS.repeats):
        seed_r = 42 + rep * 1000 + N
        rng = np.random.default_rng(seed_r)
        Win1 = rng.uniform(-1, 1, (N, 1))
        Win2 = np.random.default_rng(seed_r + 99).uniform(-1, 1, (N, 2))
        order = np.random.default_rng(seed_r + 500).permutation(len(r_))
        mats = {str(f): signed(mag, f, order) for f in FR} | {"native": B}
        for t, td in TASKDATA.items():
            wi = Win2 if td.train_input.shape[1] == 2 else Win1
            for k, Wm in mats.items():
                v = run_esn(Wm, wi, td, sr=0.9, leak=0.3, ridge=1e-6, washout=100)
                bat[k][t].append(None if np.isnan(v) else v)
    dam = {str(f): [] for f in FR}
    for inst in range(ARGS.repeats):
        rng = np.random.default_rng(stable_seed(name, 700 + inst))
        M = np.where(B != 0, np.abs(rng.uniform(-1, 1, B.shape)), 0.0)
        Win1 = rng.uniform(-1, 1, (N, 1))
        order = rng.permutation(len(r_))
        for f in FR:
            Ws, _ = scale_to_sr(signed(M, f, order), 0.99)
            dam[str(f)].append(float(np.nansum(memory_capacity(Ws, Win1, mcd, 1e-5)[4:])))
    out = {"name": name, "domain": dom, "N": N, "links": int((B != 0).sum()),
           "damicelli": A, "flags": flags, "ei_battery_nrmse": bat, "ei_damicelli_mc": dam,
           "seconds": round(time.time() - t0, 1)}
    with open(out_path + ".tmp", "w") as fh:
        json.dump(out, fh)
    os.replace(out_path + ".tmp", out_path)
    return name, f"N={N} {time.time() - t0:.0f}s"


def main():
    global NETS, ARGS, TASKDATA
    p = argparse.ArgumentParser()
    p.add_argument("--instances", type=int, default=30)
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--lengths", type=int, nargs="+", default=[5, 11, 17, 23, 29])
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--out", default=os.path.join(ROOT, "biorc_v6_arm7_native"))
    ARGS = p.parse_args()
    os.makedirs(os.path.join(ARGS.out, "parts"), exist_ok=True)
    from tasks.benchmarks import (generate_narma10, generate_mackey_glass,
                                  generate_lorenz, generate_channel_equalization)
    TASKDATA = {"NARMA-10": generate_narma10(3000, seed=42),
                "Mackey-Glass": generate_mackey_glass(3000, seed=42),
                "Lorenz": generate_lorenz(3000, seed=42),
                "Channel-EQ": generate_channel_equalization(3000, seed=42)}
    nets, info = load_networks_native(verbose=True)
    acyclic = [n for n, (_, net) in nets.items() if spectral_radius(net.adjacency) < SR_EPS]
    NETS = {n: v for n, v in nets.items() if n not in acyclic}
    names = sorted(NETS) if not ARGS.only else ARGS.only
    with open(os.path.join(ARGS.out, "meta.json"), "w") as fh:
        json.dump({"script": os.path.basename(__file__),
                   "md5": file_md5(os.path.abspath(__file__)),
                   "set_md5": file_md5(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                    "v6_native_set.py")),
                   "params": vars(ARGS), "fracs": FR, "excluded_acyclic": acyclic,
                   "network_info": info, "started": time.strftime("%Y-%m-%d %H:%M:%S")},
                  fh, indent=1)
    print(f"[arm7] excluded acyclic: {acyclic}", flush=True)
    names.sort(key=lambda n: -len(NETS[n][1].adjacency))
    t0 = time.time()
    with Pool(ARGS.workers) as pool:
        for i, (n, msg) in enumerate(pool.imap_unordered(run_network, names), 1):
            print(f"[arm7] {i:2d}/{len(names)} {n:28s} {msg}  "
                  f"total {(time.time()-t0)/60:.1f} min", flush=True)
    print("[arm7] DONE", flush=True)


if __name__ == "__main__":
    main()
