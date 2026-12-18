"""v6 ARM 11 — E/I titration on the final v7 set, size-matched.

For each network and size n in {16, 32, 64} (if the largest component is large
enough): 10 random connected subgraphs (arm-8 sampler, redrawn until cyclic).
On each subgraph only the signs change; a random order of its edges is fixed
and the first f*E edges are made negative, f in {0, .25, .5} (nested).
  damicelli  MC (lags 5..100) with |U(-1,1)| magnitudes on the topology,
             Damicelli ESN settings
  battery    published harness (run_esn, rho .9, leak .3), real magnitudes |B|,
             four tasks; 'native' = the subgraph's own signs
"""
import os, sys, json, time, argparse
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6_common import np, stable_seed, scale_to_sr, mc_data, memory_capacity, file_md5, ROOT
import v6_arm8_sizecurve as A8
from v6_v7set import load_networks_v7

SIZES = [16, 32, 64]; FR = [0.0, 0.25, 0.5]; INST = 10
TASKS = ["NARMA-10", "Mackey-Glass", "Lorenz", "Channel-EQ"]
OUT = os.path.join(ROOT, "biorc_v6_arm11_ei_v7")
NETS = TASKDATA = None


def signed(M, f, order):
    r, c = np.nonzero(M); S = M.copy(); sel = order[: int(round(f * len(r)))]
    S[r[sel], c[sel]] *= -1
    return S


def job(name):
    from run_damicelli_aligned import run_esn
    path = os.path.join(OUT, "parts", f"{name}.json")
    if os.path.exists(path):
        return name, "skip"
    t0 = time.time(); dom, net = NETS[name]; W0 = net.adjacency
    mcd = mc_data(np.random.default_rng(stable_seed(name, 1)))
    res = {}
    for n in SIZES:
        if len(W0) < n:
            continue
        D = {str(f): [] for f in FR}; Bt = {k: {t: [] for t in TASKS} for k in [str(f) for f in FR] + ["native"]}
        for inst in range(INST):
            rng = np.random.default_rng(stable_seed(name, 70_000 * n + inst))
            B = A8.random_connected_subgraph(W0, n, rng)
            if B is None:
                continue
            r_, c_ = np.nonzero(B); order = rng.permutation(len(r_))
            M = np.where(B != 0, np.abs(rng.uniform(-1, 1, B.shape)), 0.0)
            Win = rng.uniform(-1, 1, (n, 1))
            for f in FR:
                Ws, _ = scale_to_sr(signed(M, f, order), 0.99)
                D[str(f)].append(float(np.nansum(memory_capacity(Ws, Win, mcd, 1e-5)[4:])))
            W1 = rng.uniform(-1, 1, (n, 1)); W2 = rng.uniform(-1, 1, (n, 2))
            mats = {str(f): signed(np.abs(B), f, order) for f in FR} | {"native": B}
            for t, td in TASKDATA.items():
                wi = W2 if td.train_input.shape[1] == 2 else W1
                for k, Wm in mats.items():
                    v = run_esn(Wm, wi, td, sr=0.9, leak=0.3, ridge=1e-6, washout=100)
                    Bt[k][t].append(None if np.isnan(v) else v)
        res[str(n)] = {"damicelli_mc": D, "battery": Bt}
    json.dump({"name": name, "domain": dom, "sizes": res, "seconds": round(time.time() - t0, 1)},
              open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
    return name, f"{time.time() - t0:.0f}s"


def main():
    global NETS, TASKDATA
    p = argparse.ArgumentParser(); p.add_argument("--workers", type=int, default=10); a = p.parse_args()
    os.makedirs(os.path.join(OUT, "parts"), exist_ok=True)
    from tasks.benchmarks import (generate_narma10, generate_mackey_glass, generate_lorenz,
                                  generate_channel_equalization)
    TASKDATA = {"NARMA-10": generate_narma10(3000, seed=42), "Mackey-Glass": generate_mackey_glass(3000, seed=42),
                "Lorenz": generate_lorenz(3000, seed=42), "Channel-EQ": generate_channel_equalization(3000, seed=42)}
    NETS = load_networks_v7(verbose=True)
    json.dump({"script": os.path.basename(__file__), "md5": file_md5(os.path.abspath(__file__)),
               "sizes": SIZES, "fracs": FR, "instances": INST,
               "networks": {n: d for n, (d, _) in NETS.items()}, "started": time.strftime("%F %T")},
              open(os.path.join(OUT, "meta.json"), "w"), indent=1)
    names = sorted(NETS, key=lambda n: -len(NETS[n][1].adjacency)); t0 = time.time()
    with Pool(a.workers) as pool:
        for i, (n, msg) in enumerate(pool.imap_unordered(job, names), 1):
            print(f"[arm11] {i:3d}/{len(names)} {n:40s} {msg}  total {(time.time()-t0)/60:.1f} min", flush=True)
    print("[arm11] DONE", flush=True)


if __name__ == "__main__":
    main()
