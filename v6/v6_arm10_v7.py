"""v6 ARM 10 — size-matched comparison and recurrence on the expanded v7 set.

Same protocol, seeds and sizes as arm 8 (v6_arm8_sizecurve.run_network), plus
the recurrence features of every sampled subgraph (regenerated with the same
seeds, as in v6_arm8_recurrence). Arm-8 results are reused for networks whose
loading is unchanged (all with largest component <= 500 nodes, and the two BiGG
models); RegulonDB and TRRUST mouse are rerun because the large-network cap
changed from 500 to 2000.
"""
import os, sys, json, time, shutil, argparse
from argparse import Namespace
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6_common import np, stable_seed, file_md5, ROOT
import v6_arm8_sizecurve as A8
from v6_arm8_recurrence import feats
from v6_v7set import load_networks_v7

OUT = os.path.join(ROOT, "biorc_v6_arm10_v7")
OLD = os.path.join(ROOT, "biorc_v6_arm8_sizecurve", "parts")
RERUN = {"regulondb_full", "trrust_mouse"}


def job(name):
    msg = A8.run_network(name)[1]
    fpath = os.path.join(OUT, "features", f"{name}.json")
    if not os.path.exists(fpath):
        W0 = A8.NETS[name][1].adjacency; F = {}
        for n in A8.SIZES:
            if len(W0) < n:
                continue
            L = []
            for inst in range(20):
                rng = np.random.default_rng(stable_seed(name, 10_000 * n + inst))
                B = A8.random_connected_subgraph(W0, n, rng)
                if B is not None:
                    L.append(feats(B))
            if L:
                F[str(n)] = {k: float(np.median([x[k] for x in L])) for k in L[0]}
        json.dump(F, open(fpath, "w"))
    return name, msg


def main():
    p = argparse.ArgumentParser(); p.add_argument("--workers", type=int, default=10)
    a = p.parse_args()
    os.makedirs(os.path.join(OUT, "parts"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "features"), exist_ok=True)
    nets = load_networks_v7()
    reused = []
    for n in nets:
        src = os.path.join(OLD, f"{n}.json"); dst = os.path.join(OUT, "parts", f"{n}.json")
        if n not in RERUN and os.path.exists(src) and not os.path.exists(dst):
            shutil.copy(src, dst); reused.append(n)
    A8.NETS = nets
    A8.ARGS = Namespace(instances=20, lengths=[5, 11, 17, 23, 29], out=OUT)
    json.dump({"script": os.path.basename(__file__), "md5": file_md5(os.path.abspath(__file__)),
               "set_md5": file_md5(os.path.join(os.path.dirname(os.path.abspath(__file__)), "v6_v7set.py")),
               "reused_from_arm8": reused,
               "networks": {n: {"domain": d, "n": len(v.adjacency)} for n, (d, v) in nets.items()},
               "started": time.strftime("%Y-%m-%d %H:%M:%S")},
              open(os.path.join(OUT, "meta.json"), "w"), indent=1)
    names = sorted(nets, key=lambda n: -len(nets[n][1].adjacency))
    print(f"[arm10] {len(names)} networks, reused {len(reused)}", flush=True)
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, (n, msg) in enumerate(pool.imap_unordered(job, names), 1):
            print(f"[arm10] {i:3d}/{len(names)} {n:40s} {msg}  total {(time.time()-t0)/60:.1f} min", flush=True)
    print("[arm10] DONE", flush=True)


if __name__ == "__main__":
    main()
