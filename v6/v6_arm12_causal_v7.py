"""v6 ARM 12 — arm-9 recurrence manipulation repeated on the final v7 set
(networks with a largest component of at least 32 nodes; sizes 32 and 64;
10 instances; same code as v6_arm9_recurrence_causal.run_network)."""
import os, sys, json, time, argparse
from argparse import Namespace
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6_common import file_md5, ROOT
import v6_arm9_recurrence_causal as A9
from v6_v7set import load_networks_v7

OUT = os.path.join(ROOT, "biorc_v6_arm12_causal_v7")


def main():
    p = argparse.ArgumentParser(); p.add_argument("--workers", type=int, default=10); a = p.parse_args()
    os.makedirs(os.path.join(OUT, "parts"), exist_ok=True)
    nets = load_networks_v7(verbose=True)
    A9.NETS = {n: v for n, v in nets.items() if len(v[1].adjacency) >= min(A9.SIZES)}
    A9.ARGS = Namespace(instances=10, out=OUT)
    json.dump({"script": os.path.basename(__file__), "md5": file_md5(os.path.abspath(__file__)),
               "networks": {n: d for n, (d, _) in A9.NETS.items()}, "qs": A9.QS, "sizes": A9.SIZES,
               "started": time.strftime("%F %T")}, open(os.path.join(OUT, "meta.json"), "w"), indent=1)
    names = sorted(A9.NETS, key=lambda n: -len(A9.NETS[n][1].adjacency)); t0 = time.time()
    with Pool(a.workers) as pool:
        for i, (n, msg) in enumerate(pool.imap_unordered(A9.run_network, names), 1):
            print(f"[arm12] {i:3d}/{len(names)} {n:40s} {msg}  total {(time.time()-t0)/60:.1f} min", flush=True)
    print("[arm12] DONE", flush=True)


if __name__ == "__main__":
    main()
