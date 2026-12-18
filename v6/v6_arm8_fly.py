"""Arm 8 robustness: the male-CNS hemilineage connectome (Berg et al. 2026) in
the size-matched comparison, as an independently built second fly connectome.

Topology and synapse-count magnitudes from fly_positive (v6_arm4_fly, self-loops
removed). Same protocol, sizes and seeds rule as v6_arm8_sizecurve. Stored
under domain 'fly_mcns' so the five-connectome brain class is unchanged; the
recurrence features of its subgraphs are computed here too.
"""
import os, sys, json
from argparse import Namespace
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6_common import np, ROOT, stable_seed
import v6_arm8_sizecurve as A8
import v6_arm4_fly as A4
from v6_arm8_recurrence import feats

NAME = "fly_malecns_hemilineage"


def main():
    net = A4.fly_networks()["fly_positive"][1]
    A8.NETS = {NAME: ("fly_mcns", net)}
    A8.ARGS = Namespace(instances=20, lengths=[5, 11, 17, 23, 29],
                        out=os.path.join(ROOT, "biorc_v6_arm8_sizecurve"))
    print(A8.run_network(NAME), flush=True)
    W0 = net.adjacency; F = {}
    for n in A8.SIZES:
        if len(W0) < n:
            continue
        L = []
        for inst in range(20):
            rng = np.random.default_rng(stable_seed(NAME, 10_000 * n + inst))
            B = A8.random_connected_subgraph(W0, n, rng)
            if B is not None:
                L.append(feats(B))
        F[str(n)] = {k: float(np.median([x[k] for x in L])) for k in L[0]}
    d = json.load(open(os.path.join(A8.ARGS.out, "parts", f"{NAME}.json")))
    out = {}
    for n, v in d["sizes"].items():
        C = v["conds"]
        out[n] = {"mc_norank": float(np.median(C["bio_norank"]["mc"]) / np.median(C["rnd_density"]["mc"])),
                  "sr_norank": float(np.median(C["bio_norank"]["sr"]) / np.median(C["rnd_density"]["sr"])),
                  "mc_rank": float(np.median(C["bio_rank"]["mc"]) / np.median(C["rnd_density"]["mc"])),
                  **F[n]}
    os.makedirs(os.path.join(ROOT, "biorc_v6_analysis"), exist_ok=True)  # release: ensure output dir
    json.dump(out, open(os.path.join(ROOT, "biorc_v6_analysis", "v6_arm8_fly_mcns.json"), "w"), indent=1)
    for n, v in out.items():
        print(f"n={n:>3} MC ratio {v['mc_norank']:.2f}  SR ratio {v['sr_norank']:.2f}  "
              f"rank {v['mc_rank']:.2f}  cyc_frac {v['cyc_frac']:.2f}  scc {v['scc_frac']:.2f}  "
              f"recip {v['reciprocity']:.2f}  dens {v['density']:.2f}", flush=True)


if __name__ == "__main__":
    main()
