"""v6 ARM 9 — causal test of recurrence, within network.

For each network and instance, an arm-8 style connected subgraph B (n = 32
and 64) is drawn. Its undirected skeleton (which node pairs are linked) is
kept fixed and only the edge directions are reassigned: nodes get a random
order and every linked pair is oriented forward (earlier -> later) with
probability 1-q, backward with probability q. q -> 0 gives an almost acyclic,
feed-forward graph; q = 0.5 gives random directions and many cycles.
Reciprocal pairs collapse to one direction; self-loops are kept as in B.
q in {.01, .02, .05, .1, .2, .3, .5}, plus the original B. Each topology gets the
Damicelli Bio(no-rank) weights (the instance's W ~ U(-1,1) on its links) and
is scored against a density-matched random reservoir cut from the same W at
that topology's own link count (redrawn while acyclic).
Recorded per point: cyc_frac, MC (lags 5..100) and sequence recall
(L = 5, 17, 29), Damicelli ESN settings.
"""
from __future__ import annotations
import os, sys, json, time, argparse
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6_common import (np, stable_seed, scale_to_sr, spectral_radius, SR_EPS,
                       mc_data, seq_data, memory_capacity, sequence_recall_r2,
                       file_md5, ROOT)
import v6_arm1_damicelli as A1
import v6_arm8_sizecurve as A8
from v6_arm8_recurrence import feats

QS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]
SIZES = [32, 64]
NETS = ARGS = None


def orient(B, rank, q, rng):
    """Skeleton of B with directions redrawn; T[i, j] = 1 means edge j -> i."""
    A = (B != 0); n = len(A)
    iu, ju = np.nonzero(np.triu(A | A.T, 1))
    lo = np.where(rank[iu] < rank[ju], iu, ju); hi = np.where(rank[iu] < rank[ju], ju, iu)
    back = rng.random(len(iu)) < q
    src = np.where(back, hi, lo); tgt = np.where(back, lo, hi)
    T = np.zeros((n, n)); T[tgt, src] = 1.0
    T[np.diag_indices(n)] = np.diag(A).astype(float)
    return T


def score(T, W, Win1, Win2, mcd, seqd):
    Wc = np.where(T != 0, W, 0.0)
    Ws, nil = scale_to_sr(Wc, 0.99)
    mc = float(np.nansum(memory_capacity(Ws, Win1, mcd, 1e-5)[4:]))
    sr = float(np.nanmean([sequence_recall_r2(Ws, Win2, d, 1e-5) for d in seqd.values()]))
    return mc, sr, bool(nil)


def run_network(name):
    dom, net = NETS[name]
    out_path = os.path.join(ARGS.out, "parts", f"{name}.json")
    if os.path.exists(out_path):
        return name, "skip"
    t0 = time.time(); W0 = net.adjacency
    drng = np.random.default_rng(stable_seed(name, 1))
    mcd = mc_data(drng); seqd = {L: seq_data(drng, L, 1000) for L in (5, 17, 29)}
    res = {}
    for n in SIZES:
        if len(W0) < n:
            continue
        pts = []
        for inst in range(ARGS.instances):
            rng = np.random.default_rng(stable_seed(name, 50_000 * n + inst))
            B = A8.random_connected_subgraph(W0, n, rng)
            if B is None:
                continue
            W = rng.uniform(-1, 1, B.shape)
            Win1 = rng.uniform(-1, 1, (n, 1)); Win2 = rng.uniform(-1, 1, (n, 2))
            rank = rng.permutation(n)
            tops = [("orig", (B != 0).astype(float))] + [
                (q, orient(B, rank, q, np.random.default_rng(stable_seed(name, 1000 * inst + int(q * 100)))))
                for q in QS]
            for q, T in tops:
                L = int(T.sum())
                R = A1.match_density(W, L, rng); k = 0
                while spectral_radius(R) < SR_EPS and k < 200:
                    k += 1; R = A1.match_density(W, L, rng)
                rmc, rsr, _ = score(R != 0, W, Win1, Win2, mcd, seqd)
                mc, sr, nil = score(T, W, Win1, Win2, mcd, seqd)
                pts.append({"inst": inst, "q": q, "nilpotent": nil,
                            "cyc_frac": feats(T)["cyc_frac"], "links": L,
                            "mc_ratio": mc / rmc, "sr_ratio": sr / rsr if rsr > 0 else None})
        res[str(n)] = pts
    with open(out_path + ".tmp", "w") as fh:
        json.dump({"name": name, "domain": dom, "sizes": res,
                   "seconds": round(time.time() - t0, 1)}, fh)
    os.replace(out_path + ".tmp", out_path)
    return name, f"{time.time() - t0:.0f}s"


def main():
    global NETS, ARGS
    p = argparse.ArgumentParser()
    p.add_argument("--instances", type=int, default=10)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--out", default=os.path.join(ROOT, "biorc_v6_arm9_recurrence_causal"))
    ARGS = p.parse_args()
    os.makedirs(os.path.join(ARGS.out, "parts"), exist_ok=True)
    from v6_native_set import load_networks_native
    import v6_arm4_fly as A4
    nets, _ = load_networks_native(verbose=False)
    nets = {n: v for n, v in nets.items() if spectral_radius(v[1].adjacency) > SR_EPS}
    nets.update(A8.load_new_crns())
    nets["fly_malecns_hemilineage"] = ("fly_mcns", A4.fly_networks()["fly_positive"][1])
    NETS = {n: v for n, v in nets.items() if len(v[1].adjacency) >= min(SIZES)}
    names = sorted(NETS) if not ARGS.only else ARGS.only
    with open(os.path.join(ARGS.out, "meta.json"), "w") as fh:
        json.dump({"script": os.path.basename(__file__),
                   "md5": file_md5(os.path.abspath(__file__)), "params": vars(ARGS),
                   "qs": QS, "sizes": SIZES,
                   "networks": {n: NETS[n][0] for n in names},
                   "started": time.strftime("%Y-%m-%d %H:%M:%S")}, fh, indent=1)
    print(f"[arm9] {len(names)} networks", flush=True)
    t0 = time.time()
    with Pool(ARGS.workers) as pool:
        for i, (n, msg) in enumerate(pool.imap_unordered(run_network, names), 1):
            print(f"[arm9] {i:2d}/{len(names)} {n:30s} {msg}  "
                  f"total {(time.time()-t0)/60:.1f} min", flush=True)
    print("[arm9] DONE", flush=True)


if __name__ == "__main__":
    main()
