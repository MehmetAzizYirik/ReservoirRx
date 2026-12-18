"""v6 ARM 8 — size-matched class comparison (Damicelli's size logic, by
downsampling only).

Damicelli et al. compared each connectome with random networks of the same
size and followed performance across reservoir sizes. Here every network is
cut to common sizes n in {16, 32, 64, 128} by connected subgraphs, never by
replication: a breadth-first subgraph grown from a random seed node, with a
random neighbour order, redrawn (up to 50 times) until it contains at least
one feedback cycle. A network enters a size only if its largest connected
component is at least that large. Each instance draws a new subgraph, so the
spread includes subgraph sampling.

Network set: v6_native_set (acyclic networks excluded) plus large curated CRNs
added by a fixed rule (largest connected component >= 64 species and at least
one feedback cycle): BioModels BIOMD0000000019, 0175, 0014, 0049, 0151, 0183,
and BiGG iJO1366 and iMM904. Excluded by the same rule: BIOMD0000000255
(acyclic) and BiGG e_coli_core (a subset of iJO1366).

Conditions (Damicelli, all cut from one W ~ U(-1,1)): bio_rank, bio_norank,
rnd_density, plus rnd_density_diag and deg_rewired. Tasks: memory capacity
(lags 1..100, Damicelli sum over 5..100 reported) and sequence recall
(L = 5, 11, 17, 23, 29). Damicelli ESN settings. 20 instances per network
and size.
"""
from __future__ import annotations
import os, sys, json, time, argparse
from collections import deque
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6_common import (np, stable_seed, scale_to_sr, spectral_radius, SR_EPS,
                       mc_data, seq_data, memory_capacity, sequence_recall_r2,
                       file_md5, ROOT, DATA)
import v6_arm1_damicelli as A1
from v6_native_set import load_networks_native, largest_wcc

SIZES = [16, 32, 64, 128]
CONDS = ["bio_rank", "bio_norank", "rnd_density", "rnd_density_diag", "deg_rewired"]
NEW_CRN = {"BIOMD0000000019": "schoeberl2002_egf_mapk",
           "BIOMD0000000175": "birtwistle2007_erbb",
           "BIOMD0000000014": "levchenko2000_mapk_scaffold",
           "BIOMD0000000049": "sasagawa2005_mapk",
           "BIOMD0000000151": "singh2006_il6",
           "BIOMD0000000183": "calzone2007",
           "iJO1366": "bigg_iJO1366_ecoli",
           "iMM904": "bigg_iMM904_yeast"}
NETS = ARGS = None


def random_connected_subgraph(W, n, rng, tries=50):
    A = (W != 0) | (W != 0).T
    for _ in range(tries):
        start = int(rng.integers(len(A)))
        seen = np.zeros(len(A), bool); seen[start] = True
        order, q = [start], deque([start])
        while q and len(order) < n:
            u = q.popleft()
            nb = rng.permutation(np.flatnonzero(A[u] & ~seen))
            for v in nb:
                if len(order) >= n:
                    break
                seen[v] = True; order.append(v); q.append(v)
        if len(order) < n:
            continue
        idx = np.sort(np.array(order))
        S = W[np.ix_(idx, idx)]
        if spectral_radius(S) > SR_EPS:
            return S
    return None


def run_network(name):
    dom, net = NETS[name]
    out_path = os.path.join(ARGS.out, "parts", f"{name}.json")
    if os.path.exists(out_path):
        return name, "skip"
    t0 = time.time()
    W0 = net.adjacency
    drng = np.random.default_rng(stable_seed(name, 1))
    mcd = mc_data(drng)
    seqd = {L: seq_data(drng, L, 1000) for L in ARGS.lengths}
    res = {}
    for n in SIZES:
        if len(W0) < n:
            continue
        R = {c: {"mc": [], "sr": []} for c in CONDS}
        n_fail = 0
        for inst in range(ARGS.instances):
            rng = np.random.default_rng(stable_seed(name, 10_000 * n + inst))
            B = random_connected_subgraph(W0, n, rng)
            if B is None:
                n_fail += 1
                continue
            W = rng.uniform(-1, 1, B.shape)
            Win1 = rng.uniform(-1, 1, (n, 1)); Win2 = rng.uniform(-1, 1, (n, 2))
            for c in CONDS:
                Wc = A1.build(c, B, W, rng); Ws, nil = scale_to_sr(Wc, 0.99); k = 0
                while nil and c in A1.NULL_REDRAW and k < 200:
                    k += 1; Wc = A1.build(c, B, W, rng); Ws, nil = scale_to_sr(Wc, 0.99)
                cur = memory_capacity(Ws, Win1, mcd, 1e-5)
                R[c]["mc"].append(float(np.nansum(cur[4:])))
                srs = [sequence_recall_r2(Ws, Win2, seqd[L], 1e-5) for L in ARGS.lengths]
                R[c]["sr"].append(float(np.nanmean(srs)))
        res[str(n)] = {"conds": R, "n_fail_acyclic": n_fail}
    out = {"name": name, "domain": dom, "n_lcc": int(len(W0)), "sizes": res,
           "seconds": round(time.time() - t0, 1)}
    with open(out_path + ".tmp", "w") as fh:
        json.dump(out, fh)
    os.replace(out_path + ".tmp", out_path)
    return name, f"lcc={len(W0)} {time.time() - t0:.0f}s"


def load_new_crns():
    from networks.biological import BioNetwork
    from networks.quantitative import parse_sbml_to_network
    out = {}
    for mid, nm in NEW_CRN.items():
        # release: SBML files live in <data>/crn (was v6/data_crn)
        net = parse_sbml_to_network(open(os.path.join(DATA, "crn", f"{mid}.xml")).read(),
                                    model_name=nm)
        W = net.adjacency; idx = largest_wcc(W)
        out[nm] = ("crn", BioNetwork(name=nm, category="crn", adjacency=W[np.ix_(idx, idx)],
                                     node_names=[f"n{i}" for i in range(len(idx))],
                                     source=mid, directed=True, signed=True))
    return out


def main():
    global NETS, ARGS
    p = argparse.ArgumentParser()
    p.add_argument("--instances", type=int, default=20)
    p.add_argument("--lengths", type=int, nargs="+", default=[5, 11, 17, 23, 29])
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--out", default=os.path.join(ROOT, "biorc_v6_arm8_sizecurve"))
    ARGS = p.parse_args()
    os.makedirs(os.path.join(ARGS.out, "parts"), exist_ok=True)
    nets, _ = load_networks_native(verbose=False)
    nets = {n: v for n, v in nets.items() if spectral_radius(v[1].adjacency) > SR_EPS}
    nets.update(load_new_crns())
    NETS = nets
    names = sorted(NETS) if not ARGS.only else ARGS.only
    from collections import Counter
    print(f"[arm8] {len(NETS)} networks {dict(Counter(d for d, _ in NETS.values()))}", flush=True)
    with open(os.path.join(ARGS.out, "meta.json"), "w") as fh:
        json.dump({"script": os.path.basename(__file__),
                   "md5": file_md5(os.path.abspath(__file__)),
                   "params": vars(ARGS), "sizes": SIZES, "conditions": CONDS,
                   "new_crn": NEW_CRN,
                   "networks": {n: {"domain": NETS[n][0], "n_lcc": len(NETS[n][1].adjacency)}
                                for n in names},
                   "started": time.strftime("%Y-%m-%d %H:%M:%S")}, fh, indent=1)
    names.sort(key=lambda n: -len(NETS[n][1].adjacency))
    t0 = time.time()
    with Pool(ARGS.workers) as pool:
        for i, (n, msg) in enumerate(pool.imap_unordered(run_network, names), 1):
            print(f"[arm8] {i:2d}/{len(names)} {n:30s} {msg}  "
                  f"total {(time.time()-t0)/60:.1f} min", flush=True)
    print("[arm8] DONE", flush=True)


if __name__ == "__main__":
    main()
