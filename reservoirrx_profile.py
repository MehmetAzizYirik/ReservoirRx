#!/usr/bin/env python
"""Profile any directed network as a reservoir, with the pipeline of the paper.

Input is an edge list (.csv or .tsv with columns source, target and optionally
weight) or a square matrix (.npy, or .npz with an array named W). Matrix entry
W[i, j] is the link from node j to node i. A network with a sign column in its
weights keeps those signs where a step uses them.

Steps, each the same procedure as the corresponding analysis of the paper:
  1. keep the largest weakly connected component
  2. cut connected subgraphs of 16, 32, 64 and 128 nodes (sizes the network can fill)
  3. test the echo state property: does the reservoir forget its initial state?
  4. compare the network's wiring with a density-matched random reservoir on memory
     capacity and sequence recall, and report the fraction of nodes on a feedback cycle
  5. optional, --feedback-test: redraw edge directions on the fixed skeleton
  6. optional, --inhibition-test: make 0, 25 and 50% of the edges negative

Results go to <out>/<name>_profile.csv and <name>_profile.json. A ratio of one means
the wiring performs as well as random wiring of the same size and density. Random
draws are seeded from the network name, size and draw number, so a run reproduces.

    python reservoirrx_profile.py --input my_network.csv --out results
"""
import argparse
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "v6"))
from v6_common import (np, stable_seed, scale_to_sr, spectral_radius, SR_EPS, mc_data,
                       seq_data, memory_capacity, sequence_recall_r2)
import v6_arm1_damicelli as A1
import v6_arm8_sizecurve as A8
from v6_arm8_recurrence import feats
from v6_arm9_recurrence_causal import QS, orient
from v6_native_set import largest_wcc
from v6_esp import esp_test

LENGTHS = [5, 11, 17, 23, 29]
CONDS = ["bio_rank", "bio_norank", "rnd_density", "rnd_density_diag", "deg_rewired"]
FRACTIONS = [0.0, 0.25, 0.5]


def read_network(path):
    """Return the matrix of a network file, with W[i, j] the link from j to i."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        W = np.load(path)
    elif ext == ".npz":
        with np.load(path, allow_pickle=False) as data:
            W = data["W"]
    elif ext in (".csv", ".tsv", ".txt"):
        with open(path, newline="") as fh:
            rows = [r for r in csv.reader(fh, delimiter="," if ext == ".csv" else "\t") if r]
        head = [c.strip().lower() for c in rows[0]]
        if "source" not in head or "target" not in head:
            raise SystemExit("edge list needs a header with columns source, target and optionally weight")
        si, ti = head.index("source"), head.index("target")
        wi = head.index("weight") if "weight" in head else None
        rows = rows[1:]
        names = sorted({r[si] for r in rows} | {r[ti] for r in rows})
        index = {n: i for i, n in enumerate(names)}
        W = np.zeros((len(names), len(names)))
        for r in rows:
            W[index[r[ti]], index[r[si]]] = float(r[wi]) if wi is not None else 1.0
    else:
        raise SystemExit(f"unsupported input format {ext}")
    W = np.asarray(W, dtype=float)
    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise SystemExit("the network matrix must be square")
    return W


def compare_with_random(name, W0, sizes, instances):
    drng = np.random.default_rng(stable_seed(name, 1))
    mcd = mc_data(drng)
    seqd = {L: seq_data(drng, L, 1000) for L in LENGTHS}
    rows = []
    for n in sizes:
        R = {c: {"mc": [], "sr": []} for c in CONDS}
        F, esp = [], []
        for inst in range(instances):
            rng = np.random.default_rng(stable_seed(name, 10_000 * n + inst))
            B = A8.random_connected_subgraph(W0, n, rng)
            if B is None:
                continue
            F.append(feats(B))
            W = rng.uniform(-1, 1, B.shape)
            Win1 = rng.uniform(-1, 1, (n, 1))
            Win2 = rng.uniform(-1, 1, (n, 2))
            trng = np.random.default_rng(stable_seed(name, 130_000 * n + inst))
            esp.append(esp_test(scale_to_sr(np.where(B != 0, W, 0.0), 0.99)[0], Win1,
                                trng.uniform(-0.5, 0.5, (1000, 1)) * 1e-5, 1.0, 1.0, trng)["converged"])
            for c in CONDS:
                Wc = A1.build(c, B, W, rng)
                Ws, nil = scale_to_sr(Wc, 0.99)
                k = 0
                while nil and c in A1.NULL_REDRAW and k < 200:
                    k += 1
                    Wc = A1.build(c, B, W, rng)
                    Ws, nil = scale_to_sr(Wc, 0.99)
                R[c]["mc"].append(float(np.nansum(memory_capacity(Ws, Win1, mcd, 1e-5)[4:])))
                R[c]["sr"].append(float(np.nanmean([sequence_recall_r2(Ws, Win2, seqd[L], 1e-5)
                                                    for L in LENGTHS])))
        if not F:
            print(f"  size {n}: no subgraph with a feedback cycle was found, size skipped")
            continue
        ref_mc = np.median(R["rnd_density"]["mc"])
        ref_sr = np.median(R["rnd_density"]["sr"])
        rows.append({"size": n, "draws": len(F),
                     "memory_capacity": float(np.median(R["bio_norank"]["mc"])),
                     "memory_capacity_random": float(ref_mc),
                     "memory_capacity_ratio": float(np.median(R["bio_norank"]["mc"]) / ref_mc),
                     "sequence_recall_ratio": (float(np.median(R["bio_norank"]["sr"]) / ref_sr)
                                               if ref_sr > 0 else None),
                     "memory_capacity_ratio_ranked_weights": float(np.median(R["bio_rank"]["mc"]) / ref_mc),
                     "memory_capacity_ratio_to_degree_rewired":
                         float(np.median(R["bio_norank"]["mc"]) / np.median(R["deg_rewired"]["mc"])),
                     "echo_state_property_fraction": float(np.mean(esp)),
                     "fraction_nodes_on_cycle": float(np.median([f["cyc_frac"] for f in F])),
                     "largest_scc_fraction": float(np.median([f["scc_frac"] for f in F])),
                     "reciprocity": float(np.median([f["reciprocity"] for f in F])),
                     "density": float(np.median([f["density"] for f in F]))})
        print(f"  size {n}: memory capacity ratio {rows[-1]['memory_capacity_ratio']:.3f}, "
              f"fraction on cycle {rows[-1]['fraction_nodes_on_cycle']:.2f}", flush=True)
    return rows


def feedback_test(name, W0, sizes, instances):
    """Memory capacity ratio and cycle fraction per backward-edge probability q."""
    mcd = mc_data(np.random.default_rng(stable_seed(name, 1)))
    out = {}
    for n in sizes:
        pts = {q: {"ratio": [], "cyc": []} for q in QS}
        for inst in range(instances):
            rng = np.random.default_rng(stable_seed(name, 50_000 * n + inst))
            B = A8.random_connected_subgraph(W0, n, rng)
            if B is None:
                continue
            W = rng.uniform(-1, 1, B.shape)
            Win = rng.uniform(-1, 1, (n, 1))
            rank = rng.permutation(n)
            for q in QS:
                T = orient(B, rank, q, np.random.default_rng(stable_seed(name, 1000 * inst + int(q * 100))))
                R = A1.match_density(W, int(T.sum()), rng)
                k = 0
                while spectral_radius(R) < SR_EPS and k < 200:
                    k += 1
                    R = A1.match_density(W, int(T.sum()), rng)
                mc = np.nansum(memory_capacity(scale_to_sr(np.where(T != 0, W, 0.0), 0.99)[0], Win, mcd, 1e-5)[4:])
                ref = np.nansum(memory_capacity(scale_to_sr(np.where(R != 0, W, 0.0), 0.99)[0], Win, mcd, 1e-5)[4:])
                pts[q]["ratio"].append(float(mc / ref))
                pts[q]["cyc"].append(feats(T)["cyc_frac"])
        out[str(n)] = {str(q): {"memory_capacity_ratio": float(np.median(p["ratio"])),
                                "fraction_nodes_on_cycle": float(np.median(p["cyc"]))}
                       for q, p in pts.items() if p["ratio"]}
    return out


def inhibition_test(name, W0, sizes, instances):
    """Absolute memory capacity with a growing share of negative edges."""
    mcd = mc_data(np.random.default_rng(stable_seed(name, 1)))
    out = {}
    for n in sizes:
        mc = {f: [] for f in FRACTIONS}
        for inst in range(instances):
            rng = np.random.default_rng(stable_seed(name, 70_000 * n + inst))
            B = A8.random_connected_subgraph(W0, n, rng)
            if B is None:
                continue
            r, c = np.nonzero(B)
            order = rng.permutation(len(r))
            M = np.where(B != 0, np.abs(rng.uniform(-1, 1, B.shape)), 0.0)
            Win = rng.uniform(-1, 1, (n, 1))
            for f in FRACTIONS:
                S = M.copy()
                sel = order[: int(round(f * len(r)))]
                S[r[sel], c[sel]] *= -1
                mc[f].append(float(np.nansum(memory_capacity(scale_to_sr(S, 0.99)[0], Win, mcd, 1e-5)[4:])))
        out[str(n)] = {str(f): float(np.median(v)) for f, v in mc.items() if v}
    return out


def main():
    p = argparse.ArgumentParser(description="Profile a directed network as a reservoir.")
    p.add_argument("--input", required=True, help="edge list (.csv, .tsv) or matrix (.npy, .npz)")
    p.add_argument("--name", help="network name, which also seeds the random draws (default: file name)")
    p.add_argument("--out", default="reservoirrx_results", help="output folder")
    p.add_argument("--sizes", type=int, nargs="+", default=A8.SIZES, help="subgraph sizes")
    p.add_argument("--instances", type=int, default=20, help="subgraphs per size")
    p.add_argument("--feedback-test", action="store_true", help="redraw edge directions (10 draws per size)")
    p.add_argument("--inhibition-test", action="store_true", help="add inhibitory edges (10 draws per size)")
    a = p.parse_args()

    name = a.name or os.path.splitext(os.path.basename(a.input))[0]
    W = read_network(a.input)
    idx = largest_wcc(W)
    W0 = W[np.ix_(idx, idx)]
    sizes = [n for n in sorted(a.sizes) if n <= len(W0)]
    print(f"{name}: {len(W)} nodes, {len(W0)} in the largest connected component, sizes {sizes}")
    if not sizes:
        raise SystemExit("the network is smaller than every requested size")

    result = {"name": name, "nodes": int(len(W)), "nodes_in_largest_component": int(len(W0)),
              "comparison": compare_with_random(name, W0, sizes, a.instances)}
    if a.feedback_test:
        print("  feedback test", flush=True)
        result["feedback_test"] = feedback_test(name, W0, sizes, 10)
    if a.inhibition_test:
        print("  inhibition test", flush=True)
        result["inhibition_test"] = inhibition_test(name, W0, sizes, 10)

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, f"{name}_profile.json"), "w") as fh:
        json.dump(result, fh, indent=1)
    if result["comparison"]:
        with open(os.path.join(a.out, f"{name}_profile.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(result["comparison"][0]))
            w.writeheader()
            w.writerows(result["comparison"])
    print(f"written to {a.out}/{name}_profile.csv and .json")


if __name__ == "__main__":
    main()
