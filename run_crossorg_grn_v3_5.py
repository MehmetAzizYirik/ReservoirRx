"""
V3-5  Cross-organism GRN de-confounding (reviewer R3 / roadmap item 8).

The 10 "GRN" networks are largely one E. coli RegulonDB network sliced into
partitions, plus a STRING proxy — not 10 independent corroborations, which
undercuts both the anti-cherry-picking defence and the "7/10 improve"
robustness claim. Independent, non-E.coli GRNs are added here and run through
the same dual-null k-fold machinery as V3-7 at matched N=200, to see whether the
GRN result is E.coli-specific or generalises across organisms:

  * TRRUST v2  human  (grnpedia.org)  -- ~2900 TF/target genes, signed
  * TRRUST v2  mouse  (grnpedia.org)  -- ~2400 TF/target genes, signed
  * plus every existing E. coli / yeast GRN from load_all_networks, tagged by
    organism, with the full RegulonDB net reported apart from its partitions

Machinery is reused verbatim from V2 (scale_to_target, run_esn,
make_random_density_matched, make_surrogate_degree_preserving), so results
compose with V2 / V3-7; new here are only the TRRUST loaders and the organism
grouping.

Writes biorc_v3_5_crossorg_grn/crossorg.json, cited in the manuscript as V3-5.

Usage:  nohup python run_crossorg_grn_v3_5.py > crossorg_v3_5.log 2>&1 &
"""
from __future__ import annotations
import os, sys, json, time, argparse, urllib.request
from collections import defaultdict
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from networks.biological import BioNetwork
from run_fair_strategies import load_all_networks, scale_to_target
from run_damicelli import make_surrogate_degree_preserving
from run_damicelli_aligned import make_random_density_matched, run_esn
from tasks.benchmarks import (
    generate_narma10, generate_mackey_glass,
    generate_lorenz, generate_channel_equalization,
)

TASK_FACTORY = {
    "NARMA-10":     generate_narma10,
    "Mackey-Glass": generate_mackey_glass,
    "Lorenz":       generate_lorenz,
    "Channel-EQ":   generate_channel_equalization,
}

# release: same cache as networks/quantitative.py (override with BIORC_CACHE)
CACHE = os.path.expanduser(os.environ.get("BIORC_CACHE", "~/.biorc_cache"))
TRRUST_URL = "https://www.grnpedia.org/trrust/data/trrust_rawdata.{organism}.tsv"
MODE_WEIGHT = {"Activation": 1.0, "Repression": -1.0, "Unknown": 1.0}


def _download_trrust(organism: str) -> str:
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"trrust_rawdata.{organism}.tsv")
    if os.path.exists(path) and os.path.getsize(path) > 1000:
        return path
    url = TRRUST_URL.format(organism=organism)
    print(f"  [trrust] downloading {organism} -> {path}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "biorc/1.0"})
    with urllib.request.urlopen(req, timeout=90) as r:
        data = r.read().decode("utf-8", "replace")
    with open(path, "w") as f:
        f.write(data)
    return path


def load_trrust_grn(organism: str) -> BioNetwork:
    """Signed directed GRN from TRRUST v2. Row=TF (source), col=target."""
    path = _download_trrust(organism)
    edges = []          # (tf, target, weight)
    nodes = {}          # symbol -> index
    with open(path) as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            tf, tgt, mode = parts[0], parts[1], parts[2]
            for s in (tf, tgt):
                if s not in nodes:
                    nodes[s] = len(nodes)
            edges.append((tf, tgt, MODE_WEIGHT.get(mode, 1.0)))
    n = len(nodes)
    W = np.zeros((n, n), dtype=float)
    for tf, tgt, w in edges:
        W[nodes[tf], nodes[tgt]] = w           # last write wins (rare dup TF->tgt)
    names = [None] * n
    for s, i in nodes.items():
        names[i] = s
    return BioNetwork(
        name=f"trrust_{organism}", category="grn", adjacency=W,
        node_names=names, source="TRRUST v2 (grnpedia.org)",
        description=f"{organism} TF-gene GRN, {len(edges)} edges, {n} genes")


def organism_of(name: str, net) -> str:
    n = name.lower()
    if n.startswith("trrust_human"):        return "human"
    if n.startswith("trrust_mouse"):         return "mouse"
    if "yeast" in n:                          return "yeast"
    if "string" in n:                         return "string_proxy"
    return "ecoli"   # regulondb_*, ecoli_grn, curated subset


def is_regulondb_partition(name: str) -> bool:
    """True for the functional-subnetwork slices of the single RegulonDB net."""
    n = name.lower()
    return n.startswith("regulondb_") and "full" not in n and n != "regulondb_ecoli"


def bootstrap_ci(vals, n_boot=2000, seed=0):
    vals = np.asarray([v for v in vals if v == v], dtype=float)
    if len(vals) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = [np.mean(rng.choice(vals, len(vals), replace=True)) for _ in range(n_boot)]
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--srs", type=float, nargs="+", default=[0.5, 0.9, 1.1, 1.3])
    p.add_argument("--size", type=int, default=200)
    p.add_argument("--n_splits", type=int, default=20)
    p.add_argument("--n_samples", type=int, default=3000)
    p.add_argument("--leak", type=float, default=0.3)
    p.add_argument("--ridge", type=float, default=1e-6)
    p.add_argument("--tasks", nargs="+",
                   default=["NARMA-10", "Mackey-Glass", "Lorenz", "Channel-EQ"])
    p.add_argument("--output_dir", default="./biorc_v3_5_crossorg_grn")
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("=" * 72)
    print("  V3-5 CROSS-ORGANISM GRN de-confounding (dual null, k-fold)")
    print(f"  size={args.size}  n_splits={args.n_splits}  srs={args.srs}")
    print(f"  tasks={args.tasks}  leak={args.leak}  ridge={args.ridge}")
    print("=" * 72, flush=True)

    print("\n[1] Loading GRN networks", flush=True)
    grn_nets = {}   # name -> BioNetwork

    # E. coli / yeast / STRING GRNs already in the V2 loader
    all_nets = load_all_networks(skip_databases=False, skip_brain=True, min_size=10)
    for name, (dom, net, raw) in all_nets.items():
        if dom == "grn":
            grn_nets[name] = net
    print(f"  existing GRN nets: {sorted(grn_nets)}", flush=True)

    # cross-organism additions
    for org in ("human", "mouse"):
        try:
            net = load_trrust_grn(org)
            grn_nets[f"trrust_{org}"] = net
            print(f"  + trrust_{org}: {net.n_nodes} nodes, {net.n_edges} edges", flush=True)
        except Exception as e:
            print(f"  ! trrust_{org} failed: {e}", flush=True)

    org_map = {name: organism_of(name, net) for name, net in grn_nets.items()}
    part_map = {name: is_regulondb_partition(name) for name in grn_nets}
    print(f"  organisms present: {sorted(set(org_map.values()))}", flush=True)
    n_org = len(set(org_map.values()))

    # results[sr][name][null] = list of CCI over splits
    results = defaultdict(lambda: defaultdict(lambda: {"density": [], "degree": []}))
    total = len(grn_nets) * len(args.srs) * args.n_splits
    count, t0 = 0, time.time()
    print(f"\n[2] {total} (net x sr x split) cells, each x {len(args.tasks)} tasks x 3 reservoirs",
          flush=True)

    for idx, (name, net) in enumerate(grn_nets.items()):
        for sr in args.srs:
            for split in range(args.n_splits):
                seed_s = 1000 + split
                tasks = {t: TASK_FACTORY[t](args.n_samples, seed=seed_s)
                         for t in args.tasks}
                rng = np.random.default_rng(42 + split * 7 + int(sr * 1000))
                try:
                    scaled = scale_to_target(net, args.size, rng)
                    Wb = scaled.adjacency
                except Exception as e:
                    print(f"  scale fail {name}@{sr}: {e}", flush=True)
                    continue
                n_eff = Wb.shape[0]
                density = float((Wb != 0).sum() / (n_eff * n_eff))
                W_in = rng.uniform(-1, 1, (n_eff, 1))
                try:
                    W_deg = make_surrogate_degree_preserving(
                        scaled, np.random.default_rng(seed_s + 1)).adjacency
                except Exception:
                    W_deg = Wb
                W_rand = make_random_density_matched(
                    n_eff, density, np.random.default_rng(seed_s + 2))

                r_density, r_degree = [], []
                for t, tdata in tasks.items():
                    b = run_esn(Wb, W_in, tdata, sr=sr, leak=args.leak,
                                ridge=args.ridge, activation="tanh")
                    rd = run_esn(W_rand, W_in, tdata, sr=sr, leak=args.leak,
                                 ridge=args.ridge, activation="tanh")
                    dg = run_esn(W_deg, W_in, tdata, sr=sr, leak=args.leak,
                                 ridge=args.ridge, activation="tanh")
                    if b and b == b:
                        if rd == rd:
                            r_density.append(rd / b)
                        if dg == dg:
                            r_degree.append(dg / b)
                if r_density:
                    results[sr][name]["density"].append(float(np.mean(r_density)))
                if r_degree:
                    results[sr][name]["degree"].append(float(np.mean(r_degree)))
                count += 1
                if count % 100 == 0:
                    el = time.time() - t0
                    eta = el / (count / total) - el if count else 0
                    print(f"  [{count}/{total}] {count/total*100:.0f}%  ETA {eta/60:.1f}min",
                          flush=True)
        print(f"  ...done {name} ({idx+1}/{len(grn_nets)})", flush=True)

    elapsed = time.time() - t0
    print(f"\n[3] done in {elapsed/60:.1f} min", flush=True)

    out = {"config": {"srs": args.srs, "size": args.size, "n_splits": args.n_splits,
                      "tasks": args.tasks, "leak": args.leak, "ridge": args.ridge,
                      "nulls": ["density-matched ER", "degree-preserving rewire"],
                      "organisms": sorted(set(org_map.values())),
                      "provenance": "V2/V3-7 machinery; cross-organism GRN de-confound"},
           "per_network": {}, "per_organism": {}, "grn_pooled": {}}

    for sr in args.srs:
        srk = f"{sr:g}"
        by_org = defaultdict(lambda: {"density": [], "degree": []})
        indep = {"density": [], "degree": []}   # one net per organism cluster, as a proxy
        for name, nd in results[sr].items():
            dcci = float(np.mean(nd["density"])) if nd["density"] else float("nan")
            gcci = float(np.mean(nd["degree"])) if nd["degree"] else float("nan")
            out["per_network"].setdefault(name, {})[srk] = {
                "organism": org_map[name],
                "is_regulondb_partition": part_map[name],
                "cci_density": dcci, "cci_degree": gcci,
                "split_ci_density": bootstrap_ci(nd["density"]),
                "split_ci_degree": bootstrap_ci(nd["degree"]),
                "n_splits_ok": len(nd["density"])}
            org = org_map[name]
            if dcci == dcci:
                by_org[org]["density"].append(dcci)
            if gcci == gcci:
                by_org[org]["degree"].append(gcci)
        out["per_organism"][srk] = {}
        for org, v in by_org.items():
            out["per_organism"][srk][org] = {
                "median_cci_density": float(np.median(v["density"])) if v["density"] else float("nan"),
                "median_cci_degree": float(np.median(v["degree"])) if v["degree"] else float("nan"),
                "n_networks": len(v["density"])}
        # organism-level pooled GRN (one value per organism -> de-confounded n)
        org_dens = [out["per_organism"][srk][o]["median_cci_density"]
                    for o in out["per_organism"][srk]]
        org_deg = [out["per_organism"][srk][o]["median_cci_degree"]
                   for o in out["per_organism"][srk]]
        out["grn_pooled"][srk] = {
            "median_over_organisms_density": float(np.median(org_dens)),
            "median_over_organisms_degree": float(np.median(org_deg)),
            "n_organisms": len(org_dens)}

    outp = os.path.join(args.output_dir, "crossorg.json")
    with open(outp, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[4] wrote {outp}", flush=True)

    print("\n  Per-organism GRN median CCI (density | degree), per SR:")
    for srk in [f"{s:g}" for s in args.srs]:
        print(f"  -- sr={srk} --")
        for org in sorted(out["per_organism"][srk]):
            v = out["per_organism"][srk][org]
            print(f"    {org:<13} dens={v['median_cci_density']:.3f}"
                  f"  deg={v['median_cci_degree']:.3f}  (n={v['n_networks']})", flush=True)
        gp = out["grn_pooled"][srk]
        print(f"    >> GRN pooled over {gp['n_organisms']} organisms: "
              f"dens={gp['median_over_organisms_density']:.3f} "
              f"deg={gp['median_over_organisms_degree']:.3f}", flush=True)
    print("\n[DONE] V3-5 cross-organism GRN complete.", flush=True)


if __name__ == "__main__":
    main()
