"""Does recurrence explain the arm-8 class order?

Regenerates the exact arm-8 subgraphs (same seeds, same draw order) and
measures their structure; no reservoir is rerun. Per subgraph:
  cyc_frac     fraction of nodes on a feedback cycle (in a strongly connected
               component of size > 1, or carrying a self-loop)
  scc_frac     size of the largest strongly connected component / n
  reciprocity  fraction of off-diagonal links that are reciprocated
  density      links / n^2
Per network and size: medians over the 20 instances, joined to the arm-8
ratio MC(bio_norank) / MC(rnd_density). Spearman per size, partial Spearman
given density, and a pooled fit across sizes.
"""
import os, sys, json
import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as cg
from scipy.stats import spearmanr, rankdata, t as tdist
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6_common import ROOT, stable_seed
import v6_arm8_sizecurve as A8

INST = 20


def feats(B):
    A = B != 0; n = len(A)
    k, lab = cg.connected_components(sp.csr_matrix(A), directed=True, connection="strong")
    sz = np.bincount(lab)
    on = (sz[lab] > 1) | np.diag(A)
    off = A & ~np.eye(n, dtype=bool)
    return {"cyc_frac": float(on.mean()), "scc_frac": float(sz.max() / n),
            "reciprocity": float((off & off.T).sum() / max(1, off.sum())),
            "density": float(A.mean())}


def pspear(x, y, z):
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    def res(a):
        M = np.vstack([rz, np.ones_like(rz)]).T
        return a - M @ np.linalg.lstsq(M, a, rcond=None)[0]
    r = np.corrcoef(res(rx), res(ry))[0, 1]; n = len(x)
    tt = r * np.sqrt((n - 3) / max(1e-12, 1 - r * r))
    return float(r), float(2 * tdist.sf(abs(tt), n - 3))


def main():
    from v6_native_set import load_networks_native
    from v6_common import spectral_radius, SR_EPS
    nets, _ = load_networks_native(verbose=False)
    nets = {n: v for n, v in nets.items() if spectral_radius(v[1].adjacency) > SR_EPS}
    nets.update(A8.load_new_crns())
    S = json.load(open(os.path.join(ROOT, "biorc_v6_analysis", "v6_arm8_summary.json")))["per_network"]
    rows = []
    for name, (dom, net) in nets.items():
        W0 = net.adjacency
        for n in A8.SIZES:
            if len(W0) < n or name not in S.get(str(n), {}):
                continue
            F = []
            for inst in range(INST):
                rng = np.random.default_rng(stable_seed(name, 10_000 * n + inst))
                B = A8.random_connected_subgraph(W0, n, rng)
                if B is not None:
                    F.append(feats(B))
            f = {k: float(np.median([x[k] for x in F])) for k in F[0]}
            rows.append({"name": name, "domain": dom, "n": n,
                         "ratio": S[str(n)][name]["mc_norank"],
                         "ratio_sr": S[str(n)][name]["sr_norank"], **f})
    out = {"rows": rows, "by_size": {}, "pooled": {}}
    for n in A8.SIZES:
        R = [r for r in rows if r["n"] == n]
        if len(R) < 6:
            continue
        y = np.array([r["ratio"] for r in R]); d = np.array([r["density"] for r in R])
        o = {"n_networks": len(R)}
        for k in ["cyc_frac", "scc_frac", "reciprocity", "density"]:
            x = np.array([r[k] for r in R])
            rho, p = spearmanr(x, y)
            o[k] = {"rho": float(rho), "p": float(p),
                    "partial_given_density": None if k == "density" else pspear(x, y, d)}
        out["by_size"][str(n)] = o
    # pooled: rank within size, then correlate
    yr, xr = [], {k: [] for k in ["cyc_frac", "scc_frac", "reciprocity", "density"]}
    for n in A8.SIZES:
        R = [r for r in rows if r["n"] == n]
        if len(R) < 6:
            continue
        yr += list(rankdata([r["ratio"] for r in R]) / len(R))
        for k in xr:
            xr[k] += list(rankdata([r[k] for r in R]) / len(R))
    for k, v in xr.items():
        rho, p = spearmanr(v, yr)
        out["pooled"][k] = {"rho": float(rho), "p": float(p), "n_points": len(yr)}
    os.makedirs(os.path.join(ROOT, "biorc_v6_analysis"), exist_ok=True)  # release: ensure output dir
    json.dump(out, open(os.path.join(ROOT, "biorc_v6_analysis", "v6_arm8_recurrence.json"), "w"), indent=1)
    for n, o in out["by_size"].items():
        print(f"n={n:>3} (N={o['n_networks']}) " + "  ".join(
            f"{k} rho {o[k]['rho']:+.2f} p {o[k]['p']:.3g}"
            + (f" [partial {o[k]['partial_given_density'][0]:+.2f} p {o[k]['partial_given_density'][1]:.3g}]"
               if o[k]["partial_given_density"] else "") for k in ["cyc_frac", "scc_frac", "reciprocity", "density"]))
    print("pooled (within-size ranks):", {k: (round(v["rho"], 2), f"{v['p']:.2g}") for k, v in out["pooled"].items()})
    print("class medians of cyc_frac at n=32:",
          {c: round(float(np.median([r["cyc_frac"] for r in rows if r["n"] == 32 and r["domain"] == c])), 2)
           for c in ["brain", "crn", "signaling", "grn"]})


if __name__ == "__main__":
    main()
