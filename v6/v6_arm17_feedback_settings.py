"""v6 ARM 17 - the direction-redrawing test of arm 12 under five further settings (2026-11-29).
Reads the v6 code and data, writes only to biorc_v6_arm17_feedback_settings.

Same subgraphs, weights, node order, redrawn directions and density-matched random references as
arm 12 (same seeds and the same order of random calls). Memory capacity over delays 5-100 at
spectral radius 0.99, 0.95 and 0.9, each with the bias of 1 and without a bias. The value at 0.99
with the bias is the setting of the paper and is compared with the stored arm 12 ratio.

    python v6_arm17_feedback_settings.py [pilot] [--workers N]
"""
import os, sys, json, time, argparse
from multiprocessing import Pool
sys.dont_write_bytecode = True
V6 = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(V6)
sys.path.insert(0, V6); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v6_common as C
from v6_common import np, stable_seed, spectral_radius, mc_data, SR_EPS
import v6_arm1_damicelli as A1
import v6_arm8_sizecurve as A8
import v6_arm9_recurrence_causal as A9
from v6_arm8_recurrence import feats
import v6_arm15_review_checks as R15

OUT = os.path.join(ROOT, "biorc_v6_arm17_feedback_settings")
SET = [(r, b) for r in (0.99, 0.95, 0.9) for b in (1.0, 0.0)]
NETS = None; SUB = "parts"


def mc_all(Wc, Win1, mcd):
    rho = spectral_radius(Wc)
    return {f"{r}_{int(b)}": R15.lag_r2(Wc * (r / rho) if rho > SR_EPS else Wc, Win1, mcd, bias=b)["mc"] for r, b in SET}


def job(name):
    p = os.path.join(OUT, SUB, f"{name}.json")
    if os.path.exists(p): return name, "skip"
    t0 = time.time(); dom, net = NETS[name]; W0 = net.adjacency
    mcd = mc_data(np.random.default_rng(stable_seed(name, 1))); res = {}
    for n in A9.SIZES:
        if len(W0) < n: continue
        pts = []
        for inst in range(10):
            rng = np.random.default_rng(stable_seed(name, 50_000 * n + inst))
            B = A8.random_connected_subgraph(W0, n, rng)
            if B is None: continue
            W = rng.uniform(-1, 1, B.shape)
            Win1 = rng.uniform(-1, 1, (n, 1)); Win2 = rng.uniform(-1, 1, (n, 2))
            rank = rng.permutation(n)
            tops = [("orig", (B != 0).astype(float))] + [
                (q, A9.orient(B, rank, q, np.random.default_rng(stable_seed(name, 1000 * inst + int(q * 100)))))
                for q in A9.QS]
            for q, T in tops:
                L = int(T.sum())
                Rm = A1.match_density(W, L, rng); k = 0
                while spectral_radius(Rm) < SR_EPS and k < 200:
                    k += 1; Rm = A1.match_density(W, L, rng)
                ref = mc_all(np.where(Rm != 0, W, 0.0), Win1, mcd)
                Wc = np.where(T != 0, W, 0.0)
                pts.append({"inst": inst, "q": q, "nilpotent": bool(spectral_radius(Wc) < SR_EPS),
                            "cyc_frac": feats(T)["cyc_frac"], "links": L, "mc": mc_all(Wc, Win1, mcd), "ref": ref})
        res[str(n)] = pts
    json.dump({"name": name, "domain": dom, "sizes": res, "seconds": round(time.time() - t0, 1)}, open(p + ".tmp", "w"))
    os.replace(p + ".tmp", p)
    return name, f"{time.time() - t0:.0f}s"


def check(name):
    """Largest difference between the ratio at the setting of the paper and the stored arm 12 ratio."""
    a = json.load(open(os.path.join(OUT, SUB, f"{name}.json")))
    b = json.load(open(os.path.join(ROOT, "biorc_v6_arm12_causal_v7", "parts", f"{name}.json")))
    dev = 0.0
    for s, pts in a["sizes"].items():
        old = b["sizes"][s]; assert len(old) == len(pts)
        for x, y in zip(pts, old):
            assert x["inst"] == y["inst"] and x["q"] == y["q"] and x["links"] == y["links"] and x["cyc_frac"] == y["cyc_frac"]
            dev = max(dev, abs(x["mc"]["0.99_1"] / x["ref"]["0.99_1"] - y["mc_ratio"]))
    return dev


def main():
    global NETS, SUB
    ap = argparse.ArgumentParser(); ap.add_argument("mode", nargs="?", default="run"); ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args(); pilot = a.mode == "pilot"; SUB = "pilot" if pilot else "parts"
    os.makedirs(os.path.join(OUT, SUB), exist_ok=True)
    from v6_v7set import load_networks_v7
    nets = load_networks_v7(verbose=False)
    NETS = {n: v for n, v in nets.items() if len(v[1].adjacency) >= min(A9.SIZES)}
    names = sorted(NETS, key=lambda nm: -len(NETS[nm][1].adjacency))
    if pilot:
        for nm in (names[len(names) // 2], names[-1]):
            print(job(nm), "deviation from arm 12:", check(nm), flush=True)
        return
    json.dump({"script": os.path.basename(__file__), "md5": C.file_md5(os.path.abspath(__file__)), "settings": SET,
               "qs": A9.QS, "sizes": A9.SIZES, "networks": {n: NETS[n][0] for n in names}, "workers": a.workers,
               "started": time.strftime("%F %T")}, open(os.path.join(OUT, "meta.json"), "w"), indent=1)
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(job, names, chunksize=1), 1):
            print(f"[arm17] {i:3d}/{len(names)} {r[0]:40s} {r[1]}  total {(time.time() - t0) / 60:.1f} min", flush=True)
    print("[arm17] largest deviation from arm 12:", max(check(nm) for nm in names), flush=True)
    open(os.path.join(OUT, "DONE"), "w").write(time.strftime("%F %T"))
    print("[arm17] DONE", flush=True)


if __name__ == "__main__":
    main()
