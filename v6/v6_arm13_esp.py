"""v6 ARM 13 - echo state property on the reservoirs of the size-matched comparison.

The same subgraphs and weights as arm 10 (same seeds and draw order) are tested in the memory
setting (radius .99, input 1e-5, bias 1) for Bio(no-rank), the random reference and, with the
signs changed, all-positive and half-negative versions. The nonlinear setting (radius .9, leak .3,
unit input, no bias) is tested on the measured magnitudes, all-positive and half-negative.
"""
import os, sys, json, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6_common import np, stable_seed, scale_to_sr, ROOT
import v6_arm1_damicelli as A1
import v6_arm8_sizecurve as A8
from v6_v7set import load_networks_v7
from v6_esp import esp_test

OUT = os.path.join(ROOT, "biorc_v6_arm13_esp"); T = 1000; INST = 20
NETS = None


def half_negative(M, rng):
    r, c = np.nonzero(M); S = M.copy()
    sel = rng.permutation(len(r))[: len(r) // 2]; S[r[sel], c[sel]] *= -1
    return S


def job(name):
    path = os.path.join(OUT, "parts", f"{name}.json")
    if os.path.exists(path):
        return name, "skip"
    t0 = time.time(); dom, net = NETS[name]; W0 = net.adjacency; res = {}
    for n in A8.SIZES:
        if len(W0) < n:
            continue
        rows = {}
        for inst in range(INST):
            rng = np.random.default_rng(stable_seed(name, 10_000 * n + inst))
            B = A8.random_connected_subgraph(W0, n, rng)
            if B is None:
                continue
            W = rng.uniform(-1, 1, B.shape); Win = rng.uniform(-1, 1, (n, 1)); rng.uniform(-1, 1, (n, 2))
            Rd = A1.build("rnd_density", B, W, rng); Rs, nil = scale_to_sr(Rd, 0.99); k = 0
            while nil and k < 200:
                k += 1; Rd = A1.build("rnd_density", B, W, rng); Rs, nil = scale_to_sr(Rd, 0.99)
            t = np.random.default_rng(stable_seed(name, 130_000 * n + inst))
            u = t.uniform(-0.5, 0.5, (T, 1))
            M = np.where(B != 0, np.abs(W), 0.0); Mb = np.abs(B)
            mem = {"bio_norank": np.where(B != 0, W, 0.0), "random": Rd, "mem_allpos": M, "mem_halfneg": half_negative(M, t)}
            non = {"non_allpos": Mb, "non_halfneg": half_negative(Mb, t)}
            for c, X in mem.items():
                rows.setdefault(c, []).append(esp_test(scale_to_sr(X, 0.99)[0], Win, u * 1e-5, 1.0, 1.0, t))
            for c, X in non.items():
                rows.setdefault(c, []).append(esp_test(scale_to_sr(X, 0.9)[0], Win, u, 0.3, 0.0, t))
        res[str(n)] = rows
    json.dump({"name": name, "domain": dom, "sizes": res}, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
    return name, f"{time.time() - t0:.0f}s"


if __name__ == "__main__":
    os.makedirs(os.path.join(OUT, "parts"), exist_ok=True)
    NETS = load_networks_v7(verbose=True)
    NETS = {k: v for k, v in NETS.items() if len(v[1].adjacency) >= 16}
    names = sorted(NETS, key=lambda k: -len(NETS[k][1].adjacency))
    with Pool(6) as pool:
        for i, (nm, msg) in enumerate(pool.imap_unordered(job, names), 1):
            print(f"[arm13] {i}/{len(names)} {nm} {msg}", flush=True)
    summ = {}
    for nm in names:
        P = json.load(open(os.path.join(OUT, "parts", f"{nm}.json")))
        for n, rows in P["sizes"].items():
            for c, L in rows.items():
                s = summ.setdefault(c, {"draws": 0, "converged": 0, "washout_below_1e-3": 0, "t": [], "fails": []})
                for r in L:
                    s["draws"] += 1; s["converged"] += r["converged"]
                    s["washout_below_1e-3"] += (r["d_washout"] < 1e-3)
                    if r["t_conv"]:
                        s["t"].append(r["t_conv"])
                    if not r["converged"]:
                        s["fails"].append([nm, P["domain"], n, r["d_end"]])
    for s in summ.values():
        s["t_conv_median"] = float(np.median(s["t"])) if s["t"] else None
        s["t_conv_max"] = int(max(s["t"])) if s["t"] else None
        del s["t"]; s["n_fails"] = len(s["fails"]); s["fails"] = s["fails"][:40]
    json.dump(summ, open(os.path.join(ROOT, "biorc_v6_analysis", "v6_arm13_summary.json"), "w"), indent=1)
    print("[arm13] DONE", flush=True)
