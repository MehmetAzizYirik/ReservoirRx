"""v6 ARM 13b - sensitivity of the echo state test to its threshold and run length.

Same reservoirs, start states and first 1000 input steps as arm 13 (same seeds and draw order).
The run is extended to 3000 steps with extra input from a separate generator, and the first step
at which the relative distance falls below 1e-4, 1e-6 and 1e-8 is stored for every reservoir.
Writes only to biorc_v6_arm13b_esp_sensitivity. Nothing of arm 13 is changed.
"""
import os, sys, json, time
from multiprocessing import Pool
V6 = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, V6)
from v6_common import np, stable_seed, scale_to_sr, ROOT
import v6_arm1_damicelli as A1
import v6_arm8_sizecurve as A8
from v6_v7set import load_networks_v7

OUT = os.path.join(ROOT, "biorc_v6_arm13b_esp_sensitivity"); T = 1000; T_EXT = 3000; INST = 20
THR = (1e-4, 1e-6, 1e-8)
NETS = None


def half_negative(M, rng):
    r, c = np.nonzero(M); S = M.copy()
    sel = rng.permutation(len(r))[: len(r) // 2]; S[r[sel], c[sel]] *= -1
    return S


def esp_long(W, Win, u, u_more, leak, bias, rng):
    n = len(W)
    a, b = rng.uniform(-1, 1, n), rng.uniform(-1, 1, n)      # same two draws as esp_test
    d0 = np.linalg.norm(a - b)
    drive = np.vstack([u, u_more]) @ Win.T + bias
    first = [None] * len(THR); rel_at = {}
    for t in range(len(drive)):
        a = (1 - leak) * a + leak * np.tanh(drive[t] + W @ a)
        b = (1 - leak) * b + leak * np.tanh(drive[t] + W @ b)
        rel = np.linalg.norm(a - b) / d0
        for i, th in enumerate(THR):
            if first[i] is None and rel < th:
                first[i] = t + 1
        if t + 1 in (100, 500, 1000, 3000):
            rel_at[t + 1] = float(rel)
        if first[-1] is not None and t + 1 >= 1000:
            rel_at.setdefault(3000, float(rel)); break
    return {"first": first, "rel": rel_at}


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
            x = np.random.default_rng(stable_seed(name, 131_000 * n + inst))
            u_more = x.uniform(-0.5, 0.5, (T_EXT - T, 1))
            M = np.where(B != 0, np.abs(W), 0.0); Mb = np.abs(B)
            mem = {"bio_norank": np.where(B != 0, W, 0.0), "random": Rd, "mem_allpos": M, "mem_halfneg": half_negative(M, t)}
            non = {"non_allpos": Mb, "non_halfneg": half_negative(Mb, t)}
            for c, X in mem.items():
                rows.setdefault(c, []).append(esp_long(scale_to_sr(X, 0.99)[0], Win, u * 1e-5, u_more * 1e-5, 1.0, 1.0, t))
            for c, X in non.items():
                rows.setdefault(c, []).append(esp_long(scale_to_sr(X, 0.9)[0], Win, u, u_more, 0.3, 0.0, t))
        res[str(n)] = rows
    json.dump({"name": name, "domain": dom, "sizes": res}, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
    return name, f"{time.time() - t0:.0f}s"


if __name__ == "__main__":
    os.makedirs(os.path.join(OUT, "parts"), exist_ok=True)
    NETS = load_networks_v7(verbose=False)
    NETS = {k: v for k, v in NETS.items() if len(v[1].adjacency) >= 16}
    names = sorted(NETS, key=lambda k: -len(NETS[k][1].adjacency))
    with Pool(6) as pool:
        for i, (nm, msg) in enumerate(pool.imap_unordered(job, names), 1):
            print(f"[arm13b] {i}/{len(names)} {nm} {msg}", flush=True)
    summ = {}
    for nm in names:
        P = json.load(open(os.path.join(OUT, "parts", f"{nm}.json")))
        for n, rows in P["sizes"].items():
            for c, L in rows.items():
                s = summ.setdefault(c, {"draws": 0, "pass": {}, "median_steps": {}, "max_steps": {}, "_t": {str(th): [] for th in THR}})
                s["draws"] += len(L)
                for r in L:
                    for th, f in zip(THR, r["first"]):
                        if f is not None:
                            s["_t"][str(th)].append(f)
    for c, s in summ.items():
        for th in THR:
            ts = np.array(s["_t"][str(th)])
            for lim in (200, 500, 1000, 3000):
                s["pass"][f"thr{th:g}_within{lim}"] = int((ts <= lim).sum())
            s["median_steps"][f"{th:g}"] = float(np.median(ts)) if len(ts) else None
            s["max_steps"][f"{th:g}"] = int(ts.max()) if len(ts) else None
        del s["_t"]
    json.dump(summ, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1)); print("[arm13b] DONE", flush=True)
