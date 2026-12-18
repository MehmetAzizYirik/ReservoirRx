"""SIGNOR node-removal test. Reads the v6 code and data, writes only to biorc_signor_ko."""
import os, sys, json, time, resource
from multiprocessing import Pool
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "v6"))
sys.path.insert(0, ROOT)
from v6_common import np, stable_seed, spectral_radius, scale_to_sr, mc_data, memory_capacity, SR_EPS
from v6_native_set import largest_wcc
from v6_v7set import signor_selection, EXTRA
from scipy.sparse.csgraph import connected_components

OUT = os.path.join(ROOT, "biorc_signor_ko")
DRAWS = 20; WORKERS = 6; MIN_AVAIL_GB = 3.0; WORKER_AS_GB = 3


def mem_avail_gb():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable"):
            return int(l.split()[1]) / 1048576
    return 99.0


def limit():
    resource.setrlimit(resource.RLIMIT_AS, (WORKER_AS_GB * 2**30, WORKER_AS_GB * 2**30))


def load(p):
    z = np.load(os.path.join(EXTRA, "signaling", p["saved"]), allow_pickle=True)
    idx = largest_wcc(z["W"])
    return (z["W"][np.ix_(idx, idx)].astype(float), z["node_names"][idx].tolist(),
            z["node_ids"][idx].tolist(), z["node_types"][idx].tolist())


def node_table(W, names, ids, types):
    B = W != 0
    _, lab = connected_components(B, directed=True, connection="strong")
    sizes = np.bincount(lab); rows = []
    for k in range(len(W)):
        off = B.copy(); np.fill_diagonal(off, False)
        rows.append({"index": k, "name": str(names[k]), "id": str(ids[k]), "type": str(types[k]),
                     "in_degree": int(off[k, :].sum()), "out_degree": int(off[:, k].sum()),
                     "self_loop": bool(B[k, k]), "on_cycle": bool(sizes[lab[k]] > 1 or B[k, k])})
    return rows


def mc(Ws, Win, d):
    return float(np.nansum(memory_capacity(Ws, Win, d, 1e-5)[4:]))


def job(a):
    p, draws, outdir = a
    name = p["slug"]; path = os.path.join(outdir, f"{name}.json")
    if os.path.exists(path):
        return name, "skip", 0
    while mem_avail_gb() < MIN_AVAIL_GB:
        time.sleep(30)
    t0 = time.time(); W0, names, ids, types = load(p); n = len(W0); B = W0 != 0
    d = mc_data(np.random.default_rng(stable_seed(name + "#ko", 1)))
    res = {"random": [], "signor": []}
    for draw in range(draws):
        rng = np.random.default_rng(stable_seed(name + "#ko", 1000 + draw))
        U = rng.uniform(-1, 1, W0.shape); Win = rng.uniform(-1, 1, (n, 1))
        arms = {"random": np.where(B, U, 0.0), "signor": np.where(B, np.abs(U) * np.sign(W0), 0.0)}
        for arm, X in arms.items():
            r = spectral_radius(X)
            if r < SR_EPS:
                res[arm].append({"draw": draw, "nilpotent": True}); continue
            c = 0.99 / r; rec = {"draw": draw, "intact": mc(X * c, Win, d), "fixed": [], "rescaled": [], "sr_after": []}
            for k in range(n):
                K = X.copy(); K[k, :] = 0.0; K[:, k] = 0.0
                rec["fixed"].append(mc(K * c, Win, d))
                rec["rescaled"].append(mc(scale_to_sr(K, 0.99)[0], Win, d))
                rec["sr_after"].append(float(spectral_radius(K * c)))
            res[arm].append(rec)
    out = {"slug": name, "pathway": p["name"], "n": n, "links": int(B.sum()), "draws": draws,
           "nodes": node_table(W0, names, ids, types), "arms": res,
           "seconds": time.time() - t0, "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    json.dump(out, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
    return name, f"{time.time() - t0:.0f}s", out["peak_rss_mb"]


if __name__ == "__main__":
    chosen, _ = signor_selection()
    pilot = len(sys.argv) > 1 and sys.argv[1] == "pilot"
    outdir = os.path.join(OUT, "pilot" if pilot else "parts")
    assert os.path.abspath(outdir).startswith(OUT + os.sep)
    os.makedirs(outdir, exist_ok=True)
    if pilot:
        big = max(chosen, key=lambda p: p["lcc"]); print("pilot on", big["slug"], big["lcc"], flush=True)
        limit(); print(job((big, 2, outdir)), flush=True)
        o = json.load(open(os.path.join(outdir, big["slug"] + ".json")))
        r = o["arms"]["random"][0]; print("intact", round(r["intact"], 2), "fixed min/med/max", np.round([min(r["fixed"]), np.median(r["fixed"]), max(r["fixed"])], 2))
        W0, *_ = load(big); rng = np.random.default_rng(stable_seed(big["slug"] + "#ko", 1000)); U = rng.uniform(-1, 1, W0.shape); Win = rng.uniform(-1, 1, (len(W0), 1))
        d = mc_data(np.random.default_rng(stable_seed(big["slug"] + "#ko", 1))); X = np.where(W0 != 0, U, 0.0); print("repeat of intact identical", mc(X * .99 / spectral_radius(X), Win, d) == r["intact"])
        on = np.array([x["on_cycle"] for x in o["nodes"]]); f = np.array(r["fixed"]); print("nodes on cycle", int(on.sum()), "of", len(on), "mean fixed on/off", np.round([f[on].mean(), f[~on].mean()], 2))
        sys.exit()
    print("start", time.ctime(), "pathways", len(chosen), "avail GB", round(mem_avail_gb(), 1), flush=True)
    with Pool(WORKERS, initializer=limit) as pool:
        for r in pool.imap_unordered(job, [(p, DRAWS, outdir) for p in chosen], chunksize=1):
            print(r, "avail GB", round(mem_avail_gb(), 1), flush=True)
    print("done", time.ctime(), flush=True)
