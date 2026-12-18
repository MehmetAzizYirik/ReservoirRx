"""v6 ARM 16 - second set of control runs of the pre-submission review (2026-11-29).
Reads the v6 code and data, writes only to biorc_v6_arm16_review_checks2.

Part E  inhibition on the four nonlinear tasks. Same subgraphs, magnitudes, sign order and input
        weights as arm 11. Each sign version with its own scale factor (as in the paper) and with
        the scale factor of the other version. This setting has no bias.
Part F  signed fly connectome. The arm 2 protocol (50 paired repeats on 200 of the 237 hemilineages)
        for the predicted signs, all-positive signs, 20 shuffles of signs across links, the
        predicted signs made uniform within each source hemilineage, and 20 shuffles of those
        signs across source hemilineages.
Part G  class comparison under five further common settings (spectral radius 0.99, 0.95, 0.9, with
        and without the bias). Same draws as arm 10.
Part H  the pharmacy illustration with reference models: random reservoirs of the same size and
        number of links, and linear readouts that see past inputs directly.

    python v6_arm16_review_checks2.py [pilot] [--workers N]
"""
import os, sys, json, time, argparse
from multiprocessing import Pool
sys.dont_write_bytecode = True
V6 = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(V6)
sys.path.insert(0, V6); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v6_common as C
from v6_common import np, stable_seed, spectral_radius, scale_to_sr, mc_data, SR_EPS
import v6_arm1_damicelli as A1
import v6_arm8_sizecurve as A8
import v6_arm15_review_checks as R15

OUT = os.path.join(ROOT, "biorc_v6_arm16_review_checks2")
FR = [0.0, 0.25, 0.5]; SET = [(r, b) for r in (0.99, 0.95, 0.9) for b in (1.0, 0.0)]
NETS = TASKDATA = FLY = None; SUB = "parts"


def write(part, name, obj, t0):
    obj["name"] = name; obj["seconds"] = round(time.time() - t0, 1)
    p = os.path.join(OUT, SUB, part, f"{name}.json")
    json.dump(obj, open(p + ".tmp", "w")); os.replace(p + ".tmp", p)
    return part, name, f"{obj['seconds']:.0f}s"


def done(part, name):
    return os.path.exists(os.path.join(OUT, SUB, part, f"{name}.json"))


def err(W, wi, td, sr):
    from run_damicelli_aligned import run_esn
    v = run_esn(W, wi, td, sr=sr, leak=0.3, ridge=1e-6, washout=100)
    return None if np.isnan(v) else float(v)


# ------------------------------------------------------------------ Part E
def job_e(name):
    if done("E", name): return "E", name, "skip"
    t0 = time.time(); dom, net = NETS[name]; W0 = net.adjacency; res = {}
    for n in (16, 32, 64):
        if len(W0) < n: continue
        recs = []
        for inst in range(10):
            rng = np.random.default_rng(stable_seed(name, 70_000 * n + inst))
            B = A8.random_connected_subgraph(W0, n, rng)
            if B is None: continue
            r_, c_ = np.nonzero(B); order = rng.permutation(len(r_))
            rng.uniform(-1, 1, B.shape); rng.uniform(-1, 1, (n, 1))        # magnitudes and input weights of the memory part
            W1 = rng.uniform(-1, 1, (n, 1)); W2 = rng.uniform(-1, 1, (n, 2))
            S = {}
            for f in FR:
                X = np.abs(B).astype(float); sel = order[: int(round(f * len(r_)))]; X[r_[sel], c_[sel]] *= -1; S[f] = X
            rho = {f: spectral_radius(S[f]) for f in FR}
            rec = {"inst": inst, "rho": {str(f): float(rho[f]) for f in FR}, "own": {}, "scale_of_all_positive": {}, "scale_of_half_negative": {}}
            for t, td in TASKDATA.items():
                wi = W2 if td.train_input.shape[1] == 2 else W1
                rec["own"][t] = {str(f): err(S[f], wi, td, 0.9) for f in FR}
                if min(rho.values()) > SR_EPS:
                    rec["scale_of_all_positive"][t] = {str(f): err(S[f], wi, td, 0.9 * rho[f] / rho[0.0]) for f in (0.25, 0.5)}
                    rec["scale_of_half_negative"][t] = {"0.0": err(S[0.0], wi, td, 0.9 * rho[0.0] / rho[0.5])}
            recs.append(rec)
        res[str(n)] = recs
    return write("E", name, {"domain": dom, "sizes": res}, t0)


# ------------------------------------------------------------------ Part F
def fly_variants():
    z = np.load(os.path.join(C.DATA, "fly", "fly_hemilineage_graph.npz"), allow_pickle=True)
    E, I, U = z["exc"], z["inh"], z["unsigned"]; T = E + I + U; np.fill_diagonal(T, 0)
    sign = np.where(E - I < 0, -1.0, 1.0); mask = T > 0          # T[i, j]: link from source j to target i
    V = {"signed": sign, "positive": np.ones_like(T)}
    r = np.random.default_rng(20261014); ps = sign[mask].copy(); r.shuffle(ps); sh = np.zeros_like(T); sh[mask] = ps
    V["shuffle_of_the_paper"] = sh
    for k in range(20):
        r = np.random.default_rng(stable_seed("fly#linkshuffle", k)); ps = sign[mask].copy(); r.shuffle(ps)
        sh = np.zeros_like(T); sh[mask] = ps; V[f"link_shuffle_{k:02d}"] = sh
    neg = (mask & (sign < 0)).sum(0); tot = mask.sum(0)
    node = np.where(neg * 2 > tot, -1.0, 1.0)                      # majority sign of each source
    V["signed_per_source"] = np.tile(node, (len(T), 1))
    src = np.flatnonzero(tot > 0)
    for k in range(20):
        r = np.random.default_rng(stable_seed("fly#nodeshuffle", k)); s2 = node.copy(); s2[src] = r.permutation(node[src])
        V[f"source_shuffle_{k:02d}"] = np.tile(s2, (len(T), 1))
    return {k: np.where(mask, S * T, 0.0) for k, S in V.items()}


def job_f(tag):
    if done("F", tag): return "F", tag, "skip"
    t0 = time.time(); W = FLY[tag]; res = {t: [] for t in TASKDATA}
    for rep in range(50):
        seed_r = 42 + rep * 1000 + 200
        rng = np.random.default_rng(seed_r)
        idx = rng.choice(len(W), 200, replace=False); idx.sort(); B = W[np.ix_(idx, idx)]     # as scale_to_target
        W_in1 = rng.uniform(-1, 1, (200, 1)); W_in2 = np.random.default_rng(seed_r + 99).uniform(-1, 1, (200, 2))
        for t, td in TASKDATA.items():
            res[t].append(err(B, W_in2 if td.train_input.shape[1] == 2 else W_in1, td, 0.9))
    off = W != 0
    return write("F", tag, {"nrmse": res, "negative_share_of_links": float((W[off] < 0).mean())}, t0)


# ------------------------------------------------------------------ Part G
def job_g(name):
    if done("G", name): return "G", name, "skip"
    t0 = time.time(); dom, net = NETS[name]; W0 = net.adjacency
    mcd = mc_data(np.random.default_rng(stable_seed(name, 1))); res = {}
    for n in A8.SIZES:
        if len(W0) < n: continue
        R = {c: {f"{r}_{int(b)}": [] for r, b in SET} for c in ("bio_norank", "rnd_density")}
        for inst in range(20):
            rng = np.random.default_rng(stable_seed(name, 10_000 * n + inst))
            B, _, _ = R15.subgraph_counted(W0, n, rng)
            if B is None: continue
            W = rng.uniform(-1, 1, B.shape)
            Win1 = rng.uniform(-1, 1, (n, 1)); Win2 = rng.uniform(-1, 1, (n, 2))
            for c in A8.CONDS:
                Wc = A1.build(c, B, W, rng); Ws, nil = scale_to_sr(Wc, 0.99); k = 0
                while nil and c in A1.NULL_REDRAW and k < 200:
                    k += 1; Wc = A1.build(c, B, W, rng); Ws, nil = scale_to_sr(Wc, 0.99)
                if c in R:
                    rho = spectral_radius(Wc)
                    for r, b in SET:
                        R[c][f"{r}_{int(b)}"].append(R15.lag_r2(Wc * (r / rho) if rho > SR_EPS else Wc, Win1, mcd, bias=b)["mc"])
        res[str(n)] = R
    return write("G", name, {"domain": dom, "sizes": res}, t0)


# ------------------------------------------------------------------ Part H
def job_h(_):
    if done("H", "pharma"): return "H", "pharma", "skip"
    t0 = time.time(); name, n = "signor_mtor", 32
    if name not in NETS:
        name = [k for k, v in NETS.items() if v[0] == "signaling" and len(v[1].adjacency) >= 32][0]
    rng = np.random.default_rng(stable_seed(name, 424242))
    B = A8.random_connected_subgraph(NETS[name][1].adjacency, n, rng)
    U = rng.uniform(-1, 1, B.shape); W = scale_to_sr(np.where(B != 0, U, 0.0), 0.9)[0]
    Win = rng.uniform(-1, 1, (n, 1))
    T, LEAK, K = 2400, 0.3, 25; t = np.arange(T)
    u = (0.5 + 0.22 * np.sin(2 * np.pi * t / 190) + 0.14 * np.sin(2 * np.pi * t / 61 + 1.1)
         + 0.09 * np.sin(2 * np.pi * t / 23 + 2.3) + 0.02 * rng.standard_normal(T))
    csum = np.concatenate([[0.0], np.cumsum(u)]); recent = (csum[K:] - csum[:-K]) / K
    y = np.full(T, np.nan); y[2 * K - 1:] = recent[K - 1:-1] - recent[:-K]; ok = ~np.isnan(y)
    WASH, SPLIT = 200, int(0.7 * T)
    tr = np.zeros(T, bool); tr[WASH:SPLIT] = True; tr &= ok
    te = np.zeros(T, bool); te[SPLIT:] = True; te &= ok

    def states(Wm):
        X = np.zeros((T, n)); x = np.zeros(n)
        for k in range(T):
            x = (1 - LEAK) * x + LEAK * np.tanh(Win[:, 0] * u[k] + Wm @ x); X[k] = x
        return X

    def r2(F, lam=1e-6):
        A = np.hstack([F[tr], np.ones((tr.sum(), 1))])
        w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y[tr])
        p = np.hstack([F, np.ones((len(F), 1))]) @ w
        return float(1 - np.sum((y[te] - p[te]) ** 2) / np.sum((y[te] - y[te].mean()) ** 2))

    lagged = lambda lags: np.stack([np.concatenate([np.full(l, u[0]), u[:T - l]]) for l in lags], axis=1)
    L = int((B != 0).sum()); rnd = []
    for k in range(20):
        rr = np.random.default_rng(stable_seed(name, 424300 + k)); Rm = A1.match_density(U, L, rr); j = 0
        while spectral_radius(Rm) < SR_EPS and j < 200:
            j += 1; Rm = A1.match_density(U, L, rr)
        rnd.append(r2(states(scale_to_sr(Rm, 0.9)[0])))
    out = {"network": name, "nodes": n, "links": L, "window": K,
           "r2_pathway": r2(states(W)), "r2_present_level": r2(u[:, None]), "r2_random_reservoirs": rnd,
           "r2_two_inputs_now_and_25_steps_ago": r2(lagged([0, K])), "r2_last_50_inputs": r2(lagged(range(2 * K))),
           "r2_last_32_inputs": r2(lagged(range(n)))}
    return write("H", "pharma", out, t0)


def main():
    global NETS, TASKDATA, FLY, SUB
    ap = argparse.ArgumentParser(); ap.add_argument("mode", nargs="?", default="run"); ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args(); pilot = a.mode == "pilot"; SUB = "pilot" if pilot else "parts"
    for part in "EFGH": os.makedirs(os.path.join(OUT, SUB, part), exist_ok=True)
    from v6_v7set import load_networks_v7
    from tasks.benchmarks import generate_narma10, generate_mackey_glass, generate_lorenz, generate_channel_equalization
    TASKDATA = {"NARMA-10": generate_narma10(3000, seed=42), "Mackey-Glass": generate_mackey_glass(3000, seed=42),
                "Lorenz": generate_lorenz(3000, seed=42), "Channel-EQ": generate_channel_equalization(3000, seed=42)}
    NETS = load_networks_v7(verbose=False); FLY = fly_variants()
    size = lambda nm: len(NETS[nm][1].adjacency)
    names = sorted(NETS, key=lambda nm: -size(nm))
    jobs = {"E": (job_e, names), "F": (job_f, sorted(FLY)), "G": (job_g, names), "H": (job_h, [0])}
    if pilot:
        mid = [nm for nm in names if 64 <= size(nm)][-1]
        for part, items in (("E", [mid]), ("F", ["signed", "positive", "shuffle_of_the_paper"]), ("G", [mid, names[0]]), ("H", [0])):
            for it in items: print(jobs[part][0](it), flush=True)
        return
    json.dump({"script": os.path.basename(__file__), "md5": C.file_md5(os.path.abspath(__file__)), "settings": SET,
               "fly_variants": sorted(FLY), "workers": a.workers, "started": time.strftime("%F %T")},
              open(os.path.join(OUT, "meta.json"), "w"), indent=1)
    t0 = time.time()
    with Pool(a.workers) as pool:
        for part in "HEFG":
            f, items = jobs[part]
            for i, r in enumerate(pool.imap_unordered(f, items, chunksize=1), 1):
                print(f"[arm16] {part} {i:3d}/{len(items)} {str(r[1]):40s} {r[2]}  total {(time.time() - t0) / 60:.1f} min", flush=True)
    open(os.path.join(OUT, "DONE"), "w").write(time.strftime("%F %T"))
    print("[arm16] DONE", flush=True)


if __name__ == "__main__":
    main()
