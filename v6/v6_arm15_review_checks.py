"""v6 ARM 15 - control runs asked for in the pre-submission review (2026-11-28).
Reads the v6 code and data, writes only to biorc_v6_arm15_review_checks.

Part A  inhibition. Same subgraphs, magnitudes, sign order and input weights as arm 11 (same seeds
        and draw order). Each sign version is scored with its own scale factor and bias 1 (as in the
        paper), with the scale factor of the all-positive version, with that of the half-negative
        version, and with bias 0. Raw spectral radius, state saturation and a convergence test are stored.
Part B  class comparison. Same draws as arm 10. Memory capacity is stored for delays 5 to 100 (as in
        the paper) and for delays 1 to 4, together with the number of rejected acyclic subgraphs.
Part C  node removal in the signalling pathways. Same draws as run_signor_ko.py (uniform weights,
        kept scale factor). Links set to zero (as in the paper) against the node taken out entirely.
Part D  direction redrawing. Same topologies as arm 12, with degree statistics per topology, and a
        test in which in- and out-degrees are held fixed by edge swaps: random swaps, swaps that make
        the graph as feed-forward as its degrees allow, and swaps that lower or raise the share of
        nodes on cycles.

    python v6_arm15_review_checks.py [pilot] [--workers N]
"""
import os, sys, json, time, argparse
from multiprocessing import Pool
from collections import deque
sys.dont_write_bytecode = True
V6 = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(V6)
sys.path.insert(0, V6); sys.path.insert(0, ROOT)
import v6_common as C
from v6_common import np, stable_seed, spectral_radius, scale_to_sr, mc_data, SR_EPS
import v6_arm1_damicelli as A1
import v6_arm8_sizecurve as A8
import v6_arm9_recurrence_causal as A9
from v6_arm8_recurrence import feats

OUT = os.path.join(ROOT, "biorc_v6_arm15_review_checks")
FR = [0.0, 0.25, 0.5]
NETS = None; SUB = "parts"


def lag_r2(W, Win, data, bias=1.0, stats=False):
    """memory_capacity of v6_common with the bias as an argument; delays 5-100 and 1-4 kept apart."""
    X, y, lags = data; Xtr, ytr, Xte, yte = C.split(X, y); s, nt = 1e-5, 100
    Str = C.esn_states(W, Win, Xtr * s, bias)
    Wout = np.linalg.pinv(np.hstack([Str, Xtr * s])[nt:]) @ ytr[nt:]
    pred = np.hstack([C.esn_states(W, Win, Xte * s, bias), Xte * s]) @ Wout; pred[0] = 0.0
    yt, yp = yte[nt:], pred[nt:]
    r2 = np.array([np.nan if np.std(yp[:, j]) < 1e-300 else float(np.corrcoef(yt[:, j], yp[:, j])[0, 1] ** 2)
                   for j in range(len(lags))])
    out = {"mc": float(np.nansum(r2[4:])), "mc14": float(np.nansum(r2[:4]))}
    if stats:
        a = np.abs(Str[nt:]); out["mean_abs"] = float(a.mean()); out["sat"] = float((a > 0.95).mean())
    return out


def converge(W, Win, bias, seed, steps=3000, thr=1e-6):
    """Steps until two runs from different starts differ by less than thr of their first distance."""
    r = np.random.default_rng(seed); n = len(W)
    a, b = r.uniform(-1, 1, n), r.uniform(-1, 1, n)
    drive = (r.uniform(-0.5, 0.5, (steps, 1)) * 1e-5) @ Win.T + bias; d0 = np.linalg.norm(a - b)
    for t in range(steps):
        a = np.tanh(drive[t] + W @ a); b = np.tanh(drive[t] + W @ b)
        if np.linalg.norm(a - b) < thr * d0:
            return t + 1
    return None


def write(part, name, obj, t0):
    obj["name"] = name; obj["seconds"] = round(time.time() - t0, 1)
    p = os.path.join(OUT, SUB, part, f"{name}.json")
    json.dump(obj, open(p + ".tmp", "w")); os.replace(p + ".tmp", p)
    return part, name, f"{obj['seconds']:.0f}s"


def done(part, name):
    return os.path.exists(os.path.join(OUT, SUB, part, f"{name}.json"))


# ------------------------------------------------------------------ Part A
def job_a(name):
    if done("A", name): return "A", name, "skip"
    t0 = time.time(); dom, net = NETS[name]; W0 = net.adjacency
    mcd = mc_data(np.random.default_rng(stable_seed(name, 1))); res = {}
    for n in (16, 32, 64):
        if len(W0) < n: continue
        recs = []
        for inst in range(10):
            rng = np.random.default_rng(stable_seed(name, 70_000 * n + inst))
            B = A8.random_connected_subgraph(W0, n, rng)
            if B is None: continue
            r_, c_ = np.nonzero(B); order = rng.permutation(len(r_))
            M = np.where(B != 0, np.abs(rng.uniform(-1, 1, B.shape)), 0.0)
            Win = rng.uniform(-1, 1, (n, 1))
            S = {}
            for f in FR:
                X = M.copy(); sel = order[: int(round(f * len(r_)))]; X[r_[sel], c_[sel]] *= -1; S[f] = X
            rho = {f: spectral_radius(S[f]) for f in FR}
            rec = {"inst": inst, "links": int(len(r_)), "frob": float(np.linalg.norm(M)), "rho": {str(f): float(rho[f]) for f in FR}}
            if min(rho.values()) < SR_EPS:
                rec["nilpotent"] = True; recs.append(rec); continue
            c = {f: 0.99 / rho[f] for f in FR}
            for f in FR:
                conds = {"own_b1": (c[f], 1.0), "own_b0": (c[f], 0.0)}
                if f != 0.0: conds["c0_b1"] = (c[0.0], 1.0); conds["c0_b0"] = (c[0.0], 0.0)
                if f != 0.5: conds["c5_b1"] = (c[0.5], 1.0)
                o = {}
                for k, (cc, b) in conds.items():
                    v = lag_r2(S[f] * cc, Win, mcd, bias=b, stats=True)
                    v["conv"] = converge(S[f] * cc, Win, b, stable_seed(name, 151_000 * n + inst))
                    o[k] = v
                rec[str(f)] = o
            recs.append(rec)
        res[str(n)] = recs
    return write("A", name, {"domain": dom, "sizes": res}, t0)


# ------------------------------------------------------------------ Part B
def subgraph_counted(W, n, rng, tries=50):
    """random_connected_subgraph of arm 8 with the same random calls, plus counts of rejected draws."""
    A = (W != 0) | (W != 0).T; small = acyc = 0
    for _ in range(tries):
        start = int(rng.integers(len(A)))
        seen = np.zeros(len(A), bool); seen[start] = True
        order, q = [start], deque([start])
        while q and len(order) < n:
            u = q.popleft()
            nb = rng.permutation(np.flatnonzero(A[u] & ~seen))
            for v in nb:
                if len(order) >= n: break
                seen[v] = True; order.append(v); q.append(v)
        if len(order) < n:
            small += 1; continue
        idx = np.sort(np.array(order)); S = W[np.ix_(idx, idx)]
        if spectral_radius(S) > SR_EPS:
            return S, small, acyc
        acyc += 1
    return None, small, acyc


def job_b(name):
    if done("B", name): return "B", name, "skip"
    t0 = time.time(); dom, net = NETS[name]; W0 = net.adjacency
    mcd = mc_data(np.random.default_rng(stable_seed(name, 1))); res = {}
    for n in A8.SIZES:
        if len(W0) < n: continue
        R = {c: {"mc": [], "mc14": []} for c in ("bio_norank", "rnd_density")}
        fail = small = acyc = redraw = 0
        for inst in range(20):
            rng = np.random.default_rng(stable_seed(name, 10_000 * n + inst))
            B, s_, a_ = subgraph_counted(W0, n, rng); small += s_; acyc += a_
            if B is None:
                fail += 1; continue
            W = rng.uniform(-1, 1, B.shape)
            Win1 = rng.uniform(-1, 1, (n, 1)); Win2 = rng.uniform(-1, 1, (n, 2))
            for c in A8.CONDS:
                Wc = A1.build(c, B, W, rng); Ws, nil = scale_to_sr(Wc, 0.99); k = 0
                while nil and c in A1.NULL_REDRAW and k < 200:
                    k += 1; Wc = A1.build(c, B, W, rng); Ws, nil = scale_to_sr(Wc, 0.99)
                if c in R:
                    v = lag_r2(Ws, Win1, mcd); R[c]["mc"].append(v["mc"]); R[c]["mc14"].append(v["mc14"])
                    if c == "rnd_density": redraw += k
        res[str(n)] = {"conds": R, "n_fail": fail, "rejected_too_small": small, "rejected_acyclic": acyc,
                       "random_reference_redraws": redraw}
    return write("B", name, {"domain": dom, "n_lcc": int(len(W0)), "sizes": res}, t0)


# ------------------------------------------------------------------ Part C
def load_pathway(p):
    from v6_native_set import largest_wcc
    from v6_v7set import EXTRA
    z = np.load(os.path.join(EXTRA, "signaling", p["saved"]), allow_pickle=True)
    idx = largest_wcc(z["W"])
    return z["W"][np.ix_(idx, idx)].astype(float)


def job_c(p):
    name = p["slug"]
    if done("C", name): return "C", name, "skip"
    t0 = time.time(); W0 = load_pathway(p); n = len(W0); B = W0 != 0
    d = mc_data(np.random.default_rng(stable_seed(name + "#ko", 1))); recs = []
    for draw in range(20):
        rng = np.random.default_rng(stable_seed(name + "#ko", 1000 + draw))
        U = rng.uniform(-1, 1, W0.shape); Win = rng.uniform(-1, 1, (n, 1))
        X = np.where(B, U, 0.0); r = spectral_radius(X)
        if r < SR_EPS:
            recs.append({"draw": draw, "nilpotent": True}); continue
        X = X * (0.99 / r); rec = {"draw": draw, "intact": lag_r2(X, Win, d)["mc"], "zeroed": [], "deleted": []}
        for k in range(n):
            K = X.copy(); K[k, :] = 0.0; K[:, k] = 0.0
            keep = np.array([i for i in range(n) if i != k])
            rec["zeroed"].append(lag_r2(K, Win, d)["mc"])
            rec["deleted"].append(lag_r2(K[np.ix_(keep, keep)], Win[keep], d)["mc"])
        recs.append(rec)
    return write("C", name, {"n": n, "draws": recs}, t0)


# ------------------------------------------------------------------ Part D
def deg_stats(T, W):
    A = (T != 0) & ~np.eye(len(T), dtype=bool); din, dout = A.sum(1), A.sum(0); f = feats(T)
    return {"links": int((T != 0).sum()), "cyc_frac": f["cyc_frac"], "reciprocity": f["reciprocity"],
            "sd_in": float(din.std()), "sd_out": float(dout.std()), "zero_in": float((din == 0).mean()),
            "zero_out": float((dout == 0).mean()), "rho": float(spectral_radius(np.where(T != 0, W, 0.0)))}


def swap(T, rng, mode, proposals):
    """Edge swaps that keep every in- and out-degree. T[i, j] = 1 means j -> i. Self-loops stay."""
    T = T.copy(); n = len(T)
    tg, sr = np.nonzero(T * (1 - np.eye(n))); tg, sr = tg.copy(), sr.copy(); L = len(tg)
    cur = feats(T)["cyc_frac"]; acc = 0
    A = T * (1 - np.eye(n)); pos = np.empty(n, int); pos[np.argsort(-(A.sum(0) - A.sum(1)), kind="stable")] = np.arange(n)   # sources first
    if L < 2: return T, acc
    for _ in range(proposals):
        a, b = rng.integers(L, size=2)
        s1, t1, s2, t2 = sr[a], tg[a], sr[b], tg[b]
        if a == b or s1 == s2 or t1 == t2 or s1 == t2 or s2 == t1 or T[t2, s1] or T[t1, s2]:
            continue
        T[t1, s1] = 0; T[t2, s2] = 0; T[t2, s1] = 1; T[t1, s2] = 1
        if mode == "rand":
            ok, new = True, None
        elif mode == "ff":      # do not increase backward links in the fixed node order
            # NumPy boolean addition collapses two backward links to True.
            before = int(pos[t1] < pos[s1]) + int(pos[t2] < pos[s2])
            after = int(pos[t2] < pos[s1]) + int(pos[t1] < pos[s2])
            ok, new = after <= before, None
        else:
            new = feats(T)["cyc_frac"]; ok = new >= cur if mode == "max" else new <= cur
        if ok:
            tg[a], tg[b] = t2, t1; acc += 1
            if new is not None: cur = new
        else:
            T[t2, s1] = 0; T[t1, s2] = 0; T[t1, s1] = 1; T[t2, s2] = 1
    return T, acc


def job_d(name):
    if done("D", name): return "D", name, "skip"
    t0 = time.time(); dom, net = NETS[name]; W0 = net.adjacency
    mcd = mc_data(np.random.default_rng(stable_seed(name, 1))); res = {}
    for n in A9.SIZES:
        if len(W0) < n: continue
        tops, sw = [], []
        for inst in range(10):
            rng = np.random.default_rng(stable_seed(name, 50_000 * n + inst))
            B = A8.random_connected_subgraph(W0, n, rng)
            if B is None: continue
            W = rng.uniform(-1, 1, B.shape)
            Win1 = rng.uniform(-1, 1, (n, 1)); Win2 = rng.uniform(-1, 1, (n, 2))
            rank = rng.permutation(n)
            T0 = (B != 0).astype(float)
            for q, T in [("orig", T0)] + [(q, A9.orient(B, rank, q, np.random.default_rng(stable_seed(name, 1000 * inst + int(q * 100))))) for q in A9.QS]:
                tops.append({"inst": inst, "q": q, **deg_stats(T, W)})
            # in- and out-degrees fixed, cycles pushed down or up
            L = int(T0.sum()); prop = int(min(10 * L, 4000))
            r2 = np.random.default_rng(stable_seed(name, 160_000 * n + inst))
            Rf = A1.match_density(W, L, r2); k = 0
            while spectral_radius(Rf) < SR_EPS and k < 200:
                k += 1; Rf = A1.match_density(W, L, r2)
            ref = lag_r2(scale_to_sr(Rf, 0.99)[0], Win1, mcd)["mc"]
            rec = {"inst": inst, "links": L, "proposals": prop, "ref_mc": ref, "ver": {}}
            A0 = (T0 != 0) & ~np.eye(n, dtype=bool)
            rec["cyc_bound"] = float((((A0.sum(0) > 0) & (A0.sum(1) > 0)) | (np.diag(T0) != 0)).mean())   # nodes with a link in and a link out
            for mode in ("orig", "rand", "ff", "min", "max"):
                if mode == "orig": T, acc = T0, 0
                else: T, acc = swap(T0, np.random.default_rng(stable_seed(name + "#" + mode, 170_000 * n + inst)), mode,
                                    int(min(200 * L, 200_000)) if mode == "ff" else prop)
                Wc = np.where(T != 0, W, 0.0); Ws, nil = scale_to_sr(Wc, 0.99)
                A = (T != 0) & ~np.eye(n, dtype=bool)
                rec["ver"][mode] = {"accepted": acc, "nilpotent": bool(nil), "mc": lag_r2(Ws, Win1, mcd)["mc"],
                                    "degrees_kept": bool((A.sum(0) == A0.sum(0)).all() and (A.sum(1) == A0.sum(1)).all()),
                                    **deg_stats(T, W)}
            sw.append(rec)
        res[str(n)] = {"topologies": tops, "swaps": sw}
    return write("D", name, {"domain": dom, "sizes": res}, t0)


def main():
    global NETS, SUB
    ap = argparse.ArgumentParser(); ap.add_argument("mode", nargs="?", default="run"); ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(); pilot = a.mode == "pilot"; SUB = "pilot" if pilot else "parts"
    for part in "ABCD": os.makedirs(os.path.join(OUT, SUB, part), exist_ok=True)
    from v6_v7set import load_networks_v7, signor_selection
    NETS = load_networks_v7(verbose=False)
    chosen, _ = signor_selection()
    size = lambda nm: len(NETS[nm][1].adjacency)
    names = sorted(NETS, key=lambda nm: -size(nm))
    jobs = {"A": (job_a, names), "B": (job_b, names), "C": (job_c, sorted(chosen, key=lambda p: -p["lcc"])),
            "D": (job_d, [nm for nm in names if size(nm) >= min(A9.SIZES)])}
    if pilot:
        mid = [nm for nm in names if 64 <= size(nm)][-1]; big = names[0]
        for part, items in (("A", [mid]), ("B", [mid, big]), ("C", [jobs["C"][1][0]]), ("D", [mid, big])):
            for it in items: print(jobs[part][0](it), "size", it["lcc"] if part == "C" else size(it), flush=True)
        return
    json.dump({"script": os.path.basename(__file__), "md5": C.file_md5(os.path.abspath(__file__)),
               "networks": {nm: {"domain": d, "n": len(v.adjacency)} for nm, (d, v) in NETS.items()},
               "pathways": [p["slug"] for p in chosen], "workers": a.workers, "started": time.strftime("%F %T")},
              open(os.path.join(OUT, "meta.json"), "w"), indent=1)
    t0 = time.time()
    with Pool(a.workers) as pool:
        for part in "ACBD":
            f, items = jobs[part]
            for i, r in enumerate(pool.imap_unordered(f, items, chunksize=1), 1):
                print(f"[arm15] {part} {i:3d}/{len(items)} {r[1]:40s} {r[2]}  total {(time.time() - t0) / 60:.1f} min", flush=True)
    open(os.path.join(OUT, "DONE"), "w").write(time.strftime("%F %T"))
    print("[arm15] DONE", flush=True)


if __name__ == "__main__":
    main()
