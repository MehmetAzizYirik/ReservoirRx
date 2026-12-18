"""v6 ARM 1 — Damicelli et al. (2022) protocol, applied to all 35 networks.

Faithful to github.com/fabridamicelli/brain-connectivity-meets-reservoir-computing
(bioRNN/utils.make_bioRRNs, experiments/parameter_grids.best_params_*):
  * every condition of one instance is cut from ONE matrix W ~ U(-1, 1)
      bio_rank     W values placed on the network topology, rank order matched
                   to the empirical weights (map_rnn2connectome)
      bio_norank   W masked by the network topology (no rank order)
      rnd_density  W with random links removed down to the network's link count
      rnd_k        W with ~k=10 links per node
      rnd_full     W itself (dense)
  * ESN: tanh, leak 1, spectral radius 0.99, input scaling 1e-5, bias 1,
    readout = pseudoinverse on [states, scaled inputs], n_transient 100,
    states reset to 0 for prediction (echoes 1.0.2)
  * memory capacity: X ~ U(-0.5, 0.5), 5000 steps, last 20% test,
    MC = sum over lags of squared Pearson r (Damicelli sums lags 5..100;
    lags 1..100 are stored so either sum can be reported)
  * sequence recall: two inputs (cue, pattern ~ U(0, 1)), 1000 trials,
    last 20% test, ReLU readout, R2 on recall steps only

Additions, flagged as ours and reported separately:
  rnd_density_diag  like rnd_density but with the network's own number of
                    self-loops and off-diagonal links (closes the GRN self-loop
                    artefact found in the audit)
  deg_rewired       degree-preserving rewiring of bio_norank (10 swaps per edge)

Deviations from Damicelli, all forced by the 35-network design:
  * size: every network is brought to N=200 with the repo's scale_to_target
    (bio2art-style replication, or subsampling for larger networks) instead of
    bio2art neuron_density=4 on three primate connectomes
  * W_in is shared across the conditions of one instance (paired design);
    in Damicelli each estimator drew its own
  * 50 instances per network (Damicelli: 100 per connectome); pattern lengths
    L = 5,7,...,29 (Damicelli: every L from 5 to 29)
  * acyclic reservoirs: random nulls are redrawn until their spectral radius
    is > 0; an acyclic biological topology is kept unscaled and flagged
"""
from __future__ import annotations
import os, sys, json, time, argparse
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6_common import (np, load_networks_v6, stable_seed, scale_to_sr,
                       spectral_radius, SR_EPS, mc_data, seq_data,
                       memory_capacity, sequence_recall_r2, file_md5, ROOT)

CONDS = ["bio_rank", "bio_norank", "rnd_density", "rnd_k", "rnd_full",
         "rnd_density_diag", "deg_rewired"]
NULL_REDRAW = {"rnd_density", "rnd_k", "rnd_density_diag", "deg_rewired"}
SR, INPUT_SCALING, BIAS, K = 0.99, 1e-5, 1.0, 10
NETS = None
ARGS = None


def map_rank(B, W):
    """Damicelli map_rnn2connectome: W values on B's topology, rank-matched."""
    out = np.zeros_like(W)
    idx = np.nonzero(B)
    order = np.argsort(B[idx], kind="stable")
    out[idx[0][order], idx[1][order]] = np.sort(W[idx])
    return out


def match_density(W, n_links, rng):
    """Damicelli match_density: keep n_links random entries of W (diag allowed)."""
    flat = W.ravel().copy()
    keep = rng.choice(flat.size, size=n_links, replace=False)
    out = np.zeros_like(flat); out[keep] = flat[keep]
    return out.reshape(W.shape)


def match_k(W, k, rng):
    flat = W.ravel().copy()
    keep = rng.choice(flat.size, size=len(W) * k, replace=False)
    out = np.zeros_like(flat); out[keep] = flat[keep]
    return out.reshape(W.shape)


def match_density_diag(W, B, rng):
    n = len(W)
    n_diag = int((np.diag(B) != 0).sum())
    n_off = int((B != 0).sum()) - n_diag
    out = np.zeros_like(W)
    if n_diag:
        d = rng.choice(n, size=n_diag, replace=False)
        out[d, d] = W[d, d]
    off = np.flatnonzero(~np.eye(n, dtype=bool))
    keep = rng.choice(off, size=n_off, replace=False)
    out.ravel()[keep] = W.ravel()[keep]
    return out


def build(cond, B, W, rng):
    from run_rewired_null_v2 import degree_preserving_rewire
    if cond == "bio_rank":     return map_rank(B, W)
    if cond == "bio_norank":   return np.where(B != 0, W, 0.0)
    if cond == "rnd_density":  return match_density(W, int((B != 0).sum()), rng)
    if cond == "rnd_k":        return match_k(W, K, rng)
    if cond == "rnd_full":     return W.copy()
    if cond == "rnd_density_diag": return match_density_diag(W, B, rng)
    if cond == "deg_rewired":
        return degree_preserving_rewire(np.where(B != 0, W, 0.0), n_swaps=10,
                                        rng=rng)
    raise ValueError(cond)


def run_network(name):
    from run_fair_strategies import scale_to_target
    dom, net = NETS[name]
    out_path = os.path.join(ARGS.out, "parts", f"{name}.json")
    if os.path.exists(out_path):
        return name, "skip"
    t0 = time.time()
    # task data generated once per network (Damicelli: once per run)
    drng = np.random.default_rng(stable_seed(name, 1))
    mcd = mc_data(drng)
    seqd = {L: seq_data(drng, L, ARGS.n_trials) for L in ARGS.lengths}
    res = {c: {"mc_curve": [], "seq_r2": {str(L): [] for L in ARGS.lengths}}
           for c in CONDS}
    flags = {c: {"nilpotent_kept": 0, "redraws": 0, "nan_mc_lags": 0,
                 "nan_seq": 0} for c in CONDS}
    bio_meta = []
    for inst in range(ARGS.instances):
        rng = np.random.default_rng(stable_seed(name, 100 + inst))
        B = scale_to_target(net, 200, rng).adjacency
        assert B.shape == (200, 200), (name, B.shape)
        W = rng.uniform(-1, 1, B.shape)
        Win_mc = rng.uniform(-1, 1, (200, 1))
        Win_seq = rng.uniform(-1, 1, (200, 2))
        bio_meta.append({"links": int((B != 0).sum()),
                         "self_loops": int((np.diag(B) != 0).sum()),
                         "bio_sr_raw": spectral_radius(B)})
        for c in CONDS:
            Wc = build(c, B, W, rng)
            Ws, nil = scale_to_sr(Wc, SR)
            tries = 0
            while nil and c in NULL_REDRAW and tries < 200:
                tries += 1
                Wc = build(c, B, W, rng)
                Ws, nil = scale_to_sr(Wc, SR)
            flags[c]["redraws"] += tries
            flags[c]["nilpotent_kept"] += int(nil)
            curve = memory_capacity(Ws, Win_mc, mcd, INPUT_SCALING)
            flags[c]["nan_mc_lags"] += int(np.isnan(curve).sum())
            res[c]["mc_curve"].append([None if np.isnan(v) else float(v)
                                       for v in curve])
            for L in ARGS.lengths:
                r = sequence_recall_r2(Ws, Win_seq, seqd[L], INPUT_SCALING)
                flags[c]["nan_seq"] += int(np.isnan(r))
                res[c]["seq_r2"][str(L)].append(None if np.isnan(r) else r)
    out = {"name": name, "domain": dom, "conditions": res, "flags": flags,
           "bio_meta": bio_meta, "seconds": round(time.time() - t0, 1)}
    tmp = out_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(out, f)
    os.replace(tmp, out_path)
    return name, f"{time.time() - t0:.0f}s"


def main():
    global NETS, ARGS
    p = argparse.ArgumentParser()
    p.add_argument("--instances", type=int, default=50)
    p.add_argument("--n_trials", type=int, default=1000)
    p.add_argument("--lengths", type=int, nargs="+",
                   default=list(range(5, 30, 2)))
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--out", default=os.path.join(ROOT, "biorc_v6_arm1_damicelli"))
    ARGS = p.parse_args()
    os.makedirs(os.path.join(ARGS.out, "parts"), exist_ok=True)
    NETS = load_networks_v6()
    names = sorted(NETS) if not ARGS.only else ARGS.only
    meta = {"script": os.path.basename(__file__),
            "md5": file_md5(os.path.abspath(__file__)),
            "common_md5": file_md5(os.path.join(os.path.dirname(
                os.path.abspath(__file__)), "v6_common.py")),
            "params": {**vars(ARGS), "sr": SR, "input_scaling": INPUT_SCALING,
                       "bias": BIAS, "leak": 1.0, "k": K, "size": 200,
                       "mc_lags": [1, 100], "damicelli_mc_lags": [5, 100]},
            "conditions": CONDS, "networks": {n: NETS[n][0] for n in names},
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(ARGS.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    # big networks first so the pool does not end on a straggler
    names.sort(key=lambda n: -int((NETS[n][1].adjacency != 0).sum()))
    t0 = time.time()
    with Pool(ARGS.workers) as pool:
        for i, (n, msg) in enumerate(pool.imap_unordered(run_network, names), 1):
            print(f"[arm1] {i:2d}/{len(names)} {n:32s} {msg}  "
                  f"total {(time.time()-t0)/60:.1f} min", flush=True)
    print("[arm1] DONE", flush=True)


if __name__ == "__main__":
    main()
