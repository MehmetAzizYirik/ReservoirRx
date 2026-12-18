"""Shared pieces for the v6 corrected runs (2026-10).

What changed against the v2/v3 pipeline, after the 2026-10-08 audit:
  * one network set for every arm: corrected brain loader for all five
    connectomes, kegg_ecoli_carbon excluded (zero edges after parsing),
    kegg_mapk_human (hsa04010) relabelled signaling (it was filed as crn because
    the classifier matched the substring "01")
  * spectral-radius guard: a reservoir whose spectral radius is ~0 (acyclic,
    nilpotent) cannot be rescaled. Random nulls are redrawn until cyclic; a
    biological topology that is acyclic is kept unscaled and flagged
  * no silent failures: every NaN is counted and stored
  * a Damicelli-faithful ESN (echoes 1.0.2 semantics) for the Damicelli arm

Nothing in ../ is modified. Results go to ../biorc_v6_*/.
"""
from __future__ import annotations
import os, sys, zlib, hashlib, json
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np

V6 = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(V6)
sys.path.insert(0, ROOT)
# Input data root (built networks, SBML files, fly graph). Release addition:
# set RESERVOIRRX_DATA to use another location; default <repo>/data.
DATA = os.path.abspath(os.environ.get("RESERVOIRRX_DATA", os.path.join(ROOT, "data")))

EXCLUDE = {"kegg_ecoli_carbon"}
RELABEL = {"kegg_mapk_human": "signaling"}
SR_EPS = 1e-8


def load_networks_v6(verbose=True):
    """{name: (domain, BioNetwork)} — the 35-network set of the paper."""
    import run_fair_strategies as rfs
    from brain_loader_fixed import load_brain_nets_corrected
    # The optional STRING yeast query failed in the original run and has
    # no archived input. Keep the snapshot independent of a live lookup.
    nets = rfs.load_all_networks(skip_brain=True, min_size=10,
                                 skip_string_keys=("yeast_cell_cycle",))
    out = {}
    for name, (dom, net, _raw) in nets.items():
        if name in EXCLUDE:
            continue
        out[name] = (RELABEL.get(name, dom), net)
    for name, bio in load_brain_nets_corrected(target_size=200, seed=42,
                                               verbose=False).items():
        out[name] = ("brain", bio)
    if verbose:
        from collections import Counter
        print(f"[v6] {len(out)} networks  "
              f"{dict(Counter(d for d, _ in out.values()))}", flush=True)
    return out


def stable_seed(name: str, k: int = 0) -> int:
    return (zlib.crc32(name.encode()) + 7919 * k) % (2**31 - 1)


def spectral_radius(W):
    if not np.any(W):
        return 0.0
    return float(np.max(np.abs(np.linalg.eigvals(W))))


def scale_to_sr(W, target):
    """Return (W_scaled, nilpotent_flag)."""
    r = spectral_radius(W)
    if r < SR_EPS:
        return W.copy(), True
    return W * (target / r), False


def file_md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


# ----------------------------------------------------------------------------
# Damicelli-faithful ESN (echoes 1.0.2: tanh, leak 1, scalar bias added to every
# neuron, input scaling multiplies X, readout = pinv on [states, scaled X],
# states start at 0 for both fit and predict, first n_transient rows dropped)
# ----------------------------------------------------------------------------

def esn_states(W, Win, Xs, bias=1.0):
    T, N = Xs.shape[0], W.shape[0]
    drive = Xs @ Win.T + bias
    S = np.zeros((T, N))
    s = np.zeros(N)
    for t in range(1, T):
        s = np.tanh(drive[t] + W @ s)
        S[t] = s
    return S


def esn_fit_predict(W, Win, X_tr, y_tr, X_te, input_scaling, n_transient=100,
                    out_act=None):
    Xs_tr, Xs_te = X_tr * input_scaling, X_te * input_scaling
    F_tr = np.hstack([esn_states(W, Win, Xs_tr), Xs_tr])
    W_out = np.linalg.pinv(F_tr[n_transient:]) @ y_tr[n_transient:]
    F_te = np.hstack([esn_states(W, Win, Xs_te), Xs_te])
    pred = F_te @ W_out
    pred[0] = 0.0                        # echoes never computes y_pred[0]
    if out_act is not None:
        pred = out_act(pred)
    return pred


def mc_data(rng, n_steps=5000, lags=range(1, 101)):
    """Damicelli MC data: X ~ U(-0.5, 0.5), y_k = roll(X, k)."""
    X = rng.uniform(-0.5, 0.5, n_steps).reshape(-1, 1)
    lags = list(lags)
    y = np.stack([np.roll(X[:, 0], k) for k in lags], axis=1)
    return X, y, lags


def seq_data(rng, pattern_length, n_trials=1000):
    """Damicelli sequence-recall trials (bioRNN.tasks.memory.sequence)."""
    L = pattern_length
    Xs, ys = [], []
    for _ in range(n_trials):
        pat = rng.uniform(0.0, 1.0, L)
        x_mem = np.vstack([np.zeros(L), pat])          # cue row, value row
        x_null = np.zeros((2, L + 1)); x_null[0, 0] = 1
        Xs.append(np.hstack([x_mem, x_null]))
        ys.append(np.hstack([np.zeros(L + 1), pat])[None, :])
    return np.hstack(Xs).T, np.hstack(ys).T


def split(X, y, test_size=0.2):
    n_te = int(np.ceil(len(X) * test_size))
    return X[:-n_te], y[:-n_te], X[-n_te:], y[-n_te:]


def memory_capacity(W, Win, data, input_scaling=1e-5, n_transient=100):
    X, y, lags = data
    X_tr, y_tr, X_te, y_te = split(X, y)
    pred = esn_fit_predict(W, Win, X_tr, y_tr, X_te, input_scaling, n_transient)
    yt, yp = y_te[n_transient:], pred[n_transient:]
    r2 = []
    for j in range(len(lags)):
        if np.std(yp[:, j]) < 1e-300:
            r2.append(np.nan)
            continue
        r2.append(float(np.corrcoef(yt[:, j], yp[:, j])[0, 1] ** 2))
    return np.array(r2)


def relu(x):
    return np.maximum(x, 0.0)


def sequence_recall_r2(W, Win, data, input_scaling=1e-5, n_transient=100):
    X, y = data
    X_tr, y_tr, X_te, y_te = split(X, y)
    pred = esn_fit_predict(W, Win, X_tr, y_tr, X_te, input_scaling, n_transient,
                           out_act=relu)
    yt, yp = y_te[n_transient:, 0], pred[n_transient:, 0]
    m = yt != 0
    yt, yp = yt[m], yp[m]
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    return float(1.0 - np.sum((yt - yp) ** 2) / ss_tot) if ss_tot > 0 else np.nan
