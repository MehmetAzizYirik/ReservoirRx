"""Damicelli-faithful brain connectome loaders, on top of the conn2res data
shipped at external/conn2res/examples/data/human/.

  * load_consensus_human_full()  → the 6 group-consensus human connectomes at
                                    native 1015×1015, as used in Damicelli's
                                    example1 (replication / validation).
  * load_brain_nets_corrected()  → the multi-species brain set, human entry
                                    from consensus_0.npy with an RSN-balanced
                                    subsample (25 nodes from each of 8 resting-
                                    state networks → 200), seed=42.

These are additive: run_fair_strategies.load_all_networks() is left as it is.
Its loader takes the raw per-subject tensor connectivity.npy (1015,1015,70),
averages over subjects, then random-subsamples to 100 — the wrong source plus
a structure-destroying subsample, two confounds relative to Damicelli. Both are
corrected here.
"""
from __future__ import annotations
import os
from typing import Dict, List
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
# release: location of the conn2res example data folder (Zenodo record
# 10205004). CONN2RES_DATA overrides; otherwise <data root>/conn2res, falling
# back to the original layout external/conn2res/examples/data.
_DATA_ROOT = os.environ.get("RESERVOIRRX_DATA", os.path.join(ROOT, "data"))
CONN2RES_DATA = os.environ.get("CONN2RES_DATA") or next(
    (p for p in (os.path.join(_DATA_ROOT, "conn2res"),
                 os.path.join(ROOT, "external", "conn2res", "examples", "data"))
     if os.path.isdir(p)), os.path.join(_DATA_ROOT, "conn2res"))
DAMICELLI_HUMAN_DIR = os.path.join(CONN2RES_DATA, 'human')

CONSENSUS_FILES = [f'consensus_{i}.npy' for i in range(6)]


def _check_human_data() -> str:
    """Verify Damicelli's data directory is present; return its path."""
    if not os.path.isdir(DAMICELLI_HUMAN_DIR):
        raise FileNotFoundError(
            f"Damicelli human data not found at {DAMICELLI_HUMAN_DIR}. "
            "Download the conn2res data folder (see data/README.md) or set CONN2RES_DATA.")
    for f in CONSENSUS_FILES + ['rsn_mapping.npy', 'cortical.npy']:
        if not os.path.exists(os.path.join(DAMICELLI_HUMAN_DIR, f)):
            raise FileNotFoundError(f"missing {f} in {DAMICELLI_HUMAN_DIR}")
    return DAMICELLI_HUMAN_DIR


def load_consensus_human_full() -> Dict[str, np.ndarray]:
    """Return all 6 group-consensus human connectomes at native 1015×1015.

    These are the connectomes Damicelli (2022) example1_sims.py uses for the
    memory-capacity reservoir analysis. Each consensus is the group-averaged
    structural connectivity over one subject cohort.

    Returns
    -------
    dict  {'consensus_0': (1015,1015) ndarray, ..., 'consensus_5': ...}
    """
    d = _check_human_data()
    out = {}
    for f in CONSENSUS_FILES:
        W = np.load(os.path.join(d, f))
        assert W.shape == (1015, 1015), f"{f}: unexpected shape {W.shape}"
        out[f.replace('.npy', '')] = W.astype(np.float64)
    return out


def rsn_balanced_subsample(W: np.ndarray, target_size: int = 200,
                           seed: int = 42) -> np.ndarray:
    """Graph-aware subsample using Damicelli's RSN mapping.

    Take target_size // n_rsns nodes from each of the 8 resting-state networks
    (DA, DMN, FP, LIM, SM, VA, VIS, subctx). If an RSN holds fewer nodes than
    its quota, take all of it; the pool is then padded with random non-selected
    nodes to hit target_size exactly.

    Balancing over RSNs preserves the modular organization of the 1015-region
    atlas, which random subsampling destroys.

    Parameters
    ----------
    W : (1015, 1015) adjacency, in the order of Damicelli's atlas
    target_size : desired number of nodes (default 200)
    seed : RNG seed for the within-RSN selection

    Returns
    -------
    (target_size, target_size) submatrix
    """
    d = _check_human_data()
    rsn = np.load(os.path.join(d, 'rsn_mapping.npy'), allow_pickle=True)
    assert rsn.shape == (1015,), f"rsn_mapping shape {rsn.shape}"
    assert W.shape == (1015, 1015), f"W shape {W.shape} != (1015, 1015)"
    rng = np.random.default_rng(seed)

    rsns = np.unique(rsn)
    n_rsns = len(rsns)
    per_rsn = target_size // n_rsns

    selected: List[int] = []
    rsn_idx_pool = {r: np.where(rsn == r)[0] for r in rsns}
    deficit = 0
    for r in rsns:
        idxs = rsn_idx_pool[r]
        k = min(per_rsn, len(idxs))
        if k < per_rsn:
            deficit += per_rsn - k
        chosen = rng.choice(idxs, k, replace=False)
        selected.extend(chosen.tolist())

    if len(selected) < target_size:
        chosen_set = set(selected)
        remaining = np.array([i for i in range(W.shape[0])
                              if i not in chosen_set])
        extra_n = target_size - len(selected)
        extra = rng.choice(remaining, extra_n, replace=False)
        selected.extend(extra.tolist())

    selected = sorted(set(selected))[:target_size]
    assert len(selected) == target_size, (
        f"expected {target_size}, got {len(selected)}")
    return W[np.ix_(selected, selected)]


def load_brain_nets_corrected(target_size: int = 200,
                              seed: int = 42, verbose: bool = True) -> Dict:
    """Load the 5-species brain set with the human entry corrected
    (consensus_0.npy + RSN-balanced subsample).

    Macaque, mouse, fly and rat are loaded exactly as in
    run_fair_strategies.py, so they stay comparable with the existing
    experiments; only the human entry changes.

    Returns
    -------
    dict {'macaque_brain': BioNetwork, 'mouse_brain': BioNetwork, ...,
          'human_brain': BioNetwork}
    """
    try:
        from biorc.networks.biological import BioNetwork
    except ImportError:
        from networks.biological import BioNetwork

    out = {}

    try:
        import conn2res
        from conn2res import connectivity
        candidates = [
            CONN2RES_DATA,  # release: explicit location first
            os.path.join(os.path.dirname(os.path.dirname(
                os.path.abspath(connectivity.__file__))), 'examples', 'data'),
            os.path.join(ROOT, 'external', 'conn2res', 'examples', 'data'),
        ]
        data_root = next((p for p in candidates
                          if os.path.isdir(p) and any(os.scandir(p))),
                         candidates[0])
    except ImportError:
        data_root = CONN2RES_DATA  # release: conn2res package not required

    specs = [('macaque', 'macaque_modha', 'csv'),
             ('mouse', 'mouse', 'csv'),
             ('fly', 'drosophila', 'csv'),
             ('rat', 'rat', 'csv')]
    for species, subdir, fmt in specs:
        try:
            path = os.path.join(data_root, subdir, 'conn.csv')
            W = np.loadtxt(path, delimiter=',', dtype=float)
            if W.ndim != 2 or W.shape[0] != W.shape[1]:
                raise ValueError(f"shape {W.shape}")
            out[f"{species}_brain"] = BioNetwork(
                name=f"{species.capitalize()} Brain", category="brain",
                adjacency=W,
                node_names=[f"r{i}" for i in range(W.shape[0])],
                description=f"{species} connectome (conn2res)",
                source="conn2res")
            if verbose:
                print(f"  {species}: loaded {W.shape[0]}×{W.shape[0]} native",
                      flush=True)
        except Exception as e:
            if verbose:
                print(f"  {species}: {e}", flush=True)
            else:  # release: never drop a connectome silently
                print(f"  [brain_loader] WARNING {species} not loaded: {e}", flush=True)

    try:
        consensus_0 = load_consensus_human_full()['consensus_0']
        W_h = rsn_balanced_subsample(consensus_0, target_size=target_size,
                                     seed=seed)
        out["human_brain"] = BioNetwork(
            name="Human Brain (consensus_0, RSN-balanced)",
            category="brain", adjacency=W_h,
            node_names=[f"r{i}" for i in range(W_h.shape[0])],
            description=("human group-consensus connectome (Damicelli "
                         f"consensus_0.npy), RSN-balanced subsample "
                         f"{target_size}/1015"),
            source="conn2res/damicelli_consensus_0")
        if verbose:
            print(f"  human: consensus_0.npy → RSN-balanced "
                  f"{target_size}/1015", flush=True)
    except Exception as e:
        if verbose:
            print(f"  human (corrected): {e}", flush=True)
        else:  # release: never drop a connectome silently
            print(f"  [brain_loader] WARNING human not loaded: {e}", flush=True)

    return out


if __name__ == "__main__":
    print("=== load_consensus_human_full ===")
    full = load_consensus_human_full()
    for k, v in full.items():
        print(f"  {k}: {v.shape} dtype={v.dtype} density="
              f"{(v!=0).sum() / (v.size):.4f}")
    print("\n=== load_brain_nets_corrected (target=200) ===")
    brain = load_brain_nets_corrected(target_size=200, seed=42, verbose=True)
    for k, v in brain.items():
        n = v.adjacency.shape[0]
        d = float((v.adjacency != 0).sum() / (n * n))
        print(f"  {k}: n={n} density={d:.4f}")
