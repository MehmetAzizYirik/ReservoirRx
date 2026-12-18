"""Native-size, de-duplicated network set (v6 arm 7).

Purpose: check that the 'no class is privileged' result is not an artefact of
bringing every network to N=200 (replicating small networks, randomly
subsampling large ones). Rules, applied in order:
  1. start from the v6 set (35) and add TRRUST v2 human and mouse GRNs
     (transposed to the row = target convention used everywhere else)
  2. one representation per pathway and organism: database-derived over
     hand-built; between two databases, the larger graph
       mapk_cascade -> kegg_mapk_human     nfkb_signaling -> kegg_nfkb_human
       wnt_pathway  -> kegg_wnt_human      tca_cycle      -> kegg_ecoli_tca
       biomodel_ecoli_glycolysis -> kegg_ecoli_glycolysis
       ecoli_carbon (hand-built E. coli carbon map) -> the two KEGG E. coli maps
       ecoli_grn and the five RegulonDB partitions -> regulondb_full
  3. STRING networks dropped (undirected functional association, not regulation)
  4. each network is reduced to its largest weakly connected component
     (isolated nodes carry no topology)
  5. above 500 nodes: one fixed connected subgraph of 500 nodes, grown
     breadth-first from the highest-degree node (undirected adjacency)
No replication, no random node subsampling. The repressilator stays as the
only non-evolved example and is reported, not tested as a class.
"""
from __future__ import annotations
import os, sys
from collections import deque
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6_common import np, load_networks_v6, ROOT

DROP = {"mapk_cascade", "nfkb_signaling", "wnt_pathway", "tca_cycle",
        "biomodel_ecoli_glycolysis", "ecoli_carbon", "ecoli_grn",
        "regulondb_global_regs", "regulondb_nap", "regulondb_two_component",
        "regulondb_stress_iron", "regulondb_sigma",
        "string_ecoli_global_regulators", "string_human_mapk_proteins"}
N_MAX = 500


def largest_wcc(W):
    A = (W != 0) | (W != 0).T
    n = len(A); seen = np.zeros(n, bool); best = []
    for s in range(n):
        if seen[s]:
            continue
        comp, q = [], deque([s]); seen[s] = True
        while q:
            u = q.popleft(); comp.append(u)
            for v in np.flatnonzero(A[u] & ~seen):
                seen[v] = True; q.append(v)
        if len(comp) > len(best):
            best = comp
    return np.sort(np.array(best))


def bfs_subgraph(W, n_max):
    A = (W != 0) | (W != 0).T
    start = int(np.argmax(A.sum(1)))
    seen = np.zeros(len(A), bool); seen[start] = True
    order, q = [start], deque([start])
    while q and len(order) < n_max:
        u = q.popleft()
        nb = np.flatnonzero(A[u] & ~seen)
        nb = nb[np.argsort(-A[nb].sum(1), kind="stable")]
        for v in nb:
            if len(order) >= n_max:
                break
            seen[v] = True; order.append(v); q.append(v)
    return np.sort(np.array(order))


def load_networks_native(verbose=True):
    from networks.biological import BioNetwork
    from run_crossorg_grn_v3_5 import load_trrust_grn
    nets = {n: v for n, v in load_networks_v6(verbose=False).items() if n not in DROP}
    for org in ("human", "mouse"):
        t = load_trrust_grn(org)
        nets[f"trrust_{org}"] = ("grn", BioNetwork(
            name=f"trrust_{org}", category="grn", adjacency=t.adjacency.T.copy(),
            node_names=t.node_names, source=t.source, directed=True, signed=True))
    out, info = {}, {}
    for name, (dom, net) in nets.items():
        W = net.adjacency
        idx = largest_wcc(W)
        W1 = W[np.ix_(idx, idx)]
        idx2 = bfs_subgraph(W1, N_MAX) if len(W1) > N_MAX else np.arange(len(W1))
        W2 = W1[np.ix_(idx2, idx2)]
        out[name] = (dom, BioNetwork(name=name, category=net.category, adjacency=W2,
                                     node_names=[f"n{i}" for i in range(len(W2))],
                                     source=getattr(net, "source", ""), directed=True,
                                     signed=True))
        info[name] = {"domain": dom, "n_raw": int(len(W)), "n_lcc": int(len(W1)),
                      "n_used": int(len(W2)), "links": int((W2 != 0).sum()),
                      "self_loops": int((np.diag(W2) != 0).sum()),
                      "neg_frac": float((W2 < 0).sum() / max(1, (W2 != 0).sum()))}
    if verbose:
        from collections import Counter
        print(f"[native] {len(out)} networks {dict(Counter(d for d, _ in out.values()))}",
              flush=True)
    return out, info
