"""Structural characterisation of the reservoir networks.

Topology metrics, 3-node motif counts, the degree-preserving rewiring null,
and motif z-scores against that null. The z-scores — not the raw counts — are
what the manuscript correlates with reservoir gain; see `motif_zscore_vs_random`.
"""

import numpy as np
from typing import Optional


def louvain_modularity(W: np.ndarray, seed: int = 0) -> float:
    """Newman modularity Q from Louvain communities on undirected projection.
    Returns 0.0 if networkx is unavailable or the graph is empty."""
    n = W.shape[0]
    A = (np.abs(W) > 1e-10).astype(float)
    A_und = np.maximum(A, A.T)
    if n < 2 or A_und.sum() < 1:
        return 0.0
    try:
        import networkx as nx
        from networkx.algorithms import community as nx_comm
    except Exception:
        return 0.0
    G = nx.from_numpy_array(A_und, create_using=nx.Graph)
    if G.number_of_edges() == 0:
        return 0.0
    try:
        comms = nx_comm.louvain_communities(G, seed=seed)
        return float(nx_comm.modularity(G, comms))
    except Exception:
        return 0.0


def power_law_alpha(degrees: np.ndarray, xmin: int = 1) -> float:
    """MLE power-law exponent α ≈ 1 + n / Σ ln(k_i / xmin).
    Heavy tails (scale-free) give α in ~2–3. Returns 0.0 if the tail is too thin."""
    d = np.asarray(degrees, dtype=float)
    d = d[d >= xmin]
    if d.size < 5:
        return 0.0
    s = float(np.sum(np.log(d / xmin)))
    if s <= 0:
        return 0.0
    return 1.0 + d.size / s


def compute_topology_metrics(W: np.ndarray) -> dict:
    """
    Structural metrics for one network.

    Parameters
    ----------
    W : np.ndarray
        Adjacency matrix (possibly weighted and signed).

    Returns
    -------
    dict with topological metrics.
    """
    n = W.shape[0]
    A_binary = (np.abs(W) > 1e-10).astype(float)

    n_edges = int(np.count_nonzero(A_binary))
    density = n_edges / (n * (n - 1)) if n > 1 else 0.0

    in_degree = A_binary.sum(axis=1)
    out_degree = A_binary.sum(axis=0)
    total_degree = in_degree + out_degree

    eigenvalues = np.linalg.eigvals(W)
    spectral_radius = float(np.max(np.abs(eigenvalues)))

    # gap between the leading and second eigenvalue magnitudes
    abs_eigs = np.sort(np.abs(eigenvalues))[::-1]
    spectral_gap = float(abs_eigs[0] - abs_eigs[1]) if n > 1 else 0.0

    # Shannon entropy of the normalised eigenvalue magnitudes
    eig_mags = np.abs(eigenvalues)
    eig_mags = eig_mags / eig_mags.sum() if eig_mags.sum() > 0 else eig_mags
    spectral_entropy = -np.sum(eig_mags * np.log(eig_mags + 1e-15))

    clustering = _clustering_coefficient(A_binary)

    # fraction of edges that are reciprocated
    reciprocity = np.sum(A_binary * A_binary.T) / max(n_edges, 1)

    # inhibition is carried by the sign of the weight, not by a separate flag
    n_neg = int(np.sum(W < -1e-10))
    frac_inhibitory = n_neg / max(n_edges, 1)

    # weight heterogeneity: CV of the nonzero |weights|
    nonzero_weights = np.abs(W[np.abs(W) > 1e-10])
    if len(nonzero_weights) > 1:
        weight_cv = float(np.std(nonzero_weights) / np.mean(nonzero_weights))
    else:
        weight_cv = 0.0

    n_scc = _count_scc(A_binary)

    diameter = _estimate_diameter(A_binary)

    modularity = louvain_modularity(W)

    alpha_in = power_law_alpha(in_degree)
    alpha_out = power_law_alpha(out_degree)
    alpha_total = power_law_alpha(total_degree)

    return {
        "n_nodes": n,
        "n_edges": n_edges,
        "density": density,
        "mean_in_degree": float(in_degree.mean()),
        "std_in_degree": float(in_degree.std()),
        "max_in_degree": float(in_degree.max()),
        "mean_out_degree": float(out_degree.mean()),
        "degree_heterogeneity": float(total_degree.std() / max(total_degree.mean(), 1e-10)),
        "spectral_radius": spectral_radius,
        "spectral_gap": spectral_gap,
        "spectral_entropy": spectral_entropy,
        "clustering_coefficient": clustering,
        "reciprocity": reciprocity,
        "frac_inhibitory": frac_inhibitory,
        "weight_cv": weight_cv,
        "n_scc": n_scc,
        "diameter": diameter,
        "modularity": modularity,
        "power_law_alpha_in": alpha_in,
        "power_law_alpha_out": alpha_out,
        "power_law_alpha_total": alpha_total,
    }


def _clustering_coefficient(A: np.ndarray) -> float:
    """Mean clustering coefficient, computed on the undirected projection."""
    n = A.shape[0]
    A_und = np.maximum(A, A.T)
    cc_vals = []
    for i in range(n):
        neighbors = np.where(A_und[i] > 0)[0]
        k = len(neighbors)
        if k < 2:
            continue
        subgraph = A_und[np.ix_(neighbors, neighbors)]
        n_triangles = np.sum(subgraph) / 2  # each triangle counted twice
        possible = k * (k - 1) / 2
        cc_vals.append(n_triangles / possible)
    return float(np.mean(cc_vals)) if cc_vals else 0.0


def _count_scc(A: np.ndarray) -> int:
    """Number of strongly connected components (Kosaraju)."""
    n = A.shape[0]
    visited = [False] * n
    order = []

    def dfs1(v):
        stack = [v]
        while stack:
            node = stack[-1]
            if not visited[node]:
                visited[node] = True
            found_unvisited = False
            for w in range(n):
                if A[node, w] > 0 and not visited[w]:
                    stack.append(w)
                    found_unvisited = True
                    break
            if not found_unvisited:
                stack.pop()
                order.append(node)

    for v in range(n):
        if not visited[v]:
            dfs1(v)

    # second pass runs on the transpose, in reverse finishing order
    AT = A.T
    visited2 = [False] * n
    n_components = 0

    def dfs2(v):
        stack = [v]
        while stack:
            node = stack.pop()
            if visited2[node]:
                continue
            visited2[node] = True
            for w in range(n):
                if AT[node, w] > 0 and not visited2[w]:
                    stack.append(w)

    for v in reversed(order):
        if not visited2[v]:
            dfs2(v)
            n_components += 1

    return n_components


def _estimate_diameter(A: np.ndarray) -> int:
    """Longest shortest path, by BFS from every node. Unreachable pairs are
    ignored, so on a disconnected graph this is the largest within-component
    distance rather than an infinite diameter."""
    n = A.shape[0]
    max_dist = 0

    for source in range(n):
        dist = [-1] * n
        dist[source] = 0
        queue = [source]
        head = 0
        while head < len(queue):
            v = queue[head]
            head += 1
            for w in range(n):
                if A[v, w] > 0 and dist[w] == -1:
                    dist[w] = dist[v] + 1
                    queue.append(w)
                    max_dist = max(max_dist, dist[w])

    return max_dist


def count_motifs(W: np.ndarray) -> dict:
    """
    Count 3-node motifs and edge-level features in a directed graph.

    Raw counts scale with density, so they are not comparable across networks.
    For any motif-vs-performance analysis use `motif_zscore_vs_random`, which
    scores each count against the network's own degree-preserving null.

    Returns counts for:
      - ffl_coherent / ffl_incoherent: feed-forward loops (X→Y→Z and X→Z),
        coherent if signs combine constructively, incoherent otherwise.
      - feedback_loop_3: 3-cycles X→Y→Z→X.
      - cascade: linear chain X→Y→Z (no X→Z, no back-edges).
      - fan_out: X→Y, X→Z (no Y↔Z, no Y/Z→X).
      - fan_in: Y→X, Z→X (no Y↔Z, no X→Y/Z).
      - mutual_edges: count of bidirectional edges (i↔j).
      - self_loops: count of i→i edges.
      - coherence_ratio: ffl_coherent / (ffl_coherent + ffl_incoherent).
      - feedback_to_ffl_ratio: feedback_loop_3 / (ffl_coherent + ffl_incoherent).
    """
    n = W.shape[0]
    A = (np.abs(W) > 1e-10).astype(np.int8)
    S = np.sign(W).astype(np.int8)

    self_loops = int(np.trace(A))

    # triplet motifs are defined on the loop-free graph
    Anodi = A.copy()
    np.fill_diagonal(Anodi, 0)

    # once per unordered pair
    mutual_edges = int(np.sum(Anodi * Anodi.T) // 2)

    ffl_c = 0
    ffl_i = 0
    fbl3 = 0
    cascade = 0
    fan_out = 0
    fan_in = 0

    # The enumeration is O(n^3) in interpreted code. Above n = 300 the counts
    # come from a fixed 300-vertex subsample instead, so they are estimates and
    # are not on the same scale as an exhaustive count — only compare them via
    # z-scores against a null built the same way.
    if n > 300:
        rng = np.random.default_rng(0)
        sample = rng.choice(n, size=300, replace=False)
        idxs = np.array(sample)
        Asub = Anodi[np.ix_(idxs, idxs)]
        Ssub = S[np.ix_(idxs, idxs)]
        np.fill_diagonal(Ssub, 0)
        return _count_motifs_dense(Asub, Ssub, self_loops, mutual_edges)

    return _count_motifs_dense(Anodi, S, self_loops, mutual_edges)


def _count_motifs_dense(A: np.ndarray, S: np.ndarray,
                        self_loops: int, mutual_edges: int) -> dict:
    """Exhaustive triplet enumeration. `A` must already be loop-free."""
    n = A.shape[0]
    ffl_c = 0
    ffl_i = 0
    fbl3 = 0
    cascade = 0
    fan_out = 0
    fan_in = 0

    for i in range(n):
        for j in range(n):
            if i == j or not A[i, j]:
                continue
            for k in range(n):
                if k == i or k == j:
                    continue
                # i -> j -> k
                if A[j, k]:
                    if A[i, k]:
                        # FFL i->j->k with shortcut i->k;
                        # coherent iff sign(i,j)*sign(j,k) == sign(i,k)
                        if S[i, j] * S[j, k] == S[i, k]:
                            ffl_c += 1
                        else:
                            ffl_i += 1
                    elif A[k, i]:
                        # 3-cycle i->j->k->i
                        fbl3 += 1
                    else:
                        # cascade: no shortcut, no back-edges
                        if not A[k, j] and not A[j, i]:
                            cascade += 1
                # fan-out i->j, i->k with j and k mutually unconnected
                if A[i, k] and j < k:
                    if not A[j, k] and not A[k, j] and not A[j, i] and not A[k, i]:
                        fan_out += 1

    # fan-in: j->i and k->i, converging on centre i. Enumerated separately
    # because the fan-in condition requires the absence of i->j, which the
    # loop above excludes by construction.
    for i in range(n):
        for j in range(n):
            if j == i or not A[j, i] or A[i, j]:
                continue
            for k in range(j + 1, n):
                if k == i or not A[k, i] or A[i, k]:
                    continue
                if not A[j, k] and not A[k, j]:
                    fan_in += 1

    # A 3-cycle is reached once from each of its three vertices; the other
    # motifs are hit exactly once by the loop above, so only fbl3 is corrected.
    fbl3 = fbl3 // 3

    total_ffl = ffl_c + ffl_i
    coherence_ratio = ffl_c / total_ffl if total_ffl > 0 else 0.0
    fb_to_ffl = fbl3 / total_ffl if total_ffl > 0 else 0.0

    return {
        "ffl_coherent": int(ffl_c),
        "ffl_incoherent": int(ffl_i),
        "feedback_loop_3": int(fbl3),
        "cascade": int(cascade),
        "fan_out": int(fan_out),
        "fan_in": int(fan_in),
        "mutual_edges": int(mutual_edges),
        "self_loops": int(self_loops),
        "coherence_ratio": float(coherence_ratio),
        "feedback_to_ffl_ratio": float(fb_to_ffl),
    }


RATIO_MOTIFS = ("coherence_ratio", "feedback_to_ffl_ratio")


def degree_preserving_rewire(W: np.ndarray, n_swaps: int = 10,
                             rng: Optional[np.random.Generator] = None
                             ) -> np.ndarray:
    """Rewire W by double-edge swaps, preserving every node's in/out degree.

    Each swap takes edges (a,b) and (c,d) and rewires them to (a,d) and (c,b),
    carrying the weights along. Swaps that would create a self-loop or a
    duplicate edge are skipped. `n_swaps` is the number of attempts per edge.
    """
    if rng is None:
        rng = np.random.default_rng()
    W = W.copy()
    rows, cols = np.nonzero(W)
    if len(rows) < 2:
        return W
    edges = list(zip(rows.tolist(), cols.tolist()))
    edge_set = set(edges)

    for _ in range(max(1, n_swaps * len(edges))):
        i, j = rng.integers(0, len(edges), 2)
        if i == j:
            continue
        a, b = edges[i]
        c, d = edges[j]
        if a == d or c == b:
            continue
        if (a, d) in edge_set or (c, b) in edge_set:
            continue
        w1, w2 = W[a, b], W[c, d]
        W[a, b] = 0
        W[c, d] = 0
        W[a, d] = w1
        W[c, b] = w2
        edge_set.discard((a, b))
        edge_set.discard((c, d))
        edge_set.add((a, d))
        edge_set.add((c, b))
        edges[i] = (a, d)
        edges[j] = (c, b)
    return W


def motif_zscore_vs_random(W: np.ndarray, n_random: int = 200,
                           n_swaps: int = 10, seed: int = 0) -> dict:
    """Motif z-scores of W against degree-preserving rewired null graphs.

    z = (count_real - mean(count_null)) / std(count_null), so a motif is scored
    against what its own degree sequence already implies. Returns NaN for a
    motif whose null distribution is degenerate (std = 0), which happens for
    motifs a given degree sequence cannot vary — most often `self_loops`, which
    rewiring never creates.

    The null matches the degree-preserving null used for the reservoir
    comparisons, so motif enrichment and reservoir gain are scored against the
    same reference ensemble.
    """
    real = count_motifs(W)
    keys = [k for k in real if k not in RATIO_MOTIFS]

    rng = np.random.default_rng(seed)
    null = {k: [] for k in keys}
    for _ in range(n_random):
        m = count_motifs(degree_preserving_rewire(W, n_swaps=n_swaps, rng=rng))
        for k in keys:
            null[k].append(m[k])

    z = {}
    for k in keys:
        mu, sd = float(np.mean(null[k])), float(np.std(null[k]))
        z[k] = float((real[k] - mu) / sd) if sd > 1e-12 else float("nan")
    return z
