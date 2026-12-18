"""Build the hemilineage-level graph of the male Drosophila CNS connectome.

Source: Berg et al. 2026, Cell 189:5504 (doi 10.1016/j.cell.2026.08.015),
male-cns v1.0 flat connectome (CC BY 4.0), downloaded to
<data root>/fly/male_cns_v1.0/ by fetch_fly.sh.

Nodes  : hemilineages (itoleeHl for the brain, trumanHl for the nerve cord);
         'putative_primary', 'TBD' and '*__prim' labels are not hemilineages
         and are dropped. Neurons without a hemilineage (optic-lobe intrinsic,
         sensory) are outside the graph.
Edges  : summed synapse counts between hemilineages. Neuron pairs below
         --min_pair synapses are dropped first (FlyWire convention, 5).
Signs  : per presynaptic neuron, from consensus_nt:
         acetylcholine +1; gaba, glutamate, histamine -1;
         dopamine, octopamine, serotonin, unclear 0 (counted, no sign).
         Stored as separate excitatory / inhibitory / unsigned count matrices,
         so the signed matrix is a downstream choice.
Orientation: W[i, j] = synapses from hemilineage j onto hemilineage i
         (row = target), the reservoir convention used everywhere in biorc.
The 152M-row edge table is streamed in record batches; peak memory stays
around 1 GB.
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np
import pyarrow as pa
import pyarrow.feather as pf
import pyarrow.ipc as ipc

# release: input <data root>/fly/male_cns_v1.0, output <data root>/fly (was external_fly/)
FLY = os.path.join(os.environ.get("RESERVOIRRX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")), "fly")
DATA = os.path.join(FLY, "male_cns_v1.0")
OUT = os.path.join(FLY, "fly_hemilineage_graph.npz")
SIGN = {"acetylcholine": 1, "gaba": -1, "glutamate": -1, "histamine": -1}
MIN_PAIR = int(sys.argv[1]) if len(sys.argv) > 1 else 5


def main():
    t0 = time.time()
    a = pf.read_table(os.path.join(DATA, "body-annotations-male-cns-v1.0-minconf-0.5.feather"),
                      columns=["bodyId", "itoleeHl", "trumanHl"]).to_pandas()
    hl = a.itoleeHl.fillna(a.trumanHl)
    bad = hl.isin(["putative_primary", "TBD"]) | hl.fillna("").str.endswith("__prim")
    a = a[hl.notna() & ~bad].assign(hl=hl[hl.notna() & ~bad])
    nt = pf.read_table(os.path.join(DATA, "body-neurotransmitters-male-cns-v1.0.feather"),
                       columns=["body", "consensus_nt"]).to_pandas()
    a = a.merge(nt, left_on="bodyId", right_on="body", how="left")
    names = np.array(sorted(a.hl.unique()))
    idx_of = {h: i for i, h in enumerate(names)}
    order = np.argsort(a.bodyId.values)
    bodies = a.bodyId.values[order]
    node = np.array([idx_of[h] for h in a.hl.values])[order]
    sgn = np.array([SIGN.get(x, 0) for x in a.consensus_nt.fillna("unclear")])[order]
    H = len(names)
    print(f"[fly] {len(bodies)} neurons in {H} hemilineages "
          f"({time.time()-t0:.0f}s)", flush=True)

    E = np.zeros((H, H)); I = np.zeros((H, H)); U = np.zeros((H, H))
    n_rows = n_kept = 0
    path = os.path.join(DATA, "connectome-weights-male-cns-v1.0-minconf-0.5.feather")
    with pa.memory_map(path) as src:
        rdr = ipc.open_file(src)
        for b in range(rdr.num_record_batches):
            rb = rdr.get_batch(b)
            pre = rb.column(0).to_numpy(); post = rb.column(1).to_numpy()
            w = rb.column(2).to_numpy()
            n_rows += len(w)
            m = w >= MIN_PAIR
            pre, post, w = pre[m], post[m], w[m]
            ip = np.searchsorted(bodies, pre); iq = np.searchsorted(bodies, post)
            ip[ip >= len(bodies)] = 0; iq[iq >= len(bodies)] = 0
            ok = (bodies[ip] == pre) & (bodies[iq] == post)
            ip, iq, w = ip[ok], iq[ok], w[ok].astype(float)
            n_kept += len(w)
            src_node, tgt_node, s = node[ip], node[iq], sgn[ip]
            for M, sel in ((E, s > 0), (I, s < 0), (U, s == 0)):
                np.add.at(M, (tgt_node[sel], src_node[sel]), w[sel])
            if b % 50 == 0:
                print(f"  batch {b}/{rdr.num_record_batches} rows {n_rows:,} "
                      f"kept {n_kept:,} ({time.time()-t0:.0f}s)", flush=True)
    # node-level transmitter purity (fraction of the dominant fast transmitter)
    purity = {}
    for h, g in a.groupby("hl"):
        v = g.consensus_nt.fillna("unclear").value_counts(normalize=True)
        purity[h] = {"dominant": v.index[0], "frac": float(v.iloc[0]),
                     "n": int(len(g))}
    np.savez_compressed(OUT, exc=E, inh=I, unsigned=U, names=names,
                        min_pair=MIN_PAIR)
    with open(OUT.replace(".npz", "_meta.json"), "w") as f:
        json.dump({"source": "male-cns v1.0 (Berg et al. 2026 Cell)",
                   "min_pair_synapses": MIN_PAIR, "n_hemilineages": H,
                   "n_neurons": int(len(bodies)), "edge_rows_total": n_rows,
                   "edge_rows_kept": n_kept, "sign_map": SIGN,
                   "purity": purity, "seconds": round(time.time() - t0)}, f,
                  indent=1)
    T = E + I + U
    print(f"[fly] done in {time.time()-t0:.0f}s  H={H}  links={(T>0).sum()} "
          f"density={(T>0).mean():.3f}  synapses exc/inh/unsigned = "
          f"{E.sum():.3g}/{I.sum():.3g}/{U.sum():.3g}", flush=True)


if __name__ == "__main__":
    main()
