"""v6 ARM 4 — signed fly connectome (Berg et al. 2026 male CNS, hemilineage level).

The one connectome with measured transmitter identity, used as a controlled
E/I experiment: the same topology and the same weight magnitudes, only the
signs differ between variants.

Graph: <data root>/fly/fly_hemilineage_graph.npz (data_builders/fly/v6_build_fly.py), 237
hemilineages, neuron pairs >= 5 synapses. Self-loops (within-hemilineage
synapses) are removed, as in the other connectomes and in Damicelli's
bio2art setup (keep_diag=False). Magnitude = total synapses on the link.
  fly_signed     sign = sign(excitatory - inhibitory synapses), ACh +,
                 GABA/Glu/histamine -; ties and unsigned links +
  fly_positive   |weights|, all excitatory (what every conn2res connectome is)
  fly_signshuf   the signed weights with signs permuted across links
                 (same E/I ratio, random placement; fixed seed)
  *_log          the same three with magnitude log1p(synapses)

Arm 2 protocol (real weights, published battery, corrected nulls) runs on all
six. Arm 1 (Damicelli) depends on the weights only through the rank order,
so it runs on fly_signed and fly_positive; each is split into chunks of
instances so the pool stays full (instance seeds differ by chunk name).
"""
from __future__ import annotations
import os, sys, json, time, argparse
from argparse import Namespace
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6_common import np, file_md5, ROOT, DATA
import v6_arm1_damicelli as A1
import v6_arm2_realweights as A2

# release: <data>/fly (was external_fly/)
GRAPH = os.path.join(DATA, "fly", "fly_hemilineage_graph.npz")


def fly_networks():
    from networks.biological import BioNetwork
    z = np.load(GRAPH, allow_pickle=True)
    E, I, U = z["exc"], z["inh"], z["unsigned"]
    T = E + I + U
    np.fill_diagonal(T, 0)
    sign = np.where(E - I < 0, -1.0, 1.0)
    names = [str(x) for x in z["names"]]
    rng = np.random.default_rng(20261014)
    mask = T > 0
    perm_sign = sign[mask].copy(); rng.shuffle(perm_sign)
    shuf = np.zeros_like(T); shuf[mask] = perm_sign
    out = {}
    for tag, mag in (("", T), ("_log", np.log1p(T))):
        for var, S in (("signed", sign), ("positive", np.ones_like(T)),
                       ("signshuf", shuf)):
            W = np.where(mask, S * mag, 0.0)
            out[f"fly_{var}{tag}"] = ("fly", BioNetwork(
                name=f"fly_{var}{tag}", category="brain", adjacency=W,
                node_names=names, description=f"male CNS hemilineage graph, {var}{tag}",
                source="Berg et al. 2026 Cell male-cns v1.0", directed=True,
                signed=(var != "positive")))
    return out


def run_pool(fn, items, workers, tag):
    t0 = time.time()
    with Pool(workers) as pool:
        for i, (n, msg) in enumerate(pool.imap_unordered(fn, items), 1):
            print(f"[arm4/{tag}] {i:2d}/{len(items)} {n:28s} {msg}  "
                  f"total {(time.time()-t0)/60:.1f} min", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--instances", type=int, default=50)
    p.add_argument("--chunks", type=int, default=5)
    p.add_argument("--repeats", type=int, default=50)
    p.add_argument("--lengths", type=int, nargs="+", default=list(range(5, 30, 2)))
    p.add_argument("--out", default=os.path.join(ROOT, "biorc_v6_arm4_fly"))
    a = p.parse_args()
    nets = fly_networks()
    W0 = nets["fly_signed"][1].adjacency
    print(f"[arm4] {len(nets)} fly variants, N={len(W0)}, links={(W0!=0).sum()}, "
          f"neg links={(W0<0).mean()/(W0!=0).mean():.2f}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump({"script": os.path.basename(__file__),
                   "md5": file_md5(os.path.abspath(__file__)),
                   "graph": GRAPH, "graph_md5": file_md5(GRAPH),
                   "params": vars(a), "variants": sorted(nets),
                   "started": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)

    # arm 2 protocol on all six variants (fast)
    from tasks.benchmarks import (generate_narma10, generate_mackey_glass,
                                  generate_lorenz, generate_channel_equalization)
    A2.TASKDATA = {"NARMA-10": generate_narma10(3000, seed=42),
                   "Mackey-Glass": generate_mackey_glass(3000, seed=42),
                   "Lorenz": generate_lorenz(3000, seed=42),
                   "Channel-EQ": generate_channel_equalization(3000, seed=42)}
    A2.NETS = nets
    A2.ARGS = Namespace(out=os.path.join(a.out, "arm2"), repeats=a.repeats)
    os.makedirs(os.path.join(A2.ARGS.out, "parts"), exist_ok=True)
    run_pool(A2.run_network, sorted(nets), min(a.workers, len(nets)), "arm2")

    # arm 1 (Damicelli) on signed and positive, split into instance chunks
    per = a.instances // a.chunks
    chunked = {}
    for base in ("fly_signed", "fly_positive"):
        for c in range(a.chunks):
            chunked[f"{base}#{c}"] = nets[base]
    A1.NETS = chunked
    A1.ARGS = Namespace(out=os.path.join(a.out, "arm1"), instances=per,
                        n_trials=1000, lengths=a.lengths)
    # paired design: signed and positive chunk c see the same W, W_in and task
    # data, so seeds are keyed on "fly#c" rather than on the variant name
    _seed = A1.stable_seed
    A1.stable_seed = lambda name, k=0: _seed(
        name.replace("fly_signed", "fly").replace("fly_positive", "fly"), k)
    os.makedirs(os.path.join(A1.ARGS.out, "parts"), exist_ok=True)
    run_pool(A1.run_network, sorted(chunked), a.workers, "arm1")
    print("[arm4] DONE", flush=True)


if __name__ == "__main__":
    main()
