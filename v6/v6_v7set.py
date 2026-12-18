"""Expanded network set ("v7") for the size-matched comparison.

Rules (one representation per system; database over hand-built; for the same
organism and system the larger database):
  brain     the five conn2res connectomes + marmoset (Majka, bio2art),
            macaque (Markov 2014, bio2art; a different dataset from conn2res
            macaque), C. elegans hermaphrodite chemical synapses (Cook 2019),
            Drosophila larva (Winding 2023). The male-CNS hemilineage graph is
            kept separate as a robustness check (domain 'fly_mcns').
  grn       one TF->target network per organism: E. coli RegulonDB,
            human CollecTRI (supersedes TRRUST human, one of its sources),
            mouse TRRUST, yeast YEASTRACT (documented, binding + expression),
            B. subtilis SubtiWiki (protein TFs, no sigma factors, matching
            the RegulonDB regulator network), M. tuberculosis (Turkarslan 2015),
            Arabidopsis ATRM, Drosophila TFLink small-scale
  signaling SIGNOR 4.0 official pathways that are not disease-specific and
            not metabolic, whose largest connected component has a feedback
            cycle; among near-duplicate pairs (signed edge Jaccard > 0.5) the
            larger is kept. Replaces the KEGG signaling maps.
  crn       the 15 of arm 8 (7 native + 6 BioModels + BiGG iJO1366, iMM904)
  synthetic repressilator (reported only)
Each network is reduced to its largest weakly connected component; networks
above 2000 nodes are reduced to one fixed connected subgraph of 2000 nodes
grown breadth-first from the highest-degree node (memory bound only; the
size-matched subgraphs are at most 128 nodes).
"""
from __future__ import annotations
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6_common import np, spectral_radius, SR_EPS, DATA
from v6_native_set import load_networks_native, largest_wcc, bfs_subgraph

HERE = os.path.dirname(os.path.abspath(__file__))
# release: built networks live under the data root (was v6/data_extra)
EXTRA = DATA
CAP = 2000
GRN_FILES = {"hsapiens_collectri": "grn_human_collectri",
             "scerevisiae_yeastract": "grn_yeast_yeastract",
             "bsubtilis_subtiwiki": "grn_bsubtilis_subtiwiki",
             "mtuberculosis_chipseq_tfoe": "grn_mtb_turkarslan",
             "athaliana_atrm": "grn_athaliana_atrm",
             "dmelanogaster_tflink_ss": "grn_dmel_tflink"}
BRAIN_FILES = {"marmoset_majka": "marmoset_majka", "macaque_markov2014": "macaque_markov2014",
               "celegans_cook2019_herm_chem": "celegans_cook2019",
               "fly_larva_winding2023": "fly_larva_winding2023"}


def _bio(name, dom, W, names=None):
    from networks.biological import BioNetwork
    idx = largest_wcc(W)
    W = W[np.ix_(idx, idx)]
    if len(W) > CAP:
        j = bfs_subgraph(W, CAP); W = W[np.ix_(j, j)]
    return (dom, BioNetwork(name=name, category=dom, adjacency=np.asarray(W, float),
                            node_names=[f"n{i}" for i in range(len(W))],
                            source=name, directed=True, signed=True))


def signor_selection():
    m = json.load(open(os.path.join(EXTRA, "signaling", "manifest.json")))["pathways"]
    keep = [p for p in m if p.get("in_official_list") and p.get("saved")
            and p.get("category") not in ("disease", "metabolic") and not p.get("disease_specific")
            and (p.get("nodes_on_cycles_in_lcc") or 0) > 0]
    keep.sort(key=lambda p: -p["lcc"])
    chosen, dropped = [], []
    taken = set()
    for p in keep:
        dups = set()
        for d in p.get("near_duplicates") or []:
            if isinstance(d, dict):
                if (d.get("edge_jaccard") or d.get("jaccard") or 0) > 0.5:
                    dups.add(d.get("slug") or d.get("name"))
            else:
                dups.add(d)
        if dups & taken:
            dropped.append((p["slug"], sorted(dups & taken))); continue
        chosen.append(p); taken.add(p["slug"])
    return chosen, dropped


def load_networks_v7(verbose=True):
    import v6_arm8_sizecurve as A8
    import v6_native_set as NS
    NS.N_MAX = CAP                      # same cap for every large network
    base, _ = NS.load_networks_native(verbose=False)
    out = {}
    for n, (dom, net) in base.items():
        if dom in ("brain", "crn", "synthetic") or n in ("regulondb_full", "trrust_mouse"):
            if spectral_radius(net.adjacency) > SR_EPS:
                out[n] = (dom, net)
    out.update(A8.load_new_crns())
    for f, nm in GRN_FILES.items():
        z = np.load(os.path.join(EXTRA, "grn", f"{f}.npz"), allow_pickle=True)
        out[nm] = _bio(nm, "grn", z["W"])
    for f, nm in BRAIN_FILES.items():
        z = np.load(os.path.join(EXTRA, "brain", f"{f}.npz"), allow_pickle=True)
        out[nm] = _bio(nm, "brain", z["W"])
    chosen, dropped = signor_selection()
    for p in chosen:
        z = np.load(os.path.join(EXTRA, "signaling", p["saved"]), allow_pickle=True)
        out[p["slug"]] = _bio(p["slug"], "signaling", z["W"])
    if verbose:
        from collections import Counter
        print(f"[v7] {len(out)} networks {dict(Counter(d for d, _ in out.values()))}; "
              f"SIGNOR near-duplicates dropped: {dropped}", flush=True)
    return out
