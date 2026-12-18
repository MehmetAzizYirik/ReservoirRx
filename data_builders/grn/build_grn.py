#!/usr/bin/env python
"""Build curated / experimentally supported TF->target GRNs from the files in raw/.

Usage:  python build_grn.py            (run from anywhere; reads/writes <data root>/grn,
                                        <data root> = $RESERVOIRRX_DATA or <repo>/data)

Conventions (all networks):
  * nodes = genes (TFs and targets), node_names = source IDs (see per-network notes)
  * directed edge TF -> target, magnitude 1
  * sign +1 activation, -1 repression; unknown or dual (both + and - reported) -> +1 and
    counted in unsigned_frac
  * self-regulation kept as self-loops (diagonal), except where noted (Mtb TFOE)
  * MATRIX CONVENTION: W[i, j] = effect of SOURCE (TF) j on TARGET i  (row = target, column = TF).
    (TRRUST raw TSV lists TF first, i.e. the transpose of this.)
Outputs per network: <name>.npz (W float64, node_names, node_labels, unsigned_mask),
processed/<name>_edges.tsv (tf, target, sign, sign_known) and an entry in manifest.json.
"""
import json, os, re, glob, sys
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

SRC = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC)
from xlsx_min import read_xlsx  # minimal xlsx reader (no openpyxl on this env)

# release: inputs and outputs live in <data root>/grn (was the script folder)
HERE = os.path.join(os.environ.get("RESERVOIRRX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")), "grn")
RAW = os.path.join(HERE, "raw")
PROC = os.path.join(HERE, "processed")
os.makedirs(PROC, exist_ok=True)
os.makedirs(PROC, exist_ok=True)


# ---------------------------------------------------------------- core
def assemble(edges, labels=None):
    """edges: iterable of (tf, target, s) with s in {+1, -1, None(unknown), 0(dual)}.
    Duplicate (tf,target) records are merged: {+1}->+1, {-1}->-1, {+1,-1}->dual, only None->unknown;
    None combined with a definite sign keeps the definite sign."""
    rec = {}
    for tf, tg, s in edges:
        rec.setdefault((tf, tg), set()).add(s)
    final = {}
    for k, ss in rec.items():
        definite = {x for x in ss if x in (1, -1)}
        if 0 in ss or len(definite) == 2:
            final[k] = (1.0, False)          # dual -> +1, unsigned
        elif len(definite) == 1:
            final[k] = (float(definite.pop()), True)
        else:
            final[k] = (1.0, False)          # unknown -> +1, unsigned
    nodes = sorted({x for k in final for x in k})
    idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    W = np.zeros((n, n))
    U = np.zeros((n, n), dtype=bool)
    rows = []
    for (tf, tg), (w, known) in sorted(final.items()):
        W[idx[tg], idx[tf]] = w              # row = target, col = TF
        U[idx[tg], idx[tf]] = not known
        rows.append((tf, tg, int(w), int(known)))
    lab = [labels.get(x, x) if labels else x for x in nodes]
    return W, np.array(nodes), np.array(lab), U, pd.DataFrame(rows, columns=["tf", "target", "sign", "sign_known"])


def metrics(W, U):
    A = csr_matrix((W != 0).astype(np.int8))
    n = W.shape[0]
    L = int(A.nnz)
    _, wl = connected_components(A, directed=True, connection="weak")
    _, sl = connected_components(A, directed=True, connection="strong")
    wsz = np.bincount(wl); ssz = np.bincount(sl)
    selfl = np.diag(W) != 0
    on_cyc = (ssz[sl] > 1) | selfl
    return dict(n_nodes=int(n), n_links=L, lcc=int(wsz.max()), largest_scc=int(ssz.max()),
                nodes_on_cycles=int(on_cyc.sum()), cyclic=bool(on_cyc.any()),
                neg_frac=round(float((W < 0).sum() / L), 4),
                unsigned_frac=round(float(U.sum() / L), 4),
                self_loops=int(selfl.sum()),
                n_tfs=int((np.abs(W).sum(0) > 0).sum()))


MANIFEST = []


def save(name, edges, meta, labels=None):
    W, nodes, lab, U, df = assemble(edges, labels)
    m = metrics(W, U)
    np.savez_compressed(os.path.join(HERE, name + ".npz"), W=W, node_names=nodes, node_labels=lab,
                        unsigned_mask=U)
    df.to_csv(os.path.join(PROC, name + "_edges.tsv"), sep="\t", index=False)
    entry = dict(name=name, **meta, **m, matrix_convention="W[i,j] = effect of TF j on target i (row=target)")
    entry["passes_lcc16"] = m["lcc"] >= 16
    MANIFEST.append(entry)
    print(f"{name:32s} n={m['n_nodes']:6d} L={m['n_links']:7d} lcc={m['lcc']:6d} scc={m['largest_scc']:5d} "
          f"cyc={m['nodes_on_cycles']:5d} neg={m['neg_frac']:.3f} uns={m['unsigned_frac']:.3f} self={m['self_loops']}")


# ---------------------------------------------------------------- S. cerevisiae (YEASTRACT+)
def yeast():
    d = os.path.join(RAW, "yeastract", "parts")
    def load(kind):
        s = set()
        for f in sorted(glob.glob(os.path.join(d, f"chunk_*_{kind}.tsv"))):
            for line in open(f):
                p = line.strip().split(";")
                if len(p) == 2 and p[0] and p[1]:
                    s.add((p[0].upper(), p[1].upper()))
        return s
    nchunks = len(glob.glob(os.path.join(RAW, "yeastract", "chunk_*")))
    got = len(glob.glob(os.path.join(d, "chunk_*_all.tsv")))
    assert got == nchunks, f"YEASTRACT: only {got}/{nchunks} chunks downloaded"
    pos, neg, allp = load("pos"), load("neg"), load("all")
    edges = []
    for k in allp | pos | neg:
        s = 0 if (k in pos and k in neg) else (1 if k in pos else (-1 if k in neg else None))
        edges.append((k[0], k[1], s))
    save("scerevisiae_yeastract", edges, dict(
        organism="Saccharomyces cerevisiae (S288c)", source="YEASTRACT+ (Regulation Matrix, Documented)",
        version="queried 2026-10-15 (YEASTRACT+ live DB; Teixeira et al. 2023 NAR 51:D785)",
        source_url="https://yeastract-plus.org/yeastract/scerevisiae/formregmatrix.php",
        licence="YEASTRACT+ Terms of Usage (https://yeastract-plus.org/termsusage.php): no restrictions on use/"
                "redistribution beyond those of original data owners; must cite Teixeira et al. 2023; "
                "no wholesale republication that competes with YEASTRACT+",
        evidence="curated from literature; filter = documented regulations with SIMULTANEOUS DNA-binding AND "
                 "expression evidence (direct + functional)",
        notes="Edge set = 'and' query with activator+inhibitor; sign from separate activator-only / inhibitor-only "
              "queries (edge in both = dual -> +1 unsigned). Includes high-throughput ChIP-chip/ChIP-seq + "
              "TF-deletion expression studies curated by YEASTRACT. Node IDs = YEASTRACT gene names "
              "(standard name, or systematic ORF name when no standard name). Retrieved in 400-gene target "
              "chunks via fetch_yeastract.sh (bulk flat files are no longer public)."))


# ---------------------------------------------------------------- B. subtilis (SubtiWiki)
SUBTI_POS = {"activation", "transcription activation", "transcriptional activation"}
SUBTI_NEG = {"repression", "transcription repression", "auto-repression", "autorepression",
             "negative autoregulation", "anti-activation"}
SUBTI_UNK = {"unknown"}
SUBTI_SIGMA = {"sigma factor"}


def subtilis():
    d = pd.read_csv(os.path.join(RAW, "subtiwiki", "regulations-2026-10-15.csv"))
    d["mode"] = d["mode"].str.strip().str.lower()
    d = d[d["regulator locus"].notna() & d["gene locus"].notna()]
    labels = dict(zip(d["regulator locus"], d["regulator name"]))
    labels.update(dict(zip(d["gene locus"], d["gene name"])))
    def edges(with_sigma):
        out = []
        for r in d.itertuples(index=False):
            m = r.mode
            if m in SUBTI_POS: s = 1
            elif m in SUBTI_NEG: s = -1
            elif m in SUBTI_UNK: s = None
            elif with_sigma and m in SUBTI_SIGMA: s = 1
            else: continue
            out.append((r[0], r[3], s))
        return out
    meta = dict(organism="Bacillus subtilis 168", source="SubtiWiki v4 regulation export",
                version="export 2026-10-15 (SubtiWiki; Pedreira et al. 2022 NAR 50:D875)",
                source_url="https://subtiwiki.uni-goettingen.de/v4/regulation/exporter (via /v4/exports)",
                licence="No explicit data licence on the site; free public export, cite Pedreira et al. 2022 "
                        "(doi:10.1093/nar/gkab943). Research use is fine; check before redistribution.",
                evidence="manually curated from literature")
    save("bsubtilis_subtiwiki", edges(False), dict(meta, notes=(
        "Protein TFs only: modes activation(+1), repression/autorepression/negative autoregulation/anti-activation"
        "(-1), unknown(unsigned). EXCLUDED: sigma factors (see _withsigma variant), RNA-level control "
        "(riboswitches, RNA switch, T-box, attenuation, (anti)termination incl. protein antiterminators, "
        "sRNA/antisense, mRNA stability, translation control, transcription elongation) and 'indirect' effects. "
        "Node IDs = BSU locus tags (a few non-coding loci 'new_*'); node_labels = gene names.")), labels)
    save("bsubtilis_subtiwiki_withsigma", edges(True), dict(meta, notes=(
        "Same as bsubtilis_subtiwiki plus sigma factor -> promoter (+1) links (2.7k). Sigma links dominate "
        "and are not TF regulation in the strict sense; use only if RegulonDB arm also includes sigma.")), labels)


# ---------------------------------------------------------------- M. tuberculosis (ChIP-seq + TFOE)
def mtb():
    rows = read_xlsx(os.path.join(RAW, "mtb_turkarslan2015", "Turkarslan2015_SciData_Table3.xlsx"))
    hdr = rows[0]
    iTF, iTG, iDE = hdr.index("Transcription Factor"), hdr.index("Target Gene"), hdr.index("Differential Expression")
    edges, n_bind, n_self_dropped = [], 0, 0
    for r in rows[1:]:
        if len(r) <= iDE or r[iTF] == "Transcription Factor" or not r[iTF] or not r[iTG]:
            continue
        n_bind += 1
        de = r[iDE].strip()
        if de not in ("IND", "REP"):
            continue
        tf, tg = r[iTF].strip(), r[iTG].strip()
        if tf == tg:          # TF is itself overexpressed in TFOE -> its own transcript change is an artefact
            n_self_dropped += 1
            continue
        edges.append((tf, tg, 1 if de == "IND" else -1))
    save("mtuberculosis_chipseq_tfoe", edges, dict(
        organism="Mycobacterium tuberculosis H37Rv",
        source="Turkarslan et al. 2015 Sci Data 2:150010, Supplementary Table 3 (expanded Minch et al. 2015 Nat "
               "Commun 6:5829 ChIP-seq table, with Rustad et al. 2014 TF-overexpression response)",
        version="figshare 10.6084/m9.figshare.1249805 v1 (2015)",
        source_url="https://ndownloader.figshare.com/files/1806331",
        licence="CC BY 4.0 (figshare record and Sci Data article)",
        evidence="experimental: ChIP-seq binding peak at target start AND >1.5-fold differential expression of "
                 "target after inducing the TF (TFOE); sign IND=+1, REP=-1",
        notes=f"{n_bind} ChIP-seq binding rows in table; kept only bound+DE rows. Self-loops REMOVED "
              f"({n_self_dropped} rows): with TF overexpression the TF's own transcript change is an artefact, "
              f"so autoregulation cannot be assessed from this data. Node IDs = Rv locus tags. ChIP-seq is for "
              f"~140 TFs (one condition), not literature curated."))


# ---------------------------------------------------------------- A. thaliana (ATRM)
def ath():
    rows = read_xlsx(os.path.join(RAW, "ath_atrm", "Regulations_in_ATRM.xlsx"))
    hdr = rows[0]
    edges, labels = [], {}
    for r in rows[1:]:
        r = r + [""] * (7 - len(r))
        tf, tg, ar = r[0].strip().upper(), r[1].strip().upper(), r[4].strip().upper()
        if not re.match(r"^AT[1-5CM]G\d{5}$", tf) or not re.match(r"^AT[1-5CM]G\d{5}$", tg):
            continue
        labels.setdefault(tf, r[2].strip() or tf); labels.setdefault(tg, r[3].strip() or tg)
        edges.append((tf, tg, {"A": 1, "R": -1, "D": 0}.get(ar)))
    save("athaliana_atrm", edges, dict(
        organism="Arabidopsis thaliana", source="ATRM - Arabidopsis Transcriptional Regulatory Map "
        "(Jin et al. 2015 Mol Biol Evol 32:1767), 'Functionally confirmed transcriptional regulatory interactions'",
        version="Regulations_in_ATRM.xlsx (site last modified 2017-07-21)",
        source_url="https://atrm.gao-lab.org/for_download/Regulations_in_ATRM.xlsx",
        licence="No explicit licence; freely downloadable academic resource (CBI, Peking University); cite Jin et "
                "al. 2015 (doi:10.1093/molbev/msv058). Research use OK; check before redistribution.",
        evidence="manually curated from literature (TF binding + genetic/expression evidence); A/R/D annotation",
        notes="Chosen instead of AGRIS AtRegNet, which requires registration and whose download page now errors. "
              "A=+1, R=-1, D(dual)=+1 unsigned. Node IDs = AGI codes; node_labels = aliases from file."), labels)


# ---------------------------------------------------------------- D. melanogaster (TFLink small-scale)
def dmel():
    t = pd.read_csv(os.path.join(RAW, "dmel_tflink", "TFLink_Drosophila_melanogaster_interactions_SS_simpleFormat_v1.0.tsv"), sep="\t")
    t = t[t["Small-scale.evidence"] == "Yes"]
    edges = [(a, b, None) for a, b in zip(t["Name.TF"], t["Name.Target"])]
    save("dmelanogaster_tflink_ss", edges, dict(
        organism="Drosophila melanogaster",
        source="TFLink v1.0 small-scale interaction table (Liska et al. 2022 Database baac083); "
               "integrates REDfly, ORegAnno, GTRD small-scale entries",
        version="TFLink v1.0", source_url="https://cdn.netbiol.org/tflink/download_files/"
        "TFLink_Drosophila_melanogaster_interactions_SS_simpleFormat_v1.0.tsv",
        licence="'TFLink is freely available for non-commercial use' (https://tflink.net/faq/); underlying REDfly "
                "data CC BY-NC-ND 4.0. Non-commercial research use only.",
        evidence="small-scale experiments (EMSA, DNase I footprinting, reporter/curator-inferred CRM links, ChIP)",
        notes="NO SIGNS in source (all unsigned -> +1). Node IDs = FlyBase gene symbols as given by TFLink. "
              "REDfly itself not used directly: its new site gates downloads behind reCAPTCHA; DroID is offline."))


# ---------------------------------------------------------------- Human (CollecTRI via OmniPath)
AP1 = {"JUN", "JUNB", "JUND", "FOS", "FOSB", "FOSL1", "FOSL2"}
NFKB = {"RELA", "RELB", "REL", "NFKB1", "NFKB2"}


def human():
    d = pd.read_csv(os.path.join(RAW, "human_collectri", "collectri_omnipath_9606_20261015.tsv"), sep="\t")
    def name(src, sym):
        if src.startswith("COMPLEX:"):
            mem = set(sym.split("_"))
            if mem <= AP1: return "AP1"
            if mem <= NFKB: return "NFKB"
            return sym
        return sym
    edges = []
    for r in d.itertuples(index=False):
        tf = name(r.source, r.source_genesymbol)
        st, inh = bool(r.consensus_stimulation), bool(r.consensus_inhibition)
        s = 1 if (st and not inh) else (-1 if (inh and not st) else 0)
        edges.append((tf, r.target_genesymbol, s))
    save("hsapiens_collectri", edges, dict(
        organism="Homo sapiens", source="CollecTRI (Mueller-Dott et al. 2023 NAR 51:10934) via OmniPath web service",
        version="OmniPath interactions?datasets=collectri, retrieved 2026-10-15",
        source_url="https://omnipathdb.org/interactions?datasets=collectri&genesymbols=yes&organisms=9606&loops=yes"
                   "&fields=sources,references,curation_effort,extra_attrs&license=academic",
        licence="Composite (OmniPath): constituent resources mostly CC BY 4.0; TRRUST CC BY-SA 4.0; GEREDB AFL-3.0 "
                "(academic); DoRothEA-A informal. Fine for academic research; attribute CollecTRI + constituents.",
        evidence="curated / text-mined-then-curated literature meta-resource (12 resources); signed",
        notes="DUPLICATES TRRUST human already in project (TRRUST is a CollecTRI constituent) - one per organism "
              "to be decided. AP-1 and NF-kB complex sources merged to 'AP1'/'NFKB' as in decoupler "
              "get_collectri(split_complexes=False). Sign = OmniPath consensus_stimulation/inhibition; both or "
              "neither -> +1 unsigned. Node IDs = HGNC symbols."))


if __name__ == "__main__":
    for f in (yeast, subtilis, mtb, ath, dmel, human):
        try:
            f()
        except Exception as e:  # keep going; report failure
            print(f"FAILED {f.__name__}: {e!r}")
    with open(os.path.join(HERE, "manifest.json"), "w") as fh:
        json.dump(MANIFEST, fh, indent=1)
    print("wrote manifest.json with", len(MANIFEST), "networks")
