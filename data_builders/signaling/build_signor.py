#!/usr/bin/env python
"""Build directed, signed molecular networks for every SIGNOR curated pathway.

Reproduces everything in <data root>/signaling from its raw/ folder (no network
access needed; fetch_signor.sh downloads raw/).

Sources (SIGNOR 4.0, licence CC BY 4.0, https://signor.uniroma2.it/about/):
  raw/pathway_list.tsv           https://signor.uniroma2.it/getPathwayData.php?list
  raw/pathway_descriptions.tsv   https://signor.uniroma2.it/getPathwayData.php?description
  raw/all_pathway_relations.tsv  https://signor.uniroma2.it/getPathwayData.php?relations
  raw/per_pathway/<ID>.tsv       https://signor.uniroma2.it/getPathwayData.php?pathway=<ID>&relations=only
  raw/Oct2026_release.txt        https://signor.uniroma2.it/releases/Oct2026_release.txt (full dataset, provenance only)
  raw/kegg_project_cache/*.json  copies of ~/.biorc_cache/kegg_hsa*.json (project KEGG nets, for overlap only;
                                 optional, kegg_overlap.json is not used by the analyses)

Rules
  nodes : molecular entities only. Kept entity types: protein, complex,
          proteinfamily, chemical, smallmolecule, mirna, fusion protein,
          ncrna, antibody. Dropped: phenotype, stimulus.
          Node key = SIGNOR/UniProt/ChEBI ID (ChEBI prefix case-normalised).
          A node is in the network only if it has >= 1 kept causal edge.
  edges : effect starting with "up-regulates" -> +1, "down-regulates" -> -1.
          "form complex", "unknown" and empty effects are dropped.
          Direct and indirect relations are both kept; evidence organism
          (tax_id) is not filtered (entities are mapped to human IDs).
          Several relations (distinct SIGNOR relation IDs) for the same
          ordered pair are summed; W = sign(sum); a sum of 0 drops the pair.
  matrix: W[i, j] = effect of SOURCE j on TARGET i (row = target).
          Self-loops (A regulates A) are kept on the diagonal.

Outputs
  <slug>.npz            for official-list pathways with LCC >= 16
  unlisted/<slug>.npz   for pathway IDs present in the bulk relations but
                        absent from the official ?list (LCC >= 16)
  manifest.json         every pathway (official + unlisted), with reasons
  kegg_overlap.json     gene-symbol overlap with the project's KEGG nets
"""
from __future__ import annotations
import csv, json, os, re, sys
from collections import defaultdict
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

# release: inputs and outputs live in <data root>/signaling (was the script folder)
HERE = os.path.join(os.environ.get("RESERVOIRRX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")), "signaling")
RAW = os.path.join(HERE, "raw")
MIN_LCC = 16
SR_EPS = 1e-8
DOWNLOAD_DATE = "2026-10-15"
RELEASE = "SIGNOR 4.0 (pathway API snapshot 2026-10-15; latest bulk release file Oct2026_release.txt)"
BASE = "https://signor.uniroma2.it/getPathwayData.php"

KEEP_TYPES = {"protein", "complex", "proteinfamily", "chemical", "smallmolecule",
              "mirna", "fusion protein", "ncrna", "antibody"}
DROP_TYPES = {"phenotype", "stimulus"}

# --- manual annotation of pathway context (by SIGNOR ID; "" = GPCR_Breast Cancer) ---
DISEASE = {
    "SIGNOR-AML", "SIGNOR-AD", "SIGNOR-CCN", "SIGNOR-CRC", "SIGNOR-CROHN_DENDR",
    "SIGNOR-CROHN_LYMPHOCYTE", "SIGNOR-EI", "SIGNOR-FIP", "SIGNOR-FSGS", "SIGNOR-Fibrosis",
    "SIGNOR-GBM", "SIGNOR-GIP", "SIGNOR-GPCR_CRC", "SIGNOR-GPCR_HCC", "SIGNOR-GPCR_PC",
    "SIGNOR-GPCR_Prostate_Cancer", "", "SIGNOR-HT", "SIGNOR-IA", "SIGNOR-IAIP",
    "SIGNOR-IBD_IEC", "SIGNOR-LBC", "SIGNOR-LIP", "SIGNOR-MM", "SIGNOR-MSP", "SIGNOR-NS",
    "SIGNOR-NSCLCN", "SIGNOR-OKIP", "SIGNOR-PC", "SIGNOR-PD", "SIGNOR-PDAP", "SIGNOR-ReS",
    "SIGNOR-RMS", "SIGNOR-SARS-COV-APOPTOSIS", "SIGNOR-SARS-CoV-MAPK-Pathway", "SIGNOR-SCAAE",
    "SIGNOR-SCCS", "SIGNOR-SCFI", "SIGNOR-SCIR", "SIGNOR-SCISOVG", "SIGNOR-SCSG",
    "SIGNOR-SCUP", "SIGNOR-TC", "SIGNOR-TCIP", "SIGNOR-ULCERATIVE_COLITIS_LYMPHOCYTE",
    "SIGNOR-MD",  # mitochondrial dynamics in T cell exhaustion (cancer / chronic infection context)
    # unlisted (cancer / AML sub-maps)
    "SIGNOR-AML-ASXL1", "SIGNOR-AML-BCRABL", "SIGNOR-AML-DNMT3A", "SIGNOR-AML-FLT3",
    "SIGNOR-AML-FusionProteins", "SIGNOR-AML-IDH-TET", "SIGNOR-AML-IDH_TET", "SIGNOR-AML-KIT",
    "SIGNOR-AML-MLL", "SIGNOR-AML-NP1", "SIGNOR-AML1-ETO", "SIGNOR-AML_TF", "SIGNOR-AML_TRIPLETS",
    "SIGNOR-AML_miRNA", "SIGNOR-NPM1-FLT3-DNMT3A", "SIGNOR-NPM1_new", "SIGNOR-FIIA", "SIGNOR-FIS",
    "SIGNOR-WNT/FLT3", "SIGNOR-DD", "SIGNOR-ES", "SIGNOR-HC", "SIGNOR-MC", "SIGNOR-PCP",
    "SIGNOR-PGC", "SIGNOR-RS", "SIGNOR-TSC", "SIGNOR-WC",
}
METABOLIC = {
    "SIGNOR-AAAM", "SIGNOR-CAC", "SIGNOR-CB", "SIGNOR-CM", "SIGNOR-FABO",
    "SIGNOR-FattyAcidSynthesis", "SIGNOR-FM", "SIGNOR-FX", "SIGNOR-G", "SIGNOR-Glycogenolysis",
    "SIGNOR-Glycolysis", "SIGNOR-GM", "SIGNOR-GP", "SIGNOR-KBM", "SIGNOR-NM", "SIGNOR-PPP",
    "SIGNOR-RAM", "SIGNOR-REP", "SIGNOR-SHB", "SIGNOR-THM", "SIGNOR-VDM", "SIGNOR-VKC",
    "SIGNOR-XS",
}

# topical correspondence to the project's KEGG pathways (judged by name/scope)
KEGG_TOPIC = {
    "hsa04010": ("MAPK", ["SIGNOR-EGF", "SIGNOR-P38", "SIGNOR-P38_Myogenesis", "SIGNOR-SAPK-JNK",
                          "SIGNOR-SARS-CoV-MAPK-Pathway", "SIGNOR-NS"]),
    "hsa04064": ("NF-kB", ["SIGNOR-NFKBC", "SIGNOR-NFKBNC", "SIGNOR-TA", "SIGNOR-IL1R", "SIGNOR-TLR"]),
    "hsa04310": ("Wnt", ["SIGNOR-WNT", "SIGNOR-WNT_Myogenesis", "SIGNOR-WC", "SIGNOR-WNT/FLT3"]),
    "hsa04151": ("PI3K-Akt", ["SIGNOR-PI3K-AKT", "SIGNOR-INSR"]),
    "hsa04150": ("mTOR", ["SIGNOR-MS", "SIGNOR-MC", "SIGNOR-AMPK"]),
    "hsa04210": ("Apoptosis", ["SIGNOR-DR", "SIGNOR-MCAPO", "SIGNOR-IOA", "SIGNOR-SARS-COV-APOPTOSIS"]),
}


def read_tsv(path):
    with open(path, newline="") as fh:
        rd = csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)
        hdr = next(rd)
        return [dict(zip(hdr, row)) for row in rd if row]


def norm_id(x: str) -> str:
    return re.sub(r"^chebi:", "CHEBI:", x.strip(), flags=re.I)


def sign_of(effect: str) -> int:
    e = effect.strip().lower()
    if e.startswith("up-regulates"):
        return 1
    if e.startswith("down-regulates"):
        return -1
    return 0


def slugify(pid: str, name: str) -> str:
    core = pid[len("SIGNOR-"):] if pid.startswith("SIGNOR-") else (pid or name)
    s = re.sub(r"[^A-Za-z0-9_-]+", "-", core).strip("-").lower()
    return "signor_" + s


def build(rows):
    """rows -> (W, node_ids, node_names, node_types, info)."""
    info = defaultdict(int)
    pair_rel = defaultdict(dict)  # (src, tgt) -> {signor_id: sign}
    names, types = {}, {}
    for r in rows:
        ta, tb = r["typea"].strip(), r["typeb"].strip()
        info["rows"] += 1
        if ta in DROP_TYPES or tb in DROP_TYPES:
            info["dropped_phenotype_or_stimulus"] += 1
            continue
        if ta not in KEEP_TYPES or tb not in KEEP_TYPES:
            info["dropped_other_type"] += 1
            continue
        s = sign_of(r["effect"])
        if s == 0:
            info["dropped_noncausal_effect"] += 1
            continue
        a, b = norm_id(r["ida"]), norm_id(r["idb"])
        names.setdefault(a, r["entitya"].strip()); names.setdefault(b, r["entityb"].strip())
        types.setdefault(a, ta); types.setdefault(b, tb)
        rid = r["signor_id"].strip() or f"row{info['rows']}"
        pair_rel[(a, b)][rid] = s
        info["kept_relations"] += 1
    conflicts, edges = [], {}
    for (a, b), rel in pair_rel.items():
        vals = list(rel.values())
        tot = sum(vals)
        if 1 in vals and -1 in vals:
            conflicts.append({"source": names[a], "target": names[b], "n_up": vals.count(1),
                              "n_down": vals.count(-1), "resolved": int(np.sign(tot))})
        if tot != 0:
            edges[(a, b)] = int(np.sign(tot))
    nodes = sorted({x for e in edges for x in e}, key=lambda k: (names[k].lower(), k))
    idx = {k: i for i, k in enumerate(nodes)}
    n = len(nodes)
    W = np.zeros((n, n), dtype=float)
    for (a, b), s in edges.items():
        W[idx[b], idx[a]] = s  # row = target, column = source
    # display names: unique; append ID on collision
    disp = [names[k] for k in nodes]
    cnt = defaultdict(int)
    for d in disp:
        cnt[d] += 1
    disp = [f"{d}|{k}" if cnt[d] > 1 else d for d, k in zip(disp, nodes)]
    info["sign_conflict_pairs"] = len(conflicts)
    info["sign_conflict_dropped"] = sum(1 for c in conflicts if c["resolved"] == 0)
    info["self_loops"] = int(np.count_nonzero(np.diag(W))) if n else 0
    return W, nodes, disp, [types[k] for k in nodes], dict(info), conflicts


def metrics(W):
    n = W.shape[0]
    if n == 0:
        return dict(n_nodes=0, n_links=0, lcc=0, neg_frac=None, cyclic=False, largest_scc=0,
                    nodes_on_cycles=0, sr_abs_lcc=0.0, sr_signed_lcc=0.0, lcc_idx=[])
    A = (W != 0).astype(float)
    G = csr_matrix(A)
    nw, lw = connected_components(G, directed=True, connection="weak")
    sizes = np.bincount(lw)
    lcc_lab = int(np.argmax(sizes))
    lcc_idx = np.where(lw == lcc_lab)[0]
    ns, ls = connected_components(G, directed=True, connection="strong")
    ssz = np.bincount(ls)
    selfl = np.diag(A) != 0
    on_cyc = (ssz[ls] > 1) | selfl
    Al = A[np.ix_(lcc_idx, lcc_idx)]
    Wl = W[np.ix_(lcc_idx, lcc_idx)]
    sr_abs = float(np.max(np.abs(np.linalg.eigvals(Al)))) if len(lcc_idx) else 0.0
    sr_sig = float(np.max(np.abs(np.linalg.eigvals(Wl)))) if len(lcc_idx) else 0.0
    cyc_lcc = bool(on_cyc[lcc_idx].any())
    nl = int(A.sum())
    return dict(
        n_nodes=int(n), n_links=nl, lcc=int(len(lcc_idx)),
        neg_frac=round(float((W < 0).sum()) / nl, 4) if nl else None,
        cyclic=cyc_lcc, cyclic_by_spectral=bool(sr_abs > SR_EPS),
        largest_scc=int(ssz.max()), largest_scc_in_lcc=int(ssz[np.unique(ls[lcc_idx])].max()),
        nodes_on_cycles=int(on_cyc.sum()), nodes_on_cycles_in_lcc=int(on_cyc[lcc_idx].sum()),
        sr_abs_lcc=round(sr_abs, 6), sr_signed_lcc=round(sr_sig, 6),
        n_weak_components=int(nw), lcc_idx=lcc_idx.tolist(),
    )


def main():
    rel = read_tsv(os.path.join(RAW, "all_pathway_relations.tsv"))
    by_pid = defaultdict(list)
    names_in_rel = {}
    for r in rel:
        key = (r["pathway_id"].strip(), r["pathway_name"].strip())
        by_pid[key[0]].append(r)
        names_in_rel[key[0]] = key[1]
    official = []
    with open(os.path.join(RAW, "pathway_list.tsv")) as fh:
        for line in fh.read().splitlines():
            pid, name = line.split("\t")
            official.append((pid.strip(), name.strip()))
    off_ids = {p for p, _ in official}
    unlisted = sorted((p, names_in_rel[p]) for p in by_pid if p not in off_ids)

    # cross-check bulk vs per-pathway API files (signor_id sets)
    xcheck = {}
    for pid, _ in official + unlisted:
        f = os.path.join(RAW, "per_pathway", pid.replace("/", "_") + ".tsv")
        if pid and os.path.exists(f):
            per = read_tsv(f)
            xcheck[pid] = sorted(r["signor_id"] for r in per) == sorted(r["signor_id"] for r in by_pid.get(pid, []))

    os.makedirs(os.path.join(HERE, "unlisted"), exist_ok=True)
    manifest, slugs, all_conflicts = [], set(), {}
    protein_sets, edge_sets = {}, {}
    for group, items in (("official", official), ("unlisted", unlisted)):
        for pid, name in items:
            slug = slugify(pid, name)
            assert slug not in slugs, slug
            slugs.add(slug)
            rows = by_pid.get(pid, [])
            if pid == "" and rows:  # blank-ID pathway (GPCR_Breast Cancer) in SIGNOR's own files
                assert {r["pathway_name"].strip() for r in rows} == {name}
            W, ids, disp, typ, info, confl = build(rows)
            m = metrics(W)
            lcc_idx = m.pop("lcc_idx")
            tax = defaultdict(int)
            for r in rows:
                tax[r["tax_id"].strip() or "NA"] += 1
            src = (f"{BASE}?pathway={pid}&relations=only" if pid
                   else f"{BASE}?relations (rows with empty pathway_id, pathway_name='{name}')")
            entry = dict(
                name=name, slug=slug, signor_id=pid or None, organism="Homo sapiens",
                in_official_list=(group == "official"),
                disease_specific=pid in DISEASE,
                category=("disease" if pid in DISEASE else "metabolic" if pid in METABOLIC
                          else "signaling/cellular process"),
                **m, n_raw_relations=len(rows), build_info=info,
                evidence_tax_ids=dict(tax),
                bulk_matches_per_pathway_api=xcheck.get(pid),
                source_url=src, download_date=DOWNLOAD_DATE, release=RELEASE, licence="CC BY 4.0",
            )
            notes = []
            if pid == "":
                notes.append("SIGNOR serves this pathway with an empty pathway ID; built from bulk file by name")
            if len(rows) == 0:
                notes.append("API returns header only (no relations)")
            if name.lower() == "mrna maturation":
                notes.append("two official IDs share the name 'mRNA maturation'")
            if info.get("sign_conflict_pairs"):
                notes.append(f"{info['sign_conflict_pairs']} ordered pair(s) had both + and - relations; "
                             f"{info['sign_conflict_dropped']} dropped (sum 0)")
            if group == "unlisted":
                notes.append("present in ?relations bulk file but not in official ?list")
            entry["notes"] = notes
            if confl:
                all_conflicts[slug] = confl
            if m["lcc"] >= MIN_LCC:
                out = os.path.join(HERE, slug + ".npz") if group == "official" else \
                    os.path.join(HERE, "unlisted", slug + ".npz")
                np.savez_compressed(out, W=W, node_names=np.array(disp, dtype=str),
                                    node_ids=np.array(ids, dtype=str), node_types=np.array(typ, dtype=str),
                                    lcc_mask=np.isin(np.arange(len(ids)), lcc_idx),
                                    convention=np.array("W[i,j] = effect of source j on target i (row = target)"))
                entry["saved"] = os.path.relpath(out, HERE)
                entry["excluded_reason"] = None
            else:
                entry["saved"] = None
                entry["excluded_reason"] = ("no relations in SIGNOR" if len(rows) == 0 else
                                            "no causal molecular edges" if m["n_nodes"] == 0 else
                                            f"LCC {m['lcc']} < {MIN_LCC}")
            manifest.append(entry)
            protein_sets[pid] = {d.split("|")[0] for d, t in zip(disp, typ) if t == "protein"}
            tt, ss = np.nonzero(W)
            edge_sets[slug] = {(ids[a], ids[b], W[b, a]) for a, b in zip(ss, tt)} if entry["saved"] else None

    # near-duplicate saved networks (signed edge-set Jaccard > 0.5)
    for e in manifest:
        e["near_duplicates"] = []
        A = edge_sets.get(e["slug"])
        if not A:
            continue
        for e2 in manifest:
            B = edge_sets.get(e2["slug"])
            if B and e2["slug"] != e["slug"]:
                j = len(A & B) / len(A | B)
                if j > 0.5:
                    e["near_duplicates"].append({"slug": e2["slug"], "edge_jaccard": round(j, 3)})

    # KEGG overlap (project's cached KEGG nets; labels = first gene symbol per KGML entry)
    kegg = {}
    for kid, (kname, topical) in KEGG_TOPIC.items():
        f = os.path.join(RAW, "kegg_project_cache", f"kegg_{kid}.json")
        if not os.path.exists(f):
            continue
        labs = {re.sub(r"\.\.\.$", "", x).strip() for x in json.load(open(f))["node_names"]}
        labs = {x for x in labs if not re.match(r"^C\d{5}$", x)}  # drop KEGG compounds
        ov = []
        for e in manifest:
            ps = protein_sets.get(e["signor_id"] or "", set())
            if not ps:
                continue
            k = len(ps & labs)
            ov.append(dict(slug=e["slug"], name=e["name"], shared=k,
                           frac_of_kegg=round(k / len(labs), 3),
                           jaccard=round(k / len(ps | labs), 3), saved=e["saved"] is not None))
        ov.sort(key=lambda d: -d["jaccard"])
        kegg[kid] = dict(name=kname, n_kegg_gene_labels=len(labs),
                         topical_signor=[p for p in topical],
                         top_by_jaccard=ov[:6])

    with open(os.path.join(HERE, "manifest.json"), "w") as fh:
        json.dump(dict(
            source="SIGNOR (https://signor.uniroma2.it), " + RELEASE,
            licence="Creative Commons Attribution 4.0 International (CC BY 4.0); stated on https://signor.uniroma2.it/about/",
            citation="Lo Surdo P, Iannuccelli M, Karis K, et al. SIGNOR 4.0: the 2025 update with focus on phosphorylation data. Nucleic Acids Res 2025, gkaf1237. doi:10.1093/nar/gkaf1237",
            api_doc="https://signor.uniroma2.it/APIs.php",
            convention="W[i, j] = effect of SOURCE j on TARGET i (row = target); +1 up-regulates, -1 down-regulates",
            min_lcc=MIN_LCC, download_date=DOWNLOAD_DATE,
            n_official=sum(e["in_official_list"] for e in manifest),
            n_unlisted=sum(not e["in_official_list"] for e in manifest),
            pathways=manifest), fh, indent=1)
    with open(os.path.join(HERE, "sign_conflicts.json"), "w") as fh:
        json.dump(all_conflicts, fh, indent=1)
    with open(os.path.join(HERE, "kegg_overlap.json"), "w") as fh:
        json.dump(kegg, fh, indent=1)

    off = [e for e in manifest if e["in_official_list"]]
    kept = [e for e in off if e["saved"]]
    print(f"official: {len(off)}  kept (LCC>={MIN_LCC}): {len(kept)}  cyclic among kept: "
          f"{sum(e['cyclic'] for e in kept)}  disease among kept: {sum(e['disease_specific'] for e in kept)}")
    un = [e for e in manifest if not e["in_official_list"]]
    print(f"unlisted: {len(un)}  kept: {sum(bool(e['saved']) for e in un)}")
    print("bulk/per-pathway mismatches:", [k for k, v in xcheck.items() if v is False])


if __name__ == "__main__":
    main()
