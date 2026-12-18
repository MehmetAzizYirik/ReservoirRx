"""Builds S1 Table (network set) and S2 Table (per-network results) as CSV."""
import os, sys, json, csv, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v6_common import np, ROOT
from v6_v7set import load_networks_v7, signor_selection
import scipy.sparse as sp, scipy.sparse.csgraph as cg

OUT = os.path.join(ROOT, "biorc_v6_analysis")
SRC = {  # name prefix / exact -> (organism, source, licence, citation key)
 "fly_brain": ("Drosophila melanogaster", "conn2res (FlyCircuit)", "see conn2res", "chiang2011"),
 "mouse_brain": ("Mus musculus", "conn2res (Allen, Rubinov 2015)", "see conn2res", "rubinov2015"),
 "rat_brain": ("Rattus norvegicus", "conn2res (Bota 2015)", "see conn2res", "bota2015"),
 "macaque_brain": ("Macaca mulatta", "conn2res (Modha & Singh 2010)", "see conn2res", "modha2010"),
 "human_brain": ("Homo sapiens", "conn2res consensus (Griffa 2019)", "see conn2res", "griffa2019"),
 "marmoset_majka": ("Callithrix jacchus", "bio2art / marmosetbrain.org", "CC BY-SA 4.0", "majka2016"),
 "macaque_markov2014": ("Macaca mulatta", "bio2art / core-nets.org", "not stated (rebuilt, not redistributed)", "markov2014"),
 "celegans_cook2019": ("Caenorhabditis elegans", "WormWiring, Cook 2019 SI 5", "not stated (rebuilt, not redistributed)", "cook2019"),
 "fly_larva_winding2023": ("Drosophila melanogaster larva", "Winding 2023 Data S1 (Europe PMC)", "CC BY", "winding2023"),
 "regulondb_full": ("Escherichia coli", "RegulonDB", "RegulonDB terms (academic)", "salgado2024"),
 "trrust_mouse": ("Mus musculus", "TRRUST v2", "CC BY-SA 4.0", "han2018"),
 "grn_human_collectri": ("Homo sapiens", "CollecTRI via OmniPath", "CC BY 4.0 (composite)", "mullerdott2023"),
 "grn_yeast_yeastract": ("Saccharomyces cerevisiae", "YEASTRACT+ documented", "terms of use (no republication)", "teixeira2023"),
 "grn_bsubtilis_subtiwiki": ("Bacillus subtilis", "SubtiWiki v4", "not stated (free export)", "pedreira2022"),
 "grn_mtb_turkarslan": ("Mycobacterium tuberculosis", "Turkarslan 2015 Table 3 (figshare)", "CC BY 4.0", "turkarslan2015"),
 "grn_athaliana_atrm": ("Arabidopsis thaliana", "ATRM confirmed interactions", "not stated (academic)", "jin2015"),
 "grn_dmel_tflink": ("Drosophila melanogaster", "TFLink small-scale", "non-commercial", "liska2022"),
 "bigg_iJO1366_ecoli": ("Escherichia coli", "BiGG iJO1366", "BiGG terms (free)", "orth2011"),
 "bigg_iMM904_yeast": ("Saccharomyces cerevisiae", "BiGG iMM904", "BiGG terms (free)", "mo2009"),
 "kegg_": ("Escherichia coli", "KEGG pathway map", "KEGG licence (not redistributed)", "kanehisa2025"),
 "biomodel_glycolysis_yeast": ("Saccharomyces cerevisiae", "BioModels BIOMD0000000064 (Teusink 2000)", "CC0", "teusink2000"),
 "biomodel_mapk_kholodenko": ("generic", "BioModels BIOMD0000000010 (Kholodenko 2000)", "CC0", "kholodenko2000"),
 "biomodel_nfkb_proctor": ("Saccharomyces cerevisiae", "BioModels BIOMD0000000297 (Ciliberto 2003, morphogenesis checkpoint; internal id kept for seeds)", "CC0", "ciliberto2003"),
 "biomodel_egfr_signaling": ("Rattus norvegicus (PC12)", "BioModels BIOMD0000000033 (Brown 2004)", "CC0", "brown2004"),
 "schoeberl": ("Homo sapiens", "BioModels BIOMD0000000019", "CC0", "schoeberl2002"),
 "birtwistle": ("Homo sapiens", "BioModels BIOMD0000000175", "CC0", "birtwistle2007"),
 "levchenko": ("generic", "BioModels BIOMD0000000014", "CC0", "levchenko2000"),
 "sasagawa": ("Rattus norvegicus (PC12)", "BioModels BIOMD0000000049", "CC0", "sasagawa2005"),
 "singh2006": ("Homo sapiens", "BioModels BIOMD0000000151", "CC0", "singh2006"),
 "calzone": ("generic", "BioModels BIOMD0000000183 (Stefan 2008, calmodulin; internal id kept for seeds)", "CC0", "stefan2008"),
 "glycolysis": ("Homo sapiens", "hand-built from KEGG hsa00010", "project", "kanehisa2025"),
 "repressilator": ("synthetic", "Elowitz & Leibler 2000", "project", "elowitz2000"),
 "signor_": ("Homo sapiens", "SIGNOR 4.0 pathway", "CC BY 4.0", "losurdo2026"),
}

def meta(name):
    if name in SRC: return SRC[name]
    for k, v in SRC.items():
        if name.startswith(k): return v
    return ("", "", "", "")

def cyc(W):
    A = W != 0
    k, lab = cg.connected_components(sp.csr_matrix(A), directed=True, connection="strong")
    s = np.bincount(lab); on = (s[lab] > 1) | np.diag(A)
    return float(on.mean()), int(s.max())

nets = load_networks_v7(verbose=False)
rows10 = {(r["name"], r["n"]): r for r in json.load(open(os.path.join(OUT, "v6_arm10_summary.json")))["rows"]}
with open(os.path.join(OUT, "S1_Table_networks.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["network", "class", "organism", "source", "licence", "citation_key", "nodes_used", "links",
                "self_loops", "negative_link_fraction", "fraction_nodes_on_cycle", "largest_SCC",
                "sizes_entered"])
    for name in sorted(nets, key=lambda n: (nets[n][0], n)):
        dom, net = nets[name]; W = net.adjacency
        cf, scc = cyc(W); org, src, lic, key = meta(name)
        sizes = [n for n in (16, 32, 64, 128) if (name, n) in rows10]
        w.writerow([name, dom, org, src, lic, key, len(W), int((W != 0).sum()), int((np.diag(W) != 0).sum()),
                    round(float((W < 0).sum() / max(1, (W != 0).sum())), 3), round(cf, 3), scc,
                    " ".join(map(str, sizes)) or "none (< 16 nodes)"])

from build_s2 import write_s2
from pathlib import Path

write_s2(Path(OUT) / "S2_Table_results.csv", Path(OUT) / "v6_arm10_summary.json",
         Path(ROOT) / "biorc_v6_arm10_v7/parts", Path(ROOT) / "biorc_v6_arm13_esp/parts")
print("Wrote S1 and S2")
