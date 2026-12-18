#!/usr/bin/env python
"""Build extra connectomes for biorc v6 from the files in raw/.

Run:   python -I build_brain.py            (build)
       python -I build_brain.py --fetch    (download raw/ first)

Outputs (<data root>/brain, <data root> = $RESERVOIRRX_DATA or <repo>/data):
  <name>.npz      W (float64, n x n), node_names (str array)
  manifest.json   {"networks": [...], "conn2res_existing_sources": [...]}
  meta/           per-network side information (cell types, gap junctions, ...)

Conventions applied to every network (same as the conn2res connectomes used in v6):
  * W[i, j] = connection FROM node j TO node i   (row = target, column = source)
  * weights unsigned and positive (no sign / neurotransmitter applied)
  * self-loops removed (diagonal = 0)
"""
from __future__ import annotations

import csv
import json
import os
import pickle
import re
import subprocess
import sys
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

# release: inputs and outputs live in <data root>/brain (was the script folder)
HERE = os.path.join(os.environ.get("RESERVOIRRX_DATA", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")), 'brain')
RAW = os.path.join(HERE, 'raw')
META = os.path.join(HERE, 'meta')

B2A = os.path.join(RAW, 'bio2art_repo', 'bio2art', 'connectomes')
B2A_COMMIT = 'e46de2b7cb9b4063cb7b3728ef9d1b709be78c79'
COOK_XLSX = os.path.join(RAW, 'cook2019', 'SI5_corrected_July2020.xlsx')
WIND_DIR = os.path.join(RAW, 'winding2023')
WIND_S1 = os.path.join(WIND_DIR, 'Supplementary-Data-S1')


# --------------------------------------------------------------------------- fetch
def fetch():
    """Re-download raw files (total download ~16 MB)."""
    os.makedirs(RAW, exist_ok=True)
    if not os.path.isdir(os.path.join(RAW, 'bio2art_repo')):
        subprocess.run(['git', 'clone', '-q', 'https://github.com/AlGoulas/bio2art.git',
                        os.path.join(RAW, 'bio2art_repo')], check=True)
        subprocess.run(['git', '-C', os.path.join(RAW, 'bio2art_repo'), 'checkout', '-q',
                        B2A_COMMIT], check=True)
    os.makedirs(os.path.dirname(COOK_XLSX), exist_ok=True)
    if not os.path.exists(COOK_XLSX):
        subprocess.run(['curl', '-s', '-m', '170', '-o', COOK_XLSX,
                        'https://wormwiring.org/si/SI%205%20Connectome%20adjacency%20matrices,'
                        '%20corrected%20July%202020.xlsx'], check=True)
    os.makedirs(WIND_DIR, exist_ok=True)
    outer = os.path.join(WIND_DIR, 'PMC7614541_SupplementaryFiles.zip')
    if not os.path.exists(outer):
        subprocess.run(['curl', '-s', '-m', '170', '-o', outer,
                        'https://www.ebi.ac.uk/europepmc/webservices/rest/PMC7614541/'
                        'supplementaryFiles'], check=True)
    z = zipfile.ZipFile(outer)
    for n in z.namelist():
        if 'Supplementary_Data' in n or n.endswith('Supplementary_Material.pdf'):
            z.extract(n, WIND_DIR)
    s1 = zipfile.ZipFile(os.path.join(WIND_DIR, 'EMS175448-supplement-Supplementary_Data_S1.zip'))
    for n in s1.namelist():
        if not n.startswith('__MACOSX'):
            s1.extract(n, WIND_DIR)


# --------------------------------------------------------------------------- readers
class _NoGlobalsUnpickler(pickle.Unpickler):
    """bio2art name lists are pickled list[str]; refuse anything that needs a global."""
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f'blocked global {module}.{name}')


def load_bio2art(name):
    C = np.load(os.path.join(B2A, f'C_{name}.npy'), allow_pickle=False)
    with open(os.path.join(B2A, f'Names_{name}.lst'), 'rb') as f:
        names = _NoGlobalsUnpickler(f).load()
    assert isinstance(names, list) and all(isinstance(x, str) for x in names)
    assert C.shape == (len(names), len(names))
    return C.astype(np.float64), names


_NS = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'


def _col2idx(c):
    n = 0
    for ch in c:
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_xlsx_sheet(path, sheet_name):
    """Minimal xlsx reader (no openpyxl on the server). Returns {(row, col): str}."""
    z = zipfile.ZipFile(path)
    wb = ET.fromstring(z.read('xl/workbook.xml'))
    rels = ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))
    rid2target = {r.get('Id'): r.get('Target') for r in rels}
    rid = None
    for s in wb.iter(f'{{{_NS}}}sheet'):
        if s.get('name') == sheet_name:
            rid = s.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id')
    assert rid is not None, sheet_name
    ss = []
    if 'xl/sharedStrings.xml' in z.namelist():
        for si in ET.fromstring(z.read('xl/sharedStrings.xml')).findall(f'{{{_NS}}}si'):
            ss.append(''.join(t.text or '' for t in si.iter(f'{{{_NS}}}t')))
    root = ET.fromstring(z.read('xl/' + rid2target[rid]))
    cells = {}
    for c in root.iter(f'{{{_NS}}}c'):
        m = re.match(r'([A-Z]+)(\d+)', c.get('r'))
        key = (int(m.group(2)) - 1, _col2idx(m.group(1)))
        t, v = c.get('t'), c.find(f'{{{_NS}}}v')
        if t == 'inlineStr':
            cells[key] = ''.join(x.text or '' for x in c.iter(f'{{{_NS}}}t'))
        elif v is None:
            continue
        elif t == 's':
            cells[key] = ss[int(v.text)]
        else:
            cells[key] = v.text
    return cells


def cook_matrix(cells):
    """Cook SI5 layout: row 2 = column labels from col 3; col 2 = row labels from row 3;
    col 0 / row 0 = category headers. Returns (M, row_labels, col_labels, row_category)."""
    R = max(k[0] for k in cells) + 1
    C = max(k[1] for k in cells) + 1
    col_lab, col_idx = [], []
    for j in range(3, C):
        v = cells.get((2, j))
        if v is None:            # blank separator column, then a repeated label column
            break
        col_lab.append(v.strip()); col_idx.append(j)
    row_lab, row_idx, row_cat, cat = [], [], [], None
    for r in range(3, R):
        if (r, 0) in cells:
            cat = cells[(r, 0)].strip()
        v = cells.get((r, 2))
        if v is None:            # trailing repeated header row
            continue
        row_lab.append(v.strip()); row_idx.append(r); row_cat.append(cat)
    M = np.zeros((len(row_lab), len(col_lab)))
    for a, r in enumerate(row_idx):
        for b, j in enumerate(col_idx):
            v = cells.get((r, j))
            if v is not None:
                M[a, b] = float(v)
    return M, row_lab, col_lab, row_cat


# --------------------------------------------------------------------------- metrics
def finalize(W):
    W = np.asarray(W, dtype=np.float64).copy()
    assert W.ndim == 2 and W.shape[0] == W.shape[1]
    assert np.isfinite(W).all() and (W >= 0).all(), 'weights must be finite and >= 0'
    np.fill_diagonal(W, 0.0)
    return W


def metrics(W):
    n = W.shape[0]
    A = (W > 0)
    L = int(A.sum())
    G = csr_matrix(A.astype(np.int8))
    _, wl = connected_components(G, directed=True, connection='weak')
    _, sl = connected_components(G, directed=True, connection='strong')
    wsz = np.bincount(wl); ssz = np.bincount(sl)
    on_cyc = int(ssz[ssz > 1].sum())            # no self-loops, so cycles need SCC size > 1
    recip = float((A & A.T).sum() / L) if L else 0.0
    return dict(n_nodes=int(n), n_links=L, density=L / (n * (n - 1)),
                lcc=int(wsz.max()), largest_scc=int(ssz.max()),
                nodes_on_cycles=on_cyc, cyclic=bool(on_cyc > 0), reciprocity=recip)


def save(name, W, names):
    names = np.array([str(x) for x in names])
    assert len(names) == W.shape[0] and len(set(names)) == len(names)
    np.savez_compressed(os.path.join(HERE, f'{name}.npz'), W=W, node_names=names)


# --------------------------------------------------------------------------- builders
def build_marmoset():
    C, names = load_bio2art('Marmoset_Normalized')
    # bio2art stores network_original[i, j] = i (source) -> j (target). Check: FLNe is
    # normalised per injected TARGET, so sums over sources (axis 0 here) must be <= 1.
    assert C.sum(axis=0).max() <= 1.0 + 1e-9 and C.sum(axis=1).max() > 1.0
    W = finalize(C.T)
    nd = np.load(os.path.join(B2A, 'ND_Marmoset_Normalized.npy'), allow_pickle=False)
    pd.DataFrame({'area': names, 'neuron_density_per_mm3': nd}).to_csv(
        os.path.join(META, 'marmoset_majka_neuron_density.csv'), index=False)
    return W, names, dict(
        name='marmoset_majka', species='Callithrix jacchus (common marmoset)',
        resolution='region', weight='FLNe (fraction of extrinsically labelled neurons), retrograde tracer',
        source='bio2art package file C_Marmoset_Normalized.npy (55 injected cortical areas)',
        citation=('Majka P, et al. Towards a comprehensive atlas of cortical connections in a primate brain: '
                  'mapping tracer injection studies of the common marmoset into a reference digital template. '
                  'J Comp Neurol 524:2161-2181 (2016). doi:10.1002/cne.24023; packaged by Goulas A, et al. '
                  'Bio-instantiated recurrent neural networks, Neural Netw 142 (2021), used by Damicelli et al. '
                  '2022 PLoS Comput Biol.'),
        version=f'bio2art git {B2A_COMMIT} (2021-11-05)',
        source_url='https://github.com/AlGoulas/bio2art/tree/master/bio2art/connectomes',
        licence=('Data: CC-BY-SA 4.0 (Marmoset Brain Connectivity Atlas, https://www.marmosetbrain.org/about). '
                 'bio2art repository: MIT.'),
        notes=('Raw bio2art matrix is row=source, col=target (verified: column sums of FLNe <= 1, as FLNe is '
               'normalised per injected target); TRANSPOSED to row=target. Edge-complete among the 55 injected '
               'areas. Weights span ~5 orders of magnitude (min 4.6e-6, max 0.6); no log transform applied. '
               'Neuron densities (bio2art ND file) saved in meta/.'))


def build_macaque_markov():
    C, names = load_bio2art('Macaque_Normalized')
    assert C.sum(axis=0).max() <= 1.0 + 1e-9 and C.sum(axis=1).max() > 1.0
    W = finalize(C.T)
    return W, names, dict(
        name='macaque_markov2014', species='Macaca mulatta / fascicularis (macaque)',
        resolution='region', weight='FLNe, retrograde tracer',
        source='bio2art package file C_Macaque_Normalized.npy (29 injected cortical areas, M132 atlas)',
        citation=('Markov NT, et al. A weighted and directed interareal connectivity matrix for macaque '
                  'cerebral cortex. Cereb Cortex 24:17-36 (2014). doi:10.1093/cercor/bhs270'),
        version=f'bio2art git {B2A_COMMIT} (2021-11-05)',
        source_url='https://github.com/AlGoulas/bio2art/tree/master/bio2art/connectomes ; original http://core-nets.org',
        licence=('Data: no explicit licence found on core-nets.org (publicly released with the paper). '
                 'bio2art repository: MIT. Verify before redistribution.'),
        notes=('Distinct from the conn2res macaque (Modha & Singh 2010, CoCoMac collation, 242 regions, '
               'binary, directed). This is the tract-tracing Markov 29x29 edge-complete graph used by Damicelli 2022. '
               'Raw bio2art matrix row=source; TRANSPOSED to row=target (column sums <= 1 check).'))


def build_celegans():
    cells = read_xlsx_sheet(COOK_XLSX, 'hermaphrodite chemical')
    M, rlab, clab, rcat = cook_matrix(cells)
    # Legend (TITLE AND LEGEND sheet): "For chemical connections, rows give the pre-synaptic
    # cell, columns give the post-synaptic cell."  -> M[pre, post].
    assert len(rlab) == 300 and set(rlab) <= set(clab)
    cidx = {c: k for k, c in enumerate(clab)}
    # Neurons = all row cells (300) + neurons that appear only as columns in neuron blocks
    # (CANL/CANR: no chemical output). Include them only if they receive any chemical input.
    extra = [c for c in ('CANL', 'CANR') if c in cidx and M[:, cidx[c]].sum() > 0]
    neurons = rlab + extra
    n = len(neurons)
    pre_post = np.zeros((n, n))
    pre_post[:len(rlab), :] = M[:, [cidx[c] for c in neurons]]
    W = finalize(pre_post.T)                      # -> W[post, pre]
    cats = rcat + ['CAN (column-only in sheet)'] * len(extra)
    pd.DataFrame({'neuron': neurons, 'category': cats}).to_csv(
        os.path.join(META, 'celegans_cook2019_herm_neuron_categories.csv'), index=False)
    # Gap junctions: recorded, NOT included in W.
    g = read_xlsx_sheet(COOK_XLSX, 'hermaphrodite gap jn symmetric')
    Gm, grl, gcl, _ = cook_matrix(g)
    gi = {c: k for k, c in enumerate(grl)}; gj = {c: k for k, c in enumerate(gcl)}
    keep = [x for x in neurons if x in gi and x in gj]
    G = np.zeros((n, n))
    pos = {x: k for k, x in enumerate(neurons)}
    for a in keep:
        for b in keep:
            G[pos[a], pos[b]] = Gm[gi[a], gj[b]]
    np.fill_diagonal(G, 0.0)
    np.savez_compressed(os.path.join(META, 'celegans_cook2019_herm_gapjn_symmetric.npz'),
                        G=G, node_names=np.array(neurons))
    gsym = bool(np.allclose(G, G.T))
    gap = dict(n_gap_pairs_undirected=int((np.triu(G) > 0).sum()), gap_symmetric=gsym,
               neurons_missing_from_gap_sheet=[x for x in neurons if x not in keep])
    excluded = [c for c in ('CANL', 'CANR') if c not in extra]
    return W, neurons, dict(
        name='celegans_cook2019_herm_chem', species='Caenorhabditis elegans (adult hermaphrodite)',
        resolution='neuron',
        weight=('chemical synapse strength = total number of EM serial sections of connectivity '
                '(accounts for synapse number and size), NOT a raw synapse count'),
        source=("Cook et al. 2019 Supplementary Information 5, 'Connectome adjacency matrices, corrected "
                "July 2020', sheet 'hermaphrodite chemical', neuron x neuron block"),
        citation=('Cook SJ, Jarrell TA, Brittin CA, et al. Whole-animal connectomes of both Caenorhabditis '
                  'elegans sexes. Nature 571:63-71 (2019). doi:10.1038/s41586-019-1352-7'),
        version='SI 5, corrected July 2020 (WormWiring)',
        source_url='https://wormwiring.org/pages/adjacency.html',
        licence=('No explicit licence stated on wormwiring.org; files are the paper SI, distributed openly by '
                 'the authors (Emmons lab). Use with citation; verify before redistribution.'),
        notes=(f'Legend: rows=pre, cols=post; TRANSPOSED to row=target(post). Nodes = the 300 neurons '
               f'that are rows of the sheet (pharyngeal 20, sensory, inter, motor, sex-specific HSN/VC)'
               f'{" + " + ",".join(extra) if extra else ""}; '
               f'{"excluded (no chemical synapses): " + ",".join(excluded) + "; " if excluded else ""}'
               f'muscles, glia and end organs (columns only) dropped. Gap junctions NOT included; symmetric '
               f'gap-junction matrix on the same node order saved to meta/celegans_cook2019_herm_gapjn_symmetric.npz '
               f'({gap}). No neurotransmitter/sign applied. Category per neuron in meta/.'))


def build_fly_larva():
    A = pd.read_csv(os.path.join(WIND_S1, 'all-all_connectivity_matrix.csv'), index_col=0)
    A.columns = A.columns.astype(int)
    assert (A.index.values == A.columns.values).all()
    # Orientation check: total input synapses per neuron (inputs.csv) must match COLUMN sums
    # if rows are presynaptic.
    inp = pd.read_csv(os.path.join(WIND_S1, 'inputs.csv'), index_col=0)
    tin = (inp.axon_input + inp.dendrite_input).reindex(A.index)
    r_col = np.corrcoef(tin, A.sum(0))[0, 1]; r_row = np.corrcoef(tin, A.sum(1))[0, 1]
    assert r_col > 0.9 and r_col > r_row, (r_col, r_row)
    # all-all equals aa+ad+da+dd (checked)
    tot = 0.0
    for t in ('aa', 'ad', 'da', 'dd'):
        B = pd.read_csv(os.path.join(WIND_S1, f'{t}_connectivity_matrix.csv'), index_col=0)
        B.columns = B.columns.astype(int)
        tot += B.reindex(index=A.index, columns=A.columns).values
    assert np.array_equal(tot, A.values)
    n_self = int((np.diag(A.values) > 0).sum())
    W = finalize(A.values.T)                      # -> W[post, pre]
    names = [str(x) for x in A.index]
    # cell-type annotation (S2: left_id, right_id, celltype, ...)
    s2 = pd.read_csv(os.path.join(WIND_DIR, 'EMS175448-supplement-Supplementary_Data_S2.csv'), dtype=str)
    lab = {}
    for _, r in s2.iterrows():
        for side in ('left_id', 'right_id'):
            if r[side] != 'no pair' and isinstance(r[side], str):
                lab[r[side]] = (r['celltype'], r.get('additional_annotations'), r.get('level_7_cluster'))
    pd.DataFrame({'skid': names,
                  'celltype': [lab.get(s, (None,))[0] for s in names],
                  'additional_annotations': [lab.get(s, (None, None))[1] for s in names],
                  'level_7_cluster': [lab.get(s, (None, None, None))[2] for s in names]}).to_csv(
        os.path.join(META, 'fly_larva_winding2023_celltypes.csv'), index=False)
    n_annot = sum(1 for s in names if s in lab)
    return W, names, dict(
        name='fly_larva_winding2023', species='Drosophila melanogaster (1st-instar larva), brain',
        resolution='neuron',
        weight='synapse count, ALL edge types summed (axo-dendritic + axo-axonic + dendro-dendritic + dendro-axonic)',
        source="Winding et al. 2023 Supplementary Data S1, all-all_connectivity_matrix.csv",
        citation=('Winding M, Pedigo BD, Barnes CL, et al. The connectome of an insect brain. Science '
                  '379:eadd9330 (2023). doi:10.1126/science.add9330'),
        version='Supplementary Data S1 (author manuscript EMS175448, Europe PMC PMC7614541)',
        source_url='https://www.ebi.ac.uk/europepmc/webservices/rest/PMC7614541/supplementaryFiles',
        licence='CC BY (Europe PMC author manuscript licence, PMC7614541)',
        notes=(f'Raw matrix rows=presynaptic, cols=postsynaptic (verified: per-neuron input synapses from '
               f'inputs.csv correlate r={r_col:.3f} with column sums vs r={r_row:.3f} with row sums); '
               f'TRANSPOSED to row=target. all-all = aa+ad+da+dd exactly (checked). {n_self} self-connections '
               f'removed. Node names = CATMAID skeleton ids; {n_annot}/{len(names)} annotated with cell type '
               f'from Data S2 (meta/fly_larva_winding2023_celltypes.csv). The axo-dendritic-only matrix '
               f'(ad_connectivity_matrix.csv) is in raw/ if wanted. No neurotransmitter/sign applied '
               f'(not provided in the supplement).'))


CONN2RES_EXISTING = [
    dict(name='human', path='external/conn2res/examples/data/human', nodes=1015,
         source=('[provenance inferred, folder README only says "[1]"] Lausanne-2008 1015-region parcellation, 70 healthy subjects, DSI tractography '
                 '(Griffa A, Alemán-Gómez Y, Hagmann P (2019) Structural connectomics in brain diseases, '
                 'Zenodo doi:10.5281/zenodo.2872624), consensus networks per Betzel et al. 2019 '
                 'Netw Neurosci; as used in conn2res (Suárez et al. 2024 Nat Commun).'),
         note='undirected (symmetric) diffusion-MRI structural connectivity'),
    dict(name='macaque_modha', nodes=242,
         source='Modha DS & Singh R (2010) PNAS 107:13485 - CoCoMac collation of long-distance pathways'),
    dict(name='mouse', nodes=112,
         source=('Rubinov M, Ypma RJF, Watson C, Bullmore ET (2015) PNAS 112:10032 - derived from the Allen '
                 'Mouse Brain Connectivity Atlas (Oh et al. 2014 Nature). bio2art Mouse_Ypma_Oh (56 regions) '
                 'is the same source -> not added.')),
    dict(name='rat', nodes=73,
         source='Bota M, Sporns O, Swanson LW (2015) PNAS 112:E2093 - rat cortical association connectome (BAMS)'),
    dict(name='drosophila', nodes=49,
         source=('Chiang A-S et al. (2011) Curr Biol 21:1 - FlyCircuit adult fly, 49 local processing units. '
                 'bio2art C_Drosophila (49x49) is the same source.')),
]


def main():
    if '--fetch' in sys.argv:
        fetch()
    os.makedirs(META, exist_ok=True)
    nets = []
    for builder in (build_marmoset, build_celegans, build_fly_larva, build_macaque_markov):
        W, names, info = builder()
        save(info['name'], W, names)
        m = metrics(W)
        entry = {k: info[k] for k in ('name', 'species', 'resolution', 'source', 'citation', 'version',
                                      'source_url', 'licence')}
        entry.update(m)
        entry['weight'] = info['weight']
        entry['matrix_convention'] = 'W[i, j] = connection from j to i (row = target); diagonal = 0; unsigned'
        entry['weight_min_nonzero'] = float(W[W > 0].min())
        entry['weight_max'] = float(W.max())
        entry['notes'] = info['notes']
        nets.append(entry)
        print(f"{info['name']:30s} n={m['n_nodes']:5d} L={m['n_links']:7d} dens={m['density']:.4f} "
              f"lcc={m['lcc']} scc={m['largest_scc']} cyc_nodes={m['nodes_on_cycles']} "
              f"recip={m['reciprocity']:.3f}", flush=True)
    with open(os.path.join(HERE, 'manifest.json'), 'w') as f:
        json.dump({'networks': nets, 'conn2res_existing_sources': CONN2RES_EXISTING,
                   'skipped': [
                       dict(name='mouse_ypma_oh (bio2art)', reason='duplicates conn2res mouse (Rubinov/Oh 2015)'),
                       dict(name='mouse_gamanut2018 (bio2art, 19 cortical areas, FLNe)',
                            reason=('distinct from conn2res mouse but not added (only one extra mammalian set '
                                    'requested). NB: in bio2art this file is stored row=TARGET (row sums <= 1), '
                                    'opposite to the bio2art macaque/marmoset files.')),
                       dict(name='human_betzel (bio2art, 57 regions)',
                            reason='human DWI, undirected; overlaps conn2res human source family'),
                   ]}, f, indent=2)


if __name__ == '__main__':
    main()
