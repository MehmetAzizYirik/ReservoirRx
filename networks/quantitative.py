"""
Retrieval of measured edge weights for biological networks from public
databases. Every retriever returns a BioNetwork whose weights come from
measurements rather than hand annotation:

  1. BioModels/SBML → kinetic parameters (Km, Vmax, kcat) as CRN edge weights
  2. STRING DB → protein-protein interaction confidence scores (0-1000)
  3. KEGG REST API → pathway relations with activation/inhibition types
  4. RegulonDB → E. coli GRN weighted by regulatory sign × evidence strength
  5. GEO/Expression Atlas → co-expression correlation matrices (not implemented)

All of these need network access to the respective APIs; results are cached as
JSON under ~/.biorc_cache/ so each download happens once.

Requires requests, numpy and lxml; the SBML path additionally uses
python-libsbml if it is installed, falling back to ElementTree if not.
"""

import numpy as np
import os
import json
import logging
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple

try:
    from biorc.networks.biological import BioNetwork
except ImportError:
    # release: the repository root itself is the import root (the original
    # code assumed the repository folder was named 'biorc')
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from networks.biological import BioNetwork

logger = logging.getLogger(__name__)

# Download cache. Default ~/.biorc_cache; release: override with BIORC_CACHE.
CACHE_DIR = Path(os.environ.get("BIORC_CACHE", str(Path.home() / ".biorc_cache"))).expanduser()


def _ensure_cache_dir():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _load_cache(name: str) -> Optional[dict]:
    """Load cached data if available."""
    path = CACHE_DIR / f"{name}.json"
    if path.exists():
        with open(path) as f:
            data = json.load(f)
        logger.info(f"Loaded cache: {path}")
        return data
    return None


def _save_cache(name: str, data: dict):
    """Save data to cache."""
    _ensure_cache_dir()
    path = CACHE_DIR / f"{name}.json"
    with open(path, 'w') as f:
        json.dump(data, f, indent=2)
    logger.info(f"Saved cache: {path}")


def fetch_biomodel_sbml(model_id: str) -> str:
    """
    Download SBML XML from BioModels.

    Parameters
    ----------
    model_id : str
        BioModels identifier, e.g. 'BIOMD0000000064' (Teusink2000 glycolysis)

    Common model IDs:
        - BIOMD0000000064: Teusink2000 yeast glycolysis (14 metabolites, 16 reactions)
        - BIOMD0000000176: Edelstein1996 MAPK cascade
        - BIOMD0000000033: Brown2004 EGFR signaling (229 species)
        - BIOMD0000000010: Kholodenko2000 MAPK cascade (8 species, 10 reactions)
        - BIOMD0000000297: Proctor2008 NF-κB (27 species)
        - BIOMD0000000006: Tyson1991 cell cycle (6 species)
        - BIOMD0000000049: Hofmeyr2001 TCA cycle
        - BIOMD0000000051: Chassagnole2002 E.coli glycolysis (18 metabolites)
        - BIOMD0000000236: Borisov2009 EGFR (92 species)
    """
    import requests

    url = f"https://www.ebi.ac.uk/biomodels/model/download/{model_id}?filename={model_id}_url.xml"
    alt_url = f"https://www.ebi.ac.uk/biomodels/{model_id}?format=sbml"

    for u in [url, alt_url]:
        try:
            resp = requests.get(u, timeout=30)
            if resp.status_code == 200 and '<sbml' in resp.text.lower():
                return resp.text
        except Exception as e:
            logger.warning(f"Failed to fetch {u}: {e}")
            continue

    # Last resort: ask the model's file listing for the real SBML filename.
    url3 = f"https://www.ebi.ac.uk/biomodels/model/files/{model_id}"
    try:
        resp = requests.get(url3, timeout=30)
        if resp.status_code == 200:
            files_data = resp.json()
            main_file = files_data.get('main', [{}])
            if main_file:
                fname = main_file[0].get('name', '')
                if fname:
                    sbml_url = f"https://www.ebi.ac.uk/biomodels/model/download/{model_id}?filename={fname}"
                    resp2 = requests.get(sbml_url, timeout=30)
                    if resp2.status_code == 200:
                        return resp2.text
    except:
        pass

    raise ConnectionError(f"Could not download SBML for {model_id}")


def parse_sbml_to_network(sbml_text: str, model_name: str = "SBML Model",
                           use_libsbml: bool = True) -> BioNetwork:
    """
    Parse SBML XML into a BioNetwork with quantitative kinetic weights.

    Strategy:
      - Extract species (nodes) and reactions
      - For each reaction, extract kinetic parameters (Km, Vmax, kcat, k_on, k_off)
      - Edge weight = normalized kinetic strength:
        * For substrates→products via enzyme: Vmax/Km (catalytic efficiency proxy)
        * For modifiers (activators/inhibitors): sign from SBO term or name heuristics
      - Normalize all weights to [-1, 1] range preserving relative magnitudes

    Parameters
    ----------
    sbml_text : str
        Raw SBML XML content.
    use_libsbml : bool
        If True, try python-libsbml (more robust). Falls back to lxml if unavailable.
    """
    if use_libsbml:
        try:
            return _parse_sbml_libsbml(sbml_text, model_name)
        except ImportError:
            logger.info("python-libsbml not installed, falling back to lxml parser")

    return _parse_sbml_lxml(sbml_text, model_name)


def _parse_sbml_libsbml(sbml_text: str, model_name: str) -> BioNetwork:
    """Parse SBML using python-libsbml (pip install python-libsbml)."""
    import libsbml

    reader = libsbml.SBMLReader()
    doc = reader.readSBMLFromString(sbml_text)
    model = doc.getModel()

    if model is None:
        raise ValueError("Could not parse SBML model")

    species_ids = []
    species_names = {}
    for i in range(model.getNumSpecies()):
        sp = model.getSpecies(i)
        sid = sp.getId()
        species_ids.append(sid)
        species_names[sid] = sp.getName() or sid

    n = len(species_ids)
    idx_map = {sid: i for i, sid in enumerate(species_ids)}
    W = np.zeros((n, n))

    for i in range(model.getNumReactions()):
        rxn = model.getReaction(i)

        kl = rxn.getKineticLaw()
        params = {}
        if kl:
            for j in range(kl.getNumLocalParameters()):
                p = kl.getLocalParameter(j)
                params[p.getId().lower()] = p.getValue()
            for j in range(kl.getNumParameters()):
                p = kl.getParameter(j)
                params[p.getId().lower()] = p.getValue()

        weight = _compute_kinetic_weight(params, rxn.getId())

        # Substrates → products
        reactant_ids = [rxn.getReactant(j).getSpecies()
                        for j in range(rxn.getNumReactants())]
        product_ids = [rxn.getProduct(j).getSpecies()
                       for j in range(rxn.getNumProducts())]

        for r_id in reactant_ids:
            for p_id in product_ids:
                if r_id in idx_map and p_id in idx_map:
                    W[idx_map[p_id], idx_map[r_id]] += weight

        # Modifiers (enzymes, activators, inhibitors)
        for j in range(rxn.getNumModifiers()):
            mod = rxn.getModifier(j)
            mod_id = mod.getSpecies()
            sbo = mod.getSBOTerm()

            # Sign from the SBO term (SBO:0000020 = inhibitor,
            # SBO:0000459 = stimulator); many models leave it unset.
            if sbo in [20, 206, 207, 537]:  # inhibitor family
                mod_sign = -1.0
            elif sbo in [459, 461, 462, 13]:  # stimulator/catalyst family
                mod_sign = 1.0
            else:
                # Unset: fall back to the species/reaction name.
                mod_name = (species_names.get(mod_id, '') +
                            rxn.getId()).lower()
                if any(k in mod_name for k in ['inhib', 'repress', 'negat']):
                    mod_sign = -1.0
                else:
                    mod_sign = 1.0

            if mod_id in idx_map:
                for p_id in product_ids:
                    if p_id in idx_map:
                        W[idx_map[p_id], idx_map[mod_id]] += mod_sign * weight * 0.5

    # Normalize weights to [-1, 1]
    max_abs = np.max(np.abs(W))
    if max_abs > 0:
        W = W / max_abs

    node_names = [species_names.get(sid, sid) for sid in species_ids]

    return BioNetwork(
        name=model_name,
        category="crn",
        adjacency=W,
        node_names=node_names,
        description=f"Quantitative CRN from SBML with measured kinetic parameters",
        source=f"BioModels SBML ({model_name})",
        directed=True,
        signed=True,
    )


def _parse_sbml_lxml(sbml_text: str, model_name: str) -> BioNetwork:
    """Fallback SBML parser using lxml/ElementTree."""
    import xml.etree.ElementTree as ET

    root = ET.fromstring(sbml_text)

    # SBML files may or may not declare a default namespace on the root tag.
    ns = {}
    for prefix, uri in [('', root.tag.split('}')[0] + '}') if '}' in root.tag else ('', '')]:
        ns['sbml'] = uri.strip('{}') if uri else ''

    if '}' in root.tag:
        ns_uri = root.tag.split('}')[0] + '}'
    else:
        ns_uri = ''

    def find(element, tag):
        """findall() that works whether or not the tag carries the namespace."""
        result = element.findall(f"{ns_uri}{tag}")
        if not result:
            result = element.findall(tag)
        return result

    model = find(root, 'model')
    if not model:
        raise ValueError("No model element found in SBML")
    model = model[0]

    species_list_el = find(model, 'listOfSpecies')
    species_ids = []
    species_names = {}

    if species_list_el:
        for sp in find(species_list_el[0], 'species'):
            sid = sp.get('id', '')
            sname = sp.get('name', sid)
            species_ids.append(sid)
            species_names[sid] = sname

    n = len(species_ids)
    if n == 0:
        raise ValueError("No species found in SBML model")

    idx_map = {sid: i for i, sid in enumerate(species_ids)}
    W = np.zeros((n, n))

    rxn_list_el = find(model, 'listOfReactions')
    if rxn_list_el:
        for rxn in find(rxn_list_el[0], 'reaction'):
            rxn_id = rxn.get('id', '')

            params = {}
            kl_els = find(rxn, 'kineticLaw')
            if kl_els:
                for param_list in find(kl_els[0], 'listOfParameters') + find(kl_els[0], 'listOfLocalParameters'):
                    for p in find(param_list, 'parameter') + find(param_list, 'localParameter'):
                        pid = p.get('id', '').lower()
                        try:
                            pval = float(p.get('value', '0'))
                            params[pid] = pval
                        except ValueError:
                            pass

            weight = _compute_kinetic_weight(params, rxn_id)

            reactant_ids = []
            for lr in find(rxn, 'listOfReactants'):
                for sr in find(lr, 'speciesReference'):
                    reactant_ids.append(sr.get('species', ''))

            product_ids = []
            for lp in find(rxn, 'listOfProducts'):
                for sp in find(lp, 'speciesReference'):
                    product_ids.append(sp.get('species', ''))

            for r_id in reactant_ids:
                for p_id in product_ids:
                    if r_id in idx_map and p_id in idx_map:
                        W[idx_map[p_id], idx_map[r_id]] += weight

            for lm in find(rxn, 'listOfModifiers'):
                for mod in find(lm, 'modifierSpeciesReference'):
                    mod_id = mod.get('species', '')
                    sbo = mod.get('sboTerm', '')
                    if '0000020' in sbo or '0000206' in sbo:
                        mod_sign = -1.0
                    elif '0000459' in sbo or '0000013' in sbo:
                        mod_sign = 1.0
                    else:
                        mod_sign = 1.0  # Default to activation

                    if mod_id in idx_map:
                        for p_id in product_ids:
                            if p_id in idx_map:
                                W[idx_map[p_id], idx_map[mod_id]] += mod_sign * weight * 0.5

    # Normalize
    max_abs = np.max(np.abs(W))
    if max_abs > 0:
        W = W / max_abs

    node_names = [species_names.get(sid, sid) for sid in species_ids]

    return BioNetwork(
        name=model_name,
        category="crn",
        adjacency=W,
        node_names=node_names,
        description="Quantitative CRN from SBML with measured kinetic parameters",
        source=f"BioModels SBML ({model_name})",
        directed=True,
        signed=True,
    )


def _compute_kinetic_weight(params: dict, rxn_id: str) -> float:
    """
    Compute a scalar edge weight from kinetic parameters.

    Priority order:
      1. Vmax / Km (catalytic efficiency)
      2. kcat / Km
      3. kf (forward rate constant)
      4. k1, k (generic rate constant)
      5. Default = 1.0
    """
    vmax = None
    km = None
    for key, val in params.items():
        if 'vmax' in key or 'vm' in key:
            vmax = val
        if 'km' in key and 'kms' not in key:
            km = val

    if vmax is not None and km is not None and km > 0:
        return vmax / km  # catalytic efficiency

    kcat = None
    for key, val in params.items():
        if 'kcat' in key:
            kcat = val

    if kcat is not None and km is not None and km > 0:
        return kcat / km

    for key in ['kf', 'k_forward', 'k1', 'k_on', 'v', 'rate']:
        for pkey, pval in params.items():
            if key in pkey and pval > 0:
                return pval

    for pkey, pval in params.items():
        if pkey.startswith('k') and pval > 0:
            return pval

    return 1.0


def fetch_biomodel_network(model_id: str, model_name: str = None,
                            cache: bool = True) -> BioNetwork:
    """
    Download SBML from BioModels, parse it, and return the BioNetwork.

    Parameters
    ----------
    model_id : str
        E.g. 'BIOMD0000000064'
    model_name : str
        Human-readable name.
    cache : bool
        Cache the downloaded SBML to ~/.biorc_cache/
    """
    cache_key = f"biomodel_{model_id}"

    if cache:
        cached = _load_cache(cache_key)
        if cached:
            W = np.array(cached['adjacency'])
            return BioNetwork(
                name=cached['name'],
                category="crn",
                adjacency=W,
                node_names=cached['node_names'],
                description=cached.get('description', ''),
                source=cached.get('source', f'BioModels {model_id}'),
            )

    name = model_name or model_id
    logger.info(f"Fetching BioModel {model_id}...")
    sbml_text = fetch_biomodel_sbml(model_id)
    network = parse_sbml_to_network(sbml_text, model_name=name)

    if cache:
        _save_cache(cache_key, {
            'name': network.name,
            'adjacency': network.adjacency.tolist(),
            'node_names': network.node_names,
            'description': network.description,
            'source': network.source,
        })

    return network


def fetch_string_network(species_id: int,
                          proteins: Optional[List[str]] = None,
                          min_score: int = 400,
                          network_type: str = "functional",
                          cache: bool = True) -> BioNetwork:
    """
    Fetch a protein-protein interaction network from STRING DB.

    STRING's combined confidence score (0-1000) integrates several evidence
    channels — experimental, co-expression, database, text-mining,
    co-occurrence, gene fusion, neighborhood — so it is a measurement rather
    than an annotation, which is why it is used as the edge weight here.

    Parameters
    ----------
    species_id : int
        NCBI taxonomy ID. Common: 9606 (human), 511145 (E. coli K-12),
        559292 (S. cerevisiae S288c), 10090 (mouse).
    proteins : list of str, optional
        Specific proteins to query. If None, fetches top interactions.
        For E. coli GRN: ['crp', 'fnr', 'arcA', 'fis', 'hns', 'lrp',
                          'rpoS', 'rpoD', 'ompR', 'fur', 'lexA', 'marA']
    min_score : int
        Minimum combined score (0-1000). 400=medium, 700=high, 900=highest.
    network_type : str
        'functional' (default) or 'physical'.
    cache : bool
        Cache results.
    """
    import requests

    cache_key = f"string_{species_id}_{'_'.join(proteins[:5]) if proteins else 'all'}_{min_score}"

    if cache:
        cached = _load_cache(cache_key)
        if cached:
            W = np.array(cached['adjacency'])
            return BioNetwork(
                name=cached['name'],
                category="grn",
                adjacency=W,
                node_names=cached['node_names'],
                description=cached.get('description', ''),
                source=cached.get('source', 'STRING DB'),
            )

    base_url = "https://string-db.org/api"

    if proteins:
        # Resolve protein names to STRING IDs
        resolve_url = f"{base_url}/json/get_string_ids"
        all_interactions = []

        identifiers = "%0d".join(proteins)
        params = {
            'identifiers': identifiers,
            'species': species_id,
            'limit': 1,
        }

        try:
            resp = requests.get(resolve_url, params=params, timeout=30)
            resp.raise_for_status()
            resolved = resp.json()
        except Exception as e:
            raise ConnectionError(f"STRING ID resolution failed: {e}")

        string_ids = [r['stringId'] for r in resolved]
        preferred_names = {r['stringId']: r['preferredName'] for r in resolved}

        # Get interactions between these proteins
        interaction_url = f"{base_url}/json/network"
        params = {
            'identifiers': "%0d".join(string_ids),
            'species': species_id,
            'network_type': network_type,
            'required_score': min_score,
        }

        try:
            resp = requests.get(interaction_url, params=params, timeout=30)
            resp.raise_for_status()
            interactions = resp.json()
        except Exception as e:
            raise ConnectionError(f"STRING interaction fetch failed: {e}")

    else:
        raise ValueError("Must provide protein list for STRING query")

    all_proteins = set()
    for ix in interactions:
        all_proteins.add(ix.get('preferredName_A', ix['stringId_A']))
        all_proteins.add(ix.get('preferredName_B', ix['stringId_B']))

    protein_list = sorted(all_proteins)
    n = len(protein_list)
    idx_map = {p: i for i, p in enumerate(protein_list)}
    W = np.zeros((n, n))

    for ix in interactions:
        pA = ix.get('preferredName_A', ix['stringId_A'])
        pB = ix.get('preferredName_B', ix['stringId_B'])
        score = ix.get('score', 0) / 1000.0  # to [0, 1]

        if pA in idx_map and pB in idx_map:
            W[idx_map[pA], idx_map[pB]] = score
            W[idx_map[pB], idx_map[pA]] = score  # STRING edges are undirected

    network = BioNetwork(
        name=f"STRING PPI (species={species_id})",
        category="grn",
        adjacency=W,
        node_names=protein_list,
        description=f"Protein interaction network from STRING DB. "
                    f"Scores are combined confidence (0-1), min={min_score/1000}. "
                    f"These are QUANTITATIVE evidence-weighted scores.",
        source=f"STRING DB v12, species {species_id}",
        directed=False,
        signed=False,  # STRING carries no sign (no activation/inhibition)
    )

    if cache:
        _save_cache(cache_key, {
            'name': network.name,
            'adjacency': W.tolist(),
            'node_names': protein_list,
            'description': network.description,
            'source': network.source,
        })

    return network


def fetch_kegg_pathway(pathway_id: str, cache: bool = True) -> BioNetwork:
    """
    Fetch pathway relations from the KEGG REST API.

    KEGG gives typed relations (activation, inhibition, phosphorylation, ...)
    but no quantitative weights, so weights are assigned per relation type
    (RELATION_WEIGHTS below). These edges are therefore the least quantitative
    of the four sources.

    Parameters
    ----------
    pathway_id : str
        KEGG pathway ID, e.g. 'hsa04010' (MAPK), 'hsa04064' (NF-κB),
        'eco00010' (E. coli glycolysis), 'hsa04310' (Wnt),
        'hsa04150' (mTOR), 'hsa04151' (PI3K-Akt).
    """
    import requests

    cache_key = f"kegg_{pathway_id}"
    if cache:
        cached = _load_cache(cache_key)
        if cached:
            W = np.array(cached['adjacency'])
            return BioNetwork(
                name=cached['name'],
                category=cached.get('category', 'signaling'),
                adjacency=W,
                node_names=cached['node_names'],
                description=cached.get('description', ''),
                source=cached.get('source', f'KEGG {pathway_id}'),
            )

    kgml_url = f"https://rest.kegg.jp/get/{pathway_id}/kgml"
    try:
        resp = requests.get(kgml_url, timeout=30)
        resp.raise_for_status()
        kgml_text = resp.text
    except Exception as e:
        raise ConnectionError(f"KEGG fetch failed for {pathway_id}: {e}")

    import xml.etree.ElementTree as ET
    root = ET.fromstring(kgml_text)
    pathway_name = root.get('title', pathway_id)

    entries = {}
    for entry in root.findall('entry'):
        eid = entry.get('id')
        etype = entry.get('type', '')
        name = entry.get('name', '')

        graphics = entry.find('graphics')
        if graphics is not None:
            label = graphics.get('name', name.split(':')[-1])
        else:
            label = name.split(':')[-1]

        # KGML packs synonyms into one comma-separated label; keep the first.
        label = label.split(',')[0].strip()
        if label and etype in ('gene', 'compound', 'enzyme'):
            entries[eid] = {'label': label, 'type': etype}

    node_set = set(e['label'] for e in entries.values())
    node_list = sorted(node_set)
    n = len(node_list)
    idx_map = {name: i for i, name in enumerate(node_list)}
    W = np.zeros((n, n))

    RELATION_WEIGHTS = {
        'activation': 1.0,
        'expression': 0.8,
        'phosphorylation': 0.9,
        'glycosylation': 0.5,
        'ubiquitination': 0.6,
        'methylation': 0.5,
        'inhibition': -1.0,
        'repression': -0.8,
        'dephosphorylation': -0.7,
        'dissociation': -0.5,
        'binding/association': 0.6,
        'compound': 0.4,
        'state change': 0.5,
        'missing interaction': 0.0,
        'indirect effect': 0.3,
    }

    for relation in root.findall('relation'):
        e1_id = relation.get('entry1')
        e2_id = relation.get('entry2')

        if e1_id not in entries or e2_id not in entries:
            continue

        e1_label = entries[e1_id]['label']
        e2_label = entries[e2_id]['label']

        if e1_label not in idx_map or e2_label not in idx_map:
            continue

        # A relation can carry several subtypes; their weights accumulate.
        total_weight = 0.0
        for subtype in relation.findall('subtype'):
            sname = subtype.get('name', '')
            total_weight += RELATION_WEIGHTS.get(sname, 0.3)

        if total_weight != 0:
            W[idx_map[e2_label], idx_map[e1_label]] += total_weight

    max_abs = np.max(np.abs(W))
    if max_abs > 0:
        W = W / max_abs

    pid_lower = pathway_id.lower()
    if any(k in pid_lower for k in ['0001', '0002', '0003']):
        category = 'crn'  # metabolic map numbers
    else:
        category = 'signaling'

    network = BioNetwork(
        name=f"KEGG: {pathway_name}",
        category=category,
        adjacency=W,
        node_names=node_list,
        description=f"KEGG pathway {pathway_id}: {pathway_name}. "
                    f"Weights from typed relations (activation/inhibition/phosphorylation).",
        source=f"KEGG REST API ({pathway_id})",
        directed=True,
        signed=True,
    )

    if cache:
        _save_cache(cache_key, {
            'name': network.name,
            'category': category,
            'adjacency': W.tolist(),
            'node_names': node_list,
            'description': network.description,
            'source': network.source,
        })

    return network


def fetch_regulondb_grn(regulondb_tsv_path: Optional[str] = None,
                         cache: bool = True) -> BioNetwork:
    """
    Parse a RegulonDB network interactions file.

    RegulonDB lists transcription factor → gene interactions with evidence
    levels (Strong, Confirmed, Weak), which serve as the edge weights.

    Parameters
    ----------
    regulondb_tsv_path : str, optional
        Path to downloaded RegulonDB network_tf_gene.txt file.
        Download from: https://regulondb.ccg.unam.mx/datasets
        File: "Regulatory network interactions → TF-gene interactions"

        If None, uses a curated subset of well-characterized interactions.
    """
    cache_key = "regulondb_ecoli_grn"
    if cache:
        cached = _load_cache(cache_key)
        if cached:
            W = np.array(cached['adjacency'])
            return BioNetwork(
                name=cached['name'], category="grn",
                adjacency=W, node_names=cached['node_names'],
                description=cached.get('description', ''),
                source=cached.get('source', 'RegulonDB'),
            )

    if regulondb_tsv_path and os.path.exists(regulondb_tsv_path):
        return _parse_regulondb_file(regulondb_tsv_path, cache)

    logger.info("Using curated RegulonDB subset (download full file for complete network)")
    return _regulondb_curated_subset(cache)


def _parse_regulondb_file(filepath: str, cache: bool) -> BioNetwork:
    """
    Parse the full RegulonDB TF-gene interactions file.

    Expected format (tab-separated):
    TF_name | TF_id | Gene_name | Gene_id | Regulatory_effect | Evidence | ...

    Regulatory_effect: '+' (activation), '-' (repression), '+-' (dual)
    Evidence: 'Strong', 'Weak', 'Confirmed'
    """
    EVIDENCE_WEIGHT = {
        'Strong': 1.0,
        'Confirmed': 0.7,
        'Weak': 0.4,
    }

    interactions = []
    genes = set()

    with open(filepath) as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            parts = line.strip().split('\t')
            if len(parts) < 6:
                continue

            tf_name = parts[0].strip()
            gene_name = parts[2].strip()
            effect = parts[4].strip()
            evidence = parts[5].strip()

            if not tf_name or not gene_name:
                continue

            if effect == '+':
                sign = 1.0
            elif effect == '-':
                sign = -1.0
            elif effect == '+-':
                sign = 0.5  # dual regulator: activates and represses
            else:
                sign = 1.0

            weight = sign * EVIDENCE_WEIGHT.get(evidence, 0.5)
            interactions.append((tf_name, gene_name, weight))
            genes.add(tf_name)
            genes.add(gene_name)

    gene_list = sorted(genes)
    n = len(gene_list)
    idx_map = {g: i for i, g in enumerate(gene_list)}
    W = np.zeros((n, n))

    for tf, gene, weight in interactions:
        if tf in idx_map and gene in idx_map:
            W[idx_map[gene], idx_map[tf]] += weight

    max_abs = np.max(np.abs(W))
    if max_abs > 0:
        W = W / max_abs

    network = BioNetwork(
        name="E. coli GRN (RegulonDB full)",
        category="grn",
        adjacency=W,
        node_names=gene_list,
        description=f"Full E. coli transcriptional regulatory network from RegulonDB. "
                    f"{n} genes, {len(interactions)} interactions. "
                    f"Weights reflect regulatory sign × evidence strength.",
        source="RegulonDB (full download)",
        directed=True,
        signed=True,
    )

    if cache:
        _save_cache("regulondb_ecoli_grn", {
            'name': network.name,
            'adjacency': W.tolist(),
            'node_names': gene_list,
            'description': network.description,
            'source': network.source,
        })

    return network


def _regulondb_curated_subset(cache: bool) -> BioNetwork:
    """
    Curated subset of RegulonDB interactions, weighted by the RegulonDB
    evidence classification. Fallback when the full file is unavailable.
    """
    # (TF, target, sign, evidence): Strong=1.0, Confirmed=0.7, Weak=0.4
    interactions = [
        # CRP regulon (global carbon catabolite)
        ("CRP", "lacZ", +1, 1.0), ("CRP", "galE", +1, 1.0),
        ("CRP", "malT", +1, 1.0), ("CRP", "araBAD", +1, 0.7),
        ("CRP", "flhDC", -1, 0.7), ("CRP", "ompF", +1, 0.7),
        # FNR regulon (anaerobic)
        ("FNR", "narG", +1, 1.0), ("FNR", "dmsA", +1, 1.0),
        ("FNR", "ndh", -1, 1.0), ("FNR", "cyoA", -1, 0.7),
        # ArcA regulon
        ("ArcA", "cydA", +1, 1.0), ("ArcA", "sdhC", -1, 1.0),
        ("ArcA", "fnr", -1, 0.7),
        # Fis regulon
        ("Fis", "rrnB", +1, 1.0), ("Fis", "hns", +1, 0.7),
        ("Fis", "fis", -1, 1.0),  # auto-repression
        # H-NS regulon (silencer)
        ("H-NS", "flhDC", -1, 1.0), ("H-NS", "bgl", -1, 1.0),
        ("H-NS", "proV", -1, 1.0), ("H-NS", "rpoS", -1, 0.7),
        # RpoS regulon (stress sigma factor)
        ("RpoS", "osmY", +1, 1.0), ("RpoS", "katE", +1, 1.0),
        ("RpoS", "bolA", +1, 1.0), ("RpoS", "hns", +1, 0.7),
        # LexA regulon (SOS response)
        ("LexA", "recA", -1, 1.0), ("LexA", "sulA", -1, 1.0),
        ("LexA", "lexA", -1, 1.0),  # auto-repression
        ("LexA", "uvrA", -1, 1.0),
        # Fur regulon (iron homeostasis)
        ("Fur", "fepA", -1, 1.0), ("Fur", "entC", -1, 1.0),
        ("Fur", "sodB", +1, 0.7),
        # Lrp regulon
        ("Lrp", "ilvIH", +1, 1.0), ("Lrp", "lrp", +1, 0.7),  # auto-activation
        ("Lrp", "oppA", -1, 0.7),
        # NarL regulon (nitrate)
        ("NarL", "narG", +1, 1.0), ("NarL", "frdA", -1, 1.0),
        # OmpR regulon
        ("OmpR", "ompF", -1, 1.0), ("OmpR", "ompC", +1, 1.0),
        # Cross-regulation between global regulators
        ("CRP", "rpoS", +1, 0.4), ("RpoS", "fur", +1, 0.4),
        ("Fis", "crp", -1, 0.4), ("ArcA", "crp", -1, 0.4),
        # MarA/SoxS stress response
        ("MarA", "tolC", +1, 0.7), ("MarA", "acrAB", +1, 0.7),
        ("SoxS", "marA", +1, 0.7), ("MarA", "soxS", +1, 0.7),
        ("SoxS", "sodA", +1, 1.0),
    ]

    genes = set()
    for tf, tgt, _, _ in interactions:
        genes.add(tf)
        genes.add(tgt)

    gene_list = sorted(genes)
    n = len(gene_list)
    idx_map = {g: i for i, g in enumerate(gene_list)}
    W = np.zeros((n, n))

    for tf, tgt, sign, evidence in interactions:
        W[idx_map[tgt], idx_map[tf]] = sign * evidence

    max_abs = np.max(np.abs(W))
    if max_abs > 0:
        W = W / max_abs

    network = BioNetwork(
        name="E. coli GRN (RegulonDB curated)",
        category="grn",
        adjacency=W,
        node_names=gene_list,
        description=f"Curated E. coli GRN from RegulonDB. {n} genes, "
                    f"{len(interactions)} interactions. Weights = sign × evidence "
                    f"(Strong=1.0, Confirmed=0.7, Weak=0.4).",
        source="RegulonDB (curated subset with evidence levels)",
        directed=True,
        signed=True,
    )

    if cache:
        _save_cache("regulondb_ecoli_grn", {
            'name': network.name,
            'adjacency': W.tolist(),
            'node_names': gene_list,
            'description': network.description,
            'source': network.source,
        })

    return network


# RegulonDB GraphQL: full TF→gene network plus functional subnetworks.
#
# The legacy /menu/download/datasets/files/... URLs no longer serve data (the
# site is now a JS single-page app). The public GraphQL endpoint instead exposes
# getDataOfFile(fileName: ...), which returns each canonical file's content as a
# string. Schema verified 2026-05-20. Two files are pulled:
#   NetworkRegulatorGene  — 7-col TF→gene table (~7351 edges, 319 TFs)
#   NetworkSigmaGene      — 5-col sigma→gene table (~2597 rows)
# From these we build six GRNs, so the cross-domain comparison has a GRN
# ensemble (n=6) rather than the single curated 45-edge subset.

REGULONDB_GRAPHQL_ENDPOINT = "https://regulondb.ccg.unam.mx/graphql"

# Functional groups of E. coli regulators, by name as it appears in the
# NetworkRegulatorGene file. Each group must contain only regulators that
# actually have edges in the file (verified 2026-05-20).
REGULONDB_FUNCTIONAL_GROUPS = {
    'global_regs':   ['CRP', 'FNR', 'Lrp', 'ArcA'],          # ~1520 direct edges
    'nap':           ['H-NS', 'Fis', 'IHF', 'HU', 'StpA'],   # ~754  direct edges
    'two_component': ['OmpR', 'PhoB', 'NarL', 'CpxR', 'RcsB',
                      'NarP', 'BasR', 'CusR', 'CreB', 'KdpE'],  # ~520
    'stress_iron':   ['ppGpp', 'Fur', 'OxyR', 'SoxS', 'SoxR',
                      'MarA', 'Rob'],                            # ~810
    # 'sigma' is built from a separate file (NetworkSigmaGene), not this dict.
}

_REGULONDB_CONFIDENCE_WEIGHT = {'C': 1.0, 'S': 0.75, 'W': 0.4, '?': 0.5}
_REGULONDB_FUNCTION_SIGN = {'+': 1.0, '-': -1.0, '-+': 0.5, '+-': 0.5}

# Sigma factor protein-name → encoding gene-name map. Without this, sigmas
# stay in a separate namespace from the tf_gene file and the inter-target
# enrichment finds no matches → bipartite, spectral radius 0, dead reservoir.
_REGULONDB_SIGMA_TO_GENE = {
    'sigma19': 'fecI', 'sigma24': 'rpoE', 'sigma28': 'fliA',
    'sigma32': 'rpoH', 'sigma38': 'rpoS', 'sigma54': 'rpoN',
    'sigma70': 'rpoD',
}


def _fetch_regulondb_file_graphql(filename: str, timeout: int = 90) -> str:
    """POST {getDataOfFile(fileName:"…"){content}} and return the content string."""
    import requests
    query = '{ getDataOfFile(fileName: "' + filename + '") { content } }'
    resp = requests.post(
        REGULONDB_GRAPHQL_ENDPOINT,
        json={'query': query},
        headers={'Content-Type': 'application/json'},
        timeout=timeout,
        verify=False,   # site's cert chain doesn't always validate cleanly
    )
    resp.raise_for_status()
    body = resp.json()
    if body.get('errors'):
        raise RuntimeError(f"RegulonDB GraphQL errors for {filename!r}: {body['errors']}")
    data = (body.get('data') or {}).get('getDataOfFile') or {}
    content = data.get('content')
    if not content:
        raise RuntimeError(f"RegulonDB returned empty content for {filename!r}")
    return content


def _load_or_fetch_regulondb_tsv(graphql_filename: str, local_basename: str) -> str:
    """Read cached TSV from ~/.biorc_cache; fetch + cache via GraphQL on miss."""
    _ensure_cache_dir()
    path = CACHE_DIR / local_basename
    if path.exists() and path.stat().st_size > 1024:
        with open(path) as f:
            return f.read()
    content = _fetch_regulondb_file_graphql(graphql_filename)
    with open(path, 'w') as f:
        f.write(content)
    logger.info(f"Cached RegulonDB file → {path} ({len(content)} bytes)")
    return content


def _parse_regulondb_edges(tsv_text: str, layout: str,
                           return_protein_map: bool = False):
    """
    Parse RegulonDB TSV → list of (regulator_gene, target_gene, signed_weight).

    Both endpoints are canonicalized to gene-name form so a regulator and its
    own gene merge into one node (e.g. protein 'CRP' regulating gene 'crp'
    folds onto a single 'crp' node). Without this the matrix is bipartite and
    spectral radius collapses to 0, killing the reservoir.

    layout='tf_gene'  : NetworkRegulatorGene (7 cols).
                        reg gene-name = col[2] (RegulatorGeneName) if non-empty,
                        else lowercase(col[1]).  target = col[4].
                        function = col[5], confidence = col[6].
    layout='sigma'    : NetworkSigmaGene (5 cols).
                        reg = _REGULONDB_SIGMA_TO_GENE.get(col[0], col[0]).
                        target = col[1].  function = col[2], confidence = col[4].
    """
    edges = []
    protein_to_gene: Dict[str, str] = {}
    for raw in tsv_text.split('\n'):
        s = raw.strip()
        if not s or s.startswith('#') or s.startswith('1)') or s.startswith('('):
            continue
        p = s.split('\t')
        if layout == 'tf_gene':
            if len(p) < 7:
                continue
            reg_protein = p[1].strip()
            reg_gene = p[2].strip()
            reg = reg_gene if reg_gene else reg_protein.lower()
            if reg_protein:
                protein_to_gene[reg_protein] = reg
            tgt = p[4].strip()
            fn, cf = p[5].strip(), p[6].strip()
        elif layout == 'sigma':
            if len(p) < 5:
                continue
            sigma = p[0].strip()
            reg = _REGULONDB_SIGMA_TO_GENE.get(sigma, sigma)
            if sigma:
                protein_to_gene[sigma] = reg
            tgt = p[1].strip()
            fn, cf = p[2].strip(), p[4].strip()
        else:
            raise ValueError(f"unknown layout: {layout}")
        if not reg or not tgt:
            continue
        sign = _REGULONDB_FUNCTION_SIGN.get(fn, 0.0)
        if sign == 0.0:
            continue   # skip unknown / unspecified function rows
        weight = sign * _REGULONDB_CONFIDENCE_WEIGHT.get(cf, 0.5)
        edges.append((reg, tgt, weight))
    if return_protein_map:
        return edges, protein_to_gene
    return edges


def _build_regulondb_bionet(edges: List[Tuple[str, str, float]],
                            name: str, description: str, source: str) -> BioNetwork:
    """Assemble a directed signed BioNetwork from (src, dst, weight) edges."""
    nodes = sorted({n for src, dst, _ in edges for n in (src, dst)})
    n = len(nodes)
    idx = {g: i for i, g in enumerate(nodes)}
    W = np.zeros((n, n))
    for src, dst, w in edges:
        # column = source (regulator), row = target → matches existing parser
        W[idx[dst], idx[src]] += w
    max_abs = np.max(np.abs(W))
    if max_abs > 0:
        W = W / max_abs
    return BioNetwork(
        name=name, category='grn', adjacency=W, node_names=nodes,
        description=description, source=source, directed=True, signed=True,
    )


def fetch_regulondb_subnetworks(cache: bool = True,
                                verbose: bool = False) -> Dict[str, BioNetwork]:
    """
    Build the RegulonDB GRN ensemble: full E. coli TF→gene network + five
    functional subnetworks (global regulators, NAPs, two-component systems,
    stress/iron response, sigma factors).

    Each functional subnetwork is the induced subgraph on
    (group TFs ∪ their direct targets), enriched with any TF→TF or TF→target
    edges from the full graph whose endpoints both lie in that node set.
    This gives biologically realistic subsystems with internal feedback rather
    than pure bipartite stars.

    Returns a dict { network_key: BioNetwork } — all `category='grn'`.
    Six entries on success:
        regulondb_full, regulondb_global_regs, regulondb_nap,
        regulondb_two_component, regulondb_stress_iron, regulondb_sigma

    On network failure with no cache present, raises. With cache present, uses
    cache and never touches the network.
    """
    full_tsv = _load_or_fetch_regulondb_tsv(
        'NetworkRegulatorGene', 'regulondb_network_regulator_gene.tsv')
    sigma_tsv = _load_or_fetch_regulondb_tsv(
        'NetworkSigmaGene', 'regulondb_network_sigma_gene.tsv')

    full_edges, full_p2g = _parse_regulondb_edges(
        full_tsv, layout='tf_gene', return_protein_map=True)
    sigma_edges, _ = _parse_regulondb_edges(
        sigma_tsv, layout='sigma', return_protein_map=True)
    if verbose:
        n_feedback = len({e[0] for e in full_edges} & {e[1] for e in full_edges})
        print(f"  RegulonDB: parsed {len(full_edges)} TF→gene edges, "
              f"{len(sigma_edges)} sigma→gene edges, "
              f"{n_feedback} regulators are themselves regulated (feedback nodes)")

    networks: Dict[str, BioNetwork] = {}

    networks['regulondb_full'] = _build_regulondb_bionet(
        full_edges,
        name="E. coli GRN (RegulonDB full TF→gene)",
        description=(f"Full RegulonDB transcription-factor → gene network "
                     f"({len(full_edges)} edges). Weights = sign × confidence "
                     f"(C=1.0, S=0.75, W=0.4)."),
        source="RegulonDB GraphQL — NetworkRegulatorGene (rif-v1)",
    )

    for grp, tf_proteins in REGULONDB_FUNCTIONAL_GROUPS.items():
        # Protein names → canonical gene names, via the parser's map.
        tf_set = {full_p2g.get(prot, prot.lower()) for prot in tf_proteins}
        direct = [e for e in full_edges if e[0] in tf_set]
        if not direct:
            if verbose:
                print(f"  RegulonDB: group {grp!r} has no edges — skipping")
            continue
        node_set = tf_set | {e[1] for e in direct}
        # Also take edges whose source is not one of the group's TFs, to capture
        # cross-regulation among the targets — that is what yields feedback.
        inter = [e for e in full_edges
                 if e[0] in node_set and e[1] in node_set and e[0] not in tf_set]
        sub_edges = direct + inter
        networks[f'regulondb_{grp}'] = _build_regulondb_bionet(
            sub_edges,
            name=f"E. coli GRN — {grp.replace('_', ' ')}",
            description=(f"RegulonDB functional subnetwork: {grp} regulators "
                         f"({', '.join(sorted(tf_proteins))}) plus their direct targets "
                         f"and inter-target TF regulations. "
                         f"{len(sub_edges)} edges across {len(node_set)} genes."),
            source="RegulonDB GraphQL — NetworkRegulatorGene (rif-v1)",
        )

    sigma_reg_set = {e[0] for e in sigma_edges}
    sigma_node_set = sigma_reg_set | {e[1] for e in sigma_edges}
    sigma_inter = [e for e in full_edges
                   if e[0] in sigma_node_set and e[1] in sigma_node_set
                   and e[0] not in sigma_reg_set]
    networks['regulondb_sigma'] = _build_regulondb_bionet(
        sigma_edges + sigma_inter,
        name="E. coli GRN — sigma factors",
        description=(f"RegulonDB sigma-factor → gene network "
                     f"({len(sigma_edges)} sigma edges + {len(sigma_inter)} "
                     f"inter-target TF edges for feedback). Sigma factors steer "
                     f"RNA polymerase to promoter classes — transcriptional, not PPI."),
        source="RegulonDB GraphQL — NetworkSigmaGene (rif-v1)",
    )

    return networks


def fetch_coexpression_matrix(geo_accession: str,
                               gene_list: Optional[List[str]] = None,
                               correlation_method: str = "spearman",
                               threshold: float = 0.3,
                               cache: bool = True) -> BioNetwork:
    """
    Fetch gene expression data from GEO and compute a co-expression matrix.

    Not implemented. It would need GEOparse, a long download for large series,
    and proper normalization (RMA/quantile for microarray, TPM for RNA-seq);
    the pipeline is sketched in the NotImplementedError message below.

    Candidate GEO datasets:
      - GSE3431: E. coli time-series (MG1655 in different conditions)
      - GSE6269: Human blood transcriptome (various conditions)
      - GSE11209: Yeast cell cycle (S. cerevisiae)

    Parameters
    ----------
    geo_accession : str
        GEO Series accession (e.g. 'GSE3431').
    gene_list : list of str, optional
        Subset of genes to include. If None, uses top variable genes.
    correlation_method : str
        'spearman' (recommended for expression) or 'pearson'.
    threshold : float
        Minimum |correlation| to include as edge.
    """
    raise NotImplementedError(
        "Co-expression matrix retrieval requires GEOparse and substantial "
        "download/processing time. Install with: pip install GEOparse\n\n"
        "Implementation outline:\n"
        "  1. gse = GEOparse.get_GEO(geo=geo_accession)\n"
        "  2. expr_df = gse.pivot_samples('VALUE')  # samples × genes\n"
        "  3. Normalize (RMA for Affy, TPM for RNA-seq)\n"
        "  4. Filter to gene_list or top N most variable genes\n"
        "  5. corr_matrix = expr_df.corr(method=correlation_method)\n"
        "  6. Threshold and build BioNetwork\n\n"
        "The resulting correlation matrix gives MEASURED co-expression\n"
        "weights that are truly quantitative."
    )


BIOMODEL_REGISTRY = {
    'glycolysis_yeast': {
        'model_id': 'BIOMD0000000064',
        'name': 'Teusink2000 Yeast Glycolysis',
        'description': '14 metabolites, 16 reactions with measured Km/Vmax',
    },
    'mapk_kholodenko': {
        'model_id': 'BIOMD0000000010',
        'name': 'Kholodenko2000 MAPK Cascade',
        'description': '8 species, 10 reactions, well-characterized kinetics',
    },
    'nfkb_proctor': {
        'model_id': 'BIOMD0000000297',
        'name': 'Proctor2008 NF-κB Oscillations',
        'description': '27 species model of NF-κB oscillatory dynamics',
    },
    'cell_cycle_tyson': {
        'model_id': 'BIOMD0000000006',
        'name': 'Tyson1991 Cell Cycle',
        'description': '6 species minimal cell cycle model',
    },
    'ecoli_glycolysis': {
        'model_id': 'BIOMD0000000051',
        'name': 'Chassagnole2002 E.coli Glycolysis',
        'description': '18 metabolites with measured kinetic parameters',
    },
    'egfr_signaling': {
        'model_id': 'BIOMD0000000033',
        'name': 'Brown2004 EGFR Signaling',
        'description': '229 species comprehensive EGFR model (large network)',
    },
}

KEGG_REGISTRY = {
    'mapk_human': 'hsa04010',
    'nfkb_human': 'hsa04064',
    'wnt_human': 'hsa04310',
    'pi3k_akt': 'hsa04151',
    'mtor': 'hsa04150',
    'apoptosis': 'hsa04210',
    'ecoli_glycolysis': 'eco00010',
    'ecoli_tca': 'eco00020',
    'ecoli_carbon': 'eco01200',
}

STRING_REGISTRY = {
    'ecoli_global_regulators': {
        'species_id': 511145,
        'proteins': ['crp', 'fnr', 'arcA', 'fis', 'ihf', 'hns', 'lrp',
                      'rpoS', 'rpoD', 'flhDC', 'ompR', 'narL', 'fur',
                      'lexA', 'marA', 'soxS', 'rpoE', 'rpoH', 'rpoN'],
    },
    'human_mapk_proteins': {
        'species_id': 9606,
        'proteins': ['HRAS', 'KRAS', 'NRAS', 'BRAF', 'RAF1', 'MAP2K1',
                      'MAP2K2', 'MAPK1', 'MAPK3', 'MAPK8', 'MAPK14',
                      'SOS1', 'GRB2', 'SHC1', 'EGFR'],
    },
    'yeast_cell_cycle': {
        'species_id': 559292,
        'proteins': ['CLN3', 'MBP1', 'SWI6', 'SWI4', 'CLN1', 'CLN2',
                      'CLB5', 'CLB6', 'CLB1', 'CLB2', 'SIC1', 'CDH1',
                      'CDC20', 'SWI5', 'MCM1', 'FKH2'],
    },
}


def fetch_all_quantitative_networks(sources: Optional[List[str]] = None,
                                      verbose: bool = True) -> Dict[str, BioNetwork]:
    """
    Fetch every network in the registries above from the requested sources.

    Parameters
    ----------
    sources : list of str, optional
        Which sources to use: 'biomodels', 'kegg', 'string', 'regulondb'.
        Default: all.
    verbose : bool
        Print progress.

    Returns
    -------
    dict of {name: BioNetwork}
        Successfully fetched networks. Failed fetches are silently skipped.
    """
    if sources is None:
        sources = ['biomodels', 'kegg', 'string', 'regulondb']

    networks = {}

    if 'biomodels' in sources:
        for key, info in BIOMODEL_REGISTRY.items():
            if verbose:
                print(f"  Fetching BioModel: {info['name']}...", end=" ", flush=True)
            try:
                net = fetch_biomodel_network(info['model_id'], info['name'])
                networks[f"biomodel_{key}"] = net
                if verbose:
                    print(f"OK ({net.n_nodes} nodes, {net.n_edges} edges)")
            except Exception as e:
                if verbose:
                    print(f"FAILED: {e}")

    if 'kegg' in sources:
        for key, pathway_id in KEGG_REGISTRY.items():
            if verbose:
                print(f"  Fetching KEGG: {pathway_id}...", end=" ", flush=True)
            try:
                net = fetch_kegg_pathway(pathway_id)
                networks[f"kegg_{key}"] = net
                if verbose:
                    print(f"OK ({net.n_nodes} nodes, {net.n_edges} edges)")
            except Exception as e:
                if verbose:
                    print(f"FAILED: {e}")
            time.sleep(0.5)  # KEGG rate limit

    if 'string' in sources:
        for key, info in STRING_REGISTRY.items():
            if verbose:
                print(f"  Fetching STRING: {key}...", end=" ", flush=True)
            try:
                net = fetch_string_network(
                    species_id=info['species_id'],
                    proteins=info['proteins'],
                    min_score=400,
                )
                networks[f"string_{key}"] = net
                if verbose:
                    print(f"OK ({net.n_nodes} nodes, {net.n_edges} edges)")
            except Exception as e:
                if verbose:
                    print(f"FAILED: {e}")
            time.sleep(1)  # STRING rate limit

    # Full GRN ensemble (6 subnetworks) via GraphQL, falling back to the legacy
    # curated 45-edge subset if that fetch fails.
    if 'regulondb' in sources:
        if verbose:
            print(f"  Loading RegulonDB GRN ensemble...", end=" ", flush=True)
        try:
            subnets = fetch_regulondb_subnetworks(verbose=False)
            networks.update(subnets)
            if verbose:
                sizes = ", ".join(f"{k.replace('regulondb_','')}={n.n_nodes}N"
                                  for k, n in subnets.items())
                print(f"OK ({len(subnets)} subnetworks: {sizes})")
        except Exception as e:
            if verbose:
                print(f"FAILED: {e}")
                print(f"  Falling back to curated RegulonDB subset...", end=" ", flush=True)
            try:
                net = fetch_regulondb_grn()
                networks["regulondb_ecoli"] = net
                if verbose:
                    print(f"OK ({net.n_nodes} nodes, {net.n_edges} edges)")
            except Exception as e2:
                if verbose:
                    print(f"FAILED: {e2}")

    return networks


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(
        description="Fetch quantitative biological networks")
    parser.add_argument('--sources', nargs='+',
                        default=['biomodels', 'kegg', 'string', 'regulondb'],
                        help='Data sources to query')
    parser.add_argument('--output_dir', type=str, default='./biorc_data',
                        help='Where to save fetched networks')
    parser.add_argument('--no-cache', action='store_true',
                        help='Disable caching')
    args = parser.parse_args()

    print("=" * 60)
    print("  BioRC: Fetching Quantitative Biological Networks")
    print("=" * 60)

    networks = fetch_all_quantitative_networks(
        sources=args.sources, verbose=True)

    print(f"\n  Successfully fetched {len(networks)} networks:")
    for name, net in networks.items():
        print(f"    {name}: {net.n_nodes} nodes, {net.n_edges} edges, "
              f"ρ={net.spectral_radius:.3f}")
        print(f"      {net.description[:80]}...")

    os.makedirs(args.output_dir, exist_ok=True)
    for name, net in networks.items():
        out_path = os.path.join(args.output_dir, f"{name}.json")
        with open(out_path, 'w') as f:
            json.dump({
                'name': net.name,
                'category': net.category,
                'adjacency': net.adjacency.tolist(),
                'node_names': net.node_names,
                'description': net.description,
                'source': net.source,
                'n_nodes': net.n_nodes,
                'n_edges': net.n_edges,
            }, f, indent=2)
        print(f"  Saved: {out_path}")

    print(f"\n  Done. Networks saved to {args.output_dir}/")
