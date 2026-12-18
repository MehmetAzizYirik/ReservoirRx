# Data

All input data come from public sources. Files whose licence allows it are
included here. Everything else is downloaded or rebuilt by the scripts in
`data_builders/`, or downloaded automatically on first use.

The data root is this folder by default. Set `RESERVOIRRX_DATA=/path/to/data`
to use another location (the shipped files must then be copied there too).

## What is included

| Path | Content | Licence |
|---|---|---|
| `crn/BIOMD0000000{014,019,049,151,175,183}.xml` | six curated BioModels SBML files | CC0 |
| `signaling/signor_*.npz`, `manifest.json`, `sign_conflicts.json` | SIGNOR 4.0 pathway networks built by `build_signor.py` from the 2026-10-15 API snapshot | CC BY 4.0 (SIGNOR, Lo Surdo et al. 2025) |
| `fly/fly_hemilineage_graph.npz` (+ `_meta.json`) | male *Drosophila* CNS at hemilineage level, built by `v6_build_fly.py` | CC BY 4.0 (Berg et al. 2026) |
| `CHECKSUMS.md5` | MD5 of every raw input file used for the paper | |
| `CACHE_CHECKSUMS.md5` | MD5 of the download cache used for the paper | |
| `network_fingerprints.json` | shape, link count and MD5 of every built network, read by `data_builders/check_data.py` | |

## What you must fetch or build

Run the commands from the repository root with the conda environment active.
Download sizes are approximate.

| Step | Command | Writes | Size |
|---|---|---|---|
| 1. conn2res connectomes | `bash data_builders/conn2res/fetch_conn2res.sh` | `conn2res/` | 20 MB download |
| 2. BiGG models | `bash data_builders/crn/fetch_bigg.sh` | `crn/iJO1366.xml`, `crn/iMM904.xml` | 18 MB |
| 3. Extra connectomes | `python -I data_builders/brain/build_brain.py --fetch` | `brain/` | 16 MB download |
| 4. GRN sources | `bash data_builders/grn/fetch_grn.sh` (SubtiWiki is a manual export, see the script) | `grn/raw/` | about 40 MB |
| 5. YEASTRACT+ | `bash data_builders/grn/fetch_yeastract.sh` (18 chunks, slow) | `grn/raw/yeastract/` | small |
| 6. Build GRNs | `python -I data_builders/grn/build_grn.py` | `grn/` | |
| 7. Check | `python data_builders/check_data.py` | | |

For step 4, export the regulation table as CSV from the
[SubtiWiki regulation exporter](https://subtiwiki.uni-goettingen.de/v4/regulation/exporter).
Save it as `grn/raw/subtiwiki/regulations-2026-10-15.csv` beneath the data root.
The filename is the one expected by the builder. Use the historical export if
available, since a fresh export may have changed.

Optional, only to rebuild the shipped files:

| Step | Command |
|---|---|
| SIGNOR raw files, then build | `bash data_builders/signaling/fetch_signor.sh` then `python -I data_builders/signaling/build_signor.py` |
| Fly male CNS (1.1 GB), then build | `bash data_builders/fly/fetch_fly.sh` then `python data_builders/fly/v6_build_fly.py` |

`check_data.py` compares each built network with the version used in the
paper and prints a count of matching, changed and missing fingerprints. The full check fails on missing inputs. Use `--allow-missing` to inspect the distributed subset. Most sources are live
databases. A new download can differ from the 2026-10-15 snapshot. Compare
raw files with `md5sum -c --ignore-missing CHECKSUMS.md5` (run inside the data
root) to see which inputs changed.

The conn2res folder can live elsewhere: set `CONN2RES_DATA` to a folder that
contains `human/`, `macaque_modha/`, `mouse/`, `rat/` and `drosophila/` (for
example an existing `conn2res/examples/data`). The original layout
`external/conn2res/examples/data` inside the repository is also found.

## Downloaded automatically on first use (cache)

The legacy loaders (`networks/quantitative.py`, `run_crossorg_grn_v3_5.py`)
download KEGG, BioModels, STRING, RegulonDB and TRRUST data on the first run and
store them as JSON/TSV in `~/.biorc_cache` (override with `BIORC_CACHE`). Later
runs read the cache only. The first run needs internet access. KEGG data cannot
be redistributed, so the cache is not shipped. `CACHE_CHECKSUMS.md5` lists the
files the paper used; run `md5sum -c CACHE_CHECKSUMS.md5` inside the cache
folder to see whether your download matches.

## Sources and licences

| Network(s) | Class | Source | Licence | Redistributed here |
|---|---|---|---|---|
| Human, macaque (Modha), mouse, rat, fly (FlyCircuit) connectomes | brain | conn2res data, Zenodo doi:10.5281/zenodo.10205004 (Suárez et al. 2024) | CC BY 4.0 | no (size) |
| Marmoset (Majka et al. 2016) | brain | bio2art repository, commit e46de2b | CC BY-SA 4.0 | no |
| Macaque (Markov et al. 2014) | brain | bio2art repository / core-nets.org | none stated | no |
| *C. elegans* hermaphrodite, chemical synapses (Cook et al. 2019) | brain | wormwiring.org, SI 5 (July 2020) | none stated | no |
| *Drosophila* larva (Winding et al. 2023) | brain | Europe PMC PMC7614541, Data S1 | CC BY | no |
| *Drosophila* male CNS, hemilineage graph (Berg et al. 2026) | robustness, E/I | FlyEM male-cns v1.0 | CC BY 4.0 | built graph yes, raw no |
| Six BioModels SBML models | crn | BioModels | CC0 | yes |
| Other BioModels models (cache) | crn | BioModels REST API | CC0 | no (cache) |
| iJO1366, iMM904 | crn | BiGG Models | free to use | no (size) |
| KEGG maps (eco00010, eco00020, eco01200, hsa04010 and others) | crn, legacy signaling | KEGG REST API | KEGG licence | no |
| STRING networks | loaded, not in the final set | STRING API | CC BY 4.0 | no (cache) |
| *E. coli* RegulonDB | grn | RegulonDB GraphQL | RegulonDB terms (academic) | no (cache) |
| TRRUST v2 human and mouse | grn | grnpedia.org | CC BY-SA 4.0 | no (cache) |
| Human CollecTRI | grn | OmniPath | composite, academic use | no |
| Yeast YEASTRACT+ (documented, binding and expression) | grn | yeastract-plus.org | terms forbid wholesale republication | no |
| *B. subtilis* SubtiWiki | grn | SubtiWiki v4 export | none stated | no |
| *M. tuberculosis* (Turkarslan et al. 2015) | grn | figshare 10.6084/m9.figshare.1249805 | CC BY 4.0 | no |
| *A. thaliana* ATRM | grn | atrm.gao-lab.org | none stated | no |
| *D. melanogaster* TFLink small-scale | grn | TFLink v1.0 | non-commercial | no |
| SIGNOR 4.0 pathways | signaling | signor.uniroma2.it | CC BY 4.0 | built networks yes, raw no |
| Hand-built networks (repressilator, glycolysis and others) | synthetic, crn | `networks/biological.py` | MIT (this repository) | yes (code) |

Per-network citations, versions and download URLs are written into the
`manifest.json` of each built folder and listed in S1 Table of the paper.
