<img src="logo/ReservoirRx_mark.png" width="180" alt="ReservoirRx">

# ReservoirRx

Code for the paper

> Yirik MA. *ReservoirRx: Feedback Cycles and Memory in Biological Networks.* (2026)

The paper analyses what wiring contributes to information processing across
biological levels, using connectomes, chemical reaction networks, gene regulatory
networks and signalling pathways as echo state network reservoirs. Of 67 networks
screened, 65 met the inclusion criteria. Connected subgraphs of 16 to 128 nodes
were compared with density-matched random reservoirs using the memory tasks
of Damicelli et al. (2022). Two
manipulations then change one property at a time: edge directions on a fixed
skeleton (feedback) and the share of inhibitory edges (E/I balance). A signed
*Drosophila* connectome tests signs inferred from transmitter predictions.

This release includes the analysis code, archived draws,
figure inputs and supplementary tables. A complete rerun requires external data.

## Profile your own network

`reservoirrx_profile.py` applies the analysis of the paper to any directed network,
given as an edge list (`.csv` or `.tsv` with columns `source`, `target` and optionally
`weight`) or a square matrix (`.npy`, or `.npz` with an array `W`, where `W[i, j]` is the
link from node j to node i).

```
python reservoirrx_profile.py --input my_network.csv --out results
python reservoirrx_profile.py --input my_network.csv --feedback-test --inhibition-test --out results
```

It keeps the largest weakly connected component, draws connected subgraphs at each size
the network can fill (16, 32, 64, 128 by default) and writes `results/<name>_profile.csv`
and `.json`: memory capacity and sequence recall relative to a density-matched random
reservoir, plus the fraction of nodes on a feedback cycle, the largest strongly connected
component, reciprocity, density and the pass rate of the echo state test. A ratio of one means the wiring performs as well as
random wiring of the same size and density. The two options add the edge-direction and
inhibition tests. Random draws are seeded from the network name, so a run reproduces.
Run from the repository root; only NumPy and SciPy are needed. A 16-node profile takes
under a minute on a laptop.

Check: run on the SIGNOR TGF-β pathway with `--name signor_tgfb --sizes 16`, the script
returns the memory capacity ratio of 0.412 listed in Table S2 of the paper.

## Layout

```
v6/                 paper analyses ("arms"), their summaries, tables and figures
data_builders/      download and build scripts for the network data
data/               shipped data (where licences allow), checksums, data README
networks/ tasks/ utils/ *.py
                    shared library code (network loaders, ESN, benchmark tasks)
```

The library modules at the root keep the names and relative paths of the
original project, so the analysis scripts import them unchanged. Results are
written to `biorc_v6_*/` folders in the repository root.

## Installation

```
conda env create -f environment.yml
conda activate reservoirrx
```

The pinned versions are those used for the paper (Linux x86_64, conda-forge,
OpenBLAS). The conn2res package itself is not needed, only its data (below). The
analyses were run with the conn2res data as distributed with commit
`3ccb7074261c910847dcd0164b00ff3b02bade90` of the conn2res repository.

## Clean-folder verification

From the directory containing this README, install or activate the environment above.
Run the commands below with an empty local cache. The shipped inputs are sufficient.

```bash
export BIORC_CACHE="$PWD/.biorc_cache"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python data_builders/check_data.py --allow-missing
python v6/recompute_s5.py --out reproduced/s5.json
python v6/run_supplement_train_only.py --stages F --workers 6 --out reproduced/fly
python v6/check_manuscript.py --s5 reproduced/s5.json --fly reproduced/fly/F
python v6/make_figures_v7.py
python v6/build_s2.py
cmp reproduced/S2_Table_results.csv v6_results/tables/S2_Table_results.csv
python v6/analyze_ko.py
python v6/manuscript_statistics.py
python v6/v6_removal_degree_check.py v6_results/removal_nodes.csv
```

Expected checks are **95/118** for Arm 11, **48/50** for fly Lorenz, and S5
**R² = 0.90 / 0.35 / 0.86 / 0.93 / 1.00** for the pathway, present-level,
median random reservoir, 32-input and 50-input readouts. The verifier checks
all 720 test steps and both S5 target versions against the supplied audit records.
It also recomputes the log-weight fly NARMA-10 means (**0.5914 / 0.5910**).
The verifier
reaggregates Arm 11 from the saved draws. The fly command reruns Mackey–Glass
and Lorenz from the shipped hemilineage matrix and uses the unchanged archived
NARMA and channel-equalisation results. S5 regenerates the input, fits the
readouts and evaluates them on the held-out interval. It uses two consecutive
non-overlapping windows that end at the current observation.

Figure output is in `v6/figures/`. To draw the manuscript and supplementary figures, run
`python v6/make_figures_v7.py --figures 1 2 3 4 5 6 S1 S2 S3 S4 S5`.
Use a subset of the identifiers to draw selected figures. Figure 1 comes from the manuscript
SVG and embedded PNG fallback in `artwork/`. Figures 6 and S5 use the shipped
data in `v6_results/manuscript/`. The verifier compares the new computations to
those shipped inputs. The other plots use the shipped summaries and panel data. Table S2 is rebuilt
from the archived Arm 10 and Arm 13 draws. The node-removal analysis computes
the paired tests from the archived pathway simulations and ChEMBL annotation
snapshot under `v6_results/reference/signor_ko/`. The statistics command applies
Holm correction and adjusts cycle correlations for density and class.
Text layout can vary with fonts (Arial if available, otherwise DejaVu Sans).

## Data

See [data/README.md](data/README.md) for the sources, licences and the
step-by-step commands. In short:

```
bash data_builders/conn2res/fetch_conn2res.sh
bash data_builders/crn/fetch_bigg.sh
python -I data_builders/brain/build_brain.py --fetch
bash data_builders/grn/fetch_grn.sh          # plus one manual SubtiWiki export
bash data_builders/grn/fetch_yeastract.sh
python -I data_builders/grn/build_grn.py
python data_builders/check_data.py           # compares with the paper's networks
```

Environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `RESERVOIRRX_DATA` | `<repo>/data` | data root read by the analyses and written by the builders |
| `CONN2RES_DATA` | `<data root>/conn2res` | conn2res example data folder |
| `BIORC_CACHE` | `~/.biorc_cache` | download cache for KEGG, BioModels, STRING, RegulonDB, TRRUST |

The fetches require internet access. For the manual SubtiWiki CSV export, follow
the exact path and filename in [the data README](data/README.md#what-you-must-fetch-or-build).
The cache manifest identifies the database snapshots used by the manuscript.
The first run needs internet access to fill the cache. To fill it and check
the network set before a long run:

```
python v6/check_network_set.py
```

The check requires all 67 screened networks and compares their classes, node
counts, edge counts and self-loops with Table S1. It fails on missing or changed
networks. Run both checks before reusing any results. Use a clean checkout for
fresh simulations, because several analysis commands resume existing outputs.

## Running the analyses from external data

After building the networks and checking their fingerprints, run the following analyses for the manuscript.

```bash
python v6/run_arm11_train_only.py --workers 6 --out reproduced/arm11
python v6/run_supplement_train_only.py --stages 14 E --workers 6 --out reproduced/sensitivity
```

These commands use the archived comparison draws under
`v6_results/reference/` to cross-check the inputs and reuse scores for the
unchanged tasks. For the full original memory and topology analyses, use the
commands below. The legacy Arm 11 command also produces the historical
nonlinear result. The commands above produce the revised nonlinear result.

Commands are run from the repository root. Times are wall-clock times on a
12-core machine with `--workers 10`. Each worker stays well under 1 GB of
memory; 16 GB of RAM is enough. Every script skips networks whose result file
already exists, so an interrupted run can be restarted.

| Step | Command | Output | Time |
|---|---|---|---|
| Size-matched comparison and recurrence, final set | `python v6/v6_arm10_v7.py --workers 10` then `python v6/v6_analyze_arm10.py` | `biorc_v6_arm10_v7/`, `biorc_v6_analysis/v6_arm10_summary.json` | ~40 min (reuses arm 8 results if present; ~75 min without) |
| E/I titration (original run, including delayed-input memory) | `python v6/v6_arm11_ei_v7.py --workers 10` then `python v6/v6_analyze_arm11.py` | `v6_arm11_summary.json` | ~1 min |
| Edge-direction (feedback) manipulation | `python v6/v6_arm12_causal_v7.py --workers 10` then `python v6/v6_analyze_arm12.py` | `v6_arm12_summary.json` | ~25 min |
| Signed fly connectome | `python v6/v6_arm4_fly.py --workers 10` then `python v6/v6_analyze_arm4.py` | `v6_arm4_summary.json` | ~60 min |
| Native-size comparison (Arm 7) | `python v6/v6_arm7_native.py --workers 10` | `biorc_v6_arm7_native/parts/` | ~84 min |
| Size curve on the earlier native set | `python v6/v6_arm8_sizecurve.py --workers 10`, `python v6/v6_analyze_arm8.py`, `python v6/v6_arm8_recurrence.py` | `v6_arm8_summary.json`, `v6_arm8_recurrence.json` | ~35 min |
| Fly male CNS in the size-matched comparison | `python v6/v6_arm8_fly.py` (after `v6_analyze_arm8.py`) | `v6_arm8_fly_mcns.json` | ~6 min |
| Feedback manipulation on the earlier native set | `python v6/v6_arm9_recurrence_causal.py --workers 10` then `python v6/v6_analyze_arm9.py` | `v6_arm9_summary.json` | ~20 min |
| Echo state test | `python v6/v6_arm13_esp.py` | `v6_arm13_summary.json` | <1 min |
| Checks of settings and draws | `python v6/v6_param_checks.py`, `python v6/v6_arm14_settings.py` | `v6_param_checks.json`, `v6_arm14_settings.json` | ~5 min |
| Supplementary tables | `python v6/v6_supp_tables.py` (after the Arm 10 summary and Arm 13 draws) | `S1_Table_networks.csv`, `S2_Table_results.csv` | <1 min |
| Figures | `python v6/make_figures_v7.py` | `figures/` (PNG and TIFF) | <1 min |

`bash v6/run_v7_chain.sh` runs arms 11 and 12 in sequence (logs in
`v6/logs/`; set `PYTHON` and `WORKERS` to override the defaults). Run
`v6_analyze_arm8.py` before `v6_arm8_fly.py`: the fly script adds its result to
the arm-8 folder, and the arm-8 summary of the paper was made without it.

`v6_arm2_realweights.py` is used as a library (the nonlinear tasks). `v6_arm1_damicelli.py`
provides the conditions of the benchmark; run on its own, it gives the connectome benchmark
at 200 nodes reported in Supplementary Text S1.

For the five 200-node connectome models in S1 section 2, run
`python v6/v6_arm1_damicelli.py --workers 5 --only fly_brain rat_brain mouse_brain macaque_brain human_brain`.
For the bootstrap in S1, run Arm 8, its summary and recurrence analysis, the
male fly comparison and Arm 10 before `python v6/v6_param_checks.py`.
`v6/bootstrap_order.txt` records the original network order for the shared
resampling seed. The optional STRING yeast query produced no data for the
paper and is skipped. Run `python v6/v6_arm14_settings.py --workers 6` to
limit the size of the worker pool.

## Outputs, figures and tables

| Paper item | Produced from |
|---|---|
| Fig 1 | Manuscript artwork (`artwork/Fig1.svg`) |
| Fig 2 | Saved memory, convergence and recall demonstrations |
| Fig 3 | Arm 10 and saved rank-weighting demonstration |
| Fig 4 | Arms 10 and 12, plus saved cycle demonstration |
| Fig 5 | Saved SIGNOR node-removal measurements |
| Fig 6 | Saved activity demonstration, Arm 11 and corrected fly results |
| S1–S2 Figs | Arm 10 and male fly comparison |
| S3–S4 Figs | Saved native-size and profiler demonstration data |
| S5 Fig | `v6/recompute_s5.py` and shipped `v6_results/manuscript/s5.json` |
| S1 and S2 Tables | Shipped CSVs in `v6_results/tables/`. Use `v6/build_s2.py` for the archived-draw S2 rebuild. Use `v6/v6_supp_tables.py` with external inputs and fresh Arm 10/13 outputs to rebuild both |
| S1 Text native-size check | Arms 7, 10 and 12 with `v6/v6_revision_checks.py` |

## Reproducibility

Seeds are fixed per network, size and instance. Use the pinned environment
and single-threaded BLAS for comparisons against the archived draws. Small
numerical differences can occur across BLAS builds or dependency versions.
The clean-folder verifier uses numeric tolerances and checks that the reported
rounded results agree.

Live databases change. Networks rebuilt from a new download can differ from
the paper's. The input checker fails on missing files by default. The
clean-folder command uses `--allow-missing` to check the distributed subset.
`data_builders/check_data.py`, `data/CHECKSUMS.md5` and
`data/CACHE_CHECKSUMS.md5` show which inputs differ.

## Node-removal simulation

`python v6/run_signor_ko.py` runs the full SIGNOR node-removal simulation
on the shipped pathways and can take substantially longer than the clean-folder
checks. It writes `biorc_signor_ko/parts/`. To analyse those simulations, copy
the archived ChEMBL labels into that output directory and run:

```bash
cp v6_results/reference/signor_ko/signor_chembl_targets.json biorc_signor_ko/
python v6/analyze_ko.py --source biorc_signor_ko
```

`v6/fetch_targets.py` refreshes labels from the live ChEMBL API when explicitly
needed. Keep the archived snapshot for reproducing the paper.

## Finding the results reported in the manuscript

| Manuscript | Evidence and verification |
|---|---|
| Sections 3.1–3.2, network selection and draws | S1/S2 tables, Arm 10 draws, Arm 15B rejected-draw counts, `v6_v7set.py` and `v6_arm8_sizecurve.py` |
| Sections 3.3–3.5 and 4.1, memory, recall and convergence | `v6_common.py`, Arm 13 draws and Arm 13b convergence sensitivity. ESP pass rates in S2 use the distance at the end of the window, while median times use the first threshold crossing. |
| Section 4.2, class comparisons and rank weighting | Arm 10, Arm 15B (lags 1–100), Arm 16G (alternative settings), `v6_revision_checks.json` (graded-weight subset) and `v6/manuscript_statistics.py` (Holm tests) |
| Sections 4.3–4.4, cycles and direction | `v6/manuscript_statistics.py` for cycle correlations, Arm 12 for endpoints, Arm 15D for degree-preserving swaps and Arm 17 for alternative settings |
| Section 4.5, node disconnection | `v6/analyze_ko.py` reproduces the paired tests, including 33/34 pathways and ChEMBL matched P = 0.71 |
| Section 4.6, inhibition | Arm 15A (memory and saturation), updated Arm 11 and sensitivity results, and the fly rerun |
| Section 4.2 and Figure S5, concentration example | `v6/recompute_s5.py` refits from the shipped pathway. Reported scores round to 0.90, 0.35, 0.86, 0.93 and 1.00. |
| Supplementary Text S1 | Sensitivity outputs are included. The current Supplementary Text S1 is a manuscript companion and is distributed with the paper. |

Arm 15D's exploratory `ff` control now counts backward edges as integers.
It accepts an exchange only if this count stays the same or decreases.
The original NumPy Boolean sum treated two backward edges as one.
With the correction, the absolute change in median cycle fraction was
at least 0.1 in **3 of 53** network–size combinations (529 draws).
The historical Arm 15 summary reports 4. Supplementary Text S1, section 16,
reports the corrected count of 3. For `signor_m` at 32 nodes, the
corrected change was 0.015625, below the threshold.
The cycle-targeted `min` and `max` controls each have their own acceptance
rule and random seed.

To check this control, first generate the Arm 10, 11, 12 and SIGNOR
node-removal draws above. Start with an empty Arm 15 output directory
because the runner skips existing results. Then run
`python v6/v6_arm15_review_checks.py --workers 6` followed by
`python v6/v6_analyze_arm15.py`. In `biorc_v6_arm15_review_checks/summary.json`,
see `D_direction` → `fixed_degrees` → `ff_vs_orig` →
`cases_where_cycle_share_moved_by_0.1`.

Historical summaries remain under `v6_results/` for comparison and as inputs
to the correction scripts. The revised nonlinear, fly and concentration results
are under `v6_results/manuscript/`.

## Citation

See `CITATION.cff`. Please also cite the data sources listed in
`data/README.md`, the conn2res toolbox (Suárez et al. 2024, Nat Commun) and
Damicelli et al. (2022, PLoS Comput Biol), whose protocol is reproduced here.

## Licence

Code: MIT (`LICENSE`). Shipped data keep their own licences (CC0 for the
BioModels files, CC BY 4.0 for the SIGNOR and fly networks); see
`data/README.md`.

## Network identifiers

Two BioModels networks keep internal identifiers that do not match the model they
contain, because the identifiers seed the random draws and changing them would
change the published numbers:

| internal id | model |
|---|---|
| `calzone2007` | BIOMD0000000183, Stefan et al. 2008 (calmodulin) |
| `biomodel_nfkb_proctor` | BIOMD0000000297, Ciliberto et al. 2003 (yeast morphogenesis checkpoint) |

S1 Table of the paper lists every network with its source.

## Revision checks

`v6/v6_revision_checks.py` recomputes, from stored outputs only, the unscaled-graph check of the direction experiment, the association with network size before size matching (S1 Text section 6), the list of networks with graded weights and the Bio(rank) comparison restricted to them. Run it after arms 7, 10 and 12.

Figure S3 uses all 21 networks in the preliminary comparison. It sums the median squared correlations at each delay (Spearman ρ = −0.73). The sensitivity check in `v6_revision_checks.py` averages the total capacity across draws (ρ = −0.74). Three regulatory networks were capped at 500 nodes in this analysis.
