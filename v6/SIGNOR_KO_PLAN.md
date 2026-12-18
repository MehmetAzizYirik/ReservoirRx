# SIGNOR node-removal test: analysis plan

Fixed on 2026-11-02, before any drug-target label was seen. The removal run does not use target labels.

## Question
When one node of a signalling pathway is silenced, as an inhibitor would silence it, how much memory capacity does the pathway lose? Do approved drug targets cost more than non-targets of the same degree?

## Isolation of earlier results
- New code: `~/Desktop/biorc/v6_signor_ko/`. New results: `~/Desktop/biorc/biorc_signor_ko/`.
- Existing folders are only read. `v6/` is imported with bytecode writing switched off.
- SHA-256 manifest of all earlier results, code and data before the run, compared again after it.
- The existing `biorc` environment is used and nothing is installed, so no new environment is needed.

## Memory safety
Single-threaded BLAS, 6 of 12 cores, nice 10, 3 GB address-space limit per worker, a worker waits while the server has under 3 GB available, results written per pathway so that a stopped run resumes.

## Removal run
- Networks: the 34 SIGNOR pathways of the paper, whole largest connected component, 17 to 39 nodes.
- Model: the memory setting of the paper (spectral radius 0.99, input scaling 1e-5, bias 1, leak 1, lags 5 to 100).
- 20 paired draws per pathway. Every removal in a draw uses the same weights, input weights and input signal as the intact network.
- Removal: the row and column of the node are set to zero.
- Weights: `random` uses uniform weights on [-1, 1] as in the paper. `signor` uses the same magnitudes with the curated SIGNOR signs.
- Scaling: `fixed` keeps the scale factor of the intact network, as a drug acts on an existing network. `rescaled` scales the network to 0.99 again after removal.
- Saved per node: type, identifier, degree, whether it lies on a feedback cycle, intact and removed memory capacity per draw, spectral radius after removal.

## Target labels, added after the run
Source: ChEMBL mechanism data. A target is a UniProt protein with at least one approved drug (max phase 4) with a recorded mechanism on that single protein. Complexes, protein families, small molecules and RNAs are left out of both groups.

## Primary analysis
Outcome: relative loss, 1 - MC(removed) / MC(intact), median over draws, in the `random` + `fixed` arm.
Within each pathway, each target is compared with non-targets of the same total degree, or within one link if none exists. Differences are averaged per pathway and tested across pathways with a two-sided Wilcoxon signed-rank test. A protein appearing in many pathways adds one difference to each of them, which is why pathways are the unit of the test.

## Secondary analyses
1. Permutation of target labels within pathway and degree strata, 10,000 times.
2. Loss of nodes on a feedback cycle against nodes off cycles.
3. Whether targets lie on cycles more often than matched non-targets.
4. The `signor` and `rescaled` arms.

## Reporting
The result is reported whatever it shows, at least in Supplementary Text S1. Memory capacity loss is a network property and is not a measure of therapeutic efficacy.
