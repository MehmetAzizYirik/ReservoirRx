"""
Hand-curated biological networks as weighted adjacency matrices, plus the
random baselines they are compared against.

Covers chemical reaction networks (glycolysis, TCA, E. coli central carbon),
signaling cascades (MAPK, NF-κB, Wnt), gene regulatory networks (E. coli core,
yeast cell cycle) and synthetic circuits (repressilator, toggle switch, FFLs).
Larger networks can be read from KEGG KGML files via parse_kgml_to_network().
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional
import warnings


@dataclass
class BioNetwork:
    """Container for a biological network with metadata.

    Adjacency convention throughout the project: row = target, column = source,
    so adjacency[i, j] is the effect of node j on node i. Negative = inhibition.
    """
    name: str
    category: str  # 'crn', 'grn', 'signaling', 'synthetic'
    adjacency: np.ndarray
    node_names: list
    description: str = ""
    source: str = ""
    directed: bool = True
    signed: bool = True  # True if edges can be inhibitory (negative weights)

    @property
    def n_nodes(self) -> int:
        return self.adjacency.shape[0]

    @property
    def n_edges(self) -> int:
        return int(np.count_nonzero(self.adjacency))

    @property
    def density(self) -> float:
        n = self.n_nodes
        possible = n * (n - 1) if self.directed else n * (n - 1) / 2
        return self.n_edges / possible if possible > 0 else 0.0

    @property
    def spectral_radius(self) -> float:
        eigenvalues = np.linalg.eigvals(self.adjacency)
        return float(np.max(np.abs(eigenvalues)))

    def summary(self) -> str:
        return (
            f"Network: {self.name} ({self.category})\n"
            f"  Nodes: {self.n_nodes}, Edges: {self.n_edges}, "
            f"Density: {self.density:.3f}\n"
            f"  Spectral radius: {self.spectral_radius:.4f}\n"
            f"  Source: {self.source}\n"
            f"  {self.description}"
        )


def repressilator() -> BioNetwork:
    """
    Repressilator: 3-gene oscillatory circuit (Elowitz & Leibler, 2000).
    lacI -| tetR -| cI -| lacI (cyclic repression).
    """
    W = np.array([
        [ 0.0,  0.0, -1.0],  # lacI is repressed by cI
        [-1.0,  0.0,  0.0],  # tetR is repressed by lacI
        [ 0.0, -1.0,  0.0],  # cI is repressed by tetR
    ])
    return BioNetwork(
        name="Repressilator",
        category="synthetic",
        adjacency=W,
        node_names=["lacI", "tetR", "cI"],
        description="3-gene oscillatory circuit with cyclic repression",
        source="Elowitz & Leibler, Nature 2000",
    )


def toggle_switch() -> BioNetwork:
    """
    Gardner Toggle Switch (Gardner et al., 2000).
    Two mutually repressing genes forming a bistable switch.
    """
    W = np.array([
        [ 0.0, -1.0],
        [-1.0,  0.0],
    ])
    return BioNetwork(
        name="Toggle Switch",
        category="synthetic",
        adjacency=W,
        node_names=["geneA", "geneB"],
        description="Bistable mutual repression switch",
        source="Gardner et al., Nature 2000",
    )


def feedforward_loop_coherent() -> BioNetwork:
    """
    Coherent type-1 feed-forward loop (C1-FFL).
    X activates Y and Z; Y also activates Z.
    The most common network motif in E. coli (Alon, 2007).
    """
    W = np.array([
        [0.0, 0.0, 0.0],  # X: no incoming regulation
        [1.0, 0.0, 0.0],  # Y: activated by X
        [1.0, 1.0, 0.0],  # Z: activated by X and Y
    ])
    return BioNetwork(
        name="Coherent FFL (C1)",
        category="synthetic",
        adjacency=W,
        node_names=["X", "Y", "Z"],
        description="Coherent type-1 feed-forward loop motif",
        source="Alon, Nat Rev Genet 2007; Uri Alon, Systems Biology textbook",
    )


def feedforward_loop_incoherent() -> BioNetwork:
    """
    Incoherent type-1 feed-forward loop (I1-FFL).
    X activates both Y and Z, but Y represses Z, giving pulse dynamics and
    fold-change detection.
    """
    W = np.array([
        [ 0.0,  0.0,  0.0],
        [ 1.0,  0.0,  0.0],  # Y activated by X
        [ 1.0, -1.0,  0.0],  # Z activated by X, repressed by Y
    ])
    return BioNetwork(
        name="Incoherent FFL (I1)",
        category="synthetic",
        adjacency=W,
        node_names=["X", "Y", "Z"],
        description="Incoherent type-1 FFL, generates pulse/fold-change detection",
        source="Alon, Nat Rev Genet 2007",
    )


def mapk_cascade() -> BioNetwork:
    """
    MAPK/ERK signaling cascade.
    Three-tier kinase cascade (Raf = MAPKKK, MEK = MAPKK, ERK = MAPK) driven by
    a stimulus through Ras, with three phosphatases providing deactivation and
    an ERK → Ras negative feedback.
    """
    nodes = ["Stimulus", "Ras", "Raf", "MEK", "ERK",
             "Phos1", "Phos2", "Phos3", "TF_target"]
    n = len(nodes)
    W = np.zeros((n, n))

    # Forward cascade
    W[1, 0] = 1.0   # Ras <- Stimulus
    W[2, 1] = 1.0   # Raf <- Ras
    W[3, 2] = 1.0   # MEK <- Raf
    W[4, 3] = 1.0   # ERK <- MEK
    W[8, 4] = 1.0   # TF_target <- ERK

    # Phosphatases (negative regulation / deactivation)
    W[2, 5] = -0.8  # Raf deactivated by Phos1
    W[3, 6] = -0.8  # MEK deactivated by Phos2
    W[4, 7] = -0.8  # ERK deactivated by Phos3

    # Negative feedback: ERK inhibits Ras (known feedback loop)
    W[1, 4] = -0.6  # Ras <- ERK (negative feedback)

    # Positive feedback: ERK activates Phos1 weakly
    W[5, 4] = 0.3

    return BioNetwork(
        name="MAPK/ERK Cascade",
        category="signaling",
        adjacency=W,
        node_names=nodes,
        description="3-tier kinase cascade with feedback loops",
        source="KEGG hsa04010; Huang & Ferrell, PNAS 1996",
    )


def nfkb_signaling() -> BioNetwork:
    """
    NF-κB signaling pathway (canonical).
    TNFα → TNFR → TRAF2 → IKK complex → IκBα phosphorylation → NF-κB release
    With IκBα negative feedback (NF-κB induces IκBα transcription).
    """
    nodes = ["TNFa", "TNFR", "TRAF2", "IKK", "IkBa", "NFkB",
             "IkBa_gene", "A20", "Target_genes"]
    n = len(nodes)
    W = np.zeros((n, n))

    # Forward signaling
    W[1, 0] = 1.0   # TNFR <- TNFα
    W[2, 1] = 1.0   # TRAF2 <- TNFR
    W[3, 2] = 1.0   # IKK <- TRAF2
    W[4, 3] = -1.0  # IκBα phosphorylated/degraded by IKK
    W[5, 4] = -1.0  # NFkB released when IκBα is degraded
    W[8, 5] = 1.0   # Target genes activated by NFkB

    # Negative feedback loops (oscillatory behavior)
    W[6, 5] = 1.0   # IκBα gene transcription induced by NFkB
    W[4, 6] = 1.0   # IκBα protein produced from gene
    W[7, 5] = 1.0   # A20 induced by NFkB
    W[3, 7] = -0.8  # A20 inhibits IKK (second feedback loop)

    return BioNetwork(
        name="NF-κB Signaling",
        category="signaling",
        adjacency=W,
        node_names=nodes,
        description="Canonical NF-κB pathway with IκBα/A20 feedback oscillations",
        source="KEGG hsa04064; Hoffmann et al., Science 2002",
    )


def wnt_pathway() -> BioNetwork:
    """
    Canonical Wnt/β-catenin signaling pathway.
    """
    nodes = ["Wnt", "Frizzled", "Dvl", "GSK3b", "APC_Axin",
             "bCatenin", "TCF_LEF", "Target_genes", "CK1"]
    n = len(nodes)
    W = np.zeros((n, n))

    # Wnt ON pathway
    W[1, 0] = 1.0   # Frizzled <- Wnt
    W[2, 1] = 1.0   # Dvl <- Frizzled
    W[3, 2] = -1.0  # GSK3β inhibited by Dvl
    W[4, 3] = 1.0   # Destruction complex (APC/Axin) needs GSK3β
    W[5, 4] = -1.0  # β-catenin degraded by destruction complex
    W[6, 5] = 1.0   # TCF/LEF activated by β-catenin
    W[7, 6] = 1.0   # Target genes <- TCF/LEF

    # CK1 primes β-catenin for degradation
    W[5, 8] = -0.5  # β-catenin <- CK1
    W[8, 3] = 0.5   # CK1 cooperates with GSK3β

    # Negative feedback: target gene Axin2 reinforces destruction complex
    W[4, 7] = 0.4   # Destruction complex reinforced by Wnt targets (Axin2)

    return BioNetwork(
        name="Wnt/β-catenin",
        category="signaling",
        adjacency=W,
        node_names=nodes,
        description="Canonical Wnt signaling with destruction complex",
        source="KEGG hsa04310; Nusse & Clevers, Cell 2017",
    )


def glycolysis_core() -> BioNetwork:
    """
    Core glycolysis pathway (10 enzymatic steps).
    Glucose → G6P → F6P → F1,6BP → DHAP/G3P → ... → Pyruvate, with the
    allosteric regulation of PFK by ATP/ADP.
    """
    nodes = ["Glucose", "G6P", "F6P", "F16BP", "DHAP", "G3P",
             "BPG13", "PG3", "PG2", "PEP", "Pyruvate",
             "ATP", "ADP", "NAD", "NADH"]
    n = len(nodes)
    W = np.zeros((n, n))

    # Forward pathway (substrate → product via enzyme)
    pathway = [(0,1), (1,2), (2,3), (3,4), (3,5), (5,6),
               (6,7), (7,8), (8,9), (9,10)]
    for src, tgt in pathway:
        W[tgt, src] = 1.0

    # DHAP ↔ G3P (triose phosphate isomerase)
    W[5, 4] = 0.5
    W[4, 5] = 0.5

    # ATP/ADP coupling
    W[12, 0] = 0.3   # ADP produced at hexokinase step (ATP consumed)
    W[12, 2] = 0.3   # ADP produced at PFK step
    W[11, 6] = 0.3   # ATP produced at PGK step
    W[11, 9] = 0.3   # ATP produced at pyruvate kinase step

    # Key allosteric regulation
    W[2, 11] = -0.6  # PFK inhibited by ATP (product inhibition)
    W[2, 12] = 0.4   # PFK activated by ADP (energy charge sensing)

    # NAD/NADH at G3P dehydrogenase
    W[13, 6] = -0.3  # NAD consumed
    W[14, 6] = 0.3   # NADH produced

    return BioNetwork(
        name="Glycolysis (core)",
        category="crn",
        adjacency=W,
        node_names=nodes,
        description="Core glycolytic pathway with allosteric PFK regulation",
        source="KEGG hsa00010; Berg et al., Biochemistry",
    )


def tca_cycle() -> BioNetwork:
    """
    TCA (citric acid) cycle: the core 8 reactions, with cofactor coupling and
    NADH product inhibition.
    """
    nodes = ["AcCoA", "Oxaloacetate", "Citrate", "Isocitrate",
             "aKetoglutarate", "SuccCoA", "Succinate", "Fumarate",
             "Malate", "CO2", "NADH", "FADH2", "GTP"]
    n = len(nodes)
    W = np.zeros((n, n))

    # Cyclic pathway
    W[2, 0] = 1.0   # Citrate <- AcCoA + Oxaloacetate
    W[2, 1] = 1.0   # Citrate also needs Oxaloacetate
    W[3, 2] = 1.0   # Isocitrate <- Citrate
    W[4, 3] = 1.0   # α-KG <- Isocitrate (+ CO2, NADH)
    W[5, 4] = 1.0   # SuccCoA <- α-KG (+ CO2, NADH)
    W[6, 5] = 1.0   # Succinate <- SuccCoA (+ GTP)
    W[7, 6] = 1.0   # Fumarate <- Succinate (+ FADH2)
    W[8, 7] = 1.0   # Malate <- Fumarate
    W[1, 8] = 1.0   # Oxaloacetate <- Malate (+ NADH) — closes the cycle

    # Cofactor production
    W[9, 3] = 0.3    # CO2 from isocitrate dehydrogenase
    W[9, 4] = 0.3    # CO2 from α-KG dehydrogenase
    W[10, 3] = 0.3   # NADH
    W[10, 4] = 0.3   # NADH
    W[10, 8] = 0.3   # NADH from malate dehydrogenase
    W[11, 6] = 0.3   # FADH2 from succinate dehydrogenase
    W[12, 5] = 0.3   # GTP from succinyl-CoA synthetase

    # Feedback: NADH inhibits isocitrate dehydrogenase and α-KG dehydrogenase
    W[3, 10] = -0.4
    W[4, 10] = -0.4

    return BioNetwork(
        name="TCA Cycle",
        category="crn",
        adjacency=W,
        node_names=nodes,
        description="Citric acid cycle with cofactor coupling and product inhibition",
        source="KEGG map00020; Voet & Voet, Biochemistry",
    )


def ecoli_carbon_metabolism_reduced() -> BioNetwork:
    """
    Reduced E. coli central carbon metabolism.
    Simplified from the 87-substrate model used in Huck et al. (Nature 2024).
    Covers glycolysis, pentose phosphate pathway, and TCA connections.
    """
    nodes = [
        "Glc_ext", "G6P", "F6P", "F16BP", "G3P", "PG3", "PEP",
        "Pyruvate", "AcCoA", "Citrate", "aKG", "Succinate",
        "Fumarate", "Oxaloacetate", "Malate",
        # Pentose phosphate
        "Glu6PL", "Ru5P", "R5P", "X5P", "S7P", "E4P",
        # Key regulators
        "ATP", "ADP", "NADH", "NAD"
    ]
    n = len(nodes)
    W = np.zeros((n, n))

    # Glycolysis
    glycolysis = [(0,1),(1,2),(2,3),(3,4),(4,5),(5,6),(6,7),(7,8)]
    for s, t in glycolysis:
        W[t, s] = 1.0

    # TCA (from AcCoA)
    tca = [(8,9),(9,10),(10,11),(11,12),(12,14),(14,13)]
    for s, t in tca:
        W[t, s] = 1.0
    W[9, 13] = 0.8  # Citrate synthase: OAA + AcCoA → Citrate

    # Pentose phosphate pathway
    W[15, 1] = 0.7   # G6P → 6PGL
    W[16, 15] = 1.0  # 6PGL → Ru5P
    W[17, 16] = 0.5  # Ru5P → R5P
    W[18, 16] = 0.5  # Ru5P → X5P
    W[19, 17] = 0.5  # Transketolase: R5P → S7P
    W[20, 19] = 0.5  # S7P → E4P
    W[2, 18] = 0.3   # X5P feeds back to F6P
    W[4, 20] = 0.3   # E4P feeds to G3P

    # Gluconeogenesis feedback
    W[6, 13] = 0.4   # OAA → PEP (PEP carboxykinase)

    # Allosteric regulation
    W[3, 21] = -0.5  # PFK inhibited by ATP
    W[3, 22] = 0.4   # PFK activated by ADP
    W[7, 21] = -0.3  # Pyruvate kinase modulated by ATP

    # Energy coupling
    W[22, 0] = 0.2   # ADP from hexokinase
    W[21, 5] = 0.2   # ATP from substrate-level phosphorylation
    W[23, 10] = 0.2  # NADH from TCA
    W[24, 10] = -0.2 # NAD consumed

    return BioNetwork(
        name="E. coli Central Carbon (reduced)",
        category="crn",
        adjacency=W,
        node_names=nodes,
        description="Reduced central carbon metabolism: glycolysis + PPP + TCA",
        source="KEGG eco01100; Huck et al., Nature 2024 (simplified)",
    )


def ecoli_core_grn() -> BioNetwork:
    """
    E. coli core transcriptional regulatory network.
    Key global regulators and their targets, based on RegulonDB.
    Includes the recurrent core identified by Gabalda-Sagarra et al.
    """
    nodes = [
        "CRP",      # Global carbon catabolite repressor
        "FNR",      # Anaerobic regulator
        "ArcA",     # Aerobic respiration control
        "Fis",      # Growth-phase regulator
        "IHF",      # Integration host factor
        "H-NS",     # Histone-like nucleoid structuring
        "Lrp",      # Leucine-responsive regulatory protein
        "RpoS",     # Stationary phase sigma factor
        "RpoD",     # Housekeeping sigma factor (σ70)
        "FlhDC",    # Flagellar master regulator
        "OmpR",     # Osmolarity response
        "NarL",     # Nitrate/nitrite response
        "Fur",      # Ferric uptake regulator
        "LexA",     # SOS response repressor
        "MarA",     # Multiple antibiotic resistance
        "SoxS",     # Superoxide stress response
    ]
    n = len(nodes)
    W = np.zeros((n, n))

    # CRP regulatory connections (global activator/repressor)
    W[9, 0] = -0.6   # CRP represses flhDC
    W[7, 0] = 0.5    # CRP activates rpoS
    W[10, 0] = 0.3   # CRP activates ompR

    # FNR connections (anaerobic metabolism)
    W[2, 1] = 0.7    # FNR activates ArcA
    W[11, 1] = 0.6   # FNR activates NarL

    # ArcA connections
    W[1, 2] = -0.5   # ArcA represses FNR
    W[0, 2] = -0.3   # ArcA represses CRP

    # Fis connections (growth rate sensor)
    W[8, 3] = 0.6    # Fis activates rpoD
    W[4, 3] = 0.4    # Fis activates IHF
    W[3, 3] = -0.3   # Fis auto-repression

    # H-NS connections (global repressor)
    W[9, 5] = -0.7   # H-NS represses flhDC
    W[7, 5] = -0.5   # H-NS represses rpoS
    W[6, 5] = -0.3   # H-NS represses Lrp

    # Lrp connections
    W[5, 6] = -0.4   # Lrp represses H-NS
    W[6, 6] = 0.3    # Lrp auto-activation

    # RpoS regulatory hub
    W[12, 7] = 0.4   # RpoS activates Fur
    W[5, 7] = 0.3    # RpoS activates H-NS

    # Stress response cross-talk
    W[14, 13] = -0.6  # LexA represses MarA
    W[15, 14] = 0.5   # MarA activates SoxS
    W[14, 15] = 0.5   # SoxS activates MarA (positive feedback)
    W[13, 13] = -0.4  # LexA auto-repression (SOS response)

    # OmpR-EnvZ two-component system
    W[0, 10] = 0.3    # OmpR modulates CRP

    # NarL regulatory output
    W[1, 11] = 0.4    # NarL modulates FNR targets

    # Fur iron homeostasis
    W[15, 12] = 0.3   # Fur linked to SoxS via iron-superoxide

    return BioNetwork(
        name="E. coli Core GRN",
        category="grn",
        adjacency=W,
        node_names=nodes,
        description="Core transcriptional regulatory network with global regulators",
        source="RegulonDB; Gabalda-Sagarra et al., 2018; Shen-Orr et al., 2002",
    )


def yeast_cell_cycle_grn() -> BioNetwork:
    """
    Yeast (S. cerevisiae) cell cycle regulatory network.
    Li et al. (2004) Boolean model, converted to weighted edges.
    """
    nodes = [
        "Cln3",   # G1 cyclin
        "MBF",    # MluI cell cycle box binding factor
        "SBF",    # Swi4/6 cell cycle box binding factor
        "Cln12",  # G1/S cyclins
        "Cdh1",   # APC activator
        "Swi5",   # Transcription factor
        "Cdc20",  # APC activator (mitotic)
        "Clb56",  # S-phase cyclins
        "Sic1",   # CKI (CDK inhibitor)
        "Clb12",  # Mitotic cyclins
        "Mcm1",   # Forkhead TF complex
    ]
    n = len(nodes)
    W = np.zeros((n, n))

    # Cln3 is the external input node: cell size drives it, it drives MBF/SBF.
    W[1, 0] = 1.0   # MBF <- Cln3
    W[2, 0] = 1.0   # SBF <- Cln3

    # MBF/SBF activate downstream cyclins
    W[7, 1] = 0.8   # Clb5,6 <- MBF
    W[3, 2] = 0.8   # Cln1,2 <- SBF

    # Cln1,2 inhibit Sic1 and Cdh1
    W[8, 3] = -0.9  # Sic1 <- Cln1,2 (phosphorylation/degradation)
    W[4, 3] = -0.8  # Cdh1 <- Cln1,2

    # Clb5,6 dynamics
    W[8, 7] = -0.6  # Sic1 inhibited by Clb5,6
    W[9, 7] = 0.5   # Clb1,2 activated by Clb5,6 (cascade)

    # Clb1,2 (mitotic cyclins) - central hub
    W[10, 9] = 0.9  # Mcm1 <- Clb1,2
    W[4, 9] = -0.9  # Cdh1 <- Clb1,2 (inhibition)
    W[2, 9] = -0.7  # SBF <- Clb1,2 (negative feedback)
    W[1, 9] = -0.7  # MBF <- Clb1,2 (negative feedback)
    W[8, 9] = -0.8  # Sic1 <- Clb1,2

    # Mcm1/SFF activates exit factors
    W[6, 10] = 0.9  # Cdc20 <- Mcm1
    W[5, 10] = 0.7  # Swi5 <- Mcm1

    # Cdc20 triggers mitotic exit
    W[9, 6] = -0.9  # Clb1,2 degraded by Cdc20
    W[7, 6] = -0.7  # Clb5,6 degraded by Cdc20

    # Swi5 activates Sic1 (CDK inhibitor reset)
    W[8, 5] = 0.8   # Sic1 <- Swi5

    # Cdh1 degrades Clb1,2 (late mitotic exit)
    W[9, 4] = -0.8  # Clb1,2 <- Cdh1

    # Sic1 inhibits Clb cyclins
    W[7, 8] = -0.6  # Clb5,6 <- Sic1
    W[9, 8] = -0.7  # Clb1,2 <- Sic1

    return BioNetwork(
        name="Yeast Cell Cycle",
        category="grn",
        adjacency=W,
        node_names=nodes,
        description="S. cerevisiae cell cycle network (Li et al. Boolean → weighted)",
        source="Li et al., PNAS 2004; Fauré et al., 2006",
    )


def scale_network(network: BioNetwork, factor: int = 4,
                  heterogeneous: bool = True,
                  rng: Optional[np.random.Generator] = None) -> BioNetwork:
    """
    Scale up a biological network by replicating each node `factor` times,
    following the bio2art framework (Damicelli et al., 2022).

    The intra-area connections added here are synthetic and dilute the original
    topology, so prefer natively large networks where they exist.

    Parameters
    ----------
    network : BioNetwork
        Original biological network.
    factor : int
        Number of neurons per original node.
    heterogeneous : bool
        If True, distribute inter-area weights heterogeneously (randomly).
        If False, distribute them homogeneously (equally).
    rng : np.random.Generator, optional
        Random number generator for reproducibility.

    Returns
    -------
    BioNetwork
        Scaled-up network with factor*N nodes.
    """
    if rng is None:
        rng = np.random.default_rng(42)

    A = network.adjacency
    n_orig = A.shape[0]
    n_new = n_orig * factor
    W_new = np.zeros((n_new, n_new))

    for i in range(n_orig):
        for j in range(n_orig):
            if A[i, j] != 0:
                # Distribute weight A[i,j] across factor×factor connections
                block_i = slice(i * factor, (i + 1) * factor)
                block_j = slice(j * factor, (j + 1) * factor)

                if heterogeneous:
                    # Random distribution preserving total weight
                    weights = rng.random((factor, factor))
                    weights = weights / weights.sum() * abs(A[i, j]) * factor
                    weights *= np.sign(A[i, j])
                else:
                    # Equal distribution
                    weights = np.full((factor, factor),
                                     A[i, j] / factor)

                # Sparse: only connect ~50% of possible pairs
                mask = rng.random((factor, factor)) < 0.5
                weights *= mask

                W_new[block_i, block_j] = weights

    # Add sparse intra-area random connections
    for i in range(n_orig):
        block = slice(i * factor, (i + 1) * factor)
        intra = rng.standard_normal((factor, factor)) * 0.1
        intra_mask = rng.random((factor, factor)) < 0.3
        intra *= intra_mask
        np.fill_diagonal(intra, 0)
        W_new[block, block] = intra

    new_names = []
    for name in network.node_names:
        for k in range(factor):
            new_names.append(f"{name}_{k}")

    return BioNetwork(
        name=f"{network.name} (scaled {factor}x)",
        category=network.category,
        adjacency=W_new,
        node_names=new_names,
        description=f"Scaled {factor}x from {network.name}, "
                    f"{'heterogeneous' if heterogeneous else 'homogeneous'} wiring",
        source=network.source,
        directed=network.directed,
        signed=network.signed,
    )


def random_erdos_renyi(n: int, density: float = 0.1,
                       signed: bool = True,
                       rng: Optional[np.random.Generator] = None) -> BioNetwork:
    """Erdős-Rényi random network baseline."""
    if rng is None:
        rng = np.random.default_rng(42)

    W = rng.standard_normal((n, n))
    mask = rng.random((n, n)) < density
    W *= mask
    np.fill_diagonal(W, 0)

    if not signed:
        W = np.abs(W)

    return BioNetwork(
        name=f"Erdős-Rényi (n={n}, d={density})",
        category="random",
        adjacency=W,
        node_names=[f"n{i}" for i in range(n)],
        description="Random Erdős-Rényi baseline",
        source="Synthetic",
    )


def random_small_world(n: int, k: int = 4, p: float = 0.3,
                        rng: Optional[np.random.Generator] = None) -> BioNetwork:
    """Watts-Strogatz small-world network baseline."""
    if rng is None:
        rng = np.random.default_rng(42)

    # Build ring lattice
    W = np.zeros((n, n))
    for i in range(n):
        for j in range(1, k // 2 + 1):
            W[i, (i + j) % n] = rng.standard_normal()
            W[(i + j) % n, i] = rng.standard_normal()

    # Rewire with probability p
    for i in range(n):
        for j in range(1, k // 2 + 1):
            if rng.random() < p:
                new_target = rng.integers(0, n)
                while new_target == i or W[i, new_target] != 0:
                    new_target = rng.integers(0, n)
                W[i, (i + j) % n] = 0
                W[i, new_target] = rng.standard_normal()

    np.fill_diagonal(W, 0)

    return BioNetwork(
        name=f"Small-World (n={n}, k={k}, p={p})",
        category="random",
        adjacency=W,
        node_names=[f"n{i}" for i in range(n)],
        description="Watts-Strogatz small-world baseline",
        source="Synthetic",
    )


def random_scale_free(n: int, m: int = 2,
                       rng: Optional[np.random.Generator] = None) -> BioNetwork:
    """Barabási-Albert scale-free network baseline."""
    if rng is None:
        rng = np.random.default_rng(42)

    W = np.zeros((n, n))
    # Start with m+1 fully connected nodes
    for i in range(m + 1):
        for j in range(i + 1, m + 1):
            w = rng.standard_normal()
            W[i, j] = w
            W[j, i] = rng.standard_normal()

    degrees = np.sum(np.abs(W) > 0, axis=1).astype(float)

    for new_node in range(m + 1, n):
        # Preferential attachment
        probs = degrees[:new_node] / degrees[:new_node].sum()
        targets = rng.choice(new_node, size=m, replace=False, p=probs)
        for t in targets:
            W[new_node, t] = rng.standard_normal()
            W[t, new_node] = rng.standard_normal()
        degrees = np.sum(np.abs(W) > 0, axis=1).astype(float)

    np.fill_diagonal(W, 0)

    return BioNetwork(
        name=f"Scale-Free (n={n}, m={m})",
        category="random",
        adjacency=W,
        node_names=[f"n{i}" for i in range(n)],
        description="Barabási-Albert scale-free baseline",
        source="Synthetic",
    )


def get_all_networks(include_random: bool = True,
                     random_size: int = 16) -> dict:
    """
    Return every curated network, keyed by short name.

    Parameters
    ----------
    include_random : bool
        Whether to include random network baselines.
    random_size : int
        Size of random baselines (matched to average bio network size).
    """
    nets = {
        # Synthetic circuits
        "repressilator": repressilator(),
        "toggle_switch": toggle_switch(),
        "ffl_coherent": feedforward_loop_coherent(),
        "ffl_incoherent": feedforward_loop_incoherent(),

        # Signaling
        "mapk_cascade": mapk_cascade(),
        "nfkb_signaling": nfkb_signaling(),
        "wnt_pathway": wnt_pathway(),

        # CRN / Metabolic
        "glycolysis": glycolysis_core(),
        "tca_cycle": tca_cycle(),
        "ecoli_carbon": ecoli_carbon_metabolism_reduced(),

        # GRN
        "ecoli_grn": ecoli_core_grn(),
        "yeast_cell_cycle": yeast_cell_cycle_grn(),
    }

    if include_random:
        rng = np.random.default_rng(42)
        nets["random_er"] = random_erdos_renyi(random_size, rng=rng)
        nets["random_sw"] = random_small_world(random_size, rng=rng)
        nets["random_sf"] = random_scale_free(random_size, rng=rng)

    return nets


def parse_kgml_to_network(kgml_path: str, pathway_name: str = "KEGG Pathway") -> BioNetwork:
    """
    Parse a KEGG KGML XML file into a BioNetwork. KGML files come from
    https://rest.kegg.jp/get/<pathway_id>/kgml

    Parameters
    ----------
    kgml_path : str
        Path to the KGML XML file.
    pathway_name : str
        Human-readable name for the pathway.
    """
    import xml.etree.ElementTree as ET

    tree = ET.parse(kgml_path)
    root = tree.getroot()

    # Collect entries (genes/compounds)
    entries = {}
    for entry in root.findall("entry"):
        eid = entry.get("id")
        name = entry.get("name", "").split(":")[0]
        graphics = entry.find("graphics")
        if graphics is not None:
            label = graphics.get("name", name)
        else:
            label = name
        entries[eid] = label

    # Build adjacency from relations
    node_list = list(set(entries.values()))
    node_idx = {name: i for i, name in enumerate(node_list)}
    n = len(node_list)
    W = np.zeros((n, n))

    for relation in root.findall("relation"):
        e1 = entries.get(relation.get("entry1"), None)
        e2 = entries.get(relation.get("entry2"), None)
        if e1 is None or e2 is None:
            continue
        if e1 not in node_idx or e2 not in node_idx:
            continue

        subtypes = relation.findall("subtype")
        weight = 0.0
        for st in subtypes:
            sname = st.get("name", "")
            if sname in ("activation", "expression", "phosphorylation"):
                weight = 1.0
            elif sname in ("inhibition", "repression", "dephosphorylation"):
                weight = -1.0
            elif sname in ("binding/association", "compound"):
                weight = 0.5

        if weight != 0:
            W[node_idx[e2], node_idx[e1]] = weight

    return BioNetwork(
        name=pathway_name,
        category="signaling",
        adjacency=W,
        node_names=node_list,
        description=f"Parsed from KEGG KGML: {kgml_path}",
        source="KEGG",
    )
