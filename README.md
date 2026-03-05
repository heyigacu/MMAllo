# MMAllo: A Multimodal Deep Learning Framework for Predicting Protein Allosteric Sites and Mutations

## Abstract
Allostery enables small molecules to regulate proteins by binding sites distant from orthosteric active centres, but systematic discovery of allosteric sites and functional mutations remains hindered by protein dynamics and heterogeneous data.

Here we present **MMAllo**, a multimodal deep-learning framework that integrates:

- Protein language-model embeddings
- Ligand Morgan fingerprints
- Graph-based structural representations

MMAllo comprises two main modules:

- **MMAlloBind** – predicts ligand-specific allosteric binding residues  
- **MMAlloMut** – estimates the functional consequences of allosteric mutations

Across benchmark datasets:

- **MMAlloBind** achieves state-of-the-art residue-level performance on AlphaFold3 models.
- **MMAlloMut** robustly separates allosteric from neutral variants.

Case studies demonstrate strong biological consistency:

- **PTPN2–FRJ (9C56)**  
- **CBLB–compound 9 (8QTG)**  

MMAlloBind successfully recovers experimentally defined allosteric pockets and communication routes to distal functional sites.

For **P10828 V264D (6KKB/6KNU)**, MMAlloMut predicts an allosteric effect using only wild-type AlphaFold3 models, consistent with **GaMD**, **NRIMD**, and **MM/PBSA** analyses.

These results establish **MMAllo** as a general framework for allosteric mechanism dissection and **allosteric drug discovery**.

---

# Requirements

- Python ≥ 3.10
- PyTorch
- DGL
- RDKit
- BioPython
- Transformers + ESM
- Matplotlib
- scikit-learn

---

# Preparing Protein and Ligand Features

Place processed **TSV files** and raw **structures / embeddings** in the dataset folders expected by the scripts.

The data loader workflow:

1. Read tab-separated tables
2. Fetch ligand fingerprints and protein graphs
3. Load structural embeddings

Example identifiers used in tables:

- `pdb_uniprot`
- `modulator_alias`
- `mut_name`

---

## Protein Features

Protein graphs are **CA-based residue graphs** built from PDB structures.

Key details:

- Distance cutoff for edges
- RBF edge encoding
- Node features = **PLM residue embeddings**

Stored in:
