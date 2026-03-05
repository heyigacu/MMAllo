# MMAllo: A Multimodal Deep Learning Framework for Predicting Protein Allosteric Sites and Mutations

## Abstract

Allostery enables small molecules to regulate proteins by binding sites
distant from orthosteric active centres, but systematic discovery of
allosteric sites and functional mutations remains hindered by protein
dynamics and heterogeneous data.

Here we present **MMAllo**, a multimodal deep-learning framework that
integrates:

-   Protein language-model embeddings
-   Ligand Morgan fingerprints
-   Graph-based structural representations

MMAllo comprises two main modules:

-   **MMAlloBind** -- predicts ligand-specific allosteric binding
    residues\
-   **MMAlloMut** -- estimates the functional consequences of allosteric
    mutations

Across benchmark datasets:

-   **MMAlloBind** achieves state-of-the-art residue-level performance
    on AlphaFold3 models.
-   **MMAlloMut** robustly separates allosteric from neutral variants.

Case studies demonstrate strong biological consistency:

-   **PTPN2--FRJ (9C56)**\
-   **CBLB--compound 9 (8QTG)**

MMAlloBind successfully recovers experimentally defined allosteric
pockets and communication routes to distal functional sites.

For **P10828 V264D (6KKB/6KNU)**, MMAlloMut predicts an allosteric
effect using only wild-type AlphaFold3 models, consistent with **GaMD**,
**NRIMD**, and **MM/PBSA** analyses.

These results establish **MMAllo** as a general framework for allosteric
mechanism dissection and **allosteric drug discovery**.

------------------------------------------------------------------------

# Requirements

-   Python ≥ 3.10
-   PyTorch
-   DGL
-   RDKit
-   BioPython
-   Transformers + ESM
-   Matplotlib
-   scikit-learn

------------------------------------------------------------------------

# Preparing Protein and Ligand Features

Place processed **TSV files** and raw **structures / embeddings** in the
dataset folders expected by the scripts.

The data loader workflow:

1.  Read tab-separated tables
2.  Fetch ligand fingerprints and protein graphs
3.  Load structural embeddings

Example identifiers used in tables:

-   `pdb_uniprot`
-   `modulator_alias`
-   `mut_name`

------------------------------------------------------------------------

## Protein Features

Protein graphs are **CA-based residue graphs** built from PDB
structures.

Key details:

-   Distance cutoff for edges
-   RBF edge encoding
-   Node features = **PLM residue embeddings**

Stored in:

    ndata['plm']

Saved format:

    .bin

------------------------------------------------------------------------

## Ligand Features

Ligand features are **Morgan fingerprints**:

-   1024-bit fingerprints
-   Generated from **SMILES**

Saved as:

    .npy

------------------------------------------------------------------------

# Feature Generation Utilities

Feature generation functions are provided in:

    feature.py

Main functions:

``` python
process_allobind(...)
process_allobind_predict(...)
process_allomut(...)
```

Normally these are **automatically called by training/prediction
scripts**, but you can also run them manually to precompute features.

------------------------------------------------------------------------

# Running Experiments

Training is driven by:

    train.py

From the project root directory:

``` bash
python train.py
```

### Training details

-   Uses **5-fold GroupKFold**
-   Prevents protein leakage

Grouping strategy:

  Task       Group Key
  ---------- ---------------
  Binding    `pdb_uniprot`
  Mutation   `uniprot_id`

Outputs generated during training:

-   Per-fold checkpoints
-   Validation predictions

Example output files:

    val_fold0.txt
    val_fold1.txt
    val_fold2.txt
    val_fold3.txt
    val_fold4.txt

------------------------------------------------------------------------

## Switching Tasks

To switch between **MMAlloBind** and **MMAlloMut**, modify the function
call at the bottom of `train.py`.

Available training functions:

``` python
train_bind(...)
train_mut(...)
```

Configurable parameters include:

-   PLM type
-   distance cutoff
-   AlphaFold3 database tag

------------------------------------------------------------------------

# Inference (Prediction)

Prediction is performed using:

    predict.py

Run:

``` bash
python predict.py
```

Workflow:

1.  Prepare task features in

```{=html}
<!-- -->
```
    task/<task_name>/

2.  Load **5-fold ensemble checkpoints**

3.  Average fold probabilities

4.  Write prediction outputs

------------------------------------------------------------------------

## Prediction Outputs

### Binding prediction

Per-residue probabilities:

``` bash
cat task/<task_name>/predict_mean_probs.txt
```

### Mutation prediction

Mutation probability per variant:

``` bash
cat task/<task_name>/result.txt
```

------------------------------------------------------------------------

## Running Custom Tasks

Modify the final line in `predict.py`:

``` python
predict_bind('<task_name>')
```

or

``` python
predict_mut('<task_name>')
```

Place the input TSV file under:

    task/<task_name>/

------------------------------------------------------------------------

# Evaluation and Plotting

After training, evaluation is performed using:

    metric.py

Run:

``` bash
python metric.py
```

The script aggregates validation results from:

    val_fold0.txt
    ...
    val_fold4.txt

Metrics reported:

-   ACC
-   F1
-   AUC
-   AUPR
-   MCC

Generated plots:

-   ROC curves
-   Precision--Recall curves
-   Confusion matrices
-   Summary tables

To evaluate multiple experiments, configure the `dirs` list inside
`metric.py`.

------------------------------------------------------------------------

# Ablation Experiments

Ablation models are implemented in:

    model_ablation.py

Examples:

-   Removing the graph module
-   Removing PLM embeddings
-   Removing ligand features

To reproduce ablation results:

1.  Replace the model class in `train.py`
2.  Retrain the model
3.  Evaluate with `metric.py`

------------------------------------------------------------------------

# Post Analysis (Optional)

Prediction outputs can be used for downstream analysis.

### Binding predictions

Contain **residue-level probabilities**, enabling:

-   pocket interpretation
-   residue ranking
-   structural mapping

Example:

``` bash
cat task/<task_name>/predict_mean_probs.txt
```

### Mutation predictions

Contain **mutation probabilities**:

``` bash
cat task/<task_name>/result.txt
```

These outputs can be used for:

-   variant prioritization
-   functional mutation interpretation

------------------------------------------------------------------------

# Additional Files

The repository includes:

    test.py

This script demonstrates **protein-BERT style feature access**, but it
is **not part of the main pipeline**.

------------------------------------------------------------------------

# Data Availability

A complete archive containing scripts and datasets is available on
**Zenodo**:

https://doi.org/10.5281/zenodo.18683565
