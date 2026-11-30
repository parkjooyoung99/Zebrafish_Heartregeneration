"""
aEPC1 / aEPC2 signature scoring in epicardium scRNA-seq
=======================================================

Scores every epicardial cell for the aEPC1 and aEPC2 gene signatures and
labels each cell as 'aEPC1-like', 'aEPC2-like' or 'ambiguous'.

Steps
-----
  1. Build each signature from a DEG table: genes up in that group with
     log2FC > MIN_LOG2FC and adjusted p < MAX_PADJ.
  2. Score the cells for each signature (scanpy score_genes).
  3. Label each cell by its higher score. Cells below SCORE_THRESHOLD for
     both signatures are 'ambiguous'.
  4. Save the scored data.

Input
-----
  DEG_CSV     DEG table with columns: group, names, logfoldchanges, pvals_adj
              (e.g. from sc.get.rank_genes_groups_df(adata, group=None))
  EPI_H5AD    epicardium scRNA-seq AnnData

Output
------
  OUT_H5AD    scored AnnData (new .obs columns: aEPC1_score, aEPC2_score,
              aEPC_identity)
  OUT_META    .obs table as CSV

Usage
-----
  python epi_scRNA_signature_analysis.py

Edit the settings in the CONFIG section below.
"""

import os
import sys

import numpy as np
import pandas as pd
import scanpy as sc


# ════════════════════════════════════════════════════════════════════════════
# CONFIG: edit these settings
# ════════════════════════════════════════════════════════════════════════════

SC_DIR = '/fs/cbsuvlaminck6/workdir/jp2626/zebrafish/sc'

# ── input ──
DEG_CSV  = '/path/to/aEPC_DEG.csv'   # TODO: set the DEG table used for the signatures
EPI_H5AD = os.path.join(SC_DIR, 'epicardium_tdtlow_sc.h5ad')

# ── output ──
OUT_H5AD = os.path.join(SC_DIR, 'epicardium_tdtlow_sc_aEPCscored.h5ad')
OUT_META = os.path.join(SC_DIR, 'epicardium_tdtlow_sc_meta.csv')

# ── signatures ──
SIGNATURES = ['aEPC1', 'aEPC2']   # group names in the DEG table
MIN_LOG2FC = 0.5
MAX_PADJ   = 0.01

# ── cell labelling ──
SCORE_THRESHOLD = 0.05   # cells below this for every signature -> 'ambiguous'


# ════════════════════════════════════════════════════════════════════════════
# Steps
# ════════════════════════════════════════════════════════════════════════════

def load_signatures(deg, genes_in_data):
    """Up-regulated DEGs per group, restricted to genes present in the data."""
    signatures = {}
    for group in SIGNATURES:
        hits = deg[(deg['group'] == group)
                   & (deg['logfoldchanges'] > MIN_LOG2FC)
                   & (deg['pvals_adj'] < MAX_PADJ)]['names']
        found = [g for g in hits if g in genes_in_data]
        print(f'  {group}: {len(hits)} DEGs, {len(found)} found in data')
        if not found:
            sys.exit(f'No {group} signature genes found in the data. Check DEG_CSV '
                     f'and that gene names match the AnnData var_names.')
        signatures[group] = found
    return signatures


def score_cells(adata, signatures):
    for group, genes in signatures.items():
        sc.tl.score_genes(adata, gene_list=genes, score_name=f'{group}_score')
    score_cols = [f'{g}_score' for g in signatures]
    print(adata.obs[score_cols].describe().round(3))
    return score_cols


def label_cells(adata, score_cols):
    """Label = signature with the highest score, or 'ambiguous' if all are low."""
    scores = adata.obs[score_cols].to_numpy()
    labels = np.array([f'{g}-like' for g in SIGNATURES])[scores.argmax(axis=1)]
    labels[(scores < SCORE_THRESHOLD).all(axis=1)] = 'ambiguous'
    adata.obs['aEPC_identity'] = pd.Categorical(labels)
    print(adata.obs['aEPC_identity'].value_counts())


# ════════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════════

def main():
    for path in (DEG_CSV, EPI_H5AD):
        if not os.path.exists(path):
            sys.exit(f'Input not found: {path}  (edit the CONFIG section)')

    print(f'Loading {EPI_H5AD} ...')
    adata = sc.read_h5ad(EPI_H5AD)
    deg = pd.read_csv(DEG_CSV)

    print('\n=== Signatures ===')
    signatures = load_signatures(deg, set(adata.var_names))

    print('\n=== Scoring ===')
    score_cols = score_cells(adata, signatures)

    print('\n=== Labelling ===')
    label_cells(adata, score_cols)

    adata.write_h5ad(OUT_H5AD)
    adata.obs.to_csv(OUT_META)
    print(f'Saved: {OUT_H5AD}')
    print(f'Saved: {OUT_META}')
    print('\nDone.')


if __name__ == '__main__':
    main()
