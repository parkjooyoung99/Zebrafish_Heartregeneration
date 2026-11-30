"""
Spatial pathway (MSigDB) and ligand-receptor (LIANA) analysis
=============================================================

Compares wound vs. unwounded ('Unlabeled') regions in each zebrafish spatial
sample, using two kinds of per-cell scores:

  1. MSigDB pathway activity (decoupler ORA on spatially smoothed expression)
  2. Ligand-receptor co-localisation (LIANA spatial bivariate scores)

Pipeline steps (run all, or pick some with --steps)
---------------------------------------------------
  msigdb_score  Normalise each sample, smooth expression over spatial
                neighbours, score MSigDB gene sets (ORA).
                -> SCORED_DIR/{sample}_gst.h5ad
  msigdb_stats  Wilcoxon test, wound vs. Unlabeled, per sample.
                -> STATS_DIR/msigdb_df_allsamples.csv
  lr_score      LIANA spatial bivariate ligand-receptor scores.
                -> LR_DIR/{sample}_LR.h5ad
                   (.X = per-cell LR scores, .var = global LR summary incl. Moran's I)
  lr_stats      Wilcoxon test, wound vs. Unlabeled, per sample, merged with
                each interaction's global summary.
                -> STATS_DIR/ligrec_df_allsamples.csv

Usage
-----
  python spatial_pathway_LR_analysis.py                          # everything
  python spatial_pathway_LR_analysis.py --steps msigdb_stats lr_stats
  python spatial_pathway_LR_analysis.py --samples Day1_1 Day3_1
  python spatial_pathway_LR_analysis.py --overwrite              # redo existing files

By default, a step skips a sample whose output .h5ad already exists, so an
interrupted run can be restarted. Edit the settings in the CONFIG section below.

Requires decoupler >= 2.0 and liana.
"""

import argparse
import os

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import decoupler as dc
import liana as li


# ════════════════════════════════════════════════════════════════════════════
# CONFIG: edit these settings
# ════════════════════════════════════════════════════════════════════════════

# ── input files ──
INPUT_H5AD = '/workdir/jp2626/ra/zebrafish/Zebrafish_spatial_humanized.h5ad'
SAMPLE_KEY = 'sample'                             # column in .obs with sample names
NAPARI_DIR = '/workdir/jp2626/zebrafish/st/napari'
NAPARI_FILE = '{sample}_woundano.h5ad'            # wound annotation file per sample
REGION_KEY = 'region'                             # column in napari .obs with region labels

# ── output folders ──
WORK_DIR   = '/workdir/jp2626/ra/decoupleR'
SCORED_DIR = os.path.join(WORK_DIR, 'zebrafish_processed')   # MSigDB-scored h5ad
LR_DIR     = os.path.join(WORK_DIR, 'DR_processed')          # LIANA LR h5ad
STATS_DIR  = os.path.join(WORK_DIR, 'TF_pathway_stats')      # final CSV tables

SCORED_FILE = '{sample}_gst.h5ad'
LR_FILE     = '{sample}_LR.h5ad'

# ── samples (Ctrl samples have no wound annotation, so they are left out) ──
SAMPLES = [
    'Day1_1', 'Day1_2', 'Day1_3',
    'Day3_1', 'Day3_2', 'Day3_3', 'Day3_4', 'Day3_5', 'Day3_6',
    'Day7_1', 'Day7_2', 'Day7_3', 'Day7_4', 'Day7_5', 'Day7_6', 'Day7_7', 'Day7_8',
]

# ── MSigDB scoring ──
MSIGDB_COLLECTION = 'hallmark'   # MSigDB collection to use; None = all (very slow)
SMOOTH_BANDWIDTH = 150           # spatial smoothing kernel bandwidth (spatial units)

# ── LIANA ligand-receptor scoring ──
LR_BANDWIDTH = 200
LR_RESOURCE  = 'consensus'       # LR database
LR_N_PERMS   = 100               # permutations for p-values
LR_NZ_PROP   = 0.2               # min. fraction of cells expressing ligand/receptor
LR_USE_SMOOTHED = True           # True: score LR on smoothed expression (as in the
                                 # original script). False: use unsmoothed log-norm.

# ── wound vs. unwounded statistics ──
REFERENCE_REGION = 'Unlabeled'   # region label used as the "unwounded" reference
PADJ_CUTOFF = 0.05               # keep results with adjusted p-value below this


# ════════════════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════════════════

def scored_path(sample):
    return os.path.join(SCORED_DIR, SCORED_FILE.format(sample=sample))


def lr_path(sample):
    return os.path.join(LR_DIR, LR_FILE.format(sample=sample))


def napari_path(sample):
    return os.path.join(NAPARI_DIR, NAPARI_FILE.format(sample=sample))


def timepoint_of(sample):
    """'Day3_2' -> 'Day3'."""
    return sample.split('_')[0]


def load_wound_labels(sample):
    """Per-cell wound region labels from the napari annotation file."""
    return sc.read_h5ad(napari_path(sample), backed='r').obs[REGION_KEY].copy()


def compare_wound_vs_unwounded(adata, sample, wound_labels, sort_by):
    """
    Wilcoxon test of every feature in adata.X, each wound region vs. the
    reference region. Returns significant rows tagged with sample/timepoint,
    or None if the sample can't be tested.
    """
    adata.obs['wound'] = wound_labels.reindex(adata.obs_names)

    n_missing = adata.obs['wound'].isna().sum()
    if n_missing == adata.n_obs:
        print(f'  ! {sample}: no cell IDs match the napari annotation, skipping')
        return None
    if n_missing:
        print(f'  ! {sample}: {n_missing} cells have no wound label and are dropped')
        adata = adata[adata.obs['wound'].notna()].copy()

    if REFERENCE_REGION not in set(adata.obs['wound']):
        print(f'  ! {sample}: no "{REFERENCE_REGION}" cells to compare against, skipping')
        return None

    df = dc.tl.rankby_group(adata=adata, groupby='wound',
                            reference=REFERENCE_REGION, method='wilcoxon')
    df = df[df['padj'] < PADJ_CUTOFF].sort_values(sort_by, ascending=False).copy()
    df.insert(0, 'sample', sample)
    df.insert(1, 'timepoint', timepoint_of(sample))
    return df


def save_table(records, filename):
    os.makedirs(STATS_DIR, exist_ok=True)
    table = pd.concat(records, ignore_index=True) if records else pd.DataFrame()
    out = os.path.join(STATS_DIR, filename)
    table.to_csv(out, index=False)
    print(f'Saved: {out} ({len(table)} rows)')


def have_inputs(sample, *paths):
    missing = [p for p in paths if not os.path.exists(p)]
    for p in missing:
        print(f'  ! {sample}: missing {p}, skipping')
    return not missing


# ════════════════════════════════════════════════════════════════════════════
# Step 1: MSigDB pathway scoring
# ════════════════════════════════════════════════════════════════════════════

def load_msigdb():
    msigdb = dc.op.resource('MSigDB', organism='human')
    if MSIGDB_COLLECTION is not None:
        msigdb = msigdb[msigdb['collection'] == MSIGDB_COLLECTION]
    msigdb = msigdb.drop_duplicates(['geneset', 'genesymbol'])
    return msigdb.rename(columns={'geneset': 'source', 'genesymbol': 'target'})


def step_msigdb_score(samples, overwrite):
    print('\n=== Step 1: MSigDB scoring ===')
    os.makedirs(SCORED_DIR, exist_ok=True)

    todo = [s for s in samples if overwrite or not os.path.exists(scored_path(s))]
    for s in set(samples) - set(todo):
        print(f'  {s}: already scored, skipping (use --overwrite to redo)')
    if not todo:
        return

    msigdb = load_msigdb()
    print(f'Loading {INPUT_H5AD} ...')
    adata_all = sc.read_h5ad(INPUT_H5AD)

    for sample in todo:
        if sample not in set(adata_all.obs[SAMPLE_KEY]):
            print(f'  ! {sample}: not found in input .obs["{SAMPLE_KEY}"], skipping')
            continue
        print(f'  {sample} ...')
        adata = adata_all[adata_all.obs[SAMPLE_KEY] == sample].copy()

        # normalise, keep an unsmoothed copy
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)
        adata.layers['log_norm'] = adata.X.copy()

        # smooth expression over spatial neighbours (Gaussian kernel)
        li.ut.spatial_neighbors(adata, bandwidth=SMOOTH_BANDWIDTH, cutoff=0.1,
                                kernel='gaussian', set_diag=True, standardize=True)
        adata.X = sp.csr_matrix(adata.obsp['spatial_connectivities']) @ adata.X

        # over-representation analysis per cell
        dc.mt.ora(data=adata, net=msigdb, verbose=True)
        adata.obsm['msigdb_ora_estimate'] = adata.obsm.pop('score_ora')
        adata.obsm['msigdb_ora_pvals'] = adata.obsm.pop('padj_ora')

        adata.write_h5ad(scored_path(sample))

    del adata_all


# ════════════════════════════════════════════════════════════════════════════
# Step 2: MSigDB wound vs. unwounded statistics
# ════════════════════════════════════════════════════════════════════════════

def step_msigdb_stats(samples):
    print('\n=== Step 2: MSigDB wound vs. unwounded ===')
    records = []
    for sample in samples:
        if not have_inputs(sample, scored_path(sample), napari_path(sample)):
            continue
        print(f'  {sample} ...')
        adata = sc.read_h5ad(scored_path(sample))
        acts = dc.pp.get_obsm(adata=adata, key='msigdb_ora_estimate')
        df = compare_wound_vs_unwounded(acts, sample, load_wound_labels(sample),
                                        sort_by='stat')
        if df is not None:
            records.append(df)
    save_table(records, 'msigdb_df_allsamples.csv')


# ════════════════════════════════════════════════════════════════════════════
# Step 3: LIANA ligand-receptor scoring
# ════════════════════════════════════════════════════════════════════════════

def step_lr_score(samples, overwrite):
    print('\n=== Step 3: LIANA ligand-receptor scoring ===')
    os.makedirs(LR_DIR, exist_ok=True)
    for sample in samples:
        if not overwrite and os.path.exists(lr_path(sample)):
            print(f'  {sample}: already scored, skipping (use --overwrite to redo)')
            continue
        if not have_inputs(sample, scored_path(sample)):
            continue
        print(f'  {sample} ...')
        adata = sc.read_h5ad(scored_path(sample))
        if not LR_USE_SMOOTHED:
            adata.X = adata.layers['log_norm']

        li.ut.spatial_neighbors(adata, bandwidth=LR_BANDWIDTH, cutoff=0.1,
                                kernel='gaussian', set_diag=True)
        lrdata = li.mt.bivariate(
            adata,
            resource_name=LR_RESOURCE,
            local_name='cosine',        # per-cell local score
            global_name='morans',       # per-sample spatial coherence (Moran's I)
            n_perms=LR_N_PERMS,
            mask_negatives=False,       # keep low-low interactions
            add_categories=True,
            nz_prop=LR_NZ_PROP,
            use_raw=False,
            inplace=False,              # return LR scores as their own AnnData
            verbose=True,
        )
        lrdata.write_h5ad(lr_path(sample))


# ════════════════════════════════════════════════════════════════════════════
# Step 4: ligand-receptor wound vs. unwounded statistics
# ════════════════════════════════════════════════════════════════════════════

def step_lr_stats(samples):
    print('\n=== Step 4: ligand-receptor wound vs. unwounded ===')
    records = []
    for sample in samples:
        if not have_inputs(sample, lr_path(sample), napari_path(sample)):
            continue
        print(f'  {sample} ...')
        lrdata = sc.read_h5ad(lr_path(sample))
        if sp.issparse(lrdata.X):          # rankby_group needs a dense matrix
            lrdata.X = np.asarray(lrdata.X.todense())

        # global per-sample summary (ligand/receptor stats, Moran's I, ...)
        lr_summary = lrdata.var.rename_axis('interaction').reset_index()

        df = compare_wound_vs_unwounded(lrdata, sample, load_wound_labels(sample),
                                        sort_by='meanchange')
        if df is None:
            continue
        df = df.rename(columns={'name': 'interaction'})
        records.append(df.merge(lr_summary, on='interaction', how='left'))
    save_table(records, 'ligrec_df_allsamples.csv')


# ════════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════════

STEPS = ['msigdb_score', 'msigdb_stats', 'lr_score', 'lr_stats']


def main():
    parser = argparse.ArgumentParser(
        description='Spatial MSigDB pathway and ligand-receptor analysis '
                    '(wound vs. unwounded).',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='Steps: ' + ', '.join(STEPS) + '. Settings are in the CONFIG '
               'section at the top of this file.')
    parser.add_argument('--steps', nargs='+', choices=STEPS, default=STEPS,
                        help='steps to run (default: all, in order)')
    parser.add_argument('--samples', nargs='+', default=SAMPLES,
                        help='samples to process (default: SAMPLES in CONFIG)')
    parser.add_argument('--overwrite', action='store_true',
                        help='recompute .h5ad outputs that already exist')
    args = parser.parse_args()

    print(f'Samples: {", ".join(args.samples)}')
    print(f'Steps:   {", ".join(s for s in STEPS if s in args.steps)}')

    if 'msigdb_score' in args.steps:
        step_msigdb_score(args.samples, args.overwrite)
    if 'msigdb_stats' in args.steps:
        step_msigdb_stats(args.samples)
    if 'lr_score' in args.steps:
        step_lr_score(args.samples, args.overwrite)
    if 'lr_stats' in args.steps:
        step_lr_stats(args.samples)

    print('\nDone.')


if __name__ == '__main__':
    main()
