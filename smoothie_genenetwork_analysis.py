"""
Smoothie spatial gene co-expression network analysis
====================================================

Finds spatially co-expressed gene modules shared across several zebrafish
Stereo-seq samples with Smoothie, plots them, and runs gene set enrichment
(g:Profiler) on each module.

Pipeline steps (run all, or pick some with --steps)
---------------------------------------------------
  smooth    Split the combined humanized AnnData (INPUT_H5AD) by sample, then
            filter low-count genes, normalise, and Gaussian-smooth each sample.
            -> SMOOTH_DIR/{sample}_smoothie.h5ad
  network   Correlate genes across all smoothed samples together, build the
            gene network, cluster it into modules, and plot module scores on
            every sample (with per-sample and shared colour scales).
            -> NETWORK_DIR/ (edge list, node labels CSV, module plots)
  ora       Over-representation analysis of every module with g:Profiler,
            using all network genes as the background.
            -> ORA_DIR/all_modules_ora.csv

Usage
-----
  python smoothie_genenetwork_analysis.py                    # everything
  python smoothie_genenetwork_analysis.py --steps network ora
  python smoothie_genenetwork_analysis.py --samples Ctrl_3 Day1_3
  python smoothie_genenetwork_analysis.py --overwrite        # redo smoothing

By default, the smooth step skips a sample whose output .h5ad already exists, so
an interrupted run can be restarted. Edit the settings in the CONFIG section below.
"""

import sys
# Ignore packages installed in ~/.local, which can clash with the conda env.
sys.path = [p for p in sys.path if '.local' not in p]

import argparse
import os

import numpy as np
import pandas as pd
import scanpy as sc
import smoothie
from gprofiler import GProfiler

smoothie.suppress_warnings()


# ════════════════════════════════════════════════════════════════════════════
# CONFIG: edit these settings
# ════════════════════════════════════════════════════════════════════════════

# ── samples ──
SAMPLES = ['Ctrl_3', 'Day1_3', 'Day3_1', 'Day7_2']

# ── input / output ──
INPUT_H5AD  = '/workdir/jp2626/ra/zebrafish/Zebrafish_spatial_humanized.h5ad'  # all samples, raw counts
SAMPLE_KEY  = 'sample'                          # column in .obs with sample names
SMOOTH_DIR  = '/workdir/jp2626/zebrafish/st/smoothie/data'
SMOOTH_FILE = '{sample}_smoothie.h5ad'
NETWORK_DIR = './allheart'                              # network + module plots
ORA_DIR     = os.path.join(NETWORK_DIR, 'ora_results')  # enrichment tables

# ── smoothing ──
GENE_UMI_THRESHOLD = 100        # keep genes with >= this many counts tissue-wide
TARGET_MICRONS = 20             # Gaussian SD in microns (20-30 is ideal)
MICRON_TO_UNIT = 2              # spatial units per micron (Stereo-seq: 2)
GRID_BASED = False              # True for grid-based (binned) data
MIN_SPOTS_UNDER_GAUSSIAN = 10

# ── gene network ──
PCC_CUTOFF = 0.5                # min. Pearson correlation for a network edge
CLUSTERING_POWER = 4            # higher -> more, smaller modules
MIN_GENES_TO_PLOT = 3           # only plot modules with at least this many genes
SPOT_SIZE = 20                  # spot size in module plots

# ── enrichment (g:Profiler) ──
ORGANISM = 'hsapiens'           # input genes are humanized (human symbols)
ORA_SOURCES = ['GO:BP', 'KEGG']
ORA_FDR = 0.05
ORA_MODULES = None              # list of module numbers, or None for all modules
ORA_MIN_GENES = 3               # skip modules with fewer genes


# ════════════════════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════════════════════

def smooth_path(sample):
    return os.path.join(SMOOTH_DIR, SMOOTH_FILE.format(sample=sample))


def node_labels_path():
    """Node label CSV written by smoothie.make_spatial_network."""
    return os.path.join(NETWORK_DIR,
                        f'nodelabels_PCC{PCC_CUTOFF}_clustPow{CLUSTERING_POWER}.csv')


# ════════════════════════════════════════════════════════════════════════════
# Step 1: smoothing
# ════════════════════════════════════════════════════════════════════════════

def step_smooth(samples, overwrite):
    print('\n=== Step 1: smoothing ===')
    os.makedirs(SMOOTH_DIR, exist_ok=True)

    todo = [s for s in samples if overwrite or not os.path.exists(smooth_path(s))]
    for s in samples:
        if s not in todo:
            print(f'  {s}: already smoothed, skipping (use --overwrite to redo)')
    if not todo:
        return

    print(f'Loading {INPUT_H5AD} ...')
    adata_all = sc.read_h5ad(INPUT_H5AD)
    available = set(adata_all.obs[SAMPLE_KEY])

    for sample in todo:
        if sample not in available:
            print(f'  ! {sample}: not found in input .obs["{SAMPLE_KEY}"], skipping')
            continue
        print(f'  {sample} ...')
        adata = adata_all[adata_all.obs[SAMPLE_KEY] == sample].copy()

        # gene filter is applied per sample, on that sample's counts
        gene_counts = np.asarray(adata.X.sum(axis=0)).ravel()
        adata = adata[:, gene_counts >= GENE_UMI_THRESHOLD].copy()

        sc.pp.normalize_total(adata, target_sum=1e3)
        sc.pp.log1p(adata)

        sm_adata = smoothie.run_parallelized_smoothing(
            adata,
            grid_based_or_not=GRID_BASED,
            gaussian_sd=TARGET_MICRONS * MICRON_TO_UNIT,
            min_spots_under_gaussian=MIN_SPOTS_UNDER_GAUSSIAN,
        )
        sm_adata.write_h5ad(smooth_path(sample))

    del adata_all


# ════════════════════════════════════════════════════════════════════════════
# Step 2: multi-sample gene network + module plots
# ════════════════════════════════════════════════════════════════════════════

def step_network(samples):
    print('\n=== Step 2: gene network ===')
    os.makedirs(NETWORK_DIR, exist_ok=True)

    missing = [s for s in samples if not os.path.exists(smooth_path(s))]
    if missing:
        sys.exit(f'Missing smoothed files for {", ".join(missing)}. '
                 f'Run the "smooth" step first.')

    sm_adatas = []
    for sample in samples:
        print(f'  loading {sample} ...')
        sm_adatas.append(sc.read_h5ad(smooth_path(sample)))

    # gene-gene Pearson correlation across all samples together
    X_concat, gene_names = smoothie.concatenate_smoothed_matrices(sm_adatas)
    pearson_r, _ = smoothie.compute_correlation_matrix(X_concat)

    _, node_label_df = smoothie.make_spatial_network(
        pearsonR_mat=pearson_r,
        gene_names=gene_names,
        pcc_cutoff=PCC_CUTOFF,
        clustering_power=CLUSTERING_POWER,
        output_folder=NETWORK_DIR,
    )

    # module plots: each sample on its own colour scale, then a shared scale
    for shared in (False, True):
        smoothie.plot_modules_multisample(
            sm_adatas,
            samples,
            node_label_df,
            output_folder=NETWORK_DIR,
            shared_scaling=shared,
            min_genes=MIN_GENES_TO_PLOT,
            spot_size=SPOT_SIZE,
        )


# ════════════════════════════════════════════════════════════════════════════
# Step 3: module enrichment (g:Profiler ORA)
# ════════════════════════════════════════════════════════════════════════════

def step_ora():
    print('\n=== Step 3: module enrichment (g:Profiler) ===')
    if not os.path.exists(node_labels_path()):
        sys.exit(f'Missing {node_labels_path()}. Run the "network" step first.')
    os.makedirs(ORA_DIR, exist_ok=True)

    nodes = pd.read_csv(node_labels_path())
    background = nodes['name'].tolist()          # all network genes
    modules = ORA_MODULES or sorted(nodes['module_label'].dropna().unique())

    gp = GProfiler(return_dataframe=True)
    results = []
    for mod in modules:
        genes = nodes.loc[nodes['module_label'] == mod, 'name'].tolist()
        if len(genes) < ORA_MIN_GENES:
            print(f'  module {mod}: {len(genes)} genes, too few, skipping')
            continue

        res = gp.profile(
            organism=ORGANISM,
            query=genes,
            background=background,
            sources=ORA_SOURCES,
            significance_threshold_method='fdr',
            user_threshold=ORA_FDR,
            no_evidences=False,
        )
        print(f'  module {mod}: {len(genes)} genes, {len(res)} significant terms')
        if res.empty:
            continue

        res.insert(0, 'module', mod)
        res['intersections'] = res['intersections'].apply(
            lambda x: ','.join(x) if isinstance(x, list) else x)
        results.append(res.sort_values('p_value'))

    out = os.path.join(ORA_DIR, 'all_modules_ora.csv')
    table = pd.concat(results, ignore_index=True) if results else pd.DataFrame()
    table.to_csv(out, index=False)
    print(f'Saved: {out} ({len(table)} terms)')


# ════════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════════

STEPS = ['smooth', 'network', 'ora']


def main():
    parser = argparse.ArgumentParser(
        description='Smoothie multi-sample spatial gene network analysis.',
        epilog='Steps: ' + ', '.join(STEPS) + '. Settings are in the CONFIG '
               'section at the top of this file.')
    parser.add_argument('--steps', nargs='+', choices=STEPS, default=STEPS,
                        help='steps to run (default: all, in order)')
    parser.add_argument('--samples', nargs='+', default=SAMPLES,
                        help='samples to include (default: SAMPLES in CONFIG)')
    parser.add_argument('--overwrite', action='store_true',
                        help='redo smoothing for samples that already have output')
    args = parser.parse_args()

    print(f'Python:  {sys.executable}')
    print(f'Samples: {", ".join(args.samples)}')
    print(f'Steps:   {", ".join(s for s in STEPS if s in args.steps)}')

    if 'smooth' in args.steps:
        step_smooth(args.samples, args.overwrite)
    if 'network' in args.steps:
        step_network(args.samples)
    if 'ora' in args.steps:
        step_ora()

    print('\nDone.')


if __name__ == '__main__':
    main()
