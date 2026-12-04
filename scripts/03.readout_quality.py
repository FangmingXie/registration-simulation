"""Phase 0b, Q4: how good must the ex vivo GCaMP readout be? Transform given (residual: small).

Plan: plan/oldplan/02.matching_only_plan.md. Sweep (a): GCaMP-call sensitivity x false-positive rate; the point
sensitivity = FP = 1 is the no-readout baseline (every DAPI nucleus is a candidate). Sweep (b): in vivo detection x
soma-nucleus centroid offset, at the mRNA readout set.
"""
import itertools
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import FIG_DIR, RES_DIR, write_json  # noqa: E402
from regsim.experiment import pooled, run_matching_task, run_tasks  # noqa: E402
from regsim.params import DEFAULTS, READOUT_SETS  # noqa: E402

SEEDS = list(range(10))
SENSITIVITY = [0.5, 0.7, 0.8, 0.9, 0.95, 1.0]
FP_RATE = [0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]    # per non-GCaMP DAPI nucleus; 1.0 = no readout
INVIVO_DETECTION = [0.5, 0.7, 0.9]
SOMA_OFFSET_SD_UM = [0.0, 1.0, 2.0]
RESIDUAL = 'small'
SMOOTH_DEFORM_RMS_UM = 5.0
MAX_MATCH_DIST_UM = 10.0                           # GUESS: ~one nucleus diameter
N_WORKERS = 48

OUT_DIR = RES_DIR / '03.readout_quality'
RESULTS_CSV = OUT_DIR / 'results.csv'
POOLED_CSV = OUT_DIR / 'pooled.csv'
CALLS_CSV = OUT_DIR / 'calls.csv.gz'
CONFIG_JSON = OUT_DIR / 'config.json'
FIG_PNG = FIG_DIR / '03.readout_quality' / 'readout_grid.png'
GRID_METHODS = ['mutual_nn', 'somaprint_confident']


def conditions():
    out = []
    for sens, fp in itertools.product(SENSITIVITY, FP_RATE):
        out.append(dict(sweep='readout', sensitivity=sens, fp_rate=fp, invivo_detection=DEFAULTS['INVIVO_DETECTION_PROB'],
                        soma_offset_sd_um=DEFAULTS['SOMA_OFFSET_SD_UM'],
                        overrides=dict(GCAMP_CALL_SENSITIVITY=sens, GCAMP_CALL_FP_RATE=fp)))
    for det, off in itertools.product(INVIVO_DETECTION, SOMA_OFFSET_SD_UM):
        out.append(dict(sweep='invivo', sensitivity=READOUT_SETS['mrna']['GCAMP_CALL_SENSITIVITY'],
                        fp_rate=READOUT_SETS['mrna']['GCAMP_CALL_FP_RATE'], invivo_detection=det, soma_offset_sd_um=off,
                        overrides=dict(READOUT_SETS['mrna'], INVIVO_DETECTION_PROB=det, SOMA_OFFSET_SD_UM=off)))
    for i, c in enumerate(out):
        c['condition_id'] = i
        c['overrides']['SMOOTH_DEFORM_RMS_UM'] = SMOOTH_DEFORM_RMS_UM
    return out


def plot(pool):
    grid = pool[pool.sweep == 'readout']
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    for row, method in enumerate(GRID_METHODS):
        g = grid[grid.method == method]
        for col, metric in enumerate(['precision', 'recall_all', 'yield_per_mm2']):
            ax = axes[row, col]
            mat = g.pivot(index='sensitivity', columns='fp_rate', values=metric)
            im = ax.imshow(mat.values, origin='lower', aspect='auto', cmap='viridis')
            ax.set_xticks(range(len(mat.columns)), [f'{x:g}' for x in mat.columns])
            ax.set_yticks(range(len(mat.index)), [f'{x:g}' for x in mat.index])
            for (i, j), v in np.ndenumerate(mat.values):
                ax.text(j, i, f'{v:.2f}' if metric != 'yield_per_mm2' else f'{v:.0f}', ha='center', va='center',
                        fontsize=7, color='w')
            ax.set_xlabel('GCaMP-call FP rate (per non-GCaMP nucleus)')
            ax.set_ylabel('GCaMP-call sensitivity')
            ax.set_title(f'{method}: {metric}')
            fig.colorbar(im, ax=ax)
    fig.suptitle(f'Readout quality; smooth deformation {SMOOTH_DEFORM_RMS_UM:g} um, residual {RESIDUAL}; '
                 'sens=1, FP=1 is the no-readout baseline')
    fig.tight_layout()
    FIG_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PNG, dpi=110)


def main():
    conds = conditions()
    tasks = [dict(condition_id=c['condition_id'], overrides=c['overrides'], residual=RESIDUAL, seed=s,
                  max_match_dist_um=MAX_MATCH_DIST_UM) for c in conds for s in SEEDS]
    print(f"{len(conds)} conditions x {len(SEEDS)} seeds = {len(tasks)} tasks on {N_WORKERS} workers", flush=True)
    t0 = time.time()
    results, calls = run_tasks(run_matching_task, tasks, N_WORKERS)
    print(f"done in {time.time() - t0:.0f} s", flush=True)
    cond_df = pd.DataFrame([{k: v for k, v in c.items() if k != 'overrides'} for c in conds])
    results = cond_df.merge(results, on='condition_id')
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_CSV, index=False)
    calls.to_csv(CALLS_CSV, index=False)
    pool = pooled(results, ['condition_id', 'sweep', 'sensitivity', 'fp_rate', 'invivo_detection', 'soma_offset_sd_um',
                            'method'])
    pool.to_csv(POOLED_CSV, index=False)
    write_json(dict(seeds=SEEDS, residual=RESIDUAL, smooth_deform_rms_um=SMOOTH_DEFORM_RMS_UM,
                    max_match_dist_um=MAX_MATCH_DIST_UM, defaults=DEFAULTS, conditions=conds), CONFIG_JSON)
    plot(pool)
    print(f"wrote {RESULTS_CSV}, {POOLED_CSV}, {CALLS_CSV}, {FIG_PNG}")


if __name__ == '__main__':
    main()
