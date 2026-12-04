"""Phase 0b, Q3 (matching part): GCaMP density x local deformation x residual global error, transform given.

Plan: plan/oldplan/02.matching_only_plan.md. One task = condition x seed; methods: mutual NN, Hungarian, Soma-print.
"""
import itertools
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from common import FIG_DIR, RES_DIR, write_json  # noqa: E402
from regsim.experiment import RESIDUALS, pooled, run_matching_task, run_tasks  # noqa: E402
from regsim.params import DEFAULTS  # noqa: E402

SEEDS = list(range(10))
GCAMP_DENSITY_PER_MM3 = [2e3, 5e3, 1e4, 2e4, 4e4, 7e4, 9.8e4, 1.4e5]   # 9.8e4 = default (70%); 1.4e5 = all neurons
DEFORM_TYPES = ['smooth', 'vessel']
DEFORM_AMPLITUDE_UM = [0.0, 2.0, 5.0, 10.0, 15.0]   # smooth: RMS; vessel: radial displacement at the wall
RESIDUAL_LEVELS = list(RESIDUALS)
MAX_MATCH_DIST_UM = 10.0                            # GUESS: ~one nucleus diameter
N_WORKERS = 48

OUT_DIR = RES_DIR / '02.matching_only_sweep'
RESULTS_CSV = OUT_DIR / 'results.csv'
POOLED_CSV = OUT_DIR / 'pooled.csv'
CALLS_CSV = OUT_DIR / 'calls.csv.gz'
CONFIG_JSON = OUT_DIR / 'config.json'
FIG_PNG = FIG_DIR / '02.matching_only_sweep' / 'precision_recall_vs_density.png'
METHODS = ['mutual_nn', 'hungarian', 'somaprint_confident', 'somaprint_all']


def conditions():
    out = []
    for dens, dtype, amp, res in itertools.product(GCAMP_DENSITY_PER_MM3, DEFORM_TYPES, DEFORM_AMPLITUDE_UM,
                                                   RESIDUAL_LEVELS):
        if dtype == 'vessel' and amp == 0:
            continue  # identical to smooth amplitude 0
        ov = dict(GCAMP_FRACTION_OF_NEURONS=dens / DEFAULTS['NEURON_DENSITY_PER_MM3'],
                  SMOOTH_DEFORM_RMS_UM=amp if dtype == 'smooth' else 0.0,
                  VESSEL_DEFORM_AMPLITUDE_UM=amp if dtype == 'vessel' else 0.0)
        out.append(dict(condition_id=len(out), gcamp_density_per_mm3=dens, deform_type=dtype, deform_amp_um=amp,
                        residual=res, overrides=ov))
    return out


def plot(pool):
    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharex=True, sharey=True)
    for col, method in enumerate(METHODS):
        for row, metric in enumerate(['precision', 'recall']):
            ax = axes[row, col]
            sub = pool[(pool.method == method) & (pool.residual == 'small') & (pool.deform_type != 'vessel')]
            for amp, g in sub.groupby('deform_amp_um'):
                ax.plot(g.gcamp_density_per_mm3, g[metric], 'o-', label=f'smooth {amp:g} um')
            ax.set_xscale('log')
            ax.set_ylim(0, 1.02)
            ax.set_title(f'{method}: {metric}')
            if row == 1:
                ax.set_xlabel('GCaMP density (cells/mm^3)')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Transform given (residual: small); pooled over seeds')
    fig.tight_layout()
    FIG_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PNG, dpi=110)


def main():
    conds = conditions()
    tasks = [dict(condition_id=c['condition_id'], overrides=c['overrides'], residual=c['residual'], seed=s,
                  max_match_dist_um=MAX_MATCH_DIST_UM) for c in conds for s in SEEDS]
    print(f"{len(conds)} conditions x {len(SEEDS)} seeds = {len(tasks)} tasks on {N_WORKERS} workers", flush=True)
    t0 = time.time()
    results, calls = run_tasks(run_matching_task, tasks, N_WORKERS)
    print(f"done in {time.time() - t0:.0f} s", flush=True)
    meta = [{k: v for k, v in c.items() if k != 'overrides'} for c in conds]
    cond_df = pd.DataFrame(meta)
    results = cond_df.merge(results, on='condition_id')
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_CSV, index=False)
    calls.to_csv(CALLS_CSV, index=False)
    pool = pooled(results, ['condition_id', 'gcamp_density_per_mm3', 'deform_type', 'deform_amp_um', 'residual',
                            'method'])
    pool.to_csv(POOLED_CSV, index=False)
    write_json(dict(seeds=SEEDS, gcamp_density_per_mm3=GCAMP_DENSITY_PER_MM3, deform_types=DEFORM_TYPES,
                    deform_amplitude_um=DEFORM_AMPLITUDE_UM, residuals=RESIDUALS, max_match_dist_um=MAX_MATCH_DIST_UM,
                    defaults=DEFAULTS, conditions=conds), CONFIG_JSON)
    plot(pool)
    print(f"wrote {RESULTS_CSV}, {POOLED_CSV}, {CALLS_CSV}, {FIG_PNG}")


if __name__ == '__main__':
    main()
