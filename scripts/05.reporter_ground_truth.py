"""Phase 0b, Q7: is a sparse red reporter valid ground truth when matched by eye?

Plan: plan/oldplan/02.matching_only_plan.md. 'Human proxy': each in vivo reporter cell takes the nearest ex vivo reporter cell
within HUMAN_CAP_UM, after the true global transform plus a residual error. Readout: proxy error rate and the
nearest / second-nearest margin vs reporter density.
"""
import itertools
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from common import FIG_DIR, RES_DIR, write_json  # noqa: E402
from regsim.experiment import RESIDUALS, run_reporter_task, run_tasks  # noqa: E402
from regsim.params import DEFAULTS  # noqa: E402

SEEDS = list(range(20))
REPORTER_FRACTION_OF_NEURONS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
SMOOTH_DEFORM_RMS_UM = [2.0, 5.0, 10.0]
RESIDUAL_LEVELS = ['small', 'medium']
HUMAN_CAP_UM = 15.0               # GUESS: farthest offset a person would still accept as "the same red cell"
N_WORKERS = 48

OUT_DIR = RES_DIR / '05.reporter_ground_truth'
RESULTS_CSV = OUT_DIR / 'results.csv'
POOLED_CSV = OUT_DIR / 'pooled.csv'
CALLS_CSV = OUT_DIR / 'calls.csv.gz'
CONFIG_JSON = OUT_DIR / 'config.json'
FIG_PNG = FIG_DIR / '05.reporter_ground_truth' / 'proxy_error_vs_density.png'


def conditions():
    out = []
    for frac, amp, res in itertools.product(REPORTER_FRACTION_OF_NEURONS, SMOOTH_DEFORM_RMS_UM, RESIDUAL_LEVELS):
        out.append(dict(condition_id=len(out), reporter_fraction=frac,
                        reporter_density_per_mm3=frac * DEFAULTS['NEURON_DENSITY_PER_MM3'], deform_rms_um_set=amp,
                        residual=res, overrides=dict(REPORTER_FRACTION_OF_NEURONS=frac, SMOOTH_DEFORM_RMS_UM=amp)))
    return out


def main():
    conds = conditions()
    tasks = [dict(condition_id=c['condition_id'], overrides=c['overrides'], residual=c['residual'], seed=s,
                  max_match_dist_um=HUMAN_CAP_UM) for c in conds for s in SEEDS]
    print(f"{len(conds)} conditions x {len(SEEDS)} seeds = {len(tasks)} tasks on {N_WORKERS} workers", flush=True)
    t0 = time.time()
    results, calls = run_tasks(run_reporter_task, tasks, N_WORKERS)
    print(f"done in {time.time() - t0:.0f} s", flush=True)
    cond_df = pd.DataFrame([{k: v for k, v in c.items() if k != 'overrides'} for c in conds])
    results = cond_df.merge(results, on='condition_id')
    calls = cond_df.merge(calls, on='condition_id')
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_CSV, index=False)
    calls.to_csv(CALLS_CSV, index=False)
    keys = ['condition_id', 'reporter_fraction', 'reporter_density_per_mm3', 'deform_rms_um_set', 'residual']
    g = results.groupby(keys)
    pool = g[['n_a', 'n_b', 'n_called', 'n_correct']].sum()
    pool['proxy_error'] = 1 - pool.n_correct / pool.n_called
    pool['median_margin_um'] = calls.groupby(keys).margin_um.median()
    pool['frac_margin_lt_5um'] = calls.groupby(keys).margin_um.apply(lambda m: (m < 5).mean())
    pool = pool.reset_index()
    pool.to_csv(POOLED_CSV, index=False)
    write_json(dict(seeds=SEEDS, human_cap_um=HUMAN_CAP_UM, residuals=RESIDUALS, defaults=DEFAULTS,
                    conditions=conds), CONFIG_JSON)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for (amp, res), sub in pool.groupby(['deform_rms_um_set', 'residual']):
        ls = '-' if res == 'small' else '--'
        axes[0].plot(sub.reporter_density_per_mm3, sub.proxy_error, 'o' + ls, label=f'deform {amp:g} um, {res}')
        axes[1].plot(sub.reporter_density_per_mm3, sub.median_margin_um, 'o' + ls, label=f'deform {amp:g} um, {res}')
    axes[0].axhline(0.01, c='k', lw=0.8, ls=':')
    axes[0].set_ylabel('proxy error (wrong / called)')
    axes[1].set_ylabel('median margin: 2nd-nearest - nearest (um)')
    for ax in axes:
        ax.set_xscale('log')
        ax.set_xlabel('reporter density (cells/mm^3)')
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    FIG_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_PNG, dpi=110)
    print(pool.to_string(index=False))
    print(f"wrote {RESULTS_CSV}, {POOLED_CSV}, {FIG_PNG}")


if __name__ == '__main__':
    main()
