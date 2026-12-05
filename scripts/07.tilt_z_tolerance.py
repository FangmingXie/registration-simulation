"""Phase 1, Q1: how parallel must the cut be? Full EASI-PASS under section tilt and z offset.

Plan: plan/oldplan/03.full_easipass_plan.md, step 3. Defaults otherwise (5 um smooth deformation, mRNA readout, 18 landmarks
with click noise). Per condition x seed: simulate, write the run, run EASI-PASS, score against ground truth.
Each finished run leaves result.json + cells.csv in its directory, so an interrupted sweep resumes.
"""
import itertools
import json
import os
import shutil
import time
import traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import FIG_DIR, RES_DIR, write_json  # noqa: E402
from regsim.dataset import simulate_dataset  # noqa: E402
from regsim.easipass_io import build_role, read_run, run_easipass, score_run, write_run, writer_config  # noqa: E402
from regsim.params import default_config  # noqa: E402

SEEDS = list(range(5))
FOV_UM = 800.0
VARIANTS = {  # role: (section thicknesses um, ex vivo scale)
    'slab': ([200.0], 1.7),
    'thin_native': ([10.0, 15.0, 20.0], 0.95),
    'thin_swap': ([10.0, 15.0, 20.0], 0.95),
}
TILT_SWEEP_DEG = [0.0, 0.33, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0]   # at z offset 0; 0.33 = TRU-FACT cutting target
Z_SWEEP_UM = [5.0, 10.0, 20.0, 30.0]                          # at tilt 0 (0 is in the tilt sweep)
CROSS = list(itertools.product([3.0, 7.0], [10.0, 30.0]))     # (tilt, z offset)
MIN_LANDMARKS = 6                  # EASI-PASS's quadratic depth-surface fit needs >= 6 points
N_WORKERS = 4                      # shared machine: keep a light footprint (each slab run: ~10 GB RAM, ~1 GB in WORK_DIR)
N_THREADS = 4
WORK_GB_PER_RUN = 4.0               # slab run files in WORK_DIR ~3 GB; /dev/shm is shared with other users
TIMEOUT_S = 2 * 3600
PRECISION_TARGET = 0.95

OUT_DIR = RES_DIR / '07.tilt_z_tolerance'
RUNS_DIR = OUT_DIR / 'runs'
WORK_DIR = Path('/dev/shm/regsim_07')   # EASI-PASS working files in RAM; the data disk is too slow
RESULTS_CSV = OUT_DIR / 'results.csv'
POOLED_CSV = OUT_DIR / 'pooled.csv'
CELLS_CSV = OUT_DIR / 'cells.csv.gz'
CONFIG_JSON = OUT_DIR / 'config.json'
FIG_PNG = FIG_DIR / '07.tilt_z_tolerance' / 'precision_recall_vs_tilt_z.png'
KEEP_SUFFIXES = ('.csv', '.json', '.hjson', '.npz', '.log', '.txt')   # copied from WORK_DIR to RUNS_DIR


def conditions():
    out = []
    for role, (thicks, scale) in VARIANTS.items():
        for t in thicks:
            pairs = [(tilt, 0.0) for tilt in TILT_SWEEP_DEG] + [(0.0, z) for z in Z_SWEEP_UM] + CROSS
            for tilt, z in pairs:
                out.append(dict(condition_id=len(out), role=role, thickness_um=t, scale=scale, tilt_deg=tilt,
                                z_offset_um=z))
    return out


def run_dir_of(c, seed):
    return RUNS_DIR / f"{c['role']}_t{c['thickness_um']:g}_tilt{c['tilt_deg']:g}_z{c['z_offset_um']:g}_s{seed}"


def one(job):
    c, seed = job
    dest = run_dir_of(c, seed)
    if (dest / 'result.json').exists():
        return dest
    d = WORK_DIR / dest.name
    shutil.rmtree(d, ignore_errors=True)
    azimuth = float(np.random.default_rng([seed, 11]).uniform(0, 360))   # tilt direction, seeded
    cfg = default_config(FOV_UM=FOV_UM, SECTION_THICKNESS_UM=c['thickness_um'], EXVIVO_SCALE=c['scale'],
                         SECTION_TILT_DEG=c['tilt_deg'], SECTION_TILT_AZIMUTH_DEG=azimuth,
                         SECTION_Z_OFFSET_UM=c['z_offset_um'])
    head = dict(c, seed=seed, tilt_azimuth_deg=azimuth)
    t0 = time.time()
    try:
        ds = simulate_dataset(cfg, seed)
        n_cand = len(build_role(ds, c['role'], writer_config())['candidates'])
        if n_cand < MIN_LANDMARKS:
            raise RuntimeError(f"only {n_cand} landmark candidates (< {MIN_LANDMARKS})")
        wcfg = writer_config(N_LANDMARKS=min(writer_config()['N_LANDMARKS'], n_cand))
        write_run(ds, c['role'], d, wcfg, seed)
        run_easipass(d, TIMEOUT_S, n_threads=N_THREADS)
        cells, qc = read_run(d)
        rows = [dict(head, **qc, **r, n_landmarks=wcfg['N_LANDMARKS'], wall_s=time.time() - t0, error='')
                for r in score_run(cells, FOV_UM ** 2 / 1e6)]
        cells.assign(**{k: head[k] for k in ('condition_id', 'seed')}).to_csv(d / 'cells.csv', index=False)
    except Exception as e:  # a failed registration is an outcome: no calls
        d.mkdir(parents=True, exist_ok=True)
        (d / 'error.txt').write_text(traceback.format_exc())
        rows = [dict(head, method=m, n_called=0, n_correct=0, wall_s=time.time() - t0, error=repr(e)[:300])
                for m in ('iou', 'somaprint_confident', 'somaprint_all')]
    (d / 'result.json').write_text(json.dumps(rows, default=float))
    tmp = dest.with_name(dest.name + '.partial')
    shutil.rmtree(tmp, ignore_errors=True)
    for f in d.rglob('*'):
        if f.is_file() and f.suffix in KEEP_SUFFIXES:
            (tmp / f.relative_to(d)).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, tmp / f.relative_to(d))
    tmp.rename(dest)   # result.json appears in RUNS_DIR only once the copy is complete
    shutil.rmtree(d)
    return dest


def pooled(res):
    by = ['role', 'thickness_um', 'tilt_deg', 'z_offset_um', 'method']
    g = res.groupby(by)
    out = g[['n_a', 'n_matchable', 'n_called', 'n_correct']].sum()
    out['precision'] = out.n_correct / out.n_called
    out['recall'] = out.n_correct / out.n_matchable
    out['recall_all'] = out.n_correct / out.n_a
    out['n_failed_runs'] = g.error.apply(lambda e: int((e.fillna('') != '').sum()))
    out['reg_err_median_um'] = g.reg_err_median_um.median()
    return out.reset_index()


def plot(pool):
    sp = pool[pool.method == 'somaprint_confident']
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharey=True)
    for col, (xcol, other) in enumerate([('tilt_deg', 'z_offset_um'), ('z_offset_um', 'tilt_deg')]):
        sub = sp[sp[other] == 0]
        for (role, t), g in sub.groupby(['role', 'thickness_um']):
            g = g.sort_values(xcol)
            for row, metric in enumerate(['precision', 'recall']):
                axes[row, col].plot(g[xcol], g[metric], 'o-', label=f'{role} {t:g} um')
        for row, metric in enumerate(['precision', 'recall']):
            ax = axes[row, col]
            ax.set_xlabel(xcol)
            ax.set_ylabel(f'Soma-print confident {metric}')
            ax.set_ylim(0, 1.02)
            if metric == 'precision':
                ax.axhline(PRECISION_TARGET, color='k', lw=0.5, ls='--')
    axes[0, 0].legend(fontsize=8)
    FIG_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG_PNG, dpi=120)


def main():
    conds = conditions()
    jobs = [(c, s) for c in conds for s in SEEDS]
    print(f"{len(conds)} conditions x {len(SEEDS)} seeds = {len(jobs)} runs on {N_WORKERS} workers", flush=True)
    free_gb = shutil.disk_usage(WORK_DIR.parent).free / 1e9
    if free_gb < N_WORKERS * WORK_GB_PER_RUN:
        raise RuntimeError(f"{WORK_DIR.parent} has {free_gb:.0f} GB free; {N_WORKERS} workers need "
                           f"~{N_WORKERS * WORK_GB_PER_RUN:.0f} GB. Lower N_WORKERS or free space.")
    write_json(dict(seeds=SEEDS, fov_um=FOV_UM, variants=VARIANTS, tilt_sweep_deg=TILT_SWEEP_DEG,
                    z_sweep_um=Z_SWEEP_UM, cross=CROSS, n_threads=N_THREADS, writer=writer_config(),
                    config=default_config()), CONFIG_JSON)
    t0 = time.time()
    with ProcessPoolExecutor(N_WORKERS, mp_context=get_context('spawn')) as ex:
        futs = [ex.submit(one, j) for j in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            f.result()
            if k % 10 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)} runs done, {(time.time() - t0) / 60:.0f} min", flush=True)

    rows, cells = [], []
    for c, s in jobs:
        d = run_dir_of(c, s)
        rows += json.loads((d / 'result.json').read_text())
        if (d / 'cells.csv').exists():
            cells.append(pd.read_csv(d / 'cells.csv'))
    res = pd.DataFrame(rows)
    med = {(r['condition_id'], r['seed']): np.nan for r in rows}
    for cdf in cells:
        key = (int(cdf.condition_id.iloc[0]), int(cdf.seed.iloc[0]))
        med[key] = float(cdf.loc[cdf.matchable, 'reg_err_lateral_um'].median())
    res['reg_err_median_um'] = [med[(r, s)] for r, s in zip(res.condition_id, res.seed)]
    res.to_csv(RESULTS_CSV, index=False)
    pd.concat(cells, ignore_index=True).to_csv(CELLS_CSV, index=False)
    pool = pooled(res)
    pool.to_csv(POOLED_CSV, index=False)
    plot(pool)
    print(f"wrote {RESULTS_CSV}, {POOLED_CSV}, {CELLS_CSV}, {FIG_PNG}")


if __name__ == '__main__':
    os.environ.setdefault('PYTHONWARNINGS', 'ignore')
    main()
