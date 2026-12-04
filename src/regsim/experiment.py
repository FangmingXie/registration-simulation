"""Matching-only experiments (Phase 0b): simulate, map in vivo cells with the true global transform plus a residual
error, run the matchers, score against ground truth. One task = one condition x one seed.
"""
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .dataset import pose_from_meta, simulate_dataset
from .geometry import invivo_to_exvivo_global
from .match import hungarian, mutual_nn
from .metrics import correctness, score_matches
from .params import default_config
from .somaprint_adapter import run_somaprint

# Residual error of the global transform, about the FOV centre. # GUESS levels ('small' ~ careful manual landmarks)
RESIDUALS = dict(none=(0.0, 0.0, 0.0), small=(1.0, 0.01, 5.0), medium=(3.0, 0.03, 15.0))  # (deg, fraction, um)
IMAGE_PX = 512                   # 2P image side in pixels (sets Soma-print's pixel units and fov_span)
MIN_CELLS_SOMAPRINT = 3          # the port's neighbour search needs at least this many points on each side


def apply_residual(xy, residual, rng):
    """Rotate, scale and shift 2D points about the origin by the residual level, with random signs/direction."""
    rot_deg, scale_frac, shift_um = RESIDUALS[residual]
    th = np.deg2rad(rot_deg) * rng.choice([-1, 1])
    s = 1 + scale_frac * rng.choice([-1, 1])
    phi = rng.uniform(0, 2 * np.pi)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return s * xy @ rot.T + shift_um * np.array([np.cos(phi), np.sin(phi)])


def _setup(cfg_overrides, seed, residual, marker='gcamp'):
    cfg = default_config(**cfg_overrides)
    ds = simulate_dataset(cfg, seed)
    pose = pose_from_meta(ds['meta'])
    a = ds['invivo_planes'] if marker == 'gcamp' else ds['invivo_reporter']
    ex = ds['exvivo']
    b = ex[ex.gcamp_call if marker == 'gcamp' else ex.reporter_call].reset_index(drop=True)
    a_uv = invivo_to_exvivo_global(np.column_stack([a.x, a.y, a.z_plane_um]), pose)[:, :2]
    a_uv = apply_residual(a_uv, residual, np.random.default_rng(np.random.SeedSequence([seed, 7])))
    b_uv = b[['u', 'v']].values
    stats = dict(n_exvivo_dapi=len(ex), deform_rms_um=float(np.sqrt((ex[['disp_u', 'disp_v']] ** 2).sum(axis=1).mean())),
                 spacing_um=float(np.median(cKDTree(b_uv).query(b_uv, k=2)[0][:, 1])) if len(b_uv) > 1 else np.nan)
    return cfg, a, b, a_uv, b_uv, stats


def run_matching_task(task):
    """task: dict(condition_id, overrides, residual, seed, max_match_dist_um). Returns (rows, calls DataFrame)."""
    warnings.filterwarnings('ignore', category=UserWarning)
    warnings.filterwarnings('ignore', message='Number of distinct clusters')
    cfg, a, b, a_uv, b_uv, stats = _setup(task['overrides'], task['seed'], task['residual'])
    fov_mm2 = cfg['FOV_UM'] ** 2 / 1e6
    head = dict(condition_id=task['condition_id'], seed=task['seed'], **stats)
    rows, calls = [], []

    def add(method, ia, ib, extra):
        m = score_matches(ia, ib, a.cell_id.values, b.cell_id.values, fov_mm2)
        rows.append(dict(head, method=method, **m))
        if extra is not None:
            calls.append(pd.DataFrame(dict(condition_id=task['condition_id'], seed=task['seed'], method=method,
                                           correct=correctness(ia, ib, a.cell_id.values, b.cell_id.values), **extra)))

    for name, fn in (('mutual_nn', mutual_nn), ('hungarian', hungarian)):
        ia, ib = (fn(a_uv, b_uv, task['max_match_dist_um']) if len(a_uv) and len(b_uv)
                  else (np.array([], int), np.array([], int)))
        add(name, ia, ib, dict(dist_um=np.linalg.norm(a_uv[ia] - b_uv[ib], axis=1)) if name == 'mutual_nn' else None)

    if min(len(a_uv), len(b_uv)) >= MIN_CELLS_SOMAPRINT:
        sp = run_somaprint(a_uv, b_uv, pixel_size_um=cfg['FOV_UM'] / IMAGE_PX, fov_span_px=IMAGE_PX)
        ia = np.flatnonzero(sp['partner'] >= 0)
        ib = sp['partner'][ia]
        add('somaprint_all', ia, ib, dict(lr=sp['lr'][ia], best=sp['best'][ia], second=sp['second'][ia],
                                          confident=sp['confident'][ia]))
        c = np.flatnonzero(sp['confident'])
        add('somaprint_confident', c, sp['partner'][c], None)
    else:
        empty = np.array([], int)
        add('somaprint_all', empty, empty, None)
        add('somaprint_confident', empty, empty, None)
    return rows, (pd.concat(calls, ignore_index=True) if calls else pd.DataFrame())


def run_reporter_task(task):
    """Q7 'human proxy': each in vivo reporter cell takes the nearest ex vivo reporter cell within the cap."""
    cfg, a, b, a_uv, b_uv, stats = _setup(task['overrides'], task['seed'], task['residual'], marker='reporter')
    head = dict(condition_id=task['condition_id'], seed=task['seed'], **stats)
    if len(a_uv) == 0 or len(b_uv) < 2:
        return [dict(head, n_a=len(a_uv), n_b=len(b_uv), n_called=0, n_correct=0)], pd.DataFrame()
    d, j = cKDTree(b_uv).query(a_uv, k=2)
    ia = np.flatnonzero(d[:, 0] < task['max_match_dist_um'])
    ok = correctness(ia, j[ia, 0], a.cell_id.values, b.cell_id.values)
    m = score_matches(ia, j[ia, 0], a.cell_id.values, b.cell_id.values, cfg['FOV_UM'] ** 2 / 1e6)
    calls = pd.DataFrame(dict(condition_id=task['condition_id'], seed=task['seed'], correct=ok,
                              d1_um=d[ia, 0], d2_um=d[ia, 1], margin_um=d[ia, 1] - d[ia, 0]))
    return [dict(head, **m)], calls


def run_tasks(worker, tasks, n_workers):
    """Run tasks in a spawn process pool (single-threaded numba/BLAS per worker); results in task order."""
    for k in ('NUMBA_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[k] = '1'
    with ProcessPoolExecutor(n_workers, mp_context=get_context('spawn')) as ex:
        out = list(ex.map(worker, tasks, chunksize=4))
    rows = [r for rs, _ in out for r in rs]
    calls = [c for _, c in out if len(c)]
    return pd.DataFrame(rows), (pd.concat(calls, ignore_index=True) if calls else pd.DataFrame())


def pooled(results, by):
    """Precision / recall pooled over seeds (sums of counts), plus the per-seed sd of precision."""
    g = results.groupby(by, sort=False)
    out = g[['n_a', 'n_b', 'n_matchable', 'n_called', 'n_correct']].sum()
    out['precision'] = out.n_correct / out.n_called
    out['recall'] = out.n_correct / out.n_matchable
    out['recall_all'] = out.n_correct / out.n_a
    out['precision_sd'] = g.precision.std()
    out['yield_per_mm2'] = g.yield_per_mm2.mean()
    out['n_seeds'] = g.size()
    for c in ('spacing_um', 'deform_rms_um'):
        if c in results:
            out[c] = g[c].mean()
    return out.reset_index()
