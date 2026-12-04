"""Phase 1 step 2: known-answer EASI-PASS runs (gate before the sweeps).

Plan: plan/oldplan/03.full_easipass_plan.md, step 2. No tilt, no deformation, no noise or readout errors, 18 noise-free
landmarks. Pass: Soma-print confident precision >= 0.99 and IoU precision >= 0.95, each with >= 100 calls.
Records wall time and peak RAM per run to size the sweeps.
"""
import json
import resource
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import pandas as pd

from common import RES_DIR, write_json
from regsim.dataset import simulate_dataset
from regsim.easipass_io import read_run, run_easipass, score_run, write_run, writer_config
from regsim.params import NOISELESS, default_config

SEED = 0
FOV_UM = 800.0
ROLES = {  # role: (section thickness um, ex vivo scale, EASI-PASS registration overrides)
    'slab': (200.0, 1.7, {}),
    'thin_native': (15.0, 0.95, {}),
    'thin_swap': (15.0, 0.95, {}),
}
TIMEOUT_S = 3 * 3600
N_THREADS = 8
GATE = dict(somaprint_confident=0.99, iou=0.95, min_calls=100)

OUT_DIR = RES_DIR / '06.easipass_known_answer'
RUNS_DIR = OUT_DIR / 'runs'
RESULTS_CSV = OUT_DIR / 'results.csv'
CELLS_CSV = OUT_DIR / 'cells.csv.gz'
SUMMARY_JSON = OUT_DIR / 'summary.json'


def one(role):
    thick, scale, reg = ROLES[role]
    cfg = default_config(**dict(NOISELESS, SOMA_OFFSET_SD_UM=0.0, EXVIVO_ANISOTROPY=0.0, FOV_UM=FOV_UM,
                                SECTION_THICKNESS_UM=thick, EXVIVO_SCALE=scale))
    wcfg = writer_config(CLICK_SD_LATERAL_UM=0.0, CLICK_SD_AXIAL_UM=0.0)
    run_dir = RUNS_DIR / role
    shutil.rmtree(run_dir, ignore_errors=True)
    ds = simulate_dataset(cfg, SEED)
    write_run(ds, role, run_dir, wcfg, SEED, registration_overrides=reg)
    t0 = time.time()
    try:
        run_easipass(run_dir, TIMEOUT_S, n_threads=N_THREADS)
    except Exception as e:  # recorded per role; the gate then fails for this role
        return dict(role=role, error=repr(e), wall_s=time.time() - t0), None, None
    wall = time.time() - t0
    peak_gb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6
    cells, qc = read_run(run_dir)
    rows = [dict(role=role, wall_s=wall, peak_rss_gb=peak_gb, **qc, **r)
            for r in score_run(cells, FOV_UM ** 2 / 1e6)]
    return None, rows, cells.assign(role=role)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(len(ROLES), mp_context=get_context('spawn'), max_tasks_per_child=1) as ex:
        out = list(ex.map(one, ROLES))
    errors = [e for e, _, _ in out if e]
    res = pd.DataFrame([r for _, rows, _ in out if rows for r in rows])
    if len(res):
        res.to_csv(RESULTS_CSV, index=False)
        pd.concat([c for _, _, c in out if c is not None]).to_csv(CELLS_CSV, index=False)
    gate = {}
    for role in ROLES:
        r = res[res.role == role].set_index('method') if len(res) else pd.DataFrame()
        gate[role] = bool(len(r) and all(r.loc[m, 'precision'] >= GATE[m] and r.loc[m, 'n_called'] >= GATE['min_calls']
                                         for m in ('somaprint_confident', 'iou')))
    write_json(dict(seed=SEED, fov_um=FOV_UM, roles={k: list(v[:2]) + [v[2]] for k, v in ROLES.items()},
                    gate_thresholds=GATE, gate_pass=gate, errors=errors), SUMMARY_JSON)
    if len(res):
        print(res[['role', 'method', 'n_a', 'n_matchable', 'n_called', 'precision', 'recall', 'iou_local_final',
                   'lr_flag_mismatch', 'wall_s', 'peak_rss_gb']].to_string())
    print(json.dumps(dict(gate_pass=gate, errors=errors), indent=1))


if __name__ == '__main__':
    main()
