"""Phase 0 tool check: the EASI-PASS Soma-print port imports and gives the known answer on noiseless simulated data.

Acceptance (plan/oldplan/01.executable_plan.md, 0.4): check 3 for Soma-print (precision = recall = 1 with the true transform and
no noise) and check 6 (the recomputed LR reproduces the port's confident set; run_somaprint raises otherwise).
"""
import time

import numpy as np

from common import RES_DIR, write_json
from regsim.dataset import pose_from_meta, simulate_dataset
from regsim.geometry import invivo_to_exvivo_global
from regsim.metrics import score_matches
from regsim.params import NOISELESS, default_config
from regsim.somaprint_adapter import run_somaprint

SEEDS = [0, 1, 2]
IMAGE_PX = 512                       # 2P image side in pixels (EASI-PASS fov_span)
OUT_JSON = RES_DIR / '00.tool_checks' / 'summary.json'


def main():
    import easipass
    from easipass import somaprint
    rows = []
    for seed in SEEDS:
        cfg = default_config(**NOISELESS)
        ds = simulate_dataset(cfg, seed)
        pose = pose_from_meta(ds['meta'])
        a = ds['invivo_planes']
        b = ds['exvivo'][ds['exvivo'].gcamp_call]
        a_uv = invivo_to_exvivo_global(np.column_stack([a.x, a.y, a.z_plane_um]), pose)[:, :2]
        t0 = time.time()
        sp = run_somaprint(a_uv, b[['u', 'v']].values, pixel_size_um=cfg['FOV_UM'] / IMAGE_PX, fov_span_px=IMAGE_PX)
        conf = np.flatnonzero(sp['confident'])
        m = score_matches(conf, sp['partner'][conf], a.cell_id.values, b.cell_id.values,
                          fov_area_mm2=cfg['FOV_UM'] ** 2 / 1e6)
        m.update(seed=seed, seconds=round(time.time() - t0, 2))
        rows.append(m)
        print(m, flush=True)
    passed = all(r['precision'] == 1 and r['recall'] == 1 for r in rows)
    write_json(dict(easipass_file=easipass.__file__, somaprint_defaults=somaprint.DEFAULTS, seeds=SEEDS,
                    image_px=IMAGE_PX, results=rows, passed=passed), OUT_JSON)
    print(f"passed={passed}; wrote {OUT_JSON}")
    if not passed:
        raise SystemExit("Soma-print known-answer check failed")


if __name__ == '__main__':
    main()
