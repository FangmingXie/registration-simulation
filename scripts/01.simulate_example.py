"""Phase 0 example: one default dataset, rendered images, and three matchers under the true global transform.

Default dataset: 15 um section parallel to the imaging plane, smooth local deformation, ex vivo GCaMP readout with
errors (mRNA parameter set). The in vivo plane is mapped into the ex vivo frame with the true rigid + scale
transform; local deformation is NOT corrected (the matchers must absorb it).
Outputs: dataset directory, rendered TIFFs, metrics.csv, render_check.json, overview figure.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tifffile  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from common import FIG_DIR, RES_DIR, write_json  # noqa: E402
from regsim.dataset import pose_from_meta, save_dataset, simulate_dataset  # noqa: E402
from regsim.geometry import invivo_to_exvivo_global  # noqa: E402
from regsim.match import hungarian, mutual_nn  # noqa: E402
from regsim.metrics import correctness, score_matches  # noqa: E402
from regsim.params import default_config  # noqa: E402
from regsim.render import label_centroids, render_intensity, render_labels_2d  # noqa: E402
from regsim.somaprint_adapter import run_somaprint  # noqa: E402

SEED = 0
IMAGE_PX = 512                  # 2P image side in pixels
EXVIVO_PIXEL_UM = 0.5           # GUESS: confocal pixel size for the section image
MAX_MATCH_DIST_UM = 8.0         # distance cap for mutual NN / Hungarian (~ one nucleus diameter)
CONFIG = default_config()

OUT_DIR = RES_DIR / '01.simulate_example'
DATASET_DIR = OUT_DIR / 'dataset'
TWOP_LABELS_TIF = OUT_DIR / 'twop_plane0_labels.tiff'
TWOP_IMAGE_TIF = OUT_DIR / 'twop_plane0_meanimg.tiff'
SECTION_LABELS_TIF = OUT_DIR / 'section_dapi_labels.tiff'
SECTION_IMAGE_TIF = OUT_DIR / 'section_dapi.tiff'
METRICS_CSV = OUT_DIR / 'metrics.csv'
RENDER_CHECK_JSON = OUT_DIR / 'render_check.json'
OVERVIEW_PNG = FIG_DIR / '01.simulate_example' / 'overview.png'


def render_check(points_px, radii_px, labels):
    """Max centroid error (px) between the point list and the rendered labels, over disks that touch neither
    another disk nor the image border (overlaps and clipping move centroids by construction)."""
    cents = label_centroids(labels)
    pairs = cKDTree(points_px).query_pairs(2 * radii_px.max() + 1, output_type='ndarray')
    touching = pairs[np.linalg.norm(points_px[pairs[:, 0]] - points_px[pairs[:, 1]], axis=1)
                     <= radii_px[pairs[:, 0]] + radii_px[pairs[:, 1]] + 1]
    ok = np.ones(len(points_px), bool)
    ok[touching.ravel()] = False
    ok &= ((points_px - radii_px[:, None] - 1 > 0) & (points_px + radii_px[:, None] + 1 < labels.shape)).all(1)
    err = [np.linalg.norm(cents[k + 1] - points_px[k]) for k in np.flatnonzero(ok)]
    return dict(n_checked=len(err), max_err_px=float(np.max(err)), median_err_px=float(np.median(err)))


def main():
    cfg = CONFIG
    ds = simulate_dataset(cfg, SEED)
    save_dataset(ds, DATASET_DIR)
    pose = pose_from_meta(ds['meta'])
    cells = ds['cells'].set_index('cell_id')
    a = ds['invivo_planes'][ds['invivo_planes'].plane == 0].reset_index(drop=True)
    ex = ds['exvivo']
    b = ex[ex.gcamp_call].reset_index(drop=True)
    fov_area_mm2 = cfg['FOV_UM'] ** 2 / 1e6
    print(f"tissue {len(cells)} nuclei; in vivo plane {len(a)} cells; ex vivo {len(ex)} DAPI, {len(b)} GCaMP calls; "
          f"|deformation| RMS {np.sqrt((ex[['disp_u', 'disp_v']] ** 2).sum(axis=1).mean()):.2f} um", flush=True)

    # ---- render: 2P plane (soma cross-sections) and DAPI section (nucleus cross-sections) ----
    rng = np.random.default_rng(SEED)
    px2p = cfg['FOV_UM'] / IMAGE_PX
    a_px = np.column_stack([a.y, a.x]) / px2p + IMAGE_PX / 2
    dz = cells.loc[a.cell_id, 'soma_z'].values - cfg['PLANE_DEPTHS_UM'][0]
    r_soma = cells.loc[a.cell_id, 'radius_um'].values * cfg['SOMA_RADIUS_FACTOR']
    r_twop = np.sqrt(np.clip(r_soma ** 2 - dz ** 2, 1.0, None)) / px2p
    twop_lab = render_labels_2d(a_px, r_twop, (IMAGE_PX, IMAGE_PX))
    half_ex = (cfg['FOV_UM'] / 2 + cfg['MARGIN_UM'] / 2) * cfg['EXVIVO_SCALE'] * 1.05
    shape_ex = (int(2 * half_ex / EXVIVO_PIXEL_UM),) * 2
    ex_px = (np.column_stack([ex.v, ex.u]) + half_ex) / EXVIVO_PIXEL_UM
    w_sec = ex.w.values / cfg['EXVIVO_SCALE']
    r_nuc = cells.loc[ex.cell_id, 'radius_um'].values
    out_of_slab = np.clip(np.abs(w_sec) - cfg['SECTION_THICKNESS_UM'] / 2, 0, None)
    r_vis = np.sqrt(np.clip(r_nuc ** 2 - out_of_slab ** 2, 1.0, None)) * cfg['EXVIVO_SCALE']
    r_sec = r_vis / EXVIVO_PIXEL_UM
    sec_lab = render_labels_2d(ex_px, r_sec, shape_ex)
    tifffile.imwrite(TWOP_LABELS_TIF, twop_lab)
    tifffile.imwrite(TWOP_IMAGE_TIF, render_intensity(twop_lab, rng))
    tifffile.imwrite(SECTION_LABELS_TIF, sec_lab)
    tifffile.imwrite(SECTION_IMAGE_TIF, render_intensity(sec_lab, rng, blur_px=2.0))
    rc = dict(twop=render_check(a_px, r_twop, twop_lab), section=render_check(ex_px, r_sec, sec_lab))
    write_json(rc, RENDER_CHECK_JSON)
    print('render check', rc, flush=True)

    # ---- match under the true global transform ----
    a_uv = invivo_to_exvivo_global(np.column_stack([a.x, a.y, a.z_plane_um]), pose)[:, :2]
    b_uv = b[['u', 'v']].values
    calls = {'mutual_nn': mutual_nn(a_uv, b_uv, MAX_MATCH_DIST_UM),
             'hungarian': hungarian(a_uv, b_uv, MAX_MATCH_DIST_UM)}
    sp = run_somaprint(a_uv, b_uv, pixel_size_um=px2p, fov_span_px=IMAGE_PX)
    conf = np.flatnonzero(sp['confident'])
    calls['somaprint_confident'] = (conf, sp['partner'][conf])
    called = np.flatnonzero(sp['partner'] >= 0)
    calls['somaprint_all'] = (called, sp['partner'][called])
    rows = []
    for name, (ia, ib) in calls.items():
        m = score_matches(ia, ib, a.cell_id.values, b.cell_id.values, fov_area_mm2)
        rows.append(dict(method=name, seed=SEED, **m))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(METRICS_CSV, index=False)
    print(metrics.to_string(index=False), flush=True)

    # ---- overview figure ----
    OVERVIEW_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(2, 2, figsize=(12, 12))
    ax[0, 0].scatter(ex.u, ex.v, s=3, c='0.75', label='DAPI (ex vivo)')
    ax[0, 0].scatter(b.u, b.v, s=6, c='tab:green', label='GCaMP call (ex vivo)')
    ax[0, 0].scatter(a_uv[:, 0], a_uv[:, 1], s=30, facecolors='none', edgecolors='tab:purple',
                     label='in vivo plane, true global transform')
    ax[0, 0].set_title('Cells in the ex vivo frame (um)')
    ax[0, 0].legend(loc='upper right', fontsize=8)
    ia, ib = calls['somaprint_confident']
    ok = correctness(ia, ib, a.cell_id.values, b.cell_id.values)
    for good, col, lab in [(True, 'tab:blue', 'correct'), (False, 'tab:red', 'wrong')]:
        s = ok == good
        ax[0, 1].plot(np.stack([a_uv[ia[s], 0], b_uv[ib[s], 0]]), np.stack([a_uv[ia[s], 1], b_uv[ib[s], 1]]),
                      c=col, lw=1)
        ax[0, 1].scatter(a_uv[ia[s], 0], a_uv[ia[s], 1], s=12, c=col, label=f'{lab} ({s.sum()})')
    ax[0, 1].quiver(ex.u[::4], ex.v[::4], ex.disp_u[::4], ex.disp_v[::4], color='0.6', angles='xy',
                    scale_units='xy', scale=0.2, width=0.002)
    ax[0, 1].set_title('Soma-print confident calls; grey: true local deformation (x5)')
    ax[0, 1].legend(loc='upper right', fontsize=8)
    ax[1, 0].imshow(twop_lab > 0, cmap='gray')
    ax[1, 0].set_title(f'Rendered 2P plane labels ({IMAGE_PX} px)')
    ax[1, 1].imshow(sec_lab > 0, cmap='gray')
    ax[1, 1].set_title(f'Rendered DAPI section labels ({EXVIVO_PIXEL_UM} um/px)')
    for x in ax[0]:
        x.set_aspect('equal')
    fig.tight_layout()
    fig.savefig(OVERVIEW_PNG, dpi=120)
    print(f"wrote {METRICS_CSV}, {OVERVIEW_PNG}")


if __name__ == '__main__':
    main()
