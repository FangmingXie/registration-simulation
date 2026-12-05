"""Soma-print (EASI-PASS Python port) on TRU-FACT example dataset #2 (Fig. 2 pair): port check and real deformation.

Plan: plan/04.trufact_examples_plan.md, steps 1-5. Data: local_data/ext/Soma-print_v1.34/Example_data/ (no licence:
nothing from it, or per-cell results, is committed). The ex vivo map is aligned to the in vivo one automatically
(coarse scale x rotation grid + FFT translation, then Soma-print + RANSAC affine) and checked by a gate.
"""
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402
from skimage.transform import AffineTransform  # noqa: E402

from common import FIG_DIR, REPO, RES_DIR, write_json  # noqa: E402
from regsim.experiment import _setup, run_tasks  # noqa: E402
from regsim.metrics import correctness  # noqa: E402
from regsim.prealign import coarse_search, describe, frac_within, refine  # noqa: E402
from regsim.realdata import load_pair  # noqa: E402
from regsim.somaprint_adapter import run_somaprint  # noqa: E402

SEED = 0                                   # RANSAC
INVIVO_UM_PER_PX = 672 / 512               # Somaprint_2D.m / Somaprint_3D.m demos (option.pixelsize) and file names (1d31)
EXVIVO_UM_PER_PX_META = 1 / 1.408001       # #2 ex vivo TIFF XResolution (px/µm)
SCALES_UM_PER_PX = np.round(np.arange(0.55, 0.905, 0.01), 3)   # +-25% around the metadata value
ROTATIONS_DEG = np.arange(-10, 10.5, 1.0)
N_REFINE = 3
INLIER_UM = 5.0                            # RANSAC inlier threshold
GATE_WITHIN_UM = 5.0
GATE_MIN_FRAC = 0.5                        # >= 50% of in vivo cells with an ex vivo centroid within 5 µm after refinement
GATE_MAX_SCALE_CHANGE = 0.2                # refined scale within 20% of the coarse one
TILE_UM = 100.0                            # local affine tiles
MIN_PAIRS_PER_TILE = 6
ACF_BIN_UM = 20.0
PORT_CHECK_PUBLISHED = 621                 # Wang et al. 2026, Fig. 2: 621 of 704 in vivo cells matched
PORT_CHECK_TOL = 0.10
# Step 6: simulated counterpart of #2, densities fitted to it: 1559 in vivo and 1739 ex vivo cells/mm^2, so a
# density ratio of 1.12 (the raw count ratio 1.39 includes the larger ex vivo field). In vivo detection = 1: the real
# ROIs are proofread. The 13 um section covers most of the +-7.5 um in vivo band, as nearly all real in vivo cells
# have a partner (89% confident).
SIM_OVERRIDES = dict(FOV_UM=672.0, PLANE_DETECT_HALFWIDTH_UM=7.5, INVIVO_DETECTION_PROB=1.0,
                     GCAMP_FRACTION_OF_NEURONS=0.75, SECTION_THICKNESS_UM=13.0)
SIM_DEFORM_RMS_UM = [0.0, 1.0, 1.5, 2.0, 2.5, 3.5, 5.0]
SIM_SEEDS = list(range(5))
N_WORKERS = 35

DATA = REPO / 'local_data' / 'ext' / 'Soma-print_v1.34' / 'Example_data'
D2 = DATA / '2_M1_2P_WangEtAl_Fig2'
D2_INVIVO_IMG = D2 / 'invivo_S1H1AVG_160um-zoom2-biColor_00001_flippixellength_1d31.tif'
D2_INVIVO_ROI = D2 / 'invivo_all_RoiSet704.zip'
D2_EXVIVO_IMG = D2 / 'exvivoS1H1_z160_confocal_maxzproj3.tif'
D2_EXVIVO_ROI = D2 / 'exvivo_all_RoiSet979.zip'
OUT_DIR = RES_DIR / '08.trufact_examples'
SUMMARY_CSV = OUT_DIR / 'summary.csv'
PAIRS_CSV = str(OUT_DIR / 'pairs_{}.csv')
SIM_CSV = OUT_DIR / 'sim_vs_real.csv'
CONFIG_JSON = OUT_DIR / 'config.json'
FIG_OUT = FIG_DIR / '08.trufact_examples'


def lstsq_affine(src, dst):
    t = AffineTransform()
    if not t.estimate(src, dst):
        raise RuntimeError("Affine least-squares fit failed")
    return t


def nn_spacing(xy):
    d, _ = cKDTree(xy).query(xy, k=2)
    return float(np.median(d[:, 1]))


def residual_stats(prefix, r):
    m = np.linalg.norm(r, axis=1)
    return {f'{prefix}_n': len(m), f'{prefix}_rms_um': float(np.sqrt((m ** 2).mean())),
            f'{prefix}_median_um': float(np.median(m)), f'{prefix}_p95_um': float(np.percentile(m, 95))}


def local_residuals(xa, xb):
    """Residuals after an affine fitted per TILE_UM tile (tiles with >= MIN_PAIRS_PER_TILE pairs)."""
    key = np.floor(xa / TILE_UM).astype(int)
    out = []
    for k in np.unique(key, axis=0):
        sel = (key == k).all(1)
        if sel.sum() >= MIN_PAIRS_PER_TILE:
            t = lstsq_affine(xb[sel], xa[sel])
            out.append(xa[sel] - t(xb[sel]))
    return np.concatenate(out)


def acf_half_um(xa, r):
    """Distance at which the residual-vector correlation <r_i . r_j> / <|r|^2> first falls below 0.5."""
    i, j = np.triu_indices(len(xa), 1)
    d = np.linalg.norm(xa[i] - xa[j], axis=1)
    dot = (r[i] * r[j]).sum(1) / (r ** 2).sum(1).mean()
    bins = np.arange(0, d.max() + ACF_BIN_UM, ACF_BIN_UM)
    idx = np.digitize(d, bins) - 1
    acf = np.array([dot[idx == b].mean() if (idx == b).any() else np.nan for b in range(len(bins) - 1)])
    below = np.flatnonzero(acf < 0.5)
    return (float(bins[below[0]] + ACF_BIN_UM / 2) if len(below) else np.nan), bins[:-1] + ACF_BIN_UM / 2, acf


def align(name, xa_um, xb_px, fov_span_px):
    tc, table = coarse_search(xa_um, xb_px, SCALES_UM_PER_PX, ROTATIONS_DEG)
    tf, sp = refine(xa_um, xb_px, tc, INVIVO_UM_PER_PX, fov_span_px, N_REFINE, INLIER_UM, SEED)
    frac_c, frac_f = frac_within(xa_um, tc(xb_px), GATE_WITHIN_UM), frac_within(xa_um, tf(xb_px), GATE_WITHIN_UM)
    sc, sf = np.sqrt(abs(np.linalg.det(tc.params[:2, :2]))), np.sqrt(abs(np.linalg.det(tf.params[:2, :2])))
    print(f"[{name}] coarse: scale {sc:.3f} um/px, rot {np.rad2deg(tc.rotation):.1f} deg, within {GATE_WITHIN_UM:g} um "
          f"{frac_c:.2f} | refined: scale {sf:.3f}, within {frac_f:.2f}, confident {int(sp['confident'].sum())}",
          flush=True)
    if frac_f < GATE_MIN_FRAC or abs(sf / sc - 1) > GATE_MAX_SCALE_CHANGE:
        raise RuntimeError(f"[{name}] pre-alignment gate failed: {frac_f:.2f} of in vivo cells within "
                           f"{GATE_WITHIN_UM} um (need >= {GATE_MIN_FRAC}), scale change {sf / sc - 1:+.2f} "
                           f"(max {GATE_MAX_SCALE_CHANGE}). Hand-picked point pairs needed.")
    edge_s = SCALES_UM_PER_PX[[0, -1]]
    if np.isclose(table[np.argmax(table[:, 2]), 0], edge_s).any():
        raise RuntimeError(f"[{name}] coarse scale at the edge of the search grid {edge_s}: widen SCALES_UM_PER_PX")
    return tc, tf, sp, dict(coarse_frac_within=frac_c, refined_frac_within=frac_f, coarse_scale=sc,
                            **{f'affine_{k}': v for k, v in describe(tf).items()})


def deformation(name, xa_um, xb_um, sp):
    """Residual statistics from confident pairs (and all best picks) under the least-squares affine of confident pairs."""
    conf = np.flatnonzero(sp['confident'])
    best = np.flatnonzero(sp['partner'] >= 0)
    t = lstsq_affine(xb_um[sp['partner'][conf]], xa_um[conf])
    r_conf = xa_um[conf] - t(xb_um[sp['partner'][conf]])
    r_best = xa_um[best] - t(xb_um[sp['partner'][best]])
    r_loc = local_residuals(xa_um[conf], xb_um[sp['partner'][conf]])
    half, centers, acf = acf_half_um(xa_um[conf], r_conf)
    stats = dict(**residual_stats('global_conf', r_conf), **residual_stats('global_allbest', r_best),
                 **residual_stats('local_conf', r_loc), acf_half_um=half, acf_first_bin=float(acf[0]),
                 conf_best_median=float(np.median(sp['best'][conf])),
                 conf_second_median=float(np.nanmedian(sp['second'][conf])),
                 frac_no_confident=float(1 - len(conf) / len(xa_um)))
    print(f"[{name}] residual after global affine (confident): RMS {stats['global_conf_rms_um']:.2f}, median "
          f"{stats['global_conf_median_um']:.2f}, p95 {stats['global_conf_p95_um']:.2f} um; local (tiles): RMS "
          f"{stats['local_conf_rms_um']:.2f} um; ACF half {half} um", flush=True)
    return stats, t, r_conf, (centers, acf)


def counts(xa_um, xb_um, fov_area_a_um2, fov_area_b_um2):
    return dict(n_invivo=len(xa_um), n_exvivo=len(xb_um), invivo_per_mm2=len(xa_um) / fov_area_a_um2 * 1e6,
                exvivo_per_mm2=len(xb_um) / fov_area_b_um2 * 1e6, count_ratio=len(xb_um) / len(xa_um),
                invivo_nn_um=nn_spacing(xa_um), exvivo_nn_um=nn_spacing(xb_um))


def pairs_table(xa_um, xb_um, sp, t):
    p = sp['partner']
    res = np.full((len(xa_um), 2), np.nan)
    ok = p >= 0
    res[ok] = xa_um[ok] - t(xb_um[p[ok]])
    return pd.DataFrame(dict(invivo_id=np.arange(len(xa_um)), x_um=xa_um[:, 0], y_um=xa_um[:, 1], partner=p,
                             best=sp['best'], second=sp['second'], lr=sp['lr'], confident=sp['confident'],
                             res_x_um=res[:, 0], res_y_um=res[:, 1]))


def figure(name, img_a, xa_um, xb_coarse, xb_um, sp, r_conf, acf):
    fig, ax = plt.subplots(1, 4, figsize=(22, 5.5))
    ext = [0, img_a.shape[1] * INVIVO_UM_PER_PX, img_a.shape[0] * INVIVO_UM_PER_PX, 0]
    lo, hi = np.percentile(img_a, [1, 99.5])
    for a, xb, title in [(ax[0], xb_coarse, 'coarse'), (ax[1], xb_um, 'refined')]:
        a.imshow(img_a, cmap='gray', extent=ext, vmin=lo, vmax=hi)
        a.scatter(*xb.T, s=6, c='magenta', label='ex vivo')
        a.scatter(*xa_um.T, s=6, facecolors='none', edgecolors='lime', label='in vivo')
        a.set_title(f'{name}: {title} alignment'); a.legend(loc='lower right', fontsize=8)
    conf = np.flatnonzero(sp['confident'])
    q = ax[2].quiver(*xa_um[conf].T, *r_conf.T, np.linalg.norm(r_conf, axis=1), angles='xy', scale_units='xy',
                     scale=0.1, cmap='viridis')
    ax[2].invert_yaxis(); ax[2].set_aspect('equal'); fig.colorbar(q, ax=ax[2], label='|residual| (µm)')
    ax[2].set_title('residual after global affine (arrows x10)')
    ax[3].plot(*acf, 'o-'); ax[3].axhline(0.5, c='gray', ls='--'); ax[3].set_xlabel('distance (µm)')
    ax[3].set_ylabel('residual correlation'); ax[3].set_title('residual autocorrelation')
    fig.tight_layout()
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT / f'{name}.png', dpi=110)
    plt.close(fig)


def dataset_2():
    d = load_pair(D2_INVIVO_IMG, D2_INVIVO_ROI, D2_EXVIVO_IMG, D2_EXVIVO_ROI)
    if (len(d['xy_a']), len(d['xy_b'])) != (704, 979):
        raise ValueError(f"#2 ROI counts {len(d['xy_a'])}, {len(d['xy_b'])} differ from file names (704, 979)")
    xa = d['xy_a'] * INVIVO_UM_PER_PX
    tc, tf, sp, al = align('d2', xa, d['xy_b'], d['img_a'].shape[1])
    xb = tf(d['xy_b'])
    stats, t, r_conf, acf = deformation('d2', xa, xb, sp)
    area_b = d['img_b'].size * np.linalg.det(tf.params[:2, :2])
    n_conf = int(sp['confident'].sum())
    port = dict(port_check_published=PORT_CHECK_PUBLISHED, port_check_ours=n_conf,
                port_check_pass=abs(n_conf / PORT_CHECK_PUBLISHED - 1) <= PORT_CHECK_TOL)
    print(f"[d2] port check: {n_conf} confident vs published {PORT_CHECK_PUBLISHED} -> "
          f"{'PASS' if port['port_check_pass'] else 'FAIL'}", flush=True)
    pairs_table(xa, xb, sp, t).to_csv(PAIRS_CSV.format('d2'), index=False)
    figure('d2', d['img_a'], xa, tc(d['xy_b']), xb, sp, r_conf, acf)
    return dict(dataset='d2', **counts(xa, xb, d['img_a'].size * INVIVO_UM_PER_PX ** 2, area_b), **al, **port,
                n_confident=n_conf, n_best=int((sp['partner'] >= 0).sum()), **stats)


def sim_task(task):
    """One simulated #2 counterpart (true transform given): Soma-print, then the same statistics as the real data."""
    import warnings
    warnings.filterwarnings('ignore')
    cfg, a, b, a_uv, b_uv, st = _setup(dict(SIM_OVERRIDES, SMOOTH_DEFORM_RMS_UM=task['deform']), task['seed'], 'none')
    lo = a_uv.min(0)   # in vivo frame starts at 0, as image pixels do
    a_uv, b_uv = a_uv - lo, b_uv - lo
    sp = run_somaprint(a_uv, b_uv, INVIVO_UM_PER_PX, int(round(cfg['FOV_UM'] / INVIVO_UM_PER_PX)))
    stats, *_ = deformation(f"sim d={task['deform']} s={task['seed']}", a_uv, b_uv, sp)
    c = np.flatnonzero(sp['confident'])
    ok = correctness(c, sp['partner'][c], a.cell_id.values, b.cell_id.values)
    area = cfg['FOV_UM'] ** 2
    return [dict(deform_rms_um=task['deform'], seed=task['seed'], true_deform_rms_um=st['deform_rms_um'],
                 **counts(a_uv, b_uv, area, area), density_ratio=len(b_uv) / len(a_uv), n_confident=len(c), frac_confident=len(c) / len(a_uv),
                 precision_confident=float(ok.mean()), **stats)], pd.DataFrame()


def simulate(real):
    tasks = [dict(deform=d, seed=s) for d in SIM_DEFORM_RMS_UM for s in SIM_SEEDS]
    df, _ = run_tasks(sim_task, tasks, N_WORKERS)
    cols = ['invivo_per_mm2', 'exvivo_per_mm2', 'density_ratio', 'frac_confident', 'precision_confident',
            'global_conf_rms_um', 'local_conf_rms_um', 'acf_first_bin', 'conf_best_median', 'conf_second_median']
    df.to_csv(SIM_CSV.with_name('sim_runs.csv'), index=False)
    agg = df.groupby('deform_rms_um')[cols].mean().reset_index()
    real_row = dict(deform_rms_um='real d2', **{c: real.get(c, np.nan) for c in cols})
    real_row['frac_confident'] = real['n_confident'] / real['n_invivo']
    real_row['density_ratio'] = real['exvivo_per_mm2'] / real['invivo_per_mm2']
    out = pd.concat([agg, pd.DataFrame([real_row])], ignore_index=True)
    out.to_csv(SIM_CSV, index=False)
    print(out.round(3).to_string(), flush=True)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    write_json(dict(seed=SEED, invivo_um_per_px=INVIVO_UM_PER_PX, exvivo_um_per_px_meta=EXVIVO_UM_PER_PX_META,
                    scales=SCALES_UM_PER_PX, rotations=ROTATIONS_DEG, n_refine=N_REFINE, inlier_um=INLIER_UM,
                    gate=[GATE_WITHIN_UM, GATE_MIN_FRAC, GATE_MAX_SCALE_CHANGE], tile_um=TILE_UM,
                    sim_overrides=SIM_OVERRIDES, sim_deform_rms_um=SIM_DEFORM_RMS_UM, sim_seeds=SIM_SEEDS,
                    somaprint_repo_commit='f7c491b',
                    easipass_commit='9223ee8'), CONFIG_JSON)
    rows = [dataset_2()]
    pd.DataFrame(rows).to_csv(SUMMARY_CSV, index=False)
    simulate(rows[0])
    print(pd.DataFrame(rows).T.to_string(), flush=True)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == '__main__':
    main()
