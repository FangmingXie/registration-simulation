"""Write a simulated dataset as an EASI-PASS run directory (images, masks, landmarks, manifest).

EASI-PASS registers a 2D "2P plane" into a 3D "HCR volume". Three role assignments (plan/oldplan/03.full_easipass_plan.md, Part B):
  slab        : in vivo functional plane -> ex vivo thick slab
  thin_native : in vivo functional plane -> ex vivo thin section rendered as a shallow volume
  thin_swap   : ex vivo thin section (2D) -> in vivo structural stack

Frames and conventions (verified against EASI-PASS commit 9223ee8):
  * 2P image: 2D float32, index (row, col) = (y, x) in pixels; landmark 2P coordinates are (x, y) pixels.
    `rotation_2p_to_HCR` is set to the identity, so the "rotated" image EASI-PASS makes equals ours.
  * HCR volume: (Z, C, Y, X) with ImageJ micron calibration; landmark HCR coordinates are microns from voxel 0,
    i.e. index * voxel size (`registrations_utils.add_px_columns`).
  * Masks: uint16 labels on the same grid (2D for the plane, (Z, Y, X) for the volume).
Every rendered label maps back to a `cell_id` through `labels.csv`; methods never see it.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from .render import label_centroids, render_intensity, render_labels_2d, render_labels_3d
from .somaprint_adapter import likelihood_ratio

EASIPASS_ROOT = Path(__file__).resolve().parents[2] / 'local_data' / 'ext' / 'easi-pass'
METHODS = ('iou', 'somaprint_confident', 'somaprint_all')

ROLES = ('slab', 'thin_native', 'thin_swap')
SAMPLE = 'sim'
HCR_ROUND = '01'
MAX_UINT16_LABELS = 65535

# Writer defaults. Voxel sizes in the units of the image they describe (expanded microns for the slab).
WRITER_DEFAULTS = dict(
    TWOP_PIXEL_UM=1.5,             # EASI-PASS 2P: 0.8 x 1.2 mm on 512 x 796 px (Methods) -> ~1.5 um/px
    SECTION_PIXEL_UM=1.136,        # thin_swap: section image used as the "2P plane"; demo HCR xy pixel size
    VOLUME_VOXEL_UM={              # (x, y, z)
        'slab': (1.136, 1.136, 7.5),          # EASI-PASS JS078 demo volume calibration
        'thin_native': (1.136, 1.136, 2.0),   # GUESS: confocal z-step for a 10-20 um section
        'thin_swap': (1.0, 1.0, 2.0),         # GUESS: in vivo structural stack; coppaFISH 3D used 3 um steps
    },
    STACK_HALF_DEPTH_UM=60.0,      # thin_swap: stack covers plane depth +- this (GUESS)
    VOLUME_MASKS='gcamp_call',     # 'gcamp_call' (ex vivo readout) or 'dapi' (no readout, every nucleus)
    N_LANDMARKS=18,                # EASI-PASS demo used 18; docs recommend 15-25
    CLICK_SD_LATERAL_UM=2.0,       # GUESS: BigWarp click error per image, lateral
    CLICK_SD_AXIAL_UM=3.0,         # GUESS: click error along z in the volume
)


def writer_config(**overrides) -> dict:
    unknown = set(overrides) - set(WRITER_DEFAULTS)
    if unknown:
        raise KeyError(f"Unknown writer keys: {sorted(unknown)}")
    return {**WRITER_DEFAULTS, **overrides}


# ---------------------------------------------------------------------------------------------------------------
# Geometry of each role: points (cell_id + coordinates) for the plane and the volume, and landmark candidates.
# Plane points are in plane pixels (x_px, y_px) with a radius in px; volume points in volume microns
# (x_um, y_um, z_um from voxel 0) with a radius in um.
# ---------------------------------------------------------------------------------------------------------------

def _exvivo_extent(cfg, pose):
    """Half-width (lateral) and thickness of the ex vivo volume, in ex vivo (scaled) microns."""
    half = (cfg['FOV_UM'] / 2 + cfg['MARGIN_UM'] / 2) * float(np.max(pose['scale']))
    thick = cfg['SECTION_THICKNESS_UM'] * float(pose['scale'][2])
    return half, thick


def _exvivo_to_volume_um(u, v, w, half, thick):
    return np.column_stack([np.asarray(u) + half, np.asarray(v) + half, np.asarray(w) + thick / 2])


def _invivo_plane_points(ds, cfg, wcfg):
    """GCaMP cells detected in functional plane 0; disk radius = soma cross-section at the plane."""
    px = wcfg['TWOP_PIXEL_UM']
    cells = ds['cells'].set_index('cell_id')
    a = ds['invivo_planes'][ds['invivo_planes'].plane == 0]
    soma = cells.loc[a.cell_id]
    dz = soma.soma_z.values - cfg['PLANE_DEPTHS_UM'][0]
    r_soma = soma.radius_um.values * cfg['SOMA_RADIUS_FACTOR']
    r = np.sqrt(np.clip(r_soma ** 2 - dz ** 2, 1.0, None))
    h = cfg['FOV_UM'] / 2
    return pd.DataFrame(dict(cell_id=a.cell_id.values, x_px=(a.x.values + h) / px, y_px=(a.y.values + h) / px,
                             r_px=r / px))


def _exvivo_volume_points(ds, cfg, wcfg, pose):
    ex = ds['exvivo']
    if wcfg['VOLUME_MASKS'] == 'gcamp_call':
        ex = ex[ex.gcamp_call]
    elif wcfg['VOLUME_MASKS'] != 'dapi':
        raise ValueError(f"VOLUME_MASKS must be 'gcamp_call' or 'dapi', got {wcfg['VOLUME_MASKS']!r}")
    half, thick = _exvivo_extent(cfg, pose)
    xyz = _exvivo_to_volume_um(ex.u, ex.v, ex.w, half, thick)
    radius = ds['cells'].set_index('cell_id').loc[ex.cell_id, 'radius_um'].values
    # cytoplasmic GCaMP / cytoDAPI-like masks: soma-sized, scaled with the tissue
    r = radius * cfg['SOMA_RADIUS_FACTOR'] * float(np.mean(pose['scale']))
    return pd.DataFrame(dict(cell_id=ex.cell_id.values, x_um=xyz[:, 0], y_um=xyz[:, 1], z_um=xyz[:, 2], r_um=r))


def _section_plane_points(ds, cfg, wcfg, pose):
    """thin_swap: GCaMP-called section cells as a 2D image (whole thickness projected)."""
    px = wcfg['SECTION_PIXEL_UM']
    ex = ds['exvivo'][ds['exvivo'].gcamp_call]
    half, _ = _exvivo_extent(cfg, pose)
    radius = ds['cells'].set_index('cell_id').loc[ex.cell_id, 'radius_um'].values
    r = radius * cfg['SOMA_RADIUS_FACTOR'] * float(np.mean(pose['scale']))
    return pd.DataFrame(dict(cell_id=ex.cell_id.values, x_px=(ex.u.values + half) / px,
                             y_px=(ex.v.values + half) / px, r_px=r / px))


def _stack_volume_points(ds, cfg, wcfg):
    """thin_swap: in vivo structural-stack GCaMP cells within the stack depth window."""
    st = ds['invivo_stack']
    z0 = cfg['PLANE_DEPTHS_UM'][0] - wcfg['STACK_HALF_DEPTH_UM']
    st = st[(st.z >= z0) & (st.z < z0 + 2 * wcfg['STACK_HALF_DEPTH_UM'])]
    radius = ds['cells'].set_index('cell_id').loc[st.cell_id, 'radius_um'].values
    h = cfg['FOV_UM'] / 2
    return pd.DataFrame(dict(cell_id=st.cell_id.values, x_um=st.x.values + h, y_um=st.y.values + h,
                             z_um=st.z.values - z0, r_um=radius * cfg['SOMA_RADIUS_FACTOR']))


def _landmark_candidates(ds, cfg, wcfg, pose, role):
    """Reporter cells visible in both images, with their true observed positions (before click noise).

    Returns cell_id, plane (x_px, y_px) and volume (x_um, y_um, z_um).
    """
    ex = ds['exvivo'][ds['exvivo'].reporter_call]
    half, thick = _exvivo_extent(cfg, pose)
    if role in ('slab', 'thin_native'):
        rep = ds['invivo_reporter'][ds['invivo_reporter'].plane == 0]
        m = rep.merge(ex, on='cell_id', suffixes=('_iv', '_ex'))
        h, px = cfg['FOV_UM'] / 2, wcfg['TWOP_PIXEL_UM']
        vol = _exvivo_to_volume_um(m.u, m.v, m.w, half, thick)
        return pd.DataFrame(dict(cell_id=m.cell_id.values, x_px=(m.x.values + h) / px, y_px=(m.y.values + h) / px,
                                 x_um=vol[:, 0], y_um=vol[:, 1], z_um=vol[:, 2]))
    # thin_swap: section reporter cells; in vivo position from the red structural stack (truth + stack noise is
    # not simulated for the reporter channel, so the true soma position is used; click noise is added later)
    cells = ds['cells'].set_index('cell_id').loc[ex.cell_id]
    z0 = cfg['PLANE_DEPTHS_UM'][0] - wcfg['STACK_HALF_DEPTH_UM']
    h, px = cfg['FOV_UM'] / 2, wcfg['SECTION_PIXEL_UM']
    keep = ((cells.soma_x.abs() < h) & (cells.soma_y.abs() < h) & (cells.soma_z >= z0)
            & (cells.soma_z < z0 + 2 * wcfg['STACK_HALF_DEPTH_UM'])).values
    ex, cells = ex[keep], cells[keep]
    return pd.DataFrame(dict(cell_id=ex.cell_id.values, x_px=(ex.u.values + half) / px,
                             y_px=(ex.v.values + half) / px, x_um=cells.soma_x.values + h,
                             y_um=cells.soma_y.values + h, z_um=cells.soma_z.values - z0))


def _plane_truth_in_volume(ds, cfg, wcfg, pose, role, plane):
    """True position of each plane cell in the volume frame (um); NaN if the cell is not in the other tissue."""
    if role == 'thin_swap':
        c = ds['cells'].set_index('cell_id').loc[plane.cell_id]
        z0 = cfg['PLANE_DEPTHS_UM'][0] - wcfg['STACK_HALF_DEPTH_UM']
        h = cfg['FOV_UM'] / 2
        return np.column_stack([c.soma_x.values + h, c.soma_y.values + h, c.soma_z.values - z0])
    ex = ds['exvivo'].set_index('cell_id').reindex(plane.cell_id)
    half, thick = _exvivo_extent(cfg, pose)
    return _exvivo_to_volume_um(ex.u, ex.v, ex.w, half, thick)


def _farthest_point_sample(xy, n, rng):
    if len(xy) < n:
        raise ValueError(f"Only {len(xy)} landmark candidates (reporter cells in both images); {n} requested")
    chosen = [int(rng.integers(len(xy)))]
    d = np.linalg.norm(xy - xy[chosen[0]], axis=1)
    for _ in range(n - 1):
        k = int(np.argmax(d))
        chosen.append(k)
        d = np.minimum(d, np.linalg.norm(xy - xy[k], axis=1))
    return np.array(chosen)


def make_landmarks(cand, wcfg, plane_px_um, rng) -> pd.DataFrame:
    """N candidates spread by farthest-point sampling, plus Gaussian click noise on both images."""
    sel = cand.iloc[_farthest_point_sample(cand[['x_px', 'y_px']].values, wcfg['N_LANDMARKS'], rng)].copy()
    n = len(sel)
    sl, sa = wcfg['CLICK_SD_LATERAL_UM'], wcfg['CLICK_SD_AXIAL_UM']
    sel['x_px'] += rng.normal(0, sl / plane_px_um, n)
    sel['y_px'] += rng.normal(0, sl / plane_px_um, n)
    sel['x_um'] += rng.normal(0, sl, n)
    sel['y_um'] += rng.normal(0, sl, n)
    sel['z_um'] += rng.normal(0, sa, n)
    return sel.reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------------
# Rendering and writing
# ---------------------------------------------------------------------------------------------------------------

def _volume_shape(role, cfg, wcfg, pose):
    vx, vy, vz = wcfg['VOLUME_VOXEL_UM'][role]
    if role == 'thin_swap':
        side, depth = cfg['FOV_UM'], 2 * wcfg['STACK_HALF_DEPTH_UM']
    else:
        half, depth = _exvivo_extent(cfg, pose)
        side = 2 * half
    return (int(np.ceil(depth / vz)), int(np.ceil(side / vy)), int(np.ceil(side / vx)))


def _plane_shape(role, cfg, wcfg, pose):
    if role == 'thin_swap':
        half, _ = _exvivo_extent(cfg, pose)
        n = int(np.ceil(2 * half / wcfg['SECTION_PIXEL_UM']))
    else:
        n = int(np.ceil(cfg['FOV_UM'] / wcfg['TWOP_PIXEL_UM']))
    return (n, n)


def build_role(ds, role, wcfg) -> dict:
    """Point tables, image shapes and pixel sizes for one role (no rendering)."""
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}, got {role!r}")
    cfg = ds['meta']['config']
    pose = {k: np.asarray(v) for k, v in ds['meta']['pose'].items()}
    if role == 'slab' and cfg['SECTION_THICKNESS_UM'] < 50:
        raise ValueError(f"role 'slab' needs a thick section, got {cfg['SECTION_THICKNESS_UM']} um")
    if role != 'slab' and cfg['SECTION_THICKNESS_UM'] >= 50:
        raise ValueError(f"role {role!r} needs a thin section, got {cfg['SECTION_THICKNESS_UM']} um")
    if role == 'thin_swap':
        plane = _section_plane_points(ds, cfg, wcfg, pose)
        volume = _stack_volume_points(ds, cfg, wcfg)
        plane_px = wcfg['SECTION_PIXEL_UM']
    else:
        plane = _invivo_plane_points(ds, cfg, wcfg)
        volume = _exvivo_volume_points(ds, cfg, wcfg, pose)
        plane_px = wcfg['TWOP_PIXEL_UM']
    plane[['true_x_um', 'true_y_um', 'true_z_um']] = _plane_truth_in_volume(ds, cfg, wcfg, pose, role, plane)
    return dict(role=role, plane=plane, volume=volume, plane_px_um=plane_px,
                voxel_um=tuple(wcfg['VOLUME_VOXEL_UM'][role]),
                plane_shape=_plane_shape(role, cfg, wcfg, pose), volume_shape=_volume_shape(role, cfg, wcfg, pose),
                candidates=_landmark_candidates(ds, cfg, wcfg, pose, role))


def _drop_empty(labels, table):
    """Remove labels with no pixels (outside the image, or fully covered by later cells) and renumber 1..n, so
    label k+1 is row k of the returned table. EASI-PASS aborts on a mask with zero pixels."""
    counts = np.bincount(labels.ravel(), minlength=len(table) + 1)[1:]
    keep = counts > 0
    remap = np.zeros(len(table) + 1, np.uint32)
    remap[1:][keep] = np.arange(1, keep.sum() + 1)
    return remap[labels].astype(np.uint16), table[keep].reset_index(drop=True)


def render_role(b) -> dict:
    """Label images and the matching point tables. Label k+1 = row k; cells with no rendered pixels are dropped."""
    p, v = b['plane'], b['volume']
    if len(p) > MAX_UINT16_LABELS or len(v) > MAX_UINT16_LABELS:
        raise ValueError(f"EASI-PASS stores masks as uint16: {len(p)} plane / {len(v)} volume cells exceed "
                         f"{MAX_UINT16_LABELS}")
    plane_lab = render_labels_2d(np.column_stack([p.y_px, p.x_px]), p.r_px.values, b['plane_shape'])
    vx, vy, vz = b['voxel_um']
    cen = np.column_stack([v.z_um / vz, v.y_um / vy, v.x_um / vx])
    rad = np.column_stack([v.r_um / vz, v.r_um / vy, v.r_um / vx])
    vol_lab = render_labels_3d(cen, rad, b['volume_shape'])
    plane_lab, p = _drop_empty(plane_lab, p)
    vol_lab, v = _drop_empty(vol_lab, v)
    return dict(plane_labels=plane_lab, volume_labels=vol_lab, plane=p, volume=v)


def _write_hcr_tiff(path, vol_zyx, voxel_um):
    """(Z, C, Y, X) with C = 2: channel 0 the cell image, channel 1 empty. EASI-PASS reads with tifffile.imread,
    which squeezes a single channel to 3D, and then rejects the volume; the empty channel keeps it 4D."""
    vx, vy, vz = voxel_um
    zcyx = np.stack([vol_zyx, np.zeros_like(vol_zyx)], axis=1).astype(np.float32)
    tifffile.imwrite(path, zcyx, imagej=True, resolution=(1 / vx, 1 / vy),
                     metadata=dict(axes='ZCYX', unit='micron', spacing=vz))


def make_manifest(run_dir, registration_overrides=None) -> dict:
    return dict(
        data=dict(
            base_path=str(Path(run_dir).resolve()), mouse_name=SAMPLE,
            two_photon_imaging=dict(sessions=[dict(date='sim', input_format='tiff', functional_planes=['0'])]),
            HCR_confocal_imaging=dict(rounds=[dict(round=HCR_ROUND, channels=['CYTO', 'EMPTY'])],
                                      reference_round=HCR_ROUND),
        ),
        params=dict(
            automation=dict(twop_to_hcr='auto'),
            rotation_2p_to_HCR=dict(rotation=0, fliplr=False, flipud=False),
            # Cellpose blocks are required by the manifest check; masks are supplied, so Cellpose never runs.
            HCR_cellpose=dict(model_path='cpsam', diameter=23, gpu=False, flow_threshold=0.6, cellprob_threshold=-1,
                              cellpose_channel=0),
            **{'2p_cellpose': dict(model_path='cpsam', diameter=8, gpu=False, flow_threshold=0.6,
                                   cellprob_threshold=0, cellpose_channel=0)},
            twop_to_hcr_registration=dict(erosion=0, erosion_hcr=0, **(registration_overrides or {})),
            somaprint=dict(enabled=True),
            intensity_extraction=dict(neuropil_radius=50, neuropil_boundary=1, neuropil_pooling=['mean']),
        ),
    )


def run_paths(run_dir) -> dict:
    root = Path(run_dir) / SAMPLE
    out = root / 'OUTPUT'
    return dict(
        manifest=Path(run_dir) / 'manifest.hjson',
        twop_image=root / '2P' / 'plane_0.tiff',
        hcr_image=root / 'HCR' / f'{SAMPLE}_HCR{HCR_ROUND}.tiff',
        twop_masks=out / '2P' / 'cellpose' / 'lowres_meanImg_C0_plane0_masks.tiff',
        hcr_masks=out / 'HCR' / 'cellpose' / f'HCR{HCR_ROUND}_masks.tiff',
        landmarks=out / '2P' / 'registered' / f'plane0_to_HCR{int(HCR_ROUND)}_landmarks.csv',
        labels=Path(run_dir) / 'labels.csv',
        landmarks_truth=Path(run_dir) / 'landmarks_truth.csv',
        log=Path(run_dir) / 'easipass.log',
        run_meta=Path(run_dir) / 'run_meta.json',
        aligned_csv=out / 'MERGED' / 'aligned_masks' / f'twop_plane0_to_HCR{HCR_ROUND}.csv',
        aligned_3d=out / '2P' / 'registered' / 'twop_plane0_aligned_3d.tiff',
        registration_npz=out / '2P' / 'registered' / 'twop_plane0_registration_params.npz',
    )


def write_run(ds, role, run_dir, wcfg, seed, registration_overrides=None) -> dict:
    """Render and write everything EASI-PASS needs into a fresh run_dir. Returns the built role (with images)."""
    run_dir = Path(run_dir)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise FileExistsError(f"Run directory is not empty: {run_dir}")
    paths = run_paths(run_dir)
    for k in ('twop_image', 'hcr_image', 'twop_masks', 'hcr_masks', 'landmarks'):
        paths[k].parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    b = build_role(ds, role, wcfg)
    b.update(render_role(b))
    tifffile.imwrite(paths['twop_image'], render_intensity(b['plane_labels'], rng))
    tifffile.imwrite(paths['twop_masks'], b['plane_labels'])
    _write_hcr_tiff(paths['hcr_image'], render_intensity(b['volume_labels'], rng), b['voxel_um'])
    tifffile.imwrite(paths['hcr_masks'], b['volume_labels'])

    lm = make_landmarks(b['candidates'], wcfg, b['plane_px_um'], rng)
    b['landmarks'] = lm
    lm.to_csv(paths['landmarks_truth'], index=False)
    bigwarp = pd.DataFrame({0: [f'Pt-{k}' for k in range(len(lm))], 1: 'true', 2: lm.x_px, 3: lm.y_px, 4: 0.0,
                            5: lm.x_um, 6: lm.y_um, 7: lm.z_um})
    bigwarp.to_csv(paths['landmarks'], header=False, index=False)

    pl = b['plane']
    labels = pd.concat([pd.DataFrame(dict(image='plane', label=np.arange(1, len(pl) + 1), cell_id=pl.cell_id.values,
                                          true_x_um=pl.true_x_um.values, true_y_um=pl.true_y_um.values,
                                          true_z_um=pl.true_z_um.values)),
                        pd.DataFrame(dict(image='volume', label=np.arange(1, len(b['volume']) + 1),
                                          cell_id=b['volume'].cell_id.values))])
    labels.to_csv(paths['labels'], index=False)

    manifest = make_manifest(run_dir, registration_overrides)
    paths['manifest'].write_text(json.dumps(manifest, indent=2))
    run_meta = dict(role=role, seed=int(seed), writer=wcfg, plane_px_um=b['plane_px_um'], voxel_um=b['voxel_um'],
                    plane_shape=b['plane_shape'], volume_shape=b['volume_shape'],
                    n_plane_cells=len(b['plane']), n_volume_cells=len(b['volume']),
                    n_landmark_candidates=len(b['candidates']), registration_overrides=registration_overrides or {})
    paths['run_meta'].write_text(json.dumps(run_meta, indent=2))
    return b


# ---------------------------------------------------------------------------------------------------------------
# Running EASI-PASS and reading its output
# ---------------------------------------------------------------------------------------------------------------

def run_easipass(run_dir, timeout_s, n_threads=1):
    """Run master_pipeline.py on a written run directory; output goes to easipass.log.

    One prompt always fires (2P segmentation review) and needs a line on stdin; `yes n` answers it, and would also
    decline an overwrite prompt, which cannot fire in a fresh run directory.
    """
    paths = run_paths(run_dir)
    env = dict(os.environ, **{k: str(n_threads) for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS',
                                                           'OPENBLAS_NUM_THREADS')})
    cmd = f"yes n | '{sys.executable}' -u master_pipeline.py --manifest '{paths['manifest']}'"
    with open(paths['log'], 'w') as log:
        proc = subprocess.run(['bash', '-c', cmd], cwd=EASIPASS_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                              timeout=timeout_s)
    if proc.returncode != 0:
        raise RuntimeError(f"EASI-PASS failed (exit {proc.returncode}); see {paths['log']}")
    for k in ('aligned_csv', 'aligned_3d', 'registration_npz'):
        if not paths[k].exists():
            raise FileNotFoundError(f"EASI-PASS finished but {paths[k]} is missing; see {paths['log']}")


def read_run(run_dir):
    """Per plane cell: the IoU and Soma-print calls mapped to cell_ids, and the registration error.

    Returns (cells DataFrame, qc dict). The LR is recomputed from the CSV's best/second scores with the port's
    formula; the CSV does not hold every scored cell, so it can differ slightly from the port's own gate
    (`lr_flag_mismatch` counts the cells where it does). Calls use the port's own `somaprint_confident`.
    """
    from easipass import somaprint as sp

    paths = run_paths(run_dir)
    meta = json.loads(paths['run_meta'].read_text())
    labels = pd.read_csv(paths['labels'])
    plane = labels[labels.image == 'plane'].set_index('label')
    vol_ids = labels[labels.image == 'volume'].set_index('label').cell_id

    csv = pd.read_csv(paths['aligned_csv'])
    first = csv.groupby('mask1').first()
    best = csv[csv.is_best_match].set_index('mask1').mask2
    out = pd.DataFrame(index=plane.index)
    out['cell_id'] = plane.cell_id
    out['matchable'] = plane.cell_id.isin(vol_ids.values)
    out['iou_label'] = best.reindex(out.index)
    for c in ('somaprint_hcr_label', 'somaprint_best_score', 'somaprint_second_score', 'somaprint_confident'):
        out[c] = first[c].reindex(out.index)
    out['somaprint_confident'] = out.somaprint_confident.fillna(False).astype(bool)
    scored = out.somaprint_best_score.notna().values
    lr = np.full(len(out), np.nan)
    lr[scored] = likelihood_ratio(out.somaprint_best_score.values[scored], out.somaprint_second_score.values[scored],
                                  sp.DEFAULTS['min_cells_for_gmm'])
    out['lr'] = lr
    for m, col in (('iou', 'iou_label'), ('somaprint_all', 'somaprint_hcr_label')):
        lab = out[col]
        out[f'{m}_cell'] = vol_ids.reindex(lab.where(lab > 0)).values
        out[f'{m}_correct'] = out[f'{m}_cell'] == out.cell_id
    out['somaprint_confident_correct'] = out.somaprint_all_correct & out.somaprint_confident

    # registration error: centroid of each 2P label as placed in the volume vs its true position
    aligned = tifffile.imread(paths['aligned_3d'])
    vx, vy, vz = meta['voxel_um']
    cents = label_centroids(aligned)
    xyz = np.full((len(out), 3), np.nan)
    for k, lab in enumerate(out.index):
        if lab in cents:
            z, y, x = cents[lab]
            xyz[k] = (x * vx, y * vy, z * vz)
    true = plane[['true_x_um', 'true_y_um', 'true_z_um']].values
    out['reg_err_lateral_um'] = np.linalg.norm(xyz[:, :2] - true[:, :2], axis=1)
    out['reg_err_axial_um'] = xyz[:, 2] - true[:, 2]

    npz = np.load(paths['registration_npz'])
    qc = {k: float(npz[k]) for k in ('iou_baseline', 'iou_global', 'iou_affine_pass1', 'iou_local_final',
                                     'global_dx', 'global_dy', 'global_dz')}
    flag = (lr < sp.DEFAULTS['lr_threshold']) & out.somaprint_all_cell.notna().values
    qc['lr_flag_mismatch'] = int((flag != out.somaprint_confident.values).sum())
    qc['n_placed_in_volume'] = int(np.isfinite(xyz[:, 0]).sum())
    return out.reset_index(names='label'), qc


def score_run(cells, fov_area_mm2) -> list:
    """One row per method, with the Phase 0b metrics (see metrics.py for definitions)."""
    rows = []
    n_a, n_matchable = len(cells), int(cells.matchable.sum())
    for m in METHODS:
        if m == 'somaprint_confident':
            called = cells.somaprint_confident & cells.somaprint_all_cell.notna()
            correct = cells.somaprint_confident_correct
        else:
            called = cells[f'{m}_cell'].notna()
            correct = cells[f'{m}_correct']
        n_called, n_correct = int(called.sum()), int((called & correct).sum())
        rows.append(dict(method=m, n_a=n_a, n_matchable=n_matchable, n_called=n_called, n_correct=n_correct,
                         precision=n_correct / n_called if n_called else np.nan,
                         recall=n_correct / n_matchable if n_matchable else np.nan,
                         recall_all=n_correct / n_a if n_a else np.nan,
                         yield_per_mm2=n_correct / fov_area_mm2))
    return rows
