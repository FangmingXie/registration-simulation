"""Phase 1 step 1: the EASI-PASS writer (plan/oldplan/03.full_easipass_plan.md), checked without running EASI-PASS.

1. Rendered label centroids match the point tables (< 0.5 px) for isolated, unclipped cells.
2. With every noise source off, landmarks satisfy the true global transform to < 0.1 um.
3. EASI-PASS's own readers accept the files: manifest check, TIFF calibration, landmark loading, mask validation.
"""
import argparse

import numpy as np
import pytest
import tifffile
from scipy.spatial import cKDTree

from easipass import meta
from easipass.registrations_utils import load_landmarks, read_tiff_resolution
from easipass.segmentation import _validate_user_masks
from regsim.dataset import pose_from_meta, simulate_dataset
from regsim.easipass_io import ROLES, run_paths, write_run, writer_config
from regsim.geometry import invivo_to_exvivo_global
from regsim.params import NOISELESS, default_config
from regsim.render import label_centroids

SEED = 0
SMALL = dict(FOV_UM=200.0, MARGIN_UM=50.0, REPORTER_FRACTION_OF_NEURONS=0.5)
THICKNESS_UM = dict(slab=200.0, thin_native=15.0, thin_swap=15.0)
SCALE = dict(slab=1.7, thin_native=0.95, thin_swap=0.95)
N_LANDMARKS = 6


def make(role, tmp_path, noiseless):
    over = dict(SMALL, SECTION_THICKNESS_UM=THICKNESS_UM[role], EXVIVO_SCALE=SCALE[role])
    wover = dict(N_LANDMARKS=N_LANDMARKS)
    if noiseless:
        over.update(NOISELESS, SOMA_OFFSET_SD_UM=0.0, EXVIVO_ANISOTROPY=0.0)
        wover.update(CLICK_SD_LATERAL_UM=0.0, CLICK_SD_AXIAL_UM=0.0)
    ds = simulate_dataset(default_config(**over), SEED)
    run_dir = tmp_path / role
    b = write_run(ds, role, run_dir, writer_config(**wover), SEED)
    return ds, b, run_dir


def isolated(points, radii, shape):
    """Indices of points whose shape touches no other and lies inside the image (overlap/clipping move centroids)."""
    pairs = cKDTree(points).query_pairs(2 * radii.max(axis=None) + 1, output_type='ndarray')
    d = np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)
    rmax = radii.max(axis=1) if radii.ndim == 2 else radii
    touching = pairs[d <= rmax[pairs[:, 0]] + rmax[pairs[:, 1]] + 1]
    ok = np.ones(len(points), bool)
    ok[touching.ravel()] = False
    r = radii if radii.ndim == 2 else radii[:, None]
    ok &= ((points - r - 1 > 0) & (points + r + 1 < np.array(shape))).all(1)
    return np.flatnonzero(ok)


@pytest.mark.parametrize('role', ROLES)
def test_render_centroids(role, tmp_path):
    _, b, _ = make(role, tmp_path, noiseless=False)
    p = b['plane']
    pts = np.column_stack([p.y_px, p.x_px])
    cents = label_centroids(b['plane_labels'])
    idx = isolated(pts, p.r_px.values, b['plane_shape'])
    assert len(idx) >= 10
    assert max(np.linalg.norm(cents[k + 1] - pts[k]) for k in idx) < 0.5

    v = b['volume']
    vx, vy, vz = b['voxel_um']
    pts = np.column_stack([v.z_um / vz, v.y_um / vy, v.x_um / vx])
    rad = np.column_stack([v.r_um / vz, v.r_um / vy, v.r_um / vx])
    cents = label_centroids(b['volume_labels'])
    idx = isolated(pts, rad, b['volume_shape'])
    if role == 'thin_native':
        # every section cell is cut by a face, so none is unclipped in z; check lateral centroids only
        idx = isolated(pts[:, 1:], rad[:, 1:], b['volume_shape'][1:])
        cents = {k: c[1:] for k, c in cents.items()}
        pts = pts[:, 1:]
    assert len(idx) >= 10
    assert max(np.linalg.norm(cents[k + 1] - pts[k]) for k in idx if k + 1 in cents) < 0.5


@pytest.mark.parametrize('role', ROLES)
def test_landmarks_follow_true_transform(role, tmp_path):
    ds, b, _ = make(role, tmp_path, noiseless=True)
    cfg = ds['meta']['config']
    pose = pose_from_meta(ds['meta'])
    lm = b['landmarks']
    assert len(lm) == N_LANDMARKS
    cells = ds['cells'].set_index('cell_id').loc[lm.cell_id]
    h = cfg['FOV_UM'] / 2
    half = (cfg['FOV_UM'] / 2 + cfg['MARGIN_UM'] / 2) * pose['scale'].max()
    thick = cfg['SECTION_THICKNESS_UM'] * pose['scale'][2]
    px = b['plane_px_um']
    if role == 'thin_swap':
        # plane = section (u, v); volume = in vivo stack (x, y, z from z0)
        z0 = cfg['PLANE_DEPTHS_UM'][0] - writer_config()['STACK_HALF_DEPTH_UM']
        xyz = np.column_stack([lm.x_um - h, lm.y_um - h, lm.z_um + z0])
        uvw = invivo_to_exvivo_global(xyz, pose)
        err = np.abs(uvw[:, :2] - np.column_stack([lm.x_px * px - half, lm.y_px * px - half])).max()
    else:
        # plane = in vivo (x, y); volume = ex vivo (u, v, w) shifted to voxel 0. True z comes from the cell.
        xyz = np.column_stack([lm.x_px * px - h, lm.y_px * px - h, cells.z.values])
        uvw = invivo_to_exvivo_global(xyz, pose)
        err = np.abs(uvw + [half, half, thick / 2] - lm[['x_um', 'y_um', 'z_um']].values).max()
    assert err < 0.1


@pytest.mark.parametrize('role', ROLES)
def test_easipass_accepts_files(role, tmp_path):
    _, b, run_dir = make(role, tmp_path, noiseless=False)
    paths = run_paths(run_dir)
    manifest = meta.parse_json(paths['manifest'])
    args = argparse.Namespace(only_hcr=False, tiff_only=False, auto_hcr_registration=False, check_alignment=False)
    meta.verify_manifest(manifest, args)

    res = read_tiff_resolution(paths['hcr_image'])
    assert np.allclose(res, b['voxel_um'], rtol=1e-5)
    assert tifffile.imread(paths['hcr_image']).shape == (b['volume_shape'][0], 2, *b['volume_shape'][1:])

    _validate_user_masks(tifffile.imread(paths['hcr_masks']), b['volume_shape'], paths['hcr_masks'], 'HCR')
    _validate_user_masks(tifffile.imread(paths['twop_masks']), tifffile.imread(paths['twop_image']).shape,
                         paths['twop_masks'], '2P')

    for k in ('hcr_masks', 'twop_masks'):  # labels 1..n, none empty (EASI-PASS aborts on an empty mask)
        m = tifffile.imread(paths[k])
        assert len(np.unique(m)) - 1 == m.max()
    lm = load_landmarks(paths['landmarks'], res)
    assert len(lm) == N_LANDMARKS
    assert np.allclose(lm['hcr_z_px'] * res[2], b['landmarks'].z_um)
    assert np.allclose(lm['2p_x_px'], b['landmarks'].x_px)
