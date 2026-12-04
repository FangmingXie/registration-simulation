"""Phase 0 acceptance checks for the simulator, metrics and baselines (plan/oldplan/01.executable_plan.md, 0.4)."""
import numpy as np
import pytest
from scipy.spatial import cKDTree

from regsim.dataset import load_dataset, pose_from_meta, save_dataset, simulate_dataset
from regsim.geometry import (invivo_to_exvivo_global, pose_from_config, section_to_invivo, invivo_to_section,
                             sphere_slab_fraction)
from regsim.match import hungarian, mutual_nn
from regsim.metrics import reliability, score_matches
from regsim.params import NOISELESS, default_config
from regsim.render import label_centroids, render_labels_2d, render_labels_3d
from regsim.tissue import simulate_tissue

SEED = 0


def test_tissue_density_and_exclusion():
    cfg = default_config()
    cells = simulate_tissue(np.random.default_rng(SEED), cfg)
    half = cfg['FOV_UM'] / 2 + cfg['MARGIN_UM']
    z0, z1 = cfg['TISSUE_Z_RANGE_UM']
    vol_mm3 = (2 * half) ** 2 * (z1 - z0) / 1e9
    target = cfg['NEURON_DENSITY_PER_MM3'] / cfg['NEURON_FRACTION_OF_NUCLEI']
    assert abs(len(cells) / vol_mm3 / target - 1) < 0.05
    d, _ = cKDTree(cells[['x', 'y', 'z']].values).query(cells[['x', 'y', 'z']].values, k=2)
    assert d[:, 1].min() >= cfg['MIN_NUCLEUS_DIST_UM']


def test_pose_round_trip():
    cfg = default_config(SECTION_TILT_DEG=7, SECTION_TILT_AZIMUTH_DEG=30, SECTION_ROTATION_DEG=-12,
                         SECTION_SHIFT_UM=(20.0, -5.0), SECTION_Z_OFFSET_UM=8.0)
    pose = pose_from_config(cfg)
    p = np.random.default_rng(SEED).uniform(-300, 300, (100, 3))
    assert np.abs(section_to_invivo(invivo_to_section(p, pose), pose) - p).max() < 1e-9
    assert np.allclose(pose['rotation'] @ pose['rotation'].T, np.eye(3))
    # the section normal is tilted by exactly the requested angle
    assert np.isclose(np.degrees(np.arccos(pose['rotation'][2, 2])), 7)


def test_sphere_slab_fraction_vs_monte_carlo():
    rng = np.random.default_rng(SEED)
    r, t = 4.5, 10.0
    s = rng.uniform(-1, 1, (400_000, 3))
    s = s[(s ** 2).sum(1) <= 1] * r
    for w in [0.0, 3.0, 6.0, 9.0, -7.0]:
        mc = np.mean(np.abs(s[:, 2] + w) < t / 2)
        assert abs(sphere_slab_fraction(w, r, t) - mc) < 0.01
    assert sphere_slab_fraction(20.0, r, t) == 0


def test_noiseless_ground_truth_mutual_nn_and_hungarian():
    cfg = default_config(**NOISELESS)
    ds = simulate_dataset(cfg, SEED)
    pose = pose_from_meta(ds['meta'])
    a = ds['invivo_planes']
    b = ds['exvivo'][ds['exvivo'].gcamp_call]
    a_uv = invivo_to_exvivo_global(np.column_stack([a.x, a.y, a.z_plane_um]), pose)[:, :2]
    b_uv = b[['u', 'v']].values
    assert len(a) > 100
    for method in (mutual_nn, hungarian):
        ia, ib = method(a_uv, b_uv, max_dist_um=5.0)
        m = score_matches(ia, ib, a.cell_id, b.cell_id, fov_area_mm2=0.25)
        assert m['precision'] == 1 and m['recall'] == 1, (method.__name__, m)


def test_dataset_save_load_round_trip(tmp_path):
    ds = simulate_dataset(default_config(), SEED)
    save_dataset(ds, tmp_path)
    back = load_dataset(tmp_path)
    assert np.allclose(back['exvivo'][['u', 'v', 'w']].values, ds['exvivo'][['u', 'v', 'w']].values)
    assert back['meta']['seed'] == SEED
    # same seed -> identical data
    again = simulate_dataset(default_config(), SEED)
    assert np.array_equal(again['exvivo'].cell_id.values, ds['exvivo'].cell_id.values)


def test_metrics_hand_built():
    a_ids = np.array([10, 11, 12, 13])      # 13 has no ex vivo partner
    b_ids = np.array([12, 11, 10, 99])
    m = score_matches([0, 1, 2], [2, 1, 3], a_ids, b_ids, fov_area_mm2=0.5)
    assert (m['n_matchable'], m['n_called'], m['n_correct']) == (3, 3, 2)
    assert m['precision'] == pytest.approx(2 / 3) and m['recall'] == pytest.approx(2 / 3)
    assert m['yield_per_mm2'] == 4
    rel = reliability([0.95, 0.95, 0.15, 0.15], [1, 0, 0, 0], n_bins=10)
    # bin 9: conf 0.95, acc 0.5; bin 1: conf 0.15, acc 0 -> ECE = 0.5*0.45 + 0.5*0.15
    assert rel['ece'] == pytest.approx(0.3)


def test_render_centroids_2d_and_3d():
    rng = np.random.default_rng(SEED)
    c2 = rng.uniform(10, 190, (200, 2))
    lab = render_labels_2d(c2, np.full(200, 4.0), (200, 200))
    isolated = cKDTree(c2).query(c2, k=2)[0][:, 1] > 8.5
    cents = label_centroids(lab)
    err = [np.linalg.norm(cents[k + 1] - c2[k]) for k in np.flatnonzero(isolated)]
    assert max(err) < 0.5
    c3 = np.column_stack([rng.uniform(5, 35, 100), rng.uniform(10, 190, (100, 2))])
    rad = np.tile([2.0, 4.0, 4.0], (100, 1))
    lab3 = render_labels_3d(c3, rad, (40, 200, 200))
    iso3 = cKDTree(c3 / [0.5, 1, 1]).query(c3 / [0.5, 1, 1], k=2)[0][:, 1] > 8.5
    cents3 = label_centroids(lab3)
    err3 = [np.linalg.norm(cents3[k + 1] - c3[k]) for k in np.flatnonzero(iso3)]
    assert max(err3) < 0.5


def test_residual_none_is_identity_and_small_moves_points():
    from regsim.experiment import apply_residual
    xy = np.random.default_rng(SEED).uniform(-250, 250, (50, 2))
    assert np.allclose(apply_residual(xy, 'none', np.random.default_rng(1)), xy)
    moved = np.linalg.norm(apply_residual(xy, 'small', np.random.default_rng(1)) - xy, axis=1)
    assert 0 < moved.min() and moved.max() < 5 + 0.01 * 360 + np.deg2rad(1) * 360


def test_invivo_reporter_channel_only_reporter_cells():
    ds = simulate_dataset(default_config(REPORTER_FRACTION_OF_NEURONS=0.2), SEED)
    rep = ds['cells'].set_index('cell_id').loc[ds['invivo_reporter'].cell_id]
    assert len(rep) > 0 and rep.reporter.all()
