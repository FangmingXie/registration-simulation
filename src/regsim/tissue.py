"""3D nuclei with per-cell attributes. Coordinates in um, in vivo frame (z = depth below pia)."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def place_points_rsa(rng, box_lo_um, box_hi_um, n, min_dist_um, max_iter=200):
    """Random sequential addition of n points in a box with a hard-core exclusion distance."""
    lo, hi = np.asarray(box_lo_um, float), np.asarray(box_hi_um, float)
    pts = np.empty((0, 3))
    for _ in range(max_iter):
        need = n - len(pts)
        if need == 0:
            return pts
        cand = rng.uniform(lo, hi, size=(int(need * 1.2) + 10, 3))
        if len(pts):
            d, _ = cKDTree(pts).query(cand)
            cand = cand[d >= min_dist_um]
        pairs = cKDTree(cand).query_pairs(min_dist_um, output_type='ndarray')
        keep = np.ones(len(cand), bool)
        keep[pairs[:, 1]] = False
        pts = np.vstack([pts, cand[keep][:need]])
    raise RuntimeError(f"RSA placed {len(pts)}/{n} points after {max_iter} iterations; density too high "
                       f"for min_dist={min_dist_um} um")


def simulate_tissue(rng, cfg) -> pd.DataFrame:
    half = cfg['FOV_UM'] / 2 + cfg['MARGIN_UM']
    z0, z1 = cfg['TISSUE_Z_RANGE_UM']
    lo, hi = np.array([-half, -half, z0]), np.array([half, half, z1])
    vol_mm3 = np.prod(hi - lo) / 1e9
    nuclei_density = cfg['NEURON_DENSITY_PER_MM3'] / cfg['NEURON_FRACTION_OF_NUCLEI']
    n = int(round(nuclei_density * vol_mm3))
    xyz = place_points_rsa(rng, lo, hi, n, cfg['MIN_NUCLEUS_DIST_UM'])

    is_neuron = rng.random(n) < cfg['NEURON_FRACTION_OF_NUCLEI']
    gcamp = is_neuron & (rng.random(n) < cfg['GCAMP_FRACTION_OF_NEURONS'])
    reporter = is_neuron & (rng.random(n) < cfg['REPORTER_FRACTION_OF_NEURONS'])
    radius = np.clip(rng.normal(cfg['NUCLEUS_RADIUS_MEAN_UM'], cfg['NUCLEUS_RADIUS_SD_UM'], n), 2.0, None)
    offset = rng.normal(0, cfg['SOMA_OFFSET_SD_UM'], (n, 3))
    return pd.DataFrame(dict(
        cell_id=np.arange(n), x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], radius_um=radius,
        is_neuron=is_neuron, gcamp=gcamp, reporter=reporter,
        soma_x=xyz[:, 0] + offset[:, 0], soma_y=xyz[:, 1] + offset[:, 1], soma_z=xyz[:, 2] + offset[:, 2],
    ))
