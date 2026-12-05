"""Automatic pre-alignment of an ex vivo centroid map onto an in vivo one (replaces hand-clicked control points).

1. Coarse: grid over scale and rotation; for each, the translation from FFT cross-correlation of the two centroid
   maps blurred by a few µm (Bugeon-style grid search).
2. Refine: Soma-print (EASI-PASS port) on the coarse-aligned points, then an affine fitted by RANSAC to its confident
   pairs (as `Somaprint_PreAlign.m` fits an affine to high-confidence matches); repeated a fixed number of times.
All transforms map ex vivo pixels to in vivo µm and are skimage `AffineTransform`s.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from skimage.measure import ransac
from skimage.transform import AffineTransform

from regsim.somaprint_adapter import run_somaprint


def _raster(xy_um, lo, n, grid_um, blur_um):
    ij = np.floor((xy_um - lo) / grid_um).astype(int)
    ij = ij[(ij >= 0).all(1) & (ij < n).all(1)]
    img = np.zeros((n, n))
    np.add.at(img, (ij[:, 1], ij[:, 0]), 1.0)
    return gaussian_filter(img, blur_um / grid_um)


def coarse_search(xy_a_um, xy_b_px, scales_um_per_px, rotations_deg, grid_um=2.0, blur_um=5.0):
    """Best similarity (scale, rotation, translation) by exhaustive scale x rotation and FFT translation.

    Returns (AffineTransform, table of (scale, rotation, peak) for every grid point)."""
    ca, cb = xy_a_um.mean(0), xy_b_px.mean(0)
    span = np.ptp(xy_a_um, axis=0).max() * 1.5
    n = int(np.ceil(span / grid_um))
    lo = -span / 2
    ra = _raster(xy_a_um - ca, lo, n, grid_um, blur_um)
    best, table = None, []
    for s in scales_um_per_px:
        for r in rotations_deg:
            t = AffineTransform(scale=s, rotation=np.deg2rad(r))
            rb = _raster(t(xy_b_px - cb), lo, n, grid_um, blur_um)
            cc = fftconvolve(ra, rb[::-1, ::-1], mode='full')
            k = np.unravel_index(np.argmax(cc), cc.shape)
            peak = cc[k]
            table.append((s, r, peak))
            if best is None or peak > best[0]:
                shift = (np.array([k[1], k[0]]) - (n - 1)) * grid_um   # (x, y) µm: a ≈ b + shift
                best = (peak, s, r, shift)
    _, s, r, shift = best
    rot = AffineTransform(scale=s, rotation=np.deg2rad(r))
    m = AffineTransform(translation=ca + shift).params @ rot.params @ AffineTransform(translation=-cb).params
    return AffineTransform(matrix=m), np.array(table)


def frac_within(xy_a_um, xy_b_um, dist_um):
    """Fraction of in vivo cells with an ex vivo centroid within dist_um."""
    d, _ = cKDTree(xy_b_um).query(xy_a_um)
    return float((d <= dist_um).mean())


def refine(xy_a_um, xy_b_px, tform, pixel_size_um, fov_span_px, n_iter, inlier_um, seed):
    """Soma-print, RANSAC affine on its confident pairs, repeat. Returns (AffineTransform, last Soma-print result)."""
    rng = np.random.default_rng(seed)
    for _ in range(n_iter):
        sp = run_somaprint(xy_a_um, tform(xy_b_px), pixel_size_um, fov_span_px)
        ia = np.flatnonzero(sp['confident'])
        if len(ia) < 10:
            raise RuntimeError(f"Pre-alignment refinement: only {len(ia)} confident Soma-print pairs (< 10); "
                               f"the coarse alignment is likely wrong. Provide hand-picked point pairs instead.")
        model, inliers = ransac((xy_b_px[sp['partner'][ia]], xy_a_um[ia]), AffineTransform, min_samples=3,
                                residual_threshold=inlier_um, max_trials=5000, rng=rng)
        tform = model
    sp = run_somaprint(xy_a_um, tform(xy_b_px), pixel_size_um, fov_span_px)
    return tform, sp


def describe(tform):
    """Rotation (deg), scale x/y, shear (deg), translation (µm) of an AffineTransform."""
    return dict(rotation_deg=float(np.rad2deg(tform.rotation)), scale_x=float(tform.scale[0]),
                scale_y=float(tform.scale[1]), shear_deg=float(np.rad2deg(tform.shear)),
                tx_um=float(tform.translation[0]), ty_um=float(tform.translation[1]))
