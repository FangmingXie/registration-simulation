"""Label and intensity images from point lists, so image-based tools (EASI-PASS, Soma-print) can run unchanged.

Label k+1 is point k (0 = background). Where cells overlap, the later cell overwrites.
"""
import numpy as np
from scipy.ndimage import gaussian_filter


def render_labels_2d(centres_px, radii_px, shape) -> np.ndarray:
    """Disks. centres_px: (N, 2) as (row, col)."""
    lab = np.zeros(shape, np.uint32)
    for k, ((r0, c0), rad) in enumerate(zip(centres_px, radii_px)):
        if rad <= 0:
            continue
        rlo, rhi = max(int(np.floor(r0 - rad)), 0), min(int(np.ceil(r0 + rad)) + 1, shape[0])
        clo, chi = max(int(np.floor(c0 - rad)), 0), min(int(np.ceil(c0 + rad)) + 1, shape[1])
        if rlo >= rhi or clo >= chi:
            continue
        rr, cc = np.mgrid[rlo:rhi, clo:chi]
        m = (rr - r0) ** 2 + (cc - c0) ** 2 <= rad ** 2
        lab[rlo:rhi, clo:chi][m] = k + 1
    return lab


def render_labels_3d(centres_vox, radii_vox, shape) -> np.ndarray:
    """Ellipsoids. centres_vox: (N, 3) as (z, row, col); radii_vox: (N, 3) per-axis radii in voxels."""
    lab = np.zeros(shape, np.uint32)
    for k, (c, rad) in enumerate(zip(np.asarray(centres_vox, float), np.asarray(radii_vox, float))):
        lo = np.maximum(np.floor(c - rad).astype(int), 0)
        hi = np.minimum(np.ceil(c + rad).astype(int) + 1, shape)
        if (lo >= hi).any():
            continue
        zz, rr, cc = np.mgrid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
        m = ((zz - c[0]) / rad[0]) ** 2 + ((rr - c[1]) / rad[1]) ** 2 + ((cc - c[2]) / rad[2]) ** 2 <= 1
        lab[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]][m] = k + 1
    return lab


def render_intensity(labels, rng, blur_px=1.0, noise_sd=0.05) -> np.ndarray:
    """A plausible fluorescence image: blurred foreground plus Gaussian noise, float32 in ~[0, 1]."""
    img = gaussian_filter((labels > 0).astype(np.float32), blur_px)
    return (img + rng.normal(0, noise_sd, img.shape)).astype(np.float32)


def label_centroids(labels) -> dict:
    """{label: centroid in index coordinates} for every nonzero label."""
    idx = np.flatnonzero(labels)
    lbl = labels.ravel()[idx]
    coords = np.unravel_index(idx, labels.shape)
    n = int(lbl.max()) + 1 if lbl.size else 1
    cnt = np.bincount(lbl, minlength=n)
    sums = [np.bincount(lbl, c, minlength=n) for c in coords]
    keep = np.flatnonzero(cnt)
    return {int(k): np.array([s[k] / cnt[k] for s in sums]) for k in keep if k > 0}
