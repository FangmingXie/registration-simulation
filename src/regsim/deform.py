"""Local deformation fields in the ex vivo frame. Each field maps points (N, 3) in um to displacements (N, 3)."""
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import gaussian_filter


def smooth_field(rng, lo_um, hi_um, rms_um, length_um, in_plane_only):
    """Gaussian-filtered white noise on a grid, scaled so the displacement magnitude has the given RMS.

    The grid spans lo..hi padded by one length scale on each side. With in_plane_only the w component is zero
    (thin sections: out-of-plane displacement is not observable).
    """
    lo, hi = np.asarray(lo_um, float) - length_um, np.asarray(hi_um, float) + length_um
    step = length_um / 4
    axes = [np.arange(l, h + step, step) for l, h in zip(lo, hi)]
    shape = tuple(len(a) for a in axes)
    sigma = length_um / step / 2
    comps = [gaussian_filter(rng.standard_normal(shape), sigma, mode='wrap') for _ in range(3)]
    if in_plane_only:
        comps[2] = np.zeros(shape)
    disp = np.stack(comps, axis=-1)
    if rms_um > 0:
        disp *= rms_um / np.sqrt((disp ** 2).sum(-1).mean())
    else:
        disp[:] = 0
    interp = RegularGridInterpolator(axes, disp, bounds_error=True)
    return lambda pts: interp(np.asarray(pts, float))


def vessel_field(rng, lo_um, hi_um, density_per_mm2, radius_um, amplitude_um, decay_um, axis_jitter_deg=10.0):
    """Penetrating vessels as lines roughly along w; cells outside the wall move radially by
    amplitude * exp(-(rho - radius) / decay), with a random sign per vessel (dilation or collapse)."""
    lo, hi = np.asarray(lo_um, float), np.asarray(hi_um, float)
    area_mm2 = np.prod(hi[:2] - lo[:2]) / 1e6
    n = rng.poisson(density_per_mm2 * area_mm2)
    origins = np.column_stack([rng.uniform(lo[0], hi[0], n), rng.uniform(lo[1], hi[1], n), np.zeros(n)])
    tilt = np.deg2rad(rng.normal(0, axis_jitter_deg, n))
    az = rng.uniform(0, 2 * np.pi, n)
    dirs = np.column_stack([np.sin(tilt) * np.cos(az), np.sin(tilt) * np.sin(az), np.cos(tilt)])
    signs = rng.choice([-1.0, 1.0], n)

    def field(pts):
        pts = np.asarray(pts, float)
        out = np.zeros_like(pts)
        for o, d, s in zip(origins, dirs, signs):
            rel = pts - o
            radial = rel - (rel @ d)[:, None] * d
            rho = np.linalg.norm(radial, axis=1)
            mag = np.where(rho > radius_um, s * amplitude_um * np.exp(-(rho - radius_um) / decay_um), 0.0)
            out += mag[:, None] * radial / np.maximum(rho, 1e-12)[:, None]
        return out

    field.vessels = dict(origins=origins, dirs=dirs, signs=signs)
    return field
