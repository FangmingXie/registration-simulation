"""Section pose and the global (rigid + scale) transform from the in vivo frame to the ex vivo frame.

Section frame: u, v in the cut plane, w along its normal; origin at the section centre.
Ex vivo frame: section frame scaled by (s(1+a/2), s(1-a/2), s); local deformation is added on top (deform.py).
"""
import numpy as np
from scipy.spatial.transform import Rotation


def section_rotation(tilt_deg, tilt_azimuth_deg, rotation_deg) -> np.ndarray:
    """Matrix whose columns are the section axes (u, v, w) expressed in the in vivo frame."""
    phi = np.deg2rad(tilt_azimuth_deg)
    axis = np.array([-np.sin(phi), np.cos(phi), 0.0])
    r = Rotation.from_rotvec(axis * np.deg2rad(tilt_deg)) * Rotation.from_euler('z', rotation_deg, degrees=True)
    return r.as_matrix()


def pose_from_config(cfg) -> dict:
    sx, sy = cfg['SECTION_SHIFT_UM']
    centre = np.array([sx, sy, cfg['PLANE_DEPTHS_UM'][0] + cfg['SECTION_Z_OFFSET_UM']])
    a = cfg['EXVIVO_ANISOTROPY']
    scale = cfg['EXVIVO_SCALE'] * np.array([1 + a / 2, 1 - a / 2, 1.0])
    rot = section_rotation(cfg['SECTION_TILT_DEG'], cfg['SECTION_TILT_AZIMUTH_DEG'], cfg['SECTION_ROTATION_DEG'])
    return dict(centre_um=centre, rotation=rot, scale=scale)


def invivo_to_section(xyz, pose):
    return (np.asarray(xyz) - pose['centre_um']) @ pose['rotation']


def section_to_invivo(uvw, pose):
    return np.asarray(uvw) @ pose['rotation'].T + pose['centre_um']


def invivo_to_exvivo_global(xyz, pose):
    """The true global transform (no local deformation): what 'transform given' means in Phase 0b."""
    return invivo_to_section(xyz, pose) * pose['scale']


def sphere_slab_fraction(w_centre, radius, thickness):
    """Fraction of a sphere's volume (centre at normal coordinate w_centre) inside |w| < thickness/2."""
    w_centre, radius = np.asarray(w_centre, float), np.asarray(radius, float)
    a = np.clip(-thickness / 2 - w_centre, -radius, radius)
    b = np.clip(thickness / 2 - w_centre, -radius, radius)
    prim = lambda s: radius ** 2 * s - s ** 3 / 3  # noqa: E731  integral of (r^2 - s^2)
    return (prim(b) - prim(a)) / (4 / 3 * radius ** 3)
