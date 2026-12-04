"""In vivo and ex vivo observations of a simulated tissue. Each output row keeps the hidden true `cell_id`."""
import numpy as np
import pandas as pd

from .deform import smooth_field, vessel_field
from .geometry import invivo_to_section, sphere_slab_fraction


def _in_fov(df, cfg, xcol, ycol):
    h = cfg['FOV_UM'] / 2
    return (df[xcol].abs() < h) & (df[ycol].abs() < h)


def observe_invivo_planes(rng, cells, cfg, marker='gcamp') -> pd.DataFrame:
    """2D soma centroids in each functional plane, for the GCaMP channel or the static reporter channel."""
    detection_prob = dict(gcamp=cfg['INVIVO_DETECTION_PROB'], reporter=cfg['REPORTER_INVIVO_DETECTION_PROB'])[marker]
    rows = []
    for k, zp in enumerate(cfg['PLANE_DEPTHS_UM']):
        sel = cells[cells[marker] & _in_fov(cells, cfg, 'soma_x', 'soma_y')
                    & ((cells.soma_z - zp).abs() < cfg['PLANE_DETECT_HALFWIDTH_UM'])]
        sel = sel[rng.random(len(sel)) < detection_prob]
        noise = rng.normal(0, cfg['INVIVO_LATERAL_SD_UM'], (len(sel), 2))
        rows.append(pd.DataFrame(dict(plane=k, z_plane_um=zp, x=sel.soma_x.values + noise[:, 0],
                                      y=sel.soma_y.values + noise[:, 1], cell_id=sel.cell_id.values)))
    out = pd.concat(rows, ignore_index=True)
    out.insert(0, 'obs_id', np.arange(len(out)))
    return out


def observe_invivo_stack(rng, cells, cfg) -> pd.DataFrame:
    """3D GCaMP soma centroids from the structural stack; axial noise grows with depth."""
    sel = cells[cells.gcamp & _in_fov(cells, cfg, 'soma_x', 'soma_y')]
    sel = sel[rng.random(len(sel)) < cfg['STACK_DETECTION_PROB']]
    n = len(sel)
    lat = rng.normal(0, cfg['INVIVO_LATERAL_SD_UM'], (n, 2))
    ax_sd = cfg['INVIVO_AXIAL_SD_UM_AT_SURFACE'] + cfg['INVIVO_AXIAL_SD_SLOPE_PER_UM'] * sel.soma_z.values
    ax = rng.normal(0, 1, n) * ax_sd
    return pd.DataFrame(dict(obs_id=np.arange(n), x=sel.soma_x.values + lat[:, 0], y=sel.soma_y.values + lat[:, 1],
                             z=sel.soma_z.values + ax, cell_id=sel.cell_id.values))


def make_deformation(rng_smooth, rng_vessel, cfg, lo_um, hi_um):
    """Sum of the smooth and vessel-localized fields over the ex vivo box lo..hi (um)."""
    in_plane = cfg['SECTION_THICKNESS_UM'] < 50  # GUESS boundary between 'thin section' and 'slab'
    smooth = smooth_field(rng_smooth, lo_um, hi_um, cfg['SMOOTH_DEFORM_RMS_UM'], cfg['SMOOTH_DEFORM_LENGTH_UM'],
                          in_plane_only=in_plane)
    vessel = vessel_field(rng_vessel, lo_um, hi_um, cfg['VESSEL_DENSITY_PER_MM2'], cfg['VESSEL_RADIUS_UM'],
                          cfg['VESSEL_DEFORM_AMPLITUDE_UM'], cfg['VESSEL_DEFORM_DECAY_UM'])
    if in_plane:
        return lambda p: smooth(p) + vessel(p) * np.array([1.0, 1.0, 0.0])
    return lambda p: smooth(p) + vessel(p)


def observe_exvivo(rngs, cells, cfg, pose) -> pd.DataFrame:
    """DAPI nuclei in the section/slab, in the ex vivo frame, with GCaMP and reporter calls.

    rngs: dict with generators 'cut', 'smooth', 'vessel', 'noise'. Presence is decided in the undeformed section
    frame (the cut); shrinkage/expansion and local deformation are applied after.
    """
    t = cfg['SECTION_THICKNESS_UM']
    uvw = invivo_to_section(cells[['x', 'y', 'z']].values, pose)
    half = cfg['FOV_UM'] / 2 + cfg['MARGIN_UM'] / 2  # section lateral extent: FOV plus half the tissue margin
    frac = sphere_slab_fraction(uvw[:, 2], cells.radius_um.values, t)
    present = (frac >= cfg['MIN_FRACTION_IN_SECTION']) & (np.abs(uvw[:, :2]) < half).all(1)
    present &= rngs['cut'].random(len(cells)) >= cfg['DAPI_MISS_PROB']
    sel, uvw, frac = cells[present], uvw[present], frac[present]

    scaled = uvw * pose['scale']
    lo = np.array([-half, -half, -t / 2]) * pose['scale']
    hi = -lo
    deform = make_deformation(rngs['smooth'], rngs['vessel'], cfg, lo, hi)
    disp = deform(np.clip(scaled, lo, hi))
    obs = scaled + disp + rngs['noise'].normal(0, cfg['EXVIVO_CENTROID_SD_UM'], scaled.shape)

    n = len(sel)
    r = rngs['noise'].random((n, 3))
    gcamp_call = np.where(sel.gcamp.values, r[:, 0] < cfg['GCAMP_CALL_SENSITIVITY'], r[:, 1] < cfg['GCAMP_CALL_FP_RATE'])
    reporter_call = sel.reporter.values & (r[:, 2] < cfg['REPORTER_CALL_SENSITIVITY'])
    return pd.DataFrame(dict(obs_id=np.arange(n), u=obs[:, 0], v=obs[:, 1], w=obs[:, 2],
                             gcamp_call=gcamp_call, reporter_call=reporter_call,
                             cell_id=sel.cell_id.values, frac_in_section=frac,
                             disp_u=disp[:, 0], disp_v=disp[:, 1], disp_w=disp[:, 2]))
