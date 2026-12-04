"""Default simulation parameters, in physical units.

Every literature value cites its source and what was measured. Values that are guesses are marked `# GUESS`.
Scripts copy `default_config()` and override what they sweep.
"""

DEFAULTS = dict(
    # ---- tissue ----
    # Schuz & Palm 1989 (J Comp Neurol 286:442): mouse neocortex average, 9.2e4 neurons/mm^3.
    # V1 L2/3 specifically may differ. # GUESS for V1 L2/3
    NEURON_DENSITY_PER_MM3=9.2e4,
    NEURON_FRACTION_OF_NUCLEI=0.6,     # GUESS: neurons as a fraction of all DAPI nuclei (rest glia, endothelia)
    NUCLEUS_RADIUS_MEAN_UM=4.5,        # GUESS: neuronal nucleus diameter ~8-10 um
    NUCLEUS_RADIUS_SD_UM=0.7,          # GUESS
    MIN_NUCLEUS_DIST_UM=8.0,           # GUESS: exclusion distance between nucleus centroids
    SOMA_RADIUS_FACTOR=1.4,            # GUESS: soma radius / nucleus radius
    SOMA_OFFSET_SD_UM=1.0,             # GUESS (pre-plan: soma-vs-nucleus centroid offset ~1-2 um), per axis
    GCAMP_FRACTION_OF_NEURONS=0.7,     # GUESS: depends on promoter/virus
    REPORTER_FRACTION_OF_NEURONS=0.05,  # GUESS: sparse static reporter (e.g. tdTomato)
    # ---- geometry of the window ----
    FOV_UM=500.0,                      # GUESS: typical 2P field of view side
    MARGIN_UM=100.0,                   # simulated tissue beyond the FOV on each side (not a physical parameter)
    TISSUE_Z_RANGE_UM=(100.0, 350.0),  # depth range of simulated tissue below pia (L2/3 and margins)
    # ---- in vivo observation ----
    PLANE_DEPTHS_UM=(200.0,),          # functional plane depths
    PLANE_DETECT_HALFWIDTH_UM=5.0,     # GUESS: a soma is seen in a plane if |z_soma - z_plane| < this
    INVIVO_DETECTION_PROB=0.7,         # GUESS: fraction of in-plane GCaMP cells that segmentation detects
    INVIVO_LATERAL_SD_UM=1.0,          # GUESS (pre-plan: lateral centroid noise ~1 um)
    INVIVO_AXIAL_SD_UM_AT_SURFACE=3.0,  # GUESS (pre-plan: axial 3-5 um, worse with depth)
    INVIVO_AXIAL_SD_SLOPE_PER_UM=0.004,  # GUESS: axial sd grows 3 -> 5 um over 500 um depth
    STACK_DETECTION_PROB=0.8,          # GUESS: structural-stack detection of GCaMP cells
    REPORTER_INVIVO_DETECTION_PROB=0.95,  # GUESS: static red reporter is bright; detection near complete
    # ---- ex vivo section / slab ----
    SECTION_THICKNESS_UM=15.0,         # Bugeon et al. 2022 used 15 um sections
    SECTION_Z_OFFSET_UM=0.0,           # section centre relative to the first functional plane
    SECTION_TILT_DEG=0.0,
    SECTION_TILT_AZIMUTH_DEG=0.0,
    SECTION_ROTATION_DEG=0.0,          # in-plane rotation of the section
    SECTION_SHIFT_UM=(0.0, 0.0),       # lateral shift of the section centre from the FOV centre
    EXVIVO_SCALE=0.95,                 # GUESS: isotropic fixation/cryo shrinkage; 1.7 for EASI-PASS expanded slab
    EXVIVO_ANISOTROPY=0.02,            # GUESS: u scaled by (1+a/2), v by (1-a/2)
    MIN_FRACTION_IN_SECTION=0.3,       # GUESS: nucleus volume fraction inside the section to be segmented
    DAPI_MISS_PROB=0.05,               # GUESS: DAPI segmentation misses
    EXVIVO_CENTROID_SD_UM=0.5,         # GUESS: ex vivo centroid noise
    GCAMP_CALL_SENSITIVITY=0.9,        # GUESS (mRNA set); antibody set in READOUT_SETS
    GCAMP_CALL_FP_RATE=0.02,           # GUESS (mRNA set)
    REPORTER_CALL_SENSITIVITY=0.95,    # GUESS
    # ---- local deformation (in the ex vivo frame, after scaling) ----
    SMOOTH_DEFORM_RMS_UM=5.0,          # GUESS (pre-plan: 5-10 um default is a guess)
    SMOOTH_DEFORM_LENGTH_UM=100.0,     # GUESS: correlation length of the smooth field
    VESSEL_DENSITY_PER_MM2=40.0,       # GUESS: penetrating vessels per mm^2 of tangential section
    VESSEL_RADIUS_UM=5.0,              # GUESS
    VESSEL_DEFORM_AMPLITUDE_UM=0.0,    # GUESS: radial displacement at the wall (0 = off by default)
    VESSEL_DEFORM_DECAY_UM=10.0,       # GUESS
)

# GUESS: two readout parameter sets for Q4 (sensitivity, false-positive rate per DAPI cell).
READOUT_SETS = dict(
    mrna=dict(GCAMP_CALL_SENSITIVITY=0.9, GCAMP_CALL_FP_RATE=0.02),
    antibody=dict(GCAMP_CALL_SENSITIVITY=0.95, GCAMP_CALL_FP_RATE=0.05),
)


# Every source of noise, loss and deformation switched off: with the true transform, matching must be perfect.
NOISELESS = dict(
    SOMA_OFFSET_SD_UM=0.0, INVIVO_DETECTION_PROB=1.0, INVIVO_LATERAL_SD_UM=0.0, INVIVO_AXIAL_SD_UM_AT_SURFACE=0.0,
    INVIVO_AXIAL_SD_SLOPE_PER_UM=0.0, STACK_DETECTION_PROB=1.0, DAPI_MISS_PROB=0.0, EXVIVO_CENTROID_SD_UM=0.0,
    GCAMP_CALL_SENSITIVITY=1.0, GCAMP_CALL_FP_RATE=0.0, REPORTER_CALL_SENSITIVITY=1.0,
    REPORTER_INVIVO_DETECTION_PROB=1.0,
    SMOOTH_DEFORM_RMS_UM=0.0, VESSEL_DEFORM_AMPLITUDE_UM=0.0,
)


def default_config(**overrides) -> dict:
    unknown = set(overrides) - set(DEFAULTS)
    if unknown:
        raise KeyError(f"Unknown config keys: {sorted(unknown)}")
    cfg = dict(DEFAULTS)
    cfg.update(overrides)
    return cfg
