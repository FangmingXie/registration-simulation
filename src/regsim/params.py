"""Default simulation parameters, in physical units.

Every literature value cites its source and what was measured. Values that are guesses are marked `# GUESS`.
Scripts copy `default_config()` and override what they sweep.
"""

DEFAULTS = dict(
    # ---- tissue ----
    # Turner et al. 2022 (Cell 185:1082, EM of mouse V1 L2/3, ~250x140x90 um^3 = ~3.1e-3 mm^3): somata of 416 PyCs and
    # ~34 inhibitory neurons -> ~1.4e5 neurons/mm^3 (our arithmetic; edge cells included, so slightly high).
    # Consistent with Keller, Ero & Markram 2018 (Front Neuroanat 12:83, Table 1): visual areas 1.64e5 +- 0.5e5
    # neurons/mm^3 across studies; cortex average 9.2e4 (Schuz & Palm 1989).
    NEURON_DENSITY_PER_MM3=1.4e5,
    # Turner et al. 2022: ~450 neurons vs 164 non-neuronal somata (71 endothelial, 44 astrocytes, 31 microglia, 15 OPCs,
    # 2 oligodendrocytes, 1 pericyte) in the same volume -> 0.73 (our arithmetic).
    NEURON_FRACTION_OF_NUCLEI=0.73,
    NUCLEUS_RADIUS_MEAN_UM=4.5,        # GUESS: neuronal nucleus diameter ~8-10 um
    NUCLEUS_RADIUS_SD_UM=0.7,          # GUESS
    MIN_NUCLEUS_DIST_UM=8.0,           # GUESS: exclusion distance between nucleus centroids
    SOMA_RADIUS_FACTOR=1.4,            # GUESS: soma radius / nucleus radius
    SOMA_OFFSET_SD_UM=1.0,             # GUESS (pre-plan: soma-vs-nucleus centroid offset ~1-2 um), per axis
    # GUESS for dense (e.g. AAV-syn) labelling. Transgenic range, Dana et al. 2014 (PLoS ONE 9:e108697, NeuN counts in
    # L2/3 pyramidal cells): GP4.3 "a majority", GP4.12 ~45%, GP5.17 ~30%.
    GCAMP_FRACTION_OF_NEURONS=0.7,
    REPORTER_FRACTION_OF_NEURONS=0.05,  # GUESS: sparse static reporter (e.g. tdTomato)
    # ---- geometry of the window ----
    FOV_UM=500.0,                      # GUESS: typical 2P field of view side
    MARGIN_UM=100.0,                   # simulated tissue beyond the FOV on each side (not a physical parameter)
    TISSUE_Z_RANGE_UM=(100.0, 350.0),  # depth range of simulated tissue below pia (L2/3 and margins)
    # ---- in vivo observation ----
    PLANE_DEPTHS_UM=(200.0,),          # functional plane depths
    # GUESS: a soma is seen in a plane if |z_soma - z_plane| < this. Scale: soma radius (~6 um) plus PSF; TRU-FACT
    # (Wang et al. 2026, bioRxiv 10.64898/2026.04.28.719500, Fig. S2B) gives a 2P axial PSF FWHM of ~4.8 um.
    PLANE_DETECT_HALFWIDTH_UM=5.0,
    # GUESS, supported loosely: Suite2p recall 73.1% vs manual labels on Neurofinder (eNeuro 2024,
    # ENEURO.0352-23.2024); manual labels are not true ground truth.
    INVIVO_DETECTION_PROB=0.7,
    INVIVO_LATERAL_SD_UM=1.0,          # GUESS (pre-plan: lateral centroid noise ~1 um)
    # GUESS (pre-plan: axial 3-5 um, worse with depth). Scale only: 2P axial PSF FWHM ~4.8 um (TRU-FACT Fig. S2B).
    # TRU-FACT also reports ~3 um field curvature centre-to-edge for a 2P objective (Fig. S2A); not simulated.
    INVIVO_AXIAL_SD_UM_AT_SURFACE=3.0,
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
    # GUESS: isotropic fixation/cryo shrinkage (no cortex-section value found). Expanded slab: 1.7 (EASI-PASS,
    # Singh Alvarado et al. 2026, bioRxiv 10.64898/2026.08.21.746328, Methods; it caps fitted stretch at 20%).
    EXVIVO_SCALE=0.95,
    EXVIVO_ANISOTROPY=0.02,            # GUESS: u scaled by (1+a/2), v by (1-a/2)
    MIN_FRACTION_IN_SECTION=0.3,       # GUESS: nucleus volume fraction inside the section to be segmented
    DAPI_MISS_PROB=0.05,               # GUESS: DAPI segmentation misses
    EXVIVO_CENTROID_SD_UM=0.5,         # GUESS: ex vivo centroid noise
    GCAMP_CALL_SENSITIVITY=0.9,        # GUESS (mRNA set); antibody set in READOUT_SETS
    GCAMP_CALL_FP_RATE=0.02,           # GUESS (mRNA set)
    REPORTER_CALL_SENSITIVITY=0.95,    # GUESS
    # ---- local deformation (in the ex vivo frame, after scaling) ----
    # No paper reports it in um. Our measurement (report/04.trufact_examples_report.md): TRU-FACT example dataset of
    # Wang et al. 2026 Fig. 2 (bioRxiv 10.64898/2026.04.28.719500; 2P window, M1, 704 in vivo / 979 ex vivo cells),
    # matched with the EASI-PASS Soma-print port (628 confident pairs; the paper reports 621). Residual after the global
    # affine: 2.5 um RMS, mostly uncorrelated centroid scatter. A simulated counterpart at the same densities,
    # measured the same way, reproduces the residual RMS, its short-range autocorrelation and the score distribution
    # at 1.5-2.0 um smooth RMS (100 um length) -> 2.0 um. One curated dataset, so a best case.
    # Earlier estimate, EASI-PASS JS078 demo (expanded slab): the pipeline's correction field after its best affine has
    # 5.7 um RMS pre-expansion (`plan/oldplan/03.full_easipass_plan.md`, A2); it includes the pipeline's own fit error.
    SMOOTH_DEFORM_RMS_UM=2.0,
    # Same demo field: autocorrelation falls to 0.5 at ~160 um (this field's 0.5 point is at ~0.83 x length here, so
    # length ~190 um). Its finest tiles are ~33 um, so shorter scales are not resolved. 100 um is kept as the harsher
    # default. # GUESS
    SMOOTH_DEFORM_LENGTH_UM=100.0,
    # Hartung et al. 2021 (Microcirculation 28:e12687, Table 1, mouse somatosensory cortex, per mm^2 of cortical
    # surface): long/short penetrating arterioles 6.7/9.4, long/short ascending venules 7.6/16.2 -> ~40 per mm^2.
    VESSEL_DENSITY_PER_MM2=40.0,
    # GUESS. Hartung et al. 2021: long penetrating arterioles d > 10 um at the pial surface, short ones d < 10 um.
    VESSEL_RADIUS_UM=5.0,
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
