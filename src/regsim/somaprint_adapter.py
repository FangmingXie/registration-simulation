"""Run the EASI-PASS Soma-print port (easipass/somaprint.py, 2D mode) on centroid arrays.

The port's matching functions take centroids and fov_span only; labels are used upstream to extract centroids, so
they are not needed here. All lengths cross the boundary in pixels (score = 100/(1+d) with d in px,
lambda = fov_span/10 px), hence the explicit pixel size.

Only the per-cell LR is recomputed here: the port computes it inside `_curate_with_gmm` but returns only the
confident set. `likelihood_ratio` repeats the port's formula; `run_somaprint` checks that it reproduces the
port's confident set exactly and raises otherwise.
"""
import numpy as np
from easipass import somaprint as sp
from scipy import stats
from sklearn.mixture import GaussianMixture


def likelihood_ratio(best, second, min_cells_for_gmm):
    """Port formula: LR = N(best; mean, sd of second-best) / 2-component GMM density of best. NaN if not scored."""
    lr = np.full(len(best), np.nan)
    valid = ~np.isnan(best) & ~np.isnan(second)
    if valid.sum() < min_cells_for_gmm:
        return lr
    mu2, sd2 = float(np.mean(second[valid])), float(np.std(second[valid]))
    if sd2 <= 0:
        return lr
    gmm = GaussianMixture(n_components=2, random_state=0).fit(best[valid].reshape(-1, 1))
    with np.errstate(divide='ignore', invalid='ignore'):
        ratio = stats.norm.pdf(best, mu2, sd2) / sp._gmm_density(best, gmm)
    lr[valid] = np.where(np.isfinite(ratio), ratio, np.inf)[valid]
    return lr


def run_somaprint(twop_xy_um, hcr_xy_um, pixel_size_um, fov_span_px, overrides=None) -> dict:
    """Match 2P cells (rows of twop_xy_um) to HCR/ex vivo cells (rows of hcr_xy_um), both already in one frame.

    Returns dict of per-2P-cell arrays: partner (index into hcr, -1 = none), best, second, lr, confident.
    """
    params = dict(sp.DEFAULTS, **(overrides or {}))
    a = np.ascontiguousarray(np.asarray(twop_xy_um, float) / pixel_size_um)
    b = np.ascontiguousarray(np.asarray(hcr_xy_um, float) / pixel_size_um)
    inputs = sp._SomaprintInputs(twop_labels=None, hcr_labels=None, twop_centroids=a, hcr_centroids=b,
                                 twop_label_ids=np.arange(len(a)), hcr_label_ids=np.arange(len(b)),
                                 fov_span=int(fov_span_px))
    cand = sp._build_candidates(a, b, sp._radius_for(inputs.fov_span, params))
    round1 = sp._score_round1(inputs, params, plane=0, cand=cand)
    final = sp._iterate_rounds(inputs, params, round1, cand=cand)

    lr = likelihood_ratio(final.best_score, final.second_score, params['min_cells_for_gmm'])
    confident = np.zeros(len(a), bool)
    confident[list(final.confident.keys())] = True
    mine = (lr < params['lr_threshold']) & (final.best_partner >= 0)
    if not np.array_equal(mine, confident):
        raise RuntimeError(f"Recomputed LR does not reproduce the port's confident set "
                           f"({int(mine.sum())} vs {int(confident.sum())} cells)")
    return dict(partner=final.best_partner, best=final.best_score, second=final.second_score, lr=lr,
                confident=confident)
