"""Scoring of called matches against ground truth.

precision: of the matches called, the fraction correct (the error rate, not re-identification coverage).
recall: of in vivo observations whose cell is among the ex vivo candidates, the fraction correctly matched.
recall_all: of all in vivo observations, the fraction correctly matched (counts readout and cut losses too).
"""
import numpy as np


def score_matches(ia, ib, a_cell_ids, b_cell_ids, fov_area_mm2) -> dict:
    """ia, ib: called pairs (indices into A = in vivo observations, B = ex vivo candidates)."""
    a_cell_ids, b_cell_ids = np.asarray(a_cell_ids), np.asarray(b_cell_ids)
    ia, ib = np.asarray(ia, int), np.asarray(ib, int)
    if len(np.unique(ia)) != len(ia):
        raise ValueError("An in vivo observation is called more than once")
    correct = a_cell_ids[ia] == b_cell_ids[ib]
    n_matchable = int(np.isin(a_cell_ids, b_cell_ids).sum())
    n_called, n_correct = len(ia), int(correct.sum())
    return dict(n_a=len(a_cell_ids), n_b=len(b_cell_ids), n_matchable=n_matchable, n_called=n_called,
                n_correct=n_correct,
                precision=n_correct / n_called if n_called else np.nan,
                recall=n_correct / n_matchable if n_matchable else np.nan,
                recall_all=n_correct / len(a_cell_ids) if len(a_cell_ids) else np.nan,
                yield_per_mm2=n_correct / fov_area_mm2)


def correctness(ia, ib, a_cell_ids, b_cell_ids) -> np.ndarray:
    return np.asarray(a_cell_ids)[np.asarray(ia, int)] == np.asarray(b_cell_ids)[np.asarray(ib, int)]


def reliability(confidence, correct, n_bins=10) -> dict:
    """Reliability diagram on equal-width bins of [0, 1] and expected calibration error.

    confidence: nominal probability that each call is correct.
    """
    confidence, correct = np.asarray(confidence, float), np.asarray(correct, float)
    if ((confidence < 0) | (confidence > 1)).any():
        raise ValueError("confidence must lie in [0, 1]")
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(confidence, edges[1:-1]), 0, n_bins - 1)
    count = np.bincount(b, minlength=n_bins)
    with np.errstate(invalid='ignore'):
        mean_conf = np.bincount(b, confidence, n_bins) / count
        accuracy = np.bincount(b, correct, n_bins) / count
    ece = float(np.nansum(count / count.sum() * np.abs(accuracy - mean_conf)))
    return dict(edges=edges, count=count, mean_confidence=mean_conf, accuracy=accuracy, ece=ece)
