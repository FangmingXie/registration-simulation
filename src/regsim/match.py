"""Baseline assignment on point sets already in a common frame. Returns (idx_a, idx_b) arrays of called pairs."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree


def mutual_nn(a, b, max_dist_um):
    """Pairs that are each other's nearest neighbour and closer than max_dist_um."""
    d_ab, j = cKDTree(b).query(a)
    _, i_back = cKDTree(a).query(b)
    ia = np.flatnonzero((i_back[j] == np.arange(len(a))) & (d_ab < max_dist_um))
    return ia, j[ia]


def hungarian(a, b, max_dist_um):
    """Minimum total distance one-to-one assignment; pairs farther than max_dist_um are not called."""
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    big = 1e6
    ia, ib = linear_sum_assignment(np.where(cost < max_dist_um, cost, big))
    ok = cost[ia, ib] < max_dist_um
    return ia[ok], ib[ok]
