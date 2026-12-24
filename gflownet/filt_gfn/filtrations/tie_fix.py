"""Canonical orientation for tied merges (masks.md §0.8, confirmed by M9).

When both endpoints' components have the same birth, merge_mask allows (u, v) and (v, u); both
give the same child, so P_F of that child is split over two actions while TB scores one, and
P_B counts the edge once. Keep only u < v (u = dying side): env.parents iterates the upper
triangle and _dying_side returns u on ties, so replayed trajectories use exactly u < v.
("u > v" would mask every replayed tied merge.) Depends on the action, not the child; it removes
one of two identical children, so parent sets are unchanged.
"""
import numpy as np


def tie_ok(cb: np.ndarray) -> np.ndarray:
    """(N,N) bool, [u, v] = merge with u dying is canonical."""
    N = len(cb)
    idx = np.arange(N)
    return (cb[None, :] < cb[:, None]) | (idx[:, None] < idx[None, :])
