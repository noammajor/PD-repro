"""Triangle count, lower-star: t(v) = number of triangles through v. Integer, and it only
grows as edges are added.

Rule (per slot, against its own intended count):
  lb = triangles through v now;
  ub = the smaller of
       (a) triangles through v if every pair that can STILL be added were added, and
       (b) lb + the most the remaining CYCLE edges can add (the edge budget).
A pair (u, v) can still be added only if it is open (edge stage >= current stage) and adding
it now would not push u, v or a common neighbour past its target; common neighbours and counts
only grow, so a pair that overshoots now overshoots forever.
(b): charge every future triangle to its LAST edge. A merge joins two components, so it never
completes a triangle; only the cycles_rem[j] cycle edges still owed at stage j do. Such an edge
(v, y) completes at most common(v, y) triangles at v, an edge (x, y) away from v at most one
(when x, y are both neighbours of v), all counted in graph + addable pairs. So the gain at v is
at most the sum, over stages j, of the cycles_rem[j] largest such contributions among the
addable pairs of stage j.
On a finished state no pair is open, so lb == ub == t(v) and the rule is exact.

Degrees are NOT constrained: the target set is every graph with this triangle diagram.
"""
import numpy as np

from .base import Filtration, open_pairs


def triangles(A) -> np.ndarray:
    Ai = np.asarray(A, dtype=np.int64)
    return ((Ai @ Ai) * Ai).sum(1) // 2


def triangle_ub(s, O: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Upper bound on every vertex's final triangle count when only pairs of ``O`` can still be
    added: min(all of O added, edge-budget bound) -- see the module docstring."""
    B = s.adj | O
    ub = triangles(B)
    iu, iv = np.nonzero(np.triu(O, 1))
    if len(iu) == 0:
        return t
    Bi = B.astype(np.int64)
    cB = (Bi @ Bi)[iu, iv]                                   # common neighbours in graph + O
    C = (B[:, iu] & B[:, iv]).astype(np.int64)               # (N, P): 1 where both ends are nbrs
    p = np.arange(len(iu))
    C[iu, p] = cB
    C[iv, p] = cB
    nt = s.sched.node_time
    st = np.maximum(nt[iu], nt[iv])
    gain = np.zeros(len(nt), dtype=np.int64)
    for j in np.unique(st):
        r = int(s.cycles_rem[j])
        if r <= 0:
            continue
        cols = C[:, st == j]
        if cols.shape[1] > r:
            cols = -np.partition(-cols, r - 1, axis=1)[:, :r]
        gain += cols.sum(1)
    return np.minimum(ub, t + gain)


class Triangle(Filtration):
    name = "triangle"

    def values(self, A):
        return [int(x) for x in triangles(A)]

    def _fit(self, A0):
        self.T = np.array([int(x) for x in self.sched.value], dtype=np.int64)

    def addable(self, s, t=None) -> np.ndarray:
        """(N,N) pairs whose addition to the CURRENT graph overshoots no target."""
        A = s.adj.astype(np.int64)
        t = triangles(A) if t is None else t
        C = A @ A                                              # common neighbours
        room = self.T - t
        sat = (room <= 0).astype(np.int64)
        hits_sat = (A * sat[None, :]) @ A                      # common neighbours already full
        return (C <= room[:, None]) & (C <= room[None, :]) & (hits_sat == 0)

    def prefilter(self, s, m, is_cycle):
        return m & self.addable(s)

    def bounds(self, s):
        t = triangles(s.adj)
        if (t > self.T).any():
            return None
        O = open_pairs(s) & self.addable(s, t)
        return t, triangle_ub(s, O, t)

    def vscale(self):
        return max(1.0, float(self.T.max()))

    def current(self, s):
        return triangles(s.adj).astype(np.float32)

    def want_more(self, A):
        return self.T - triangles(np.asarray(A, dtype=bool))
