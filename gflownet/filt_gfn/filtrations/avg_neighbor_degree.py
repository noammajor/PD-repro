"""Average neighbour degree, lower-star: a(v) = (sum of the neighbours' degrees) / deg v with
ACTUAL degrees of the finished graph (0 for an isolated vertex), exact fractions.

Standalone nothing here is monotone. The rule asks, per slot, whether some final degree d and
neighbour-degree sum S = a* d are still reachable:
    d in [deg now, deg now + open pairs at v];
    S_min(d) = current neighbours at their current degrees + the (d - deg) cheapest open
               partners at (their degree + 1);
    S_max(d) = current neighbours at their largest possible degrees + the (d - deg) richest
               open partners at their largest possible degrees;
    a* d an integer in [S_min(d), S_max(d)].   a* = 0 iff the vertex stays isolated.
Sound, exact on finished states, LOOSE before that. The values are mostly distinct fractions,
so almost every vertex is its own stage: a very rigid filtration.
"""
from fractions import Fraction

import numpy as np

from .base import Filtration, open_pairs


class AvgNeighborDegree(Filtration):
    name = "avg_neighbor_degree"

    def values(self, A):
        A = np.asarray(A, dtype=np.int64)
        d = A.sum(1)
        S = A @ d
        return [Fraction(0) if x == 0 else Fraction(int(s), int(x)) for s, x in zip(S, d)]

    def ok(self, child, parent):
        A = child.adj
        O = open_pairs(child)
        d0 = A.sum(1).astype(np.int64)
        dmax = d0 + O.sum(1)
        for v, a in enumerate(child.sched.value):
            dv, ov = int(d0[v]), np.flatnonzero(O[v])
            if a == 0:
                if dv != 0:
                    return False
                continue
            lo0 = int(d0[A[v]].sum())
            hi0 = int(dmax[A[v]].sum())
            cheap = np.sort(d0[ov] + 1)
            rich = np.sort(dmax[ov])[::-1]
            found = False
            for j in range(0, len(ov) + 1):
                d = dv + j
                if d == 0:
                    continue
                S = a * d
                if S.denominator == 1 and lo0 + int(cheap[:j].sum()) <= S <= hi0 + int(rich[:j].sum()):
                    found = True
                    break
            if not found:
                return False
        return True

    def bounds(self, s):                                  # loose interval, for the features
        A, O = s.adj, open_pairs(s)
        d0 = A.sum(1).astype(np.int64)
        dmax = d0 + O.sum(1)
        ub = [float(max(1, dmax.max()))] * len(d0)
        return [0.0] * len(d0), ub
