"""Local clustering, lower-star: c(v) = 2 t(v) / (d(d-1)) with d the ACTUAL degree of the
finished graph (0 when d < 2), exact fractions.

Standalone the degree is free, so c is not monotone while the graph is built (a new triangle
raises it, a new edge without one lowers it). The rule asks, per slot, whether SOME final
(degree, triangle count) pair is still reachable that gives exactly the intended value:
    d in [deg now, deg now + open pairs at v],
    t = c* d(d-1)/2 an integer with  t now <= t <= min(triangle upper bound, C(d, 2)),
    the triangle upper bound being triangle.triangle_ub (every open pair added, capped by what
    the remaining cycle edges can create).
c* = 0 needs t now = 0. These are sound but LOOSE early on (every open pair counts as
addable), so expect more dead ends than for degree or triangle. Exact on finished states.
"""
from fractions import Fraction
from math import comb

import numpy as np

from .base import Filtration, open_pairs
from .triangle import triangle_ub, triangles


def clustering_of(t, deg) -> list:
    return [Fraction(0) if d < 2 else Fraction(2 * int(x), int(d) * (int(d) - 1))
            for x, d in zip(t, deg)]


class Clustering(Filtration):
    name = "clustering"

    def values(self, A):
        A = np.asarray(A, dtype=bool)
        return clustering_of(triangles(A), A.sum(1))

    def _feasible(self, c, t0, t1, d0, d1) -> bool:
        if c == 0:
            return t0 == 0
        for d in range(max(2, d0), d1 + 1):
            t = c * (d * (d - 1)) / 2
            if t.denominator == 1 and t0 <= t <= min(t1, comb(d, 2)):
                return True
        return False

    def ok(self, child, parent):
        O = open_pairs(child)
        t0 = triangles(child.adj)
        t1 = triangle_ub(child, O, t0)                    # all open pairs, capped by the cycle budget
        d0 = child.degree
        d1 = d0 + O.sum(1)
        return all(self._feasible(c, int(a), int(b), int(x), int(y))
                   for c, a, b, x, y in zip(child.sched.value, t0, t1, d0, d1))

    def bounds(self, s):                                  # loose interval, for the features
        O = open_pairs(s)
        t0 = triangles(s.adj)
        t1 = triangle_ub(s, O, t0)
        d1 = s.degree + O.sum(1)
        lb = [float(x) for x in clustering_of(t0, d1)]
        ub = [1.0 if (b > 0 and y >= 2) else 0.0 for b, y in zip(t1, d1)]
        return lb, ub

    def vscale(self):
        return 1.0
