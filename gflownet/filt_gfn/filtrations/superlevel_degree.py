"""Degree, superlevel (upper-star): h(v) = -deg v, so HIGH-degree vertices enter first and the
diagram records how the hubs connect. Stage = rank of -degree.

Rule: the degree capacity (deg <= intended degree) plus a look-ahead that the original
low-degree-first order did not need: a hub born early must still be able to fill its
remaining capacity from the pairs that are still open (cap(v) <= open pairs at v). Both are
valid bounds on the final degree, and on a finished state they force deg == intended.
"""
import numpy as np

from .degree import DegreeRule


class SuperlevelDegree(DegreeRule):
    name = "superlevel_degree"
    lookahead_ub = True

    def values(self, A):
        return [-int(x) for x in np.asarray(A, dtype=bool).sum(1)]

    def intended_degree(self):
        return np.array([-int(x) for x in self.sched.value], dtype=np.int64)

    def vscale(self):
        return max(1.0, float(self.D.max()))

    def bounds(self, s):                       # in VALUES (= -degree): lb <= -D <= ub
        lo, hi = super().bounds(s)
        return -hi, -lo
