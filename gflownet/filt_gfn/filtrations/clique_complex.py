"""Clique (flag) complex over the degree function: every clique is a simplex, its value the
largest degree among its vertices. ONE filtration, one diagram: H0 (how components merge),
H1 with finite deaths (a cycle dies when triangles fill it) and every higher dimension.

Its vertex function is the degree, so the stage of a vertex is its degree and its rule set is
  * the degree capacity (deg <= intended degree; exact at the end), and
  * the clique closure rule: the flag-complex diagram (dims >= 1, zero-persistence points
    kept) of the CLOSED stages equals the target's truncated there. Completed stages never
    change again, so this is exact at the end of every stage; and inside the running stage k
      - budget:     rank d2(current graph) <= F_k = target H1 classes dead by k  (never fill
                    more cycles than the target fills by k);
      - look-ahead: F_k - rank d2(current) <= the most triangles the stage's remaining CYCLE
                    edges can still create (each new triangle is charged to its last edge; a
                    merge never completes one; a cycle edge completes at most its
                    common-neighbour count in graph + open pairs).
The number of H1 points born at stage k equals the number of cycle edges of stage k, so the
schedule (merge / cycle quotas) is read off this one diagram.
"""
from collections import Counter

import numpy as np

from .base import open_pairs
from .degree import Degree
from .pd import edges_of, flag_pd, lower_star_pd, rank_d2, truncate


class CliqueComplex(Degree):
    name = "clique_complex"
    num_pd_features = 11
    values_fix_diagram = False    # the degrees fix H0 only; dims >= 1 need the closure rule

    def diagram_adj(self, A):
        A = np.asarray(A, dtype=bool)
        deg = [int(x) for x in A.sum(1)]
        out = Counter({p: m for p, m in lower_star_pd(deg, edges_of(A)).items() if p[0] == 0})
        out.update(flag_pd(A, range(len(A)), deg))
        return out

    def _fit(self, A0):
        super()._fit(A0)
        sched = self.sched
        self.flag = Counter({p: m for p, m in self.target.items() if p[0] >= 1})
        born = Counter()
        for (dim, b, d), m in self.flag.items():
            if dim == 1:
                born[b] += m
        assert all(born.get(k, 0) == int(c) for k, c in enumerate(sched.cycles)), \
            "H1 births of the clique complex must equal the cycle quotas"
        # F_k: target H1 classes dead by stage k
        self.fill = [sum(m for (dim, b, d), m in self.flag.items()
                         if dim == 1 and d is not None and d <= k) for k in range(sched.n + 1)]
        rows = sorted(((dim, b, d) for (dim, b, d), m in self.flag.items() for _ in range(m)),
                      key=lambda p: (p[0], p[1], p[2] is None, p[2] or 0))
        self.h1 = [(b, d) for dim, b, d in rows if dim == 1]
        self.hi = [(dim, b, d) for dim, b, d in rows if dim >= 2]

    def ok(self, child, parent):
        if not self.degree_ok(child):
            return False
        nt = child.sched.node_time
        if child.done or child.k > parent.k:                    # a stage just closed
            K = child.sched.n if child.done else child.k - 1
            keep = nt <= K
            A = child.adj & keep[:, None] & keep[None, :]
            cur = flag_pd(A, np.flatnonzero(keep).tolist(), [int(x) for x in nt])
            if cur != truncate(self.flag, K):
                return False
        if child.done:
            return True
        need = self.fill[child.k] - rank_d2(child.adj)
        if need < 0:
            return False                                        # budget
        if need > 0:                                            # look-ahead
            r = int(child.cycles_rem[child.k])          # a merge never completes a triangle
            O = self.degree_open(child) & (np.maximum(nt[:, None], nt[None, :]) == child.k)
            B = (child.adj | O).astype(np.int64)
            c = np.sort((B @ B)[np.triu(O, 1)])[::-1]
            if need > int(c[:r].sum()):
                return False
        return True

    def pd_rows(self, s):
        """H0 rows as in the base layout; one row per H1 point WITH its death (finite when a
        triangle fills the cycle); one row per point of dimension >= 2.
        served (6): H0 as usual; H1 = its cycle edge is placed (lowest ranks of a birth stage
        first); dim >= 2 = born in a closed stage. settled (10): the point is final -- its
        death lies in a closed stage (the closure rule makes this a function of the closed
        stage K alone), or it is essential and served."""
        from filt_gfn.actions import _pd_static, pd_points_base
        sched = s.sched
        st = _pd_static(sched)
        base = pd_points_base(s)
        n0 = st["sl_cyc"].start
        scale = max(1.0, float(sched.n))
        K = sched.n if s.done else s.k - 1
        out = np.zeros((n0 + len(self.h1) + len(self.hi), self.num_pd_features), np.float32)
        out[:n0, :7] = base[:n0]
        out[:n0, 7], out[:n0, 8] = out[:n0, 0], out[:n0, 1]     # value = stage = degree
        out[:n0, 10] = base[:n0, 6]
        placed = sched.cycles - s.cycles_rem
        seen = Counter()
        i = n0
        for b, d in self.h1:
            served = seen[b] < placed[b]
            seen[b] += 1
            dead = d is not None and d <= K
            out[i, 0] = out[i, 7] = b / scale
            if d is not None:
                out[i, 1] = out[i, 8] = d / scale
                out[i, 2] = (d - b) / scale
            out[i, 5], out[i, 6] = 1.0, served
            out[i, 10] = dead or (d is None and served)
            i += 1
        for dim, b, d in self.hi:
            out[i, 0] = out[i, 7] = b / scale
            if d is not None:
                out[i, 1] = out[i, 8] = d / scale
                out[i, 2] = (d - b) / scale
            out[i, 9] = min(dim, 3) / 3.0
            out[i, 6] = b <= K
            out[i, 10] = (d is not None and d <= K) or (d is None and b <= K)
            i += 1
        return out
