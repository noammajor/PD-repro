"""Degree, lower-star: f(v) = deg v. Stage = the degree itself (not ranked), so this plug-in
is the original topo_gfn MDP bit for bit: same schedule, same masks, same network inputs.

Rule: an edge may only touch vertices still below their intended degree (capacity > 0). The
edge count fixed by the diagram equals half the degree sum, so on a finished state every
capacity is exactly 0 -- no upper-bound check is needed, and none is made (the original rule).

``DegreeRule`` is shared by the other filtrations whose value is the degree (superlevel
degree, clique complex): ``intended_degree`` says what degree slot v must end with.
"""
import numpy as np

from .base import Filtration, common_features, open_pairs


class DegreeRule(Filtration):
    """Capacity rule on an intended degree per slot; vectorised (no children are built)."""
    lookahead_ub = False          # also require: remaining capacity <= open pairs at the vertex

    def intended_degree(self) -> np.ndarray:
        raise NotImplementedError

    def _fit(self, A0):
        self.D = np.asarray(self.intended_degree(), dtype=np.int64)

    def capacity(self, s) -> np.ndarray:
        return self.D - s.degree

    def prefilter(self, s, m, is_cycle):
        has = self.capacity(s) > 0
        return m & has[:, None] & has[None, :]

    def degree_open(self, s) -> np.ndarray:
        """Open pairs whose endpoints both still have capacity."""
        has = self.capacity(s) > 0
        return open_pairs(s) & has[:, None] & has[None, :]

    def bounds(self, s):
        deg = s.degree
        return deg, deg + self.degree_open(s).sum(1)

    def degree_ok(self, child) -> bool:
        cap = self.capacity(child)
        if (cap < 0).any():
            return False
        return (not self.lookahead_ub) or bool((cap <= self.degree_open(child).sum(1)).all())

    def ok(self, child, parent):
        return self.degree_ok(child)

    def legal(self, s, m, is_cycle):
        if not self.lookahead_ub and type(self).ok is DegreeRule.ok:
            return self.prefilter(s, m, is_cycle)             # the whole rule, vectorised
        return super().legal(s, m, is_cycle)

    def soft_violations(self, s):
        return (self.capacity(s) <= 0).astype(np.int64)

    def want_more(self, A):
        return self.D - np.asarray(A, dtype=bool).sum(1)


class Degree(DegreeRule):
    name = "degree"
    integer_stages = True
    num_node_features = 9         # the original layout: old checkpoints load unchanged
    num_pd_features = 7
    # --feasibility: "off" (default, the original rule) | "exact" (also drop every move whose
    # child fails the sound multi-step test of filtrations/feasibility.py). Set per fitted
    # plug-in by train.load_targets; plug-ins unpickled from before the flag read "off".
    feasibility = "off"
    _in_feas = False              # inside the test's own search: capacity rule only

    def legal(self, s, m, is_cycle):
        if self.feasibility == "off" or self._in_feas:
            return super().legal(s, m, is_cycle)
        from .base import child_of
        from .feasibility import feasible
        m = self.prefilter(s, m, is_cycle)
        if not m.any():
            return m
        key = (s.k, int(s.adj.sum()))
        cache = getattr(s, "_feas_cache", None)
        if cache is None or cache[0] != key:
            cache = (key, {})
            s._feas_cache = cache
        keep = cache[1].get(bool(is_cycle))
        if keep is None:
            from .feasibility import certificate
            F = certificate(self, s)                    # s's own solution: children repair it
            keep = np.zeros_like(m)
            iu, iv = np.nonzero(np.triu(m | m.T, 1))
            for u, v in zip(iu.tolist(), iv.tolist()):
                if feasible(self, child_of(s, u, v, is_cycle), (F, (u, v))):
                    keep[u, v] = keep[v, u] = True
            cache[1][bool(is_cycle)] = keep
        return m & keep

    def values(self, A):
        return [int(x) for x in np.asarray(A, dtype=bool).sum(1)]

    def intended_degree(self):
        return self.sched.node_time

    def node_features(self, s):
        scale = max(1.0, float(s.sched.n))
        nt = s.sched.node_time.astype(np.float32)
        deg = s.degree.astype(np.float32)
        cap = self.capacity(s).astype(np.float32)
        first = np.stack([nt / scale, deg / scale, cap / scale, (cap > 0).astype(np.float32)], axis=1)
        return np.concatenate([first, common_features(s)], axis=1).astype(np.float32)

    def pd_rows(self, s):
        from filt_gfn.actions import pd_points_base
        return pd_points_base(s)
