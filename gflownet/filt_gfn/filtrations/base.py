"""The filtration plug-in: ONE filtration defines the whole problem.

A user picks a filtration (``train.py --filtration <name>``). From the source graph the plug-in

1. computes its vertex values and ranks them into integer STAGES (``stages``);
2. builds that filtration's persistence diagram and, from it, the ``PDSchedule`` (vertex
   stages, merge / cycle quotas per stage) -- ``fit``;
3. supplies the VALUE-CONSISTENCY RULE that replaces the old degree capacity: a move is legal
   only if every vertex's intended value is still reachable in the state it leads to
   (``ok`` / ``legal``), and a finished graph is accepted only if every vertex's value equals
   its intended value (the rule is exact on finished states), which makes the diagram exact;
4. supplies the network inputs: node features (``node_features``) and the rows of ITS diagram
   (``pd_rows``).

Nothing else in the MDP (stages, quotas, merges before cycles, Stop, parents, P_B) depends on
the filtration. There is no stacking: one filtration, its own diagram, its own rule.

Vertex slots. The schedule numbers the vertices by ascending stage, so slot v has a fixed
intended value ``sched.value[v]`` (exact int / Fraction). The rule compares each slot with its
own intended value -- no multiset matching is needed, the diagram already fixes the multiset.

Soundness contract of ``bounds(s)`` -> (lb, ub): for EVERY finished state reachable from s, the
final value of every vertex v lies in [lb[v], ub[v]], and on a finished state lb == ub == the
value. Then the default rule ``lb <= intended <= ub`` (i) never removes a path to a graph with
the target diagram (pure pruning) and (ii) lets only such graphs finish. Loose bounds cost
completion rate (dead ends), never correctness. Checked exhaustively in tests/test_plugins.py.
"""
from __future__ import annotations

from collections import Counter

import networkx as nx
import numpy as np

from .pd import edges_of, lower_star_pd

N_COMMON = 5            # exists, is_new, component birth, component size, current stage


def adj_of(G: nx.Graph) -> np.ndarray:
    nodes = sorted(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    A = np.zeros((len(nodes), len(nodes)), dtype=bool)
    for u, v in G.edges():
        if u != v:
            A[idx[u], idx[v]] = A[idx[v], idx[u]] = True
    return A


def advance(s) -> None:
    """Skip stages whose quotas are spent (same as TopoEnv._advance)."""
    while s.k < s.sched.n and s.deaths_rem[s.k].sum() == 0 and s.cycles_rem[s.k] == 0:
        s.k += 1


def child_of(s, u: int, v: int, is_cycle: bool):
    """The state after adding edge (u, v), as TopoEnv.step builds it, without validation (the
    validation would call the rule again). For a merge the dying component is the younger
    one; both orientations of a tied merge give this same child."""
    from filt_gfn.actions import edge_code_of
    out = s.copy()
    if is_cycle:
        out.cycles_rem[s.k] -= 1
    else:
        _, cb = s.components()
        out.deaths_rem[s.k, int(max(cb[u], cb[v]))] -= 1
    out.adj[u, v] = out.adj[v, u] = True
    out.edge_code[u, v] = out.edge_code[v, u] = edge_code_of(s.k, is_cycle=is_cycle)
    advance(out)
    return out


def open_pairs(s) -> np.ndarray:
    """Pairs the MDP can still turn into edges, whatever the filtration: not adjacent and edge
    stage max(stage_u, stage_v) >= k (earlier stages are closed for good). Empty when done.
    A SUPERSET of every pair any completion adds; plug-ins shrink it with their own rule."""
    nt = s.sched.node_time
    N = len(nt)
    if s.done:
        return np.zeros((N, N), dtype=bool)
    return (~s.adj) & (np.maximum(nt[:, None], nt[None, :]) >= s.k) & ~np.eye(N, dtype=bool)


def common_features(s) -> np.ndarray:
    """(N, 5): the node features that do not depend on the filtration."""
    N = s.sched.num_nodes
    comp_id, cb = s.components()
    ids, counts = np.unique(comp_id[comp_id >= 0], return_counts=True)
    size_of = dict(zip(ids.tolist(), counts.tolist()))
    comp_size = np.array([size_of.get(int(c), 0) for c in comp_id], dtype=np.float32)
    scale = max(1.0, float(s.sched.n))
    return np.stack([
        s.exists.astype(np.float32),
        s.is_new.astype(np.float32),                             # born at the current stage
        np.where(cb >= 0, cb, -1).astype(np.float32) / scale,    # component birth
        comp_size / max(1.0, N),                                 # component size
        np.full(N, s.k / scale, dtype=np.float32),               # current stage
    ], axis=1)


class Filtration:
    """Base plug-in: a lower-star filtration by a vertex value read off the finished graph."""
    name = ""
    integer_stages = False      # True: stage = value itself (degree); False: dense rank
    num_node_features = 12      # 4 value columns + 5 common + 3 extras
    num_pd_features = 11        # see pd_rows
    values_fix_diagram = True   # right value in every slot => the target diagram

    def __init__(self):
        self.sched = None       # set by fit(): one plug-in instance per target
        self.target = None      # Counter (dim, birth value, death value | None)

    # ------------------------------------------------------------------ finished graphs
    def values(self, A: np.ndarray) -> list:
        """Exact value (int / Fraction) of every vertex of a FINISHED graph."""
        raise NotImplementedError

    def diagram_adj(self, A: np.ndarray) -> Counter:
        """The filtration's full diagram of a finished graph, in VALUES."""
        A = np.asarray(A, dtype=bool)
        return lower_star_pd(self.values(A), edges_of(A))

    def diagram(self, G: nx.Graph) -> Counter:
        return self.diagram_adj(adj_of(G))

    # ------------------------------------------------------------------ target
    def stage_map(self, vals: list) -> dict:
        """value -> integer stage. Dense rank of the distinct values, or the value itself."""
        if self.integer_stages:
            return {v: int(v) for v in set(vals)}
        return {v: i for i, v in enumerate(sorted(set(vals)))}

    def fit(self, G0: nx.Graph):
        """The target's PDSchedule, built from THIS filtration's diagram of the source graph.
        The fitted plug-in rides on it (``sched.filtration``), so every State of the target
        (sampler, loss, replay, look-ahead, inference) obeys the rule with no other wiring."""
        from filt_gfn.actions import PDSchedule
        from filt_gfn.utils.persistence import persistence_diagrams
        A0 = adj_of(G0)
        vals = self.values(A0)
        smap = self.stage_map(vals)
        nt = {v: smap[x] for v, x in enumerate(vals)}
        et = {(u, v): max(nt[u], nt[v]) for u, v in edges_of(A0)}
        sched = PDSchedule.from_pd(*persistence_diagrams(nt, et))
        inv = {st: x for x, st in smap.items()}
        sched.stage_value = inv                                   # stage -> exact value
        sched.value = [inv[int(t)] for t in sched.node_time]      # slot -> intended value
        sched.filtration = self
        self.sched, self.stage_of = sched, smap
        self.target = self.diagram_adj(A0)
        self._fit(A0)
        return sched

    def _fit(self, A0: np.ndarray) -> None:
        """Hook: whatever else the rule needs from the source graph's DIAGRAM."""

    def order(self, A: np.ndarray):
        """Stage of every vertex of a finished graph in any vertex order, or None if some
        value is not a target value (then the graph cannot have the target diagram)."""
        vals = self.values(np.asarray(A, dtype=bool))
        if any(x not in self.stage_of for x in vals):
            return None
        return np.array([self.stage_of[x] for x in vals], dtype=np.int64)

    def compliant(self, A: np.ndarray) -> bool:
        """Independent check on a finished graph (any vertex order): same diagram."""
        return self.diagram_adj(np.asarray(A, dtype=bool)) == self.target

    # ------------------------------------------------------------------ the rule
    def bounds(self, s):
        """(lb, ub): what each vertex's FINAL value can still be from state s (see the
        soundness contract in the module docstring), or None when no completion exists."""
        raise NotImplementedError

    def ok(self, child, parent) -> bool:
        """Q(child): every vertex's intended value is still reachable."""
        bd = self.bounds(child)
        if bd is None:
            return False
        lb, ub = bd
        return all(l <= x <= u for l, x, u in zip(lb, child.sched.value, ub))

    def prefilter(self, s, m: np.ndarray, is_cycle: bool) -> np.ndarray:
        """Hook: a cheap vectorised necessary condition, applied before children are built."""
        return m

    def legal(self, s, m: np.ndarray, is_cycle: bool) -> np.ndarray:
        """``m`` (the structural merge or cycle mask) AND Q(child). One child per unordered
        pair; cached on the state, keyed like the components cache."""
        if not m.any():
            return m
        m = self.prefilter(s, m, is_cycle)
        if not m.any():
            return m
        key = (s.k, int(s.adj.sum()))
        cache = getattr(s, "_rule_cache", None)
        if cache is None or cache[0] != key:
            cache = (key, {})
            s._rule_cache = cache
        keep = cache[1].get(bool(is_cycle))
        if keep is None:
            keep = np.zeros_like(m)
            iu, iv = np.nonzero(np.triu(m | m.T, 1))
            for u, v in zip(iu.tolist(), iv.tolist()):
                if self.ok(child_of(s, u, v, is_cycle), s):
                    keep[u, v] = keep[v, u] = True
            cache[1][bool(is_cycle)] = keep
        return m & keep

    def soft_violations(self, s) -> np.ndarray:
        """(N,) int: per endpoint, 1 if an edge at it breaks the rule now (relaxed mode)."""
        raise NotImplementedError(f"relaxed masks are not defined for {self.name!r}")

    def want_more(self, A: np.ndarray) -> np.ndarray:
        """(N,) preference for forcing edges onto a vertex when a dead end is forced to
        finish (sample.py): > 0 = still below its target. Default: no preference."""
        return np.ones(len(A), dtype=np.int64)

    # ------------------------------------------------------------------ network inputs
    def vscale(self) -> float:
        """Divisor that puts the values in about [0, 1]."""
        return max(1.0, float(max(abs(x) for x in self.sched.value)))

    def current(self, s) -> np.ndarray:
        """(N,) the value of every vertex in the CURRENT graph (floats)."""
        return np.array([float(x) for x in self.values(s.adj)], dtype=np.float32)

    def node_features(self, s) -> np.ndarray:
        """(N, num_node_features) float32.
        0 intended stage / n      1 current value         2 intended - current
        3 intended != current     4-8 common_features     9 intended value
        10 current degree / N     11 slack above: upper bound - intended (0 if unknown)
        Values in columns 1, 2, 9, 11 are divided by vscale()."""
        sched = s.sched
        N = sched.num_nodes
        sc = self.vscale()
        want = np.array([float(x) for x in sched.value], dtype=np.float32)
        cur = self.current(s)
        bd = self.bounds(s)
        up = (np.zeros(N, np.float32) if bd is None else
              np.array([min(float(u), 4.0 * sc) for u in bd[1]], dtype=np.float32) - want)
        first = np.stack([sched.node_time.astype(np.float32) / max(1.0, float(sched.n)),
                          cur / sc, (want - cur) / sc, (want != cur).astype(np.float32)], axis=1)
        last = np.stack([want / sc, s.degree.astype(np.float32) / max(1.0, N), up / sc], axis=1)
        return np.concatenate([first, common_features(s), last], axis=1).astype(np.float32)

    def pd_rows(self, s) -> np.ndarray:
        """(P, num_pd_features) float32: THIS filtration's diagram, one row per point.
        0 birth stage / n   1 death stage / n   2 persistence (stages)   [0 when essential]
        3 finite H0   4 essential H0   5 H1   6 served (the event has happened in s)
        7 birth value   8 death value (0 when essential)   [divided by vscale()]
        9 homology dimension / 3 for dims >= 2 (0 otherwise)
        10 settled: the point is final (= served, except where a plug-in says otherwise)"""
        from filt_gfn.actions import pd_points_base
        base = pd_points_base(s)                           # (P, 7), stages
        out = np.zeros((base.shape[0], self.num_pd_features), dtype=np.float32)
        out[:, :7] = base
        st = self._pd_value_cols()
        out[:, 7], out[:, 8] = st[0], st[1]
        out[:, 10] = base[:, 6]
        return out

    def _pd_value_cols(self):
        cache = getattr(self, "_pdv", None)
        if cache is None:
            from filt_gfn.actions import _pd_static
            st = _pd_static(self.sched)
            sv, sc = self.sched.stage_value, self.vscale()
            val = lambda t: float(sv[int(t)]) / sc                      # noqa: E731
            b = ([val(t) for t in st["fin_b"]] + [val(t) for t in st["inf_b"]]
                 + [val(t) for t in st["cyc_k"]])
            d = ([val(t) for t in st["fin_d"]] + [0.0] * (len(st["inf_b"]) + len(st["cyc_k"])))
            cache = self._pdv = (np.array(b, np.float32), np.array(d, np.float32))
        return cache

    def __getstate__(self):                # plug-ins ride on PDSchedule; keep them picklable
        d = dict(self.__dict__)
        d.pop("_pdv", None)
        for c in ("_cert_memo", "_search_memo"):     # degree --feasibility exact: search caches
            d.pop(c, None)
        return d
