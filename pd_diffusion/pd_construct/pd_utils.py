"""Degree-filtration persistence diagrams: computation, schedules, compliance, bottleneck.

Pure numpy / networkx (torch-free), so it runs anywhere. The PD code is
the GFlowNet's (`topo_gfn.utils.persistence`, `topo_gfn.utils.filtrations`), so every method
in the comparison measures compliance with the same function.

A diagram is a pair (pd0, pd1) of lists of (birth, death); death is ``inf`` for the component
that survives and for every H1 class (a graph is a 1-complex, so cycles never die). Births and
deaths are integer degrees.
"""
from __future__ import annotations

import math

import networkx as nx
import numpy as np

from . import PD_GRAPH_GEN  # noqa: F401  (sets sys.path for topo_gfn)
from topo_gfn.actions import PDSchedule
from topo_gfn.utils.filtrations import degree_filtration
from topo_gfn.utils.persistence import persistence_diagrams

INF = float("inf")


# ---------------------------------------------------------------------------
# diagrams
# ---------------------------------------------------------------------------

def degree_pd(adj) -> tuple[list, list]:
    """(pd0, pd1) of the graph with adjacency ``adj`` (any array-like, nonzero = edge)."""
    A = np.asarray(adj) != 0
    G = nx.from_numpy_array(A)
    nt, et, _ = degree_filtration(G)
    pd0, pd1 = persistence_diagrams(nt, et)
    return sorted(pd0), sorted(pd1)


def pd_key(pd0, pd1) -> tuple:
    """Canonical, hashable form of a diagram (multisets of points)."""
    return tuple(sorted(map(tuple, pd0))), tuple(sorted(map(tuple, pd1)))


def is_compliant(adj, pd0, pd1) -> bool:
    """Exact equality of degPD(adj) with (pd0, pd1)."""
    return pd_key(*degree_pd(adj)) == pd_key(pd0, pd1)


# ---------------------------------------------------------------------------
# what a diagram fixes about the graph
# ---------------------------------------------------------------------------

def schedule_from_pd(pd0, pd1) -> PDSchedule:
    """The GFlowNet's schedule: births = target degrees, deaths[k, b], cycles[k]."""
    return PDSchedule.from_pd(list(pd0), list(pd1))


def target_degrees(sched: PDSchedule) -> np.ndarray:
    """f(v): intended final degree of vertex v (vertices numbered by ascending birth)."""
    return sched.node_time.copy()


def num_edges(pd0, pd1) -> int:
    """Edges of every compliant graph: one per finite H0 death, one per H1 birth."""
    return sum(1 for _, d in pd0 if d != INF) + len(pd1)


def stage_matrix(f: np.ndarray) -> np.ndarray:
    """stage(u, v) = max(f(u), f(v)): the filtration time an edge (u, v) would enter at."""
    return np.maximum(f[:, None], f[None, :])


def pd_counts(pd0, pd1, K: int) -> dict:
    """Per-stage targets for k = 0..K: slots m_k, components alive cc_k, cycles born cy_k."""
    m = np.zeros(K + 1, dtype=np.int64)
    cc = np.zeros(K + 1, dtype=np.int64)
    cy = np.zeros(K + 1, dtype=np.int64)
    for b, d in pd0:
        b = int(b)
        if d != INF:
            m[int(d)] += 1
            cc[b:int(d)] += 1          # alive at k for b <= k < d
        else:
            cc[b:] += 1
    for b, _ in pd1:
        m[int(b)] += 1
        cy[int(b):] += 1
    return {"m": m, "cc": cc, "cy": cy}


def stage_stats(adj, f: np.ndarray, K: int) -> dict:
    """Per-stage facts about a graph H under target degrees f, for k = 0..K:
    used_k (edges of stage exactly k), comp_k (#components of H_k, the subgraph induced on
    {v : f(v) <= k}), beta1_k (independent cycles of H_k)."""
    A = np.asarray(adj) != 0
    N = A.shape[0]
    st = stage_matrix(f)
    iu, iv = np.triu_indices(N, 1)
    e_sel = A[iu, iv]
    used = np.bincount(st[iu, iv][e_sel], minlength=K + 1)[: K + 1]
    comp = np.zeros(K + 1, dtype=np.int64)
    beta1 = np.zeros(K + 1, dtype=np.int64)
    G = nx.from_numpy_array(A)
    for k in range(K + 1):
        Vk = [v for v in range(N) if f[v] <= k]
        if not Vk:
            continue
        Hk = G.subgraph(Vk)
        c = nx.number_connected_components(Hk)
        comp[k] = c
        beta1[k] = Hk.number_of_edges() - len(Vk) + c
    return {"used": used, "comp": comp, "beta1": beta1}


def residuals(adj, sched: PDSchedule, pd0=None, pd1=None) -> np.ndarray:
    """(K+1, 3) int: [m_k - used_k, comp_k - cc_k, cy_k - beta1_k]; all zero iff the per-stage
    counts of H match the diagram's (in particular zero on every compliant graph)."""
    K = sched.n
    f = sched.node_time
    if pd0 is None:
        m = sched.deaths.sum(axis=1) + sched.cycles
        cc = np.zeros(K + 1, dtype=np.int64)
        for b in f:
            cc[int(b):] += 1
        for k in range(K + 1):                 # deaths at d remove a component for all j >= d
            cc[k:] -= int(sched.deaths[k].sum())
        cy = np.cumsum(sched.cycles)
    else:
        c = pd_counts(pd0, pd1, K)
        m, cc, cy = c["m"], c["cc"], c["cy"]
    s = stage_stats(adj, f, K)
    return np.stack([m - s["used"], s["comp"] - cc, cy - s["beta1"]], axis=1)


# ---------------------------------------------------------------------------
# bottleneck distance
# ---------------------------------------------------------------------------

def _split(pd):
    fin = [(float(b), float(d)) for b, d in pd if d != INF]
    ess = sorted(float(b) for b, d in pd if d == INF)
    return fin, ess


def _bottleneck_finite(a: list, b: list) -> float:
    """Exact bottleneck between finite point sets, diagonal projections allowed:
    gudhi where installed, else the exact pure-python version below."""
    try:
        import gudhi
        d = float(gudhi.bottleneck_distance(np.array(a, dtype=float).reshape(-1, 2),
                                            np.array(b, dtype=float).reshape(-1, 2)))
        # gudhi returns a denormal (~1e-308) for identical diagrams; births and deaths are integer
        # degrees, so any distance below 1e-9 is exactly 0
        return 0.0 if d < 1e-9 else d
    except ImportError:
        return _bottleneck_finite_exact(a, b)


def _bottleneck_finite_exact(a: list, b: list) -> float:
    """Binary search over the candidate costs with a perfect-matching test (small diagrams)."""
    na, nb = len(a), len(b)
    if na == 0 and nb == 0:
        return 0.0
    diag_a = [abs(d - bb) / 2 for bb, d in a]
    diag_b = [abs(d - bb) / 2 for bb, d in b]
    cost = np.zeros((na + nb, na + nb))
    for i, (b1, d1) in enumerate(a):
        for j, (b2, d2) in enumerate(b):
            cost[i, j] = max(abs(b1 - b2), abs(d1 - d2))
        cost[i, nb:] = diag_a[i]                 # a_i -> diagonal (any of nb .. slots)
    for j in range(nb):
        cost[na:, j] = diag_b[j]                 # diagonal -> b_j
    cost[na:, nb:] = 0.0                         # diagonal -> diagonal
    cands = np.unique(cost)

    def feasible(t):
        g = nx.Graph()
        L = [("L", i) for i in range(na + nb)]
        R = [("R", j) for j in range(na + nb)]
        g.add_nodes_from(L, bipartite=0)
        g.add_nodes_from(R, bipartite=1)
        ii, jj = np.nonzero(cost <= t)
        g.add_edges_from((("L", int(i)), ("R", int(j))) for i, j in zip(ii, jj))
        M = nx.bipartite.maximum_matching(g, top_nodes=L)
        return len(M) // 2 == na + nb

    lo, hi = 0, len(cands) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if feasible(cands[mid]):
            hi = mid
        else:
            lo = mid + 1
    return float(cands[lo])


def bottleneck(pd_a, pd_b) -> float:
    """Exact bottleneck distance between two diagrams of one homology dimension.
    Finite points: the usual bottleneck (diagonal projections allowed). Essential points
    (death = inf) match only among themselves, by sorted births; a different number of
    essential points makes the distance ``inf``."""
    fa, ea = _split(pd_a)
    fb, eb = _split(pd_b)
    if len(ea) != len(eb):
        return INF
    d_ess = max((abs(x - y) for x, y in zip(ea, eb)), default=0.0)
    return max(_bottleneck_finite(fa, fb), d_ess)


def bottleneck_pd(D_a: tuple, D_b: tuple) -> float:
    """Bottleneck over both dimensions: max(bottleneck(pd0), bottleneck(pd1))."""
    return max(bottleneck(D_a[0], D_b[0]), bottleneck(D_a[1], D_b[1]))


def bottleneck_to_target(adj, pd0, pd1) -> float:
    return bottleneck_pd(degree_pd(adj), (pd0, pd1))
