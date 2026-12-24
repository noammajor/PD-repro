"""Degree-filtration persistence diagrams and exact PD compliance (torch-free).

Snapshot of topo_gfn.utils.filtrations.degree_filtration, topo_gfn.utils.persistence.persistence_diagrams
and pd_construct.pd_utils.{degree_pd, pd_key, is_compliant}, so the evaluation measures compliance with
exactly the function every method in the comparison uses, without importing either package.

A diagram is a pair (pd0, pd1) of lists of (birth, death); death is inf for the surviving component
and for every H1 class (a graph is a 1-complex, cycles never die). Births / deaths are integer degrees.
"""
from __future__ import annotations

import networkx as nx
import numpy as np


def degree_filtration(G: nx.Graph):
    """node time = degree, edge time = max of its endpoints' times (not compacted)."""
    node_time = dict(G.degree())
    edge_time = {(min(u, v), max(u, v)): max(node_time[u], node_time[v]) for u, v in G.edges()}
    n_steps = max(node_time.values()) + 1 if node_time else 0
    return node_time, edge_time, n_steps


class _UF:
    """Union-find with birth tracking; elder rule on merge (smaller birth survives)."""

    def __init__(self):
        self.parent, self.born = {}, {}

    def add(self, x, birth):
        if x not in self.parent:
            self.parent[x] = x
            self.born[x] = birth

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return None
        if self.born[rx] < self.born[ry]:
            rx, ry = ry, rx
        dying = self.born[rx]
        self.parent[rx] = ry
        del self.born[rx]
        return dying


def persistence_diagrams(node_time: dict, edge_time: dict):
    events = [(t, 0, v) for v, t in node_time.items()] + [(t, 1, e) for e, t in edge_time.items()]
    events.sort(key=lambda x: (x[0], x[1]))
    uf, pd0, pd1 = _UF(), [], []
    for t, dim, s in events:
        if dim == 0:
            uf.add(s, birth=t)
        else:
            d = uf.union(*s)
            if d is None:
                pd1.append((t, float("inf")))
            else:
                pd0.append((d, t))
    for _, b in uf.born.items():
        pd0.append((b, float("inf")))
    return pd0, pd1


def degree_pd(adj):
    """(pd0, pd1) of the graph with adjacency ``adj`` (array-like, nonzero = edge)."""
    A = np.asarray(adj) != 0
    G = nx.from_numpy_array(A)
    nt, et, _ = degree_filtration(G)
    pd0, pd1 = persistence_diagrams(nt, et)
    return sorted(pd0), sorted(pd1)


def pd_key(pd0, pd1):
    return tuple(sorted(map(tuple, pd0))), tuple(sorted(map(tuple, pd1)))


def is_compliant(adj, pd0, pd1) -> bool:
    """Exact equality of degPD(adj) with (pd0, pd1)."""
    return pd_key(*degree_pd(adj)) == pd_key(pd0, pd1)
