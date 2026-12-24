"""Exact persistence diagrams used by the filtrations and their masks.

A diagram is a ``Counter`` of points ``(dim, birth, death)``; ``death`` is ``None`` for an
essential class. Zero-persistence points ``(b, b)`` are KEPT (the convention the masks need:
the vertex-value masks match one target value per vertex, which only the full diagram fixes).
Values may be ints or ``Fraction``s; never floats, so equality is exact.
"""
from __future__ import annotations

from collections import Counter

import numpy as np


def edges_of(A: np.ndarray) -> list:
    iu, iv = np.nonzero(np.triu(np.asarray(A, dtype=bool), 1))
    return list(zip(iu.tolist(), iv.tolist()))


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        p = self.p
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x


def _sweep(born: list, wedges: list) -> Counter:
    """Union-find sweep. ``born[v]`` vertex values, ``wedges`` = [(value, u, v)]. Elder rule."""
    uf = _UF(len(born))
    born = list(born)
    out = Counter()
    for t, u, v in sorted(wedges, key=lambda z: z[0]):
        a, b = uf.find(u), uf.find(v)
        if a == b:
            out[(1, t, None)] += 1
            continue
        if born[a] > born[b]:
            a, b = b, a                          # a is the elder
        out[(0, born[b], t)] += 1
        uf.p[b] = a
    for r in {uf.find(x) for x in range(len(born))}:
        out[(0, born[r], None)] += 1
    return out


def lower_star_pd(vals: list, edges: list) -> Counter:
    """H0 and H1 of a graph's lower-star filtration (edge value = max of its endpoints)."""
    return _sweep(vals, [(max(vals[u], vals[v]), u, v) for u, v in edges])


NEG_INF = float("-inf")


def edge_pd(n: int, evals: dict, vertex_time: str = "min") -> Counter:
    """H0 and H1 of an edge filtration. ``vertex_time``: "min" = a vertex appears with its
    lowest incident edge (isolated vertices at -inf); "const" = every vertex at -inf."""
    born = [NEG_INF] * n
    if vertex_time == "min":
        for (u, v), w in evals.items():
            for x in (u, v):
                born[x] = w if born[x] == NEG_INF else min(born[x], w)
    elif vertex_time != "const":
        raise ValueError(vertex_time)
    return _sweep(born, [(w, u, v) for (u, v), w in evals.items()])


def cliques(A: np.ndarray, verts) -> list:
    """Every clique (as a sorted tuple) of the graph induced on ``verts``; no size cap."""
    A = np.asarray(A, dtype=bool)
    vs = sorted(int(v) for v in verts)
    vset = set(vs)
    nbr = {v: {int(w) for w in np.flatnonzero(A[v]) if int(w) in vset} for v in vs}
    out = []

    def ext(c, cand):
        out.append(tuple(c))
        for w in sorted(cand):
            ext(c + [w], {x for x in cand if x > w and x in nbr[w]})

    for v in vs:
        ext([v], {w for w in nbr[v] if w > v})
    return out


def flag_pd(A: np.ndarray, verts, val) -> Counter:
    """Dims >= 1 of the flag (clique) complex of the graph induced on ``verts``, lower-star by
    ``val`` (simplex value = max over its vertices), Z2 coefficients, zero-persistence points
    kept. The full clique complex is used (no dimension cap), so every dimension is exact."""
    simp = sorted(((max(val[x] for x in c), len(c) - 1, c) for c in cliques(A, verts)),
                  key=lambda t: (t[0], t[1], t[2]))
    index = {s[2]: i for i, s in enumerate(simp)}
    owner, reduced, pair_of, neg = {}, {}, {}, set()
    for j, (_, dim, c) in enumerate(simp):
        if dim == 0:
            continue
        col = 0
        for m in range(len(c)):
            col ^= 1 << index[c[:m] + c[m + 1:]]
        while col:
            p = col.bit_length() - 1
            if p in owner:
                col ^= reduced[owner[p]]
            else:
                break
        if col:
            p = col.bit_length() - 1
            owner[p], reduced[j] = j, col
            neg.add(j)
            pair_of[p] = j
    out = Counter()
    for i, (v, dim, _) in enumerate(simp):
        if dim == 0 or i in neg:
            continue
        out[(dim, v, simp[pair_of[i]][0] if i in pair_of else None)] += 1
    return out


def truncate(pd: Counter, a) -> Counter:
    """The diagram of the filtration stopped at value ``a``: points born after ``a`` dropped,
    deaths after ``a`` become essential. Zero-persistence points are kept."""
    out = Counter()
    for (dim, b, d), m in pd.items():
        if b <= a:
            out[(dim, b, d if (d is not None and d <= a) else None)] += m
    return out


def rank_d2(A: np.ndarray) -> int:
    """Z2 rank of the boundary map triangles -> edges of the whole graph."""
    A = np.asarray(A, dtype=bool)
    eidx = {e: i for i, e in enumerate(edges_of(A))}
    basis, r = {}, 0
    for (u, v), _ in eidx.items():
        for w in np.flatnonzero(A[u] & A[v]):
            w = int(w)
            if w <= v:
                continue
            x = (1 << eidx[(u, v)]) | (1 << eidx[(u, w)]) | (1 << eidx[(v, w)])
            while x:
                h = x.bit_length() - 1
                if h in basis:
                    x ^= basis[h]
                else:
                    basis[h] = x
                    r += 1
                    break
    return r
