"""Checks for pd_utils.py. torch-free; the gudhi cross-check runs where gudhi exists."""
import pathlib
import sys

import networkx as nx
import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from pd_construct import pd_utils as P  # noqa: E402

DATA = pathlib.Path(__file__).resolve().parents[3] / "data"


def random_graphs(seed=0, n_graphs=60):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_graphs):
        n = int(rng.integers(5, 25))
        kind = i % 3
        if kind == 0:
            G = nx.gnm_random_graph(n, int(rng.integers(n - 1, min(n * 3, n * (n - 1) // 2))), seed=int(rng.integers(1e6)))
        elif kind == 1:
            G = nx.random_labeled_tree(n, seed=int(rng.integers(1e6))) if hasattr(nx, "random_labeled_tree") else nx.random_tree(n, seed=int(rng.integers(1e6)))
        else:
            G = nx.connected_watts_strogatz_graph(n, 4, 0.3, seed=int(rng.integers(1e6)))
        out.append(nx.to_numpy_array(G))
    return out


def gfn_test_graphs(limit=200):
    """Adjacencies of the GFN's test splits that are present locally (torch needed)."""
    try:
        import torch
    except ImportError:
        return []
    out = []
    for p in sorted(DATA.glob("*/processed/test.pt")):
        data, slices = torch.load(p, weights_only=False) if "weights_only" in torch.load.__code__.co_varnames else torch.load(p)
        xs, es = slices["x"].tolist(), slices["edge_index"].tolist()
        for i in range(len(xs) - 1):
            n = xs[i + 1] - xs[i]
            ei = data["edge_index"][:, es[i]:es[i + 1]].numpy()
            A = np.zeros((n, n))
            A[ei[0], ei[1]] = 1
            out.append(A)
            if len(out) >= limit:
                return out
    return out


@pytest.mark.parametrize("A", random_graphs())
def test_compliant_with_own_pd_and_counts(A):
    pd0, pd1 = P.degree_pd(A)
    assert P.is_compliant(A, pd0, pd1)
    sched = P.schedule_from_pd(pd0, pd1)
    n = A.shape[0]
    assert sched.num_nodes == n
    assert P.num_edges(pd0, pd1) == int(A.sum()) // 2 == sched.num_edges
    assert sorted(P.target_degrees(sched).tolist()) == sorted(A.sum(1).astype(int).tolist())


@pytest.mark.parametrize("A", random_graphs(seed=1, n_graphs=30))
def test_residuals_zero_on_clean_graph_nonzero_after_noise(A):
    pd0, pd1 = P.degree_pd(A)
    sched = P.schedule_from_pd(pd0, pd1)
    # residuals need the schedule's vertex numbering (ascending degree)
    perm = np.argsort(A.sum(1), kind="stable")
    As = A[np.ix_(perm, perm)]
    r = P.residuals(As, sched)
    assert (r == 0).all(), r
    r2 = P.residuals(As, sched, pd0, pd1)
    assert (r2 == 0).all()
    # move half the edges at random: some residual must be non-zero unless the graph is tiny
    rng = np.random.default_rng(0)
    iu, iv = np.triu_indices(A.shape[0], 1)
    present = np.flatnonzero(As[iu, iv])
    absent = np.flatnonzero(As[iu, iv] == 0)
    k = len(present) // 2
    if k > 0 and len(absent) >= k:
        B = As.copy()
        for e in rng.choice(present, k, replace=False):
            B[iu[e], iv[e]] = B[iv[e], iu[e]] = 0
        for e in rng.choice(absent, k, replace=False):
            B[iu[e], iv[e]] = B[iv[e], iu[e]] = 1
        if not P.is_compliant(B, pd0, pd1):
            assert (P.residuals(B, sched) != 0).any()


def test_bottleneck_basic():
    A = random_graphs(seed=2, n_graphs=12)
    Ds = [P.degree_pd(a) for a in A]
    for D in Ds:
        assert P.bottleneck_pd(D, D) == 0.0
    for i in range(len(Ds)):
        for j in range(len(Ds)):
            dij = P.bottleneck_pd(Ds[i], Ds[j])
            assert dij == P.bottleneck_pd(Ds[j], Ds[i])
            assert dij >= 0
    # triangle inequality on finite values
    for i, j, k in [(0, 1, 2), (3, 4, 5), (6, 7, 8)]:
        dij, djk, dik = (P.bottleneck_pd(Ds[i], Ds[j]), P.bottleneck_pd(Ds[j], Ds[k]), P.bottleneck_pd(Ds[i], Ds[k]))
        if all(np.isfinite([dij, djk, dik])):
            assert dik <= dij + djk + 1e-9
    # essential-count mismatch -> inf (one vs two components)
    D1 = P.degree_pd(nx.to_numpy_array(nx.path_graph(5)))
    D2 = P.degree_pd(nx.to_numpy_array(nx.disjoint_union(nx.path_graph(3), nx.path_graph(2))))
    assert P.bottleneck(D1[0], D2[0]) == P.INF


def test_bottleneck_fallback_matches_gudhi():
    gudhi = pytest.importorskip("gudhi")
    rng = np.random.default_rng(3)
    for _ in range(50):
        a = rng.integers(0, 8, size=(int(rng.integers(0, 7)), 2)).astype(float)
        b = rng.integers(0, 8, size=(int(rng.integers(0, 7)), 2)).astype(float)
        a[:, 1] += a[:, 0] + 1
        b[:, 1] += b[:, 0] + 1
        g = float(gudhi.bottleneck_distance(a, b))
        assert abs(P._bottleneck_finite_exact(a.tolist(), b.tolist()) - g) < 1e-9


def test_gfn_test_graphs_match_gudhi_if_available():
    pytest.importorskip("gudhi")
    graphs = gfn_test_graphs()
    if not graphs:
        pytest.skip("no local GFN test splits / torch")
    from topo_gfn.utils.persistence import gudhi_persistence, check_match
    from topo_gfn.utils.filtrations import degree_filtration
    for A in graphs:
        pd0, pd1 = P.degree_pd(A)
        nt, et, _ = degree_filtration(nx.from_numpy_array(A != 0))
        g0, g1 = gudhi_persistence(nt, et)
        assert check_match(pd0, pd1, g0, g1, verbose=False)
        assert P.is_compliant(A, pd0, pd1)
