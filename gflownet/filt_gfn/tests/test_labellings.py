"""actions.log_labellings counts the MDP's finished states of a graph exactly.

A finished state is (adjacency, merge/cycle record). For small diagrams every legal move sequence
is enumerated depth-first and the distinct records of each graph are counted; the formula
(product over timesteps of spanning-forest counts, by the matrix-tree theorem) must match.
Also: the three worked examples (triangle 3, square + diagonal 8, two-stage graph 2), invariance
to vertex order, and the reward flag.

    python tests/test_labellings.py        (or pytest)
"""
import importlib.util
import math
import pathlib
import sys
from collections import defaultdict

import networkx as nx
import numpy as np

PKG = pathlib.Path(__file__).resolve().parents[1]
if "filt_gfn" not in sys.modules:                      # load the package by path when it is not importable
    try:
        import filt_gfn  # noqa: F401
    except ImportError:
        spec = importlib.util.spec_from_file_location("filt_gfn", PKG / "__init__.py",
                                                      submodule_search_locations=[str(PKG)])
        mod = importlib.util.module_from_spec(spec)
        sys.modules["filt_gfn"] = mod
        spec.loader.exec_module(mod)

from filt_gfn.actions import (GraphAction, GraphActionType, PDSchedule, cycle_mask,  # noqa: E402
                              log_labellings, merge_mask)
from filt_gfn.env import TopoEnv  # noqa: E402
from filt_gfn.utils.filtrations import degree_filtration  # noqa: E402
from filt_gfn.utils.persistence import persistence_diagrams  # noqa: E402


def sched_of(G):
    nt, et, _ = degree_filtration(G)
    return PDSchedule.from_pd(*persistence_diagrams(nt, et))


def finished_states(env):
    """{adjacency bytes: set of edge-code bytes} over every reachable finished state."""
    seen, out = set(), defaultdict(set)
    stack = [env.new()]
    while stack:
        s = stack.pop()
        key = (s.adj.tobytes(), s.edge_code.tobytes())
        if key in seen:
            continue
        seen.add(key)
        if s.done:
            out[s.adj.tobytes()].add(s.edge_code.tobytes())
            continue
        mm, cm = merge_mask(s), cycle_mask(s)
        for u, v in zip(*np.nonzero(mm)):
            stack.append(env.step(s, GraphAction(GraphActionType.Merge, int(u), int(v))))
        for u, v in zip(*np.nonzero(np.triu(cm, 1))):
            stack.append(env.step(s, GraphAction(GraphActionType.Cycle, int(u), int(v))))
    return out


def count_matches(G):
    sched = sched_of(G)
    n = sched.num_nodes
    terms = finished_states(TopoEnv(sched))
    assert terms, "diagram has no finished state"
    for ab, codes in terms.items():
        A = np.frombuffer(ab, dtype=bool).reshape(n, n)
        got = math.exp(log_labellings(A, sched.node_time))
        assert round(got) == len(codes) and abs(got - len(codes)) < 1e-6 * len(codes), (got, len(codes))
    return [len(c) for c in terms.values()]


def test_worked_examples():
    assert count_matches(nx.cycle_graph(3)) == [3]
    assert count_matches(nx.Graph([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])) == [8]
    assert count_matches(nx.Graph([("a", "b"), ("a", "c"), ("b", "c"), ("c", "d")])) == [2]


def test_tree_has_one_labelling():
    G = nx.random_labeled_tree(9, seed=3) if hasattr(nx, "random_labeled_tree") else nx.random_tree(9, seed=3)
    A = nx.to_numpy_array(G, nodelist=sorted(G, key=G.degree)) > 0
    assert abs(log_labellings(A, np.sort([d for _, d in G.degree()]))) < 1e-9   # every edge is a merge


def test_matches_exhaustive_enumeration():
    rng = np.random.default_rng(1)
    checked = 0
    while checked < 12:
        n = int(rng.integers(5, 8))
        G = nx.gnp_random_graph(n, 0.5, seed=int(rng.integers(1_000_000_000)))
        if G.number_of_edges() == 0 or G.number_of_edges() > 10:
            continue
        count_matches(G)                         # also covers disconnected graphs
        checked += 1


def test_vertex_order_invariant():
    G = nx.gnp_random_graph(14, 0.35, seed=7)
    order = sorted(G, key=G.degree)
    A = nx.to_numpy_array(G, nodelist=order) > 0
    nt = np.array([G.degree(v) for v in order])
    ref = log_labellings(A, nt)
    rng = np.random.default_rng(0)
    for _ in range(5):
        p = rng.permutation(len(order))
        assert abs(log_labellings(A[np.ix_(p, p)], nt[p]) - ref) < 1e-9


def test_reward_flag():
    from filt_gfn.gfn import TrajectoryBalance

    class Scorer:
        def score(self, adj):
            return 0.0

    class Traj:
        pass
    G = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])
    sched = sched_of(G)
    t = Traj()
    t.completed = True
    t.env = TopoEnv(sched)
    t.terminal = next(iter([s for s in [t.env.new()]]))
    t.terminal.adj = nx.to_numpy_array(G, nodelist=sorted(G, key=G.degree)) > 0
    model = type("M", (), {"soft_mask": 0.0})()
    off = TrajectoryBalance(model, Scorer(), beta=1.0).log_reward(t)
    on = TrajectoryBalance(model, Scorer(), beta=1.0, labelling_correction=True).log_reward(t)
    assert off == 0.0 and abs(on + math.log(8)) < 1e-9


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
