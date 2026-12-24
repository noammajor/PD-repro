"""score.GeoFidelityScorer and the proportional reward in TrajectoryBalance.log_reward.

    log R = fail + (log R_base - fail)^+ * fidelity^gamma,  fidelity = 1 - penalty / P_MAX

Checks: geo_features against networkx; the source graph keeps its full base reward at every
gamma; gamma = 0 is the plain base reward; reward never rises with gamma; a finished graph is
never below the dead-end reward (even with a base reward under it); the per-term cap; and the
labelling reference (--labelling-ref) makes the correction exactly 0 on the source graph.

    python tests/test_geofid.py        (or pytest)
"""
import importlib.util
import pathlib
import sys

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

from filt_gfn.actions import PDSchedule, log_labellings  # noqa: E402
from filt_gfn.env import TopoEnv  # noqa: E402
from filt_gfn.gfn import FAIL_LOGR, TrajectoryBalance  # noqa: E402
from filt_gfn.score import GeoFidelityScorer, geo_features  # noqa: E402
from filt_gfn.utils.filtrations import degree_filtration  # noqa: E402
from filt_gfn.utils.persistence import persistence_diagrams  # noqa: E402


def sched_of(G):
    nt, et, _ = degree_filtration(G)
    return PDSchedule.from_pd(*persistence_diagrams(nt, et))


def adj_of(G):
    return nx.to_numpy_array(G, nodelist=sorted(G, key=G.degree)) > 0


class ConstDescriptor:
    def __init__(self, value):
        self.value = value

    def score(self, adj):
        return self.value


def setup(G, base=-3.0):
    sched = sched_of(G)
    A = adj_of(G)
    scorer = GeoFidelityScorer(ConstDescriptor(base), {id(sched): geo_features(A)})
    model = type("M", (), {"soft_mask": 0.0})()
    return sched, A, scorer, model


def reward(algo, sched, A):
    class Traj:
        pass
    t = Traj()
    t.completed = True
    t.env = TopoEnv(sched)
    t.terminal = t.env.new()
    n = sched.num_nodes
    t.terminal.adj = np.zeros_like(t.terminal.adj)
    t.terminal.adj[:n, :n] = A
    return algo.log_reward(t), t


def test_geo_features_match_networkx():
    K4 = nx.complete_graph(4)
    assert np.allclose(geo_features(nx.to_numpy_array(K4)), [4, 1, 1])
    rng = np.random.default_rng(0)
    for _ in range(20):
        G = nx.gnp_random_graph(int(rng.integers(3, 25)), float(rng.uniform(0.05, 0.6)),
                                seed=int(rng.integers(1 << 30)))      # includes disconnected
        f = geo_features(nx.to_numpy_array(G))
        ref = [sum(nx.triangles(G).values()) / 3, nx.average_clustering(G), nx.global_efficiency(G)]
        assert np.allclose(f, ref), (f, ref)


def test_source_graph_keeps_full_reward():
    G = nx.gnp_random_graph(12, 0.4, seed=1)
    sched, A, scorer, model = setup(G)
    algo = TrajectoryBalance(model, scorer, beta=1.0)
    for g in [0.0, 1.0, 4.0, 50.0]:
        scorer.gamma = g
        r, t = reward(algo, sched, A)
        assert abs(r - (-3.0)) < 1e-9 and abs(t.geo_penalty) < 1e-12


def test_gamma_zero_is_base_and_monotone_and_above_dead_end():
    G = nx.gnp_random_graph(12, 0.4, seed=2)
    rng = np.random.default_rng(3)
    for base in [-3.0, -40.0, -49.9, -80.0]:          # -80: base already below the dead end
        sched, A, scorer, model = setup(G, base)
        algo = TrajectoryBalance(model, scorer, beta=1.0)
        for _ in range(15):
            H = nx.gnp_random_graph(12, float(rng.uniform(0.05, 0.9)), seed=int(rng.integers(1 << 30)))
            B = nx.to_numpy_array(H) > 0
            prev = None
            for g in [0.0, 0.5, 1.0, 2.0, 4.0, 20.0]:
                scorer.gamma = g
                r, t = reward(algo, sched, B)
                assert r >= FAIL_LOGR - 1e-9, (base, g, r)
                assert 0.0 <= t.geo_penalty <= scorer.P_MAX + 1e-12
                if g == 0.0:
                    assert abs(r - max(base, FAIL_LOGR)) < 1e-9
                if prev is not None:
                    assert r <= prev + 1e-9            # more pressure never raises the reward
                prev = r


def test_cap_with_triangle_free_source():
    G = nx.cycle_graph(10)                             # 0 triangles
    sched, A, scorer, model = setup(G)
    H = nx.complete_graph(10)
    p = scorer.penalty(nx.to_numpy_array(H) > 0, sched)
    assert 2.0 <= p <= scorer.P_MAX + 1e-12, p    # triangles and clustering hit the cap


def test_labelling_ref_is_zero_on_source():
    G = nx.Graph([(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (2, 4), (4, 5), (5, 2)])
    sched, A, scorer, model = setup(G)
    lm = log_labellings(A, sched.node_time)
    assert lm > 0
    algo = TrajectoryBalance(model, scorer, beta=1.0, labelling_correction=True)
    scorer.gamma = 2.0
    r_noref, _ = reward(algo, sched, A)
    assert abs(r_noref - (FAIL_LOGR + (-3.0 - lm - FAIL_LOGR))) < 1e-9
    sched.ref_log_m = log_labellings(np.asarray(nx.to_numpy_array(G)) > 0,
                                     np.array([d for _, d in G.degree()]))   # train.py's way
    r_ref, _ = reward(algo, sched, A)
    assert abs(r_ref - (-3.0)) < 1e-9


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
