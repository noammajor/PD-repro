"""Exhaustive checks of the filtration plug-ins (filt_gfn/filtrations) on small graphs.

For every source graph and plug-in the whole MDP is enumerated twice: with the plug-in's rule
switched off (structure only: stages, quotas, merges before cycles) and with it on.
  omega     finished rule-free states whose every vertex has its slot's intended value (their
            diagram is then the target's -- asserted; for the clique complex, whose higher
            dimensions the vertex values do not fix, the diagram is required as well);
  1. sound      every finished state under the rule is in omega;
  2. complete   every state of omega is still reachable under the rule;
  3. paths      each has as many forward action paths as without the rule (pure pruning);
  4. closure    every max-code parent of a reachable state is reachable and its forward move is
                legal under the rule (so backward parent sets, hence P_B, are unchanged);
  5. cover      (n <= 5) every LABELLED graph on the same vertex count with the target diagram
                is isomorphic to a graph of omega: the MDP loses no compliant graph.

    python -m pytest filt_gfn/tests/test_plugins.py -q          (from gflownet/)
    python filt_gfn/tests/test_plugins.py --max-nodes 6         (bigger sweep, prints a table)
"""
import importlib.util
import itertools
import pathlib
import sys
from collections import defaultdict

import networkx as nx
import numpy as np

try:
    import pytest
except ImportError:
    class pytest:                                      # noqa: N801
        class mark:                                    # noqa: N801
            @staticmethod
            def parametrize(*a, **k):
                return lambda f: f

PKG = pathlib.Path(__file__).resolve().parents[1]
if "filt_gfn" not in sys.modules:
    try:
        import filt_gfn  # noqa: F401
    except ImportError:
        spec = importlib.util.spec_from_file_location("filt_gfn", PKG / "__init__.py",
                                                      submodule_search_locations=[str(PKG)])
        mod = importlib.util.module_from_spec(spec)
        sys.modules["filt_gfn"] = mod
        spec.loader.exec_module(mod)

from filt_gfn.actions import (GraphAction, GraphActionType, cycle_mask, merge_mask,  # noqa: E402
                              pd_points, terminal_state_from_adj)
from filt_gfn.env import TopoEnv  # noqa: E402
from filt_gfn.filtrations import REGISTRY, adj_of, get  # noqa: E402
from filt_gfn.policy import state_features  # noqa: E402

MAX_STATES = 60000


class _Free:
    """The plug-in with its rule switched off (structure only)."""

    def __init__(self, real):
        self.real = real

    def legal(self, s, m, is_cycle):
        return m

    def __getattr__(self, k):
        return getattr(self.real, k)


def key(s):
    return (s.k, s.edge_code.tobytes(), s.deaths_rem.tobytes())


def explore(sched):
    env = TopoEnv(sched)
    s0 = env.new()
    states, succ = {key(s0): s0}, defaultdict(lambda: defaultdict(int))
    frontier = [s0]
    while frontier:
        nxt = []
        for s in frontier:
            ks = key(s)
            acts = [GraphAction(GraphActionType.Merge, u, v)
                    for u, v in zip(*map(np.ndarray.tolist, np.nonzero(merge_mask(s))))]
            acts += [GraphAction(GraphActionType.Cycle, u, v)
                     for u, v in zip(*map(np.ndarray.tolist, np.nonzero(np.triu(cycle_mask(s), 1))))]
            for a in acts:
                c = env.step(s, a)
                kc = key(c)
                succ[ks][kc] += 1
                if kc not in states:
                    states[kc] = c
                    nxt.append(c)
                    if len(states) > MAX_STATES:
                        raise OverflowError
        frontier = nxt
    order = sorted(states, key=lambda k: int(states[k].adj.sum()))
    paths = defaultdict(int)
    paths[key(s0)] = 1
    for k in order:
        for kc, mult in succ[k].items():
            paths[kc] += paths[k] * mult
    return env, states, succ, paths


def canon(A):
    A = np.asarray(A, dtype=bool)
    n = len(A)
    return min(A[np.ix_(p, p)].tobytes() for p in map(list, itertools.permutations(range(n))))


_ALL = {}


def labelled_by_diagram(name, n):
    """diagram -> set of canonical forms, over every labelled graph on n vertices."""
    if (name, n) not in _ALL:
        f = get(name)
        pairs = list(itertools.combinations(range(n), 2))
        out, seen = defaultdict(set), set()
        for bits in range(1 << len(pairs)):
            A = np.zeros((n, n), dtype=bool)
            for i, (u, v) in enumerate(pairs):
                if bits >> i & 1:
                    A[u, v] = A[v, u] = True
            c = canon(A)
            if c in seen:
                continue
            seen.add(c)
            out[frozenset(f.diagram_adj(A).items())].add(c)
        _ALL[(name, n)] = out
    return _ALL[(name, n)]


def check(G, name, cover=False, feasibility="off"):
    filt = get(name)
    sched = filt.fit(G)
    if feasibility != "off":                 # degree only: the multi-step feasibility mask
        filt.feasibility = feasibility
    sched.tie_fix = False
    sched.filtration = _Free(filt)
    _, base, _, bpaths = explore(sched)
    want = list(sched.value)
    omega = {k for k, s in base.items() if s.done and filt.values(s.adj) == want}
    out = defaultdict(int)
    if filt.values_fix_diagram:
        for k in omega:                      # right values in every slot => the target diagram
            if not filt.compliant(base[k].adj):
                out["omega_diagram"] += 1
    else:                                    # clique complex: the degrees do not fix dims >= 1
        omega = {k for k in omega if filt.compliant(base[k].adj)}
    sched.filtration = filt
    env, reach, succ, mpaths = explore(sched)
    for k, s in reach.items():
        if s.done and k not in omega:
            out["sound"] += 1
    for k in omega:
        if k not in reach:
            out["complete"] += 1
        elif mpaths[k] != bpaths[k]:
            out["paths"] += 1
    for k, s in reach.items():
        for a in env.parents(s):
            p = env.backward_step(s, a)
            kp = key(p)
            fwd = env.reverse(p, a)
            legal = (merge_mask(p) if fwd.action is GraphActionType.Merge else cycle_mask(p))[fwd.u, fwd.v]
            if kp not in reach or k not in succ[kp] or not legal:
                out["closure"] += 1
    if cover:
        got = {canon(base[k].adj) for k in omega}
        allc = labelled_by_diagram(name, sched.num_nodes)[frozenset(filt.target.items())]
        out["cover"] += len(allc - got) + len(got - allc)
        out["graphs"] += len(allc)
    # informational (not a failure): reachable states with quotas left and no legal move
    out["dead_ends"] = sum(1 for k, s in reach.items() if not s.done and not succ[k])
    out["omega"], out["states"], out["base_states"] = len(omega), len(reach), len(base)
    return out


FAIL = ("omega_diagram", "sound", "complete", "paths", "closure", "cover")


def small_graphs(max_nodes=5, min_nodes=2):
    return [G for G in nx.graph_atlas_g()[1:]
            if min_nodes <= G.number_of_nodes() <= max_nodes and G.number_of_edges() > 0]


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_plugin_exhaustive_small(name):
    for G in small_graphs(5):
        try:
            r = check(G, name, cover=True)
        except OverflowError:
            continue
        assert not any(r[c] for c in FAIL), (name, nx.to_graph6_bytes(G), dict(r))


def test_degree_feasibility_exact_small():
    """--feasibility exact is pure pruning: no completable state masked, path counts to every
    compliant terminal unchanged, and P_B's parent sets intact (sound/complete/paths/closure)."""
    for G in small_graphs(5):
        try:
            r = check(G, "degree", cover=True, feasibility="exact")
        except OverflowError:
            continue
        assert not any(r[c] for c in FAIL), (nx.to_graph6_bytes(G), dict(r))


@pytest.mark.parametrize("g6", ["EZSw", "E~@g"])       # M9: a stray K4 once got through
def test_clique_complex_regression(g6):
    r = check(nx.from_graph6_bytes(g6.encode()), "clique_complex")
    assert not any(r[c] for c in FAIL), dict(r)


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_interface_and_replay(name):
    """Widths as declared, the source graph is a legal terminal, and replaying it forward is
    legal move by move with features / PD rows of the declared widths."""
    cls = REGISTRY[name]
    rng = np.random.default_rng(0)
    for G in small_graphs(6, 4)[::7]:
        filt = get(name)
        sched = filt.fit(G)
        env = TopoEnv(sched)
        assert filt.compliant(adj_of(G))
        term = terminal_state_from_adj(sched, adj_of(G), rng=rng)
        assert filt.values(term.adj) == list(sched.value)
        s, chain = term, [term]
        while s.edges_placed > 0:
            pas = env.parents(s)
            a = pas[int(rng.integers(len(pas)))]
            p = env.backward_step(s, a)
            fwd = env.reverse(p, a)
            m = merge_mask(p) if fwd.action is GraphActionType.Merge else cycle_mask(p)
            assert m[fwd.u, fwd.v], (name, nx.to_graph6_bytes(G))
            s = p
            chain.append(s)
        for s in chain:
            x, pts = state_features(s), pd_points(s)
            assert x.shape == (sched.num_nodes, cls.num_node_features) and np.isfinite(x).all()
            assert pts.shape[1] == cls.num_pd_features and np.isfinite(pts).all()
        pts = pd_points(term)
        assert pts[:, 6].all() and pts[:, -1].all()          # finished: everything served


def test_schedule_without_plugin_is_degree():
    """A schedule built straight from a degree diagram behaves as the degree plug-in."""
    from filt_gfn.actions import PDSchedule, rule_of
    from filt_gfn.utils.filtrations import degree_filtration
    from filt_gfn.utils.persistence import persistence_diagrams
    for G in small_graphs(5)[::5]:
        nt, et = degree_filtration(G)[:2]
        a = PDSchedule.from_pd(*persistence_diagrams(nt, et))
        b = get("degree").fit(G)
        assert np.array_equal(a.node_time, b.node_time) and np.array_equal(a.deaths, b.deaths)
        assert rule_of(a).target == rule_of(b).target
        sa, sb = TopoEnv(a).new(), TopoEnv(b).new()
        assert np.array_equal(merge_mask(sa), merge_mask(sb))
        assert np.array_equal(state_features(sa), state_features(sb))


if __name__ == "__main__":
    import argparse
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-nodes", type=int, default=6)
    ap.add_argument("--min-nodes", type=int, default=2)
    ap.add_argument("--filtrations", default=",".join(sorted(REGISTRY)))
    ap.add_argument("--cover-max", type=int, default=5)
    ap.add_argument("--feasibility", default="off", choices=["off", "exact"],
                    help="degree only: switch on the multi-step feasibility mask")
    args = ap.parse_args()
    for name in args.filtrations.split(","):
        tot, skipped, t0 = defaultdict(int), 0, time.time()
        for G in small_graphs(args.max_nodes, args.min_nodes):
            try:
                r = check(G, name, cover=G.number_of_nodes() <= args.cover_max,
                          feasibility=args.feasibility)
            except OverflowError:
                skipped += 1
                continue
            for c, v in r.items():
                tot[c] += v
            if any(r[c] for c in FAIL):
                print("  FAIL", name, nx.to_graph6_bytes(G, header=False).decode().strip(), dict(r))
        print(f"{name:20s} {dict(tot)} skipped {skipped}  {time.time() - t0:.0f}s", flush=True)
