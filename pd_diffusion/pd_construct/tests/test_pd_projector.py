"""Checks for pd_projector.py: completed outputs are exactly compliant, never a wrong edge count;
oracle / uniform completion rates and timing are logged. torch-free. Runs under pytest or as a
script (``python tests/test_pd_projector.py``) on machines without pytest."""
import pathlib
import sys
import time

import networkx as nx
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from pd_construct import pd_utils as P  # noqa: E402
from pd_construct import pd_projector as J  # noqa: E402


def random_graphs(seed=0, n_graphs=200, n_lo=8, n_hi=20):
    """gnm / tree / connected Watts-Strogatz, every 4th one with isolated vertices added."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_graphs):
        n = int(rng.integers(n_lo, n_hi + 1))
        kind = i % 3
        if kind == 0:
            m = int(rng.integers(n - 1, min(n * 3, n * (n - 1) // 2) + 1))
            G = nx.gnm_random_graph(n, m, seed=int(rng.integers(1e6)))
        elif kind == 1:
            G = (nx.random_labeled_tree(n, seed=int(rng.integers(1e6))) if hasattr(nx, "random_labeled_tree")
                 else nx.random_tree(n, seed=int(rng.integers(1e6))))
        else:
            G = nx.connected_watts_strogatz_graph(n, 4, 0.3, seed=int(rng.integers(1e6)))
        if i % 4 == 3:
            G.add_nodes_from(range(n, n + int(rng.integers(1, 4))))
        out.append(nx.to_numpy_array(G))
    return out


def target_of(A):
    pd0, pd1 = P.degree_pd(A)
    return pd0, pd1, P.schedule_from_pd(pd0, pd1)


def check_complete_result(r, sched, pd0, pd1):
    """The hard guarantee: a result flagged complete has exactly the target diagram."""
    assert r["adj"].dtype == bool and r["adj"].shape == (sched.num_nodes,) * 2
    assert np.array_equal(r["adj"], r["adj"].T) and not r["adj"].diagonal().any()
    assert P.is_compliant(r["adj"], pd0, pd1), "complete=True but degPD != target"
    assert np.array_equal(r["adj"].sum(1), sched.node_time), "degree sequence != schedule"
    assert r["edges_placed"] == P.num_edges(pd0, pd1) == r["steps"]
    assert r["k_stuck"] is None


def test_completed_outputs_are_compliant():
    """500 completions: random and uniform proposals, eps large so sampling explores."""
    rng = np.random.default_rng(0)
    graphs = random_graphs(seed=10, n_graphs=250)
    n_complete = 0
    for i, A in enumerate(graphs):
        pd0, pd1, sched = target_of(A)
        N = sched.num_nodes
        for prop in (rng.random((N, N)), J.uniform_proposal(N)):
            r = J.complete(sched, prop, rng, temperature=1.0, eps=1.0)
            if r["complete"]:
                n_complete += 1
                check_complete_result(r, sched, pd0, pd1)
            else:
                assert r["k_stuck"] is not None
                assert r["edges_placed"] < P.num_edges(pd0, pd1)
    print(f"[compliance] 500 completions, {n_complete} complete, every complete one compliant")


def test_oracle_proposal_completion_rate():
    """Proposal = the true adjacency (schedule order), near-greedy: the true edges are always
    legal in some order (merges first), so the rate should be ~1."""
    rng = np.random.default_rng(1)
    graphs = random_graphs(seed=20, n_graphs=200)
    ok = 0
    for A in graphs:
        pd0, pd1, sched = target_of(A)
        As, perm = J.to_schedule_order(A)
        assert np.array_equal(J.from_schedule_order(As, perm), A != 0)
        assert np.array_equal(As.sum(1), sched.node_time)
        r = J.complete(sched, As.astype(float), rng, temperature=0.05, eps=1e-3)
        if r["complete"]:
            check_complete_result(r, sched, pd0, pd1)
            ok += 1
    rate = ok / len(graphs)
    print(f"[oracle] completion rate {rate:.3f} ({ok}/{len(graphs)})")
    assert rate >= 0.9, rate


def test_uniform_proposal_completion_rate():
    """Algorithm 3's regime: uniform over legal moves."""
    rng = np.random.default_rng(2)
    graphs = random_graphs(seed=30, n_graphs=200)
    ok = 0
    for A in graphs:
        pd0, pd1, sched = target_of(A)
        r = J.complete(sched, J.uniform_proposal(sched.num_nodes), rng)
        if r["complete"]:
            check_complete_result(r, sched, pd0, pd1)
            ok += 1
    rate = ok / len(graphs)
    print(f"[uniform] completion rate {rate:.3f} ({ok}/{len(graphs)})")
    assert rate > 0


def test_edge_count_and_best_of():
    """complete=True <=> edges_placed == num_edges; best_of returns the first complete attempt
    or the longest partial one, and the edgeless graph completes trivially."""
    rng = np.random.default_rng(3)
    for A in random_graphs(seed=40, n_graphs=60):
        pd0, pd1, sched = target_of(A)
        m = P.num_edges(pd0, pd1)
        r = J.complete_best_of(sched, rng.random((sched.num_nodes,) * 2), rng, k_max=5, eps=1.0)
        assert 1 <= r["attempts"] <= 5
        assert r["complete"] == (r["edges_placed"] == m)
        if r["complete"]:
            check_complete_result(r, sched, pd0, pd1)
    pd0, pd1, sched = target_of(np.zeros((5, 5)))
    r = J.complete(sched, J.uniform_proposal(5), rng)
    assert r["complete"] and r["edges_placed"] == 0 and r["steps"] == 0
    check_complete_result(r, sched, pd0, pd1)


def test_timing_n20():
    rng = np.random.default_rng(4)
    graphs = random_graphs(seed=50, n_graphs=40, n_lo=20, n_hi=20)
    t0 = time.perf_counter()
    for A in graphs:
        _, _, sched = target_of(A)
        J.complete(sched, J.uniform_proposal(sched.num_nodes), rng)
    dt = (time.perf_counter() - t0) / len(graphs)
    print(f"[timing] n=20: {dt * 1e3:.1f} ms per attempt")
    assert dt < 0.2, dt


if __name__ == "__main__":
    # tiny runner for machines without pytest
    failed = 0
    for name, fn in [(k, v) for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(e).__name__}: {e}")
    sys.exit(1 if failed else 0)


def test_backtracking_exact_and_monotone():
    """Every completed output exactly compliant for B in {0, 1, 3, 10}; the completion
    rate is non-decreasing in B on the same proposals and seeds; extra time logged."""
    import time as _time
    rng0 = np.random.default_rng(11)
    cases = []
    for i in range(500):
        n = int(rng0.integers(8, 20))
        kind = i % 4
        if kind == 0:
            G = nx.gnm_random_graph(n, int(rng0.integers(n - 1, 3 * n)), seed=int(rng0.integers(1e9)))
        elif kind == 1:
            G = nx.random_labeled_tree(n, seed=int(rng0.integers(1e9))) if hasattr(nx, "random_labeled_tree") else nx.random_tree(n, seed=int(rng0.integers(1e9)))
        elif kind == 2:
            G = nx.connected_watts_strogatz_graph(n, 4, 0.3, seed=int(rng0.integers(1e9)))
        else:
            G = nx.gnp_random_graph(n, 0.7, seed=int(rng0.integers(1e9)))
        A = nx.to_numpy_array(G)
        pd0, pd1 = P.degree_pd(A)
        sched = P.schedule_from_pd(pd0, pd1)
        N = sched.num_nodes
        props = [J.uniform_proposal(N), rng0.random((N, N)), np.where(rng0.random((N, N)) > 0.9, 1e6, 1e-6)]
        cases.append((sched, pd0, pd1, props[i % 3], int(rng0.integers(1e9))))
    rates, times = {}, {}
    for B in (0, 1, 3, 10):
        ok = 0
        t0 = _time.time()
        for sched, pd0, pd1, prop, seed in cases:
            r = J.complete(sched, prop, np.random.default_rng(seed), temperature=1.0, eps=0.05, backtrack=B)
            assert r["backtracks"] <= B
            if r["complete"]:
                assert P.is_compliant(r["adj"], pd0, pd1)
                assert r["edges_placed"] == P.num_edges(pd0, pd1)
                ok += 1
        rates[B] = ok / len(cases)
        times[B] = (_time.time() - t0) / len(cases) * 1000
    print(f"[backtrack] completion by B: " + ", ".join(f"B={B}: {rates[B]:.3f} ({times[B]:.1f} ms/attempt)" for B in rates))
    assert rates[0] <= rates[1] <= rates[3] <= rates[10]
    assert rates[10] > rates[0]


def _random_planar(n, m, rng):
    """A random planar graph: a random tree plus random edges kept only while planarity holds."""
    G = nx.random_labeled_tree(n, seed=int(rng.integers(1e9))) if hasattr(nx, "random_labeled_tree") else nx.random_tree(n, seed=int(rng.integers(1e9)))
    tries = 0
    while G.number_of_edges() < m and tries < 20 * m:
        u, v = rng.integers(n, size=2)
        tries += 1
        if u == v or G.has_edge(u, v):
            continue
        G.add_edge(int(u), int(v))
        if not nx.check_planarity(G)[0]:
            G.remove_edge(int(u), int(v))
    return G


def test_planar_property_projector():
    """With property="planar" every completed output is exactly compliant AND planar on 500
    planar targets, with random and oracle proposals and with backtracking; completion with and
    without the filter and the time per attempt are logged."""
    import time as _time
    rng = np.random.default_rng(21)
    cases = []
    for i in range(500):
        n = int(rng.integers(8, 24))
        G = _random_planar(n, int(rng.integers(n, 2 * n + 4)), rng)
        A = nx.to_numpy_array(G)
        pd0, pd1 = P.degree_pd(A)
        sched = P.schedule_from_pd(pd0, pd1)
        As, _ = J.to_schedule_order(A)
        prop = As.astype(float) if i % 2 else rng.random((sched.num_nodes, sched.num_nodes))
        cases.append((sched, pd0, pd1, prop, int(rng.integers(1e9))))
    res = {}
    for label, kw in (("plain", {}), ("planar", {"property": "planar"}), ("planar+bt3", {"property": "planar", "backtrack": 3})):
        ok = planar_ok = 0
        t0 = _time.time()
        for sched, pd0, pd1, prop, seed in cases:
            r = J.complete(sched, prop, np.random.default_rng(seed), temperature=0.5, eps=0.02, **kw)
            if r["complete"]:
                assert P.is_compliant(r["adj"], pd0, pd1)
                ok += 1
                is_pl = nx.check_planarity(nx.from_numpy_array(r["adj"].astype(int)))[0]
                planar_ok += is_pl
                if "property" in kw:
                    assert is_pl, "property filter returned a non-planar graph"
        res[label] = (ok / len(cases), planar_ok / max(1, ok), (_time.time() - t0) / len(cases) * 1000)
    print("[planar] " + "; ".join(f"{k}: completion {v[0]:.3f}, planar share of completed {v[1]:.3f}, {v[2]:.1f} ms" for k, v in res.items()))
    assert res["planar"][1] == 1.0 and res["planar+bt3"][1] == 1.0
    assert res["planar"][0] > 0
    assert res["planar+bt3"][0] >= res["planar"][0]


def test_masked_insertions_only_accepts_legal_moves():
    """The construction mask inside absorbing denoising. Every accepted insertion must be a
    legal move from the state at the time it was applied, so the state stays a valid partial
    construction and a completed one is exactly compliant."""
    import numpy as np
    from pd_construct import pd_utils, pd_projector
    rng = np.random.default_rng(0)
    n = 9
    A = (rng.random((n, n)) < 0.35)
    A = np.triu(A, 1); A = A | A.T
    pd0, pd1 = pd_utils.degree_pd(A)
    sched = pd_utils.PDSchedule.from_pd(list(pd0), list(pd1))
    env = pd_projector.TopoEnv(sched)
    s = env.new()
    score = rng.random((n, n)); score = (score + score.T) / 2
    accepted_total = 0
    for _ in range(120):
        absent = [(int(a), int(b)) for a, b in zip(*np.triu(~s.adj, 1).nonzero())]
        if not absent or s.done:
            break
        prop = [absent[i] for i in rng.choice(len(absent), min(4, len(absent)), replace=False)]
        before_edges = int(s.adj.sum() // 2)
        s, acc, rej = pd_projector.masked_insertions(env, s, prop, score)
        assert int(s.adj.sum() // 2) == before_edges + len(acc), "edge count must track acceptances"
        assert not set(acc) & set(rej)
        accepted_total += len(acc)
    assert accepted_total > 0, "the mask rejected everything, which cannot be right"
    assert int(s.adj.sum() // 2) <= sched.num_edges, "never more edges than the diagram asks for"
    if s.done:
        assert pd_utils.is_compliant(s.adj, pd0, pd1), "a finished masked chain must be compliant"


def test_complete_can_continue_from_a_partial_state():
    """complete(start=...) resumes a partially built construction instead of restarting."""
    import numpy as np
    from pd_construct import pd_utils, pd_projector
    rng = np.random.default_rng(1)
    n = 8
    A = (rng.random((n, n)) < 0.4); A = np.triu(A, 1); A = A | A.T
    pd0, pd1 = pd_utils.degree_pd(A)
    sched = pd_utils.PDSchedule.from_pd(list(pd0), list(pd1))
    env = pd_projector.TopoEnv(sched)
    s = env.new()
    score = rng.random((n, n)); score = (score + score.T) / 2
    absent = [(int(a), int(b)) for a, b in zip(*np.triu(~s.adj, 1).nonzero())]
    s, acc, _ = pd_projector.masked_insertions(env, s, absent[:6], score)
    placed = int(s.adj.sum() // 2)
    r = pd_projector.complete(sched, score, rng, backtrack=5, start=s)
    assert r["edges_placed"] >= placed, "resuming must keep the edges already placed"
    if r["complete"]:
        assert pd_utils.is_compliant(r["adj"], pd0, pd1)


# --- pd_mask_rev 2: deferred proposals are retried, not forgotten ---------------------

def _random_target(rng, n_lo=6, n_hi=14):
    """A random graph in schedule order with its schedule: (adj, pd0, pd1, sched)."""
    import numpy as np
    from pd_construct import pd_utils, pd_projector
    n = int(rng.integers(n_lo, n_hi + 1))
    A = np.triu(rng.random((n, n)) < rng.uniform(0.15, 0.5), 1)
    A, _ = pd_projector.to_schedule_order(A | A.T)
    pd0, pd1 = pd_utils.degree_pd(A)
    return A, pd0, pd1, pd_utils.PDSchedule.from_pd(list(pd0), list(pd1))


def _legal(s, u, v):
    from topo_gfn.actions import merge_mask, cycle_mask
    mm, cm = merge_mask(s), cycle_mask(s)
    return bool(mm[u, v] or mm[v, u] or cm[u, v])


def test_masked_insertions_retry_within_one_call():
    """All of a graph's edges proposed in ONE call, scored so that the LAST stage is tried first.
    The construction is stage-ordered, so at the empty state only the first stage is legal; the
    scan must come back to the others as each stage's quota is served. Before pd_mask_rev 2 each
    proposal got a single test at whatever state the pass had reached, and this left most edges
    out. Every proposal is an edge of the target, so nothing can go wrong: the result must be the
    target itself, complete and compliant."""
    import numpy as np
    from pd_construct import pd_utils, pd_projector
    rng = np.random.default_rng(0)
    for _ in range(40):
        A, pd0, pd1, sched = _random_target(rng)
        n = A.shape[0]
        edges = [(int(u), int(v)) for u, v in zip(*np.triu(A, 1).nonzero())]
        if not edges:
            continue
        f = A.sum(1)
        score = np.maximum(f[:, None], f[None, :]).astype(float) + 0.01 * rng.random((n, n))
        env = pd_projector.TopoEnv(sched)
        s, acc, rej = pd_projector.masked_insertions(env, env.new(), edges, score)
        assert not rej and sorted(acc) == sorted(edges)
        assert s.done and np.array_equal(s.adj, A) and pd_utils.is_compliant(s.adj, pd0, pd1)


def test_masked_insertions_pending_inserts_every_deferred_edge():
    """The absorbing chain's situation: the target's edges arrive one per call in a random order
    and are never proposed again. With ``pending`` each is inserted as soon as it becomes legal,
    so the construction ends complete and equal to the target; the deferred pairs are never in the
    state's adjacency while they wait, and the list is empty at the end. Without ``pending`` (the
    behaviour before pd_mask_rev 2: a rejected proposal is forgotten) edges are lost."""
    import numpy as np
    from pd_construct import pd_utils, pd_projector
    rng = np.random.default_rng(1)
    lost_without = total = 0
    for _ in range(40):
        A, pd0, pd1, sched = _random_target(rng)
        n = A.shape[0]
        edges = [(int(u), int(v)) for u, v in zip(*np.triu(A, 1).nonzero())]
        if len(edges) < 2:
            continue
        order = [edges[i] for i in rng.permutation(len(edges))]
        score = rng.random((n, n)); score = (score + score.T) / 2
        env = pd_projector.TopoEnv(sched)
        s, pending, placed = env.new(), [], 0
        for uv in order:
            s, acc, rej = pd_projector.masked_insertions(env, s, [uv], score, pending=pending)
            placed += len(acc)
            assert int(s.adj.sum() // 2) == placed
            assert not any(s.adj[u, v] for u, v in pending), "a deferred pair must stay absent"
            assert len(set(pending)) == len(pending)
            assert not any(_legal(s, u, v) for u, v in pending), "a legal pair was left waiting"
        assert s.done and not pending
        assert np.array_equal(s.adj, A) and pd_utils.is_compliant(s.adj, pd0, pd1)
        s2 = env.new()
        for uv in order:
            s2, _, _ = pd_projector.masked_insertions(env, s2, [uv], score)
        lost_without += len(edges) - int(s2.adj.sum() // 2); total += len(edges)
    print(f"[pending] target edges proposed once each, random order: lost without pending "
          f"{lost_without}/{total}, with pending 0/{total}")
    assert lost_without > total / 4, "the test must exercise deferral"


def test_never_legal_drops_only_dead_pairs():
    """A proposal dropped from the pending list must never become legal again: along random masked
    runs (arbitrary proposals over all pairs, many of them wrong, so quotas and capacities do get
    spent the wrong way), every pair ``never_legal`` flags at a state is illegal at that state and
    at every later state of the run. And the list stays bounded by the pairs proposed."""
    import numpy as np
    from pd_construct import pd_projector
    rng = np.random.default_rng(2)
    flagged_total = 0
    for _ in range(25):
        A, pd0, pd1, sched = _random_target(rng)
        n = A.shape[0]
        iu, iv = np.triu_indices(n, 1)
        env = pd_projector.TopoEnv(sched)
        s, pending = env.new(), []
        dead = np.zeros(len(iu), dtype=bool)
        proposed = set()
        for _step in range(60):
            score = rng.random((n, n)); score = (score + score.T) / 2
            absent = np.flatnonzero(~s.adj[iu, iv])
            if len(absent) == 0:
                break
            pick = rng.choice(absent, min(int(rng.integers(1, 5)), len(absent)), replace=False)
            prop = [(int(iu[i]), int(iv[i])) for i in pick]
            proposed.update(prop)
            s, acc, rej = pd_projector.masked_insertions(env, s, prop, score, pending=pending)
            assert set(pending) <= proposed and not set(pending) & set(acc)
            now_dead = pd_projector.never_legal(s, iu, iv)
            assert not (dead & ~now_dead).any(), "never_legal must be monotone along a run"
            dead = now_dead
            for i in np.flatnonzero(dead):
                assert not _legal(s, int(iu[i]), int(iv[i])), "a pair flagged dead is legal"
            assert not any(dead[np.flatnonzero((iu == u) & (iv == v))[0]] for u, v in pending)
        flagged_total += int(dead.sum())
    assert flagged_total > 0


def test_masked_insertions_block_ablation_is_single_pass():
    """The ``block`` ablation keeps its semantics: one pass in score order, a rejected pair is
    blocked and never tried again -- not in this call and not later, ``pending`` or not."""
    import numpy as np
    from pd_construct import pd_projector
    rng = np.random.default_rng(3)
    A, pd0, pd1, sched = _random_target(rng, 10, 14)
    n = A.shape[0]
    edges = [(int(u), int(v)) for u, v in zip(*np.triu(A, 1).nonzero())]
    f = A.sum(1)
    score = np.maximum(f[:, None], f[None, :]).astype(float) + 0.01 * rng.random((n, n))
    env = pd_projector.TopoEnv(sched)
    block = set()
    s, acc, rej = pd_projector.masked_insertions(env, env.new(), edges, score, block=block)
    assert rej and set(rej) == block, "last-stage-first order must get proposals blocked"
    assert not set(acc) & set(rej)
    s2, acc2, rej2 = pd_projector.masked_insertions(env, s, rej, score, block=block, pending=[])
    assert not acc2 and sorted(rej2) == sorted(rej) and s2.adj.sum() == s.adj.sum()
