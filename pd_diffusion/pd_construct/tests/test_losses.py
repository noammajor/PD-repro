"""Checks for losses.py. Small CPU torch, random graphs."""
import pathlib
import sys

import networkx as nx
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from pd_construct import data as D, pd_utils as P  # noqa: E402
from pd_construct import losses as L  # noqa: E402


def graphs(seed=0, n_graphs=60, lo=5, hi=22):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_graphs):
        n = int(rng.integers(lo, hi))
        if i % 3 == 0:
            G = nx.gnm_random_graph(n, int(rng.integers(n - 1, min(3 * n, n * (n - 1) // 2))), seed=int(rng.integers(1e9)))
        elif i % 3 == 1:
            G = nx.random_labeled_tree(n, seed=int(rng.integers(1e9))) if hasattr(nx, "random_labeled_tree") else nx.random_tree(n, seed=int(rng.integers(1e9)))
        else:
            G = nx.connected_watts_strogatz_graph(n, 4, 0.3, seed=int(rng.integers(1e9)))
            if i % 6 == 2:
                G.add_nodes_from(range(n, n + 2))          # isolated vertices
        out.append(nx.to_numpy_array(G))
    return out


def test_soft_pd_equals_degree_pd_on_hard_graphs():
    for A in graphs():
        pd0, pd1 = P.degree_pd(A)
        fin, ess, cyc = L.soft_degree_pd(torch.tensor(A, dtype=torch.float32))
        got0 = sorted([(float(b), float(d)) for b, d in fin.tolist()] + [(float(b), P.INF) for b in ess.tolist()])
        got1 = sorted((float(b), P.INF) for b in cyc.tolist())
        assert got0 == sorted((float(b), float(d)) for b, d in pd0), (got0, pd0)
        assert got1 == sorted((float(b), float(d)) for b, d in pd1)


def test_surrogate_zero_on_self_and_upper_bound_of_exact():
    # connected graphs only: with one component each the exact bottleneck is finite
    A = [a for a in graphs(seed=1, n_graphs=60, lo=5, hi=14) if nx.is_connected(nx.from_numpy_array(a))]
    eq = 0
    pairs = 0
    for i in range(len(A)):
        pd0, pd1 = P.degree_pd(A[i])
        fin, ess, cyc = L.soft_degree_pd(torch.tensor(A[i], dtype=torch.float32))
        assert float(L.bottleneck_surrogate(fin, ess, cyc, pd0, pd1)) == 0.0
        for j in range(i + 1, min(i + 8, len(A))):
            q0, q1 = P.degree_pd(A[j])
            exact = P.bottleneck_pd((pd0, pd1), (q0, q1))
            if not np.isfinite(exact):
                continue
            sur = float(L.bottleneck_surrogate(fin, ess, cyc, q0, q1, K_max=100))
            assert sur >= exact - 1e-6, (sur, exact)
            pairs += 1
            eq += abs(sur - exact) < 1e-6
    print(f"[surrogate] equal to the exact bottleneck on {eq}/{pairs} pairs (matching optimal)")
    assert pairs >= 60 and eq / pairs > 0.5, (pairs, eq)


def test_surrogate_has_gradient():
    A = torch.tensor(graphs(seed=2, n_graphs=1, lo=10, hi=11)[0], dtype=torch.float32)
    pd0, pd1 = P.degree_pd(A.numpy())
    # perturb the probabilities but keep the thresholded graph: values move, pairing does not
    logits = torch.where(A > 0, torch.full_like(A, 2.0), torch.full_like(A, -2.0))
    logits = logits + 0.3 * torch.randn_like(logits)
    logits = (logits + logits.T) / 2
    logits.fill_diagonal_(-10)
    logits.requires_grad_(True)
    prob = torch.sigmoid(logits)
    fin, ess, cyc = L.soft_degree_pd(prob)
    loss = L.bottleneck_surrogate(fin, ess, cyc, pd0, pd1)
    assert float(loss) > 0
    loss.backward()
    assert logits.grad is not None and float(logits.grad.abs().sum()) > 0
    # batch wrapper
    items = [D.item_from_adj(a) for a in graphs(seed=3, n_graphs=4, lo=6, hi=12)]
    nmax = max(it.n for it in items)
    pp = torch.rand(len(items), nmax, nmax, requires_grad=True)
    mask = torch.zeros(len(items), nmax, dtype=torch.bool)
    for i, it in enumerate(items):
        mask[i, :it.n] = True
    loss, vals = L.bottleneck_loss_batch(pp, mask, items)
    loss.backward()
    assert len(vals) == len(items) and torch.isfinite(loss)


def test_prefix_state_matches_env_replay():
    rng = np.random.default_rng(4)
    for A in graphs(seed=4, n_graphs=40, lo=5, hi=14):
        it = D.item_from_adj(A)
        for _ in range(3):
            nk = int(rng.integers(0, it.m + 1))
            seed = int(rng.integers(1e9))
            s1 = L.prefix_state(it, nk, np.random.default_rng(seed))
            s2 = L.replay_with_env(it, nk, np.random.default_rng(seed))
            assert np.array_equal(s1.adj, s2.adj)
            assert np.array_equal(s1.edge_code, s2.edge_code)
            assert np.array_equal(s1.deaths_rem, s2.deaths_rem), (s1.deaths_rem, s2.deaths_rem)
            assert np.array_equal(s1.cycles_rem, s2.cycles_rem)
            assert s1.k == s2.k, (s1.k, s2.k)
            assert s1.edges_placed == nk


def test_masked_loss_finite_and_true_move_always_legal():
    rng = np.random.default_rng(5)
    items = [D.item_from_adj(a) for a in graphs(seed=5, n_graphs=100, lo=5, hi=20)]
    nmax = max(it.n for it in items)
    for start in range(0, 100, 20):
        chunk = items[start:start + 20]
        logits = torch.randn(len(chunk), nmax, nmax, requires_grad=True)
        loss, bad = L.masked_legal_move_loss(logits, chunk, rng)
        assert bad == 0, bad
        assert torch.isfinite(loss) and float(loss) >= 0
        loss.backward()
        assert float(logits.grad.abs().sum()) > 0
    # the oracle (true adjacency as logits) gets a small loss
    chunk = items[:20]
    big = torch.full((len(chunk), nmax, nmax), -8.0)
    for i, it in enumerate(chunk):
        big[i, :it.n, :it.n] = torch.where(torch.tensor(it.adj), torch.tensor(8.0), torch.tensor(-8.0))
    loss, bad = L.masked_legal_move_loss(big, chunk, rng)
    assert bad == 0 and float(loss) < 1e-3, float(loss)


def test_pdm_loss_is_taggs_own(pytestconfig=None):
    """TAGG's pdm_loss, imported from their tree. Needs gudhi, so this skips where gudhi is
    missing, exactly like the other gudhi cases."""
    import pytest
    pytest.importorskip("gudhi")
    import torch
    from pd_construct.losses import pdm_loss_batch
    g = torch.Generator().manual_seed(0)
    bs, n = 4, 10
    A = (torch.rand(bs, n, n, generator=g) < 0.35).float()
    A = torch.triu(A, 1); A = A + A.transpose(1, 2)
    nm = torch.ones(bs, n, dtype=torch.bool)
    same, scored = pdm_loss_batch(A, A.clone().requires_grad_(True), nm)
    assert scored > 0, "every graph was skipped, so the loss would be vacuously zero"
    assert float(same) < 1e-6, "pdm(G, G) must be zero"
    P = torch.rand(bs, n, n, generator=g); P = torch.triu(P, 1)
    P = (P + P.transpose(1, 2)).requires_grad_(True)
    diff, _ = pdm_loss_batch(A, P, nm)
    assert float(diff) > 0, "a random prediction must score worse than the graph itself"
    diff.backward()
    assert P.grad is not None and float(P.grad.abs().sum()) > 0, "no gradient reaches the prediction"


def test_batched_legal_move_loss_matches_the_loop():
    """Same rng draws, same prefixes; loss and gradient equal to float rounding."""
    import networkx as nx
    import numpy as np
    import torch
    from pd_construct import data as D
    from pd_construct.losses import _masked_legal_move_loss_loop, masked_legal_move_loss
    rng0 = np.random.default_rng(3)
    items = [D.item_from_adj(nx.to_numpy_array(nx.gnm_random_graph(int(n), int(n) + int(rng0.integers(0, 6)),
                                                                    seed=int(s))))
             for n, s in zip(rng0.integers(4, 14, 40), range(40))]
    n = max(it.n for it in items)
    for seed in range(3):
        lp = torch.randn(len(items), n, n, dtype=torch.float64, requires_grad=True)
        a, bad_a = _masked_legal_move_loss_loop(lp, items, np.random.default_rng(seed))
        (ga,) = torch.autograd.grad(a, lp)
        b, bad_b = masked_legal_move_loss(lp, items, np.random.default_rng(seed))
        (gb,) = torch.autograd.grad(b, lp)
        assert bad_a == bad_b
        assert abs(float(a) - float(b)) < 1e-9 and torch.allclose(ga, gb, atol=1e-10)
        lp32 = lp.detach().float().requires_grad_()
        a32, _ = _masked_legal_move_loss_loop(lp32, items, np.random.default_rng(seed))
        b32, _ = masked_legal_move_loss(lp32, items, np.random.default_rng(seed))
        assert abs(float(a32) - float(b32)) < 1e-6
