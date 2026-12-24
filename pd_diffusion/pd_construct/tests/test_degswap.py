"""Degree-preserving swap chain (noise = degswap). Small CPU torch."""
import pathlib
import sys
from collections import Counter

import networkx as nx
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from pd_construct.noise_degswap import DegSwapChain, apply_swaps, edge_list  # noqa: E402
from pd_construct.noise_switch import valid_pair_mask  # noqa: E402

T = 50
CHAIN = DegSwapChain.cosine(T, acceptance=0.7)


def batch(seed=0, bs=48, n_lo=6, n_hi=16):
    rng = np.random.default_rng(seed)
    ns = rng.integers(n_lo, n_hi + 1, size=bs)
    n_max = int(ns.max())
    E = torch.zeros(bs, n_max, n_max)
    mask = torch.zeros(bs, n_max, dtype=torch.bool)
    for i, n in enumerate(ns):
        m = int(rng.integers(1, n * (n - 1) // 2 + 1))
        G = nx.gnm_random_graph(int(n), m, seed=int(rng.integers(1e9)))
        E[i, :n, :n] = torch.tensor(nx.to_numpy_array(G))
        mask[i, :n] = True
    return E, mask


def check_simple(E, mask):
    assert torch.equal(E, E.transpose(1, 2))
    assert torch.diagonal(E, dim1=1, dim2=2).abs().sum() == 0
    assert (E * ~(mask.unsqueeze(1) & mask.unsqueeze(2))).sum() == 0
    assert set(E.unique().tolist()) <= {0.0, 1.0}


def test_edge_list_roundtrip():
    E, mask = batch(1)
    adj = E > 0
    EI, m = edge_list(adj)
    assert torch.equal(m, torch.triu(adj, 1).sum((1, 2)))
    for b in range(E.shape[0]):
        A = torch.zeros_like(adj[b])
        e = EI[b, :m[b]]
        A[e[:, 0], e[:, 1]] = True
        assert torch.equal(A | A.T, adj[b])
        assert bool((e[:, 0] < e[:, 1]).all())


def test_forward_preserves_degrees_all_t():
    g = torch.Generator().manual_seed(0)
    for seed in range(6):
        E, mask = batch(seed)
        deg = E.sum(2)
        for t in [1, T // 4, T // 2, 3 * T // 4, T]:
            Et = CHAIN.forward_sample(E, mask, torch.full((E.shape[0], 1), t), generator=g)
            check_simple(Et, mask)
            assert torch.equal(Et.sum(2), deg), t


def test_forward_noise_grows_with_t():
    """Survival of the clean edges falls with t, roughly as alpha_bar (plus chance re-creation)."""
    g = torch.Generator().manual_seed(2)
    n, bs = 20, 96
    rng = np.random.default_rng(2)
    E = torch.zeros(bs, n, n)
    for i in range(bs):
        E[i] = torch.tensor(nx.to_numpy_array(nx.gnm_random_graph(n, 30, seed=int(rng.integers(1e9)))))
    mask = torch.ones(bs, n, dtype=torch.bool)
    acc = DegSwapChain.measure_acceptance(E, mask, generator=g)
    chain = DegSwapChain.cosine(T, acceptance=acc)
    present = (E > 0) & valid_pair_mask(mask)
    def survival(t):
        Et = chain.forward_sample(E, mask, torch.full((bs, 1), t), generator=g)
        return float(((Et > 0) & present).sum() / present.sum())
    p_inf = survival(T)                     # chance that a clean edge is present at stationarity
    surv = []
    for t in [T // 4, T // 2, 3 * T // 4]:
        surv.append(survival(t))
        ab = float(chain.alphas_bar[t])
        # untouched edges survive with prob ~ alpha_bar (the clock); displaced ones come back by
        # chance at a rate that only reaches p_inf at mixing, so survival lies in between
        assert ab - 0.03 < surv[-1] < ab + (1 - ab) * p_inf + 0.03, (t, surv[-1], ab, p_inf)
    assert surv == sorted(surv, reverse=True)
    assert p_inf < 0.3


def test_limit_is_uniform_over_degree_sequence():
    """2-regular graphs on 6 labelled vertices: 60 hexagons and 10 pairs of triangles, so a
    uniform limit gives two triangles with probability 1/7."""
    g = torch.Generator().manual_seed(3)
    bs = 4000
    C6 = torch.tensor(nx.to_numpy_array(nx.cycle_graph(6)))
    E = C6.expand(bs, 6, 6).clone()
    mask = torch.ones(bs, 6, dtype=torch.bool)
    Et = CHAIN.forward_sample(E, mask, torch.full((bs, 1), T), generator=g)
    tri = sum(nx.number_connected_components(nx.from_numpy_array(Et[b].numpy())) == 2 for b in range(bs))
    assert abs(tri / bs - 1 / 7) < 0.02, tri / bs
    keys = Counter(tuple(Et[b].flatten().int().tolist()) for b in range(bs))
    assert len(keys) == 70                                   # every graph of the sequence is visited


def test_sample_limit_has_target_degrees():
    g = torch.Generator().manual_seed(4)
    E, mask = batch(5)
    f = E.sum(2).long()
    m = (f.sum(1) // 2)
    Z = CHAIN.sample_limit(mask, m, generator=g, f=f)
    check_simple(Z, mask)
    assert torch.equal(Z.sum(2).long(), f)


def _guide(E, mask):
    from pd_construct.conditioning import pd_targets
    from pd_construct import data as D
    items, n_max = [], E.shape[1]
    for b in range(E.shape[0]):
        n = int(mask[b].sum())
        items.append(D.item_from_adj(E[b, :n, :n].numpy() > 0))
    bt = D.collate(items, max(it.K for it in items), n_max)
    m_k, _, cy_k = pd_targets(bt["f"], bt["node_mask"], bt["deaths"], bt["cycles"])
    return bt, {"f": bt["f"], "m_k": m_k, "beta1": cy_k[:, -1], "cycles": True,
                "strength": 2.0, "anneal": True}


def test_reverse_step_preserves_degrees():
    g = torch.Generator().manual_seed(6)
    E, mask = batch(7, bs=32)
    bt, guide = _guide(E, mask)                     # schedule order: f = degrees of bt["E"]
    E0, mask = bt["E"], bt["node_mask"]
    m = bt["m"]
    for pd_guide in (None, guide, dict(guide, hard=True)):
        Z = CHAIN.sample_limit(mask, m, generator=g, f=bt["f"])
        for s in reversed(range(T)):
            pred = torch.rand(Z.shape, generator=g)
            pred = 0.5 * (pred + pred.transpose(1, 2))
            Z = CHAIN.sample_zs(Z, pred, torch.full((Z.shape[0], 1), s + 1), torch.full((Z.shape[0], 1), s),
                                m, mask, generator=g, pd_guide=pd_guide)
            check_simple(Z, mask)
            assert torch.equal(Z.sum(2).long(), bt["f"]), s


def test_reverse_recovers_clean_graph_with_oracle():
    """With a perfect denoiser (logit +-8 on the clean graph) the reverse chain ends on the clean
    graph for most targets: the swaps go where the prediction says."""
    g = torch.Generator().manual_seed(8)
    E, mask = batch(9, bs=32, n_lo=8, n_hi=12)
    f = E.sum(2).long()
    m = f.sum(1) // 2
    Z = CHAIN.sample_limit(mask, m, generator=g, f=f)
    pred = torch.where(E > 0, torch.sigmoid(torch.tensor(8.0)), torch.sigmoid(torch.tensor(-8.0)))
    for s in reversed(range(T)):
        Z = CHAIN.sample_zs(Z, pred, torch.full((32, 1), s + 1), torch.full((32, 1), s), m, mask, generator=g)
    exact = sum(torch.equal(Z[b], E[b]) for b in range(32))
    assert exact >= 24, exact


def test_overlapping_candidates_never_both_apply():
    """(a,b),(c,d) and (c,d),(e,f) share (c,d): swaps are sequential on the current graph, so only
    one can use it. A path a-b, c-d, e-f with an oracle preferring both rewirings."""
    E = torch.zeros(1, 6, 6)
    for u, v in ((0, 1), (2, 3), (4, 5)):
        E[0, u, v] = E[0, v, u] = 1
    mask = torch.ones(1, 6, dtype=torch.bool)
    want = torch.zeros(1, 6, 6)
    for u, v in ((0, 3), (2, 1), (2, 5), (4, 3)):           # both swaps' new edges look real
        want[0, u, v] = want[0, v, u] = 1
    pred = torch.where(want > 0, 0.999, 0.001)
    g = torch.Generator().manual_seed(10)
    m = torch.tensor([3])
    for _ in range(200):
        Z = CHAIN.sample_zs(E, pred, torch.full((1, 1), T), torch.full((1, 1), 0), m, mask, generator=g)
        check_simple(Z, mask)
        assert torch.equal(Z.sum(2), E.sum(2))


def test_havel_hakimi_keeps_labels():
    from pd_construct.noise_degswap import havel_hakimi
    rng = np.random.default_rng(11)
    for _ in range(300):
        n = int(rng.integers(2, 15))
        G = nx.gnm_random_graph(n, int(rng.integers(0, n * (n - 1) // 2 + 1)), seed=int(rng.integers(1e9)))
        seq = [d for _, d in sorted(G.degree())]
        deg = [0] * n
        es = havel_hakimi(seq)
        assert len(set(map(frozenset, es))) == len(es) and all(u != v for u, v in es)
        for u, v in es:
            deg[u] += 1
            deg[v] += 1
        assert deg == seq


def test_apply_swaps_zero_and_tiny_graphs():
    E = torch.zeros(3, 4, 4)
    E[1, 0, 1] = E[1, 1, 0] = 1                              # one edge: no swap possible
    mask = torch.ones(3, 4, dtype=torch.bool)
    out, acc = apply_swaps(E > 0, torch.tensor([5, 5, 0]))
    assert torch.equal(out, E > 0) and int(acc.sum()) == 0


def test_swap_pd_delta_stage_term_is_exact_and_never_negative_at_a_compliant_graph():
    """pd_mask_rev 2. A swap is scored by the exact change of the per-stage edge counts (brute
    force: apply the swap, recount), and at a graph that matches its own diagram no swap may score
    as improving. The old score -- insertion deltas, removals negated -- gave 0 on the stage term
    for EVERY swap there, including the ones that move an edge between two exactly-full stages."""
    from pd_construct.noise_degswap import edge_list, swap_pd_delta
    from pd_construct.noise_switch import pd_terms
    g = torch.Generator().manual_seed(8)
    E, mask = batch(9, bs=24)
    bt, guide = _guide(E, mask)
    E0, mask, f = bt["E"], bt["node_mask"], bt["f"]
    bs, n, _ = E0.shape
    m_k = guide["m_k"]
    Kp1 = m_k.shape[1]
    stage = torch.maximum(f.unsqueeze(1), f.unsqueeze(2)).clamp(0, Kp1 - 1)
    triu = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)

    def stage_dist(adj):
        used = torch.zeros(bs, Kp1)
        used.scatter_add_(1, stage.reshape(bs, -1), (adj & triu).float().reshape(bs, -1))
        return (used - m_k).abs().sum(1)

    checked = costly = 0
    for start in ("compliant", "noised"):
        adj = E0 > 0
        if start == "noised":
            adj = CHAIN.forward_sample(E0, mask, torch.full((bs, 1), T // 2), generator=g) > 0
        t_all = pd_terms(adj, mask, f, m_k, guide["beta1"])
        t_stage = pd_terms(adj, mask, f, m_k, None, use_cycles=False)
        EI, mm = edge_list(adj)
        base = stage_dist(adj)
        for _ in range(40):
            i = (torch.rand(bs, generator=g) * mm).long().clamp(max=EI.shape[1] - 1)
            j = (torch.rand(bs, generator=g) * mm).long().clamp(max=EI.shape[1] - 1)
            R = torch.arange(bs)
            a, b, c, d = EI[R, i, 0], EI[R, i, 1], EI[R, j, 0], EI[R, j, 1]
            ok = ((i != j) & (a != c) & (a != d) & (b != c) & (b != d) & ~adj[R, a, d] & ~adj[R, c, b]
                  & (mm >= 2))
            idx = [x.view(bs, 1) for x in (R, a, b, c, d)]
            got = swap_pd_delta(t_stage, *idx).view(bs)
            full = swap_pd_delta(t_all, *idx).view(bs)
            new = adj.clone()
            for r in torch.nonzero(ok).flatten().tolist():
                new[r, a[r], b[r]] = new[r, b[r], a[r]] = False
                new[r, c[r], d[r]] = new[r, d[r], c[r]] = False
                new[r, a[r], d[r]] = new[r, d[r], a[r]] = True
                new[r, c[r], b[r]] = new[r, b[r], c[r]] = True
            want = stage_dist(new) - base
            assert torch.equal(got[ok], want[ok])
            checked += int(ok.sum())
            if start == "compliant":
                assert bool((got[ok] >= 0).all()) and bool((full[ok] >= 0).all())
                costly += int((got[ok] > 0).sum())
    assert checked > 300 and costly > 0, (checked, costly)
