"""Checks for conditioning.py. Small CPU torch, random graphs."""
import pathlib
import sys

import networkx as nx
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from pd_construct import data as D, pd_utils as P  # noqa: E402
from pd_construct.conditioning import PDConditioner, pd_targets  # noqa: E402
from pd_construct.noise_switch import SwitchChain  # noqa: E402


def items(seed=0, n_graphs=24):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_graphs):
        n = int(rng.integers(6, 18))
        G = nx.gnm_random_graph(n, int(rng.integers(n - 1, 2 * n)), seed=int(rng.integers(1e9)))
        out.append(D.item_from_adj(nx.to_numpy_array(G)))
    return out


def test_pd_targets_match_pd_counts():
    its = items()
    Kmax = max(it.K for it in its)
    b = D.collate(its, Kmax)
    m_k, cc_k, cy_k = pd_targets(b["f"], b["node_mask"], b["deaths"], b["cycles"])
    for i, it in enumerate(its):
        c = P.pd_counts(it.pd0, it.pd1, Kmax)
        assert np.array_equal(m_k[i].numpy(), c["m"]), i
        assert np.array_equal(cc_k[i].numpy(), c["cc"]), i
        assert np.array_equal(cy_k[i].numpy(), c["cy"]), i
        assert int(m_k[i].sum()) == it.m == b["m"][i]


def test_shapes_and_residuals():
    its = items(1)
    Kmax = max(it.K for it in its)
    nmax = max(it.n for it in its)
    b = D.collate(its, Kmax)
    cond = PDConditioner(Kmax, nmax)
    X, E, y = cond(b["E"], b["node_mask"], b["f"], b["deaths"], b["cycles"])
    bs, n = b["node_mask"].shape
    assert X.shape == (bs, n, cond.dims["X"]) and E.shape == (bs, n, n, cond.dims["E"]) and y.shape == (bs, cond.dims["y"])
    res = y[:, : 3 * (Kmax + 1)]
    assert torch.allclose(res, torch.zeros_like(res)), res.abs().max()      # clean graph: all residuals zero
    assert torch.allclose(X[..., Kmax + 1][b["node_mask"]], torch.zeros(int(b["node_mask"].sum())))  # f - deg = 0
    # padding rows carry nothing
    assert (X[~b["node_mask"]] == 0).all()
    # noisy graph at t = T/2: some residual non-zero for most graphs
    chain = SwitchChain.cosine(50)
    g = torch.Generator().manual_seed(0)
    Et = chain.forward_sample(b["E"], b["node_mask"], torch.full((bs, 1), 25), generator=g)
    X2, _, y2 = cond(Et, b["node_mask"], b["f"], b["deaths"], b["cycles"])
    res2 = y2[:, : 3 * (Kmax + 1)]
    assert (res2.abs().sum(1) > 0).float().mean() > 0.8
    # residual block agrees with pd_utils.residuals on each graph
    for i, it in enumerate(its):
        r = P.residuals(Et[i, :it.n, :it.n].numpy(), it.sched, it.pd0, it.pd1)   # (K_i+1, 3)
        got = res2[i].view(Kmax + 1, 3)[: it.K + 1] * it.n
        assert np.allclose(got.numpy(), r), (i, got, r)


def test_load_split_if_local_data():
    root = pathlib.Path(__file__).resolve().parents[3] / "data"
    cands = [p.parent.parent.name for p in root.glob("*/processed/test.pt")]
    if not cands:
        return
    its = D.load_split(root, cands[0], "test")
    assert len(its) > 0
    for it in its[:20]:
        assert P.is_compliant(it.adj, it.pd0, it.pd1)
        assert np.array_equal(it.adj.sum(1), it.f)                 # schedule order
    st = D.DatasetStats.of({"train": its, "val": its, "test": its})
    assert st.max_n_nodes == max(it.n for it in its) and st.K_max == max(it.K for it in its)


def test_batched_stage_counts_match_the_loop_exactly():
    """The batched stage_counts must give the reference loop's integers on every graph and stage:
    clean and noisy batches, sparse to dense, padded batches, sizes up to enzymes-like n."""
    import networkx as nx
    import numpy as np
    import torch
    from pd_construct import data as D
    from pd_construct.conditioning import _stage_counts_loop, stage_counts
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    for n_lo, n_hi, bs in ((3, 10, 128), (10, 30, 32), (30, 70, 8)):
        items = [D.item_from_adj(nx.to_numpy_array(nx.gnm_random_graph(int(n), int(rng.integers(n - 1, 2 * n)),
                                                                        seed=int(rng.integers(1 << 30)))))
                 for n in rng.integers(n_lo, n_hi, bs)]
        K = max(it.K for it in items)
        b = D.collate(items, K)
        mask = b["node_mask"]
        pm = (mask.unsqueeze(1) & mask.unsqueeze(2)).float()
        for E in [b["E"]] + [(lambda r: (torch.triu(r, 1) + torch.triu(r, 1).transpose(1, 2)) * pm)(
                (torch.rand_like(b["E"]) < p).float()) for p in (0.02, 0.15, 0.5, 0.9)]:
            for Kp1 in (K + 1, max(1, K - 1)):              # also with stages clamped below K
                ref = _stage_counts_loop(E, mask, b["f"], Kp1)
                got = stage_counts(E, mask, b["f"], Kp1)
                assert torch.equal(ref[0], got[0]) and torch.equal(ref[1], got[1]) and torch.equal(ref[2], got[2])
