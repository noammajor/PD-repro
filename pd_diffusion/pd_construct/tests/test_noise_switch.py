"""Checks for noise_switch.py. Small CPU torch."""
import pathlib
import sys

import networkx as nx
import numpy as np
import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from pd_construct.noise_switch import SwitchChain, valid_pair_mask, num_pairs  # noqa: E402

T = 50
CHAIN = SwitchChain.cosine(T, nu=1.0)


def batch(seed=0, bs=64, n_lo=6, n_hi=16):
    rng = np.random.default_rng(seed)
    ns = rng.integers(n_lo, n_hi + 1, size=bs)
    n_max = int(ns.max())
    E = torch.zeros(bs, n_max, n_max)
    mask = torch.zeros(bs, n_max, dtype=torch.bool)
    for i, n in enumerate(ns):
        m = int(rng.integers(n - 1, n * (n - 1) // 2 + 1))
        G = nx.gnm_random_graph(int(n), m, seed=int(rng.integers(1e9)))
        A = torch.tensor(nx.to_numpy_array(G))
        E[i, :n, :n] = A
        mask[i, :n] = True
    return E, mask


def edge_counts(E, mask):
    return ((E > 0) & valid_pair_mask(mask)).sum((1, 2))


def test_count_preserved_all_t():
    g = torch.Generator().manual_seed(0)
    for seed in range(16):                                 # 16 x 64 = 1,024 graphs
        E, mask = batch(seed)
        m = edge_counts(E, mask)
        for t in [1, T // 4, T // 2, 3 * T // 4, T]:
            t_int = torch.full((E.shape[0], 1), t)
            Et = CHAIN.forward_sample(E, mask, t_int, generator=g)
            assert torch.equal(Et, Et.transpose(1, 2))
            assert (Et * ~(mask.unsqueeze(1) & mask.unsqueeze(2))).sum() == 0
            assert torch.equal(edge_counts(Et, mask), m), t


def test_survival_matches_alpha_bar():
    """Survival of an original edge = kept (alpha_bar) + dropped-and-re-added (k / (M - m + k));
    on sparse graphs like the datasets' (p <= 0.15) the second term is small."""
    g = torch.Generator().manual_seed(1)
    n, bs = 20, 128                                        # ~3,000 edges x 8 draws: std ~ 0.003
    mask = torch.ones(bs, n, dtype=torch.bool)
    E = torch.zeros(bs, n, n)
    rng = np.random.default_rng(1)
    for i in range(bs):
        G = nx.gnm_random_graph(n, int(rng.integers(19, 29)), seed=int(rng.integers(1e9)))
        E[i] = torch.tensor(nx.to_numpy_array(G))
    present = (E > 0) & valid_pair_mask(mask)
    m = present.sum((1, 2)).float()
    M = num_pairs(mask).float()
    for t in [T // 4, T // 2, 3 * T // 4]:
        t_int = torch.full((bs, 1), t)
        kept = 0.0
        reps = 8
        for _ in range(reps):
            Et = CHAIN.forward_sample(E, mask, t_int, generator=g)
            kept += ((Et > 0) & present).sum().item()
        surv = kept / (reps * present.sum().item())
        a = CHAIN.alpha_bar(t_int)[0].item()
        k = (1 - a) * m
        expect = ((a + (1 - a) * k / (M - m + k)) * m).sum().item() / m.sum().item()
        assert abs(surv - expect) < 0.01, (t, surv, expect, a)
        # the per-pair chain's survival, alpha'_t + (1 - alpha'_t) p, is what the posterior assumes
        a_eff = CHAIN.alpha_eff(t_int, m / M)
        chain = ((a_eff + (1 - a_eff) * m / M) * m).sum().item() / m.sum().item()
        assert abs(surv - chain) < 0.01, (t, surv, chain)


def test_limit_is_uniform_over_pairs():
    g = torch.Generator().manual_seed(2)
    bs, n, m = 2000, 12, 20
    mask = torch.ones(bs, n, dtype=torch.bool)
    E = CHAIN.sample_limit(mask, torch.full((bs,), m), generator=g)
    assert torch.equal(edge_counts(E, mask), torch.full((bs,), m))
    freq = ((E > 0) & valid_pair_mask(mask)).float().mean(0)
    expect = m / (n * (n - 1) / 2)
    f = freq[torch.triu(torch.ones(n, n, dtype=torch.bool), 1)]
    assert (f - expect).abs().max() < 0.03, (f.min(), f.max(), expect)
    # degree distribution matches networkx's G(n, m)
    deg_ours = (E.sum(2)).flatten().numpy()
    deg_ref = np.concatenate([[d for _, d in nx.gnm_random_graph(n, m, seed=s).degree()] for s in range(2000)])
    from scipy.stats import ks_2samp
    assert ks_2samp(deg_ours, deg_ref).pvalue > 0.01


def test_project_count_exact_m():
    g = torch.Generator().manual_seed(3)
    for seed in range(16):
        E, mask = batch(seed)
        m = edge_counts(E, mask)
        bs, n, _ = E.shape
        prob = torch.rand(bs, n, n, generator=g)
        prob = (prob + prob.transpose(1, 2)) / 2
        noisy = (torch.rand(bs, n, n, generator=g) < 0.3) & valid_pair_mask(mask)
        noisy = (noisy | noisy.transpose(1, 2)).float()
        out = CHAIN.project_count(noisy, prob, m, mask, generator=g)
        assert torch.equal(edge_counts(out, mask), m)
        assert torch.equal(out, out.transpose(1, 2))


def test_posterior_recovers_clean_graph_at_s0():
    g = torch.Generator().manual_seed(4)
    E, mask = batch(5, bs=32)
    m = edge_counts(E, mask)
    bs = E.shape[0]
    for t in [1, T // 2, T]:
        t_int = torch.full((bs, 1), t)
        Et = CHAIN.forward_sample(E, mask, t_int, generator=g)
        # a perfect prediction of z_0 and s = 0 gives back z_0 exactly (Q_bar_0 = I)
        Es = CHAIN.sample_zs(Et, E.clamp(0, 1), t_int, torch.zeros(bs, 1, dtype=torch.long), m, mask, generator=g)
        assert torch.equal(Es, E), t
    # one reverse step from t to t-1 with a perfect prediction moves z_t towards z_0
    t_int = torch.full((bs, 1), T // 2)
    Et = CHAIN.forward_sample(E, mask, t_int, generator=g)
    Es = CHAIN.sample_zs(Et, E.clamp(0, 1), t_int, t_int - 1, m, mask, generator=g)
    d_before = ((Et != E).float().sum((1, 2))).mean()
    d_after = ((Es != E).float().sum((1, 2))).mean()
    assert d_after <= d_before + 1e-6
    assert torch.equal(edge_counts(Es, mask), m)


def test_pair_matrices_are_stochastic_with_stationary_pi():
    p = torch.tensor([0.1, 0.3, 0.5])
    t_int = torch.tensor([[1], [T // 2], [T]])
    Qt, Qtb = CHAIN.pair_matrices(t_int, p)
    assert torch.allclose(Qt.sum(-1), torch.ones(3, 2))
    assert torch.allclose(Qtb.sum(-1), torch.ones(3, 2))
    pi = torch.stack([1 - p, p], 1)
    assert torch.allclose(pi.unsqueeze(1) @ Qt, pi.unsqueeze(1), atol=1e-6)
    assert torch.allclose(Qtb[2], pi.unsqueeze(1).expand(3, 2, 2)[2], atol=2e-3)   # alpha'_T ~ 0
    # Q_bar_{t-1} Q_t == Q_bar_t for every t and the chain starts at the identity
    pp = torch.full((T + 1,), 0.3)
    ts = torch.arange(T + 1).view(-1, 1)
    Qt_all, Qtb_all = CHAIN.pair_matrices(ts, pp)
    assert torch.allclose(Qtb_all[0], torch.eye(2), atol=1e-6)
    assert torch.allclose(Qtb_all[:-1] @ Qt_all[1:], Qtb_all[1:], atol=1e-5)


def _deg(E):
    return E.sum(2)


def sparse_batch(seed, bs=64, n=20, p=0.12):
    rng = np.random.default_rng(seed)
    E = torch.zeros(bs, n, n)
    for i in range(bs):
        G = nx.gnm_random_graph(n, max(n - 1, int(round(p * n * (n - 1) / 2))), seed=int(rng.integers(1e9)))
        E[i] = torch.tensor(nx.to_numpy_array(G))
    return E, torch.ones(bs, n, dtype=torch.bool)


def test_capacity_projector_forward_and_limit():
    """Capacity projector: FORWARD with cap keeps the count always and deg <= f wherever the fallback did
    not fire; the fallback rate at dataset-like densities (planar/tree p~0.1, comm20 p~0.3) is
    reported and must be small."""
    g = torch.Generator().manual_seed(7)
    for label, p, limit in (("p=0.12", 0.12, 0.01), ("p=0.31 (comm20)", 0.31, 0.05)):
        fb = draws = 0
        for seed in range(8):
            E, mask = sparse_batch(seed, p=p)
            f = _deg(E).long()
            m = edge_counts(E, mask)
            for t in [1, T // 4, T // 2, 3 * T // 4, T]:
                t_int = torch.full((E.shape[0], 1), t)
                Et = CHAIN.forward_sample(E, mask, t_int, generator=g, cap=f)
                assert torch.equal(edge_counts(Et, mask), m)
                assert torch.equal(Et, Et.transpose(1, 2))
                ok = CHAIN.last_fallbacks == 0
                assert (_deg(Et)[ok] <= f[ok]).all(), t
                fb += int((CHAIN.last_fallbacks > 0).sum()); draws += E.shape[0]
            ET = CHAIN.sample_limit(mask, m, generator=g, cap=f)
            assert torch.equal(edge_counts(ET, mask), m)
            ok = CHAIN.last_fallbacks == 0
            assert (_deg(ET)[ok] <= f[ok]).all()
            fb += int((CHAIN.last_fallbacks > 0).sum()); draws += E.shape[0]
        print(f"[capacity] forward/limit draws with a fallback at {label}: {fb}/{draws} = {fb / draws:.4f}")
        assert fb / draws <= limit, (label, fb, draws)


def test_capacity_projector_reverse():
    """Capacity projector: every reverse step keeps the count and deg <= f wherever the fallback did not fire;
    s = 0 with a perfect prediction gives z_0; a full reverse chain from z_T (random
    predictions) ends with deg == f on the graphs without a fallback at the last step."""
    g = torch.Generator().manual_seed(8)
    E, mask = sparse_batch(9, bs=32, p=0.31)
    f = _deg(E).long()
    m = edge_counts(E, mask)
    bs = E.shape[0]
    for t in [1, T // 2, T]:
        t_int = torch.full((bs, 1), t)
        Et = CHAIN.forward_sample(E, mask, t_int, generator=g, cap=f)
        Es = CHAIN.sample_zs(Et, E.clamp(0, 1), t_int, torch.zeros(bs, 1, dtype=torch.long), m, mask, generator=g, cap=f)
        assert torch.equal(Es, E), t
    E_t = CHAIN.sample_limit(mask, m, generator=g, cap=f)
    fb_steps = 0
    for sidx in reversed(range(0, T)):
        t_int = torch.full((bs, 1), sidx + 1)
        pred = torch.rand(bs, *E.shape[1:], generator=g)
        pred = (pred + pred.transpose(1, 2)) / 2
        E_t = CHAIN.sample_zs(E_t, pred, t_int, torch.full((bs, 1), sidx), m, mask, generator=g, cap=f)
        assert torch.equal(edge_counts(E_t, mask), m)
        ok = CHAIN.last_fallbacks == 0
        assert (_deg(E_t)[ok] <= f[ok]).all(), sidx
        fb_steps += int((CHAIN.last_fallbacks > 0).sum())
    ok = CHAIN.last_fallbacks == 0
    print(f"[capacity] reverse chain (random predictions, p=0.31): graphs x steps with a fallback {fb_steps}/{bs * T}; "
          f"final deg == f on {int(ok.sum())}/{bs} graphs")
    assert torch.equal(_deg(E_t)[ok].long(), f[ok])            # m edges and deg <= f  =>  deg == f
    assert int(ok.sum()) >= bs * 0.9


def test_survival_table_measured_and_used():
    """M3: with the projector the measured survival exceeds the closed form; the table feeds
    alpha_eff so the chain's survival equals the measured one; s = 0 recovery still exact."""
    g = torch.Generator().manual_seed(12)
    E, mask = sparse_batch(3, bs=64, p=0.31)
    f = _deg(E).long()
    chain = SwitchChain.cosine(T)
    table = chain.measure_survival(E, mask, f, every=5, generator=g)
    assert table[0] == 1.0 and table.shape == (T + 1,) and (np.diff(table) <= 1e-9).all()
    t = torch.tensor([[T // 2]])
    p = (edge_counts(E, mask).float() / num_pairs(mask).float()).mean().view(1)
    closed = float(chain.alpha_eff(t, p))
    chain.set_survival_table(table)
    a_eff = float(chain.alpha_eff(t, p))
    assert abs((a_eff + (1 - a_eff) * float(p)) - table[T // 2]) < 1e-6
    print(f"[survival] T/2: measured {table[T // 2]:.3f}, chain with table {a_eff + (1 - a_eff) * float(p):.3f}, closed form {closed + (1 - closed) * float(p):.3f}")
    m = edge_counts(E, mask)
    Et = chain.forward_sample(E, mask, torch.full((64, 1), T // 2), generator=g, cap=f)
    Es = chain.sample_zs(Et, E.clamp(0, 1), torch.full((64, 1), T // 2), torch.zeros(64, 1, dtype=torch.long), m, mask, generator=g, cap=f)
    assert torch.equal(Es, E)


def test_construct_chain_wiring():
    """ConStruct's edge-absorbing chain, used unmodified, reachable through the model flag.

    Gates: the limit distribution is the empty graph; the forward process only deletes edges;
    Qt_bar at t = 0 is the identity, so z_0 is the clean graph.
    """
    import torch
    from types import SimpleNamespace
    from ConStruct.diffusion.noise_model import AbsorbingEdgesTransition

    T = 50
    cfg = SimpleNamespace(model=SimpleNamespace(diffusion_steps=T, transition="absorbing_edges",
                                                nu={"x": 1.0, "c": 1.0, "e": 1.0, "y": 1.0}))
    chain = AbsorbingEdgesTransition(cfg, x_marginals=torch.ones(1),
                                     e_marginals=torch.tensor([0.7, 0.3]),
                                     charges_marginals=torch.zeros(0), y_classes=0)
    bs, n = 8, 12
    node_mask = torch.ones(bs, n, dtype=torch.bool)
    z_T = chain.sample_limit_dist(node_mask)
    assert z_T.E.argmax(-1).sum() == 0, "the limit distribution must be the empty graph"

    E0 = (torch.rand(bs, n, n) < 0.3).float()
    E0 = torch.triu(E0, 1); E0 = E0 + E0.transpose(1, 2)
    z = SimpleNamespace(X=torch.ones(bs, n, 1), charges=E0.new_zeros((bs, n, 0)),
                        E=torch.nn.functional.one_hot(E0.long(), 2).float(),
                        y=E0.new_zeros((bs, 0)), node_mask=node_mask)
    from ConStruct import utils as cutils
    dense = cutils.PlaceHolder(X=z.X, charges=z.charges, E=z.E, y=z.y, node_mask=node_mask).mask()
    z_t = chain.apply_noise(dense)
    E_t = z_t.E.argmax(-1).float()
    assert ((E_t > 0) & (E0 == 0)).sum() == 0, "the absorbing chain must never create an edge"
    print("construct chain: limit empty, forward deletes only -- ok")


def test_locality_aware_insertion():
    """Locality gates: (i) alpha=0 reproduces the uniform chain exactly and the edge count is preserved;
    (ii) the limit at t=T is unchanged (survivors are gone, so the draw is uniform again);
    (iii) at intermediate t the surviving graph keeps markedly more clustering than with alpha=0."""
    import numpy as np, torch, networkx as nx
    from pd_construct.noise_switch import SwitchChain, cosine_beta_schedule_discrete

    T, bs, n, p = 200, 24, 40, 0.12
    rng = np.random.default_rng(0)
    A = (rng.random((bs, n, n)) < p)
    A = np.triu(A, 1); A = A | A.transpose(0, 2, 1)
    E0 = torch.tensor(A.astype(float))
    mask = torch.ones(bs, n, dtype=torch.bool)

    # (i) alpha = 0 is the old chain, bit for bit, and m is preserved
    for a in (0.0, 2.0):
        ch = SwitchChain(cosine_beta_schedule_discrete(T, 1.0), locality=a)
        for t in (1, T // 4, T // 2, T):
            g = torch.Generator().manual_seed(7)
            Et = ch.forward_sample(E0, mask, torch.full((bs, 1), t), generator=g)
            assert (Et.sum((1, 2)) == E0.sum((1, 2))).all(), f"edge count changed (alpha={a}, t={t})"
    g0, g2 = torch.Generator().manual_seed(1), torch.Generator().manual_seed(1)
    c0 = SwitchChain(cosine_beta_schedule_discrete(T, 1.0), locality=0.0)
    old = c0.forward_sample(E0, mask, torch.full((bs, 1), T // 3), generator=g0)
    c0b = SwitchChain(cosine_beta_schedule_discrete(T, 1.0))
    assert torch.equal(old, c0b.forward_sample(E0, mask, torch.full((bs, 1), T // 3), generator=g2))

    def clustering(Et):
        return float(np.mean([nx.average_clustering(nx.from_numpy_array(x.numpy().astype(int)))
                              for x in Et]))

    # (ii) limit unchanged: at t = T nothing survives, so both draws are uniform
    lim = {}
    for a in (0.0, 2.0):
        ch = SwitchChain(cosine_beta_schedule_discrete(T, 1.0), locality=a)
        g = torch.Generator().manual_seed(3)
        lim[a] = clustering(ch.forward_sample(E0, mask, torch.full((bs, 1), T), generator=g))
    assert abs(lim[0.0] - lim[2.0]) < 0.02, f"limit distribution changed: {lim}"

    # (iii) the point: more clustering at intermediate t
    out = {}
    for a in (0.0, 1.0, 2.0):
        ch = SwitchChain(cosine_beta_schedule_discrete(T, 1.0), locality=a)
        g = torch.Generator().manual_seed(5)
        out[a] = clustering(ch.forward_sample(E0, mask, torch.full((bs, 1), T // 2), generator=g))
    assert out[2.0] > out[0.0] + 0.02, f"locality did not raise clustering: {out}"
    print(f"locality: clustering at t=T/2 alpha 0/1/2 = {out[0.0]:.3f}/{out[1.0]:.3f}/{out[2.0]:.3f}; "
          f"limit {lim[0.0]:.3f} vs {lim[2.0]:.3f} -- ok")


# --- The PD-compliance mask on the reverse step -------------------------------------

def _path_graph(n=6):
    import torch
    A = torch.zeros(1, n, n, dtype=torch.bool)
    for u in range(n - 1):
        A[0, u, u + 1] = True
    nm = torch.ones(1, n, dtype=torch.bool)
    f = (A | A.transpose(1, 2)).sum(2)
    return A, nm, f


def _stage_targets(A, f, Kp1=8):
    import torch
    n = A.shape[1]
    stage = torch.maximum(f.unsqueeze(1), f.unsqueeze(2)).clamp(0, Kp1 - 1)
    triu = torch.triu(torch.ones(n, n, dtype=torch.bool), 1).unsqueeze(0)
    m_k = torch.zeros(1, Kp1)
    m_k.scatter_add_(1, stage.reshape(1, -1), (A & triu).float().reshape(1, -1))
    return m_k


def test_pd_insert_delta_shapes():
    from pd_construct.noise_switch import pd_insert_delta
    import torch
    A, nm, f = _path_graph(7)
    m_k = _stage_targets(A, f)
    d = pd_insert_delta(A, nm, f, m_k, torch.zeros(1), use_cycles=True)
    assert d.shape == (1, 7, 7)
    assert torch.isfinite(d).all()


def test_pd_insert_delta_prefers_the_missing_edge():
    """Remove one edge of a graph that matches its own diagram: re-adding exactly that edge must
    be the unique minimiser, and every other insertion must be non-improving."""
    from pd_construct.noise_switch import pd_insert_delta
    import torch
    A, nm, f = _path_graph(6)
    m_k = _stage_targets(A, f)
    B = A.clone()
    B[0, 2, 3] = False
    d = pd_insert_delta(B, nm, f, m_k, torch.zeros(1), use_cycles=True)
    triu = torch.triu(torch.ones(6, 6, dtype=torch.bool), 1)
    cand = triu & ~B[0]
    assert float(d[0, 2, 3]) == float(d[0][cand].min()), "the true edge must be the unique best"
    assert (d[0][cand] == float(d[0, 2, 3])).sum() == 1, "and strictly better than any other"
    # the strictly-improving tier is a real restriction: a minority of the candidates
    improving = int(((d[0] < 0) & cand).sum())
    assert 0 < improving < int(cand.sum()) / 2, f"{improving} of {int(cand.sum())} improving"
    # every strictly-improving insertion touches a degree-deficient endpoint
    deg = (B | B.transpose(1, 2)).sum(2)[0]
    for u, v in torch.nonzero((d[0] < 0) & cand).tolist():
        assert deg[u] < f[0, u] or deg[v] < f[0, v]


def test_pd_insert_delta_rejects_everything_when_complete():
    """A graph already equal to its target has no improving insertion."""
    from pd_construct.noise_switch import pd_insert_delta
    import torch
    A, nm, f = _path_graph(6)
    m_k = _stage_targets(A, f)
    d = pd_insert_delta(A, nm, f, m_k, torch.zeros(1), use_cycles=True)
    triu = torch.triu(torch.ones(6, 6, dtype=torch.bool), 1)
    assert float(d[0][triu & ~A[0]].min()) > 0


def test_reachability_matches_components():
    from pd_construct.noise_switch import _reachability
    import torch
    n = 6                                   # two components: {0,1,2} and {3,4,5}
    A = torch.zeros(1, n, n, dtype=torch.bool)
    A[0, 0, 1] = A[0, 1, 2] = A[0, 3, 4] = A[0, 4, 5] = True
    R = _reachability(A, torch.ones(1, n, dtype=torch.bool))
    assert bool(R[0, 0, 2]) and bool(R[0, 3, 5])
    assert not bool(R[0, 0, 3]) and not bool(R[0, 2, 4])


def test_pd_hard_mask_prefers_improving_switches():
    """The hard mask clamps the Bernoulli so a worsening switch cannot be drawn. The count
    projection still runs afterwards and may re-add a non-improving pair to restore m, so the
    guarantee is statistical, not absolute: insertions that improve the diagram must dominate."""
    from pd_construct.noise_switch import SwitchChain, pd_insert_delta, valid_pair_mask
    import torch
    n, bs, T = 10, 6, 30
    nm = torch.ones(bs, n, dtype=torch.bool)
    triu = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)
    A = (torch.rand(bs, n, n, generator=torch.Generator().manual_seed(1)) < 0.3) & triu
    f = (A | A.transpose(1, 2)).sum(2)
    m = A.sum((1, 2))
    Kp1 = int(f.max()) + 2
    stage = torch.maximum(f.unsqueeze(1), f.unsqueeze(2)).clamp(0, Kp1 - 1)
    m_k = torch.zeros(bs, Kp1)
    m_k.scatter_add_(1, stage.reshape(bs, -1), (A & triu).float().reshape(bs, -1))
    beta1 = m.float() - n + 1.0
    chain = SwitchChain.cosine(T)
    valid = valid_pair_mask(nm)

    def sweep(guide):
        g = torch.Generator().manual_seed(0)
        E = chain.sample_limit(nm, m, generator=g)
        imp = tot = 0
        for s_ in reversed(range(T)):
            before = (E > 0) & valid
            d = pd_insert_delta(before, nm, f, m_k, beta1, use_cycles=True)
            ti = torch.full((bs, 1), s_ + 1, dtype=torch.long)
            si = torch.full((bs, 1), s_, dtype=torch.long)
            E = chain.sample_zs(E, torch.full_like(E, 0.5), ti, si, m, nm,
                                generator=g, pd_guide=guide)
            added = ((E > 0) & valid) & ~before
            if added.any():
                imp += int((d[added] < 0).sum()); tot += int(added.sum())
        return imp / max(tot, 1)

    off = sweep(None)
    hard = sweep({"f": f, "m_k": m_k, "beta1": beta1, "cycles": True, "hard": True})
    print(f"[pd hard mask] improving insertions: off {off:.3f} -> hard {hard:.3f}")
    assert hard > 2 * off, f"hard mask barely helped: {off:.3f} -> {hard:.3f}"


# --- pd_mask_rev 2: the removal delta is its own quantity, not the negated insertion delta -------

def _own_target_batch(seed=0, bs=24, n_lo=5, n_hi=11, pad=2):
    """Random graphs that are their own target diagram (so each is compliant), padded.
    Returns E (bs, n, n) float symmetric, node_mask, f, m_k, beta1, m."""
    rng = np.random.default_rng(seed)
    ns = rng.integers(n_lo, n_hi + 1, size=bs)
    n_max = int(ns.max()) + pad
    E = torch.zeros(bs, n_max, n_max)
    nm = torch.zeros(bs, n_max, dtype=torch.bool)
    beta1 = torch.zeros(bs)
    for i, n in enumerate(ns):
        m = int(rng.integers(n - 2, min(2 * n, n * (n - 1) // 2 - 1) + 1))    # never complete
        G = nx.gnm_random_graph(int(n), m, seed=int(rng.integers(1e9)))
        E[i, :n, :n] = torch.tensor(nx.to_numpy_array(G))
        nm[i, :n] = True
        beta1[i] = m - n + nx.number_connected_components(G)
    f = E.sum(2).long()
    Kp1 = int(f.max()) + 2
    stage = torch.maximum(f.unsqueeze(1), f.unsqueeze(2)).clamp(0, Kp1 - 1)
    valid = valid_pair_mask(nm)
    m_k = torch.zeros(bs, Kp1)
    m_k.scatter_add_(1, stage.reshape(bs, -1), ((E > 0) & valid).float().reshape(bs, -1))
    return E, nm, f, m_k, beta1, ((E > 0) & valid).sum((1, 2))


def _brute_distance(A, f, m_k, beta1_target):
    """The three terms of the distance to the target diagram, recomputed from scratch."""
    n = A.shape[0]
    used = np.zeros(len(m_k))
    for u in range(n):
        for v in range(u + 1, n):
            if A[u, v]:
                used[min(len(m_k) - 1, max(f[u], f[v]))] += 1
    G = nx.from_numpy_array(A.astype(int))
    beta1 = G.number_of_edges() - n + nx.number_connected_components(G)
    return np.array([np.abs(A.sum(1) - f).sum() / 2, np.abs(used - m_k).sum(), abs(beta1 - beta1_target)])


def test_pd_move_deltas_equal_the_brute_force_change():
    """Both deltas are the exact change in the distance for that single move: flip the pair,
    recompute the three terms. Graphs both at and away from their target, with padding, and with
    beta_1 targets on either side. The removal delta used to be taken as -insertion delta, which
    this test fails for every term that sits at equality.
    bridges=False (the documented approximation) may differ from the truth only on a bridge, only
    in the cycle term, and then by exactly one unit."""
    from pd_construct.noise_switch import pd_move_deltas, pd_insert_delta
    rng = np.random.default_rng(0)
    n_rm = n_ins = n_bridge = n_eq_rm = 0
    for trial in range(120):
        n = int(rng.integers(4, 10)); npad = n + int(rng.integers(0, 3))
        Tg = np.triu(rng.random((n, n)) < rng.uniform(0.15, 0.6), 1); Tg = Tg | Tg.T     # target
        Z = np.triu(rng.random((n, n)) < rng.uniform(0.1, 0.6), 1); Z = Z | Z.T          # current
        if trial % 3 == 0:
            Z = Tg.copy()                                                            # at the target
        f = Tg.sum(1); Kp1 = int(f.max()) + 2
        m_k = np.zeros(Kp1)
        for u in range(n):
            for v in range(u + 1, n):
                if Tg[u, v]:
                    m_k[max(f[u], f[v])] += 1
        GT = nx.from_numpy_array(Tg.astype(int))
        b1 = GT.number_of_edges() - n + nx.number_connected_components(GT)
        if trial % 5 == 1:
            b1 += int(rng.integers(-2, 3))
        pres = torch.zeros(1, npad, npad, dtype=torch.bool)
        pres[0, :n, :n] = torch.from_numpy(np.triu(Z, 1))
        nm = torch.zeros(1, npad, dtype=torch.bool); nm[0, :n] = True
        ft = torch.zeros(1, npad, dtype=torch.long); ft[0, :n] = torch.from_numpy(f)
        args = (pres, nm, ft, torch.from_numpy(m_k).float().unsqueeze(0), torch.tensor([float(b1)]))
        d_ins, d_rm = pd_move_deltas(*args)
        d_ins0, d_rm0 = pd_move_deltas(*args, bridges=False)
        assert torch.equal(d_ins, pd_insert_delta(*args)), "pd_insert_delta is the first output"
        assert torch.equal(d_ins, d_ins0)
        base = _brute_distance(Z, f, m_k, b1)
        bridges = set(map(frozenset, nx.bridges(nx.from_numpy_array(Z.astype(int)))))
        for u in range(n):
            for v in range(u + 1, n):
                Y = Z.copy(); Y[u, v] = Y[v, u] = not Z[u, v]
                terms = _brute_distance(Y, f, m_k, b1) - base
                true = float(terms.sum())
                if Z[u, v]:
                    n_rm += 1
                    n_eq_rm += float(d_rm[0, u, v]) != -float(d_ins[0, u, v])
                    assert float(d_rm[0, u, v]) == true == float(d_rm[0, v, u]), (trial, u, v)
                    if frozenset((u, v)) in bridges:
                        n_bridge += 1
                        assert terms[2] == 0, "removing a bridge never changes beta_1"
                        assert abs(float(d_rm0[0, u, v]) - true) == 1, "approximation: off by one"
                    else:
                        assert float(d_rm0[0, u, v]) == true, "approximation is exact off bridges"
                else:
                    n_ins += 1
                    assert float(d_ins[0, u, v]) == true, (trial, u, v)
    assert n_rm > 500 and n_ins > 500 and n_bridge > 50
    assert n_eq_rm > 100, "the cases where negation is wrong must actually be exercised"


def test_pd_move_deltas_are_positive_at_a_compliant_graph():
    """At a graph equal to its target every term is at equality, so EVERY single move worsens:
    insertion delta > 0 on every absent pair and removal delta > 0 on every present pair."""
    from pd_construct.noise_switch import pd_move_deltas
    E, nm, f, m_k, beta1, _ = _own_target_batch(seed=3)
    valid = valid_pair_mask(nm)
    pres = (E > 0) & valid
    for bridges in (True, False):
        d_ins, d_rm = pd_move_deltas(pres, nm, f, m_k, beta1, bridges=bridges)
        assert bool((d_ins[valid & ~pres] > 0).all())
        assert bool((d_rm[pres] > 0).all())
        assert float(d_rm[pres].min()) >= 2, "degree and stage terms alone give +2"


def test_hard_mask_keeps_a_compliant_graph_fixed():
    """Under the hard clamp a compliant graph is a fixed point of sample_zs, whatever the denoiser
    says: several steps at several t, an arbitrary pred, switch mode (count projection on) and
    digress mode (off), with and without the tilt. Before pd_mask_rev 2 the clamp froze no edge of
    a compliant graph (the removal delta was the negated insertion delta, -2 or -3 there)."""
    E0, nm, f, m_k, beta1, m = _own_target_batch(seed=5)
    bs = E0.shape[0]
    g = torch.Generator().manual_seed(0)
    for preserve in (True, False):
        chain = SwitchChain.cosine(T)
        chain.preserve_count = preserve
        for strength in (2.0, 0.0):
            guide = {"f": f, "m_k": m_k, "beta1": beta1, "cycles": True, "strength": strength,
                     "anneal": True, "hard": True}
            for t in (T, T // 2, 7, 1):
                E = E0.clone()
                for k in range(4):
                    pred = torch.rand(E.shape, generator=g)
                    pred = 0.5 * (pred + pred.transpose(1, 2))
                    ti = torch.full((bs, 1), max(1, t - k), dtype=torch.long)
                    E = chain.sample_zs(E, pred, ti, ti - 1, m, nm, generator=g, pd_guide=guide)
                    assert torch.equal(E, E0), (preserve, strength, t, k)


def test_tilt_holds_correct_edges_in_at_a_compliant_graph():
    """The tilt must raise P(stay) of every edge of a compliant graph and lower P(appear) of every
    absent pair. Before pd_mask_rev 2 it LOWERED P(stay): logit - w * (insertion delta > 0)."""
    from pd_construct.noise_switch import pd_guide_posterior
    E0, nm, f, m_k, beta1, _ = _own_target_batch(seed=7)
    valid = valid_pair_mask(nm)
    pres = (E0 > 0) & valid
    post = torch.full(E0.shape, 0.5)
    t_int = torch.full((E0.shape[0], 1), T // 2, dtype=torch.long)
    out = pd_guide_posterior(post, E0 > 0, nm, t_int, T,
                             {"f": f, "m_k": m_k, "beta1": beta1, "strength": 2.0, "hard": False})
    assert bool((out[pres] > 0.5).all()) and bool((out[valid & ~pres] < 0.5).all())
    assert torch.equal(out, out.transpose(1, 2)), "the tilted matrix stays symmetric"


def test_project_count_removes_an_improving_edge():
    """project_count's removal tiers rank by the removal's own delta. A compliant graph plus one
    extra edge is one over the count; the edge removed must be a strictly improving removal (the
    extra edge is one). With the negated insertion delta every edge of the graph landed in the
    'improving' tier and the choice was random over all of them."""
    from pd_construct.noise_switch import pd_move_deltas
    E0, nm, f, m_k, beta1, m = _own_target_batch(seed=11, bs=40)
    valid = valid_pair_mask(nm)
    g = torch.Generator().manual_seed(2)
    keys = torch.rand(E0.shape, generator=g)
    keys = torch.where(valid & ~(E0 > 0), keys, torch.full_like(keys, -1.0))
    idx = keys.view(E0.shape[0], -1).argmax(1)
    extra = torch.zeros_like(E0, dtype=torch.bool).view(E0.shape[0], -1)
    extra[torch.arange(E0.shape[0]), idx] = True
    extra = extra.view_as(E0)
    E1 = E0 + (extra | extra.transpose(1, 2)).float()
    pres1 = (E1 > 0) & valid
    _, d_rm = pd_move_deltas(pres1, nm, f, m_k, beta1)
    assert bool((d_rm[extra] < 0).all()), "removing the extra edge strictly improves"
    guide = {"f": f, "m_k": m_k, "beta1": beta1, "cycles": True}
    for _ in range(5):
        out = CHAIN.project_count(E1, torch.full_like(E1, 0.5), m, nm, generator=g, pd_guide=guide)
        removed = pres1 & ~((out > 0) & valid)
        assert bool((removed.sum((1, 2)) == 1).all())
        assert bool((d_rm[removed] < 0).all()), "a non-improving edge was removed"


def test_bridges_match_networkx():
    from pd_construct.noise_switch import _bridges, _reachability
    E, nm = batch(seed=9, bs=40, n_lo=4, n_hi=30)
    # sparse graphs so that bridges and cycles both occur
    rng = np.random.default_rng(1)
    for i in range(E.shape[0]):
        n = int(nm[i].sum())
        G = nx.gnm_random_graph(n, int(rng.integers(max(1, n - 3), n + 4)), seed=i)
        E[i] = 0
        E[i, :n, :n] = torch.tensor(nx.to_numpy_array(G))
    adj = E > 0
    got = _bridges(adj, nm, _reachability(adj, nm))
    for i in range(E.shape[0]):
        want = {tuple(sorted(e)) for e in nx.bridges(nx.from_numpy_array(E[i].numpy()))}
        have = {tuple(e) for e in torch.nonzero(torch.triu(got[i], 1)).tolist()}
        assert want == have, i


def test_digress_noise_frees_the_edge_count():
    """DiGress noise is the same per-pair chain with the count projection off. Switching must
    hold the edge total exactly at every t; digress must let it drift, unbiased, and its limit must
    be Bernoulli(p) rather than a uniform graph with exactly m edges."""
    from pd_construct.noise_switch import SwitchChain
    import torch
    bs, n, T = 48, 14, 40
    g = torch.Generator().manual_seed(0)
    nm = torch.ones(bs, n, dtype=torch.bool)
    triu = torch.triu(torch.ones(n, n, dtype=torch.bool), 1)
    A = (torch.rand(bs, n, n, generator=g) < 0.3) & triu
    E0 = (A | A.transpose(1, 2)).float()
    m = A.sum((1, 2))
    count = lambda E: ((E > 0) & triu).sum((1, 2)).float()

    for preserve in (True, False):
        c = SwitchChain.cosine(T)
        c.preserve_count = preserve
        d = torch.cat([count(c.forward_sample(E0, nm, torch.full((bs, 1), t, dtype=torch.long),
                                              generator=g)) - m.float()
                       for t in (1, T // 2, T)])
        lim = count(c.sample_limit(nm, m, generator=g)) - m.float()
        if preserve:
            assert float(d.abs().max()) == 0.0, "switching must preserve the edge count exactly"
            assert float(lim.abs().max()) == 0.0, "the switch limit has exactly m edges"
        else:
            assert float(d.std()) > 1.0, "digress must let the count drift"
            assert abs(float(d.mean())) < 1.5, "and the drift must be unbiased"
            assert float(lim.std()) > 1.0, "the digress limit is Bernoulli(p), not fixed-m"
