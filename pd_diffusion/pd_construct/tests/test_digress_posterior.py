"""Untyped digress (SwitchChain(preserve_count=False)): the reverse posterior must describe the
forward that training used.

The forward flips every pair independently with the bare cosine alpha_bar_t. Until
"digress_posterior_rev" 2 (sample.py) the per-pair matrices used the SWITCHING chain's effective
survival alpha_bar (1 - p) / (1 - alpha_bar p) for digress too, which is the survival of a forward
that re-inserts its dropped edges. Measured on comm20 at t = 250: P(edge kept) 0.650 in the forward
against 0.587 in the matrices, P(non-edge -> edge) 0.158 against 0.187. Training never reads the
matrices, so only sampling was affected. The switching chain itself was right and must not move.
Small CPU torch.
"""
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from pd_construct.noise_switch import (SwitchChain, cosine_beta_schedule_discrete,  # noqa: E402
                                       valid_pair_mask)

T = 500
BETAS = cosine_beta_schedule_discrete(T, 1.0)
DIGRESS = SwitchChain(BETAS, preserve_count=False)
SWITCH = SwitchChain(BETAS)
TS = (50, 125, 250, 375, 450)


def _graphs(bs=64, n=20, p=0.31, seed=0):
    g = torch.Generator().manual_seed(seed)
    mask = torch.ones(bs, n, dtype=torch.bool)
    valid = valid_pair_mask(mask)
    E = ((torch.rand(bs, n, n, generator=g) < p) & valid).float()
    return E + E.transpose(1, 2), mask, valid


def _forward_marginals(chain, E0, mask, valid, t, reps=60, seed=1):
    """Per graph: the share of E0's edges present in z_t and of its non-edges present in z_t."""
    g = torch.Generator().manual_seed(seed)
    pres = (E0 > 0) & valid
    t_int = torch.full((E0.shape[0], 1), t)
    kept, added = 0.0, 0.0
    for _ in range(reps):
        Et = (chain.forward_sample(E0, mask, t_int, generator=g) > 0) & valid
        kept = kept + (Et & pres).sum((1, 2)).float() / pres.sum((1, 2)).float()
        added = added + (Et & ~pres).sum((1, 2)).float() / (valid & ~pres).sum((1, 2)).float()
    return kept / reps, added / reps


def test_digress_forward_marginals_match_the_pair_matrices():
    """At five values of t: what forward_sample does to an edge and to a non-edge is what Q_bar_t
    says. At t = 250 the switching survival (the old behaviour) is off by 0.06, far outside the
    tolerance, so this is the regression test for the defect."""
    E0, mask, valid = _graphs()
    p = ((E0 > 0) & valid).sum((1, 2)).float() / valid.sum((1, 2)).float()
    for t in TS:
        kept, added = _forward_marginals(DIGRESS, E0, mask, valid, t)
        _Qt, Qtb = DIGRESS.pair_matrices(torch.full((E0.shape[0], 1), t), p)
        assert abs(float(kept.mean() - Qtb[:, 1, 1].mean())) < 0.006, (t, float(kept.mean()), float(Qtb[:, 1, 1].mean()))
        assert abs(float(added.mean() - Qtb[:, 0, 1].mean())) < 0.006, (t, float(added.mean()), float(Qtb[:, 0, 1].mean()))
    t = 250
    kept, added = _forward_marginals(DIGRESS, E0, mask, valid, t)
    a = DIGRESS.alpha_bar(torch.tensor([t]))
    a_switch = a * (1 - p) / (1 - a * p)                                  # what the matrices used
    assert float((kept - (a_switch + (1 - a_switch) * p)).mean()) > 0.04
    assert float(((1 - a_switch) * p - added).mean()) > 0.015


def test_switch_forward_marginals_still_match_its_pair_matrices():
    """The count-preserving chain was right (its forward re-inserts the dropped edges) and stays."""
    E0, mask, valid = _graphs()
    p = ((E0 > 0) & valid).sum((1, 2)).float() / valid.sum((1, 2)).float()
    for t in TS:
        kept, added = _forward_marginals(SWITCH, E0, mask, valid, t, reps=30)
        _Qt, Qtb = SWITCH.pair_matrices(torch.full((E0.shape[0], 1), t), p)
        assert abs(float(kept.mean() - Qtb[:, 1, 1].mean())) < 0.01, t
        assert abs(float(added.mean() - Qtb[:, 0, 1].mean())) < 0.01, t


def test_digress_survival_is_the_bare_alpha_bar_and_ignores_a_table():
    ts = torch.arange(0, T + 1).view(-1, 1)
    for p in (0.02, 0.137, 0.311, 0.6):
        pp = torch.full((T + 1,), p)
        assert torch.equal(DIGRESS.alpha_eff(ts, pp), DIGRESS.alpha_bar(ts))
    chain = SwitchChain(BETAS, preserve_count=False)
    chain.set_survival_table(np.linspace(1.0, 0.3, T + 1))               # describes the switching forward
    pp = torch.full((T + 1,), 0.311)
    assert torch.equal(chain.alpha_eff(ts, pp), chain.alpha_bar(ts))
    for a, b in zip(chain.pair_matrices(ts, pp), DIGRESS.pair_matrices(ts, pp)):
        assert torch.equal(a, b)


def _matrices(alpha_bar, t, p):
    """Q_t and Q_bar_t of DiGress's marginal transition, written out independently in float64."""
    a_t = float(alpha_bar[t])
    a_s = float(alpha_bar[t - 1]) if t > 0 else 1.0
    beta = 1.0 - a_t / a_s if t > 0 else 0.0
    one_pi = np.array([[1 - p, p], [1 - p, p]])
    return (1 - beta) * np.eye(2) + beta * one_pi, a_t * np.eye(2) + (1 - a_t) * one_pi


def test_digress_chain_composes():
    """Q_bar_{t-1} Q_t = Q_bar_t for every t, and the chain's matrices are DiGress's."""
    alpha_bar = DIGRESS.alphas_bar.numpy()
    ts = torch.arange(1, T + 1).view(-1, 1)
    for p in (0.05, 0.311, 0.7):
        pp = torch.full((T,), p)
        Qt, Qtb = DIGRESS.pair_matrices(ts, pp)
        _, Qsb = DIGRESS.pair_matrices(ts - 1, pp)
        assert float((torch.bmm(Qsb, Qt) - Qtb).abs().max()) < 1e-6
        assert torch.allclose(Qt.sum(-1), torch.ones(T, 2), atol=1e-6)
        for t in (1, 2, 50, 250, 499, 500):
            ref_Qt, ref_Qtb = _matrices(alpha_bar, t, p)
            assert np.allclose(Qt[t - 1].numpy(), ref_Qt, atol=1e-6), (t, p)
            assert np.allclose(Qtb[t - 1].numpy(), ref_Qtb, atol=1e-6), (t, p)
    Q0 = DIGRESS.pair_matrices(torch.zeros(1, 1, dtype=torch.long), torch.tensor([0.3]))[1]
    assert torch.allclose(Q0[0], torch.eye(2))                           # t = 0 is the clean graph


def test_digress_posterior_equals_brute_force_bayes():
    """posterior_present against q(x_s | x_t, x_0) summed over the predicted x_0, with the
    matrices built independently from alpha_bar (so a wrong survival in the chain would show)."""
    alpha_bar = DIGRESS.alphas_bar.numpy()
    worst = 0.0
    for p in (0.137, 0.311):
        for t in (1, 2, 50, 125, 250, 375, 450, 499, 500):
            Qt, Qtb = _matrices(alpha_bar, t, p)
            _, Qsb = _matrices(alpha_bar, t - 1, p)
            for xt in (0, 1):
                for pred in (0.0, 0.2, 0.5, 0.9, 1.0):
                    want = 0.0
                    for x0, w in ((0, 1 - pred), (1, pred)):
                        if w == 0:
                            continue
                        q = np.array([Qt[xs, xt] * Qsb[x0, xs] for xs in (0, 1)])
                        want += w * q[1] / q.sum()
                    Et = torch.full((1, 2, 2), float(xt))
                    got = float(DIGRESS.posterior_present(Et, torch.full((1, 2, 2), pred), torch.tensor([[t]]),
                                                          torch.tensor([[t - 1]]), torch.tensor([p]))[0, 0, 1])
                    worst = max(worst, abs(got - want))
    # 1e-4, not tighter: at t <= 2 a contradicted pair (x_t = 1 with a prediction of 0) divides two
    # probabilities of order 1e-4 that the chain forms in float32 (measured worst case 3.8e-5,
    # there). With the switching survival the worst case over this grid was 1.2e-3: one reverse
    # step is off by little, and the error compounds over the T steps (the marginals above).
    assert worst < 1e-4, worst


def test_switch_chain_is_unchanged():
    """preserve_count=True keeps its effective survival, bit for bit as an expression, and to
    1e-5 against values recorded from the code BEFORE the digress change: per (t, p)
    (alpha_eff, Q_t[1,1], Q_bar_t[1,1], posterior(x_t = 1, pred 0.7), posterior(x_t = 0, pred 0.7))."""
    ts = torch.arange(0, T + 1).view(-1, 1)
    for p in (0.02, 0.137, 0.311, 0.6):
        pp = torch.full((T + 1,), p)
        a = SWITCH.alpha_bar(ts)
        assert torch.equal(SWITCH.alpha_eff(ts, pp), a * (1 - pp) / (1 - a * pp))
    tabled = SwitchChain(BETAS)
    tab = np.linspace(1.0, 0.3, T + 1)
    tabled.set_survival_table(tab)
    pp = torch.full((T + 1,), 0.311)
    want = ((torch.as_tensor(tab).float() - pp) / (1 - pp)).clamp(1e-6, 1.0)
    assert torch.equal(tabled.alpha_eff(ts, pp), want)
    recorded = {
        (1, 0.137): (0.9998765587806702, 0.9998934864997864, 0.9998934864997864, 0.699999988079071, 0.7000000476837158),
        (1, 0.311): (0.9998453259468079, 0.9998934268951416, 0.9998934268951416, 0.699999988079071, 0.699999988079071),
        (50, 0.137): (0.9668319821357727, 0.9989404678344727, 0.9713760018348694, 0.9889406561851501, 0.025197258219122887),
        (50, 0.311): (0.9588008522987366, 0.9989492893218994, 0.9716137647628784, 0.9890233278274536, 0.02520504966378212),
        (250, 0.137): (0.4556126594543457, 0.9941891431808472, 0.5301937460899353, 0.9959956407546997, 0.004753192886710167),
        (250, 0.311): (0.40054580569267273, 0.9948914647102356, 0.5869760513305664, 0.9958475828170776, 0.005449370946735144),
        (450, 0.137): (0.020779035985469818, 0.9666497111320496, 0.15493232011795044, 0.9695505499839783, 0.005848812870681286),
        (450, 0.311): (0.016659313812851906, 0.9732617735862732, 0.3224782645702362, 0.9740411043167114, 0.012452772818505764),
        (500, 0.137): (8.351375591075794e-09, 0.13786298036575317, 0.13700000941753387, 0.13786770403385162, 0.1368676871061325),
        (500, 0.311): (6.667552732153581e-09, 0.31168898940086365, 0.3109999895095825, 0.3116915822029114, 0.31069159507751465),
    }
    pred = torch.tensor([[[0.0, 0.7], [0.7, 0.0]]])
    for (t, p), want in recorded.items():
        ti, pp = torch.tensor([[t]]), torch.tensor([p])
        Qt, Qtb = SWITCH.pair_matrices(ti, pp)
        got = (float(SWITCH.alpha_eff(ti, pp)), float(Qt[0, 1, 1]), float(Qtb[0, 1, 1]),
               float(SWITCH.posterior_present(torch.tensor([[[0.0, 1.0], [1.0, 0.0]]]), pred, ti, ti - 1, pp)[0, 0, 1]),
               float(SWITCH.posterior_present(torch.zeros(1, 2, 2), pred, ti, ti - 1, pp)[0, 0, 1]))
        assert np.allclose(got, want, rtol=0, atol=1e-5), (t, p, got, want)


def test_sample_metrics_record_the_revision():
    """sample.py writes "digress_posterior_rev": 2, so samples drawn before and after the change
    can be told apart. Read from the source: importing sample.py needs pytorch_lightning."""
    src = (pathlib.Path(__file__).resolve().parents[1] / "sample.py").read_text()
    assert "DIGRESS_POSTERIOR_REV = 2" in src
    assert '"digress_posterior_rev": DIGRESS_POSTERIOR_REV,' in src
