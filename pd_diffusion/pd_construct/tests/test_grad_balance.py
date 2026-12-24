"""Checks for balancing the compliance terms by GRADIENT instead of by value.

Why this exists. Value balancing matched each term's magnitude to CE, which equalised the wrong quantity: on
comm20 it left the bottleneck term at an effective raw weight of 0.0033 and the pdm term at 0.0071,
and those two near-identical weights behaved in opposite ways -- bottleneck inert (its 20 samples
were identical to the CE-only model's), pdm destructive (0/20 compliant against CE's 10/20). Small
CPU torch only.
"""
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from pd_construct.balance import GradBalancer, LossBalancer  # noqa: E402


def _setup(term_scale=100.0, grad_scale=1.0):
    torch.manual_seed(0)
    shared = torch.randn(8, requires_grad=True)
    ce = (shared ** 2).sum() * 0.01
    term = (shared ** 3).sum() * term_scale * grad_scale
    return shared, ce, term


def _gnorm(y, shared):
    return torch.autograd.grad(y, shared, retain_graph=True)[0].norm()


def test_the_scaled_term_has_ces_gradient_norm():
    """The contract: after scaling, the term pushes the shared tensor exactly as hard as CE."""
    for term_scale in (1e-3, 1.0, 100.0, 1e4):
        shared, ce, term = _setup(term_scale)
        out = GradBalancer(beta=1.0)("t", term, ce, shared)
        assert torch.allclose(_gnorm(out, shared), _gnorm(ce, shared), rtol=1e-4), term_scale


def test_value_and_gradient_balancing_disagree_when_value_misleads():
    """The value-balancing failure in one test. A term with a huge value but a tiny gradient is shrunk further by
    value balancing (towards inert) and enlarged by gradient balancing (towards CE's influence)."""
    torch.manual_seed(0)
    shared = torch.randn(8, requires_grad=True)
    ce = (shared ** 2).sum() * 0.01
    flat = 100.0 + 1e-4 * shared.sum()          # big number, almost no slope

    g_ref = _gnorm(ce, shared)
    g_val = _gnorm(LossBalancer(beta=1.0)("t", flat, ce), shared)
    g_grad = _gnorm(GradBalancer(beta=1.0)("t", flat, ce, shared), shared)

    assert torch.allclose(g_grad, g_ref, rtol=1e-4)      # gradient mode: equal influence
    assert g_val < g_ref / 1000                          # value mode: inert, by 3+ orders
    assert g_grad / g_val > 1e3


def test_the_scale_carries_no_gradient_to_ce():
    """The scale must be a constant at each step, or the term would push CE around through it."""
    shared, ce, term = _setup()
    out = GradBalancer(beta=1.0)("t", term, ce, shared)
    g = torch.autograd.grad(out, shared, retain_graph=True)[0]
    # d(scale * term) must be scale * d(term): no extra path through the reference
    b2 = GradBalancer(beta=1.0)
    _ = b2("t", term, ce, shared)
    scale = b2.scale_of("t")
    assert torch.allclose(g, scale * torch.autograd.grad(term, shared, retain_graph=True)[0],
                          rtol=1e-5)


def test_a_term_with_no_gradient_path_is_returned_untouched():
    """Nothing to equalise, and scaling it would divide by zero. The ratio logs 0 so it is visible."""
    shared, ce, _ = _setup()
    b = GradBalancer(beta=1.0)
    const = torch.tensor(42.0)
    out = b("t", const, ce, shared)
    assert out is const and b.scale_of("t") == 0.0


def test_zero_gradient_term_is_safe():
    shared, ce, _ = _setup()
    b = GradBalancer(beta=1.0)
    zero_slope = 0.0 * shared.sum() + 5.0
    out = b("t", zero_slope, ce, shared)
    assert torch.isfinite(torch.as_tensor(float(out))) and b.scale_of("t") == 0.0


def test_norms_are_reported_for_logging():
    """These two numbers are what tell you whether a term is doing anything at all."""
    shared, ce, term = _setup()
    b = GradBalancer(beta=1.0)
    b("t", term, ce, shared)
    gr, gt = b.norms_of("t")
    assert gr > 0 and gt > 0
    assert abs(gr / gt - b.scale_of("t")) < 1e-4


def test_the_ratio_is_an_ema_not_a_per_step_normaliser():
    shared, ce, term = _setup()
    b = GradBalancer(beta=0.01)
    b("t", term, ce, shared)
    first = b.scale_of("t")
    for _ in range(5):
        b("t", term * 10.0, ce, shared)          # a 10x jump in the term's gradient
    assert b.scale_of("t") < first               # it moves ...
    assert b.scale_of("t") > first / 2           # ... but slowly, not to the new ratio at once


def test_loss_balancer_accepts_the_shared_argument_and_ignores_it():
    """So the two classes are interchangeable at the call site in model.step_losses."""
    shared, ce, term = _setup()
    b = LossBalancer(beta=1.0)
    assert torch.allclose(b("t", term, ce), b("t", term, ce, shared))


def test_default_config_still_reproduces_the_value_runs():
    """The 27-cell comm20 grid ran in value mode; its config must keep selecting that."""
    pytest = __import__("pytest")
    pytest.importorskip("pytorch_lightning")
    from pd_construct.model import default_cfg
    assert default_cfg()["loss"]["balance_mode"] == "value"
    assert default_cfg()["loss"]["balance"] == 0.0


def test_a_plain_zero_term_does_not_crash():
    """Enzymes: TAGG's pdm_loss returns the int 0 when it scores no graph (sparse targets,
    every predicted probability below 0.5 early in training), and all 18 pdm legs died on
    `term.device`. A term that is not a tensor has no influence; it must pass through untouched."""
    shared, ce, _ = _setup()
    out = GradBalancer(beta=1.0)("pdm", 0, ce, shared)
    assert out == 0
    loss = ce + 1.0 * out
    loss.backward()                                     # the step still trains on CE alone


def test_pdm_wrapper_turns_an_unscored_batch_into_a_zero_tensor(monkeypatch=None):
    """pdm_loss_batch never hands the int on: an all-skipped batch becomes a 0-d zero tensor."""
    from pd_construct import losses as Ls
    saved = Ls._tagg_pdm
    Ls._tagg_pdm = lambda: (lambda rows_t, rows_p: 0)    # TAGG's return when it skips every graph
    try:
        adj = torch.zeros(3, 5, 5)
        prob = torch.full((3, 5, 5), 0.1, requires_grad=True)
        mask = torch.ones(3, 5, dtype=torch.bool)
        out, n = Ls.pdm_loss_batch(adj, prob, mask)
    finally:
        Ls._tagg_pdm = saved
    assert torch.is_tensor(out) and out.dim() == 0 and float(out) == 0.0 and n == 0
