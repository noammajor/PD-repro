"""Checks for balance.py: scale-free weighting of the compliance losses. Small CPU torch."""
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from pd_construct.balance import LossBalancer  # noqa: E402

# the magnitudes actually measured at the end of comm20 training, all three at nominal weight 1
MEASURED = {"ce": 0.2194, "legal_move": 0.3503, "pdm": 30.77, "bottleneck": 67.15}


def test_every_term_lands_on_the_reference():
    """The point of the module: a term of any scale enters the loss at the reference's magnitude,
    so gamma = 1 means the same thing for all three compliance losses."""
    b = LossBalancer(beta=0.01)
    ce = torch.tensor(MEASURED["ce"])
    for name in ("legal_move", "pdm", "bottleneck"):
        out = b(name, torch.tensor(MEASURED[name]), ce)
        assert abs(float(out) - float(ce)) < 1e-5, (name, float(out))


def test_gradient_survives_and_keeps_direction():
    """Only the term's length is changed; the scale is detached, so the descent direction is the
    term's own and a negative term stays negative."""
    b = LossBalancer(beta=0.01)
    ce = torch.tensor(0.5)
    t = torch.tensor(4.0, requires_grad=True)
    b("x", t, ce).backward()
    assert t.grad is not None and float(t.grad) > 0
    assert abs(float(t.grad) - 0.5 / 4.0) < 1e-6      # d/dt (t/scale * ce) = ce / scale

    t2 = torch.tensor(-4.0, requires_grad=True)
    out = b("y", t2, ce)
    assert float(out) < 0, "a negative term must not be flipped positive"


def test_reference_is_detached():
    """CE must not pick up gradient through the balancing, or the scale would become part of the
    objective and the model could cheat by inflating CE."""
    b = LossBalancer(beta=0.01)
    ce = torch.tensor(0.3, requires_grad=True)
    t = torch.tensor(10.0, requires_grad=True)
    b("x", t, ce).backward()
    assert ce.grad is None or float(ce.grad) == 0.0


def test_zero_and_tiny_terms_stay_finite():
    """A term that is exactly zero (e.g. a batch with nothing to score) must not divide by zero."""
    b = LossBalancer(beta=0.01)
    ce = torch.tensor(0.2)
    for v in (0.0, 1e-30, -1e-30):
        out = b(f"t{v}", torch.tensor(v), ce)
        assert torch.isfinite(out), (v, float(out))


def test_scale_tracks_drift_slowly():
    """The scale is an EMA, so a term that grows 100x does not instantly rescale: the balancing
    behaves as a slowly-varying constant rather than as a per-step normaliser."""
    b = LossBalancer(beta=0.01)
    ce = torch.tensor(1.0)
    b("x", torch.tensor(1.0), ce)                     # first step fixes the scale at 1.0
    out = b("x", torch.tensor(100.0), ce)             # scale now 1.0*0.99 + 100*0.01 = 1.99
    assert 40.0 < float(out) < 60.0, float(out)
    assert b.scale_of("x") is not None


def test_off_by_default_in_the_model_config():
    """cfg.loss.balance defaults to 0, so every unbalanced config trains the old objective exactly.
    model.py needs lightning, so this skips where it is missing, exactly like the gudhi cases in test_losses."""
    import pytest
    pytest.importorskip("pytorch_lightning")
    from pd_construct.model import default_cfg
    assert float(default_cfg()["loss"]["balance"]) == 0.0
