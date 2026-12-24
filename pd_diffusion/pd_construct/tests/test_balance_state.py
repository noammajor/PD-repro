"""balance.py revision 2: the running scale is training state, and it is kept.

The two defects these pin down (measured before the fix, GradBalancer, beta = 0.01):
  * a validation call (torch.no_grad) zeroed the ratio and the EMA was reseeded from the next
    single training batch: 0.118 -> 118 after one batch with a 1000x smaller term gradient, and
    still 108 nine steps later, i.e. the term at 1023x CE's gradient;
  * the scale was not in the checkpoint, so every restart reseeded it too.
Small CPU torch; the model-level cases need pytorch_lightning and skip without it.
"""
import io
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from pd_construct.balance import BALANCE_REV, GradBalancer, LossBalancer  # noqa: E402

MODES = ("grad", "value")


def _make(mode, **kw):
    return GradBalancer(beta=0.01, **kw) if mode == "grad" else LossBalancer(beta=0.01)


def _batch(seed, k=1.0, grad=True):
    """A reference (CE-like) and a sparse term with gradient norm k * sqrt(3), at a shared tensor."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(100, generator=g, requires_grad=grad)
    return x, (x ** 2).mean(), k * x[:3].sum() + 5.0 * k


def _train(b, seed, k=1.0):
    x, ce, term = _batch(seed, k)
    return b("t", term, ce, x)


def _validate(b, seed, k=1.0):
    with torch.no_grad():
        x, ce, term = _batch(seed, k, grad=False)
        return b("t", term, ce, x)


def _snapshot(b):
    return (repr(b.state_dict()), None if not hasattr(b, "norms_of") else b.norms_of("t"))


def test_a_validation_call_leaves_the_state_bit_identical():
    for mode in MODES:
        b = _make(mode)
        _validate(b, 99)                               # before any training step: nothing to disturb
        assert b.state_dict()["scale"] == {} and b.steps_of("t") == 0, mode
        for i in range(5):
            _train(b, i)
        before = _snapshot(b)
        for i in range(7):
            _validate(b, 100 + i, k=(1e-3, 1.0, 1e3)[i % 3])
        assert _snapshot(b) == before, mode
        assert b.steps_of("t") == 5, mode


def test_the_scale_is_the_same_with_and_without_interleaved_validation():
    """train.py validates every 10 epochs: 10 optimiser steps on comm20. The scale after N training
    steps must not depend on that."""
    for mode in MODES:
        plain, mixed = _make(mode), _make(mode)
        for i in range(60):
            k = (1.0, 0.3, 4.0)[i % 3]
            _train(plain, i, k)
            _train(mixed, i, k)
            if i % 10 == 9:
                _validate(mixed, 1000 + i, k=1e-3)
                _validate(mixed, 2000 + i, k=1e3)
        assert plain.state_dict() == mixed.state_dict(), mode
        assert plain.scale_of("t") == mixed.scale_of("t") and plain.steps_of("t") == 60, mode


def test_the_measured_jump_is_gone():
    """The audit's scenario: five ordinary steps, one validation call, then one training batch
    whose term gradient is 1000x smaller. Before: 0.118 -> 118. Now validation changes nothing
    and that one batch moves the scale by at most beta * (clip - 1) = 9 %."""
    b = GradBalancer(beta=0.01)
    for i in range(5):
        _train(b, i)
    s0 = b.scale_of("t")
    _validate(b, 50)
    assert b.scale_of("t") == s0
    _train(b, 51, k=1e-3)
    assert s0 < b.scale_of("t") <= s0 * 1.09 + 1e-12, (s0, b.scale_of("t"))
    for i in range(9):
        _train(b, 60 + i)
    x, ce, term = _batch(70)
    out = b("t", term, ce, x)
    gr = torch.autograd.grad(ce, x, retain_graph=True)[0].norm()
    gt = torch.autograd.grad(out, x, retain_graph=True)[0].norm()
    assert 0.5 < float(gt / gr) < 2.0, float(gt / gr)          # it was 1023


def test_validation_applies_the_current_scale_and_never_seeds_it():
    """What a no_grad call returns: the term at the scale training has reached, so val/loss is in
    the units of train/loss; before any training step, the term as it is (grad mode)."""
    b = GradBalancer(beta=0.01)
    with torch.no_grad():
        x, ce, term = _batch(0, grad=False)
        assert b("t", term, ce, x) is term and b.scale_of("t") is None
    _train(b, 1)
    with torch.no_grad():
        x, ce, term = _batch(2, grad=False)
        assert torch.allclose(b("t", term, ce, x), term * b.scale_of("t"))
    v = LossBalancer(beta=0.01)
    _train(v, 1)
    with torch.no_grad():
        x, ce, term = _batch(2, grad=False)
        assert torch.allclose(v("t", term, ce, x), term / v.scale_of("t") * ce)


def test_a_training_batch_without_a_measurement_does_not_reset_the_scale():
    """Revision 1 zeroed the ratio on a batch where the term had no gradient (the bottleneck term
    active on no graph), and the next batch reseeded the EMA -- the same reset as validation."""
    b = GradBalancer(beta=0.01)
    for i in range(5):
        _train(b, i)
    state = b.state_dict()
    x, ce, _ = _batch(7)
    assert b("t", 0.0 * x.sum() + 5.0, ce, x) is not None       # zero slope
    const = torch.tensor(3.0)
    assert b("t", const, ce, x) is const                        # no gradient path
    assert b("t", 0, ce, x) == 0                                # a plain 0
    assert b.state_dict() == state and b.steps_of("t") == 5
    assert b.norms_of("t")[1] is None                           # ... and it shows in the norms
    _train(b, 8, k=1e-3)                                        # the next batch is clipped, not a reseed
    assert b.scale_of("t") <= state["scale"]["t"] * 1.09 + 1e-12

    v = LossBalancer(beta=0.01)
    ce = torch.tensor(0.2)
    assert float(v("pdm", torch.tensor(0.0), ce)) == 0.0        # scored nothing: no seed at 0
    assert v.scale_of("pdm") is None and v.steps_of("pdm") == 0
    out = v("pdm", torch.tensor(30.0), ce)                      # it was 30 / 0.3 * ce = 100 ce
    assert abs(float(out) - 0.2) < 1e-6 and v.scale_of("pdm") == 30.0


def test_clip_bounds_one_batch_and_zero_switches_it_off():
    """The addition beyond the two fixes. clip acts on the ratio fed to the EMA, never on the
    first measurement, and clip = 0 is the plain EMA of the ratio."""
    for clip, bound in ((10.0, True), (0.0, False)):
        b = GradBalancer(beta=0.01, clip=clip)
        _train(b, 0)
        s0 = b.scale_of("t")
        _train(b, 1, k=1e-4)                                    # ratio ~ 1e4 x the scale
        up = b.scale_of("t") / s0
        assert (up <= 1.09 + 1e-9) if bound else (up > 50.0), (clip, up)
        b2 = GradBalancer(beta=0.01, clip=clip)
        _train(b2, 0)
        _train(b2, 1, k=1e4)                                    # ratio ~ 1e-4 x the scale
        down = b2.scale_of("t") / s0
        assert abs(down - (0.991 if bound else 0.99)) < 1e-3, (clip, down)
    first = GradBalancer(beta=0.01, clip=10.0)
    x, ce, term = _batch(3, k=1e-4)
    first("t", term, ce, x)
    gr, gt = first.norms_of("t")
    assert abs(first.scale_of("t") - gr / gt) < 1e-6 * gr / gt  # the seed is the raw ratio
    try:
        GradBalancer(clip=0.5)
        raise AssertionError("a clip below 1 must be refused")
    except ValueError:
        pass


def test_state_round_trips_and_training_continues_identically():
    """A restart: save after 20 steps, load into a fresh balancer (through torch.save / torch.load,
    as a checkpoint does), continue 20 more -- the same scale as 40 uninterrupted steps."""
    for mode in MODES:
        whole, first = _make(mode), _make(mode)
        for i in range(20):
            _train(whole, i, (1.0, 0.3, 4.0)[i % 3])
            _train(first, i, (1.0, 0.3, 4.0)[i % 3])
        buf = io.BytesIO()
        torch.save({"pdc_balancer": first.state_dict()}, buf)
        buf.seek(0)
        state = torch.load(buf, weights_only=True)["pdc_balancer"]     # plain floats / ints / strs
        assert state["rev"] == BALANCE_REV == 2 and state["kind"] == mode
        second = _make(mode)
        assert second.load_state_dict(state) is True
        assert second.state_dict() == first.state_dict(), mode
        for i in range(20, 40):
            _train(whole, i, (1.0, 0.3, 4.0)[i % 3])
            _train(second, i, (1.0, 0.3, 4.0)[i % 3])
        assert second.state_dict() == whole.state_dict(), mode
        assert second.scale_of("t") == whole.scale_of("t") and second.steps_of("t") == 40


def test_an_old_checkpoint_without_balancer_state_loads():
    """A checkpoint written before revision 2 has no balancer entry: load_state_dict(None) must
    say so and leave the balancer exactly as it is -- fresh, as every restart was until now. A
    state from the other balance mode is a different quantity and is not adopted either."""
    for mode in MODES:
        b = _make(mode)
        old_checkpoint = {"state_dict": {}, "epoch": 3}                 # the old format
        assert b.load_state_dict(old_checkpoint.get("pdc_balancer")) is False
        assert b.load_state_dict({}) is False
        assert b.state_dict()["scale"] == {} and b.scale_of("t") is None
        _train(b, 0)                                                    # and it still trains
        assert b.steps_of("t") == 1
        kept = b.state_dict()
        other = _make("value" if mode == "grad" else "grad")
        _train(other, 1)
        assert b.load_state_dict(other.state_dict()) is False and b.state_dict() == kept


# -- model level (pytorch_lightning; skipped where it is not installed) ---------------------------

def _tiny_model(**over):
    import networkx as nx
    import numpy as np
    from pd_construct import data as D
    from pd_construct.model import PDConstruct, default_cfg
    rng = np.random.default_rng(0)
    items = [D.item_from_adj(nx.to_numpy_array(nx.gnm_random_graph(8, 11, seed=int(rng.integers(1e9)))))
             for _ in range(6)]
    st = D.DatasetStats.of({"train": items, "val": items, "test": items})
    stats = {"max_n_nodes": st.max_n_nodes, "K_max": st.K_max, "edge_marginal": st.edge_marginal,
             "n_train": st.n_train}
    cfg = default_cfg(**{"model.version": "hard", "model.noise": "digress", "model.diffusion_steps": 8,
                         "model.n_layers": 1, "loss.balance": 0.01, **over})
    torch.manual_seed(0)
    return PDConstruct(cfg, stats), D.collate(items, st.K_max), cfg, stats


def test_model_validation_step_leaves_the_balancer_alone_and_checkpoints_it():
    import pytest
    pytest.importorskip("pytorch_lightning")
    for mode in MODES:
        try:
            m, batch, cfg, stats = _tiny_model(**{"loss.balance_mode": mode})
        except ImportError as e:
            pytest.skip(str(e))
        assert cfg["loss"]["balance_clip"] == 10.0
        assert isinstance(m.balancer, GradBalancer if mode == "grad" else LossBalancer)
        for _ in range(3):
            loss, logs = m.step_losses(batch, "train")
            loss.backward()
        assert m.balancer.steps_of("legal_move") == 3 and "train/legal_move_scale" in logs
        before = _snapshot(m.balancer)
        with torch.no_grad():
            _, vlogs = m.step_losses(batch, "val")
        assert _snapshot(m.balancer) == before
        assert float(vlogs["val/legal_move_scale"]) > 0            # the training scale, not 0
        assert "val/gnorm_ce" not in vlogs                         # nothing is measured in validation

        ck = {}
        m.on_save_checkpoint(ck)                                   # Lightning's hook, called by hand
        assert ck["pdc_balancer"] == m.balancer.state_dict()
        fresh, _, _, _ = _tiny_model(**{"loss.balance_mode": mode})
        fresh.on_load_checkpoint(ck)
        assert fresh.balancer.state_dict() == m.balancer.state_dict()
        # an old checkpoint: no entry. Resuming and load_from_checkpoint both pass through here.
        old, _, _, _ = _tiny_model(**{"loss.balance_mode": mode})
        old.on_load_checkpoint({"state_dict": m.state_dict()})
        assert old.balancer.state_dict()["scale"] == {}
        # the balancer adds nothing to the state_dict, so old weights still load strictly
        assert not any("balanc" in k for k in m.state_dict())
        old.load_state_dict(m.state_dict(), strict=True)

    plain, _, _, _ = _tiny_model(**{"loss.balance": 0.0})          # unbalanced: the hooks are no-ops
    ck = {}
    plain.on_save_checkpoint(ck)
    plain.on_load_checkpoint({})
    assert plain.balancer is None and ck == {}
