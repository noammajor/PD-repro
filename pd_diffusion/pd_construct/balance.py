"""Scale-free weighting of the compliance losses.

Why this exists. The three compliance terms live on very different scales, so a nominal weight of 1
means something different for each one. Measured at the end of comm20 training (100 000 epochs,
digress noise, one cell per loss, all three at weight 1):

    ce 0.2194 | legal_move 0.3503 | pdm 30.77 | bottleneck 67.15

So "weight 1" gives the bottleneck arm 231x the gradient of its own data term, pdm 60x, and legal
1.5x. A grid whose loss axis is run at weight 1 therefore compares the STRENGTHS of the three
losses, not their mechanisms -- and the damage is visible in CE itself, which degrades along that
axis (0.2194 none -> 0.2909 bottleneck -> 0.5110 pdm) as the compliance term pulls the model off
the data distribution.

Note this is not fixed by the old gamma sweep either: at its chosen operating point gamma = 0.1 the
bottleneck term still contributes 0.1 * 67 = 6.7 against a CE of 0.29, i.e. 23:1. The sweep
{0, 0.1, 1, 2, 10} jumped from pure CE straight to 23:1, so the balanced region -- the only part of
the front that is usable -- was never sampled. Matching legal's 1:1.5 needs gamma ~ 0.005.

What this does. `LossBalancer` divides a term by a detached EMA of its own magnitude and rescales it
to a reference (CE), so gamma = 1 means "this term is as strong as the data likelihood" for every
loss and, crucially, for every dataset -- no per-dataset constants to re-measure for enzymes. No
gradient flows through the scale, so the term's direction is untouched and only its length changes.

This redefines gamma, so numbers from before are in different units. It is therefore OFF unless
cfg.loss.balance is set, which keeps every existing config bit-identical and the reported runs
reproducible; run directories built with it carry a `_bal` tag so nothing already on disk is
overwritten.

Revision 2 (BALANCE_REV, written to args.json as "balance_rev"). Revision 1 had two defects in how
the running scale was KEPT; what is measured and how a term is rescaled are unchanged.

  1. Validation corrupted the training scale. A call under torch.no_grad() has no gradient to
     measure: GradBalancer then set the ratio to 0, and the EMA was RESEEDED from the next single
     training batch (LossBalancer instead averaged the validation magnitudes into the scale). With
     validation every 10 epochs and one optimiser step per epoch (comm20) the "EMA" was restarted
     every 10 steps. In isolation: scale 0.118 -> one validation call -> one batch with a 1000x
     smaller term gradient -> 118, and still 108 nine steps later, i.e. the term pushing the logits
     1023x as hard as CE. A training batch on which the term had no gradient (bottleneck active on
     no graph: 11 of 80 comm20 batches of 8 at initialisation) reset it the same way.
     Now: a call with gradients disabled is READ-ONLY (it applies the current scale and touches
     nothing), and a training batch that yields no measurement leaves the scale as it is.
  2. The scale was not in the checkpoint, so every chained job leg restarted it from one batch.
     Now: state_dict() / load_state_dict(); model.PDConstruct writes it into the Lightning
     checkpoint (on_save_checkpoint) and restores it (on_load_checkpoint). A checkpoint written by
     revision 1 has no such entry and loads with a fresh balancer, as before.

One addition BEYOND those two fixes, gradient mode only: `clip` (cfg.loss.balance_clip, default 10).
The quantity averaged is a per-batch RATIO gr / gt, and a single batch with a tiny term gradient
puts an arbitrarily large value (up to max_scale = 1e4) into the EMA: at beta = 0.01 one such batch
raises a scale of 0.3 to 100 and it takes ~700 steps to decay. So a batch's ratio enters the EMA
clipped to [scale / clip, scale * clip]. It cannot act on the very first measurement, which still
seeds the scale as in revision 1 (measured spread of that first ratio on comm20 at initialisation:
0.21-0.47 at batch 64, 0.11-0.97 at batch 8, median 0.29). clip = 0 switches the clipping off.
In value mode the only addition is that a batch whose term is exactly 0 (pdm scoring no graph) no
longer seeds the scale at 0, which over-weighted the term 100x on the following step.
"""
from __future__ import annotations

import math

import torch

# Revision of the balancers' state handling; see the module docstring. train.py records it in
# args.json so runs trained with the corrected balancer can be told apart from the earlier ones.
BALANCE_REV = 2


class _BalancerState:
    """The running scale per term and its (de)serialisation, shared by both balancers.

    The state is plain Python (floats, ints), so it is device-free and round-trips exactly:
        _scale  name -> current EMA (LossBalancer: the term's magnitude; GradBalancer: gr / gt)
        _steps  name -> number of measurements that entered the EMA
        _seen   names the balancer was called with at least once
    """

    kind = ""

    def _init_state(self):
        self._scale: dict[str, float] = {}
        self._steps: dict[str, int] = {}
        self._seen: set[str] = set()

    def steps_of(self, name: str) -> int:
        """How many measurements have entered `name`'s scale."""
        return int(self._steps.get(name, 0))

    def state_dict(self) -> dict:
        return {"rev": BALANCE_REV, "kind": self.kind, "scale": dict(self._scale),
                "steps": dict(self._steps), "seen": sorted(self._seen)}

    def load_state_dict(self, state: dict | None) -> bool:
        """Restore a state written by state_dict(). Returns False, leaving the balancer exactly as
        it is, when there is nothing usable to restore: `state` is None or empty (a checkpoint
        written before revision 2 has no balancer entry) or comes from the other kind of balancer
        (its scale is a different quantity)."""
        if not state or state.get("kind") != self.kind:
            return False
        self._scale = {str(k): float(v) for k, v in state.get("scale", {}).items()}
        self._steps = {str(k): int(v) for k, v in state.get("steps", {}).items()}
        self._seen = set(state.get("seen", ())) | set(self._scale)
        return True


class LossBalancer(_BalancerState):
    """Rescales named loss terms onto a reference term's magnitude.

    beta is the EMA rate for each term's running magnitude. Small values give a stable scale that
    still tracks the slow drift of the term over training; the scale is detached throughout, so it
    behaves as a per-term constant at each step rather than as part of the objective.
    """

    kind = "value"

    def __init__(self, beta: float = 0.01, eps: float = 1e-8):
        self.beta = float(beta)
        self.eps = float(eps)
        self._init_state()

    def scale_of(self, name: str) -> float | None:
        """The current running magnitude of `name`, for logging. None before its first step."""
        return self._scale.get(name)

    def __call__(self, name: str, term: torch.Tensor, reference: torch.Tensor,
                 shared: torch.Tensor | None = None) -> torch.Tensor:
        """`term` rescaled to `reference`'s magnitude, carrying `term`'s gradient.

        On the first step the scale is the term's own magnitude, so the result is exactly
        +/- `reference`: a balanced term from the very first update rather than after a warmup.

        Called with gradients disabled (validation) it is read-only: the current scale is applied
        and nothing is updated. A term that is exactly zero, or not finite, is no measurement of
        its magnitude and leaves the scale untouched too.

        `shared` is accepted and ignored, so this class and GradBalancer are interchangeable.
        """
        if not torch.is_tensor(term):
            return term                       # a plain 0 from a loss that scored nothing
        m = float(term.detach().abs())
        s = self._scale.get(name)
        if torch.is_grad_enabled():
            self._seen.add(name)
            if math.isfinite(m) and m > self.eps:
                s = m if s is None else (1.0 - self.beta) * s + self.beta * m
                self._scale[name] = s
                self._steps[name] = self._steps.get(name, 0) + 1
        denom = max(m if s is None else s, self.eps)
        return term / denom * reference.detach()


class GradBalancer(_BalancerState):
    """Rescales a term so its GRADIENT matches the reference's, measured at a shared tensor.

    Why this exists, and why LossBalancer was not enough. Equal loss VALUES do not mean equal
    influence: the influence of a term is its gradient, and a term's value says almost nothing
    about its gradient. Measured on comm20 at 100 000 epochs, value balancing put the three terms
    at these effective raw weights (gamma * ce / s):

        legal 0.63   |   pdm 0.0071   |   bottleneck 0.0033

    and the two smallest, within 2x of each other, behaved in opposite ways. The bottleneck arm was
    INERT -- its 20 test samples were identical to the CE-only model's, the same 10 diagrams hit and
    the same 9 copies returned, so 17 GPU-hours bought a model that already existed. The pdm arm was
    DESTRUCTIVE at twice that weight: 0/20 compliant where CE alone gets 10/20. Equal values,
    opposite effects, which is the whole case for balancing gradients instead.

    How. Every term here is a function of one tensor, the clean-graph logits (model.logits returns
    E_logits and lp = E_logits[..., 1] - E_logits[..., 0], so CE and the compliance terms share
    E_logits), and the map from that tensor to the parameters is the same Jacobian for all of them.
    So matching gradient norms AT that tensor matches each term's influence on every parameter,
    without a second backward pass through the network: the two autograd.grad calls stop at the
    shared tensor and cost almost nothing.

    With this, gamma = 1 means "this term pushes the logits exactly as hard as the data likelihood
    does" -- comparable across losses, datasets and architectures, which is what the grid's loss
    axis needs in order to compare mechanisms rather than strengths.
    """

    kind = "grad"

    def __init__(self, beta: float = 0.01, eps: float = 1e-12, max_scale: float = 1e4,
                 clip: float = 10.0):
        """beta: EMA rate of the ratio. max_scale: absolute ceiling on one batch's ratio.
        clip: a batch's ratio enters the EMA clipped to [scale / clip, scale * clip], so one batch
        with a near-zero term gradient cannot set the scale (module docstring); 0 or None = off.
        The first measurement seeds the scale and is not clipped."""
        self.beta = float(beta)
        self.eps = float(eps)
        self.max_scale = float(max_scale)
        self.clip = float(clip or 0.0)
        if 0.0 < self.clip < 1.0:
            raise ValueError("clip is a factor >= 1 (or 0 to disable it)")
        self._init_state()
        self._last: dict[str, tuple] = {}       # logging only, not part of the state

    def scale_of(self, name: str) -> float | None:
        """The current running gradient ratio for `name`, for logging. None before its first call,
        0.0 while no call has yielded a measurement yet."""
        if name not in self._seen:
            return None
        return self._scale.get(name, 0.0)

    def norms_of(self, name: str) -> tuple | None:
        """(||d reference||, ||d term||) as last measured IN TRAINING, for logging. None before
        the first step; an entry of None or 0 means that batch gave no measurement."""
        return self._last.get(name)

    @staticmethod
    def _gnorm(y: torch.Tensor, shared: torch.Tensor):
        """||dy/d shared||, or None when y does not depend on it (a term with no gradient path)."""
        if not (torch.is_tensor(y) and y.requires_grad and shared.requires_grad):
            return None
        g = torch.autograd.grad(y, shared, retain_graph=True, allow_unused=True)[0]
        return None if g is None else g.detach().norm()

    def __call__(self, name: str, term: torch.Tensor, reference: torch.Tensor,
                 shared: torch.Tensor | None = None) -> torch.Tensor:
        """`term` rescaled so its gradient at `shared` has the norm of `reference`'s.

        A term with no gradient path, or a gradient of exactly zero, is returned untouched: it has
        no influence to equalise, and scaling it would divide by zero. Such a batch is no
        measurement, so the running ratio is left exactly as it was (revision 1 zeroed it, which
        made the next batch reseed the EMA); it shows in norms_of as a term norm of None or 0.

        Called with gradients disabled (validation) it is read-only: the term is returned at the
        current ratio and neither the ratio, the counters nor norms_of change.
        """
        if shared is None:
            raise ValueError("GradBalancer needs the shared tensor the terms are measured at")
        if not torch.is_grad_enabled():
            s = self._scale.get(name)
            return term if s is None or not torch.is_tensor(term) else term * s
        self._seen.add(name)
        with torch.no_grad():
            gr = self._gnorm(reference, shared)
            gt = self._gnorm(term, shared)
        self._last[name] = (None if gr is None else float(gr), None if gt is None else float(gt))
        if gr is None or gt is None or not torch.isfinite(gt) or not torch.isfinite(gr) \
                or float(gt) <= self.eps:
            return term
        r = min(float(gr) / float(gt), self.max_scale)
        prev = self._scale.get(name)
        if prev is None:
            new = r
        else:
            if self.clip and prev > 0.0:
                r = min(max(r, prev / self.clip), prev * self.clip)
            new = (1.0 - self.beta) * prev + self.beta * r
        self._scale[name] = new
        self._steps[name] = self._steps.get(name, 0) + 1
        return term * new
