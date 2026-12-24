"""Policy plumbing for PD-GFN: state featurisation, batched states / masks / target diagrams, and
the masked categorical distribution over actions."""
from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch

from topo_gfn.actions import (
    DEFAULT_ACTION_TYPE_ORDER,
    NUM_NODE_FEATURES,
    NUM_PD_FEATURES,
    ActionIndex,
    GraphActionType,
    State,
    backward_mask,
    cycle_mask,
    soft_cycle_mask,
    soft_merge_mask,
    soft_type_mask,
    merge_mask,
    pd_points,
    type_mask,
)

# ---------------------------------------------------------------------------
# Featurisation
# ---------------------------------------------------------------------------

def state_features(s: State) -> np.ndarray:
    """(N, NUM_NODE_FEATURES) float32 node features for one state.

    Everything here is derivable from the state, but handing the network the
    quantities the masks are built from means it does not have to rediscover
    them.  Capacity is the important one: it is what the winning heuristic keys
    on, and what running out of causes NO_CYCLE_CANDIDATE dead ends.
    """
    N = s.sched.num_nodes
    nt = s.sched.node_time.astype(np.float32)
    deg = s.degree.astype(np.float32)
    cap = s.capacity.astype(np.float32)
    comp_id, cb = s.components()
    _, counts = np.unique(comp_id[comp_id >= 0], return_counts=True)
    size_of = dict(zip(np.unique(comp_id[comp_id >= 0]).tolist(), counts.tolist()))
    comp_size = np.array([size_of.get(int(c), 0) for c in comp_id], dtype=np.float32)

    scale = max(1.0, float(s.sched.n))
    feats = np.stack([
        nt / scale,                                  # intended degree (= birth)
        deg / scale,                                 # current degree
        cap / scale,                                 # remaining capacity  <-- key
        (cap > 0).astype(np.float32),                # has any capacity left
        s.exists.astype(np.float32),
        s.is_new.astype(np.float32),                 # born at the current k
        np.where(cb >= 0, cb, -1).astype(np.float32) / scale,   # component birth
        comp_size / max(1.0, N),                     # component size
        np.full(N, s.k / scale, dtype=np.float32),   # current timestep
    ], axis=1)
    return feats.astype(np.float32)


def batch_states(states: List[State]):
    """Pad a list of states to a common N.

    Returns (x, adj, node_mask) with shapes (B,Nmax,F), (B,Nmax,Nmax), (B,Nmax).
    Padding is needed once we condition on many target PDs, since N varies per
    target (enzymes runs n=10..124).
    """
    B = len(states)
    Nmax = max(s.sched.num_nodes for s in states)
    x = np.zeros((B, Nmax, NUM_NODE_FEATURES), dtype=np.float32)
    adj = np.zeros((B, Nmax, Nmax), dtype=np.float32)
    nm = np.zeros((B, Nmax), dtype=bool)
    for i, s in enumerate(states):
        n = s.sched.num_nodes
        x[i, :n] = state_features(s)
        adj[i, :n, :n] = s.adj.astype(np.float32)
        nm[i, :n] = True
    return (torch.from_numpy(x), torch.from_numpy(adj), torch.from_numpy(nm))


def batch_masks(states: List[State], action_type_order=None, lookahead: int = 0):
    """Padded (type, merge, cycle) masks for a list of states, as bool tensors.

    ``lookahead`` > 0 switches on the one-step feasibility look-ahead
    (``env.lookahead_masks``) for states with at most that many legal moves; the
    type mask then follows the filtered pair masks.
    """
    order = action_type_order or DEFAULT_ACTION_TYPE_ORDER
    B = len(states)
    Nmax = max(s.sched.num_nodes for s in states)
    tm = np.zeros((B, len(order)), dtype=bool)
    mm = np.zeros((B, Nmax, Nmax), dtype=bool)
    cm = np.zeros((B, Nmax, Nmax), dtype=bool)
    for i, s in enumerate(states):
        n = s.sched.num_nodes
        if lookahead > 0:
            from topo_gfn.env import lookahead_masks        # env imports actions, not policy
            m_i, c_i = lookahead_masks(s, lookahead)
            done = bool(s.done)
            for j, t in enumerate(order):
                tm[i, j] = (done if t is GraphActionType.Stop else
                            (not done) and bool((m_i if t is GraphActionType.Merge else c_i).any()))
        else:
            m_i, c_i = merge_mask(s), cycle_mask(s)
            tm[i] = type_mask(s, order)
        mm[i, :n, :n] = m_i
        cm[i, :n, :n] = c_i
    return (torch.from_numpy(tm), torch.from_numpy(mm), torch.from_numpy(cm))


def batch_soft_masks(states: List[State], penalty: float, action_type_order=None):
    """Relaxed masks: (type, merge, cycle) STRUCTURAL masks as bool tensors, plus
    merge / cycle logit penalties = ``penalty`` x relaxable rules broken
    (actions.soft_*_mask).  A move that breaks k rules is k*penalty nats less likely
    than an otherwise equal legal one, instead of impossible."""
    order = action_type_order or DEFAULT_ACTION_TYPE_ORDER
    B = len(states)
    Nmax = max(s.sched.num_nodes for s in states)
    tm = np.zeros((B, len(order)), dtype=bool)
    mm = np.zeros((B, Nmax, Nmax), dtype=bool)
    cm = np.zeros((B, Nmax, Nmax), dtype=bool)
    pm = np.zeros((B, Nmax, Nmax), dtype=np.float32)
    pc = np.zeros((B, Nmax, Nmax), dtype=np.float32)
    for i, s in enumerate(states):
        n = s.sched.num_nodes
        (m_i, vm), (c_i, vc) = soft_merge_mask(s), soft_cycle_mask(s)
        tm[i] = soft_type_mask(s, order)
        mm[i, :n, :n], cm[i, :n, :n] = m_i, c_i
        pm[i, :n, :n], pc[i, :n, :n] = penalty * vm, penalty * vc
    return (torch.from_numpy(tm), torch.from_numpy(mm), torch.from_numpy(cm),
            torch.from_numpy(pm), torch.from_numpy(pc))


def batch_bck_masks(states: List[State]):
    """Padded (B, Nmax, Nmax) bool mask of each state's parents for a learned P_B.

    Upper triangle only: every removable edge is one parent, and the model's
    backward logits are read at the canonical (min, max) cell, so the softmax
    must normalise over each edge exactly once.
    """
    B = len(states)
    Nmax = max(s.sched.num_nodes for s in states)
    bm = np.zeros((B, Nmax, Nmax), dtype=bool)
    for i, s in enumerate(states):
        n = s.sched.num_nodes
        bm[i, :n, :n] = np.triu(backward_mask(s), 1)
    return torch.from_numpy(bm)


def batch_pds(states: List[State]):
    """Pad each state's target-PD point set to a common P.

    Returns (pd, pd_mask) with shapes (B, Pmax, NUM_PD_FEATURES), (B, Pmax).
    The point set is per STATE, not per target: the static columns depend only
    on the schedule, but the served column tracks the state's progress.
    """
    pts = [pd_points(s) for s in states]
    B = len(pts)
    Pmax = max(p.shape[0] for p in pts)
    x = np.zeros((B, Pmax, NUM_PD_FEATURES), dtype=np.float32)
    m = np.zeros((B, Pmax), dtype=bool)
    for i, p in enumerate(pts):
        x[i, :p.shape[0]] = p
        m[i, :p.shape[0]] = True
    return torch.from_numpy(x), torch.from_numpy(m)


# ---------------------------------------------------------------------------
# Hierarchical categorical
# ---------------------------------------------------------------------------

class TopoActionCategorical:
    """Two-level categorical over (action type, node pair).

    Follows ActionCategorical in synthesis_building_env.py: the primary and
    secondary levels get their OWN partition functions, and log_prob is the sum
    of the two.  Masked entries are -inf before either softmax, so an illegal
    action can never be sampled and never contributes to either logZ.
    """

    def __init__(self, type_logits, merge_logits, cycle_logits,
                 type_mask_t, merge_mask_t, cycle_mask_t,
                 action_type_order=None, merge_pen=None, cycle_pen=None):
        self.order = action_type_order or DEFAULT_ACTION_TYPE_ORDER
        self.dev = type_logits.device
        NEG = -torch.inf
        # relaxed mode: rule-breaking pairs keep a finite, lowered logit
        if merge_pen is not None:
            merge_logits = merge_logits - merge_pen.to(self.dev)
        if cycle_pen is not None:
            cycle_logits = cycle_logits - cycle_pen.to(self.dev)
        self.type_logits = type_logits.masked_fill(~type_mask_t.to(self.dev), NEG)
        self.merge_logits = merge_logits.masked_fill(~merge_mask_t.to(self.dev), NEG)
        self.cycle_logits = cycle_logits.masked_fill(~cycle_mask_t.to(self.dev), NEG)
        self.i_merge = self.order.index(GraphActionType.Merge)
        self.i_cycle = self.order.index(GraphActionType.Cycle)
        self.i_stop = self.order.index(GraphActionType.Stop)

    # -- level 1 ------------------------------------------------------------

    def type_logprobs(self):
        return torch.log_softmax(self.type_logits, dim=-1)

    # -- level 2 ------------------------------------------------------------

    def _pair_logprobs(self, logits):
        B = logits.shape[0]
        flat = logits.reshape(B, -1)
        return torch.log_softmax(flat, dim=-1).reshape(logits.shape)

    def merge_logprobs(self):
        return self._pair_logprobs(self.merge_logits)

    def cycle_logprobs(self):
        return self._pair_logprobs(self.cycle_logits)

    # -- sampling -----------------------------------------------------------

    @staticmethod
    def _gumbel_like(t: torch.Tensor) -> torch.Tensor:
        """Standard Gumbel noise, -log(-log(U)).

        Parenthesised explicitly: writing ``-torch.log(-torch.log(u).clamp_min(e))``
        binds the method call tighter than the unary minus, which clamps the
        NEGATIVE inner log up to +e, negates it, and then takes the log of a
        negative number -> NaN.  That silently makes every logit NaN and argmax
        return index 0.
        """
        u = torch.rand_like(t).clamp_(min=1e-20, max=1.0 - 1e-7)
        return -torch.log(-torch.log(u))

    def sample(self, temp_type: float = 1.0, temp_merge: float = 1.0,
               temp_cycle: float = 1.0, eps: float = 0.0) -> List[ActionIndex]:
        """Gumbel-argmax at each level, as SynFlowNet does.

        Temperatures divide the log-probs before the Gumbel draw, so they only
        change what is sampled; log_prob stays untempered.

        ``eps`` is epsilon-exploration: with that probability a state's action is
        replaced by one drawn UNIFORMLY over all its legal actions -- Stop, every
        legal merge pair and every legal cycle pair counted alike.  That is
        off-policy for P_F, which trajectory balance permits: the loss recomputes
        log P_F of whatever action was taken, under the untouched policy.
        """
        tlp = self.type_logprobs() / temp_type
        t_idx = (tlp + self._gumbel_like(tlp)).argmax(dim=-1)

        out = []
        mlp_ = self.merge_logprobs() / temp_merge
        clp = self.cycle_logprobs() / temp_cycle
        N = self.merge_logits.shape[-1]
        for i, t in enumerate(t_idx.tolist()):
            if t == self.i_stop:
                out.append(ActionIndex(action_type=t, row_idx=0, col_idx=0))
                continue
            lp = (mlp_ if t == self.i_merge else clp)[i]
            flat = (lp + self._gumbel_like(lp)).reshape(-1).argmax()
            out.append(ActionIndex(action_type=t,
                                   row_idx=int(flat // N), col_idx=int(flat % N)))

        if eps > 0:
            B = self.merge_logits.shape[0]
            # masked entries are -inf, so "finite" is exactly "legal"
            legal = torch.cat([
                torch.isfinite(self.type_logits[:, self.i_stop:self.i_stop + 1]),
                torch.isfinite(self.merge_logits).reshape(B, -1),
                torch.isfinite(self.cycle_logits).reshape(B, -1),
            ], dim=1).float()
            explore = torch.rand(B, device=self.dev) < eps
            for i in torch.nonzero(explore).flatten().tolist():
                if legal[i].sum() == 0:
                    continue
                j = int(torch.multinomial(legal[i], 1))
                if j == 0:
                    out[i] = ActionIndex(action_type=self.i_stop, row_idx=0, col_idx=0)
                else:
                    t, flat = ((self.i_merge, j - 1) if j <= N * N
                               else (self.i_cycle, j - 1 - N * N))
                    out[i] = ActionIndex(action_type=t, row_idx=flat // N, col_idx=flat % N)
        return out

    # -- log-probability ----------------------------------------------------

    def log_prob(self, actions: List[Optional[ActionIndex]]) -> torch.Tensor:
        """log P(type) + log P(pair | type), one entry per batch element.

        A ``None`` action is a P_B-only entry (the final child of a dead-ended
        trajectory under a learned P_B) and contributes 0 to log P_F.
        """
        tlp = self.type_logprobs()
        mlp_ = self.merge_logprobs()
        clp = self.cycle_logprobs()
        out = []
        for i, a in enumerate(actions):
            if a is None:
                out.append(tlp.new_zeros(()))
                continue
            lp = tlp[i, a.action_type]
            if a.action_type == self.i_merge:
                lp = lp + mlp_[i, a.row_idx, a.col_idx]
            elif a.action_type == self.i_cycle:
                lp = lp + clp[i, a.row_idx, a.col_idx]
            out.append(lp)
        return torch.stack(out)
