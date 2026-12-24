"""Environment for PD-GFN: the context converting between GraphAction and ActionIndex and building
masks, the environment stepping states forward and backward, and the optional look-ahead masks."""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from topo_gfn.actions import (
    DEFAULT_ACTION_TYPE_ORDER,
    DEFAULT_BCK_ACTION_TYPE_ORDER,
    ActionIndex,
    GraphAction,
    GraphActionType,
    PDSchedule,
    State,
    bck_cycle_mask,
    bck_merge_mask,
    cycle_mask,
    edge_code_of,
    merge_mask,
    soft_cycle_mask,
    soft_merge_mask,
    soft_type_mask,
    stop_mask,
    timestep_of_code,
    type_mask,
)


class TopoEnvContext:
    """Interface between the agent and the environment.

    Mirrors ``ReactionTemplateEnvContext``: it owns the action-type ordering,
    converts between ``GraphAction`` and ``ActionIndex``, and creates masks.
    """

    def __init__(self, sched: PDSchedule, allow_switch: bool = False):
        if allow_switch:
            # no Switch action type, mask or step exists in topo_gfn.actions yet
            raise NotImplementedError("switch actions are not implemented")
        self.sched = sched
        self.num_nodes = sched.num_nodes
        self.allow_switch = allow_switch
        self.action_type_order = list(DEFAULT_ACTION_TYPE_ORDER)
        self.bck_action_type_order = list(DEFAULT_BCK_ACTION_TYPE_ORDER)

    # -- action type <-> index ---------------------------------------------

    def aidx_to_action_type(self, aidx: ActionIndex, fwd: bool = True) -> GraphActionType:
        order = self.action_type_order if fwd else self.bck_action_type_order
        return order[aidx.action_type]

    def action_type_to_aidx(self, action_type: GraphActionType, fwd: bool = True) -> int:
        order = self.action_type_order if fwd else self.bck_action_type_order
        return order.index(action_type)

    def ActionIndex_to_GraphAction(self, aidx: ActionIndex, fwd: bool = True) -> GraphAction:
        t = self.aidx_to_action_type(aidx, fwd)
        if t is GraphActionType.Stop:
            return GraphAction(t)
        return GraphAction(t, u=aidx.row_idx, v=aidx.col_idx)

    def GraphAction_to_ActionIndex(self, action: GraphAction, fwd: bool = True) -> ActionIndex:
        t = self.action_type_to_aidx(action.action, fwd)
        if action.action is GraphActionType.Stop:
            return ActionIndex(action_type=t, row_idx=0, col_idx=0)
        return ActionIndex(action_type=t, row_idx=action.u, col_idx=action.v)

    # -- masks --------------------------------------------------------------

    def create_masks(self, s: State, action_type: GraphActionType) -> np.ndarray:
        """Mask for one action type, keyed like SynFlowNet's create_masks."""
        if action_type is GraphActionType.Stop:
            return stop_mask(s)
        if action_type is GraphActionType.Merge:
            return merge_mask(s)
        if action_type is GraphActionType.Cycle:
            return cycle_mask(s)
        if action_type is GraphActionType.BckMerge:
            return bck_merge_mask(s)
        if action_type is GraphActionType.BckCycle:
            return bck_cycle_mask(s)
        raise ValueError(f"unknown action type {action_type}")

    def all_masks(self, s: State, fwd: bool = True) -> dict:
        """Every mask for the given direction, keyed by ``mask_name``."""
        order = self.action_type_order if fwd else self.bck_action_type_order
        return {t.mask_name: self.create_masks(s, t) for t in order}

    def type_mask(self, s: State) -> np.ndarray:
        """Primary-head mask over ``action_type_order``."""
        return type_mask(s, self.action_type_order)


class TopoEnv:

    def __init__(self, sched: PDSchedule, allow_switch: bool = False):
        self.sched = sched
        self.allow_switch = allow_switch
        self.ctx = TopoEnvContext(sched, allow_switch=allow_switch)

    # -- construction -------------------------------------------------------

    def new(self) -> State:
        return self.empty_graph()

    def empty_graph(self) -> State:
        s = State(sched=self.sched)
        self._advance(s)
        return s

    def _advance(self, s: State) -> None:
        """Skip timesteps whose quotas are already spent (in place)."""
        while (s.k < s.sched.n
               and s.deaths_rem[s.k].sum() == 0
               and s.cycles_rem[s.k] == 0):
            s.k += 1

    # -- forward ------------------------------------------------------------

    def step(self, s: State, action: GraphAction, soft: bool = False) -> State:
        """Apply an action, returning the next state.  Does not mutate ``s``.

        ``soft``: relaxed mode -- any structurally legal move is accepted, and the
        relaxable rules it breaks (actions.soft_*_mask) are added to ``violations``."""
        if action.action is GraphActionType.Stop:
            if not s.done:
                raise ValueError("Stop is only legal once all quotas are spent")
            return s.copy()

        u, v = int(action.u), int(action.v)
        out = s.copy()

        if soft and action.action in (GraphActionType.Merge, GraphActionType.Cycle):
            ok, viol = (soft_merge_mask if action.action is GraphActionType.Merge else soft_cycle_mask)(s)
            if not ok[u, v]:
                raise ValueError(f"structurally illegal {action.action} ({u},{v}) at k={s.k}")
            out.violations += int(viol[u, v])

        if action.action is GraphActionType.Merge:
            if not soft and not merge_mask(s)[u, v]:
                raise ValueError(f"illegal Merge ({u},{v}) at k={s.k}")
            _, cb = s.components()
            b = int(cb[u])                       # u is the DYING side
            out.deaths_rem[s.k, b] -= 1
            code = edge_code_of(s.k, is_cycle=False)
        elif action.action is GraphActionType.Cycle:
            if not soft and not cycle_mask(s)[u, v]:
                raise ValueError(f"illegal Cycle ({u},{v}) at k={s.k}")
            out.cycles_rem[s.k] -= 1
            code = edge_code_of(s.k, is_cycle=True)
        else:
            raise ValueError(f"{action.action} is not a forward action")

        out.adj[u, v] = out.adj[v, u] = True
        out.edge_code[u, v] = out.edge_code[v, u] = code
        self._advance(out)
        return out

    # -- backward -----------------------------------------------------------

    def backward_step(self, s: State, action: GraphAction) -> State:
        """Apply a backward action, returning the parent state.

        """
        u, v = int(action.u), int(action.v)
        code = int(s.edge_code[u, v])
        if code < 0:
            raise ValueError(f"no edge ({u},{v}) to remove")

        expected = self.ctx.create_masks(s, action.action)
        if not expected[u, v]:
            raise ValueError(f"illegal {action.action} ({u},{v})")

        out = s.copy()
        out.adj[u, v] = out.adj[v, u] = False
        out.edge_code[u, v] = out.edge_code[v, u] = -1
        out.k = timestep_of_code(code)

        if code % 2 == 1:                        # was a Cycle
            out.cycles_rem[out.k] += 1
        else:                                    # was a Merge
            # adj is symmetric, so the merge's orientation is not stored.  It is
            # recoverable: removal splits the component in two, and by the elder
            # rule the side that died is the one with the LARGER birth time
            # (merge_mask requires comp_birth[v] <= comp_birth[u]).
            dying = self._dying_side(out, u, v)
            _, cb = out.components()
            out.deaths_rem[out.k, int(cb[dying])] += 1
        return out

    @staticmethod
    def _dying_side(parent: State, u: int, v: int) -> int:
        """Which endpoint's component died, in the state before the merge."""
        _, cb = parent.components()
        return u if cb[u] >= cb[v] else v

    def reverse(self, s: State, action: GraphAction) -> GraphAction:
        """The action undoing ``action``.

        ``s`` is always the state the FORWARD action applies to (i.e. the
        parent), because orienting a Merge requires its component births.
        """
        if action.action is GraphActionType.Merge:
            return GraphAction(GraphActionType.BckMerge, u=action.u, v=action.v)
        if action.action is GraphActionType.Cycle:
            return GraphAction(GraphActionType.BckCycle, u=action.u, v=action.v)
        if action.action is GraphActionType.BckMerge:
            # orient so u is the dying side, as merge_mask requires
            d = self._dying_side(s, action.u, action.v)
            o = action.v if d == action.u else action.u
            return GraphAction(GraphActionType.Merge, u=d, v=o)
        if action.action is GraphActionType.BckCycle:
            return GraphAction(GraphActionType.Cycle, u=action.u, v=action.v)
        raise ValueError(f"cannot reverse {action.action}")

    def parents(self, s: State) -> List[GraphAction]:
        """Backward actions leading to each parent of ``s``.

        Build parents are the edges attaining the maximum code; with
        allow_switch, switch preimages (phi-decreasing legal swaps) are
        parents too.
        """
        out = []
        for t in self.ctx.bck_action_type_order:
            m = self.ctx.create_masks(s, t)
            iu, iv = np.triu_indices(self.sched.num_nodes, 1)
            for u, v in zip(iu[m[iu, iv]].tolist(), iv[m[iu, iv]].tolist()):
                out.append(GraphAction(t, u=u, v=v))
        return out

    def count_backward_transitions(self, s: State) -> int:
        """|Parents(s)|: max-code edges, plus switch preimages if enabled."""
        return len(self.parents(s))

    # -- termination --------------------------------------------------------

    def is_terminal(self, s: State) -> bool:
        return s.done

    def is_dead_end(self, s: State, soft: bool = False) -> bool:
        """Quotas remain but no move is legal -- terminal with zero reward.  In relaxed
        mode only the structural rules count."""
        if soft:
            return (not s.done) and (not soft_type_mask(s).any())
        return (not s.done) and (not self.ctx.type_mask(s).any())


# ---------------------------------------------------------------------------
# One-step feasibility look-ahead
# ---------------------------------------------------------------------------

def lookahead_masks(s: State, max_check: int = 16):
    """(merge_mask, cycle_mask) with moves that lead STRAIGHT to a dead end removed.

    For each legal move the child state is built and tested with ``is_dead_end``
    (quotas remain, no legal move).  Both dead-end patterns observed in practice
    appear one move after a specific choice: the second of two merges that land in
    different components when the timestep still owes a cycle, and the second-to-last
    edge that leaves two nodes which cannot be joined.

    Only applied when the state has at most ``max_check`` legal moves.  That is where
    dead ends arise -- few candidates left -- and it bounds the cost at one child per
    candidate.  If EVERY legal move leads to a dead end the masks come back
    unchanged: the state stays an ordinary reachable one and the rollout fails one
    step later, exactly as without look-ahead.

    Deterministic in the state and cached on it, so the sampler and the loss see the
    same masks and the loss does not rebuild the children.  Pruning moves that can
    only fail keeps the DAG a valid GFlowNet: every remaining state is reachable,
    and the parents of a state (the backward policy's support) are unchanged.
    """
    cached = getattr(s, "_la_cache", None)
    if cached is not None and cached[0] == max_check:
        return cached[1], cached[2]

    mm, cm = merge_mask(s), cycle_mask(s)
    mu, mv = np.nonzero(mm)                          # ordered: u dies into v
    cu, cv = np.nonzero(np.triu(cm, 1))              # symmetric: each pair once
    n_cand = len(mu) + len(cu)
    if 0 < n_cand <= max_check:
        env = TopoEnv(s.sched)
        bad_m = [(u, v) for u, v in zip(mu.tolist(), mv.tolist())
                 if env.is_dead_end(env.step(s, GraphAction(GraphActionType.Merge, u, v)))]
        bad_c = [(u, v) for u, v in zip(cu.tolist(), cv.tolist())
                 if env.is_dead_end(env.step(s, GraphAction(GraphActionType.Cycle, u, v)))]
        if 0 < len(bad_m) + len(bad_c) < n_cand:
            mm, cm = mm.copy(), cm.copy()
            for u, v in bad_m:
                mm[u, v] = False
            for u, v in bad_c:
                cm[u, v] = cm[v, u] = False

    s._la_cache = (max_check, mm, cm)
    return mm, cm
