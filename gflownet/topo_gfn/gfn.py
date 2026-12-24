"""Trajectory balance for the PD-compliant graph MDP.

    loss = ( log Z + sum_t log P_F(a_t | s_t)
             - log R(x)
             - sum_t log P_B(s_t | s_{t+1}) ) ^ 2

P_B is UNIFORM over the parent set, which here is exact and parameter-free:
every edge carries ``code = 2 * timestep + is_cycle``, and the parents of a
state are the edges attaining the maximum code.  Within a timestep the merge
edges form a forest over the contracted component graph so any ordering of them
reaches the same state, and cycle edges never change components.  So

    log P_B(s_t | s_{t+1}) = -log |parents(s_{t+1})|

Measured branching is about 2.9 parents per state, i.e. the DAG is genuinely not
a tree -- P_B is load-bearing and cannot be set to 1.

Reward
------
    log R(x) = beta * s(x)   if the trajectory completed
             = FAIL_LOGR     if it dead-ended (quotas left, no legal move)

Completion already implies exact PD compliance (proven, and verified over
~10k runs), so the indicator carries all the topological constraint and s(x)
only shapes the density inside the compliant set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch

from topo_gfn.actions import ActionIndex, GraphActionType, State
from topo_gfn.env import TopoEnv
from topo_gfn.geo import geo_advantages, geo_loss
from topo_gfn.policy import (TopoActionCategorical, batch_bck_masks,
                             batch_masks, batch_pds, batch_soft_masks, batch_states)

FAIL_LOGR = -50.0


def tb_loss(resid: torch.Tensor, kind: str = "mse", delta: float = 10.0) -> torch.Tensor:
    """Per-trajectory TB loss from the balance residual.

    "mse"   resid^2 -- the gradient grows with the residual, so a trajectory that is
            far off (typically a dead end at log R = -50) dominates the update.
    "huber" the standard Huber loss: 0.5 * resid^2 while |resid| <= delta, then
            delta * (|resid| - 0.5 * delta).  Linear beyond delta, so every
            trajectory's gradient is bounded by delta.
    """
    if kind == "mse":
        return resid ** 2
    return torch.nn.functional.huber_loss(resid, torch.zeros_like(resid),
                                          reduction="none", delta=delta)


@dataclass
class Trajectory:
    """One rollout.

    Rollout happens under no_grad and only RECORDS (state, action) pairs;
    log P_F is recomputed in the loss.  Building the autograd graph during the
    rollout instead retains every step's activations -- at 149 steps x batch 64
    x (126x126) pair logits that is several GB, and it OOM-killed every enzymes
    job at 8GB.  torchgfn and SynFlowNet both recompute for the same reason.
    """
    env: TopoEnv
    log_pb: float                           # sum log P_B under UNIFORM parents;
                                            # the loss uses it only when
                                            # backward="uniform" (learned P_B is
                                            # recomputed in _log_pf)
    terminal: State
    completed: bool
    n_steps: int
    states: List[State] = field(default_factory=list)   # visited, pre-action
    actions: List[object] = field(default_factory=list)  # ActionIndex per state
    log_reward: float = 0.0
    geo_penalty: Optional[float] = None     # GeoFidelityScorer only: set by log_reward


class TopoSampler:
    """Rolls out a batch of trajectories, one per target environment."""

    def __init__(self, model, max_steps_slack: int = 4, temp_type: float = 1.0,
                 temp_merge: float = 1.0, temp_cycle: float = 1.0, eps: float = 0.0):
        self.model = model
        self.max_steps_slack = max_steps_slack
        # per-step probability of a uniformly random legal action (exploration);
        # 0 = sample the policy only.  Leave at 0 for evaluation.
        self.eps = eps
        # sampling-only temperatures; the loss recomputes log P_F untempered
        self.temp_type = temp_type
        self.temp_merge = temp_merge
        self.temp_cycle = temp_cycle

    @torch.no_grad()
    def sample(self, envs: List[TopoEnv], keep_states: bool = True,
               prefixes: List[Trajectory] = None, free_steps: int = None) -> List[Trajectory]:
        """Roll out under no_grad, recording (state, action) for the loss.

        With ``prefixes`` (one real-graph trajectory per env, from
        ``sample_backward_from_graphs``) each rollout follows its real path and the
        policy places only the last ``free_steps`` edges; a path with fewer edges
        than that is rolled out from the empty graph.  The prefix's states and
        actions are recorded like the policy's own, so the loss sees one whole
        trajectory.
        """
        B = len(envs)
        states = [e.new() for e in envs]
        log_pb = [0.0] * B
        steps = [0] * B
        active = [True] * B
        completed = [False] * B
        seen = [[] for _ in range(B)]
        acts_taken = [[] for _ in range(B)]

        if prefixes is not None:
            for i, p in enumerate(prefixes):
                cut = max(0, p.n_steps - free_steps)     # edges taken from the real path
                seen[i] = list(p.states[:cut])
                acts_taken[i] = list(p.actions[:cut])
                states[i] = p.states[cut]
                steps[i] = cut
                log_pb[i] = float(sum(
                    -np.log(max(1, envs[i].count_backward_transitions(p.states[j + 1])))
                    for j in range(cut)))

        # every trajectory is exactly sched.num_edges moves plus Stop
        budget = max(e.sched.num_edges for e in envs) + self.max_steps_slack

        for _ in range(budget):
            idx = [i for i in range(B) if active[i]]
            if not idx:
                break

            # a dead end terminates immediately with zero reward
            still = []
            soft = float(getattr(self.model, "soft_mask", 0.0) or 0.0)
            for i in idx:
                if envs[i].is_dead_end(states[i], soft=soft > 0):
                    active[i] = False
                else:
                    still.append(i)
            if not still:
                break

            batch = [states[i] for i in still]
            x, adj, nm = batch_states(batch)
            if soft > 0:
                tm, mm, cm, pm, pc = batch_soft_masks(batch, soft)
            else:
                tm, mm, cm = batch_masks(batch, lookahead=getattr(self.model, "lookahead", 0))
                pm = pc = None
            pd, pdm = batch_pds(batch)
            dev = self._device()
            tl, ml, cl, _ = self.model(x.to(dev), adj.to(dev), nm.to(dev),
                                       pd.to(dev), pdm.to(dev))
            cat = TopoActionCategorical(tl, ml, cl, tm, mm, cm, merge_pen=pm, cycle_pen=pc)
            aidx = cat.sample(self.temp_type, self.temp_merge, self.temp_cycle,
                              eps=self.eps)

            for j, i in enumerate(still):
                env = envs[i]
                a = env.ctx.ActionIndex_to_GraphAction(aidx[j])
                seen[i].append(states[i])
                acts_taken[i].append(aidx[j])
                if a.action is GraphActionType.Stop:
                    active[i] = False
                    completed[i] = True
                    continue
                nxt = env.step(states[i], a, soft=soft > 0)
                # uniform P_B over the exact parent set of the CHILD
                npar = env.count_backward_transitions(nxt)
                log_pb[i] += -np.log(max(1, npar))
                states[i] = nxt
                steps[i] += 1

        return [
            Trajectory(env=envs[i], log_pb=log_pb[i], terminal=states[i],
                       completed=completed[i], n_steps=steps[i],
                       states=seen[i], actions=acts_taken[i])
            for i in range(B)
        ]

    def sample_backward_from_graphs(self, envs: List[TopoEnv],
                                    terminals: List[State],
                                    rng) -> List[Trajectory]:
        """Trajectories that END at the given terminal states.

        Mirrors SynFlowNet's ``GraphSampler.sample_backward_from_graphs``:
        walk each terminal back to the initial state with the exact uniform
        P_B, then re-emit the walk in forward order (forward actions come from
        ``env.reverse`` on each parent, which re-orients merges).  The result
        is off-policy for P_F, which trajectory balance permits -- the loss is
        a per-trajectory consistency, not an on-policy expectation.  This is
        what supplies success signal from known-compliant graphs while the
        policy's own completion rate is still low.
        """
        out = []
        for env, term in zip(envs, terminals):
            s = term
            rev_states = [s]
            b_acts = []
            log_pb = 0.0
            while s.edges_placed > 0:
                pas = env.parents(s)
                log_pb += -np.log(len(pas))
                ba = pas[int(rng.integers(len(pas)))]
                s = env.backward_step(s, ba)
                rev_states.append(s)
                b_acts.append(ba)

            # A terminal that lies about its compliance walks back cleanly but
            # restores quotas that miss the schedule -- catch it at the source,
            # not as a poisoned training signal three components later.
            if (not np.array_equal(s.deaths_rem, env.sched.deaths)
                    or not np.array_equal(s.cycles_rem, env.sched.cycles)):
                msg = ("[backward-walk] INVALID TERMINAL: restored quotas miss "
                       f"the schedule (n={env.sched.num_nodes}, "
                       f"|E|={term.edges_placed}, "
                       f"deaths off by {int(np.abs(s.deaths_rem - env.sched.deaths).sum())}, "
                       f"cycles off by {int(np.abs(s.cycles_rem - env.sched.cycles).sum())})")
                print(msg, flush=True)
                raise ValueError(msg)

            states = rev_states[::-1]              # s0 ... terminal
            acts = []
            for i in range(len(b_acts) - 1, -1, -1):
                fwd = env.reverse(rev_states[i + 1], b_acts[i])
                acts.append(env.ctx.GraphAction_to_ActionIndex(fwd))
            i_stop = env.ctx.action_type_to_aidx(GraphActionType.Stop)
            acts.append(ActionIndex(action_type=i_stop, row_idx=0, col_idx=0))

            out.append(Trajectory(env=env, log_pb=log_pb, terminal=term,
                                  completed=True, n_steps=len(b_acts),
                                  states=states, actions=acts))
        return out

    def _device(self):
        return next(self.model.parameters()).device


class TrajectoryBalance:
    """The TB objective."""

    def __init__(self, model, scorer, beta: float = 1.0,
                 fail_logr: float = FAIL_LOGR, backward: str = "uniform",
                 pb_mle_mult: float = 1.0, loss_kind: str = "mse",
                 huber_delta: float = 10.0, geo_weight: float = 0.0,
                 geo_candidates: int = 16, geo_ref: str = "nearest",
                 geo_dead_ends: bool = True, geo_mode: str = "chosen",
                 soft_violation_w: float = 5.0, soft_mismatch_w: float = 5.0,
                 soft_offset: float = 10.0, labelling_correction: bool = False):
        assert backward in ("uniform", "maxlikelihood")
        # a finished state is (graph, merge/cycle record); a graph with m(G) valid records is
        # sampled m(G) times as often at the TB optimum. On: log R -= log m(G), so P(G) ∝ R(G)
        # (actions.log_labellings). Off: the original reward.
        self.labelling_correction = labelling_correction
        # relaxed mode (model.soft_mask > 0): a completed graph that broke rules or
        # misses the target diagram is rewarded, but less --
        #   log R = beta * s(x) - w_v * rules broken - w_m * diagram points off
        #           - offset (only when the diagram is off)
        self.soft_violation_w = soft_violation_w
        self.soft_mismatch_w = soft_mismatch_w
        self.soft_offset = soft_offset
        assert loss_kind in ("mse", "huber")
        self.loss_kind = loss_kind
        self.huber_delta = huber_delta
        self.model = model
        self.scorer = scorer
        self.beta = beta
        self.fail_logr = fail_logr
        self.backward = backward
        self.pb_mle_mult = pb_mle_mult
        # per-choice geometric term (topo_gfn.geo); added to the TB loss only, on the
        # states of trajectories whose env carries a reference; with geo_dead_ends
        # off, only of trajectories that completed their graph
        assert geo_ref in ("nearest", "random")
        self.geo_weight = geo_weight
        self.geo_candidates = geo_candidates
        self.geo_ref = geo_ref
        self.geo_dead_ends = geo_dead_ends
        assert geo_mode in ("chosen", "candidates")
        self.geo_mode = geo_mode
        self._geo = None            # [loss, n_used, expected cost, best cost, n_states]

    def pd_mismatch(self, traj: Trajectory) -> int:
        """Points of the completed graph's degree-filtration diagram that differ from
        the target's (multiset symmetric difference, H0 and H1); cached on traj."""
        if getattr(traj, "_mismatch", None) is None:
            from collections import Counter
            import networkx as nx
            from topo_gfn.actions import target_diagram
            from topo_gfn.utils.filtrations import degree_filtration
            from topo_gfn.utils.persistence import persistence_diagrams
            n = traj.env.sched.num_nodes
            nt, et, _ = degree_filtration(nx.from_numpy_array(traj.terminal.adj[:n, :n].astype(int)))
            got = persistence_diagrams(nt, et)
            want = target_diagram(traj.env.sched)
            miss = 0
            for g, w in zip(got, want):
                cg = Counter((float(b), float(d)) for b, d in g)
                cw = Counter((float(b), float(d)) for b, d in w)
                miss += sum(((cg - cw) + (cw - cg)).values())
            traj._mismatch = miss
        return traj._mismatch

    def is_compliant(self, traj: Trajectory) -> bool:
        if not traj.completed:
            return False
        if not getattr(self.model, "soft_mask", 0.0):
            return True                          # hard masks: completion implies compliance
        return self.pd_mismatch(traj) == 0

    def log_reward(self, traj: Trajectory) -> float:
        if not traj.completed:
            return self.fail_logr
        n = traj.env.sched.num_nodes
        adj = traj.terminal.adj[:n, :n]
        if hasattr(self.scorer, "fidelity"):
            # GeoFidelityScorer: proportional -- fidelity in [0, 1] shrinks the distance
            # above the dead-end reward, so a finished graph never scores below a dead end
            sched = traj.env.sched
            base = float(self.beta * self.scorer.score(adj, sched))
            if self.labelling_correction:
                from topo_gfn.actions import log_labellings
                base -= log_labellings(adj, sched.node_time) - getattr(sched, "ref_log_m", 0.0)
            f = self.scorer.fidelity(adj, sched)
            traj.geo_penalty = (1.0 - f) * self.scorer.P_MAX
            return self.fail_logr + max(base - self.fail_logr, 0.0) * f ** self.scorer.gamma
        if getattr(self.scorer, "conditional", False):
            # per-target reference (e.g. SpectralScorer): scored against this target
            logr = float(self.beta * self.scorer.score(adj, traj.env.sched))
        else:
            logr = float(self.beta * self.scorer.score(adj))
        if self.labelling_correction:
            from topo_gfn.actions import log_labellings
            # ref_log_m = log m of the target's source graph (train.py --labelling-ref): a
            # per-target constant, absorbed by logZ, that removes the size offset; 0 if unset
            sched = traj.env.sched
            logr -= log_labellings(adj, sched.node_time) - getattr(sched, "ref_log_m", 0.0)
        if getattr(self.model, "soft_mask", 0.0):
            miss = self.pd_mismatch(traj)
            logr -= self.soft_violation_w * traj.terminal.violations + self.soft_mismatch_w * miss
            if miss:
                logr -= self.soft_offset
        return logr

    def _log_pf(self, trajs: List[Trajectory], chunk: int = 256):
        """Recompute sum log P_F -- and, with a learned backward, sum log P_B.

        Flattens every (state, action) pair; each state also records the edge
        its INCOMING action placed, so one model pass per chunk yields both
        the forward log-prob of the state's action and the backward log-prob
        of arriving at it (log P_B is evaluated on the CHILD of a transition).
        A dead-ended trajectory's final child carries no action of its own and
        is appended as a P_B-only entry, so the backward sum covers every
        transition.  Returns (log_pf, log_pb) per trajectory; log_pb is None
        when the backward policy is uniform.
        """
        dev = next(self.model.parameters()).device
        learn_pb = getattr(self.model, "learn_pb", False)
        flat_s, flat_a, inc, owner, flat_w = [], [], [], [], []
        for ti, t in enumerate(trajs):
            prev = None
            adv = getattr(t, "geo_adv", None)        # set by backward_and_info, "chosen" mode
            for j, (s, a) in enumerate(zip(t.states, t.actions)):
                flat_s.append(s)
                flat_a.append(a)
                inc.append(prev)
                owner.append(ti)
                flat_w.append(float(adv[j]) if adv is not None and j < len(adv) else 0.0)
                prev = (a.row_idx, a.col_idx)
            if learn_pb and not t.completed and t.n_steps > 0:
                flat_s.append(t.terminal)
                flat_a.append(None)                  # P_B-only entry
                inc.append(prev)
                owner.append(ti)
                flat_w.append(0.0)
        chosen_on = self._geo is not None and self.geo_mode == "chosen"
        geo_on = self._geo is not None and self.geo_mode == "candidates"
        if geo_on and self.geo_ref == "random":      # one reference walk per trajectory
            walk_of = [int(torch.randint(t.env.geo.desc.shape[0], (1,)))
                       if getattr(t.env, "geo", None) is not None else 0 for t in trajs]

        out_pf = torch.zeros(len(trajs), device=dev)
        out_pb = torch.zeros(len(trajs), device=dev) if learn_pb else None
        if not flat_s:
            return out_pf, out_pb
        idx = torch.tensor(owner, dtype=torch.long, device=dev)

        for i in range(0, len(flat_s), chunk):
            bs = flat_s[i:i + chunk]
            ba = flat_a[i:i + chunk]
            bi = inc[i:i + chunk]
            x, adj, nm = batch_states(bs)
            soft = float(getattr(self.model, "soft_mask", 0.0) or 0.0)
            if soft > 0:
                tm, mm, cm, pm, pc = batch_soft_masks(bs, soft)
            else:
                tm, mm, cm = batch_masks(bs, lookahead=getattr(self.model, "lookahead", 0))
                pm = pc = None
            pd, pdm = batch_pds(bs)
            tl, ml, cl, bl = self.model(x.to(dev), adj.to(dev), nm.to(dev),
                                        pd.to(dev), pdm.to(dev))
            cat = TopoActionCategorical(tl, ml, cl, tm, mm, cm, merge_pen=pm, cycle_pen=pc)
            lp = cat.log_prob(ba)
            out_pf = out_pf.index_add(0, idx[i:i + chunk], lp)

            if chosen_on:
                # each choice's log-probability, weighted by how much farther from the
                # reference it ended than its peers
                w = torch.tensor(flat_w[i:i + chunk], dtype=lp.dtype, device=dev)
                g = self._geo
                self._geo = [g[0] + (w * lp).sum(), g[1] + int((w != 0).sum()),
                             g[2], g[3], g[4] + int((w != 0).sum())]

            if geo_on:
                own = owner[i:i + chunk]
                gl, gu, gc, gb, gn = geo_loss(
                    cat, adj.to(dev), bs, ba,
                    [trajs[o].env if (trajs[o].completed or self.geo_dead_ends) else None
                     for o in own],
                    n_cand=self.geo_candidates, ref_mode=self.geo_ref,
                    walks=[walk_of[o] for o in own] if self.geo_ref == "random" else None)
                g = self._geo
                self._geo = [g[0] + gl, g[1] + gu, g[2] + gc, g[3] + gb, g[4] + gn]

            if learn_pb:
                bm = batch_bck_masks(bs).to(dev)
                blp = torch.log_softmax(
                    bl.masked_fill(~bm, -torch.inf).reshape(len(bs), -1), -1
                ).reshape(bl.shape)
                rows, vals = [], []
                for j, e in enumerate(bi):
                    if e is None:                    # s0: no incoming edge
                        continue
                    u, v = min(e), max(e)            # canonical triu cell
                    rows.append(j)
                    vals.append(blp[j, u, v])
                if rows:
                    out_pb = out_pb.index_add(0, idx[i:i + chunk][rows],
                                              torch.stack(vals))
        return out_pf, out_pb

    def bc_backward_and_info(self, trajs: List[Trajectory], micro_bs: int = 8,
                             chunk: int = 256):
        """Behaviour cloning: maximise log P_F of known trajectories (real graphs).

        Imitation, not TB: no reward and no logZ, so the gradient goes into the
        policy itself.  The loss is the negative log-likelihood PER ACTION (summed
        over the batch's actions, divided by their count), so it reads as nats per
        decision whatever the graph sizes.  With a learned backward policy, P_B is
        fitted on the same trajectories by maximum likelihood, as in TB.
        """
        learn_pb = getattr(self.model, "learn_pb", False)
        n_act = max(1, sum(len(t.actions) for t in trajs))
        nll, pb_nll = 0.0, 0.0
        for i in range(0, len(trajs), micro_bs):
            mb = trajs[i:i + micro_bs]
            log_pf, log_pb_t = self._log_pf(mb, chunk=chunk)
            loss_mb = -log_pf.sum() / n_act
            nll += float(loss_mb.detach())
            if learn_pb:
                pb_mb = -log_pb_t.sum() / n_act
                loss_mb = loss_mb + self.pb_mle_mult * pb_mb
                pb_nll += float(pb_mb.detach())
            loss_mb.backward()
        return {"bc_nll_per_action": nll, "pb_nll_per_action": pb_nll,
                "n_actions": n_act}

    def backward_and_info(self, trajs: List[Trajectory], micro_bs: int = 8,
                          chunk: int = 256):
        """Accumulate the TB gradient over micro-batches of trajectories.

        The loss is per-trajectory, so sum log P_F for one trajectory must live
        in the graph all at once -- but different trajectories need not.  Doing
        backward per micro-batch therefore bounds peak memory by micro_bs
        rollouts instead of the full batch, which is what the enzymes OOM was.
        """
        dev = next(self.model.parameters()).device
        for t in trajs:
            t.log_reward = self.log_reward(t)

        # logZ is conditioned on each trajectory's INITIAL state: same target
        # PD, served flags all fresh -- so logZ is a function of the target,
        # not of where the rollout happened to end.
        s0s = [t.states[0] if t.states else t.env.new() for t in trajs]

        n = len(trajs)
        tot_loss = 0.0
        pf_all, resid_all, pb_all, mle_all = [], [], [], []
        geo_tot = [0.0, 0, 0.0, 0.0, 0]
        geo_info = None
        if self.geo_weight > 0 and self.geo_mode == "chosen":
            # compare every generated graph with the reference now that the rollouts are
            # finished; the weights are held on the trajectories until the backward pass
            adv, geo_info = geo_advantages(trajs, self.geo_ref, self.geo_dead_ends)
            for t, a in zip(trajs, adv):
                t.geo_adv = a
        for i in range(0, n, micro_bs):
            mb = trajs[i:i + micro_bs]
            pd0, pdm0 = batch_pds(s0s[i:i + micro_bs])
            logZ = self.model.logZ(pd0.to(dev), pdm0.to(dev)).squeeze(-1)
            if logZ.numel() == 1:
                logZ = logZ.expand(len(mb))
            self._geo = [0.0, 0, 0.0, 0.0, 0] if self.geo_weight > 0 else None
            log_pf, log_pb_t = self._log_pf(mb, chunk=chunk)
            geo, self._geo = self._geo, None
            log_r = torch.tensor([t.log_reward for t in mb], dtype=torch.float32, device=dev)
            if self.backward == "uniform":
                log_pb = torch.tensor([t.log_pb for t in mb], dtype=torch.float32, device=dev)
            else:
                # MaxLikelihood (SynFlowNet trajectory_balance.py:672,730):
                # TB treats P_B as fixed; P_B trains by maximum likelihood of
                # the batch's trajectories, replay walks included.
                log_pb = log_pb_t.detach()

            resid = logZ + log_pf - log_r - log_pb
            loss_mb = tb_loss(resid, self.loss_kind, self.huber_delta).mean() * (len(mb) / n)
            if self.backward == "maxlikelihood":
                mle = -log_pb_t.mean()
                loss_mb = loss_mb + self.pb_mle_mult * mle * (len(mb) / n)
                mle_all.append(float(mle.detach()))
            if geo is not None and geo[1] > 0:
                # mean over the states that had a preference, weighted like the TB term
                loss_mb = loss_mb + self.geo_weight * (geo[0] / geo[1]) * (len(mb) / n)
                geo_tot = [geo_tot[0] + float(geo[0].detach()), geo_tot[1] + geo[1],
                           geo_tot[2] + geo[2], geo_tot[3] + geo[3], geo_tot[4] + geo[4]]
            loss_mb.backward()

            tot_loss += float(loss_mb.detach())
            pf_all.append(log_pf.detach())
            pb_all.append(log_pb)
            resid_all.append(resid.detach())

        log_pf_d = torch.cat(pf_all) if pf_all else torch.zeros(0)
        with torch.no_grad():
            pd0, pdm0 = batch_pds(s0s)
            logZ_all = self.model.logZ(pd0.to(dev), pdm0.to(dev))
        log_pb_d = torch.cat(pb_all) if pb_all else torch.zeros(0)
        info = {
            "loss": tot_loss,
            "logZ": float(logZ_all.mean()),
            "log_pf": float(log_pf_d.mean()) if len(log_pf_d) else 0.0,
            "log_pb": float(log_pb_d.mean()) if len(log_pb_d) else 0.0,
            "pb_mle": float(np.mean(mle_all)) if mle_all else 0.0,
            "log_r": float(np.mean([t.log_reward for t in trajs])),
            "completion_rate": float(np.mean([t.completed for t in trajs])),
            "compliant_rate": float(np.mean([self.is_compliant(t) for t in trajs])),
            "mean_steps": float(np.mean([t.n_steps for t in trajs])),
        }
        if geo_info is not None:
            info["geo_loss"] = geo_tot[0] / max(1, geo_tot[1])
            info["geo_cost"] = geo_info["geo_cost"]                # distance of the generated graphs
            info["geo_spread"] = geo_info["geo_spread"]            # spread between a target's rollouts
            for t in trajs:
                t.geo_adv = None
        elif self.geo_weight > 0 and geo_tot[4] > 0:
            info["geo_loss"] = geo_tot[0] / max(1, geo_tot[1])     # expected standardised cost
            info["geo_cost"] = geo_tot[2] / geo_tot[4]             # expected distance after a choice
            info["geo_best"] = geo_tot[3] / geo_tot[4]             # distance of the best candidate
            info["geo_states"] = geo_tot[1] / geo_tot[4]           # share of states with a preference
        done = [t for t in trajs if t.completed]
        if done:
            info["log_r_completed"] = float(np.mean([t.log_reward for t in done]))
        return tot_loss, info
