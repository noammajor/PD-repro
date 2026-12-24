"""A geometric signal for every choice, from the source graph's filtration subgraphs.

Trajectory balance tells the policy how good a graph was only once it is finished.
This module scores each CHOICE instead.  At a state with j edges placed, every
candidate next edge gives a partial graph with j + 1 edges; that graph is compared
with the source graph's own subgraphs after j + 1 edges (``topo_gfn.substates``, one
per saved walk), and the policy is pushed toward the candidates that land closest.

Distance.  Pair features of a partial graph A, the same ones the policy's cycle head
can read (``TopoGFN.pair_feats``), plus the adjacency itself:

    A                   which pairs are joined
    A * log1p(A^2)      how many common neighbours each EDGE has   (triangles)
    log1p(A^2)          common neighbours of every pair
    A^2 > 0, A^3 > 0    pairs two / three steps apart

A generated graph and its reference share the schedule's node numbering, but nodes of
equal degree are interchangeable, so entries cannot be compared one to one.  Each
feature is therefore summed over the pairs of every (degree class, degree class)
block: a (C, C, 5) descriptor that is exactly invariant to the permutations the
numbering leaves free, and needs no node matching.  The distance is the L1 gap between
descriptors, relative to the reference's size, averaged over the five features.

Gradient.  A sampled choice carries no gradient, so the distance reaches the policy
through its log-probabilities, in one of two ways.

  "chosen" (default)  Only the graph that WAS generated is compared.  After each placed
      edge its distance d_j to the reference at step j is measured; a target's rollouts
      in the batch are then compared with each other, step by step:

          loss = sum_j  (d_j - mean over that target's rollouts at step j) / std
                        * log P_F(a_j | s_j)

      so a choice that ended closer than its peers is made more likely, one that ended
      farther less likely.

  "candidates"  At each state several legal next edges are scored and the loss is the
      expected standardised distance under the policy's probabilities over them.

Distances are computed without gradient; the gradient is through P_F only, and it is
accumulated over the whole trajectory and applied in the same backward pass as
trajectory balance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
import torch

NUM_CHANNELS = 5


def pair_descriptor(A: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    """(..., C, C, NUM_CHANNELS) class-block sums of the pair features of A.

    A: (..., N, N) 0/1 symmetric float.  M: (..., N, C) one-hot degree class per node,
    broadcastable against A's leading dims (all-zero rows for padding nodes).
    """
    N = A.shape[-1]
    off = 1.0 - torch.eye(N, device=A.device, dtype=A.dtype)
    A2 = A @ A
    A3 = A2 @ A
    l2 = torch.log1p(A2) * off
    chans = [A, A * l2, l2, (A2 > 0).to(A.dtype) * off, (A3 > 0).to(A.dtype) * off]
    Mt = M.transpose(-1, -2)
    return torch.stack([Mt @ F @ M for F in chans], dim=-1)


@dataclass
class GeoRef:
    """One training graph's reference descriptors."""
    cls: np.ndarray            # (n,) degree-class index of each node
    n_cls: int
    desc: torch.Tensor         # (P, E + 1, C, C, NUM_CHANNELS), cpu


def build_refs(data_root: str, dataset: str, split: str, targets, device: str = "cpu",
               chunk: int = 2048) -> List[GeoRef]:
    """Descriptors of every saved subgraph, aligned with ``targets`` (load_targets order)."""
    from topo_gfn.substates import load_substates   # imports gfn, which imports this module
    d = load_substates(data_root, dataset, split)
    if len(d["graphs"]) != len(targets):
        raise ValueError(f"{len(d['graphs'])} graphs in the substates file, {len(targets)} "
                         "targets -- regenerate it (and do not filter with --max-nodes)")
    refs = []
    for g, (sched, _) in zip(d["graphs"], targets):
        nt = np.asarray(sched.node_time)
        if not np.array_equal(nt, g["node_time"]):
            raise ValueError(f"substates graph {g['index']} does not match its target")
        _, cls = np.unique(nt, return_inverse=True)
        C, n = int(cls.max()) + 1, g["n"]
        P, E = len(g["paths"]), len(g["paths"][0]["edges"])
        rank = torch.zeros(P, n, n, dtype=torch.int32)        # placement rank, 0 = no edge
        for p, path in enumerate(g["paths"]):
            e = torch.from_numpy(path["edges"][:, :2].astype(np.int64))
            r = torch.arange(1, E + 1, dtype=torch.int32)
            rank[p, e[:, 0], e[:, 1]] = r
            rank[p, e[:, 1], e[:, 0]] = r
        steps = torch.arange(E + 1, dtype=torch.int32)
        A = ((rank[:, None] > 0) & (rank[:, None] <= steps[None, :, None, None]))
        A = A.reshape(P * (E + 1), n, n).float()
        M = torch.zeros(1, n, C)
        M[0, torch.arange(n), torch.from_numpy(cls)] = 1.0
        M = M.to(device)
        out = [pair_descriptor(A[i:i + chunk].to(device), M).cpu()
               for i in range(0, len(A), chunk)]
        refs.append(GeoRef(cls=cls, n_cls=C,
                           desc=torch.cat(out).reshape(P, E + 1, C, C, NUM_CHANNELS)))
    return refs


def descriptor_cost(D: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Relative L1 gap per feature, averaged: D (..., C, C, F) against ref (..., C, C, F)."""
    diff = (D - ref).abs().sum((-3, -2))
    scale = ref.abs().sum((-3, -2)) + 1.0
    return (diff / scale).mean(-1)


def geo_loss(cat, adj: torch.Tensor, states, actions, envs, n_cand: int = 16,
             ref_mode: str = "nearest", walks=None, temp: float = 2.0):
    """Expected standardised distance after the next choice, summed over a batch of states.

    ``cat`` is the batch's TopoActionCategorical (carries the gradient), ``adj`` its
    (B, N, N) padded adjacencies.  A state takes part if its action places an edge and
    its env carries a reference (``env.geo``; the caller passes None as the env of a
    trajectory that should not take part).  Candidates are the legal pairs of the
    action's type; when there are more than ``n_cand`` they are drawn without replacement
    from the policy's distribution flattened by ``temp``, so likely choices are scored
    and unlikely ones still get looked at.

    Returns (loss, n_used, expected_cost_sum, best_cost_sum, n_states).
    """
    dev = adj.device
    rows = [i for i, (a, e) in enumerate(zip(actions, envs))
            if a is not None and a.action_type in (cat.i_merge, cat.i_cycle)
            and getattr(e, "geo", None) is not None]
    zero = adj.new_zeros(())
    if not rows:
        return zero, 0, 0.0, 0.0, 0
    R, N = len(rows), adj.shape[1]
    r = torch.tensor(rows, device=dev)
    is_m = torch.tensor([actions[i].action_type == cat.i_merge for i in rows], device=dev)
    # select the head BEFORE the softmax: the other head's row may be fully masked
    logits = torch.where(is_m[:, None, None], cat.merge_logits[r], cat.cycle_logits[r])
    logits = logits.reshape(R, -1)
    logp = torch.log_softmax(logits, dim=-1)
    legal = torch.isfinite(logits)

    K = min(n_cand, N * N) if n_cand > 0 else int(legal.sum(1).max())
    with torch.no_grad():
        u01 = torch.rand_like(logits).clamp_(min=1e-20, max=1.0 - 1e-7)
        key = (logp / temp - torch.log(-torch.log(u01))).masked_fill(~legal, -torch.inf)
        top = key.topk(K, dim=1).indices                           # (R, K)
        ok = legal.gather(1, top)
        u, v = top // N, top % N
        A = adj[r][:, None].expand(R, K, N, N).clone()
        bi = torch.arange(R, device=dev)[:, None].expand(R, K)
        ki = torch.arange(K, device=dev)[None].expand(R, K)
        A[bi, ki, u, v] = 1.0
        A[bi, ki, v, u] = 1.0

        geos = [envs[i].geo for i in rows]
        C = max(g.n_cls for g in geos)
        P = geos[0].desc.shape[0]
        M = torch.zeros(R, N, C)
        ref = torch.zeros(R, P, C, C, NUM_CHANNELS)
        for b, (i, g) in enumerate(zip(rows, geos)):
            M[b, torch.arange(len(g.cls)), torch.from_numpy(g.cls)] = 1.0
            ref[b, :, :g.n_cls, :g.n_cls] = g.desc[:, states[i].edges_placed + 1]
        D = pair_descriptor(A, M.to(dev)[:, None])                 # (R, K, C, C, F)
        cost = descriptor_cost(D[:, :, None], ref.to(dev)[:, None])  # (R, K, P)
        if ref_mode == "nearest":
            cost = cost.min(-1).values
        else:                                                      # one walk per trajectory
            w = torch.tensor([walks[i] for i in rows], device=dev)
            cost = cost.gather(2, w[:, None, None].expand(R, K, 1)).squeeze(-1)

        cnt = ok.sum(1).clamp(min=1)
        cz = cost.masked_fill(~ok, 0.0)
        mean = cz.sum(1) / cnt
        std = (((cost - mean[:, None]) ** 2).masked_fill(~ok, 0.0).sum(1) / cnt).sqrt()
        use = (ok.sum(1) >= 2) & (std > 1e-8)
        adv = ((cost - mean[:, None]) / (std[:, None] + 1e-8)).masked_fill(~ok, 0.0)

    p = torch.softmax(logp.gather(1, top).masked_fill(~ok, -torch.inf), dim=1)
    loss = ((p * adv).sum(1) * use).sum()
    exp_cost = float((p.detach() * cz).sum(1).sum())
    best = float(cost.masked_fill(~ok, torch.inf).min(1).values.sum())
    return loss, int(use.sum()), exp_cost, best, R


@torch.no_grad()
def trajectory_costs(traj, ref_mode: str = "nearest", walk: int = 0, device: str = "cpu"):
    """(n_steps,) distance of the generated graph after each placed edge from the source
    graph's subgraph after the same number of edges; None without a reference."""
    g = getattr(traj.env, "geo", None)
    T = traj.n_steps
    if g is None or T == 0:
        return None
    post = (list(traj.states) + [traj.terminal])[1:T + 1]      # the states AFTER each edge
    A = torch.from_numpy(np.stack([s.adj for s in post])).float().to(device)
    n = A.shape[-1]
    M = torch.zeros(1, n, g.n_cls)
    M[0, torch.arange(n), torch.from_numpy(g.cls)] = 1.0
    D = pair_descriptor(A, M.to(device))                       # (T, C, C, F)
    cost = descriptor_cost(D[None], g.desc[:, 1:T + 1].to(device))   # (P, T)
    cost = cost.min(0).values if ref_mode == "nearest" else cost[walk]
    return cost.cpu().numpy()


def geo_advantages(trajs, ref_mode: str = "nearest", dead_ends: bool = True,
                   device: str = "cpu"):
    """Per trajectory, how much farther from the reference each of its choices ended
    than the same step of the batch's other trajectories for the same target.

    Returns (adv, info): adv[i] is an (n_steps,) array (None when trajectory i takes no
    part), standardised by the batch's pooled spread; a step that only one trajectory
    of its target reached has no peer and gets 0.
    """
    costs = []
    for t in trajs:
        use = (t.completed or dead_ends) and getattr(t.env, "geo", None) is not None
        walk = int(torch.randint(t.env.geo.desc.shape[0], (1,))) if use and ref_mode == "random" else 0
        costs.append(trajectory_costs(t, ref_mode, walk, device) if use else None)
    groups: dict = {}
    for i, (t, c) in enumerate(zip(trajs, costs)):
        if c is not None:
            groups.setdefault(id(t.env), []).append(i)
    adv = [None] * len(trajs)
    for members in groups.values():
        L = max(len(costs[i]) for i in members)
        C = np.full((len(members), L), np.nan)
        for r, i in enumerate(members):
            C[r, :len(costs[i])] = costs[i]
        cnt = (~np.isnan(C)).sum(0)
        mean = np.nansum(C, 0) / np.maximum(cnt, 1)
        a = np.where(cnt[None] >= 2, C - mean[None], 0.0)
        for r, i in enumerate(members):
            adv[i] = np.nan_to_num(a[r, :len(costs[i])])
    pooled = np.concatenate([a[a != 0] for a in adv if a is not None] or [np.zeros(1)])
    std = float(pooled.std()) if len(pooled) > 1 else 0.0
    adv = [None if a is None else a / (std + 1e-8) if std > 1e-8 else a * 0.0 for a in adv]
    scored = [c for c in costs if c is not None]
    info = {"geo_cost": float(np.concatenate(scored).mean()) if scored else float("nan"),
            "geo_spread": std,
            "geo_states": int(sum(int((a != 0).sum()) for a in adv if a is not None))}
    return adv, info
