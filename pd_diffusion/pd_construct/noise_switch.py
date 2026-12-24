"""Edge-switching noise with the edge count preserved.

ConStruct's edge-absorbing process deletes each edge independently with probability beta_t per
step. Here a "fired" edge is MOVED instead of deleted: it is removed and a uniformly random
non-edge takes its place, so every z_t has exactly the m edges of z_0 and the limit law is the
uniform graph with m edges.

Per-pair chain used for the reverse posterior (independence approximation): ConStruct's
marginal-transition form with a per-graph edge marginal pi = (1 - p, p), p = m / M, M = n(n-1)/2:
    Q_t      = (1 - beta'_t) I + beta'_t 1 pi^T          (present->absent beta'_t (1-p), absent->present beta'_t p)
    Q_bar_t  = alpha'_t I + (1 - alpha'_t) 1 pi^T
FORWARD's exact per-pair marginal has this same form and the same pi (the count is preserved, so the
marginal edge density is p at every t), with the effective survival
    alpha'_t = alpha_bar_t (1 - p) / (1 - alpha_bar_t p)      (mean field; exact to < 0.002 for p <= 0.3)
because a dropped edge can be re-added (the insertion pool includes the just-dropped pairs). The
matrices use alpha'_t and beta'_t = 1 - alpha'_t / alpha'_{t-1}, so the posterior sees z_t as noised
exactly as FORWARD noised it; alpha'_0 = 1 and alpha'_T ~ 0 as before. The count projection after
each reverse step restores exactly m edges.

Pure torch; the ConStruct NoiseModel adapter lives in model.py.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch


def cosine_beta_schedule_discrete(timesteps: int, nu: float = 1.0, s: float = 0.008) -> np.ndarray:
    """ConStruct's per-component cosine schedule (diffusion_utils.cosine_beta_schedule_discrete),
    for one component; index t = 0..T. Copied so this module stays importable without ConStruct."""
    steps = timesteps + 2
    x = np.linspace(0, steps, steps)
    alphas_cumprod = np.cos(0.5 * np.pi * (((x / steps) ** nu) + s) / (1 + s)) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    alphas = alphas_cumprod[1:] / alphas_cumprod[:-1]
    betas = 1 - alphas
    return np.clip(betas, 0, 0.999).squeeze()


def valid_pair_mask(node_mask: torch.Tensor) -> torch.Tensor:
    """(bs, n, n) bool: upper-triangle pairs of existing nodes (each pair counted once)."""
    bs, n = node_mask.shape
    triu = torch.triu(torch.ones(n, n, dtype=torch.bool, device=node_mask.device), diagonal=1)
    return triu.unsqueeze(0) & node_mask.unsqueeze(1) & node_mask.unsqueeze(2)


def symmetrize(E_triu: torch.Tensor) -> torch.Tensor:
    return E_triu + E_triu.transpose(1, 2)


def num_pairs(node_mask: torch.Tensor) -> torch.Tensor:
    n = node_mask.sum(1)
    return n * (n - 1) // 2


def _gumbel(shape, device, generator=None):
    u = torch.rand(shape, device=device, generator=generator).clamp_min(1e-12)
    return -torch.log(-torch.log(u))


def _argmax_pairs(key: torch.Tensor):
    """Per graph the (u, v) of the largest key (bs, n, n) -> (u, v, value)."""
    bs, n, _ = key.shape
    flat = key.view(bs, -1)
    idx = flat.argmax(1)
    return idx // n, idx % n, flat.gather(1, idx.unsqueeze(1)).squeeze(1)



def _topk_mask(keys: torch.Tensor, k: torch.Tensor, pool: torch.Tensor) -> torch.Tensor:
    """The k largest keys per graph, restricted to pool (Gumbel top-k = sampling without
    replacement with probability proportional to exp(key - gumbel))."""
    bs, n, _ = keys.shape
    flat = keys.view(bs, -1)
    order = flat.argsort(dim=1, descending=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(n * n, device=keys.device).unsqueeze(0).expand(bs, -1))
    return (rank < k.view(bs, 1)).view(bs, n, n) & pool


def common_neighbours(keep: torch.Tensor) -> torch.Tensor:
    """(bs, n, n) number of common neighbours of each pair in the surviving graph."""
    ks = (keep | keep.transpose(1, 2)).float()
    return torch.bmm(ks, ks)


def insert_local(keep: torch.Tensor, pool: torch.Tensor, k: torch.Tensor, alpha: float,
                 generator=None) -> torch.Tensor:
    """Re-insert the k fired edges with probability proportional to (1 + CN)^alpha, where CN
    counts common neighbours in the surviving graph, so a relocated edge lands where local
    structure already is instead of uniformly at random.

    alpha = 0 is the uniform draw (the original chain). At t = T the survivors are gone, so
    CN = 0 everywhere and the draw is uniform again: the limit distribution stays G(n, m).
    """
    logw = alpha * torch.log1p(common_neighbours(keep)) if alpha else torch.zeros_like(pool, dtype=torch.float)
    keys = torch.where(pool, logw + _gumbel(logw.shape, logw.device, generator),
                       torch.full_like(logw, -float("inf")))
    return _topk_mask(keys, k, pool)

def insert_with_capacity(present: torch.Tensor, logw: torch.Tensor, need: torch.Tensor, spare: torch.Tensor,
                         generator=None):
    """Insert ``need[b]`` pairs per graph, one at a time, with probability ∝ exp(logw) among the
    pairs that are not present, have logw > -inf, and have spare capacity on both endpoints.
    When no such pair exists the pair with the most spare capacity is inserted and counted as a
    fallback. present: (bs, n, n) bool, upper triangle. Returns (present, spare, fallbacks)."""
    present = present.clone()
    spare = spare.clone()
    need = need.clone()
    bs, n, _ = present.shape
    dev = present.device
    fallbacks = torch.zeros(bs, dtype=torch.long, device=dev)
    pool = torch.isfinite(logw)
    active = need > 0
    while bool(active.any()):
        g = _gumbel((bs, n, n), dev, generator)
        cap_ok = (spare.unsqueeze(2) > 0) & (spare.unsqueeze(1) > 0)
        feas = pool & ~present & cap_ok
        key = torch.where(feas, logw + g, torch.full_like(logw, -float("inf")))
        u, v, best = _argmax_pairs(key)
        nofeas = active & ~torch.isfinite(best)
        repaired = torch.zeros_like(active)
        if bool(nofeas.any()):
            # no pair with spare capacity on both ends: the configuration-model dead end (the
            # spare vertices are adjacent, or one vertex holds all the spare). Repair by a swap --
            # replace an existing edge (x, y) by (a, x), (b, y) for spare vertices a, b -- which
            # keeps every degree within cap; only when no swap exists is a violating pair inserted
            # and counted as a fallback.
            for bi in torch.nonzero(nofeas).flatten().tolist():
                if _swap_repair(present[bi], spare[bi], pool[bi], generator):
                    need[bi] -= 1
                    nofeas[bi] = False
                    repaired[bi] = True
            if bool(nofeas.any()):
                sp = (spare.unsqueeze(2) + spare.unsqueeze(1)).float()
                key2 = torch.where(pool & ~present, sp + 0.01 * g, torch.full_like(logw, -float("inf")))
                u2, v2, best2 = _argmax_pairs(key2)
                u = torch.where(nofeas, u2, u)
                v = torch.where(nofeas, v2, v)
                best = torch.where(nofeas, best2, best)
                fallbacks += (nofeas & torch.isfinite(best2)).long()
        sel = active & torch.isfinite(best) & ~repaired
        if bool(sel.any()):
            b = torch.nonzero(sel).squeeze(1)
            present[b, u[b], v[b]] = True
            spare[b, u[b]] -= 1
            spare[b, v[b]] -= 1
            need[b] -= 1
        progressed = sel | repaired
        if not bool(progressed.any()):
            break                                           # nothing insertable at all
        active = (need > 0) & progressed
    return present, spare, fallbacks


def _swap_repair(present: torch.Tensor, spare: torch.Tensor, pool: torch.Tensor, generator=None) -> bool:
    """One graph (in place). Find spare vertices a, b (a == b allowed when spare[a] >= 2) and an
    existing edge (x, y), x, y not in {a, b}, with (a, x) and (b, y) absent and in the pool;
    replace (x, y) by (a, x), (b, y). Returns False when no such swap exists."""
    n = present.shape[0]
    sym = present | present.transpose(0, 1)
    sp = torch.nonzero(spare > 0).flatten().tolist()
    if not sp:
        return False
    allowed = pool | pool.transpose(0, 1)
    eu, ev = torch.nonzero(present, as_tuple=True)
    eu, ev = eu.tolist(), ev.tolist()
    # torch.randperm needs the generator's own device (a CUDA generator at sampling time)
    gdev = generator.device if generator is not None else "cpu"
    order = torch.randperm(len(eu), device=gdev, generator=generator).tolist()
    pairs = [(a, b) for a in sp for b in sp if a < b] + [(a, a) for a in sp if int(spare[a]) >= 2]
    porder = torch.randperm(len(pairs), device=gdev, generator=generator).tolist() if pairs else []
    for pi in porder:
        a, b = pairs[pi]
        for ei in order:
            x, y = eu[ei], ev[ei]
            if x in (a, b) or y in (a, b):
                continue
            for (p1, q1), (p2, q2) in (((a, x), (b, y)), ((a, y), (b, x))):
                if not sym[p1, q1] and not sym[p2, q2] and allowed[p1, q1] and allowed[p2, q2] and (p1, q1) != (p2, q2):
                    present[x, y] = False
                    present[min(p1, q1), max(p1, q1)] = True
                    present[min(p2, q2), max(p2, q2)] = True
                    spare[a] -= 1
                    spare[b] -= 1
                    return True
    return False


def _reachability(present: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
    """(bs, n, n) bool: u and v are in the same connected component. Boolean transitive closure by
    repeated squaring of (A + I) -- ceil(log2 n) batched matmuls, so it costs far less than a
    per-graph union-find inside the reverse loop."""
    bs, n, _ = present.shape
    A = (present | present.transpose(1, 2)).float()
    A = A + torch.eye(n, device=A.device).unsqueeze(0)
    nm = node_mask.float().unsqueeze(-1)
    A = (A * nm * nm.transpose(1, 2)).clamp(0, 1)
    for _ in range(max(1, int(np.ceil(np.log2(max(2, n)))))):
        A = torch.clamp(torch.bmm(A, A), 0, 1)
    return A > 0.5


def _bridges(adj: torch.Tensor, node_mask: torch.Tensor, intra: torch.Tensor) -> torch.Tensor:
    """(bs, n, n) bool, symmetric: the edges whose removal disconnects their endpoints.

    Exact and batched, by effective resistance: with unit conductances an edge (u, v) has
    R(u, v) = 1 iff it is a bridge, and R(u, v) <= 1 - 1/n otherwise (some other path of at most
    n - 1 edges joins u and v in parallel). R = X_uu + X_vv - 2 X_uv for X = (L + C)^-1, where L is
    the Laplacian and C the same-component indicator: block by block L_c + 11^T is positive definite
    with inverse L_c^+ + 11^T / n_c^2, and the second term cancels in R. One (bs, n, n) float64
    inverse, the same order of work as the reachability closure that `intra` came from.
    adj: symmetric bool adjacency; intra: _reachability(adj, node_mask)."""
    bs, n, _ = adj.shape
    dev = adj.device
    cdev = torch.device("cpu") if dev.type == "mps" else dev            # no float64 on MPS
    A = adj.to(cdev, torch.float64)
    nm = node_mask.bool().to(cdev)
    M = torch.diag_embed(A.sum(2)) - A + intra.to(cdev, torch.float64)
    M = M + torch.diag_embed((~nm).to(torch.float64))                   # padded vertices: identity
    X = torch.linalg.inv(M)
    dg = torch.diagonal(X, dim1=1, dim2=2)
    R = dg.unsqueeze(1) + dg.unsqueeze(2) - 2 * X
    return (adj.to(cdev) & (R > 1.0 - 0.5 / max(2, n))).to(dev)


def pd_terms(present: torch.Tensor, node_mask: torch.Tensor, f: torch.Tensor,
             m_k_target: torch.Tensor, beta1_target: torch.Tensor | None = None,
             use_cycles: bool = True, removal: bool = True, bridges: bool = True) -> SimpleNamespace:
    """The per-graph quantities the diagram mask compares with the target, computed once per graph:
    deg (bs, n); stage (bs, n, n) long, the stage max(f(u), f(v)) of every pair; used and m_k
    (bs, K + 1), edges present / asked for per stage; and, with the cycle term on, beta1 and tgt
    (bs,), intra (bs, n, n) same-component pairs, on_cycle (bs, n, n) present edges that are not
    bridges (every present edge when bridges=False; None when removal=False). beta1 is None when
    the cycle term is off."""
    bs, n, _ = present.shape
    dev = present.device
    nm = node_mask.bool()
    nmf = nm.float()
    adj = present | present.transpose(1, 2)
    Kp1 = m_k_target.shape[1]
    stage = torch.maximum(f.unsqueeze(1), f.unsqueeze(2)).clamp(0, Kp1 - 1)
    triu = torch.triu(torch.ones(n, n, dtype=torch.bool, device=dev), 1).unsqueeze(0)
    pairs = triu & nm.unsqueeze(1) & nm.unsqueeze(2)
    used = torch.zeros(bs, Kp1, device=dev)
    used.scatter_add_(1, stage.reshape(bs, -1), (present & pairs).float().reshape(bs, -1))
    t = SimpleNamespace(nmf=nmf, deg=adj.sum(2), stage=stage, used=used,
                        m_k=m_k_target.to(dev).float(), beta1=None, tgt=None, intra=None, on_cycle=None)
    if use_cycles and beta1_target is not None:
        m_now = (present & pairs).sum((1, 2))
        t.intra = _reachability(present, node_mask)
        # components = sum_v 1/|comp(v)|, ROUNDED: the float sum is not an integer in general
        # (seven times float32(1/7) is 1.0000001), and every use of beta1 is a test at equality
        ncomp = torch.round((nmf / t.intra.float().sum(2).clamp_min(1)).sum(1))
        t.beta1 = m_now.float() - nmf.sum(1) + ncomp
        t.tgt = beta1_target.to(dev).float()
        if removal:
            t.on_cycle = (adj & ~_bridges(adj, node_mask, t.intra)) if bridges else adj
    return t


def pd_move_deltas(present: torch.Tensor, node_mask: torch.Tensor, f: torch.Tensor,
                   m_k_target: torch.Tensor, beta1_target: torch.Tensor | None = None,
                   use_cycles: bool = True, removal: bool = True, bridges: bool = True):
    """(d_insert, d_remove), each (bs, n, n) float: the change in distance-to-target-PD caused by
    INSERTING each pair, and by REMOVING each pair. d_insert is meaningful on absent pairs, d_remove
    on present ones; the caller selects. d_remove is None when removal=False.

    The distance has three terms, each a genuine object of the degree-filtration diagram and each
    O(1) per pair once per-graph quantities are computed:

      degrees (the births)   sum_v |deg(v) - f(v)| / 2. Inserting (u, v) moves an endpoint's term by
                             +1 if it is already at or above its target degree, -1 if still short;
                             removing moves it by +1 if it is at or BELOW target, -1 if strictly
                             over. Per pair: (s(u) + s(v)) / 2 with the respective sign.
      per-stage edge counts  sum_k |used_k - m_k|; an edge (u, v) is born at stage max(f(u), f(v)),
                             m_k is how many the diagram asks for at stage k. Inserting: +1 if the
                             stage is full (used >= m_k), else -1. Removing: +1 if the stage is at or
                             under its count (used <= m_k), else -1.
      total cycles           |beta_1 - target|, beta_1 = m - n + c. Inserting inside a component
                             raises beta_1 by one (+1 if beta_1 >= target, else -1); inserting
                             across two components leaves it unchanged (0). Removing an edge that
                             lies on a cycle lowers beta_1 by one (+1 if beta_1 <= target, else -1);
                             removing a BRIDGE leaves it unchanged (m - 1, c + 1), so 0.

    Negative means the move takes the graph TOWARDS the target diagram. Every value is the exact
    change in the distance for that single move from the current graph (tests check this against a
    brute-force recomputation), with one option: bridges=False skips the bridge test and treats
    every present edge as lying on a cycle, which mis-scores the cycle term of a bridge's removal
    by one unit (kept as the cheaper approximation; the default is exact).

    The removal delta is NOT the negation of the insertion delta. The two are negatives of each
    other only while the quantity differs from its target: |x - target| rises by one for BOTH x + 1
    and x - 1 when x == target. Until pd_mask_rev 2 every consumer negated, so at a compliant graph
    -- every term at equality -- each removal was scored -2 or -3 ("improving") when it is +2 or +3:
    the tilt pushed correct edges out and the clamp froze none of them.
    """
    t = pd_terms(present, node_mask, f, m_k_target, beta1_target, use_cycles=use_cycles,
                 removal=removal, bridges=bridges)
    bs, n, _ = present.shape
    zero = torch.zeros((), device=present.device)
    flat = t.stage.reshape(bs, -1)

    def delta(at_or_past, stage_at_or_past, cyc_pairs, cyc_at_or_past):
        s = torch.where(at_or_past, 1.0, -1.0) * t.nmf                     # per-endpoint sign
        d = 0.5 * (s.unsqueeze(1) + s.unsqueeze(2))                        # (bs, n, n)
        d = d + torch.where(stage_at_or_past.gather(1, flat).reshape(bs, n, n), 1.0, -1.0)
        if t.beta1 is not None:
            d = d + torch.where(cyc_pairs, torch.where(cyc_at_or_past.view(bs, 1, 1), 1.0, -1.0), zero)
        return d

    cyc = t.beta1 is not None
    d_ins = delta(t.deg >= f, t.used >= t.m_k, t.intra, (t.beta1 >= t.tgt) if cyc else None)
    d_rm = None
    if removal:
        d_rm = delta(t.deg <= f, t.used <= t.m_k, t.on_cycle, (t.beta1 <= t.tgt) if cyc else None)
    return d_ins, d_rm


def pd_insert_delta(present: torch.Tensor, node_mask: torch.Tensor, f: torch.Tensor,
                    m_k_target: torch.Tensor, beta1_target: torch.Tensor | None = None,
                    use_cycles: bool = True) -> torch.Tensor:
    """(bs, n, n) float: the change in distance-to-target-PD caused by INSERTING each pair -- the
    first output of pd_move_deltas, which documents the three terms. Negative means the insertion
    moves the graph TOWARDS the target diagram.

    The change caused by REMOVING a present pair is NOT the negation of this (it is at equality
    that the two differ, i.e. exactly at a compliant graph): use pd_move_deltas(...)[1]."""
    return pd_move_deltas(present, node_mask, f, m_k_target, beta1_target, use_cycles=use_cycles,
                          removal=False)[0]


def pd_guide_posterior(post: torch.Tensor, present: torch.Tensor, node_mask: torch.Tensor,
                       t_int: torch.Tensor, T: int, pd_guide: dict) -> torch.Tensor:
    """P(pair present at s) after the diagram mask (tilt, and the hard clamp). Shared by
    SwitchChain.sample_zs and noise_typed.guide_post (DiGress's P(bond)), so the two cannot drift.

    The move a pair can make depends on its state at t: an ABSENT pair can be inserted, with change
    d_insert; a PRESENT pair can be removed, with change d_remove (pd_move_deltas; not -d_insert).
      tilt   logit P(present) -= w * d_insert on absent pairs, += w * d_remove on present pairs,
             i.e. each pair is pushed towards whichever of its two states is closer to the diagram;
             w = strength, annealed by t/T unless anneal=False.
      clamp  (hard) an absent pair whose insertion does not strictly improve cannot appear, and a
             present pair whose removal does not strictly improve cannot disappear. A compliant
             graph is therefore a fixed point: every single move from it worsens.
    """
    hard = bool(pd_guide.get("hard", False))
    w = float(pd_guide.get("strength", 2.0))
    if not (hard or w > 0):
        return post
    valid = valid_pair_mask(node_mask)
    pres = present.bool() & valid
    d_ins, d_rm = pd_move_deltas(pres, node_mask, pd_guide["f"], pd_guide["m_k"],
                                 pd_guide.get("beta1"), use_cycles=pd_guide.get("cycles", True),
                                 bridges=pd_guide.get("bridges", True))
    if w > 0:
        # annealed by t/T: a constant tilt fights the learned structure at low t, which
        # measured worse than no mask at all once the denoiser is informative
        if pd_guide.get("anneal", True):
            w = w * (t_int.float().view(-1, 1, 1) / max(1, T))
        logit = (torch.log(post.clamp(1e-6, 1 - 1e-6))
                 - torch.log1p(-post.clamp(1e-6, 1 - 1e-6)))
        pres_sym = pres | pres.transpose(1, 2)                  # keeps the tilted matrix symmetric
        post = torch.sigmoid(logit + w * torch.where(pres_sym, d_rm, -d_ins))
    if hard:
        post = torch.where(~pres & valid & (d_ins >= 0), torch.zeros_like(post), post)
        post = torch.where(pres & (d_rm >= 0), torch.ones_like(post), post)
    return post


def remove_over_capacity(present: torch.Tensor, logw_rm: torch.Tensor, cap: torch.Tensor, generator=None):
    """Remove edges, one at a time with probability ∝ exp(logw_rm), from vertices whose degree
    exceeds ``cap`` until deg <= cap everywhere. present: (bs, n, n) bool upper triangle."""
    present = present.clone()
    cap = cap.clamp_min(0)                                      # a negative cap could never be satisfied
    bs, n, _ = present.shape
    dev = present.device
    while True:
        deg = (present | present.transpose(1, 2)).sum(2)
        over = deg > cap
        if not bool(over.any()):
            return present
        g = _gumbel((bs, n, n), dev, generator)
        cand = present & (over.unsqueeze(2) | over.unsqueeze(1))
        key = torch.where(cand, logw_rm + g, torch.full_like(logw_rm, -float("inf")))
        u, v, best = _argmax_pairs(key)
        sel = torch.isfinite(best) & over.any(1)
        if not bool(sel.any()):
            return present                                      # nothing removable (cannot happen with cap >= 0)
        b = torch.nonzero(sel).squeeze(1)
        present[b, u[b], v[b]] = False


class SwitchChain:
    """The forward process, the per-pair transition matrices, and the reverse step."""

    def __init__(self, betas, locality: float = 0.0, preserve_count: bool = True):
        self.locality = float(locality)      # (1 + common neighbours)^alpha
        # preserve_count=False is DiGress's marginal transition on edges -- the SAME per-pair
        # chain Q_t = (1-b)I + b*1*pi^T, but each pair is drawn independently and the edge total is
        # left free, so the limit is a Bernoulli(p) graph rather than a uniform graph with m edges.
        # Switching is exactly this chain plus the count projection, which is the whole difference.
        self.preserve_count = bool(preserve_count)
        self.last_fallbacks = None                               # capacity projector: per-graph fallback count
        self.last_pd_fallbacks = None                            # PD mask: steps with no admissible move
        self.survival_table = None                               # measured survival per t (set_survival_table)
        betas = torch.as_tensor(np.asarray(betas), dtype=torch.float64)
        if betas.dim() != 1:
            raise ValueError("betas must be a 1-D array indexed by t = 0..T")
        self.T = int(betas.shape[0]) - 1
        betas = betas.clone()
        betas[0] = 0.0                                           # t = 0 is the clean graph: Q_bar_0 = I
        self.betas = betas
        self.alphas = 1 - torch.clamp(betas, min=0, max=0.9999)
        self.alphas_bar = torch.cumprod(self.alphas, dim=0)

    @classmethod
    def cosine(cls, T: int, nu: float = 1.0, locality: float = 0.0) -> "SwitchChain":
        return cls(cosine_beta_schedule_discrete(T, nu), locality=locality)

    # -- schedule ------------------------------------------------------------

    def beta(self, t_int: torch.Tensor) -> torch.Tensor:
        return self.betas.to(t_int.device)[t_int.long().flatten()].float()

    def alpha_bar(self, t_int: torch.Tensor) -> torch.Tensor:
        return self.alphas_bar.to(t_int.device)[t_int.long().flatten()].float()

    # -- forward (training) --------------------------------------------------

    @torch.no_grad()
    def forward_sample(self, E0: torch.Tensor, node_mask: torch.Tensor, t_int: torch.Tensor,
                       generator: torch.Generator | None = None, cap: torch.Tensor | None = None) -> torch.Tensor:
        """FORWARD(G, t) for a batch: (bs, n, n) {0,1} float with exactly the edges of E0 per graph.

        Each edge is kept with probability alpha_bar_t; the k dropped ones are replaced by k
        non-edges drawn uniformly without replacement among the pairs not present after dropping.
        cap (bs, n) target degrees: the capacity projector -- re-insertions only on pairs
        with spare capacity, so deg <= cap at every t (fallbacks counted in self.last_fallbacks)."""
        bs, n, _ = E0.shape
        dev = E0.device
        valid = valid_pair_mask(node_mask)
        present = (E0 > 0) & valid                                        # upper triangle only
        a = self.alpha_bar(t_int).to(dev).view(bs, 1, 1)
        if not self.preserve_count:
            # DiGress: x_t ~ Cat(x_0 Q_bar_t) per pair, drawn independently. P(edge | edge) =
            # a + (1-a)p and P(edge | no edge) = (1-a)p, with p the graph's own edge density, so the
            # limit is Bernoulli(p) and the edge total is free at every t. Switching is exactly this
            # chain plus the count projection, which is the whole difference between the two.
            p_e = (present.sum((1, 2)).float()
                   / valid.sum((1, 2)).clamp_min(1).float()).view(bs, 1, 1)
            prob = torch.where(present, a + (1 - a) * p_e, (1 - a) * p_e)
            u = torch.rand(bs, n, n, device=dev, generator=generator)
            return symmetrize(((u < prob) & valid).float())
        u = torch.rand(bs, n, n, device=dev, generator=generator)
        keep = present & (u < a)
        k = (present.sum((1, 2)) - keep.sum((1, 2)))                      # dropped per graph
        pool = valid & ~keep                                             # candidates for insertion
        if cap is not None:
            spare = cap.to(dev) - (keep | keep.transpose(1, 2)).sum(2)
            logw = torch.where(pool, torch.zeros(bs, n, n, device=dev), torch.full((bs, n, n), -float("inf"), device=dev))
            ins, _, fb = insert_with_capacity(keep, logw, k, spare, generator)
            self.last_fallbacks = fb
            return symmetrize(ins.float())
        # Gumbel top-k without replacement among the pool; with locality > 0 the weights are
        # (1 + common neighbours in the surviving graph)^locality instead of uniform
        add = insert_local(keep, pool, k, self.locality, generator)
        Et = (keep | add).float()
        return symmetrize(Et)

    @torch.no_grad()
    def sample_limit(self, node_mask: torch.Tensor, m: torch.Tensor,
                     generator: torch.Generator | None = None, cap: torch.Tensor | None = None) -> torch.Tensor:
        """z_T: a uniform graph with exactly m edges per graph, (bs, n, n) float. With cap:
        a graph with m edges and deg <= cap built by sequential capacity-aware insertion -- supported
        on that set, not uniform over it (M3 review); the first reverse step re-randomises it anyway."""
        bs, n = node_mask.shape
        dev = node_mask.device
        valid = valid_pair_mask(node_mask)
        if not self.preserve_count:
            p_e = (m.to(dev).float() / valid.sum((1, 2)).clamp_min(1).float()).view(bs, 1, 1)
            u = torch.rand(bs, n, n, device=dev, generator=generator)
            return symmetrize(((u < p_e) & valid).float())
        if cap is not None:
            logw = torch.where(valid, torch.zeros(bs, n, n, device=dev), torch.full((bs, n, n), -float("inf"), device=dev))
            ins, _, fb = insert_with_capacity(torch.zeros_like(valid), logw, m.to(dev), cap.to(dev), generator)
            self.last_fallbacks = fb
            return symmetrize(ins.float())
        keys = torch.rand(bs, n, n, device=dev, generator=generator)
        keys = torch.where(valid, keys, torch.full_like(keys, -1.0))
        flat = keys.view(bs, -1)
        order = flat.argsort(dim=1, descending=True)
        rank = torch.empty_like(order)
        rank.scatter_(1, order, torch.arange(n * n, device=dev).unsqueeze(0).expand(bs, -1))
        E = (rank < m.view(bs, 1).to(dev)).view(bs, n, n) & valid
        return symmetrize(E.float())

    # -- per-pair matrices ---------------------------------------------------

    def set_survival_table(self, table):
        """Per-dataset measured survival of the clean graph's edges under forward_sample, indexed by
        t = 0..T (M3 review: with the capacity projector the closed form below understates survival).
        None restores the closed form."""
        self.survival_table = None if table is None else torch.as_tensor(np.asarray(table, dtype=np.float64))

    @torch.no_grad()
    def measure_survival(self, E0: torch.Tensor, node_mask: torch.Tensor, cap: torch.Tensor | None,
                         every: int = 10, generator=None) -> np.ndarray:
        """Survival table from one batch of training graphs: the share of E0's edges present in
        forward_sample(E0, t) for t on a grid, linearly interpolated in between; table[0] = 1."""
        bs = E0.shape[0]
        valid = valid_pair_mask(node_mask)
        present = (E0 > 0) & valid
        ts = sorted(set(list(range(0, self.T + 1, every)) + [1, self.T]))
        vals = {0: 1.0}
        for t in ts:
            if t == 0:
                continue
            Et = self.forward_sample(E0, node_mask, torch.full((bs, 1), t, dtype=torch.long, device=E0.device),
                                     generator=generator, cap=cap)
            vals[t] = float(((Et > 0) & present).sum().item() / max(1, present.sum().item()))
        xs = np.array(sorted(vals)); ys = np.array([vals[x] for x in xs])
        table = np.interp(np.arange(self.T + 1), xs, ys)
        table = np.minimum.accumulate(table)                      # survival cannot rise with t: smooth the MC noise
        return np.clip(table, 1e-6, 1.0)

    def alpha_eff(self, t_int: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """FORWARD's effective survival, (bs,): the measured table when one is set (see
        set_survival_table), else the closed form alpha'_t = alpha_bar_t (1 - p) / (1 - alpha_bar_t p)
        of the unprojected process. In the table case the chain's survival of an original edge is
        a'_t + (1 - a'_t) p, so a'_t = (table_t - p) / (1 - p), clipped to [1e-6, 1].

        preserve_count=False (untyped digress): the bare alpha_bar_t. That forward draws every pair
        independently from Q_bar_t = alpha_bar_t I + (1 - alpha_bar_t) 1 pi^T, with no re-insertion
        of dropped edges, so neither the switching correction nor a survival table (both describe
        the count-preserving forward) applies. Until sample.py's "digress_posterior_rev" 2 the
        switching survival was used here too, and the reverse posterior assumed more noise than the
        forward had applied (comm20, t = 250: P(edge kept) 0.650 in the forward, 0.587 assumed).
        Training never reads this function, so checkpoints are unaffected; samples are not."""
        a = self.alpha_bar(t_int).to(p.device)
        if not self.preserve_count:
            return a
        if getattr(self, "survival_table", None) is not None:
            tab = self.survival_table.to(p.device)[t_int.long().flatten()].float()
            return ((tab - p) / (1 - p)).clamp(1e-6, 1.0)
        return a * (1 - p) / (1 - a * p)

    def pair_matrices(self, t_int: torch.Tensor, p: torch.Tensor):
        """(Q_t, Q_bar_t): (bs, 2, 2) each, class 0 = absent, 1 = present, row = from, col = to.
        Built from alpha'_t so that Q_bar_{t-1} Q_t = Q_bar_t holds exactly."""
        bs = p.shape[0]
        dev = p.device
        pi = torch.stack([1 - p, p], dim=1).float()                      # (bs, 2)
        one_pi = pi.unsqueeze(1).expand(bs, 2, 2)                        # rows all equal pi
        eye = torch.eye(2, device=dev).unsqueeze(0)
        t = t_int.long().flatten().to(p.device)
        a = self.alpha_eff(t, p)
        a_prev = self.alpha_eff((t - 1).clamp_min(0), p)
        b = torch.where(t > 0, 1 - a / a_prev.clamp_min(1e-12), torch.zeros_like(a)).clamp(0, 1)
        Qt = (1 - b.view(bs, 1, 1)) * eye + b.view(bs, 1, 1) * one_pi
        Qtb = a.view(bs, 1, 1) * eye + (1 - a.view(bs, 1, 1)) * one_pi
        return Qt, Qtb

    def posterior_present(self, E_t: torch.Tensor, pred_present: torch.Tensor, t_int: torch.Tensor,
                          s_int: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """P(pair present at s | pair at t, model's p(present at 0)), (bs, n, n).

        DiGress: q(x_s | x_t, x_0) ∝ Q_t[x_s, x_t] · Q_bar_s[x_0, x_s]; x_0 marginalised with the
        prediction. With Q_bar_t[x_0, x_t] in the denominator the x_0-weights are the posterior
        over x_0 given x_t and the prediction, as in compute_batched_over0_posterior_distribution."""
        Qt, _ = self.pair_matrices(t_int, p)
        _, Qsb = self.pair_matrices(s_int, p)
        _, Qtb = self.pair_matrices(t_int, p)
        xt = (E_t > 0).long()                                            # (bs, n, n)
        bs = xt.shape[0]
        # gather per pair: Qt[:, x_s, x_t] for x_s in {0,1}
        Qt_cols = Qt.permute(0, 2, 1)                                     # [bs, x_t, x_s]
        left = Qt_cols[torch.arange(bs, device=xt.device).view(bs, 1, 1), xt]     # (bs, n, n, 2) over x_s
        w = torch.stack([1 - pred_present, pred_present], dim=-1)        # weights over x_0, (bs, n, n, 2)
        # numerator[x_0, x_s] = left[x_s] * Qsb[x_0, x_s]; denominator[x_0] = Qtb[x_0, x_t]
        num = left.unsqueeze(-2) * Qsb.view(bs, 1, 1, 2, 2)              # (bs, n, n, x0, xs)
        den = Qtb.view(bs, 1, 1, 2, 2).expand(bs, *xt.shape[1:], 2, 2)
        den = torch.gather(den, -1, xt.unsqueeze(-1).unsqueeze(-1).expand(bs, *xt.shape[1:], 2, 1))  # (bs,n,n,x0,1)
        den = torch.where(den == 0, torch.full_like(den, 1e-6), den)
        post = (w.unsqueeze(-1) * num / den).sum(-2)                      # (bs, n, n, x_s)
        post = post / post.sum(-1, keepdim=True).clamp_min(1e-12)
        return post[..., 1]

    # -- reverse (sampling) --------------------------------------------------

    @torch.no_grad()
    def project_count(self, E: torch.Tensor, prob_present: torch.Tensor, m: torch.Tensor,
                      node_mask: torch.Tensor, generator: torch.Generator | None = None,
                      eps: float = 1e-3, cap: torch.Tensor | None = None,
                      pd_guide: dict | None = None) -> torch.Tensor:
        """Return E with exactly m edges per graph: excess edges are removed with probability
        ∝ (1 - prob_present) + eps, missing ones added among non-edges with probability
        ∝ prob_present + eps (without replacement, via Gumbel keys).
        cap (bs, n), the capacity projector: first edges on over-capacity vertices are
        removed (same removal weights) until deg <= cap, then the count is fixed, insertions
        only on pairs with spare capacity."""
        bs, n, _ = E.shape
        dev = E.device
        valid = valid_pair_mask(node_mask)
        present = (E > 0) & valid
        m = m.to(dev)
        if cap is not None:
            cap = cap.to(dev)
            logw_rm = torch.log((1 - prob_present).clamp_min(0) + eps)
            present = remove_over_capacity(present, logw_rm, cap, generator)
            c = present.sum((1, 2))
            g = _gumbel((bs, n, n), dev, generator)
            key_rm = torch.where(present, logw_rm + g, torch.full_like(logw_rm, -float("inf")))
            flat = key_rm.view(bs, -1)
            order = flat.argsort(dim=1, descending=True)
            rank = torch.empty_like(order)
            rank.scatter_(1, order, torch.arange(n * n, device=dev).unsqueeze(0).expand(bs, -1))
            remove = (rank < (c - m).clamp_min(0).view(bs, 1)).view(bs, n, n) & torch.isfinite(key_rm)
            present = present & ~remove
            spare = cap - (present | present.transpose(1, 2)).sum(2)
            logw_add = torch.where(valid, torch.log(prob_present.clamp_min(0) + eps), torch.full_like(prob_present, -float("inf")))
            present, _, fb = insert_with_capacity(present, logw_add, (m - present.sum((1, 2))).clamp_min(0), spare, generator)
            self.last_fallbacks = fb
            return symmetrize(present.float())
        c = present.sum((1, 2))
        g = -torch.log(-torch.log(torch.rand(bs, n, n, device=dev, generator=generator).clamp_min(1e-12)))
        # removal keys: high where the model believes the edge is absent
        key_rm = torch.log((1 - prob_present).clamp_min(0) + eps) + g
        key_rm = torch.where(present, key_rm, torch.full_like(key_rm, -float("inf")))
        key_add = torch.log(prob_present.clamp_min(0) + eps) + g
        key_add = torch.where(valid & ~present, key_add, torch.full_like(key_add, -float("inf")))
        if pd_guide is not None:
            # Prefer moves that take the graph TOWARDS the target diagram. Three tiers --
            # strictly improving, neutral, worsening -- separated by a constant far larger than any
            # Gumbel key, so the top-k is lexicographic: it exhausts the improving moves before it
            # touches a neutral one, and the worsening ones only if nothing else is left. That is a
            # hard mask wherever the better tier can supply the whole quota, and it can never dead-
            # end, which a strict mask would on a graph sitting at a local optimum.
            # A plain delta <= 0 cut is NOT used: it admitted 10 of 11 candidates on the 6-node
            # check in tests, because neutral moves are common; the tiers keep those out.
            BIG = 1e6
            # The removal tiers use the removal's own change (pd_move_deltas), not -delta: the two
            # differ at equality, where negation ranked a correct edge's removal as "improving".
            delta, delta_rm = pd_move_deltas(present, node_mask, pd_guide["f"], pd_guide["m_k"],
                                             pd_guide.get("beta1"),
                                             use_cycles=pd_guide.get("cycles", True),
                                             bridges=pd_guide.get("bridges", True))
            tier_add = (delta >= 0).float() + (delta > 0).float()          # 0 better, 1, 2 worse
            tier_rm = (delta_rm >= 0).float() + (delta_rm > 0).float()
            key_add = key_add - BIG * tier_add
            key_rm = key_rm - BIG * tier_rm
            # how often the quota had to reach past the improving tier, for reporting
            need_add = (m - c).clamp_min(0)
            improving = ((delta < 0) & valid & ~present).sum((1, 2))
            self.last_pd_fallbacks = ((improving < need_add) & (need_add > 0)).long()

        def topk_mask(keys, k):
            flat = keys.view(bs, -1)
            order = flat.argsort(dim=1, descending=True)
            rank = torch.empty_like(order)
            rank.scatter_(1, order, torch.arange(n * n, device=dev).unsqueeze(0).expand(bs, -1))
            return (rank < k.view(bs, 1)).view(bs, n, n) & torch.isfinite(keys)

        remove = topk_mask(key_rm, (c - m).clamp_min(0))
        add = topk_mask(key_add, (m - c).clamp_min(0))
        out = (present & ~remove) | add
        return symmetrize(out.float())

    @torch.no_grad()
    def sample_zs(self, E_t: torch.Tensor, pred_present: torch.Tensor, t_int: torch.Tensor,
                  s_int: torch.Tensor, m: torch.Tensor, node_mask: torch.Tensor,
                  generator: torch.Generator | None = None, cap: torch.Tensor | None = None,
                  pd_guide: dict | None = None) -> torch.Tensor:
        """One reverse step z_t -> z_s: per-pair Bernoulli(posterior) then count projection
        (with the capacity projector when cap is given; the posterior itself is the unprojected
        chain's -- the projection is where the invariant is enforced)."""
        M = num_pairs(node_mask).to(E_t.device)
        m = m.to(E_t.device)
        assert bool((m <= M).all()), "a target PD asks for more edges than the graph has pairs"
        p = (m.float() / M.clamp_min(1).float()).clamp(1e-6, 1 - 1e-6)
        post = self.posterior_present(E_t, pred_present, t_int, s_int, p)
        valid = valid_pair_mask(node_mask)
        if pd_guide is not None and (pd_guide.get("hard", False)
                                     or pd_guide.get("strength", 2.0) > 0):
            # Steer the reverse step by the target diagram (pd_guide_posterior). An
            # absent pair's move is insertion, a present pair's is removal, each scored by its own
            # change in distance-to-target. Two mechanisms that compose: the tilt makes improving
            # moves likely, the clamp makes non-improving ones impossible. Neither needs a
            # construction prefix, which is why this works on a switched graph where the legal-move
            # mask has no referent. Being locally closer is not the same as keeping the target
            # reachable, which only prefix legality gives.
            # History: until pd_mask_rev 2 a removal was scored as the NEGATED insertion change,
            # which is wrong at equality; the comm20 numbers once quoted here (degree error 8.83
            # none / 8.67 tilt / 5.46 clamp / 4.08 clamp + tilt, from the random start) were
            # measured with that defect and are not this code's.
            # CAUTION on the clamp (hard), measured with a STAND-IN denoiser (pred = 0.98
            # on the target's edges), not a trained model: with the removal delta correct the clamp
            # admits strictly improving single moves only, so from the random z_T the chain makes a
            # greedy descent of the three-term distance and stops at its first single-move local
            # optimum within the first few reverse steps (it moved in 2-8 % of the steps), before
            # the denoiser matters. A switch is a removal PLUS an insertion, and its first half is
            # a worsening single move whenever the stage is exactly full. Final-graph compliance,
            # no guide / tilt only / tilt + clamp: comm20 0.50 / 0.63 / 0.02, QM9 0.90 / 0.93 /
            # 0.12, Enzymes 0.23 / 0.32 / 0.00. The tilt alone was never worse than no guide.
            post = pd_guide_posterior(post, E_t > 0, node_mask, t_int, self.T, pd_guide)
        u = torch.rand_like(post)
        if generator is not None:
            u = torch.rand(post.shape, device=post.device, generator=generator)
        E_s = ((u < post) & valid).float()
        E_s = symmetrize(E_s)
        if not self.preserve_count:
            return E_s                      # DiGress leaves the edge total free
        return self.project_count(E_s, post, m, node_mask, generator=generator, cap=cap,
                                  pd_guide=pd_guide)
