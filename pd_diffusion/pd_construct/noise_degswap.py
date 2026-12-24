"""Degree-preserving edge-swap noise (noise = degswap).

Forward process: a continuous-time Markov chain on the simple graphs with the clean graph's
degree sequence. Its one move is a swap attempt: two distinct present edges (a, b), (c, d) drawn
uniformly, one of the two rewirings (a, d) + (c, b) or (a, c) + (b, d) drawn uniformly, rejected
(graph unchanged) if it would make a self-loop or a duplicate edge. Every vertex keeps its degree.
The proposal is symmetric, so the stationary law is uniform over those graphs, and the chain
reaches every one of them (Taylor 1981).

Clock: attempts arrive as a Poisson process with cumulative intensity Lambda_b(t) = m_b * lam(t),
lam(t) = min(-ln alpha_bar_t, LOG_CAP) / (2 * acc). An accepted swap displaces 2 of the m edges,
so an original edge survives to t with probability ~ alpha_bar_t (acc = acceptance rate, measured
on the training graphs by train.py). Every step applies the same kernel, so the marginal
q(z_t | x0) is exactly "Poisson(Lambda_b(t)) attempts applied to x0" and is sampled in one shot.

Reverse step, x0-parameterised like the other arms (the denoiser predicts clean-edge logits l):
from t to s the graph receives K_b ~ Poisson(acc * m_b * (lam(t) - lam(s))) swaps, the forward's
expected number of ACCEPTED swaps in (s, t]. Each swap is made in turn, on the current graph:
C candidates are proposed (both edges drawn with weight 1 - sigmoid(l), i.e. edges that look fake,
both rewirings), scored by
    gain = l(new1) + l(new2) - l(old1) - l(old2)
(a factorised approximation of log q_t(y)/q_t(x), the ratio in the CTMC reverse rate), and one
is picked by Gumbel-max at temperature tau among the valid candidates and a null move of gain 0.
Swaps are sequential within a graph, so two candidates sharing an edge can never both apply.
Degrees are exact at every step of both processes; the capacity projector and the count
projection have nothing left to do.
"""
from __future__ import annotations

import numpy as np
import torch

from .noise_switch import _gumbel, cosine_beta_schedule_discrete, pd_terms, valid_pair_mask

LOG_CAP = 20.0          # -ln alpha_bar is capped here: lam(T) = 10 / acc, i.e. ~10 m accepted swaps


def havel_hakimi(seq) -> list:
    """Edges of a simple graph whose vertex i has degree seq[i] (labels kept, zeros allowed);
    ValueError if the sequence is not graphical. networkx's version relabels around zeros."""
    rem = [int(x) for x in seq]
    edges = []
    while True:
        order = sorted((v for v in range(len(rem)) if rem[v] > 0), key=lambda v: -rem[v])
        if not order:
            return edges
        v, rest = order[0], order[1:]
        if rem[v] > len(rest):
            raise ValueError(f"degree sequence {list(seq)} is not graphical")
        for u in rest[:rem[v]]:
            edges.append((v, u))
            rem[u] -= 1
        rem[v] = 0


def edge_list(adj: torch.Tensor):
    """adj (bs, n, n) bool symmetric -> EI (bs, m_max, 2) long (u < v, padded with 0), m (bs,)."""
    bs = adj.shape[0]
    tri = torch.triu(adj, 1)
    m = tri.sum((1, 2))
    EI = torch.zeros(bs, max(1, int(m.max()) if bs else 1), 2, dtype=torch.long, device=adj.device)
    b, u, v = tri.nonzero(as_tuple=True)                       # row-major: grouped by graph
    if b.numel():
        start = torch.cumsum(m, 0) - m
        pos = torch.arange(b.numel(), device=adj.device) - start[b]
        EI[b, pos, 0], EI[b, pos, 1] = u, v
    return EI, m


def _apply(adj, EI, r, i, j, a, b, c, d):
    """Swap (a, b), (c, d) -> (a, d), (c, b) in the graphs r; the edges sit at slots i, j."""
    if r.numel() == 0:
        return
    for x, y, val in ((a, b, False), (c, d, False), (a, d, True), (c, b, True)):
        adj[r, x, y] = val
        adj[r, y, x] = val
    EI[r, i] = torch.stack((a, d), 1)
    EI[r, j] = torch.stack((c, b), 1)


def apply_swaps(adj: torch.Tensor, n_att: torch.Tensor, generator=None):
    """n_att[b] uniform swap attempts on graph b, one after another (vectorised across the batch).
    Returns (adj, accepted per graph). adj (bs, n, n) bool symmetric; not modified in place."""
    adj = adj.clone()
    bs = adj.shape[0]
    dev = adj.device
    EI, m = edge_list(adj)
    n_att = n_att.to(dev).long() * (m >= 2)
    acc = torch.zeros(bs, dtype=torch.long, device=dev)
    rows = torch.arange(bs, device=dev)
    ms = m.clamp_min(2)
    for k in range(int(n_att.max()) if bs else 0):
        u = torch.rand(bs, 3, device=dev, generator=generator)
        i = (u[:, 0] * ms).long().clamp(max=ms - 1)
        j = (i + 1 + (u[:, 1] * (ms - 1)).long().clamp(max=ms - 2)) % ms   # distinct from i
        a, b = EI[rows, i, 0], EI[rows, i, 1]
        c0, d0 = EI[rows, j, 0], EI[rows, j, 1]
        flip = u[:, 2] < 0.5
        c, d = torch.where(flip, d0, c0), torch.where(flip, c0, d0)
        ok = ((n_att > k) & (a != c) & (a != d) & (b != c) & (b != d)
              & ~adj[rows, a, d] & ~adj[rows, c, b])
        r = rows[ok]
        _apply(adj, EI, r, i[ok], j[ok], a[ok], b[ok], c[ok], d[ok])
        acc += ok.long()
    return adj, acc


def swap_pd_delta(t, R, a, b, c, d) -> torch.Tensor:
    """(bs, C): the change in distance-to-target-diagram of each candidate swap, which removes
    (a, b), (c, d) and inserts (a, d), (c, b). t: noise_switch.pd_terms of the current graph;
    R, a, b, c, d: (bs, C) index tensors.

    A swap is ONE move, so it is scored as one: the per-stage edge counts change by the net of its
    two insertions and two removals, and the term's change is sum_k |used_k + net_k - m_k| -
    |used_k - m_k|, exact for the graph t was computed on (a swap inside one stage costs nothing).
    The degree term is identically zero. The cycle term |beta_1 + net - target| - |beta_1 - target|
    takes net = (inserted pairs inside a component) - (removed edges that lie on a cycle), each read
    off the graph before the swap; this ignores that the two removals can change what the two
    insertions join, so it is an approximation.

    Until pd_mask_rev 2 the score was delta(a,d) + delta(c,b) - delta(a,b) - delta(c,d) with delta the
    INSERTION change, i.e. a removal counted as the negated insertion. That is wrong at equality:
    at a graph matching its diagram every swap scored 0 on the stage term (also one moving an edge
    out of a stage that is exactly full, which costs 2) and <= 0 on the cycle term."""
    bs, C = a.shape
    dev = a.device
    ks = torch.stack([t.stage[R, a, d], t.stage[R, c, b], t.stage[R, a, b], t.stage[R, c, d]], dim=-1)
    sgn = torch.tensor([1.0, 1.0, -1.0, -1.0], device=dev).expand(bs, C, 4)
    net = torch.zeros(bs, C, t.used.shape[1], device=dev).scatter_add_(2, ks, sgn)
    ex = (t.used - t.m_k).unsqueeze(1)                                       # (bs, 1, K + 1)
    dpd = ((ex + net).abs() - ex.abs()).sum(-1)
    if t.beta1 is not None:
        netc = (t.intra[R, a, d].float() + t.intra[R, c, b].float()
                - t.on_cycle[R, a, b].float() - t.on_cycle[R, c, d].float())
        be = (t.beta1 - t.tgt).view(bs, 1)
        dpd = dpd + (be + netc).abs() - be.abs()
    return dpd


class DegSwapChain:
    """Forward sampler, limit sampler and reverse step for the degree-preserving swap chain."""

    preserve_count = True
    locality = 0.0

    def __init__(self, betas, acceptance: float = 1.0, tau: float = 1.0, n_cand: int = 16):
        betas = torch.as_tensor(np.asarray(betas), dtype=torch.float64).clone()
        self.T = int(betas.shape[0]) - 1
        betas[0] = 0.0
        self.alphas_bar = torch.cumprod(1 - betas.clamp(0, 0.9999), 0)
        self.ell = (-torch.log(self.alphas_bar.clamp_min(1e-300))).clamp(max=LOG_CAP)   # (T+1,)
        self.acc = float(acceptance)
        self.tau = float(tau)
        self.n_cand = int(n_cand)
        self.last_fallbacks = None
        self.last_pd_fallbacks = None
        self.survival_table = None

    @classmethod
    def cosine(cls, T: int, nu: float = 1.0, **kw) -> "DegSwapChain":
        return cls(cosine_beta_schedule_discrete(T, nu), **kw)

    def alpha_bar(self, t_int):
        return self.alphas_bar.to(t_int.device)[t_int.long().flatten()].float()

    def lam(self, t_int):
        """Expected swap ATTEMPTS per edge by time t, (bs,)."""
        return (self.ell.to(t_int.device)[t_int.long().flatten()] / (2 * self.acc)).float()

    # -- forward (training) --------------------------------------------------

    @staticmethod
    def _adj(E, node_mask):
        valid = valid_pair_mask(node_mask)
        tri = (E > 0) & valid
        return tri | tri.transpose(1, 2)

    @torch.no_grad()
    def forward_sample(self, E0, node_mask, t_int, generator=None, cap=None):
        """Exact draw of q(z_t | x0): Poisson(m * lam(t)) swap attempts applied to E0. (bs, n, n) float."""
        adj = self._adj(E0, node_mask)
        m = torch.triu(adj, 1).sum((1, 2)).float()
        N = torch.poisson(m * self.lam(t_int).to(m.device), generator=generator).long()
        out, _ = apply_swaps(adj, N, generator)
        return out.float()

    @staticmethod
    @torch.no_grad()
    def measure_acceptance(E0, node_mask, per_edge: float = 10.0, generator=None) -> float:
        """Share of attempts accepted over a run from the clean graphs to (near) mixing."""
        adj = DegSwapChain._adj(E0, node_mask)
        m = torch.triu(adj, 1).sum((1, 2))
        N = (per_edge * m.float()).long() * (m >= 2)
        _, acc = apply_swaps(adj, N, generator)
        return float(acc.sum()) / max(1, int(N.sum()))

    @torch.no_grad()
    def sample_limit(self, node_mask, m, generator=None, cap=None, f=None):
        """z_T from the diagram alone: a Havel-Hakimi graph on the degree sequence f (the diagram's
        births), then the forward chain run to T. (bs, n, n) float."""
        assert f is not None, "degswap's limit needs the target degree sequence f"
        bs, n = node_mask.shape
        dev = node_mask.device
        adj = torch.zeros(bs, n, n, dtype=torch.bool)
        for b in range(bs):
            nb = int(node_mask[b].sum())
            seq = [int(x) for x in f[b, :nb].tolist()]
            assert sum(seq) == 2 * int(m[b]), "degree sequence and edge count disagree"
            el = havel_hakimi(seq)
            if el:
                e = torch.tensor(el, dtype=torch.long)
                adj[b, e[:, 0], e[:, 1]] = True
                adj[b, e[:, 1], e[:, 0]] = True
        adj = adj.to(dev)
        mm = torch.triu(adj, 1).sum((1, 2)).float()
        tT = torch.full((bs, 1), self.T, device=dev)
        N = torch.poisson(mm * self.lam(tT).to(dev), generator=generator).long()
        out, _ = apply_swaps(adj, N, generator)
        return out.float()

    # -- reverse step ----------------------------------------------------------

    @torch.no_grad()
    def sample_zs(self, E_t, pred_present, t_int, s_int, m, node_mask, generator=None, cap=None,
                  pd_guide=None):
        """z_t -> z_s by K ~ Poisson(acc * m * (lam(t) - lam(s))) denoiser-chosen swaps per graph.

        pd_guide (the diagram mask, as for switch): each candidate's change in distance to the
        target diagram (swap_pd_delta, from the per-graph terms at z_t; the degree term is zero,
        degrees are exact) tilts its gain by -w * dpd (w annealed by t/T); hard additionally
        forbids dpd > 0. The terms are those of z_t for all K swaps of the step."""
        dev = E_t.device
        adj = self._adj(E_t, node_mask)
        bs, n, _ = adj.shape
        rows = torch.arange(bs, device=dev)
        ell = torch.logit(pred_present.float().clamp(1e-6, 1 - 1e-6))
        ell = 0.5 * (ell + ell.transpose(1, 2))
        EI, mm = edge_list(adj)
        rate = self.acc * mm.float() * (self.lam(t_int) - self.lam(s_int)).to(dev).clamp_min(0)
        K = torch.poisson(rate, generator=generator).long() * (mm >= 2)

        terms, w, hard = None, 0.0, False
        if pd_guide is not None:
            terms = pd_terms(adj, node_mask, pd_guide["f"], pd_guide["m_k"], pd_guide.get("beta1"),
                             use_cycles=pd_guide.get("cycles", True),
                             bridges=pd_guide.get("bridges", True))
            w = float(pd_guide.get("strength", 2.0))
            if pd_guide.get("anneal", True):
                w = w * (t_int.float().view(-1, 1).to(dev) / max(1, self.T))
            hard = bool(pd_guide.get("hard", False))

        C = self.n_cand
        R = rows.view(bs, 1).expand(bs, C)
        slot_ok = torch.arange(EI.shape[1], device=dev).view(1, -1) < mm.view(-1, 1)
        fb = torch.zeros(bs, dtype=torch.long, device=dev)
        for k in range(int(K.max()) if bs else 0):
            act = K > k
            wt = (1 - torch.sigmoid(ell[rows.view(-1, 1), EI[..., 0], EI[..., 1]])) + 1e-3
            wt = torch.where(slot_ok, wt, torch.zeros_like(wt))
            wt[:, 0] = torch.where(wt.sum(1) > 0, wt[:, 0], torch.ones_like(wt[:, 0]))
            i = torch.multinomial(wt, C, replacement=True, generator=generator)       # (bs, C)
            j = torch.multinomial(wt, C, replacement=True, generator=generator)
            a, b = EI[R, i, 0], EI[R, i, 1]
            c0, d0 = EI[R, j, 0], EI[R, j, 1]
            flip = torch.rand(bs, C, device=dev, generator=generator) < 0.5
            c, d = torch.where(flip, d0, c0), torch.where(flip, c0, d0)
            ok = ((i != j) & (a != c) & (a != d) & (b != c) & (b != d)
                  & ~adj[R, a, d] & ~adj[R, c, b])
            gain = ell[R, a, d] + ell[R, c, b] - ell[R, a, b] - ell[R, c, d]
            if terms is not None:
                dpd = swap_pd_delta(terms, R, a, b, c, d)
                gain = gain - (w * dpd if torch.is_tensor(w) else w * dpd)
                if hard:
                    ok = ok & (dpd <= 0)
            key = torch.where(ok, gain / self.tau + _gumbel((bs, C), dev, generator),
                              torch.full_like(gain, -float("inf")))
            best, ci = key.max(1)
            null = _gumbel((bs,), dev, generator)                  # the null move, gain 0
            take = act & (best > null)
            fb += (act & ~ok.any(1)).long()
            r = rows[take]
            ci = ci[take]
            _apply(adj, EI, r, i[take, ci], j[take, ci], a[take, ci], b[take, ci],
                   c[take, ci], d[take, ci])
        self.last_pd_fallbacks = fb
        return adj.float()
