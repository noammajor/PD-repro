"""PD conditioning features for the denoiser.

Appended to ConStruct's inputs:
  node   one-hot f(v) (K_max + 1), residual (f(v) - deg_t(v)) / K_max, deg_t(v) / K_max
  edge   one-hot stage(u, v) = max(f(u), f(v))                           (K_max + 1)
  global per stage k = 0..K_max: [m_k - used_k, comp_k - cc_k, cy_k - beta1_k] / n,
         then m / M and n / n_max                                        (3 (K_max + 1) + 2)
The residual block is all zero exactly when the per-stage counts of z_t match the target's
(so on the clean graph); the denoiser reads from it what is still off at each stage.

With pairing=True (cfg.model.cond_pairing) two blocks are APPENDED to the global feature, each
(K_max + 1)^2, flattened [k, b] row-major, so everything above keeps its position:
  deaths[k, b] / n                         the diagram's birth-death pairing itself (absolute target)
  (alive_zt[k, b] - alive[k, b]) / n       its residual: components born at b alive after stage k,
                                           in z_t minus in the diagram
Why. The three per-stage counts keep only deaths.sum over b, i.e. HOW MANY components die at stage
k and not WHICH births they pair with, so two different diagrams with the same degrees, deaths per
stage and cycles per stage were conditioned identically (QM9: 524 diagrams, 490 distinct
conditionings; 34 of them shared by more than one diagram, 58 of the 354 test targets). The degrees
and the deaths matrix are PD0, and PD1 of a degree filtration is all essential, so cycles per stage
is PD1: with the deaths block the conditioning is injective on diagrams. The residual sums over b
to the component residual above (comp_k - cc_k) and is zero exactly when z_t pairs births and
deaths as the diagram does at every stage. pairing=False is the conditioning every checkpoint
trained before this had, bit for bit.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def pd_targets(f: torch.Tensor, node_mask: torch.Tensor, deaths: torch.Tensor, cycles: torch.Tensor):
    """Per-stage targets from the batched schedule: m_k, cc_k, cy_k, each (bs, K_max+1)."""
    Kp1 = deaths.shape[1]
    d_k = deaths.sum(2)                                            # deaths at k, (bs, K+1)
    m_k = d_k + cycles
    born = F.one_hot(f.clamp(0, Kp1 - 1), Kp1) * node_mask.unsqueeze(-1)
    born_cum = born.sum(1).cumsum(1)                               # vertices with f <= k
    cc_k = born_cum - d_k.cumsum(1)
    cy_k = cycles.cumsum(1)
    return m_k, cc_k, cy_k


def pairing_targets(f: torch.Tensor, node_mask: torch.Tensor, deaths: torch.Tensor) -> torch.Tensor:
    """alive[k, b], (bs, K_max+1, K_max+1) long: the components born at b that the diagram keeps
    alive after stage k = vertices with f = b (if b <= k) minus the deaths of birth b up to k.
    Summed over b it is cc_k of pd_targets; with f it is equivalent to the deaths matrix, i.e. PD0."""
    Kp1 = deaths.shape[1]
    born = (F.one_hot(f.clamp(0, Kp1 - 1), Kp1) * node_mask.unsqueeze(-1)).sum(1)   # (bs, K+1)
    ks = torch.arange(Kp1, device=deaths.device)
    is_open = (ks.view(1, 1, Kp1) <= ks.view(1, Kp1, 1)).long()                      # [k, b]: b <= k
    return born.unsqueeze(1) * is_open - deaths.cumsum(1)


def stage_counts(E_t: torch.Tensor, node_mask: torch.Tensor, f: torch.Tensor, Kp1: int,
                 alive: bool = False):
    """used_k (torch, differentiable in E_t), comp_k and beta1_k (integers), batched.

    alive=True appends a fourth output, (bs, K+1, K+1) long: alive_zt[k, b] = the components of
    z_t's stage-k subgraph whose birth is b, the birth of a component being the smallest f in it
    (elder rule: when components merge the older one survives). It is what pairing_targets gives
    for the diagram, read off z_t; it sums over b to comp_k and does not depend on the vertex order.

    For every stage k at once: V_k = the vertices born by k (f(v) <= k), with the edges of z_t
    induced on V_k. comp_k counts components by transitive closure (repeated boolean squaring of
    the reflexive adjacency, ceil(log2 n) times), crediting each component to its smallest-index
    vertex; beta1_k = |E_k| - |V_k| + comp_k. Exactly the integers of _stage_counts_loop, without
    its bs * (K+1) SciPy calls -- the loop was most of a training step (QM9, batch 1024: 573 ms
    against 4 ms here), and it also runs at every sampling step.
    """
    bs, n, _ = E_t.shape
    dev = E_t.device
    stage = torch.maximum(f.unsqueeze(1), f.unsqueeze(2)).clamp(0, Kp1 - 1)      # (bs, n, n)
    triu = torch.triu(torch.ones(n, n, dtype=torch.bool, device=dev), 1)
    pairs = triu.unsqueeze(0) & node_mask.unsqueeze(1) & node_mask.unsqueeze(2)
    used = torch.zeros(bs, Kp1, device=dev)
    used.scatter_add_(1, stage.view(bs, -1), (E_t * pairs).view(bs, -1))

    ks = torch.arange(Kp1, device=dev).view(1, Kp1, 1)
    inV = (f.unsqueeze(1) <= ks) & node_mask.unsqueeze(1)                         # (bs, K+1, n)
    A = (E_t.detach() > 0) & node_mask.unsqueeze(1) & node_mask.unsqueeze(2)
    Ak = A.unsqueeze(1) & inV.unsqueeze(-1) & inV.unsqueeze(-2)                   # (bs, K+1, n, n)
    eye = torch.eye(n, dtype=torch.bool, device=dev)
    R = (Ak | (eye & inV.unsqueeze(-1))).float()
    for _ in range(max(1, math.ceil(math.log2(max(n, 2))))):
        R = ((R @ R) > 0).float()
    earlier = torch.triu(torch.ones(n, n, dtype=torch.bool, device=dev), 1)       # [u, v]: u < v
    rep = inV & ~((R > 0) & earlier).any(-2)          # no smaller-index vertex of V_k reaches v
    comp = rep.sum(-1)
    beta1 = (Ak & triu).sum((-1, -2)) - inV.sum(-1) + comp
    if not alive:
        return used, comp.long(), beta1.long()
    # birth of v's component at stage k: the smallest f among the vertices that reach v. One
    # representative per component (rep) then counts the components by birth; slot Kp1 collects
    # the non-representatives and is dropped.
    fu = f.clamp(0, Kp1 - 1).view(bs, 1, n, 1).expand(bs, Kp1, n, n)
    birth = torch.where(R > 0, fu, torch.full_like(fu, Kp1)).min(dim=-2).values   # (bs, K+1, n)
    birth = torch.where(rep, birth, torch.full_like(birth, Kp1))
    alive_zt = torch.zeros(bs, Kp1, Kp1 + 1, dtype=torch.long, device=dev)
    alive_zt.scatter_add_(2, birth, torch.ones_like(birth))
    return used, comp.long(), beta1.long(), alive_zt[..., :Kp1]


def _stage_counts_loop(E_t: torch.Tensor, node_mask: torch.Tensor, f: torch.Tensor, Kp1: int):
    """The original per-graph implementation of stage_counts, kept as its reference: one SciPy
    connected_components call per graph and stage. tests/test_conditioning.py checks the batched
    version against it exactly."""
    bs, n, _ = E_t.shape
    stage = torch.maximum(f.unsqueeze(1), f.unsqueeze(2)).clamp(0, Kp1 - 1)      # (bs, n, n)
    triu = torch.triu(torch.ones(n, n, dtype=torch.bool, device=E_t.device), 1)
    pairs = triu.unsqueeze(0) & node_mask.unsqueeze(1) & node_mask.unsqueeze(2)
    used = torch.zeros(bs, Kp1, device=E_t.device)
    used.scatter_add_(1, stage.view(bs, -1), (E_t * pairs).view(bs, -1))
    comp = np.zeros((bs, Kp1), dtype=np.int64)
    beta1 = np.zeros((bs, Kp1), dtype=np.int64)
    A = (E_t.detach() > 0).cpu().numpy()
    fn = f.cpu().numpy()
    nm = node_mask.cpu().numpy()
    for i in range(bs):
        nn_ = int(nm[i].sum())
        Ai = A[i, :nn_, :nn_]
        fi = fn[i, :nn_]
        for k in range(Kp1):
            idx = np.flatnonzero(fi <= k)
            if idx.size == 0:
                continue
            sub = Ai[np.ix_(idx, idx)]
            c = connected_components(csr_matrix(sub), directed=False)[0]
            comp[i, k] = c
            beta1[i, k] = int(sub.sum()) // 2 - idx.size + c
    return used, torch.from_numpy(comp).to(E_t.device), torch.from_numpy(beta1).to(E_t.device)


def cond_pairing_of(cfg) -> bool:
    """Whether a model cfg (the dict default_cfg builds, or its namespace form) asks for the pairing
    blocks. A cfg WITHOUT the key is one written before they existed -- every checkpoint trained
    until then -- and means False, so those checkpoints rebuild their own input dimensions."""
    model = cfg.get("model", {}) if isinstance(cfg, dict) else getattr(cfg, "model", None)
    if isinstance(model, dict):
        return bool(model.get("cond_pairing", False))
    return bool(getattr(model, "cond_pairing", False))


def resolve_cond_pairing(requested: bool | None, resumed_cfg=None) -> bool:
    """The conditioning a training run uses. A fresh run (resumed_cfg None): what was asked for,
    the pairing blocks by default. A resumed run: the checkpoint's, because its weights have that
    input width; asking explicitly for the other one is refused rather than silently overridden."""
    if resumed_cfg is None:
        return True if requested is None else bool(requested)
    have = cond_pairing_of(resumed_cfg)
    if requested is not None and bool(requested) != have:
        raise ValueError(
            f"this run directory holds a checkpoint trained with cond_pairing={have}; it cannot be "
            f"continued with cond_pairing={bool(requested)} (different input dimensions). Use a new "
            f"--out for the other conditioning, or drop the flag to continue this run as it is.")
    return have


class PDConditioner:
    def __init__(self, K_max: int, n_max: int, pairing: bool = False):
        self.K_max = int(K_max)
        self.n_max = int(n_max)
        self.pairing = bool(pairing)

    @property
    def dims(self) -> dict:
        Kp1 = self.K_max + 1
        return {"X": Kp1 + 2, "E": Kp1, "y": 3 * Kp1 + 2 + (2 * Kp1 * Kp1 if self.pairing else 0)}

    def __call__(self, E_t: torch.Tensor, node_mask: torch.Tensor, f: torch.Tensor,
                 deaths: torch.Tensor, cycles: torch.Tensor):
        """(X_extra, E_extra, y_extra) for the batch; E_t is the noisy graph (bs, n, n) in {0,1}."""
        Kp1 = self.K_max + 1
        bs, n, _ = E_t.shape
        dev = E_t.device
        nm = node_mask.float()
        f_c = f.clamp(0, Kp1 - 1)
        deg = (E_t * nm.unsqueeze(1)).sum(2)                       # degree in z_t
        X = torch.cat([F.one_hot(f_c, Kp1).float(),
                       ((f.float() - deg) / max(1, self.K_max)).unsqueeze(-1),
                       (deg / max(1, self.K_max)).unsqueeze(-1)], dim=-1) * nm.unsqueeze(-1)
        stage = torch.maximum(f_c.unsqueeze(1), f_c.unsqueeze(2))
        E = F.one_hot(stage, Kp1).float() * (nm.unsqueeze(1) * nm.unsqueeze(2)).unsqueeze(-1)
        m_k, cc_k, cy_k = pd_targets(f, node_mask, deaths, cycles)
        if self.pairing:
            used, comp, beta1, alive_zt = stage_counts(E_t, node_mask, f, Kp1, alive=True)
        else:
            used, comp, beta1 = stage_counts(E_t, node_mask, f, Kp1)
        nn_ = nm.sum(1, keepdim=True).clamp_min(1)
        res = torch.stack([m_k.float() - used, comp.float() - cc_k.float(), cy_k.float() - beta1.float()], 2)
        res = (res / nn_.unsqueeze(-1)).reshape(bs, -1)
        m = m_k.sum(1).float()
        M = (nn_.squeeze(1) * (nn_.squeeze(1) - 1) / 2).clamp_min(1)
        y = torch.cat([res, (m / M).unsqueeze(-1), (nn_ / self.n_max)], dim=-1)
        if self.pairing:
            # appended, so the entries above keep their positions (module docstring)
            pair_abs = deaths.float().reshape(bs, -1) / nn_
            pair_res = (alive_zt - pairing_targets(f, node_mask, deaths)).float().reshape(bs, -1) / nn_
            y = torch.cat([y, pair_abs, pair_res], dim=-1)
        return X.to(dev), E.to(dev), y.to(dev)
