"""DeepSets encoder for the target persistence diagram's point set."""

from __future__ import annotations

import torch
import torch.nn as nn

from filt_gfn.actions import NUM_PD_FEATURES
from filt_gfn.models.mlp import mlp


class PDEncoder(nn.Module):
    """DeepSets over the target PD's points: phi per point, then pooled.

    Permutation-invariant and cardinality-agnostic, so the FULL diagram is the
    context -- no landscape/grid summary in between.  Pooling is masked
    mean + max plus a log-count channel (mean alone loses cardinality, sum
    alone drifts with target size; comm20 has ~20 points, enzymes up to ~130).
    """

    def __init__(self, num_emb: int = 128, num_out: int = 64,
                 num_layers: int = 2, num_in: int = NUM_PD_FEATURES):
        super().__init__()
        self.phi = mlp(num_in, num_emb, num_emb, num_layers)
        self.rho = mlp(2 * num_emb + 1, num_emb, num_out, num_layers)

    def forward(self, pts, mask):
        """pts (B,P,F)  mask (B,P) -> (B, num_out)."""
        m = mask.unsqueeze(-1).float()
        h = self.phi(pts) * m
        cnt = m.sum(1).clamp(min=1.0)
        mean = h.sum(1) / cnt
        mx = h.masked_fill(~mask.unsqueeze(-1), float("-inf")).amax(1)
        mx = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
        return self.rho(torch.cat([mean, mx, cnt.log()], dim=-1))
