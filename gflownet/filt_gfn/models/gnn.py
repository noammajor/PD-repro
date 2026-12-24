"""Dense message-passing encoder over the (N, N) adjacency.

Dense rather than a torch_geometric GNN on purpose: the MDP states already ARE
dense boolean matrices, N is at most ~190 on these benchmarks, and it keeps the
package dependency-free.  Messages are neighbour AVERAGES (row-normalised
adjacency), so magnitude is degree-independent -- degree itself is an explicit
input feature.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DenseGNN(nn.Module):
    """Dense message passing: h <- act(h W_self + A_norm h W_neigh + c W_cond)."""

    def __init__(self, num_in: int, num_emb: int = 128, num_layers: int = 4,
                 num_cond: int = 0):
        super().__init__()
        self.inp = nn.Linear(num_in, num_emb)
        self.self_w = nn.ModuleList(nn.Linear(num_emb, num_emb) for _ in range(num_layers))
        self.neigh_w = nn.ModuleList(nn.Linear(num_emb, num_emb) for _ in range(num_layers))
        self.norms = nn.ModuleList(nn.LayerNorm(num_emb) for _ in range(num_layers))
        self.cond_w = nn.ModuleList(
            nn.Linear(num_cond, num_emb) if num_cond else nn.Identity()
            for _ in range(num_layers)
        )
        self.num_cond = num_cond
        self.act = nn.LeakyReLU()

    def forward(self, x, adj, node_mask, cond=None):
        """x (B,N,F)  adj (B,N,N)  node_mask (B,N) -> (B,N,E) nodes, (B,E) graph."""
        m = node_mask.unsqueeze(-1).float()
        h = self.inp(x) * m
        deg = adj.sum(-1, keepdim=True).clamp(min=1.0)
        a = adj / deg                                  # row-normalised
        for sw, nw, ln, cw in zip(self.self_w, self.neigh_w, self.norms, self.cond_w):
            msg = sw(h) + nw(torch.bmm(a, h))
            if self.num_cond and cond is not None:
                msg = msg + cw(cond).unsqueeze(1)
            h = ln(self.act(msg) + h) * m
        denom = m.sum(1).clamp(min=1.0)
        h_g = (h * m).sum(1) / denom                   # masked mean pool
        return h, h_g
