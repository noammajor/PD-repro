"""The policy model: encoders plus one head per action type.

Pair scores are low-rank bilinear rather than an MLP over every concatenated
pair: an MLP would be O(N^2) forward passes, the bilinear form is one matmul.
Merge uses two distinct projections (asymmetric); Cycle uses one projection
against itself (symmetric by construction).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from filt_gfn.actions import DEFAULT_ACTION_TYPE_ORDER, NUM_NODE_FEATURES, NUM_PD_FEATURES
from filt_gfn.models.gnn import DenseGNN
from filt_gfn.models.mlp import mlp
from filt_gfn.models.pd_encoder import PDEncoder


class TopoGFN(nn.Module):
    """Policy for the PD-compliant graph MDP.

    One head per action type, as GraphTransformerSynGFN does, plus a logZ head
    over the conditioning vector (SynFlowNet parameterises logZ as an MLP of the
    conditional, not a scalar -- graph_transformer.py:263).

    The conditioning vector is a DeepSets embedding of the target PD's full
    point set (``pd_dim`` wide; 0 disables).  It is added into every DenseGNN
    layer and feeds logZ, making logZ per-target -- with many targets a shared
    scalar logZ is wrong, since Z spans orders of magnitude across target
    sizes.  The served column makes the embedding state-dependent: the policy
    sees the whole diagram AND which part of it remains.
    """

    NUM_PAIR_FEATURES = 3   # log1p(common neighbours), 2-hop, 3-hop
    NUM_PAIR_MLP_FEATURES = 7   # see pair_mlp_feats

    def __init__(self, num_emb: int = 128, num_layers: int = 4,
                 num_mlp_layers: int = 1, rank: int = 32, pd_dim: int = 64,
                 learn_pb: bool = False, pair_features: bool = False,
                 lookahead: int = 0, soft_mask: float = 0.0,
                 node_in: int = NUM_NODE_FEATURES, pd_in: int = NUM_PD_FEATURES,
                 pair_mlp: bool = False):
        super().__init__()
        # Relaxed masks (actions.soft_*_mask): > 0 lets the policy take moves that
        # break the relaxable diagram rules, at this logit penalty per rule broken.
        # No parameters; kept on the model like the look-ahead so sampler and loss agree.
        self.soft_mask = soft_mask
        # One-step feasibility look-ahead (env.lookahead_masks): moves leading straight
        # to a dead end are masked in states with at most this many legal moves.  0 =
        # off.  No parameters; kept on the model so the sampler and the loss, which both
        # build masks, always agree.
        self.lookahead = lookahead
        self.pd_dim = pd_dim
        self.learn_pb = learn_pb
        self.pair_features = pair_features
        # input widths come from the chosen filtration's plug-in (degree: 9 and 7)
        self.node_in, self.pd_in = node_in, pd_in
        # Pair features: a linear bias on the CYCLE logits from relations between the
        # two endpoints that node embeddings cannot easily express -- how many
        # neighbours they share (closing a triangle), and whether they are 2 or 3
        # hops apart.  Cycle only: a Merge joins two different components, where all
        # three are 0 by definition.  Zero-initialised, so a model loaded with
        # --init-from starts EXACTLY where it was and learns how much to use them.
        if pair_features:
            self.pair_w_cycle = nn.Parameter(torch.zeros(self.NUM_PAIR_FEATURES))
        if pd_dim:
            self.pd_encoder = PDEncoder(num_emb=num_emb, num_out=pd_dim, num_in=pd_in)
        self.encoder = DenseGNN(node_in, num_emb, num_layers, pd_dim)

        # primary head: one logit per forward action type
        self.mlp_type = mlp(num_emb, num_emb, len(DEFAULT_ACTION_TYPE_ORDER), num_mlp_layers)

        # secondary heads: low-rank bilinear pair scores
        self.merge_l = mlp(num_emb, num_emb, rank, num_mlp_layers)   # dying side
        self.merge_r = mlp(num_emb, num_emb, rank, num_mlp_layers)   # surviving side
        self.cycle_p = mlp(num_emb, num_emb, rank, num_mlp_layers)   # symmetric
        self.rank = rank

        # learned P_B: symmetric score per edge; the caller masks it to the
        # parent set (max-code edges) and reads it at the canonical (min, max) cell
        if learn_pb:
            self.bck_p = mlp(num_emb, num_emb, rank, num_mlp_layers)

        self.mlp_logZ = mlp(max(1, pd_dim), num_emb, 1, 2)

        # Pair MLP (--pair-mlp): a small MLP of pair relations added to the CYCLE logits.
        # Cycle only: a Merge joins two different components, so its endpoints have no
        # common neighbour and no 2- or 3-walk -- it can never close a triangle. Built LAST
        # and under a forked RNG, so every other parameter, and the RNG stream training
        # draws from, are the same as without it; the last layer is zero, so a fresh model
        # gives exactly the bilinear logits.
        self.pair_mlp = pair_mlp
        if pair_mlp:
            with torch.random.fork_rng(devices=[]):
                self.pair_mlp_net = nn.Sequential(
                    nn.Linear(self.NUM_PAIR_MLP_FEATURES, 32), nn.ReLU(),
                    nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 1))
            nn.init.zeros_(self.pair_mlp_net[-1].weight)
            nn.init.zeros_(self.pair_mlp_net[-1].bias)

    def _encode_pd(self, pd, pd_mask):
        if self.pd_dim and pd is not None:
            return self.pd_encoder(pd, pd_mask)
        return None

    def forward(self, x, adj, node_mask, pd=None, pd_mask=None):
        cond = self._encode_pd(pd, pd_mask)
        h, h_g = self.encoder(x, adj, node_mask, cond)
        type_logits = self.mlp_type(h_g)                             # (B, 3)
        ml, mr = self.merge_l(h), self.merge_r(h)                    # (B,N,r)
        merge_logits = torch.bmm(ml, mr.transpose(1, 2)) / self.rank ** 0.5
        cp = self.cycle_p(h)
        cycle_logits = torch.bmm(cp, cp.transpose(1, 2)) / self.rank ** 0.5
        if self.pair_features:
            cycle_logits = cycle_logits + self.pair_feats(adj) @ self.pair_w_cycle
        if getattr(self, "pair_mlp", False):
            cycle_logits = cycle_logits + self.pair_mlp_net(self.pair_mlp_feats(x, adj)).squeeze(-1)
        bck_logits = None                                            # uniform P_B
        if self.learn_pb:
            bp = self.bck_p(h)
            bck_logits = torch.bmm(bp, bp.transpose(1, 2)) / self.rank ** 0.5
        return type_logits, merge_logits, cycle_logits, bck_logits

    @staticmethod
    def pair_feats(adj):
        """(B,N,N,3) endpoint relations in the current graph, from adjacency powers:
        log1p(# common neighbours) = log1p((A^2)_uv), and whether u, v are joined by
        a 2-walk or a 3-walk.  For a Cycle edge, common neighbours > 0 means it
        closes a triangle."""
        a2 = torch.bmm(adj, adj)
        a3 = torch.bmm(a2, adj)
        # padding rows/cols of adj are zero, so their features are zero too
        return torch.stack([torch.log1p(a2), (a2 > 0).float(), (a3 > 0).float()], dim=-1)

    @staticmethod
    def pair_mlp_feats(x, adj):
        """(B,N,N,7) inputs of the pair MLP, for every pair (the caller's masks drop the
        illegal ones):
            0 log1p(# common neighbours)            = log1p((A^2)_uv)
            1 triangles the edge would close         = (A^2)_uv (u, v not yet adjacent: each
                                                       common neighbour w closes u-v-w)
            2 same stage: both endpoints born at the current stage (node feature 5, is_new)
            3 min, 4 max of the endpoints' remaining capacity / n (node feature 2; for the
              degree filtration (intended - current degree) / sched.n)
            5 2-walk u-v exists, 6 3-walk u-v exists
        Symmetric in (u, v), like the cycle logits."""
        a2 = torch.bmm(adj, adj)
        a3 = torch.bmm(a2, adj)
        new = x[..., 5]
        cap = x[..., 2]
        cu, cv = cap[:, :, None].expand_as(a2), cap[:, None, :].expand_as(a2)
        return torch.stack([torch.log1p(a2), a2, new[:, :, None] * new[:, None, :],
                            torch.minimum(cu, cv), torch.maximum(cu, cv),
                            (a2 > 0).float(), (a3 > 0).float()], dim=-1)

    def logZ(self, pd=None, pd_mask=None):
        """(B, 1) per-target logZ from the encoded PD; (1, 1) when disabled."""
        cond = self._encode_pd(pd, pd_mask)
        if cond is not None:
            return self.mlp_logZ(cond)
        dev = next(self.parameters()).device
        return self.mlp_logZ(torch.zeros(1, 1, device=dev))
