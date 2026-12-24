"""Option B labeller with the grid's own backbone: p(labels | skeleton) by ConStruct/DiGress's
GraphTransformer.

Why a second architecture. labeler.Labeler is a plain message-passing network: an atom only hears
its bonded neighbours per layer, and a bond's state is rebuilt from its two endpoints. Bond orders
depend on context further away (alternation around a ring, C=O next to C=C), which such a network
has to relay hop by hop. GraphTransformer attends over every atom pair, carries a state on every
pair that FiLM-modulates and is updated by the attention scores, and a molecule-level feature in
every layer. It is also exactly the denoiser of the diffusion grid (model.py), so the GFN's
chemistry does not come from a weaker or stronger network than the baselines'.

Only the network differs. Inputs, the valence masks (labeler.feasible), any-order training,
sampling and labelling of a GFN run are labeler.py's, unchanged; `python -m pd_construct.labeler
train --arch gt` selects this model, and checkpoints record the architecture so `label` rebuilds it.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import CONSTRUCT_ROOT  # noqa: F401  (puts ConStruct on sys.path)
from ConStruct import utils as cutils
from ConStruct.models.transformer_model import GraphTransformer

from .labeler import MAX_DEG, N_ATOM, N_ORDER, N_RING, feasible

D_X = (N_ATOM + 1) + (MAX_DEG + 2) + N_RING      # atom incl. UNK | degree | smallest ring through it
D_E = (N_ORDER + 1) + 1 + N_RING                 # order incl. UNK | no bond | smallest ring through it


class LabelerGT(nn.Module):
    """Masked logits (atom (bs, n, 4), bond (bs, n, n, 3)) like labeler.Labeler, from a
    GraphTransformer. d is the node width; edge and global widths, heads and feed-forward sizes
    follow the grid's denoiser (model.py's defaults: dx 256, de 64, dy 64, 8 heads)."""

    def __init__(self, d: int = 256, layers: int = 6, heads: int = 8, de: int = 64, dy: int = 64):
        super().__init__()
        self.cfg = {"arch": "gt", "d": d, "layers": layers, "heads": heads, "de": de, "dy": dy}
        ins = cutils.PlaceHolder(X=D_X, charges=0, E=D_E, y=1)
        outs = cutils.PlaceHolder(X=N_ATOM, charges=0, E=N_ORDER, y=0)
        self.net = GraphTransformer(
            n_layers=layers, input_dims=ins, output_dims=outs, dropout=0.0,
            hidden_mlp_dims={"X": d, "E": 128, "y": 128},
            hidden_dims={"dx": d, "de": de, "dy": dy, "n_head": heads, "dim_ffX": d, "dim_ffE": 128,
                         "dim_ffy": 128})

    def forward(self, b, atom_s, order_s):
        adj, node = b["adj"], b["node"]
        a = adj.unsqueeze(-1).float()
        X = torch.cat([F.one_hot(atom_s, N_ATOM + 1), F.one_hot(b["deg"], MAX_DEG + 2),
                       F.one_hot(b["ring_n"], N_RING)], -1).float()
        # the order one-hot goes FIRST: GraphTransformer adds E[..., :N_ORDER] (and X[..., :N_ATOM])
        # to its output as a residual, so a revealed label nudges its own logit and a hidden one
        # (UNK, outside the first slots) adds nothing
        E = torch.cat([F.one_hot(order_s, N_ORDER + 1).float() * a, 1.0 - a,
                       F.one_hot(b["ring_e"], N_RING).float() * a], -1)
        y = node.sum(1, keepdim=True).float() / 9.0                        # QM9: at most 9 heavy atoms
        out = self.net(cutils.PlaceHolder(X=X, E=E, y=y, charges=None, node_mask=node))
        atom_ok, order_ok = feasible(adj, node, atom_s, order_s)
        return (out.X.masked_fill(~atom_ok, -torch.inf),
                out.E.masked_fill(~order_ok, -torch.inf))
