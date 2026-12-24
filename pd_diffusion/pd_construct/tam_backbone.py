"""TAGG's Topology-aware Attention Module (TAM) as a drop-in backbone for this pipeline.

TAM is not a bias we bolt onto ConStruct's transformer: it is TAGG's own `GraphTransformer`, whose
`NodeEdgeBlock` carries an `ehom_layer` that maps a per-graph topological vector to the attention
width and ADDS it to the attention scores at every layer (their Eq. 9). So this file imports their
transformer and adapts the two interfaces around it, rather than reimplementing the mechanism.

Two interface gaps, both handled here:

1. Their `forward(X, E, y, node_mask, data)` takes a `data` object and reads `data.vectorization`,
   a (bs, dv) persistence-landscape vector. We do not have a landscape and do not want one: the
   point of the grid is that conditioning is IDENTICAL across all 36 cells, so only the mechanism
   varies. `_Data` therefore feeds our own diagram conditioning vector in that slot. TAM then
   operates on the exact diagram rather than a lossy summary of it.

2. Their `hidden_dims` needs a `dv` entry and their output is TAGG's `PlaceHolder(X, E, y)`, while
   the rest of this codebase speaks ConStruct's `PlaceHolder(X, charges, E, y)`. `TAMBackbone`
   normalises both, so `model.py` can swap backbones behind one flag and change nothing else.

Deliberately NOT done here: no attempt to reproduce TAGG's training loop, dataset handling or
sampling. Only the denoiser is swapped, so a TAM cell differs from its neighbour in the grid by the
architecture and nothing else.
"""
from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn

from . import TAGG_ROOT  # noqa: F401  (sets sys.path; see pd_construct/__init__.py)


def _tagg_transformer():
    """Import TAGG's GraphTransformer lazily, so a non-TAM run never pays for their import tree."""
    from src.models.transformer_model import GraphTransformer as TAGGGraphTransformer
    return TAGGGraphTransformer


class _Data:
    """The `data` argument TAGG's forward expects. It reads exactly one attribute."""

    __slots__ = ("vectorization",)

    def __init__(self, vectorization):
        self.vectorization = vectorization


class TAMBackbone(nn.Module):
    """TAGG's TAM transformer behind this codebase's calling convention.

    Call it as `backbone(X, E, y, node_mask, mu)` where `mu` is the (bs, dv) conditioning vector
    that becomes TAM's attention bias. Returns an object with `.X`, `.E`, `.y`, matching what
    `model.logits` already consumes from ConStruct's transformer.
    """

    def __init__(self, n_layers: int, input_dims, hidden_mlp_dims: dict, hidden_dims: dict,
                 output_dims, dv: int):
        super().__init__()
        GT = _tagg_transformer()
        # their constructor takes plain dicts; ours carries PlaceHolder-like objects
        in_d = {"X": int(input_dims.X), "E": int(input_dims.E), "y": int(input_dims.y)}
        out_d = {"X": int(output_dims.X), "E": int(output_dims.E), "y": int(output_dims.y)}
        hid = dict(hidden_dims)
        hid["dv"] = int(dv)                      # TAM's homological width; the rest is theirs
        self.dv = int(dv)
        self.net = GT(n_layers=n_layers, input_dims=in_d, hidden_mlp_dims=dict(hidden_mlp_dims),
                      hidden_dims=hid, output_dims=out_d,
                      act_fn_in=nn.ReLU(), act_fn_out=nn.ReLU())

    def forward(self, X, E, y, node_mask, mu):
        if mu.shape[-1] != self.dv:
            raise ValueError(f"TAM conditioning vector is {mu.shape[-1]}-dim, expected {self.dv}")
        out = self.net(X, E, y, node_mask, _Data(mu))
        # TAGG returns PlaceHolder(X, E, y); the caller wants .X/.E/.y plus a charges slot
        return SimpleNamespace(X=out.X, E=out.E, y=out.y,
                               charges=E.new_zeros((E.shape[0], E.shape[1], 0)))


def build(cfg, input_dims, output_dims, dv: int) -> TAMBackbone:
    """Construct the TAM backbone from the same cfg fields the ConStruct backbone uses, so the
    two are swappable without touching any other configuration."""
    return TAMBackbone(n_layers=cfg.model.n_layers,
                       input_dims=input_dims,
                       hidden_mlp_dims=vars(cfg.model.hidden_mlp_dims),
                       hidden_dims=vars(cfg.model.hidden_dims),
                       output_dims=output_dims,
                       dv=dv)
