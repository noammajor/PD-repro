"""The nn.Modules of filt_gfn, one file per model.

Import from here: ``from filt_gfn.models import TopoGFN, DenseGNN, PDEncoder, mlp``.
Featurisation, batching, and the action distribution stay in ``filt_gfn.policy``;
these modules depend only on torch and ``filt_gfn.actions``.
"""

from filt_gfn.models.mlp import mlp
from filt_gfn.models.gnn import DenseGNN
from filt_gfn.models.pd_encoder import PDEncoder
from filt_gfn.models.topo_gfn import TopoGFN

__all__ = ["mlp", "DenseGNN", "PDEncoder", "TopoGFN"]
