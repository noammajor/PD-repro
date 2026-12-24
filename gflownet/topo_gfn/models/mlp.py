"""The shared fully-connected builder."""

from __future__ import annotations

import torch.nn as nn


def mlp(n_in, n_hid, n_out, n_layer, act=nn.LeakyReLU):
    """Fully-connected net with no activation after the last layer.

    Identical to synflownet/models/graph_transformer.py:17 -- with n_layer=0
    this is exactly nn.Linear(n_in, n_out).
    """
    n = [n_in] + [n_hid] * n_layer + [n_out]
    return nn.Sequential(*sum([[nn.Linear(n[i], n[i + 1]), act()] for i in range(n_layer + 1)], [])[:-1])
