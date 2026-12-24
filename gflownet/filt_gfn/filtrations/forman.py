"""Augmented Forman-Ricci curvature: F(uv) = 4 - d_u - d_v + 3 * #triangles(uv), an EDGE
filtration (a vertex appears with its lowest incident edge).

NOT a plug-in yet (not in REGISTRY). The MDP places an edge at the stage max(stage_u, stage_v)
of its endpoints, which is what a lower-star (vertex) filtration does. In an edge filtration an
edge's own value sets its stage and can lie above both endpoints' births, so Forman needs a
different schedule (edge slots with intended values, a vertex born with its first edge) and a
consistency rule on edge values, which move both ways once the degree is free (a new edge at u
lowers F(uv), a new triangle raises it). Only the diagram is provided here, for evaluation.
"""
import numpy as np

from .pd import edge_pd, edges_of


def forman_values(A) -> dict:
    Ai = np.asarray(A, dtype=np.int64)
    D, deg = Ai @ Ai, Ai.sum(1)
    return {(u, v): 4 - int(deg[u]) - int(deg[v]) + 3 * int(D[u, v]) for u, v in edges_of(A)}


def forman_diagram(A):
    return edge_pd(len(A), forman_values(A), "min")
