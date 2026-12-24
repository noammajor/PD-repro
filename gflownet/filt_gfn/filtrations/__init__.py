"""Filtration plug-ins: the user picks ONE; it defines the schedule, the rule and the diagram
the network reads (see base.py).

    from filt_gfn.filtrations import get, REGISTRY
    sched = get("triangle").fit(G)        # PDSchedule carrying the fitted plug-in
"""
from .avg_neighbor_degree import AvgNeighborDegree
from .base import Filtration, adj_of
from .clique_complex import CliqueComplex
from .clustering import Clustering
from .degree import Degree
from .superlevel_degree import SuperlevelDegree
from .triangle import Triangle

REGISTRY = {c.name: c for c in (Degree, SuperlevelDegree, Triangle, CliqueComplex, Clustering,
                                AvgNeighborDegree)}


def get(name: str) -> Filtration:
    """A fresh, unfitted plug-in (one instance per target: fit() stores the target on it)."""
    if name not in REGISTRY:
        raise KeyError(f"unknown filtration {name!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[name]()
