"""Filtration subgraphs of the dataset graphs, saved next to the dataset.

Every graph is built in the order of its degree filtration: at timestep t the nodes
of degree t enter, then the edges whose later endpoint has degree t are placed, the
merges (H0 deaths) before the cycles (H1 births).  This script walks each dataset
graph along that order and saves every partial graph on the way, together with how
much of the parent's diagram is served at that point -- the reference a partially
generated graph is compared against, step by step.

Two kinds of subgraph come out of one walk:

  level-complete   all edges of timesteps <= t are placed.  UNIQUE: it is the
                   sublevel set of the filtration, whatever order was walked.
  in between       some edges of the current timestep are placed.  NOT unique: the
                   order inside a timestep (and which edge counts as the merge and
                   which as the cycle) is free, so these depend on the sampled walk.
                   ``--paths`` saves several walks per graph.

Nodes are in the schedule's numbering (ascending degree, stable), the numbering every
``State`` of that target uses; ``perm`` maps back to the dataset's node ids.

    python -m topo_gfn.substates --dataset comm20 --data-root <root>/data

writes <data-root>/<dataset>/processed/<split>_substates.pt:

    {"dataset", "split", "seed", "n_paths",
     "graphs": [{"index":     position in load_targets(dataset, split),
                 "n":         number of nodes,
                 "node_time": (n,)  degree = filtration time of each node,
                 "perm":      (n,)  dataset node id of each schedule node,
                 "paths": [{"edges": (E, 4) [u, v, timestep, is_cycle] in placement
                                     order -- subgraph j is the first j rows,
                            "k":     (E+1,) the state's timestep pointer after j edges,
                            "level_complete": (E+1,) bool}, ...]}, ...]}

``load_substates`` reads it back; ``adjacency`` / ``to_state`` give subgraph j as an
adjacency matrix or as the MDP ``State`` (with the parent's remaining quotas).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from topo_gfn.actions import (GraphAction, GraphActionType, State,
                              terminal_state_from_adj, timestep_of_code)
from topo_gfn.env import TopoEnv
from topo_gfn.gfn import TopoSampler
from topo_gfn.train import load_targets


def substates_path(data_root: str, dataset: str, split: str) -> Path:
    return Path(data_root) / dataset / "processed" / f"{split}_substates.pt"


def walk(sched, adj: np.ndarray, rng) -> dict:
    """One filtration-ordered walk of a graph: its edges in placement order."""
    env = TopoEnv(sched)
    term = terminal_state_from_adj(sched, adj, rng=rng)
    traj = TopoSampler(None).sample_backward_from_graphs([env], [term], rng)[0]
    states = traj.states                               # s_0 ... terminal, E + 1 of them
    E = traj.n_steps
    edges = np.zeros((E, 4), dtype=np.int16)
    for j in range(E):
        a = traj.actions[j]
        code = int(states[j + 1].edge_code[a.row_idx, a.col_idx])
        edges[j] = (a.row_idx, a.col_idx, timestep_of_code(code), code & 1)
    t = edges[:, 2]
    level = np.ones(E + 1, dtype=bool)                 # the empty graph and the full graph
    level[1:E] = t[1:] > t[:-1]                        # next edge opens a later timestep
    k = np.array([s.k for s in states], dtype=np.int16)

    # the saved rows must rebuild every state of the walk, and a level-complete
    # subgraph must be the sublevel set whatever the order
    nt = sched.node_time
    later = np.maximum.outer(nt, nt)
    A = np.zeros_like(term.adj)
    for j in range(E + 1):
        if not np.array_equal(A, states[j].adj):
            raise AssertionError(f"saved edges do not rebuild state {j}")
        if level[j] and 0 < j:
            if not np.array_equal(A, term.adj & (later <= t[j - 1])):
                raise AssertionError(f"level-complete subgraph {j} is not a sublevel set")
        if j < E:
            u, v = int(edges[j, 0]), int(edges[j, 1])
            A[u, v] = A[v, u] = True
    return {"edges": edges, "k": k, "level_complete": level}


def build(dataset: str, split: str, data_root: str, n_paths: int = 1, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    graphs = []
    for i, (sched, adj) in enumerate(load_targets(dataset, split, data_root)):
        A = np.asarray(adj) != 0
        graphs.append({
            "index": i,
            "n": sched.num_nodes,
            "node_time": np.asarray(sched.node_time, dtype=np.int16),
            "perm": np.argsort(A.sum(1), kind="stable").astype(np.int16),
            "paths": [walk(sched, adj, rng) for _ in range(n_paths)],
        })
    return {"dataset": dataset, "split": split, "seed": seed, "n_paths": n_paths,
            "graphs": graphs}


# -- reading ------------------------------------------------------------------

def load_substates(data_root: str, dataset: str, split: str = "train") -> dict:
    return torch.load(substates_path(data_root, dataset, split), weights_only=False)


def adjacency(graph: dict, j: int, path: int = 0) -> np.ndarray:
    """(n, n) bool adjacency of subgraph j (the first j edges) of one saved walk."""
    A = np.zeros((graph["n"], graph["n"]), dtype=bool)
    e = graph["paths"][path]["edges"][:j]
    A[e[:, 0], e[:, 1]] = A[e[:, 1], e[:, 0]] = True
    return A


def level_subgraphs(graph: dict, path: int = 0) -> list:
    """[(timestep, j), ...] for the level-complete subgraphs, j > 0."""
    p = graph["paths"][path]
    return [(int(p["edges"][j - 1, 2]), int(j))
            for j in np.nonzero(p["level_complete"])[0] if j > 0]


def to_state(graph: dict, sched, j: int, path: int = 0) -> State:
    """Subgraph j as the MDP State: the parent's diagram with j edges served."""
    env = TopoEnv(sched)
    s = env.new()
    for u, v, _, is_cycle in graph["paths"][path]["edges"][:j].tolist():
        kind = GraphActionType.Cycle if is_cycle else GraphActionType.Merge
        s = env.step(s, GraphAction(kind, u, v))
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-root", default=str(Path(__file__).resolve().parents[1] / "data"))
    ap.add_argument("--splits", nargs="+", default=["train"],
                    help="splits to process (default: train only, so no held-out graph "
                         "is turned into a reference)")
    ap.add_argument("--paths", type=int, default=1,
                    help="walks saved per graph; more than one only adds in-between "
                         "subgraphs, the level-complete ones are the same in every walk")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="output file (one split only); default "
                    "<data-root>/<dataset>/processed/<split>_substates.pt")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if args.out and len(args.splits) != 1:
        ap.error("--out takes exactly one split")

    for split in args.splits:
        out = Path(args.out) if args.out else substates_path(args.data_root, args.dataset, split)
        if out.exists() and not args.overwrite:
            raise SystemExit(f"{out} exists; pass --overwrite to replace it")
        d = build(args.dataset, split, args.data_root, args.paths, args.seed)
        torch.save(d, out)
        E = np.array([len(g["paths"][0]["edges"]) for g in d["graphs"]])
        lv = np.array([p["level_complete"].sum() - 1 for g in d["graphs"] for p in g["paths"]])
        print(f"[substates] {args.dataset}/{split}: {len(E)} graphs, {args.paths} walk(s) each "
              f"-> {int((E + 1).sum()) * args.paths} subgraphs ({int(lv.sum())} level-complete, "
              f"{lv.mean():.1f} per walk; edges per graph {E.min()}..{E.max()}) -> {out}",
              flush=True)


if __name__ == "__main__":
    main()
