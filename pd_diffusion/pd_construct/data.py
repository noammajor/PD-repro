"""The GFlowNet's split files as dense, PD-annotated batches.

Every method in the comparison reads data/<name>/processed/{train,val,test}.pt (a (data, slices)
pair with x one row per node and edge_index both directions). Vertices are relabelled by
ascending degree here, which is the GFlowNet schedule's numbering: vertex v then has target
degree f(v) = sched.node_time[v], and the projector and the masked loss need no
permutation. The model is permutation-equivariant, so the relabelling changes nothing else.
"""
from __future__ import annotations

import pathlib
from dataclasses import dataclass

import numpy as np
import torch

from . import pd_utils


@dataclass
class GraphItem:
    adj: np.ndarray            # (n, n) bool, schedule order (ascending degree)
    pd0: list
    pd1: list
    sched: object              # topo_gfn.actions.PDSchedule
    # typed datasets only (molecules, ConStruct's encoding), in the same schedule order as adj;
    # None on structure-only datasets, whose code path is then exactly the untyped one
    atom: np.ndarray | None = None     # (n,) element id
    charge: np.ndarray | None = None   # (n,) charge class; None when charges are not modelled (DiGress)
    bond: np.ndarray | None = None     # (n, n) bond order, 0 = no bond; nonzero exactly where adj

    @property
    def typed(self) -> bool:
        return self.atom is not None

    @property
    def n(self) -> int:
        return int(self.adj.shape[0])

    @property
    def m(self) -> int:
        return int(self.adj.sum()) // 2

    @property
    def f(self) -> np.ndarray:
        return self.sched.node_time

    @property
    def K(self) -> int:
        return int(self.sched.n)


def item_from_adj(adj, atom=None, charge=None, bond=None) -> GraphItem:
    """Types, when given, are permuted with the graph so they stay attached to their vertices."""
    A = np.asarray(adj) != 0
    perm = np.argsort(A.sum(1), kind="stable")
    A = A[np.ix_(perm, perm)]
    pd0, pd1 = pd_utils.degree_pd(A)
    typed = {}
    if atom is not None:
        typed = {"atom": np.asarray(atom)[perm], "bond": np.asarray(bond)[np.ix_(perm, perm)],
                 "charge": None if charge is None else np.asarray(charge)[perm]}
    return GraphItem(adj=A, pd0=pd0, pd1=pd1, sched=pd_utils.schedule_from_pd(pd0, pd1), **typed)


def item_from_pd(pd0, pd1) -> GraphItem:
    """A target with no source graph (generation from a diagram alone): adj is empty."""
    sched = pd_utils.schedule_from_pd(pd0, pd1)
    n = sched.num_nodes
    return GraphItem(adj=np.zeros((n, n), dtype=bool), pd0=sorted(pd0), pd1=sorted(pd1), sched=sched)


def load_split(data_root, name: str, split: str, max_nodes: int | None = None) -> list[GraphItem]:
    path = pathlib.Path(data_root) / name / "processed" / f"{split}.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path}: the shared split file (build it with prepare_data.sh)")
    try:
        data, slices = torch.load(path, weights_only=False)
    except TypeError:                      # torch < 2.0 has no weights_only
        data, slices = torch.load(path)
    xs, es = slices["x"].tolist(), slices["edge_index"].tolist()
    ei_all = data["edge_index"]
    # typed files (prepare_qm9.py) also carry atom / edge_attr (and charge if modelled); plain
    # files load as before
    typed = all(k in data for k in ("atom", "edge_attr"))
    has_charge = typed and "charge" in data
    items = []
    for i in range(len(xs) - 1):
        n = xs[i + 1] - xs[i]
        if max_nodes and n > max_nodes:
            continue
        ei = ei_all[:, es[i]:es[i + 1]].numpy()
        A = np.zeros((n, n), dtype=bool)
        A[ei[0], ei[1]] = True
        A = A | A.T
        np.fill_diagonal(A, False)
        if typed:
            B = np.zeros((n, n), dtype=np.int64)
            B[ei[0], ei[1]] = data["edge_attr"][es[i]:es[i + 1]].numpy()
            B = np.maximum(B, B.T)
            items.append(item_from_adj(A, data["atom"][xs[i]:xs[i + 1]].numpy(),
                                       data["charge"][xs[i]:xs[i + 1]].numpy() if has_charge else None, B))
        else:
            items.append(item_from_adj(A))
    return items


@dataclass
class DatasetStats:
    max_n_nodes: int
    K_max: int                 # largest degree over the splits: one-hot size and stage padding
    edge_marginal: float       # mean m / M over the training graphs
    n_train: int
    node_counts: np.ndarray    # histogram of n over train+val+test (index = n)
    # typed datasets: ConStruct's marginals over the training set (None when untyped)
    atom_marginals: list | None = None     # per element, over nodes
    charge_marginals: list | None = None   # per charge class, over nodes (None: not modelled)
    order_marginals: list | None = None    # per bond order 1..O, over EDGES only
    # sum m / sum M over the training graphs: DiGress's edge marginal (its edge_counts pools every
    # pair of every training graph), used by the typed digress arm. edge_marginal averages per graph.
    edge_marginal_pooled: float | None = None

    @staticmethod
    def of(splits: dict, n_atom: int = 4, n_charge: int = 3, n_order: int = 3) -> "DatasetStats":
        allit = [it for L in splits.values() for it in L]
        n_max = max(it.n for it in allit)
        K = max(it.K for it in allit)
        tr = splits["train"]
        p = float(np.mean([it.m / max(1, it.n * (it.n - 1) // 2) for it in tr]))
        hist = np.bincount([it.n for it in allit], minlength=n_max + 1)
        pooled = float(sum(it.m for it in tr) / max(1, sum(it.n * (it.n - 1) // 2 for it in tr)))
        typed = {}
        if tr[0].typed:
            at = np.bincount(np.concatenate([it.atom for it in tr]), minlength=n_atom)
            bo = np.bincount(np.concatenate([it.bond[np.triu(it.adj, 1)] for it in tr]) - 1, minlength=n_order)
            typed = {"atom_marginals": (at / at.sum()).tolist(), "order_marginals": (bo / bo.sum()).tolist()}
            if tr[0].charge is not None:
                ch = np.bincount(np.concatenate([it.charge for it in tr]), minlength=n_charge)
                typed["charge_marginals"] = (ch / ch.sum()).tolist()
        return DatasetStats(max_n_nodes=n_max, K_max=K, edge_marginal=p, n_train=len(tr), node_counts=hist,
                            edge_marginal_pooled=pooled, **typed)


class PDGraphDataset(torch.utils.data.Dataset):
    def __init__(self, items: list[GraphItem]):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate(items: list[GraphItem], K_max: int, n_max: int | None = None) -> dict:
    """Dense batch. E (bs, n, n) float {0,1}; node_mask (bs, n); f (bs, n) long (0 on padding);
    deaths (bs, K_max+1, K_max+1) and cycles (bs, K_max+1) long (zero-padded schedules);
    m (bs,) long; K (bs,) long; items: the GraphItem list (python side: states, PDs).
    Typed items add X (bs, n) long element ids, B (bs, n, n) long bond order and, when charges are
    modelled, C (bs, n) long charge ids."""
    bs = len(items)
    n = n_max or max(it.n for it in items)
    E = torch.zeros(bs, n, n)
    mask = torch.zeros(bs, n, dtype=torch.bool)
    f = torch.zeros(bs, n, dtype=torch.long)
    deaths = torch.zeros(bs, K_max + 1, K_max + 1, dtype=torch.long)
    cycles = torch.zeros(bs, K_max + 1, dtype=torch.long)
    m = torch.zeros(bs, dtype=torch.long)
    K = torch.zeros(bs, dtype=torch.long)
    for i, it in enumerate(items):
        E[i, :it.n, :it.n] = torch.from_numpy(it.adj.astype(np.float32))
        mask[i, :it.n] = True
        f[i, :it.n] = torch.from_numpy(it.f.astype(np.int64))
        k = it.K
        deaths[i, :k + 1, :k + 1] = torch.from_numpy(it.sched.deaths.astype(np.int64))
        cycles[i, :k + 1] = torch.from_numpy(it.sched.cycles.astype(np.int64))
        m[i] = it.sched.num_edges
        K[i] = k
    out = {"E": E, "node_mask": mask, "f": f, "deaths": deaths, "cycles": cycles, "m": m, "K": K,
           "items": items}
    if items[0].typed:
        X = torch.zeros(bs, n, dtype=torch.long)
        B = torch.zeros(bs, n, n, dtype=torch.long)
        for i, it in enumerate(items):
            X[i, :it.n] = torch.from_numpy(it.atom)
            B[i, :it.n, :it.n] = torch.from_numpy(it.bond)
        out.update(X=X, B=B)
        if items[0].charge is not None:
            C = torch.zeros(bs, n, dtype=torch.long)
            for i, it in enumerate(items):
                C[i, :it.n] = torch.from_numpy(it.charge)
            out["C"] = C
    return out


def make_loader(items, K_max, batch_size, shuffle, n_max=None, **kw):
    return torch.utils.data.DataLoader(PDGraphDataset(items), batch_size=batch_size, shuffle=shuffle,
                                       collate_fn=lambda b: collate(b, K_max, n_max), **kw)
