"""Build extra benchmark datasets in the processed format filt_gfn already reads.

    python filt_gfn/scripts/prepare_datasets.py --out ../data \\
        --construct-data <ConStruct>/data

Writes <out>/<name>/processed/{train,val,test}.pt for each dataset: a (data, slices) pair of
plain dicts (x = a column of ones, edge_index = both directions, node indices local to each
graph), which filt_gfn.utils.dataset_utils.load_split unpacks like the ConStruct/PyG files.
Only torch, numpy and networkx are needed.

Graphs and splits follow ConStruct (baselines/ConStruct/ConStruct/datasets):
    tree      200 random trees, 64 nodes; the train/val/test lists of ConStruct's tree.pkl
    lobster   100 GRAN lobsters, 10-100 nodes; ConStruct's lobster.pkl: train = first 64 of its
              train list, val = the other 16, test = its 20 test graphs
    ego       757 3-hop ego networks of Citeseer (EDGE's Ego.pkl, downloaded); ConStruct's ego
              split: seed-0 permutation, first 80% train, last 20% test (val = the first 20%)
    proteins  D&D protein graphs with 100-500 nodes (SPECTRE's copy of DD, downloaded);
              seed-0 split, 20% test, then 80/20 train/val
    grid      2D grids, 10..19 x 10..19 (100 graphs, 100-361 nodes); the same seed-0 split
"""
import argparse
import os
import pickle
import urllib.request
from pathlib import Path

import networkx as nx
import numpy as np
import torch

EGO_URL = "https://raw.githubusercontent.com/tufts-ml/graph-generation-EDGE/main/graphs/Ego.pkl"
DD_URL = "https://raw.githubusercontent.com/KarolisMart/SPECTRE/main/data/DD"


def seed0_split(n):
    """SPECTRE/ConStruct split: 20% test, then 80/20 train/val of the rest, seed 0."""
    test_len = int(round(n * 0.2))
    train_len = int(round((n - test_len) * 0.8))
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(0)).tolist()
    return idx[:train_len], idx[train_len:n - test_len], idx[n - test_len:]


def save_split(graphs, path):
    """(data, slices) of plain dicts, the layout load_split unpacks."""
    xs, eis, xs_sl, ei_sl = [], [], [0], [0]
    for G in graphs:
        G = nx.convert_node_labels_to_integers(G)
        G.remove_edges_from(nx.selfloop_edges(G))
        n = G.number_of_nodes()
        e = np.array(list(G.edges()), dtype=np.int64).reshape(-1, 2)
        ei = np.concatenate([e, e[:, ::-1]]).T if len(e) else np.zeros((2, 0), np.int64)
        xs.append(torch.ones(n, 1))
        eis.append(torch.from_numpy(np.ascontiguousarray(ei)))
        xs_sl.append(xs_sl[-1] + n)
        ei_sl.append(ei_sl[-1] + ei.shape[1])
    data = {"x": torch.cat(xs), "edge_index": torch.cat(eis, dim=1)}
    slices = {"x": torch.tensor(xs_sl), "edge_index": torch.tensor(ei_sl)}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save((data, slices), path)


def fetch(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        urllib.request.urlretrieve(url, dest)
    return dest


def tree(a):
    d = pickle.load(open(Path(a.construct_data) / "tree" / "raw" / "tree.pkl", "rb"))
    return d["train"], d["val"], d["test"]


def lobster(a):
    d = pickle.load(open(Path(a.construct_data) / "lobster" / "raw" / "lobster.pkl", "rb"))
    return d["train"][:64], d["train"][64:80], d["test"]


def ego(a, out):
    gs = pickle.load(open(fetch(EGO_URL, out / "ego" / "raw" / "Ego.pkl"), "rb"))
    n = len(gs)
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(0)).tolist()
    tr, va = int(round(n * 0.8)), int(round(n * 0.2))
    return [gs[i] for i in idx[:tr]], [gs[i] for i in idx[:va]], [gs[i] for i in idx[tr:]]


def proteins(a, out):
    raw = out / "proteins" / "raw"
    for f in ["DD_A.txt", "DD_graph_indicator.txt"]:
        fetch(f"{DD_URL}/{f}", raw / f)
    edges = np.loadtxt(raw / "DD_A.txt", delimiter=",", dtype=np.int64) - 1
    gid = np.loadtxt(raw / "DD_graph_indicator.txt", dtype=np.int64)        # 1-based per node
    sizes = np.bincount(gid)
    keep = [g for g in range(1, len(sizes)) if 100 <= sizes[g] <= 500]
    first = np.concatenate([[0], np.cumsum(sizes[1:])])                     # first node of graph g at first[g-1]
    by_graph = {}
    for u, v in edges:
        by_graph.setdefault(gid[u], []).append((u, v))
    graphs = []
    for g in keep:
        G = nx.Graph()
        G.add_nodes_from(range(sizes[g]))
        G.add_edges_from((u - first[g - 1], v - first[g - 1]) for u, v in by_graph.get(g, []) if u != v)
        graphs.append(G)
    tr, va, te = seed0_split(len(graphs))
    return [graphs[i] for i in tr], [graphs[i] for i in va], [graphs[i] for i in te]


def grid(a):
    graphs = [nx.grid_2d_graph(i, j) for i in range(10, 20) for j in range(10, 20)]
    tr, va, te = seed0_split(len(graphs))
    return [graphs[i] for i in tr], [graphs[i] for i in va], [graphs[i] for i in te]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="data root, e.g. ../data")
    ap.add_argument("--construct-data", required=True, help="ConStruct's data/ folder (tree, lobster)")
    ap.add_argument("--datasets", nargs="+", default=["tree", "lobster", "ego", "proteins", "grid"])
    a = ap.parse_args()
    out = Path(a.out)
    makers = {"tree": lambda: tree(a), "lobster": lambda: lobster(a), "ego": lambda: ego(a, out),
              "proteins": lambda: proteins(a, out), "grid": lambda: grid(a)}
    for name in a.datasets:
        splits = makers[name]()
        for split, gs in zip(["train", "val", "test"], splits):
            save_split(gs, out / name / "processed" / f"{split}.pt")
        sizes = [G.number_of_nodes() for gs in splits for G in gs]
        edges = [G.number_of_edges() for gs in splits for G in gs]
        print(f"{name:9s} train {len(splits[0]):4d}  val {len(splits[1]):4d}  test {len(splits[2]):4d} | "
              f"nodes {min(sizes)}-{max(sizes)} (mean {np.mean(sizes):.0f}) | edges {min(edges)}-{max(edges)} "
              f"(mean {np.mean(edges):.0f}) -> {out / name / 'processed'}", flush=True)


if __name__ == "__main__":
    main()
