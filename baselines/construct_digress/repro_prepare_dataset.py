"""Build the ConStruct / DiGress data dir of one dataset from the shared split.

    python repro_prepare_dataset.py --dataset comm20 --root $REPRO_DATA/baselines/comm20/construct

<root>/raw/{train,val,test}.pt must already hold the shared split's dense adjacency lists
(repro_shared_raw.py writes them; baselines/prepare_baseline_data.sh runs both). This then runs the two
preparation steps behind our runs, on that root instead of <repo>/data/<ds>:

  1. dump_data.py           ConStruct's SpectreGraphDataset.process() for train / val / test
                            -> processed/{split}.pt, {split}_n.pickle, {split}_atom_types.npy,
                               {split}_bond_types.npy, {split}_degrees.pickle
                            (raw/ exists, so ConStruct's own download + seed-1234 split never runs)
  2. scripts/precompute_mu.py  persistence landscapes of every graph (num_landscapes 5, resolution 100
                            -> tam_mu_dim 1000), the TAM conditioning vectors and PDM targets
                            -> processed/mu_{train,val,test}.npy, mu_mean.npy

Graph order is the shared split's everywhere, so mu_<split>[i] belongs to graph i of that split.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent                    # repro/baselines/construct_digress
for p in [ROOT, ROOT / "baselines" / "ConStruct", ROOT / "baselines" / "ConStruct" / "ConStruct"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import networkx as nx
import torch

SPLITS = ("train", "val", "test")


def load_graphs(pt_path):
    """ConStruct's processed {split}.pt -> list of nx.Graph (as scripts/precompute_mu.py)."""
    data, meta = torch.load(pt_path, weights_only=False)
    xo, eo = meta["x"], meta["edge_index"]
    ei_all = data["edge_index"] if isinstance(data, dict) else data.edge_index
    graphs = []
    for g in range(len(xo) - 1):
        n = int(xo[g + 1] - xo[g])
        ei = ei_all[:, int(eo[g]):int(eo[g + 1])]
        G = nx.Graph()
        G.add_nodes_from(range(n))
        G.add_edges_from((u, v) for u, v in zip(ei[0].tolist(), ei[1].tolist()) if u < v)
        graphs.append(G)
    return graphs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--root", required=True, help="the data dir (holds raw/)")
    ap.add_argument("--num-landscapes", type=int, default=5)
    ap.add_argument("--resolution", type=int, default=100)
    ap.add_argument("--force", action="store_true", help="recompute mu_*.npy even if present")
    a = ap.parse_args()
    root = pathlib.Path(a.root).resolve()
    for s in SPLITS:
        if not (root / "raw" / f"{s}.pt").exists():
            raise SystemExit(f"{root}/raw/{s}.pt missing: run  bash repro/baselines/prepare_baseline_data.sh")

    # 1. ConStruct processing (dump_data.py's _dump_spectre, with our root)
    from ConStruct.datasets.spectre_dataset import SpectreGraphDataset
    from ConStruct.datasets.dataset_utils import RemoveYTransform
    for s in SPLITS:
        ds = SpectreGraphDataset(dataset_name=a.dataset, split=s, root=str(root), fraction=1.0,
                                 transform=RemoveYTransform())
        print(f"[prepare] {a.dataset} {s:5s}: {len(ds)} graphs -> {root}/processed/{s}.pt", flush=True)

    # 2. persistence landscapes (scripts/precompute_mu.py, with our root)
    from topo_gen.pdm_utils import graph_mu
    out = root / "processed"
    dim = 2 * a.num_landscapes * a.resolution
    if not a.force and all((out / f"mu_{s}.npy").exists() for s in SPLITS) and (out / "mu_mean.npy").exists():
        print(f"[prepare] {a.dataset}: mu_*.npy present, kept (--force recomputes)")
        return
    mu_train = None
    for s in SPLITS:
        graphs = load_graphs(out / f"{s}.pt")
        mu = np.zeros((len(graphs), dim), dtype=np.float32)
        t0 = time.time()
        for i, G in enumerate(graphs):
            mu[i] = graph_mu(G, num_landscapes=a.num_landscapes, resolution=a.resolution)
        np.save(out / f"mu_{s}.npy", mu)
        print(f"[prepare] {a.dataset} mu_{s}.npy {mu.shape} ({time.time() - t0:.1f} s)", flush=True)
        if s == "train":
            mu_train = mu
    np.save(out / "mu_mean.npy", mu_train.mean(axis=0))
    print(f"[prepare] {a.dataset} mu_mean.npy ({dim},) -> {out}", flush=True)


if __name__ == "__main__":
    main()
