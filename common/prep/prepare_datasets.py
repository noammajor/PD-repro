"""Build the shared split <data>/<name>/processed/{train,val,test}.pt used by every method.

    python -m prep.prepare_datasets --out datasets [--datasets comm20 enzymes ...] [--force]

The builders behind every method's data (ConStruct's SpectreGraphDataset as baselines/dump_data.py
runs it, topo_gfn/scripts/prepare_datasets.py and pd_construct/prepare_qm9.py), with the raw
downloads built in. Only torch,
torch_geometric, numpy, networkx and pandas are needed (no ConStruct / hydra / rdkit).

  comm20   SPECTRE community_12_21_100.pt (100 graphs)  \\  ConStruct's split: torch.randperm(seed 1234),
  planar   SPECTRE planar_64_200.pt (200 graphs)          > 20 % test, 80/20 train/val of the rest; graphs
  sbm      SPECTRE sbm_200.pt (200 graphs)                |  kept in file order inside a split. File format:
  enzymes  TU ENZYMES (all 600 graphs, every node in id  /   ConStruct's processed InMemoryDataset collate
           order incl. isolated ones, 10 <= n <= 1000 -> 587)   (Data x / edge_index / edge_attr / n_nodes)
  tree     ConStruct repo data/tree/raw/tree.pkl: its train / val / test lists        \\ plain-dict format
  lobster  ConStruct repo data/lobster/raw/lobster.pkl: train[:64] / train[64:80] / test  / (x ones, edge_index)
  qm9      PyG / ConStruct raw QM9 (gdb9.sdf, gdb9.sdf.csv, uncharacterized.txt) -> prep.prepare_qm9
           with --test-distinct-pd (354 test targets; full test set in test_full.pt)

Raw files go to <data>/<name>/raw/ and are checked against the md5 of the copies our split was
built from (a mismatch is reported, not fatal unless --strict).
"""
from __future__ import annotations

import argparse
import hashlib
import os
import pickle
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import networkx as nx
import numpy as np
import torch

SPECTRE = "https://raw.githubusercontent.com/KarolisMart/SPECTRE/main/data/"
CONSTRUCT = "https://raw.githubusercontent.com/manuelmlmadeira/ConStruct/main/data/"
RAW = {   # name -> [(url, file name, md5 of the copy our split was built from, or None)]
    "comm20": [(SPECTRE + "community_12_21_100.pt", "community_12_21_100.pt", "f65aad9b658bbf75f26bd3ba890ac45b")],
    "planar": [(SPECTRE + "planar_64_200.pt", "planar_64_200.pt", "caeba99e188af435ec940a58788d675d")],
    "sbm": [(SPECTRE + "sbm_200.pt", "sbm_200.pt", "4967051b66164be8836070a79f3ad75f")],
    "enzymes": [("https://www.chrsmrrs.com/graphkerneldatasets/ENZYMES.zip", "ENZYMES.zip",
                 "2e68df873171893738566a7407f346c1")],
    "tree": [(CONSTRUCT + "tree/raw/tree.pkl", "tree.pkl", "a46071579754202da91ae02597670fec")],
    "lobster": [(CONSTRUCT + "lobster/raw/lobster.pkl", "lobster.pkl", "4639ed4ce2d8f42343fc4730e88d4040")],
    "qm9": [("https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/molnet_publish/qm9.zip", "qm9.zip",
             "ac30e79b1e9dec6f55b8bb3cb2bd3363"),
            ("https://ndownloader.figshare.com/files/3195404", "uncharacterized.txt",
             "a361887bacb427b8a0ce7903d92a53b4")],
}
QM9_MD5 = {"gdb9.sdf": "751288eafe8270b63e650a0671f43f92", "gdb9.sdf.csv": "0983f903562faa1d8f1db63d1dd87574"}
ALL = ["comm20", "enzymes", "planar", "sbm", "tree", "lobster", "qm9"]


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check(p, want, strict):
    if want is None:
        return
    got = md5(p)
    if got != want:
        msg = f"md5 of {p} is {got}, expected {want} (the file our split was built from)"
        if strict:
            raise SystemExit("error: " + msg)
        print("WARNING: " + msg, flush=True)
    else:
        print(f"  md5 ok  {p.name}", flush=True)


def fetch(url, dest: Path, want=None, strict=False):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print(f"  download {url} -> {dest}", flush=True)
        tmp = dest.with_name(dest.name + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": "python-urllib (repro prepare_data)"})
        with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(tmp, dest)
    check(dest, want, strict)
    return dest


def raw_files(name, out: Path, strict):
    return [fetch(u, out / name / "raw" / fn, m, strict) for u, fn, m in RAW[name]]


def tload(p):
    try:
        return torch.load(p, weights_only=False)
    except TypeError:
        return torch.load(p)


# ------------------------------------------------------------------ ConStruct format (comm20, planar, sbm, enzymes)
def construct_split(adjs):
    """ConStruct SpectreGraphDataset.download(): seed-1234 permutation, 20 % test, 80/20 train/val of
    the rest; a split keeps the graphs in their original order."""
    n = len(adjs)
    test_len = int(round(n * 0.2))
    train_len = int(round((n - test_len) * 0.8))
    val_len = n - train_len - test_len
    idx = torch.randperm(n, generator=torch.Generator().manual_seed(1234))
    tr, va, te = set(idx[:train_len].tolist()), set(idx[train_len:train_len + val_len].tolist()), \
        set(idx[train_len + val_len:].tolist())
    return ([a for i, a in enumerate(adjs) if i in tr], [a for i, a in enumerate(adjs) if i in va],
            [a for i, a in enumerate(adjs) if i in te])


def save_construct(adjs, path: Path):
    """ConStruct SpectreGraphDataset.process(): one Data per graph, InMemoryDataset.collate."""
    import torch_geometric
    from torch_geometric.data import InMemoryDataset
    data_list = []
    for adj in adjs:
        n = adj.shape[-1]
        edge_index, _ = torch_geometric.utils.dense_to_sparse(adj)
        data_list.append(torch_geometric.data.Data(
            x=torch.zeros(n, dtype=torch.long), edge_index=edge_index,
            edge_attr=torch.ones(edge_index.shape[-1], dtype=torch.long), n_nodes=n * torch.ones(1, dtype=torch.long)))
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(InMemoryDataset.collate(data_list), path)


def spectre_adjs(f: Path):
    adjs = tload(f)[0]                          # (adjs, eigvals, eigvecs, n_nodes, max_eig, min_eig, same, n_max)
    return [a.float() if hasattr(a, "float") else torch.as_tensor(a, dtype=torch.float) for a in adjs]


def enzymes_adjs(zf: Path):
    """TU ENZYMES, every graph with every node (isolated ones too) in node-id order, 10 <= n <= 1000."""
    d = zf.parent / "ENZYMES"
    if not (d / "ENZYMES_A.txt").exists():
        with zipfile.ZipFile(zf) as z:
            z.extractall(zf.parent)
    A = np.loadtxt(d / "ENZYMES_A.txt", delimiter=",").astype(int)
    gi = np.loadtxt(d / "ENZYMES_graph_indicator.txt", delimiter=",").astype(int)
    first = {}
    for v, g in enumerate(gi, start=1):
        first.setdefault(g, v)
    sizes = np.bincount(gi)
    gid_of_edge = gi[A[:, 0] - 1]
    adjs = []
    for g in range(1, gi.max() + 1):
        n = int(sizes[g])
        if not (10 <= n <= 1000):
            continue
        G = nx.Graph()
        G.add_nodes_from(range(n))
        G.add_edges_from((u - first[g], v - first[g]) for u, v in A[gid_of_edge == g])
        adjs.append(torch.Tensor(nx.to_numpy_array(G, nodelist=range(n))).fill_diagonal_(0))
    return adjs


# ------------------------------------------------------------------ plain-dict format (tree, lobster)
def save_plain(graphs, path: Path):
    """topo_gfn/scripts/prepare_datasets.py save_split: (data, slices) of plain dicts."""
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


def build(name, out: Path, strict=False):
    proc = out / name / "processed"
    if name == "qm9":
        files = raw_files(name, out, strict)
        raw = out / name / "raw"
        if not (raw / "gdb9.sdf").exists() or not (raw / "gdb9.sdf.csv").exists():
            with zipfile.ZipFile(files[0]) as z:
                z.extractall(raw)
        for fn, m in QM9_MD5.items():
            check(raw / fn, m, strict)
        from prep import prepare_qm9
        prepare_qm9.main(["--raw", str(raw), "--out", str(proc), "--test-distinct-pd"])
        return
    files = raw_files(name, out, strict)
    if name in ("comm20", "planar", "sbm", "enzymes"):
        adjs = spectre_adjs(files[0]) if name != "enzymes" else enzymes_adjs(files[0])
        splits = construct_split(adjs)
        for s, A in zip(("train", "val", "test"), splits):
            save_construct(A, proc / f"{s}.pt")
        sizes = [a.shape[0] for A in splits for a in A]
    else:
        d = pickle.load(open(files[0], "rb"))
        splits = (d["train"], d["val"], d["test"]) if name == "tree" else (d["train"][:64], d["train"][64:80], d["test"])
        for s, gs in zip(("train", "val", "test"), splits):
            save_plain(gs, proc / f"{s}.pt")
        sizes = [G.number_of_nodes() for gs in splits for G in gs]
    print(f"{name:8s} train {len(splits[0]):4d}  val {len(splits[1]):4d}  test {len(splits[2]):4d} | "
          f"nodes {min(sizes)}-{max(sizes)} -> {proc}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="data root ($REPRO_DATA)")
    ap.add_argument("--datasets", nargs="+", default=ALL)
    ap.add_argument("--force", action="store_true", help="rebuild even if processed/{train,val,test}.pt exist")
    ap.add_argument("--strict", action="store_true", help="a raw file with an unexpected md5 is an error")
    a = ap.parse_args(argv)
    out = Path(a.out)
    bad = [d for d in a.datasets if d not in ALL]
    if bad:
        ap.error(f"unknown dataset(s) {bad}; choose from {ALL}")
    for name in a.datasets:
        proc = out / name / "processed"
        if not a.force and all((proc / f"{s}.pt").exists() for s in ("train", "val", "test")):
            print(f"{name:8s} exists ({proc}), skipped (--force rebuilds)", flush=True)
            continue
        print(f"== {name}", flush=True)
        build(name, out, a.strict)


if __name__ == "__main__":
    sys.exit(main())
