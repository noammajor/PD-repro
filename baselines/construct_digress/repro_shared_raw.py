"""repro: the shared split as dense adjacency lists, the raw/ that TAGG, ConStruct and DiGress read.

    python repro_shared_raw.py --data-root $REPRO_DATA --dataset comm20

Input : <data-root>/<ds>/processed/{train,val,test}.pt, the shared split every method uses (a PyG
        (data, slices) pair: collated Data objects, or plain dicts for tree / lobster / qm9 ...).
Output: <data-root>/baselines/<ds>/raw/{train,val,test}.pt, each a list of float (n, n) 0/1 adjacency
        tensors in the split's own graph order (no self loops), plus
        <data-root>/baselines/<ds>/tagg/raw      -> ../raw   (TAGG data dir)
        <data-root>/baselines/<ds>/construct/raw -> ../raw   (ConStruct / DiGress data dir)

How our runs got the same thing: dump_data.py wrote <repo>/data/<ds>/raw/{split}.pt
(dense adjacency lists, ConStruct's seed-1234 split) and processed/ from it, and that processed/ IS the
shared split for comm20 / enzymes / planar / sbm. TAGG's best comm20 / enzymes / planar runs read a data
dir whose raw/ was a symlink to that raw/; its sbm / tree / lobster runs rebuilt the same lists from the
shared processed/{split}.pt (TAGG's load_gfn_split). We checked that both give identical tensors
(comm20, enzymes). So: if <data-root>/<ds>/raw/{split}.pt exist and equal the adjacency of
processed/{split}.pt, baselines/<ds>/raw is a symlink to them (as in our runs); otherwise the lists are
written from processed/ with load_gfn_split's recipe. All symlinks are relative.
"""

import argparse
import os
import pathlib

import torch

SPLITS = ("train", "val", "test")


def adjs_from_processed(path):
    """TAGG's load_gfn_split (src/datasets/spectre_dataset_tda.py), unchanged."""
    data, slices = torch.load(path, weights_only=False)
    xs, es = slices["x"].tolist(), slices["edge_index"].tolist()
    ei_all = data["edge_index"]
    adjs = []
    for i in range(len(xs) - 1):
        adj = torch.zeros(xs[i + 1] - xs[i], xs[i + 1] - xs[i])
        ei = ei_all[:, es[i]:es[i + 1]]
        adj[ei[0], ei[1]] = 1
        adj.fill_diagonal_(0)
        adjs.append(adj)
    return adjs


def same(a_list, b_list):
    if not isinstance(b_list, (list, tuple)) or len(a_list) != len(b_list):
        return False
    for a, b in zip(a_list, b_list):
        if not torch.is_tensor(b) or a.shape != b.shape or not torch.equal(a, b.float()):
            return False
    return True


def relink(link, target):
    link = pathlib.Path(link)
    if link.is_symlink() or link.is_file():
        link.unlink()
    elif link.is_dir():
        raise SystemExit(f"{link} is a real directory; remove it to rebuild (it should be a symlink)")
    link.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(target, link)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--force", action="store_true", help="rebuild baselines/<ds>/raw even if present")
    a = ap.parse_args()
    root = pathlib.Path(a.data_root)
    shared = root / a.dataset
    base = root / "baselines" / a.dataset
    raw = base / "raw"
    for s in SPLITS:
        if not (shared / "processed" / f"{s}.pt").exists():
            raise SystemExit(f"{shared}/processed/{s}.pt missing: run  bash repro/prepare_data.sh  first")

    adjs = {s: adjs_from_processed(shared / "processed" / f"{s}.pt") for s in SPLITS}
    n_empty = {s: sum(int(A.sum() == 0) for A in adjs[s]) for s in SPLITS}
    if a.force or not all((raw / f"{s}.pt").exists() for s in SPLITS) or \
            not all(same(adjs[s], torch.load(raw / f"{s}.pt", weights_only=False)) for s in SPLITS):
        shared_raw = shared / "raw"
        if all((shared_raw / f"{s}.pt").exists() for s in SPLITS) and \
                all(same(adjs[s], torch.load(shared_raw / f"{s}.pt", weights_only=False)) for s in SPLITS):
            relink(raw, os.path.join("..", "..", a.dataset, "raw"))
            how = f"symlink -> {shared_raw} (identical to processed/)"
        else:
            if raw.is_symlink():
                raw.unlink()
            raw.mkdir(parents=True, exist_ok=True)
            for s in SPLITS:
                torch.save(adjs[s], raw / f"{s}.pt")
            how = "written from processed/ (load_gfn_split)"
    else:
        how = "present, identical to processed/ (kept)"
    relink(base / "tagg" / "raw", os.path.join("..", "raw"))
    relink(base / "construct" / "raw", os.path.join("..", "raw"))
    sizes = " / ".join(str(len(adjs[s])) for s in SPLITS)
    print(f"[baseline-data] {a.dataset}: raw adjacency lists train/val/test = {sizes}: {how}", flush=True)
    if any(n_empty.values()):
        print(f"[baseline-data] {a.dataset}: WARNING edgeless graphs per split {n_empty}: TAGG skips them "
              f"(no barcode), so its test arm then has fewer targets than the shared split", flush=True)


if __name__ == "__main__":
    main()
