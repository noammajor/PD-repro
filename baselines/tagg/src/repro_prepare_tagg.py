"""repro: build TAGG's processed/ for one dataset (what TAGG otherwise does on first use).

    python src/repro_prepare_tagg.py --dataset comm20 --root $REPRO_DATA/baselines/comm20/tagg

<root>/raw/{train,val,test}.pt are the shared split's dense adjacency lists (repro/baselines/prepare_baseline_data.sh
links them there), so TAGG's SpectreGraphDataset.process() runs on exactly those graphs, in that order: one
Data per graph with the persistence landscape mu_G0 (L = 4, S = 16 -> dv = 64) of its degree-filtration
barcode; edgeless graphs are skipped, as in TAGG.
"""

import graph_tool as gt      # noqa: F401  -- must be imported before torch (libgomp conflict)
import argparse
import pathlib
import sys

SRC = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SRC.parent))
sys.path.insert(0, str(SRC))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--root", required=True)
    a = ap.parse_args()
    from datasets.spectre_dataset_tda import SpectreGraphDataset
    for split in ("train", "val", "test"):
        ds = SpectreGraphDataset(dataset_name=a.dataset, split=split, root=a.root)
        print(f"[prepare] tagg {a.dataset} {split:5s}: {len(ds)} graphs -> {a.root}/processed/{split}.pt", flush=True)


if __name__ == "__main__":
    main()
