"""Generation time per sample of a trained TAGG model, PD-conditional (run_tagg.sh --stage time).

    python src/repro_time_tagg.py --run <run dir> --dataset comm20 --pd-data-root $REPRO_DATA \
        --batch 64 --batches 2 --out <run dir>/timing.json

The protocol behind the paper's TAGG timing rows:
the model is rebuilt from the run's .hydra/config.yaml and its newest last*.ckpt (time_to_k_tagg.build_model);
the conditioning targets are the shared test split's graphs ($REPRO_DATA/<dataset>/processed/test.pt), each
giving its persistence landscape mu_G0 and node count. One untimed warm-up call (2 samples), then --batches
calls of --batch samples each (target i for call i, cycling), torch.cuda.synchronize() + perf_counter around
the timed loop. seconds_per_sample = timed seconds / (batches * batch). Off-the-clock: nothing.
"""

import graph_tool as gt      # noqa: F401  -- must be imported before torch (libgomp conflict)
import argparse
import json
import pathlib
import platform
import sys
import time
import types

SRC = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SRC.parent))
sys.path.insert(0, str(SRC))

import networkx as nx
import torch


def now_sync(cuda):
    if cuda:
        torch.cuda.synchronize()
    return time.perf_counter()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="TAGG run dir (holds .hydra/config.yaml and checkpoints/)")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--pd-data-root", required=True, help="data root of the shared split ($REPRO_DATA)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--batches", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--out", required=True, help="timing.json to write")
    a = ap.parse_args()

    import time_to_k_tagg as T                                    # build_model, mu_g0
    from datasets.spectre_dataset_tda import load_gfn_split

    dev = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    cuda = dev == "cuda"
    torch.manual_seed(a.seed)
    model, ckpt, epoch, _ = T.build_model(pathlib.Path(a.run).resolve(), dev)
    split_file = pathlib.Path(a.pd_data_root) / a.dataset / "processed" / f"{a.split}.pt"
    graphs = [nx.from_numpy_array(adj.numpy()) for adj in load_gfn_split(str(split_file))]
    graphs = [G for G in graphs if G.number_of_edges() > 0]      # TAGG skips edgeless graphs too

    def call(G, batch):
        vec = T.mu_g0(G).to(dev).expand(batch, -1)
        nn_ = torch.full((batch,), G.number_of_nodes(), device=dev, dtype=torch.long)
        return model.sample_batch(0, batch, keep_chain=0, number_chain_steps=model.number_chain_steps,
                                  save_final=0, data=types.SimpleNamespace(vectorization=vec), num_nodes=nn_)

    with torch.no_grad():
        call(graphs[0], 2)                                        # warm-up, untimed
        t0 = now_sync(cuda)
        for i in range(a.batches):
            call(graphs[i % len(graphs)], a.batch)
        dt = now_sync(cuda) - t0
    n = a.batches * a.batch
    hw = torch.cuda.get_device_name(0) if cuda else f"cpu ({platform.processor() or platform.machine()})"
    out = {"method": "tagg", "dataset": a.dataset, "split": a.split, "run": str(a.run), "ckpt": str(ckpt),
           "ckpt_epoch": epoch, "hardware": hw, "device": dev, "batch": a.batch, "batches": a.batches,
           "n_samples": n, "seconds": dt, "seconds_per_sample": dt / n,
           "protocol": "1 untimed warm-up call (2 samples), then `batches` sample_batch calls of `batch` "
                       "PD-conditional samples (shared test targets, cycling); cuda-synchronised perf_counter "
                       "around the timed loop"}
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"[time] tagg {a.dataset}: {dt / n:.4f} s/sample ({n} samples, batch {a.batch}) on {hw} -> {a.out}",
          flush=True)


if __name__ == "__main__":
    main()
