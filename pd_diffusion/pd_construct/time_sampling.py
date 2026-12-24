"""Generation time per sample for a trained PD-ConStruct (PD-Diffusion).

    python -m pd_construct.time_sampling --run <dir> --dataset comm20 --data-root <data> \
        --n-samples 10 --backtrack 10 --final constructive --out <dir>/timing.json

Protocol (the one behind the paper's timing table):
  * the model is loaded once; ONE untimed warm-up call (1 target, 1 sample) in the same process, so
    the CUDA context, kernels and allocator are warm before the clock starts;
  * the timed part is bracketed by torch.cuda.synchronize() and time.perf_counter();
  * the run's own sampling settings (n samples per target, backtracking, temperature, final step,
    PD mask) on the first --targets test targets, batch --batch-size; host-side constructive steps
    and backtracking are part of this method's generation and stay inside the clock;
  * seconds_per_sample = time / (targets x n samples per target);
  * compliance is NOT checked here (timing only).
Writes one JSON object to --out.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import time

import torch


def now_sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def hardware(dev: str) -> str:
    if dev.startswith("cuda") and torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return f"cpu ({platform.processor() or platform.machine()}, {os.cpu_count()} threads)"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="last.ckpt")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--targets", type=int, default=20)
    ap.add_argument("--n-samples", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--backtrack", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--k-max", type=int, default=1)
    ap.add_argument("--property", default=None, choices=[None, "planar", "tree"])
    ap.add_argument("--final", default="auto", choices=["auto", "constructive", "free"])
    ap.add_argument("--pd-mask", action="store_true")
    ap.add_argument("--pd-mask-hard", action="store_true")
    ap.add_argument("--pd-mask-strength", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    from . import data as D
    from .model import PDConstruct

    dev = a.device
    torch.manual_seed(a.seed)
    model = PDConstruct.load_from_checkpoint(str(pathlib.Path(a.run) / a.ckpt), map_location=dev).to(dev)
    model.eval()
    items = D.load_split(a.data_root, a.dataset, a.split)
    T = min(a.targets, len(items))
    kw = dict(batch_size=a.batch_size, temperature=a.temperature, pd_mask=a.pd_mask or a.pd_mask_hard,
              pd_mask_cycles=True, pd_mask_strength=a.pd_mask_strength, pd_mask_anneal=True,
              pd_mask_hard=a.pd_mask_hard, pd_mask_continue=False, k_max=a.k_max, backtrack=a.backtrack,
              property=a.property, seed=a.seed, progress=False, final=a.final)
    with torch.no_grad():
        model.sample(items[:1], 1, **kw)                                  # warm-up, untimed
        t0 = now_sync()
        roll = model.sample(items[:T], a.n_samples, **kw)
        dt = now_sync() - t0
    n = sum(len(r) for r in roll)
    done = sum(bool(x.get("complete")) for r in roll for x in r)
    rec = {"method": "pd_construct", "dataset": a.dataset, "run": str(a.run), "hardware": hardware(dev),
           "device": dev, "batch": a.batch_size, "targets": T, "n_samples_per_target": a.n_samples,
           "n_samples": n, "seconds": dt, "seconds_per_sample": dt / max(1, n),
           "complete_in_timing_run": done,
           "flags": {"backtrack": a.backtrack, "final": a.final, "pd_mask": a.pd_mask,
                     "pd_mask_hard": a.pd_mask_hard, "temperature": a.temperature, "k_max": a.k_max,
                     "property": a.property}}
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print("[time]", json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
