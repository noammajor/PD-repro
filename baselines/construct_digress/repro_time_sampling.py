"""repro: generation time per sample of a trained ConStruct / DiGress model (+ the TAGG module variants).

Called by repro/run_construct.sh and repro/run_digress.sh (--stage time) with the run's own config and
hyper-parameter overrides plus a `timing` block:

    python repro_time_sampling.py --config-name config_tagg +construct_tagg_experiment=comm20 <hp overrides> \
        ++timing.driver=train_construct_tagg ++timing.ckpt=<run>/checkpoints/<name>/epoch=2399.ckpt \
        ++timing.batch=64 ++timing.batches=2 ++timing.out=<run>/timing.json hydra.run.dir=<run>/timing_run

Protocol: the model is loaded with Lightning's DiscreteDenoisingDiffusion.load_from_checkpoint (the data
module and dataset infos are built exactly as the train driver builds them), then one untimed warm-up
sample_batch call (2 graphs), then `batches` calls of `batch` graphs each with torch.cuda.synchronize()
+ perf_counter around every call. Node counts: the "_tagg" variants condition every graph on one shared
test graph (its node count and its persistence landscape mu, cycling through the test split), as their
test path does; the plain variants draw node counts from the training distribution, as theirs does.
seconds_per_sample = summed call seconds / (batches * batch).
"""

from __future__ import annotations

import importlib
import json
import pathlib
import platform
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent                    # repro/baselines/construct_digress
for p in [ROOT, ROOT / "baselines" / "ConStruct", ROOT / "baselines" / "ConStruct" / "ConStruct"]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import hydra
import torch
from omegaconf import DictConfig


def _load(cls, ckpt, **kw):
    try:
        return cls.load_from_checkpoint(ckpt, **kw)
    except Exception as e:                     # a DDP-trained checkpoint may need a process group
        if "process group" not in str(e):
            raise
        import torch.distributed as dist
        dist.init_process_group("gloo", init_method="tcp://127.0.0.1:29534", rank=0, world_size=1)
        return cls.load_from_checkpoint(ckpt, **kw)


def _sync(cuda):
    if cuda:
        torch.cuda.synchronize()
    return time.perf_counter()


@hydra.main(version_base="1.3", config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    t = cfg.timing
    drv = importlib.import_module(str(t.driver))       # train_construct[_tagg] / train_digress[_tagg]
    dev = str(t.get("device", "auto"))
    if dev == "auto":
        dev = "cuda" if torch.cuda.is_available() else "cpu"
    cuda = dev == "cuda"
    torch.manual_seed(int(t.get("seed", 0)))

    from ConStruct.metrics.sampling_metrics import SamplingMetrics  # noqa: F401  (import order, as the drivers)
    root_path = drv._resolve_datadir(cfg)
    datamodule, dataset_infos = drv._build_datamodule(cfg, root_path)
    from diffusion_model_discrete import DiscreteDenoisingDiffusion
    model = _load(DiscreteDenoisingDiffusion, str(t.ckpt), map_location=dev, cfg=cfg,
                  dataset_infos=dataset_infos, val_sampling_metrics=None, test_sampling_metrics=None)
    model = model.to(dev).eval()
    model.print = lambda *a, **k: None                  # LightningModule.print wants a Trainer

    conditional = bool(cfg.model.get("use_tam", False))
    targets = []
    if conditional:
        ds = datamodule.test_dataset
        for i in range(len(ds)):
            d = ds[i]
            targets.append((int(d.num_nodes), d.mu))
    batch, batches = int(t.batch), int(t.batches)

    def call(k, b):
        if conditional:
            sel = [targets[(k * b + j) % len(targets)] for j in range(b)]
            n_nodes = [n for n, _ in sel]
            mu = torch.cat([m for _, m in sel], dim=0).to(dev)
        else:
            n_nodes = model.nodes_dist.sample_n(b, dev).tolist()
            mu = None
        t0 = _sync(cuda)
        model.sample_batch(n_nodes=n_nodes, number_chain_steps=model.number_chain_steps, batch_id=k,
                           keep_chain=0, save_final=0, test=True, mu=mu)
        return _sync(cuda) - t0

    with torch.no_grad():
        call(0, 2)                                       # warm-up, untimed
        secs = sum(call(k, batch) for k in range(batches))
    n = batch * batches
    hw = torch.cuda.get_device_name(0) if cuda else f"cpu ({platform.processor() or platform.machine()})"
    out = {"method": str(t.get("method", drv.__name__)), "dataset": str(cfg.dataset.name),
           "variant": "tagg" if conditional else "plain", "ckpt": str(t.ckpt), "hardware": hw, "device": dev,
           "batch": batch, "batches": batches, "n_samples": n, "seconds": secs, "seconds_per_sample": secs / n,
           "diffusion_steps": int(cfg.model.diffusion_steps),
           "protocol": "Lightning load_from_checkpoint; 1 untimed warm-up sample_batch (2 graphs); then `batches` "
                       "sample_batch calls of `batch` graphs, cuda-synchronised perf_counter around each call; "
                       + ("conditioned on shared test graphs (node count + mu), cycling" if conditional
                          else "node counts from the training distribution")}
    pathlib.Path(str(t.out)).write_text(json.dumps(out, indent=1))
    print(f"[time] {out['method']} {out['dataset']}: {secs / n:.4f} s/sample ({n} samples, batch {batch}) "
          f"on {hw} -> {t.out}", flush=True)


if __name__ == "__main__":
    main()
