"""Fixed wall-clock budget per held-out PD for a trained TAGG model (PD-conditional sampling).

Kept for reference (the time-to-k protocol of the paper); it needs the topo_gfn package (gflownet/topo_gfn,
on PYTHONPATH via common/common.sh's run_py) and is not called by run_tagg.sh, whose --stage time uses
src/repro_time_tagg.py.

    python src/time_to_k_tagg.py --run outputs/tagg/comm20 --dataset comm20 \
        --pd-data-root $REPRO_DATA --budget 100 --batch 64 --out <out dir>

The same protocol as the GFlowNet / CP-SAT / Algorithm 3 runs (topo_gfn/time_to_k.py
--fixed-budget), on the same held-out PDs: those of the shared test split under
--pd-data-root, NOT TAGG's own test split.  For every PD the model is conditioned on that
graph's homological feature vector mu_G0 (the persistence landscape TAGG trains with, built
here from the PD's own graph) and its node count, and generates --batch graphs per call until
--budget seconds of generation time are spent.  A generated graph counts when its degree-
filtration diagram equals the target's (the same check as the other methods, off the clock).

The model is rebuilt from the run's own .hydra/config.yaml and its newest last*.ckpt.  Many
of the shared test graphs are in TAGG's training split; each PD records whether it is
(`in_tagg_train`), so the two groups can be told apart.

Writes <out>/time_to_k/<dataset>_tagg_b<batch>_t<budget>_test.json (rewritten after every PD)
and the matching .graphs.jsonl with every compliant graph.
"""

import graph_tool as gt      # noqa: F401  -- must be imported before torch (libgomp conflict)
import argparse
import json
import pathlib
import sys
import time
import types

TAGG = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TAGG))
sys.path.insert(0, str(TAGG / "src"))

import networkx as nx
import numpy as np
import torch
from omegaconf import OmegaConf
from gudhi.representations import Landscape


def load_ckpt(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:                   # a DDP-trained checkpoint may need a process group
        if "process group" not in str(e):
            raise
        import torch.distributed as dist
        dist.init_process_group("gloo", init_method="tcp://127.0.0.1:29533", rank=0, world_size=1)
        return torch.load(path, map_location="cpu", weights_only=False)


def build_model(run, device):
    from src import utils                                        # noqa: F401
    from datasets.spectre_dataset_tda import SpectreGraphDataModule, SpectreDatasetInfos
    from metrics.abstract_metrics import TrainAbstractMetricsDiscrete
    from diffusion_model_discrete import DiscreteDenoisingDiffusion
    from diffusion.extra_features import DummyExtraFeatures, ExtraFeatures

    cfg = OmegaConf.load(run / ".hydra" / "config.yaml")
    ckpts = sorted(run.glob("checkpoints/*/last*.ckpt"), key=lambda p: p.stat().st_mtime)
    if not ckpts:
        raise SystemExit(f"no last*.ckpt under {run}/checkpoints")
    datamodule = SpectreGraphDataModule(cfg)
    infos = SpectreDatasetInfos(datamodule, cfg.dataset)
    extra = ExtraFeatures(cfg.model.extra_features, dataset_info=infos) \
        if cfg.model.extra_features is not None else DummyExtraFeatures()
    domain = DummyExtraFeatures()
    infos.compute_input_output_dims(datamodule=datamodule, extra_features=extra, domain_features=domain)
    model = DiscreteDenoisingDiffusion(cfg=cfg, dataset_infos=infos, train_metrics=TrainAbstractMetricsDiscrete(),
                                       sampling_metrics=None, visualization_tools=None,
                                       extra_features=extra, domain_features=domain)
    ck = load_ckpt(ckpts[-1])
    missing, unexpected = model.load_state_dict(ck["state_dict"], strict=False)
    bad = [k for k in missing if k.startswith("model.")]
    if bad:
        raise SystemExit(f"{ckpts[-1]}: network weights missing from the checkpoint: {bad[:5]}")
    train_keys = {nx.weisfeiler_lehman_graph_hash(nx.from_numpy_array(np.asarray(a)), iterations=4)
                  for a in torch.load(TAGG / cfg.dataset.datadir / "raw" / "train.pt", weights_only=False)}
    return model.to(device).eval(), ckpts[-1], ck.get("epoch"), train_keys


def mu_g0(G):
    """TAGG's conditioning vector for a graph: landscape of its finite degree-filtration barcode."""
    from datasets.TDA import get_barcode
    A = torch.tensor(nx.to_numpy_array(G, nodelist=range(G.number_of_nodes())), dtype=torch.float)
    bc = get_barcode(A)
    fin = bc[torch.isfinite(bc[:, 1])]
    return torch.Tensor(Landscape(num_landscapes=4, resolution=16).fit_transform([fin.numpy()]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="TAGG run dir (holds .hydra/ and checkpoints/)")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--pd-data-root", required=True, help="data root of the shared test split")
    ap.add_argument("--repo", default=str(TAGG.parent), help="optional parent of a PD-Graph-Gen/ folder holding topo_gfn; otherwise topo_gfn must be on PYTHONPATH")
    ap.add_argument("--split", default="test")
    ap.add_argument("--budget", type=float, required=True, help="seconds of generation time per PD")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--k", type=int, default=5, help="seconds_to_k is recorded for this k")
    ap.add_argument("--max-targets", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if (pathlib.Path(a.repo) / "PD-Graph-Gen").is_dir():          # else: topo_gfn on PYTHONPATH
        sys.path.insert(0, str(pathlib.Path(a.repo) / "PD-Graph-Gen"))
    from topo_gfn.time_to_k import diagram, load_pds, stats, time_pd

    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, ckpt, epoch, train_keys = build_model(pathlib.Path(a.run).resolve(), dev)
    pds = load_pds(a.dataset, a.split, a.pd_data_root)
    if a.max_targets:
        pds = pds[:a.max_targets]
    hw = (torch.cuda.get_device_name(0) if dev == "cuda" else "cpu") + f", batch {a.batch}"
    cuda = dev == "cuda"

    out_dir = pathlib.Path(a.out) / "time_to_k"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{a.dataset}_tagg_b{a.batch}_t{a.budget:g}_{a.split}"
    path, gpath = out_dir / f"{stem}.json", out_dir / f"{stem}.graphs.jsonl"
    gpath.write_text("")
    print(f"[time] {a.dataset}/{a.split}, tagg ({ckpt}, epoch {epoch}): {len(pds)} shared PDs, "
          f"{a.budget:g} s each, {hw}", flush=True)

    def make(G):
        n = G.number_of_nodes()
        vec = mu_g0(G).to(dev).expand(a.batch, -1)
        nn_ = torch.full((a.batch,), n, device=dev, dtype=torch.long)

        @torch.no_grad()
        def generate(attempt, left):
            data = types.SimpleNamespace(vectorization=vec)
            if cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            mols = model.sample_batch(0, a.batch, keep_chain=0, number_chain_steps=model.number_chain_steps,
                                      save_final=0, data=data, num_nodes=nn_)
            if cuda:
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            return dt, [nx.from_numpy_array((E > 0).numpy().astype(np.int64)) for _, E in mols]
        return generate

    per_target = []
    for i, pd in enumerate(pds):
        G = pd["G"]

        def on_graph(attempt, dt, spent, H, i=i):
            with open(gpath, "a") as fh:
                fh.write(json.dumps({"target": i, "attempt": attempt, "seconds": round(dt, 4),
                                     "at": round(spent, 4), "n": H.number_of_nodes(),
                                     "edges": sorted(map(sorted, H.edges()))}) + "\n")
        p = time_pd(make(G), diagram(G), a.k, a.budget, fixed=True, on_graph=on_graph)
        p = {"target": i, "n": G.number_of_nodes(), "edges": G.number_of_edges(),
             "in_tagg_train": nx.weisfeiler_lehman_graph_hash(G, iterations=4) in train_keys, **p}
        per_target.append(p)
        print(f"[time] PD {i:3d} n={p['n']:3d} |E|={p['edges']:4d} | {p['compliant']:5d} compliant in "
              f"{p['seconds_spent']:9.3f} s | {p['attempts']:6d} samples | distinct {p['distinct']}"
              f" | in TAGG train: {p['in_tagg_train']}", flush=True)
        reached = [q["seconds_to_k"] for q in per_target if q["reached_k"]]
        path.write_text(json.dumps({
            "dataset": a.dataset, "split": a.split, "method": "tagg", "hardware": hw, "run": str(a.run),
            "ckpt": str(ckpt), "ckpt_epoch": epoch, "batch": a.batch, "k": a.k, "max_seconds": a.budget,
            "fixed_budget": True, "seed": a.seed, "n_targets": len(pds), "targets_done": len(per_target),
            "targets_reached_k": len(reached), "seconds_to_k": stats(reached),
            "compliant_seconds_per_pd_mean": stats([q["compliant_seconds"]["mean"] for q in per_target
                                                    if q["compliant_seconds"]]),
            "attempts": int(sum(q["attempts"] for q in per_target)),
            "compliant": int(sum(q["compliant"] for q in per_target)),
            "per_target": per_target}, indent=1))

    got = [q["compliant"] for q in per_target]
    seen = [q for q in per_target if q["in_tagg_train"]]
    print(f"[time] {a.dataset} tagg: {sum(got)} compliant graphs in {a.budget:g} s per PD | PDs with none "
          f"{sum(g == 0 for g in got)}/{len(pds)} | {len(seen)} of the PDs are in TAGG's training split "
          f"({sum(q['compliant'] for q in seen)} of the graphs)", flush=True)
    print(f"[time] wrote {path}", flush=True)


if __name__ == "__main__":
    main()
