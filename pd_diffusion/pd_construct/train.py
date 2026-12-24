"""Train PD-ConStruct on one dataset.

    python -m pd_construct.train --dataset comm20 --data-root ../data --version hard --out runs/pdc_comm20_hard

Resumes from <out>/last.ckpt when it exists (model, optimiser, epoch). Writes <out>/stats.json
(dataset statistics the sampler needs) and <out>/args.json.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import ModelCheckpoint

from . import data as D
from .balance import BALANCE_REV
from .conditioning import resolve_cond_pairing
from .model import PDConstruct, default_cfg


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--version", choices=["hard", "soft"], default="hard")
    ap.add_argument("--locality", type=float, default=0.0,
                    help="switch noise: re-insert a fired edge with probability proportional to "
                         "(1 + common neighbours)^locality instead of uniformly; 0 = uniform")
    ap.add_argument("--noise", choices=["switch", "construct", "digress", "degswap"], default="switch",
                    help="switch: edge switching, edge count preserved (ours); construct: "
                         "ConStruct's edge-absorbing chain used unmodified (ablation); "
                         "digress: the same per-pair chain as switch but with the edge count left "
                         "free, i.e. DiGress's marginal transition on edges; degswap: "
                         "degree-preserving double-edge swaps, every degree exact at every step "
                         "(noise_degswap)")
    ap.add_argument("--projector", choices=["none", "capacity"], default="none",
                    help="capacity: keep deg <= target degree at every step of both processes")
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--T", type=int, default=500, help="diffusion steps")
    ap.add_argument("--n-layers", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--gamma", type=float, default=1.0, help="soft version: weight of the bottleneck surrogate")
    ap.add_argument("--guidance", default="none", choices=["none", "tam"],
                    help="tam swaps the denoiser for TAGG's TAM transformer, fed with OUR "
                         "diagram conditioning rather than their persistence landscape, so only the "
                         "architecture differs across the grid's guidance axis. Hard masks are a "
                         "sampling-time choice (--pd-mask), not a value of this flag")
    ap.add_argument("--compliance-loss", default="", choices=["", "pdm"],
                    help="add TAGG's PDM loss (imported from their tree). The other three "
                         "compliance losses are selected by --version/--gamma: none (soft, gamma 0), "
                         "bottleneck (soft, gamma > 0), legal-move (hard)")
    ap.add_argument("--gamma-pdm", type=float, default=1.0, help="weight of the PDM loss")
    ap.add_argument("--lambda-mask", type=float, default=1.0, help="hard version: weight of the legal-move loss")
    ap.add_argument("--balance-mode", default="value", choices=("value", "grad"),
                    help="what --balance equalises. 'grad' matches each compliance term's "
                         "GRADIENT norm to CE's at the shared logits, so gamma = 1 means the term "
                         "pushes the logits as hard as the data likelihood -- use this. 'value' "
                         "matches magnitudes instead and is kept only to reproduce the runs made "
                         "with it, where the bottleneck term came out inert and pdm destructive at "
                         "near-identical effective weights (see balance.py).")
    ap.add_argument("--balance", type=float, default=0.0, metavar="BETA",
                    help="rescale every compliance term to CE's magnitude, so --gamma / "
                         "--gamma-pdm / --lambda-mask become weights RELATIVE to the data "
                         "likelihood and are comparable across losses and datasets. The value is "
                         "the EMA rate for each term's running magnitude (0.01 is a good default); "
                         "0 disables it and reproduces the unbalanced objective exactly.")
    ap.add_argument("--balance-clip", type=float, default=10.0, metavar="FACTOR",
                    help="--balance-mode grad: a batch's gradient ratio enters the running scale "
                         "clipped to within this factor of it, so one batch with a near-zero term "
                         "gradient cannot set the scale (balance.py, revision 2); 0 = no clipping")
    ap.add_argument("--cond-pairing", action=argparse.BooleanOptionalAction, default=None,
                    help="condition on the diagram's birth-death PAIRING (the deaths matrix and its "
                         "residual in the global feature), which makes the conditioning injective "
                         "on diagrams; without it two diagrams with equal degrees, deaths per stage "
                         "and cycles per stage are indistinguishable (conditioning.py). It changes "
                         "the input dimensions. Default: on for a new run, and the checkpoint's own "
                         "setting when --out already holds one. --no-cond-pairing trains the "
                         "conditioning of the runs made before this flag existed")
    ap.add_argument("--q", type=float, default=10.0, help="order of the q-Wasserstein matching in the surrogate")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-nodes", type=int, default=0, help="drop training graphs larger than this (0 = keep all)")
    ap.add_argument("--max-train", type=int, default=0, help="use only this many training graphs (smoke)")
    ap.add_argument("--ckpt-every", type=int, default=10)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args(argv)


def checkpoint_cfg(path) -> dict:
    """The cfg a checkpoint's model was built with (Lightning stores PDConstruct's cfg and stats
    as hyper_parameters); {} when it carries none."""
    try:
        ck = torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:                      # torch < 2.0 has no weights_only
        ck = torch.load(str(path), map_location="cpu")
    return dict((ck.get("hyper_parameters") or {}).get("cfg") or {})


def reconcile_with_run_dir(a, out: pathlib.Path):
    """Settle the two settings that must agree with what --out already holds, BEFORE args.json is
    rewritten. Sets a.cond_pairing (bool) and a.balance_rev (int).

    cond_pairing changes the input dimensions, so a resumed run keeps its checkpoint's (a cfg
    without the key is a checkpoint from before the flag: False) and an explicit request for the
    other one stops here instead of failing later in the strict state-dict load.
    balance_rev records which balancer revision the run STARTED under: a run begun before revision
    2 and continued now trained partly with the corrupted scale, and stays marked 1."""
    resume = out / "last.ckpt"
    resumed_cfg = checkpoint_cfg(resume) if resume.exists() else None
    asked = a.cond_pairing
    try:
        a.cond_pairing = resolve_cond_pairing(asked, resumed_cfg)
    except ValueError as e:
        raise SystemExit(f"[resume] {resume}: {e}")
    a.balance_rev = BALANCE_REV
    if resumed_cfg is not None:
        if asked is None:
            print(f"[resume] continuing with the checkpoint's conditioning: cond_pairing={a.cond_pairing}",
                  flush=True)
        try:
            prev = json.loads((out / "args.json").read_text())
        except (OSError, ValueError):
            prev = {}
        a.balance_rev = int(prev.get("balance_rev", 1))
        if a.balance > 0 and a.balance_rev != BALANCE_REV:
            print(f"[resume] this run started under balance_rev {a.balance_rev} and continues with "
                  f"the revision-{BALANCE_REV} balancer; args.json keeps balance_rev {a.balance_rev} "
                  f"(a mixed run, not a revision-{BALANCE_REV} one)", flush=True)
    return a


def main(argv=None):
    a = parse(argv)
    pl.seed_everything(a.seed)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    reconcile_with_run_dir(a, out)
    splits = {s: D.load_split(a.data_root, a.dataset, s, a.max_nodes or None) for s in ("train", "val", "test")}
    if a.max_train:
        splits["train"] = splits["train"][: a.max_train]
        splits["val"] = splits["val"][: max(1, a.max_train // 4)]
    # typed datasets describe their label classes in types.json (prepare_qm9.py)
    tpath = pathlib.Path(a.data_root) / a.dataset / "processed" / "types.json"
    types = json.loads(tpath.read_text()) if tpath.exists() else None
    if types:
        stats = D.DatasetStats.of(splits, n_atom=len(types["atoms"]), n_order=len(types["orders"]),
                                  n_charge=len(types["charges"] or ()))
    else:
        stats = D.DatasetStats.of(splits)
    stats_d = {"max_n_nodes": stats.max_n_nodes, "K_max": stats.K_max, "edge_marginal": stats.edge_marginal,
               "n_train": stats.n_train}
    if stats.atom_marginals is not None:
        # typed dataset (molecules): ConStruct's marginals size the label channels and their noise
        stats_d.update(atom_marginals=stats.atom_marginals, charge_marginals=stats.charge_marginals,
                       order_marginals=stats.order_marginals,
                       edge_marginal_pooled=stats.edge_marginal_pooled)
        if types and "valencies" in types:
            # DiGress's ExtraMolecularFeatures (estimated charge and valency per atom, weight)
            stats_d["mol_info"] = {k: types[k] for k in ("valencies", "atom_weights", "max_weight", "remove_h")}
    if a.projector == "capacity" and a.noise == "switch":
        # M3 review: the posterior must use the projected forward's true survival, measured here on
        # (up to) 256 training graphs for every 10th t and interpolated; stored with the model
        from .noise_switch import SwitchChain, cosine_beta_schedule_discrete
        probe = D.collate(splits["train"][:256], stats.K_max)
        chain = SwitchChain(cosine_beta_schedule_discrete(a.T, 1.0), locality=a.locality)
        table = chain.measure_survival(probe["E"], probe["node_mask"], probe["f"], every=10,
                                       generator=torch.Generator().manual_seed(a.seed))
        stats_d["survival_table"] = [float(x) for x in table]
        print(f"[data] measured survival under the capacity projector: t=T/4 {table[a.T // 4]:.3f}, "
              f"T/2 {table[a.T // 2]:.3f}, 3T/4 {table[3 * a.T // 4]:.3f} (closed form would give "
              f"{float(chain.alpha_bar(torch.tensor([a.T // 2]))):.3f} at T/2)", flush=True)
    if a.noise == "degswap":
        # the swap clock needs the share of attempts accepted (a rejected attempt is a self-loop or
        # a duplicate edge); measured on up to 256 training graphs, stored with the model
        from .noise_degswap import DegSwapChain
        probe = D.collate(splits["train"][:256], stats.K_max)
        acc = DegSwapChain.measure_acceptance(probe["E"], probe["node_mask"],
                                              generator=torch.Generator().manual_seed(a.seed))
        stats_d["swap_acceptance"] = acc
        print(f"[data] swap acceptance {acc:.3f}", flush=True)
    (out / "stats.json").write_text(json.dumps(stats_d, indent=1))
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    print(f"[data] {a.dataset}: train {len(splits['train'])} val {len(splits['val'])} test {len(splits['test'])} "
          f"| n_max {stats.max_n_nodes} K_max {stats.K_max} edge marginal {stats.edge_marginal:.3f}"
          + (" | typed" if stats.atom_marginals is not None else ""), flush=True)

    cfg = default_cfg(**{"model.version": a.version, "model.projector": a.projector,
                     "model.noise": a.noise, "model.locality": a.locality,
                         "model.diffusion_steps": a.T, "model.n_layers": a.n_layers,
                         "train.lr": a.lr, "train.seed": a.seed, "loss.gamma": a.gamma, "loss.compliance_loss": a.compliance_loss, "model.guidance": a.guidance,
                                       "loss.gamma_pdm": a.gamma_pdm,
                         "loss.lambda_mask": a.lambda_mask, "loss.q": a.q,
                         "loss.balance": a.balance,
        "loss.balance_mode": a.balance_mode, "loss.balance_clip": a.balance_clip,
                         "model.cond_pairing": a.cond_pairing})
    model = PDConstruct(cfg, stats_d)
    train_loader = D.make_loader(splits["train"], stats.K_max, a.batch_size, shuffle=True, num_workers=a.num_workers)
    val_loader = D.make_loader(splits["val"], stats.K_max, a.batch_size, shuffle=False, num_workers=a.num_workers)

    every = max(1, min(a.ckpt_every, a.epochs))                   # a 1-epoch smoke run still checkpoints
    # one rolling checkpoint (ckpt.ckpt, overwritten) plus Lightning's last.ckpt alias: no accumulation
    ckpt = ModelCheckpoint(dirpath=str(out), filename="ckpt", monitor=None, save_top_k=1, save_last=True,
                           every_n_epochs=every, save_on_train_epoch_end=True)
    trainer = pl.Trainer(accelerator="gpu" if a.device == "cuda" else "cpu", devices=1, max_epochs=a.epochs,
                         callbacks=[ckpt], logger=False, enable_progress_bar=False,
                         check_val_every_n_epoch=every, log_every_n_steps=1,
                         enable_checkpointing=True, num_sanity_val_steps=0)
    resume = out / "last.ckpt"
    if resume.exists():
        print(f"[resume] from {resume}", flush=True)
    trainer.fit(model, train_loader, val_loader, ckpt_path=str(resume) if resume.exists() else None)
    trainer.save_checkpoint(str(out / "last.ckpt"))              # the final epoch, whatever ckpt_every is
    (out / "DONE_TRAIN").write_text("ok\n")
    print(f"[done] {a.epochs} epochs -> {out}", flush=True)


if __name__ == "__main__":
    main()
