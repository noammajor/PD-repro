"""Sample a trained PD-ConStruct on the held-out PDs and evaluate.

    python -m pd_construct.sample --run runs/pdc_comm20_hard --dataset comm20 --data-root ../data --n-samples 10

Writes <run>/samples_<split>.pkl in the GFlowNet's format ({"targets": [adj], "rollouts":
[[(adj, complete), ...]], "target_pds": [(pd0, pd1)]}) and <run>/sample_metrics_<split>.json
from pd_construct.evaluate (compliance, bottleneck, distinct graphs, PDs covered).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import pickle
import time

import numpy as np
import torch

from . import data as D
from . import evaluate as EV
from .model import PDConstruct

# Revision of the reverse posterior of UNTYPED digress (noise=digress on a structure-only dataset:
# comm20, Enzymes), written to sample_metrics as "digress_posterior_rev". It concerns no other arm:
# switch, absorb, degswap and typed digress (QM9, DiGress's own chain) sample as they did.
#   absent  the posterior used the switching chain's effective survival
#           alpha_bar (1 - p) / (1 - alpha_bar p), while the digress forward flips pairs with the
#           bare alpha_bar: the reverse step assumed more noise than training had applied
#           (comm20, t = 250: P(edge kept) 0.650 in the forward, 0.587 in the posterior).
#   2       noise_switch.SwitchChain.alpha_eff returns alpha_bar when preserve_count is False.
# A sampling-only change: the checkpoints are the same, their earlier samples are not comparable.
DIGRESS_POSTERIOR_REV = 2

# Revision of what --pd-mask DOES, written to sample_metrics as "pd_mask_rev" so that results sampled
# under different mask behaviour can be told apart (it says nothing when pd_mask is false):
#   absent  the first mask. switch / digress / degswap: the change in distance-to-diagram of REMOVING
#           an edge was taken as the negated insertion change, which is wrong at equality -- at a
#           compliant graph the tilt pushed correct edges out and the clamp froze none of them.
#           absorb: an insertion the construction mask rejected because it was not legal YET was
#           dropped, and most edges of the later stages were never placed.
#   2       noise_switch.pd_move_deltas (the removal's own change, exact bridge test, integer
#           component count) behind the tilt, the clamp and project_count's tiers, shared with
#           noise_typed.guide_post; degswap scores a swap by the exact change of the stage and
#           cycle terms; absorb keeps deferred proposals and retries them
#           (pd_projector.masked_insertions(pending=...)).
PD_MASK_REV = 2


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-samples", type=int, default=10)
    ap.add_argument("--max-targets", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=1.0, help="hard version: projector proposal temperature")
    ap.add_argument("--k-max", type=int, default=1, help="hard version: constructive attempts per sample")
    ap.add_argument("--backtrack", type=int, default=0, help="hard version: timestep backtracks per attempt")
    ap.add_argument("--property", default=None, choices=[None, "planar", "tree"],
                    help="hard version: ConStruct-style projector inside the constructive step")
    ap.add_argument("--final", default="auto", choices=["auto", "constructive", "free"],
                    help="ending: constructive final step (exact when complete) or the chain's free graph; "
                         "auto = constructive for a hard checkpoint, free for a soft one")
    ap.add_argument("--pd-mask", action="store_true",
                    help="During denoising allow only moves that do not increase the distance "
                         "to the target diagram (degrees, per-stage edge counts, total cycles)")
    ap.add_argument("--pd-mask-continue", action="store_true",
                    help="absorbing noise only: let the constructive ending CONTINUE from the "
                         "graph the masked chain built instead of restarting from empty. Measured "
                         "better when the denoiser's scores are poor and clearly worse when they "
                         "are good (8/30 vs 14/30), because it locks in the chain's early edges "
                         "and backtracking only undoes the latest stage. Off by default")
    ap.add_argument("--pd-mask-hard", action="store_true",
                    help="Forbid any switch that does not move the graph closer to the target "
                         "diagram, instead of merely tilting towards one. Measured best of the variants")
    ap.add_argument("--pd-mask-strength", type=float, default=2.0,
                    help="logit tilt per unit of PD distance; annealed by t/T unless --pd-mask-constant")
    ap.add_argument("--pd-mask-constant", action="store_true",
                    help="ablation: do not anneal the tilt. Measured WORSE than annealed on comm20")
    ap.add_argument("--pd-mask-no-cycles", action="store_true",
                    help="drop the cycle term of --pd-mask (skips the reachability closure)")
    ap.add_argument("--swap-tau", type=float, default=None,
                    help="noise=degswap only: temperature of the reverse step's Gumbel-max over "
                         "candidate swaps (default: the checkpoint's, 1.0)")
    ap.add_argument("--ckpt", default="last.ckpt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)

    run = pathlib.Path(a.run)
    model = PDConstruct.load_from_checkpoint(str(run / a.ckpt), map_location=a.device)
    model.to(a.device)
    if a.swap_tau is not None:
        assert model.noise == "degswap", "--swap-tau applies to noise=degswap only"
        model.chain.tau = float(a.swap_tau)
    items = D.load_split(a.data_root, a.dataset, a.split)
    if a.max_targets:
        items = items[: a.max_targets]
    t0 = time.time()
    rollouts = model.sample(items, a.n_samples, batch_size=a.batch_size, temperature=a.temperature,
                            pd_mask=a.pd_mask, pd_mask_cycles=not a.pd_mask_no_cycles,
                            pd_mask_strength=a.pd_mask_strength, pd_mask_anneal=not a.pd_mask_constant,
                            pd_mask_hard=a.pd_mask_hard, pd_mask_continue=a.pd_mask_continue,
                            k_max=a.k_max, backtrack=a.backtrack, property=a.property, seed=a.seed, progress=True,
                            final=a.final)
    dt = time.time() - t0
    samples = {"targets": [it.adj for it in items], "target_pds": [(it.pd0, it.pd1) for it in items],
               "rollouts": [[(r["adj"], r["complete"]) for r in rs] for rs in rollouts],
               "details": rollouts, "version": model.version, "seconds": dt}
    tag = (f"_n{a.max_targets}" if a.max_targets else "") + (f"_bt{a.backtrack}" if a.backtrack else "") \
          + (f"_k{a.k_max}" if a.k_max > 1 else "") + (f"_{a.property}" if a.property else "") \
          + (f"_{a.final}" if a.final != "auto" else "") + (f"_T{a.temperature:g}" if a.temperature != 1.0 else "") \
          + (f"_st{a.swap_tau:g}" if a.swap_tau is not None else "")
    with open(run / f"samples_{a.split}{tag}.pkl", "wb") as fh:
        pickle.dump(samples, fh)
    # flag held-out targets with an isomorphic training graph: compliance is reported on all targets and
    # on the twin-free ones (comm20's split has 9/20 twins; a long-trained model reproduces them)
    train_adjs = [it.adj for it in D.load_split(a.data_root, a.dataset, "train")]
    metrics = EV.evaluate(samples, train_adjs=train_adjs)
    samples["train_twins"] = [r.get("train_twin", False) for r in metrics["per_target"]]
    if items and items[0].typed:
        # molecules: RDKit validity / uniqueness / novelty, and their diagram-aware combinations
        try:
            from . import mol_metrics as MM
            types = MM.load_types(a.data_root, a.dataset)
            tr_items = D.load_split(a.data_root, a.dataset, "train")
            mm, smiles = MM.evaluate(rollouts, items, [r["compliant_mask"] for r in metrics["per_target"]],
                                     MM.train_smiles(a.data_root, a.dataset, tr_items, types), types)
            metrics.update(mm)
            samples["smiles"] = smiles
        except ImportError as e:
            print(f"[sample] molecule metrics skipped ({e}); samples are saved and can be scored later",
                  flush=True)
    metrics.update({"dataset": a.dataset, "split": a.split, "version": model.version, "n_samples_per_target": a.n_samples,
                    "temperature": a.temperature, "k_max": a.k_max, "backtrack": a.backtrack, "seconds": dt,
                    "mean_backtracks": float(np.mean([r.get("backtracks", 0) for rs in rollouts for r in rs])),
                    "projector": model.projector, "property": a.property, "final": a.final,
                    # provenance for the guidance axis of the grid: which mask was actually used.
                    # Without this the mask axis cannot be verified from a finished run's artefacts.
                    "pd_mask": bool(a.pd_mask), "pd_mask_hard": bool(a.pd_mask_hard),
                    "pd_mask_rev": PD_MASK_REV,
                    "pd_mask_strength": float(a.pd_mask_strength),
                    "pd_mask_continue": bool(a.pd_mask_continue),
                    "digress_posterior_rev": DIGRESS_POSTERIOR_REV,
                    "cond_pairing": bool(getattr(model, "cond_pairing", False)),
                    "guidance": getattr(getattr(model.cfg, "model", None), "guidance", "none"),
                    "mean_rejected": float(np.mean([r.get("rejected", 0) for rs in rollouts for r in rs])),
                    "planar_share": float(np.mean([__import__("networkx").check_planarity(__import__("networkx").from_numpy_array(np.asarray(r["adj"]).astype(int)))[0]
                                                   for rs in rollouts for r in rs])),
                    "mean_capacity_fallbacks": float(np.mean([r.get("capacity_fallbacks", 0) for rs in rollouts for r in rs])),
                    # Share of samples whose degree sequence equals the target's (all PD0 births right)
                    "degree_match": float(np.mean([np.array_equal(np.asarray(r["adj"]).sum(1), it.f)
                                                   for it, rs in zip(items, rollouts) for r in rs])),
                    "seconds_per_sample": dt / max(1, len(items) * a.n_samples)})
    with open(run / f"samples_{a.split}{tag}.pkl", "wb") as fh:
        pickle.dump(samples, fh)
    (run / f"sample_metrics_{a.split}{tag}.json").write_text(json.dumps(metrics, indent=1))
    print(f"[sample] {a.dataset}/{a.split} {model.version}: {len(items)} targets x {a.n_samples} | "
          f"completion {metrics['completion']:.3f} | compliance {metrics['compliance']:.3f} | "
          f"PDs covered {metrics['targets_with_any_compliant']}/{len(items)} | degrees match {metrics['degree_match']:.3f} | "
          f"clean-PD compliance {metrics.get('compliance_clean') if metrics.get('compliance_clean') is None else round(metrics['compliance_clean'], 3)} "
          f"({metrics.get('n_clean_targets')} of {len(items)} PDs without a training twin) | "
          f"bottleneck (non-compliant) {metrics['bottleneck_non_compliant']} | {dt:.0f}s", flush=True)
    if "mol_validity" in metrics:
        f = lambda k: "n/a" if metrics[k] is None else f"{metrics[k]:.3f}"
        print(f"[sample] molecules: validity {f('mol_validity')} (connected {f('mol_validity_connected')}) | "
              f"relaxed {f('mol_relaxed_validity')} | "
              f"uniqueness {f('mol_uniqueness')} | novelty {f('mol_novelty')} | valid+compliant "
              f"{f('mol_valid_compliant')} | valid+compliant+novel {f('mol_valid_compliant_novel')} | "
              f"same molecule as source {f('mol_same_molecule_as_source')}", flush=True)


if __name__ == "__main__":
    main()
