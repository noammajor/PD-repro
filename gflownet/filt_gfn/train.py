"""Train the PD-compliant graph GFlowNet with trajectory balance.

    python -m filt_gfn.train --dataset comm20  --n-iterations 10000
    python -m filt_gfn.train --dataset enzymes --n-iterations 10000

Target PDs come from a benchmark split, so this is the CONDITIONAL setting
(mode 2): one policy across many targets, evaluated on held-out ones.
``--single-target`` pins one target for the mode-1 sanity check.

On "epochs": a GFlowNet generates its own training data, so the only thing that
is passed over is the set of target PDs.  One epoch = batch_size * iterations /
n_train_targets.  comm20 has 64 train targets and enzymes 376, so at batch 64
an iteration is one comm20 epoch and about a sixth of an enzymes epoch.  The
script logs both so the number is never ambiguous.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from filt_gfn.utils.filtrations import degree_filtration
from filt_gfn.utils.persistence import persistence_diagrams
from filt_gfn.actions import PDSchedule, rule_of, terminal_from_codes, terminal_state_from_adj
from filt_gfn.env import TopoEnv
from filt_gfn.gfn import FAIL_LOGR, TopoSampler, TrajectoryBalance
from filt_gfn.filtrations import REGISTRY as FILTRATIONS
from filt_gfn.models import TopoGFN
from filt_gfn.replay_buffer import ReplayBuffer
from filt_gfn.score import (CommunityScorer, ConstantScorer, DescriptorScorer,
                             GeoFidelityScorer, GeoScorer, SizeDescriptorScorer,
                             SpectralScorer, TriangleCommunityScorer)


def load_targets(dataset: str, split: str, data_root: str, max_nodes: int = None,
                 filtration: str = "degree", tie_fix: bool = False, feasibility: str = "off"):
    """Benchmark split -> (PDSchedule, dense adjacency) per graph.

    ``filtration``: the ONE filtration the targets are defined by (filt_gfn.filtrations
    REGISTRY). Each source graph gets its own fitted plug-in, carried on its schedule: the
    schedule is that filtration's diagram, the legal moves follow that filtration's rule, and
    the network reads that filtration's diagram. ``tie_fix``: canonical orientation for tied
    merges (u < v). ``feasibility``: "off" | "exact" (degree only): also mask every move whose
    child fails the sound multi-step feasibility test (filtrations/feasibility.py)."""
    from filt_gfn.filtrations import get
    if feasibility != "off" and filtration != "degree":
        raise ValueError(f"--feasibility {feasibility} is only implemented for --filtration degree")
    from filt_gfn.utils.dataset_utils import load_split, pyg_to_nx
    out = []
    for d in load_split(data_root, dataset, split):
        G = pyg_to_nx(d)
        n = G.number_of_nodes()
        if max_nodes and n > max_nodes:
            continue
        sched = get(filtration).fit(G)
        sched.tie_fix = bool(tie_fix)
        if feasibility != "off":
            sched.filtration.feasibility = feasibility
        nodes = sorted(G.nodes())
        idx = {v: i for i, v in enumerate(nodes)}
        A = np.zeros((n, n), dtype=np.float64)
        for u, v in G.edges():
            A[idx[u], idx[v]] = A[idx[v], idx[u]] = 1.0
        out.append((sched, A))
    return out


def load_bc_pool(path: str, dataset: str, train: list, data_root: str) -> dict:
    """The --bc-pool file (scripts/fiber_pool.py): {train index: [adjacency, ...]}, validated.

    Rejects the whole pool, loudly, unless: it is for this dataset and this train split's size;
    the train split as fiber_pool read it (scripts/fiber_ref_lib.load_split) is, index by
    index, the same graph as train.py's (same n, same adjacency); and every pooled graph has
    its target's degree at every vertex and the target's diagram under the target's own
    filtration plug-in (degree). Then terminal_state_from_adj accepts every pooled graph."""
    import importlib.util
    import pickle
    with open(path, "rb") as f:
        pool = pickle.load(f)
    if pool.get("dataset") != dataset:
        raise SystemExit(f"--bc-pool {path}: pool is for {pool.get('dataset')!r}, not {dataset!r}")
    if pool.get("split", "train") != "train" or pool.get("n_train") != len(train):
        raise SystemExit(f"--bc-pool {path}: pool has split {pool.get('split')!r} with "
                         f"n_train={pool.get('n_train')}, this run has {len(train)} train targets")
    spec = importlib.util.spec_from_file_location(
        "fiber_ref_lib", Path(__file__).resolve().parent / "scripts" / "fiber_ref_lib.py")
    lib = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lib)
    ref = lib.load_split(data_root, dataset, "train")
    if len(ref) != len(train):
        raise SystemExit(f"--bc-pool: fiber_ref_lib.load_split gives {len(ref)} train graphs, "
                         f"train.py {len(train)}")
    for i, ((sched, A), B) in enumerate(zip(train, ref)):
        if A.shape != B.shape or not np.array_equal(np.asarray(A) != 0, np.asarray(B) != 0):
            raise SystemExit(f"--bc-pool: train graph {i} differs between train.py and "
                             f"fiber_ref_lib.load_split (n {len(A)} vs {len(B)}): pool indices "
                             "would point at the wrong targets")
    out, bad = {}, []
    for i, t in pool["targets"].items():
        i = int(i)
        if not 0 <= i < len(train):
            raise SystemExit(f"--bc-pool: target index {i} outside the train split")
        sched, A = train[i]
        filt, deg = rule_of(sched), (np.asarray(A) != 0).sum(1)
        gs = [np.asarray(G) != 0 for G in t["graphs"]]
        for G in gs:
            if (G.shape != A.shape or not np.array_equal(G.sum(1), deg) or (np.diag(G)).any()
                    or not np.array_equal(G, G.T) or not filt.compliant(G)):
                bad.append(i)
                break
        out[i] = gs
    if bad:
        raise SystemExit(f"--bc-pool {path}: REJECTED, pooled graphs of train targets "
                         f"{bad[:10]}{'...' if len(bad) > 10 else ''} do not have their target's "
                         "degree sequence / diagram")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="comm20")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--n-epochs", type=int, default=None,
                    help="number of FULL PASSES over the training targets. Each "
                         "epoch shuffles all targets and visits every one exactly "
                         "once, in batches. Takes precedence over --n-iterations.")
    ap.add_argument("--n-iterations", type=int, default=10000,
                    help="total gradient steps; used only if --n-epochs is unset")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--micro-batch", type=int, default=8,
                    help="trajectories per backward pass. Peak memory scales "
                         "with this, not --batch-size: log P_F for ONE trajectory "
                         "must be in the graph at once, but different "
                         "trajectories need not be. Lower this if OOM.")
    ap.add_argument("--recompute-chunk", type=int, default=256,
                    help="states per forward pass when recomputing log P_F")
    ap.add_argument("--size-buckets", action="store_true", default=True,
                    help="batch targets of similar node count together, so "
                         "padding to the batch max does not blow up the (N,N) "
                         "tensors (enzymes spans n=10..126)")
    ap.add_argument("--no-size-buckets", dest="size_buckets", action="store_false")
    ap.add_argument("--beta", type=float, default=1.0,
                    help="inverse temperature on s(H); 0 = completion-only reward")
    ap.add_argument("--labelling-correction", action="store_true",
                    help="subtract log m(G), the number of merge/cycle records of the finished "
                         "graph, from log R, so graphs are sampled in proportion to R(G) rather "
                         "than m(G) R(G) (actions.log_labellings)")
    ap.add_argument("--labelling-ref", action="store_true",
                    help="with --labelling-correction: subtract log m(G) - log m(G*) instead, "
                         "G* the target's source graph -- a per-target constant (absorbed by "
                         "logZ, so the target is unchanged) that removes the size offset")
    ap.add_argument("--scorer", default="descriptor",
                    choices=["descriptor", "size_descriptor", "spectral", "community",
                             "tricomm", "geo", "geofid", "constant"],
                    help="s(H): descriptor z-distance to the train mean; spectral = "
                         "normalised-Laplacian spectrum distance to the target's own "
                         "source graph (conditional); community = descriptor minus "
                         "--community-weight x |#communities - source's| (conditional); "
                         "tricomm = ONLY relative triangle-count gap + community-count gap "
                         "to the source graph (conditional); "
                         "geofid = descriptor reward shrunk proportionally toward the dead-end "
                         "reward by fidelity^gamma, fidelity = 1 - capped relative gaps in "
                         "triangles / clustering / global efficiency to the source graph "
                         "(conditional; see --geo-gamma); "
                         "size_descriptor = descriptor z-distance (without spectral_mean) to "
                         "train graphs of about the same size (Gaussian kernel in n, "
                         "bandwidth 2; score.SizeDescriptorScorer); "
                         "constant = completion only")
    ap.add_argument("--geo-gamma", type=float, nargs=2, default=[0.0, 4.0],
                    metavar=("START", "END"),
                    help="--scorer geofid: exponent on fidelity, linear from START (first "
                         "epoch) to END (last epoch). 0 = the plain descriptor reward")
    ap.add_argument("--community-weight", type=float, default=2.0,
                    help="penalty per community of difference (--scorer community / tricomm)")
    ap.add_argument("--triangle-weight", type=float, default=2.0,
                    help="penalty for the relative triangle-count gap (--scorer tricomm)")
    ap.add_argument("--constant-scorer", action="store_true",
                    help="ablation: s(H)=0, reward is completion only")
    ap.add_argument("--single-target", type=int, default=None,
                    help="mode-1: pin one target index")
    ap.add_argument("--max-nodes", type=int, default=None)
    ap.add_argument("--num-emb", type=int, default=128)
    ap.add_argument("--num-layers", type=int, default=4)
    ap.add_argument("--num-mlp-layers", type=int, default=1)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--temp-type", type=float, default=1.0,
                    help="sampling-only temperature for the action-TYPE head; "
                         ">1 explores, <1 sharpens, loss stays untempered")
    ap.add_argument("--temp-merge", type=float, default=1.0,
                    help="sampling-only temperature for the merge-pair head")
    ap.add_argument("--temp-cycle", type=float, default=1.0,
                    help="sampling-only temperature for the cycle-pair head")
    ap.add_argument("--offline-warmup", type=int, default=0,
                    help="full PASSES over the training targets, trained purely "
                         "on backward trajectories of each target's source "
                         "graph, BEFORE any on-policy rollout (SynFlowNet-style "
                         "offline pretraining). Each pass shuffles the targets "
                         "and visits every one exactly once, with a fresh "
                         "parity labeling and a fresh backward walk per visit. "
                         "0 disables.")
    ap.add_argument("--bc-passes", type=int, default=0,
                    help="behaviour-cloning hot start, run FIRST: full passes over the "
                         "training targets maximising log P_F of backward walks of each "
                         "target's real source graph (imitation: no reward, no logZ), "
                         "so the policy itself learns how real graphs are built. "
                         "--offline-warmup (TB) follows. 0 disables.")
    ap.add_argument("--bc-pool", default=None,
                    help="behaviour cloning (and --offline-warmup) on a POOL of exact samples "
                         "(scripts/fiber_pool.py pool.pkl: K graphs per train target with its "
                         "degree diagram) instead of only the real source graph: each visit of "
                         "target i walks back from a pooled graph of i drawn uniformly, or from "
                         "the real graph with probability --bc-pool-real-frac (or when i has no "
                         "pool entry). Degree filtration only. Off by default.")
    ap.add_argument("--bc-pool-real-frac", type=float, default=0.1,
                    help="with --bc-pool: share of visits that use the real source graph")
    ap.add_argument("--replay-real-frac", type=float, default=0.0,
                    help="share of each step's --num-from-replay trajectories drawn "
                         "from the REAL training graphs (fresh target, parity labeling "
                         "and backward walk per draw) instead of the replay buffer, "
                         "whose seeded real graphs are evicted once completed rollouts "
                         "fill it. Keeps real structure in the TB loss all run long.")
    ap.add_argument("--backward", default="uniform",
                    choices=["uniform", "maxlikelihood"],
                    help="P_B: exact uniform over the canonical parents "
                         "(default), or a learned head trained by maximum "
                         "likelihood of the batch's trajectories with P_B "
                         "detached inside TB (SynFlowNet's operating choice)")
    ap.add_argument("--pb-mle-mult", type=float, default=1.0,
                    help="weight of the P_B maximum-likelihood term")
    ap.add_argument("--num-from-replay", type=int, default=16,
                    help="backward trajectories drawn from the replay buffer "
                         "and ADDED to each batch (SynFlowNet's "
                         "num_from_replay). The buffer is seeded with every "
                         "training target's source graph and grows with "
                         "completed rollouts; walks are re-sampled with the "
                         "exact uniform P_B on each draw. 0 disables replay.")
    ap.add_argument("--replay-capacity", type=int, default=5000)
    ap.add_argument("--replay-warmup", type=int, default=32)
    ap.add_argument("--pd-emb", type=int, default=64,
                    help="width of the DeepSets embedding of the target PD "
                         "(full point set + served flags) that conditions "
                         "every GNN layer and makes logZ per-target; 0 "
                         "disables it (the old unconditional model)")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-z", type=float, default=1e-3,
                    help="logZ gets its own higher LR, as SynFlowNet does")
    ap.add_argument("--lr-schedule", default="constant", choices=["constant", "cosine"],
                    help="cosine: both LRs (policy and logZ) decay over the on-policy "
                         "steps to --lr-min-ratio of their start; warmup keeps the base LRs")
    ap.add_argument("--lr-min-ratio", type=float, default=0.1)
    ap.add_argument("--rollouts-per-target", type=int, default=1,
                    help="on-policy rollouts per target per step. ALL of them enter the "
                         "TB loss -- failures included, which is what teaches the policy "
                         "to avoid dead ends; the step's on-policy batch is "
                         "batch_size * this")
    ap.add_argument("--tb-loss", default="mse", choices=["mse", "huber"],
                    help="loss on the TB residual; huber is linear beyond --huber-delta, "
                         "so far-off trajectories (dead ends) cannot dominate the update")
    ap.add_argument("--huber-delta", type=float, default=10.0)
    ap.add_argument("--explore-eps", type=float, default=0.0,
                    help="per-step probability that a TRAINING rollout takes a uniformly "
                         "random legal action instead of the policy's (evaluation never "
                         "explores)")
    ap.add_argument("--curriculum-every", type=int, default=0,
                    help="real-prefix curriculum: each training rollout follows a real "
                         "construction path of its target's source graph and the policy "
                         "places only the last k edges, k = 1 + (epoch - 1) // this. Once "
                         "k reaches a graph's edge count its rollouts are fully the "
                         "policy's. 0 = off.")
    ap.add_argument("--geo-weight", type=float, default=0.0,
                    help="weight of the per-choice geometric term (filt_gfn.geo): at every "
                         "state the candidate next edges are compared, by pair features, "
                         "with the source graph's saved subgraphs at the same step "
                         "(<split>_substates.pt, from filt_gfn.substates) and the policy is "
                         "pushed toward the closest. 0 = off.")
    ap.add_argument("--geo-mode", default="chosen", choices=["chosen", "candidates"],
                    help="chosen: compare the generated graph itself after each of its "
                         "edges, and weigh each choice by how its distance compares with "
                         "the same step of the target's other rollouts. candidates: score "
                         "several legal next edges per state instead.")
    ap.add_argument("--geo-candidates", type=int, default=16,
                    help="--geo-mode candidates: edges scored per state (0 = every legal one)")
    ap.add_argument("--geo-completed-only", action="store_true",
                    help="apply the geometric term only to trajectories that completed "
                         "their graph (default: to every rollout, dead ends included)")
    ap.add_argument("--geo-ref", default="nearest", choices=["nearest", "random"],
                    help="compare with the nearest of the saved walks at that step, or "
                         "with one walk drawn per trajectory")
    ap.add_argument("--grad-clip", type=float, default=10.0)
    ap.add_argument("--log-every", type=int, default=0,
                    help="log every N gradient steps; 0 = per-epoch lines only")
    ap.add_argument("--ckpt-every", type=int, default=50,
                    help="checkpoint every N EPOCHS")
    ap.add_argument("--ckpt-minutes", type=float, default=0,
                    help="also checkpoint MID-EPOCH every N minutes of wall clock, and resume "
                         "exactly where it stopped. An epoch is a full pass over the targets, so "
                         "on a large set (guacamol: ~20k steps/epoch) the epoch-boundary "
                         "checkpoint is many hours apart and a killed job loses all of it. "
                         "0 = off.")
    ap.add_argument("--snapshot-every", type=int, default=0,
                    help="also KEEP a copy of the checkpoint every N epochs, as "
                         "ckpt_e<epoch>.pt (ckpt.pt itself is overwritten). 0 = off")
    ap.add_argument("--snapshot-hours", type=float, default=0,
                    help="also keep a copy once this many hours have passed since the "
                         "last kept one (or since this session started). 0 = off")
    ap.add_argument("--init-from", default=None,
                    help="fine-tune: start from this checkpoint's MODEL WEIGHTS (policy, "
                         "P_B, logZ) with fresh optimisers, schedule and replay buffer, "
                         "under this run's settings. New parameters (e.g. pair features) "
                         "keep their initialisation. Ignored when --resume finds a "
                         "checkpoint in --out (a fine-tune that was itself interrupted).")
    ap.add_argument("--lookahead", type=int, default=0,
                    help="one-step feasibility look-ahead: in states with at most this "
                         "many legal moves, mask those leading straight to a dead end "
                         "(0 = off; 16 is the suggested value)")
    ap.add_argument("--soft-mask", type=float, default=0.0,
                    help="relaxed masks: > 0 lets the policy take moves that break the "
                         "relaxable diagram rules (timing, degree capacity, elder rule) at "
                         "this logit penalty per rule broken, instead of masking them out "
                         "(0 = off, the exact-compliance MDP)")
    ap.add_argument("--soft-violation-weight", type=float, default=5.0,
                    help="relaxed masks: log-reward penalty per rule broken")
    ap.add_argument("--soft-mismatch-weight", type=float, default=5.0,
                    help="relaxed masks: log-reward penalty per diagram point that differs "
                         "from the target")
    ap.add_argument("--soft-offset", type=float, default=10.0,
                    help="relaxed masks: extra log-reward penalty for any graph whose "
                         "diagram is off, so a compliant graph always scores above it")
    ap.add_argument("--pair-features", action="store_true",
                    help="add the zero-initialised common-neighbour / 2-hop / 3-hop bias "
                         "on the Cycle logits (models.TopoGFN.pair_feats)")
    ap.add_argument("--pair-mlp", action="store_true",
                    help="add a small zero-initialised MLP of pair relations (common "
                         "neighbours, triangles closed, same-stage flag, endpoint capacities, "
                         "2-/3-walks) to the Cycle logits (models.TopoGFN.pair_mlp_feats)")
    ap.add_argument("--filtration", default="degree",
                    help="the filtration the targets are defined by (filt_gfn/filtrations): "
                         "degree, superlevel_degree, triangle, clique_complex, clustering, "
                         "avg_neighbor_degree. It alone fixes the schedule, the legal moves "
                         "and the diagram the network reads; saved in the checkpoint, so "
                         "sample.py uses the same one")
    ap.add_argument("--feasibility", default="off", choices=["off", "exact"],
                    help="degree filtration only: exact = also mask every move whose child "
                         "fails the sound multi-step feasibility test (degree/stage integer "
                         "program + exhaustive search of the current stage's merges, "
                         "filtrations/feasibility.py), in rollouts AND in the loss's masks. "
                         "off = the original masks")
    ap.add_argument("--tie-fix", action="store_true",
                    help="canonical orientation for tied merges (u < v), so P_F is not split "
                         "over two actions that give the same child")
    ap.add_argument("--resume", action="store_true",
                    help="continue from --out/ckpt.pt: model, both optimisers, the LR "
                         "schedule, counters, RNG states and replay buffer. Imitation "
                         "and warmup are skipped; the run must use the same settings "
                         "(the cosine schedule is fixed by the total epochs).")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=1,
                    help="torch CPU threads. Keep at 1: our tensors are tiny "
                         "(B x N x N with N <= ~175) and thread sync dominates. "
                         "Measured on a 40-core node at load 43: 955 ms/iter at "
                         "40 threads vs 0.01 ms/iter at 1 -- a ~95,000x difference.")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    root = args.data_root or str(Path(__file__).resolve().parents[1] / "data")
    out = Path(args.out or f"runs_filt/{args.dataset}_{args.filtration}_seed{args.seed}")
    out.mkdir(parents=True, exist_ok=True)

    print(f"[data] loading {args.dataset} from {root}", flush=True)
    if args.filtration != "degree" and args.soft_mask:
        raise SystemExit("--soft-mask (relaxed rules) is only defined for --filtration degree")
    mk = dict(filtration=args.filtration, tie_fix=args.tie_fix)
    if args.feasibility != "off":
        mk["feasibility"] = args.feasibility
        print(f"[data] feasibility mask: {args.feasibility}", flush=True)
    print(f"[data] filtration: {args.filtration} (its own schedule, rule and diagram), "
          f"tie fix {args.tie_fix}", flush=True)
    train = load_targets(args.dataset, "train", root, args.max_nodes, **mk)
    val = load_targets(args.dataset, "test", root, args.max_nodes, **mk)
    if args.single_target is not None:
        train = [train[args.single_target]]
    print(f"[data] {len(train)} train targets, {len(val)} held-out", flush=True)
    bc_pool = None
    if args.bc_pool:
        if args.filtration != "degree":
            raise SystemExit("--bc-pool is only implemented for --filtration degree (the pool "
                             "holds graphs with the target's DEGREE diagram)")
        if args.single_target is not None or args.max_nodes:
            raise SystemExit("--bc-pool indexes the full train split: drop --single-target / "
                             "--max-nodes")
        import pickle
        bc_pool = load_bc_pool(args.bc_pool, args.dataset, train, root)
        with open(args.bc_pool, "rb") as f:
            meta = {k: v for k, v in pickle.load(f).items() if k != "targets"}
        args.bc_pool_meta = {k: meta.get(k) for k in ("scorer", "beta", "w", "K", "thin", "burn",
                                                      "seed", "complete", "n_train")}
        args.bc_pool_name = Path(args.bc_pool).parent.name
        print(f"[bc-pool] {args.bc_pool}: {len(bc_pool)}/{len(train)} train targets pooled, "
              f"{sum(len(g) for g in bc_pool.values())} graphs, all with their target's degrees "
              f"and diagram | {args.bc_pool_meta} | real frac {args.bc_pool_real_frac}", flush=True)
    ns = [s.num_nodes for s, _ in train]
    es = [s.num_edges for s, _ in train]
    print(f"[data] n in [{min(ns)},{max(ns)}]  |E| in [{min(es)},{max(es)}]  "
          f"mean |E| = {np.mean(es):.1f}  (= mean trajectory length)", flush=True)

    if args.constant_scorer:
        args.scorer = "constant"
    if args.scorer == "constant":
        scorer = ConstantScorer()
    elif args.scorer == "community":
        scorer = CommunityScorer.fit(train, weight=args.community_weight)
        print(f"[scorer] community: weight {args.community_weight}, train community "
              f"counts {scorer.to_dict()['train_community_counts']}", flush=True)
    elif args.scorer == "tricomm":
        scorer = TriangleCommunityScorer.fit(train, w_tri=args.triangle_weight,
                                             w_comm=args.community_weight)
        print(f"[scorer] triangles+communities: {scorer.to_dict()}", flush=True)
    elif args.scorer == "geo":
        # completed = yes/no, and on yes the pair-feature distance to the source graph
        scorer = GeoScorer.fit(train, seed=args.seed)
        print(f"[scorer] geo: tau = {scorer.tau:.4g} (median pair-feature distance to "
              f"degree-preserving rewirings)", flush=True)
    elif args.scorer == "geofid":
        if args.soft_mask:
            raise SystemExit("--scorer geofid does not support --soft-mask")
        scorer = GeoFidelityScorer.fit(train)
        print(f"[scorer] geofid: gamma {args.geo_gamma[0]:g} -> {args.geo_gamma[1]:g}, "
              f"train means (triangles, clustering, efficiency) "
              f"{np.round(scorer.to_dict()['train_feature_means'], 3).tolist()}", flush=True)
    elif args.scorer == "size_descriptor":
        scorer = SizeDescriptorScorer.fit([A for _, A in train])
        print(f"[scorer] size_descriptor: {scorer.to_dict()['names']}, kernel bandwidth "
              f"{scorer.bandwidth:g} nodes, sigma floor {scorer.floor:g} x pooled", flush=True)
    elif args.scorer == "spectral":
        # keyed by the train schedules themselves, which all_envs below reuses
        scorer = SpectralScorer.fit(train, seed=args.seed)
        print(f"[scorer] spectral: tau = {scorer.tau:.4g} (median distance to "
              f"degree-preserving rewirings)", flush=True)
    else:
        scorer = DescriptorScorer.fit([A for _, A in train])
    if args.scorer != "constant":
        (out / "scorer.json").write_text(json.dumps(scorer.to_dict(), indent=1))
    if args.labelling_ref:
        if not args.labelling_correction:
            raise SystemExit("--labelling-ref needs --labelling-correction")
        from filt_gfn.actions import log_labellings
        # births = degrees under the degree filtration, in A's own vertex order
        for sched, A in train:
            sched.ref_log_m = log_labellings(A, rule_of(sched).order(A))   # stages of the source graph
        ref = np.array([s.ref_log_m for s, _ in train])
        print(f"[labelling] reference log m(G*) per target: mean {ref.mean():.2f}, "
              f"range [{ref.min():.2f}, {ref.max():.2f}]", flush=True)

    # Replay buffer, seeded with each target's own source graph -- the one
    # graph per target we KNOW is compliant.  Backward trajectories from
    # these give the policy success signal from step one.
    all_envs = [TopoEnv(s) for s, _ in train]
    if args.geo_weight > 0:
        if args.max_nodes:
            raise SystemExit("--geo-weight needs the unfiltered training split (no --max-nodes)")
        from filt_gfn.geo import build_refs
        t_geo = time.time()
        for env, ref in zip(all_envs, build_refs(root, args.dataset, "train", train, args.device)):
            env.geo = ref
        print(f"[geo] reference descriptors for {len(train)} graphs x "
              f"{all_envs[0].geo.desc.shape[0]} walks in {time.time() - t_geo:.0f}s; weight "
              f"{args.geo_weight}, mode = {args.geo_mode}"
              + (f" ({args.geo_candidates or 'all'} candidates/state)"
                 if args.geo_mode == "candidates" else "")
              + f", reference = {args.geo_ref}", flush=True)
    buffer = None
    if args.num_from_replay > 0:
        warmup = min(args.replay_warmup, len(train))
        buffer = ReplayBuffer(args.replay_capacity, warmup)
        for ti, (sched_t, A_t) in enumerate(train):
            term = terminal_state_from_adj(sched_t, A_t, rng=rng)
            buffer.push(ti, term.edge_code)
        print(f"[replay] seeded {len(buffer)} dataset terminals "
              f"(capacity {args.replay_capacity}, warmup {warmup}, "
              f"+{args.num_from_replay}/batch)", flush=True)

    model = TopoGFN(num_emb=args.num_emb, num_layers=args.num_layers,
                    num_mlp_layers=args.num_mlp_layers, rank=args.rank,
                    pd_dim=args.pd_emb,
                    learn_pb=args.backward != "uniform",
                    pair_features=args.pair_features,
                    lookahead=args.lookahead, soft_mask=args.soft_mask,
                    node_in=FILTRATIONS[args.filtration].num_node_features,
                    pd_in=FILTRATIONS[args.filtration].num_pd_features,
                    pair_mlp=args.pair_mlp).to(args.device)
    if args.soft_mask and args.lookahead:
        raise SystemExit("--soft-mask and --lookahead cannot be combined")
    if args.init_from and not (args.resume and (out / "ckpt.pt").exists()):
        src = torch.load(args.init_from, map_location=args.device, weights_only=False)
        missing, unexpected = model.load_state_dict(src["model"], strict=False)
        if unexpected or any(not k.startswith(("pair_w_", "pair_mlp_net.")) for k in missing):
            raise SystemExit(f"--init-from {args.init_from}: architecture mismatch "
                             f"(missing {missing}, unexpected {unexpected})")
        print(f"[init] weights from {args.init_from} (epoch {src.get('epoch')}); "
              f"freshly initialised: {missing or 'none'}", flush=True)
    z_params = list(model.mlp_logZ.parameters())
    z_ids = {id(p) for p in z_params}
    body = [p for p in model.parameters() if id(p) not in z_ids]
    opt = torch.optim.Adam(body, lr=args.lr)
    opt_z = torch.optim.Adam(z_params, lr=args.lr_z)

    sampler = TopoSampler(model, temp_type=args.temp_type,
                          temp_merge=args.temp_merge,
                          temp_cycle=args.temp_cycle, eps=args.explore_eps)
    algo = TrajectoryBalance(model, scorer, beta=args.beta,
                             backward=args.backward,
                             pb_mle_mult=args.pb_mle_mult,
                             loss_kind=args.tb_loss, huber_delta=args.huber_delta,
                             geo_weight=args.geo_weight, geo_candidates=args.geo_candidates,
                             geo_ref=args.geo_ref, geo_dead_ends=not args.geo_completed_only,
                             geo_mode=args.geo_mode,
                             soft_violation_w=args.soft_violation_weight,
                             soft_mismatch_w=args.soft_mismatch_weight,
                             soft_offset=args.soft_offset,
                             labelling_correction=args.labelling_correction)

    # An epoch is a FULL PASS over the training targets: shuffle, then visit
    # every target exactly once in batches (the last batch may be short).
    iters_per_epoch = int(np.ceil(len(train) / args.batch_size))
    if args.n_epochs is not None:
        n_epochs = args.n_epochs
        total_iters = n_epochs * iters_per_epoch
    else:
        total_iters = args.n_iterations
        n_epochs = int(np.ceil(total_iters / iters_per_epoch))

    # cosine decay over the on-policy steps only; the offline warmup runs at the base LRs
    schedulers = []
    if args.lr_schedule == "cosine":
        schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(
                          o, T_max=total_iters, eta_min=o.defaults["lr"] * args.lr_min_ratio)
                      for o in (opt, opt_z)]

    # resume: restore everything training depends on, at the epoch boundary it was saved
    start_epoch, it, hist, skip_batches = 1, 0, [], 0
    resumed = False
    bc_from, wu_from = 1, 1          # first imitation / warmup pass to run (past the end = skip)

    def save_ckpt(epoch, pre=None, batch=None, epoch_rng=None):
        """Overwrite ckpt.pt with everything training depends on. pre = {"phase": "bc" |
        "warmup", "pass": n} when saved during imitation / warmup (epoch is then 0).

        batch / epoch_rng (--ckpt-minutes): saved MID-EPOCH, after finishing batch index
        ``batch``. ``epoch_rng`` is the generator state as of that epoch's START, so a resume
        redraws the identical permutation and skips the batches already done -- the epoch is
        continued, not repeated. Without them the save is at an epoch boundary, as before."""
        resume_state = {
            "opt": opt.state_dict(), "opt_z": opt_z.state_dict(),
            "schedulers": [sch.state_dict() for sch in schedulers],
            "np_rng": epoch_rng if epoch_rng is not None else rng.bit_generator.state,
            "batch": batch, "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "buffer": buffer.state_dict() if buffer is not None else None,
            "pre": pre,
        }
        # write then rename, so a job killed mid-save never leaves a broken ckpt.pt
        torch.save({"model": model.state_dict(), "args": vars(args),
                    "iter": it, "epoch": epoch, "resume": resume_state},
                   out / "ckpt.pt.tmp")
        (out / "ckpt.pt.tmp").replace(out / "ckpt.pt")

    if args.resume and (out / "ckpt.pt").exists():
        ck = torch.load(out / "ckpt.pt", map_location=args.device, weights_only=False)
        rs = ck.get("resume")
        if rs is None:
            raise SystemExit(f"{out / 'ckpt.pt'} has no resume state (saved before resume "
                             "support); it cannot be continued")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(rs["opt"])
        opt_z.load_state_dict(rs["opt_z"])
        for sch, sd in zip(schedulers, rs["schedulers"]):
            sch.load_state_dict(sd)
        rng.bit_generator.state = rs["np_rng"]
        torch.set_rng_state(rs["torch_rng"].cpu())
        if rs.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in rs["cuda_rng"]])
        if buffer is not None and rs.get("buffer") is not None:
            buffer.load_state_dict(rs["buffer"])
        skip_batches = rs.get("batch")
        if skip_batches is None:
            start_epoch, it = ck["epoch"] + 1, ck["iter"]
        else:                                   # mid-epoch save: redo this epoch from that batch
            start_epoch, it = ck["epoch"], ck["iter"]
            skip_batches += 1
        if (out / "history.json").exists():
            hist = json.loads((out / "history.json").read_text())
        resumed = True
        pre = rs.get("pre")          # None: saved in the epoch loop, imitation and warmup done
        if pre is None:
            bc_from = wu_from = None
            print(f"[resume] from {out / 'ckpt.pt'}: epoch {ck['epoch']}, step {it} -> continuing "
                  f"at epoch {start_epoch}/{n_epochs}"
                  + (f", batch {skip_batches} of it" if skip_batches else "")
                  + "; imitation and warmup skipped", flush=True)
        else:
            if pre["phase"] == "bc":
                bc_from = pre["pass"] + 1
            else:
                bc_from, wu_from = None, pre["pass"] + 1
            print(f"[resume] from {out / 'ckpt.pt'}: {pre['phase']} pass {pre['pass']} -> "
                  f"continuing there", flush=True)

    print(f"[train] {n_epochs} epochs over {len(train)} targets, batch "
          f"{args.batch_size} x {args.rollouts_per_target} rollout(s)  ->  "
          f"{iters_per_epoch} iteration(s)/epoch, {total_iters} gradient steps total", flush=True)
    print(f"[train] lr {args.lr} / lr_z {args.lr_z}, schedule={args.lr_schedule}"
          + (f" (to x{args.lr_min_ratio})" if schedulers else ""), flush=True)
    print(f"[train] device={args.device}  beta={args.beta}  "
          f"scorer={args.scorer}  "
          f"pd_emb={args.pd_emb}  backward={args.backward}  tb_loss={args.tb_loss}"
          + (f"(delta={args.huber_delta})" if args.tb_loss == "huber" else "")
          + f"  explore_eps={args.explore_eps}", flush=True)

    def real_graph_pass():
        """One full pass over the training targets, as batches of backward walks of
        their REAL source graphs (fresh parity labeling and walk per visit)."""
        wperm = rng.permutation(len(train))                        # a true pass
        if args.size_buckets:
            wperm = wperm[np.argsort([train[i][0].num_nodes for i in wperm],
                                     kind="stable")]
        wbatches = [wperm[b0:b0 + args.batch_size]
                    for b0 in range(0, len(wperm), args.batch_size)]
        if args.size_buckets:
            rng.shuffle(wbatches)
        for pick in wbatches:
            w_envs = [all_envs[i] for i in pick]
            w_terms = []
            for i in pick:
                A = train[i][1]
                if bc_pool is not None and int(i) in bc_pool \
                        and rng.random() >= args.bc_pool_real_frac:
                    gs = bc_pool[int(i)]
                    A = gs[int(rng.integers(len(gs)))]
                    pool_walks[0] += 1
                w_terms.append(terminal_state_from_adj(train[i][0], A, rng=rng))
            yield sampler.sample_backward_from_graphs(w_envs, w_terms, rng)

    pool_walks = [0]                    # walks from the --bc-pool graphs, reset per logged pass

    iters_pp = int(np.ceil(len(train) / args.batch_size))
    if args.bc_passes > 0 and bc_from is not None and bc_from <= args.bc_passes:
        # imitation first: the policy (not logZ) learns how real graphs are built
        print(f"[bc] {args.bc_passes} behaviour-cloning passes over {len(train)} "
              f"targets ({iters_pp} iteration(s)/pass)"
              + (f", from pass {bc_from}" if bc_from > 1 else ""), flush=True)
        for bp in range(bc_from, args.bc_passes + 1):
            bstats = []
            for trajs in real_graph_pass():
                opt.zero_grad(set_to_none=True)
                binfo = algo.bc_backward_and_info(
                    trajs, micro_bs=args.micro_batch, chunk=args.recompute_chunk)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()                           # logZ is not part of imitation
                bstats.append(binfo)
            if bp == 1 or bp % 10 == 0 or bp == args.bc_passes:
                bagg = lambda k: float(np.mean([b[k] for b in bstats]))
                print(f"  bc pass {bp:4d}/{args.bc_passes} "
                      f"| NLL/action P_F {bagg('bc_nll_per_action'):7.3f} "
                      f"| P_B {bagg('pb_nll_per_action'):7.3f}"
                      + (f" | {pool_walks[0]}/{len(train)} walks from the pool"
                         if bc_pool is not None else ""), flush=True)
            pool_walks[0] = 0
            if bp % args.ckpt_every == 0 or bp == args.bc_passes:
                save_ckpt(0, {"phase": "bc", "pass": bp})

    if args.offline_warmup > 0 and wu_from is not None and wu_from <= args.offline_warmup:
        print(f"[warmup] {args.offline_warmup} offline passes over "
              f"{len(train)} targets ({iters_pp} iteration(s)/pass)"
              + (f", from pass {wu_from}" if wu_from > 1 else ""), flush=True)
        for wp in range(wu_from, args.offline_warmup + 1):
            wstats = []
            for trajs in real_graph_pass():
                opt.zero_grad(set_to_none=True)
                opt_z.zero_grad(set_to_none=True)
                _, winfo = algo.backward_and_info(
                    trajs, micro_bs=args.micro_batch, chunk=args.recompute_chunk)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()
                opt_z.step()
                wstats.append(winfo)

            wagg = lambda k: float(np.mean([w[k] for w in wstats]))
            if wp == 1 or wp % 10 == 0 or wp == args.offline_warmup:
                print(f"  warmup pass {wp:4d}/{args.offline_warmup} "
                      f"| loss {wagg('loss'):10.3f} | logZ {wagg('logZ'):8.3f} "
                      f"| log_pf {wagg('log_pf'):9.1f} "
                      f"| log_pb {wagg('log_pb'):9.1f}"
                      + (f" | {pool_walks[0]}/{len(train)} walks from the pool"
                         if bc_pool is not None else ""), flush=True)
            pool_walks[0] = 0
            if wp % args.ckpt_every == 0 or wp == args.offline_warmup:
                save_ckpt(0, {"phase": "warmup", "pass": wp})

    t0 = last_snap = last_ckpt = time.time()
    stop = False
    epoch = start_epoch - 1                     # already done if resuming a finished run
    for epoch in range(start_epoch, n_epochs + 1):
        if stop:
            break
        epoch_rng = dict(rng.bit_generator.state)   # before any draw: --ckpt-minutes replays it
        perm = rng.permutation(len(train))          # full pass, no replacement
        if args.size_buckets:
            # Group targets of similar N into a batch. batch_states pads to the
            # batch's largest N, so mixing n=10 with n=126 (enzymes' full range)
            # inflates every small graph 150x in the (N,N) pair tensors. Sorting
            # by size first keeps each batch homogeneous; the shuffle above plus
            # the batch-order shuffle below keep it stochastic, and it is still
            # a full pass over every target exactly once.
            perm = perm[np.argsort([train[i][0].num_nodes for i in perm],
                                   kind="stable")]
        batches = [perm[b0:b0 + args.batch_size]
                   for b0 in range(0, len(perm), args.batch_size)]
        if args.size_buckets:
            rng.shuffle(batches)
        ep_stats = []
        if args.scorer == "geofid":
            # a function of the epoch only, so --resume lands on the same value
            frac = (epoch - 1) / max(n_epochs - 1, 1)
            scorer.gamma = args.geo_gamma[0] + frac * (args.geo_gamma[1] - args.geo_gamma[0])
        done_batches = skip_batches                 # resumed mid-epoch: those batches are done
        if skip_batches:
            batches = batches[skip_batches:]
            skip_batches = 0
        for b_idx, pick in enumerate(batches):
            it += 1
            if it > total_iters:
                stop = True
                break
            # each target rolled out K times; owner[j] is rollout j's target index
            owner = np.repeat(pick, args.rollouts_per_target)
            envs = [all_envs[i] for i in owner]

            k_free = None
            if args.curriculum_every > 0:
                k_free = 1 + (epoch - 1) // args.curriculum_every
                c_terms = [terminal_state_from_adj(train[i][0], train[i][1], rng=rng)
                           for i in owner]
                prefixes = sampler.sample_backward_from_graphs(envs, c_terms, rng)
                trajs = sampler.sample(envs, prefixes=prefixes, free_steps=k_free)
            else:
                trajs = sampler.sample(envs)
            n_on = len(trajs)
            # replay: a share from the real training graphs (never evicted, fresh
            # labeling each draw), the rest from the buffer
            n_real = int(round(args.replay_real_frac * args.num_from_replay))
            r_envs, r_terms = [], []
            if n_real > 0:
                for ti in rng.integers(len(train), size=n_real):
                    r_envs.append(all_envs[ti])
                    r_terms.append(terminal_state_from_adj(train[ti][0], train[ti][1],
                                                           rng=rng))
            n_buf = args.num_from_replay - n_real
            if buffer is not None and n_buf > 0 and buffer.can_sample():
                items = buffer.sample(n_buf, rng)
                r_envs += [all_envs[ti] for ti, _ in items]
                r_terms += [terminal_from_codes(train[ti][0], ec) for ti, ec in items]
            if r_envs:
                trajs = trajs + sampler.sample_backward_from_graphs(r_envs, r_terms, rng)

            opt.zero_grad(set_to_none=True)
            opt_z.zero_grad(set_to_none=True)
            _, info = algo.backward_and_info(
                trajs, micro_bs=args.micro_batch, chunk=args.recompute_chunk)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            lr_used, lr_z_used = opt.param_groups[0]["lr"], opt_z.param_groups[0]["lr"]
            opt.step()
            opt_z.step()
            for sch in schedulers:
                sch.step()

            if args.ckpt_minutes > 0 and time.time() - last_ckpt >= 60 * args.ckpt_minutes:
                save_ckpt(epoch, batch=b_idx + done_batches, epoch_rng=epoch_rng)
                last_ckpt = time.time()

            if buffer is not None:
                for j in range(n_on):
                    # relaxed masks: only graphs with the exact target diagram are replayed
                    if algo.is_compliant(trajs[j]):
                        buffer.push(int(owner[j]), trajs[j].terminal.edge_code)

            info["iter"] = it
            info["epoch"] = epoch
            info["n_targets"] = len(pick)
            info["n_rollouts"] = n_on
            info["lr"] = lr_used                     # the LRs this step was taken with
            info["lr_z"] = lr_z_used
            info["grad_norm"] = float(gn)
            # completion over the policy's OWN rollouts -- replay trajectories
            # are completed by construction and would inflate the number
            info["completion_rate"] = float(np.mean(
                [t.completed for t in trajs[:n_on]]))
            if args.soft_mask:
                # relaxed masks: a completed graph need not match the target diagram
                info["compliant_rate"] = float(np.mean(
                    [algo.is_compliant(t) for t in trajs[:n_on]]))
            info["n_replay"] = len(trajs) - n_on
            if args.scorer == "geofid":
                # geometry of the policy's OWN finished graphs (replay ones are excluded)
                pen = [t.geo_penalty for t in trajs[:n_on]
                       if t.completed and t.geo_penalty is not None]
                if pen:
                    info["geo_penalty"] = float(np.mean(pen))
                info["geo_gamma"] = scorer.gamma
            if k_free is not None:
                info["free_steps"] = k_free
                # share of rollouts the policy built from the empty graph
                info["fully_free"] = float(np.mean(
                    [e.sched.num_edges <= k_free for e in envs]))
            hist.append(info)
            ep_stats.append(info)

            if args.log_every and it % args.log_every == 0:
                el = time.time() - t0
                print(f"  it {it:7d} | loss {info['loss']:10.3f} "
                      f"| logZ {info['logZ']:8.3f} "
                      f"| complete {info['completion_rate']:5.2f} "
                      f"| {el/it:.2f}s/it", flush=True)

        if ep_stats:
            el = time.time() - t0
            agg = lambda k: float(np.mean([s[k] for s in ep_stats]))
            gagg = lambda k: float(np.mean([s[k] for s in ep_stats if k in s] or [np.nan]))
            print(f"epoch {epoch:6d}/{n_epochs} | it {it:7d} "
                  f"| loss {agg('loss'):10.3f} | logZ {agg('logZ'):8.3f} "
                  f"| complete {agg('completion_rate'):5.2f} "
                  + (f"| compliant {gagg('compliant_rate'):5.2f} " if args.soft_mask else "")
                  + f"| logR {agg('log_r'):8.2f} | steps {agg('mean_steps'):5.1f} "
                  f"| lr {agg('lr'):.1e} | {el/max(1, epoch - start_epoch + 1):.2f}s/ep"
                  + (f" | last {int(agg('free_steps'))} edges free, {agg('fully_free'):.0%} "
                     f"of rollouts fully free" if args.curriculum_every > 0 else "")
                  + ((f" | geo cost {gagg('geo_cost'):.4f}"
                      + (f" (best {gagg('geo_best'):.4f})" if args.geo_mode == "candidates" else ""))
                     if args.geo_weight > 0 else "")
                  + (f" | geo penalty {gagg('geo_penalty'):.3f} (gamma {gagg('geo_gamma'):.2f})"
                     if args.scorer == "geofid" else ""),
                  flush=True)

        snap = ((args.snapshot_every > 0 and epoch % args.snapshot_every == 0)
                or (args.snapshot_hours > 0 and time.time() - last_snap >= 3600 * args.snapshot_hours))
        if epoch % args.ckpt_every == 0 or epoch == n_epochs or stop or snap:
            save_ckpt(epoch)
            (out / "history.json").write_text(json.dumps(hist))
            if snap:                            # a full copy: it can be sampled or resumed from
                shutil.copyfile(out / "ckpt.pt", out / f"ckpt_e{epoch:05d}.pt")
                last_snap = time.time()
                print(f"[snapshot] kept ckpt_e{epoch:05d}.pt", flush=True)

    print(f"[done] {epoch} epochs, {it} steps, {time.time()-t0:.0f}s this session -> {out}",
          flush=True)


if __name__ == "__main__":
    main()
