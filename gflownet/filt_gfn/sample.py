"""Sample a trained PD-compliant GFlowNet on held-out target PDs.

    python -m filt_gfn.sample --run runs/comm20_maxlikelihood_seed42

For every target PD of the split, draws --n-samples rollouts and reports:

    completion     fraction of rollouts that served every quota (Stop reached)
    PD-compliant   fraction of COMPLETED rollouts whose degree-filtration diagram
                   equals the target's -- a check of the MDP, which guarantees it
    spectral dist  mean squared difference between the sorted normalised-Laplacian
                   spectra of a completed rollout and its target graph (0 = same
                   spectrum); reported for every run, whatever scorer it trained with

Dead ends are then FORCED to finish (evaluation only -- training is unchanged): the
missing edges are placed with the MDP's rules relaxed, greedily breaking as few as
possible, and the result is scored for violations:
    forced edges   edges placed outside the rules
    degree         nodes whose final degree differs from their intended one
    PD miss H0/H1  points of the target diagram the forced graph does not reproduce

Writes into the run dir:
    samples_<split>.pkl          per target: target adj, every rollout's adj/completed,
                                 and each dead end's forced completion + violations
    sample_metrics_<split>.json  completion / compliance / violations, overall and per target
    samples_<split>/target_<i>.png   target i's original graph next to all its rollouts;
                                 dead ends drawn forced to finish, forced edges dashed red
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from filt_gfn.env import TopoEnv
from filt_gfn.gfn import TopoSampler
from filt_gfn.models import TopoGFN
from filt_gfn.filtrations import REGISTRY as FILTRATIONS
from filt_gfn.train import load_targets
from filt_gfn.actions import rule_of
from filt_gfn.score import laplacian_spectrum, spectral_distance
from filt_gfn.utils.persistence import persistence_diagrams


def force_complete(adj: np.ndarray, sched, rng):
    """Finish a dead-ended graph: place its missing edges with the rules relaxed.

    Each forced edge is the free pair that breaks the fewest rules, in this order:
    first the edge KIND -- join two components while the finished graph still needs
    merges (more components than the target's), otherwise close a cycle inside one --
    then CAPACITY, preferring endpoints still below their intended degree.  Ties are
    broken at random.  Stops early only if the graph is already complete (no free pair).
    Returns (adjacency, [forced (u, v), ...]).
    """
    import networkx as nx
    A = np.asarray(adj).astype(bool).copy()
    n = sched.num_nodes
    c_target = n - int(sched.deaths.sum())          # components of a compliant graph
    missing = sched.num_edges - int(A.sum() // 2)
    iu, iv = np.triu_indices(n, 1)
    forced = []
    for _ in range(missing):
        free = ~A[iu, iv]
        if not free.any():
            break
        comp = np.empty(n, dtype=np.int64)
        for ci, cc in enumerate(nx.connected_components(nx.from_numpy_array(A))):
            comp[list(cc)] = ci
        same = comp[iu] == comp[iv]
        kind_ok = ~same if comp.max() + 1 > c_target else same
        cap = rule_of(sched).want_more(A)
        over = (cap[iu] <= 0).astype(np.int64) + (cap[iv] <= 0).astype(np.int64)
        cost = np.where(free, (~kind_ok) * 10 + over, np.iinfo(np.int64).max)
        best = np.flatnonzero(cost == cost.min())
        j = best[rng.integers(len(best))]
        A[iu[j], iv[j]] = A[iv[j], iu[j]] = True
        forced.append((int(iu[j]), int(iv[j])))
    return A, forced


def violations(A_forced: np.ndarray, sched, forced) -> dict:
    """How far a forced completion is from compliance with its target, in the chosen
    filtration's own diagram (values, H0 and H1 points missing from the forced graph)."""
    filt = rule_of(sched)
    got, want = filt.diagram_adj(A_forced), filt.target
    miss = want - got
    vals = sorted(filt.values(np.asarray(A_forced, dtype=bool)))
    return {"forced_edges": len(forced),
            "degree_violations": int(sum(a != b for a, b in zip(vals, sorted(sched.value)))),
            "pd_miss_h0": int(sum(m for (dim, _, _), m in miss.items() if dim == 0)),
            "pd_miss_h1": int(sum(m for (dim, _, _), m in miss.items() if dim >= 1)),
            "pd_exact": got == want}


def iso_classes(adjs) -> list:
    """Isomorphism class id of each graph.  Graphs are bucketed by WL hash and adjacency
    spectrum (both isomorphism invariants), then compared exactly with VF2++ inside a
    bucket, so the exact test almost only ever runs on graphs that are isomorphic."""
    import networkx as nx
    buckets, ids, n_cls = {}, [], 0
    for A in adjs:
        B = np.asarray(A) != 0
        G = nx.from_numpy_array(B)
        key = (nx.weisfeiler_lehman_graph_hash(G, iterations=3),
               tuple(np.round(np.linalg.eigvalsh(B.astype(np.float64)), 6)))
        reps = buckets.setdefault(key, [])
        for cid, R in reps:
            if nx.vf2pp_is_isomorphic(G, R):
                ids.append(cid)
                break
        else:
            reps.append((n_cls, G))
            ids.append(n_cls)
            n_cls += 1
    return ids


def uniqueness(targets, rollouts, train_adjs):
    """How distinct the COMPLETED samples are, up to isomorphism.

    unique_within_target   distinct graphs / completed samples, per diagram, averaged
                           over the diagrams with a completed sample
    unique_overall         distinct graphs / completed samples over the whole split
    same_as_source         share of completed samples isomorphic to their own target's
                           source graph (the one the diagram was computed from)
    in_train               share isomorphic to some training graph (1 - novelty)
    Returns (summary dict, per-target list of {"distinct", "same_as_source"}).
    """
    done = [(i, a) for i, rs in enumerate(rollouts) for a, c in rs if c]
    ids = iso_classes([a for _, a in done] + list(targets) + list(train_adjs))
    n = len(done)
    gen, src = ids[:n], ids[n:n + len(targets)]
    train = set(ids[n + len(targets):])
    per, it = [], iter(gen)
    for i, rs in enumerate(rollouts):
        cls = [next(it) if c else None for _, c in rs]          # class id per rollout, None = dead end
        mine = [g for g in cls if g is not None]
        first = {}
        dup_of = [None if g is None else first.setdefault(g, j) for j, g in enumerate(cls)]
        per.append({"distinct": len(set(mine)), "same_as_source": sum(g == src[i] for g in mine),
                    "completed": len(mine),
                    # for each rollout: index of the first rollout it is isomorphic to (itself if new)
                    "dup_of": dup_of})
    has = [p for p in per if p["completed"]]
    summary = {
        "n_completed": n,
        "unique_within_target": float(np.mean([p["distinct"] / p["completed"] for p in has])) if has else None,
        "distinct_per_target_mean": float(np.mean([p["distinct"] for p in has])) if has else None,
        "unique_overall": len(set(gen)) / n if n else None,
        "same_as_source": sum(p["same_as_source"] for p in per) / n if n else None,
        "in_train": sum(g in train for g in gen) / n if n else None,
    }
    return summary, per


def report_uniqueness(u: dict) -> None:
    if not u["n_completed"]:
        return
    print(f"[sample] uniqueness of {u['n_completed']} completed samples: distinct within a "
          f"diagram {u['unique_within_target']:.3f} ({u['distinct_per_target_mean']:.1f} graphs per "
          f"diagram) | distinct overall {u['unique_overall']:.3f} | same as the diagram's source "
          f"graph {u['same_as_source']:.3f} | isomorphic to a training graph {u['in_train']:.3f}",
          flush=True)


def load_model(ckpt: dict, device: str) -> TopoGFN:
    a = ckpt["args"]
    model = TopoGFN(num_emb=a["num_emb"], num_layers=a["num_layers"],
                    num_mlp_layers=a["num_mlp_layers"], rank=a["rank"],
                    pd_dim=a["pd_emb"], learn_pb=a["backward"] != "uniform",
                    pair_features=a.get("pair_features", False),
                    lookahead=a.get("lookahead", 0), soft_mask=a.get("soft_mask", 0.0),
                    node_in=FILTRATIONS[a.get("filtration", "degree")].num_node_features,
                    pd_in=FILTRATIONS[a.get("filtration", "degree")].num_pd_features,
                    pair_mlp=a.get("pair_mlp", False))
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


def plot(targets, rollouts, forced, per_target, out_dir: Path, run_name: str, dataset: str):
    """One image per target: the original graph, then every rollout for its PD.
    Dead ends are drawn forced to finish, forced edges dashed red, violations in the title."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx

    def draw(ax, A, label, color, seed, forced_edges=()):
        G = nx.from_numpy_array(np.asarray(A) != 0)
        pos = nx.spring_layout(G, seed=seed)
        fset = {tuple(sorted(e)) for e in forced_edges}
        base = [e for e in G.edges() if tuple(sorted(e)) not in fset]
        nx.draw_networkx_edges(G, pos, edgelist=base, ax=ax, width=0.6, alpha=0.7)
        if fset:
            nx.draw_networkx_edges(G, pos, edgelist=list(fset), ax=ax, width=1.2,
                                   edge_color="#d62728", style="dashed")
        nx.draw_networkx_nodes(G, pos, ax=ax, node_size=14, node_color=color, linewidths=0)
        ax.set_title(label, fontsize=8)
        ax.set_axis_off()

    out_dir.mkdir(exist_ok=True)
    for i, (A_t, rs, fs, p) in enumerate(zip(targets, rollouts, forced, per_target)):
        k = len(rs)
        if k > 12:
            _plot_grid(plt, draw, i, A_t, rs, fs, p, out_dir, run_name, dataset)
            continue
        fig, axes = plt.subplots(1, k + 1, figsize=(2.1 * (k + 1), 2.7), squeeze=False)
        draw(axes[0, 0], A_t, f"target {i} (original)  n={len(A_t)}", "#4c72b0", i)
        for c, ((adj, done), f) in enumerate(zip(rs, fs), start=1):
            if done:
                draw(axes[0, c], adj, f"sample {c}: ✓ complete", "#55a868", i * k + c)
            else:
                draw(axes[0, c], f["adj"],
                     f"sample {c}: ✗ dead end, +{f['forced_edges']} forced\n"
                     f"deg≠ {f['degree_violations']} | PD miss H0 {f['pd_miss_h0']}, "
                     f"H1 {f['pd_miss_h1']}",
                     "#dd8452", i * k + c, forced_edges=f["edges"])
        fig.suptitle(f"GFN on {dataset} ({run_name}), held-out PD {i}: original + {k} samples\n"
                     f"completed {p['completed']}/{k}, PD-compliant {p['compliant']}/{p['completed']}"
                     f"  |  dead ends forced to finish (red dashed = forced edges)",
                     fontsize=10)
        fig.tight_layout()
        fig.savefig(out_dir / f"target_{i:03d}.png", dpi=110)
        plt.close(fig)


def _plot_grid(plt, draw, i, A_t, rs, fs, p, out_dir, run_name, dataset, ncols: int = 11):
    """Many samples of one target on a grid: the original first, then every rollout.
    Green = completed and new, grey = completed but isomorphic to an earlier sample
    (labelled with that sample's number), orange = dead end drawn forced to finish."""
    k = len(rs)
    nrows = int(np.ceil((k + 1) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.75 * ncols, 1.9 * nrows + 0.9), squeeze=False)
    for ax in axes.ravel():
        ax.set_axis_off()
    draw(axes[0, 0], A_t, f"ORIGINAL  n={len(A_t)}", "#4c72b0", i)
    dup_of = p.get("dup_of") or list(range(k))
    for c, ((adj, done), f) in enumerate(zip(rs, fs), start=1):
        ax = axes[c // ncols, c % ncols]
        if not done:
            draw(ax, f["adj"], f"{c}: dead end +{f['forced_edges']}", "#dd8452", i * k + c,
                 forced_edges=f["edges"])
        elif dup_of[c - 1] != c - 1:
            draw(ax, adj, f"{c}: same as {dup_of[c - 1] + 1}", "#8c8c8c", i * k + c)
        else:
            draw(ax, adj, f"{c}", "#55a868", i * k + c)
    fig.suptitle(f"GFN on {dataset} ({run_name}), held-out PD {i}: original + {k} samples   |   "
                 f"completed {p['completed']}/{k}, all with the target's diagram: "
                 f"{p['compliant']}/{p['completed']}   |   distinct (non-isomorphic) "
                 f"{p.get('distinct', '?')}/{p['completed']}\n"
                 f"green = completed, new   grey = completed, isomorphic to an earlier sample   "
                 f"orange = dead end, forced to finish (red dashed = forced edges)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_dir / f"target_{i:03d}.png", dpi=90)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run dir holding ckpt.pt")
    ap.add_argument("--ckpt", default="ckpt.pt",
                    help="checkpoint file inside the run dir, e.g. a kept snapshot "
                         "ckpt_e00200.pt; outputs then get an _e<epoch> suffix")
    ap.add_argument("--data-root", default=None, help="defaults to the one training used")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-samples", type=int, default=10, help="rollouts per target")
    ap.add_argument("--max-targets", type=int, default=None,
                    help="sample only this many targets of the split, drawn at random with "
                         "--seed (e.g. 25 training graphs, to compare seen against held-out "
                         "diagrams). Outputs get a _n<N> suffix.")
    ap.add_argument("--lookahead", type=int, default=None,
                    help="override the run's feasibility look-ahead for this sampling "
                         "(0 = off). The mask has no parameters, so it can be tested on "
                         "any checkpoint; outputs then get a _la<N> suffix and the run's "
                         "own results are left alone.")
    ap.add_argument("--feasibility", default=None, choices=["off", "exact"],
                    help="override the run's feasibility mask for this sampling (degree "
                         "filtration only; default: the run's own, off for runs trained "
                         "before the flag). exact = drop every move whose child fails the "
                         "sound multi-step test (filtrations/feasibility.py). Parameter-free, "
                         "so it applies to any checkpoint; outputs then get a _feas<mode> "
                         "suffix and the run's own results are left alone.")
    ap.add_argument("--out-dir", default=None,
                    help="write samples / metrics / images here instead of into the run dir")
    ap.add_argument("--no-plots", action="store_true", help="skip the per-target images")
    ap.add_argument("--uniqueness-only", action="store_true",
                    help="do not sample: read this run's saved samples_<split>.pkl, compute "
                         "the uniqueness metrics and add them to its metrics json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    run = Path(args.run)
    ckpt = torch.load(run / args.ckpt, map_location=args.device, weights_only=False)
    targs = ckpt["args"]
    dataset = targs["dataset"]
    root = (args.data_root or targs.get("data_root")
            or str(Path(__file__).resolve().parents[1] / "data"))
    model = load_model(ckpt, args.device)
    tag = "" if args.ckpt == "ckpt.pt" else f"_e{ckpt.get('epoch')}"    # keep the run's own outputs
    if args.lookahead is not None and args.lookahead != model.lookahead:
        model.lookahead = args.lookahead
        tag += f"_la{args.lookahead}"

    fname = targs.get("filtration", "degree")
    feas = args.feasibility or targs.get("feasibility", "off")
    if feas != targs.get("feasibility", "off"):
        tag += f"_feas{feas}"
    mk = dict(filtration=fname, tie_fix=targs.get("tie_fix", False))
    if feas != "off":
        mk["feasibility"] = feas
    tg = load_targets(dataset, args.split, root, targs.get("max_nodes"), **mk)
    if args.max_targets and args.max_targets < len(tg):
        keep = np.sort(np.random.default_rng(args.seed).choice(len(tg), args.max_targets, replace=False))
        tg = [tg[i] for i in keep]
        tag += f"_n{args.max_targets}"
    if args.n_samples != 10:
        tag += f"_s{args.n_samples}"            # never overwrite the standard 10-sample outputs
    train_adjs = [A for _, A in load_targets(dataset, "train", root, targs.get("max_nodes"), filtration=fname)]
    out_dir = Path(args.out_dir) if args.out_dir else run
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.uniqueness_only:
        with open(out_dir / f"samples_{args.split}{tag}.pkl", "rb") as f:
            S = pickle.load(f)
        u, per = uniqueness(S["targets"], S["rollouts"], train_adjs)
        mfile = out_dir / f"sample_metrics_{args.split}{tag}.json"
        metrics = json.loads(mfile.read_text())
        metrics["uniqueness"] = u
        for p, q in zip(metrics["per_target"], per):
            p["distinct"], p["same_as_source"] = q["distinct"], q["same_as_source"]
        mfile.write_text(json.dumps(metrics, indent=1))
        print(f"[sample] {dataset}/{args.split}: uniqueness of the saved samples -> {mfile}", flush=True)
        report_uniqueness(u)
        return
    envs = [TopoEnv(s) for s, _ in tg]
    print(f"[sample] {dataset}/{args.split}: {len(tg)} targets x {args.n_samples} rollouts, "
          f"ckpt epoch {ckpt.get('epoch')}, lookahead {model.lookahead}, feasibility {feas} "
          f"-> {out_dir}", flush=True)

    sampler = TopoSampler(model, temp_type=targs.get("temp_type", 1.0),
                          temp_merge=targs.get("temp_merge", 1.0),
                          temp_cycle=targs.get("temp_cycle", 1.0))
    rollouts = [[] for _ in tg]                 # per target: [(adj, completed), ...]
    n_forward = 0                               # policy evaluations of one state each
    import time as _time
    t_sample = _time.time()
    for _ in range(args.n_samples):
        for i, t in enumerate(sampler.sample(envs, keep_states=False)):
            n = t.env.sched.num_nodes
            rollouts[i].append((t.terminal.adj[:n, :n].copy(), bool(t.completed)))
            n_forward += t.n_steps + int(t.completed)       # every move, plus Stop
    t_sample = _time.time() - t_sample

    rng = np.random.default_rng(args.seed)
    per_target, n_done, n_ok, all_sd = [], 0, 0, []
    forced = [[] for _ in tg]                   # per target, aligned with rollouts
    all_v = []
    for i, ((sched, A), rs) in enumerate(zip(tg, rollouts)):
        filt = rule_of(sched)
        done = [adj for adj, c in rs if c]
        ok = sum(filt.compliant(adj) for adj in done)          # the filtration's own diagram
        ref = laplacian_spectrum(A)
        sd = [spectral_distance(adj, ref) for adj in done]
        all_sd += sd
        n_done += len(done)
        n_ok += ok
        tv = []
        for adj, c in rs:
            if c:
                forced[i].append(None)
                continue
            A_f, edges = force_complete(adj, sched, rng)
            v = violations(A_f, sched, edges)
            forced[i].append({"adj": A_f, "edges": edges, **v})
            tv.append(v)
        all_v += tv
        per_target.append({"n": sched.num_nodes, "completion": len(done) / len(rs),
                           "compliant": ok, "completed": len(done),
                           "spectral_dist_mean": float(np.mean(sd)) if sd else None,
                           "dead_end_forced_edges_mean":
                               float(np.mean([v["forced_edges"] for v in tv])) if tv else None})
    completion = np.array([p["completion"] for p in per_target])
    metrics = {
        "dataset": dataset, "split": args.split, "ckpt_epoch": ckpt.get("epoch"),
        "lookahead": model.lookahead, "feasibility": feas,
        "policy_state_evals": n_forward,
        "policy_state_evals_per_compliant_sample": (n_forward / n_ok) if n_ok else None,
        "sampling_seconds": t_sample,
        "n_targets": len(tg), "n_samples_per_target": args.n_samples,
        "completion": float(completion.mean()),
        "targets_with_any_completion": float((completion > 0).mean()),
        "pd_compliant_of_completed": (n_ok / n_done) if n_done else None,
        "filtration": fname, "tie_fix": mk["tie_fix"],
        "spectral_dist_to_target": float(np.mean(all_sd)) if all_sd else None,
        "spectral_dist_to_target_median": float(np.median(all_sd)) if all_sd else None,
        "dead_ends_forced": {
            "n": len(all_v),
            "forced_edges_mean": float(np.mean([v["forced_edges"] for v in all_v])) if all_v else None,
            "forced_edges_median": float(np.median([v["forced_edges"] for v in all_v])) if all_v else None,
            "degree_violations_mean": float(np.mean([v["degree_violations"] for v in all_v])) if all_v else None,
            "pd_miss_h0_mean": float(np.mean([v["pd_miss_h0"] for v in all_v])) if all_v else None,
            "pd_miss_h1_mean": float(np.mean([v["pd_miss_h1"] for v in all_v])) if all_v else None,
            "pd_exact_after_forcing": float(np.mean([v["pd_exact"] for v in all_v])) if all_v else None,
        },
        "per_target": per_target,
    }
    metrics["uniqueness"], uper = uniqueness([A for _, A in tg], rollouts, train_adjs)
    for p, q in zip(per_target, uper):
        p["distinct"], p["same_as_source"] = q["distinct"], q["same_as_source"]
        p["dup_of"] = q["dup_of"]
    fe = metrics["dead_ends_forced"]
    print(f"[sample] completion {metrics['completion']:.3f} | targets with >=1 completed "
          f"{metrics['targets_with_any_completion']:.3f} | PD-compliant {n_ok}/{n_done} | "
          f"spectral dist to target {metrics['spectral_dist_to_target']}", flush=True)
    print(f"[sample] filtration {fname}: {n_ok}/{n_done} completed samples have its exact "
          f"diagram", flush=True)
    if all_v:
        print(f"[sample] {fe['n']} dead ends forced to finish: forced edges mean "
              f"{fe['forced_edges_mean']:.2f} (median {fe['forced_edges_median']:.0f}) | degree "
              f"violations {fe['degree_violations_mean']:.2f} nodes | PD miss H0 "
              f"{fe['pd_miss_h0_mean']:.2f}, H1 {fe['pd_miss_h1_mean']:.2f} | diagram exact "
              f"after forcing {fe['pd_exact_after_forcing']:.0%}", flush=True)

    report_uniqueness(metrics["uniqueness"])

    with open(out_dir / f"samples_{args.split}{tag}.pkl", "wb") as f:
        pickle.dump({"targets": [A for _, A in tg], "rollouts": rollouts,
                     "forced": forced}, f)
    (out_dir / f"sample_metrics_{args.split}{tag}.json").write_text(json.dumps(metrics, indent=1))
    if not args.no_plots:
        plot([A for _, A in tg], rollouts, forced, per_target,
             out_dir / f"samples_{args.split}{tag}", run.name, dataset)
    print(f"[sample] wrote samples_{args.split}{tag}.pkl, sample_metrics_{args.split}{tag}.json "
          f"and {len(tg)} images in samples_{args.split}{tag}/", flush=True)


if __name__ == "__main__":
    main()
