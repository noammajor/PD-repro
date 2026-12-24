"""Time to K compliant graphs per held-out diagram: GFlowNet vs Algorithm 3 vs CP-SAT.

    python -m topo_gfn.time_to_k --method gfn   --run runs/comm20_maxlikelihood_seed42_...
    python -m topo_gfn.time_to_k --method algo3 --dataset comm20
    python -m topo_gfn.time_to_k --method cpsat --dataset comm20 --cp-sat-workers 32

For every target PD of the split the method generates graphs ONE AT A TIME until --k of
them are compliant (the graph's degree-filtration diagram equals the target's), or the
PD's budget (--max-seconds of generation time, --max-attempts) runs out.  One attempt is

    gfn     one rollout of the trained policy (a batch of one)
    algo3   one run of the randomised constructive generator, with a fresh seed
    cpsat   one solve call (model build + search), with a fresh seed

Per PD:
    seconds_to_k        generation time spent until the k-th compliant graph, FAILED
                        attempts included -- the cost of getting k usable samples
    compliant_seconds   time of each attempt that produced a compliant graph:
                        mean / min / max over that PD's compliant attempts

With --fixed-budget the PD is not stopped at --k: the method keeps generating for the whole
--max-seconds (a CP-SAT call is cut off at the PD's deadline), and the count of compliant
graphs in that time is the result; seconds_to_k is still recorded when k is passed.
--save-graphs appends every compliant graph to <output>.graphs.jsonl.

gfn with --batch B rolls out B copies of the PD in one call, which is how the GPU is used at
scale; the call's time is shared equally between its B rollouts.

algo3 with --workers N (needs --fixed-budget) runs N independent processes on each PD, each
with its own seeds and each for --max-seconds of generation time, so the PD takes the same
wall time as on one core and yields about N times the graphs.  Each process keeps only its
first few graphs: `distinct` is then counted on that sample (`distinct_of` graphs), and the
per-graph median is not available.

Only generation is timed.  Loading, the diagram check that decides compliance, and the
isomorphism check behind `distinct` all run outside the clock; so do one untimed warm-up
rollout (gfn) and, on cuda, a device synchronise around every timed call.

Writes time_to_k/<dataset>_<method>[_cpu]_<split>.json under --out (default: the run dir
for gfn, runs/ otherwise).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cpu"))   # solvers: Algorithm 3, CP-SAT (cpu/solvers)

from topo_gfn.utils.filtrations import degree_filtration
from topo_gfn.utils.persistence import persistence_diagrams


def diagram(G: nx.Graph):
    nt, et, _ = degree_filtration(G)
    pd0, pd1 = persistence_diagrams(nt, et)
    return sorted(pd0), sorted(pd1)


def load_pds(dataset: str, split: str, data_root: str, max_nodes: int = None):
    """Benchmark split -> one dict per graph: G (nodes 0..n-1), pd0, pd1."""
    from topo_gfn.utils.dataset_utils import load_split, pyg_to_nx
    out = []
    for d in load_split(data_root, dataset, split):
        G = pyg_to_nx(d)
        if max_nodes and G.number_of_nodes() > max_nodes:
            continue
        G = nx.convert_node_labels_to_integers(G, ordering="sorted")
        nt, et, _ = degree_filtration(G)
        pd0, pd1 = persistence_diagrams(nt, et)
        out.append({"G": G, "pd0": pd0, "pd1": pd1})
    return out


def stats(x):
    if not len(x):
        return None
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "min": float(x.min()), "max": float(x.max()),
            "median": float(np.median(x)), "n": int(len(x))}


def time_pd(generate, want, k: int, max_seconds: float, max_attempts: int = None,
            fixed: bool = False, on_graph=None):
    """Call generate(attempt, seconds_left) -> (seconds, nx.Graph | None) until k compliant
    graphs, or for the whole budget when ``fixed``.  generate may also return a LIST of
    graphs / Nones (one batched call): each then counts as an attempt of seconds / len."""
    ok_t, fail_t, graphs, spent, to_k = [], [], [], 0.0, None
    while (fixed or to_k is None) and spent < max_seconds \
            and not (max_attempts and len(ok_t) + len(fail_t) >= max_attempts):
        attempt = len(ok_t) + len(fail_t)
        dt, H = generate(attempt, max_seconds - spent)
        spent += dt
        Hs = H if isinstance(H, list) else [H]
        each = dt / len(Hs)
        for j, H in enumerate(Hs):
            if H is not None and diagram(H) == want:    # checked off the clock
                ok_t.append(each)
                graphs.append(H)
                if len(ok_t) == k:
                    to_k = spent
                if on_graph:
                    on_graph(attempt + j, each, spent, H)
            else:
                fail_t.append(each)
    # non-isomorphic graphs: only graphs with the same WL hash need the exact test
    buckets = {}
    for H in graphs:
        b = buckets.setdefault(nx.weisfeiler_lehman_graph_hash(H, iterations=4), [])
        if not any(nx.is_isomorphic(H, D) for D in b):
            b.append(H)
    return {"attempts": len(ok_t) + len(fail_t), "compliant": len(ok_t),
            "distinct": sum(map(len, buckets.values())),
            "reached_k": to_k is not None, "seconds_to_k": to_k, "seconds_spent": spent,
            "compliant_seconds": stats(ok_t), "failed_seconds": stats(fail_t)}


def _algo3_worker(a):
    """One process of the parallel Algorithm 3: generate for `budget` seconds of generation time."""
    pd0, pd1, want, seed0, budget, keep = a
    from solvers.algo3 import degree_filtration_pd_equivalent
    spent = ok_sum = fail_sum = 0.0
    attempts = ok = 0
    ok_min, ok_max, kept = float("inf"), 0.0, []
    while spent < budget:
        t0 = time.perf_counter()
        r = degree_filtration_pd_equivalent(pd0, pd1, seed=seed0 + attempts)
        dt = time.perf_counter() - t0
        spent += dt
        if r.ok and diagram(r.H) == want:               # checked off the clock
            ok += 1
            ok_sum += dt
            ok_min, ok_max = min(ok_min, dt), max(ok_max, dt)
            if len(kept) < keep:
                kept.append((spent, attempts, dt, sorted(map(sorted, r.H.edges()))))
        else:
            fail_sum += dt
        attempts += 1
    return {"attempts": attempts, "ok": ok, "ok_sum": ok_sum, "ok_min": ok_min, "ok_max": ok_max,
            "fail_sum": fail_sum, "spent": spent, "kept": kept}


def algo3_parallel_pd(pool, pd, want, i, args):
    """Algorithm 3 on one PD with args.workers processes -> (time_pd-style dict, kept graphs)."""
    W = args.workers
    keep = max(args.k, -(-(args.save_max or 1000) // W))
    base = args.seed * 10**12 + i * 10**9
    R = pool.map(_algo3_worker, [(pd["pd0"], pd["pd1"], want, base + w * 10**6, args.max_seconds, keep)
                                 for w in range(W)], chunksize=1)
    ok, att = sum(r["ok"] for r in R), sum(r["attempts"] for r in R)
    kept = sorted(g for r in R for g in r["kept"])      # by the generation time they appeared at
    n = pd["G"].number_of_nodes()
    buckets = {}
    for _, _, _, edges in kept:
        H = nx.empty_graph(n)
        H.add_edges_from(edges)
        b = buckets.setdefault(nx.weisfeiler_lehman_graph_hash(H, iterations=4), [])
        if not any(nx.is_isomorphic(H, D) for D in b):
            b.append(H)
    fails = att - ok
    return {"attempts": att, "compliant": ok, "distinct": sum(map(len, buckets.values())),
            "distinct_of": len(kept), "workers": W,
            # every process keeps its first >= k graphs, so the k-th earliest overall is among them
            "reached_k": ok >= args.k, "seconds_to_k": kept[args.k - 1][0] if ok >= args.k else None,
            "seconds_spent": max(r["spent"] for r in R),
            "compliant_seconds": {"mean": sum(r["ok_sum"] for r in R) / ok, "median": None,
                                  "min": min(r["ok_min"] for r in R), "max": max(r["ok_max"] for r in R),
                                  "n": ok} if ok else None,
            "failed_seconds": {"mean": sum(r["fail_sum"] for r in R) / fails, "n": fails} if fails else None,
            }, kept


def gfn_generator(args):
    """-> (dataset, pds, make(pd) -> generate, hardware, extra)"""
    import torch
    from topo_gfn.actions import PDSchedule
    from topo_gfn.env import TopoEnv
    from topo_gfn.gfn import TopoSampler
    from topo_gfn.sample import load_model

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(Path(args.run) / "ckpt.pt", map_location=dev, weights_only=False)
    targs = ckpt["args"]
    root = (args.data_root or targs.get("data_root")
            or str(Path(__file__).resolve().parents[1] / "data"))
    model = load_model(ckpt, dev)
    sampler = TopoSampler(model, temp_type=targs.get("temp_type", 1.0),
                          temp_merge=targs.get("temp_merge", 1.0),
                          temp_cycle=targs.get("temp_cycle", 1.0))
    pds = load_pds(targs["dataset"], args.split, root, targs.get("max_nodes"))
    cuda = dev.startswith("cuda")

    def rollout(env):
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        ts = sampler.sample([env] * args.batch, keep_states=False)
        if cuda:
            torch.cuda.synchronize()
        return time.perf_counter() - t0, ts

    rollout(TopoEnv(PDSchedule.from_pd(pds[0]["pd0"], pds[0]["pd1"])))      # warm-up, not counted

    def make(pd):
        env = TopoEnv(PDSchedule.from_pd(pd["pd0"], pd["pd1"]))
        n = env.sched.num_nodes

        def generate(attempt, left):
            dt, ts = rollout(env)
            Hs = [nx.from_numpy_array(t.terminal.adj[:n, :n] != 0) if t.completed else None for t in ts]
            return dt, (Hs if args.batch > 1 else Hs[0])
        return generate

    hw = torch.cuda.get_device_name(0) if cuda else f"cpu, {args.threads} thread(s)"
    return targs["dataset"], pds, make, hw + (f", batch {args.batch}" if args.batch > 1 else ""), \
        {"device": dev, "run": str(args.run), "ckpt_epoch": ckpt.get("epoch"), "batch": args.batch}


def algo3_generator(args):
    from solvers.algo3 import degree_filtration_pd_equivalent
    pds = load_pds(args.dataset, args.split, args.data_root, args.max_nodes)

    def make(pd, i=[0]):
        base = args.seed * 1_000_000_000 + i[0] * 10_000_000
        i[0] += 1

        def generate(attempt, left):
            t0 = time.perf_counter()
            r = degree_filtration_pd_equivalent(pd["pd0"], pd["pd1"], seed=base + attempt)
            return time.perf_counter() - t0, (r.H if r.ok else None)
        return generate

    return args.dataset, pds, make, f"cpu, {args.workers} process(es)", {"workers": args.workers}


def cpsat_generator(args):
    from solvers.cp_sat import degree_filtration_ph, solve
    pds = load_pds(args.dataset, args.split, args.data_root, args.max_nodes)

    def make(pd, i=[0]):
        p0, p1 = degree_filtration_ph(pd["G"])
        base = args.seed * 1_000_000 + i[0] * 10_000
        i[0] += 1

        def generate(attempt, left):
            t0 = time.perf_counter()
            H = solve(p0, p1, time_limit=args.time_limit, verbose=False,
                      cp_sat_workers=args.cp_sat_workers, seed=base + attempt,
                      deadline=t0 + left if args.fixed_budget else None)
            return time.perf_counter() - t0, H
        return generate

    return args.dataset, pds, make, f"cpu, {args.cp_sat_workers} CP-SAT worker(s)", \
        {"time_limit": args.time_limit, "cp_sat_workers": args.cp_sat_workers}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["gfn", "algo3", "cpsat"])
    ap.add_argument("--run", default=None, help="gfn: run dir holding ckpt.pt")
    ap.add_argument("--dataset", default=None, help="algo3 / cpsat: comm20 | enzymes | planar | sbm")
    ap.add_argument("--data-root", default=None,
                    help="gfn: defaults to the one training used; algo3 / cpsat: required")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-nodes", type=int, default=None,
                    help="algo3 / cpsat: skip larger graphs (gfn uses its training value)")
    ap.add_argument("--k", type=int, default=5, help="compliant graphs to reach per PD")
    ap.add_argument("--max-seconds", type=float, default=1800.0,
                    help="generation-time budget per PD; a PD that has not reached --k by "
                         "then is reported as not reached")
    ap.add_argument("--max-attempts", type=int, default=None, help="attempt budget per PD")
    ap.add_argument("--fixed-budget", action="store_true",
                    help="do not stop a PD at --k: generate for the whole --max-seconds and "
                         "count the compliant graphs; a cpsat call is cut off at the deadline")
    ap.add_argument("--save-graphs", action="store_true",
                    help="append every compliant graph to <output>.graphs.jsonl")
    ap.add_argument("--save-max", type=int, default=None,
                    help="with --save-graphs: keep only the first N compliant graphs of each PD "
                         "(the counts in the json always cover all of them)")
    ap.add_argument("--tag", default="", help="suffix for the output file name, e.g. _w64")
    ap.add_argument("--max-targets", type=int, default=None, help="only the first N PDs of the split")
    ap.add_argument("--time-limit", type=float, default=1800.0, help="cpsat: seconds per solve call")
    ap.add_argument("--cp-sat-workers", type=int, default=32)
    ap.add_argument("--batch", type=int, default=1,
                    help="gfn: rollouts of the PD per call (one GPU forward pass serves them all)")
    ap.add_argument("--workers", type=int, default=1,
                    help="algo3 with --fixed-budget: independent processes per PD")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None, help="gfn: cuda (default if available) | cpu")
    ap.add_argument("--threads", type=int, default=1, help="gfn: torch threads")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.method == "gfn":
        if not args.run:
            ap.error("--method gfn needs --run")
        dataset, pds, make, hw, extra = gfn_generator(args)
    else:
        if not (args.dataset and args.data_root):
            ap.error(f"--method {args.method} needs --dataset and --data-root")
        dataset, pds, make, hw, extra = (algo3_generator if args.method == "algo3" else cpsat_generator)(args)
    if args.max_targets:
        pds = pds[:args.max_targets]
    pool = None
    if args.workers > 1:
        if args.method != "algo3" or not args.fixed_budget:
            ap.error("--workers needs --method algo3 and --fixed-budget")
        import multiprocessing
        pool = multiprocessing.get_context("fork").Pool(args.workers)

    tag = f"{dataset}_{args.method}" + ("_cpu" if extra.get("device") == "cpu" else "") + args.tag
    out_dir = Path(args.out or (args.run if args.method == "gfn" else "runs")) / "time_to_k"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{tag}_{args.split}.json"
    gpath = out_dir / f"{tag}_{args.split}.graphs.jsonl"
    if args.save_graphs:
        gpath.write_text("")
    print(f"[time] {dataset}/{args.split}, {args.method}: {len(pds)} PDs, "
          + (f"the whole budget on each ({args.max_seconds:.0f} s" if args.fixed_budget
             else f"until {args.k} compliant graphs each (budget {args.max_seconds:.0f} s")
          + (f", {args.max_attempts} attempts" if args.max_attempts else "") + f" per PD), {hw}", flush=True)

    per_target = []
    for i, pd in enumerate(pds):
        G = pd["G"]

        saved = [0]

        def on_graph(attempt, dt, spent, H, i=i, saved=saved):
            saved[0] += 1
            if args.save_max and saved[0] > args.save_max:
                return
            with open(gpath, "a") as fh:
                fh.write(json.dumps({"target": i, "attempt": attempt, "seconds": round(dt, 4),
                                     "at": round(spent, 4), "n": H.number_of_nodes(),
                                     "edges": sorted(map(sorted, H.edges()))}) + "\n")
        if pool is not None:
            p, kept = algo3_parallel_pd(pool, pd, diagram(G), i, args)
            if args.save_graphs:
                with open(gpath, "a") as fh:
                    for at, attempt, dt, edges in kept[:args.save_max or len(kept)]:
                        fh.write(json.dumps({"target": i, "attempt": attempt, "seconds": round(dt, 4),
                                             "at": round(at, 4), "n": G.number_of_nodes(),
                                             "edges": edges}) + "\n")
        else:
            p = time_pd(make(pd), diagram(G), args.k, args.max_seconds, args.max_attempts,
                        fixed=args.fixed_budget, on_graph=on_graph if args.save_graphs else None)
        p = {"target": i, "n": G.number_of_nodes(), "edges": G.number_of_edges(), **p}
        per_target.append(p)
        c = p["compliant_seconds"]
        print(f"[time] PD {i:3d} n={p['n']:3d} |E|={p['edges']:4d} | "
              + (f"{p['compliant']:5d} compliant in {p['seconds_spent']:9.3f} s" if args.fixed_budget
                 else f"{args.k} compliant in {p['seconds_to_k']:9.3f} s" if p["reached_k"]
                 else f"NOT reached ({p['compliant']}/{args.k}) in {p['seconds_spent']:9.3f} s")
              + f" | {p['attempts']:7d} attempts | distinct {p['distinct']}"
              + (f"/{p['distinct_of']} sampled" if "distinct_of" in p else "") + " | per compliant graph "
              + (f"mean {c['mean']:.4f} min {c['min']:.4f} max {c['max']:.4f} s" if c else "-"),
              flush=True)

        reached = [q["seconds_to_k"] for q in per_target if q["reached_k"]]
        out = {
            "dataset": dataset, "split": args.split, "method": args.method, "hardware": hw,
            "k": args.k, "max_seconds": args.max_seconds, "max_attempts": args.max_attempts,
            "fixed_budget": args.fixed_budget,
            "seed": args.seed, **extra,
            "n_targets": len(pds), "targets_done": len(per_target), "targets_reached_k": len(reached),
            "seconds_to_k": stats(reached),                  # over the PDs that reached k
            # mean over PDs of each PD's mean time per compliant graph
            "compliant_seconds_per_pd_mean": stats([q["compliant_seconds"]["mean"] for q in per_target
                                                    if q["compliant_seconds"]]),
            "attempts": int(sum(q["attempts"] for q in per_target)),
            "compliant": int(sum(q["compliant"] for q in per_target)),
            "per_target": per_target,
        }
        path.write_text(json.dumps(out, indent=1))          # rewritten after every PD

    s = out["seconds_to_k"]
    if args.fixed_budget:
        got = [q["compliant"] for q in per_target]
        print(f"[time] {dataset} {args.method}: {sum(got)} compliant graphs in {args.max_seconds:.0f} s per PD "
              f"| per PD mean {np.mean(got):.1f} median {np.median(got):.0f} min {min(got)} "
              f"| PDs with none {sum(g == 0 for g in got)}/{len(pds)}", flush=True)
    print(f"[time] {dataset} {args.method}: reached {args.k} compliant graphs on "
          f"{out['targets_reached_k']}/{len(pds)} PDs"
          + (f" | time to {args.k}: mean {s['mean']:.3f} median {s['median']:.3f} "
             f"min {s['min']:.3f} max {s['max']:.3f} s" if s else ""), flush=True)
    print(f"[time] wrote {path}", flush=True)


if __name__ == "__main__":
    main()
