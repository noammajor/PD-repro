"""Sample pool for C (behaviour cloning on exact samples): for every TRAIN target, graphs drawn
from the exact degree-PD target distribution with the step-1 chain (fiber_ref.mh, unchanged)

    pi(G) ∝ exp(beta * s(G)) * m(G)^w    on G*'s degree-PD fiber (degree sequence per vertex and
                                         H0+H1 degree diagram exactly G*'s)

so `train.py --bc-pool <file>` can clone K compliant, dataset-like graphs per diagram instead of
the single source graph. w = 0 by default: behaviour cloning with uniform P_B makes the GFN's
distribution over finished graphs match the pool, so the pool should be the distribution we want
the GFN to sample, without the labelling weight.

Per target: scramble the source with `--scramble` accepted beta=0 swaps (never start at the
answer), run `--burn` proposals, then record every `--thin`-th state until K are recorded.
Recorded states are the chain's own (duplicates kept: they are its probabilities). Stored per
target: the K graphs (uint8 adjacency, source vertex order), the degree-PD key (train.py checks
it), and copy rates to the own source / any other train graph.

    python fiber_pool.py --dataset comm20 --scorer pooled7 --beta 5 --out runs_filt/pool
    python fiber_pool.py --dataset enzymes --shard 0 --n-shards 4 ...     # a slice of targets
    python fiber_pool.py --merge runs_filt/pool/comm20_pooled7_b5_w0_K200   # parts -> pool.pkl
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import os
import pickle
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


L = _load("fiber_ref_lib")
FR = _load("fiber_ref")


def pool_name(a) -> str:
    return f"{a.dataset}_{a.scorer}_b{a.beta:g}_w{a.w}_K{a.K}"


def merge(d: str) -> None:
    parts = sorted(glob.glob(os.path.join(d, "part_*.pkl")))
    if not parts:
        raise SystemExit(f"no part_*.pkl in {d}")
    out = None
    for p in parts:
        with open(p, "rb") as f:
            P = pickle.load(f)
        if out is None:
            out = {k: v for k, v in P.items() if k != "targets"}
            out["targets"] = {}
        out["targets"].update(P["targets"])
    n_exp = out["n_train"]
    missing = sorted(set(range(n_exp)) - set(out["targets"]))
    out["complete"] = not missing
    with open(os.path.join(d, "pool.pkl"), "wb") as f:
        pickle.dump(out, f)
    T = out["targets"].values()
    print(f"merged {len(parts)} parts -> {d}/pool.pkl: {len(out['targets'])}/{n_exp} targets"
          + (f" (MISSING {missing[:10]}{'...' if len(missing) > 10 else ''})" if missing else "")
          + f" | copy src {np.mean([t['copy_src'] for t in T]):.3f}"
          f" | copy other train {np.mean([t['copy_train'] for t in T]):.3f}"
          f" | distinct {np.mean([t['distinct'] for t in T]):.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["comm20", "enzymes"])
    ap.add_argument("--data-root", default="datasets")
    ap.add_argument("--out", default="runs_filt/pool")
    ap.add_argument("--scorer", choices=["pooled7", "size6"], default="pooled7")
    ap.add_argument("--beta", type=float, default=5.0)
    ap.add_argument("--w", type=int, default=0, choices=[0, 1])
    ap.add_argument("--K", type=int, default=200, help="graphs recorded per target")
    ap.add_argument("--thin", type=int, default=200, help="proposals between recorded graphs")
    ap.add_argument("--burn", type=int, default=20000, help="proposals before the first record")
    ap.add_argument("--scramble", type=int, default=2000, help="accepted beta=0 swaps first")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--merge", default=None, help="merge the part_*.pkl in this pool directory")
    a = ap.parse_args()
    if a.merge:
        return merge(a.merge)
    if not a.dataset:
        raise SystemExit("--dataset is required")

    d = os.path.join(a.out, pool_name(a))
    part = os.path.join(d, f"part_{a.shard:03d}_of_{a.n_shards:03d}.pkl")
    if os.path.exists(part):
        print(f"{part} exists -> skip")
        return
    train = L.load_split(a.data_root, a.dataset, "train")
    sa, sb = L.PooledScorer(train), L.SizeScorer(train)
    scorer = {"pooled7": sa, "size6": sb}[a.scorer]
    tidx = L.train_index(train)
    mine = [i for i in range(len(train)) if i % a.n_shards == a.shard]
    print(f"[pool] {a.dataset} train: {len(train)} targets, this shard {len(mine)} | "
          f"{a.scorer} beta {a.beta:g} w {a.w} | K {a.K} thin {a.thin} burn {a.burn} -> {part}",
          flush=True)

    out = {"dataset": a.dataset, "split": "train", "n_train": len(train), "scorer": a.scorer,
           "beta": a.beta, "w": a.w, "K": a.K, "thin": a.thin, "burn": a.burn,
           "scramble": a.scramble, "seed": a.seed, "targets": {}}
    t_all = time.time()
    for i in mine:
        t0 = time.time()
        A0 = train[i].astype(np.uint8)
        n = len(A0)
        deg = A0.sum(1).astype(int).tolist()
        nt = np.array(deg)
        key = L.pd_key_from_edges(L.edges_of(A0), deg)
        if int(A0.sum()) == 0 or len(L.edges_of(A0)) < 2:
            out["targets"][i] = dict(graphs=[A0], key=key, copy_src=1.0, copy_train=0.0,
                                     distinct=1.0, note="fewer than 2 edges: pool = source")
            continue
        rng = np.random.default_rng([a.seed, i, 20261208])
        A, E, _, _ = FR.mh(A0.copy(), L.edges_of(A0), deg, key, nt, 10 ** 8, rng, 0, 0, None,
                           None, a.thin, sa, sb, max_acc=a.scramble)
        steps = a.burn + a.K * a.thin
        beta = a.beta if a.beta else 0
        _, _, recs, st = FR.mh(A, list(E), deg, key, nt, steps, rng, beta, a.w,
                               scorer if beta else None, a.burn, a.thin, sa, sb)
        graphs = [r[0].astype(np.uint8) for r in recs][:a.K]
        for G in graphs:                                     # paranoia: every pool graph compliant
            assert L.pd_key_from_edges(L.edges_of(G), deg) == key
            assert (G.sum(1) == A0.sum(1)).all()
        iso = L.IsoIndex()
        src_cls = iso.add(A0)
        cls = [iso.add(G) for G in graphs]
        own = L.train_index([A0])
        in_other = [L.in_train(tidx, G) and not L.in_train(own, G) for G in graphs]
        out["targets"][i] = dict(
            graphs=graphs, key=key,
            copy_src=float(np.mean([c == src_cls for c in cls])),
            copy_train=float(np.mean(in_other)),
            distinct=len(set(cls)) / max(1, len(cls)),
            tri=float(np.mean([L.n_tri(G) for G in graphs])), tri_src=float(L.n_tri(A0)),
            acc=st["acc"] / max(1, st["prop"]), time=time.time() - t0)
        t = out["targets"][i]
        print(f"  target {i:4d} n={n:3d}: {len(graphs)} graphs, tri {t['tri']:.1f}/{t['tri_src']:.0f}"
              f", distinct {t['distinct']:.2f}, copy src {t['copy_src']:.2f}, other train "
              f"{t['copy_train']:.2f}, acc {t['acc']:.3f}, {t['time']:.0f}s", flush=True)
    os.makedirs(d, exist_ok=True)
    with open(part + ".tmp", "wb") as f:
        pickle.dump(out, f)
    os.replace(part + ".tmp", part)
    print(f"[pool] wrote {part} in {time.time() - t_all:.0f}s", flush=True)
    if a.n_shards == 1:
        merge(d)


if __name__ == "__main__":
    main()
