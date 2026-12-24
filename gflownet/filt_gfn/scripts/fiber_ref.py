"""Exact-sampler reference for the degree-PD target distribution (step 1).

For one test target G* (and one chain, one w), Metropolis over double-edge swaps on the
target's DEGREE-PD FIBER:

    pi(G) ∝ exp(beta * s(G)) * m(G)^w      on labelled graphs with G*'s degree sequence (per
                                           vertex) and G*'s degree-filtration H0+H1 diagram

  proposal  two distinct edges uniformly from E (|E| is constant), random orientation,
            (a,b),(c,d) -> (a,c),(b,d); symmetric, so the MH ratio is the target ratio.
  rejected  self-loops / multi-edges, any change of the H0/H1 degree diagram, and MH.
  m(G)      number of labellings (actions.log_labellings): what the GFN without
            --labelling-correction targets, P(G) ∝ m(G) R(G).
  s(G)      (a) pooled7 = score.DescriptorScorer fitted on train, (b) size6 = per-size scorer.
  start     G* scrambled by >= 2000 ACCEPTED beta=0, w=0 swaps (seeded per (target, chain), so
            both w of a chain share the start); chain 1 is an independent scramble (mixing check).

The stationary law is pi restricted to the swap-connected component of the fiber that contains
the start state: swaps connect all graphs with a fixed degree sequence, but irreducibility on the
PD-constrained subset is NOT proven.

One array task = (dataset, target, chain, w), all scorer x beta configs, written to
<out>/<dataset>/t<target>_c<chain>_w<w>.json with per-config summaries computed here
(triangles, exact 4-cycles, avg clustering, greedy modularity, s under both scorers, log m,
distinct isomorphism classes, copy rates to the own source / any train graph, traces for R-hat,
5 random recorded states for the MMD).

    python fiber_ref.py --count                                   # array size
    python fiber_ref.py --task <i> --data-root <data> --out <dir>
    python fiber_ref.py --dataset comm20 --target 0 --chain 0 --w 0 ... # one task by name
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
# a sub-folder of this directory could shadow a package that torch imports, so load the helper module by path and keep the directory off sys.path
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]
_spec = importlib.util.spec_from_file_location("fiber_ref_lib", os.path.join(_HERE, "fiber_ref_lib.py"))
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)

DATASETS = ["comm20", "enzymes"]
N_TEST = {"comm20": 20, "enzymes": 117}        # test split sizes (checked at run time)


def task_list():
    out = []
    for ds in DATASETS:
        for t in range(N_TEST[ds]):
            for c in (0, 1):
                for w in (0, 1):
                    out.append((ds, t, c, w))
    return out


def mh(A, E, deg, key, nt, steps, rng, beta, w, scorer, rec_from, thin, sa, sb, max_acc=None):
    n = len(deg)
    m = len(E)
    phi = L.descriptors(A) if (beta or rec_from is not None) else None
    s = scorer.score_desc(phi, n) if beta else 0.0
    lm = L.log_labellings(A, nt) if w else 0.0
    st = dict(prop=0, invalid=0, pd_rej=0, mh_rej=0, acc=0)
    recs = []
    it = 0
    while it < steps:
        it += 1
        st["prop"] += 1
        i, j = rng.choice(m, 2, replace=False)
        a, b = E[i]
        c, d = E[j]
        if rng.random() < 0.5:
            c, d = d, c
        if a == c or a == d or b == c or b == d or A[a, c] or A[b, d]:
            st["invalid"] += 1
        else:
            E2 = list(E)
            E2[i] = (a, c)
            E2[j] = (b, d)
            if L.pd_key_from_edges(E2, deg) != key:
                st["pd_rej"] += 1
            else:
                B = A.copy()
                B[a, b] = B[b, a] = B[c, d] = B[d, c] = 0
                B[a, c] = B[c, a] = B[b, d] = B[d, b] = 1
                logr = 0.0
                if beta:
                    phi2 = L.descriptors(B)
                    s2 = scorer.score_desc(phi2, n)
                    logr += beta * (s2 - s)
                if w:
                    lm2 = L.log_labellings(B, nt)
                    logr += w * (lm2 - lm)
                if logr >= 0 or np.log(rng.random()) < logr:
                    A, E = B, E2
                    st["acc"] += 1
                    if beta:
                        s, phi = s2, phi2
                    else:
                        phi = None
                    if w:
                        lm = lm2
                    if max_acc is not None and st["acc"] >= max_acc:
                        break
                else:
                    st["mh_rej"] += 1
        if rec_from is not None and it > rec_from and (it - rec_from) % thin == 0:
            if phi is None:
                phi = L.descriptors(A)
            recs.append((A, sa.score_desc(phi, n), sb.score_desc(phi, n),
                         lm if w else L.log_labellings(A, nt)))
    return A, E, recs, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", action="store_true", help="print the number of array tasks")
    ap.add_argument("--task", type=int, default=None, help="array index (see task_list)")
    ap.add_argument("--dataset"), ap.add_argument("--target", type=int)
    ap.add_argument("--chain", type=int, default=0), ap.add_argument("--w", type=int, default=0)
    ap.add_argument("--data-root", default="datasets")
    ap.add_argument("--out", default="runs_filt/fiber_ref")
    ap.add_argument("--steps", type=int, default=200000, help="MH proposals per config")
    ap.add_argument("--thin", type=int, default=200, help="record every thin-th step of the 2nd half")
    ap.add_argument("--betas", default="1,3,5,10")
    ap.add_argument("--scramble", type=int, default=2000, help="accepted beta=0 swaps before the chain")
    ap.add_argument("--n-draws", type=int, default=5, help="recorded states kept per config for the MMD")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.count:
        print(len(task_list()))
        return
    if a.task is not None:
        ds, ti, cid, w = task_list()[a.task]
    else:
        ds, ti, cid, w = a.dataset, a.target, a.chain, a.w
    out = os.path.join(a.out, ds, f"t{ti:03d}_c{cid}_w{w}.json")
    if os.path.exists(out) and not a.force:
        print(f"{out} exists -> skip")
        return
    t_start = time.time()
    betas = [float(b) if "." in b else int(b) for b in a.betas.split(",") if b]
    test = L.load_split(a.data_root, ds, "test")
    train = L.load_split(a.data_root, ds, "train")
    if len(test) != N_TEST[ds]:
        print(f"WARNING: {ds} test split has {len(test)} graphs, task list assumes {N_TEST[ds]}")
    sa, sb = L.PooledScorer(train), L.SizeScorer(train)
    tidx = L.train_index(train)
    A0 = test[ti].astype(np.uint8)
    n, m = len(A0), int(A0.sum() // 2)
    deg = A0.sum(1).astype(int).tolist()
    nt = np.array(deg)
    key = L.pd_key_from_edges(L.edges_of(A0), deg)
    phi0 = L.descriptors(A0)
    src = dict(tri=L.n_tri(A0), c4=L.n_c4(A0), clust=L.avg_clust(A0), mod=L.modularity(A0),
               s_a=sa.score_desc(phi0, n), s_b=sb.score_desc(phi0, n), logm=L.log_labellings(A0, nt))
    ds_id = DATASETS.index(ds) + 1
    rng_s = np.random.default_rng([ds_id, ti, cid, 20261208])          # shared by w = 0, 1
    t0 = time.time()
    A, E, _, scr = mh(A0.copy(), L.edges_of(A0), deg, key, nt, 10 ** 8, rng_s, 0, 0, None, None,
                      a.thin, sa, sb, max_acc=a.scramble)
    scr["time"] = time.time() - t0
    rng = np.random.default_rng([ds_id, ti, cid, w, 7])
    iso = L.IsoIndex()
    src_cls = iso.add(A0)
    cache = {}

    def state(B):
        k = B.tobytes()
        if k not in cache:
            cls = iso.add(B)
            cache[k] = dict(tri=L.n_tri(B), c4=L.n_c4(B), clust=L.avg_clust(B), mod=L.modularity(B),
                            cls=cls, src=cls == src_cls, train=L.in_train(tidx, B))
        return cache[k]

    configs = [("none", 0)] + [(sc, b) for sc in ("pooled7", "size6") for b in betas]
    res = {"dataset": ds, "target": ti, "chain": cid, "w": w, "n": n, "m": m, "src": src,
           "steps": a.steps, "thin": a.thin, "burn_in": a.steps // 2, "scramble": scr,
           "configs": {}}
    for scn, beta in configs:
        scorer = {"none": None, "pooled7": sa, "size6": sb}[scn]
        t0 = time.time()
        _, _, recs, st = mh(A.copy(), list(E), deg, key, nt, a.steps, rng, beta, w, scorer,
                            a.steps // 2, a.thin, sa, sb)
        st["chain_time"] = time.time() - t0
        S = [state(r[0]) for r in recs]
        g = lambda f: np.array([x[f] for x in S], float)
        draws = [L.edges_of(recs[j][0]) for j in rng.choice(len(recs), a.n_draws)]
        classes = sorted({x["cls"] for x in S})
        st["time"] = time.time() - t0
        res["configs"][f"{scn}|{beta}"] = dict(
            scorer=scn, beta=beta, stats=st, N=len(S),
            tri=g("tri").mean(), c4=g("c4").mean(), clust=g("clust").mean(), mod=g("mod").mean(),
            s_a=float(np.mean([r[1] for r in recs])), s_b=float(np.mean([r[2] for r in recs])),
            logm=float(np.mean([r[3] for r in recs])),
            distinct=len(classes) / len(S), copy_src=g("src").mean(), copy_train=g("train").mean(),
            class_hashes=sorted({iso.hash_of[c] for c in classes}),
            tr_s_a=[round(r[1], 5) for r in recs], tr_s_b=[round(r[2], 5) for r in recs],
            tr_tri=g("tri").tolist(), draws=draws)
        c = res["configs"][f"{scn}|{beta}"]
        print(f"{ds} t{ti} c{cid} w{w} {scn} b{beta}: acc {st['acc'] / st['prop']:.3f} "
              f"pd_rej {st['pd_rej'] / st['prop']:.3f} tri {c['tri']:.1f}/{src['tri']:.0f} "
              f"s_a {c['s_a']:.2f} s_b {c['s_b']:.2f} distinct {c['distinct']:.2f} "
              f"copy src {c['copy_src']:.2f} train {c['copy_train']:.2f} {st['time']:.0f}s", flush=True)
    res["time"] = time.time() - t_start
    os.makedirs(os.path.dirname(out), exist_ok=True)

    def conv(o):
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        raise TypeError(type(o))
    with open(out + ".tmp", "w") as f:
        json.dump(res, f, default=conv)
    os.replace(out + ".tmp", out)
    print(f"wrote {out} in {res['time']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
