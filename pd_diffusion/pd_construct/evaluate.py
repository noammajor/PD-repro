"""Score a pickle of PD-conditioned samples, the same way for every method.

torch-free (numpy / networkx; gudhi used by pd_utils where installed).

    python -m pd_construct.evaluate --samples runs/<run>/samples_test.pkl --out metrics.json

Input format (the GFlowNet's ``samples_<split>.pkl``; pd_construct's sampler writes the same):

    {"targets":  [adj, ...],            # source graph of each test diagram; D = degree_pd(adj)
     "rollouts": [[sample, ...], ...],  # per target, one list of samples
     ...}                               # other keys (e.g. the GFN's "forced") are ignored

A sample is one of
    (adj, completed)                    # the GFN's tuple
    {"adj" | "adjacency": adj, "completed" | "complete": bool, ...}   # pd_construct, version 1
    {"adj": adj} or a bare adjacency    # no completion flag (version 2): counted as completed

Per sample: completed, compliant (exact equality of degPD with the target's, `pd_utils.is_compliant`),
and the exact bottleneck distance of its diagram to the target's (`pd_utils.bottleneck_to_target`;
0 on every compliant sample, asserted). Essential classes (death = inf) match only among
themselves, so a sample with a different number of components is at distance inf; the JSON
stores inf as ``null`` and counts it in ``n_inf``. Mean / median / max are over finite values.

Distinct graphs are isomorphism classes of the compliant samples, found as the GFN does
(`topo_gfn/sample.py: iso_classes`): bucket by WL hash and adjacency spectrum, exact VF2++ inside
a bucket. ``copies_of_target`` counts compliant samples isomorphic to the diagram's source graph.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

# The work here is many tiny numpy calls on 64 x 64 matrices; multithreaded BLAS makes it
# ~4x slower through thread oversubscription. Only effective if numpy is not imported yet.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pd_construct import pd_utils  # noqa: E402

INF = float("inf")


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------

def _numpy2_pickle_shim() -> None:
    """Pickles written under numpy 2.x reference ``numpy._core.*``; under numpy 1.x those
    modules do not exist. Alias them to ``numpy.core.*`` (no-op where numpy._core exists)."""
    try:
        import numpy._core  # noqa: F401
        return
    except ImportError:
        pass
    import types
    import numpy.core
    import numpy.core.multiarray
    import numpy.core.numeric
    if "numpy._core" not in sys.modules:
        core = types.ModuleType("numpy._core")
        core.__dict__.update(numpy.core.__dict__)
        sys.modules["numpy._core"] = core
    sys.modules.setdefault("numpy._core.multiarray", numpy.core.multiarray)
    sys.modules.setdefault("numpy._core.numeric", numpy.core.numeric)
    try:
        import numpy.core._multiarray_umath
        sys.modules.setdefault("numpy._core._multiarray_umath", numpy.core._multiarray_umath)
    except ImportError:
        pass


def load_samples(path) -> dict:
    """Load a samples pickle (works for pickles written under numpy 2 when running numpy 1)."""
    _numpy2_pickle_shim()
    with open(path, "rb") as f:
        S = pickle.load(f)
    if not isinstance(S, dict) or "targets" not in S or "rollouts" not in S:
        raise ValueError(f"{path}: expected a dict with 'targets' and 'rollouts'")
    if len(S["targets"]) != len(S["rollouts"]):
        raise ValueError(f"{path}: {len(S['targets'])} targets but {len(S['rollouts'])} rollout lists")
    return S


# ---------------------------------------------------------------------------
# sample unpacking
# ---------------------------------------------------------------------------

_ADJ_KEYS = ("adj", "adjacency", "A", "graph")
_DONE_KEYS = ("completed", "complete", "done")


def unpack_sample(s) -> tuple[np.ndarray, bool]:
    """(adjacency as bool array, completed flag). No flag -> completed (version 2)."""
    if isinstance(s, dict):
        for k in _ADJ_KEYS:
            if k in s:
                adj = s[k]
                break
        else:
            raise KeyError(f"sample dict has no adjacency key (tried {_ADJ_KEYS}): {list(s)}")
        done = True
        for k in _DONE_KEYS:
            if k in s:
                done = bool(s[k])
                break
    elif isinstance(s, (tuple, list)) and len(s) == 2 and np.ndim(s[0]) == 2:
        adj, done = s[0], bool(s[1])
    else:
        adj, done = s, True
    A = np.asarray(adj) != 0
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"sample adjacency has shape {A.shape}")
    return A, done


# ---------------------------------------------------------------------------
# isomorphism classes (the GFN's procedure, topo_gfn/sample.py)
# ---------------------------------------------------------------------------

def iso_classes(adjs) -> list:
    """Isomorphism class id of each graph: bucket by WL hash and adjacency spectrum (both
    isomorphism invariants), exact VF2++ inside a bucket."""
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


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------

def _stats(values) -> dict:
    """mean / median / max over the finite values; n_inf counts the infinite ones."""
    v = [float(x) for x in values]
    fin = [x for x in v if math.isfinite(x)]
    return {"n": len(v), "n_inf": len(v) - len(fin),
            "mean": float(np.mean(fin)) if fin else None,
            "median": float(np.median(fin)) if fin else None,
            "max": float(max(fin)) if fin else None}


def _hist_key(x: float) -> str:
    if not math.isfinite(x):
        return "inf"
    return str(int(x)) if float(x).is_integer() else repr(float(x))


def _json_value(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def flag_train_twins(targets, train_adjs) -> list:
    """Per target: does an isomorphic graph exist in the training set (same n and m, then an exact
    isomorphism test)? comm20's GFN split has 9/20 such test graphs; a model trained long enough
    reproduces them, so compliance is also reported on the twin-free targets."""
    import networkx as nx
    tr = {}
    for a in train_adjs:
        A = np.asarray(a) != 0
        tr.setdefault((A.shape[0], int(A.sum()) // 2), []).append(nx.from_numpy_array(A.astype(int)))
    out = []
    for t in targets:
        A = np.asarray(t) != 0
        G = nx.from_numpy_array(A.astype(int))
        out.append(bool(any(nx.is_isomorphic(G, H) for H in tr.get((A.shape[0], int(A.sum()) // 2), []))))
    return out


def evaluate(samples: dict, pd_of=None, train_adjs=None) -> dict:
    """Score ``samples`` ({"targets": [...], "rollouts": [[...], ...]}).

    ``pd_of(adj) -> (pd0, pd1)`` gives the target diagram of a target adjacency; default
    `pd_utils.degree_pd`. If ``samples`` has a "target_pds" list it is used instead.
    Returns a JSON-serialisable dict (overall numbers + "per_target").
    """
    pd_of = pd_of or pd_utils.degree_pd
    targets = samples["targets"]
    rollouts = samples["rollouts"]
    if len(targets) != len(rollouts):
        raise ValueError(f"{len(targets)} targets but {len(rollouts)} rollout lists")
    pds = samples.get("target_pds")
    if pds is None:
        pds = [pd_of(A) for A in targets]

    per_target, compliant_adjs, compliant_owner = [], [], []
    all_bn, nc_bn = [], []
    for i, (A_t, (pd0, pd1), rs) in enumerate(zip(targets, pds, rollouts)):
        A_t = np.asarray(A_t) != 0
        done_mask, ok_mask, bns = [], [], []
        for s in rs:
            A, done = unpack_sample(s)
            ok = done and pd_utils.is_compliant(A, pd0, pd1)
            bn = pd_utils.bottleneck_to_target(A, pd0, pd1)
            if ok:
                assert bn < 1e-9, f"target {i}: compliant sample at bottleneck {bn}"
                compliant_adjs.append(A)
                compliant_owner.append(i)
            else:
                nc_bn.append(bn)
            done_mask.append(bool(done))
            ok_mask.append(bool(ok))
            bns.append(float(bn))
        all_bn += bns
        n_s = len(rs)
        n_done = sum(done_mask)
        n_ok = sum(ok_mask)
        nc = [b for b, o in zip(bns, ok_mask) if not o]
        per_target.append({
            "n": int(A_t.shape[0]),
            "n_samples": n_s,
            "completed": n_done,
            "compliant": n_ok,
            "completion": n_done / n_s if n_s else None,
            "compliance": n_ok / n_s if n_s else None,
            "distinct": 0,                # filled below
            "copies_of_target": 0,        # filled below
            "completed_mask": done_mask,
            "compliant_mask": ok_mask,
            "bottleneck": [_json_value(b) for b in bns],
            "bottleneck_non_compliant": _stats(nc) if nc else None,
        })

    # isomorphism classes over all compliant samples and the source graphs, in one pass
    ids = iso_classes(compliant_adjs + [np.asarray(A) != 0 for A in targets])
    gen, src = ids[:len(compliant_adjs)], ids[len(compliant_adjs):]
    mine = [[] for _ in targets]
    for g, i in zip(gen, compliant_owner):
        mine[i].append(g)
    for i, p in enumerate(per_target):
        p["distinct"] = len(set(mine[i]))
        p["copies_of_target"] = int(sum(g == src[i] for g in mine[i]))

    n_targets = len(targets)
    n_samples = sum(p["n_samples"] for p in per_target)
    n_done = sum(p["completed"] for p in per_target)
    n_ok = sum(p["compliant"] for p in per_target)
    completions = [p["completion"] for p in per_target if p["completion"] is not None]
    has = [p for p in per_target if p["compliant"]]
    counts = sorted({p["n_samples"] for p in per_target})
    hist = Counter(_hist_key(b) for b in all_bn)
    hist = dict(sorted(hist.items(), key=lambda kv: (kv[0] == "inf", float(kv[0]) if kv[0] != "inf" else 0)))

    out = {
        "n_targets": n_targets,
        "n_samples": n_samples,
        "n_samples_per_target": counts[0] if len(counts) == 1 else counts,
        "completed": n_done,
        "compliant": n_ok,
        "completion": float(np.mean(completions)) if completions else None,     # mean over targets (GFN's)
        "completion_per_attempt": n_done / n_samples if n_samples else None,
        "compliance": n_ok / n_samples if n_samples else None,                   # per attempt
        "compliance_per_target_mean": float(np.mean([p["compliance"] for p in per_target])) if per_target else None,
        "compliant_of_completed": n_ok / n_done if n_done else None,
        "targets_with_any_compliant": len(has),
        "pds_covered": len(has) / n_targets if n_targets else None,
        "targets_with_any_completion": int(sum(p["completed"] > 0 for p in per_target)),
        "distinct_total": len(set(gen)),
        "distinct_within_target": float(np.mean([p["distinct"] / p["compliant"] for p in has])) if has else None,
        "distinct_per_target_mean": float(np.mean([p["distinct"] for p in has])) if has else None,
        "unique_overall": len(set(gen)) / n_ok if n_ok else None,
        "copies_of_target": int(sum(p["copies_of_target"] for p in per_target)),
        # ISO-compliance. A graph trivially realises its own diagram, so a sample isomorphic to
        # the graph the diagram came from is compliance without generation. This is the compliance
        # rate with those removed, and on comm20 it reverses the ranking: 74.5 % raw -> 33.0 % here.
        # Never quote `compliance` on a small dataset without this beside it.
        "iso_compliance": (n_ok - int(sum(p["copies_of_target"] for p in per_target))) / n_samples
                          if n_samples else None,
        "iso_compliant": n_ok - int(sum(p["copies_of_target"] for p in per_target)),
        "same_as_source_fraction": sum(p["copies_of_target"] for p in per_target) / n_ok if n_ok else None,
        "bottleneck_all": _stats(all_bn),
        "bottleneck_non_compliant": _stats(nc_bn),
        "bottleneck_hist": hist,
        "per_target": per_target,
    }
    twins = flag_train_twins(samples["targets"], train_adjs) if train_adjs is not None else samples.get("train_twins")
    if twins is not None:
        per = out["per_target"]
        for row, tw in zip(per, twins):
            row["train_twin"] = bool(tw)
        def _rate(rows):
            a = sum(r["n_samples"] for r in rows); c = sum(r["compliant"] for r in rows)
            return (c / a) if a else None
        clean = [r for r, tw in zip(per, twins) if not tw]
        twin = [r for r, tw in zip(per, twins) if tw]
        out.update({"n_train_twins": int(sum(twins)), "compliance_clean": _rate(clean),
                           "compliance_twins": _rate(twin), "n_clean_targets": len(clean)})
    return out


def summary_line(m: dict) -> str:
    def f(x, fmt="{:.3f}"):
        return "-" if x is None else fmt.format(x)
    nc = m["bottleneck_non_compliant"]
    return (f"[evaluate] {m['n_targets']} targets x {m['n_samples_per_target']} samples | "
            f"completed {m['completed']}/{m['n_samples']} (completion {f(m['completion'])}) | "
            f"compliant {m['compliant']}/{m['n_samples']} (compliance {f(m['compliance'])}, "
            f"of completed {f(m['compliant_of_completed'])}) | PDs covered "
            f"{m['targets_with_any_compliant']}/{m['n_targets']} | distinct within a diagram "
            f"{f(m['distinct_within_target'])}, {m['distinct_total']} distinct overall, same as "
            f"source {f(m['same_as_source_fraction'])} | bottleneck of the {nc['n']} non-compliant: "
            f"mean {f(nc['mean'], '{:.2f}')}, median {f(nc['median'], '{:.1f}')}, "
            f"max {f(nc['max'], '{:.1f}')}, inf {nc['n_inf']}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--samples", required=True, help="samples pickle ({'targets', 'rollouts'})")
    ap.add_argument("--out", default=None, help="metrics json (default: next to the pickle, "
                                                 "samples_<x>.pkl -> eval_metrics_<x>.json)")
    args = ap.parse_args(argv)
    t0 = time.time()
    S = load_samples(args.samples)
    m = evaluate(S)
    m["samples"] = str(args.samples)
    m["seconds"] = round(time.time() - t0, 2)
    out = Path(args.out) if args.out else Path(args.samples).with_name(
        Path(args.samples).stem.replace("samples", "eval_metrics") + ".json")
    out.write_text(json.dumps(m, indent=1))
    print(summary_line(m), flush=True)
    print(f"[evaluate] wrote {out} ({m['seconds']} s)", flush=True)
    return m


if __name__ == "__main__":
    main()
