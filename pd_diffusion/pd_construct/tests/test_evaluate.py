"""Checks: evaluate.py reproduces the GFN's tree 328/328 and lobster 189/189
from the existing pickles, bottleneck = 0 on every compliant sample, and scores synthetic
samples in all three input formats. torch-free.

    python pd_construct/tests/test_evaluate.py      # inline runner (pytest not needed)
    pytest pd_construct/tests/test_evaluate.py
"""
import os
import pathlib
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import networkx as nx
import numpy as np

try:
    import pytest
except ImportError:                      # minimal stand-in for the inline runner
    class _Skip(Exception):
        pass

    class pytest:  # noqa: N801
        @staticmethod
        def skip(msg=""):
            raise _Skip(msg)

        skip.Exception = _Skip

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from pd_construct import evaluate as E  # noqa: E402
from pd_construct import pd_utils as P  # noqa: E402

RUNS = pathlib.Path(__file__).resolve().parents[2] / "runs"
TREE = RUNS / "tree_maxlikelihood_seed42_cos_r4_bc300_real0.5" / "samples_test.pkl"
LOBSTER = RUNS / "lobster_maxlikelihood_seed42_cos_r4_bc300_real0.5" / "samples_test.pkl"


def _gfn_pickle(path):
    if not path.exists():
        pytest.skip(f"{path} not present")
    S = E.load_samples(path)
    m = E.evaluate(S)
    # structural checks common to every run
    for p in m["per_target"]:
        for ok, b in zip(p["compliant_mask"], p["bottleneck"]):
            if ok:
                assert b == 0.0, (ok, b)
    assert m["compliant_of_completed"] == 1.0           # the GFN's MDP guarantees it
    assert len(m["per_target"]) == m["n_targets"]
    assert sum(p["compliant"] for p in m["per_target"]) == m["compliant"]
    assert sum(m["bottleneck_hist"].values()) == m["n_samples"]
    return m


def test_tree_reproduces_gfn_numbers():
    m = _gfn_pickle(TREE)
    assert m["n_targets"] == 40, m["n_targets"]
    assert m["n_samples"] == 400, m["n_samples"]
    assert m["completed"] == 328, m["completed"]
    assert m["compliant"] == 328, m["compliant"]
    assert abs(m["completion"] - 0.82) < 1e-9, m["completion"]
    assert m["targets_with_any_compliant"] == 40
    assert m["distinct_within_target"] == 1.0, m["distinct_within_target"]
    assert m["bottleneck_hist"].get("0", 0) == 328
    return {k: m[k] for k in ("n_targets", "n_samples", "completed", "compliant", "completion",
                              "compliance", "targets_with_any_compliant", "distinct_within_target",
                              "distinct_total", "same_as_source_fraction", "bottleneck_hist")}


def test_lobster_reproduces_gfn_numbers():
    m = _gfn_pickle(LOBSTER)
    assert m["n_targets"] == 20, m["n_targets"]
    assert m["n_samples"] == 200, m["n_samples"]
    assert m["completed"] == 189, m["completed"]
    assert m["compliant"] == 189, m["compliant"]
    assert abs(m["completion"] - 0.945) < 1e-9, m["completion"]
    assert m["targets_with_any_compliant"] == 20
    # the GFN's sample_metrics_test.json: unique_within_target 0.96139, same_as_source 1/189
    assert abs(m["distinct_within_target"] - 0.9613888888888888) < 1e-9, m["distinct_within_target"]
    assert abs(m["same_as_source_fraction"] - 1 / 189) < 1e-12, m["same_as_source_fraction"]
    return {k: m[k] for k in ("n_targets", "n_samples", "completed", "compliant", "completion",
                              "compliance", "targets_with_any_compliant", "distinct_within_target",
                              "distinct_total", "same_as_source_fraction", "bottleneck_hist")}


def _move_one_edge(A, rng):
    """The graph with one edge moved to a random non-edge (usually a different diagram)."""
    B = np.array(A, dtype=bool).copy()
    iu, iv = np.triu_indices(B.shape[0], 1)
    present = np.flatnonzero(B[iu, iv])
    absent = np.flatnonzero(~B[iu, iv])
    e, f = rng.choice(present), rng.choice(absent)
    B[iu[e], iv[e]] = B[iv[e], iu[e]] = False
    B[iu[f], iv[f]] = B[iv[f], iu[f]] = True
    return B


def _off_diagonal(pd):
    return sorted((b, d) for b, d in pd if d != b)


def test_synthetic_formats_and_bottleneck():
    rng = np.random.default_rng(0)
    targets = [nx.to_numpy_array(nx.gnm_random_graph(12, 18, seed=1)),
               nx.to_numpy_array(nx.random_labeled_tree(15, seed=2)) if hasattr(nx, "random_labeled_tree")
               else nx.to_numpy_array(nx.random_tree(15, seed=2)),
               nx.to_numpy_array(nx.connected_watts_strogatz_graph(14, 4, 0.3, seed=3))]
    rollouts, expect_ok, expect_done = [], [], []
    for i, A in enumerate(targets):
        pd0, pd1 = P.degree_pd(A)
        perm = rng.permutation(A.shape[0])
        A_perm = A[np.ix_(perm, perm)]                      # relabelled copy: compliant, isomorphic
        moved = [_move_one_edge(A, rng) for _ in range(4)]
        rs = [(A.copy(), True),                              # GFN tuple
              {"adj": A_perm, "completed": True},            # pd_construct version 1
              {"adjacency": moved[0], "complete": True},     # alternative key names
              {"adj": moved[1]},                             # version 2: no flag -> completed
              moved[2],                                      # bare adjacency -> completed
              (moved[3], False),                             # dead end: never compliant
              (A.copy(), False)]                             # compliant graph but not completed -> not counted
        rollouts.append(rs)
        ok = [True, True,
              P.is_compliant(moved[0], pd0, pd1), P.is_compliant(moved[1], pd0, pd1),
              P.is_compliant(moved[2], pd0, pd1), False, False]
        expect_ok.append(ok)
        expect_done.append([True, True, True, True, True, False, False])
    m = E.evaluate({"targets": targets, "rollouts": rollouts})

    assert m["n_targets"] == 3 and m["n_samples"] == 21
    assert m["completed"] == 15, m["completed"]
    assert m["compliant"] == sum(map(sum, expect_ok)), (m["compliant"], expect_ok)
    n_nc_with_positive = 0
    for i, (p, A) in enumerate(zip(m["per_target"], targets)):
        pd_t = P.degree_pd(A)
        assert p["completed_mask"] == expect_done[i]
        assert p["compliant_mask"] == expect_ok[i], (p["compliant_mask"], expect_ok[i])
        assert p["completed"] == 5 and p["n_samples"] == 7 and p["n"] == A.shape[0]
        assert abs(p["completion"] - 5 / 7) < 1e-12
        assert abs(p["compliance"] - sum(expect_ok[i]) / 7) < 1e-12
        assert p["copies_of_target"] >= 2                   # the copy and its relabelling
        assert 1 <= p["distinct"] <= p["compliant"]
        for s, ok, b in zip(rollouts[i], p["compliant_mask"], p["bottleneck"]):
            adj, _ = E.unpack_sample(s)
            pd_s = P.degree_pd(adj)
            if ok:
                assert b == 0.0
            else:
                bn = P.bottleneck_to_target(adj, *pd_t)
                assert (b is None and bn == P.INF) or b == bn
                # a different diagram is at positive distance unless it differs only by
                # zero-persistence points (b == d), which the bottleneck cannot see
                if _off_diagonal(pd_s[0]) != _off_diagonal(pd_t[0]) or _off_diagonal(pd_s[1]) != _off_diagonal(pd_t[1]):
                    assert bn > 0, (i, bn)
                    n_nc_with_positive += 1
                else:
                    assert bn == 0.0
                    assert P.pd_key(*pd_s) != P.pd_key(*pd_t) or not E.unpack_sample(s)[1]
    assert n_nc_with_positive > 0
    # overall numbers are sums / means of the per-target ones
    assert m["targets_with_any_compliant"] == 3
    assert m["compliant_of_completed"] == m["compliant"] / 15
    assert m["bottleneck_all"]["n"] == 21
    assert m["bottleneck_non_compliant"]["n"] == 21 - m["compliant"]
    assert sum(m["bottleneck_hist"].values()) == 21
    assert m["copies_of_target"] >= 6
    import json
    json.dumps(m)                                             # serialisable
    return {k: m[k] for k in ("n_samples", "completed", "compliant", "compliance", "copies_of_target",
                              "distinct_total", "bottleneck_non_compliant", "bottleneck_hist")}


def test_version2_without_flag_is_completed():
    A = nx.to_numpy_array(nx.cycle_graph(6))
    m = E.evaluate({"targets": [A], "rollouts": [[{"adj": A}, A, {"adj": A, "extra": 1}]]})
    assert m["completed"] == 3 and m["compliant"] == 3 and m["completion"] == 1.0
    assert m["per_target"][0]["distinct"] == 1 and m["per_target"][0]["copies_of_target"] == 3
    return {"completed": m["completed"], "compliant": m["compliant"]}


def test_pd_of_override_and_target_pds():
    A = nx.to_numpy_array(nx.path_graph(5))
    B = nx.to_numpy_array(nx.star_graph(4))
    # target_pds given explicitly: B's diagram as target while the source adjacency is A
    m = E.evaluate({"targets": [A], "target_pds": [P.degree_pd(B)], "rollouts": [[(B, True), (A, True)]]})
    assert m["per_target"][0]["compliant_mask"] == [True, False]
    assert m["per_target"][0]["copies_of_target"] == 0      # B is not isomorphic to the source A
    # pd_of callable
    m2 = E.evaluate({"targets": [A], "rollouts": [[(B, True), (A, True)]]}, pd_of=lambda adj: P.degree_pd(B))
    assert m2["per_target"][0]["compliant_mask"] == [True, False]
    return {"compliant_mask": m["per_target"][0]["compliant_mask"]}


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    t_all = time.time()
    for name, fn in tests:
        t0 = time.time()
        try:
            res = fn()
            verdict = "PASS"
        except pytest.skip.Exception as e:
            res, verdict = str(e), "SKIP"
        except AssertionError as e:
            res, verdict, failed = repr(e), "FAIL", failed + 1
        print(f"{verdict:5s} {name} ({time.time() - t0:.1f} s): {res}", flush=True)
    print(f"{len(tests) - failed}/{len(tests)} passed in {time.time() - t_all:.1f} s")
    sys.exit(1 if failed else 0)
