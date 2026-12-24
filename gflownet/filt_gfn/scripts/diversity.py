"""Diversity of the graphs each method generates for the same held-out diagram.

    python filt_gfn/scripts/diversity.py --bench <benchmark_dir> [--runs runs] [--m 50]

Every compliant graph of a PD has the PD's degree sequence, so degree statistics cannot
tell the graphs apart.  Per PD, on up to --m graphs per method:

    pairwise spectral   mean over pairs of the mean squared difference between sorted
                        normalised-Laplacian spectra (score.spectral_distance); 0 = cospectral
    to source           the same distance, from each graph to the PD's source graph
    triangles           mean and std of the triangle count (source graph's count alongside)
    distinct            share of non-isomorphic graphs among the GFN's completed rollouts
                        (WL hash).  Not reported for algo3 / cpsat: the benchmark already
                        rejects duplicates, so theirs is 1 by construction.

GFN graphs are the completed rollouts of samples_test_s100.pkl (else samples_test.pkl) of
the dataset's full-recipe run; algo3 / cpsat graphs are the first --m saved in
<bench>/<dataset>/<method>/graphs.jsonl.  Numbers are means over the PDs with >= 2 graphs.
Writes <out>/diversity.csv.
"""
import argparse, csv, importlib, json, pickle, sys
from pathlib import Path

import networkx as nx
import numpy as np

FULL = {"comm20": "comm20_maxlikelihood_seed42_e6000_w1000_cos_r4_bc1000_real0.5",
        "enzymes": "enzymes_maxlikelihood_seed42_cos_r4_bc300_real0.5",
        "planar": "planar_maxlikelihood_seed42_cos_r4_bc300_real0.5",
        "sbm": "sbm_maxlikelihood_seed42_e600_w50_cos_bc100_real0.5"}


def spectrum(A):
    A = np.asarray(A, dtype=np.float64)
    d = A.sum(1)
    d = np.where(d > 0, d, 1.0)
    return np.sort(np.linalg.eigvalsh(np.eye(len(A)) - A / np.sqrt(np.outer(d, d))))


def adj(n, edges):
    A = np.zeros((n, n))
    for u, v in edges:
        A[u, v] = A[v, u] = 1
    return A


def triangles(A):
    return float(np.trace(A @ A @ A) / 6)


def pd_stats(As, src):
    S = np.array([spectrum(A) for A in As])
    D = ((S[:, None, :] - S[None, :, :]) ** 2).mean(-1)
    iu = np.triu_indices(len(As), 1)
    tri = np.array([triangles(A) for A in As])
    wl = {nx.weisfeiler_lehman_graph_hash(nx.from_numpy_array(A), iterations=4) for A in As}
    return {"pairwise": D[iu].mean(), "to_source": ((S - spectrum(src)) ** 2).mean(-1).mean(),
            "tri_mean": tri.mean(), "tri_std": tri.std(), "tri_source": triangles(src),
            "distinct": len(wl) / len(As), "n": len(As)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--datasets", nargs="+", default=["comm20", "enzymes", "planar", "sbm"])
    ap.add_argument("--m", type=int, default=50, help="graphs per PD and method")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    try:                                    # pickles written with NumPy 2, read with NumPy 1
        import numpy._core                  # noqa: F401
    except ImportError:
        sys.modules["numpy._core"] = np.core
        for m in ("multiarray", "numeric", "umath", "_multiarray_umath"):
            sys.modules[f"numpy._core.{m}"] = importlib.import_module(f"numpy.core.{m}")

    rows = []
    for ds in a.datasets:
        sets, src = {}, None                # method -> {pd index: [adj]}
        run = Path(a.runs) / FULL[ds]
        pkl = next((p for p in (run / "samples_test_s100.pkl", run / "samples_test.pkl") if p.exists()), None)
        if pkl:
            S = pickle.load(open(pkl, "rb"))
            src = [np.asarray(A) for A in S["targets"]]
            sets["gfn"] = {i: [np.asarray(A, dtype=float) for A, c in rs if c][:a.m]
                           for i, rs in enumerate(S["rollouts"])}
        for method in ("algo3", "cpsat"):
            d = Path(a.bench).expanduser() / ds / method
            if not (d / "graphs.jsonl").exists():
                continue
            T = [json.loads(l) for l in open(d / "targets.jsonl")]
            if src is None:
                src = [adj(t["n"], t["edges"]) for t in T]
            assert all(t["n"] == len(s) and len(t["edges"]) == s.sum() / 2 for t, s in zip(T, src)), \
                f"{ds}/{method}: targets differ from the GFN's test split"
            by = {}
            for l in open(d / "graphs.jsonl"):
                try:
                    r = json.loads(l)
                except json.JSONDecodeError:    # last line of a file still being written
                    continue
                if len(by.setdefault(r["target"], [])) < a.m:
                    by[r["target"]].append(adj(r["n"], r["edges"]))
            sets[method] = by
        for method, by in sets.items():
            per = [pd_stats(As, src[i]) for i, As in sorted(by.items()) if len(As) >= 2]
            if not per:
                continue
            mean = lambda k: float(np.mean([p[k] for p in per]))
            rows.append({"dataset": ds, "method": method, "pds_used": len(per), "pds_total": len(src),
                         "graphs_per_pd": mean("n"), "pairwise_spectral": mean("pairwise"),
                         "spectral_to_source": mean("to_source"), "triangles_source": mean("tri_source"),
                         "triangles_mean": mean("tri_mean"), "triangles_std": mean("tri_std"),
                         "distinct": mean("distinct") if method == "gfn" else float("nan")})
            r = rows[-1]
            print(f"{ds:8s} {method:6s} PDs {r['pds_used']:3d}/{r['pds_total']:3d} | {r['graphs_per_pd']:5.1f} graphs/PD | "
                  f"pairwise spectral {1e3 * r['pairwise_spectral']:7.3f}e-3 | to source {1e3 * r['spectral_to_source']:7.3f}e-3 | "
                  f"triangles {r['triangles_mean']:6.1f} +- {r['triangles_std']:5.2f} (source {r['triangles_source']:6.1f})"
                  + (f" | distinct {r['distinct']:.3f}" if method == "gfn" else ""), flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "diversity.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", out / "diversity.csv")


if __name__ == "__main__":
    main()
