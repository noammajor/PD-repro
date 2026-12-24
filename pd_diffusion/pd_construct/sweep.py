"""TAGG arm: the PDM-weight sweep as comparable rows.

    python -m pd_construct.sweep            # writes results/paper_metrics/tagg_sweep.json + a table

Each cell of the sweep is `results/tagg/<dataset>[_<cfg>]_pdm<gamma>/` and holds

    metrics_{uncond,cond}.txt     TAGG's own "Sampling statistics {...}" line: degree / clustering /
                                  orbit MMD to the test split and the V.U.N. fractions (its own code,
                                  so these are the numbers its paper's table reports)
    generated_adjs_{uncond,cond}.npz   the graphs themselves

The conditional arm is COND_SAMPLES (10) samples per test graph, in test-split order -- verified by
node count against the GFN/pd_construct test targets of the same dataset. That mapping is what lets us
add the column TAGG never reports: exact degree-filtration PD compliance of each sample against the
test graph it was conditioned on (`pd_utils.is_compliant`), i.e. the y axis of the Pareto curve.
"""
from __future__ import annotations

import ast
import json
import pathlib
import re

import numpy as np

from . import pd_utils
from .evaluate import load_samples

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
TAGG = RESULTS / "tagg"
OUT = RESULTS / "paper_metrics"

MMD_KEYS = ("degree", "clustering", "orbit")
VUN_KEYS = ("sampling/frac_unique", "sampling/frac_unique_non_iso", "sampling/frac_unic_non_iso_valid",
            "sampling/frac_non_iso")


def parse_sampling_stats(path: pathlib.Path) -> dict:
    """TAGG prints one line: `Sampling statistics {'degree': np.float64(0.027), ...}`."""
    txt = path.read_text()
    i, j = txt.index("{"), txt.rindex("}")
    body = re.sub(r"np\.float64\(([^)]*)\)", r"\1", txt[i:j + 1])
    d = ast.literal_eval(body)
    return {k: (float(v) if isinstance(v, (int, float)) else v) for k, v in d.items()}


def cell_id(name: str) -> tuple[str, float]:
    """`enzymes_e3000_bs64_pdm1` -> ('enzymes', 1.0)."""
    ds, _, g = name.partition("_pdm")
    return ds.split("_")[0], float(g)


def targets_for(dataset: str, runs: pathlib.Path | None = None) -> list[np.ndarray] | None:
    """The dataset's test graphs, from any run pickle (GFN or pd_construct, not a smoke run).

    Looks in results/runs/ and in runs/ next to the package.
    """
    roots = [runs] if runs is not None else [RESULTS / "runs", HERE.parent / "runs"]
    cands = []
    for root in roots:
        if root and root.exists():
            cands += [p for p in sorted(root.glob("*/samples_test.pkl"))
                      if "smoke" not in p.parent.name
                      and (p.parent.name.startswith(f"{dataset}_")
                           or p.parent.name.startswith(f"pdc_{dataset}_"))]
    for p in cands:
        try:
            S = load_samples(p)
        except Exception:
            continue
        if S.get("targets"):
            return [np.asarray(t) != 0 for t in S["targets"]]
    return None


def compliance_of_npz(npz: pathlib.Path, targets: list[np.ndarray]) -> dict:
    """Exact PD compliance of a conditional arm: k consecutive samples per target, in test order."""
    z = np.load(npz, allow_pickle=True)
    adjs = [np.asarray(z[k]) != 0 for k in z.files]
    k, r = divmod(len(adjs), len(targets))
    if k == 0 or r:
        return {"n_samples": len(adjs), "samples_per_target": None, "compliance": None}
    pds = [pd_utils.degree_pd(t) for t in targets]
    ok, deg_ok, covered = 0, 0, 0
    for i, (t, pd_t) in enumerate(zip(targets, pds)):
        hit = 0
        for a in adjs[i * k:(i + 1) * k]:
            if a.shape[0] != t.shape[0]:
                continue
            deg_ok += int(np.array_equal(np.sort(a.sum(1)), np.sort(t.sum(1))))
            hit += int(pd_utils.is_compliant(a, *pd_t))
        ok += hit
        covered += hit > 0
    n = len(targets) * k
    return {"n_samples": len(adjs), "samples_per_target": k, "compliance": ok / n,
            "degree_match": deg_ok / n, "targets_with_any_compliant": covered, "n_targets": len(targets)}


def rows(verbose: bool = True) -> list[dict]:
    out, cache = [], {}
    for d in sorted(TAGG.iterdir()):
        if not d.is_dir():
            continue
        ds, gamma = cell_id(d.name)
        row = {"method": "tagg", "cell": d.name, "dataset": ds, "gamma": gamma}
        for arm in ("uncond", "cond"):
            f = d / f"metrics_{arm}.txt"
            if f.exists():
                st = parse_sampling_stats(f)
                row.update({f"{arm}_{k}": st.get(k) for k in MMD_KEYS})
                row.update({f"{arm}_{k.split('/')[-1]}": st.get(k) for k in VUN_KEYS})
        npz = d / "generated_adjs_cond.npz"
        if npz.exists():
            if ds not in cache:
                cache[ds] = targets_for(ds)
            if cache[ds] is not None:
                row.update({f"cond_{k}": v for k, v in compliance_of_npz(npz, cache[ds]).items()})
        row["complete"] = (d / "metrics_cond.txt").exists() and (d / "metrics_uncond.txt").exists()
        out.append(row)
    if verbose:
        done = sum(r["complete"] for r in out)
        print(f"[sweep] {len(out)} cells, {done} with both arms")
    return out


def table(rows_: list[dict], dataset: str) -> str:
    """Markdown: one row per gamma, TAGG's own metrics plus our compliance column."""
    rs = sorted([r for r in rows_ if r["dataset"] == dataset], key=lambda r: r["gamma"])
    hdr = ("| γ | Deg ↓ | Clus ↓ | Orbit ↓ | V.U.N. ↑ | uniq ↑ | PD compliance ↑ | PDs covered |\n"
           "|---|---|---|---|---|---|---|---|\n")
    fmt = lambda v, p=4: "—" if v is None else f"{v:.{p}f}"
    body = ""
    for r in rs:
        cov, ntg = r.get("cond_targets_with_any_compliant"), r.get("cond_n_targets")
        covered = "—" if cov is None else f"{cov}/{ntg}"
        body += (f"| {r['gamma']:g} | {fmt(r.get('cond_degree'))} | {fmt(r.get('cond_clustering'))} | "
                 f"{fmt(r.get('cond_orbit'))} | {fmt(r.get('cond_frac_unic_non_iso_valid'), 3)} | "
                 f"{fmt(r.get('cond_frac_unique_non_iso'), 3)} | {fmt(r.get('cond_compliance'), 3)} | "
                 f"{covered} |\n")
    return f"### {dataset} (TAGG, conditional arm)\n\n{hdr}{body}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rs = rows()
    (OUT / "tagg_sweep.json").write_text(json.dumps(rs, indent=1))
    datasets = sorted({r["dataset"] for r in rs if r.get("cond_compliance") is not None})
    md = "\n".join(table(rs, ds) for ds in datasets)
    (OUT / "tagg_sweep.md").write_text(md)
    print(md)
    print(f"[sweep] -> {OUT/'tagg_sweep.json'}, {OUT/'tagg_sweep.md'}")


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# geometry vs topology across gamma (the Pareto question)
# ---------------------------------------------------------------------------

def geometry_rows(datasets=None, verbose=True) -> list[dict]:
    """Per sweep cell: how far TAGG's conditional samples are from the graph they were
    conditioned on, topologically (exact bottleneck to its diagram) and geometrically
    (clustering / diameter / efficiency, paired per target). Both are per-graph distances to
    the source, not set-level MMDs: the cond arm is paired, so the pairing should be used."""
    import math
    import networkx as nx
    out = []
    cache = {}
    for d in sorted(TAGG.iterdir()):
        npz = d / "generated_adjs_cond.npz"
        if not d.is_dir() or not npz.exists():
            continue
        ds, gamma = cell_id(d.name)
        if datasets and ds not in datasets:
            continue
        if ds not in cache:
            cache[ds] = targets_for(ds)
        targets = cache[ds]
        if targets is None:
            continue
        z = np.load(npz, allow_pickle=True)
        adjs = [np.asarray(z[k]) != 0 for k in z.files]
        k, r = divmod(len(adjs), len(targets))
        if k == 0 or r:
            continue
        bott, dclu, ddia, deff, n_inf, n_ok = [], [], [], [], 0, 0
        db0, db1 = [], []
        for i, t in enumerate(targets):
            t = np.asarray(t) != 0
            pd_t = pd_utils.degree_pd(t)
            G = nx.from_numpy_array(t.astype(int))
            b0_0 = nx.number_connected_components(G)
            b1_0 = G.number_of_edges() - G.number_of_nodes() + b0_0
            gb = G.subgraph(max(nx.connected_components(G), key=len))
            c0, d0, e0 = nx.average_clustering(G), (nx.diameter(gb) if gb.number_of_nodes() > 1 else 1), nx.global_efficiency(G)
            for a in adjs[i * k:(i + 1) * k]:
                if a.shape[0] != t.shape[0]:
                    continue
                n_ok += int(pd_utils.is_compliant(a, *pd_t))
                b = pd_utils.bottleneck_to_target(a, *pd_t)
                if math.isinf(b):
                    n_inf += 1
                else:
                    bott.append(b)
                H = nx.from_numpy_array(a.astype(int))
                hb = H.subgraph(max(nx.connected_components(H), key=len))
                b0 = nx.number_connected_components(H)
                db0.append(abs(b0 - b0_0))
                db1.append(abs((H.number_of_edges() - H.number_of_nodes() + b0) - b1_0))
                dclu.append(abs(nx.average_clustering(H) - c0))
                ddia.append(abs((nx.diameter(hb) if hb.number_of_nodes() > 1 else 1) - d0) / max(d0, 1))
                deff.append(abs(nx.global_efficiency(H) - e0))
        n = len(targets) * k
        out.append({"cell": d.name, "dataset": ds, "gamma": gamma, "n_samples": n,
                    "compliance": n_ok / n,
                    "bottleneck_mean": float(np.mean(bott)) if bott else None,
                    "bottleneck_inf_share": n_inf / n,
                    "d_clustering": float(np.mean(dclu)), "d_diameter": float(np.mean(ddia)),
                    "d_efficiency": float(np.mean(deff)),
                    "d_beta0": float(np.mean(db0)), "d_beta1": float(np.mean(db1))})
        if verbose:
            o = out[-1]
            print(f"  {d.name:28s} gamma={gamma:<7g} compliance {o['compliance']:.3f}  "
                  f"bottleneck {o['bottleneck_mean'] if o['bottleneck_mean'] is None else round(o['bottleneck_mean'],2)}"
                  f" (inf {100*o['bottleneck_inf_share']:.0f}%)  dClus {o['d_clustering']:.3f}  "
                  f"dDiam {o['d_diameter']:.2f}  |dB0| {o['d_beta0']:.2f}  |dB1| {o['d_beta1']:.2f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tagg_geometry.json").write_text(json.dumps(out, indent=1))
    return out


def wrong_edges_rows(verbose: bool = True) -> list[dict]:
    """Per sweep cell: how far a sample is from the target diagram, measured in edges.

    The generated graph has no vertex correspondence to the graph it was conditioned on, so the
    degrees are compared as multisets: with both sequences sorted,
        wrong edges = 1/2 * sum_i |deg_gen(i) - f(i)| ,
    which is 0 exactly when the degree sequence -- the births of the diagram -- matches, and
    otherwise counts misplaced edge endpoints (an edge edit moves two endpoints). It is a lower
    bound on the number of edge edits needed to reach the target diagram.
    """
    out, cache = [], {}
    for d in sorted(TAGG.iterdir()):
        npz = d / "generated_adjs_cond.npz"
        if not d.is_dir() or not npz.exists():
            continue
        ds, gamma = cell_id(d.name)
        if ds not in cache:
            cache[ds] = targets_for(ds)
        targets = cache[ds]
        if targets is None:
            continue
        z = np.load(npz, allow_pickle=True)
        adjs = [np.asarray(z[k]) != 0 for k in z.files]
        k, r = divmod(len(adjs), len(targets))
        if k == 0 or r:
            continue
        we, dm = [], []
        for i, t in enumerate(targets):
            f = np.sort(np.asarray(t).sum(1))
            m = int(f.sum()) // 2
            for a in adjs[i * k:(i + 1) * k]:
                g = np.sort(np.asarray(a).sum(1))
                if len(g) != len(f):                      # pad the shorter sequence with zeros
                    n = max(len(g), len(f))
                    g = np.pad(g, (n - len(g), 0)); ff = np.pad(f, (n - len(f), 0))
                else:
                    ff = f
                we.append(0.5 * float(np.abs(g - ff).sum()))
                dm.append(abs(int(g.sum()) // 2 - m))
        row = {"cell": d.name, "dataset": ds, "gamma": gamma, "n_samples": len(we),
               "wrong_edges": float(np.mean(we)), "wrong_edges_median": float(np.median(we)),
               "exact_degrees": float(np.mean(np.array(we) == 0)), "edge_count_err": float(np.mean(dm))}
        out.append(row)
        if verbose:
            print(f"  {d.name:28s} gamma={gamma:<7g} wrong edges {row['wrong_edges']:6.2f} "
                  f"(median {row['wrong_edges_median']:.0f})  exact degrees {100*row['exact_degrees']:4.1f}%  "
                  f"|m-m*| {row['edge_count_err']:.2f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "tagg_wrong_edges.json").write_text(json.dumps(out, indent=1))
    return out
