"""The graph-generation papers' metrics, computed with the papers' own code.

    python -m pd_construct.paper_metrics --self-test
    python -m pd_construct.paper_metrics --pkl <samples_test*.pkl> [--all-samples]
    python -m pd_construct.paper_metrics --tagg comm20_pdm0 [--arm cond]

Run this in the full environment: the EMD kernel needs pyemd (or POT) and the orbit counts need ORCA.

Degree / clustering / spectre MMD (and orbit, when ORCA is compiled) come from TAGG's
`src/analysis/spectre_utils.py` -- the same functions, not a re-implementation -- so our rows are
comparable to the printed tables of TAGG, DiGress and ConStruct. The default kernel there is
`gaussian_emd` for every dataset that routes to Comm20SamplingMetrics (comm20, enzymes, lobster,
tree, ego, grid, proteins -- main.py:81) and `gaussian_tv` for planar and SBM; EMD_DATASETS below
mirrors that, because using the wrong kernel changes the numbers by 2-3x.
spectre_utils imports graph_tool, pygsp, wandb and
torch_geometric at module level for parts we do not call, so those are stubbed before the import.

DiGress reports ratios r = MMD(generated, test)^2 / MMD(train, test)^2 (its Appendix F.1; what these
papers call MMD is the squared MMD, which is what compute_mmd returns), while TAGG prints the raw
value. `--ratio` adds the DiGress-style column by computing the denominator with the same code, the
training split fed in as the "generated" set.

The reference set is always the dataset's test split (what those papers compare against). For our
runs the generated set is the exactly PD-compliant samples by default (`--all-samples` for every
sample), since a non-compliant sample is a failure of the method, not a draw from its distribution.

Gate (`--self-test`): the test split as its own "generated" set must give MMD ~ 0, and TAGG's cells
must reproduce the numbers TAGG itself printed in metrics_<arm>.txt.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import types

import networkx as nx
import numpy as np

from . import PD_GRAPH_GEN, TAGG_ROOT, pd_utils
from .evaluate import load_samples, unpack_sample

REPO = pathlib.Path(PD_GRAPH_GEN).resolve().parent
HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "results" / "paper_metrics"
ORCA = TAGG_ROOT / "src" / "analysis" / "orca" / "orca"          # repro: TAGG snapshot
# compute_emd of the SamplingMetrics class each dataset uses (TAGG main.py): planar and SBM are
# gaussian_tv, every other dataset is gaussian_emd
TV_DATASETS = {"planar", "sbm"}


def uses_emd(dataset: str | None) -> bool:
    return dataset not in TV_DATASETS


class _StubAny:
    """Placeholder for an attribute of a stubbed module: constructible, callable and subclassable,
    so an import-time `class X(Stubbed.Thing)` succeeds for code paths we never execute."""

    def __init__(self, *a, **k):
        pass

    def __call__(self, *a, **k):
        return None

    def __getattr__(self, k):
        return _StubAny()


def _tagg_stats():
    """TAGG's own MMD functions, with its unrelated module-level imports stubbed out."""
    # Stub ONLY what is genuinely missing. Stubbing a module that exists (torch_geometric on the
    # cluster) shadows the real package, and a later torch.load of a split file -- whose pickle
    # references torch_geometric classes -- then dies inside the import machinery.
    import importlib
    # torchmetrics / pytorch_lightning are pulled in by TAGG's train_metrics (via its pdm_loss) for
    # training bookkeeping we never touch; gudhi is the one piece of it we DO need, so it must not
    # be stubbed -- the loop below only stubs what genuinely fails to import.
    for name in ("graph_tool", "graph_tool.all", "pygsp", "wandb",
                 "torch_geometric", "torch_geometric.utils",
                 "torchmetrics", "pytorch_lightning"):
        if name in sys.modules:
            continue
        try:
            importlib.import_module(name)
            continue                   # the real module imports: leave it alone
        except Exception:
            pass                       # missing, or installed but broken (graph_tool's libgomp
                                       # clash with torch's bundled one): stub it, we never use it
        m = types.ModuleType(name)
        # Attributes must be SUBCLASSABLE, not None: TAGG's train_metrics does
        # `class SumExceptBatchMetric(Metric)` against torchmetrics, and a None base raises
        # "NoneType takes no arguments" at import time.
        # dunder lookups must still fail, or inspect/importlib walk into the stub and break on
        # things like __file__ being a class rather than a path
        def _mod_getattr(k, _n=name):
            if k.startswith("__") and k.endswith("__"):
                raise AttributeError(f"{_n} has no attribute {k}")
            return _StubAny
        m.__getattr__ = _mod_getattr
        m.__path__ = []                                    # keep it importable as a package
        sys.modules[name] = m
    tg = sys.modules.get("torch_geometric.utils")
    if tg is not None and not hasattr(tg, "to_networkx"):
        tg.to_networkx = lambda *a, **k: None
    p = str(TAGG_ROOT)                                 # repro: TAGG snapshot
    if p not in sys.path:
        sys.path.insert(0, p)
    from src.analysis.spectre_utils import clustering_stats, degree_stats, orbit_stats_all, spectral_stats
    return degree_stats, clustering_stats, spectral_stats, orbit_stats_all


def to_nx(A) -> nx.Graph:
    return nx.from_numpy_array(np.asarray(A).astype(int))


def mmd_row(ref: list[nx.Graph], gen: list[nx.Graph], dataset: str | None = None, orbit: bool = True) -> dict:
    degree_stats, clustering_stats, spectral_stats, orbit_stats_all = _tagg_stats()
    emd = uses_emd(dataset)
    row = {"n_ref": len(ref), "n_gen": len(gen), "dataset": dataset, "kernel": "gaussian_emd" if emd else "gaussian_tv"}
    if not gen:
        return row
    row["degree"] = float(degree_stats(ref, gen, is_parallel=True, compute_emd=emd))
    row["clustering"] = float(clustering_stats(ref, gen, is_parallel=True, compute_emd=emd))
    row["spectre"] = float(spectral_stats(ref, gen, is_parallel=True, compute_emd=emd))
    if orbit and ORCA.exists():
        try:
            row["orbit"] = float(orbit_stats_all(ref, gen, compute_emd=emd))
        except Exception as e:                      # ORCA fails on graphs with isolated nodes
            row["orbit"] = None
            row["orbit_error"] = f"{type(e).__name__}: {e}"
    elif orbit:
        row["orbit"] = None
        row["orbit_error"] = f"no ORCA binary at {ORCA} (g++ -O2 -std=c++11 -o orca orca.cpp)"
    return row


def _tagg_vun():
    """TAGG's V.U.N. function and its per-dataset validity predicates, imported the same guarded
    way as the MMD ones so our column is its column, not a re-implementation."""
    _tagg_stats()                                  # performs the stubbing and the sys.path insert
    from src.analysis.spectre_utils import (eval_fraction_unique_non_isomorphic_valid,
                                            is_planar_graph, is_sbm_graph, is_lobster_graph,
                                            is_grid_graph)
    return eval_fraction_unique_non_isomorphic_valid, {
        "planar": is_planar_graph, "sbm": is_sbm_graph, "lobster": is_lobster_graph,
        "grid": is_grid_graph, "tree": nx.is_tree}
    # comm20 / enzymes / ego / proteins have no validity predicate in the literature: for those
    # V.U.N. degenerates to unique-and-novel, and the valid column is reported as that.


_TRAIN: dict[str, list] = {}


def vun_row(gen: list[nx.Graph], dataset: str, data_root: str) -> dict:
    """{frac_unique, frac_unique_non_iso, vun}: uniqueness is isomorphism within the generated set,
    novelty is non-isomorphism to every TRAIN graph, validity is the dataset's predicate. Quadratic
    in the number of generated graphs times the train set, so it is the slow column."""
    if not gen:
        return {}
    fn, validity = _tagg_vun()
    if dataset not in _TRAIN:
        from . import data as D
        _TRAIN[dataset] = [to_nx(it.adj) for it in D.load_split(data_root, dataset, "train")]
    vf = validity.get(dataset)
    u, un, uvn = fn(gen, _TRAIN[dataset], vf if vf else (lambda x: True))
    return {"frac_unique": float(u), "frac_unique_non_iso": float(un), "vun": float(uvn),
            "vun_has_validity": vf is not None}


_DENOM: dict[str, dict] = {}


def ratio_denominator(dataset: str, data_root: str) -> dict:
    """MMD(train, test)^2 per statistic: DiGress's denominator, same code, same kernel."""
    if dataset not in _DENOM:
        from . import data as D
        ref = [to_nx(it.adj) for it in D.load_split(data_root, dataset, "test")]
        train = [to_nx(it.adj) for it in D.load_split(data_root, dataset, "train")]
        _DENOM[dataset] = mmd_row(ref, train, dataset)
        print(f"[denominator] {dataset}: " + "  ".join(
            f"{k} {_DENOM[dataset][k]:.5f}" for k in ("degree", "clustering", "orbit", "spectre")
            if _DENOM[dataset].get(k) is not None))
    return _DENOM[dataset]


def add_ratios(row: dict, data_root: str) -> dict:
    ds = row.get("dataset")
    if not ds:
        return row
    den = ratio_denominator(ds, data_root)
    for k in ("degree", "clustering", "orbit", "spectre"):
        num, d = row.get(k), den.get(k)
        if num is not None and d:
            row[f"{k}_ratio"] = num / d
    return row


def dataset_of(run: str) -> str | None:
    for ds in ("comm20", "enzymes", "planar", "sbm", "tree", "lobster", "ego", "proteins", "grid"):
        if ds in run:
            return ds
    return None


def row_for_pkl(pkl: pathlib.Path, all_samples: bool = False, match_test: bool = False,
                seed: int = 0, vun: bool = False, data_root: str = "") -> dict:
    """match_test: keep one sample per target, so the generated set has exactly the test set's
    size -- the protocol TAGG and DiGress state ("the same number of generated and test graphs").
    It is also far cheaper, since MMD is quadratic in the number of generated graphs."""
    S = load_samples(pkl)
    ref = [to_nx(t) for t in S["targets"]]
    rng = np.random.default_rng(seed)
    gen = []
    for t, rs, pd_t in zip(S["targets"], S["rollouts"], S["target_pds"]):
        keep = [a for a, done in map(unpack_sample, rs)
                if all_samples or (done and pd_utils.is_compliant(a, *pd_t))]
        if match_test:
            keep = [keep[int(rng.integers(len(keep)))]] if keep else []
        gen += [to_nx(a) for a in keep]
    ds = dataset_of(pkl.parent.name)
    row = mmd_row(ref, gen, ds)
    if vun and ds:
        row.update(vun_row(gen, ds, data_root))
    tag = pkl.name.replace("samples_test", "").replace(".pkl", "")
    m = pkl.parent / f"sample_metrics_test{tag}.json"
    meta = json.loads(m.read_text()) if m.exists() else {}
    bits = [pkl.parent.name[4:]]
    if meta.get("backtrack"):
        bits.append(f"B={meta['backtrack']}")
    if meta.get("temperature", 1.0) != 1.0:
        bits.append(f"tau={meta['temperature']:g}")
    if meta.get("final") not in (None, "auto"):
        bits.append(str(meta["final"]))
    row.update({"source": str(pkl), "run": pkl.parent.name, "file": pkl.name,
                "label": " ".join(bits), "compliance": meta.get("compliance"),
                "backtrack": meta.get("backtrack"), "temperature": meta.get("temperature"),
                "set": ("all samples" if all_samples else "compliant samples")
                       + (", one per target" if match_test else "")})
    return row


def row_for_tagg(cell: str, arm: str = "cond") -> dict:
    from .sweep import TAGG, cell_id, targets_for
    z = np.load(TAGG / cell / f"generated_adjs_{arm}.npz", allow_pickle=True)
    gen = [to_nx(np.asarray(z[k]) != 0) for k in z.files]
    ds, gamma = cell_id(cell)
    targets = targets_for(ds)
    if targets is None:
        raise FileNotFoundError(f"no test targets for {ds}: need a run pickle in runs/ or "
                                f"results/runs/ (any non-smoke {ds} run)")
    ref = [to_nx(t) for t in targets]
    row = mmd_row(ref, gen, ds)
    row.update({"source": f"tagg/{cell}/{arm}", "run": cell, "dataset": ds, "gamma": gamma,
                "label": f"TAGG gamma={gamma:g} ({arm})",
                "set": f"TAGG {arm} arm (every sample)"})
    return row


def self_test(dataset_pkl: pathlib.Path, tagg_cell: str = "comm20_pdm0"):
    """Self-test: identity gives ~0, and TAGG's cells reproduce its own printed numbers."""
    S = load_samples(dataset_pkl)
    ref = [to_nx(t) for t in S["targets"]]
    ident = mmd_row(ref, ref, dataset_of(dataset_pkl.parent.name))
    print(f"[identity] test split vs itself: " +
          "  ".join(f"{k} {ident[k]:.5f}" for k in ("degree", "clustering", "spectre") if ident.get(k) is not None))
    ours = row_for_tagg(tagg_cell)
    from .sweep import parse_sampling_stats, TAGG
    theirs = parse_sampling_stats(TAGG / tagg_cell / "metrics_cond.txt")
    print(f"[reproduce] {tagg_cell} cond arm")
    for k in ("degree", "clustering", "orbit"):
        a, b = ours.get(k), theirs.get(k)
        if a is not None and b is not None:
            print(f"    {k:11s} ours {a:.4f}   TAGG printed {b:.4f}   diff {abs(a-b):.4f}")
    return ident, ours, theirs


def table(rows: list[dict]) -> str:
    """TAGG's Table 1 layout: Deg / Clus / Orbit / Avg per method, with our compliance column."""
    # one block per (dataset, scored set): the three protocols are NOT comparable to each other, so
    # they never share a table. Without this the blocks repeat with no label and cannot be read.
    SET_ORDER = {"all samples, one per target": 0, "all samples": 1, "compliant samples": 2}
    by_ds = {}
    for r in rows:
        if r.get("degree") is None:
            continue
        by_ds.setdefault((r.get("dataset") or "?", r.get("set") or "?"), []).append(r)
    out = []
    for (ds, sset), rs in sorted(by_ds.items(), key=lambda kv: (kv[0][0], SET_ORDER.get(kv[0][1], 9))):
        rs.sort(key=lambda r: r.get("avg", 9e9))
        kern = {r.get("kernel") for r in rs if r.get("kernel")}
        out.append(f"\n### {ds} — scored set: {sset}"
                   f"{' (kernel ' + '/'.join(sorted(kern)) + ')' if kern else ''}\n")
        has_vun = any(r.get("vun") is not None for r in rs)
        vhead = " V.U.N. ↑ | Unique ↑ |" if has_vun else ""
        out.append("| method | n gen | Deg. ↓ | Clus. ↓ | Orbit ↓ | Spectre ↓ | Avg. ↓ |"
                   + vhead + " PD compliance ↑ |")
        out.append("|---|---|---|---|---|---|---|" + ("---|---|" if has_vun else "") + "---|")
        for r in rs:
            three = [r.get(k) for k in ("degree", "clustering", "orbit")]
            avg = float(np.mean([v for v in three if v is not None])) if any(v is not None for v in three) else None
            f = lambda v: "—" if v is None else f"{v:.4f}"
            name = r.get("label") or r.get("run", "?")
            comp = r.get("compliance")
            comp_s = "—" if comp is None else f"{100 * comp:.1f}%"
            g3 = lambda v: "—" if v is None else f"{v:.3f}"
            vcells = f" {g3(r.get('vun'))} | {g3(r.get('frac_unique'))} |" if has_vun else ""
            out.append(f"| {name} | {r.get('n_gen', '—')} | {f(r.get('degree'))} | {f(r.get('clustering'))} | "
                       f"{f(r.get('orbit'))} | {f(r.get('spectre'))} | {f(avg)} |{vcells} {comp_s} |")
    return "\n".join(out)


def reproduce_all(arm: str = "cond", out_json: str | None = None) -> list[dict]:
    """The self-test across the whole sweep: recompute every TAGG cell with this pipeline and compare
    to the numbers TAGG itself printed for the same samples (metrics_<arm>.txt). If the two agree,
    our MMDs are computed as TAGG computes them and our own rows are comparable to its table."""
    from .sweep import TAGG, cell_id, parse_sampling_stats
    rows = []
    for d in sorted(TAGG.iterdir()):
        m = d / f"metrics_{arm}.txt"
        if not d.is_dir() or not m.exists() or not (d / f"generated_adjs_{arm}.npz").exists():
            continue
        try:
            ours = row_for_tagg(d.name, arm)
        except Exception as e:
            print(f"  {d.name:28s} skipped: {type(e).__name__}: {e}", flush=True)
            continue
        theirs = parse_sampling_stats(m)
        row = {"cell": d.name, "dataset": ours.get("dataset"), "gamma": ours.get("gamma"),
               "kernel": ours.get("kernel"), "n_gen": ours.get("n_gen")}
        parts = []
        for k in ("degree", "clustering", "orbit"):
            a, b = ours.get(k), theirs.get(k)
            row[f"ours_{k}"], row[f"tagg_{k}"] = a, b
            if a is not None and b is not None:
                row[f"absdiff_{k}"] = abs(a - b)
                row[f"reldiff_{k}"] = abs(a - b) / max(b, 1e-9)
                parts.append(f"{k[:4]} {a:7.4f} vs {b:7.4f} ({100*row[f'reldiff_{k}']:5.1f}%)")
        rows.append(row)
        print(f"  {d.name:28s} " + "  ".join(parts), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (pathlib.Path(out_json) if out_json else OUT / "tagg_reproduce.json").write_text(json.dumps(rows, indent=1))
    ok = [r for r in rows if all(r.get(f"reldiff_{k}", 9) < 0.05 for k in ("degree", "clustering"))]
    print(f"\n[gate] {len(ok)}/{len(rows)} cells reproduce TAGG's degree and clustering within 5 %")
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", nargs="*", default=[])
    ap.add_argument("--tagg", nargs="*", default=[], help="sweep cell names, e.g. comm20_pdm0")
    ap.add_argument("--arm", default="cond", choices=["cond", "uncond"])
    ap.add_argument("--all-samples", action="store_true")
    ap.add_argument("--match-test", action="store_true",
                    help="one sample per target, so the generated set matches the test set's size "
                         "(the protocol TAGG and DiGress report)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--reproduce-all", action="store_true",
                    help="recompute every TAGG sweep cell and compare with its own printed numbers")
    ap.add_argument("--out", default=str(OUT / "paper_metrics.json"))
    ap.add_argument("--table", action="store_true", help="render the stored rows as TAGG's Table 1")
    ap.add_argument("--ratio", action="store_true", help="also report DiGress-style ratios to MMD(train, test)")
    ap.add_argument("--vun", action="store_true",
                    help="also report V.U.N. (unique, novel vs train, valid) with TAGG's function; "
                         "quadratic in generated x train, so it is slow on the big sets")
    ap.add_argument("--data-root", default="../data")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    if a.reproduce_all:
        reproduce_all(a.arm)
        return
    if a.self_test:
        pkl = next((HERE / "results" / "runs").glob("pdc_comm20_hard_e100000/samples_test.pkl"))
        self_test(pkl)
    out_path = pathlib.Path(a.out)

    def _flush(new_rows):
        """Write after every row: an MMD pass can exceed the time limit, and partial results
        are worth keeping (rows are keyed by file + sample set)."""
        old_rows = json.loads(out_path.read_text()) if out_path.exists() else []
        key = lambda r: (r.get("source"), r.get("set"))
        keep = [r for r in old_rows if key(r) not in {key(x) for x in new_rows}]
        out_path.write_text(json.dumps(keep + new_rows, indent=1))

    for p in a.pkl:
        r = row_for_pkl(pathlib.Path(p), a.all_samples, a.match_test, vun=a.vun, data_root=a.data_root)
        if a.ratio:
            r = add_ratios(r, a.data_root)
        rows.append(r)
        _flush(rows)
        print(f"[ours] {r['run']}/{r['file']} ({r['set']}, n={r['n_gen']}): " +
              "  ".join(f"{k} {r[k]:.4f}" for k in ("degree", "clustering", "orbit", "spectre") if r.get(k) is not None))
    for c in a.tagg:
        r = row_for_tagg(c, a.arm)
        if a.ratio:
            r = add_ratios(r, a.data_root)
        rows.append(r)
        _flush(rows)
        print(f"[tagg] {c} ({a.arm}, n={r['n_gen']}): " +
              "  ".join(f"{k} {r[k]:.4f}" for k in ("degree", "clustering", "orbit", "spectre") if r.get(k) is not None))
    if a.table and not rows:
        rows = json.loads(pathlib.Path(a.out).read_text())
        md = table(rows)
        print(md)
        (OUT / "paper_metrics.md").write_text(md)
        return
    if rows:
        out = out_path
        old = json.loads(out.read_text()) if out.exists() else []
        # rows are identified by (file, sample set): the compliant-only and all-samples passes
        # are different measurements of the same run and must both be kept
        key = lambda r: (r.get("source"), r.get("set"))
        keep = [r for r in old if key(r) not in {key(x) for x in rows}]
        allrows = keep + rows
        out.write_text(json.dumps(allrows, indent=1))
        print(f"[paper_metrics] {len(rows)} rows -> {out}")
        if a.table:
            md = table(allrows)
            print(md)
            (OUT / "paper_metrics.md").write_text(md)


if __name__ == "__main__":
    main()
