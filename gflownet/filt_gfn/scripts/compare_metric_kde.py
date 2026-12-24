"""Density curves of each metric's distance from the original, every run of a dataset overlaid.

    python filt_gfn/scripts/compare_metric_kde.py --bench <benchmark_dir>

For every dataset, one figure with one panel per metric (the six of plot_metric_histograms.py)
and one Gaussian kernel density curve per finished fixed-budget run in
runs/cpsat_sweep/time_to_k/: CP-SAT per core count (dashed) and the GFN per batch size
(solid).  Each run uses at most --max-per-pd compliant graphs per PD (the first ones it
generated), so a PD weighs the same in every run as far as its graphs allow.  Per-graph values
are cached in <out>/values/<run>_m<max-per-pd>.csv.

Also writes <out>/graph_counts.csv and .md: compliant graphs, attempts and distinct graphs
per run.  A run counts as finished when every PD of the split is done.
"""
import argparse, csv, json, sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_metric_histograms import METRICS, describe, graph     # noqa: E402

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
# fixed order: CP-SAT 16 / 64 / 128 cores, then GFN batch 16 / 64 / 256
SERIES = [("cpsat", "w16", "CP-SAT, 16 cores", "#2a78d6", "--"),
          ("cpsat", "w64", "CP-SAT, 64 cores", "#eb6834", "--"),
          ("cpsat", "w128", "CP-SAT, 128 cores", "#1baf7a", "--"),
          ("gfn", "b16", "GFN, batch 16", "#eda100", "-"),
          ("gfn", "b64", "GFN, batch 64", "#e87ba4", "-"),
          ("gfn", "b256", "GFN, batch 256", "#008300", "-")]
BUDGET = {"comm20": 100, "enzymes": 120, "planar": 200, "sbm": 2100}
TITLE = {"comm20": "Community-small", "enzymes": "Enzymes", "planar": "Planar", "sbm": "SBM"}


def values(job):
    """Per-graph metric differences of one run (first max_per_pd graphs of each PD)."""
    gfile, tfile, cache, m = job
    if cache.exists():
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(cache))]
    T = {t["target"]: t for t in map(json.loads, open(tfile))}
    ref, rows, seen = {}, [], {}
    for line in open(gfile):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        i = r["target"]
        seen[i] = seen.get(i, 0) + 1
        if seen[i] > m:
            continue
        if i not in ref:
            ref[i] = describe(graph(T[i]["n"], T[i]["edges"]))
        g, o = describe(graph(r["n"], r["edges"])), ref[i]
        row = {"target": i, "spectrum": float(np.mean((g["spec"] - o["spec"]) ** 2))}
        row.update({k: g[k] - o[k] for k in ("triangles", "clustering", "efficiency", "assortativity", "modularity")})
        rows.append(row)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, help="holds <dataset>/algo3/targets.jsonl (the original test graphs)")
    ap.add_argument("--runs", default="runs/cpsat_sweep/time_to_k")
    ap.add_argument("--out", default="figures/metric_kde")
    ap.add_argument("--max-per-pd", type=int, default=200)
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--datasets", nargs="+", default=list(BUDGET), help="figures for these only")
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # which runs exist, and which are finished
    table, jobs = [], {}
    for ds in BUDGET:
        for method, cfg, label, color, ls in SERIES:
            f = runs / f"{ds}_{method}_{cfg}_t{BUDGET[ds]}_test.json"
            if not f.exists():
                continue
            m = json.load(open(f))
            P = m["per_target"]
            done = m["targets_done"] == m["n_targets"]
            table.append({"dataset": ds, "run": label, "finished": "yes" if done else
                          f"no ({m['targets_done']}/{m['n_targets']} PDs)",
                          "compliant": m["compliant"], "attempts": m["attempts"],
                          "success_rate": m["compliant"] / max(1, m["attempts"]),
                          "per_pd_mean": float(np.mean([p["compliant"] for p in P])),
                          "per_pd_median": float(np.median([p["compliant"] for p in P])),
                          "pds_with_none": sum(p["compliant"] == 0 for p in P),
                          "distinct": sum(p["distinct"] for p in P),
                          "distinct_note": "sampled" if any("distinct_of" in p for p in P) else "",
                          "hardware": m["hardware"].split(", batch")[0]})
            if done and ds in a.datasets:
                jobs[(ds, cfg)] = (runs / f"{ds}_{method}_{cfg}_t{BUDGET[ds]}_test.graphs.jsonl",
                                   Path(a.bench).expanduser() / ds / "algo3" / "targets.jsonl",
                                   out / "values" / f"{ds}_{method}_{cfg}_m{a.max_per_pd}.csv", a.max_per_pd)

    with open(out / "graph_counts.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    head = ["Dataset", "Run", "Finished", "Compliant graphs", "Attempts", "Success rate",
            "Per PD (mean)", "Per PD (median)", "PDs with none", "Distinct", "Hardware"]
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in table:
        md.append("| " + " | ".join([TITLE[r["dataset"]], r["run"], r["finished"], f"{r['compliant']:,}",
                                     f"{r['attempts']:,}", f"{100 * r['success_rate']:.1f}%",
                                     f"{r['per_pd_mean']:.1f}", f"{r['per_pd_median']:.0f}",
                                     str(r["pds_with_none"]), f"{r['distinct']:,}", r["hardware"]]) + " |")
    (out / "graph_counts.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    keys = list(jobs)
    with Pool(a.procs) as pool:
        vals = dict(zip(keys, pool.map(values, [jobs[k] for k in keys], chunksize=1)))

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6})
    for ds in BUDGET:
        present = [s for s in SERIES if (ds, s[1]) in vals]
        if not present:
            continue
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.6), facecolor=SURFACE)
        for ax, (key, label) in zip(axes.flat, METRICS):
            ax.set_facecolor(SURFACE)
            allx = np.concatenate([np.array([r[key] for r in vals[(ds, s[1])]], float) for s in present])
            allx = allx[np.isfinite(allx)]
            lo, hi = np.percentile(allx, [0.5, 99.5])
            pad = 0.05 * (hi - lo or 1)
            xs = np.linspace(lo - pad, hi + pad, 500)
            for method, cfg, name, color, ls in present:
                x = np.array([r[key] for r in vals[(ds, cfg)]], float)
                x = x[np.isfinite(x)]
                if len(x) > 1 and np.ptp(x) > 0:
                    ax.plot(xs, gaussian_kde(x)(xs), color=color, ls=ls, lw=2, label=name)
            if key != "spectrum":
                ax.axvline(0, color=MUTED, lw=0.8, ls=(0, (1, 2)), zorder=0)
            ax.set_title(label, fontsize=9.5, color=INK, loc="left")
            ax.set_ylabel("Density")
            ax.grid(axis="y", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        h, l = axes.flat[0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper right", ncol=min(6, len(l)), frameon=False, fontsize=8.5,
                   labelcolor=INK, bbox_to_anchor=(0.995, 0.965))
        fig.suptitle(f"{TITLE[ds]}: distance of generated graphs from their original, {BUDGET[ds]} s per PD",
                     fontsize=11, color=INK, x=0.01, ha="left", y=0.995)
        fig.text(0.01, 0.005, f"Kernel density of each finished run, at most {a.max_per_pd} graphs per PD.  "
                 "Dashed: CP-SAT.  Solid: GFN.  Dotted vertical line: no difference from the original.",
                 fontsize=8, color=MUTED)
        fig.tight_layout(rect=(0, 0.03, 1, 0.93))
        fig.savefig(out / f"{ds}_kde.png", dpi=150, facecolor=SURFACE)
        plt.close(fig)
        print(f"{ds}: {', '.join(s[2] for s in present)} -> {out / (ds + '_kde.png')}")


if __name__ == "__main__":
    main()
