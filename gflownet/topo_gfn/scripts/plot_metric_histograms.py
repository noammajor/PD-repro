"""Histograms of how far generated graphs are from their original, one panel per metric.

    python topo_gfn/scripts/plot_metric_histograms.py \\
        --graphs runs/cpsat_sweep/time_to_k/comm20_cpsat_w16_t100_test.graphs.jsonl \\
        --targets <benchmark_dir>/comm20/algo3/targets.jsonl

Every generated graph is compared with the test graph whose persistence diagram it was
generated for (same node count and degree sequence, so degree statistics are identical
and left out):

    spectrum       mean squared difference between the sorted normalised-Laplacian spectra
                   (score.spectral_distance); 0 = cospectral
    triangles      triangle count, generated - original
    clustering     average clustering coefficient, generated - original
    efficiency     global efficiency (mean inverse shortest-path length), generated - original
    assortativity  degree assortativity, generated - original
    modularity     modularity of the Louvain partition, generated - original

Each panel is a density histogram over all generated graphs of the file, with a Gaussian
kernel density estimate drawn over it as a line.  Writes <out>/<graphs file stem>.png and
a .csv with the per-graph values.
"""
import argparse, csv, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from scipy.stats import gaussian_kde

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
FILL, LINE = "#9ec5f4", "#184f95"              # one hue: light bars, dark density line
METRICS = [("spectrum", "Spectral distance to original"),
           ("triangles", "Triangles: generated − original"),
           ("clustering", "Clustering coefficient: generated − original"),
           ("efficiency", "Global efficiency: generated − original"),
           ("assortativity", "Degree assortativity: generated − original"),
           ("modularity", "Modularity: generated − original")]


def graph(n, edges):
    G = nx.empty_graph(n)
    G.add_edges_from(map(tuple, edges))
    return G


def spectrum(G):
    A = nx.to_numpy_array(G, nodelist=range(G.number_of_nodes()))
    d = A.sum(1)
    d = np.where(d > 0, d, 1.0)
    return np.sort(np.linalg.eigvalsh(np.eye(len(A)) - A / np.sqrt(np.outer(d, d))))


def describe(G):
    with np.errstate(invalid="ignore", divide="ignore"):
        a = nx.degree_assortativity_coefficient(G)
    parts = nx.community.louvain_communities(G, seed=0)
    return {"spec": spectrum(G), "triangles": sum(nx.triangles(G).values()) / 3,
            "clustering": nx.average_clustering(G), "efficiency": nx.global_efficiency(G),
            "assortativity": a, "modularity": nx.community.modularity(G, parts)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", required=True, help="<run>.graphs.jsonl from time_to_k.py")
    ap.add_argument("--targets", required=True, help="targets.jsonl with the original test graphs")
    ap.add_argument("--out", default="figures/metric_hist")
    ap.add_argument("--title", default=None)
    ap.add_argument("--max-per-pd", type=int, default=None, help="use at most N graphs per PD")
    a = ap.parse_args()

    T = {t["target"]: t for t in map(json.loads, open(Path(a.targets).expanduser()))}
    ref, rows, seen = {}, [], {}
    for line in open(a.graphs):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        i = r["target"]
        seen[i] = seen.get(i, 0) + 1
        if a.max_per_pd and seen[i] > a.max_per_pd:
            continue
        if i not in ref:
            assert T[i]["n"] == r["n"], f"target {i}: node counts differ between the two files"
            ref[i] = describe(graph(T[i]["n"], T[i]["edges"]))
        g, o = describe(graph(r["n"], r["edges"])), ref[i]
        row = {"target": i, "spectrum": float(np.mean((g["spec"] - o["spec"]) ** 2))}
        row.update({k: g[k] - o[k] for k in ("triangles", "clustering", "efficiency", "assortativity", "modularity")})
        rows.append(row)

    stem = Path(a.graphs).name.replace(".graphs.jsonl", "")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{stem}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6})
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2), facecolor=SURFACE)
    for ax, (key, label) in zip(axes.flat, METRICS):
        x = np.array([r[key] for r in rows], dtype=float)
        x = x[np.isfinite(x)]
        ax.set_facecolor(SURFACE)
        if key == "triangles":                      # integers: one bar per value
            lo, hi = int(x.min()), int(x.max())
            step = max(1, (hi - lo) // 40)
            bins = np.arange(lo - 0.5, hi + step + 0.5, step)
        else:
            bins = 40
        ax.hist(x, bins=bins, density=True, color=FILL, edgecolor=SURFACE, linewidth=0.6, zorder=2)
        if np.ptp(x) > 0:
            xs = np.linspace(x.min(), x.max(), 400)
            ax.plot(xs, gaussian_kde(x)(xs), color=LINE, lw=2, zorder=3)
        if key != "spectrum":                       # signed metrics: mark "same as the original"
            ax.axvline(0, color=MUTED, lw=0.8, ls=(0, (3, 3)), zorder=1)
        ax.set_title(label, fontsize=9.5, color=INK, loc="left")
        # the summary goes on the emptier side of the panel
        left = np.median(x) > (x.min() + x.max()) / 2
        ax.text(0.02 if left else 0.98, 0.95,
                f"mean {x.mean():.3g}\nmedian {np.median(x):.3g}\nsd {x.std():.3g}",
                transform=ax.transAxes, ha="left" if left else "right", va="top", fontsize=8, color=MUTED)
        ax.set_ylabel("Density")
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    title = a.title or stem
    fig.suptitle(f"{title}: distance of {len(rows):,} generated graphs from their original, "
                 f"{len(ref)} test PDs", fontsize=11, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.005, "Bars: density histogram.  Line: Gaussian kernel density estimate.  "
             "Dashed line: no difference from the original.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(out / f"{stem}.png", dpi=150, facecolor=SURFACE)
    print(f"{stem}: {len(rows)} graphs, {len(ref)} PDs -> {out / (stem + '.png')}")
    for key, _ in METRICS:
        x = np.array([r[key] for r in rows], dtype=float)
        print(f"   {key:14s} mean {np.nanmean(x):9.4f}  median {np.nanmedian(x):9.4f}  sd {np.nanstd(x):8.4f}")


if __name__ == "__main__":
    main()
