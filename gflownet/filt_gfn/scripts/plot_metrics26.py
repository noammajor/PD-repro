"""Density curves of the 26 metrics of metrics26.py, every run of a dataset overlaid.

    python plot_metrics26.py --values <metrics26 --out dir> --out <figure dir>

Per dataset two figures:
    <dataset>_per_graph.png   one panel per per-graph metric (distance to the target graph):
                              a Gaussian kernel density over all scored graphs of each run
    <dataset>_per_pd.png      one panel per diversity metric of a PD's set of graphs: a kernel
                              density over the PDs (a vertical line when every PD has the same value)
Dashed: CP-SAT.  Solid: GFN.  Dotted: Algorithm 3.  Dash-dot: TAGG.
"""
import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
# fixed order and colour per run, whichever runs are present
SERIES = [("cpsat", "w16", "CP-SAT, 16 cores", "#2a78d6", "--"),
          ("cpsat", "w64", "CP-SAT, 64 cores", "#eb6834", "--"),
          ("cpsat", "w128", "CP-SAT, 128 cores", "#1baf7a", "--"),
          ("gfn", "b16", "GFN, batch 16", "#eda100", "-"),
          ("gfn", "b64", "GFN, batch 64", "#e87ba4", "-"),
          ("gfn", "b256", "GFN, batch 256", "#008300", "-"),
          ("algo3", "w1", "Algorithm 3, 1 core", "#4a3aa7", ":"),
          ("tagg", "b64", "TAGG, batch 64", "#e34948", "-.")]
PER_GRAPH = [("spectrum", "Spectral distance"), ("triangles", "Triangles (gen − orig)"),
             ("clustering", "Clustering (gen − orig)"), ("efficiency", "Global efficiency (gen − orig)"),
             ("assortativity", "Assortativity (gen − orig)"), ("modularity", "Modularity (gen − orig)"),
             ("orbit4_l2", "4-node orbits 4–14, L2"), ("c4_diff", "4-cycles (gen − orig)"),
             ("portrait_jsd", "Portrait divergence"), ("gcd11", "Graphlet correlation distance"),
             ("betweenness_w1", "Betweenness, W1"), ("jd2k_jsd", "Joint degree (2K), JSD"),
             ("ck_l1", "Clustering by degree, L1"), ("orc_bottleneck", "Ollivier–Ricci PH, bottleneck"),
             ("ecc_w1", "Eccentricity, W1"), ("diameter_diff", "Diameter (gen − orig)"),
             ("wavelet_tv", "Wavelet signature, TV"), ("orbit5_l2", "5-node orbits, L2"),
             ("wl_tv", "WL subtree labels, TV"), ("kcore_w1", "Core number, W1"),
             ("afc_w1", "Augmented Forman curvature, W1"), ("richclub_l1", "Rich-club φ(k), L1"),
             ("gin_l2", "Random-GIN embedding, L2"), ("communities_diff", "Communities (gen − orig)"),
             ("conductance_diff", "Conductance (gen − orig)")]
PER_PD = [("unique_frac", "Distinct graphs / graphs"), ("target_frac", "Copies of the target / graphs"),
          ("energy_gcd", "Energy (GCD-11, γ = 1)"), ("mean_gcd", "Mean pairwise GCD-11"),
          ("min_gcd", "Minimum pairwise GCD-11"), ("mean_portrait", "Mean pairwise portrait divergence"),
          ("vendi_1", "Vendi score, q = 1"), ("vendi_inf", "Vendi score, q = ∞")]
SIGNED = {"triangles", "clustering", "efficiency", "assortativity", "modularity", "c4_diff",
          "diameter_diff", "communities_diff", "conductance_diff"}
TITLE = {"comm20": "Community-small", "enzymes": "Enzymes", "planar": "Planar", "sbm": "SBM"}


def load(path):
    rows = list(csv.DictReader(open(path)))
    def col(k):
        return np.array([float(r[k]) if r.get(k) not in (None, "", "nan") else np.nan for r in rows])
    return col


def figure(ds, runs, metrics, kind, out, note):
    cols = 5
    rows = int(np.ceil(len(metrics) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 2.6 * rows + 0.9), facecolor=SURFACE,
                             squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, (key, label) in zip(axes.flat, metrics):
        ax.set_axis_on()
        ax.set_facecolor(SURFACE)
        vals = {s: c(key) for s, c in runs}
        vals = {s: v[np.isfinite(v)] for s, v in vals.items()}
        allx = np.concatenate([v for v in vals.values() if len(v)] or [np.zeros(1)])
        lo, hi = np.percentile(allx, [0.5, 99.5])
        pad = 0.05 * (hi - lo) if hi > lo else 0.5 * (abs(lo) or 1)
        xs = np.linspace(lo - pad, hi + pad, 400)
        for (method, cfg, name, color, ls), v in vals.items():
            if len(v) > 2 and np.ptp(v) > 0:
                # the density of a random 20,000 of a run's values draws the same curve, far faster
                kv = np.random.default_rng(0).choice(v, 20000, replace=False) if len(v) > 20000 else v
                ax.plot(xs, gaussian_kde(kv)(xs), color=color, ls=ls, lw=1.8, label=name)
            elif len(v):
                ax.axvline(v.mean(), color=color, ls=ls, lw=1.8, label=name)
        if key in SIGNED:
            ax.axvline(0, color=MUTED, lw=0.7, ls=(0, (1, 2)), zorder=0)
        ax.set_title(label, fontsize=8.5, color=INK, loc="left")
        ax.tick_params(labelsize=7)
        ax.set_yticks([])
        ax.grid(axis="x", color=GRID, lw=0.5)
        ax.spines[["top", "right", "left"]].set_visible(False)
    h, l = [], []
    for ax in axes.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    fig.legend(h, l, loc="upper right", ncol=min(4, len(l)), frameon=False, fontsize=8.5, labelcolor=INK)
    fig.suptitle(f"{TITLE.get(ds, ds)}: {kind}", fontsize=11, color=INK, x=0.01, ha="left", y=0.995)
    fig.text(0.01, 0.004, note, fontsize=7.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1 - 0.75 / fig.get_figheight()))
    fig.savefig(out, dpi=140, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--values", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    vdir, out = Path(a.values), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    found = {}
    for f in vdir.glob("*.per_graph.csv"):
        m = re.match(r"(\w+?)_(cpsat|gfn|algo3|tagg)_(\w+?)_t[\d.]+\.per_graph\.csv", f.name)
        if m:
            found[(m.group(1), m.group(2), m.group(3))] = f
    for ds in TITLE:
        present = [s for s in SERIES if (ds, s[0], s[1]) in found]
        if not present:
            continue
        pg = [(s, load(found[(ds, s[0], s[1])])) for s in present]
        pp = [(s, load(str(found[(ds, s[0], s[1])]).replace("per_graph", "per_pd"))) for s in present]
        figure(ds, pg, PER_GRAPH, "distance of each generated graph from its target", out / f"{ds}_per_graph.png",
               "Kernel density over every generated graph of each run (Algorithm 3: the graphs it saved, "
               "up to 1,000 per PD).  Dotted vertical line: no difference from the target.")
        figure(ds, pp, PER_PD, "diversity of the graphs generated for each PD", out / f"{ds}_per_pd.png",
               "Kernel density over the PDs of each run, each PD's set being all its compliant graphs.  "
               "A vertical line means every PD gave the same value.")
        print(f"{ds}: {', '.join(s[2] for s in present)}")


if __name__ == "__main__":
    main()
