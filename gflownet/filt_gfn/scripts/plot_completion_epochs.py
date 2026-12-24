"""Paper figure: completion rate over training epochs, one curve per configuration.

Curves are the completion rate of the policy's own TRAINING rollouts (on training
diagrams), read from each run's history.json and smoothed with a running mean.  The
marker at the end of a curve is that run's HELD-OUT completion, from samples_test.pkl,
so the gap between the curve's end and its marker is the train/held-out gap.

    python filt_gfn/scripts/plot_completion_epochs.py [--runs runs] [--out figures]
"""

import argparse
import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

P = "maxlikelihood_seed42"
# (label, colour, {dataset: run tag})
CONFIGS = [
    ("Baseline", "#7f7f7f", {"comm20": "_e10000_w1000", "enzymes": ""}),
    ("+ imitation, real replay", "#E69F00", {"comm20": "_bc1000_real0.5", "enzymes": "_bc300_real0.5"}),
    ("+ cosine LR, 4 rollouts (full recipe)", "#0072B2",
     {"comm20": "_e6000_w1000_cos_r4_bc1000_real0.5", "enzymes": "_cos_r4_bc300_real0.5"}),
    ("Full recipe + Huber", "#CC79A7",
     {"comm20": "_e6000_w1000_cos_r4_bc1000_real0.5_huber10", "enzymes": "_e600_w100_cos_r4_bc300_real0.5_huber10"}),
    ("Full recipe + geometric term", "#D55E00",
     {"comm20": "_e6000_w1000_cos_r4_bc1000_real0.5_geo500", "enzymes": "_e600_w100_cos_r4_bc300_real0.5_geo500"}),
    ("Real-prefix curriculum", "#009E73",
     {"comm20": "_e1000_w0_cos_r4_cur11", "enzymes": "_e600_w0_cos_r4_cur4"}),
]
PANELS = [("comm20", "Community-small", 150), ("enzymes", "Enzymes", 30)]   # (dataset, title, smoothing window in epochs)


def curve(run: Path, window: int):
    h = json.load(open(run / "history.json"))
    ep = np.array([r.get("epoch", i + 1) for i, r in enumerate(h)])
    c = np.array([r["completion_rate"] for r in h])
    e = np.unique(ep)
    per = np.array([c[ep == k].mean() for k in e])           # mean over the epoch's steps
    w = min(window, max(1, len(per) // 4))
    sm = np.convolve(per, np.ones(w) / w, mode="valid")
    return e[w - 1:], sm


def held_out(run: Path):
    f = run / "samples_test.pkl"
    if not f.exists():
        return None
    S = pickle.load(open(f, "rb"))
    return float(np.mean([bool(c) for rs in S["rollouts"] for _, c in rs]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()
    runs = Path(args.runs)

    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.8,
                         "mathtext.fontset": "cm", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
    handles = {}
    for ax, (ds, title, window) in zip(axes, PANELS):
        for label, colour, tags in CONFIGS:
            run = runs / f"{ds}_{P}{tags.get(ds, '?')}"
            if ds not in tags or not (run / "history.json").exists():
                continue
            e, c = curve(run, window)
            handles[label], = ax.plot(e, c, color=colour, lw=1.3)
            ho = held_out(run)
            if ho is not None:
                ax.plot([e[-1]], [ho], marker="*", ms=9, color=colour, markeredgecolor="k",
                        markeredgewidth=0.5, zorder=5, clip_on=False)
            print(f"{ds:8s} {label:40s} {int(e[-1]):6d} epochs | train (end) {c[-1]:.3f} | held-out "
                  f"{'%.3f' % ho if ho is not None else 'n/a'}")
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("Training epoch")
        ax.set_xlim(0, None)
        ax.set_ylim(0, 1.0)
        ax.grid(color="0.9", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Completion rate")
    star = plt.Line2D([], [], marker="*", ms=9, ls="", color="w", markeredgecolor="k", markeredgewidth=0.5)
    fig.legend(list(handles.values()) + [star], list(handles) + ["held-out, end of training"],
               loc="lower center", ncol=3, frameon=False, fontsize=8, handlelength=1.6, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"completion_by_epoch.{ext}", dpi=300)
    print("wrote", out / "completion_by_epoch.pdf", "and .png")


if __name__ == "__main__":
    main()
