"""Paper figure: held-out completion against training epochs, one marker per run.

Every evaluated run is one point: x = the epochs it was trained for (a fine-tune counts
the epochs of the run it started from as well), y = its completion rate on the held-out
diagrams, marker shape = the type of configuration.  Each configuration was trained
once; --errorbars adds the standard error over held-out diagrams.  Runs with the same epoch count are spread slightly sideways.

    python filt_gfn/scripts/plot_completion_scatter.py [--runs runs] [--out figures]
"""

import argparse
import pickle
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# (type, marker, colour, size), in legend and dodge order
TYPES = [
    ("Baseline", "o", "#7f7f7f", 5.5),
    ("Partial recipe", "s", "#E69F00", 5.5),
    ("Full recipe", "*", "#0072B2", 11),
    ("+ exploration / loss", "^", "#CC79A7", 6.5),
    ("+ reward change", "v", "#009E73", 6.5),
    ("+ geometric term", "D", "#D55E00", 5.5),
    ("Curriculum", "X", "#56B4E9", 7),
]
PANELS = [("comm20", "Community-small", 6000), ("enzymes", "Enzymes", 1000),
          ("planar", "Planar", 1000), ("sbm", "SBM", 600)]   # (dataset, title, epochs of the run fine-tunes start from)


def classify(tag: str):
    tok = tag.split("_")
    has = lambda t: t in tok
    core = [any(re.fullmatch(r"bc\d+", t) for t in tok), any(t.startswith("real") for t in tok),
            has("cos"), has("r4")]
    full = all(core) or has("ft")
    if any(re.fullmatch(r"cur\d+", t) for t in tok):
        return "Curriculum"
    if any(t.startswith("geo") and t != "geo" for t in tok):
        return "+ geometric term"
    if has("spectral") or has("tricomm") or has("constant") or any(re.fullmatch(r"b\d+", t) for t in tok):
        return "+ reward change"
    if any(t.startswith("huber") or t.startswith("eps") for t in tok):
        return "+ exploration / loss"
    if full:
        return "Full recipe"
    return "Partial recipe" if any(core) else "Baseline"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--errorbars", action="store_true",
                    help="draw the standard error over held-out diagrams (NOT over seeds: "
                         "every configuration was trained once)")
    args = ap.parse_args()

    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.8,
                         "mathtext.fontset": "cm", "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, len(PANELS), figsize=(7.2, 3.0), sharey=True,
                             gridspec_kw={"width_ratios": [2.2, 2.2, 1, 1]})
    order = [t[0] for t in TYPES]
    used = set()
    for ax, (ds, title, base_ep) in zip(axes, PANELS):
        pts = []
        for d in sorted(Path(args.runs).glob(f"{ds}_*")):
            if not (d / "samples_test.pkl").exists():
                continue
            tag = d.name[len(ds) + 1:]
            try:
                S = pickle.load(open(d / "samples_test.pkl", "rb"))
                c = np.array([np.mean([bool(k) for _, k in rs]) for rs in S["rollouts"]])
            except Exception as e:
                print(f"skipped {d.name}: {e}")
                continue
            ep = next((int(t[1:]) for t in tag.split("_") if re.fullmatch(r"e\d+", t)), 1000)
            if "ft" in tag.split("_"):
                ep += base_ep
            pts.append((ep, c.mean(), c.std(ddof=1) / np.sqrt(len(c)), classify(tag), d.name))
        if not pts:
            ax.set_title(title, fontsize=9.5)
            continue
        span = max(p[0] for p in pts)
        for ep, m, se, typ, name in pts:
            _, marker, colour, size = TYPES[order.index(typ)]
            same = sorted({p[3] for p in pts if p[0] == ep}, key=order.index)
            dx = (same.index(typ) - (len(same) - 1) / 2) * 0.018 * span      # dodge by type
            ax.errorbar(ep + dx, m, yerr=se if args.errorbars else None, fmt=marker, color=colour, ms=size, capsize=1.8,
                        elinewidth=0.7, markeredgecolor="k", markeredgewidth=0.4, alpha=0.95)
            used.add(typ)
            print(f"{ds:8s} {ep:6d} ep  {m:.3f} +- {se:.3f}  {typ:22s} {name}")
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("Training epochs")
        ax.locator_params(axis="x", nbins=5 if span > 2000 or ds in ("comm20", "enzymes") else 3)
        ax.set_xlim(0, span * 1.08)
        ax.set_ylim(0.0, 1.0)
        ax.grid(color="0.9", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Completion rate (held-out)")
    handles = [plt.Line2D([], [], marker=m, ls="", color=c, ms=s, markeredgecolor="k", markeredgewidth=0.4)
               for n, m, c, s in TYPES if n in used]
    fig.legend(handles, [n for n, *_ in TYPES if n in used], loc="lower center", ncol=4,
               frameon=False, fontsize=8, columnspacing=1.4, handletextpad=0.3)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"completion_vs_epochs.{ext}", dpi=300)
    print("wrote", out / "completion_vs_epochs.pdf", "and .png")


if __name__ == "__main__":
    main()
