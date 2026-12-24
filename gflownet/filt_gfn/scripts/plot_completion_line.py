"""Paper figure: held-out completion across training configurations, one line per dataset.

The first three configurations build on each other (each adds to the one before) and
; the groups after it are changes to the full recipe, with its level carried
across as a dashed line.  One solid line per dataset joins its finished configurations.  Groups and labels are the GROUPS list below.  Points are the mean
completion over held-out diagrams, bars the standard error over diagrams.  A
configuration with no finished run for a dataset is left out of that dataset's line.

    python filt_gfn/scripts/plot_completion_line.py [--runs runs] [--out figures]
"""

import argparse
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

P = "maxlikelihood_seed42"
C6, E6 = "_e6000_w1000", "_e600_w100"          # the full recipes' epoch tags
FULL_C, FULL_E = "_cos_r4_bc1000_real0.5", "_cos_r4_bc300_real0.5"
# groups of (x label, {dataset: [run tags]}); several tags = repeats, averaged
GROUPS = [
    ("cumulative", [
        ("Baseline", {"comm20": ["", "_cpu"], "enzymes": ["", "_cpu"], "planar": [""], "sbm": [""]}),
        ("+ imitation, real replay", {"comm20": ["_bc1000_real0.5"], "enzymes": ["_bc300_real0.5"],
                                      "planar": ["_bc300_real0.5"], "sbm": ["_bc300_real0.5"]}),
        ("+ cosine LR, 4 rollouts\n(full recipe)", {"comm20": [C6 + FULL_C], "enzymes": [FULL_E],
                                                     "planar": [FULL_E], "sbm": [FULL_E]}),
    ]),
    ("exploration / loss", [
        ("$\\epsilon$-explore", {"comm20": [C6 + FULL_C + "_eps0.1"], "enzymes": [E6 + FULL_E + "_eps0.1"]}),
        ("Huber", {"comm20": [C6 + FULL_C + "_huber10"], "enzymes": [E6 + FULL_E + "_huber10"]}),
        ("Huber + $\\epsilon$-explore", {"comm20": [C6 + FULL_C + "_huber10_eps0.1"],
                                          "enzymes": [E6 + FULL_E + "_huber10_eps0.1"]}),
    ]),
    ("reward", [
        ("$\\beta{=}3$ (fine-tune)", {"comm20": ["_e2000_w100_b3_cos_r4_real0.5_ft"],
                                       "enzymes": ["_e300_w100_b3_cos_r4_real0.5_ft"]}),
        ("$\\beta{=}5$ (fine-tune)", {"comm20": ["_e2000_w100_b5_cos_r4_real0.5_ft"],
                                       "enzymes": ["_e300_w100_b5_cos_r4_real0.5_ft"]}),
        ("spectral reward", {"comm20": [C6 + "_spectral_b10" + FULL_C]}),
        ("triangle + community\nreward (fine-tune)", {"comm20": ["_e2000_w100_tricomm_b3_cos_r4_real0.5_ft"],
                                                      "enzymes": ["_e300_w100_tricomm_b3_cos_r4_real0.5_ft"]}),
    ]),
    ("geometric term", [
        ("every rollout", {"comm20": [C6 + FULL_C + "_geo500"], "enzymes": [E6 + FULL_E + "_geo500"]}),
        ("completed only", {"comm20": [C6 + FULL_C + "_geo500done"], "enzymes": [E6 + FULL_E + "_geo500done"]}),
        ("completed only,\nbinary reward", {"comm20": [C6 + "_constant" + FULL_C + "_huber10_geo500done"],
                                            "enzymes": [E6 + "_constant" + FULL_E + "_geo500done"]}),
        ("every rollout,\n$\\beta{=}3$ (fine-tune)", {"enzymes": ["_e300_w100_b3_cos_r4_real0.5_geo500_ft"]}),
    ]),
    ("other", [
        ("pair features,\n$\\beta{=}3$ (fine-tune)", {"comm20": ["_e2000_w100_b3_cos_r4_real0.5_pf_ft"],
                                                        "enzymes": ["_e300_w100_b3_cos_r4_real0.5_pf_ft"]}),
        ("real-prefix\ncurriculum", {"comm20": ["_e1000_w0_cos_r4_cur11"], "enzymes": ["_e600_w0_cos_r4_cur4"]}),
    ]),
]
CONFIGS = [c for _, g in GROUPS for c in g]
N_CUMULATIVE = len(GROUPS[0][1])
STYLE = {"comm20": dict(color="#0072B2", marker="o", label="Community-small"),
         "enzymes": dict(color="#D55E00", marker="s", label="Enzymes"),
         "planar": dict(color="#009E73", marker="D", label="Planar"),
         "sbm": dict(color="#CC79A7", marker="^", label="SBM")}


def per_diagram(pkl: Path) -> np.ndarray:
    S = pickle.load(open(pkl, "rb"))
    return np.array([np.mean([bool(c) for _, c in rs]) for rs in S["rollouts"]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--errorbars", action="store_true",
                    help="draw the standard error over held-out diagrams (NOT over seeds: "
                         "every configuration but the baseline was trained once)")
    args = ap.parse_args()
    runs = Path(args.runs)

    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.linewidth": 0.8,
                         "mathtext.fontset": "cm", "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(CONFIGS))
    for ds, st in STYLE.items():
        mean, err = np.full(len(CONFIGS), np.nan), np.full(len(CONFIGS), np.nan)
        for i, (_, tags) in enumerate(CONFIGS):
            c = [per_diagram(runs / f"{ds}_{P}{t}" / "samples_test.pkl") for t in tags.get(ds, [])
                 if (runs / f"{ds}_{P}{t}" / "samples_test.pkl").exists()]
            if c:
                c = np.mean(c, 0)                    # repeats: average per diagram first
                mean[i], err[i] = c.mean(), c.std(ddof=1) / np.sqrt(len(c))
                print(f"{ds:8s} {CONFIGS[i][0]!r:48s} {mean[i]:.3f} +- {err[i]:.3f}")
        ok = ~np.isnan(mean)
        # one solid line through every finished configuration of the dataset
        ax.plot(x[ok], mean[ok], "-", color=st["color"], lw=1.5, zorder=3)
        full = mean[N_CUMULATIVE - 1]
        ax.errorbar(x[ok], mean[ok], yerr=err[ok] if args.errorbars else None, fmt=st["marker"], color=st["color"], ms=5,
                    capsize=2.5, elinewidth=0.9, markeredgecolor="white", markeredgewidth=0.6,
                    label=st["label"], zorder=4)
        # the full recipe's level, carried across the single-change variants
        if ok.sum() > 1:
            ax.plot([N_CUMULATIVE - 1, len(CONFIGS) - 0.5], [full, full], "--", color=st["color"],
                    lw=0.8, alpha=0.45, zorder=1)

    edge = 0
    for gi, (name, members) in enumerate(GROUPS):
        if gi:
            ax.axvline(edge - 0.5, color="0.6", lw=0.8 if gi == 1 else 0.5)
        ax.text(edge + (len(members) - 1) / 2, 1.005, name, ha="center", va="bottom",
                fontsize=8, color="0.3")
        edge += len(members)
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in CONFIGS], fontsize=7, rotation=38, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.5, len(CONFIGS) - 0.5)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Completion rate (held-out)")
    ax.grid(axis="y", color="0.9", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=8, ncol=2, columnspacing=1.0)
    fig.tight_layout()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"completion_by_config.{ext}", dpi=300)
    print("wrote", out / "completion_by_config.pdf", "and .png")


if __name__ == "__main__":
    main()
