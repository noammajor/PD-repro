"""Results and method figures for pd_construct.

    python -m pd_construct.figures [--runs runs] [--out figures/pd_construct]

Every number in the results figures is read from the runs' sample_metrics_test*.json files or from
pd_construct/results/*.json (measured values with their provenance), never typed here; the only
constants are the GFN baselines, with their source. Figures:
    method.png               the pipeline: switching noise, conditioned denoiser, reverse chain with
                             count projection, constructive ending (masks, backtracking, property filter)
    compliance_overview.png  per-attempt exact compliance per dataset: GFN vs pd_construct configurations
    backtracking.png         compliance vs backtracks B, per dataset and training budget
    comm20_clean_vs_twin.png comm20: compliance on the 11 twin-free PDs vs the 9 leaked ones, per method
    realism_comm20.png       modularity / triangles of the compliant graphs on the clean PDs vs the data
    soft_bottleneck.png      soft version, free ending: bottleneck distance histogram per dataset
    training_curves.png      CE and the auxiliary loss over epochs, from the training logs
    gamma_sweep.png          TAGG's PDM-loss weight: what the weight costs in the papers'
                             metrics, and the exact-compliance it buys, against pd_construct and the GFN
"""
from __future__ import annotations

import argparse
import glob
import json
import pathlib
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import networkx as nx
import numpy as np

SURFACE, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
C_GFN, C_HARD, C_SOFT, C_CAP, C_REAL = "#4a3aa7", "#2a78d6", "#eb6834", "#1baf7a", "#8a8a8a"
# comm20 / enzymes / planar: figures/slides/slides_brief.md (slide 1). tree / lobster: the completion of
# the finished cos_r4_bc300_real0.5 runs, whose completed samples are 328/328 and 189/189 compliant
# (runs/{tree,lobster}_maxlikelihood_seed42_cos_r4_bc300_real0.5 sampling logs).
GFN_BASELINE = {"comm20": 0.85, "enzymes": 0.76, "planar": 0.065, "tree": 0.82, "lobster": 0.945}
DS_TITLE = {"comm20": "Community-small", "enzymes": "Enzymes", "planar": "Planar",
            "tree": "Tree", "lobster": "Lobster", "sbm": "SBM", "grid": "Grid"}
HERE = pathlib.Path(__file__).resolve().parent


def load_metrics(runs_dir):
    """{(dataset, version, epochs, cap): {tag: metrics}} from every sample_metrics_test*.json."""
    out = {}
    for f in sorted(glob.glob(str(pathlib.Path(runs_dir) / "pdc_*" / "sample_metrics_test*.json"))):
        if "smoke" in f:
            continue
        run = pathlib.Path(f).parent.name[4:]
        m = re.match(r"(\w+?)_(hard|soft)(?:_e(\d+))?(_cap)?$", run)
        if not m:
            continue
        key = (m.group(1), m.group(2), int(m.group(3) or 1000), bool(m.group(4)))
        tag = pathlib.Path(f).name.replace("sample_metrics_test", "").replace(".json", "")
        out.setdefault(key, {})[tag] = json.load(open(f))
    return out


def _style(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, fontsize=10, loc="left", color=INK)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8)


def fig_compliance_overview(M, out):
    """Best available configuration per dataset, next to the GFN baseline."""
    datasets = ["comm20", "enzymes", "planar"]
    confs = [("hard, 1k epochs, B=0", "hard", 1000, False, ""), ("hard, 1k, B=10", "hard", 1000, False, "_bt10"),
             ("hard, long budget, B=0", "hard", "max", False, ""), ("hard, long budget, B=10", "hard", "max", False, "_bt10"),
             ("soft, long budget, free ending", "soft", "max", False, ""),
             ("soft, long budget, constructive B=10", "soft", "max", False, "_bt10_constructive")]
    colors = [C_HARD, C_HARD, C_HARD, C_HARD, C_SOFT, C_SOFT]
    alphas = [0.45, 0.7, 0.85, 1.0, 0.7, 1.0]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), facecolor=SURFACE, sharey=True)
    for ax, ds in zip(axes, datasets):
        budgets = sorted({k[2] for k in M if k[0] == ds and not k[3]})
        vals, labels, cols, als = [GFN_BASELINE[ds]], ["GFN (baseline)"], [C_GFN], [1.0]
        for name, ver, ep, cap, tag in confs:
            e = max(budgets) if ep == "max" else ep
            if ep == "max" and e == 1000:
                continue
            m = M.get((ds, ver, e, cap), {}).get(tag)
            if m is None:
                continue
            vals.append(m["compliance"]); labels.append(name.replace("long budget", f"{e // 1000}k epochs")); cols.append(colors[confs.index((name, ver, ep, cap, tag))]); als.append(alphas[confs.index((name, ver, ep, cap, tag))])
        x = np.arange(len(vals))
        bars = ax.bar(x, [100 * v for v in vals], color=cols, alpha=0.95, width=0.72)
        for b, a in zip(bars, als):
            b.set_alpha(a)
        for xi, v in zip(x, vals):
            ax.text(xi, 100 * v + 1.2, f"{100 * v:.1f}", ha="center", fontsize=7.5, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7)
        _style(ax, f"{DS_TITLE[ds]}: per-attempt exact compliance (%)")
        ax.set_ylim(0, 100)
    fig.text(0.01, 0.01, "10 samples per held-out PD; a sample counts only if its degree-filtration diagram equals the target's exactly. "
             "comm20 numbers include the 9 leaked PDs (see comm20_clean_vs_twin.png).", fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / "compliance_overview.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_backtracking(M, out):
    fig, ax = plt.subplots(figsize=(6.4, 3.8), facecolor=SURFACE)
    styles = {"comm20": C_HARD, "enzymes": C_SOFT, "planar": C_CAP}
    for (ds, ver, ep, cap), tags in sorted(M.items()):
        if ver != "hard" or cap:
            continue
        pts = []
        for tag, m in tags.items():
            if m.get("property") or m.get("final", "auto") != "auto" or "_T" in tag:
                continue
            pts.append((m.get("backtrack", 0), 100 * m["compliance"]))
        if len(pts) < 2:
            continue
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=5, lw=1.8, color=styles[ds],
                ls="-" if ep > 1000 else "--", label=f"{DS_TITLE[ds]}, {ep // 1000}k epochs")
    ax.set_xlabel("backtracks per attempt (B)", fontsize=9)
    ax.set_ylabel("exact compliance (%)", fontsize=9)
    _style(ax, "Backtracking in the constructive final step (hard version, no property filter)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "backtracking.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_comm20_clean(out):
    R = json.load(open(HERE / "results" / "comm20_clean_split.json"))
    rows = R["rows"]
    fig, ax = plt.subplots(figsize=(8.5, 4.6), facecolor=SURFACE)
    y = np.arange(len(rows))
    ax.barh(y + 0.2, [100 * r["twin"] for r in rows], height=0.38, color=C_REAL, label="9 PDs with an isomorphic training graph")
    ax.barh(y - 0.2, [100 * r["clean"] for r in rows], height=0.38,
            color=[C_GFN if r["method"].startswith("GFN") else (C_SOFT if "soft" in r["method"] else C_HARD) for r in rows],
            label="11 twin-free PDs")
    for yi, r in zip(y, rows):
        ax.text(100 * r["clean"] + 1, yi - 0.2, f"{100 * r['clean']:.1f}", va="center", fontsize=7.5, color=INK)
        ax.text(100 * r["twin"] + 1, yi + 0.2, f"{100 * r['twin']:.1f}" + (f"  ({r['copies']} copies)" if r["copies"] else ""), va="center", fontsize=7, color=MUTED)
    ax.set_yticks(y)
    ax.set_yticklabels([r["method"] for r in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 115)
    ax.set_xlabel("exact compliance (%)", fontsize=9)
    _style(ax, "comm20: 9 of 20 test graphs have an isomorphic training graph")
    ax.grid(axis="x", color=GRID, lw=0.6); ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    fig.tight_layout()
    fig.savefig(out / "comm20_clean_vs_twin.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_realism(out):
    R = json.load(open(HERE / "results" / "comm20_clean_split.json"))
    rows = [r for r in R["rows"] if r["mod"] is not None]
    real = R["real_test_graphs"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), facecolor=SURFACE)
    for ax, key, title in zip(axes, ("mod", "tri"), ("Modularity of the compliant graphs", "Triangles per compliant graph")):
        y = np.arange(len(rows))
        ax.barh(y, [r[key] for r in rows], color=[C_GFN if r["method"].startswith("GFN") else (C_SOFT if "soft" in r["method"] else C_HARD) for r in rows], height=0.6)
        rv = real["modularity" if key == "mod" else "triangles"]
        ax.axvline(rv, color=INK, lw=1.2, ls=(0, (3, 2)), label="real test graphs")
        ax.set_yticks(y); ax.set_yticklabels([r["method"] for r in rows], fontsize=8); ax.invert_yaxis()
        _style(ax, title)
        ax.set_xlim(0, rv * 1.15)
        ax.grid(axis="x", color=GRID, lw=0.6); ax.grid(axis="y", visible=False)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("comm20, twin-free PDs: realism of the exactly compliant samples", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "realism_comm20.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_soft_bottleneck(M, out):
    series = [(k, t, m) for k, tags in M.items() for t, m in tags.items()
              if k[1] == "soft" and not k[3] and m.get("final", "auto") == "auto" and m.get("bottleneck_hist")]
    if not series:
        return
    fig, axes = plt.subplots(1, len(series), figsize=(3.4 * len(series), 3.6), facecolor=SURFACE, squeeze=False)
    for ax, (k, t, m) in zip(axes[0], sorted(series)):
        h = m["bottleneck_hist"]
        keys = sorted(h, key=lambda s: (s == "inf", float(s) if s != "inf" else 0))
        ax.bar(range(len(keys)), [h[x] for x in keys], color=C_SOFT)
        ax.set_xticks(range(len(keys))); ax.set_xticklabels([("0 (exact)" if x == "0" else ("∞" if x == "inf" else x)) for x in keys], fontsize=8)
        _style(ax, f"{DS_TITLE[k[0]]}, soft {k[2] // 1000}k")
        ax.set_ylabel("samples", fontsize=8); ax.set_xlabel("bottleneck distance to the target PD", fontsize=8)
    fig.suptitle("Soft version, free ending: how far the returned graph z₀ is from the target diagram", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "soft_bottleneck.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)





def fig_gamma_metrics(out):
    """One panel per metric of TAGG's Table 1, against its PDM weight gamma: the degree,
    clustering and orbit MMDs to the test split, the V.U.N. fraction, and the exact PD
    compliance we measure on the same samples. Values are TAGG's own (metrics_cond.txt);
    gamma = 0 is the stock-TAGG control, drawn at the left edge of the log axis."""
    f = HERE / "results" / "paper_metrics" / "tagg_sweep.json"
    if not f.exists():
        return
    rows = [r for r in json.load(open(f)) if r.get("cond_degree") is not None]
    if not rows:
        return
    # (key, title, lower_is_better)
    panels = [("cond_degree", "Degree MMD", True), ("cond_clustering", "Clustering MMD", True),
              ("cond_orbit", "Orbit MMD", True), ("cond_frac_unic_non_iso_valid", "V.U.N.", False),
              ("cond_compliance", "exact PD compliance", False)]
    datasets = sorted({r["dataset"] for r in rows})
    fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.3), facecolor=SURFACE)
    for ax, (key, title, lower) in zip(axes, panels):
        for i, ds in enumerate(datasets):
            rs = sorted([r for r in rows if r["dataset"] == ds and r.get(key) is not None],
                        key=lambda r: r["gamma"])
            if len(rs) < 2:
                continue
            x = [max(r["gamma"], 2e-5) for r in rs]            # gamma = 0 at the left edge
            ax.plot(x, [r[key] for r in rs], "-o", ms=3.5, lw=1.4,
                    color=plt.cm.tab10(i), label=DS_TITLE.get(ds, ds))
        ax.set_xscale("log")
        arrow, word = ("\u2193", "lower is better") if lower else ("\u2191", "higher is better")
        _style(ax, f"{title} {arrow}")
        ax.set_xlabel(f"PDM weight $\\gamma$   ({word})", fontsize=8)
        ax.grid(color=GRID, lw=0.6)
        if key.endswith("degree"):
            ax.legend(frameon=False, fontsize=7.5)
    axes[-1].set_ylim(-0.01, max(0.05, max(r.get("cond_compliance") or 0 for r in rows) * 1.2))
    fig.suptitle("TAGG across its PDM weight: the papers' metrics degrade, compliance stays at zero "
                 "(leftmost point = $\\gamma$ 0, stock TAGG)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.90))
    fig.savefig(out / "gamma_metrics.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)



DS_COLOR = {"comm20": "#2a78d6", "enzymes": "#1baf7a", "planar": "#eb6834",
            "tree": "#8a63d2", "lobster": "#d4a017", "sbm": "#4a3aa7", "grid": "#6b6a66"}


def _ours_wrong_edges(version: str = "soft"):
    """Wrong edges per sample for our best `version` run per dataset, chosen by *compliance*.

    Selecting by wrong edges instead would pick the free-ending soft runs (enzymes 0.24 wrong
    edges at 0.9 % compliance) or the capacity-projector runs, which score exactly 0 by
    construction -- deg <= f with the edge count preserved forces deg = f -- while their
    merge/cycle structure is still wrong. Degree error is not a proxy for compliance.
    """
    import glob
    from .evaluate import load_samples, unpack_sample
    from . import pd_utils
    best = {}
    for f in sorted(glob.glob(str(HERE / "results" / "runs" / "pdc_*" / "samples_test*.pkl"))):
        if "smoke" in f:
            continue
        run = pathlib.Path(f).parent.name[4:]
        ds = run.split("_")[0]
        # the capacity projector forces deg = f, so it scores 0 here by construction: not a
        # meaningful reference for this metric
        if f"_{version}" not in f"_{run}" or "_cap" in run:
            continue
        try:
            S = load_samples(f)
        except Exception:
            continue
        vals, comp = [], []
        for t, rs, pd_t in zip(S["targets"], S["rollouts"], S["target_pds"]):
            fdeg = np.sort(np.asarray(t).sum(1))
            for a, done in map(unpack_sample, rs):
                g = np.sort(np.asarray(a).sum(1))
                if len(g) != len(fdeg):
                    continue
                vals.append(0.5 * float(np.abs(g - fdeg).sum()))
                comp.append(bool(done) and pd_utils.is_compliant(a, *pd_t))
        if not vals:
            continue
        c, w = float(np.mean(comp)), float(np.mean(vals))
        # highest compliance; ties (e.g. planar, where every soft run is 0 %) broken by wrong edges
        if ds not in best or (c, -w) > (best[ds][2], -best[ds][0]):
            tag = pathlib.Path(f).name.replace("samples_test", "").replace(".pkl", "") or "B=0"
            best[ds] = (float(np.mean(vals)), f"{run}{tag}", c)
    return best


def fig_wrong_edges(out):
    """Distance from the target diagram measured in edges, against TAGG's PDM weight:
    1/2 sum_i |deg_gen(i) - f(i)| on sorted degree sequences, which is 0 exactly when the
    diagram's births match and otherwise counts misplaced edge endpoints. Our best
    configuration per dataset is drawn as a reference line."""
    fw = HERE / "results" / "paper_metrics" / "tagg_wrong_edges.json"
    if not fw.exists():
        return
    we = json.load(open(fw))
    datasets = [d for d in ("comm20", "tree", "lobster", "planar", "enzymes")
                if len([r for r in we if r["dataset"] == d]) > 1]
    ours = _ours_wrong_edges()
    fig, ax = plt.subplots(figsize=(7.2, 4.6), facecolor=SURFACE)
    ends = []
    for ds in datasets:
        rs = sorted([r for r in we if r["dataset"] == ds], key=lambda r: r["gamma"])
        x = [max(r["gamma"], 1.5e-5) for r in rs]
        y = [r["wrong_edges"] for r in rs]
        c = DS_COLOR.get(ds, MUTED)
        ax.plot(x, y, "-o", ms=4.5, lw=1.9, color=c, clip_on=False, zorder=3)
        ends.append([y[-1], x[-1], DS_TITLE.get(ds, ds), c])
    ends.sort(key=lambda e: e[0])
    for i in range(1, len(ends)):
        if ends[i][0] < ends[i - 1][0] * 1.4:
            ends[i][0] = ends[i - 1][0] * 1.4
    for y_lab, x_end, name, c in ends:
        ax.annotate(name, (x_end, y_lab), textcoords="offset points", xytext=(9, 0), va="center",
                    fontsize=9, color=c, fontweight="bold", annotation_clip=False)
    # two reference lines can nearly coincide (enzymes 2.36, planar 2.44): separate the labels
    # vertically, one above its line and the next below, all anchored at the left edge
    items = sorted(ours.items(), key=lambda kv: -kv[1][0])
    for i, (ds, (v, _run, comp)) in enumerate(items):
        if ds not in DS_COLOR:
            continue
        c = DS_COLOR[ds]
        ax.axhline(v, color=c, lw=1.2, ls=(0, (4, 3)), zorder=2)
        close = i > 0 and v > items[i - 1][1][0] * 0.75
        ax.annotate(f"soft, {DS_TITLE.get(ds, ds)}: {v:.2f}  ({100*comp:.0f}% compliant)",
                    (1.5e-5, v), textcoords="offset points", xytext=(2, -13 if close else 6),
                    fontsize=8, color=c, annotation_clip=False,
                    bbox=dict(boxstyle="round,pad=0.12", fc=SURFACE, ec="none", alpha=0.9))

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(1.1e-5, 45); ax.set_ylim(0.15, 1100)
    ax.set_xticks([1.5e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10])
    ax.set_xticklabels(["0", "$10^{-4}$", "$10^{-3}$", "$10^{-2}$", "$10^{-1}$", "1", "10"], fontsize=9)
    ax.set_xlabel("TAGG's PDM-loss weight  $\\gamma$   ($\\gamma=0$ is stock TAGG)", fontsize=9.5)
    ax.set_ylabel("wrong edges per graph   (lower is better)", fontsize=9.5)
    _style(ax, "Distance to the conditioning diagram, in edges")
    ax.text(0.99, 0.97, "dashed: Switch-ConStruct + bottleneck loss (soft)", transform=ax.transAxes,
            ha="right", va="top", fontsize=8, color=MUTED, style="italic")
    ax.grid(axis="y", color=GRID, lw=0.6)
    fig.tight_layout()
    fig.savefig(out / "wrong_edges.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_training_curves(out):
    """CE and the auxiliary term (legal-move / bottleneck surrogate) against epoch, per run,
    parsed from the training logs. K_max is the largest distance a *matched* pair can
    contribute to the surrogate, so anything above it is the gradient-free count penalty."""
    import collections
    LOG = HERE / "results" / "slurm_logs"
    if not LOG.exists():
        return
    pat = re.compile(r"^epoch\s+(\d+): (.*?) \| ([\d.]+)s$")
    runs = collections.defaultdict(dict)
    for f in sorted(LOG.glob("pdc-*.out")):
        txt = f.read_text(errors="ignore")
        m = re.search(r"runs/(pdc_[\w.]+)", txt)
        if not m or "smoke" in m.group(1):
            continue
        for line in txt.splitlines():
            g = pat.match(line)
            if not g:
                continue
            parts = g.group(2).split()
            d = {}
            for i in range(0, len(parts) - 1, 2):
                try:
                    d[parts[i]] = float(parts[i + 1])
                except ValueError:
                    pass
            runs[m.group(1)][int(g.group(1))] = d
    runs = {k: v for k, v in runs.items() if len(v) > 2000}
    if not runs:
        return
    def smooth(x, w=200):
        return np.convolve(x, np.ones(w) / w, mode="valid") if len(x) > w else x
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9), facecolor=SURFACE)
    kmax = {"comm20": 9, "enzymes": 9, "planar": 12}
    for i, (ax, key, title) in enumerate(zip(axes, ("ce", "legal_move", "bottleneck"),
            ("Cross-entropy on the clean graph", "Legal-move loss (hard)", "Bottleneck surrogate (soft)"))):
        for j, (run, d) in enumerate(sorted(runs.items())):
            ep = sorted(d)
            if key not in d[ep[-1]]:
                continue
            y = smooth(np.array([d[e].get(key, np.nan) for e in ep]))
            ax.plot(ep[:len(y)], y, lw=1.4, color=plt.cm.tab10(j % 10), label=run[4:])
        ax.set_xscale("log")
        if key == "bottleneck":
            for ds, k in kmax.items():
                ax.axhline(k, color=MUTED, lw=0.8, ls=(0, (3, 2)))
            ax.set_yscale("log")
            ax.text(1.05, k, "  K_max: above this line the value is\n  the gradient-free count penalty",
                    transform=ax.get_yaxis_transform(), fontsize=7, color=MUTED, va="center")
        _style(ax, title)
        ax.set_xlabel("epoch", fontsize=8)
        ax.grid(color=GRID, lw=0.6)
        ax.legend(frameon=False, fontsize=6.5, ncol=1)
    fig.suptitle("Training curves (200-epoch moving average) from the Slurm logs", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out / "training_curves.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)

def _ours_gamma(runs_dir, dataset="comm20", epochs=100000, tag="_bt10_constructive"):
    """[(gamma, metrics)] for our own bottleneck weight. load_metrics() cannot carry these: its key
    regex stops after the optional _cap, so pdc_<ds>_soft_e<N>_g<gamma> never matches it."""
    rows = []
    base = pathlib.Path(runs_dir)
    for d in sorted(base.glob(f"pdc_{dataset}_soft_e{epochs}*")):
        m = re.fullmatch(rf"pdc_{dataset}_soft_e{epochs}(?:_g([0-9.]+))?", d.name)
        if not m:
            continue                                   # _cap and other variants are not gamma cells
        f = d / f"sample_metrics_test{tag}.json"
        if not f.exists():
            continue
        rows.append((float(m.group(1)) if m.group(1) else 1.0, json.load(open(f))))
    return sorted(rows)


def _gamma_mmd(dataset="comm20", epochs=100000, sset="compliant samples"):
    """{gamma: avg MMD} from the paper_metrics run, so the gamma figure can show whether the extra
    diversity at high gamma is realistic or merely off-distribution."""
    f = HERE / "results" / "paper_metrics" / "paper_metrics.json"
    if not f.exists():
        return {}
    out = {}
    for r in json.loads(f.read_text()):
        m = re.fullmatch(rf"pdc_{dataset}_soft_e{epochs}(?:_g([0-9.]+))?", r.get("run", ""))
        if not m or r.get("set") != sset or r.get("degree") is None:
            continue
        vals = [r[k] for k in ("degree", "clustering", "orbit") if r.get(k) is not None]
        out[float(m.group(1)) if m.group(1) else 1.0] = float(np.mean(vals))
    return out


def _gamma_vun(dataset="comm20"):
    """{gamma: V.U.N.} from gamma_sweep_vun.json (TAGG's own unique/novel/valid function)."""
    f = HERE / "results" / "paper_metrics" / "gamma_sweep_vun.json"
    if not f.exists():
        return {}
    return {r["gamma"]: r["vun"] for r in json.loads(f.read_text())
            if r.get("dataset") == dataset and r.get("vun") is not None}


def fig_gamma_ours(out, runs_dir="runs", dataset="comm20", epochs=100000):
    """Our bottleneck weight gamma trades exact compliance against diversity -- but the MMD panel
    is what says whether that diversity is realistic. Fractions share one scale; MMD is a different
    unit and so gets its own panel, never a second y-axis on the first."""
    rows = _ours_gamma(runs_dir, dataset, epochs)
    if len(rows) < 2:
        print(f"[figures] gamma_ours: only {len(rows)} gamma cell(s) for {dataset} -- skipped")
        return
    g = [r[0] for r in rows]
    comp = [r[1]["compliance"] for r in rows]
    dist = [r[1].get("distinct_within_target", float("nan")) for r in rows]
    n = [r[1].get("n_targets", 0) * 10 for r in rows]
    copies = [r[1].get("copies_of_target", 0) / max(1, nn) for r, nn in zip(rows, n)]
    x = np.arange(len(g))

    mmd_c, mmd_m = _gamma_mmd(dataset, epochs, "compliant samples"), \
                   _gamma_mmd(dataset, epochs, "all samples, one per target")
    fig, (ax, axq, ax2) = plt.subplots(1, 3, figsize=(13.2, 3.5), facecolor=SURFACE)
    vun_by_g = _gamma_vun(dataset)
    vun = [vun_by_g.get(gi) for gi in g]
    series = [(comp, "exactly compliant", C_HARD), (dist, "distinct within target", C_SOFT),
              (copies, "copies of the target", C_REAL)]
    if any(v is not None for v in vun):
        series.append((vun, "V.U.N. (unique + novel)", C_GFN))
    for ys, name, col in series:
        pts = [(xi, yi) for xi, yi in zip(x, ys) if yi is not None]
        px, py = zip(*pts)
        ax.plot(px, py, lw=2.0, marker="o", ms=7, color=col, clip_on=False, zorder=3)
        ax.annotate(name, (px[-1], py[-1]), xytext=(6, 0), textcoords="offset points",
                    color=col, fontsize=8, va="center")
    ax.set_xticks(x); ax.set_xticklabels([f"{v:g}" for v in g])
    ax.set_xlim(-0.2, len(g) - 1 + 0.15)
    ax.set_ylim(0, 1)
    ax.set_xlabel("bottleneck weight $\\gamma$ (0 = cross-entropy only)")
    ax.set_ylabel("fraction of samples")
    _style(ax, f"{DS_TITLE.get(dataset, dataset)}: $\\gamma$ trades compliance for diversity")

    # quality: average of degree/clustering/orbit MMD to the test split, lower is better
    for src, name, col, dash in ((mmd_c, "compliant samples", C_HARD, None),
                                 (mmd_m, "one sample per target", C_SOFT, (4, 2))):
        pts = [(xi, src[gi]) for xi, gi in zip(x, g) if gi in src]
        if not pts:
            continue
        px, py = zip(*pts)
        axq.plot(px, py, lw=2.0, marker="o", ms=7, color=col, clip_on=False, zorder=3,
                 dashes=dash if dash else (None, None))
        axq.annotate(name, (px[-1], py[-1]), xytext=(6, 0), textcoords="offset points",
                     color=col, fontsize=8, va="center")
    axq.set_xticks(x); axq.set_xticklabels([f"{v:g}" for v in g])
    axq.set_xlim(-0.2, len(g) - 1 + 0.15)
    axq.set_ylim(bottom=0)
    axq.margins(x=0.30)
    axq.set_xlabel("bottleneck weight $\\gamma$")
    axq.set_ylabel("avg MMD to test (lower is better)")
    _style(axq, "but high $\\gamma$ costs realism")

    # the Pareto view: the quantity we want on both axes, so up-and-right is better
    ramp = plt.get_cmap("Blues")(np.linspace(0.35, 0.95, len(g)))
    ax2.plot(comp, dist, lw=1.2, color=GRID, zorder=1)
    for xi, yi, gi, c in zip(comp, dist, g, ramp):
        ax2.plot([xi], [yi], marker="o", ms=9, color=c, mec=SURFACE, mew=1.5, zorder=3, clip_on=False)
        ax2.annotate(f"$\\gamma$={gi:g}", (xi, yi), xytext=(0, 9), textcoords="offset points",
                     ha="center", fontsize=8, color=INK)
    ax2.set_xlabel("exactly compliant (higher is better)")
    ax2.set_ylabel("distinct within target (higher is better)")
    _style(ax2, "Pareto front over $\\gamma$ (up and right is better)")
    ax2.grid(color=GRID, lw=0.6)
    ax2.margins(x=0.14, y=0.22)        # headroom: the point labels sit above the markers

    fig.tight_layout()
    fig.savefig(out / f"gamma_ours_{dataset}.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_gamma_sweep(M, out):
    """Left: TAGG's own metrics against its PDM weight gamma (what the weight costs).
    Right: the exact PD compliance it buys, against pd_construct's best run and the GFN."""
    f = HERE / "results" / "paper_metrics" / "tagg_sweep.json"
    if not f.exists():
        return
    rows = [r for r in json.load(open(f)) if r.get("cond_compliance") is not None]
    if not rows:
        return
    datasets = sorted({r["dataset"] for r in rows})
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor=SURFACE,
                             gridspec_kw={"width_ratios": [1.25, 1]})

    ax = axes[0]                                        # gamma vs degree MMD, one line per dataset
    for i, ds in enumerate(datasets):
        rs = sorted([r for r in rows if r["dataset"] == ds and r.get("cond_degree") is not None],
                    key=lambda r: r["gamma"])
        if len(rs) < 2:
            continue
        x = [max(r["gamma"], 2e-5) for r in rs]         # gamma = 0 drawn at the left edge of the log axis
        ax.plot(x, [r["cond_degree"] for r in rs], "-o", ms=4, lw=1.6,
                color=plt.cm.tab10(i), label=DS_TITLE.get(ds, ds))
    ax.set_xscale("log")
    ax.set_xlabel("TAGG PDM-loss weight γ   (leftmost point = 0, the stock-TAGG control)", fontsize=8)
    ax.set_ylabel("degree MMD to the test split ↓", fontsize=8)
    _style(ax, "What the PD loss costs: realism degrades with γ")
    ax.grid(color=GRID, lw=0.6)
    ax.legend(frameon=False, fontsize=8, ncol=2)

    ax = axes[1]                                        # compliance actually bought
    groups, series = [], {"TAGG (best γ)": [], "pd_construct": [], "GFN": []}
    notes = []
    for ds in datasets:
        best = max((r for r in rows if r["dataset"] == ds), key=lambda r: r["cond_compliance"])
        groups.append(DS_TITLE.get(ds, ds))
        notes.append(f"γ={best['gamma']:g}")
        series["TAGG (best γ)"].append(100 * best["cond_compliance"])
        ours = [max(t.values(), key=lambda m: m.get("compliance", 0))["compliance"]
                for k, t in M.items() if k[0] == ds and k[1] == "hard"]
        series["pd_construct"].append(100 * max(ours) if ours else np.nan)
        series["GFN"].append(100 * GFN_BASELINE[ds] if ds in GFN_BASELINE else np.nan)
    y = np.arange(len(groups))
    h = 0.26
    for off, (name, col) in zip((h, 0.0, -h), (("TAGG (best γ)", C_REAL), ("pd_construct", C_HARD), ("GFN", C_GFN))):
        v = np.array(series[name], dtype=float)
        ax.barh(y + off, np.nan_to_num(v), color=col, height=h * 0.92, label=name)
        for yi, val in zip(y + off, v):
            if not np.isnan(val):
                ax.text(val + 1.5, yi, f"{val:.1f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{g}\n(TAGG {n})" for g, n in zip(groups, notes)], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("exact PD compliance (%)", fontsize=8)
    _style(ax, "What it buys: exact PD compliance")
    ax.grid(axis="x", color=GRID, lw=0.6); ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    fig.suptitle("TAGG's PD loss across γ, conditional arm, vs the constrained methods",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out / "gamma_sweep.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)

def _mini_graph(ax, G, pos, title, edge_color="#8a8a8a", highlight=None):
    nx.draw_networkx_edges(G, pos, ax=ax, width=1.0, edge_color=edge_color, alpha=0.9)
    if highlight:
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=highlight, width=2.2, edge_color=C_SOFT)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=55, node_color="#2a78d6", linewidths=0.4, edgecolors="#333")
    ax.set_title(title, fontsize=8, color=INK)
    ax.set_axis_off(); ax.margins(0.15)


def fig_method(out):
    """The pipeline, with a toy 8-node graph carried through it."""
    rng = np.random.default_rng(3)
    G = nx.gnm_random_graph(8, 12, seed=3)
    pos = nx.spring_layout(G, seed=1)
    fig = plt.figure(figsize=(13, 6.2), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 6, height_ratios=[1.0, 1.15], top=0.88, bottom=0.04, left=0.02, right=0.98)
    # row 1: forward switching
    Gt = G.copy(); e_old = list(Gt.edges()); rng.shuffle(e_old)
    moved = e_old[:4]; Gt.remove_edges_from(moved)
    absent = [e for e in nx.non_edges(G)]; rng.shuffle(absent); added = absent[:4]; Gt.add_edges_from(added)
    GT = nx.gnm_random_graph(8, 12, seed=11)
    for col, (H, title, hl) in enumerate([(G, "clean graph G (m edges)", None), (Gt, "z_t: 4 edges MOVED (not deleted)", added), (GT, "z_T: uniform graph with m edges", None)]):
        ax = fig.add_subplot(gs[0, 2 * col:2 * col + 2]); _mini_graph(ax, H, pos, title, highlight=hl)
    fig.text(0.5, 0.955, "Forward process: edge switching. Each edge fires with probability β_t (ConStruct's schedule); a fired edge is removed and a random absent pair inserted.",
             ha="center", fontsize=9, color=INK)
    fig.text(0.5, 0.925, "The edge count never changes; the limit distribution is a uniform random graph with m edges.", ha="center", fontsize=9, color=INK)
    # row 2: boxes
    ax = fig.add_subplot(gs[1, :]); ax.set_axis_off(); ax.set_xlim(0, 13.9); ax.set_ylim(0, 3)
    boxes = [(0.2, "target diagram D\n(degree filtration)\n→ n, m, target degrees f(v),\nstages, per-stage quotas", C_CAP),
             (2.9, "denoiser: ConStruct's graph\ntransformer + structural features\n+ PD conditioning (f(v), residuals\nper stage, stage(u,v)) → p̂(edge)", C_HARD),
             (5.9, "reverse chain, T steps\nper-pair posterior (ᾱ′_t)\n+ count projection to m edges\n[capacity projector: deg ≤ f]", C_HARD),
             (8.7, "constructive ending\nGFlowNet masks, proposal p̂\nbacktracking B, planar filter\n→ exact when complete", C_SOFT),
             (11.3, "evaluation\nexact compliance, PDs covered,\nnon-isomorphic, bottleneck,\nclean vs leaked PDs", C_GFN)]
    for x, text, c in boxes:
        ax.add_patch(FancyBboxPatch((x, 0.9), 2.4, 1.7, boxstyle="round,pad=0.08", fc="white", ec=c, lw=1.6))
        ax.text(x + 1.2, 1.75, text, ha="center", va="center", fontsize=7.6, color=INK)
    for x0, x1 in [(2.6, 2.9), (5.3, 5.9), (8.3, 8.7), (11.1, 11.3)]:
        ax.add_patch(FancyArrowPatch((x0, 1.75), (x1, 1.75), arrowstyle="-|>", mutation_scale=12, color=MUTED, lw=1.2))
    ax.text(6.95, 0.55, "training: cross-entropy on the clean graph  +  hard: legal-move loss on a valid partial construction  |  soft: γ · bottleneck surrogate",
            ha="center", fontsize=8, color=MUTED)
    ax.text(6.95, 0.2, "generation: the constructive ending for both versions (exact when complete); the soft free ending returns z₀ and is scored by its bottleneck distance",
            ha="center", fontsize=8, color=MUTED)
    fig.savefig(out / "method.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="figures/pd_construct")
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    M = load_metrics(a.runs)
    fig_method(out)
    fig_compliance_overview(M, out)
    fig_backtracking(M, out)
    fig_comm20_clean(out)
    fig_realism(out)
    fig_soft_bottleneck(M, out)
    fig_gamma_sweep(M, out)
    fig_training_curves(out)
    fig_gamma_metrics(out)
    fig_gamma_ours(out, a.runs)
    fig_wrong_edges(out)
    print(f"[figures] {len(M)} runs read -> {out}: " + ", ".join(p.name for p in sorted(out.glob('*.png'))))


if __name__ == "__main__":
    main()
