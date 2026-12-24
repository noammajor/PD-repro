"""Pareto plots from results/metrics.csv: one plot per metric with every method and every dataset in it.

    python -m eval.pareto --csv results/metrics.csv --out results/plots

The paper's Pareto figure style: x = PD compliance (%), y = the
metric; marker shape = method, marker colour = dataset. Axes are oriented so the top right is always
better (lower-is-better metrics get an inverted y axis). Fractions are shown as 0-100 %. Unconditional
baselines (no target, so no compliance) sit at 0 %. A ring in the dataset colour marks the best NEURAL
method per dataset (closest to the top-right corner with both axes scaled to [0, 1] as plotted).

Outputs (in --out):
  pareto_combined.tex           one figure* per metric (pgfplots; \\input it)
  pareto_combined_preamble.tex  colours + packages for the preamble
  preview_combined.tex          standalone document (compile it, e.g. as Overleaf main document)
  png/<metric>.png              matplotlib previews of the same plots
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np
import pandas as pd

ZERO = 1e-10
DATASETS = [("comm20", "Community-20"), ("enzymes", "Enzymes"), ("planar", "Planar"), ("sbm", "SBM"),
            ("tree", "Tree"), ("lobster", "Lobster"), ("qm9", "QM9"), ("grid", "Grid"), ("ego", "Ego"),
            ("proteins", "Proteins")]
DS_NAME = dict(DATASETS)
DS_COLOR = {"comm20": "#257de0", "enzymes": "#f47230", "planar": "#00b894", "sbm": "#6a4ce2",
            "tree": "#333333", "lobster": "#ee7fac", "qm9": "#f2a600", "grid": "#8c5a2b", "ego": "#ec4647",
            "proteins": "#0e3d7e"}
LOWER_BETTER = {"time", "spectral_dist", "mmd_degree", "mmd_clustering", "mmd_orbit", "mmd_spectral",
                "same_as_source", "iso_to_train", "mol_same_as_source"}
# (file key, title, metrics.csv column, scale)
GRAPH_METRICS = [
    ("time", "Generation time per sample (s)", "seconds_per_sample", "log"),
    ("exact_degree", "Exact degree sequence (all samples)", "exact_degree_seq_rate", "frac"),
    ("exact_edges", "Exact edge count (all samples)", "exact_edge_count_rate", "frac"),
    ("vun", "V.U.N.", "vun", "frac"),
    ("novelty", "Novelty", "novelty", "frac"),
    ("spectral_dist", "Spectral distance to target", "spectral_dist_to_target", "lin"),
    ("mmd_degree", "MMD² degree", "mmd_all_degree", "mmd"),
    ("mmd_clustering", "MMD² clustering", "mmd_all_clustering", "mmd"),
    ("mmd_orbit", "MMD² orbit", "mmd_all_orbit", "mmd"),
    ("mmd_spectral", "MMD² spectral", "mmd_all_spectral", "mmd"),
    ("same_as_source", "Same as source graph", "same_as_source_frac", "frac"),
    ("iso_to_train", "Isomorphic to a train graph", "iso_to_train_frac", "frac"),
    ("distinct_within", "Distinct within a diagram", "distinct_within_diagram", "frac"),
    ("distinct_per_target", "Distinct graphs per target (of 10)", "distinct_per_target_mean", "lin"),
]
MOL_METRICS = [
    ("time", "Generation time per sample (s)", "seconds_per_sample", "log"),
    ("exact_degree", "Exact degree sequence (all samples)", "exact_degree_seq_rate", "frac"),
    ("exact_edges", "Exact edge count (all samples)", "exact_edge_count_rate", "frac"),
    ("mol_valid", "Molecule validity", "mol_validity", "frac"),
    ("mol_relaxed_valid", "Relaxed validity", "mol_relaxed_validity", "frac"),
    ("mol_unique", "Uniqueness", "mol_uniqueness", "frac"),
    ("mol_novel", "Novelty", "mol_novelty", "frac"),
    ("mol_vcn", "Valid, compliant and novel", "mol_valid_compliant_novel", "frac"),
    ("mol_same_as_source", "Same molecule as source", "mol_same_molecule_as_source", "frac"),
]
# style key -> (legend name, pgf mark, pgf mark options, matplotlib marker, line mark?, neural?)
METHOD = [
    ("gfn", "PD-GFN", "*", "", "o", False, True),
    ("pdc-switch", "PD-Diffusion (switch noise)", "square*", "", "s", False, True),
    ("pdc-construct", "PD-Diffusion (ConStruct noise)", "triangle*", "", "^", False, True),
    ("pdc-digress", "PD-Diffusion (DiGress noise)", "diamond*", "", "D", False, True),
    ("tagg", "TAGG", "pentagon*", "", "p", False, True),
    ("construct", r"ConStruct$^\dagger$ (unconditional, at 0\%)", "triangle*", "rotate=-90", ">", False, True),
    ("digress", r"DiGress$^\dagger$ (unconditional, at 0\%)", "triangle*", "rotate=90", "<", False, True),
    ("cpsat", "CP-SAT (global)", "x", "", "X", True, False),
    ("algo3", "Algorithm 3 (global)", "asterisk", "", "*", True, False),
]
EXTRA_MARKS = [("otimes*", "h"), ("oplus*", "H"), ("square", "8"), ("triangle", "v"), ("diamond", "d")]


def style_key(method, variant):
    m, v = str(method).lower(), str(variant or "").lower()
    if m in ("gfn", "pd-gfn", "pdgfn"):
        return "gfn"
    if m in ("pdc", "pd_construct", "pd-diffusion"):
        if "switch" in v:
            return "pdc-switch"
        if "construct" in v or "cstr" in v:
            return "pdc-construct"
        if "digress" in v or "dig" in v:
            return "pdc-digress"
        return "pdc-" + (v.split("/")[0] or "default")
    if m in ("tagg", "cpsat", "algo3", "construct", "digress"):
        return m
    return m + (f"-{v.split('/')[0]}" if v else "")


def build_styles(keys):
    st = {k[0]: k[1:] for k in METHOD}
    i = 0
    for k in keys:
        if k not in st:
            pm, mm = EXTRA_MARKS[i % len(EXTRA_MARKS)]
            st[k] = (k.replace("_", r"\_"), pm, "", mm, False, True)
            i += 1
    return st


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def kind_of(key, scale):
    if scale == "frac":
        return "pct"
    if key == "distinct_per_target":
        return "pct10"
    if scale in ("log", "mmd"):
        return "log"
    return "lin"


def is_uncond(r):
    c = str(r.get("conditional", "")).strip().lower()
    return c in ("false", "0", "no")


def collect(d, key, col, scale):
    """[(dataset, style key, x %, y)] for one metric; y in display units."""
    k = kind_of(key, scale)
    pts = []
    for ds, _ in DATASETS:
        rows = d[d.dataset == ds].to_dict("records")
        mets = {m[0] for m in (MOL_METRICS if ds == "qm9" else GRAPH_METRICS)}
        if len(rows) < 1 or key not in mets:
            continue
        for r in rows:
            y = num(r.get(col))
            if y is None:
                continue
            x = 0.0 if is_uncond(r) else num(r.get("pd_compliance"))
            if x is None:
                continue
            y = y * 100 if k == "pct" else y * 10 if k == "pct10" else y
            pts.append([ds, r["_style"], x * 100, y])
    seen = {}
    for p in pts:                         # spread exact duplicates sideways so every marker stays visible
        seen.setdefault((round(p[2], 3), round(p[3], 9)), []).append(p)
    for grp in seen.values():
        if len(grp) > 1:
            for i, p in enumerate(grp):
                p[2] += (i - (len(grp) - 1) / 2) * 1.2
    return pts, k


def y_floor(pts):
    pos = [p[3] for p in pts if p[3] > ZERO]
    return (min(pos) / 3) if pos else 1e-4


def best_idx(pts, k, lower, S):
    if not pts:
        return set()
    xs = np.array([p[2] for p in pts]) / 100.0
    ys = np.array([p[3] for p in pts], float)
    if k in ("pct", "pct10"):
        yn = ys / 100.0
    else:
        if k == "log":
            ys = np.log10(np.maximum(ys, y_floor(pts)))
        lo, hi = ys.min(), ys.max()
        yn = (ys - lo) / (hi - lo) if hi > lo else np.ones_like(ys)
    if lower:
        yn = 1.0 - yn
    dist = np.hypot(1.0 - np.clip(xs, 0, 1), 1.0 - yn)
    out = set()
    for ds in {p[0] for p in pts}:
        ii = [i for i, p in enumerate(pts) if p[0] == ds and S[p[1]][5]]
        if ii:
            m = min(dist[i] for i in ii)
            out |= {i for i in ii if dist[i] <= m + 1e-9}
    return out


def g(v):
    return f"{v:.6g}"


def color_name(ds):
    return "pdds" + ds


def mark_opts(S, key, ds=None, size="3.2pt"):
    _, mk, extra, _, line, _ = S[key]
    col = color_name(ds) if ds else "black!65"
    if line:
        o = f"mark={mk}, mark size={size}, color={col}, mark options={{line width=1.2pt{', ' + extra if extra else ''}}}"
    else:
        o = (f"mark={mk}, mark size={size}, color={col}, mark options={{fill={col}, draw=white, "
             f"line width=0.5pt{', ' + extra if extra else ''}}}")
    return "only marks, " + o


def legend(entries, cols):
    L = [r"\begin{tikzpicture}", r"\begin{axis}[hide axis, xmin=0, xmax=1, ymin=0, ymax=1, width=3cm, height=2cm,",
         f"  legend columns={cols}, legend cell align=left,",
         r"  legend style={font=\footnotesize, draw=none, fill=none, at={(0.5,0.5)}, anchor=center,",
         r"    /tikz/every even column/.append style={column sep=10pt}, row sep=2pt}]"]
    for o, t in entries:
        L += [r"\addlegendimage{" + o + "}", r"\addlegendentry{" + t + "}"]
    return L + [r"\end{axis}", r"\end{tikzpicture}"]


def plot_tex(key, title, pts, k, S):
    lower = key in LOWER_BETTER
    ylab = title.replace("²", "$^2$") + (" (\\%)" if k in ("pct", "pct10") else "") + \
        (r"\\[-1pt]{\footnotesize\itshape lower is better}" if lower else "")
    opts = [r"width=0.80\textwidth", r"height=0.44\textwidth", r"xlabel={PD compliance (\%)}",
            "ylabel={" + ylab + "}", r"ylabel style={align=center}", "xmin=-4", "xmax=104",
            r"xtick={0,20,40,60,80,100}", r"grid=major",
            r"grid style={black!12, line width=0.3pt, dash pattern=on 1.5pt off 1.5pt}",
            r"axis line style={black!30, line width=0.5pt}", r"tick style={black!30, line width=0.5pt}",
            r"tick align=outside", r"major tick length=2.5pt",
            r"tick label style={font=\footnotesize, text=black!70}", r"label style={font=\small}",
            r"clip marker paths=true", "minor tick num=0", "yminorticks=false"]
    floor = None
    if k in ("pct", "pct10"):
        opts += ["ymin=-4", "ymax=104", r"ytick={0,20,40,60,80,100}"]
    elif k == "log":
        opts += ["ymode=log"]
        floor = y_floor(pts)
    if lower:
        opts += ["y dir=reverse"]
    L = [r"\begin{tikzpicture}", r"\begin{axis}[", "  " + ",\n  ".join(opts), "]",
         r"\node[font=\footnotesize\itshape, text=black!45, anchor=south east] at (rel axis cs:1,1.005) "
         r"{better $\nearrow$};"]
    for i in sorted(best_idx(pts, k, lower, S)):
        ds, _, x, y = pts[i]
        yy = floor if (k == "log" and y <= ZERO) else y
        L.append(rf"\addplot[only marks, mark=o, mark size=7pt, color={color_name(ds)}, "
                 rf"mark options={{line width=1.3pt}}, forget plot] coordinates {{({g(x)},{g(yy)})}};")
    for ds, grp, x, y in pts:
        yy = floor if (k == "log" and y <= ZERO) else y
        L.append(rf"\addplot[{mark_opts(S, grp, ds)}, forget plot] coordinates {{({g(x)},{g(yy)})}};")
    return L + [r"\end{axis}", r"\end{tikzpicture}"]


def ordered_groups(pts, S):
    order = [m[0] for m in METHOD] + sorted(k for k in S if k not in {m[0] for m in METHOD})
    return [k for k in order if any(p[1] == k for p in pts)]


def tex_all(d, metrics, out_dir, S):
    used_ds = [ds for ds, _ in DATASETS if ds in set(d.dataset)]
    pre = ["% Combined Pareto plots: put this in the preamble.", r"\usepackage{pgfplots}", r"\pgfplotsset{compat=1.18}"] + \
          [rf"\definecolor{{{color_name(ds)}}}{{HTML}}{{{DS_COLOR[ds].lstrip('#').upper()}}}" for ds in DS_COLOR] + [""]
    open(os.path.join(out_dir, "pareto_combined_preamble.tex"), "w").write("\n".join(pre))
    out = ["% One figure* per metric: every method (marker shape) and every dataset (marker colour).",
           "% Generated by repro/common/eval/pareto.py from results/metrics.csv.",
           "% Needs pareto_combined_preamble.tex. Use:  \\input{pareto_combined}", ""]
    n = 0
    for key, title, col, scale in metrics:
        pts, k = collect(d, key, col, scale)
        if len(pts) < 2:
            continue
        groups = ordered_groups(pts, S)
        dss = [ds for ds in used_ds if any(p[0] == ds for p in pts)]
        lower = key in LOWER_BETTER
        out += [f"% {'=' * 90}", f"% {title}", f"% {'=' * 90}", r"\begin{figure*}[p]", r"\centering"]
        out += plot_tex(key, title, pts, k, S)
        out += [r"\par\vspace{4pt}", "% ---- method = marker shape"]
        out += legend([("empty legend", r"\textbf{Method:}")] + [(mark_opts(S, gp), S[gp][0]) for gp in groups] +
                      [("only marks, mark=o, mark size=5pt, color=black!55, mark options={line width=1.2pt}",
                        "best neural method per dataset")], cols=4)
        out += [r"\par\vspace{3pt}", "% ---- dataset = marker colour"]
        out += legend([("empty legend", r"\textbf{Dataset:}")] +
                      [(f"only marks, mark=*, mark size=3.2pt, color={color_name(ds)}, "
                        f"mark options={{fill={color_name(ds)}, draw=white, line width=0.5pt}}", DS_NAME[ds])
                       for ds in dss], cols=len(dss) + 1)
        name = title.replace("²", "$^2$")
        cap = (rf"\textbf{{{name}}} vs.\ PD compliance. Marker shape = method, colour = dataset. $x$: PD compliance, "
               r"the percentage of \emph{all} samples whose persistence diagram equals the target. Top right is best" +
               (r"; the $y$ axis is inverted because lower is better" if lower else "") + ". "
               r"Unconditional baselines are never given a target and are drawn at 0\,\% compliance. A ring in a "
               r"dataset's colour marks the neural method closest to the top-right corner on that dataset (both "
               r"axes scaled to $[0,1]$ as plotted; the solvers are not ringed)." +
               (r" MMD$^2$ to the test set over \emph{all} samples, not only compliant ones: a PD-GFN dead end "
                r"enters as its forced completion." if key.startswith("mmd") else "") +
               (r" Times as each method's timing.json reports them (hardware differs, see metrics.csv)."
                if key == "time" else ""))
        out += [r"\caption{" + cap + "}", rf"\label{{fig:pareto-all-{key.replace('_', '-')}}}", r"\end{figure*}", ""]
        n += 1
    open(os.path.join(out_dir, "pareto_combined.tex"), "w").write("\n".join(out) + "\n")
    open(os.path.join(out_dir, "preview_combined.tex"), "w").write("\n".join([
        "% Standalone preview: pdflatex preview_combined.tex (or set it as Overleaf's main document).",
        r"\documentclass[10pt]{article}",
        r"\usepackage[letterpaper, textwidth=6.75in, textheight=9in]{geometry}",
        r"\usepackage{times}", r"\usepackage{caption}", r"\input{pareto_combined_preamble}",
        r"\begin{document}", r"\input{pareto_combined}", r"\end{document}", ""]))
    print(f"[plots] {n} figures -> {out_dir}/pareto_combined.tex (+ preamble, preview)")


def png_all(d, metrics, out_dir, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    from matplotlib.lines import Line2D
    png = os.path.join(out_dir, "png")
    os.makedirs(png, exist_ok=True)
    used_ds = [ds for ds, _ in DATASETS if ds in set(d.dataset)]
    n = 0
    for key, title, col, scale in metrics:
        pts, k = collect(d, key, col, scale)
        if len(pts) < 2:
            continue
        fig, ax = plt.subplots(figsize=(9.5, 4.6))
        fig.subplots_adjust(left=0.09, right=0.70, bottom=0.12, top=0.93)
        floor = y_floor(pts) if k == "log" else None
        for ds, grp, x, y in pts:
            mk, line = S[grp][3], S[grp][4]
            yy = floor if (k == "log" and y <= ZERO) else y
            ax.scatter(x, yy, marker=mk, s=(85 if line else 70), color=DS_COLOR[ds], edgecolors="white",
                       linewidths=(0.3 if line else 0.7), zorder=3)
        if k in ("pct", "pct10"):
            ax.set_ylim(-4, 104)
        if k == "log":
            ax.set_yscale("log")
        for i in best_idx(pts, k, key in LOWER_BETTER, S):
            ds, _, x, y = pts[i]
            yy = floor if (k == "log" and y <= ZERO) else y
            ax.scatter(x, yy, marker="o", s=300, facecolors="none", edgecolors=DS_COLOR[ds], linewidths=1.8, zorder=2)
        if key in LOWER_BETTER:
            ax.invert_yaxis()
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xlim(-4, 104)
        ax.grid(True, color="#e6e6e6", lw=0.6, ls=(0, (2, 2)), zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#bbbbbb")
        ax.tick_params(colors="#555555", labelsize=8.5)
        ax.text(1.0, 1.01, "better ↗", transform=ax.transAxes, ha="right", va="bottom", fontsize=8.5,
                style="italic", color="#888888")
        ax.set_xlabel("PD compliance (%)", fontsize=9.5)
        ax.set_ylabel(title + (" (%)" if k in ("pct", "pct10") else "") +
                      ("\n(lower is better)" if key in LOWER_BETTER else ""), fontsize=9.5)
        groups = ordered_groups(pts, S)
        dss = [ds for ds in used_ds if any(p[0] == ds for p in pts)]
        h1 = [Line2D([], [], ls="none", marker=S[gp][3], color="#666", markeredgecolor="#333", markersize=7,
                     label=S[gp][0].replace(r"$^\dagger$", "†").replace(r"\%", "%").replace(r"\_", "_")) for gp in groups]
        h2 = [Line2D([], [], ls="none", marker="o", color=DS_COLOR[ds], markeredgecolor="white", markersize=8,
                     label=DS_NAME[ds]) for ds in dss]
        h1.append(Line2D([], [], ls="none", marker="o", markersize=11, markerfacecolor="none", markeredgecolor="#666",
                         markeredgewidth=1.4, label="best neural method per dataset"))
        fig.legend(handles=h1, title=r"$\bf{Method}$ (shape)", fontsize=7.5, title_fontsize=8, loc="upper left",
                   bbox_to_anchor=(0.71, 0.97), frameon=False)
        fig.legend(handles=h2, title=r"$\bf{Dataset}$ (colour)", fontsize=7.5, title_fontsize=8, loc="lower left",
                   bbox_to_anchor=(0.71, 0.12), frameon=False)
        fig.savefig(os.path.join(png, f"{key}.png"), dpi=150)
        plt.close(fig)
        n += 1
    print(f"[plots] {n} PNG previews -> {png}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    repro = os.path.dirname(os.path.dirname(here))
    ap.add_argument("--csv", default=os.path.join(repro, "results", "metrics.csv"))
    ap.add_argument("--out", default=os.path.join(repro, "results", "plots"))
    ap.add_argument("--exclude", nargs="*", default=[], help="method_id substrings to leave out (e.g. smoke)")
    a = ap.parse_args(argv)
    d = pd.read_csv(a.csv)
    if "status" in d:
        d = d[d.status.astype(str) == "ok"]
    for s in a.exclude:
        d = d[~d.method_id.astype(str).str.contains(s, regex=False)]
    if d.empty:
        print(f"[plots] no usable rows in {a.csv}")
        return 1
    d = d.copy()
    d["_style"] = [style_key(m, v if isinstance(v, str) else "") for m, v in zip(d.method, d.variant)]
    S = build_styles(list(dict.fromkeys(d["_style"])))
    os.makedirs(a.out, exist_ok=True)
    gkeys = {m[0] for m in GRAPH_METRICS}
    metrics = list(GRAPH_METRICS) + [m for m in MOL_METRICS if m[0] not in gkeys]
    tex_all(d, metrics, a.out, S)
    png_all(d, metrics, a.out, S)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
