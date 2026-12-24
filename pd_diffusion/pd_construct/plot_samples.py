"""Draw a run's held-out samples: per PD the source graph next to its samples.

    python -m pd_construct.plot_samples --run runs/pdc_comm20_hard [--split test] [--max-targets 20]

Writes <run>/samples_<split>/target_<i>.png (one row per PD: source graph, then the samples; a
green frame = exactly compliant, red = stuck or non-compliant, with the bottleneck distance) and
<run>/samples_<split>/overview.png (the first samples of up to 12 PDs). Reads the pickle that
sample.py wrote; needs only numpy, networkx and matplotlib.
"""
from __future__ import annotations

import argparse
import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from . import pd_utils
from .evaluate import load_samples, unpack_sample

GREEN, RED, INK, MUTED = "#1b9e4b", "#d13b3b", "#0b0b0b", "#6b6a66"


def _fiedler_colors(G):
    """DiGress's node colouring: the normalized Laplacian's second eigenvector on a symmetric
    coolwarm scale (per connected component, so a disconnected graph still shows structure)."""
    c = np.zeros(G.number_of_nodes())
    nodes = list(G.nodes())
    idx = {v: i for i, v in enumerate(nodes)}
    for comp in nx.connected_components(G):
        comp = list(comp)
        if len(comp) < 3:
            continue
        L = nx.normalized_laplacian_matrix(G.subgraph(comp), nodelist=comp).toarray()
        w, U = np.linalg.eigh(L)
        for v, val in zip(comp, U[:, 1]):
            c[idx[v]] = val
    m = float(np.abs(c).max()) or 1.0
    return c, -m, m


def _draw(ax, A, color, title, seed=0):
    """DiGress-style: spring layout, Fiedler-coloured small nodes, thin grey edges."""
    G = nx.from_numpy_array(np.asarray(A) != 0)
    pos = nx.spring_layout(G, seed=seed, iterations=100) if G.number_of_edges() else nx.circular_layout(G)
    cols, vmin, vmax = _fiedler_colors(G)
    n = G.number_of_nodes()
    size = 90 if n <= 30 else (40 if n <= 100 else 16)
    nx.draw_networkx_edges(G, pos, ax=ax, width=0.7, edge_color="#8a8a8a", alpha=0.75)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=size, node_color=cols, cmap=plt.cm.coolwarm,
                           vmin=vmin, vmax=vmax, linewidths=0.4, edgecolors="#444444")
    ax.set_title(title, fontsize=7.5, color=INK, loc="left")
    ax.set_xticks([]); ax.set_yticks([])
    ax.margins(0.08)
    for sp in ax.spines.values():
        sp.set_edgecolor(color); sp.set_linewidth(1.6 if color != MUTED else 0.6)


def plot_target(i, target, pd_t, samples, out, version):
    n_s = len(samples)
    cols = n_s + 1
    fig, axes = plt.subplots(1, cols, figsize=(1.9 * cols, 2.3), facecolor="white")
    axes = np.atleast_1d(axes)
    _draw(axes[0], target, MUTED, f"source  n={target.shape[0]} m={int(np.asarray(target).sum()) // 2}")
    n_ok = 0
    for j, s in enumerate(samples):
        A, done = unpack_sample(s)
        ok = bool(done) and pd_utils.is_compliant(A, *pd_t)
        n_ok += ok
        if ok:
            t, c = "compliant", GREEN
        else:
            b = pd_utils.bottleneck_to_target(A, *pd_t)
            tag = "stuck" if not done else "off"
            t, c = f"{tag}  m={int(np.asarray(A).sum()) // 2}  B={'∞' if math.isinf(b) else f'{b:g}'}", RED
        _draw(axes[j + 1], A, c, t, seed=j + 1)
    fig.suptitle(f"PD {i}  ({version}): {n_ok}/{n_s} exactly compliant", fontsize=9, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return n_ok


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--tag", default="", help="pickle suffix, e.g. _n3 for a smoke run")
    ap.add_argument("--max-targets", type=int, default=0)
    a = ap.parse_args(argv)
    run = pathlib.Path(a.run)
    S = load_samples(run / f"samples_{a.split}{a.tag}.pkl")
    version = S.get("version", "")
    out = run / f"samples_{a.split}{a.tag}"
    out.mkdir(exist_ok=True)
    targets = S["targets"]
    pds = S.get("target_pds") or [pd_utils.degree_pd(t) for t in targets]
    idx = range(len(targets)) if not a.max_targets else range(min(a.max_targets, len(targets)))
    rates = []
    for i in idx:
        rates.append(plot_target(i, targets[i], pds[i], S["rollouts"][i], out / f"target_{i}.png", version))
    # overview: first 4 samples of up to 12 PDs
    k = min(12, len(targets))
    fig, axes = plt.subplots(k, 5, figsize=(9.5, 2.0 * k), facecolor="white")
    axes = np.atleast_2d(axes)
    for r in range(k):
        _draw(axes[r, 0], targets[r], MUTED, f"PD {r} source")
        for c in range(4):
            if c < len(S["rollouts"][r]):
                A, done = unpack_sample(S["rollouts"][r][c])
                ok = bool(done) and pd_utils.is_compliant(A, *pds[r])
                _draw(axes[r, c + 1], A, GREEN if ok else RED, "compliant" if ok else ("stuck" if not done else "off"), seed=c + 1)
            else:
                axes[r, c + 1].set_axis_off()
    fig.suptitle(f"{run.name}: {sum(rates)}/{sum(len(S['rollouts'][i]) for i in idx)} compliant over the plotted PDs",
                 fontsize=10, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out / "overview.png", dpi=120)
    plt.close(fig)
    print(f"[plot] {len(rates)} PD figures + overview.png -> {out}")


if __name__ == "__main__":
    main()
