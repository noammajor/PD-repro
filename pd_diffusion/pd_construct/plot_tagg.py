"""Draw TAGG's generated graphs with *our* drawing code, framed by PD compliance.

    python -m pd_construct.plot_tagg --cells comm20_pdm0 comm20_pdm1 [--arm cond] [--max-targets 12]
    python -m pd_construct.plot_tagg --datasets comm20 planar          # every gamma of those datasets

TAGG writes its own figures, but in its style and without any notion of exact
compliance. Here the graphs come from TAGG's `generated_adjs_{cond,uncond}.npz` and are drawn by
`plot_samples._draw` (the DiGress-style layout used for pd_construct's galleries), so the two methods
can be put side by side, and every sample is framed green/red by `pd_utils.is_compliant` against the
test graph it was conditioned on (cond arm: COND_SAMPLES consecutive samples per test graph, in test
order -- see sweep.py). Writes figures/pd_construct/tagg/<cell>_<arm>/.
"""
from __future__ import annotations

import argparse
import math
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import pd_utils
from .plot_samples import GREEN, INK, MUTED, RED, _draw
from .sweep import TAGG, cell_id, targets_for

OUT = pathlib.Path(__file__).resolve().parent.parent / "figures" / "pd_construct" / "tagg"


def load_arm(cell: str, arm: str) -> list[np.ndarray]:
    for name in (f"generated_adjs_{arm}.npz", "generated_adjs.npz"):
        f = TAGG / cell / name
        if f.exists():
            z = np.load(f, allow_pickle=True)
            return [np.asarray(z[k]) != 0 for k in z.files]
    return []


def plot_cell(cell: str, arm: str = "cond", max_targets: int = 12, per_target: int = 4) -> str | None:
    adjs = load_arm(cell, arm)
    if not adjs:
        return None
    ds, gamma = cell_id(cell)
    targets = targets_for(ds)
    if targets is None:
        return None
    k = len(adjs) // len(targets)
    if arm != "cond" or k == 0:                      # unconditional: no target to compare against
        return plot_uncond(cell, adjs)
    pds = [pd_utils.degree_pd(t) for t in targets]
    out = OUT / f"{cell}_{arm}"
    out.mkdir(parents=True, exist_ok=True)
    rows = min(max_targets, len(targets))
    cols = min(per_target, k) + 1
    fig, axes = plt.subplots(rows, cols, figsize=(2.0 * cols, 2.1 * rows), facecolor="white")
    axes = np.atleast_2d(axes)
    n_ok = 0
    for r in range(rows):
        t = np.asarray(targets[r])
        _draw(axes[r, 0], t, MUTED, f"PD {r} source  n={t.shape[0]} m={int(t.sum()) // 2}")
        for c in range(cols - 1):
            a = adjs[r * k + c]
            ok = a.shape[0] == t.shape[0] and pd_utils.is_compliant(a, *pds[r])
            n_ok += ok
            if ok:
                title, col = "compliant", GREEN
            else:
                b = pd_utils.bottleneck_to_target(a, *pds[r]) if a.shape[0] == t.shape[0] else math.inf
                title = f"off  m={int(a.sum()) // 2}  B={'∞' if math.isinf(b) else f'{b:g}'}"
                col = RED
            _draw(axes[r, c + 1], a, col, title, seed=c + 1)
    fig.suptitle(f"TAGG {ds}, PDM weight γ={gamma:g} ({arm}): {n_ok}/{rows * (cols - 1)} exactly PD-compliant",
                 fontsize=10, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    fig.savefig(out / "overview.png", dpi=120)
    plt.close(fig)
    return str(out / "overview.png")


def plot_uncond(cell: str, adjs: list[np.ndarray]) -> str:
    ds, gamma = cell_id(cell)
    out = OUT / f"{cell}_uncond"
    out.mkdir(parents=True, exist_ok=True)
    n = min(12, len(adjs))
    cols = 4
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.0 * cols, 2.1 * rows), facecolor="white")
    axes = np.atleast_2d(axes)
    for i in range(rows * cols):
        ax = axes[i // cols, i % cols]
        if i < n:
            a = adjs[i]
            _draw(ax, a, MUTED, f"n={a.shape[0]} m={int(a.sum()) // 2}", seed=i)
        else:
            ax.set_axis_off()
    fig.suptitle(f"TAGG {ds}, γ={gamma:g} (unconditional samples)", fontsize=10, x=0.01, ha="left", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out / "overview.png", dpi=120)
    plt.close(fig)
    return str(out / "overview.png")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", nargs="*", default=[])
    ap.add_argument("--datasets", nargs="*", default=[])
    ap.add_argument("--arm", default="cond", choices=["cond", "uncond"])
    ap.add_argument("--max-targets", type=int, default=12)
    a = ap.parse_args(argv)
    cells = list(a.cells)
    if a.datasets:
        cells += [d.name for d in sorted(TAGG.iterdir())
                  if d.is_dir() and cell_id(d.name)[0] in a.datasets and d.name not in cells]
    if not cells:
        ap.error("give --cells or --datasets")
    for c in cells:
        p = plot_cell(c, a.arm, a.max_targets)
        print(f"[plot_tagg] {c}: {p or 'no samples / no targets'}")


if __name__ == "__main__":
    main()
