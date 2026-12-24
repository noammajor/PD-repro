"""Draw a TAGG run's generated graphs next to the test graphs.

    python scripts/plot_samples.py --rundir outputs/tagg/planar --dataset planar

Reads generated_adjs_{cond,uncond}.npz from the run dir (written by run_tagg.sh) and the
test split from data/tagg/<dataset>/raw/test.pt.

    cond    samples are graph-major (k per test graph, k = n_samples / n_test), so each
            test graph gets its own image: the original, then its k samples ->
            samples_cond/test_<i>.png
    uncond  no per-sample target, so one grid -> samples_uncond.png

Planar runs also report how many samples are planar and connected.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch


def layout(G, seed):
    """Force-directed positions for every graph, so originals and samples are comparable.

    nx.planar_layout is crossing-free but packs a planar graph into one big triangle;
    Kamada-Kawai spreads a Delaunay-style graph out into the usual mesh. It needs finite
    path lengths, so disconnected graphs fall back to spring_layout.
    """
    if G.number_of_nodes() > 1 and nx.is_connected(G):
        return nx.kamada_kawai_layout(G)
    return nx.spring_layout(G, seed=seed)


def draw(ax, A, label, color, seed):
    G = nx.from_numpy_array(np.asarray(A) != 0)
    pos = layout(G, seed)
    nx.draw_networkx_edges(G, pos, ax=ax, width=0.6, alpha=0.7)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=14, node_color=color, linewidths=0)
    ax.set_title(label, fontsize=8)
    ax.set_axis_off()


def flags(gens, planar):
    conn = [nx.is_connected(nx.from_numpy_array(A != 0)) if len(A) else False for A in gens]
    pl = [nx.check_planarity(nx.from_numpy_array(A != 0))[0] for A in gens] if planar else None
    return conn, pl


def label_of(i, conn, pl):
    tag = ("planar, " if pl[i] else "non-planar, ") if pl is not None else ""
    ok = conn[i] and (pl[i] if pl is not None else True)
    return tag + ("conn." if conn[i] else "disconn."), ("#55a868" if ok else "#c44e52")


def summary_of(conn, pl):
    s = f"connected {sum(conn)}/{len(conn)}"
    if pl is not None:
        both = sum(p and c for p, c in zip(pl, conn))
        s = f"planar {sum(pl)}/{len(pl)}, {s}, planar & connected {both}/{len(pl)}"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rundir", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--max-plot", type=int, default=40, help="uncond grid size")
    args = ap.parse_args()

    rundir = Path(args.rundir)
    tagg = Path(__file__).resolve().parents[1]
    test = [np.asarray(a) for a in torch.load(tagg / "data/tagg" / args.dataset / "raw/test.pt", weights_only=False)]
    planar = args.dataset == "planar"

    for arm in ["cond", "uncond"]:
        path = rundir / f"generated_adjs_{arm}.npz"
        if not path.exists():
            print(f"[plot] no {path.name}, skipping")
            continue
        z = np.load(path)
        gens = [z[k] for k in sorted(z.files, key=lambda s: int(s.split("_")[1]))]
        conn, pl = flags(gens, planar)
        summary = summary_of(conn, pl)
        print(f"[plot] {args.dataset} {arm}: {summary}")

        if arm == "cond":
            if len(gens) % len(test):
                print(f"[plot] {len(gens)} cond samples is not a multiple of {len(test)} test "
                      "graphs (preprocessing dropped some?) -- skipping per-graph images")
                continue
            k = len(gens) // len(test)
            out = rundir / "samples_cond"
            out.mkdir(exist_ok=True)
            for i, A_t in enumerate(test):
                fig, axes = plt.subplots(1, k + 1, figsize=(2.1 * (k + 1), 2.5), squeeze=False)
                draw(axes[0, 0], A_t, f"test {i} (original)  n={len(A_t)}", "#4c72b0", i)
                idx = range(i * k, (i + 1) * k)
                for c, j in enumerate(idx, start=1):
                    lab, color = label_of(j, conn, pl)
                    draw(axes[0, c], gens[j], f"sample {c}: {lab}", color, j)
                sub = summary_of([conn[j] for j in idx], [pl[j] for j in idx] if planar else None)
                fig.suptitle(f"TAGG {args.dataset} ({rundir.name}), PD-conditional on test {i}: "
                             f"original + {k} samples  |  {sub}", fontsize=10)
                fig.tight_layout()
                fig.savefig(out / f"test_{i:03d}.png", dpi=110)
                plt.close(fig)
            print(f"[plot] wrote {len(test)} images to {out}/ (original + {k} samples each)")
        else:
            n = min(len(gens), args.max_plot)
            cols = 8
            rows = int(np.ceil(n / cols))
            fig, axes = plt.subplots(rows, cols, figsize=(1.9 * cols, 2.0 * rows), squeeze=False)
            for i in range(n):
                lab, color = label_of(i, conn, pl)
                draw(axes[divmod(i, cols)], gens[i], f"{i}: {lab}", color, i)
            for ax in axes.flat[n:]:
                ax.set_axis_off()
            fig.suptitle(f"TAGG {args.dataset} ({rundir.name}), unconditional (mean mu)  |  "
                         f"{summary}", fontsize=11)
            fig.tight_layout()
            fig.savefig(rundir / "samples_uncond.png", dpi=130)
            plt.close(fig)
            print(f"[plot] wrote {rundir / 'samples_uncond.png'}")


if __name__ == "__main__":
    main()
