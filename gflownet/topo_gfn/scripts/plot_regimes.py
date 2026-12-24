"""Held-out results of every evaluated run of a dataset, one bar per training regime.

Reads each run's samples_test.pkl (so old and new runs are measured the same way) and
draws completion, clustering and spectral distance side by side, runs sorted by
completion and coloured by what the regime changed.

    python topo_gfn/scripts/plot_regimes.py --dataset comm20 [--runs runs] [--out figures]
"""

import argparse
import pickle
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

FAMILIES = [                      # (name, colour), in legend order
    ("geometric term", "#c44e52"),
    ("reward changed", "#dd8452"),
    ("loss / exploration", "#8172b3"),
    ("curriculum", "#937860"),
    ("full recipe", "#4c72b0"),
    ("earlier recipes", "#8c8c8c"),
]
COLOUR = dict(FAMILIES)


def describe(run: str, dataset: str):
    """(label, family) from a run directory name."""
    tag = run[len(dataset) + 1:]
    tok = tag.split("_")
    has = lambda t: t in tok
    ep = next((int(t[1:]) for t in tok if re.fullmatch(r"e\d+", t)), 1000)
    bc = next((int(t[2:]) for t in tok if re.fullmatch(r"bc\d+", t)), 0)
    real = any(t.startswith("real") for t in tok)
    core = [bool(bc), real, has("cos"), has("r4")]
    if has("ft"):
        base = "fine-tune of full recipe"
    elif all(core):
        base = "full recipe"
    else:
        bits = [n for n, c in zip(["imitation", "real replay", "cosine", "4 rollouts"], core) if c]
        base = "baseline" + (" + " + " + ".join(bits) if bits else "")
    extra, fam = [], "full recipe" if all(core) or has("ft") else "earlier recipes"
    beta = next((t[1:] for t in tok if re.fullmatch(r"b\d+", t)), None)
    if has("spectral"):
        extra.append(f"spectral reward (β={beta or 1})"); fam = "reward changed"
    elif has("tricomm"):
        extra.append(f"triangle+community reward (β={beta or 1})"); fam = "reward changed"
    elif has("constant"):
        extra.append("binary reward"); fam = "reward changed"
    elif beta:
        extra.append(f"β={beta}"); fam = "reward changed"
    if has("pf"):
        extra.append("pair features")
    if any(t.startswith("huber") for t in tok):
        extra.append("Huber"); fam = "loss / exploration" if fam != "reward changed" else fam
    eps = next((t[3:] for t in tok if t.startswith("eps")), None)
    if eps:
        extra.append(f"ε={eps}"); fam = "loss / exploration" if fam != "reward changed" else fam
    cur = next((t[3:] for t in tok if re.fullmatch(r"cur\d+", t)), None)
    if cur:
        extra.append(f"curriculum ({cur} ep/edge)"); fam = "curriculum"
    geo = next((t for t in tok if t.startswith("geo") and t != "geo"), None)
    if geo:
        extra.append("geometric" + (" on completed only" if geo.endswith("done") else ""))
        fam = "geometric term"
    if has("cpu"):
        extra.append("second seed")
    label = base + "".join(" + " + e for e in extra) + f"  [{ep} ep]"
    return label, fam


def spectrum(A):
    A = np.asarray(A, dtype=np.float64)
    d = A.sum(1)
    d = np.where(d > 0, d, 1.0)
    return np.sort(np.linalg.eigvalsh(np.eye(len(A)) - A / np.sqrt(np.outer(d, d))))


def measure(pkl: Path):
    S = pickle.load(open(pkl, "rb"))
    done, clus, sd, anyc = [], [], [], []
    for A, rs in zip(S["targets"], S["rollouts"]):
        ref = spectrum(A)
        ok = [np.asarray(a) for a, c in rs if c]
        done.append(len(ok) / len(rs))
        anyc.append(bool(ok))
        for a in ok:
            clus.append(nx.average_clustering(nx.from_numpy_array(a.astype(float))))
            sd.append(float(np.mean((spectrum(a) - ref) ** 2)))
    real = np.mean([nx.average_clustering(nx.from_numpy_array(np.asarray(A, dtype=float)))
                    for A in S["targets"]])
    return dict(completion=np.mean(done), any=np.mean(anyc), clustering=np.mean(clus),
                spectral=np.mean(sd), real_clustering=real, n=len(S["targets"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="figures")
    args = ap.parse_args()

    rows = []
    for d in sorted(Path(args.runs).glob(f"{args.dataset}_*")):
        pkl = d / "samples_test.pkl"
        if not pkl.exists():
            continue
        try:
            m = measure(pkl)
        except Exception as e:                       # an old sample format
            print(f"skipped {d.name}: {e}")
            continue
        m["label"], m["family"] = describe(d.name, args.dataset)
        m["run"] = d.name
        rows.append(m)
    rows.sort(key=lambda r: r["completion"])
    for r in rows[::-1]:
        print(f"{r['completion']:.3f}  clus {r['clustering']:.2f}  sd {r['spectral']:.4f}  {r['label']}   <- {r['run']}")

    y = np.arange(len(rows))
    col = [COLOUR[r["family"]] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(17, 0.42 * len(rows) + 2.2), sharey=True,
                             gridspec_kw={"width_ratios": [1.15, 1, 1]})
    panels = [("completion", "Completion on held-out diagrams\n(share of samples that finish, all exactly compliant)", "{:.2f}", None),
              ("clustering", "Clustering of completed samples\n(dashed = real graphs)", "{:.2f}", rows[0]["real_clustering"]),
              ("spectral", "Spectral distance to the original\n(lower is better)", "{:.4f}", None)]
    for ax, (key, title, fmt, ref) in zip(axes, panels):
        v = [r[key] for r in rows]
        ax.barh(y, v, color=col, height=0.72)
        top = max(max(v), ref or 0)
        for yi, vi in zip(y, v):
            ax.text(vi + 0.012 * top, yi, fmt.format(vi), va="center", fontsize=9)
        if ref is not None:
            ax.axvline(ref, color="k", ls="--", lw=1)
        ax.set_xlim(0, top * 1.16)
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([r["label"] for r in rows], fontsize=9.5)
    used = [f for f, _ in FAMILIES if any(r["family"] == f for r in rows)]
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=COLOUR[f]) for f in used], used,
               loc="lower center", ncol=len(used), frameon=False, fontsize=10)
    fig.suptitle(f"{args.dataset}: held-out results by training regime "
                 f"({rows[0]['n']} diagrams x 10 samples)", fontsize=13, y=0.995)
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"regimes_{args.dataset}.png", dpi=140)
    print("wrote", out / f"regimes_{args.dataset}.png")


if __name__ == "__main__":
    main()
