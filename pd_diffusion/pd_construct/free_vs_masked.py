"""How much of the compliance is the denoiser's and how much is the masked constructive ending?

When sampling runs with ``--final constructive``, model.sample stores BOTH graphs per sample:
``adj``      the graph rebuilt under the GFN masks (what gets reported), and
``free_adj`` the diffusion chain's own last graph, before any mask was applied.

So the "no masks at all" ablation needs no GPU job: it is already in every constructive sample
pickle. This scores both and prints them side by side, plus the two weaker conditions that the
switching chain is supposed to satisfy by construction -- the edge count m, which switching
preserves exactly, and the degree sequence, which is the BIRTH half of a degree-filtration diagram.

The gap between "degrees right" and "free compliant" is the part of the diagram that degrees do not
determine: the deaths and the cycles.

    python -m pd_construct.free_vs_masked --runs runs/pdc_comm20_soft_e100000*
    python -m pd_construct.free_vs_masked --runs runs/pdc_enzymes_hard_e35000_L8*
"""
from __future__ import annotations

import argparse
import glob
import os
import pickle

import numpy as np

from . import pd_utils


def score(pkl: str) -> dict | None:
    """Compliance of the free chain output vs the masked rebuild, from one constructive pickle."""
    with open(pkl, "rb") as fh:
        S = pickle.load(fh)
    det = S.get("details")
    if not det or "free_adj" not in det[0][0]:
        return None                      # a free-ending run has no rebuild to compare against
    pds, targets = S["target_pds"], S["targets"]
    n = free = masked = deg = edges = 0
    cov_free, cov_masked = set(), set()
    for i, (pd_i, per_target) in enumerate(zip(pds, det)):
        pd0, pd1 = pd_i
        T = np.asarray(targets[i])
        deg_t, m_t = np.sort(T.sum(1)), int(T.sum() // 2)
        for s in per_target:
            n += 1
            A = np.asarray(s["free_adj"])
            if pd_utils.is_compliant(A, pd0, pd1):
                free += 1
                cov_free.add(i)
            if s.get("complete") and pd_utils.is_compliant(np.asarray(s["adj"]), pd0, pd1):
                masked += 1
                cov_masked.add(i)
            deg += int(np.array_equal(np.sort(A.sum(1)), deg_t))
            edges += int(int(A.sum() // 2) == m_t)
    return {"pkl": pkl, "n": n, "n_targets": len(pds),
            "free": free / n, "masked": masked / n, "degrees": deg / n, "edges": edges / n,
            "free_covered": len(cov_free), "masked_covered": len(cov_masked)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", required=True, help="run dirs (globs are fine)")
    a = ap.parse_args(argv)
    dirs = sorted({d for pat in a.runs for d in glob.glob(pat)})
    print("%-40s %7s %11s %9s %10s %9s %9s" % (
        "run", "n", "no masks", "masked", "degrees", "edges", "covered"))
    for d in dirs:
        for pkl in sorted(glob.glob(os.path.join(d, "samples_test*constructive*.pkl"))
                          or glob.glob(os.path.join(d, "samples_test*.pkl"))):
            r = score(pkl)
            if r is None:
                continue
            print("%-40s %7d %10.1f%% %8.1f%% %9.1f%% %8.1f%% %5d/%-4d" % (
                os.path.basename(d)[4:], r["n"], 100 * r["free"], 100 * r["masked"],
                100 * r["degrees"], 100 * r["edges"], r["free_covered"], r["n_targets"]))
    if not dirs:
        print("no run directories matched")


if __name__ == "__main__":
    main()
