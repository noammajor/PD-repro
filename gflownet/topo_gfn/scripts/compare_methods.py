"""One table: GFlowNet (full recipe) vs Algorithm 3 vs CP-SAT on the held-out diagrams.

    python topo_gfn/scripts/compare_methods.py --bench <benchmark_dir> [--runs runs]

Collects, per dataset and method:
    success     share of attempts that give a compliant graph, averaged over PDs
                (gfn: sample_metrics_test.json; algo3 / cpsat: the benchmark's state.json)
    time to 5   topo_gfn.time_to_k: PDs that reached 5 compliant graphs within the budget,
                and the mean / median seconds it took them, failed attempts included
    per graph   seconds of an attempt that produced a compliant graph (mean over PDs)
    distinct    non-isomorphic graphs among the compliant ones of the time-to-5 run
    diversity   mean pairwise spectral distance between a PD's graphs (figures/diversity.csv,
                from scripts/diversity.py)
Writes <out>/method_comparison.csv and .md.
"""
import argparse, csv, json
from pathlib import Path

import numpy as np

from diversity import FULL

NAMES = {"gfn": "GFN (full recipe)", "algo3": "Algorithm 3", "cpsat": "CP-SAT"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    runs, bench, out = Path(a.runs), Path(a.bench).expanduser(), Path(a.out)
    div = {}
    if (out / "diversity.csv").exists():
        div = {(r["dataset"], r["method"]): float(r["pairwise_spectral"])
               for r in csv.DictReader(open(out / "diversity.csv"))}

    rows = []
    for ds in ["comm20", "enzymes", "planar", "sbm"]:
        for m in ["gfn", "algo3", "cpsat"]:
            r = {"dataset": ds, "method": NAMES[m]}
            if m == "gfn":
                f = runs / FULL[ds] / "sample_metrics_test.json"
                r["success_rate"] = json.load(open(f))["completion"] if f.exists() else None
                t = runs / FULL[ds] / "time_to_k" / f"{ds}_gfn_test.json"
            else:
                f = bench / ds / m / "state.json"
                r["success_rate"] = None
                if f.exists():
                    T = json.load(open(f))["targets"]
                    rate = [(q["saved"] + q["duplicates"]) / q["attempts"] for q in T if q["attempts"]]
                    r["success_rate"] = float(np.mean(rate)) if rate else None
                t = runs / "time_to_k" / f"{ds}_{m}_test.json"
            if t.exists():
                k = json.load(open(t))
                P = k["per_target"]
                reached = [p["seconds_to_k"] for p in P if p["reached_k"]]
                r.update(pds_done=f"{k['targets_done']}/{k['n_targets']}",
                         reached_5=f"{len(reached)}/{len(P)}",
                         to5_mean_s=float(np.mean(reached)) if reached else None,
                         to5_median_s=float(np.median(reached)) if reached else None,
                         per_graph_s=float(np.mean([p["compliant_seconds"]["mean"] for p in P
                                                    if p["compliant_seconds"]])) if any(
                                                        p["compliant_seconds"] for p in P) else None,
                         distinct=f"{sum(p['distinct'] for p in P)}/{sum(p['compliant'] for p in P)}",
                         hardware=k["hardware"])
            r["pairwise_spectral_e3"] = 1e3 * div[(ds, m)] if (ds, m) in div else None
            rows.append(r)

    cols = ["dataset", "method", "success_rate", "pds_done", "reached_5", "to5_mean_s", "to5_median_s",
            "per_graph_s", "distinct", "pairwise_spectral_e3", "hardware"]
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "method_comparison.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    def fmt(v, c):
        if v is None:
            return "–"
        if c == "success_rate":
            return f"{100 * v:.1f}%" if v >= 0.1 else f"{100 * v:.2f}%" if v >= 0.001 else f"{100 * v:.4f}%"
        if isinstance(v, float):
            return f"{v:.3g}"
        return str(v)
    head = ["Dataset", "Method", "Success rate", "PDs done", "Reached 5", "Time to 5, mean (s)",
            "Time to 5, median (s)", "Per compliant graph (s)", "Distinct", "Pairwise spectral (e-3)", "Hardware"]
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join(fmt(r.get(c), c) for c in cols) + " |" for r in rows]
    (out / "method_comparison.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    print("wrote", out / "method_comparison.csv", "and .md")


if __name__ == "__main__":
    main()
