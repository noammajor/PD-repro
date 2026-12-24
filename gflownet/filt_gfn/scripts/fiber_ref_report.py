"""Aggregate the fiber_ref.py task jsons into markdown tables + the beta recommendation.

    python fiber_ref_report.py --root runs_filt/fiber_ref --data-root <data> --runs-dir runs
    python fiber_ref_report.py ... --datasets comm20 --out runs_filt/fiber_ref/report_gfn.md \
        --gfn "comm20:BC real=runs_filt/<run>/samples_test_feasexact.pkl" --gfn "comm20:BC pool=..."

Reads <root>/<dataset>/t*_c*_w*.json (chain 0 = the reported chain, chain 1 = mixing check),
the GFN samples to compare (--gfn, repeatable, dataset:label=path to a samples_<split>*.pkl;
without it for a dataset, the built-in GFN_RUNS' samples_test.pkl under --runs-dir; skipped, and
said so, when absent), and writes --out (default <root>/report.md) and the matching .json.
"""
from __future__ import annotations

import argparse
import importlib.util
import glob
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
# a sub-folder of this directory could shadow a package that torch imports, so load the helper module by path and keep the directory off sys.path
sys.path[:] = [p for p in sys.path if os.path.abspath(p or os.getcwd()) != _HERE]
_spec = importlib.util.spec_from_file_location("fiber_ref_lib", os.path.join(_HERE, "fiber_ref_lib.py"))
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)

BETAS = [0, 1, 3, 5, 10]
SCN = {"pooled7": "(a) pooled 7-desc DescriptorScorer", "size6": "(b) per-size 6-desc"}
SKEY = {"pooled7": "s_a", "size6": "s_b"}
GFN_RUNS = {
    "comm20": [("GFN TB beta1", "comm20_maxlikelihood_seed42_e6000_w1000_cos_r4_bc1000_real0.5"),
               ("GFN BC only", "comm20_maxlikelihood_seed42_e1_w0_bc3000"),
               ("GFN beta5 ft", "comm20_maxlikelihood_seed42_e2000_w100_b5_cos_r4_real0.5_ft")],
    "enzymes": [("GFN BC only", "enzymes_maxlikelihood_seed42_e1_w0_bc1000"),
                ("GFN TB beta1 (cos_r4_bc300)", "enzymes_maxlikelihood_seed42_cos_r4_bc300_real0.5"),
                ("GFN beta5 ft", "enzymes_maxlikelihood_seed42_e300_w100_b5_cos_r4_real0.5_ft")],
}


def fmt(x, d=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:.{d}f}"


def ratio(pairs, f):
    """mean over targets of summary[f] / source[f], targets with source[f] > 0 only."""
    v = [s[f] / src[f] for src, s in pairs if src[f] > 0]
    return float(np.mean(v)) if v else float("nan")


def row(pairs, sk):
    return {"tri": ratio(pairs, "tri"), "c4": ratio(pairs, "c4"), "mod": ratio(pairs, "mod"),
            "clust": float(np.mean([s["clust"] for _, s in pairs])),
            "s": float(np.mean([s[sk] for _, s in pairs])),
            "distinct": float(np.mean([s["distinct"] for _, s in pairs])),
            "copy_src": float(np.mean([s["copy_src"] for _, s in pairs])),
            "copy_train": float(np.mean([s["copy_train"] for _, s in pairs])),
            "dlogm": float(np.mean([s["logm"] - src["logm"] for src, s in pairs])),
            "n_targets": len(pairs)}


def gfn_target(A0, done, sa, sb, tidx):
    n = len(A0)
    deg0 = A0.sum(1).astype(int).tolist()
    key0 = L.pd_key_from_edges(L.edges_of(A0), deg0)
    iso = L.IsoIndex()
    src_cls = iso.add(A0)
    S = []
    for A in done:
        phi = L.descriptors(A)
        cls = iso.add(A)
        S.append(dict(tri=L.n_tri(A), c4=L.n_c4(A), clust=L.avg_clust(A), mod=L.modularity(A),
                      s_a=sa.score_desc(phi, n), s_b=sb.score_desc(phi, n),
                      logm=L.log_labellings(A, A.sum(1)), cls=cls, src=cls == src_cls,
                      train=L.in_train(tidx, A),
                      pd=L.pd_key_from_edges(L.edges_of(A), A.sum(1).astype(int).tolist()) == key0))
    g = lambda f: float(np.mean([x[f] for x in S]))
    return dict(N=len(S), tri=g("tri"), c4=g("c4"), clust=g("clust"), mod=g("mod"), s_a=g("s_a"),
                s_b=g("s_b"), logm=g("logm"), distinct=len({x["cls"] for x in S}) / len(S),
                copy_src=g("src"), copy_train=g("train"), pd_ok=g("pd"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs_filt/fiber_ref")
    ap.add_argument("--data-root", default="datasets")
    ap.add_argument("--runs-dir", default="runs", help="where the reference GFN runs live")
    ap.add_argument("--orca", default=None, help="ORCA binary (default: search the repo parent)")
    ap.add_argument("--datasets", default="comm20,enzymes")
    ap.add_argument("--gfn", action="append", default=[],
                    help="dataset:label=path/to/samples_test*.pkl (repeatable); replaces the "
                         "built-in GFN rows for that dataset")
    ap.add_argument("--out", default=None, help="report path (default <root>/report.md); "
                    "the json goes next to it with a .json suffix")
    a = ap.parse_args()
    gfn_runs = {d: [(lab, os.path.join(a.runs_dir, r, "samples_test.pkl")) for lab, r in v]
                for d, v in GFN_RUNS.items()}
    extra = {}
    for g in a.gfn:
        if ":" not in g or "=" not in g.split(":", 1)[1]:
            raise SystemExit(f"--gfn {g!r}: expected dataset:label=path")
        d, rest = g.split(":", 1)
        lab, path = rest.split("=", 1)
        if not os.path.exists(path):
            raise SystemExit(f"--gfn {g!r}: no file {path}")
        extra.setdefault(d, []).append((lab, path))
    gfn_runs.update(extra)
    here = os.path.dirname(os.path.abspath(__file__))
    parent = os.path.abspath(os.path.join(here, "..", "..", ".."))       # PD-complient_nn/
    cands = [a.orca] + [os.path.join(parent, p) for p in (
        "TAGG-main/src/analysis/orca/orca", "DiGress-main/src/analysis/orca/orca",
        "ConStruct-main/ConStruct/analysis/orca/orca")]
    orca = L.find_orca(cands, os.path.join(a.root, "orca_build"))
    mmd = L.MMD(orca)
    lines = ["# Degree-PD fiber: exact-sampler (MH) reference vs GFN", "",
             f"ORCA binary: {orca or 'not found / not buildable -> orbit MMD skipped'}", ""]
    J = {}
    for ds in a.datasets.split(","):
        files = sorted(glob.glob(os.path.join(a.root, ds, "t*_c*_w*.json")))
        if not files:
            lines.append(f"\n## {ds}: no task jsons under {a.root}/{ds}\n")
            continue
        T = {}
        for f in files:
            r = json.load(open(f))
            T[(r["target"], r["chain"], r["w"])] = r
        test = L.load_split(a.data_root, ds, "test")
        train = L.load_split(a.data_root, ds, "train")
        sa, sb = L.PooledScorer(train), L.SizeScorer(train)
        tidx = L.train_index(train)
        tis = sorted({t for t, c, w in T if c == 0 and w == 0 and (t, 0, 1) in T})
        any_r = T[next(iter(T))]
        betas_present = sorted({c["beta"] for c in any_r["configs"].values()})
        J[ds] = {"targets": tis, "rows": {}, "mmd": {}, "rec": {}}
        src = {t: T[(t, 0, 0)]["src"] for t in tis}
        scr = [r["scramble"] for r in T.values()]
        missing = sum((t, c, w) not in T for t in range(len(test)) for c in (0, 1) for w in (0, 1))
        lines += [f"\n## {ds}: {len(tis)} of {len(test)} test targets complete (chain 0, both w); "
                  f"{missing} task jsons missing",
                  f"\nChain: {any_r['steps']} MH proposals per config, first {any_r['burn_in']} discarded, "
                  f"recorded every {any_r['thin']} -> {(any_r['steps'] - any_r['burn_in']) // any_r['thin']} states. "
                  f"Scramble: {np.mean([s['acc'] for s in scr]):.0f} accepted beta=0 swaps, "
                  f"{np.mean([s['prop'] for s in scr]):.0f} proposals on average (max {max(s['prop'] for s in scr)}).",
                  f"Source graphs (means): triangles {np.mean([s['tri'] for s in src.values()]):.1f}, "
                  f"avg clustering {np.mean([s['clust'] for s in src.values()]):.3f}, modularity "
                  f"{np.mean([s['mod'] for s in src.values()]):.3f}, 4-cycles {np.mean([s['c4'] for s in src.values()]):.1f}, "
                  f"s_a {np.mean([s['s_a'] for s in src.values()]):.2f}, s_b {np.mean([s['s_b'] for s in src.values()]):.2f}. "
                  f"Targets with 0 source triangles / 4-cycles (left out of that ratio): "
                  f"{sum(s['tri'] == 0 for s in src.values())} / {sum(s['c4'] == 0 for s in src.values())}."]
        # GFN reference rows
        gfn = {}
        for label, p in gfn_runs.get(ds, []):
            if not os.path.exists(p):
                gfn[label] = f"missing: {p}"
                continue
            S = L.load_samples_pkl(p)
            per, roll, draws = {}, 0, {}
            rng = np.random.default_rng(0)
            for t in tis:
                if not np.array_equal((np.asarray(S["targets"][t]) != 0).astype(np.uint8), test[t]):
                    raise SystemExit(f"{p}: target {t} is not test graph {t}")
                rs = S["rollouts"][t]
                roll += len(rs)
                done = [(np.asarray(A) != 0).astype(np.uint8) for A, c in rs if c]
                if done:
                    per[t] = gfn_target(test[t], done, sa, sb, tidx)
                    draws[t] = [done[j] for j in rng.choice(len(done), 5)]
            gfn[label] = dict(per=per, completion=sum(x["N"] for x in per.values()) / max(roll, 1),
                              draws=draws)
        for sc in ("pooled7", "size6"):
            sk = SKEY[sc]
            lines += [f"\n### {ds}, scorer {SCN[sc]}",
                      "Chain 0; ratios = per-target (sample mean / source), averaged over targets. "
                      "Mixing: chain 1 (independent scramble) tri ratio, the largest per-target |tri ratio A - B|, "
                      "and the number of targets whose split-R-hat over both chains exceeds 1.1 (on s and on triangles).\n",
                      "| w | beta | tri ratio | avg clust | mod ratio | 4-cyc ratio | mean s | dlog m vs src | distinct | copy own-src | copy train | acc | tri ratio chain 1 | max abs dtri | R-hat>1.1 s / tri |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for w in (0, 1):
                for b in [0] + [x for x in betas_present if x]:
                    k = "none|0" if b == 0 else f"{sc}|{b}"
                    A = [(src[t], T[(t, 0, w)]["configs"][k]) for t in tis]
                    rA = row(A, sk)
                    B = [(src[t], T[(t, 1, w)]["configs"][k]) for t in tis if (t, 1, w) in T]
                    rB = row(B, sk) if B else None
                    dif, rs_, rt_ = [], 0, 0
                    for t in tis:
                        if (t, 1, w) not in T:
                            continue
                        x, y = T[(t, 0, w)]["configs"][k], T[(t, 1, w)]["configs"][k]
                        if src[t]["tri"] > 0:
                            dif.append(abs(x["tri"] - y["tri"]) / src[t]["tri"])
                        rs_ += L.rhat([x["tr_" + sk], y["tr_" + sk]]) > 1.1
                        rt_ += L.rhat([x["tr_tri"], y["tr_tri"]]) > 1.1
                    acc = np.mean([c["stats"]["acc"] / c["stats"]["prop"] for _, c in A])
                    rA.update(acc=float(acc), tri_chain1=rB["tri"] if rB else None,
                              max_dtri=max(dif) if dif else None, rhat_s=int(rs_), rhat_tri=int(rt_))
                    J[ds]["rows"][f"{sc}|w{w}|b{b}"] = rA
                    lines.append(f"| {w} | {b} | {fmt(rA['tri'])} | {fmt(rA['clust'])} | {fmt(rA['mod'])} | "
                                 f"{fmt(rA['c4'])} | {fmt(rA['s'], 2)} | {fmt(rA['dlogm'], 2)} | {fmt(rA['distinct'], 2)} | "
                                 f"{fmt(rA['copy_src'])} | {fmt(rA['copy_train'])} | {fmt(rA['acc'])} | "
                                 f"{fmt(rA['tri_chain1'])} | {fmt(rA['max_dtri'], 2)} | {rs_} / {rt_} of {len(B)} |")
            lines.append("| **GFN** (completed samples) | | | | | | | | | | | completion | PD-compliant | | |")
            for label, _ in gfn_runs.get(ds, []):
                g = gfn[label]
                if isinstance(g, str):
                    lines.append(f"| {label} | {g} | | | | | | | | | | | | | |")
                    continue
                P = [(src[t], g["per"][t]) for t in tis if t in g["per"]]
                if not P:
                    lines.append(f"| {label} | no completed samples | | | | | | | | | | | | | |")
                    continue
                r = row(P, sk)
                pdok = float(np.mean([x["pd_ok"] for _, x in P]))
                J[ds]["rows"][f"{sc}|{label}"] = dict(r, completion=g["completion"], pd_ok=pdok)
                lines.append(f"| {label} | | {fmt(r['tri'])} | {fmt(r['clust'])} | {fmt(r['mod'])} | {fmt(r['c4'])} | "
                             f"{fmt(r['s'], 2)} | {fmt(r['dlogm'], 2)} | {fmt(r['distinct'], 2)} | {fmt(r['copy_src'])} | "
                             f"{fmt(r['copy_train'])} | {fmt(g['completion'], 2)} ({len(P)} tgts) | {fmt(pdok)} | | |")
        # irreducibility hint
        jac = []
        for t in tis:
            if (t, 1, 0) in T:
                x = set(T[(t, 0, 0)]["configs"]["none|0"]["class_hashes"])
                y = set(T[(t, 1, 0)]["configs"]["none|0"]["class_hashes"])
                jac.append(len(x & y) / max(len(x | y), 1))
        if jac:
            lines.append(f"\nbeta=0, w=0, chain 0 vs chain 1: Jaccard overlap of the recorded isomorphism classes "
                         f"(by WL hash) per target: median {np.median(jac):.2f}, min {np.min(jac):.2f}, "
                         f"targets with overlap 0: {sum(j == 0 for j in jac)} (overlap 0 on a small fiber would "
                         f"suggest the two scrambles sit in different swap components).")
        # MMD
        keys = ["degree", "clustering", "orbit", "spectral"]
        rng = np.random.default_rng(0)
        trt = mmd(test, train)
        sub = [mmd(test, [train[j] for j in rng.choice(len(train), len(tis), replace=False)]) for _ in range(5)]
        J[ds]["mmd"]["train_vs_test"] = trt

        def cell(vals):
            v = [x for x in vals if x is not None]
            return f"{np.mean(v):.4f} +- {np.std(v):.4f}" if v else "n/a"
        lines += [f"\n### {ds}, MMD^2 vs the test split ({len(test)} graphs; TAGG kernels: gaussian_emd on degree and clustering, gaussian_tv on spectral, orbit gaussian sigma 30)",
                  f"Generated set = one sample per target ({len(tis)} graphs); mean +- std over 5 random draws. "
                  "Degree MMD of fiber samples equals the sources' by construction (degree sequences are fixed).\n",
                  "| set | degree | clustering | orbit | spectral |", "|---|---|---|---|---|",
                  f"| train vs test (all {len(train)}) | " + " | ".join(fmt(trt[k], 4) for k in keys) + " |",
                  f"| {len(tis)} random train graphs vs test | " + " | ".join(cell([d[k] for d in sub]) for k in keys) + " |"]
        if len(tis) < len(test):
            s0 = mmd(test, [test[t] for t in tis])
            lines.append("| the targets' own sources vs test | " + " | ".join(fmt(s0[k], 4) for k in keys) + " |")

        def mrow(name, getdraw):
            res = []
            for d in range(5):
                gen = [x for x in (getdraw(t, d) for t in tis) if x is not None]
                res.append(mmd(test, gen) if gen else {k: None for k in keys})
            J[ds]["mmd"][name] = {k: [x[k] for x in res] for k in keys}
            return f"| {name} | " + " | ".join(cell([x[k] for x in res]) for k in keys) + " |"
        for w in (0, 1):
            for sc in ("none", "pooled7", "size6"):
                for b in ([0] if sc == "none" else [x for x in betas_present if x]):
                    k = f"{sc}|{b}"
                    lines.append(mrow(f"MH {sc if sc != 'none' else 'any'} beta {b} w{w}",
                                      lambda t, d, k=k, w=w: L.adj_from_edges(
                                          T[(t, 0, w)]["n"], T[(t, 0, w)]["configs"][k]["draws"][d])))
        for label, _ in gfn_runs.get(ds, []):
            g = gfn[label]
            if isinstance(g, str):
                lines.append(f"| {label} | {g} | | | |")
                continue
            lines.append(mrow(label, lambda t, d, g=g: g["draws"][t][d] if t in g["draws"] else None))
        # recommendation
        lines += [f"\n### {ds}: smallest beta with tri ratio >= 0.95, own-source copy <= 5%, train copy <= 5% (chain 0)\n",
                  "| scorer | w | smallest beta, tri >= 0.95 only | smallest beta, all three | note |",
                  "|---|---|---|---|---|"]
        for sc in ("pooled7", "size6"):
            for w in (0, 1):
                rows = [(b, J[ds]["rows"][f"{sc}|w{w}|b{b}"]) for b in [0] + [x for x in betas_present if x]]
                tri_ok = [b for b, r in rows if r["tri"] >= 0.95]
                all_ok = [b for b, r in rows if r["tri"] >= 0.95 and r["copy_src"] <= 0.05 and r["copy_train"] <= 0.05]
                note = ""
                if tri_ok and (not all_ok or all_ok[0] != tri_ok[0]):
                    r = dict(rows)[tri_ok[0]]
                    note = f"conflict at beta {tri_ok[0]}: copy own-src {r['copy_src']:.3f}, train {r['copy_train']:.3f}"
                if not tri_ok:
                    note = f"best tri ratio {max(r['tri'] for _, r in rows):.3f}"
                J[ds]["rec"][f"{sc}|w{w}"] = all_ok[0] if all_ok else None
                lines.append(f"| {SCN[sc]} | {w} | {tri_ok[0] if tri_ok else 'none'} | "
                             f"{all_ok[0] if all_ok else 'none'} | {note} |")
    out = a.out or os.path.join(a.root, "report.md")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.splitext(out)[0] + ".json", "w") as f:
        json.dump(J, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("\n".join(lines))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
