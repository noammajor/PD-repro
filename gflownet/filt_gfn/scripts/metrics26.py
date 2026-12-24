"""26 metrics on the graphs of every finished fixed-budget run, against each graph's target.

    python metrics26.py --runs <dir with *_test.json + .graphs.jsonl> [--runs <dir> ...] \\
        --targets <root with <dataset>/algo3/targets.jsonl> --orca <orca binary> --out <dir>

Runs are the outputs of time_to_k.py / time_to_k_tagg.py with --fixed-budget: a run is used
when every PD of its split is done.  By default EVERY graph in a run's graphs file is scored
(--max-per-pd caps it, e.g. for a quick check).  Self-contained: numpy, scipy, networkx, gudhi, torch,
torch_geometric, and the ORCA orbit counter (orca.cpp, compiled).

Per graph, distance to its target (the original test graph of its PD):
    the 6 earlier metrics   spectrum (normalised-Laplacian spectra, mean squared difference),
                            triangles, clustering, efficiency, assortativity, modularity
                            (generated - original)
    orbit4_l2      L2 between node-averaged ORCA 4-node orbit counts, orbits 4-14 (0-3 are
                   fixed by the degree sequence and triangles)
    c4_diff        4-cycle count, generated - original: (tr A^4 - 2 sum d^2 + 2m) / 8
    portrait_jsd   network portrait divergence (Bagrow & Bollt), Jensen-Shannon, base 2
    gcd11          graphlet correlation distance on orbits 0,1,2,4,...,11 (Spearman, with
                   the usual all-ones dummy node)
    betweenness_w1 1-Wasserstein between the node betweenness distributions
    jd2k_jsd       Jensen-Shannon between the joint-degree (2K) edge distributions
    ck_l1          mean |c(k) - c_target(k)| over degrees k (average local clustering by degree)
    orc_bottleneck bottleneck distance (H0 + H1) between persistence diagrams of the
                   Ollivier-Ricci curvature edge filtration (alpha = 0.5); every graph unless
                   --orc-per-pd caps it
    ecc_w1         1-Wasserstein between eccentricity distributions (within components)
    diameter_diff  diameter, generated - original
    wavelet_tv     total variation between spectral-wavelet signatures: 12 heat-kernel
                   filters on the normalised Laplacian, per-node energy histograms (100 bins)
    orbit5_l2      L2 between node-averaged ORCA 5-node orbit counts, orbits 15-72
    wl_tv          total variation between Weisfeiler-Lehman subtree label histograms (initial
                   label = degree), averaged over depths 1 and 2; deeper labels are almost
                   unique per node, so any difference would read as 1
    kcore_w1       1-Wasserstein between the core-number distributions
    afc_w1         1-Wasserstein between augmented Forman curvatures,
                   4 - d_u - d_v + 3 t_uv + 2 q_uv (triangles and 4-cycles through each edge)
    richclub_l1    mean |phi(k) - phi_target(k)| of the rich-club coefficient; every graph has
                   the target's degree sequence, so the usual degree-preserving normalisation
                   is the same constant for all of them and is left out
    gin_l2         L2 between untrained-GIN graph embeddings (Thompson et al. 2022: 3 layers,
                   35 dims, orthogonal init, degree input, sum readout of every layer)
    communities_diff  number of Louvain communities, generated - original
    conductance_diff  mean conductance of the Louvain communities, generated - original

Per PD, over its scored graphs (diversity of the set):
    unique_frac    non-isomorphic graphs / graphs (WL buckets, then exact isomorphism)
    target_frac    graphs isomorphic to the target / graphs
    energy_gcd     Energy diversity (Velikonivtsev et al. 2024, gamma = 1) with the GCD-11
                   distance: -mean over pairs of 1 / max(D, 1e-3); all pairs up to --gcd-pairs
                   pairs, a random sample of that many beyond (column gcd_pairs says which)
    mean_gcd, min_gcd           mean / minimum pairwise GCD-11
    mean_portrait               mean pairwise portrait divergence (over --pair-sample random
                                pairs when a PD has more pairs than that)
    vendi_1, vendi_inf          Vendi score of order 1 and infinity, cosine kernel on a
                                per-graph feature (GCD-11 correlations + log mean 4/5-node orbits)

Writes <out>/<run>.per_graph.csv and <out>/<run>.per_pd.csv (one pair per run; existing ones
are reused, so an interrupted job picks up where it stopped).
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.optimize import linprog
from scipy.sparse.csgraph import shortest_path
from scipy.stats import spearmanr, wasserstein_distance

GCD_ORBITS = [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11]
SCALES = np.logspace(-1, 2, 12)
WAVE_BINS = np.linspace(0, 1, 101)
ORCA = None
GIN = None


# ----------------------------------------------------------------------------- descriptors
def orca_counts(G):
    """Per-node ORCA 5-node orbit counts (n x 73); isolated nodes get zeros."""
    n = G.number_of_nodes()
    edges = [(u, v) for u, v in G.edges() if u != v]
    if not edges:
        return np.zeros((n, 73))
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
        fh.write(f"{n} {len(edges)}\n" + "".join(f"{u} {v}\n" for u, v in edges))
        name = fh.name
    try:
        out = subprocess.check_output([ORCA, "node", "5", name, "std"]).decode()
    finally:
        os.remove(name)
    body = out[out.find("orbit counts:") + len("orbit counts:"):].strip()
    return np.array([list(map(float, r.split())) for r in body.split("\n")])


def gin_embed(G):
    import torch
    from torch_geometric.nn import GINConv
    global GIN
    if GIN is None:
        torch.manual_seed(0)
        layers = []
        for i in range(3):
            mlp = torch.nn.Sequential(torch.nn.Linear(1 if i == 0 else 35, 35), torch.nn.ReLU(),
                                      torch.nn.Linear(35, 35))
            for m in mlp:
                if isinstance(m, torch.nn.Linear):
                    torch.nn.init.orthogonal_(m.weight)
                    torch.nn.init.zeros_(m.bias)
            layers.append(GINConv(mlp, train_eps=False))
        GIN = torch.nn.ModuleList(layers).eval()
    deg = torch.tensor([[float(d)] for _, d in sorted(G.degree())])
    ei = torch.tensor([[u, v] for u, v in G.edges()] + [[v, u] for u, v in G.edges()],
                      dtype=torch.long).t().reshape(2, -1)
    h, outs = deg, []
    with torch.no_grad():
        for conv in GIN:
            h = conv(h, ei)
            outs.append(h.sum(0))
    return torch.cat(outs).numpy()


def portrait(D, n):
    """B[l, k] = number of nodes with exactly k nodes at distance l."""
    finite = np.where(np.isfinite(D), D, -1).astype(int)
    L = max(1, finite.max())
    B = np.zeros((L + 1, n + 1))
    for l in range(L + 1):
        cnt = (finite == l).sum(1)
        np.add.at(B[l], cnt, 1)
    return B


def portrait_jsd(B1, B2):
    L, K = max(len(B1), len(B2)), max(B1.shape[1], B2.shape[1])

    def joint(B):
        P = np.zeros((L, K))
        P[:B.shape[0], :B.shape[1]] = B
        P = P * np.arange(K)[None, :]          # pick a node, then one of its k nodes at distance l
        return P / P.sum()
    return jsd(joint(B1).ravel(), joint(B2).ravel())


def jsd(p, q):
    m = (p + q) / 2
    def kl(a, b):
        nz = a > 0
        return float(np.sum(a[nz] * np.log2(a[nz] / b[nz])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def ollivier_ricci(G, D, alpha=0.5):
    """kappa(u, v) = 1 - W1(m_u, m_v) for every edge; lazy random walks, hop distance."""
    kappa = {}
    for u, v in G.edges():
        su = [u] + list(G[u])
        sv = [v] + list(G[v])
        mu = np.array([alpha] + [(1 - alpha) / G.degree(u)] * (len(su) - 1))
        mv = np.array([alpha] + [(1 - alpha) / G.degree(v)] * (len(sv) - 1))
        C = D[np.ix_(su, sv)]
        a, b = len(su), len(sv)
        Aeq = np.zeros((a + b, a * b))
        for i in range(a):
            Aeq[i, i * b:(i + 1) * b] = 1
        for j in range(b):
            Aeq[a + j, j::b] = 1
        r = linprog(C.ravel(), A_eq=Aeq, b_eq=np.concatenate([mu, mv]), bounds=(0, None), method="highs")
        kappa[(u, v)] = 1.0 - r.fun
    return kappa


def orc_diagrams(G, D):
    import gudhi
    kappa = ollivier_ricci(G, D)
    st = gudhi.SimplexTree()
    for v in G.nodes():
        inc = [kappa[e] if e in kappa else kappa[(e[1], e[0])] for e in G.edges(v)]
        st.insert([v], filtration=min(inc) if inc else 0.0)
    for (u, v), k in kappa.items():
        st.insert([u, v], filtration=k)
    st.persistence(persistence_dim_max=True)
    return [st.persistence_intervals_in_dimension(d) for d in (0, 1)]


def describe(G, want_orc=False):
    n = G.number_of_nodes()
    A = nx.to_numpy_array(G, nodelist=range(n))
    deg = A.sum(1)
    m = int(deg.sum() // 2)
    A2 = A @ A
    A3 = A2 @ A
    tri_v = np.diag(A3) / 2
    d = {"n": n, "deg": deg}
    # spectrum + wavelet signature
    dd = np.where(deg > 0, deg, 1.0)
    Ln = np.eye(n) - A / np.sqrt(np.outer(dd, dd))
    lam, U = np.linalg.eigh(Ln)
    d["spec"] = lam
    U2 = U ** 2
    d["wave"] = np.concatenate([np.histogram(np.clip(U2 @ np.exp(-2 * s * lam), 0, 1), WAVE_BINS)[0] / n
                                for s in SCALES])
    # counts
    d["triangles"] = tri_v.sum() / 3
    d["c4"] = (np.trace(A2 @ A2) - 2 * (deg ** 2).sum() + 2 * m) / 8
    d["clustering"] = nx.average_clustering(G)
    with np.errstate(invalid="ignore", divide="ignore"):
        d["assortativity"] = nx.degree_assortativity_coefficient(G)
    parts = nx.community.louvain_communities(G, seed=0)
    d["modularity"] = nx.community.modularity(G, parts)
    d["communities"] = len(parts)
    cond = [nx.conductance(G, p) for p in parts if 0 < len(p) < n and nx.volume(G, p) > 0]
    d["conductance"] = float(np.mean(cond)) if cond else 0.0
    # distances
    D = shortest_path(A, unweighted=True, directed=False)
    with np.errstate(divide="ignore"):
        inv = np.where(np.isfinite(D) & (D > 0), 1.0 / D, 0.0)
    d["efficiency"] = inv.sum() / (n * (n - 1)) if n > 1 else 0.0
    d["portrait"] = portrait(D, n)
    Dm = np.where(np.isfinite(D), D, 0)
    d["ecc"] = Dm.max(1)
    d["diameter"] = Dm.max()
    d["betweenness"] = np.array(list(nx.betweenness_centrality(G).values()))
    d["kcore"] = np.array(list(nx.core_number(G).values()), float)
    # 2K, c(k), Forman, rich club
    jd = Counter()
    afc = []
    for u, v in G.edges():
        a, b = sorted((int(deg[u]), int(deg[v])))
        jd[(a, b)] += 1
        afc.append(4 - deg[u] - deg[v] + 3 * A2[u, v] + 2 * (A3[u, v] - deg[u] - deg[v] + 1))
    d["jd"] = jd
    d["afc"] = np.array(afc) if afc else np.zeros(1)
    lc = nx.clustering(G)
    ck = defaultdict(list)
    for v in range(n):
        ck[int(deg[v])].append(lc[v])
    d["ck"] = {k: float(np.mean(x)) for k, x in ck.items()}
    d["richclub"] = nx.rich_club_coefficient(G, normalized=False) if m > 0 else {}
    # WL subtree labels at depths 1 and 2 (the depth-0 label is the degree, fixed)
    h = nx.weisfeiler_lehman_subgraph_hashes(G, iterations=2)
    d["wl"] = [Counter(lab[i] for lab in h.values() if len(lab) > i) for i in (0, 1)]
    # orbits, GCD, GIN
    O = orca_counts(G)
    d["orbit4"] = O[:, 4:15].mean(0)
    d["orbit5"] = O[:, 15:73].mean(0)
    d["orbit_all"] = O.mean(0)
    X = np.vstack([O[:, GCD_ORBITS], np.ones(len(GCD_ORBITS))])
    with np.errstate(invalid="ignore", divide="ignore"):
        R = spearmanr(X).statistic if X.shape[0] > 2 else np.eye(len(GCD_ORBITS))
    R = np.nan_to_num(np.atleast_2d(R))
    d["gcd"] = R[np.triu_indices(len(GCD_ORBITS), 1)]
    d["gin"] = gin_embed(G)
    if want_orc:
        d["orc"] = orc_diagrams(G, D)
    return d


# ----------------------------------------------------------------------------- comparisons
def w1(a, b):
    return float(wasserstein_distance(a, b)) if len(a) and len(b) else 0.0


def dict_l1(a, b):
    keys = set(a) | set(b)
    return float(np.mean([abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys])) if keys else 0.0


def counter_tv(a, b):
    sa, sb = sum(a.values()) or 1, sum(b.values()) or 1
    return 0.5 * sum(abs(a.get(k, 0) / sa - b.get(k, 0) / sb) for k in set(a) | set(b))


def compare(g, o):
    keys = sorted(set(g["jd"]) | set(o["jd"]))
    p = np.array([g["jd"].get(k, 0) for k in keys], float)
    q = np.array([o["jd"].get(k, 0) for k in keys], float)
    r = {"spectrum": float(np.mean((g["spec"] - o["spec"]) ** 2)),
         "triangles": g["triangles"] - o["triangles"],
         "clustering": g["clustering"] - o["clustering"],
         "efficiency": g["efficiency"] - o["efficiency"],
         "assortativity": g["assortativity"] - o["assortativity"],
         "modularity": g["modularity"] - o["modularity"],
         "orbit4_l2": float(np.linalg.norm(g["orbit4"] - o["orbit4"])),
         "c4_diff": g["c4"] - o["c4"],
         "portrait_jsd": portrait_jsd(g["portrait"], o["portrait"]),
         "gcd11": float(np.linalg.norm(g["gcd"] - o["gcd"])),
         "betweenness_w1": w1(g["betweenness"], o["betweenness"]),
         "jd2k_jsd": jsd(p / p.sum(), q / q.sum()) if p.sum() and q.sum() else 0.0,
         "ck_l1": dict_l1(g["ck"], o["ck"]),
         "orc_bottleneck": "",
         "ecc_w1": w1(g["ecc"], o["ecc"]),
         "diameter_diff": g["diameter"] - o["diameter"],
         "wavelet_tv": 0.5 * float(np.abs(g["wave"] - o["wave"]).sum()) / len(SCALES),
         "orbit5_l2": float(np.linalg.norm(g["orbit5"] - o["orbit5"])),
         "wl_tv": float(np.mean([counter_tv(a, b) for a, b in zip(g["wl"], o["wl"])])),
         "kcore_w1": w1(g["kcore"], o["kcore"]),
         "afc_w1": w1(g["afc"], o["afc"]),
         "richclub_l1": dict_l1(g["richclub"], o["richclub"]),
         "gin_l2": float(np.linalg.norm(g["gin"] - o["gin"])),
         "communities_diff": g["communities"] - o["communities"],
         "conductance_diff": g["conductance"] - o["conductance"]}
    if "orc" in g and "orc" in o:
        import gudhi
        r["orc_bottleneck"] = sum(gudhi.bottleneck_distance(a, b) for a, b in zip(g["orc"], o["orc"]))
    return r


def iso_classes(Gs):
    buckets = defaultdict(list)
    label = []
    for G in Gs:
        b = buckets[nx.weisfeiler_lehman_graph_hash(G, iterations=4)]
        for j, H in b:
            if nx.is_isomorphic(G, H):
                label.append(j)
                break
        else:
            b.append((len(label), G))
            label.append(len(label))
    return label


def vendi(F):
    F = F / np.maximum(np.linalg.norm(F, axis=1, keepdims=True), 1e-12)
    # the nonzero eigenvalues of F F^T / N equal those of F^T F / N, which is only d x d
    lam = np.linalg.eigvalsh(F.T @ F / len(F))
    lam = lam[lam > 1e-12]
    return float(np.exp(-np.sum(lam * np.log(lam)))), float(1.0 / lam.max())


def read_lines(path, offsets):
    out = []
    with open(path, "rb") as fh:
        for off in offsets:
            fh.seek(off)
            out.append(json.loads(fh.readline()))
    return out


def score_chunk(job):
    """Per-graph metrics for one chunk of one PD's graphs -> (run, PD, chunk start, rows, features).
    Only the few features the set metrics need are returned per graph."""
    run, i, target, gfile, start, offsets, orc_n = job
    G0 = nx.empty_graph(target["n"])
    G0.add_edges_from(map(tuple, target["edges"]))
    o = describe(G0, want_orc=orc_n is None or start < orc_n)
    rows, gcd, orb, por = [], [], [], []
    for k, r in enumerate(read_lines(gfile, offsets)):
        j = start + k
        G = nx.empty_graph(r["n"])
        G.add_edges_from(map(tuple, r["edges"]))
        g = describe(G, want_orc=orc_n is None or j < orc_n)
        rows.append({"target": i, "graph": j, **compare(g, o)})
        gcd.append(g["gcd"])
        orb.append(np.log1p(g["orbit_all"]))
        por.append(g["portrait"])
    return run, i, start, rows, (gcd, orb, por)


def score_set(job):
    """Diversity of one PD's whole set -> (run, per-PD row).  Isomorphism classes are exact over
    every graph.  Pairwise GCD-11 statistics use all pairs up to --gcd-pairs pairs and a uniform
    random sample of that many pairs beyond (min_gcd is then 0 if the set has an isomorphic
    duplicate, else the sample minimum); portrait divergence uses --pair-sample pairs."""
    run, i, target, gfile, offsets, gcd, orb, por, pair_sample, gcd_pairs = job
    G0 = nx.empty_graph(target["n"])
    G0.add_edges_from(map(tuple, target["edges"]))
    Gs = []
    for r in read_lines(gfile, offsets):
        G = nx.empty_graph(r["n"])
        G.add_edges_from(map(tuple, r["edges"]))
        Gs.append(G)
    N = len(Gs)
    pd = {"target": i, "n_graphs": N}
    if N >= 1:
        lab = iso_classes(Gs + [G0])
        pd["unique_frac"] = len(set(lab[:N])) / N
        pd["target_frac"] = sum(l == lab[N] for l in lab[:N]) / N
    del Gs
    if N >= 2:
        Gc = np.asarray(gcd)
        P = N * (N - 1) // 2
        rng = np.random.default_rng(i)
        if P <= gcd_pairs:
            s_inv = s_d = 0.0
            mn = np.inf
            step = max(1, int(2e7 // (N * Gc.shape[1])))      # keep each block about 160 MB
            for a in range(0, N, step):
                D = np.sqrt(((Gc[a:a + step, None, :] - Gc[None, :, :]) ** 2).sum(-1))
                rr, cc = np.nonzero(np.arange(a, a + len(D))[:, None] < np.arange(N)[None, :])
                dv = D[rr, cc]
                if len(dv):
                    s_inv += float((1.0 / np.maximum(dv, 1e-3)).sum())
                    s_d += float(dv.sum())
                    mn = min(mn, float(dv.min()))
            pd["energy_gcd"], pd["mean_gcd"], pd["min_gcd"] = -s_inv / P, s_d / P, mn
            pd["gcd_pairs"] = "all"
        else:
            s_inv = s_d = 0.0
            mn = np.inf
            for _ in range(int(gcd_pairs // 1_000_000)):
                a = rng.integers(0, N, 1_000_000)
                b = (a + rng.integers(1, N, 1_000_000)) % N
                dv = np.sqrt(((Gc[a] - Gc[b]) ** 2).sum(-1))
                s_inv += float((1.0 / np.maximum(dv, 1e-3)).sum())
                s_d += float(dv.sum())
                mn = min(mn, float(dv.min()))
            n = int(gcd_pairs // 1_000_000) * 1_000_000
            pd["energy_gcd"], pd["mean_gcd"] = -s_inv / n, s_d / n
            pd["min_gcd"] = 0.0 if pd.get("unique_frac", 1) < 1 else mn
            pd["gcd_pairs"] = n
        if P <= pair_sample:
            pairs = [(a, b) for a in range(N) for b in range(a + 1, N)]
        else:
            a = rng.integers(0, N, pair_sample)
            b = (a + rng.integers(1, N, pair_sample)) % N
            pairs = list(zip(a, b))
        pd["mean_portrait"] = float(np.mean([portrait_jsd(por[a], por[b]) for a, b in pairs]))
        pd["vendi_1"], pd["vendi_inf"] = vendi(np.hstack([Gc, np.asarray(orb)]))
    return run, pd


def init_worker(orca):
    global ORCA
    ORCA = orca


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", action="append", required=True, help="dir with *_test.json; repeatable")
    ap.add_argument("--targets", required=True, help="root with <dataset>/algo3/targets.jsonl")
    ap.add_argument("--orca", required=True, help="compiled ORCA binary")
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", nargs="+", default=["comm20", "enzymes", "planar", "sbm"])
    ap.add_argument("--max-per-pd", type=int, default=None, help="default: every graph")
    ap.add_argument("--orc-per-pd", type=int, default=None, help="default: every graph")
    ap.add_argument("--pair-sample", type=int, default=100_000,
                    help="mean pairwise portrait divergence over at most this many random pairs per PD")
    ap.add_argument("--gcd-pairs", type=int, default=50_000_000,
                    help="pairwise GCD-11 statistics over all pairs up to this many, a random sample beyond")
    ap.add_argument("--chunk", type=int, default=1000, help="graphs per per-graph job")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--max-targets", type=int, default=None, help="only the first N PDs (for a check)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = []
    for d in a.runs:
        for f in sorted(Path(d).glob("*_test.json")):
            m = re.match(r"(\w+?)_(cpsat|gfn|algo3|tagg)_(\w+?)_t([\d.]+)_test\.json", f.name)
            if not m or m.group(1) not in a.datasets:
                continue
            meta = json.load(open(f))
            g = f.with_name(f.name.replace(".json", ".graphs.jsonl"))
            if meta.get("targets_done") != meta.get("n_targets") or not g.exists():
                print(f"[metrics] skip {f.name}: not finished or no graphs file", flush=True)
                continue
            runs.append((m.group(1), f.stem.replace("_test", ""), g))
    print(f"[metrics] {len(runs)} finished runs: {', '.join(r[1] for r in runs)}", flush=True)

    # phase 1: per-graph metrics, in chunks of at most --chunk graphs, all runs in one queue;
    # each chunk reads its own lines of the graphs file
    chunks, sets, total = [], {}, 0
    for ds, name, gfile in runs:
        if (out / f"{name}.per_graph.csv").exists() and (out / f"{name}.per_pd.csv").exists():
            print(f"[metrics] {name}: already done", flush=True)
            continue
        T = {t["target"]: t for t in map(json.loads, open(Path(a.targets) / ds / "algo3" / "targets.jsonl"))}
        offs = defaultdict(list)
        with open(gfile, "rb") as fh:
            pos = 0
            for line in fh:
                if line.endswith(b"\n"):           # a last line still being written is skipped
                    i = json.loads(line)["target"]
                    if a.max_per_pd is None or len(offs[i]) < a.max_per_pd:
                        offs[i].append(pos)
                pos += len(line)
        pds = sorted(T)[:a.max_targets] if a.max_targets else sorted(T)
        for i in pds:
            sets[(name, i)] = (T[i], str(gfile), offs[i])
            total += len(offs[i])
            for c in range(0, max(1, len(offs[i])), a.chunk):
                chunks.append((name, i, T[i], str(gfile), c, offs[i][c:c + a.chunk], a.orc_per_pd))
    chunks.sort(key=lambda j: -len(j[5]))
    print(f"[metrics] {len(chunks)} chunks over {len(sets)} (run, PD) sets, {total:,} graphs", flush=True)

    rows = defaultdict(list)
    feats = defaultdict(dict)                       # (run, PD) -> {chunk start: features}
    pdrows = defaultdict(list)
    left = Counter(name for name, _ in sets)
    with Pool(a.procs, initializer=init_worker, initargs=(a.orca,)) as pool:
        for k, (name, i, start, rr, f) in enumerate(pool.imap_unordered(score_chunk, chunks), 1):
            rows[name] += rr
            feats[(name, i)][start] = f
            if k % 200 == 0 or k == len(chunks):
                print(f"[metrics] per-graph: {k}/{len(chunks)} chunks", flush=True)
        # phase 2: diversity of each PD's whole set
        jobs = []
        for (name, i), (target, gfile, offs) in sets.items():
            parts = [feats[(name, i)][c] for c in sorted(feats[(name, i)])]
            gcd = [x for p in parts for x in p[0]]
            orb = [x for p in parts for x in p[1]]
            por = [x for p in parts for x in p[2]]
            jobs.append((name, i, target, gfile, offs, gcd, orb, por, a.pair_sample, a.gcd_pairs))
        feats.clear()
        jobs.sort(key=lambda j: -len(j[4]))
        for name, pd in pool.imap_unordered(score_set, jobs):
            pdrows[name].append(pd)
            left[name] -= 1
            if left[name]:
                continue
            pg, pp = out / f"{name}.per_graph.csv", out / f"{name}.per_pd.csv"
            R = sorted(rows.pop(name), key=lambda r: (r["target"], r["graph"]))
            for path, RR in ((pg, R), (pp, sorted(pdrows.pop(name), key=lambda r: r["target"]))):
                cols = sorted({k for r in RR for k in r}, key=lambda k: (k not in ("target", "graph", "n_graphs"), k))
                tmp = path.with_suffix(".tmp")
                with open(tmp, "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=cols)
                    w.writeheader()
                    w.writerows(RR)
                tmp.replace(path)
            print(f"[metrics] {name}: done -> {pg.name}, {pp.name}", flush=True)


if __name__ == "__main__":
    main()
