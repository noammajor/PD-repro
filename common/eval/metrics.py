"""Uniform metrics for every sample file under the outputs tree -> results/metrics.csv.

    python -m eval.metrics --outputs outputs --data-root datasets --results results

The metrics protocol behind the paper's tables. Instead of a manifest, every directory under --outputs that holds a pointer file SAMPLES is one row.
The row's method / dataset / variant come from the path, outputs/<method>/<dataset>[/<variant>]
(dataset falls back to DATASET= in run_config.txt). timing.json next to SAMPLES gives the time columns.

SAMPLES (written by every run_*.sh) -- any of these layouts:
    path=<sample file>          key=value lines; optional keys: targets_jsonl=, returned_only=1
    format=<format>
  or two lines "<path>" / "<format>", or one line "<path> <format>". A relative path is taken
  relative to the SAMPLES file's directory (then to the repro root).
Formats: gfn_pkl, gfn_labeled_pkl, pdc_pkl, tagg_npz, digress_txt, ttk_jsonl, bench_jsonl, nls_pairs
(aliases: gfn, pdc, pd_construct, tagg, digress, construct, ttk, bench, nls).

Protocol:
  * samples: at most CAP = 10 per target, in file order (all of them for unconditional models).
    A dead end counts as a sample that is not completed. Exact samplers (CP-SAT, Algorithm 3) store
    only the graphs they returned (failed attempts return nothing), so their rates are over returned
    graphs ("denominator": "returned graphs").
  * per-sample: exact degree sequence, exact edge count, exact degree-filtration PD (eval.pdutils
    .is_compliant = pd_construct.pd_utils.is_compliant), over all samples, each against its own target.
  * MMD^2 to the TEST split, TAGG's kernels per dataset (baselines/tagg/src/main.py):
      comm20, enzymes, tree, lobster, grid (Comm20SamplingMetrics, compute_emd=True):
          degree gaussian_emd s=1, clustering gaussian_emd s=0.1 (100 bins, scale 100),
          orbit gaussian s=30 (ORCA 4-node orbits / n, not normalised)
      planar, sbm (compute_emd=False):
          degree gaussian_tv s=1, clustering gaussian_tv s=0.1, orbit gaussian_tv s=30 (not normalised)
      spectral (all datasets): the CORRECTED gaussian_tv s=1 on 200-bin normalised-Laplacian spectra.
    Generated set: conditional methods -> one random completed sample per target (targets with >= 1
    completed sample); unconditional -> min(n_test, pool) random samples without replacement.
    Mean +- std over 5 draws, numpy seed 0. train-vs-test reference per dataset, same kernels.
    mmd_all_*: the same over ALL samples, completed or not (a PD-GFN dead end enters as its forced
    completion stored in the pickle; a diffusion sample that misses the diagram as its output graph).
  * VUN / validity / uniqueness / novelty, up to isomorphism (WL-hash buckets + VF2++):
      validity  = completed and valid / ALL samples (planar: planar & connected; tree: is tree;
                  lobster: TAGG is_lobster_graph; grid: TAGG is_grid_graph; sbm: TAGG is_sbm_graph,
                  needs graph_tool -> run in the tagg env via --sbm-python; comm20 / enzymes: no
                  validity notion -> empty)
      uniqueness = distinct completed / completed; novelty = completed not iso to train / completed
      VUN = completed, valid (if defined), first of its iso class, not in train / ALL samples
    same_as_source_frac / iso_to_train_frac / distinct_within_diagram (distinct / completed per
    target, averaged) / distinct_per_target_mean / spectral_dist_to_target (mean squared difference
    of sorted normalised-Laplacian spectra to the target, completed samples with the target's n).
  * molecules (qm9): no graph MMD. DiGress validity / relaxed validity / uniqueness / novelty vs the
    train SMILES (eval.mol_metrics), FCD (fcd_torch or fcd) and NSPDK MMD (eden) vs the test
    molecules when the package is importable, else "package missing: <name>".
  * time: from timing.json (seconds_per_sample as the method measured it; seconds_per_compliant =
    timing.json's value if given, else seconds_per_sample / pd_compliance).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import platform
import shlex
import shutil
import subprocess as sp
import sys
import tempfile
import time
import traceback
import types
import warnings

import networkx as nx
import numpy as np

from . import pdutils

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
REPRO = os.path.dirname(os.path.dirname(HERE))
CAP = 10
N_DRAWS = 5
DATASETS = ("comm20", "enzymes", "planar", "sbm", "tree", "lobster", "qm9", "grid", "ego", "proteins")
TV_DATASETS = {"planar", "sbm"}
RETURNED_ONLY_FORMATS = {"ttk_jsonl", "bench_jsonl", "nls_pairs"}
FORMAT_ALIASES = {"gfn": "gfn_pkl", "gfn_labeled": "gfn_labeled_pkl", "pdc": "pdc_pkl", "pd_construct": "pdc_pkl",
                  "tagg": "tagg_npz", "digress": "digress_txt", "construct": "digress_txt", "ttk": "ttk_jsonl",
                  "bench": "bench_jsonl", "nls": "nls_pairs"}


# =============================================================================================
# loaders: every format -> list of groups {"target": adj|None, "samples": [(adj, completed, mol)]}
# =============================================================================================
class _U(pickle.Unpickler):
    def find_class(self, m, n):
        if m.startswith("numpy._core"):
            try:
                import numpy._core  # noqa: F401  (numpy >= 2 has it)
            except ImportError:
                m = "numpy.core" + m[len("numpy._core"):]
        return super().find_class(m, n)


def load_pkl(p):
    with open(p, "rb") as f:
        return _U(f).load()


def B(a):
    return np.asarray(a) != 0


def from_edges(n, edges):
    A = np.zeros((n, n), dtype=bool)
    for u, v in edges:
        if u != v:
            A[u, v] = A[v, u] = True
    return A


def from_nx(G):
    return nx.to_numpy_array(G, nodelist=sorted(G.nodes())) != 0


def load_gfn_pkl(path, **_):
    """PD-GFN samples. A dead end's graph for the all-samples MMD is its FORCED completion (topo_gfn.sample:
    the missing edges placed with the MDP's rules relaxed, breaking as few as possible), stored in the
    pickle; "breaks" = forced edges, degree violations, missed diagram points."""
    S = load_pkl(path)
    F = S.get("forced") or [[None] * len(rs) for rs in S["rollouts"]]
    out = []
    for t, rs, fs in zip(S["targets"], S["rollouts"], F):
        smp, fin, brk = [], [], []
        for (a, c), f in list(zip(rs, fs))[:CAP]:
            smp.append((B(a), bool(c), None))
            if c or not isinstance(f, dict) or f.get("adj") is None:
                fin.append(B(a))
            else:
                fin.append(B(f["adj"]))
                brk.append({k: f.get(k) for k in ("forced_edges", "degree_violations", "pd_miss_h0", "pd_miss_h1",
                                                  "pd_exact")})
        out.append({"target": B(t), "samples": smp, "finished": fin, "breaks": brk})
    return out


def load_gfn_labeled_pkl(path, **_):
    """samples_test_labeled*.pkl: details (atom, bond) per rollout; targets and completed flags from
    the unlabelled samples_test.pkl next to it (the labeller's input, same order)."""
    S = load_pkl(path)
    U = load_pkl(os.path.join(os.path.dirname(path), "samples_test.pkl"))
    out = []
    for t, dets, rs in zip(U["targets"], S["details"], U["rollouts"]):
        out.append({"target": B(t), "samples": [(B(x["bond"]), bool(c), (np.asarray(x["atom"]), np.asarray(x["bond"]),
                                                                        x.get("charge")))
                                                for x, (_, c) in list(zip(dets, rs))[:CAP]]})
    return out


def load_pdc_pkl(path, **_):
    S = load_pkl(path)
    out = []
    for i, (t, rs) in enumerate(zip(S["targets"], S["rollouts"])):
        dets = S.get("details", [[None] * len(rs)] * len(S["targets"]))[i]
        smp = []
        for (a, c), x in list(zip(rs, dets))[:CAP]:
            mol = None
            if isinstance(x, dict) and "atom" in x and "bond" in x:
                mol = (np.asarray(x["atom"]), np.asarray(x["bond"]), x.get("charge"))
            smp.append((B(a), bool(c), mol))
        out.append({"target": B(t), "samples": smp})
    return out


def load_tagg_npz(path, test=None, **_):
    z = np.load(path, allow_pickle=True)
    adjs = [B(z[k]) for k in z.files]
    k, r = divmod(len(adjs), len(test))
    if k == 0 or r:
        raise ValueError(f"{len(adjs)} samples not a multiple of {len(test)} test targets")
    return [{"target": test[i], "samples": [(adjs[i * k + j], True, None) for j in range(min(k, CAP))]}
            for i in range(len(test))]


def load_digress_txt(path, **_):
    """ConStruct / DiGress generated_samples_rank*.txt (N=, X:, [charges:], E: blocks)."""
    graphs, lines = [], open(path).read().splitlines()
    i = 0
    while i < len(lines):
        if lines[i].startswith("N="):
            n = int(lines[i][2:])
            j = i + 1
            while j < len(lines) and not lines[j].startswith("E:"):
                j += 1
            E = np.array([[int(float(v)) for v in lines[j + 1 + r].split()] for r in range(n)]).reshape(n, n)
            graphs.append(E != 0)
            i = j + 1 + n
        else:
            i += 1
    return [{"target": None, "samples": [(A, True, None) for A in graphs]}]


def load_nls_pairs(path, **_):
    P = load_pkl(path)
    return [{"target": from_nx(x["source"]),
             "samples": [(from_nx(x["generated"]), True, None)] if x.get("generated") is not None else []}
            for x in P]


def load_bench_jsonl(path, targets_jsonl=None, **_):
    T = {}
    for line in open(targets_jsonl or os.path.join(os.path.dirname(path), "targets.jsonl")):
        x = json.loads(line)
        T[x["target"]] = from_edges(x["n"], x["edges"])
    G = {t: [] for t in T}
    for line in open(path):
        try:
            x = json.loads(line)
        except json.JSONDecodeError:
            continue
        if len(G[x["target"]]) < CAP:
            G[x["target"]].append((from_edges(x["n"], x["edges"]), True, None))
    return [{"target": T[t], "samples": G[t]} for t in sorted(T)]


def load_ttk_jsonl(path, test=None, **_):
    """topo_gfn.time_to_k --save-graphs output; "target" = index into the test split. Targets that
    were not run (--max-targets) are left out."""
    G = {}
    for line in open(path):
        try:
            x = json.loads(line)
        except json.JSONDecodeError:
            continue
        t = x["target"]
        G.setdefault(t, [])
        if len(G[t]) < CAP:
            A = from_edges(x["n"], x["edges"])
            if A.shape != test[t].shape:
                raise ValueError(f"target {t}: n={A.shape[0]} vs test graph n={test[t].shape[0]}")
            G[t].append((A, True, None))
    # time_to_k.json next to it lists every target that was run, including those with no graph
    js = path[:-len(".graphs.jsonl")] + ".json" if path.endswith(".graphs.jsonl") else None
    ran = sorted(G)
    if js and os.path.isfile(js):
        try:
            ran = sorted({int(p["target"]) for p in json.load(open(js)).get("per_target", [])} | set(G))
        except Exception:
            pass
    return [{"target": test[i], "samples": G.get(i, [])} for i in ran]


LOADERS = {"gfn_pkl": load_gfn_pkl, "gfn_labeled_pkl": load_gfn_labeled_pkl, "pdc_pkl": load_pdc_pkl,
           "tagg_npz": load_tagg_npz, "digress_txt": load_digress_txt, "nls_pairs": load_nls_pairs,
           "bench_jsonl": load_bench_jsonl, "ttk_jsonl": load_ttk_jsonl}


def _torch_load(path):
    import torch
    try:
        return torch.load(path, weights_only=False)
    except TypeError:
        return torch.load(path)


def load_split(data_root, dataset, split):
    """<data>/<dataset>/processed/<split>.pt (shared-split format) -> bool adjacencies, index order."""
    data, slices = _torch_load(os.path.join(data_root, dataset, "processed", f"{split}.pt"))
    out = []
    for i in range(slices["x"].shape[0] - 1):
        n = int(slices["x"][i + 1] - slices["x"][i])
        es, ee = int(slices["edge_index"][i]), int(slices["edge_index"][i + 1])
        A = np.zeros((n, n), dtype=bool)
        for u, v in data["edge_index"][:, es:ee].numpy().T:
            if u != v:
                A[u, v] = A[v, u] = True
        out.append(A)
    return out


def load_mol_split(data_root, dataset, split):
    """Typed split (prep/prepare_qm9.py) -> items with atom / charge / bond, vertices relabelled by
    ascending degree exactly as pd_construct.data.load_split does (DiGress's relaxed-validity
    procedure depends on the bond order, so the numbering matters)."""
    data, slices = _torch_load(os.path.join(data_root, dataset, "processed", f"{split}.pt"))
    xs, es = slices["x"].tolist(), slices["edge_index"].tolist()
    has_charge = "charge" in data
    items = []
    for i in range(len(xs) - 1):
        n = xs[i + 1] - xs[i]
        ei = data["edge_index"][:, es[i]:es[i + 1]].numpy()
        A = np.zeros((n, n), dtype=bool)
        A[ei[0], ei[1]] = True
        A = A | A.T
        np.fill_diagonal(A, False)
        Bo = np.zeros((n, n), dtype=np.int64)
        Bo[ei[0], ei[1]] = data["edge_attr"][es[i]:es[i + 1]].numpy()
        Bo = np.maximum(Bo, Bo.T)
        perm = np.argsort(A.sum(1), kind="stable")
        atom = data["atom"][xs[i]:xs[i + 1]].numpy()[perm]
        charge = data["charge"][xs[i]:xs[i + 1]].numpy()[perm] if has_charge else None
        items.append(types.SimpleNamespace(adj=A[np.ix_(perm, perm)], atom=atom, charge=charge,
                                           bond=Bo[np.ix_(perm, perm)]))
    return items


# =============================================================================================
# MMD (TAGG kernels), self-contained
# =============================================================================================
def _pad(x, y):
    L = max(len(x), len(y))
    return np.pad(np.asarray(x, float), (0, L - len(x))), np.pad(np.asarray(y, float), (0, L - len(y)))


def k_gauss_emd(x, y, sigma=1.0, scale=1.0):
    x, y = _pad(x, y)
    e = float(np.abs(np.cumsum(x) - np.cumsum(y)).sum() / scale)
    return np.exp(-e * e / (2 * sigma * sigma))


def k_gauss_tv(x, y, sigma=1.0):
    x, y = _pad(x, y)
    d = np.abs(x - y).sum() / 2.0
    return np.exp(-d * d / (2 * sigma * sigma))


def k_gauss(x, y, sigma=1.0):
    x, y = _pad(x, y)
    d = np.linalg.norm(x - y)
    return np.exp(-d * d / (2 * sigma * sigma))


def mmd2(S1, S2, k, is_hist=True):
    if is_hist:
        S1 = [s / (s.sum() + 1e-6) for s in S1]
        S2 = [s / (s.sum() + 1e-6) for s in S2]

    def disc(a, b):
        return sum(k(x, y) for x in a for y in b) / (len(a) * len(b))
    return float(disc(S1, S1) + disc(S2, S2) - 2 * disc(S1, S2))


def orca_vec(A, orca):
    G = nx.from_numpy_array(A.astype(np.uint8))
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(f"{G.number_of_nodes()} {G.number_of_edges()}\n")
        for u, v in G.edges():
            f.write(f"{u} {v}\n")
        fn = f.name
    try:
        out = sp.check_output([orca, "node", "4", fn, "std"]).decode()
    finally:
        os.remove(fn)
    idx = out.find("orbit counts:") + len("orbit counts:") + 2
    rows = [list(map(int, r.strip().split(" "))) for r in out[idx:].strip("\n").split("\n")]
    return np.array(rows).sum(0) / G.number_of_nodes()


def find_orca(build_dir=None):
    """ORCA (TAGG's copy, src/analysis/orca) is compiled from eval/orca/orca.cpp at first use."""
    src = os.path.join(HERE, "orca", "orca.cpp")
    tri = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=bool)
    dirs = [os.path.join(HERE, "orca")] + ([build_dir] if build_dir else []) + \
           [os.path.join(tempfile.gettempdir(), f"repro_orca_{os.getuid() if hasattr(os, 'getuid') else 0}")]
    for d in dirs:
        c = os.path.join(d, "orca_bin")
        if os.path.isfile(c) and os.access(c, os.X_OK):
            try:
                orca_vec(tri, c)
                return c, f"binary {c}"
            except Exception:
                pass
    if not os.path.isfile(src):
        return None, f"no ORCA source at {src}"
    import glob
    conda_cxx = sorted(glob.glob(os.path.join(sys.prefix, "bin", "*-g++")) + glob.glob(os.path.join(sys.prefix, "bin", "*-c++")))
    cxx = [c for c in [os.environ.get("CXX")] + conda_cxx + ["g++", "c++", "clang++"] if c and shutil.which(c)]
    if not cxx:
        return None, "ORCA not built: no C++ compiler (set CXX or install g++)"
    err = ""
    for d in dirs:
        try:
            os.makedirs(d, exist_ok=True)
            out = os.path.join(d, "orca_bin")
            sp.check_call([cxx[0], "-O2", "-std=c++11", "-o", out, src], stdout=sp.DEVNULL, stderr=sp.PIPE)
            orca_vec(tri, out)
            return out, f"compiled {src} -> {out} ({cxx[0]})"
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
    return None, f"ORCA build failed: {err}"


class MMD:
    def __init__(self, dataset, orca):
        self.ds, self.orca, self.cache = dataset, orca, {}
        self.emd = dataset not in TV_DATASETS
        self.kernel = ("TAGG compute_emd=True: degree gaussian_emd s1, clustering gaussian_emd s0.1 (scale 100), "
                       "orbit gaussian s30; spectral gaussian_tv s1 (corrected)") if self.emd else \
                      ("TAGG compute_emd=False: degree gaussian_tv s1, clustering gaussian_tv s0.1, orbit gaussian_tv s30; "
                       "spectral gaussian_tv s1 (corrected)")

    def feats(self, A):
        key = (len(A), np.packbits(A).tobytes())
        if key not in self.cache:
            G = nx.from_numpy_array(A.astype(np.uint8))
            deg = np.array(nx.degree_histogram(G), dtype=float)
            clu = np.histogram(list(nx.clustering(G).values()), bins=100, range=(0.0, 1.0))[0].astype(float)
            try:
                from scipy.linalg import eigvalsh
                e = eigvalsh(nx.normalized_laplacian_matrix(G).todense())
            except Exception:
                e = np.zeros(len(A))
            spec = np.histogram(e, bins=200, range=(-1e-5, 2))[0].astype(float)
            spec = spec / max(spec.sum(), 1e-12)
            o = None
            if self.orca and G.number_of_nodes() and G.number_of_edges():
                try:
                    o = orca_vec(A, self.orca)
                except Exception:
                    o = None
            self.cache[key] = (deg, clu, spec, o)
        return self.cache[key]

    def __call__(self, ref, gen):
        F = [self.feats(A) for A in ref]
        G = [self.feats(A) for A in gen]
        if self.emd:
            r = {"degree": mmd2([f[0] for f in F], [g[0] for g in G], k_gauss_emd),
                 "clustering": mmd2([f[1] for f in F], [g[1] for g in G], lambda x, y: k_gauss_emd(x, y, 0.1, 100))}
            ko = lambda x, y: k_gauss(x, y, 30.0)  # noqa: E731
        else:
            r = {"degree": mmd2([f[0] for f in F], [g[0] for g in G], k_gauss_tv),
                 "clustering": mmd2([f[1] for f in F], [g[1] for g in G], lambda x, y: k_gauss_tv(x, y, 0.1))}
            ko = lambda x, y: k_gauss_tv(x, y, 30.0)  # noqa: E731
        r["spectral"] = mmd2([f[2] for f in F], [g[2] for g in G], k_gauss_tv)
        r["orbit"] = (mmd2([f[3] for f in F], [g[3] for g in G], ko, is_hist=False)
                      if all(f[3] is not None for f in F + G) else None)
        return r


# =============================================================================================
# isomorphism, validity, spectra
# =============================================================================================
class IsoIndex:
    """Isomorphism classes: bucket by (n, m, WL hash), exact VF2++ inside a bucket."""

    def __init__(self):
        self.b, self.n = {}, 0

    def cls(self, A, add=True):
        G = nx.from_numpy_array(A.astype(np.uint8))
        key = (len(A), int(A.sum()) // 2, nx.weisfeiler_lehman_graph_hash(G, iterations=3))
        for cid, R in self.b.get(key, []):
            if nx.vf2pp_is_isomorphic(G, R):
                return cid
        if not add:
            return None
        self.b.setdefault(key, []).append((self.n, G))
        self.n += 1
        return self.n - 1


def is_lobster(G):
    if not nx.is_tree(G):
        return False
    G = G.copy()
    for _ in range(2):
        G.remove_nodes_from([n for n, d in G.degree() if d == 1])
    nn = len(G.nodes())
    one = [d for _, d in G.degree() if d == 1]
    two = [d for _, d in G.degree() if d == 2]
    return (sum(one) == 2 and sum(two) == 2 * (nn - 2)) or (sum(one) == 0 and sum(two) == 0)


_GRIDS = None


def is_grid(G):
    global _GRIDS
    if _GRIDS is None:
        _GRIDS = {}
        for i in range(2, 20):
            for j in range(2, 20):
                g = nx.grid_2d_graph(i, j)
                _GRIDS.setdefault(g.number_of_nodes(), []).append(g)
    return any(nx.faster_could_be_isomorphic(G, g) and nx.is_isomorphic(G, g) for g in _GRIDS.get(G.number_of_nodes(), []))


def _graph_tool_ok():
    try:
        import graph_tool.all  # noqa: F401
        return True
    except Exception:
        return False


class SBMValidity:
    """TAGG is_sbm_graph for a batch of graphs: in-process if graph_tool imports here, else in another
    python (the tagg env) via `python -m eval.sbm_validity in.npz out.json`."""

    def __init__(self, cmd):
        self.cmd, self.cache = cmd, {}

    def prefetch(self, adjs):
        todo = {}
        for A in adjs:
            k = (len(A), np.packbits(A).tobytes())
            if k not in self.cache:
                todo[k] = A
        if not todo:
            return
        keys = list(todo)
        if _graph_tool_ok():
            from .sbm_validity import is_sbm
            for k in keys:
                self.cache[k] = bool(is_sbm(nx.from_numpy_array(todo[k].astype(np.uint8))))
            return
        with tempfile.TemporaryDirectory() as d:
            fin, fout = os.path.join(d, "in.npz"), os.path.join(d, "out.json")
            np.savez_compressed(fin, *[todo[k].astype(np.uint8) for k in keys])
            env = dict(os.environ)
            env["PYTHONPATH"] = os.path.dirname(HERE) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
            sp.check_call(shlex.split(self.cmd) + ["-m", "eval.sbm_validity", fin, fout], env=env)
            res = json.load(open(fout))
        for k, v in zip(keys, res):
            self.cache[k] = bool(v)

    def __call__(self, G, A=None):
        A = A if A is not None else (nx.to_numpy_array(G) != 0)
        k = (len(A), np.packbits(A).tobytes())
        if k not in self.cache:
            self.prefetch([A])
        return self.cache[k]


def validity_fn(dataset, sbm_python=None):
    """(function or None or "missing", description)."""
    if dataset == "planar":
        return (lambda G: nx.is_connected(G) and nx.check_planarity(G)[0]), "planar and connected"
    if dataset == "tree":
        return nx.is_tree, "is a tree"
    if dataset == "lobster":
        return is_lobster, "TAGG is_lobster_graph"
    if dataset == "grid":
        return is_grid, "TAGG is_grid_graph"
    if dataset == "sbm":
        if _graph_tool_ok():
            return SBMValidity(None), "TAGG is_sbm_graph (graph_tool, strict, p > 0.9)"
        if sbm_python:
            return SBMValidity(sbm_python), "TAGG is_sbm_graph (graph_tool in the tagg env, strict, p > 0.9)"
        return "missing", "package missing: graph_tool (TAGG is_sbm_graph); run evaluate.sh with the tagg env built"
    return None, "no validity notion for this dataset"


def lap_spectrum(A):
    A = A.astype(np.float64)
    d = A.sum(1)
    d = np.where(d > 0, d, 1.0)
    return np.sort(np.linalg.eigvalsh(np.eye(A.shape[0]) - A / np.sqrt(np.outer(d, d))))


# =============================================================================================
# per-entry computation
# =============================================================================================
class Ctx:
    """Per-dataset caches: test / train graphs, train iso index, MMD object, train-vs-test MMD."""

    def __init__(self, data_root, orca, sbm_python=None):
        self.data_root, self.orca, self.sbm_python, self.d = data_root, orca, sbm_python, {}

    def get(self, ds):
        if ds not in self.d:
            te = load_split(self.data_root, ds, "test")
            tr = load_split(self.data_root, ds, "train")
            self.d[ds] = {"test": te, "train": tr, "mmd": MMD(ds, self.orca), "tidx": None, "ref": None}
        return self.d[ds]

    def train_index(self, ds):
        c = self.get(ds)
        if c["tidx"] is None:
            idx = IsoIndex()
            for A in c["train"]:
                idx.cls(A)
            c["tidx"] = idx
        return c["tidx"]

    def ref(self, ds):
        c = self.get(ds)
        if c["ref"] is None and ds != "qm9":
            t0 = time.time()
            c["ref"] = {**c["mmd"](c["test"], c["train"]), "n_test": len(c["test"]), "n_train": len(c["train"]),
                        "kernel": c["mmd"].kernel, "seconds": time.time() - t0}
        return c["ref"]


def per_sample(groups):
    n = deg = edg = comp = 0
    for g in groups:
        t = g["target"]
        if t is None:
            continue
        tpd = pdutils.degree_pd(t)
        dt = np.sort(t.sum(1))
        for A, _, _ in g["samples"]:
            n += 1
            da = np.sort(A.sum(1))
            deg += int(da.shape == dt.shape and np.array_equal(da, dt))
            edg += int(A.sum() // 2 == t.sum() // 2)
            comp += int(pdutils.is_compliant(A, *tpd))
    if not n:
        return {}
    return {"exact_degree_seq_rate": deg / n, "exact_edge_count_rate": edg / n, "pd_compliance": comp / n,
            "n_samples_used": n}


def graph_metrics(groups, ds, ctx, conditional):
    tidx = ctx.train_index(ds)
    vf, vdesc = validity_fn(ds, ctx.sbm_python)
    if isinstance(vf, SBMValidity):                      # one batch call for every completed sample
        vf.prefetch([A for g in groups for A, c, _ in g["samples"] if c])
    seen = IsoIndex()
    n_all = n_done = n_valid = n_uniq = n_novel = vun = same = 0
    per, sd = [], []
    for g in groups:
        t = g["target"]
        tcls_idx = None
        if t is not None:
            tcls_idx = IsoIndex()
            tcls_idx.cls(t)
            ref_spec = lap_spectrum(t)
        local = IsoIndex()
        done_here = 0
        for A, c, _ in g["samples"]:
            n_all += 1
            if not c:
                continue
            n_done += 1
            done_here += 1
            G = nx.from_numpy_array(A.astype(np.uint8))
            valid = None
            if isinstance(vf, SBMValidity):
                valid = bool(vf(G, A))
                n_valid += valid
            elif callable(vf):
                valid = bool(vf(G))
                n_valid += valid
            before = seen.n
            seen.cls(A)
            first = seen.n > before
            n_uniq += first
            novel = tidx.cls(A, add=False) is None
            n_novel += novel
            vun += int(first and novel and (valid is not False))
            local.cls(A)
            if t is not None:
                same += int(tcls_idx.cls(A, add=False) is not None)
                if A.shape == t.shape:
                    sd.append(float(np.mean((lap_spectrum(A) - ref_spec) ** 2)))
        if done_here:
            per.append((local.n, done_here))
    out = {"n_samples_considered": n_all, "n_completed": n_done,
           "validity_definition": vdesc,
           "validity": (n_valid / n_all if callable(vf) and n_all else None),
           "uniqueness": n_uniq / n_done if n_done else None,
           "novelty": n_novel / n_done if n_done else None,
           "iso_to_train_frac": 1 - n_novel / n_done if n_done else None,
           "vun": vun / n_all if n_all else None,
           "vun_definition": ("completed, " + ("valid, " if callable(vf) else "") +
                              "first of its isomorphism class, not isomorphic to a training graph / ALL samples"
                              + ("" if vf != "missing" else " (validity NOT applied: graph_tool missing)"))}
    if conditional:
        out.update({"same_as_source_frac": same / n_done if n_done else None,
                    "distinct_within_diagram": float(np.mean([a / b for a, b in per])) if per else None,
                    "distinct_per_target_mean": float(np.mean([a for a, _ in per])) if per else None,
                    "spectral_dist_to_target": float(np.mean(sd)) if sd else None})
    return out


def mmd_metrics(groups, ds, ctx, conditional, include_incomplete=False, prefix="mmd_"):
    """include_incomplete=True: every sample counts, dead ends included (a GFN dead end enters as its
    forced completion; a diffusion sample that misses the diagram is its full output graph)."""
    c = ctx.get(ds)
    rng = np.random.default_rng(0)
    word = "sample (completed or not)" if include_incomplete else "completed sample"
    if conditional:
        if include_incomplete:
            pools = [g.get("finished") or [A for A, _, _ in g["samples"]] for g in groups]
        else:
            pools = [[A for A, done, _ in g["samples"] if done] for g in groups]
        pools = [p for p in pools if p]
        draws = [[p[int(rng.integers(len(p)))] for p in pools] for _ in range(N_DRAWS)]
        how = f"one random {word} per target with >= 1 {word}"
    else:
        pool = [A for g in groups for A, done, _ in g["samples"] if done or include_incomplete]
        n = min(len(c["test"]), len(pool))
        draws = [[pool[i] for i in rng.choice(len(pool), n, replace=False)] for _ in range(N_DRAWS)]
        how = f"min(n_test, pool) = {n} random samples without replacement"
    if not draws or not draws[0]:
        return {prefix + "note": f"no {word}"}
    res = [c["mmd"](c["test"], d) for d in draws]
    out = {prefix + "n_gen": len(draws[0]), prefix + "n_ref": len(c["test"]), prefix + "draws": N_DRAWS,
           prefix + "generated_set": how, prefix + "kernel": c["mmd"].kernel, "orca": bool(ctx.orca)}
    for k in ("degree", "clustering", "orbit", "spectral"):
        v = [r[k] for r in res if r[k] is not None]
        out[f"{prefix}{k}"] = float(np.mean(v)) if v else None
        out[f"{prefix}{k}_std"] = float(np.std(v)) if v else None
    return out


def mol_metrics(groups, data_root):
    from . import mol_metrics as MM
    out = {}
    try:
        MM._rdkit()
    except Exception as e:
        return {"mol_status": f"package missing: rdkit ({type(e).__name__})"}
    types_ = MM.load_types(data_root, "qm9")
    te = load_mol_split(data_root, "qm9", "test")
    tr = load_mol_split(data_root, "qm9", "train") if not os.path.isfile(
        os.path.join(data_root, "qm9", "processed", "train_smiles_digress.txt")) else []
    train = MM.train_smiles(data_root, "qm9", tr, types_)
    if len(te) != len(groups):
        return {"mol_status": f"{len(groups)} targets vs {len(te)} test molecules: cannot match"}
    details, masks = [], []
    for it, g in zip(te, groups):
        row, ok = [], []
        tpd = pdutils.degree_pd(g["target"])
        for A, c, mol in g["samples"]:
            if mol is None:
                return {"mol_status": "samples carry no atom types (bare graphs)"}
            row.append({"atom": mol[0], "bond": mol[1], "charge": mol[2]})
            ok.append(bool(c) and pdutils.is_compliant(A, *tpd))
        details.append(row)
        masks.append(ok)
    m, smiles = MM.evaluate(details, te, masks, train, types_)
    out.update({k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in m.items()})
    gen = [s for row in smiles for s in row if s is not None]
    ref = [s for s in (MM.to_smiles(it.atom, it.charge, it.bond, types_, relaxed=True)[0] for it in te) if s]
    out["fcd_ref"] = f"{len(ref)} test molecules (relaxed SMILES)"
    try:
        try:
            from fcd_torch import FCD
            out["fcd"] = float(FCD(device="cpu", n_jobs=1)(gen, ref))
            out["fcd_package"] = "fcd_torch"
        except ImportError:
            import fcd
            model = fcd.load_ref_model()
            g = fcd.get_predictions(model, [s for s in fcd.canonical_smiles(gen) if s])
            r = fcd.get_predictions(model, [s for s in fcd.canonical_smiles(ref) if s])
            out["fcd"] = float(fcd.calculate_frechet_distance(g.mean(0), np.cov(g.T), r.mean(0), np.cov(r.T)))
            out["fcd_package"] = "fcd"
    except ImportError:
        out["fcd"] = "package missing: fcd_torch / fcd"
    except Exception as e:
        out["fcd"] = f"error: {type(e).__name__}: {e}"
    try:
        from eden.graph import vectorize
        from sklearn.metrics.pairwise import pairwise_kernels
        Chem = MM._rdkit()

        def mol_nx(s):
            mol = Chem.MolFromSmiles(s)
            G = nx.Graph()
            for a in mol.GetAtoms():
                G.add_node(a.GetIdx(), label=a.GetSymbol())
            for b in mol.GetBonds():
                G.add_edge(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), label=int(b.GetBondTypeAsDouble()))
            return G
        X = vectorize([mol_nx(s) for s in ref], complexity=4, discrete=True)
        Y = vectorize([mol_nx(s) for s in gen], complexity=4, discrete=True)
        out["nspdk_mmd"] = float(pairwise_kernels(X, X, metric="linear").mean() + pairwise_kernels(Y, Y, metric="linear").mean()
                                 - 2 * pairwise_kernels(X, Y, metric="linear").mean())
    except ImportError:
        out["nspdk_mmd"] = "package missing: eden (EDeN, NSPDK)"
    except Exception as e:
        out["nspdk_mmd"] = f"error: {type(e).__name__}: {e}"
    return out


def run_entry(e, ctx, data_root):
    ds = e["dataset"]
    kw = {}
    path = e["sample_path"]
    if e["sample_format"] in ("tagg_npz", "ttk_jsonl"):
        kw["test"] = ctx.get(ds)["test"] if ds != "qm9" else [it.adj for it in load_mol_split(data_root, ds, "test")]
    if e.get("targets_jsonl"):
        kw["targets_jsonl"] = e["targets_jsonl"]
    groups = LOADERS[e["sample_format"]](path, **kw)
    conditional = any(g["target"] is not None for g in groups)
    out = {"conditional": conditional,
           "denominator": "returned graphs (failed attempts return no graph)" if e.get("returned_only") else "all samples",
           "cap_per_target": CAP if conditional else None,
           "n_targets": len(groups) if conditional else None,
           "n_samples_loaded": sum(len(g["samples"]) for g in groups)}
    if conditional:
        out.update(per_sample(groups))
    if ds == "qm9":
        out.update(mol_metrics(groups, data_root))
        out["graph_mmd"] = "not computed for molecules (no TAGG graph kernel for qm9)"
    else:
        out.update(graph_metrics(groups, ds, ctx, conditional))
        out.update(mmd_metrics(groups, ds, ctx, conditional))
        out.update(mmd_metrics(groups, ds, ctx, conditional, include_incomplete=True, prefix="mmd_all_"))
    brk = [b for g in groups for b in g.get("breaks", [])]
    if brk:                          # how much forcing the dead ends needed (the "breaks")
        def mean(k):
            v = [b[k] for b in brk if b.get(k) is not None]
            return float(np.mean(v)) if v else None
        out.update({"dead_ends_forced_n": len(brk), "dead_ends_forced_edges_mean": mean("forced_edges"),
                    "dead_ends_forced_edges_median": float(np.median([b["forced_edges"] for b in brk
                                                                      if b.get("forced_edges") is not None] or [np.nan])),
                    "dead_ends_degree_violations_mean": mean("degree_violations"),
                    "dead_ends_pd_miss_h0_mean": mean("pd_miss_h0"), "dead_ends_pd_miss_h1_mean": mean("pd_miss_h1"),
                    "dead_ends_pd_exact_frac": mean("pd_exact")})
    return out


# =============================================================================================
# discovery: outputs/**/SAMPLES (+ timing.json, run_config.txt)
# =============================================================================================
def parse_samples(p):
    lines = [l.strip() for l in open(p).read().splitlines() if l.strip() and not l.strip().startswith("#")]
    keys = {"path", "sample_path", "file", "samples", "format", "sample_format", "targets_jsonl", "returned_only"}

    def is_kv(l):                            # "key=value" with a known key (a path may contain '=')
        return "=" in l and l.split("=", 1)[0].strip().lower() in keys
    kv = {}
    plain = [l for l in lines if not is_kv(l)]
    for l in lines:
        if is_kv(l):
            k, v = l.split("=", 1)
            kv[k.strip().lower()] = v.strip()
    if plain:
        if len(plain) >= 2:
            kv.setdefault("path", plain[0])
            kv.setdefault("format", plain[1])
        else:
            tok = plain[0].rsplit(None, 1)
            if len(tok) == 2 and (tok[1].lower() in LOADERS or tok[1].lower() in FORMAT_ALIASES):
                kv.setdefault("path", tok[0])
                kv.setdefault("format", tok[1])
            else:
                kv.setdefault("path", plain[0])
    path = kv.get("path") or kv.get("sample_path") or kv.get("file") or kv.get("samples")
    fmt = (kv.get("format") or kv.get("sample_format") or "").lower()
    if not path:
        raise ValueError(f"{p}: no sample path")
    d = os.path.dirname(os.path.abspath(p))

    def res(q):
        q = os.path.expanduser(q)
        if os.path.isabs(q):
            return q
        for base in (d, REPRO, os.getcwd()):
            if os.path.exists(os.path.join(base, q)):
                return os.path.abspath(os.path.join(base, q))
        return os.path.abspath(os.path.join(d, q))
    path = res(path)
    fmt = FORMAT_ALIASES.get(fmt, fmt)
    if fmt not in LOADERS:                   # guess from the file name
        b = os.path.basename(path)
        fmt = ("ttk_jsonl" if b.endswith(".graphs.jsonl") else "tagg_npz" if b.endswith(".npz") else
               "digress_txt" if b.endswith(".txt") else "gfn_labeled_pkl" if "labeled" in b else fmt)
        if fmt not in LOADERS:
            raise ValueError(f"{p}: unknown sample format '{kv.get('format')}' (known: {sorted(LOADERS)})")
    e = {"sample_path": path, "sample_format": fmt}
    if kv.get("targets_jsonl"):
        e["targets_jsonl"] = res(kv["targets_jsonl"])
    ro = kv.get("returned_only")
    e["returned_only"] = (ro.lower() in ("1", "true", "yes")) if ro else fmt in RETURNED_ONLY_FORMATS
    return e


def read_run_config(d):
    p = os.path.join(d, "run_config.txt")
    kv = {}
    if os.path.isfile(p):
        for l in open(p):
            if "=" in l and not l.startswith("#"):
                k, v = l.rstrip("\n").split("=", 1)
                kv[k.strip()] = v.strip()
    return kv


def discover(outputs):
    entries = []
    for root, dirs, files in os.walk(outputs):
        dirs.sort()
        if "SAMPLES" not in files:
            continue
        rel = os.path.relpath(root, outputs)
        parts = [] if rel == "." else rel.split(os.sep)
        rc = read_run_config(root)
        method = parts[0] if parts else rc.get("METHOD", "unknown")
        if len(parts) >= 2 and parts[1] in DATASETS:
            dataset, variant = parts[1], "/".join(parts[2:])
        else:
            dataset = rc.get("DATASET") or next((p for p in parts if p in DATASETS), None)
            variant = "/".join(p for p in parts[1:] if p != dataset)
        e = {"row_dir": root, "rel": rel, "method": method, "dataset": dataset, "variant": variant,
             "method_id": method + (f"/{variant}" if variant else "")}
        try:
            e.update(parse_samples(os.path.join(root, "SAMPLES")))
        except Exception as ex:
            e["parse_error"] = f"{type(ex).__name__}: {ex}"
        tj = os.path.join(root, "timing.json")
        if os.path.isfile(tj):
            try:
                e["timing"] = json.load(open(tj))
            except Exception as ex:
                e["timing_error"] = f"{type(ex).__name__}: {ex}"
        entries.append(e)
    return entries


def timing_cols(e, r):
    t = e.get("timing") or {}
    sps = t.get("seconds_per_sample")
    out = {"seconds_per_sample": sps, "hardware": t.get("hardware")}
    spc = t.get("seconds_per_compliant")
    if spc is None and sps is not None and r.get("pd_compliance"):
        spc = sps / r["pd_compliance"]
    out["seconds_per_compliant"] = spc
    for k in ("batch", "n_samples"):
        if k in t:
            out[f"timing_{k}"] = t[k]
    return out


COLUMNS = ["dataset", "method", "variant", "method_id", "status", "conditional", "denominator",
           "pd_compliance", "exact_degree_seq_rate", "exact_edge_count_rate",
           "vun", "validity", "uniqueness", "novelty",
           "mmd_degree", "mmd_clustering", "mmd_orbit", "mmd_spectral",
           "mmd_degree_std", "mmd_clustering_std", "mmd_orbit_std", "mmd_spectral_std",
           "mmd_all_degree", "mmd_all_clustering", "mmd_all_orbit", "mmd_all_spectral",
           "mmd_all_degree_std", "mmd_all_clustering_std", "mmd_all_orbit_std", "mmd_all_spectral_std",
           "spectral_dist_to_target", "same_as_source_frac", "iso_to_train_frac",
           "distinct_within_diagram", "distinct_per_target_mean",
           "mol_validity", "mol_relaxed_validity", "mol_validity_connected", "mol_uniqueness", "mol_novelty",
           "mol_valid_compliant", "mol_valid_compliant_novel", "mol_same_molecule_as_source", "fcd", "nspdk_mmd",
           "mol_status",
           "seconds_per_sample", "seconds_per_compliant", "hardware",
           "dead_ends_forced_n", "dead_ends_forced_edges_mean", "dead_ends_forced_edges_median",
           "dead_ends_degree_violations_mean", "dead_ends_pd_miss_h0_mean", "dead_ends_pd_miss_h1_mean",
           "dead_ends_pd_exact_frac",
           "n_targets", "n_samples_used", "n_samples_loaded", "n_completed", "mmd_n_gen", "mmd_n_ref",
           "mmd_all_n_gen", "validity_definition", "mmd_kernel", "orca", "sample_format", "sample_path",
           "error"]


def scalar(v):
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return "" if np.isnan(v) else float(v)
    return str(v)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--outputs", default=os.path.join(REPRO, "outputs"))
    ap.add_argument("--data-root", default=os.path.join(REPRO, "datasets"))
    ap.add_argument("--results", default=os.path.join(REPRO, "results"))
    ap.add_argument("--only", nargs="*", default=None, help="substrings of outputs/<method>/<dataset>[/<variant>]")
    ap.add_argument("--sbm-python", default=os.environ.get("REPRO_SBM_PYTHON") or None,
                    help="python command of an env with graph_tool (the tagg env), for SBM validity")
    ap.add_argument("--force", action="store_true", help="recompute rows whose sample file did not change")
    ap.add_argument("--orca-build", default=None)
    a = ap.parse_args(argv)

    os.makedirs(a.results, exist_ok=True)
    jpath = os.path.join(a.results, "metrics.json")
    old, old_refs = {}, {}
    if os.path.isfile(jpath) and not a.force:
        try:
            J = json.load(open(jpath))
            old, old_refs = J.get("rows", {}), J.get("train_vs_test", {})
        except Exception:
            old, old_refs = {}, {}
    entries = discover(a.outputs)
    if a.only:
        entries = [e for e in entries if any(s in e["rel"] for s in a.only)]
    print(f"[eval] {len(entries)} sample pointer(s) under {a.outputs}", flush=True)
    if not entries:
        print("[eval] nothing to evaluate (no SAMPLES files)", flush=True)
    orca, orca_note = find_orca(a.orca_build)
    pk = {}
    for m in ("rdkit", "fcd_torch", "fcd", "eden", "graph_tool", "torch", "networkx", "scipy", "sklearn"):
        try:
            mod = __import__(m)
            pk[m] = getattr(mod, "__version__", "ok")
        except Exception:
            pk[m] = "missing"
    print(f"[eval] ORCA: {orca_note}\n[eval] packages: {pk}\n[eval] SBM validity python: "
          f"{'in-process' if pk['graph_tool'] != 'missing' else (a.sbm_python or 'NONE (sbm validity skipped)')}",
          flush=True)
    ctx = Ctx(a.data_root, orca, a.sbm_python)
    rows, refs = dict(old), {}
    for e in entries:
        key = e["rel"]
        t0 = time.time()
        r = {"dataset": e["dataset"], "method": e["method"], "variant": e["variant"], "method_id": e["method_id"],
             "sample_path": e.get("sample_path"), "sample_format": e.get("sample_format")}
        try:
            if e.get("parse_error"):
                raise ValueError(e["parse_error"])
            if not e["dataset"]:
                raise ValueError(f"cannot tell the dataset of {e['rel']} (path or run_config.txt DATASET=)")
            if not os.path.isfile(e["sample_path"]):
                raise FileNotFoundError(e["sample_path"])
            st = os.stat(e["sample_path"])
            stamp = [st.st_size, int(st.st_mtime), e["sample_format"], bool(a.sbm_python)]
            prev = old.get(key)
            if prev and prev.get("status") == "ok" and prev.get("_stamp") == stamp:
                r = prev
                r.update(timing_cols(e, r))
                print(f"[eval] {key}: unchanged, kept", flush=True)
            else:
                r.update(run_entry(e, ctx, a.data_root))
                r["status"] = "ok"
                r["_stamp"] = stamp
                r.update(timing_cols(e, r))
            if e["dataset"] != "qm9" and e["dataset"] not in refs:
                refs[e["dataset"]] = old_refs.get(e["dataset"]) or ctx.ref(e["dataset"])
        except Exception as ex:
            r.update({"status": "error", "error": f"{type(ex).__name__}: {ex}",
                      "traceback": traceback.format_exc()[-3000:]})
        r["seconds_eval"] = round(time.time() - t0, 1)
        rows[key] = r
        print(f"[eval] {key}: {r['status']} in {r['seconds_eval']}s"
              + (f" -- {r.get('error')}" if r["status"] != "ok" else
                 f" | pd_compliance {r.get('pd_compliance')} vun {r.get('vun')}"), flush=True)
    # drop rows whose SAMPLES file is gone
    live = {e["rel"] for e in discover(a.outputs)}
    rows = {k: v for k, v in rows.items() if k in live}
    meta = {"host": platform.node(), "python": sys.version.split()[0], "written": time.strftime("%Y-%m-%d %H:%M:%S"),
            "outputs": os.path.abspath(a.outputs), "data_root": os.path.abspath(a.data_root), "orca": orca_note,
            "packages": pk, "protocol": __doc__.split("Protocol:")[1].strip()}
    with open(jpath + ".tmp", "w") as f:
        json.dump({"meta": meta, "rows": rows, "train_vs_test": refs}, f, indent=1,
                  default=lambda o: o.item() if hasattr(o, "item") else str(o))
    os.replace(jpath + ".tmp", jpath)

    extra = sorted({k for r in rows.values() for k, v in r.items()
                    if k not in COLUMNS and not k.startswith("_") and k not in ("traceback",)
                    and isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)})
    cols = COLUMNS + extra
    cpath = os.path.join(a.results, "metrics.csv")
    order = sorted(rows.values(), key=lambda r: ((DATASETS.index(r["dataset"]) if r.get("dataset") in DATASETS else 99),
                                                 str(r.get("dataset")), str(r.get("method_id"))))
    with open(cpath, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in order:
            w.writerow([scalar(r.get(c)) for c in cols])
    if refs:
        with open(os.path.join(a.results, "train_vs_test.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["dataset", "mmd_degree", "mmd_clustering", "mmd_orbit", "mmd_spectral", "n_test", "n_train",
                        "kernel"])
            for ds, x in refs.items():
                w.writerow([ds] + [scalar(x.get(k)) for k in ("degree", "clustering", "orbit", "spectral", "n_test",
                                                              "n_train", "kernel")])
    print(f"[eval] wrote {cpath} ({len(rows)} rows) and {jpath}", flush=True)
    return 0 if all(r.get("status") == "ok" for r in rows.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
