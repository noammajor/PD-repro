"""Self-contained helpers for the degree-PD fiber reference sampler (fiber_ref.py,
fiber_ref_report.py).

COPIES of the repo functions they need, so edits elsewhere in filt_gfn cannot change these
numbers: descriptors (score.py), degree filtration + persistence diagram (utils/), log m(G)
(actions.log_labellings), the split loader (utils/dataset_utils.load_split), and TAGG's MMD
kernels (src/analysis/spectre_utils.py + dist_helper.py).  Checked against the repo versions
(PD key and log m identical on 90 real + rewired graphs per dataset; pooled scorer identical to
runs/comm20_..._real0.5/scorer.json).

Only numpy, networkx, scipy and torch (+ torch_geometric for unpickling the split files).
"""
from __future__ import annotations

import os
import subprocess as sp
import sys
import tempfile

import networkx as nx
import numpy as np


# ----------------------------------------------------------------------------- data
def np2_alias():
    """Pickles written under numpy 2 reference numpy._core; alias it on numpy 1."""
    try:
        import numpy._core  # noqa: F401
    except ImportError:
        import numpy.core
        import numpy.core.multiarray
        sys.modules.setdefault("numpy._core", numpy.core)
        sys.modules.setdefault("numpy._core.multiarray", numpy.core.multiarray)


def load_split(data_root: str, dataset: str, split: str) -> list:
    """<data_root>/<dataset>/processed/<split>.pt (SPECTRE format) -> dense uint8 adjacencies,
    nodes in index order (same graphs, same order as train.load_targets)."""
    import torch
    path = os.path.join(data_root, dataset, "processed", f"{split}.pt")
    data, slices = torch.load(path, weights_only=False)
    out = []
    for i in range(slices["x"].shape[0] - 1):
        n = int(slices["x"][i + 1] - slices["x"][i])
        es, ee = int(slices["edge_index"][i]), int(slices["edge_index"][i + 1])
        ei = data["edge_index"][:, es:ee].numpy()
        A = np.zeros((n, n), dtype=np.uint8)
        for u, v in ei.T:
            if u != v:
                A[u, v] = A[v, u] = 1
        out.append(A)
    return out


def load_samples_pkl(path):
    import pickle
    np2_alias()
    with open(path, "rb") as f:
        return pickle.load(f)


# ----------------------------------------------------------------------------- descriptors
DESCRIPTOR_NAMES = ["triangles", "avg_clustering", "spectral_gap", "spectral_max",
                    "spectral_mean", "assortativity", "four_cycles"]


def descriptors(adj: np.ndarray) -> np.ndarray:
    """Copy of score.descriptors."""
    A = adj.astype(np.float64)
    n = A.shape[0]
    deg = A.sum(1)
    A2 = A @ A
    A3d = (A2 @ A).diagonal()
    tri = float(A3d.sum() / 6.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        den = deg * (deg - 1)
        loc = np.where(den > 0, A3d / np.where(den > 0, den, 1.0), 0.0)
    clust = float(loc.mean()) if n else 0.0
    d = np.where(deg > 0, deg, 1.0)
    L = np.eye(n) - A / np.sqrt(np.outer(d, d))
    ev = np.sort(np.linalg.eigvalsh(L))
    gap = float(ev[1]) if n > 1 else 0.0
    emax = float(ev[-1]) if n else 0.0
    emean = float(ev[1:].mean()) if n > 1 else 0.0
    src, dst = np.nonzero(A)
    if len(src):
        x, y = deg[src], deg[dst]
        sd = x.std() * y.std()
        assort = float(((x * y).mean() - x.mean() * y.mean()) / sd) if sd > 1e-12 else 0.0
    else:
        assort = 0.0
    four = float((np.triu(A2, 1) ** 2).sum())
    return np.array([tri, clust, gap, emax, emean, assort, four], dtype=np.float64)


class PooledScorer:
    """(a) = score.DescriptorScorer fitted on the train split: pooled mu/sigma over all sizes,
    7 descriptors, s = -mean_j z_j^2."""
    name = "pooled7"

    def __init__(self, train_adjs):
        P = np.stack([descriptors(a) for a in train_adjs])
        self.mu, sg = P.mean(0), P.std(0)
        self.sigma = np.where(sg > 1e-9, sg, 1.0)

    def score_desc(self, phi, n):
        z = (phi - self.mu) / self.sigma
        return float(-(z ** 2).mean())


class SizeScorer:
    """(b) per-size scorer (spec shared with filt_gfn/score.py SizeDescriptorScorer):
    descriptors minus spectral_mean; mu_j(n), sigma_j(n) = Gaussian-kernel-weighted mean / std
    over train graphs, weights exp(-(n_i - n)^2 / (2 * 2^2)); sigma_j(n) floored at
    0.1 * pooled sigma_j; s = -mean_j z_j^2."""
    name = "size6"
    KEEP = [0, 1, 2, 3, 5, 6]
    BW = 2.0

    def __init__(self, train_adjs):
        P = np.stack([descriptors(a) for a in train_adjs])[:, self.KEEP]
        self.P = P
        self.ns = np.array([len(a) for a in train_adjs], dtype=np.float64)
        ps = P.std(0)
        self.pooled_sigma = np.where(ps > 1e-9, ps, 1.0)
        self._cache = {}

    def stats(self, n):
        if n not in self._cache:
            w = np.exp(-(self.ns - n) ** 2 / (2 * self.BW ** 2))
            if w.sum() < 1e-300:              # no train graph near n: nearest sizes only
                w = (np.abs(self.ns - n) == np.abs(self.ns - n).min()).astype(float)
            w = w / w.sum()
            mu = (w[:, None] * self.P).sum(0)
            sd = np.sqrt((w[:, None] * (self.P - mu) ** 2).sum(0))
            self._cache[n] = (mu, np.maximum(sd, 0.1 * self.pooled_sigma))
        return self._cache[n]

    def score_desc(self, phi, n):
        mu, sd = self.stats(n)
        z = (phi[self.KEEP] - mu) / sd
        return float(-(z ** 2).mean())


# ----------------------------------------------------------------------------- degree PD
def pd_key_from_edges(edges, deg):
    """Degree-filtration H0 + H1 diagram as a hashable key; the same multisets as
    utils/filtrations.degree_filtration + utils/persistence.persistence_diagrams (node time =
    degree, edge time = max endpoint degree, nodes before edges at equal time, elder rule).
    Key = (finite H0 pairs, births of essential H0 classes, H1 births), each sorted."""
    n = len(deg)
    te = [max(deg[u], deg[v]) for u, v in edges]
    order = sorted(range(len(edges)), key=te.__getitem__)
    parent = list(range(n))
    born = list(deg)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    p0, p1 = [], []
    for k in order:
        u, v = edges[k]
        ru, rv = find(u), find(v)
        if ru == rv:
            p1.append(te[k])
        else:
            if born[ru] < born[rv]:
                ru, rv = rv, ru
            p0.append((born[ru], te[k]))
            parent[ru] = rv
    ess = sorted(born[r] for r in range(n) if find(r) == r)
    return (tuple(sorted(p0)), tuple(ess), tuple(p1))


def edges_of(A):
    iu, iv = np.nonzero(np.triu(A, 1))
    return [(int(a), int(b)) for a, b in zip(iu, iv)]


# ----------------------------------------------------------------------------- log m(G)
def log_labellings(adj: np.ndarray, node_time: np.ndarray) -> float:
    """Copy of actions.log_labellings: log prod_t #spanning forests(H_t)."""
    A = np.asarray(adj) != 0
    nt = np.asarray(node_time)
    iu, iv = np.nonzero(np.triu(A, 1))
    t_e = np.maximum(nt[iu], nt[iv])
    parent = list(range(A.shape[0]))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    total = 0.0
    for t in np.unique(t_e):
        sel = np.flatnonzero(t_e == t)
        pairs = [(find(int(iu[e])), find(int(iv[e]))) for e in sel]
        pairs = [(a, b) for a, b in pairs if a != b]
        if not pairs:
            continue
        ids = {c: i for i, c in enumerate(sorted({c for p in pairs for c in p}))}
        k = len(ids)
        L = np.zeros((k, k))
        comp = list(range(k))

        def cfind(x):
            while comp[x] != x:
                comp[x] = comp[comp[x]]
                x = comp[x]
            return x
        for a, b in pairs:
            i, j = ids[a], ids[b]
            L[i, i] += 1
            L[j, j] += 1
            L[i, j] -= 1
            L[j, i] -= 1
            comp[cfind(i)] = cfind(j)
        groups: dict = {}
        for i in range(k):
            groups.setdefault(cfind(i), []).append(i)
        for g in groups.values():
            if len(g) > 1:
                total += float(np.linalg.slogdet(L[np.ix_(g[1:], g[1:])])[1])
        for a, b in pairs:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    return total


# ----------------------------------------------------------------------------- metrics
def n_tri(A):
    A = A.astype(np.float64)
    return float(np.trace(A @ A @ A) / 6.0)


def n_c4(A):
    """Exact 4-cycle count (tr A^4 - 2 sum d(d-1) - 2m) / 8 (the 'four_cycles' descriptor is
    sum (A^2)_ij^2, not a cycle count)."""
    A = A.astype(np.float64)
    A2 = A @ A
    d = A.sum(1)
    return float(((A2 * A2).sum() - 2 * (d * (d - 1)).sum() - d.sum()) / 8.0)


def avg_clust(A):
    return float(nx.average_clustering(nx.from_numpy_array(A)))


def modularity(A):
    """Greedy (Clauset-Newman-Moore) modularity: deterministic, no seed needed."""
    G = nx.from_numpy_array(A)
    if G.number_of_edges() == 0:
        return 0.0
    return float(nx.community.modularity(G, nx.community.greedy_modularity_communities(G)))


def wl_hash(G):
    return nx.weisfeiler_lehman_graph_hash(G, iterations=4)


class IsoIndex:
    """Isomorphism classes: WL hash, then nx.is_isomorphic on hash collisions."""

    def __init__(self):
        self.by_hash = {}
        self.n = 0
        self.hash_of = []

    def _find(self, G, h):
        for H, cid in self.by_hash.get(h, []):
            if nx.is_isomorphic(G, H):
                return cid
        return None

    def add(self, A):
        G = nx.from_numpy_array(A)
        h = wl_hash(G)
        cid = self._find(G, h)
        if cid is None:
            cid = self.n
            self.n += 1
            self.by_hash.setdefault(h, []).append((G, cid))
            self.hash_of.append(h)
        return cid

    def contains(self, A):
        G = nx.from_numpy_array(A)
        return self._find(G, wl_hash(G)) is not None


def train_index(train_adjs):
    """(n, m) -> IsoIndex of the training graphs with that size."""
    idx = {}
    for A in train_adjs:
        idx.setdefault((len(A), int(A.sum() // 2)), IsoIndex()).add(A)
    return idx


def in_train(tidx, A):
    ix = tidx.get((len(A), int(A.sum() // 2)))
    return ix is not None and ix.contains(A)


def adj_from_edges(n, edges):
    A = np.zeros((n, n), dtype=np.uint8)
    for u, v in edges:
        A[u, v] = A[v, u] = 1
    return A


# ----------------------------------------------------------------------------- MMD (TAGG copy)
def _emd1d(x, y, scale):
    """pyemd/POT EMD of 1D pmfs with ground distance |i-j|/scale = L1 between the CDFs."""
    L = max(len(x), len(y))
    x = np.pad(x, (0, L - len(x)))
    y = np.pad(y, (0, L - len(y)))
    return float(np.abs(np.cumsum(x) - np.cumsum(y)).sum() / scale)


def _gauss_emd(x, y, sigma=1.0, scale=1.0):
    e = _emd1d(x, y, scale)
    return np.exp(-e * e / (2 * sigma * sigma))


def _gauss_tv(x, y, sigma=1.0):
    """TAGG / GRAN spectral kernel (spectre_utils.spectral_stats default): Gaussian on the total
    variation distance of two pmfs. The EMD kernel with distance in bin units saturates on
    200-bin spectra (two different graphs give ~1e-13), so it cannot tell samples apart."""
    L = max(len(x), len(y))
    x = np.pad(np.asarray(x, float), (0, L - len(x)))
    y = np.pad(np.asarray(y, float), (0, L - len(y)))
    d = np.abs(x - y).sum() / 2.0
    return np.exp(-d * d / (2 * sigma * sigma))


def _gauss(x, y, sigma):
    L = max(len(x), len(y))
    x = np.pad(np.asarray(x, float), (0, L - len(x)))
    y = np.pad(np.asarray(y, float), (0, L - len(y)))
    d = np.linalg.norm(x - y)
    return np.exp(-d * d / (2 * sigma * sigma))


def _mmd(S1, S2, k, is_hist=True):
    if is_hist:
        S1 = [s / (s.sum() + 1e-6) for s in S1]
        S2 = [s / (s.sum() + 1e-6) for s in S2]

    def disc(a, b):
        return sum(k(x, y) for x in a for y in b) / (len(a) * len(b))
    return float(disc(S1, S1) + disc(S2, S2) - 2 * disc(S1, S2))


def _deg_hist(A):
    return np.array(nx.degree_histogram(nx.from_numpy_array(A)), dtype=float)


def _clu_hist(A):
    c = list(nx.clustering(nx.from_numpy_array(A)).values())
    return np.histogram(c, bins=100, range=(0.0, 1.0))[0].astype(float)


def _spec_hist(A):
    from scipy.linalg import eigvalsh
    G = nx.from_numpy_array(A)
    try:
        e = eigvalsh(nx.normalized_laplacian_matrix(G).todense())
    except Exception:
        e = np.zeros(len(A))
    h = np.histogram(e, bins=200, range=(-1e-5, 2))[0].astype(float)
    return h / h.sum()


def orca_vec(A, orca):
    """TAGG orbit_stats_all feature: ORCA node 4-orbit counts summed over nodes / n."""
    G = nx.from_numpy_array(A)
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


def find_orca(candidates, build_dir):
    """First working ORCA binary among candidates; else compile an orca.cpp found next to one
    of them into build_dir. None if neither works (orbit MMD is then skipped)."""
    tri = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=np.uint8)
    for c in candidates:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            try:
                orca_vec(tri, c)
                return c
            except Exception:
                pass
    for c in candidates:
        src = os.path.join(os.path.dirname(c or ""), "orca.cpp")
        if c and os.path.isfile(src):
            os.makedirs(build_dir, exist_ok=True)
            out = os.path.join(build_dir, "orca")
            try:
                sp.check_call(["g++", "-O2", "-std=c++11", "-o", out, src])
                orca_vec(tri, out)
                return out
            except Exception:
                pass
    return None


class MMD:
    """degree / clustering / orbit / spectral MMD^2 with TAGG's comm20/enzymes settings:
    gaussian_emd (sigma 1) on degree histograms, gaussian_tv (sigma 1) on spectral histograms,
    gaussian_emd (sigma 0.1, distance scale 100) on clustering, gaussian (sigma 30, not
    normalised) on orbit counts."""

    def __init__(self, orca=None):
        self.orca = orca
        self.cache = {}

    def feats(self, A):
        key = (len(A), np.packbits(A).tobytes())
        if key not in self.cache:
            o = None
            if self.orca:
                try:
                    o = orca_vec(A, self.orca)
                except Exception:
                    o = None
            self.cache[key] = (_deg_hist(A), _clu_hist(A), _spec_hist(A), o)
        return self.cache[key]

    def __call__(self, ref, gen):
        F = [self.feats(A) for A in ref]
        G = [self.feats(A) for A in gen]
        r = {"degree": _mmd([f[0] for f in F], [g[0] for g in G], lambda x, y: _gauss_emd(x, y)),
             "clustering": _mmd([f[1] for f in F], [g[1] for g in G],
                                lambda x, y: _gauss_emd(x, y, 0.1, 100)),
             "spectral": _mmd([f[2] for f in F], [g[2] for g in G], _gauss_tv)}
        r["orbit"] = (_mmd([f[3] for f in F], [g[3] for g in G], lambda x, y: _gauss(x, y, 30.0),
                           is_hist=False)
                      if all(f[3] is not None for f in F + G) else None)
        return r


def rhat(chains):
    """Split-R-hat over 1D series (each split in two halves)."""
    parts = []
    for x in chains:
        x = np.asarray(x, float)
        h = len(x) // 2
        parts += [x[:h], x[h:2 * h]]
    nn = len(parts[0])
    if nn < 2:
        return float("nan")
    means = np.array([p.mean() for p in parts])
    W = np.mean([p.var(ddof=1) for p in parts])
    B = nn * means.var(ddof=1)
    if W < 1e-12:
        return 1.0 if B < 1e-12 else float("inf")
    return float(np.sqrt(((nn - 1) / nn * W + B / nn) / W))
