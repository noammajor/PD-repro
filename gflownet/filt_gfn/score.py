"""Distributional plausibility score s(H) for the reward.

    R(H) = 1[trajectory completed] * exp(beta * s(H))

The indicator keeps exact topological compliance as a HARD support constraint;
s(H) shapes the density WITHIN that support.

Descriptors must be DEGREE-ORTHOGONAL.  Every PD-compliant graph the process can
emit has the identical degree multiset and edge count as the target (capacity
starts at each vertex's intended degree, exactly |E| edges are placed, and
capacity never goes negative, so all slack is zero).  Degree-based statistics are
therefore constant across the whole solution set: they carry no signal, and
degree MMD is identically zero by construction rather than as a result.

What does vary -- measured over the solution set of a fixed target -- is
triangles, clustering, spectral shape, assortativity and 4-cycles.  Uniform
sampling is measurably biased on them: on an ER(0.4) target at n=10 the source
graph sat at the 0th percentile of the sampler's triangle and assortativity
distributions, i.e. outside its entire range.
"""

from __future__ import annotations

import numpy as np

DESCRIPTOR_NAMES = [
    "triangles", "avg_clustering", "spectral_gap", "spectral_max",
    "spectral_mean", "assortativity", "four_cycles",
]
NUM_DESCRIPTORS = len(DESCRIPTOR_NAMES)


def descriptors(adj: np.ndarray) -> np.ndarray:
    """(NUM_DESCRIPTORS,) float64 from a dense boolean/0-1 adjacency."""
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


class DescriptorScorer:
    """s(H) = -||(phi(H) - mu) / sigma||^2 / D, fitted on a reference family.

    Negative squared Mahalanobis-ish distance, so s <= 0 with 0 the best
    achievable.  Dividing by D keeps beta comparable across descriptor sets.

    Fit on the TRAIN split and evaluate MMD on TEST -- reusing the same
    descriptors for both reward and metric is training on the metric, and must
    be reported as such if it is done.
    """

    def __init__(self, mu: np.ndarray, sigma: np.ndarray):
        self.mu = np.asarray(mu, dtype=np.float64)
        self.sigma = np.asarray(sigma, dtype=np.float64)
        self.sigma = np.where(self.sigma > 1e-9, self.sigma, 1.0)

    @classmethod
    def fit(cls, adjs) -> "DescriptorScorer":
        P = np.stack([descriptors(a) for a in adjs])
        return cls(P.mean(0), P.std(0))

    def score(self, adj: np.ndarray) -> float:
        z = (descriptors(adj) - self.mu) / self.sigma
        return float(-(z ** 2).mean())

    def score_many(self, adjs) -> np.ndarray:
        return np.array([self.score(a) for a in adjs], dtype=np.float64)

    def to_dict(self) -> dict:
        return {"mu": self.mu.tolist(), "sigma": self.sigma.tolist(),
                "names": DESCRIPTOR_NAMES}

    @classmethod
    def from_dict(cls, d: dict) -> "DescriptorScorer":
        return cls(np.array(d["mu"]), np.array(d["sigma"]))


SIZE_DESCRIPTOR_NAMES = [d for d in DESCRIPTOR_NAMES if d != "spectral_mean"]
_SIZE_COLS = [DESCRIPTOR_NAMES.index(d) for d in SIZE_DESCRIPTOR_NAMES]


class SizeDescriptorScorer:
    """Size-conditional descriptor score (``--scorer size_descriptor``):

        descriptors  phi = DESCRIPTOR_NAMES minus spectral_mean (6 of them)
        w_i(n)       = exp(-(n_i - n)^2 / (2 * bandwidth^2)),   bandwidth = 2 nodes
        mu_j(n)      = sum_i w_i phi_ij / sum_i w_i
        sigma_j(n)   = sqrt(sum_i w_i (phi_ij - mu_j(n))^2 / sum_i w_i)
        sigma_j(n)   = max(sigma_j(n), floor * pooled_sigma_j),   floor = 0.1,
                       pooled_sigma_j = std of phi_j over all train graphs
        s(G)         = -mean_j ((phi_j(G) - mu_j(n_G)) / sigma_j(n_G))^2

    The plain DescriptorScorer compares every graph with ONE train mean, so on a
    size-heterogeneous set (comm20: n = 12..20) small graphs are pushed toward big-graph
    triangle counts and vice versa; here each graph is compared with train graphs of about
    its own size. Unconditional on the target (score takes the graph only); n = the graph's
    vertex count. Serialised with the train (n_i, phi_i) it was fitted on (scorer.json)."""

    def __init__(self, ns, phis, bandwidth: float = 2.0, floor: float = 0.1):
        self.ns = np.asarray(ns, dtype=np.float64)
        self.phis = np.asarray(phis, dtype=np.float64).reshape(len(self.ns), -1)
        self.bandwidth = float(bandwidth)
        self.floor = float(floor)
        self.pooled_sigma = self.phis.std(0)
        self._cache = {}

    @classmethod
    def fit(cls, adjs, bandwidth: float = 2.0, floor: float = 0.1) -> "SizeDescriptorScorer":
        adjs = list(adjs)
        return cls([len(a) for a in adjs],
                   [descriptors(np.asarray(a))[_SIZE_COLS] for a in adjs], bandwidth, floor)

    def stats(self, n: int):
        """(mu(n), sigma(n)), floored."""
        if n not in self._cache:
            w = np.exp(-(self.ns - n) ** 2 / (2.0 * self.bandwidth ** 2))
            w = w / w.sum()
            mu = w @ self.phis
            sd = np.sqrt(w @ (self.phis - mu) ** 2)
            self._cache[n] = (mu, np.maximum(sd, self.floor * self.pooled_sigma))
        return self._cache[n]

    def score(self, adj: np.ndarray) -> float:
        mu, sd = self.stats(int(np.asarray(adj).shape[0]))
        sd = np.where(sd > 0, sd, 1.0)                # a descriptor constant on all train graphs
        z = (descriptors(np.asarray(adj))[_SIZE_COLS] - mu) / sd
        return float(-(z ** 2).mean())

    def score_many(self, adjs) -> np.ndarray:
        return np.array([self.score(a) for a in adjs], dtype=np.float64)

    def to_dict(self) -> dict:
        return {"kind": "size_descriptor", "names": SIZE_DESCRIPTOR_NAMES,
                "bandwidth": self.bandwidth, "floor": self.floor,
                "pooled_sigma": self.pooled_sigma.tolist(),
                "train_n": self.ns.tolist(), "train_phi": self.phis.tolist(),
                "definition": "s = -mean_j ((phi_j - mu_j(n)) / max(sigma_j(n), floor * "
                              "pooled_sigma_j))^2, Gaussian kernel exp(-(n_i-n)^2/(2 bw^2)) "
                              "weighted mean/std over train graphs"}

    @classmethod
    def from_dict(cls, d: dict) -> "SizeDescriptorScorer":
        return cls(d["train_n"], d["train_phi"], d["bandwidth"], d["floor"])


def laplacian_spectrum(adj: np.ndarray) -> np.ndarray:
    """Sorted eigenvalues of the normalised Laplacian I - D^-1/2 A D^-1/2.

    Same convention as ``descriptors`` (an isolated node gets d=1, so L_ii = 1).
    Order-free, so two graphs on the same n compare entry by entry with no alignment.
    """
    A = np.asarray(adj).astype(np.float64)
    d = A.sum(1)
    d = np.where(d > 0, d, 1.0)
    L = np.eye(A.shape[0]) - A / np.sqrt(np.outer(d, d))
    return np.sort(np.linalg.eigvalsh(L))


def spectral_distance(adj: np.ndarray, ref: np.ndarray) -> float:
    """Mean squared difference between sorted normalised-Laplacian spectra (same n)."""
    return float(np.mean((laplacian_spectrum(adj) - ref) ** 2))


class SpectralScorer:
    """s(H) = -spectral_distance(H, G*) / tau, G* = the source graph of H's target PD.

    CONDITIONAL: every target has its own reference, so ``score`` takes the target's
    schedule as well as the graph.  A completed H has the target's node count, so the
    sorted spectra line up entry by entry.

    tau fixes the scale: the median distance between a training source graph and
    degree-preserving random rewirings of it (double-edge swaps -- the degree sequence
    is the one thing every compliant graph already shares).  s = 0 is an exact spectral
    match and s ~ -1 is "as far as a random graph with the target's degrees", which
    keeps beta comparable to the descriptor scorer, whose real graphs sit near -1.
    """

    conditional = True

    def __init__(self, tau: float, refs: dict):
        self.tau = float(tau)
        self.refs = refs                     # id(PDSchedule) -> reference spectrum

    @classmethod
    def fit(cls, targets, n_rewire: int = 8, seed: int = 0) -> "SpectralScorer":
        """targets: [(PDSchedule, source adjacency)] -- the TRAIN split."""
        import networkx as nx
        rng = np.random.default_rng(seed)
        refs, d2 = {}, []
        for sched, A in targets:
            ref = laplacian_spectrum(A)
            refs[id(sched)] = ref
            G0 = nx.from_numpy_array(np.asarray(A) != 0)
            m = G0.number_of_edges()
            if m < 2 or G0.number_of_nodes() < 4:
                continue
            for _ in range(n_rewire):
                G = G0.copy()
                try:
                    nx.double_edge_swap(G, nswap=m, max_tries=20 * m,
                                        seed=int(rng.integers(2 ** 31)))
                except nx.NetworkXException:
                    continue                 # too small / dense to rewire
                d2.append(spectral_distance(nx.to_numpy_array(G, nodelist=range(len(A))), ref))
        tau = float(np.median(d2)) if d2 else 1.0
        return cls(tau if tau > 1e-12 else 1.0, refs)

    def score(self, adj: np.ndarray, sched) -> float:
        return -spectral_distance(adj, self.refs[id(sched)]) / self.tau

    def to_dict(self) -> dict:
        return {"kind": "spectral", "tau": self.tau,
                "definition": "-mean((lap_spec(H) - lap_spec(source))^2) / tau"}


class GeoScorer:
    """s(H) = -d(H, G*) / tau: the pair-feature distance of ``filt_gfn.geo`` between a
    completed graph and the source graph of its target PD.

    CONDITIONAL, like SpectralScorer, and scaled the same way: tau is the median
    distance between a training source graph and degree-preserving rewirings of it, so
    s = 0 is the source graph's own descriptor and s ~ -1 is "as far as a random graph
    with the target's degrees".  With this scorer the reward of a trajectory is binary
    -- completed or not -- times exp(-beta * d / tau) when it completed.

    Graphs are compared in the schedule's node numbering (ascending degree), which is
    the numbering of every State; the descriptor sums pair features over degree-class
    blocks, so it does not depend on how equal-degree nodes are ordered.
    """

    conditional = True

    def __init__(self, tau: float, refs: dict):
        self.tau = float(tau)
        self.refs = refs                     # id(PDSchedule) -> (class one-hot, descriptor)

    @staticmethod
    def _onehot(node_time):
        import torch
        _, cls = np.unique(np.asarray(node_time), return_inverse=True)
        M = torch.zeros(1, len(cls), int(cls.max()) + 1)
        M[0, torch.arange(len(cls)), torch.from_numpy(cls)] = 1.0
        return M

    @staticmethod
    def _desc(adj, M):
        import torch
        from filt_gfn.geo import pair_descriptor
        A = torch.from_numpy((np.asarray(adj) != 0).astype(np.float32))
        return pair_descriptor(A[None], M)[0]

    @classmethod
    def fit(cls, targets, n_rewire: int = 8, seed: int = 0) -> "GeoScorer":
        """targets: [(PDSchedule, source adjacency)] -- the TRAIN split."""
        import networkx as nx
        from filt_gfn.geo import descriptor_cost
        rng = np.random.default_rng(seed)
        refs, ds = {}, []
        for sched, A in targets:
            A = np.asarray(A) != 0
            perm = np.argsort(A.sum(1), kind="stable")       # the schedule's numbering
            A = A[np.ix_(perm, perm)]
            M = cls._onehot(sched.node_time)
            ref = cls._desc(A, M)
            refs[id(sched)] = (M, ref)
            G0 = nx.from_numpy_array(A)
            m = G0.number_of_edges()
            if m < 2 or G0.number_of_nodes() < 4:
                continue
            for _ in range(n_rewire):
                G = G0.copy()
                try:
                    nx.double_edge_swap(G, nswap=m, max_tries=20 * m,
                                        seed=int(rng.integers(2 ** 31)))
                except nx.NetworkXException:
                    continue                 # too small / dense to rewire
                B = nx.to_numpy_array(G, nodelist=range(len(A)))
                ds.append(float(descriptor_cost(cls._desc(B, M), ref)))
        tau = float(np.median(ds)) if ds else 1.0
        return cls(tau if tau > 1e-12 else 1.0, refs)

    def score(self, adj: np.ndarray, sched) -> float:
        from filt_gfn.geo import descriptor_cost
        M, ref = self.refs[id(sched)]
        return -float(descriptor_cost(self._desc(adj, M), ref)) / self.tau

    def to_dict(self) -> dict:
        return {"kind": "geo", "tau": self.tau,
                "definition": "-pair-feature descriptor distance(H, source) / tau"}


def n_communities(adj: np.ndarray) -> int:
    """Communities found by greedy modularity maximisation (networkx)."""
    import networkx as nx
    G = nx.from_numpy_array(np.asarray(adj) != 0)
    return len(nx.community.greedy_modularity_communities(G))


class CommunityScorer:
    """s(H) = descriptor(H) - weight * |communities(H) - communities(G*)|.

    The connected-component count cannot be rewarded: every compliant graph has
    exactly the target's (it is the number of infinite H0 points).  What compliant
    graphs DO differ in is how their edges group -- comm20 targets are two dense
    communities joined by a bridge, samples come out as one well-mixed blob.  So the
    extra term compares community COUNTS, against the target's own source graph G*.
    A coarse integer (usually 2 on comm20), it leaves far less to memorise than a
    full per-target distance such as the spectral score.

    CONDITIONAL, like SpectralScorer: ``score`` takes the target's schedule.
    """

    conditional = True

    def __init__(self, descriptor: "DescriptorScorer", refs: dict, weight: float):
        self.descriptor = descriptor
        self.refs = refs                     # id(PDSchedule) -> community count of G*
        self.weight = float(weight)

    @classmethod
    def fit(cls, targets, weight: float = 2.0) -> "CommunityScorer":
        """targets: [(PDSchedule, source adjacency)] -- the TRAIN split."""
        desc = DescriptorScorer.fit([A for _, A in targets])
        return cls(desc, {id(s): n_communities(A) for s, A in targets}, weight)

    def score(self, adj: np.ndarray, sched) -> float:
        gap = abs(n_communities(adj) - self.refs[id(sched)])
        return self.descriptor.score(adj) - self.weight * gap

    def to_dict(self) -> dict:
        counts = np.array(list(self.refs.values()))
        return {"kind": "community", "weight": self.weight,
                "descriptor": self.descriptor.to_dict(),
                "train_community_counts": {int(k): int(v) for k, v in
                                           zip(*np.unique(counts, return_counts=True))}}


def n_triangles(adj: np.ndarray) -> int:
    A = np.asarray(adj, dtype=np.float64)
    return int(round(np.trace(A @ A @ A) / 6.0))


class TriangleCommunityScorer:
    """s(H) = -w_tri |T(H) - T*| / max(T*, 1)  -  w_comm |C(H) - C*|.

    T = triangle count, C = community count (greedy modularity), starred values from
    the target's own source graph G*.  Nothing else: the two structural properties
    the samples are measurably missing (comm20: ~13 triangles vs ~23 real, one
    blob vs two communities), and neither is fixed by the diagram -- the degree
    filtration's H1 counts independent cycles, not triangles.

    The triangle term is RELATIVE so it reads the same on small and large targets:
    0 at the right count, -w_tri at none.  CONDITIONAL, like the other per-target
    scorers: ``score`` takes the target's schedule.
    """

    conditional = True

    def __init__(self, refs: dict, w_tri: float, w_comm: float):
        self.refs = refs                     # id(PDSchedule) -> (T*, C*)
        self.w_tri = float(w_tri)
        self.w_comm = float(w_comm)

    @classmethod
    def fit(cls, targets, w_tri: float = 2.0, w_comm: float = 2.0) -> "TriangleCommunityScorer":
        """targets: [(PDSchedule, source adjacency)] -- the TRAIN split."""
        return cls({id(s): (n_triangles(A), n_communities(A)) for s, A in targets},
                   w_tri, w_comm)

    def score(self, adj: np.ndarray, sched) -> float:
        t_ref, c_ref = self.refs[id(sched)]
        return (-self.w_tri * abs(n_triangles(adj) - t_ref) / max(t_ref, 1)
                - self.w_comm * abs(n_communities(adj) - c_ref))

    def to_dict(self) -> dict:
        t = np.array([v[0] for v in self.refs.values()])
        return {"kind": "triangle+community", "w_tri": self.w_tri, "w_comm": self.w_comm,
                "train_triangles_mean": float(t.mean()), "train_triangles_min": int(t.min()),
                "train_triangles_max": int(t.max())}


def geo_features(adj: np.ndarray) -> np.ndarray:
    """(triangle count, average clustering, global efficiency) of an undirected graph.

    Independent of the vertex order. Clustering is 0 at vertices of degree < 2 (networkx's
    convention); global efficiency is the mean of 1/distance over ordered vertex pairs, with
    1/inf = 0 between components.
    """
    from scipy.sparse.csgraph import shortest_path
    A = (np.asarray(adj) != 0).astype(np.float64)
    n, d = len(A), A.sum(1)
    closed = np.einsum("ij,jk,ki->i", A, A, A)           # 2 x triangles through each vertex
    tri = closed.sum() / 6.0
    clust = float(np.where(d > 1, closed / np.maximum(d * (d - 1), 1.0), 0.0).mean())
    if n < 2:
        return np.array([tri, clust, 0.0])
    D = shortest_path(A, unweighted=True)[~np.eye(n, dtype=bool)]
    eff = float(np.where(np.isfinite(D), 1.0 / np.where(np.isfinite(D), D, 1.0), 0.0).mean())
    return np.array([tri, clust, eff])


class GeoFidelityScorer:
    """Proportional geometric fidelity to the target's own source graph G*.

        penalty(H)  = sum_k min(|f_k(H) - f_k(G*)| / max(f_k(G*), floor_k), CAP)   in [0, P_MAX]
        fidelity(H) = 1 - penalty(H) / P_MAX                                       in [0, 1]
        log R(H)    = fail + (log R_base(H) - fail)^+ * fidelity(H)^gamma

    f = geo_features (triangles, clustering, global efficiency); each term is a relative gap,
    0 at G*'s value and CAP at "none of it" or worse. log R_base is the descriptor reward
    (beta * descriptor score, minus the labelling correction when on); the reward itself is
    assembled in TrajectoryBalance.log_reward, which knows fail_logr and the correction.

    Fidelity only SHRINKS the distance above the dead-end reward, so a finished graph is never
    worth less than a dead end, at any gamma. gamma = 0 is the plain descriptor reward; train.py
    raises gamma epoch by epoch. CONDITIONAL: fidelity takes the target's schedule.
    """

    conditional = True
    FLOOR = np.array([1.0, 0.05, 0.05])
    CAP = 1.0
    P_MAX = 3 * CAP

    def __init__(self, descriptor: "DescriptorScorer", refs: dict, gamma: float = 0.0):
        self.descriptor = descriptor
        self.refs = refs                     # id(PDSchedule) -> geo_features(G*)
        self.gamma = float(gamma)

    @classmethod
    def fit(cls, targets) -> "GeoFidelityScorer":
        """targets: [(PDSchedule, source adjacency)] -- the TRAIN split."""
        return cls(DescriptorScorer.fit([A for _, A in targets]),
                   {id(s): geo_features(A) for s, A in targets})

    def penalty(self, adj: np.ndarray, sched) -> float:
        ref = self.refs[id(sched)]
        gap = np.abs(geo_features(adj) - ref) / np.maximum(ref, self.FLOOR)
        return float(np.minimum(gap, self.CAP).sum())

    def fidelity(self, adj: np.ndarray, sched) -> float:
        return 1.0 - self.penalty(adj, sched) / self.P_MAX

    def score(self, adj: np.ndarray, sched) -> float:
        """The base (descriptor) score; fidelity enters through log_reward."""
        return self.descriptor.score(adj)

    def to_dict(self) -> dict:
        f = np.array(list(self.refs.values()))
        return {"kind": "geofid", "features": ["triangles", "clustering", "global_efficiency"],
                "floor": self.FLOOR.tolist(), "cap": self.CAP,
                "definition": "log R = fail + (log R_base - fail)^+ * (1 - penalty/P_MAX)^gamma",
                "train_feature_means": f.mean(0).tolist(),
                "descriptor": self.descriptor.to_dict()}


class ConstantScorer:
    """s(H) = 0 for every graph -- reduces the reward to completion-only.

    This is the ablation that isolates 'does the policy learn to finish' from
    'does it learn to match the distribution'.
    """

    def score(self, adj: np.ndarray) -> float:
        return 0.0

    def score_many(self, adjs) -> np.ndarray:
        return np.zeros(len(adjs), dtype=np.float64)
