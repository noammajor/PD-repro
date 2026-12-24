"""Training losses beyond ConStruct's cross-entropy.

Version 2:  gamma * B_hat(degPD(A_hat), D)   a differentiable bottleneck surrogate
Version 1:  lambda_mask * L_legal             the masked legal-move loss of the constructive step

B_hat (TAGG's trick, Park et al. 2025, for the degree filtration): the predicted soft adjacency
A (edge probabilities) is thresholded at 0.5 to a hard graph H, whose persistence PAIRING
(which vertex birth dies at which edge, which edges close cycles) is computed exactly; the
diagram's VALUES are then the soft degrees d(v) = sum_u A[u, v] 1[H[u, v]], so gradients flow
through the filtration values. The matching to the target diagram is computed on detached
values (gudhi.wasserstein with a large order q, or a min-sum assignment fallback) and the loss
is the largest matched L_inf distance, i.e. the bottleneck cost of that matching: an upper bound
on the exact bottleneck, equal to it when the matching is bottleneck-optimal.

L_legal: for a training graph G (compliant with its own D) and a valid partial construction
H ⊂ G (a prefix of a GFlowNet trajectory), the GFlowNet's legal pairs at H and the true next
edges E(G) \\ E(H) among them; -log of the probability mass the denoiser's edge logits put on the
true next edges, softmax over the legal pairs (illegal pairs at -inf). Finite on every training
graph: a prefix of a valid trajectory always has a legal true next edge.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from . import pd_utils
from topo_gfn.actions import (GraphAction, GraphActionType, State, cycle_mask, merge_mask,
                              terminal_state_from_adj, timestep_of_code)
from topo_gfn.env import TopoEnv

INF = float("inf")


# ---------------------------------------------------------------------------
# soft degree-filtration diagram
# ---------------------------------------------------------------------------

def pairing(H: np.ndarray, deg: np.ndarray) -> dict:
    """Persistence pairing of the hard graph H under vertex times ``deg`` (its degrees).

    Returns index arrays: fin_birth (vertex whose time is the dying component's birth),
    fin_death (the endpoint of the killing edge with the larger time), ess (vertex of each
    surviving component's birth), cyc (larger-time endpoint of each cycle-closing edge).
    Same events and tie rules as topo_gfn.utils.persistence.persistence_diagrams."""
    n = H.shape[0]
    iu, iv = np.nonzero(np.triu(H, 1))
    et = np.maximum(deg[iu], deg[iv])
    events = [(int(deg[v]), 0, v) for v in range(n)] + [(int(et[i]), 1, i) for i in range(len(iu))]
    events.sort(key=lambda e: (e[0], e[1]))
    parent = list(range(n))
    birth_v = list(range(n))            # per root: the vertex carrying the component's birth
    added = [False] * n

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    fin_birth, fin_death, cyc = [], [], []
    for _, dim, idx in events:
        if dim == 0:
            added[idx] = True
            continue
        u, v = int(iu[idx]), int(iv[idx])
        ru, rv = find(u), find(v)
        dv = u if deg[u] >= deg[v] else v
        if ru == rv:
            cyc.append(dv)
            continue
        bu, bv = birth_v[ru], birth_v[rv]
        # elder rule: the younger (later-born) component dies
        if (deg[bu], bu) > (deg[bv], bv):
            dying, surv = ru, rv
        else:
            dying, surv = rv, ru
        fin_birth.append(birth_v[dying])
        fin_death.append(dv)
        parent[dying] = surv
    roots = {find(v) for v in range(n)}
    ess = [birth_v[r] for r in roots]
    return {"fin_birth": np.array(fin_birth, dtype=np.int64), "fin_death": np.array(fin_death, dtype=np.int64),
            "ess": np.array(sorted(ess), dtype=np.int64), "cyc": np.array(cyc, dtype=np.int64)}


def soft_degree_pd(A: torch.Tensor, threshold: float = 0.5):
    """Differentiable diagram of one graph. A: (n, n) edge probabilities (symmetric, zero diag).
    Returns (fin: (k0, 2) tensor of (birth, death), ess: (e0,) births, cyc: (k1,) H1 births)."""
    H = (A.detach() > threshold)
    H = H & H.transpose(0, 1)
    H.fill_diagonal_(False)
    d_soft = (A * H.to(A.dtype)).sum(1)
    Hn = H.cpu().numpy()
    deg = Hn.sum(1).astype(np.int64)
    pr = pairing(Hn, deg)
    dev = A.device
    fb = torch.as_tensor(pr["fin_birth"], device=dev, dtype=torch.long)
    fd = torch.as_tensor(pr["fin_death"], device=dev, dtype=torch.long)
    fin = torch.stack([d_soft[fb], d_soft[fd]], dim=1) if len(fb) else d_soft.new_zeros((0, 2))
    ess = d_soft[torch.as_tensor(pr["ess"], device=dev, dtype=torch.long)]
    cyc = d_soft[torch.as_tensor(pr["cyc"], device=dev, dtype=torch.long)] if len(pr["cyc"]) else d_soft.new_zeros((0,))
    return fin, ess, cyc


# ---------------------------------------------------------------------------
# bottleneck surrogate
# ---------------------------------------------------------------------------

def _match_finite(X: np.ndarray, Y: np.ndarray, q: float) -> list:
    """Matching of two finite point sets with diagonal allowed: list of (i, j), j = -1 or i = -1
    for the diagonal. gudhi's q-Wasserstein matching (L_inf ground metric) where available,
    else a min-sum assignment on the q-th powers of the L_inf costs."""
    k, l = len(X), len(Y)
    if k == 0 and l == 0:
        return []
    try:
        from gudhi.wasserstein import wasserstein_distance
        _, mt = wasserstein_distance(X.reshape(-1, 2), Y.reshape(-1, 2), matching=True, order=q,
                                     internal_p=INF)
        return [(int(i), int(j)) for i, j in mt]
    except ImportError:
        pass
    from scipy.optimize import linear_sum_assignment
    C = np.zeros((k + l, k + l))
    for i in range(k):
        for j in range(l):
            C[i, j] = max(abs(X[i, 0] - Y[j, 0]), abs(X[i, 1] - Y[j, 1]))
        C[i, l:] = abs(X[i, 1] - X[i, 0]) / 2
    for j in range(l):
        C[k:, j] = abs(Y[j, 1] - Y[j, 0]) / 2
    r, c = linear_sum_assignment(C ** q)
    out = []
    for i, j in zip(r, c):
        if i < k and j < l:
            out.append((int(i), int(j)))
        elif i < k:
            out.append((int(i), -1))
        elif j < l:
            out.append((-1, int(j)))
    return out


def bottleneck_surrogate(fin: torch.Tensor, ess: torch.Tensor, cyc: torch.Tensor, pd0: list, pd1: list,
                         q: float = 10.0, K_max: float | None = None) -> torch.Tensor:
    """B_hat between the soft diagram (fin, ess, cyc) and the target (pd0, pd1): the largest
    matched L_inf distance under a matching computed on detached values. Essential H0 points and
    H1 births match by sorted order; a count mismatch adds a constant penalty K_max per point
    (no gradient: counts are discrete)."""
    dev = fin.device
    terms = [fin.new_zeros(())]
    tf, te = pd_utils._split(pd0)
    tc = sorted(float(b) for b, _ in pd1)
    pen = float(K_max) if K_max is not None else float(max([d for _, d in tf] + te + tc + [1.0]))
    # finite H0
    X = fin.detach().cpu().numpy().reshape(-1, 2)
    Y = np.array(tf, dtype=float).reshape(-1, 2)
    for i, j in _match_finite(X, Y, q):
        if i >= 0 and j >= 0:
            t = torch.as_tensor(Y[j], device=dev, dtype=fin.dtype)
            terms.append((fin[i] - t).abs().max())
        elif i >= 0:
            terms.append((fin[i, 1] - fin[i, 0]).abs() / 2)
        else:
            terms.append(fin.new_tensor(abs(Y[j, 1] - Y[j, 0]) / 2))
    # essential H0 and H1: sorted births
    for soft, target in ((ess, te), (cyc, tc)):
        s_sorted = torch.sort(soft)[0]
        t_sorted = torch.as_tensor(sorted(target), device=dev, dtype=fin.dtype)
        k = min(len(s_sorted), len(t_sorted))
        if k:
            terms.append((s_sorted[:k] - t_sorted[:k]).abs().max())
        if len(s_sorted) != len(t_sorted):
            terms.append(fin.new_tensor(pen * abs(len(s_sorted) - len(t_sorted))))
    return torch.stack(terms).max()


def bottleneck_loss_batch(pred_present: torch.Tensor, node_mask: torch.Tensor, items: list,
                          q: float = 10.0, K_max: float | None = None):
    """Mean B_hat over the batch. pred_present: (bs, n, n) edge probabilities of the clean graph;
    items: GraphItem list (targets pd0, pd1). Returns (loss, per-graph values).

    Computed on a CPU copy (`.cpu()` keeps the autograd graph; the loss is moved back): the
    per-graph diagram code is many tiny ops plus a numpy round trip per graph, which on a GPU
    tensor is one host-device sync each. Same arithmetic, without the syncs."""
    dev = pred_present.device
    pred_present = pred_present.cpu()
    vals = []
    for i, it in enumerate(items):
        n = it.n
        A = pred_present[i, :n, :n]
        A = (A + A.transpose(0, 1)) / 2
        fin, ess, cyc = soft_degree_pd(A)
        vals.append(bottleneck_surrogate(fin, ess, cyc, it.pd0, it.pd1, q=q, K_max=K_max))
    loss = torch.stack(vals).mean()
    return loss.to(dev), [float(v) for v in vals]


# ---------------------------------------------------------------------------
# masked legal-move loss
# ---------------------------------------------------------------------------

def prefix_state(item, n_keep: int, rng) -> State:
    """A valid partial construction of item.adj with n_keep edges: the GFlowNet's terminal
    labelling of the graph, kept in (code, random) order, so every kept edge has a lower or
    equal code than every removed one -- exactly the states a backward walk passes through.
    Quotas are restored by replaying the kept edges with a union-find (no state copies)."""
    sched = item.sched
    term = terminal_state_from_adj(sched, item.adj, rng=rng)
    N = sched.num_nodes
    iu, iv = np.triu_indices(N, 1)
    sel = term.adj[iu, iv]
    eu, ev, codes = iu[sel], iv[sel], term.edge_code[iu, iv][sel]
    order = np.lexsort((rng.random(len(codes)), codes))
    keep = order[:n_keep]
    s = State(sched=sched)
    nt = sched.node_time
    parent = list(range(N))
    cb = nt.astype(np.int64).copy()                 # component birth per root

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e in keep[np.argsort(codes[keep], kind="stable")]:
        u, v, code = int(eu[e]), int(ev[e]), int(codes[e])
        t = timestep_of_code(code)
        ru, rv = find(u), find(v)
        if code % 2 == 1:                           # cycle edge
            s.cycles_rem[t] -= 1
        else:                                       # merge: the younger component dies
            b = max(cb[ru], cb[rv])
            s.deaths_rem[t, b] -= 1
            parent[ru] = rv
            cb[rv] = min(cb[ru], cb[rv])
        s.adj[u, v] = s.adj[v, u] = True
        s.edge_code[u, v] = s.edge_code[v, u] = code
    k = 0
    while k < sched.n and s.deaths_rem[k].sum() == 0 and s.cycles_rem[k] == 0:
        k += 1
    s.k = k
    return s


def legal_pairs(s: State) -> np.ndarray:
    """Symmetric (N, N) bool: pairs that are a legal Merge (either orientation) or Cycle at s."""
    mm = merge_mask(s)
    return mm | mm.T | cycle_mask(s)


def masked_legal_move_loss(logit_present: torch.Tensor, items: list, rng,
                           n_keep: list | None = None):
    """logit_present: (bs, n, n) logits that a pair is an edge of the clean graph. Returns
    (mean loss, number of graphs whose prefix had no legal true next edge -- expected 0).

    The prefix and its legal moves are built per graph in numpy, drawing from rng exactly as
    before; the loss itself is one batched masked logsumexp over the stacked masks, instead of
    per-graph tensor ops with a host-device copy and sync each (1024 syncs per step at QM9's
    batch). Equal to _masked_legal_move_loss_loop up to float rounding (tests check 1e-6)."""
    bs, N, _ = logit_present.shape
    legal_b = np.zeros((bs, N, N), dtype=bool)
    target_b = np.zeros((bs, N, N), dtype=bool)
    use = np.zeros(bs, dtype=bool)
    bad = 0
    for i, it in enumerate(items):
        m = it.m
        if m == 0:
            continue
        nk = int(rng.integers(0, m)) if n_keep is None else int(n_keep[i])
        s = prefix_state(it, nk, rng)
        n = it.n
        lg = legal_pairs(s) & np.triu(np.ones((n, n), dtype=bool), 1)
        tg = lg & it.adj & ~s.adj
        if not tg.any():
            bad += 1
            continue
        legal_b[i, :n, :n] = lg
        target_b[i, :n, :n] = tg
        use[i] = True
    if not use.any():
        return logit_present.new_zeros(()), bad
    dev = logit_present.device
    L = (logit_present + logit_present.transpose(1, 2)) / 2
    ninf = torch.tensor(float("-inf"), dtype=L.dtype, device=dev)
    lg = torch.from_numpy(legal_b).to(dev)
    tg = torch.from_numpy(target_b).to(dev)
    idx = torch.from_numpy(np.flatnonzero(use)).to(dev)
    lse_legal = torch.where(lg, L, ninf).flatten(1)[idx].logsumexp(-1)
    lse_target = torch.where(tg, L, ninf).flatten(1)[idx].logsumexp(-1)
    return (lse_legal - lse_target).mean(), bad


def _masked_legal_move_loss_loop(logit_present: torch.Tensor, items: list, rng,
                                 n_keep: list | None = None):
    """The original per-graph implementation, kept as the reference the batched one is tested
    against."""
    losses = []
    bad = 0
    for i, it in enumerate(items):
        m = it.m
        if m == 0:
            continue
        nk = int(rng.integers(0, m)) if n_keep is None else int(n_keep[i])
        s = prefix_state(it, nk, rng)
        legal = legal_pairs(s)
        n = it.n
        L = logit_present[i, :n, :n]
        L = (L + L.transpose(0, 1)) / 2
        triu = np.triu(np.ones((n, n), dtype=bool), 1)
        legal_t = torch.as_tensor(legal & triu, device=L.device)
        target = torch.as_tensor(legal & triu & it.adj & ~s.adj, device=L.device)
        if not bool(target.any()):
            bad += 1
            continue
        losses.append(torch.logsumexp(L[legal_t], 0) - torch.logsumexp(L[target], 0))
    if not losses:
        return logit_present.new_zeros(()), bad
    return torch.stack(losses).mean(), bad


def replay_with_env(item, n_keep: int, rng) -> State:
    """Reference for tests: the same prefix built through TopoEnv.step (with copies)."""
    sched = item.sched
    term = terminal_state_from_adj(sched, item.adj, rng=rng)
    N = sched.num_nodes
    iu, iv = np.triu_indices(N, 1)
    sel = term.adj[iu, iv]
    eu, ev, codes = iu[sel], iv[sel], term.edge_code[iu, iv][sel]
    order = np.lexsort((rng.random(len(codes)), codes))
    env = TopoEnv(sched)
    s = env.new()
    for e in order[:n_keep]:
        u, v, code = int(eu[e]), int(ev[e]), int(codes[e])
        if code % 2 == 1:
            s = env.step(s, GraphAction(GraphActionType.Cycle, u=u, v=v))
        else:
            _, cb = s.components()
            du, dv = (u, v) if cb[u] >= cb[v] else (v, u)       # u = the dying side
            s = env.step(s, GraphAction(GraphActionType.Merge, u=du, v=dv))
    return s


# --- TAGG's PDM loss, imported not reimplemented -----------------------------------

_PDM = None


def _tagg_pdm():
    """TAGG's own pdm_loss. Imported from their tree so our PDM column is their column: a second
    implementation of a 1-Wasserstein distance between degree-filtration barcodes would be a
    different number and the grid row would not be comparable to their published one."""
    global _PDM
    if _PDM is None:
        from .paper_metrics import _tagg_stats
        _tagg_stats()                                   # performs the sys.path insert and stubbing
        from src.metrics.train_metrics import pdm_loss
        _PDM = pdm_loss
    return _PDM


def pdm_loss_batch(adj_true: torch.Tensor, prob_pred: torch.Tensor, node_mask: torch.Tensor):
    """(loss, n_scored). adj_true (bs,n,n) {0,1}, prob_pred (bs,n,n) edge probabilities in [0,1].

    TAGG's pdm_loss binarises the prediction at 0.5 while keeping gradients, builds the 0-dim
    barcode of each graph under the degree filtration, and takes the 1-Wasserstein distance between
    the two. It skips a graph whose barcode has a single bar, so it can return 0 on a batch of
    trivial graphs -- n_scored reports how many actually contributed.
    """
    fn = _tagg_pdm()
    # TAGG's barcode code calls .item() / float() per vertex and edge; on GPU tensors each of those
    # is a host-device sync (~10 s per QM9 batch of 1024). It gets CPU copies instead -- `.cpu()`
    # keeps the autograd graph, so gradients still reach the model -- and the loss moves back.
    dev = prob_pred.device
    adj_true, prob_pred, node_mask = adj_true.cpu(), prob_pred.cpu(), node_mask.cpu()
    rows_t, rows_p, n = [], [], 0
    for i in range(adj_true.shape[0]):
        k = int(node_mask[i].sum())
        if k < 2:
            continue
        rows_t.append(adj_true[i, :k, :k])
        rows_p.append(prob_pred[i, :k, :k])
        n += 1
    if not rows_t:
        return prob_pred.new_zeros(()).to(dev), 0
    out = fn(rows_t, rows_p)
    if not torch.is_tensor(out):
        # TAGG's pdm_loss starts from the int 0 and skips every graph whose predicted barcode is
        # empty (no probability above 0.5). On a sparse dataset early in training (enzymes, ~12 %
        # density) that is the whole batch, and it hands back the plain int. A zero tensor is the
        # same value with no gradient path, which the balancer already treats as "no influence".
        return prob_pred.new_zeros(()).to(dev), 0
    return out.to(dev), n
