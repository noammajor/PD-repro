"""Multi-step feasibility test for the DEGREE filtration (``--feasibility exact``).

A move is kept only if the state it leads to passes ``feasible(filt, s)``. The test is SOUND:
it returns False only for states from which no sequence of legal moves reaches a finished
state (so no completable state, and no path to a compliant terminal, is ever removed: pure
pruning, P_B's parent sets are unchanged). It is not complete in general -- a state that
passes can still be a dead end -- but on comm20 it removes almost all of them (see the
numbers in the step-2 report).

The MDP rules it is built from (actions.py / env.py):
  R1  stages k ascend; an edge placed at stage k joins two existing vertices, one of them born
      at k, so its stage is max(node_time u, node_time v) = k. A stage is left once its quotas
      are spent and never revisited: no edge of an earlier stage can be added later.
  R2  at stage k the remaining merges deaths_rem[k, b] (join a component of birth b into one of
      birth <= b, killing the younger) all come before the cycles_rem[k] cycles (an edge inside
      one component); E_t = deaths_rem[t].sum() + cycles_rem[t] edges are owed at stage t.
  R3  capacity: vertex v ends with degree D[v] = node_time[v]; cap = D - degree >= 0 always.
A finished state has served every quota, so it has sum_t E_t more edges than s and (the edge
count fixed by the diagram is half the degree sum, capacities never go negative) every
capacity is exactly 0.

CONDITIONS (all evaluated on the state s itself):

C1  degree / stage realisability (an integer program, exact for these constraints).
    Variables x_e in {0, 1} for every OPEN pair e = (u, v): not adjacent, cap u > 0, cap v > 0,
    stage t(e) = max(node_time) >= k with E_t > 0, and -- in the cycle phase of stage k
    (deaths_rem[k] all 0) -- a stage-k pair only if u and v are in the same component.
    Constraints: sum_{e at v} x_e = cap[v] for every v; sum_{e of stage t} x_e = E_t for every t.
    Soundness: take any completion and let F be the edges it adds. Every e in F is a
    non-adjacent pair whose endpoints both still had capacity, placed at stage t(e) >= k (R1),
    at a stage that still owed an edge; the completion adds exactly E_t edges at stage t (R2)
    and exactly cap[v] edges at v (finished => capacity 0). In the cycle phase every
    remaining stage-k edge is a cycle, i.e. inside one component at the time it is placed, and
    cycles never change components, so its endpoints share a component of s. Hence the
    indicator vector of F satisfies every constraint: if the program is infeasible, no
    completion exists. (Solved with scipy's HiGHS MILP; tiny: <= N(N-1)/2 binaries.)

C2  the end of the current phase, searched exhaustively (bounded).
    The cycle gate fixes what can happen next: in the merge phase of stage k only merges, in
    the cycle phase only cycles. So s is completable only if some LEGAL move of its phase
    (structure + capacity, R2/R3) leads to a completable child. When few moves of the phase
    remain (at most MERGE_DEPTH = 2 merges, or at most CYCLE_DEPTH = 2 cycles) the test tries
    every such move (both orientations of a tied merge give the same child, so each unordered
    pair once) and requires the child to pass C1 and -- if C2 applies to the child as well,
    which includes the first phase of the NEXT stage -- this search again. Soundness: it
    answers False only when every legal move of the phase was tried and every child failed a
    sound test. Definite answers are memoised on the state (same adjacency, stage and quotas =>
    same answer); a search is bounded by SEARCH_BUDGET (2000) children per call, and when
    skipped or cut off it answers True (not memoised), which can only let a dead end through,
    never block a completable state.
    (Moves used by C1's solution are tried first: speed only.)

    Speed, not soundness: C1's solution of a state is cached and REPAIRED for each child
    (drop the move's edge if the solution has it, else a 2-swap); a repaired candidate is used
    only after it is verified against the child's own program (_valid), so the answer is the
    same as solving afresh -- the solver runs only when no repair verifies.

C3  trivially: a finished state passes, and a state whose capacities or quotas are
    inconsistent (cap < 0, sum cap != 2 sum E) fails -- neither can occur on a reachable
    state of the degree MDP; the check guards the test's own assumptions.

What is NOT checked (the completeness gap): the component structure of LATER stages -- which
old components a later stage's merges can join, and that its cycles have room inside the
groups those merges form -- beyond the next phase C2 reaches, and anything its budget cuts
off.
"""
from __future__ import annotations

import numpy as np

SEARCH_BUDGET = 2000      # C2: children tried per search before answering "unknown" (True)
MERGE_DEPTH = 2           # C2 runs when at most this many merges remain (merge phase) ...
CYCLE_DEPTH = 2           # ... or at most this many cycles remain (cycle phase) at stage k
MEMO_MAX = 200_000


def _stage_edges(s) -> np.ndarray:
    return s.deaths_rem.sum(1) + s.cycles_rem


def _cycle_phase(s) -> bool:
    return int(s.deaths_rem[s.k].sum()) == 0


def _valid(F: np.ndarray, s, cap: np.ndarray, E: np.ndarray) -> bool:
    """Is the edge set F ((m, 2) pairs, u < v, no repeats) a solution of C1's program on s?"""
    if len(F) != int(E.sum()):
        return False
    if len(F) == 0:
        return not cap.any()
    nt = s.sched.node_time
    u, v = F[:, 0], F[:, 1]
    st = np.maximum(nt[u], nt[v])
    if s.adj[u, v].any() or (st < s.k).any():
        return False
    if _cycle_phase(s):
        here = st == s.k
        if here.any():
            cid, _ = s.components()
            if (cid[u[here]] != cid[v[here]]).any():
                return False
    N = len(nt)
    if not np.array_equal(np.bincount(u, minlength=N) + np.bincount(v, minlength=N), cap):
        return False
    return np.array_equal(np.bincount(st, minlength=len(E))[:len(E)], E)


def _solve(s, cap: np.ndarray, E: np.ndarray):
    """C1's integer program by HiGHS: a solution (m, 2) or None if infeasible."""
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import coo_matrix
    nt = s.sched.node_time
    N, k = len(nt), s.k
    iu, iv = np.triu_indices(N, 1)
    st = np.maximum(nt[iu], nt[iv])
    ok = (~s.adj[iu, iv]) & (cap[iu] > 0) & (cap[iv] > 0) & (st >= k)
    ok &= E[np.minimum(st, len(E) - 1)] > 0
    if _cycle_phase(s):                                  # stage-k pairs inside a component
        cid, _ = s.components()
        ok &= ~((st == k) & (cid[iu] != cid[iv]))
    iu, iv, st = iu[ok], iv[ok], st[ok]
    P = len(iu)
    vs = np.flatnonzero(cap > 0)
    stages = np.flatnonzero(E > 0)
    # cheap necessary checks first: every vertex / stage has enough open pairs
    if P == 0 or (np.bincount(np.concatenate([iu, iv]), minlength=N)[vs] < cap[vs]).any():
        return None
    if (np.bincount(st, minlength=len(E))[stages] < E[stages]).any():
        return None
    vrow = np.full(N, -1, dtype=np.int64)
    vrow[vs] = np.arange(len(vs))
    srow = np.full(len(E), -1, dtype=np.int64)
    srow[stages] = len(vs) + np.arange(len(stages))
    r = np.concatenate([vrow[iu], vrow[iv], srow[st]])
    c = np.tile(np.arange(P), 3)
    A = coo_matrix((np.ones(3 * P), (r, c)), shape=(len(vs) + len(stages), P)).tocsr()
    b = np.concatenate([cap[vs], E[stages]]).astype(float)
    res = milp(np.zeros(P), constraints=LinearConstraint(A, b, b), integrality=np.ones(P),
               bounds=Bounds(0, 1))
    if res.status != 0:
        return None
    pick = np.round(res.x).astype(bool)
    return np.stack([iu[pick], iv[pick]], axis=1)


def _repairs(F: np.ndarray, u: int, v: int):
    """Candidate solutions for the child s + (u, v), from a solution F of s: F minus (u, v)
    if it is in F, else every 2-swap F - {(u, a), (v, b)} + {(a, b)}. Only CANDIDATES -- each
    is checked with _valid before use, so this affects speed, never the answer."""
    a, b = min(u, v), max(u, v)
    hit = (F[:, 0] == a) & (F[:, 1] == b)
    if hit.any():
        yield F[~hit]
        return
    at_u = np.flatnonzero((F[:, 0] == u) | (F[:, 1] == u))
    at_v = np.flatnonzero((F[:, 0] == v) | (F[:, 1] == v))
    have = {(int(x), int(y)) for x, y in F}
    for i in at_u:
        x = int(F[i, 0] + F[i, 1] - u)
        for j in at_v:
            if i == j:
                continue
            y = int(F[j, 0] + F[j, 1] - v)
            if x == y:
                continue
            p = (min(x, y), max(x, y))
            if p in have:
                continue
            keep = np.ones(len(F), dtype=bool)
            keep[[i, j]] = False
            yield np.concatenate([F[keep], np.array([p], dtype=F.dtype)])


def certificate(filt, s, hint=None):
    """C1 (with C3's guard): a solution of the degree / stage program of s, or None when it
    has none (then s is not completable). ``hint`` = (solution of the parent, (u, v) the move
    that made s): repaired candidates are tried before the solver. Memoised on the plug-in."""
    memo = filt.__dict__.setdefault("_cert_memo", {})
    key = _key(s)
    if key in memo:
        return memo[key]
    if len(memo) > MEMO_MAX:
        memo.clear()
    stats = filt.__dict__.setdefault("feas_stats", {"calls": 0, "budget_hits": 0, "milp": 0})
    stats["calls"] += 1
    cap = filt.capacity(s)
    E = _stage_edges(s)
    F = None
    if (cap < 0).any() or int(cap.sum()) != 2 * int(E.sum()):
        pass                                             # C3: inconsistent, not completable
    elif int(cap.sum()) == 0:
        F = np.zeros((0, 2), dtype=np.int64)
    else:
        if hint is not None and hint[0] is not None:
            for cand in _repairs(hint[0], *hint[1]):
                if _valid(cand, s, cap, E):
                    F = cand
                    break
        if F is None:
            stats["milp"] = stats.get("milp", 0) + 1
            F = _solve(s, cap, E)
    memo[key] = F
    return F


def _key(s):
    return (s.k, s.adj.tobytes(), s.deaths_rem.tobytes(), s.cycles_rem.tobytes())


def _need_search(s) -> bool:
    """C2 applies: few merges left in the merge phase, or few cycles left in the cycle phase."""
    if s.done:
        return False
    r = int(s.deaths_rem[s.k].sum())
    return r <= MERGE_DEPTH if r > 0 else int(s.cycles_rem[s.k]) <= CYCLE_DEPTH


def _search(filt, s, F, budget):
    """C2: some legal move of the current phase (merges in the merge phase, cycles in the cycle
    phase -- the cycle gate allows nothing else) leads to a child that passes C1 and, if C2
    applies to the child too (same stage, or the next stage's own test), this search again.
    F = a C1 solution of s; its edges are tried first (their children's C1 solutions come
    for free). Returns (answer, definite): an answer reached through a cut-off (budget) is
    True and NOT definite, and is never memoised, so a state the rollout reaches later gets a
    fresh search. Called with the plug-in's rule switched to capacity-only (filt._in_feas)."""
    memo = filt.__dict__.setdefault("_search_memo", {})
    key = _key(s)
    hit = memo.get(key)
    if hit is not None:
        return hit, True
    if len(memo) > MEMO_MAX:
        memo.clear()
    from filt_gfn.actions import cycle_mask, merge_mask
    from filt_gfn.filtrations.base import child_of
    is_cycle = _cycle_phase(s)
    m = cycle_mask(s) if is_cycle else merge_mask(s)     # structure + capacity only
    iu, iv = np.nonzero(np.triu(m | m.T, 1))
    if len(iu) and len(F):
        inF = np.zeros(m.shape, dtype=bool)
        inF[F[:, 0], F[:, 1]] = True
        order = np.argsort(~inF[iu, iv], kind="stable")
        iu, iv = iu[order], iv[order]
    for u, v in zip(iu.tolist(), iv.tolist()):
        if budget[0] <= 0:
            filt.feas_stats["budget_hits"] += 1
            return True, False                           # unknown: never block (soundness)
        budget[0] -= 1
        c = child_of(s, u, v, is_cycle)
        Fc = certificate(filt, c, (F, (u, v)))
        if Fc is None:
            continue
        if not _need_search(c):
            memo[key] = True
            return True, True
        ok, definite = _search(filt, c, Fc, budget)
        if ok:
            if definite:
                memo[key] = True
            return True, definite
    memo[key] = False
    return False, True


def feasible(filt, s, hint=None) -> bool:
    """Sound test: False => no completion of s exists (C1, C2, C3 above). ``hint`` as in
    ``certificate``."""
    if s.done:
        return True
    F = certificate(filt, s, hint)
    if F is None:
        return False
    if not _need_search(s):
        return True
    prev = filt._in_feas
    filt._in_feas = True
    try:
        return _search(filt, s, F, [SEARCH_BUDGET])[0]
    finally:
        filt._in_feas = prev
