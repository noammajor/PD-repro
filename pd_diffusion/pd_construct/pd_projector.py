"""Constructive final step: a proposal matrix -> an exactly PD-compliant graph, or "stuck".

The denoiser's clean-edge probabilities are only a
*proposal*: edges are inserted one at a time under the GFlowNet's own hard masks
(``topo_gfn.actions.merge_mask`` / ``cycle_mask``) and transition (``topo_gfn.env.TopoEnv.step``),
so a completed graph is compliant by the same argument as a GFN sample, and a run with no legal
move left is reported as stuck -- never returned as compliant. Pure numpy; torch-free.

Vertex order is the schedule's (ascending target degree, stable); ``to_schedule_order`` /
``from_schedule_order`` convert.
"""
from __future__ import annotations

import networkx as nx
import numpy as np

from . import PD_GRAPH_GEN  # noqa: F401  (sets sys.path for topo_gfn)
from topo_gfn.actions import timestep_of_code, GraphAction, GraphActionType, PDSchedule, State, cycle_mask, merge_mask
from topo_gfn.env import TopoEnv


# ---------------------------------------------------------------------------
# vertex order
# ---------------------------------------------------------------------------

def to_schedule_order(adj) -> tuple[np.ndarray, np.ndarray]:
    """(adj_sorted, perm): vertices by ascending degree (stable argsort, the numbering
    ``PDSchedule.from_pd`` / ``terminal_state_from_adj`` use). perm[new] = old index."""
    A = np.asarray(adj) != 0
    perm = np.argsort(A.sum(1), kind="stable")
    return A[np.ix_(perm, perm)], perm


def from_schedule_order(adj_sorted, perm) -> np.ndarray:
    """Undo ``to_schedule_order``: adj in the original vertex order."""
    A = np.asarray(adj_sorted)
    out = np.zeros_like(A)
    out[np.ix_(perm, perm)] = A
    return out


def uniform_proposal(N: int) -> np.ndarray:
    """No preference: every legal move equally likely (Algorithm 3's regime)."""
    return np.ones((N, N), dtype=float)


# ---------------------------------------------------------------------------
# legal moves and the sampler
# ---------------------------------------------------------------------------

def legal_moves(s: State):
    """(types, us, vs) of every legal forward move at ``s``.

    Merges are ORDERED ([u, v]: u's component dies into v's), cycles SYMMETRIC, so a cycle is
    listed once (upper triangle) -- the env treats (u, v) and (v, u) as the same cycle, and
    listing both would double its sampling weight.
    """
    mu, mv = np.nonzero(merge_mask(s))
    cu, cv = np.nonzero(np.triu(cycle_mask(s), 1))
    types = np.concatenate([np.zeros(len(mu), dtype=np.int64), np.ones(len(cu), dtype=np.int64)])
    return types, np.concatenate([mu, cu]), np.concatenate([mv, cv])


def _pick(scores: np.ndarray, rng, temperature: float) -> int:
    """Index sampled with p ∝ scores ** (1 / temperature); temperature <= 0 is greedy
    (ties broken uniformly). Done in log space so tiny temperatures do not under/overflow."""
    if temperature <= 0:
        best = np.flatnonzero(scores == scores.max())
        return int(rng.choice(best))
    logw = np.log(scores) / temperature
    logw -= logw.max()
    w = np.exp(logw)
    return int(rng.choice(len(w), p=w / w.sum()))


PROPERTIES = {
    # name -> predicate on an nx.Graph; must be closed under taking subgraphs (ConStruct's
    # requirement for a blocked-edge projector), which planarity and acyclicity are
    "planar": lambda G: nx.check_planarity(G)[0],
    "tree": lambda G: nx.is_forest(G),
}


def complete(sched: PDSchedule, proposal, rng, temperature: float = 1.0, eps: float = 1e-3,
             max_steps: int | None = None, backtrack: int = 0, property: str | None = None,
             start: State | None = None) -> dict:
    """Build a graph for ``sched`` edge by edge under the GFN masks, guided by ``proposal``.

    proposal : (N, N) nonnegative scores in the schedule's vertex order (probability that the
        pair is an edge of the final graph). It is symmetrised; only legal pairs are ever used.
    At each state one legal (type, u, v) is sampled with probability proportional to
    (proposal[u, v] + eps) ** (1 / temperature) and applied with ``TopoEnv.step``.

    backtrack: when the state is a dead end, undo every edge of the latest
    timestep (the env's own backward steps, which restore the quotas) and redo it with fresh
    draws, up to ``backtrack`` times per call. Exactness is unaffected: the result is still a
    trajectory of the masked process.

    property ("planar" | "tree" | None): ConStruct-style projector inside the constructive
    step -- a picked edge that would break the property is rejected and the pair blocked for the
    rest of the attempt (the graph only grows here, so a blocked pair stays invalid; the blocked
    set is cleared after a backtrack). A completed sample then has the exact diagram AND the
    property. ``rejected`` counts the rejections.

    Returns dict(adj (N, N) bool in schedule order, complete, edges_placed, k_stuck, steps,
    backtracks, rejected). ``complete`` is True iff every quota of the schedule is served -- then the graph
    has exactly the target diagram. Otherwise the state is a dead end (quotas left, no legal
    move) or ``max_steps`` was hit; ``k_stuck`` is its timestep.
    """
    rng = np.random.default_rng() if rng is None else rng
    N = sched.num_nodes
    P = np.asarray(proposal, dtype=float)
    if P.shape != (N, N):
        raise ValueError(f"proposal shape {P.shape} != ({N}, {N})")
    # a NaN / inf / negative score would abort the whole sampling job inside the pick (M2 review)
    P = np.clip(np.nan_to_num(P, nan=0.0, posinf=1e300, neginf=0.0), 0.0, None)
    P = 0.5 * (P + P.T) + eps
    if max_steps is None:
        max_steps = sched.num_edges                      # one edge per step, never more

    valid_fn = PROPERTIES[property] if property else None
    if property and property not in PROPERTIES:
        raise ValueError(f"unknown property {property!r}; known: {sorted(PROPERTIES)}")
    env = TopoEnv(sched)
    # With the mask running inside absorbing denoising the chain already built a legal partial
    # graph, so the constructive ending CONTINUES from it instead of restarting from empty. Without
    # a start the behaviour is unchanged.
    # env.new(), not State(sched): the env skips timesteps with no quota (also after every
    # step, inside step()), so there is no advance action to sample here.
    s = env.new() if start is None else start.copy()
    steps = 0
    backtracks = 0
    rejected = 0
    blocked = np.zeros((N, N), dtype=bool)
    G = nx.empty_graph(N) if valid_fn else None
    while True:
        pass_steps = 0
        while not s.done:
            types, us, vs = legal_moves(s)
            if valid_fn is not None and len(us):
                ok = ~blocked[us, vs]
                types, us, vs = types[ok], us[ok], vs[ok]
            if len(us) == 0 or pass_steps >= max_steps:
                break                                    # stuck (dead end) or budget exhausted
            i = _pick(P[us, vs], rng, temperature)
            u, v = int(us[i]), int(vs[i])
            if valid_fn is not None:
                G.add_edge(u, v)
                if not valid_fn(G):
                    G.remove_edge(u, v)
                    blocked[u, v] = blocked[v, u] = True
                    rejected += 1
                    continue                             # pick again among the unblocked legal moves
            t = GraphActionType.Merge if types[i] == 0 else GraphActionType.Cycle
            s = env.step(s, GraphAction(t, u=u, v=v))
            steps += 1
            pass_steps += 1
        if s.done or backtracks >= backtrack or s.edges_placed == 0:
            break
        # undo the latest timestep: parents() lists the max-code edges, so removing them until the
        # max code's timestep changes clears exactly that timestep (cycles first, then merges)
        pas = env.parents(s)
        level = max(timestep_of_code(int(s.edge_code[a.u, a.v])) for a in pas)
        while pas and timestep_of_code(int(s.edge_code[pas[0].u, pas[0].v])) == level:
            s = env.backward_step(s, pas[int(rng.integers(len(pas)))])
            pas = env.parents(s)
        backtracks += 1
        if valid_fn is not None:                         # the graph shrank: blocked pairs may be valid again
            blocked[:] = False
            G = nx.from_numpy_array(s.adj.astype(int))
            G.add_nodes_from(range(N))

    # done (all quotas spent) implies exact compliance for every realisable diagram (M2 review); the
    # degree check makes the flag unconditional, so a non-realisable diagram can never read as complete
    done = bool(s.done) and bool(np.array_equal(s.adj.sum(1), sched.node_time))
    return {
        "adj": s.adj.copy(),
        "complete": done,
        "edges_placed": s.edges_placed,
        "k_stuck": None if done else int(s.k),
        "steps": steps,
        "backtracks": backtracks,
        "rejected": rejected,
    }


def complete_best_of(sched: PDSchedule, proposal, rng, k_max: int = 1, **kw) -> dict:
    """Up to ``k_max`` independent attempts of ``complete``; the first complete one is returned,
    else the attempt that placed the most edges. Adds ``attempts`` (number made)."""
    rng = np.random.default_rng() if rng is None else rng
    best = None
    for a in range(1, max(1, int(k_max)) + 1):
        r = complete(sched, proposal, rng, **kw)
        r["attempts"] = a
        if r["complete"]:
            return r
        if best is None or r["edges_placed"] > best["edges_placed"]:
            best = r
    best["attempts"] = a
    return best


# --- The construction mask inside absorbing denoising ----------------------------------

def _masks(s: State):
    """(merge_mask(s), cycle_mask(s)), cached on the state object. Both depend on the construction
    state only and ``TopoEnv.step`` returns a new State, so a state's masks are computed once however
    many proposals are tested against it. Keyed like ``State.components``' own cache."""
    key = (s.k, int(s.adj.sum()))
    c = getattr(s, "_mask_cache", None)
    if c is None or c[0] != key:
        c = (key, merge_mask(s), cycle_mask(s))
        s._mask_cache = c
    return c[1], c[2]


def never_legal(s: State, us, vs) -> np.ndarray:
    """Per pair: (u, v) is illegal at ``s`` and at every state reachable from it by forward moves,
    so a deferred proposal for it can be dropped. The construction only grows and its timestep k
    only rises, hence a pair is dead when
      - the construction is finished, or the pair is already an edge;
      - its stage max(f(u), f(v)) is behind k (a move needs an endpoint born at the current k);
      - an endpoint has no capacity left (degrees never fall);
      - it is at the current stage, inside one component, and the stage's cycle quota is spent;
      - it is at the current stage, across two components, and the stage's deaths are all served
        (no merge is left at k, cycles do not join components, and after k the stage is behind).
    Everything else can still become legal: a later stage opens once the earlier quotas are served,
    the cycle gate opens once the stage's deaths are served, and the elder rule's verdict on a merge
    changes as components merge."""
    us, vs = np.asarray(us, dtype=np.int64), np.asarray(vs, dtype=np.int64)
    if s.done:
        return np.ones(len(us), dtype=bool)
    k, nt, cap = s.k, s.sched.node_time, s.capacity
    stage = np.maximum(nt[us], nt[vs])
    comp_id, _ = s.components()
    same = comp_id[us] == comp_id[vs]
    cur = stage == k
    return ((stage < k) | s.adj[us, vs] | (cap[us] <= 0) | (cap[vs] <= 0)
            | (cur & same & (s.cycles_rem[k] <= 0))
            | (cur & ~same & (s.deaths_rem[k].sum() <= 0)))


def masked_insertions(env: TopoEnv, s: State, pairs, score, rng=None,
                      block: set | None = None, pending: list | None = None) -> tuple[State, list, list]:
    """Filter one absorbing reverse step's proposed insertions through the construction mask.

    ConStruct's reverse only ever ADDS edges -- its own projector asserts it -- so each state is a
    growing subgraph of the empty graph, which is exactly the partial construction the mask needs.
    This is what makes the mask usable here and not under switching, where a state is an unordered
    whole graph and legality has no referent.

    pairs : [(u, v)] proposed this step, in schedule order.
    score : (N, N) the denoiser's edge scores at THIS step. Candidates are tried best first, so that
            when two compete for the same quota the model's current preference wins.
    pending : optional list the caller keeps per graph (pd_mask_rev 2). Legality here is not
            monotone: the construction is strictly stage-ordered, so a proposal for a later stage is
            illegal only UNTIL the earlier quotas are served, and a cycle only until its stage's
            deaths are. Such a proposal used to be dropped, to return only if the chain happened to
            re-propose it while its stage was open; on comm20 that left about half the edges
            unplaced. With ``pending`` a proposal the mask defers is kept and retried, here and in
            later calls, so it is inserted as soon as it becomes legal. The list is updated in
            place: on return it holds the proposals still deferred, minus those that can never
            become legal (``never_legal``), which bounds it. The caller must keep deferred pairs
            ABSENT from the chain's graph -- the state's adjacency is the graph.
    block : ablation, OFF by default: a set of pairs to refuse without testing; a rejected pair is
            added to it and never tried again (single pass, no retries, ``pending`` ignored).
            ConStruct's reason for blocking does NOT transfer: planarity is monotone, so an edge
            that breaks it can never become safe, whereas our legality moves in both directions.
            Measured on comm20 with random proposals, blocking completed 1 of 30 against 5 of 30
            without it.

    Without ``block``: the best-scoring candidate that is legal NOW is applied, and the scan starts
    again, until none is legal -- so a proposal that an acceptance in the same call makes legal is
    inserted in that call (it used to get one test, at whatever state the pass had reached). The
    masks are computed once per state (``_masks``), i.e. once per acceptance, not once per proposal;
    since every candidate left over is illegal at the returned state, a later call needs no retest
    until that call itself moves the state.

    Returns (state after the accepted moves, accepted pairs -- which may include earlier calls'
    deferred proposals --, this call's proposals that were not accepted).
    """
    if block is not None:
        acc, rej = [], []
        order = sorted(pairs, key=lambda uv: -float(score[uv[0], uv[1]]))
        for u, v in order:
            if (u, v) in block:
                rej.append((u, v))
                continue
            mm, cm = _masks(s)
            if mm[u, v] or mm[v, u]:
                a, b = (u, v) if mm[u, v] else (v, u)          # merge is ordered: a dies into b
                s = env.step(s, GraphAction(GraphActionType.Merge, a, b))
                acc.append((u, v))
            elif cm[u, v]:
                s = env.step(s, GraphAction(GraphActionType.Cycle, u, v))
                acc.append((u, v))
            else:
                rej.append((u, v))
                block.add((u, v))
        return s, acc, rej

    cand, seen = [], set()
    n_old = 0
    for i, (u, v) in enumerate(list(pending or []) + list(pairs)):
        u, v = int(u), int(v)
        key = (u, v) if u < v else (v, u)
        if key not in seen:
            seen.add(key)
            cand.append((u, v))
            n_old += i < len(pending or [])
    if not cand:
        return s, [], []
    us = np.array([c[0] for c in cand], dtype=np.int64)
    vs = np.array([c[1] for c in cand], dtype=np.int64)
    is_new = np.arange(len(cand)) >= n_old
    order = np.argsort(-np.asarray(score, dtype=float)[us, vs], kind="stable")     # best first
    us, vs, is_new = us[order], vs[order], is_new[order]
    alive = np.ones(len(cand), dtype=bool)
    acc = []
    while True:
        mm, cm = _masks(s)
        merge = mm[us, vs] | mm[vs, us]
        legal = alive & (merge | cm[us, vs])
        if not legal.any():
            break
        i = int(np.argmax(legal))                              # the best-scoring legal candidate
        u, v = int(us[i]), int(vs[i])
        if merge[i]:
            a, b = (u, v) if mm[u, v] else (v, u)              # merge is ordered: a dies into b
            s = env.step(s, GraphAction(GraphActionType.Merge, a, b))
        else:
            s = env.step(s, GraphAction(GraphActionType.Cycle, u, v))
        acc.append((u, v))
        alive[i] = False
    rej = [(int(us[i]), int(vs[i])) for i in np.flatnonzero(alive & is_new)]
    if pending is not None:
        keep = alive & ~never_legal(s, us, vs)
        pending[:] = [(int(us[i]), int(vs[i])) for i in np.flatnonzero(keep)]
    return s, acc, rej
