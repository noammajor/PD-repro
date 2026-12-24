"""Filtration GFN MDP: action types, target PD schedules, states, and the forward / backward masks
for building a graph edge by edge so that its persistence diagram, under the run's filtration
(plug-in, see filtrations/), matches a target."""
from __future__ import annotations

import enum
import re
from dataclasses import dataclass, field
from functools import cached_property
from typing import NamedTuple, Optional

import numpy as np


class GraphActionType(enum.Enum):
    # Forward actions
    Stop = enum.auto()
    Merge = enum.auto()
    Cycle = enum.auto()
    # Backward actions
    BckMerge = enum.auto()   # "unmerge"
    BckCycle = enum.auto()   # "break cycle"

    @cached_property
    def cname(self):
        return re.sub(r"(?<!^)(?=[A-Z])", "_", self.name).lower()

    @cached_property
    def mask_name(self):
        return self.cname + "_mask"

    @cached_property
    def is_backward(self):
        return self.name.startswith(("Bck", "Remove"))


class ActionIndex(NamedTuple):
    """Index of an action, mirroring SynFlowNet's ActionIndex.

    Different action types produce logit tensors of different shapes: Stop is
    (1, 1) while Merge and Cycle are (n, n) over node pairs, so it is convenient
    to carry the action as a tuple of indices.
    """

    action_type: int              # index into action_type_order / bck_action_type_order
    row_idx: Optional[int] = None  # u -- for Merge this is the DYING side
    col_idx: Optional[int] = None  # v -- for Merge this is the SURVIVING side


class GraphAction:
    def __init__(self, action: GraphActionType, u: int = None, v: int = None):
        """A single graph-building action.

        Parameters
        ----------
        action : GraphActionType
            the action type
        u : int, optional
            first endpoint.  For Merge this is the dying side; Stop has none.
        v : int, optional
            second endpoint.  For Merge this is the surviving side.
        """
        self.action: GraphActionType = action
        self.u: Optional[int] = u
        self.v: Optional[int] = v

    def __repr__(self):
        attrs = ", ".join(str(i) for i in [self.u, self.v] if i is not None)
        return f"<{self.action}, {attrs}>"

    def __eq__(self, other):
        return (isinstance(other, GraphAction) and self.action is other.action
                and self.u == other.u and self.v == other.v)

    def __hash__(self):
        return hash((self.action, self.u, self.v))


# Order fixes the layout the model's logit list must match, exactly as
# SynFlowNet's ReactionTemplateEnvContext.action_type_order does.
DEFAULT_ACTION_TYPE_ORDER = [
    GraphActionType.Stop,
    GraphActionType.Merge,
    GraphActionType.Cycle,
]
DEFAULT_BCK_ACTION_TYPE_ORDER = [
    GraphActionType.BckMerge,
    GraphActionType.BckCycle,
]


# ---------------------------------------------------------------------------
# Target schedule
# ---------------------------------------------------------------------------

@dataclass
class PDSchedule:
    """The deterministic part of the process, derived from the target PD.

    ``node_time[v]`` is vertex v's birth time, which under a degree filtration
    is also its intended final degree.  Vertices are numbered in the order
    Algorithm 3 creates them (ascending birth time).

    ``deaths[k, b]`` is how many components of birth-time b must die at k.
    ``cycles[k]`` is the number of H1 births at k.
    """
    n: int                  # max timestep
    node_time: np.ndarray   # (N,) int   birth == intended degree
    deaths: np.ndarray      # (n+1, n+1) int
    cycles: np.ndarray      # (n+1,) int

    @property
    def num_nodes(self) -> int:
        return int(self.node_time.shape[0])

    @property
    def num_edges(self) -> int:
        """Total edges the process places: one per death, one per cycle."""
        return int(self.deaths.sum() + self.cycles.sum())

    @classmethod
    def from_pd(cls, pd0: list, pd1: list) -> "PDSchedule":
        """Build from diagrams in ``filt_gfn.utils.persistence`` format.

        pd0 : list of (birth, death); death may be ``float('inf')``
        pd1 : list of (birth, inf)
        """
        finite_d = [d for _, d in pd0 if d != float("inf")]
        n = int(max(
            max(b for b, _ in pd0),
            max(finite_d, default=0),
            max((b for b, _ in pd1), default=0),
        ))

        node_time = np.array(sorted(int(b) for b, _ in pd0), dtype=np.int64)

        deaths = np.zeros((n + 1, n + 1), dtype=np.int64)
        for b, d in pd0:
            if d != float("inf"):
                deaths[int(d), int(b)] += 1

        cycles = np.zeros(n + 1, dtype=np.int64)
        for b, _ in pd1:
            cycles[int(b)] += 1

        return cls(n=n, node_time=node_time, deaths=deaths, cycles=cycles)


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

@dataclass
class State:
    """MDP state.

    Only ``adj`` / ``edge_code`` / ``k`` / ``deaths_rem`` / ``cycles_rem`` are
    carried.  Capacity, components and existence are pure functions of those
    plus the schedule and are recomputed on demand -- that minimality is what
    makes ``backward_step`` exactly invertible.
    """
    sched: PDSchedule
    k: int = 0
    adj: np.ndarray = field(default=None)         # (N,N) bool
    edge_code: np.ndarray = field(default=None)   # (N,N) int, -1 where no edge
    deaths_rem: np.ndarray = field(default=None)  # (n+1, n+1) int
    cycles_rem: np.ndarray = field(default=None)  # (n+1,) int
    # relaxed (soft-mask) mode only: rules broken by the moves taken so far
    violations: int = 0

    def __post_init__(self):
        N = self.sched.num_nodes
        if self.adj is None:
            self.adj = np.zeros((N, N), dtype=bool)
        if self.edge_code is None:
            self.edge_code = np.full((N, N), -1, dtype=np.int64)
        if self.deaths_rem is None:
            self.deaths_rem = self.sched.deaths.copy()
        if self.cycles_rem is None:
            self.cycles_rem = self.sched.cycles.copy()

    # -- derived quantities -------------------------------------------------

    @property
    def exists(self) -> np.ndarray:
        return self.sched.node_time <= self.k

    @property
    def is_new(self) -> np.ndarray:
        return self.sched.node_time == self.k

    @property
    def degree(self) -> np.ndarray:
        return self.adj.sum(axis=1).astype(np.int64)

    def components(self) -> tuple[np.ndarray, np.ndarray]:
        """(comp_id, comp_birth) over existing nodes; -1 where absent.

        comp_id is the minimum node index in the component -- a canonical,
        order-independent label.  comp_birth is the elder-rule birth: the
        minimum node_time in the component.

        Cached per state: masks, features and the look-ahead all ask for it, and
        the search is a Python loop.  The cache is keyed on (k, edge count), the
        only fields the result depends on that env.step / backward_step change, so
        a state mutated after a call recomputes instead of returning a stale answer.
        """
        key = (self.k, int(self.adj.sum()))
        cached = getattr(self, "_comp_cache", None)
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        comp_id, comp_birth = self._components()
        self._comp_cache = (key, comp_id, comp_birth)
        return comp_id, comp_birth

    def _components(self) -> tuple[np.ndarray, np.ndarray]:
        N = self.sched.num_nodes
        ex = self.exists
        comp_id = np.full(N, -1, dtype=np.int64)
        for v in range(N):
            if not ex[v] or comp_id[v] != -1:
                continue
            stack, members = [v], []
            comp_id[v] = v
            while stack:
                x = stack.pop()
                members.append(x)
                for y in np.flatnonzero(self.adj[x]):
                    if comp_id[y] == -1:
                        comp_id[y] = v
                        stack.append(int(y))
            root = min(members)
            for m in members:
                comp_id[m] = root

        comp_birth = np.full(N, -1, dtype=np.int64)
        for r in np.unique(comp_id[comp_id >= 0]):
            m = comp_id == r
            comp_birth[m] = self.sched.node_time[m].min()
        return comp_id, comp_birth

    @property
    def edges_placed(self) -> int:
        return int(self.adj.sum() // 2)

    @property
    def done(self) -> bool:
        return self.deaths_rem.sum() == 0 and self.cycles_rem.sum() == 0

    def edge_list(self) -> list:
        iu, iv = np.triu_indices(self.sched.num_nodes, 1)
        sel = self.adj[iu, iv]
        return list(zip(iu[sel].tolist(), iv[sel].tolist()))

    def copy(self) -> "State":
        return State(
            sched=self.sched, k=self.k,
            adj=self.adj.copy(), edge_code=self.edge_code.copy(),
            deaths_rem=self.deaths_rem.copy(), cycles_rem=self.cycles_rem.copy(),
            violations=self.violations,
        )


# ---------------------------------------------------------------------------
# Masks -- one function per action type, named to match GraphActionType.cname
# ---------------------------------------------------------------------------

def rule_of(sched: PDSchedule):
    """The fitted filtration plug-in of a schedule. A schedule built directly from a degree
    diagram (PDSchedule.from_pd, no plug-in) gets the degree plug-in: the original MDP."""
    f = getattr(sched, "filtration", None)
    if f is None:
        from filt_gfn.filtrations.degree import Degree
        f = Degree()
        f.sched, f.stage_of = sched, None
        sched.stage_value = {int(t): int(t) for t in range(sched.n + 1)}
        sched.value = [int(t) for t in sched.node_time]
        f._fit(None)
        from collections import Counter
        pd0, pd1 = target_diagram(sched)
        f.target = Counter([(0, int(b), None if d == float("inf") else int(d)) for b, d in pd0]
                           + [(1, int(b), None) for b, _ in pd1])
        sched.filtration = f
    return f


def _struct_mask(s: State) -> np.ndarray:
    """Shared by both move types, whatever the filtration: both endpoints exist, no edge
    yet, not a self-loop, at least one endpoint born this stage (edge stage = max)."""
    ex, new = s.exists, s.is_new
    return (
        ex[:, None] & ex[None, :]
        & ~s.adj
        & ~np.eye(s.sched.num_nodes, dtype=bool)
        & (new[:, None] | new[None, :])
    )


def merge_mask(s: State) -> np.ndarray:
    """(N,N) bool, ORDERED: [u, v] means u's component dies into v's.

    This is the union over all still-unserved deaths at the current timestep of
    Algorithm 3's ``ind_merge_pair(b)``.  That mask requires
    ``comp_birth[u] == b and comp_birth[v] <= b``, so the union over a set S of
    remaining birth-times is exactly ``comp_birth[u] in S and
    comp_birth[v] <= comp_birth[u]``.  The death being served is therefore
    implied by the pair, which absorbs Algorithm 3's death-queue ordering
    (its line 175 ``rng.shuffle``) into the pair choice.
    """
    comp_id, cb = s.components()
    rem_b = s.deaths_rem[s.k] > 0
    cb_safe = np.where(cb >= 0, cb, 0)
    u_ok = (cb >= 0) & rem_b[cb_safe]
    m = (
        _struct_mask(s)
        & (comp_id[:, None] != comp_id[None, :])
        & u_ok[:, None]
        & (cb[None, :] <= cb[:, None])
    )
    if getattr(s.sched, "tie_fix", False):
        from filt_gfn.filtrations.tie_fix import tie_ok
        m &= tie_ok(cb)
    # the filtration's value-consistency rule (degree: capacity)
    return rule_of(s.sched).legal(s, m, is_cycle=False)


def cycle_mask(s: State) -> np.ndarray:
    """(N,N) bool, SYMMETRIC: both endpoints already share a component.

    Gated until the current timestep's deaths are all served: within a
    timestep, merges come first (Algorithm 3's step order).  This keeps every
    taken transition inside the canonical parent set (the max-code layer) that
    P_B -- uniform or learned -- is normalised over; without the gate, a merge
    placed after a same-timestep cycle would be unremovable and its backward
    probability ill-defined.  Safe: cycles never unlock merges (they only
    spend capacity), while merges do unlock cycles, so completability can only
    improve.
    """
    if s.cycles_rem[s.k] <= 0 or s.deaths_rem[s.k].sum() > 0:
        return np.zeros_like(s.adj)
    comp_id, _ = s.components()
    m = (
        _struct_mask(s)
        & (comp_id[:, None] == comp_id[None, :])
        & (comp_id[:, None] >= 0)
    )
    return rule_of(s.sched).legal(s, m, is_cycle=True)


def stop_mask(s: State) -> np.ndarray:
    """(1,1) bool -- Stop is legal only once every quota is spent."""
    return np.array([[s.done]], dtype=bool)


def type_mask(s: State, action_type_order=None) -> np.ndarray:
    """Mask for the PRIMARY head, one entry per forward action type.

    A move type is legal iff it still has quota at the current timestep AND has
    at least one legal pair.
    """
    order = action_type_order or DEFAULT_ACTION_TYPE_ORDER
    out = np.zeros(len(order), dtype=bool)
    for i, t in enumerate(order):
        if t is GraphActionType.Stop:
            out[i] = bool(s.done)
        elif t is GraphActionType.Merge:
            out[i] = (not s.done) and bool(merge_mask(s).any())
        elif t is GraphActionType.Cycle:
            out[i] = (not s.done) and bool(cycle_mask(s).any())
    return out


def is_dead_end(s: State) -> bool:
    """Quotas remain but no move is legal.  Terminal with zero reward; common
    enough that the policy needs an explicit always-available fallback."""
    return not s.done and not type_mask(s).any()


# -- relaxed (soft) masks ----------------------------------------------------
#
# The hard masks above combine two kinds of rule.  STRUCTURAL rules define what a
# move is and stay hard in relaxed mode: both endpoints exist, no edge yet, no
# self-loop, a Merge joins two different components and serves a death still due
# for the dying side's birth time, a Cycle stays inside one component, the
# per-timestep quotas, and merges before cycles within a timestep (without that
# gate a merge placed after a same-timestep cycle is not in the max-code parent
# set, so its backward probability would be undefined).  The remaining rules are
# RELAXABLE: breaking one gives a graph whose diagram can differ from the target,
# so the policy may take such a move at a cost instead of never seeing it:
#     timing    neither endpoint is born at the current timestep
#     capacity  an endpoint is already at its intended degree (counted per endpoint)
#     elder     a Merge whose surviving side is younger than the dying side
# soft_*_mask return (structurally legal, number of relaxable rules broken).

def _soft_base(s: State):
    ex, new = s.exists, s.is_new
    full = rule_of(s.sched).soft_violations(s)          # per endpoint: the rule is broken
    ok = ex[:, None] & ex[None, :] & ~s.adj & ~np.eye(s.sched.num_nodes, dtype=bool)
    viol = (~(new[:, None] | new[None, :])).astype(np.int64)
    viol += full[:, None] + full[None, :]
    return ok, viol


def soft_merge_mask(s: State):
    comp_id, cb = s.components()
    rem_b = s.deaths_rem[s.k] > 0
    cb_safe = np.where(cb >= 0, cb, 0)
    u_ok = (cb >= 0) & rem_b[cb_safe]
    ok, viol = _soft_base(s)
    ok = ok & (comp_id[:, None] != comp_id[None, :]) & u_ok[:, None]
    viol = viol + (cb[None, :] > cb[:, None]).astype(np.int64)
    return ok, np.where(ok, viol, 0)


def soft_cycle_mask(s: State):
    if s.cycles_rem[s.k] <= 0 or s.deaths_rem[s.k].sum() > 0:
        z = np.zeros_like(s.adj)
        return z, np.zeros(s.adj.shape, dtype=np.int64)
    comp_id, _ = s.components()
    ok, viol = _soft_base(s)
    ok = ok & (comp_id[:, None] == comp_id[None, :]) & (comp_id[:, None] >= 0)
    return ok, np.where(ok, viol, 0)


def soft_type_mask(s: State, action_type_order=None) -> np.ndarray:
    order = action_type_order or DEFAULT_ACTION_TYPE_ORDER
    out = np.zeros(len(order), dtype=bool)
    for i, t in enumerate(order):
        if t is GraphActionType.Stop:
            out[i] = bool(s.done)
        elif t is GraphActionType.Merge:
            out[i] = (not s.done) and bool(soft_merge_mask(s)[0].any())
        elif t is GraphActionType.Cycle:
            out[i] = (not s.done) and bool(soft_cycle_mask(s)[0].any())
    return out


def target_diagram(sched: PDSchedule):
    """The target (pd0, pd1) as sorted lists, recovered from the schedule, in the
    format of filt_gfn.utils.persistence (death inf for essential classes)."""
    inf = float("inf")
    pd0 = []
    for d in range(sched.deaths.shape[0]):
        for b in range(sched.deaths.shape[1]):
            pd0 += [(float(b), float(d))] * int(sched.deaths[d, b])
    births = np.bincount(sched.node_time, minlength=sched.deaths.shape[1])
    for b in range(len(births)):
        pd0 += [(float(b), inf)] * int(births[b] - sched.deaths[:, b].sum())
    pd1 = []
    for k in range(len(sched.cycles)):
        pd1 += [(float(k), inf)] * int(sched.cycles[k])
    return sorted(pd0), sorted(pd1)


# -- backward -----------------------------------------------------------------

def _removable(s: State) -> np.ndarray:
    """(N,N) bool: edges attaining the maximum code -- the exact parent set."""
    if s.edges_placed == 0:
        return np.zeros_like(s.adj)
    return (s.edge_code == s.edge_code.max()) & s.adj


def bck_merge_mask(s: State) -> np.ndarray:
    """Removable edges that were placed as merges (even code)."""
    return _removable(s) & (s.edge_code % 2 == 0)


def bck_cycle_mask(s: State) -> np.ndarray:
    """Removable edges that were placed as cycles (odd code)."""
    return _removable(s) & (s.edge_code % 2 == 1)


def backward_mask(s: State) -> np.ndarray:
    """All removable edges, regardless of type."""
    return _removable(s)


def bck_type_of(s: State, u: int, v: int) -> GraphActionType:
    code = int(s.edge_code[u, v])
    if code < 0:
        raise ValueError(f"no edge ({u},{v})")
    return GraphActionType.BckCycle if (code & 1) else GraphActionType.BckMerge


def edge_code_of(timestep: int, is_cycle: bool) -> int:
    return 2 * int(timestep) + int(is_cycle)


def timestep_of_code(code: int) -> int:
    return int(code) // 2


# ---------------------------------------------------------------------------
# The target PD as a point set -- context for the policy network
# ---------------------------------------------------------------------------
#
# ``PDSchedule`` (node_time, deaths, cycles) is a LOSSLESS re-indexing of the
# target diagram, so the full PD is recoverable from it:
#   finite H0 points   deaths[d, b] = m   ->  m copies of (b, d)
#   infinite H0 points birth multiset minus finitely-dying births
#   H1 points          cycles[k] = m      ->  m copies of (k, inf)
# P = num_nodes + num H1 points, since every node is exactly one H0 point.
#
# ``pd_points(state)`` emits that point set with one extra per-point column: a
# ``served`` flag saying whether the event the point encodes has already
# happened in this state (its death edge placed / its cycle edge placed / its
# component born).  So the network sees the WHOLE target at every step, plus
# exactly which part of it remains -- the quotas the masks are built from, in
# the same representation.  Like everything in this module it is pure numpy;
# batching and the DeepSets encoder live in ``filt_gfn.policy``.

# Width of the per-node rows produced by ``policy.state_features``.  Defined
# here, next to its PD sibling, so the torch models can import both widths
# without a policy <-> models import cycle.
NUM_NODE_FEATURES = 9

NUM_PD_FEATURES = 7   # birth, death, persistence, fin-H0, inf-H0, H1, served

def _pd_static(sched: PDSchedule) -> dict:
    """Static point-set structure for one schedule, cached on the schedule."""
    cache = getattr(sched, "_pd_points_cache", None)
    if cache is not None:
        return cache

    n = sched.n
    scale = max(1.0, float(n))
    deaths, cycles = sched.deaths, sched.cycles

    # finite H0 points, grouped by (death, birth); rank = index within group
    ds, bs = np.nonzero(deaths)
    cnt = deaths[ds, bs]
    fin_d = np.repeat(ds, cnt)
    fin_b = np.repeat(bs, cnt)
    fin_rank = (np.concatenate([np.arange(c) for c in cnt])
                if len(cnt) else np.zeros(0, np.int64))

    # infinite H0 points: births never consumed by a finite death
    births = np.bincount(sched.node_time, minlength=n + 1)
    inf_b = np.repeat(np.arange(n + 1), births - deaths.sum(axis=0))

    # H1 points (death = inf), grouped by birth timestep
    ks = np.nonzero(cycles)[0]
    ccnt = cycles[ks]
    cyc_k = np.repeat(ks, ccnt)
    cyc_rank = (np.concatenate([np.arange(c) for c in ccnt])
                if len(ccnt) else np.zeros(0, np.int64))

    nf, ni, nc = len(fin_d), len(inf_b), len(cyc_k)
    base = np.zeros((nf + ni + nc, NUM_PD_FEATURES), dtype=np.float32)
    sl_fin = slice(0, nf)
    sl_inf = slice(nf, nf + ni)
    sl_cyc = slice(nf + ni, nf + ni + nc)
    base[sl_fin, 0] = fin_b / scale
    base[sl_fin, 1] = fin_d / scale
    base[sl_fin, 2] = (fin_d - fin_b) / scale
    base[sl_fin, 3] = 1.0
    base[sl_inf, 0] = inf_b / scale
    base[sl_inf, 4] = 1.0
    base[sl_cyc, 0] = cyc_k / scale
    base[sl_cyc, 5] = 1.0

    cache = dict(base=base, fin_d=fin_d, fin_b=fin_b, fin_rank=fin_rank,
                 inf_b=inf_b, cyc_k=cyc_k, cyc_rank=cyc_rank,
                 sl_fin=sl_fin, sl_inf=sl_inf, sl_cyc=sl_cyc)
    sched._pd_points_cache = cache
    return cache


def pd_points_base(s: State) -> np.ndarray:
    """(P, NUM_PD_FEATURES) float32: the schedule's diagram (H0, and H1 as births) for this state.

    Columns 0-2: birth, death, persistence, all divided by sched.n (death and
    persistence are 0 for infinite points).  Columns 3-5: one-hot point kind
    (finite H0, infinite H0, H1).  Column 6: served flag -- the death edge has
    been placed / the component has been born / the cycle edge has been placed.

    Points within one (birth, death) group are exchangeable, so served flags
    are assigned to the group's lowest ranks first.
    """
    st = _pd_static(s.sched)
    out = st["base"].copy()
    fin_done = (s.sched.deaths - s.deaths_rem)[st["fin_d"], st["fin_b"]]
    cyc_done = (s.sched.cycles - s.cycles_rem)[st["cyc_k"]]
    out[st["sl_fin"], 6] = st["fin_rank"] < fin_done
    out[st["sl_inf"], 6] = st["inf_b"] <= s.k
    out[st["sl_cyc"], 6] = st["cyc_rank"] < cyc_done
    return out


def pd_points(s: State) -> np.ndarray:
    """(P, F) float32: the CHOSEN filtration's diagram for this state -- the only diagram the
    network reads. F = the plug-in's ``num_pd_features`` (degree: the 7 columns above)."""
    return rule_of(s.sched).pd_rows(s)


# ---------------------------------------------------------------------------
# Terminal states from known-compliant graphs -- replay-buffer entry points
# ---------------------------------------------------------------------------

def log_labellings(adj: np.ndarray, node_time: np.ndarray) -> float:
    """log m(G): the number of finished states (adj, edge_code) this MDP has for the graph adj.

    A finished state records, for every edge, whether it was a merge or a cycle, and different
    addition orders give different records for the same graph. Within timestep t the merge edges
    are exactly a spanning forest of H_t -- the timestep-t edges drawn between the components of
    the graph built before t (vertices born at t are their own points; parallel edges kept; an
    edge inside an old component is always a cycle and dropped) -- and every spanning forest
    occurs. So m(G) = prod_t #spanning forests(H_t), each counted by Kirchhoff's matrix-tree
    theorem: det of the multigraph Laplacian with one row and column removed, per component.

    At the TB optimum P(G) = m(G) R(G) / Z, i.e. graphs with more labellings are over-sampled;
    `TrajectoryBalance(labelling_correction=True)` subtracts this from log R so P(G) = R(G) / Z.
    adj: (n, n) in any vertex order; node_time: the births (degrees) in the same order.
    Checked against exhaustive enumeration of the MDP's finished states in tests/test_labellings.py.
    """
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
        comp = list(range(k))                                 # components of H_t (union-find)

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
        for a, b in pairs:                                    # this timestep's pieces merge
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    return total


def terminal_state_from_adj(sched: PDSchedule, adj: np.ndarray, rng=None) -> State:
    """Terminal State for a graph known to be PD-compliant with ``sched``.

    ``adj`` may be in any node order; nodes are re-indexed by ascending stage of
    the filtration's value (stable sort) to match the schedule's numbering.  Edge timesteps are
    forced (max endpoint birth).  Edge PARITIES are assigned by replaying the
    filtration in a randomised within-timestep order: the per-timestep
    death/cycle counts are order-invariant, but WHICH edge carries a cycle
    code is not -- one graph admits several valid terminal labelings, and the
    shuffle samples among them across calls.

    This is the seeding path for the replay buffer (SynFlowNet's offline
    trajectories): every training target's source graph is trivially
    compliant with its own diagram.
    """
    rng = np.random.default_rng() if rng is None else rng
    N = sched.num_nodes
    A = np.asarray(adj) != 0
    if A.shape != (N, N):
        raise ValueError(f"adj shape {A.shape} != ({N}, {N})")
    stage = rule_of(sched).order(A) if getattr(rule_of(sched), "stage_of", None) else A.sum(1)
    if stage is None:
        raise ValueError("a vertex value of the graph is not a target value")
    perm = np.argsort(stage, kind="stable")
    A = A[np.ix_(perm, perm)].copy()
    if not np.array_equal(np.asarray(stage)[perm], sched.node_time):
        raise ValueError("the graph's vertex values do not match the schedule")

    nt = sched.node_time
    iu, iv = np.triu_indices(N, 1)
    sel = A[iu, iv]
    by_t: dict = {}
    for u, v in zip(iu[sel].tolist(), iv[sel].tolist()):
        by_t.setdefault(int(max(nt[u], nt[v])), []).append((u, v))

    parent = list(range(N))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    edge_code = np.full((N, N), -1, dtype=np.int64)
    for t in sorted(by_t):
        grp = by_t[t]
        rng.shuffle(grp)
        for u, v in grp:
            ru, rv = find(u), find(v)
            if ru == rv:
                code = edge_code_of(t, is_cycle=True)    # closes a cycle
            else:
                parent[ru] = rv
                code = edge_code_of(t, is_cycle=False)   # merge
            edge_code[u, v] = edge_code[v, u] = code

    return State(sched=sched, k=sched.n, adj=A, edge_code=edge_code,
                 deaths_rem=np.zeros_like(sched.deaths),
                 cycles_rem=np.zeros_like(sched.cycles))


def terminal_from_codes(sched: PDSchedule, edge_code: np.ndarray) -> State:
    """Rebuild a terminal State from stored edge codes (a buffer entry).

    Everything else is implied: adjacency is ``edge_code >= 0``, quotas are
    fully served, and k sits at the horizon.
    """
    return State(sched=sched, k=sched.n, adj=edge_code >= 0,
                 edge_code=edge_code.copy(),
                 deaths_rem=np.zeros_like(sched.deaths),
                 cycles_rem=np.zeros_like(sched.cycles))
