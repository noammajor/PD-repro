"""Option B: atom types and bond orders for a finished structure, p(labels | graph).

The GFN builds the heavy-atom skeleton of a QM9 molecule under the diagram's masks; this module
labels that skeleton afterwards (p(molecule) = p(graph) * p(labels | graph)). The diagram is a
function of the skeleton alone, so labelling can never change compliance.

Labels (prepare_qm9's encoding, DiGress's QM9 without H, kekulized):
    atom   C N O F       -> 0 1 2 3, valence 4 3 2 1;  4 = not yet labelled
    order  single double triple -> 0 1 2;               3 = not yet labelled
Implicit hydrogens fill any unused valence, so a molecule is valid iff every atom's bond-order sum
is at most its valence.

Valid by construction. With `used(v)` the order sum of v's labelled bonds, `open(v)` its unlabelled
bonds (each will need at least 1) and `cap(v)` = VAL[atom] (4 while v is unlabelled, so carbon is
never ruled out early), every state keeps the invariant slack(v) = cap - used - open >= 0, and
    atom t at v          allowed iff VAL[t] >= used(v) + open(v)
    order k at (u, v)    allowed iff k - 1 <= slack(u) and k - 1 <= slack(v)
Single bonds and carbon always pass, so labelling never dead-ends on a skeleton with max degree <= 4.

Model: a dense message-passing network (QM9 has at most 9 heavy atoms) over the skeleton with
structural features (degree, smallest ring through each atom / bond), reading the labels placed so
far. Training is any-order masked prediction: per molecule reveal a random fraction of the labels,
predict the rest. Sampling fills one random unlabelled slot at a time, masks applied.

    python -m pd_construct.labeler train  --data-root ../data --out runs/labeler_qm9
    python -m pd_construct.labeler label  --ckpt runs/labeler_qm9/labeler.pt \
        --gfn-run runs/qm9_maxlikelihood_seed42_e30_w2_cos_r4_bc3_real0.5 --data-root ../data
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import pickle
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VAL = (4, 3, 2, 1)                         # C N O F, types.json order
N_ATOM, N_ORDER = 4, 3
UNK_A, UNK_O = N_ATOM, N_ORDER
MAX_DEG = 4
RING_MAX = 8                               # smallest-ring sizes 3..8, then "larger", then "none"
N_RING = RING_MAX - 3 + 2


# ---------------------------------------------------------------------------------------------
# structure features and batching

def edge_ring_sizes(A: np.ndarray) -> np.ndarray:
    """(n, n) int: size of the smallest cycle through edge (u, v), 0 for a bridge or non-edge."""
    n = A.shape[0]
    nb = [np.flatnonzero(A[i]) for i in range(n)]
    R = np.zeros((n, n), dtype=np.int64)
    for u in range(n):
        for v in nb[u]:
            if v < u:
                continue
            dist = {u: 0}
            q = deque([u])
            while q and v not in dist:          # BFS from u without the edge (u, v)
                x = q.popleft()
                for y in nb[x]:
                    if (x == u and y == v) or y in dist:
                        continue
                    dist[y] = dist[x] + 1
                    q.append(y)
            if v in dist:
                R[u, v] = R[v, u] = dist[v] + 1
    return R


def _ring_class(size: np.ndarray) -> np.ndarray:
    """0 = no ring, 1..6 = sizes 3..8, 7 = larger."""
    return np.where(size == 0, 0, np.where(size > RING_MAX, N_RING - 1, size - 2))


def structure(A: np.ndarray) -> dict:
    A = np.asarray(A, dtype=bool)
    R = edge_ring_sizes(A)
    Rn = np.where(R > 0, R, 10 ** 6).min(1) if A.shape[0] else np.zeros(0, np.int64)
    Rn = np.where(Rn == 10 ** 6, 0, Rn)
    return {"adj": A, "deg": A.sum(1), "ring_e": _ring_class(R), "ring_n": _ring_class(Rn)}


def batch(structs: list, atoms=None, orders=None, device="cpu") -> dict:
    """Dense padded batch. atoms (n,) in 0..3 and orders (n, n) bond order 1..3 (0 = none) are the
    targets when given (training); padding is masked out everywhere."""
    bs, n = len(structs), max(s["adj"].shape[0] for s in structs)
    out = {"adj": torch.zeros(bs, n, n, dtype=torch.bool), "node": torch.zeros(bs, n, dtype=torch.bool),
           "deg": torch.zeros(bs, n, dtype=torch.long), "ring_n": torch.zeros(bs, n, dtype=torch.long),
           "ring_e": torch.zeros(bs, n, n, dtype=torch.long)}
    if atoms is not None:
        out["atom"] = torch.zeros(bs, n, dtype=torch.long)
        out["order"] = torch.zeros(bs, n, n, dtype=torch.long)
    for i, s in enumerate(structs):
        k = s["adj"].shape[0]
        out["adj"][i, :k, :k] = torch.from_numpy(s["adj"])
        out["node"][i, :k] = True
        out["deg"][i, :k] = torch.from_numpy(np.minimum(s["deg"], MAX_DEG + 1))
        out["ring_n"][i, :k] = torch.from_numpy(s["ring_n"])
        out["ring_e"][i, :k, :k] = torch.from_numpy(s["ring_e"])
        if atoms is not None:
            out["atom"][i, :k] = torch.from_numpy(np.asarray(atoms[i]))
            out["order"][i, :k, :k] = torch.from_numpy(np.clip(np.asarray(orders[i]) - 1, 0, None))
    return {k: v.to(device) for k, v in out.items()}


# ---------------------------------------------------------------------------------------------
# masks

def feasible(adj, node, atom_s, order_s):
    """(atom_ok (bs, n, 4), order_ok (bs, n, n, 3)) for the current partial labelling.
    atom_s: (bs, n) 0..3 or UNK_A; order_s: (bs, n, n) 0..2 or UNK_O (read on edges only)."""
    val = torch.tensor(VAL, device=adj.device)
    known = adj & (order_s < UNK_O)
    used = ((order_s.clamp(max=N_ORDER - 1) + 1) * known).sum(-1)
    open_ = (adj & ~known).sum(-1)
    cap = torch.where(atom_s < UNK_A, val[atom_s.clamp(max=N_ATOM - 1)], torch.full_like(atom_s, MAX_DEG))
    slack = cap - used - open_
    atom_ok = (val.view(1, 1, -1) >= (used + open_).unsqueeze(-1)) & node.unsqueeze(-1)
    k1 = torch.arange(N_ORDER, device=adj.device).view(1, 1, 1, -1)          # k - 1
    order_ok = (k1 <= slack[:, :, None, None]) & (k1 <= slack[:, None, :, None]) & adj.unsqueeze(-1)
    return atom_ok, order_ok


def valence_ok(adj, atom, order) -> bool:
    """A full labelling is a valid uncharged molecule: order sum <= valence at every atom."""
    used = np.where(adj, order, 0).sum(1)
    return bool((used <= np.asarray(VAL)[atom]).all())


# ---------------------------------------------------------------------------------------------
# model

class Layer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.msg = nn.Sequential(nn.Linear(3 * d, d), nn.SiLU(), nn.Linear(d, d))
        self.upd = nn.Sequential(nn.Linear(3 * d, d), nn.SiLU(), nn.Linear(d, d))
        self.eup = nn.Sequential(nn.Linear(3 * d, d), nn.SiLU(), nn.Linear(d, d))
        self.ln_h, self.ln_e = nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, h, e, adj, node):
        bs, n, d = h.shape
        hi, hj = h.unsqueeze(2).expand(bs, n, n, d), h.unsqueeze(1).expand(bs, n, n, d)
        a = adj.unsqueeze(-1).float()
        m = (self.msg(torch.cat([hi, hj, e], -1)) * a).sum(2)
        nm = node.unsqueeze(-1).float()
        g = (h * nm).sum(1, keepdim=True) / nm.sum(1, keepdim=True).clamp(min=1)   # molecule context
        h = self.ln_h(h + self.upd(torch.cat([h, m, g.expand_as(h)], -1))) * nm
        e = self.ln_e(e + self.eup(torch.cat([hi + hj, hi * hj, e], -1))) * a
        return h, e


class Labeler(nn.Module):
    def __init__(self, d: int = 128, layers: int = 6):
        super().__init__()
        self.cfg = {"d": d, "layers": layers}
        self.deg = nn.Embedding(MAX_DEG + 2, d)
        self.ring_n = nn.Embedding(N_RING, d)
        self.ring_e = nn.Embedding(N_RING, d)
        self.atom_in = nn.Embedding(N_ATOM + 1, d)
        self.order_in = nn.Embedding(N_ORDER + 1, d)
        self.layers = nn.ModuleList(Layer(d) for _ in range(layers))
        self.atom_out = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, N_ATOM))
        self.bond_out = nn.Sequential(nn.Linear(3 * d, d), nn.SiLU(), nn.Linear(d, N_ORDER))

    def forward(self, b, atom_s, order_s):
        """Masked logits: (atom (bs, n, 4), bond (bs, n, n, 3)); infeasible entries are -inf."""
        adj, node = b["adj"], b["node"]
        h = (self.deg(b["deg"]) + self.ring_n(b["ring_n"]) + self.atom_in(atom_s)) * node.unsqueeze(-1)
        e = (self.ring_e(b["ring_e"]) + self.order_in(order_s)) * adj.unsqueeze(-1)
        for layer in self.layers:
            h, e = layer(h, e, adj, node)
        bs, n, d = h.shape
        hi, hj = h.unsqueeze(2).expand(bs, n, n, d), h.unsqueeze(1).expand(bs, n, n, d)
        lb = self.bond_out(torch.cat([hi + hj, hi * hj, e], -1))
        lb = 0.5 * (lb + lb.transpose(1, 2))
        la = self.atom_out(h)
        atom_ok, order_ok = feasible(adj, node, atom_s, order_s)
        return la.masked_fill(~atom_ok, -torch.inf), lb.masked_fill(~order_ok, -torch.inf)


def build_model(cfg: dict) -> nn.Module:
    """The labeller a checkpoint's cfg describes. "arch" is "mpnn" (Labeler, the default -- older
    checkpoints carry no arch) or "gt" (labeler_gt.LabelerGT, the grid's GraphTransformer)."""
    cfg = dict(cfg)
    arch = cfg.pop("arch", "mpnn")
    if arch == "gt":
        from .labeler_gt import LabelerGT
        return LabelerGT(**cfg)
    if arch != "mpnn":
        raise ValueError(f"unknown labeller arch {arch!r}")
    return Labeler(**cfg)


def reveal(b, generator=None):
    """Any-order masking: per molecule a fraction r ~ U(0, 1) of the labels is revealed."""
    adj, node = b["adj"], b["node"]
    bs, n = node.shape
    r = torch.rand(bs, 1, generator=generator, device=node.device)
    show_a = (torch.rand(bs, n, generator=generator, device=node.device) < r) & node
    u = torch.rand(bs, n, n, generator=generator, device=node.device)
    u = torch.triu(u, 1)
    u = u + u.transpose(1, 2)
    show_e = (u < r.unsqueeze(-1)) & adj
    atom_s = torch.where(show_a, b["atom"], torch.full_like(b["atom"], UNK_A))
    order_s = torch.where(show_e, b["order"], torch.full_like(b["order"], UNK_O))
    return atom_s, order_s, node & ~show_a, torch.triu(adj & ~show_e, 1)


def loss_fn(model, b, generator=None):
    atom_s, order_s, hid_a, hid_e = reveal(b, generator)
    la, lb = model(b, atom_s, order_s)
    ce_a = F.cross_entropy(la[hid_a], b["atom"][hid_a], reduction="sum")
    ce_e = F.cross_entropy(lb[hid_e], b["order"][hid_e], reduction="sum")
    k = hid_a.sum() + hid_e.sum()
    return (ce_a + ce_e) / k.clamp(min=1), k


@torch.no_grad()
def sample(model, b, generator=None, temperature: float = 1.0):
    """(atom (bs, n) 0..3, order (bs, n, n) bond order 1..3, 0 = none): one random unlabelled slot
    per molecule at a time, from the masked model distribution."""
    adj, node = b["adj"], b["node"]
    bs, n = node.shape
    dev = node.device
    atom_s = torch.full((bs, n), UNK_A, dtype=torch.long, device=dev)
    order_s = torch.full((bs, n, n), UNK_O, dtype=torch.long, device=dev)
    triu = torch.triu(adj, 1)
    for _ in range(n + int(triu.sum((1, 2)).max())):
        hid_a = node & (atom_s == UNK_A)
        hid_e = triu & (order_s == UNK_O)
        slots = torch.cat([hid_a, hid_e.flatten(1)], 1)                      # (bs, n + n*n)
        live = slots.any(1)
        if not live.any():
            break
        la, lb = model(b, atom_s, order_s)
        g = -torch.log(-torch.log(torch.rand(slots.shape, generator=generator, device=dev).clamp_min(1e-20)))
        pick = torch.where(slots, g, torch.full_like(g, -torch.inf)).argmax(1)
        for i in torch.nonzero(live).flatten().tolist():
            p = int(pick[i])
            if p < n:
                logits = la[i, p] / temperature
                atom_s[i, p] = _draw(logits, generator)
            else:
                u, v = divmod(p - n, n)
                logits = lb[i, u, v] / temperature
                order_s[i, u, v] = order_s[i, v, u] = _draw(logits, generator)
    assert not (node & (atom_s == UNK_A)).any() and not (triu & (order_s == UNK_O)).any()
    return atom_s, torch.where(adj, order_s + 1, torch.zeros_like(order_s))


def _draw(logits, generator):
    p = torch.softmax(logits, -1)
    return int(torch.multinomial(p, 1, generator=generator))


# ---------------------------------------------------------------------------------------------
# data

def molecules(data_root, split: str):
    """(structs, atoms, orders, kept, n_dropped): the split's molecules whose uncharged labelling is
    valid (charged ones -- N+ with four bonds, ... -- are what VAL cannot express)."""
    from . import data as D
    items = D.load_split(data_root, "qm9", split)
    S, At, Or, kept, drop = [], [], [], [], 0
    for i, it in enumerate(items):
        if it.adj.sum(1).max(initial=0) > MAX_DEG or not valence_ok(it.adj, it.atom, it.bond):
            drop += 1
            continue
        S.append(structure(it.adj))
        At.append(it.atom)
        Or.append(it.bond)
        kept.append(i)
    return S, At, Or, kept, drop


def _batches(N, bs, rng, shuffle=True):
    idx = rng.permutation(N) if shuffle else np.arange(N)
    for s in range(0, N, bs):
        yield idx[s:s + bs]


def train(a):
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = a.device
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr = molecules(a.data_root, "train")
    va = molecules(a.data_root, "val")
    print(f"[labeler] train {len(tr[0])} molecules ({tr[4]} dropped: charged / degree > 4) | "
          f"val {len(va[0])} ({va[4]} dropped)", flush=True)
    if a.limit:
        tr = tuple(x[:a.limit] if isinstance(x, list) else x for x in tr)
        va = tuple(x[:a.limit] if isinstance(x, list) else x for x in va)
    cfg = {"arch": a.arch, "d": a.d, "layers": a.layers}
    if a.arch == "gt":
        cfg["heads"] = a.heads
    model = build_model(cfg).to(dev)
    print(f"[labeler] arch {a.arch}: {sum(p.numel() for p in model.parameters()):,} parameters",
          flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * math.ceil(len(tr[0]) / a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.05)
    gval = torch.Generator(device=dev).manual_seed(0)
    best, hist, t0 = float("inf"), [], time.time()
    for ep in range(a.epochs):
        model.train()
        tl, tk = 0.0, 0
        for ix in _batches(len(tr[0]), a.batch, rng):
            b = batch([tr[0][i] for i in ix], [tr[1][i] for i in ix], [tr[2][i] for i in ix], dev)
            loss, k = loss_fn(model, b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tl += float(loss.detach()) * int(k)
            tk += int(k)
        model.eval()
        vl, vk = 0.0, 0
        gval.manual_seed(0)                     # the same reveal pattern every epoch
        with torch.no_grad():
            for ix in _batches(len(va[0]), 1024, rng, shuffle=False):
                b = batch([va[0][i] for i in ix], [va[1][i] for i in ix], [va[2][i] for i in ix], dev)
                loss, k = loss_fn(model, b, gval)
                vl += float(loss) * int(k)
                vk += int(k)
        hist.append({"epoch": ep + 1, "train_nll": tl / tk, "val_nll": vl / vk, "seconds": time.time() - t0})
        print(f"[labeler] epoch {ep + 1}/{a.epochs} train NLL {tl / tk:.4f} | val NLL {vl / vk:.4f} "
              f"| {time.time() - t0:.0f}s", flush=True)
        if vl / vk < best:
            best = vl / vk
            torch.save({"state": model.state_dict(), "cfg": model.cfg, "epoch": ep + 1, "val_nll": best},
                       out / "labeler.pt")
    (out / "history.json").write_text(json.dumps(hist, indent=1))
    # a direct check of what the labeller learned: label the val skeletons and compare
    ck = torch.load(out / "labeler.pt", map_location=dev, weights_only=False)
    model.load_state_dict(ck["state"])
    model.eval()                                # no dropout while sampling (the gt arch has some)
    rep = self_check(model, va, dev, a.seed)
    rep.update({"best_val_nll": best, "best_epoch": ck["epoch"], "n_train": len(tr[0]),
                "train_dropped": tr[4]})
    (out / "self_check_val.json").write_text(json.dumps(rep, indent=1))
    print(f"[labeler] val skeletons relabelled: {json.dumps(rep)}", flush=True)


def self_check(model, mols, dev, seed=0, max_n=5000):
    """Label real val skeletons: valence validity, the share that comes back as the very molecule
    (same canonical SMILES -- a relabelling by a symmetry of the skeleton is the same molecule), and
    the atom / bond marginals against the truth."""
    from . import mol_metrics as MM
    types = {"atoms": ["C", "N", "O", "F"]}
    S, At, Or = mols[0][:max_n], mols[1][:max_n], mols[2][:max_n]
    g = torch.Generator(device=dev).manual_seed(seed)
    same = valid = 0
    a_hist, a_true = np.zeros(N_ATOM), np.zeros(N_ATOM)
    o_hist, o_true = np.zeros(N_ORDER), np.zeros(N_ORDER)
    for s in range(0, len(S), 1024):
        b = batch(S[s:s + 1024], device=dev)
        at, od = sample(model, b, g)
        at, od = at.cpu().numpy(), od.cpu().numpy()
        for j, st in enumerate(S[s:s + 1024]):
            k = st["adj"].shape[0]
            A, o = st["adj"], od[j, :k, :k]
            valid += valence_ok(A, at[j, :k], o)
            got, _ = MM.to_smiles(at[j, :k], None, o, types)
            ref, _ = MM.to_smiles(At[s + j], None, Or[s + j], types)
            same += bool(got is not None and got == ref)
            a_hist += np.bincount(at[j, :k], minlength=N_ATOM)
            a_true += np.bincount(At[s + j], minlength=N_ATOM)
            tri = np.triu(A, 1)
            o_hist += np.bincount(o[tri] - 1, minlength=N_ORDER)
            o_true += np.bincount(Or[s + j][tri] - 1, minlength=N_ORDER)
    N = len(S)
    return {"n": N, "valence_valid": valid / N, "exact_molecule_recovered": same / N,
            "atom_marginal": (a_hist / a_hist.sum()).round(4).tolist(),
            "atom_marginal_true": (a_true / a_true.sum()).round(4).tolist(),
            "bond_marginal": (o_hist / o_hist.sum()).round(4).tolist(),
            "bond_marginal_true": (o_true / o_true.sum()).round(4).tolist()}


# ---------------------------------------------------------------------------------------------
# labelling a GFN run's samples

def label_gfn(a):
    import networkx as nx
    from . import data as D, mol_metrics as MM, pd_utils
    dev = a.device
    run = pathlib.Path(a.gfn_run)
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    arch = ck["cfg"].get("arch", "mpnn")
    model = build_model(ck["cfg"]).to(dev)
    model.load_state_dict(ck["state"])
    model.eval()
    S = pickle.load(open(run / f"samples_{a.split}.pkl", "rb"))
    items = D.load_split(a.data_root, "qm9", a.split)
    assert len(items) == len(S["targets"]), (len(items), len(S["targets"]))
    for i, (it, T) in enumerate(zip(items, S["targets"])):  # the GFN's targets are this split's molecules
        if not nx.is_isomorphic(nx.from_numpy_array(it.adj.astype(int)), nx.from_numpy_array(np.asarray(T).astype(int))):
            raise SystemExit(f"target {i}: the GFN's target graph is not test molecule {i}'s skeleton")
    g = torch.Generator(device=dev).manual_seed(a.seed)
    details, masks, n_bad = [], [], 0
    for it, rs in zip(items, S["rollouts"]):
        want = pd_utils.pd_key(it.pd0, it.pd1)
        row, ok = [], []
        for _ in range(a.labelings):
            for adj, completed in rs:
                A = np.asarray(adj, dtype=bool)
                ok.append(bool(completed) and pd_utils.pd_key(*pd_utils.degree_pd(A)) == want)
                if A.sum(1).max(initial=0) > MAX_DEG:            # unlabellable (never in a QM9 target)
                    n_bad += 1
                    row.append({"atom": np.zeros(A.shape[0], np.int64), "bond": A.astype(np.int64)})   # invalid C
                    continue
                row.append({"adj": A})
        # label this target's samples in one batch
        todo = [j for j, r in enumerate(row) if "adj" in r]
        if todo:
            b = batch([structure(row[j]["adj"]) for j in todo], device=dev)
            at, od = sample(model, b, g, a.temperature)
            at, od = at.cpu().numpy(), od.cpu().numpy()
            for q, j in enumerate(todo):
                k = row[j]["adj"].shape[0]
                row[j] = {"atom": at[q, :k], "bond": od[q, :k, :k]}
        details.append(row)
        masks.append(ok)
    types = MM.load_types(a.data_root, "qm9")
    tr_items = D.load_split(a.data_root, "qm9", "train")
    mm, smiles = MM.evaluate(details, items, masks, MM.train_smiles(a.data_root, "qm9", tr_items, types), types)
    n = sum(len(r) for r in details)
    mm.update({"gfn_run": run.name, "labeler_ckpt": str(a.ckpt), "labeler_arch": arch,
               "labeler_epoch": ck["epoch"],
               "labelings_per_sample": a.labelings, "temperature": a.temperature,
               "n_samples": n, "compliance": sum(map(sum, masks)) / n, "unlabellable": n_bad})
    # the default labeller keeps the existing file names; any other arch writes its own files, so
    # labelling with the transformer never overwrites the message-passing labeller's results
    tag =("" if arch == "mpnn" else f"_{arch}") + (f"_t{a.temperature:g}" if a.temperature != 1.0 else "")
    (run / f"sample_metrics_{a.split}_labeled{tag}.json").write_text(json.dumps(mm, indent=1))
    with open(run / f"samples_{a.split}_labeled{tag}.pkl", "wb") as fh:
        pickle.dump({"details": details, "compliant": masks, "smiles": smiles}, fh)
    print(f"[label] {run.name}: {json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in mm.items()})}",
          flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data-root", default="../data")
    t.add_argument("--out", default="runs/labeler_qm9")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--arch", default="mpnn", choices=("mpnn", "gt"),
                   help="mpnn: labeler.Labeler; gt: labeler_gt.LabelerGT (the grid's GraphTransformer)")
    t.add_argument("--d", type=int, default=128, help="node width (gt: the transformer's dx)")
    t.add_argument("--layers", type=int, default=6)
    t.add_argument("--heads", type=int, default=8, help="attention heads (gt only)")
    t.add_argument("--limit", type=int, default=0, help="first N molecules per split (smoke)")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    lab = sub.add_parser("label")
    lab.add_argument("--ckpt", required=True)
    lab.add_argument("--gfn-run", required=True)
    lab.add_argument("--data-root", default="../data")
    lab.add_argument("--split", default="test")
    lab.add_argument("--labelings", type=int, default=1, help="labellings per GFN sample")
    lab.add_argument("--temperature", type=float, default=1.0)
    lab.add_argument("--seed", type=int, default=0)
    lab.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    train(a) if a.cmd == "train" else label_gfn(a)


if __name__ == "__main__":
    main()
