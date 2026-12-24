"""The pairing blocks of the conditioning (conditioning.py, cfg.model.cond_pairing).

Without them the denoiser is told how many components die at each stage but not which births they
pair with, so two different diagrams can be conditioned identically. Measured on QM9's split
files: 524 distinct diagrams, 490 distinct conditionings, 34 of them shared by more than one
diagram, and 58 of the 354 test targets with such a twin among the training diagrams.
Small CPU torch; the model-level cases need pytorch_lightning and skip without it.
"""
import pathlib
import sys
from types import SimpleNamespace

import networkx as nx
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from pd_construct import data as D, pd_utils as P  # noqa: E402
from pd_construct.conditioning import (PDConditioner, cond_pairing_of, pairing_targets,  # noqa: E402
                                       pd_targets, resolve_cond_pairing, stage_counts)

# The smallest pair in QM9 (7 heavy atoms): the same degrees (1, 1, 1, 2, 2, 3, 4), the same number
# of deaths at every stage (0, 0, 1, 2, 3) and the same cycles (one, born at 4) -- and different
# diagrams, because the births are paired with the deaths differently:
#   A: (1,3) (1,4) (1,inf) (2,2) (2,4) (3,3) (4,4)      B: (1,4) (1,4) (1,inf) (2,2) (2,3) (3,3) (4,4)
EDGES_A = [(0, 5), (1, 5), (2, 6), (3, 4), (3, 6), (4, 6), (5, 6)]
EDGES_B = [(0, 6), (1, 6), (2, 5), (3, 4), (3, 6), (4, 5), (5, 6)]


def _item(edges, n=7):
    A = np.zeros((n, n), dtype=bool)
    for u, v in edges:
        A[u, v] = A[v, u] = True
    return D.item_from_adj(A)


def _random_items(seed=0, n_graphs=24, lo=6, hi=18):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_graphs):
        n = int(rng.integers(lo, hi))
        G = nx.gnm_random_graph(n, int(rng.integers(n - 1, 2 * n)), seed=int(rng.integers(1e9)))
        out.append(D.item_from_adj(nx.to_numpy_array(G)))
    return out


def _noisy(b, p, seed):
    g = torch.Generator().manual_seed(seed)
    r = (torch.rand(b["E"].shape, generator=g) < p).float()
    r = torch.triu(r, 1)
    pm = (b["node_mask"].unsqueeze(1) & b["node_mask"].unsqueeze(2)).float()
    return (r + r.transpose(1, 2)) * pm


def _cond(cond, b, E=None):
    return cond(b["E"] if E is None else E, b["node_mask"], b["f"], b["deaths"], b["cycles"])


def test_two_diagrams_with_one_old_conditioning_get_two_new_ones():
    a, b_ = _item(EDGES_A), _item(EDGES_B)
    assert P.pd_key(a.pd0, a.pd1) != P.pd_key(b_.pd0, b_.pd1)            # different diagrams
    assert np.array_equal(a.f, b_.f)                                     # same degrees
    assert np.array_equal(a.sched.deaths.sum(1), b_.sched.deaths.sum(1))  # same deaths per stage
    assert np.array_equal(a.sched.cycles, b_.sched.cycles)               # same cycles per stage
    assert not np.array_equal(a.sched.deaths, b_.sched.deaths)           # different pairing
    K = max(a.K, b_.K)
    batch = D.collate([a, b_], K)
    old, new = PDConditioner(K, 7), PDConditioner(K, 7, pairing=True)
    # whatever the noisy graph is (the same one for both targets), the old conditioning cannot
    # tell the two diagrams apart, and the new one can
    for E in (torch.zeros_like(batch["E"]), batch["E"][:1].expand(2, -1, -1),
              batch["E"][1:].expand(2, -1, -1), _noisy(batch, 0.4, 0)[:1].expand(2, -1, -1)):
        Xo, Eo, yo = _cond(old, batch, E)
        assert torch.equal(Xo[0], Xo[1]) and torch.equal(Eo[0], Eo[1]) and torch.equal(yo[0], yo[1])
        Xn, En, yn = _cond(new, batch, E)
        assert not torch.equal(yn[0], yn[1])


def test_shapes_layout_and_the_old_part_is_untouched():
    its = _random_items(1)
    K, nmax = max(it.K for it in its), max(it.n for it in its)
    Kp1 = K + 1
    b = D.collate(its, K)
    old, new = PDConditioner(K, nmax), PDConditioner(K, nmax, pairing=True)
    assert old.pairing is False                                          # the default is the old one
    assert old.dims == {"X": Kp1 + 2, "E": Kp1, "y": 3 * Kp1 + 2}
    assert new.dims == {"X": Kp1 + 2, "E": Kp1, "y": 3 * Kp1 + 2 + 2 * Kp1 * Kp1}
    bs, n = b["node_mask"].shape
    for E in (b["E"], _noisy(b, 0.2, 3)):
        Xo, Eo, yo = _cond(old, b, E)
        Xn, En, yn = _cond(new, b, E)
        assert Xn.shape == (bs, n, new.dims["X"]) and En.shape == (bs, n, n, new.dims["E"])
        assert yn.shape == (bs, new.dims["y"]) and yo.shape == (bs, old.dims["y"])
        # appended: node and pair features and the first 3 (K+1) + 2 global entries are the old ones
        assert torch.equal(Xn, Xo) and torch.equal(En, Eo) and torch.equal(yn[:, :old.dims["y"]], yo)
        nn_ = b["node_mask"].sum(1, keepdim=True).float()
        absolute = yn[:, old.dims["y"]:old.dims["y"] + Kp1 * Kp1]
        residual = yn[:, old.dims["y"] + Kp1 * Kp1:].view(bs, Kp1, Kp1)
        assert torch.equal(absolute, b["deaths"].float().reshape(bs, -1) / nn_)
        # summed over the births, the pairing residual is the component residual comp_k - cc_k
        comp_res = yo[:, :3 * Kp1].view(bs, Kp1, 3)[..., 1]
        assert torch.allclose(residual.sum(2), comp_res, atol=1e-6)
        if E is b["E"]:
            assert (residual == 0).all()                                 # clean graph: nothing is off
        else:
            assert (residual.abs().sum((1, 2)) > 0).float().mean() > 0.8


def _alive_brute(A, f, Kp1):
    """alive[k, b] by definition: components of the subgraph on {f <= k}, counted by their birth
    (the smallest f in the component)."""
    out = np.zeros((Kp1, Kp1), dtype=np.int64)
    for k in range(Kp1):
        idx = np.flatnonzero(f <= k)
        if idx.size == 0:
            continue
        nc, lab = connected_components(csr_matrix(A[np.ix_(idx, idx)]), directed=False)
        for c in range(nc):
            out[k, int(f[idx][lab == c].min())] += 1
    return out


def test_alive_counts_match_their_definition_and_the_schedule():
    for seed, lo, hi, bs in ((0, 3, 10, 48), (1, 10, 30, 16), (2, 30, 60, 4)):
        its = _random_items(seed, bs, lo, hi)
        K = max(it.K for it in its)
        b = D.collate(its, K)
        tgt = pairing_targets(b["f"], b["node_mask"], b["deaths"])
        _m_k, cc_k, _cy_k = pd_targets(b["f"], b["node_mask"], b["deaths"], b["cycles"])
        assert torch.equal(tgt.sum(2), cc_k)
        for E in (b["E"], _noisy(b, 0.05, seed), _noisy(b, 0.3, seed), _noisy(b, 0.8, seed)):
            used, comp, beta1, alive = stage_counts(E, b["node_mask"], b["f"], K + 1, alive=True)
            plain = stage_counts(E, b["node_mask"], b["f"], K + 1)
            assert len(plain) == 3 and all(torch.equal(x, y) for x, y in zip(plain, (used, comp, beta1)))
            assert torch.equal(alive.sum(2), comp)
            for i, it in enumerate(its):
                ref = _alive_brute(E[i, :it.n, :it.n].numpy() > 0, it.f, K + 1)
                assert np.array_equal(alive[i].numpy(), ref), (seed, i)
            if E is b["E"]:
                # on the clean graph z_t's pairing IS the diagram's: the schedule's deaths matrix
                # and the graph agree, graph by graph
                assert torch.equal(alive, tgt)


def test_global_feature_is_permutation_invariant():
    its = _random_items(4, 16)
    K, nmax = max(it.K for it in its), max(it.n for it in its)
    b = D.collate(its, K)
    cond = PDConditioner(K, nmax, pairing=True)
    g = torch.Generator().manual_seed(0)
    for E in (b["E"], _noisy(b, 0.25, 5)):
        X, Ef, y = _cond(cond, b, E)
        for _ in range(3):
            perm = torch.randperm(E.shape[1], generator=g)               # moves the padding too
            Ep = E[:, perm][:, :, perm]
            Xp, Efp, yp = cond(Ep, b["node_mask"][:, perm], b["f"][:, perm], b["deaths"], b["cycles"])
            assert torch.allclose(yp, y, atol=1e-6)                      # invariant
            assert torch.allclose(Xp, X[:, perm], atol=1e-6)             # equivariant
            assert torch.allclose(Efp, Ef[:, perm][:, :, perm], atol=1e-6)


def _distinct_conditionings(reps, pairing):
    """Number of distinct conditionings over one item per diagram, read at the empty graph (any
    common z_t would do: the conditioning's dependence on the diagram does not go through z_t)."""
    K, nmax = max(it.K for it in reps), max(it.n for it in reps)
    cond = PDConditioner(K, nmax, pairing=pairing)
    rows = []
    chunk = 256 if nmax <= 32 else 32                    # the stage closure is (bs, K+1, n, n)
    for i in range(0, len(reps), chunk):
        b = D.collate(reps[i:i + chunk], K, nmax)
        X, _E, y = _cond(cond, b, torch.zeros_like(b["E"]))
        rows.append(torch.cat([X.reshape(len(b["items"]), -1), y], dim=1))
    return int(torch.unique(torch.cat(rows), dim=0).shape[0])


def test_conditioning_is_injective_on_diagrams():
    """Distinct diagrams <-> distinct conditionings: on random graphs always, and on the split
    files of comm20 / enzymes / qm9 when they are on this machine."""
    pools = {"random": _random_items(7, 400, 4, 9)}
    root = pathlib.Path(__file__).resolve().parents[3] / "data"
    for name in ("comm20", "enzymes", "qm9"):
        if all((root / name / "processed" / f"{s}.pt").exists() for s in ("train", "val", "test")):
            pools[name] = [it for s in ("train", "val", "test") for it in D.load_split(root, name, s)]
    for name, its in pools.items():
        reps = {}
        for it in its:
            reps.setdefault(P.pd_key(it.pd0, it.pd1), it)
            # PD1 of a degree filtration is all essential, so cycles per stage loses nothing
            assert all(d == float("inf") for _b, d in it.pd1)
        reps = list(reps.values())
        n_old, n_new = _distinct_conditionings(reps, False), _distinct_conditionings(reps, True)
        print(f"[pairing] {name}: {len(reps)} diagrams, {n_old} distinct conditionings without "
              f"the pairing blocks, {n_new} with them")
        assert n_new == len(reps), name
        assert n_old <= len(reps), name


def test_a_cfg_without_the_key_is_the_old_conditioning():
    """Every checkpoint trained before the flag has a cfg without it, and must rebuild its own
    dimensions; a new run gets the blocks; a resumed run keeps its checkpoint's."""
    assert cond_pairing_of({}) is False and cond_pairing_of({"model": {}}) is False
    assert cond_pairing_of({"model": {"cond_pairing": True}}) is True
    assert cond_pairing_of(SimpleNamespace(model=SimpleNamespace(noise="digress"))) is False
    assert cond_pairing_of(SimpleNamespace(model=SimpleNamespace(cond_pairing=True))) is True
    old_ckpt_cfg = {"model": {"noise": "switch"}, "loss": {}}
    new_ckpt_cfg = {"model": {"cond_pairing": True}}
    assert resolve_cond_pairing(None, None) is True                      # fresh run: on
    assert resolve_cond_pairing(False, None) is False                    # --no-cond-pairing
    assert resolve_cond_pairing(None, old_ckpt_cfg) is False             # resume: the checkpoint's
    assert resolve_cond_pairing(None, new_ckpt_cfg) is True
    assert resolve_cond_pairing(False, old_ckpt_cfg) is False
    assert resolve_cond_pairing(True, new_ckpt_cfg) is True
    assert resolve_cond_pairing(None, {}) is False                       # a checkpoint without hparams
    for asked, cfg in ((True, old_ckpt_cfg), (False, new_ckpt_cfg)):     # the other width: refused
        try:
            resolve_cond_pairing(asked, cfg)
            raise AssertionError("continuing a checkpoint with the other conditioning must be refused")
        except ValueError:
            pass


# -- model level (pytorch_lightning; skipped where it is not installed) ---------------------------

def _stats(items):
    st = D.DatasetStats.of({"train": items, "val": items, "test": items})
    return {"max_n_nodes": st.max_n_nodes, "K_max": st.K_max, "edge_marginal": st.edge_marginal,
            "n_train": st.n_train}


def _in_dims(m):
    net = getattr(m.model, "net", m.model)                               # TAM wraps TAGG's transformer
    return tuple(getattr(net, f"mlp_in_{k}")[0].in_features for k in ("X", "E", "y"))


def test_model_dimensions_old_cfg_and_new():
    import pytest
    pytest.importorskip("pytorch_lightning")
    from pd_construct.model import PDConstruct, default_cfg
    items = [_item(EDGES_A), _item(EDGES_B)] + _random_items(2, 4, 6, 9)
    stats = _stats(items)
    Kp1 = stats["K_max"] + 1
    batch = D.collate(items, stats["K_max"])
    t_int = torch.full((len(items), 1), 4)
    over = {"model.noise": "digress", "model.version": "soft", "loss.gamma": 0.0,
            "model.diffusion_steps": 8, "model.n_layers": 1}
    assert default_cfg()["model"]["cond_pairing"] is True                # new runs
    for guidance in ("none", "tam"):
        new_cfg = default_cfg(**over, **{"model.guidance": guidance})
        old_cfg = default_cfg(**over, **{"model.guidance": guidance})
        del old_cfg["model"]["cond_pairing"]                             # a cfg from before the flag
        try:
            torch.manual_seed(0)
            old = PDConstruct(old_cfg, stats)
            torch.manual_seed(0)
            new = PDConstruct(new_cfg, stats)
        except ImportError as e:                                         # TAGG's tree, for tam
            if guidance == "tam":
                print(f"SKIP tam part: {e}")
                continue
            pytest.skip(str(e))
        assert old.cond_pairing is False and new.cond_pairing is True
        assert old.conditioner.dims["y"] == 3 * Kp1 + 2                  # the old width
        xo, eo, yo = _in_dims(old)
        xn, en, yn = _in_dims(new)
        assert (xn, en) == (xo, eo) and yn - yo == 2 * Kp1 * Kp1
        if guidance == "tam":                                            # TAM is fed the same vector
            assert old.model.dv == 3 * Kp1 + 2 + 1 and new.model.dv == new.conditioner.dims["y"] + 1
        old.eval(), new.eval()
        with torch.no_grad():
            for m in (old, new):
                E_logits, lp = m.logits(batch["E"], batch["node_mask"], batch["f"], batch["deaths"],
                                        batch["cycles"], t_int)
                assert E_logits.shape == (len(items), batch["E"].shape[1], batch["E"].shape[1], 2)
                assert torch.isfinite(E_logits).all()
            # the two diagrams of the pair, at one common noisy graph: the old model CANNOT tell
            # them apart (identical output), the new one is conditioned differently
            two = D.collate(items[:2], stats["K_max"])
            E_same = two["E"][:1].expand(2, -1, -1).contiguous()
            lo = old.logits(E_same, two["node_mask"], two["f"], two["deaths"], two["cycles"], t_int[:2])[1]
            ln = new.logits(E_same, two["node_mask"], two["f"], two["deaths"], two["cycles"], t_int[:2])[1]
            assert torch.allclose(lo[0], lo[1], atol=1e-5)
            assert not torch.allclose(ln[0], ln[1], atol=1e-5)
        # an old checkpoint: its hyper_parameters rebuild the model it was (what
        # load_from_checkpoint does: cls(**hyper_parameters), on_load_checkpoint, strict load)
        ckpt = {"hyper_parameters": {"cfg": old_cfg, "stats": stats}, "state_dict": old.state_dict()}
        again = PDConstruct(**ckpt["hyper_parameters"])
        again.on_load_checkpoint(ckpt)
        again.load_state_dict(ckpt["state_dict"], strict=True)
        again.eval()
        with torch.no_grad():
            a = old.logits(batch["E"], batch["node_mask"], batch["f"], batch["deaths"], batch["cycles"], t_int)[0]
            c = again.logits(batch["E"], batch["node_mask"], batch["f"], batch["deaths"], batch["cycles"], t_int)[0]
        assert torch.equal(a, c)
        # and the reason for the run-directory tag: the two widths do not load into each other
        try:
            new.load_state_dict(old.state_dict(), strict=True)
            raise AssertionError("checkpoints of the two conditionings must not be interchangeable")
        except RuntimeError:
            pass


def test_train_resume_keeps_the_checkpoints_conditioning():
    """train.py, before it rewrites args.json: a fresh --out gets the pairing blocks and
    balance_rev 2; an --out holding a checkpoint from before the flag is continued WITHOUT them
    (and stays marked balance_rev 1); asking for the other width is refused."""
    import json
    import tempfile
    import pytest
    pytest.importorskip("pytorch_lightning")
    try:
        from pd_construct import train as TR
        from pd_construct.model import default_cfg
    except ImportError as e:
        pytest.skip(str(e))
    base = ["--dataset", "comm20", "--data-root", "x", "--balance", "0.01", "--balance-mode", "grad"]
    a = TR.parse(base + ["--out", "x"])
    assert a.cond_pairing is None and a.balance_clip == 10.0
    assert TR.parse(base + ["--out", "x", "--no-cond-pairing"]).cond_pairing is False
    assert TR.parse(base + ["--out", "x", "--cond-pairing"]).cond_pairing is True
    old_cfg = default_cfg()
    del old_cfg["model"]["cond_pairing"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        fresh = tmp / "fresh"
        fresh.mkdir()
        a = TR.reconcile_with_run_dir(TR.parse(base + ["--out", str(fresh)]), fresh)
        assert a.cond_pairing is True and a.balance_rev == 2
        assert TR.reconcile_with_run_dir(TR.parse(base + ["--out", str(fresh), "--no-cond-pairing"]),
                                         fresh).cond_pairing is False

        old = tmp / "old"                                    # a run directory from before both changes
        old.mkdir()
        torch.save({"hyper_parameters": {"cfg": old_cfg, "stats": {}}, "state_dict": {}}, old / "last.ckpt")
        (old / "args.json").write_text(json.dumps({"dataset": "comm20", "balance": 0.01}))
        assert TR.checkpoint_cfg(old / "last.ckpt") == old_cfg
        for extra in ([], ["--no-cond-pairing"]):
            a = TR.reconcile_with_run_dir(TR.parse(base + ["--out", str(old)] + extra), old)
            assert a.cond_pairing is False and a.balance_rev == 1
        try:
            TR.reconcile_with_run_dir(TR.parse(base + ["--out", str(old), "--cond-pairing"]), old)
            raise AssertionError("an old checkpoint must not be continued with the pairing blocks")
        except SystemExit:
            pass

        new = tmp / "new"                                    # a run started with this code
        new.mkdir()
        torch.save({"hyper_parameters": {"cfg": default_cfg(), "stats": {}}, "state_dict": {}}, new / "last.ckpt")
        (new / "args.json").write_text(json.dumps({"dataset": "comm20", "balance": 0.01, "balance_rev": 2,
                                                   "cond_pairing": True}))
        a = TR.reconcile_with_run_dir(TR.parse(base + ["--out", str(new)]), new)
        assert a.cond_pairing is True and a.balance_rev == 2
        try:
            TR.reconcile_with_run_dir(TR.parse(base + ["--out", str(new), "--no-cond-pairing"]), new)
            raise AssertionError("a pairing checkpoint must not be continued without the blocks")
        except SystemExit:
            pass
