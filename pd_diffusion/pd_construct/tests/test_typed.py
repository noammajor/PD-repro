"""Typed (molecule) path: DiGress's / ConStruct's labels on our chains. Synthetic molecules only.

Two encodings: DiGress's (elements + bond orders, no charges -- the default for QM9) and
ConStruct's (also a charge per atom, prepare_qm9 --charges). Both are exercised.

What must hold:
  * types ride with their vertices through the degree relabelling, and a bond is nonzero exactly
    on an edge;
  * TypedChain: switch still preserves the edge count with labels attached; latent orders are
    symmetric and cover every pair;
  * the model trains and samples for every noise arm, every sample's bond matrix sits on its
    adjacency, and the free switch ending keeps the target's edge count;
  * the typed present-logit is log p(edge) - log p(no edge);
  * RDKit metrics are DiGress's: real molecules come back valid, an uncharged nitro group is
    invalid but relaxed-valid (DiGress adds the N+), the target's own molecule is recognised.
"""
import numpy as np
import pytest
import torch

from pd_construct import data as D

# ethanol-like chains and a ring with a double bond; atom ids C=0 N=1 O=2 F=3, charge 1 = neutral
MOLS = [
    ([0, 0, 2], [1, 1, 1], [(0, 1, 1), (1, 2, 1)]),                                   # CCO
    ([0, 0, 0, 1], [1, 1, 1, 1], [(0, 1, 1), (1, 2, 2), (2, 3, 1)]),                  # CC=CN
    ([0, 0, 0, 0, 2], [1, 1, 1, 1, 1], [(0, 1, 1), (1, 2, 1), (2, 3, 2), (3, 0, 1), (3, 4, 1)]),
    ([0, 1, 2, 2], [1, 2, 0, 1], [(0, 1, 1), (1, 2, 1), (1, 3, 2)]),                  # C[N+](=O)[O-]
    ([0, 0, 1], [1, 1, 1], [(0, 1, 1), (1, 2, 3)]),                                   # CC#N
    ([0, 0, 3], [1, 1, 1], [(0, 1, 1), (1, 2, 1)]),                                   # CCF
]


def _item(atoms, charges, bonds, with_charges=True):
    n = len(atoms)
    A = np.zeros((n, n), dtype=bool)
    B = np.zeros((n, n), dtype=np.int64)
    for u, v, o in bonds:
        A[u, v] = A[v, u] = True
        B[u, v] = B[v, u] = o
    return D.item_from_adj(A, np.array(atoms), np.array(charges) if with_charges else None, B)


def _items(with_charges=True):
    return [_item(*m, with_charges=with_charges) for m in MOLS]


def _stats(items):
    st = D.DatasetStats.of({"train": items, "val": items, "test": items})
    return {"max_n_nodes": st.max_n_nodes, "K_max": st.K_max, "edge_marginal": st.edge_marginal,
            "n_train": len(items), "atom_marginals": st.atom_marginals,
            "charge_marginals": st.charge_marginals, "order_marginals": st.order_marginals,
            "edge_marginal_pooled": st.edge_marginal_pooled}


def test_types_follow_vertices_and_bonds_sit_on_edges():
    for (atoms, charges, bonds), it in zip(MOLS, _items()):
        assert it.typed
        assert ((it.bond > 0) == it.adj).all()
        # the multiset of (element, charge, degree) is invariant under the relabelling
        n = len(atoms)
        deg0 = np.zeros(n, dtype=int)
        for u, v, _ in bonds:
            deg0[u] += 1
            deg0[v] += 1
        assert sorted(zip(atoms, charges, deg0)) == sorted(zip(it.atom, it.charge, it.adj.sum(1)))
    b = D.collate(_items(), 4)
    assert b["X"].shape == b["C"].shape == b["node_mask"].shape and b["B"].shape == b["E"].shape
    assert ((b["B"] > 0).float() == b["E"]).all()


def test_untyped_items_and_batches_unchanged():
    A = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    it = D.item_from_adj(A)
    assert not it.typed and it.atom is None
    assert set(D.collate([it], 2)) == {"E", "node_mask", "f", "deaths", "cycles", "m", "K", "items"}
    assert D.DatasetStats.of({"train": [it], "val": [it], "test": [it]}).atom_marginals is None


def test_digress_encoding_has_no_charges():
    items = _items(with_charges=False)
    assert all(it.typed and it.charge is None for it in items)
    assert "C" not in D.collate(items, 4)
    assert D.DatasetStats.of({"train": items, "val": items, "test": items}).charge_marginals is None


def test_typed_chain_switch_keeps_count_with_labels():
    pytest.importorskip("torch_geometric")
    from pd_construct.noise_switch import SwitchChain, cosine_beta_schedule_discrete
    from pd_construct.noise_typed import TypedChain, typed_E
    items = _items()
    st = _stats(items)
    b = D.collate(items, st["K_max"])
    ch = TypedChain(SwitchChain(cosine_beta_schedule_discrete(50, 1.0)), 50, st["atom_marginals"],
                    st["charge_marginals"], st["order_marginals"])
    lab0 = ch.clean_labels(b["X"], b["C"], b["B"], b["node_mask"])
    assert torch.equal(lab0.E, lab0.E.transpose(1, 2))
    mask = b["node_mask"]
    pairs = mask.unsqueeze(1) & mask.unsqueeze(2) & ~torch.eye(mask.shape[1], dtype=torch.bool)
    assert (lab0.E.sum(-1)[pairs] == 1).all()                    # a latent order on every pair
    for t in (1, 25, 50):
        t_int = torch.full((len(items), 1), t)
        E_t, lab_t = ch.forward_sample(b["E"], lab0, mask, t_int)
        assert torch.equal(E_t.sum((1, 2)), b["E"].sum((1, 2)))  # switch: same edge count
        Ein = typed_E(E_t, lab_t.E)
        assert torch.allclose(Ein[..., 1:].sum(-1)[pairs], E_t[pairs])   # bond class iff present


@pytest.mark.parametrize("noise", ["switch", "digress", "construct"])
def test_model_trains_and_samples_typed(noise):
    pytest.importorskip("pytorch_lightning")
    from pd_construct.model import PDConstruct, default_cfg
    torch.manual_seed(0)
    for charged, ver, extra in ((False, "hard", {}), (True, "hard", {}),
                                (False, "soft", {"loss.compliance_loss": "pdm", "loss.gamma": 0.0})):
        if extra and noise != "switch":
            continue                                             # pdm once is enough (needs gudhi)
        items = _items(with_charges=charged)
        st = _stats(items)
        try:
            m = PDConstruct(default_cfg(**{"model.version": ver, "model.noise": noise, "model.diffusion_steps": 8,
                                           "model.n_layers": 1, "loss.balance": 0.01, "loss.balance_mode": "grad",
                                           **extra}), st)
            assert (m.dX, m.dC, m.dE) == (4, 3 if charged else 0, 4)
            loss, logs = m.step_losses(D.collate(items, st["K_max"]), "train")
        except ImportError as e:
            pytest.skip(str(e))
        loss.backward()
        assert torch.isfinite(loss) and {"train/ce_atom", "train/ce_bond"} <= set(logs)
        assert ("train/ce_charge" in logs) == charged
        for final in ("free", "constructive"):
            for it, rs in zip(items, m.sample(items, 2, final=final, seed=0)):
                for r in rs:
                    A = np.asarray(r["adj"], dtype=bool)
                    assert ((r["bond"] > 0) == A).all() and r["bond"].max() <= 3
                    assert r["atom"].shape == (it.n,)
                    assert (r["charge"] is None) if not charged else r["charge"].shape == (it.n,)
                    if noise == "switch" and final == "free":
                        assert A.sum() // 2 == it.sched.num_edges


def test_typed_present_logit_is_log_odds_of_an_edge():
    E = torch.randn(2, 3, 3, 4)
    lp = torch.logsumexp(E[..., 1:], -1) - E[..., 0]
    p = E.softmax(-1)
    assert torch.allclose(torch.sigmoid(lp), 1 - p[..., 0], atol=1e-6)


def test_mol_metrics_are_digress():
    pytest.importorskip("rdkit")
    from pd_construct import mol_metrics as MM
    dig = {"atoms": ["C", "N", "O", "F"], "charges": None, "orders": [1, 2, 3]}
    items = _items(with_charges=False)
    strict = [MM.to_smiles(it.atom, None, it.bond, dig)[0] for it in items]
    relaxed = [MM.to_smiles(it.atom, None, it.bond, dig, relaxed=True)[0] for it in items]
    assert strict[0] == "CCO" and strict[4] == "CC#N"
    assert MM.to_smiles([0, 0], None, [[0, 3], [3, 0]], dig)[0] == "C#C"
    # uncharged nitro: N with 4 bonds fails strict validity; DiGress's relaxed builder adds N+
    assert strict[3] is None and relaxed[3] is not None and "[N+]" in relaxed[3]
    assert all(r is not None for r in relaxed)
    pent = _item([0, 0, 0, 0, 0, 0], [1] * 6, [(0, k, 1) for k in range(1, 6)], with_charges=False)
    assert MM.to_smiles(pent.atom, None, pent.bond, dig, relaxed=True)[0] is None   # pentavalent C
    # largest fragment, as DiGress: two disconnected pieces give the bigger one's SMILES
    two = _item([0, 0, 2, 0, 0], [1] * 5, [(0, 1, 1), (1, 2, 1), (3, 4, 1)], with_charges=False)
    smi, frags = MM.to_smiles(two.atom, None, two.bond, dig)
    assert smi == "CCO" and frags == 2

    det = [[{"atom": it.atom, "charge": None, "bond": it.bond}] for it in items]
    m, _ = MM.evaluate(det, items, [[True]] * len(items), train={strict[0]}, types=dig)
    assert abs(m["mol_validity"] - 5 / 6) < 1e-9 and m["mol_relaxed_validity"] == 1.0
    assert m["mol_uniqueness"] == 1.0 and abs(m["mol_novelty"] - 5 / 6) < 1e-9   # on relaxed, as DiGress
    assert abs(m["mol_valid_compliant"] - 5 / 6) < 1e-9 and abs(m["mol_valid_compliant_novel"] - 4 / 6) < 1e-9
    assert m["mol_same_molecule_as_source"] == 1.0


def test_mol_metrics_with_construct_charges():
    pytest.importorskip("rdkit")
    from pd_construct import mol_metrics as MM
    types = {"atoms": ["C", "N", "O", "F"], "charges": [-1, 0, 1], "orders": [1, 2, 3]}
    items = _items(with_charges=True)
    smi = [MM.to_smiles(it.atom, it.charge, it.bond, types)[0] for it in items]
    assert all(smi) and smi[3] == "C[N+](=O)[O-]"


def test_digress_qm9_configuration_with_molecular_features():
    """DiGress's QM9: 5 bond classes (aromatic present, marginal 0) and ExtraMolecularFeatures."""
    pytest.importorskip("pytorch_lightning")
    from pd_construct.model import PDConstruct, default_cfg
    items = _items(with_charges=False)
    st = D.DatasetStats.of({"train": items, "val": items, "test": items}, n_order=4)
    assert len(st.order_marginals) == 4 and st.order_marginals[3] == 0.0       # never aromatic
    stats = {"max_n_nodes": st.max_n_nodes, "K_max": st.K_max, "edge_marginal": st.edge_marginal,
             "n_train": len(items), "atom_marginals": st.atom_marginals, "charge_marginals": None,
             "order_marginals": st.order_marginals, "edge_marginal_pooled": st.edge_marginal_pooled,
             "mol_info": {"valencies": [4, 3, 2, 1], "atom_weights": [12, 14, 16, 19], "max_weight": 150,
                          "remove_h": True}}
    for noise in ("switch", "construct", "digress"):
        torch.manual_seed(0)
        try:
            m = PDConstruct(default_cfg(**{"model.version": "hard", "model.noise": noise,
                                           "model.diffusion_steps": 6, "model.n_layers": 1}), stats)
        except ImportError as e:
            pytest.skip(str(e))
        assert (m.dX, m.dC, m.dE) == (4, 0, 5) and m.domain_features is not None
        plain = PDConstruct(default_cfg(**{"model.version": "hard", "model.noise": noise,
                                           "model.diffusion_steps": 6, "model.n_layers": 1}),
                            {k: v for k, v in stats.items() if k != "mol_info"})
        # the molecular features widen the input by DiGress's +2 node and +1 global channels
        w = lambda mm: mm.model.mlp_in_X[0].in_features, lambda mm: mm.model.mlp_in_y[0].in_features
        assert w[0](m) == w[0](plain) + 2 and w[1](m) == w[1](plain) + 1
        loss, _ = m.step_losses(D.collate(items, st.K_max), "train")
        loss.backward()
        assert torch.isfinite(loss)
        for it, rs in zip(items, m.sample(items, 2, final="free", seed=0)):
            for r in rs:
                assert ((r["bond"] > 0) == np.asarray(r["adj"], bool)).all() and r["bond"].max() <= 4


# -- DiGress's own chain on molecules (noise=digress, typed) -------------------------------------

def _digress_model(T=6, charged=False):
    pytest.importorskip("pytorch_lightning")
    from pd_construct.model import PDConstruct, default_cfg
    items = _items(with_charges=charged)
    st = D.DatasetStats.of({"train": items, "val": items, "test": items}, n_order=4)
    stats = {"max_n_nodes": st.max_n_nodes, "K_max": st.K_max, "edge_marginal": st.edge_marginal,
             "n_train": len(items), "atom_marginals": st.atom_marginals,
             "charge_marginals": st.charge_marginals, "order_marginals": st.order_marginals,
             "edge_marginal_pooled": st.edge_marginal_pooled}
    torch.manual_seed(0)
    try:
        m = PDConstruct(default_cfg(**{"model.version": "hard", "model.noise": "digress",
                                       "model.diffusion_steps": T, "model.n_layers": 1}), stats)
    except ImportError as e:
        pytest.skip(str(e))
    return m, items, st


def _zt_and_pred(m, items, t=4, seed=0):
    """A noisy z_t from DiGress's forward and a random 5-class prediction, at a fixed t."""
    from ConStruct import utils as cutils
    b = D.collate(items, m.stats.K_max)
    X0, B0, mask = b["X"], b["B"], b["node_mask"]
    C0 = b.get("C")
    torch.manual_seed(seed)
    z0 = m._typed_clean(X0, C0, B0, mask)
    bs, n = X0.shape
    t_int = torch.full((bs, 1), t)
    Qtb = m.chain.get_Qt_bar(t_int=t_int)
    from ConStruct.diffusion import diffusion_utils
    s = diffusion_utils.sample_discrete_features(z0.X @ Qtb.X, z0.E @ Qtb.E.unsqueeze(1),
                                                 z0.charges @ Qtb.charges if m.dC else z0.charges, mask)
    z_t = cutils.PlaceHolder(X=torch.nn.functional.one_hot(s.X, m.dX).float(),
                             charges=(torch.nn.functional.one_hot(s.charges, m.dC).float() if m.dC
                                      else z0.charges),
                             E=torch.nn.functional.one_hot(s.E, m.dE).float(), y=X0.new_zeros((bs, 0)).float(),
                             t_int=t_int, t=t_int.float() / m.T, node_mask=mask).mask()
    E = torch.randn(bs, n, n, m.dE)
    E = (E + E.transpose(1, 2)) / 2
    pred = cutils.PlaceHolder(X=torch.randn(bs, n, m.dX), charges=torch.randn(bs, n, m.dC),
                              E=E, y=X0.new_zeros((bs, 0)), node_mask=mask)
    return z_t, pred, b


def test_digress_pooled_edge_marginal_is_digress_count():
    items = _items(with_charges=False)
    st = D.DatasetStats.of({"train": items, "val": items, "test": items}, n_order=4)
    m = sum(int(it.adj.sum()) // 2 for it in items)
    M = sum(it.n * (it.n - 1) // 2 for it in items)
    assert abs(st.edge_marginal_pooled - m / M) < 1e-12
    assert abs(st.edge_marginal_pooled - st.edge_marginal) > 1e-3       # per-graph mean differs here


def test_digress_typed_is_digress_marginal_transition():
    from ConStruct.diffusion.noise_model import AbsorbingEdgesTransition, MarginalTransition
    m, items, st = _digress_model()
    assert type(m.chain) is MarginalTransition and m.categorical
    p = st.edge_marginal_pooled
    want = torch.tensor([1 - p] + [p * o for o in st.order_marginals])
    assert torch.allclose(m.chain.E_marginals, want) and len(want) == 5     # none, 1, 2, 3, aromatic
    assert torch.allclose(m.chain.X_marginals, torch.tensor(st.atom_marginals))
    # DiGress's Q_bar_t = a I + (1 - a) 1 m^T on the bond classes, cosine schedule
    t = torch.tensor([[3]])
    a = m.chain.get_alpha_bar(t_int=t, key="e").item()
    Qb = m.chain.get_Qt_bar(t_int=t).E[0]
    assert torch.allclose(Qb, a * torch.eye(5) + (1 - a) * want.expand(5, 5), atol=1e-6)
    # the untyped digress arm (comm20) is unchanged: still the SwitchChain
    from pd_construct.model import PDConstruct, default_cfg
    from pd_construct.noise_switch import SwitchChain
    A = np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    it = D.item_from_adj(A)
    s0 = D.DatasetStats.of({"train": [it], "val": [it], "test": [it]})
    plain = PDConstruct(default_cfg(**{"model.noise": "digress", "model.diffusion_steps": 6, "model.n_layers": 1}),
                        {"max_n_nodes": s0.max_n_nodes, "K_max": s0.K_max, "edge_marginal": s0.edge_marginal,
                         "n_train": 1})
    assert isinstance(plain.chain, SwitchChain) and not plain.categorical


def test_digress_unmasked_step_is_construct_step():
    from pd_construct.noise_typed import digress_step
    m, items, _ = _digress_model()
    z_t, pred, _ = _zt_and_pred(m, items)
    s_int = z_t.t_int - 1
    torch.manual_seed(7)
    a = m.chain.sample_zs_from_zt_and_pred(z_t, pred, s_int)
    torch.manual_seed(7)
    b = digress_step(m.chain, z_t, pred, s_int, pd_guide=None)
    assert torch.equal(a.X, b.X) and torch.equal(a.E, b.E)


def test_digress_split_step_equals_construct_step():
    """posterior_probs + draw IS ConStruct's step (same seed -> same z_s), and refactoring prob_E
    into P(bond) x P(order | bond) gives back the same probabilities."""
    from pd_construct.noise_typed import draw, posterior_probs
    m, items, _ = _digress_model(charged=True)
    z_t, pred, _ = _zt_and_pred(m, items)
    s_int = z_t.t_int - 1
    torch.manual_seed(3)
    a = m.chain.sample_zs_from_zt_and_pred(z_t, pred, s_int)
    torch.manual_seed(3)
    pX, pE, pc = posterior_probs(m.chain, z_t, pred, s_int)
    b = draw(m.chain, pX.clone(), pE.clone(), pc.clone(), z_t, s_int)
    assert torch.equal(a.X, b.X) and torch.equal(a.E, b.E) and torch.equal(a.charges, b.charges)
    p_bond = 1 - pE[..., 0]
    orders = pE[..., 1:] / pE[..., 1:].sum(-1, keepdim=True)
    re = torch.cat([(1 - p_bond).unsqueeze(-1), p_bond.unsqueeze(-1) * orders], -1)
    assert torch.allclose(re, pE, atol=1e-6)


def test_digress_masked_step_off_is_digress():
    """A mask with strength 0 and no clamp changes nothing: DiGress's step, same seed, same z_s."""
    from pd_construct.noise_typed import digress_step
    from pd_construct.conditioning import pd_targets
    m, items, _ = _digress_model()
    z_t, pred, b = _zt_and_pred(m, items)
    s_int = z_t.t_int - 1
    m_k, _, cy = pd_targets(b["f"], b["node_mask"], b["deaths"], b["cycles"])
    guide = {"f": b["f"], "m_k": m_k, "beta1": cy[:, -1], "cycles": True, "strength": 0.0,
             "anneal": True, "hard": False}
    torch.manual_seed(5)
    a = m.chain.sample_zs_from_zt_and_pred(z_t, pred, s_int)
    torch.manual_seed(5)
    c = digress_step(m.chain, z_t, pred, s_int, pd_guide=guide)
    assert torch.equal(a.X, c.X) and torch.equal(a.E, c.E)


def test_guide_post_matches_switch_chain():
    """noise_typed.guide_post is SwitchChain.sample_zs's mask, bit for bit (digress mode).
    Since pd_mask_rev 2 (the removal-delta fix) both call noise_switch.pd_guide_posterior instead of
    carrying two copies, so this now guards the wiring: same arguments, same draw."""
    for strength, hard in ((2.0, False), (4.0, True), (0.0, True)):
        _guide_post_case(strength, hard)


def _guide_post_case(strength, hard):
    from pd_construct.noise_switch import SwitchChain, cosine_beta_schedule_discrete, symmetrize, valid_pair_mask
    from pd_construct.noise_typed import guide_post
    from pd_construct.conditioning import pd_targets
    items = _items(with_charges=False)
    b = D.collate(items, max(it.K for it in items))
    mask = b["node_mask"]
    T = 20
    ch = SwitchChain(cosine_beta_schedule_discrete(T, 1.0), preserve_count=False)
    torch.manual_seed(1)
    t_int = torch.full((len(items), 1), 9)
    E_t = ch.forward_sample(b["E"], mask, t_int)
    pred = torch.rand(E_t.shape)
    pred = (pred + pred.transpose(1, 2)) / 2
    m_k, _, cy = pd_targets(b["f"], mask, b["deaths"], b["cycles"])
    guide = {"f": b["f"], "m_k": m_k, "beta1": cy[:, -1], "cycles": True, "strength": strength,
             "anneal": True, "hard": hard}
    g = torch.Generator().manual_seed(11)
    ref = ch.sample_zs(E_t, pred, t_int, t_int - 1, b["m"], mask, generator=g, pd_guide=guide)
    from pd_construct.noise_switch import num_pairs
    M = num_pairs(mask)
    p = (b["m"].float() / M.clamp_min(1).float()).clamp(1e-6, 1 - 1e-6)
    post = ch.posterior_present(E_t, pred, t_int, t_int - 1, p)
    post = guide_post(post, E_t > 0, mask, t_int, ch.T, guide)
    g = torch.Generator().manual_seed(11)
    u = torch.rand(post.shape, generator=g)
    ours = symmetrize(((u < post) & valid_pair_mask(mask)).float())
    assert torch.equal(ref, ours)


def test_digress_typed_trains_and_samples_with_and_without_mask():
    m, items, st = _digress_model()
    loss, logs = m.step_losses(D.collate(items, st.K_max), "train")
    loss.backward()
    assert torch.isfinite(loss) and {"train/ce_atom", "train/ce_bond"} <= set(logs)
    for kw in ({}, {"pd_mask": True}, {"pd_mask": True, "pd_mask_hard": True}):
        for final in ("free", "constructive"):
            for it, rs in zip(items, m.sample(items, 2, final=final, seed=0, **kw)):
                for r in rs:
                    A = np.asarray(r["adj"], dtype=bool)
                    assert ((r["bond"] > 0) == A).all() and r["bond"].max() <= 4
                    assert r["atom"].shape == (it.n,)


def test_guide_post_freezes_a_compliant_molecule():
    """pd_mask_rev 2, DiGress's P(bond): at a graph equal to its target the hard clamp returns
    exactly the graph (P = 1 on its bonds, 0 elsewhere) and the tilt raises P on every bond. Before
    the fix the removal of a correct bond was scored as improving: nothing was frozen and the tilt
    lowered P(stay)."""
    from pd_construct.noise_switch import valid_pair_mask
    from pd_construct.noise_typed import guide_post
    from pd_construct.conditioning import pd_targets
    items = _items(with_charges=False)
    b = D.collate(items, max(it.K for it in items))
    mask, E = b["node_mask"], b["E"]
    valid = valid_pair_mask(mask)
    pres = (E > 0) & valid
    m_k, _, cy = pd_targets(b["f"], mask, b["deaths"], b["cycles"])
    guide = {"f": b["f"], "m_k": m_k, "beta1": cy[:, -1], "cycles": True, "strength": 2.0, "anneal": True}
    t_int = torch.full((len(items), 1), 5)
    post = torch.full(E.shape, 0.5)
    hard = guide_post(post, E > 0, mask, t_int, 10, dict(guide, hard=True))
    assert torch.equal(hard[valid], pres[valid].float())
    soft = guide_post(post, E > 0, mask, t_int, 10, dict(guide, hard=False))
    assert bool((soft[pres] > 0.5).all()) and bool((soft[valid & ~pres] < 0.5).all())


def test_masked_bond_classes_remember_a_deferred_proposal():
    """A bond proposal the construction mask defers is drawn as 'none' at later steps; when
    it is finally inserted it must carry the class it was last proposed with, not 'none'."""
    from pd_construct.noise_typed import masked_bond_classes
    z = lambda: torch.zeros(1, 4, 4, dtype=torch.long)
    def sym(t, u, v, c):
        t[0, u, v] = t[0, v, u] = c
        return t
    # step 1: the chain proposes (0,1) as a double bond and (2,3) as a single; the mask takes (2,3)
    cls, mem = masked_bond_classes(sym(sym(z(), 0, 1, 2), 2, 3, 1), None, sym(z(), 2, 3, 1) > 0)
    assert cls[0, 2, 3] == 1 and cls[0, 0, 1] == 0, "a deferred pair is 'none' in the masked graph"
    # step 2: nothing new; (2,3) is still there with its class, (0,1) still deferred
    cls, mem = masked_bond_classes(sym(z(), 2, 3, 1), mem, sym(z(), 2, 3, 1) > 0)
    assert cls[0, 2, 3] == 1 and cls[0, 0, 1] == 0
    # step 3: the mask now inserts the deferred (0,1): it is a double bond, as proposed at step 1
    present = sym(sym(z(), 2, 3, 1), 0, 1, 1) > 0
    cls, mem = masked_bond_classes(sym(z(), 2, 3, 1), mem, present)
    assert cls[0, 0, 1] == 2 and cls[0, 1, 0] == 2 and cls[0, 2, 3] == 1
    assert bool(((cls > 0) == present).all()), "a bond class exactly on the masked graph's edges"
    # a later re-proposal with another class replaces the remembered one while it is still deferred
    cls, mem2 = masked_bond_classes(sym(z(), 1, 2, 3), None, z() > 0)
    cls, mem2 = masked_bond_classes(sym(z(), 1, 2, 1), mem2, sym(z(), 1, 2, 1) > 0)
    assert cls[0, 1, 2] == 1


def test_absorb_typed_samples_under_the_construction_mask():
    """Construction mask on molecules: absorbing noise with --pd-mask, both endings, with and without
    continuing from the chain's state. Every bond class sits exactly on an edge; the chain's own
    (masked) graph is a legal partial construction, so it never exceeds a target degree."""
    pytest.importorskip("pytorch_lightning")
    from pd_construct.model import PDConstruct, default_cfg
    torch.manual_seed(0)
    for charged in (False, True):
        items = _items(with_charges=charged)
        st = _stats(items)
        try:
            m = PDConstruct(default_cfg(**{"model.version": "hard", "model.noise": "construct",
                                           "model.diffusion_steps": 12, "model.n_layers": 1}), st)
        except ImportError as e:
            pytest.skip(str(e))
        for final in ("free", "constructive"):
            for cont in (False, True):
                out = m.sample(items, 3, final=final, seed=1, pd_mask=True, pd_mask_continue=cont)
                for it, rs in zip(items, out):
                    for r in rs:
                        A = np.asarray(r["adj"], dtype=bool)
                        assert ((r["bond"] > 0) == A).all() and r["bond"].max() <= 3
                        chain_A = A if final == "free" else np.asarray(r["free_adj"], dtype=bool)
                        assert (chain_A.sum(1) <= it.f).all(), "the masked chain broke a capacity"
                        assert chain_A.sum() // 2 <= it.sched.num_edges
