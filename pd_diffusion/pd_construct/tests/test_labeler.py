"""Option B labeller (labeler.py): structure features, valence masks, sampling, training. CPU, synthetic.

What must hold:
  * ring sizes are the smallest cycle through each bond, 0 on bridges;
  * the masks never exclude the true labels of a valid molecule, whatever is revealed;
  * sampling labels every atom and bond, and every result is valence-valid, even untrained and on
    random skeletons of max degree 4 (the masks alone guarantee it);
  * shapes, symmetry of the bond logits, and training lowers the loss.
"""
import pathlib
import sys

import networkx as nx
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from pd_construct import labeler as L  # noqa: E402


def mol(n, bonds, atoms):
    """(adj, atom ids, bond-order matrix) from [(u, v, order)]; atoms as 'CNOF' letters."""
    A = np.zeros((n, n), bool)
    B = np.zeros((n, n), np.int64)
    for u, v, o in bonds:
        A[u, v] = A[v, u] = True
        B[u, v] = B[v, u] = o
    return A, np.array(["CNOF".index(c) for c in atoms]), B


MOLS = [
    mol(6, [(0, 1, 2), (1, 2, 1), (2, 3, 2), (3, 4, 1), (4, 5, 2), (5, 0, 1)], "CCCCCC"),   # benzene (Kekule)
    mol(3, [(0, 1, 1), (1, 2, 3)], "CCN"),                                                     # acetonitrile
    mol(3, [(0, 1, 2), (1, 2, 2)], "OCO"),                                                     # CO2
    mol(5, [(0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 1)], "CFFFF"),                             # CF4
    mol(5, [(0, 1, 1), (1, 2, 1), (2, 0, 1), (2, 3, 2), (1, 4, 1)], "CCCON"),                  # cyclopropanone-ish
    mol(9, [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 0, 1), (2, 4, 1), (4, 5, 1), (5, 6, 2),
            (6, 2, 1), (6, 7, 1), (7, 8, 3)], "CCCCOCCCN"),                                    # fused rings
]


def test_ring_sizes():
    A, _, _ = MOLS[0]
    R = L.edge_ring_sizes(A)
    assert (R[A] == 6).all() and (R[~A] == 0).all()
    A, _, _ = MOLS[1]
    assert (L.edge_ring_sizes(A) == 0).all()
    A, _, _ = MOLS[5]
    R = L.edge_ring_sizes(A)
    assert R[0, 1] == 4 and R[4, 5] == 4 and R[7, 8] == 0 and R[6, 7] == 0
    s = L.structure(A)
    assert s["ring_n"][8] == 0 and s["ring_n"][0] == L._ring_class(np.array(4))


def test_true_labels_always_feasible():
    g = torch.Generator().manual_seed(0)
    structs = [L.structure(A) for A, _, _ in MOLS]
    b = L.batch(structs, [a for _, a, _ in MOLS], [o for _, _, o in MOLS])
    for _ in range(300):
        atom_s, order_s, hid_a, hid_e = L.reveal(b, g)
        atom_ok, order_ok = L.feasible(b["adj"], b["node"], atom_s, order_s)
        assert atom_ok.gather(-1, b["atom"].unsqueeze(-1)).squeeze(-1)[hid_a].all()
        assert order_ok.gather(-1, b["order"].unsqueeze(-1)).squeeze(-1)[hid_e].all()


def random_skeletons(k, seed):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < k:
        n = int(rng.integers(2, 10))
        G = nx.gnm_random_graph(n, int(rng.integers(n - 1, 2 * n)), seed=int(rng.integers(1e9)))
        A = nx.to_numpy_array(G).astype(bool)
        if nx.is_connected(G) and A.sum(1).max() <= 4:
            out.append(A)
    return out


def test_untrained_sampling_is_valid_and_complete():
    torch.manual_seed(1)
    model = L.Labeler(d=32, layers=2).eval()
    sk = random_skeletons(200, 2)
    b = L.batch([L.structure(A) for A in sk])
    at, od = L.sample(model, b, torch.Generator().manual_seed(3))
    assert at.shape == b["node"].shape and od.shape == b["adj"].shape
    assert torch.equal(od, od.transpose(1, 2))
    assert torch.equal(od > 0, b["adj"])
    for j, A in enumerate(sk):
        k = A.shape[0]
        assert (at[j, :k] < L.N_ATOM).all()
        assert L.valence_ok(A, at[j, :k].numpy(), od[j, :k, :k].numpy()), j


def test_degree_four_forces_carbon():
    model = L.Labeler(d=32, layers=2).eval()
    A, _, _ = MOLS[3]                                                    # CF4 skeleton
    b = L.batch([L.structure(A)] * 50)
    at, od = L.sample(model, b, torch.Generator().manual_seed(4))
    assert (at[:, 0] == 0).all() and (od[:, 0, 1:] == 1).all()          # C, all single bonds


def test_logits_shapes_and_symmetry():
    model = L.Labeler(d=32, layers=2)
    structs = [L.structure(A) for A, _, _ in MOLS]
    b = L.batch(structs, [a for _, a, _ in MOLS], [o for _, _, o in MOLS])
    atom_s, order_s, _, _ = L.reveal(b, torch.Generator().manual_seed(5))
    la, lb = model(b, atom_s, order_s)
    assert la.shape == (6, 9, 4) and lb.shape == (6, 9, 9, 3)
    fin = torch.isfinite(lb)
    assert torch.equal(fin, fin.transpose(1, 2))
    assert torch.allclose(torch.where(fin, lb, 0), torch.where(fin, lb, 0).transpose(1, 2))


def test_training_lowers_loss():
    """Averaged over 50 fixed reveal patterns, so a single lucky mask cannot pass it. Exact recovery
    is measured on real QM9 val molecules by train() (self_check_val.json), not on six toys."""
    torch.manual_seed(6)
    model = L.Labeler(d=64, layers=3)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    structs = [L.structure(A) for A, _, _ in MOLS]
    b = L.batch(structs, [a for _, a, _ in MOLS], [o for _, _, o in MOLS])

    def avg():
        g = torch.Generator().manual_seed(99)
        with torch.no_grad():
            return float(np.mean([float(L.loss_fn(model, b, g)[0]) for _ in range(50)]))
    first = avg()
    g = torch.Generator().manual_seed(7)
    for _ in range(400):
        loss, _ = L.loss_fn(model, b, g)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert avg() < 0.4 * first, (first, avg())
