"""pd_construct.prepare_guacamol: SMILES -> heavy-atom graph -> .pt, and the rebuild filter.

Checks the graph is the molecule's heavy-atom graph (RDKit is the reference), that the rebuild
round-trips to the same canonical SMILES, that the filter only drops graphs that fail to decode,
and that collate() produces slices load_split can cut the dataset back into.

    python pd_construct/tests/test_prepare_guacamol.py        (or pytest).  Needs rdkit.
"""
import pathlib
import sys

import numpy as np
import pytest

PKG = pathlib.Path(__file__).resolve().parents[2]
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

pytest.importorskip("rdkit")
from rdkit import Chem, RDLogger  # noqa: E402

from pd_construct.prepare_guacamol import (ATOMS, DIGRESS_MOL_INFO, collate,  # noqa: E402
                                           heavy_graph, keeps, rebuild)

RDLogger.DisableLog("rdApp.*")

# a spread of GuacaMol-like molecules: aromatic rings, halogens, S / P, a charged species,
# a fused system and a disconnected salt (which the filter must drop)
SMILES = [
    "CCC(C)(C)Br",
    "Oc1ccc(C2CC(c3ccccc3)=NN2C(=S)Nc2ccccc2)cc1",
    "CC1(C)OCC2OC3(C4OC(C)(C)OC4CO)OC(C)(C)OC3C2O1",
    "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1",
    "c1ccc2c(c1)ccc1ccccc12",
    "CC[N+](CC)(CC)CC",
    "O=P(O)(O)OCC1OC(n2cnc3c(N)ncnc32)C(O)C1O",
    "c1ccsc1",
]
DISCONNECTED = "CCO.CCCBr"          # two fragments, both inside ATOMS: the filter must drop it


def ref_graph(smiles):
    """(sorted heavy-atom symbols, sorted bond pairs) straight from RDKit."""
    mol = Chem.MolFromSmiles(smiles)
    sym = sorted(a.GetSymbol() for a in mol.GetAtoms())
    bonds = sorted(tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds())
    return sym, bonds


def test_graph_matches_rdkit():
    for s in SMILES:
        atom, ei, ea = heavy_graph(s)
        sym, bonds = ref_graph(s)
        assert sorted(ATOMS[a] for a in atom) == sym
        got = sorted({tuple(sorted((int(u), int(v)))) for u, v in ei.T})
        assert got == bonds
        assert ei.shape[1] == 2 * len(bonds) == len(ea)          # both directions, aligned
        assert set(ea.tolist()) <= {1, 2, 3, 4}


def test_edge_index_is_symmetric_and_aligned():
    for s in SMILES:
        _, ei, ea = heavy_graph(s)
        cls = {}
        for (u, v), c in zip(ei.T, ea):
            cls.setdefault((int(min(u, v)), int(max(u, v))), []).append(int(c))
        assert all(len(v) == 2 and v[0] == v[1] for v in cls.values())


def test_rebuild_round_trips():
    """The decoder sees only atom / bond classes, yet recovers the same molecule."""
    for s in SMILES:
        g = heavy_graph(s)
        mol = rebuild(*g)
        assert mol is not None, s
        want = Chem.MolToSmiles(Chem.MolFromSmiles(s))
        assert Chem.MolToSmiles(mol) == want, (s, Chem.MolToSmiles(mol))


def test_filter_keeps_connected_drops_fragments():
    for s in SMILES:
        assert keeps(heavy_graph(s)), s
    g = heavy_graph(DISCONNECTED)
    assert g is not None and not keeps(g)                        # two fragments -> dropped


def test_unusable_smiles_return_none():
    assert heavy_graph("not_a_molecule") is None                 # RDKit rejects it
    assert heavy_graph("C") is None                              # no bond
    assert heavy_graph("[Na+].[Cl-]") is None                    # no bond
    assert heavy_graph("CC[Na]") is None                         # element outside ATOMS


def test_no_aromatic_class_after_kekulize():
    """We kekulize, so class 4 never occurs -- the aromatic marginal is 0, as in our QM9 file."""
    for s in SMILES:
        _, _, ea = heavy_graph(s)
        assert 4 not in set(ea.tolist()), s


def test_collate_slices_cut_the_dataset_back():
    gs = [heavy_graph(s) for s in SMILES]
    data, slices = collate(gs)
    assert data["x"].shape[0] == sum(len(g[0]) for g in gs)
    for i, g in enumerate(gs):
        a, b = int(slices["atom"][i]), int(slices["atom"][i + 1])
        assert np.array_equal(data["atom"][a:b].numpy(), g[0])
        a, b = int(slices["edge_index"][i]), int(slices["edge_index"][i + 1])
        assert np.array_equal(data["edge_index"][:, a:b].numpy(), g[1])
        assert np.array_equal(data["edge_attr"][a:b].numpy(), g[2])


def test_valence_table_matches_atom_order():
    assert len(DIGRESS_MOL_INFO["valencies"]) == len(ATOMS) == 12
    assert len(DIGRESS_MOL_INFO["atom_weights"]) == len(ATOMS)
    assert dict(zip(ATOMS, DIGRESS_MOL_INFO["valencies"]))["C"] == 4


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
