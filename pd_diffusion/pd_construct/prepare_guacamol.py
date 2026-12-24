"""GuacaMol -> data/guacamol/processed/{train,val,test}.pt, typed as DiGress models it.

Nodes are heavy atoms with an element (12 of them, ConStruct's decoder), edges are bonds with a
class (single / double / triple / aromatic).  GuacaMol SMILES carry no explicit hydrogens, so the
graph is already the heavy-atom graph.  No formal charges are modelled, as in DiGress's GuacaMol;
the rebuild below restores them the way its decoder does.

Molecules are KEKULIZED, as gdb9 already is in prepare_qm9, so the aromatic class never occurs and
its marginal is 0 -- the same 5-class E tensor DiGress's GuacaMol has, with one class unused.  This
is the one place this script departs from DiGress's GuacaMol loader, which keeps BT.AROMATIC as its
own class, and it is deliberate: a graph labelled with aromatic bonds cannot be decoded back when
the aromatic ring needs an explicit hydrogen (`[nH]`), so RDKit fails to kekulize it and the
molecule is thrown away by the filter below.  Kekulizing first keeps those molecules, costs the
structure-only GFN nothing, and lets the label decoder recover aromaticity by perception.

The split is GuacaMol's own: the three published SMILES files, unshuffled, md5-checked against the
hashes in DiGress's guacamol_dataset.py.  Molecules with no bond are dropped (ConStruct does too).

--filter (default ON, the `filter: True` of ConStruct's guacamol.yaml, whose processed files carry
the `_f` suffix): keep a molecule only if the graph round-trips -- rebuilt with RDKit from the atom
and bond classes alone, sanitized (with DiGress's partial-charge correction), and a SINGLE fragment.
This is what makes the training set exactly the molecules a label decoder can reproduce.  The
structure-only GFN does not need it, so --no-filter keeps everything; the run prints both counts.

File format: the (data, slices) pair data.load_split reads (x one row per node, edge_index both
directions), plus `atom` (one per node) and `edge_attr` (bond class, one per directed edge, aligned
with edge_index).  load_split's structure path ignores the extra keys, so a typed file also loads
as a plain graph, and `{split}.pt` takes precedence over ConStruct's `{split}_f.pt`.

--test-distinct-pd: the GFN conditions on the diagram only, so molecules sharing a degree diagram
are the same target.  With the flag, test.pt keeps the first molecule (file order) of each distinct
test diagram and the whole published test set is written to test_full.pt.

    python -m pd_construct.prepare_guacamol --raw ../data/guacamol/guacamol_pyg/raw \\
           --out ../data/guacamol/processed --test-distinct-pd --workers 16
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

import numpy as np
import torch

ATOMS = ("C", "N", "O", "F", "B", "Br", "Cl", "I", "P", "S", "Se", "Si")   # ConStruct's decoder
# Bond classes as DiGress's GuacaMol has them: single, double, triple, aromatic (stored as the
# class itself, 4 = aromatic; 0 is "no bond").  We kekulize (see the module docstring), so the
# aromatic class never occurs and its marginal is 0 -- as in our QM9 file.
ORDERS = (1, 2, 3, 4)
# DiGress's Guacamolinfos (datasets/guacamol_dataset.py), read by its ExtraMolecularFeatures
DIGRESS_MOL_INFO = {
    "valencies": [4, 3, 2, 1, 3, 1, 1, 1, 3, 2, 2, 4],
    "atom_weights": [12, 14, 16, 19, 10.81, 79.9, 35.45, 126.9, 30.97, 30.07, 78.97, 28.09],
    "max_weight": 1000, "remove_h": True,
}
# md5 of the published SMILES files (DiGress guacamol_dataset.py TRAIN/VALID/TEST_HASH)
HASHES = {"train": "05ad85d871958a05c02ab51a4fde8530",
          "valid": "e53db4bff7dc4784123ae6df72e3b1f0",
          "test": "677b757ccec4809febd83850b43e1616"}
SPLIT_FILE = {"train": "train", "val": "valid", "test": "test"}   # our split name -> their file


def check_hashes(raw: pathlib.Path) -> None:
    for name, want in HASHES.items():
        p = raw / f"guacamol_v1_{name}.smiles"
        got = hashlib.md5(p.read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"{p}: md5 {got}, expected {want}")


# ---------------------------------------------------------------------------
# SMILES -> heavy-atom graph
# ---------------------------------------------------------------------------

def _bond_classes():
    from rdkit.Chem.rdchem import BondType as BT
    return {BT.SINGLE: 1, BT.DOUBLE: 2, BT.TRIPLE: 3, BT.AROMATIC: 4}


def heavy_graph(smiles: str):
    """(atom ids, edge_index both directions, bond class per directed edge), or None.

    None when RDKit rejects the SMILES, it cannot be kekulized, an element is outside ATOMS, or
    the molecule has no bond.
    """
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumBonds() == 0:
        return None
    try:
        Chem.Kekulize(mol, clearAromaticFlags=True)
    except Exception:
        return None
    try:
        atom = np.array([ATOMS.index(a.GetSymbol()) for a in mol.GetAtoms()], dtype=np.int64)
    except ValueError:
        return None                                   # element outside ConStruct's decoder
    cls = _bond_classes()
    e = []
    for b in mol.GetBonds():
        c = cls.get(b.GetBondType())
        if c is None:
            return None                               # dative / unspecified: not in DiGress's E
        e.append((b.GetBeginAtomIdx(), b.GetEndAtomIdx(), c))
    e = np.asarray(e, dtype=np.int64)
    ei = np.concatenate([e[:, :2].T, e[:, 1::-1].T], axis=1)
    return atom, ei, np.concatenate([e[:, 2], e[:, 2]])


def rebuild(atom, ei, ea):
    """DiGress's build_molecule_with_partial_charges: the graph decoded back to a molecule.

    Atoms and bonds are added from the class ids alone -- the only information a generated graph
    carries -- then the molecule is sanitized; where an atom exceeds its valence RDKit reports the
    offending index, and the decoder puts the surplus on it as a formal charge (that is how DiGress
    recovers N+ / O- from an uncharged graph).  Returns the molecule, or None if it stays invalid.
    """
    from rdkit import Chem
    inv = {v: k for k, v in _bond_classes().items()}
    m = Chem.RWMol()
    for a in atom:
        m.AddAtom(Chem.Atom(ATOMS[int(a)]))
    seen = set()
    for (u, v), c in zip(ei.T, ea):
        u, v = int(u), int(v)
        if (v, u) in seen:
            continue
        seen.add((u, v))
        m.AddBond(u, v, inv[int(c)])
    mol = m.GetMol()
    for _ in range(10):                               # one charge fix per offending atom
        try:
            Chem.SanitizeMol(mol)
            return mol
        except Chem.rdchem.AtomValenceException as err:
            info = err.cause.GetAtomIdx() if hasattr(err, "cause") else None
            if info is None:
                return None
            a = mol.GetAtomWithIdx(info)
            allowed = DIGRESS_MOL_INFO["valencies"][ATOMS.index(a.GetSymbol())]
            surplus = a.GetExplicitValence() - allowed
            if surplus <= 0:
                return None
            a.SetFormalCharge(surplus)
        except Exception:
            return None
    return None


def keeps(g) -> bool:
    """ConStruct's filter: the graph rebuilds into one sanitizable, connected molecule."""
    from rdkit import Chem
    mol = rebuild(*g)
    if mol is None or Chem.MolToSmiles(mol) is None:
        return False
    try:
        return len(Chem.rdmolops.GetMolFrags(mol, asMols=True, sanitizeFrags=True)) == 1
    except Exception:
        return False


def _one(args):
    """Worker: SMILES -> graph, with the filter verdict.  Returns None when unusable."""
    smiles, do_filter = args
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    g = heavy_graph(smiles)
    if g is None:
        return None
    if do_filter and not keeps(g):
        return "filtered"
    return g


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def collate(graphs):
    """(data, slices) with load_split's keys plus atom / edge_attr."""
    ns = [len(g[0]) for g in graphs]
    xs = np.concatenate([[0], np.cumsum(ns)])
    es = np.concatenate([[0], np.cumsum([g[1].shape[1] for g in graphs])])
    data = {"x": torch.ones(int(xs[-1]), 1),
            "atom": torch.from_numpy(np.concatenate([g[0] for g in graphs])),
            "edge_index": torch.from_numpy(np.concatenate([g[1] for g in graphs], axis=1)),
            "edge_attr": torch.from_numpy(np.concatenate([g[2] for g in graphs]))}
    slices = {"x": torch.from_numpy(xs), "atom": torch.from_numpy(xs),
              "edge_index": torch.from_numpy(es), "edge_attr": torch.from_numpy(es)}
    return data, slices


def pd_key(g):
    """The degree-filtration diagram of a graph, hashable (pd_utils, as the grid computes it)."""
    from . import pd_utils
    n = len(g[0])
    A = np.zeros((n, n), dtype=bool)
    A[g[1][0], g[1][1]] = True
    pd0, pd1 = pd_utils.degree_pd(A)
    return tuple(sorted(map(tuple, pd0))), tuple(sorted(map(tuple, pd1)))


def read_split(path, do_filter, workers, chunk=2000):
    smiles = [s.strip() for s in open(path) if s.strip()]
    todo = ((s, do_filter) for s in smiles)
    if workers > 1:
        import multiprocessing as mp
        with mp.Pool(workers) as pool:
            out = list(pool.imap(_one, todo, chunksize=chunk))
    else:
        out = [_one(t) for t in todo]
    graphs = [g for g in out if g is not None and g != "filtered"]
    return graphs, len(smiles), sum(1 for g in out if g == "filtered"), sum(1 for g in out if g is None)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/guacamol/guacamol_pyg/raw")
    ap.add_argument("--out", default="data/guacamol/processed")
    ap.add_argument("--filter", dest="filter", action="store_true", default=True,
                    help="ConStruct's filter: keep only graphs that rebuild into one molecule (default)")
    ap.add_argument("--no-filter", dest="filter", action="store_false")
    ap.add_argument("--test-distinct-pd", action="store_true",
                    help="test.pt = one molecule per distinct test diagram; full set in test_full.pt")
    ap.add_argument("--max-nodes", type=int, default=None, help="drop molecules with more atoms")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--skip-hash-check", action="store_true")
    a = ap.parse_args(argv)
    raw, out = pathlib.Path(a.raw), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not a.skip_hash_check:
        check_hashes(raw)

    graphs = {}
    for split, stem in SPLIT_FILE.items():
        gs, total, filtered, bad = read_split(raw / f"guacamol_v1_{stem}.smiles", a.filter,
                                              a.workers)
        if a.max_nodes:
            before = len(gs)
            gs = [g for g in gs if len(g[0]) <= a.max_nodes]
            print(f"{split}: --max-nodes {a.max_nodes} dropped {before - len(gs)}", flush=True)
        graphs[split] = gs
        print(f"{split}: {total} SMILES -> {len(gs)} kept "
              f"({bad} unparseable / bond-less, {filtered} failed the rebuild filter)", flush=True)

    if a.test_distinct_pd:
        torch.save(collate(graphs["test"]), out / "test_full.pt")
        seen, rep = set(), []
        for g in graphs["test"]:
            k = pd_key(g)
            if k not in seen:
                seen.add(k)
                rep.append(g)
        print(f"test: {len(graphs['test'])} molecules -> {len(rep)} distinct diagrams "
              f"(full set kept in {out / 'test_full.pt'})", flush=True)
        graphs["test"] = rep

    for s, gs in graphs.items():
        torch.save(collate(gs), out / f"{s}.pt")
        ns = np.array([len(g[0]) for g in gs])
        ms = np.array([g[1].shape[1] // 2 for g in gs])
        print(f"{s}: {len(gs)} graphs, n {ns.min()}-{ns.max()} (mean {ns.mean():.2f}), "
              f"|E| {ms.min()}-{ms.max()} (mean {ms.mean():.2f}) -> {out / s}.pt", flush=True)

    (out / "types.json").write_text(json.dumps({"atoms": list(ATOMS), "charges": None,
                                                "orders": list(ORDERS), **DIGRESS_MOL_INFO}) + "\n")
    tr = graphs["train"]
    at = np.bincount(np.concatenate([g[0] for g in tr]), minlength=len(ATOMS))
    bo = np.bincount(np.concatenate([g[2] for g in tr]) - 1, minlength=len(ORDERS))
    deg = np.concatenate([np.bincount(g[1][0], minlength=len(g[0])) for g in tr])
    print("train atoms", dict(zip(ATOMS, at.tolist())),
          "| bond classes", dict(zip(ORDERS, (bo // 2).tolist())))
    print(f"train degrees: max {deg.max()}, mean {deg.mean():.2f} "
          f"(= number of filtration stages the GFN walks)")


if __name__ == "__main__":
    main()
