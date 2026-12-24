"""QM9 -> <data>/qm9/processed/{train,val,test}.pt, typed as DiGress models it.

(Same builder as pd_construct/prepare_qm9.py; the diagram comes from eval.pdutils, the same
function as pd_construct.pd_utils. Run through prep.prepare_datasets, which downloads the raw files.)

Nodes are heavy atoms with an element (C N O F), edges are bonds with an order (1 2 3). gdb9.sdf
is kekulized, so there are no aromatic bonds to model. Hydrogens are removed (DiGress's QM9 without
H). Like DiGress, no formal charges are modelled: a charged atom (2.6 % of training molecules,
mostly N+ / O-) is stored uncharged, and the evaluation restores charges the way DiGress does
(mol_metrics: relaxed validity). --charges keeps them as a node label instead (ConStruct's
encoding, charges -1 0 +1), for a dataset where that is wanted.

The split is ConStruct's and DiGress's exactly: gdb9.sdf.csv shuffled with pandas random_state=42,
first 100 000 rows train, last 10 % test, the rest val; the 3054 uncharacterized molecules skipped;
molecules left with no heavy-atom bond dropped.

File format: the (data, slices) pair data.load_split reads (x one row per node, edge_index both
directions), plus `atom` (one per node), `edge_attr` (bond order, one per directed edge, aligned
with edge_index) and, with --charges only, `charge` (one per node). load_split's structure path ignores the extra keys, so a typed file
also loads as a plain graph.

--test-distinct-pd: the grid conditions on the diagram only, and QM9's 13 054 test molecules share
393 diagrams, so sampling every molecule repeats each diagram ~33 times. With the flag, test.pt
keeps the first molecule (file order) for each distinct test diagram and the whole published test
set is written to test_full.pt. 39 of the 393 diagrams have a vertex of degree 5 -- they come only
from gdb9's pentavalent artefacts, which RDKit rejects -- and are dropped, leaving 354 targets.

No RDKit: a V2000 SDF is fixed-width text, and ConStruct reads it with sanitize=False, so reading
the atom, bond and M CHG blocks directly reproduces the same graphs.

    python -m prep.prepare_qm9 --raw <data>/qm9/raw --out <data>/qm9/processed --test-distinct-pd
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np
import pandas as pd
import torch

ATOMS = ("C", "N", "O", "F")              # ConStruct's QM9 atom decoder without H
CHARGES = (-1, 0, 1)                      # ConStruct's charges_dic {-1: 0, 0: 1, 1: 2}
# Bond classes as DiGress's QM9 has them: single, double, triple, aromatic (stored as the order
# itself, 4 = aromatic; 0 is "no bond"). gdb9.sdf is kekulized, so aromatic never occurs and its
# marginal is 0 -- exactly DiGress's QM9, whose E has these 5 classes all the same.
ORDERS = (1, 2, 3, 4)
# DiGress's QM9 dataset_infos for remove_h=True (datasets/qm9_dataset.py), read by its
# ExtraMolecularFeatures: valency and weight per element, and the weight normaliser
DIGRESS_MOL_INFO = {"valencies": [4, 3, 2, 1], "atom_weights": [12, 14, 16, 19], "max_weight": 150,
                    "remove_h": True}
MAX_VALENCE = 4                           # largest heavy-atom degree a valid C/N/O/F molecule allows


def read_sdf(path):
    """Yield (symbols, {atom: charge}, [(a, b, order)]) per molecule, 0-based, in file order."""
    block = []
    with open(path) as f:
        for line in f:
            if line.startswith("$$$$"):
                yield _parse(block)
                block = []
            else:
                block.append(line)


def _parse(lines):
    counts = lines[3]
    na, nb = int(counts[0:3]), int(counts[3:6])
    atoms = [lines[4 + i][31:34].strip() for i in range(na)]
    bonds = [(int(l[0:3]) - 1, int(l[3:6]) - 1, int(l[6:9])) for l in lines[4 + na: 4 + na + nb]]
    charge = {}
    for l in lines[4 + na + nb:]:
        if l.startswith("M  CHG"):
            tok = l.split()
            for k in range(int(tok[2])):
                charge[int(tok[3 + 2 * k]) - 1] = int(tok[4 + 2 * k])
    return atoms, charge, bonds


def heavy_graph(atoms, charge, bonds):
    """(atom ids, charge ids, edge_index both directions, bond order per directed edge)."""
    keep = [i for i, a in enumerate(atoms) if a != "H"]
    new = {old: k for k, old in enumerate(keep)}
    atom = np.array([ATOMS.index(atoms[i]) for i in keep], dtype=np.int64)
    chg = np.array([CHARGES.index(charge.get(i, 0)) for i in keep], dtype=np.int64)
    e = [(new[a], new[b], o) for a, b, o in bonds if a in new and b in new]
    if not e:
        return atom, chg, np.zeros((2, 0), dtype=np.int64), np.zeros(0, dtype=np.int64)
    e = np.asarray(e, dtype=np.int64)
    assert set(e[:, 2]) <= {1, 2, 3}, f"unexpected bond order {set(e[:, 2])} (gdb9 is kekulized)"
    ei = np.concatenate([e[:, :2].T, e[:, 1::-1].T], axis=1)
    return atom, chg, ei, np.concatenate([e[:, 2], e[:, 2]])


def split_indices(csv_path):
    """ConStruct's qm9_dataset.download(): row indices of train / val / test."""
    df = pd.read_csv(csv_path)
    n = len(df)
    n_train, n_test = 100000, int(0.1 * n)
    n_val = n - (n_train + n_test)
    sh = df.sample(frac=1, random_state=42)
    tr, va, te = np.split(sh, [n_train, n_val + n_train])
    return {"train": set(tr.index), "val": set(va.index), "test": set(te.index)}


def collate(graphs, charges=False):
    """(data, slices) with load_split's keys plus atom / edge_attr (and charge with charges=True)."""
    ns = [len(g[0]) for g in graphs]
    xs = np.concatenate([[0], np.cumsum(ns)])
    es = np.concatenate([[0], np.cumsum([g[2].shape[1] for g in graphs])])
    data = {"x": torch.ones(int(xs[-1]), 1),
            "atom": torch.from_numpy(np.concatenate([g[0] for g in graphs])),
            "charge": torch.from_numpy(np.concatenate([g[1] for g in graphs])),
            "edge_index": torch.from_numpy(np.concatenate([g[2] for g in graphs], axis=1)),
            "edge_attr": torch.from_numpy(np.concatenate([g[3] for g in graphs]))}
    slices = {"x": torch.from_numpy(xs), "atom": torch.from_numpy(xs), "charge": torch.from_numpy(xs),
              "edge_index": torch.from_numpy(es), "edge_attr": torch.from_numpy(es)}
    if not charges:
        del data["charge"], slices["charge"]
    return data, slices


def pd_key(g):
    """The degree-filtration diagram of a graph, hashable (pd_utils, as the grid computes it)."""
    from eval import pdutils as pd_utils
    n = len(g[0])
    A = np.zeros((n, n), dtype=bool)
    A[g[2][0], g[2][1]] = True
    pd0, pd1 = pd_utils.degree_pd(A)
    return tuple(sorted(map(tuple, pd0))), tuple(sorted(map(tuple, pd1)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/qm9/qm9_pyg/raw")
    ap.add_argument("--out", default="data/qm9/processed")
    ap.add_argument("--test-distinct-pd", action="store_true",
                    help="test.pt = one molecule per distinct test diagram; full set in test_full.pt")
    ap.add_argument("--charges", action="store_true",
                    help="keep formal charges as a node label (ConStruct); default off, as DiGress")
    a = ap.parse_args(argv)
    raw, out = pathlib.Path(a.raw), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    idx = split_indices(raw / "gdb9.sdf.csv")
    with open(raw / "uncharacterized.txt") as f:
        skip = {int(x.split()[0]) - 1 for x in f.read().split("\n")[9:-2]}

    graphs = {s: [] for s in idx}
    dropped = 0
    for i, mol in enumerate(read_sdf(raw / "gdb9.sdf")):
        if i in skip:
            continue
        s = next((s for s, ix in idx.items() if i in ix), None)
        if s is None:
            continue
        g = heavy_graph(*mol)
        if g[2].shape[1] == 0:
            dropped += 1
            continue
        graphs[s].append(g)

    if a.test_distinct_pd:
        torch.save(collate(graphs["test"], a.charges), out / "test_full.pt")
        seen, rep, unreal = set(), [], set()
        for g in graphs["test"]:
            k = pd_key(g)
            if k in seen or k in unreal:
                continue
            # a vertex of degree > 4 has no valid element here (C 4, N 3 / N+ 4, O 2, F 1): those
            # diagrams come only from gdb9's pentavalent artefacts, which RDKit rejects, so no
            # method can realise them as a molecule. Kept in train (ConStruct's split), not targets.
            if np.bincount(g[2][0], minlength=len(g[0])).max() > MAX_VALENCE:
                unreal.add(k)
                continue
            seen.add(k)
            rep.append(g)
        print(f"test: {len(graphs['test'])} molecules -> {len(rep) + len(unreal)} distinct diagrams, "
              f"{len(unreal)} dropped as unrealisable (a vertex of degree > {MAX_VALENCE}) -> {len(rep)} "
              f"targets (full set kept in {out / 'test_full.pt'})")
        graphs["test"] = rep

    for s, gs in graphs.items():
        torch.save(collate(gs, a.charges), out / f"{s}.pt")
        ns = np.array([len(g[0]) for g in gs])
        print(f"{s}: {len(gs)} graphs, n {ns.min()}-{ns.max()} (mean {ns.mean():.2f}) -> {out / s}.pt")
    import json
    (out / "types.json").write_text(json.dumps({"atoms": list(ATOMS),
                                                "charges": list(CHARGES) if a.charges else None,
                                                "orders": list(ORDERS), **DIGRESS_MOL_INFO}) + "\n")
    for stale in ("train_smiles.txt", "train_smiles_digress.txt"):    # novelty reference: rebuilt
        (out / stale).unlink(missing_ok=True)
    tr = graphs["train"]
    at = np.bincount(np.concatenate([g[0] for g in tr]), minlength=len(ATOMS))
    ch = np.bincount(np.concatenate([g[1] for g in tr]), minlength=len(CHARGES))
    bo = np.bincount(np.concatenate([g[3] for g in tr]) - 1, minlength=len(ORDERS))
    print("train atoms", dict(zip(ATOMS, at.tolist())), "| charges", dict(zip(CHARGES, ch.tolist())),
          "| bond orders", dict(zip(ORDERS, (bo // 2).tolist())))
    print(f"skipped {len(skip)} uncharacterized, dropped {dropped} with no heavy-atom bond")


if __name__ == "__main__":
    main()
