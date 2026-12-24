"""(Snapshot of pd_construct/mol_metrics.py, unchanged.)

Molecule metrics for typed datasets: DiGress's validity, relaxed validity, uniqueness and
novelty, plus the diagram-aware combinations this grid needs.

A sample is (atom ids, bond-order matrix), decoded with the dataset's types.json (written by
prepare_qm9.py). Everything below is DiGress's src/analysis/rdkit_functions.py
(BasicMolecularMetrics) and datasets/qm9_dataset.py, procedure for procedure:

    validity          build_molecule (no charges) -> mol2smiles succeeds        (compute_validity)
    relaxed validity  build_molecule_with_partial_charges -> mol2smiles         (compute_relaxed_validity)
                      i.e. an N / O / S one bond over its valence gets a +1 charge
    SMILES            of the largest fragment (GetMolFrags(asMols, sanitizeFrags))
    uniqueness        distinct SMILES / relaxed-valid samples   -- DiGress computes uniqueness and
    novelty           share of distinct SMILES not in train       novelty on the RELAXED-valid list
    train SMILES      build_molecule_with_partial_charges + mol2smiles, whole molecule
                      (compute_qm9_smiles), invalid ones skipped

A dataset prepared with --charges (ConStruct's encoding) sets the generated charges on the atoms
before both builders.

The diagram-aware numbers (validity in the strict sense, SMILES as above):
    valid_compliant          valid molecule whose skeleton realises the target diagram
    valid_compliant_novel    ... and is not a training molecule -- generation, not retrieval
    same_molecule_as_source  share of valid compliant samples that ARE the target's own molecule

RDKit is imported lazily, so the rest of the package runs without it.
"""
from __future__ import annotations

import json
import os
import pathlib
import re

import numpy as np

ATOM_VALENCY = {6: 4, 7: 3, 8: 2, 9: 1, 15: 3, 16: 2, 17: 1, 35: 1, 53: 1}    # DiGress's table
_BOND = None


def _rdkit():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    global _BOND
    if _BOND is None:
        _BOND = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE,
                 4: Chem.BondType.AROMATIC}
    return Chem


def load_types(data_root, name: str) -> dict:
    return json.loads((pathlib.Path(data_root) / name / "processed" / "types.json").read_text())


def _check_valency(mol):
    """DiGress's (GDSS's) check_valency: (ok, [atom index, valence] of the first offender)."""
    Chem = _rdkit()
    try:
        Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        return True, None
    except ValueError as e:
        e = str(e)
        return False, list(map(int, re.findall(r"\d+", e[e.find("#"):])))


def build_molecule(atom, bond, types: dict, charge=None, partial_charges=False):
    """DiGress's build_molecule, or build_molecule_with_partial_charges with partial_charges=True.
    Bonds are added in DiGress's order (row-major over the upper triangle)."""
    Chem = _rdkit()
    mol = Chem.RWMol()
    for k, a in enumerate(atom):
        at = Chem.Atom(types["atoms"][int(a)])
        if charge is not None and types.get("charges"):
            at.SetFormalCharge(int(types["charges"][int(charge[k])]))
        mol.AddAtom(at)
    B = np.asarray(bond)
    for u, v in zip(*np.triu(B, 1).nonzero()):
        mol.AddBond(int(u), int(v), _BOND[int(B[u, v])])
        if partial_charges:
            ok, av = _check_valency(mol)
            if ok or av is None or len(av) != 2:
                continue
            idx, val = av
            an = mol.GetAtomWithIdx(idx).GetAtomicNum()
            if an in (7, 8, 16) and (val - ATOM_VALENCY[an]) == 1:
                mol.GetAtomWithIdx(idx).SetFormalCharge(1)
    return mol


def mol2smiles(mol):
    """DiGress's mol2smiles: SanitizeMol, then canonical SMILES; None when sanitization fails."""
    Chem = _rdkit()
    try:
        Chem.SanitizeMol(mol)
    except ValueError:
        return None
    return Chem.MolToSmiles(mol)


def _largest_fragment_smiles(mol):
    """DiGress: the SMILES of the largest fragment of a molecule mol2smiles accepted (None on the
    valence / kekulize errors DiGress catches there)."""
    Chem = _rdkit()
    try:
        frags = Chem.rdmolops.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        largest = max(frags, default=mol, key=lambda m: m.GetNumAtoms())
        return mol2smiles(largest), len(frags)
    except (Chem.rdchem.AtomValenceException, Chem.rdchem.KekulizeException):
        return None, 0


def to_smiles(atom, charge, bond, types: dict, relaxed: bool = False):
    """(largest-fragment SMILES or None, number of fragments): DiGress's compute_validity for one
    molecule, or compute_relaxed_validity with relaxed=True."""
    mol = build_molecule(atom, bond, types, charge=charge, partial_charges=relaxed)
    if mol2smiles(mol) is None:
        return None, 0
    return _largest_fragment_smiles(mol)


def train_smiles(data_root, name: str, items, types: dict) -> set:
    """DiGress's compute_qm9_smiles over the training molecules, cached next to train.pt."""
    cache = pathlib.Path(data_root) / name / "processed" / "train_smiles_digress.txt"
    if cache.exists():
        return set(cache.read_text().split())
    out = set()
    for it in items:
        s = mol2smiles(build_molecule(it.atom, it.bond, types, charge=it.charge, partial_charges=True))
        if s is not None:
            out.add(s)
    # atomic: write a private temp file, then rename over the cache. Many sampling jobs can reach
    # this at once; a reader then sees either no cache or the whole file, never a partial one.
    try:
        tmp = cache.with_name(f"{cache.name}.{os.getpid()}.tmp")
        tmp.write_text("\n".join(sorted(out)) + "\n")
        os.replace(tmp, cache)
    except OSError:
        pass
    return out


def evaluate(details: list, items: list, compliant_masks: list, train: set, types: dict) -> tuple:
    """(metrics dict, per-sample relaxed SMILES lists). details: model.sample's per-target lists."""
    n = valid = connected = vc = vcn = same = 0
    relaxed = []
    smiles_per = []
    for it, rs, ok in zip(items, details, compliant_masks):
        src, _ = to_smiles(it.atom, it.charge, it.bond, types, relaxed=True)
        row = []
        for r, c in zip(rs, ok):
            n += 1
            strict, frags = to_smiles(r["atom"], r.get("charge"), r["bond"], types)
            rel, _ = to_smiles(r["atom"], r.get("charge"), r["bond"], types, relaxed=True)
            row.append(rel)
            if rel is not None:
                relaxed.append(rel)
            if strict is None:
                continue
            valid += 1
            connected += int(frags == 1)
            if c:
                vc += 1
                vcn += int(strict not in train)
                same += int(strict == src)
        smiles_per.append(row)
    uniq = set(relaxed)
    m = {
        "mol_validity": valid / n if n else None,
        "mol_relaxed_validity": len(relaxed) / n if n else None,
        "mol_validity_connected": connected / n if n else None,
        "mol_uniqueness": len(uniq) / len(relaxed) if relaxed else None,
        "mol_novelty": len(uniq - train) / len(uniq) if uniq else None,
        "mol_valid_compliant": vc / n if n else None,
        "mol_valid_compliant_novel": vcn / n if n else None,
        "mol_same_molecule_as_source": same / vc if vc else None,
        "mol_n_valid": valid,
        "mol_n_relaxed_valid": len(relaxed),
        "mol_n_unique": len(uniq),
    }
    return m, smiles_per
