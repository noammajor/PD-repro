"""Draw a labelled GFN run (labeler.py label): per test diagram, the source molecule next to its
GFN skeletons as the labeller typed them. RDKit only (no torch), so it runs wherever the pickles do.

    python pd_construct/plot_labeled.py <gfn run dir> <test sources .npz> <train_smiles.txt> [--split test] [--tag _gt]

The .npz holds the split's source molecules in file order: a<i> (atom ids), b<i> (bond-order
matrix). Each panel's caption: its SMILES and one of
    source        the test molecule the diagram was taken from
    = source      the labelled sample IS that molecule
    in train      a QM9 training molecule
    novel         neither
    not compliant the skeleton missed the diagram (a GFN dead end)
Writes <run>/samples_<split>_labeled<tag>/target_<i>.png and overview_{1,2,3}.png (24 random targets,
source + first 5 samples each).
"""
import argparse
import pathlib
import pickle

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw

RDLogger.DisableLog("rdApp.*")
ATOMS = ["C", "N", "O", "F"]
BT = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}


def to_mol(atom, bond):
    m = Chem.RWMol()
    for a in atom:
        m.AddAtom(Chem.Atom(ATOMS[int(a)]))
    B = np.asarray(bond)
    for u, v in zip(*np.triu(B, 1).nonzero()):
        m.AddBond(int(u), int(v), BT[int(B[u, v])])
    m = m.GetMol()
    try:
        Chem.SanitizeMol(m)
        return m, Chem.MolToSmiles(m)
    except Exception:
        m.UpdatePropertyCache(strict=False)
        return m, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("sources")
    ap.add_argument("train_smiles")
    ap.add_argument("--split", default="test")
    ap.add_argument("--size", type=int, default=220)
    ap.add_argument("--tag", default="", help="labeller output suffix, e.g. _gt for labeler --arch gt")
    a = ap.parse_args()
    run = pathlib.Path(a.run)
    S = pickle.load(open(run / f"samples_{a.split}_labeled{a.tag}.pkl", "rb"))
    src = np.load(a.sources)
    train = set(pathlib.Path(a.train_smiles).read_text().split())
    out = run / f"samples_{a.split}_labeled{a.tag}"
    out.mkdir(exist_ok=True)
    counts = {"= source": 0, "in train": 0, "novel": 0, "not compliant": 0, "invalid": 0}
    rows = []
    for i, (det, ok) in enumerate(zip(S["details"], S["compliant"])):
        sm, ssmi = to_mol(src[f"a{i}"], src[f"b{i}"])
        mols, leg = [sm], [f"source  {ssmi}"]
        for r, c in zip(det, ok):
            m, smi = to_mol(r["atom"], r["bond"])
            tag = ("invalid" if smi is None else "not compliant" if not c else
                   "= source" if smi == ssmi else "in train" if smi in train else "novel")
            counts[tag] += 1
            mols.append(m)
            leg.append(f"{tag}  {smi or ''}")
        rows.append((mols, leg))
        Draw.MolsToGridImage(mols, molsPerRow=6, subImgSize=(a.size, a.size), legends=leg).save(
            out / f"target_{i:03d}.png")
    rng = np.random.default_rng(0)
    pick = sorted(rng.choice(len(rows), min(24, len(rows)), replace=False))
    for page in range(0, len(pick), 8):              # RDKit's grid fails above 50 molecules
        js = pick[page:page + 8]
        Draw.MolsToGridImage([m for j in js for m in rows[j][0][:6]], molsPerRow=6,
                             subImgSize=(a.size, a.size),
                             legends=[s for j in js for s in rows[j][1][:6]]).save(
            out / f"overview_{page // 8 + 1}.png")
    n = sum(counts.values())
    print(f"[plot] {len(rows)} targets -> {out}/ | " + " | ".join(f"{k} {v} ({v / n:.1%})" for k, v in counts.items()))


if __name__ == "__main__":
    main()
