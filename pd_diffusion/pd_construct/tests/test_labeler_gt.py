"""The transformer labeller (labeler_gt.py) behaves like labeler.Labeler wherever the masks decide,
and plugs into labeler.py's training, sampling and checkpoint loading. CPU, synthetic.

What must hold:
  * masked logits have the old model's shapes, bond logits are symmetric, padding is masked;
  * sampling labels every atom and bond validly, untrained and on random skeletons (masks alone);
  * a degree-4 atom is forced to carbon with single bonds;
  * training lowers the averaged any-order loss;
  * build_model rebuilds either architecture from a checkpoint cfg, and a cfg without "arch"
    (every checkpoint written before this file existed) still gives the message-passing model.
"""
import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from pd_construct import labeler as L  # noqa: E402
from pd_construct.labeler_gt import LabelerGT  # noqa: E402
from test_labeler import MOLS, random_skeletons  # noqa: E402


def small():
    return LabelerGT(d=32, layers=2, heads=4, de=16, dy=16)


def toy_batch():
    structs = [L.structure(A) for A, _, _ in MOLS]
    return L.batch(structs, [a for _, a, _ in MOLS], [o for _, _, o in MOLS])


def test_logits_shapes_symmetry_and_padding():
    model = small().eval()
    b = toy_batch()
    atom_s, order_s, _, _ = L.reveal(b, torch.Generator().manual_seed(5))
    la, lb = model(b, atom_s, order_s)
    assert la.shape == (6, 9, 4) and lb.shape == (6, 9, 9, 3)
    fin = torch.isfinite(lb)
    assert torch.equal(fin, fin.transpose(1, 2))
    assert torch.allclose(torch.where(fin, lb, 0), torch.where(fin, lb, 0).transpose(1, 2), atol=1e-5)
    assert not torch.isfinite(la[~b["node"]]).any()                      # padded atoms: all masked
    assert not torch.isfinite(lb[~b["adj"]]).any()                       # non-bonds: all masked


def test_untrained_sampling_is_valid_and_complete():
    torch.manual_seed(1)
    model = small().eval()
    sk = random_skeletons(200, 2)
    b = L.batch([L.structure(A) for A in sk])
    at, od = L.sample(model, b, torch.Generator().manual_seed(3))
    assert torch.equal(od, od.transpose(1, 2)) and torch.equal(od > 0, b["adj"])
    for j, A in enumerate(sk):
        k = A.shape[0]
        assert (at[j, :k] < L.N_ATOM).all()
        assert L.valence_ok(A, at[j, :k].numpy(), od[j, :k, :k].numpy()), j


def test_degree_four_forces_carbon():
    model = small().eval()
    A, _, _ = MOLS[3]                                                    # CF4 skeleton
    b = L.batch([L.structure(A)] * 50)
    at, od = L.sample(model, b, torch.Generator().manual_seed(4))
    assert (at[:, 0] == 0).all() and (od[:, 0, 1:] == 1).all()


def test_training_lowers_loss():
    torch.manual_seed(6)
    model = LabelerGT(d=64, layers=3, heads=4, de=32, dy=32)
    opt = torch.optim.Adam(model.parameters(), 1e-3)
    b = toy_batch()

    def avg():
        model.eval()
        g = torch.Generator().manual_seed(99)
        with torch.no_grad():
            v = float(np.mean([float(L.loss_fn(model, b, g)[0]) for _ in range(50)]))
        model.train()
        return v
    first = avg()
    g = torch.Generator().manual_seed(7)
    for _ in range(400):
        loss, _ = L.loss_fn(model, b, g)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert avg() < 0.4 * first, (first, avg())


def test_build_model_round_trip_and_old_checkpoints():
    gt = small()
    again = L.build_model(gt.cfg)
    assert isinstance(again, LabelerGT)
    again.load_state_dict(gt.state_dict())                              # same parameter layout
    old = L.build_model({"d": 32, "layers": 2})                         # a cfg from before "arch"
    assert isinstance(old, L.Labeler)
    assert isinstance(L.build_model({"arch": "mpnn", "d": 32, "layers": 2}), L.Labeler)
