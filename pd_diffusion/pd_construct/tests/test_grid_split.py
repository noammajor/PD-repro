"""Checks for grid.py's split mode: train each distinct model once, sample every cell from it.

These are regression tests for a real bug. `FINAL` and `PD_MASK` reach only the launcher's
sampling command and appear nowhere in its TAG, so the `none` and `mask` cells of a
(noise, loss) pair resolved to ONE run directory and trained the identical model twice,
concurrently -- a third of every grid. Pure Python, no torch.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from pd_construct import grid  # noqa: E402

# Everything the launcher puts in its TAG, i.e. everything that decides the run directory.
# Kept here deliberately: if the launcher ever learns to tag FINAL/PD_MASK, the test below that
# asserts a pair shares a directory should start failing and be reconsidered, not silently pass.
TAGGED = {"EPOCHS", "T", "N_LAYERS", "GAMMA", "LAMBDA_MASK", "NOISE", "COMPLIANCE_LOSS",
          "BALANCE", "GUIDANCE", "LOCALITY", "PROJECTOR", "SEED", "SMOKE", "DATASET", "VERSION"}


def test_sampling_keys_are_not_tagged():
    """The premise of the whole fix: dropping these keys cannot move the run directory."""
    assert not (set(grid.SAMPLE_ONLY) & TAGGED)


def test_none_and_mask_of_a_pair_train_the_same_model():
    """The bug itself. These two cells differ only in how they decode, so their training flags
    must be identical -- which is why training them separately was pure waste."""
    for n in grid.NOISE:
        for l in grid.LOSS:
            a = grid.train_flags(n, l, "none", "enzymes", 25000, 0.01, 8)
            b = grid.train_flags(n, l, "mask", "enzymes", 25000, 0.01, 8)
            assert a == b, (n, l, a, b)
            assert grid.model_key(n, l, "none") == grid.model_key(n, l, "mask")


def test_tam_trains_its_own_model():
    """TAM changes the architecture, so it cannot share a checkpoint with the plain cells."""
    for n in grid.NOISE:
        for l in grid.LOSS:
            assert grid.train_flags(n, l, "tam", "enzymes", 25000, 0.01, 8) != \
                   grid.train_flags(n, l, "none", "enzymes", 25000, 0.01, 8)
            assert grid.model_key(n, l, "tam") != grid.model_key(n, l, "none")


def test_split_trains_24_models_for_36_cells():
    """3 noise x 4 loss x 2 architectures = 24, against 36 trainings for one job per cell."""
    keys = {grid.model_key(*c) for c in grid.cells()}
    assert len(grid.cells()) == 36 and len(keys) == 24


def test_train_flags_keep_every_training_variable():
    """Dropping too much would silently retrain a different model than the cell asked for."""
    for n in grid.NOISE:
        for l in grid.LOSS:
            full = grid.flags(n, l, "mask", "enzymes", 25000, 0.01, 8)
            tr = grid.train_flags(n, l, "mask", "enzymes", 25000, 0.01, 8)
            for k, v in full.items():
                if k not in grid.SAMPLE_ONLY:
                    assert tr[k] == v, (n, l, k)


def test_n_layers_is_opt_in():
    """0 must reproduce the comm20 grid exactly, which ran at the launcher's default of 5."""
    assert "N_LAYERS" not in grid.flags("switch", "pdm", "none", "comm20", 100000, 0.01, 0)
    assert grid.flags("switch", "pdm", "none", "enzymes", 25000, 0.01, 8)["N_LAYERS"] == "8"


def test_balance_still_skipped_for_the_none_arm():
    """Balancing is a no-op without a compliance term; the none cells must stay comparable to the
    unbalanced runs already on disk rather than retrain under a new directory name."""
    assert "BALANCE" not in grid.train_flags("switch", "none", "none", "enzymes", 25000, 0.01, 8)
    assert grid.train_flags("switch", "pdm", "none", "enzymes", 25000, 0.01, 8)["BALANCE"] == "0.01"


def test_plan_chains_only_what_exceeds_the_wall():
    """Legs must cover the estimate, and a single-leg model must not request the whole ceiling."""
    assert grid.plan("none", 23.6, 36.0)[0] == 1
    assert grid.plan("legal", 23.6, 36.0)[0] == 1
    assert grid.plan("bottleneck", 23.6, 36.0)[0] == 2
    assert grid.plan("pdm", 23.6, 36.0)[0] == 3
    for l in grid.LOSS:
        legs, h = grid.plan(l, 23.6, 36.0)
        assert legs * h >= grid.COST[l] * 23.6, l            # the chain covers the estimate
        assert h <= 36.0
    assert grid.plan("none", 23.6, 36.0)[1] < 36.0           # asks for less, schedules sooner
    assert grid.plan("legal", 0.0, 36.0) == (1, 36.0)        # ref-hours 0 disables chaining


def test_slurm_time_formats_days():
    assert grid.slurm_time(36) == "1-12:00:00"
    assert grid.slurm_time(15) == "15:00:00"
    assert grid.slurm_time(24) == "1-00:00:00"


def test_qm9_uses_digress_config_and_others_are_untouched():
    from pd_construct import grid
    q = grid.train_flags("switch", "legal", "none", dataset="qm9", epochs=1000)
    assert (q["BATCH_SIZE"], q["N_LAYERS"], q["EPOCHS"]) == ("1024", "9", "1000")
    c = grid.train_flags("switch", "legal", "none", dataset="comm20")
    assert "BATCH_SIZE" not in c and "N_LAYERS" not in c
