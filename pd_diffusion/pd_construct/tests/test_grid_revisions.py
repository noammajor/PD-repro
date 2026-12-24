"""grid.py and the two training revisions (cond_pairing, balance_rev).

A run from before them and a run after them are the same CELL, so by default both still fill it;
grid.SELECT (--cond-pairing / --balance-rev) admits one revision only, which is how the cells still
missing a run of the new kind are listed. Pure Python, no torch.
"""
import json
import pathlib
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from pd_construct import grid  # noqa: E402


def _select(cond_pairing=None, balance_rev=None):
    grid.SELECT.update(cond_pairing=cond_pairing, balance_rev=balance_rev)


def test_revision_of_a_run_from_its_args():
    assert grid.run_revision({}) == (False, None)                        # before both, unbalanced
    assert grid.run_revision({"balance": 0.01}) == (False, 1)            # before both, balanced
    assert grid.run_revision({"balance": 0.01, "balance_rev": 2, "cond_pairing": True}) == (True, 2)
    assert grid.run_revision({"balance": 0.0, "balance_rev": 2, "cond_pairing": True}) == (True, None)
    assert grid.revision_label({}) == "nopair"
    assert grid.revision_label({"balance": 0.01}) == "nopair,bal1"
    assert grid.revision_label({"balance": 0.01, "balance_rev": 2, "cond_pairing": True}) == "pair,bal2"


def test_commands_name_the_earlier_revisions_only_when_selected():
    """The launcher's defaults are the new revisions, so the default commands are unchanged; the
    earlier ones are spelled out, and BALANCE_REV only where there is a balancer."""
    try:
        _select()
        for n in grid.NOISE:
            for l in grid.LOSS:
                env = grid.flags(n, l, "none", "enzymes", 16700, 0.01, 8)
                assert "COND_PAIRING" not in env and "BALANCE_REV" not in env
        _select(cond_pairing=False, balance_rev=1)
        env = grid.flags("digress", "bottleneck", "none", "enzymes", 16700, 0.01, 8)
        assert env["COND_PAIRING"] == "0" and env["BALANCE_REV"] == "1"
        env = grid.flags("digress", "none", "none", "enzymes", 16700, 0.01, 8)
        assert env["COND_PAIRING"] == "0" and "BALANCE_REV" not in env   # unbalanced: no balancer
        tr = grid.train_flags("digress", "bottleneck", "mask", "enzymes", 16700, 0.01, 8)
        assert tr["COND_PAIRING"] == "0" and tr["BALANCE_REV"] == "1"    # both decide the run directory
        _select(cond_pairing=True, balance_rev=2)
        env = grid.flags("digress", "bottleneck", "none", "enzymes", 16700, 0.01, 8)
        assert "COND_PAIRING" not in env and "BALANCE_REV" not in env
    finally:
        _select()


def _run(root, name, args, pd_mask=False):
    d = pathlib.Path(root) / name
    d.mkdir(parents=True)
    (d / "args.json").write_text(json.dumps({"dataset": "comm20", "noise": "digress", "version": "soft",
                                             "guidance": "none", **args}))
    (d / "sample_metrics_test.json").write_text(json.dumps(
        {"backtrack": 0, "n_samples_per_target": 1, "pd_mask": pd_mask, "compliance": 0.5}))


def test_old_and_new_runs_fill_the_same_cells_and_can_be_told_apart():
    with tempfile.TemporaryDirectory() as root:
        bn = {"gamma": 1.0, "balance": 0.01, "balance_mode": "grad"}
        _run(root, "pdc_comm20_soft_e100000_g0_dig", {"gamma": 0.0})
        _run(root, "pdc_comm20_soft_e100000_g0_dig_pair", {"gamma": 0.0, "cond_pairing": True, "balance_rev": 2})
        _run(root, "pdc_comm20_soft_e100000_dig_gbal", bn)
        _run(root, "pdc_comm20_soft_e100000_dig_gbal2", {**bn, "balance_rev": 2, "cond_pairing": False})
        _run(root, "pdc_comm20_soft_e100000_dig_gbal2_pair", {**bn, "balance_rev": 2, "cond_pairing": True})
        try:
            _select()                                                    # default: as before
            have = grid.existing([root], "comm20")
            assert sorted(have["digress-none-none"]) == ["pdc_comm20_soft_e100000_g0_dig",
                                                         "pdc_comm20_soft_e100000_g0_dig_pair"]
            assert len(have["digress-bottleneck-none"]) == 3
            rows, tally = grid.inventory([root], "comm20")
            shown = dict((cid, run) for cid, _status, run in rows)
            assert shown["digress-none-none"].endswith(("[nopair]", "[pair]"))   # the revision is visible
            assert shown["digress-bottleneck-none"].split("[")[1].startswith(("nopair,bal", "pair,bal"))
            assert tally["done"] == 2

            _select(cond_pairing=True)
            have = grid.existing([root], "comm20")
            assert have["digress-none-none"] == ["pdc_comm20_soft_e100000_g0_dig_pair"]
            assert have["digress-bottleneck-none"] == ["pdc_comm20_soft_e100000_dig_gbal2_pair"]

            _select(cond_pairing=False, balance_rev=1)                   # the runs made before both
            have = grid.existing([root], "comm20")
            assert have["digress-none-none"] == ["pdc_comm20_soft_e100000_g0_dig"]
            assert have["digress-bottleneck-none"] == ["pdc_comm20_soft_e100000_dig_gbal"]

            _select(balance_rev=2)                                       # unbalanced cells unaffected
            have = grid.existing([root], "comm20")
            assert len(have["digress-none-none"]) == 2
            assert sorted(have["digress-bottleneck-none"]) == ["pdc_comm20_soft_e100000_dig_gbal2",
                                                               "pdc_comm20_soft_e100000_dig_gbal2_pair"]
            _select(cond_pairing=True, balance_rev=2)
            _rows, tally = grid.inventory([root], "comm20")
            assert tally["done"] == 2 and tally["to_run"] == tally["total"] - 2
        finally:
            _select()
