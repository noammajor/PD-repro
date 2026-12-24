"""The PD-Diffusion grid (noise x compliance loss x guidance): cell ids, an inventory of the runs
that already fill each cell, Slurm commands for the missing ones, and the results table.

The grid is 3 x 4 x 3 = 36 cells. The legal-move loss of the hard version is its own loss arm rather
than being bundled into the hard-mask guidance cell, so that every cell differs from its neighbours
in exactly one of training loss or sampling mask.

--commands / --split print sbatch lines for a Slurm launcher script you supply (--launcher, which
reads the cell's settings from environment variables). Within this package, run_pdc_grid.sh runs
the same grid without Slurm.

    python -m pd_construct.grid --inventory                 # what exists, what is missing
    python -m pd_construct.grid --commands                  # sbatch lines for the missing cells
    python -m pd_construct.grid --table                     # the results table
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import pathlib
import sys

NOISE = {"digress": "DiGress uniform", "absorb": "absorbing (ConStruct)", "switch": "switching (ours)",
         "degswap": "degree-preserving swaps (ours)"}
# the noises the grid covers unless --noises says otherwise; degswap is opt-in so the existing
# comm20 / QM9 grid commands submit exactly what they did before it existed
ACTIVE = ["digress", "absorb", "switch"]
LOSS = {"none": "none", "pdm": "PDM (TAGG)", "bottleneck": "bottleneck (ours)", "legal": "legal-move (ours)"}
# the loss arms the grid covers unless --losses says otherwise. A dataset whose per-epoch cost makes
# the full grid unaffordable (enzymes: ~11x comm20 per epoch) is filled in stages, cheapest arm
# first; the cell ids and run directories are the same either way, so a later stage only adds rows.
ACTIVE_LOSS = list(LOSS)
GUIDE = {"none": "none", "tam": "TAM (TAGG)", "mask": "hard masks"}

# which values the code can run; every axis value is implemented (PDM needs gudhi, TAM needs
# TAGG's code under baselines/tagg)
READY = {"noise": {"switch", "absorb", "digress", "degswap"},
         "loss": {"none", "bottleneck", "legal", "pdm"},
         "guide": {"none", "mask", "tam"}}
BLOCKER = {"digress": "digress-noise", "pdm": "pdm-loss", "tam": "tam-guidance"}

# Two training-time options were added later; both are recorded in a run's args.json:
#   cond_pairing  the conditioning carries the diagram's birth-death pairing (conditioning.py).
#                 Absent = a run from before the flag = False.
#   balance_rev   revision of the loss balancer's state handling (balance.py). Absent = 1, the one
#                 whose running scale validation reset; it only matters for a balanced run.
# Neither changes which CELL a run is, so by default (None = any) old and new runs fill the same
# cells, exactly as before. --cond-pairing / --balance-rev set these to admit one revision only,
# which is how to list (and emit commands for) the cells still missing a run of the new kind.
SELECT = {"cond_pairing": None, "balance_rev": None}


def run_revision(cfg: dict):
    """(cond_pairing, balance_rev) of a run from its args.json; balance_rev is None when the run
    is not balanced (it has no balancer to have a revision)."""
    balanced = float(cfg.get("balance") or 0) > 0
    return bool(cfg.get("cond_pairing", False)), (int(cfg.get("balance_rev", 1)) if balanced else None)


def revision_label(cfg: dict) -> str:
    cp, br = run_revision(cfg)
    return ("pair" if cp else "nopair") + ("" if br is None else f",bal{br}")

HERE = pathlib.Path(__file__).resolve().parent
PKG_ROOT = HERE.parent                      # the directory `python -m pd_construct...` runs from
REPO = HERE.parent.parent                   # default --chdir of the emitted sbatch lines
LAUNCHER = HERE / "scripts" / "pd_construct.sbatch"     # user-supplied Slurm launcher (not shipped)


def cells():
    return [(n, l, g) for n in ACTIVE for l in ACTIVE_LOSS for g in GUIDE]


def cell_id(n, l, g):
    return f"{n}-{l}-{g}"


def blockers(n, l, g):
    """Axis values of this cell that are not implemented (empty when the cell can run)."""
    return sorted({BLOCKER[v] for v, axis in ((n, "noise"), (l, "loss"), (g, "guide"))
                   if v not in READY[axis]})


# Per-dataset training configuration where a reference model publishes one. QM9 is DiGress's
# configs/experiment/qm9_no_h.yaml (1000 epochs, batch 1024, 9 layers); ConStruct ships no QM9
# config. Datasets not listed keep the launcher defaults (5 layers, batch 64) and --epochs.
PRESETS = {"qm9": {"epochs": 1000, "BATCH_SIZE": "1024", "N_LAYERS": "9"}}


def flags(n, l, g, dataset="comm20", epochs=100000, balance=0.01, n_layers=0,
          balance_mode="grad"):
    """The launcher variables for one cell. Training and inference are identical across cells by
    construction: same epochs, one sample per diagram, no backtracking (the grid protocol)."""
    env = {"DATASET": dataset, "EPOCHS": str(epochs), "BACKTRACK": "0", "N_SAMPLES": "1"}
    env.update({k: v for k, v in PRESETS.get(dataset, {}).items() if k.isupper()})
    # enzymes needs 8 layers to be capacity-matched to TAGG's config for that dataset;
    # 0 keeps the launcher default of 5, as the comm20 grid used.
    if n_layers:
        env["N_LAYERS"] = str(n_layers)
    env["NOISE"] = {"switch": "switch", "absorb": "construct", "digress": "digress",
                    "degswap": "degswap"}[n]
    if l == "legal":
        env["VERSION"] = "hard"                                  # CE + lambda * legal-move
    else:
        env["VERSION"] = "soft"
        env["GAMMA"] = {"none": "0", "bottleneck": "1", "pdm": "0"}[l]
        if l == "pdm":
            env["COMPLIANCE_LOSS"] = "pdm"
    # Run every compliance term at a weight RELATIVE to CE, so this axis compares mechanisms
    # instead of scales (balance.py has the measured magnitudes: 1:1.5 for legal against 1:231 for
    # bottleneck at nominal weight 1). The `none` cells carry no compliance term, so balancing is a
    # no-op there -- leaving them alone keeps their existing run directories and their results,
    # instead of retraining nine cells to get the same objective under a new name.
    if l != "none" and balance > 0:
        env["BALANCE"] = str(balance)
        # "grad" is the mode to use. "value" equalised loss magnitudes, which left the
        # bottleneck term inert (its samples were identical to the CE-only model's) and the pdm
        # term destructive, at effective weights within 2x of each other -- see balance.py.
        env["BALANCE_MODE"] = balance_mode
    # The guidance axis is ONLY meaningful if the non-mask cells really end without masks. The
    # launcher defaults FINAL=constructive, which would give every cell the masked constructive
    # ending and silently collapse this axis, so set it explicitly on both branches.
    env["FINAL"] = "constructive" if g == "mask" else "free"
    if g == "mask":
        env["PD_MASK"] = "1"
        if n == "switch":
            # Hard clamp. "Best variant measured" dates from before pd_mask_rev 2 (sample.py), when
            # removals were mis-scored at equality. With the scoring fixed, a stand-in denoiser
            # test (noise_switch.SwitchChain.sample_zs has the numbers) puts tilt + clamp far BELOW
            # no guide and the tilt alone slightly above it; left unchanged here pending a
            # trained-model re-sample -- dropping this line makes the switch mask tilt-only.
            env["PD_MASK_HARD"] = "1"
    elif g == "tam":
        env["GUIDANCE"] = "tam"
    # The launcher's defaults are the new revisions (COND_PAIRING=1, BALANCE_REV=2), so only a
    # selection of the EARLIER ones has to be spelled out; both are in the launcher's TAG.
    if SELECT["cond_pairing"] is False:
        env["COND_PAIRING"] = "0"
    if SELECT["balance_rev"] == 1 and "BALANCE" in env:
        env["BALANCE_REV"] = "1"
    return env


# Relative per-epoch cost of the four loss arms, measured on the finished comm20 grid (100 000
# epochs, L5): none 3.9 h, legal 8.65 h, bottleneck 17.1 h, pdm 31.2 h. Normalised to legal so one
# reference measurement sizes a whole grid on another dataset.
COST = {"none": 0.45, "legal": 1.0, "bottleneck": 1.98, "pdm": 3.61}

# Launcher variables that only reach the SAMPLING command of the launcher and appear
# nowhere in its TAG, so dropping them leaves the run directory unchanged.
SAMPLE_ONLY = ("FINAL", "PD_MASK", "PD_MASK_HARD", "BACKTRACK", "N_SAMPLES")


def train_flags(n, l, g, dataset="comm20", epochs=100000, balance=0.01, n_layers=0,
                balance_mode="grad"):
    """The launcher variables that affect TRAINING only.

    This is the whole fix for the duplicated-training bug. The `none` and `mask` cells of a
    (noise, loss) pair differ ONLY in SAMPLE_ONLY keys, and those keys are not in the TAG, so both
    cells always resolved to one run directory and trained the identical model twice, concurrently.
    Dropping the keys makes the two dicts equal, so they collapse to a single training job.
    """
    env = flags(n, l, g, dataset, epochs, balance, n_layers, balance_mode)
    for k in SAMPLE_ONLY:
        env.pop(k, None)
    env["STAGE"] = "train"
    return env


def model_key(n, l, g):
    """Cells sharing this key share one checkpoint. `tam` adds the Topology-aware Attention Module,
    i.e. a different architecture, so it must train its own model; `none` and `mask` are decoding
    choices made at sampling time and share one."""
    return (n, l, "tam" if g == "tam" else "plain")


def plan(l, ref_hours, wall):
    """(chained legs, hours to request per leg) for one model of loss arm `l`.

    train.py resumes from last.ckpt, so a leg that hits the wall is continued by the next and a
    surplus leg finds the run already at max_epochs and exits in minutes -- which is what makes
    rounding up safe. A model that fits one leg asks for only what it needs plus 40 %, since a
    shorter request is scheduled sooner.
    """
    if ref_hours <= 0:
        return 1, wall
    est = COST[l] * ref_hours
    legs = max(1, math.ceil(est / wall))
    return legs, (wall if legs > 1 else min(wall, max(2.0, est * 1.4)))


def slurm_time(hours):
    h = max(1, int(round(hours)))
    return f"{h // 24}-{h % 24:02d}:00:00" if h >= 24 else f"{h:02d}:00:00"


def _runs_dirs(roots):
    out = []
    for r in roots:
        out += [p for p in glob.glob(os.path.join(r, "pdc_*"))
                if os.path.isdir(p) and "smoke" not in os.path.basename(p)]
    return out


def _matches(roots, dataset="comm20", balanced=True, balance_mode="grad"):
    """Yield (cell_id, run dirname, metrics path, metrics dict) for every sampling that fills a cell.

    One source of truth: --inventory, --commands/--split and --table all read cells from here, so
    they can never disagree about what counts as a finished cell. The noise and loss axes come from
    args.json (training), the guidance axis from the sampling record, and only a sampling that used
    the grid's own protocol is admitted.
    """
    for d in _runs_dirs(roots):
        a = pathlib.Path(d) / "args.json"
        if not a.exists():
            continue
        try:
            cfg = json.loads(a.read_text())
        except Exception:
            continue
        if (cfg.get("dataset") or "") != dataset:
            continue                      # a cell is per-dataset; the grid is one dataset at a time
        noise = {"switch": "switch", "construct": "absorb", "digress": "digress",
                 "degswap": "degswap"}.get(
            cfg.get("noise") or "switch")
        if cfg.get("version") == "hard":
            loss = "legal"
        elif (cfg.get("compliance_loss") or "") == "pdm":
            loss = "pdm"                  # must precede the gamma test: pdm runs carry gamma=0
        elif float(cfg.get("gamma") or 0) > 0:
            loss = "bottleneck"
        else:
            loss = "none"
        # gamma means a different quantity with and without balancing, so a run from the other
        # protocol is NOT this cell -- it must not fill it. `none` cells have no compliance term and
        # so are shared by both protocols.
        if (float(cfg.get("balance") or 0) > 0) != (balanced and loss != "none"):
            continue
        # And a value-balanced run is not a grad-balanced cell either -- the two equalise
        # different quantities, so one must never fill the other's cell.
        if balanced and loss != "none" and (cfg.get("balance_mode") or "value") != balance_mode:
            continue
        # SELECT: admit one revision of the conditioning / of the balancer only (None = any)
        cp, br = run_revision(cfg)
        if SELECT["cond_pairing"] is not None and cp != SELECT["cond_pairing"]:
            continue
        if SELECT["balance_rev"] is not None and br is not None and br != SELECT["balance_rev"]:
            continue
        # The guidance axis is a SAMPLING choice, so it is read from the sample_metrics file rather
        # than from the run's name -- and only from one sampled under the grid's own protocol
        # (backtrack 0, one sample per diagram). A run sampled under any other protocol is not this
        # cell's evidence, however similar its training was, so it must not fill the cell. This is
        # also what separates the none and mask cells that share one run directory.
        for m in sorted(pathlib.Path(d).glob("sample_metrics_test*.json")):
            try:
                sm = json.loads(m.read_text())
            except Exception:
                continue
            if int(sm.get("backtrack", -1)) != 0 or sm.get("n_samples_per_target") != 1:
                continue
            if (cfg.get("guidance") or "none") == "tam":
                guide = "tam"
            elif sm.get("pd_mask") is None:
                continue                  # predates the flag: do not guess, do not credit a cell
            else:
                guide = "mask" if sm["pd_mask"] else "none"
            yield cell_id(noise, loss, guide), os.path.basename(d), m, sm


def existing(roots, dataset="comm20", balanced=True, balance_mode="grad"):
    """{cell_id: [run dirname, ...]} -- which cells have a run. See _matches for the matching."""
    found = {}
    for cid, run, _m, _sm in _matches(roots, dataset, balanced, balance_mode):
        found.setdefault(cid, []).append(run)
    return found


def results(roots, dataset="comm20", balanced=True, balance_mode="grad"):
    """{cell_id: (run dirname, metrics)}, keeping the most recent sampling if a cell has several."""
    best = {}
    for cid, run, m, sm in _matches(roots, dataset, balanced, balance_mode):
        t = m.stat().st_mtime
        if cid not in best or t > best[cid][0]:
            best[cid] = (t, run, sm)
    return {c: (run, sm) for c, (_t, run, sm) in best.items()}


# Compliance is the headline number but it is inflated by returning the conditioning graph,
# which trivially realises its own diagram; iso_compliance is compliance excluding those, and is
# the number the mask comparison rests on.
TABLE_COLS = [("compliance", "compl", "{:.3f}"),
              ("iso_compliance", "iso", "{:.3f}"),
              ("copies_of_target", "copies", "{:.0f}"),
              ("same_as_source_fraction", "same_src", "{:.3f}"),
              ("completion", "complet", "{:.3f}"),
              ("unique_overall", "uniq", "{:.3f}"),
              ("compliance_clean", "cl_compl", "{:.3f}")]

# Metrics where a SMALLER number is the better result: both count the degenerate way to satisfy a
# diagram, namely handing back the conditioning graph. The sign test flips for these, so a pivot on
# them is not silently read as the opposite of what it shows.
LOWER_IS_BETTER = {"same_as_source_fraction", "copies_of_target"}


def _with_revision(roots, run):
    """'<run dirname>  [pair,bal2]': the run with what it was trained with (revision_label), so
    the inventory shows whether a cell is held by a run from before or after those options existed."""
    for r in roots:
        a = pathlib.Path(r) / run / "args.json"
        try:
            return f"{run}  [{revision_label(json.loads(a.read_text()))}]"
        except Exception:
            continue
    return run


def inventory(roots, dataset="comm20", balanced=True, balance_mode="grad"):
    have = existing(roots, dataset, balanced=balanced, balance_mode=balance_mode)
    rows, ready, blocked, done = [], 0, 0, 0
    for n, l, g in cells():
        cid = cell_id(n, l, g)
        bl = blockers(n, l, g)
        runs = have.get(cid, [])
        status = "done" if runs else ("blocked:" + ",".join(bl) if bl else "to run")
        rows.append((cid, status, _with_revision(roots, runs[0]) if runs else ""))
        done += bool(runs); ready += (not bl and not runs); blocked += bool(bl)
    return rows, dict(done=done, to_run=ready, blocked=blocked, total=len(rows))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="*", default=[str(PKG_ROOT / "runs"),
                                                  str(HERE / "results" / "runs")])
    ap.add_argument("--dataset", default="comm20")
    ap.add_argument("--epochs", type=int, default=None,
                    help="default: the dataset's PRESETS entry (qm9 1000), else 100000")
    ap.add_argument("--project", default="",
                    help="Slurm account (--account, and PROJECT for the launcher) in the emitted sbatch lines")
    ap.add_argument("--launcher", default=str(LAUNCHER), help="sbatch script (absolute by default)")
    ap.add_argument("--chdir", default=str(REPO),
                    help="working directory sbatch gives the job; the launcher's relative "
                         "--output=slurm_logs/... resolves against THIS, not against your shell's cwd")
    ap.add_argument("--balance", type=float, default=0.01, metavar="BETA",
                    help="weight balancing for the compliance losses; 0 reproduces the old "
                         "unbalanced grid (whose gamma is in different units)")
    ap.add_argument("--inventory", action="store_true")
    ap.add_argument("--commands", action="store_true")
    ap.add_argument("--balance-mode", default="grad", choices=("value", "grad"),
                    help="what --balance equalises. 'grad' (default) matches each compliance "
                         "term's gradient norm to CE's; 'value' matches magnitudes and selects the "
                         "earlier runs made that way")
    ap.add_argument("--table", action="store_true", help="the results table")
    ap.add_argument("--cond-pairing", default="any", choices=("any", "on", "off"),
                    help="admit only runs trained with (on) / without (off) the pairing blocks of "
                         "the conditioning; any (default) keeps both, as before. With 'on', "
                         "--commands / --split emit every cell that has no such run yet")
    ap.add_argument("--balance-rev", default="any", choices=("any", "1", "2"),
                    help="admit only balanced runs of this balancer revision (balance.py; 1 = the "
                         "runs whose running scale validation reset, 2 = fixed); unbalanced runs "
                         "are unaffected. any (default) keeps both")
    ap.add_argument("--metric", default="iso_compliance",
                    help="which metric the guidance pivot compares (default iso_compliance: "
                         "compliance excluding samples isomorphic to the conditioning graph)")
    ap.add_argument("--split", action="store_true",
                    help="emit a submit script that trains each distinct model ONCE and then "
                         "samples every cell from it. The default --commands mode sends one "
                         "all-in-one job per cell, which trains the none and mask cells of every "
                         "pair twice over (a third of the grid; see train_flags)")
    ap.add_argument("--ref-hours", type=float, default=0.0, metavar="H",
                    help="hours the LEGAL arm needs at --epochs on this dataset; the other arms "
                         "are sized from it via COST, and legs are chained with afterany so an "
                         "arm over the wall resumes. 0 = one unchained leg per model")
    ap.add_argument("--wall", type=float, default=36.0, metavar="H",
                    help="wall-clock limit per training leg in hours")
    ap.add_argument("--sample-wall", default="02:00:00", help="time limit for each sampling job")
    ap.add_argument("--n-layers", type=int, default=0, metavar="N",
                    help="N_LAYERS for every cell; 0 keeps the launcher default of 5")
    ap.add_argument("--noises", nargs="+", default=None, choices=list(NOISE),
                    help="noise arms to cover (default: digress absorb switch; add degswap "
                         "explicitly, e.g. --noises degswap for its 12 cells alone)")
    ap.add_argument("--losses", nargs="+", default=None, choices=list(LOSS),
                    help="loss arms to cover (default: all four; e.g. --losses none legal for the "
                         "cheap half of an expensive dataset's grid)")
    a = ap.parse_args(argv)
    if a.noises:
        ACTIVE[:] = a.noises
    if a.losses:
        ACTIVE_LOSS[:] = a.losses
    if a.epochs is None:
        a.epochs = PRESETS.get(a.dataset, {}).get("epochs", 100000)
    SELECT["cond_pairing"] = {"any": None, "on": True, "off": False}[a.cond_pairing]
    SELECT["balance_rev"] = None if a.balance_rev == "any" else int(a.balance_rev)
    if SELECT["cond_pairing"] is not None or SELECT["balance_rev"] is not None:
        # to stderr: stdout may be a submit script (--split), whose first line must stay #!/bin/sh
        print(f"# admitting only runs with cond_pairing={a.cond_pairing}, balance_rev={a.balance_rev}",
              file=sys.stderr)

    rows, tally = inventory(a.runs, a.dataset, balanced=a.balance > 0,
                            balance_mode=a.balance_mode)
    if a.inventory or not (a.commands or a.split or a.table):
        print(f"grid for {a.dataset}, {a.epochs} epochs, 1 sample per diagram, no backtracking, "
              f"{a.balance_mode + '-balanced' if a.balance > 0 else 'UNBALANCED (old units)'} "
              f"compliance weights\n")
        print(f"{'cell':34s} {'status':22s} run")
        for cid, status, run in rows:
            print(f"{cid:34s} {status:22s} {run}")
        print(f"\n{tally['total']} cells: {tally['done']} with a run, "
              f"{tally['to_run']} runnable now, {tally['blocked']} blocked on unimplemented axis values")
    if a.commands:
        print("\n# cells that can run now:")
        for (n, l, g), (cid, status, _) in zip(cells(), rows):
            if status != "to run":
                continue
            env = flags(n, l, g, a.dataset, a.epochs, a.balance, a.n_layers, a.balance_mode)
            kv = " ".join(f"{k}={v}" for k, v in env.items())
            # Absolute launcher path and an explicit --chdir: the script is found and the logs
            # land in <repo>/slurm_logs no matter which directory these lines are pasted into.
            # Every sbatch option precedes the script path, or sbatch passes it to the script.
            print(f"env PROJECT={a.project} {kv} sbatch --account={a.project} --chdir={a.chdir} "
                  f"--job-name=grid-{cid} {a.launcher}")

    if a.split:
        todo = [(n, l, g) for (n, l, g), (_cid, status, _r) in zip(cells(), rows)
                if status == "to run"]
        order, seen = [], set()
        for n, l, g in todo:
            k = model_key(n, l, g)
            if k not in seen:
                seen.add(k)
                order.append((k, (n, l, g)))
        legs_total = sum(plan(k[1], a.ref_hours, a.wall)[0] for k, _ in order)
        print("#!/bin/sh")
        print(f"# {len(order)} models trained once ({legs_total} chained legs), "
              f"{len(todo)} cells sampled from them.")
        print(f"# Trains {len(todo) - len(order)} fewer times than --commands would.")
        print("set -e")
        for k, (n, l, g) in order:
            var = "J_" + "_".join(k).replace("-", "_")
            env = train_flags(n, l, g, a.dataset, a.epochs, a.balance, a.n_layers,
                              a.balance_mode)
            kv = " ".join(f"{x}={y}" for x, y in env.items())
            legs, leg_h = plan(k[1], a.ref_hours, a.wall)
            for i in range(legs):
                # afterany, not afterok: a leg that hits the wall is a TIMEOUT, and resuming from
                # its checkpoint is exactly what the next leg is for.
                dep = f" --dependency=afterany:${var}" if i else ""
                print(f"{var}=$(env PROJECT={a.project} {kv} sbatch --parsable "
                      f"--account={a.project} --chdir={a.chdir}{dep} "
                      f"--time={slurm_time(leg_h)} --job-name=tr-{'-'.join(k)}-{i + 1} "
                      f"{a.launcher})")
        for n, l, g in todo:
            var = "J_" + "_".join(model_key(n, l, g)).replace("-", "_")
            env = flags(n, l, g, a.dataset, a.epochs, a.balance, a.n_layers, a.balance_mode)
            env["STAGE"] = "sample"
            kv = " ".join(f"{x}={y}" for x, y in env.items())
            print(f"env PROJECT={a.project} {kv} sbatch --account={a.project} "
                  f"--chdir={a.chdir} --dependency=afterok:${var} --time={a.sample_wall} "
                  f"--job-name=sm-{cell_id(n, l, g)} {a.launcher}")


    if a.table:
        res = results(a.runs, a.dataset, balanced=a.balance > 0,
                      balance_mode=a.balance_mode)
        kind = f"{a.balance_mode}-balanced" if a.balance > 0 else "UNBALANCED (old gamma units)"
        print(f"# {a.dataset}, {a.epochs} epochs, {kind} compliance weights -- "
              f"{len(res)}/{len(cells())} cells sampled under the grid protocol")
        print(f"# n is samples per cell; single cells at n=20 are noise, read the paired columns\n")
        print(f"{'cell':26s} {'n':>3s}" + "".join(f" {lbl:>8s}" for _k, lbl, _f in TABLE_COLS))
        for n, l, g in cells():
            got = res.get(cell_id(n, l, g))
            row = f"{cell_id(n, l, g):26s}"
            if not got:
                print(row + f" {'-':>3s}" + "".join(f" {'-':>8s}" for _ in TABLE_COLS))
                continue
            sm = got[1]
            row += f" {sm.get('n_samples', 0):3d}"
            for k, _lbl, fmt in TABLE_COLS:
                v = sm.get(k)
                row += f" {('-' if v is None else fmt.format(v)):>8s}"
            print(row)

        # The pivot the grid exists for: the same model decoded three ways.
        print(f"\n# {a.metric} by guidance")
        print(f"{'noise-loss':22s}" + "".join(f" {g:>8s}" for g in GUIDE) + f" {'mask-none':>11s}")
        better = worse = tied = 0
        for n in ACTIVE:
            for l in LOSS:
                v = {}
                for g in GUIDE:
                    got = res.get(cell_id(n, l, g))
                    v[g] = None if not got else got[1].get(a.metric)
                cols = "".join(
                    f" {('-' if v[g] is None else format(v[g], '.3f')):>8s}" for g in GUIDE)
                delta = ""
                if v["none"] is not None and v["mask"] is not None:
                    d = v["mask"] - v["none"]
                    delta = f"{d:+.3f}"
                    if a.metric in LOWER_IS_BETTER:
                        d = -d
                    if d > 1e-9:
                        better += 1
                    elif d < -1e-9:
                        worse += 1
                    else:
                        tied += 1
                print(f"{n + '-' + l:22s}{cols} {delta:>11s}")
        pairs = better + worse + tied
        arrow = "lower is better" if a.metric in LOWER_IS_BETTER else "higher is better"
        print(f"\n# mask vs none on {a.metric} ({arrow}): {better} better, {worse} worse, "
              f"{tied} tied, of {pairs} pairs with both cells")



if __name__ == "__main__":
    main()
