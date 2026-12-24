# Conventions for adding a method

Every method is one `<folder>/run_<method>.sh` whose defaults are its best settings per dataset, so
that `bash setup.sh && bash prepare_data.sh && bash <folder>/run_<method>.sh --dataset comm20` gives
the same kind of numbers as our plots. These rules keep the scripts interchangeable.

* **Self-contained.** Nothing imports from outside the package. Each method lives in one folder
  (`gflownet/`, `pd_diffusion/`, `baselines/`, `cpu/`) with its run scripts, its `config/` and its
  code; code used by several folders lives in `common/`.
* **No absolute paths.** Scripts find the package root from their own location (`$REPRO`, set in
  `common/common.sh`), so the folder works wherever it is cloned.
* **bash 3.2.** `common/common.sh` and the scripts must run under bash 3.2 (the macOS system bash):
  no associative arrays, no `${var,,}`, no `mapfile`.
* **Data and outputs.** The shared split lives under `$REPRO_DATA` (default `datasets/`), run outputs
  under `$REPRO_OUT` (default `outputs/`), metrics and plots under `$REPRO_RESULTS` (default
  `results/`).

## Layout

```
README.md                    usage, methods, options, known limitations
CONVENTIONS.md               this file
setup.sh                     builds the conda environments (common/envs, baselines/envs)
prepare_data.sh              builds the shared split under $REPRO_DATA
run_all.sh                   every method on one or more datasets, then evaluate + plots
smoke_test.sh                tiny CPU run of every method (minutes), checks the plumbing
evaluate.sh                  uniform metrics for every run under outputs/ -> results/metrics.csv
plots.sh                     Pareto plots (compliance vs metric) from results/
gflownet/                    PD-GFN (ours)
  run_gfn.sh                 PD-GFN                     train -> sample -> time
  run_gfn_filt.sh            PD-GFN with a pluggable filtration
  run_fiber_pool.sh          Fiber MH pool for run_gfn_filt.sh --bc-pool
  config/gfn.sh, gfn_filt.sh per-dataset defaults (bash case statements)
  topo_gfn/, filt_gfn/       Python packages
pd_diffusion/                PD-Diffusion (ours; a diffusion model, not a GFlowNet)
  run_pdc.sh                 PD-Diffusion               --noise switch|construct|digress|degswap
  run_pdc_grid.sh            PD-Diffusion grid          noise x compliance loss x guidance
  config/pdc.sh
  pd_construct/, ConStruct-main/
baselines/                   diffusion baselines
  run_tagg.sh                TAGG (PD-conditional arm)
  run_construct.sh           ConStruct (unconditional baseline)
  run_digress.sh             DiGress (unconditional baseline)
  prepare_baseline_data.sh   the baselines' data formats, built from the shared split
  config/tagg.sh, construct.sh, digress.sh
  envs/tagg.yml              TAGG, ConStruct, DiGress (graph-tool, their torch pin)
  tagg/, construct_digress/  third-party code with our additions
cpu/                         exact CPU solvers
  run_cpsat.sh               CP-SAT exact solver
  run_algo3.sh               Algorithm 3
  config/solvers.sh
  solvers/                   Python package (algo3.py, cp_sat.py)
common/                      shared by the folders above
  common.sh                  shared bash helpers (sourced by every script)
  envs/pdgraph.yml           PD-GFN, PD-Diffusion, CP-SAT, Algorithm 3, metrics, plots
  eval/, prep/               evaluation and plots; the shared split
```

A new method gets its own folder (or joins the one it belongs to) with `run_<method>.sh`,
`config/<method>.sh`, its code and a short `README.md`, and a line in `run_all.sh`.

## Every run_*.sh

* Starts with `#!/usr/bin/env bash`, a header comment (one-line description, a `Usage:` line, two or
  three examples, then details), `set -euo pipefail` and `source "$(dirname "$0")/../common/common.sh"`.
  `--help` prints that header (`print_header` / `show_help` in `common/common.sh`).
* Flags are `--name value` (also `--name=value`); every flag can be set as an environment variable
  with the upper-case name, and the flag wins. Required: `--dataset`. Common: `--seed`, `--device`
  (`auto`: cuda if available), `--out` (`outputs/<method>/<dataset>[/<variant>]`),
  `--stage train|sample|time|all` (`all`), `--smoke` (tiny settings for `smoke_test.sh`) and
  `-h`/`--help`, which prints every flag with its default for that dataset.
* Every tuned hyperparameter is a flag whose default comes from `<folder>/config/<method>.sh` for that
  dataset (epochs, layers, hidden size, lr, batch, samples per target, backtracking, beta, ...).
  A value that was never run is marked "untested default".
* Prints the exact python command it runs and writes `<out>/run_config.txt` (all resolved flags).
* Sample output: whatever the method's code writes, plus a pointer file `<out>/SAMPLES` holding the
  path of the sample file and its format name, so that `evaluate.sh` can find it.
* Timing (`--stage time`): one untimed warm-up in-process, CUDA synchronize + `perf_counter`, then
  `<out>/timing.json` with `seconds_per_sample`, `batch`, `n_samples` and `hardware`.
* Runs Python through `run_py <env> <args...>` from `common/common.sh`, which picks the right
  environment and puts `gflownet/`, `pd_diffusion/`, `cpu/` and `common/` on `PYTHONPATH`
  (`$REPRO_PYTHONPATH`). A new folder with Python packages is added there.

## Datasets

comm20, enzymes, planar, sbm, tree, lobster, qm9: one shared split, so every method sees the same
train/val/test graphs. Data root: `$REPRO_DATA` (default `datasets/`).
