# PD-compliant graph generation

Code to reproduce our comparison of generators that must produce graphs whose **degree-filtration
persistence diagram (PD) exactly matches a target diagram** taken from a test graph. It contains our
two methods, **PD-GFN** (a GFlowNet that builds the graph edge by edge under PD masks) and
**PD-Diffusion** (discrete diffusion conditioned on the target PD), the baselines (TAGG, ConStruct,
DiGress, the CP-SAT solver and Algorithm 3), one uniform evaluation and the Pareto plots. Each method
is one bash script. Its defaults are our best settings for each dataset, so running the script with
no extra flags reproduces our run, and every setting can be changed with a flag.

The code is split into five folders (see [Layout](#layout)): `gflownet/` (PD-GFN), `pd_diffusion/`
(PD-Diffusion), `baselines/` (TAGG, ConStruct, DiGress), `cpu/` (the exact CPU solvers: Algorithm 3
and CP-SAT) and `common/` (shared code). Each folder holds its run scripts and their per-dataset
defaults. Run every command from the package root.

## Contents

1. [Install](#install)
2. [Data](#data)
3. [Quick start](#quick-start)
4. [Methods](#methods)
5. [Reproducing the comparison](#reproducing-the-comparison)
6. [Option reference](#option-reference)
7. [Outputs](#outputs)
8. [Hardware notes and known limitations](#hardware-notes-and-known-limitations)
9. [Layout](#layout)
10. [Citation](#citation)
11. [License](#license)

## Install

You need Linux x86-64, an NVIDIA GPU with a CUDA 12.x driver (the CPU is enough for the smoke test),
and conda or mamba ([Miniforge](https://github.com/conda-forge/miniforge) works).

```bash
bash setup.sh             # builds the two conda environments; prefers mamba
bash setup.sh --check     # re-runs the import check of each environment
```

| Environment | Used by | Key pins |
|---|---|---|
| `pdgraph` (`common/envs/pdgraph.yml`) | PD-GFN, PD-Diffusion, CP-SAT, Algorithm 3, data preparation, evaluation, plots | python 3.10, torch 2.5.1 (CUDA 12.1 wheels), torch-geometric 2.7, pytorch-lightning 2.0.4 (the PD-Diffusion checkpoints were saved with it), ortools 9.15, gudhi 3.11, rdkit, fcd |
| `tagg` (`baselines/envs/tagg.yml`) | TAGG, ConStruct, DiGress, SBM validity | python 3.10, torch 2.5.1, pytorch-lightning 2.0.4, hydra 1.3, graph-tool (conda-forge) |

* `setup.sh` also tries to install EDeN (the NSPDK MMD for qm9). If that fails, only this one metric
  is missing.
* To keep the environments outside conda's default directory, set `REPRO_ENV_PREFIX`. Environment
  `<name>` is then created and looked up at `$REPRO_ENV_PREFIX/<name>`.
* For aarch64 (for example NVIDIA GH200), see the note at the top of `baselines/envs/tagg.yml` and
  `baselines/tagg/scripts/tagg_aarch64.yml`.

## Data

```bash
bash prepare_data.sh                         # all 7 datasets
bash prepare_data.sh --datasets comm20,tree  # some of them
```

The script downloads the raw files, checks their md5 sums and builds one shared train/val/test split
under `datasets/` (or `$REPRO_DATA`). Every method trains and tests on the same graphs.

| Dataset | Source | Test targets |
|---|---|---|
| comm20, planar, sbm | SPECTRE `.pt` files, ConStruct's seed-1234 split | 20 / 40 / 40 |
| enzymes | TU `ENZYMES.zip` (isolated nodes kept, 10 ≤ n ≤ 1000) | 117 |
| tree, lobster | ConStruct's `.pkl` files | 40 / 20 |
| qm9 | DeepChem `qm9.zip`, typed split with one target per distinct realisable PD | 354 |

It then builds the TAGG and ConStruct/DiGress data formats (`baselines/prepare_baseline_data.sh`). For
qm9, that baseline processing is slow (per-graph persistent homology), so it is deferred to the first
qm9 baseline run unless you pass `--include-qm9-processing` to `baselines/prepare_baseline_data.sh`.

## Quick start

```bash
bash smoke_test.sh                        # every method on comm20, tiny settings, minutes on a CPU
bash gflownet/run_gfn.sh --dataset comm20          # one method on one dataset, with our settings
bash gflownet/run_gfn.sh --dataset comm20 --help   # every flag with its default for this dataset
```

The smoke test checks the plumbing only (its numbers mean nothing). It writes to `outputs_smoke/` and
`results_smoke/`, which never mix with real runs. Defaults depend on the dataset, so read them with
`--dataset <name> --help`.

## Methods

| Script | Method | Code | Env | Datasets in our plots |
|---|---|---|---|---|
| `gflownet/run_gfn.sh` | **PD-GFN**: GFlowNet that builds the graph edge by edge under the PD masks (regular masks; `--lookahead N` adds a short look-ahead) | `gflownet/topo_gfn` | pdgraph | all 7 |
| `gflownet/run_gfn_filt.sh` | **PD-GFN, pluggable filtrations**: the same GFlowNet with the filtration chosen per run (`degree`, `superlevel_degree`, `triangle`, `clique_complex`, `clustering`, `avg_neighbor_degree`), plus the forward feasibility mask, a tie fix, behaviour cloning from a Fiber MH pool and a pair MLP | `gflownet/filt_gfn` | pdgraph | comm20 (all six filtrations), enzymes (degree + forward mask) |
| `gflownet/run_fiber_pool.sh` | **Fiber MH pool**: MCMC over graphs with the target's PD and degrees, used as the `--bc-pool` of `run_gfn_filt.sh` | `gflownet/filt_gfn` | pdgraph | comm20, enzymes |
| `pd_diffusion/run_pdc.sh --noise switch\|construct\|digress\|degswap` | **PD-Diffusion**: discrete diffusion conditioned on the target PD, with edge-switching, absorbing (ConStruct), marginal (DiGress) or degree-swap noise | `pd_diffusion/pd_construct` (+ `pd_diffusion/ConStruct-main`) | pdgraph | switch: comm20 enzymes planar sbm qm9; construct / digress noise: comm20 enzymes qm9 |
| `pd_diffusion/run_pdc_grid.sh` | **PD-Diffusion grid**: noise × compliance loss × guidance | `pd_diffusion/pd_construct` | pdgraph | comm20, enzymes, qm9 |
| `baselines/run_tagg.sh` | **TAGG**, PD-conditional arm | `baselines/tagg` | tagg | comm20 enzymes planar sbm tree lobster |
| `baselines/run_construct.sh --variant plain\|tagg` | **ConStruct**, unconditional baseline (`tagg` = with TAGG's module) | `baselines/construct_digress` | tagg | comm20 enzymes planar sbm |
| `baselines/run_digress.sh --variant plain\|tagg` | **DiGress**, unconditional baseline (`tagg` = with TAGG's module) | `baselines/construct_digress` | tagg | comm20 enzymes planar sbm |
| `cpu/run_cpsat.sh` | **CP-SAT** exact solver (CPU) | `cpu/solvers` | pdgraph | comm20 enzymes planar sbm |
| `cpu/run_algo3.sh` | **Algorithm 3** exact construction (CPU) | `cpu/solvers` | pdgraph | comm20 enzymes planar sbm |

The per-dataset defaults live in `<folder>/config/<method>.sh` (for example
`gflownet/config/gfn.sh`), one bash `case` per dataset, with a comment on where each value comes
from. A (dataset, method) pair we never ran gets a copy of the closest recipe and is marked
**untested default**, both in the config and in `--help`.

## Reproducing the comparison

```bash
bash run_all.sh                     # every method on every dataset in our plots (GPU; takes days)
bash evaluate.sh                    # the same metrics for every run -> results/metrics.csv
bash plots.sh                       # Pareto plots -> results/plots/
```

`run_all.sh` runs each dataset with exactly the methods in our plots (table above), using each
script's defaults. It does not run `run_gfn_filt.sh`, `run_fiber_pool.sh` or `run_pdc_grid.sh`;
run those directly. A failing run is reported and the rest continue. Use `--datasets`, `--methods`,
`--all-pairs` (also the untested pairs) and `--dry-run` to change what it runs.

**Evaluation.** `evaluate.sh` finds every run directory with a `SAMPLES` pointer file and writes one
row per run (method × dataset). The definitions are in the docstring of `common/eval/metrics.py`. At
most 10 samples per target are evaluated.

| Metric | What it measures |
|---|---|
| PD compliance, exact degree sequence, exact edge count | fraction of *all* samples (a dead end counts as a failure) |
| V.U.N. | valid, unique and novel; dataset validity = planar + connected (planar), SBM fit via graph_tool (sbm) |
| Novelty, uniqueness | |
| MMD² | degree, clustering, orbit (ORCA) and spectral, with TAGG's kernels; `mmd_*` on completed samples, `mmd_all_*` on all samples, where a PD-GFN dead end enters as its forced completion |
| Copies | identical to the source graph, isomorphic to a training graph |
| Distinct graphs | per target |
| Molecule metrics (qm9) | validity, relaxed validity, uniqueness, novelty, FCD, NSPDK |
| Generation time | per sample and per compliant graph |

SBM validity needs graph_tool, which is only in the `tagg` environment. `evaluate.sh` runs that one
check there and everything else in `pdgraph`. Without the `tagg` environment, SBM validity is left
empty and a message says so.

**Plots.** `plots.sh` draws one Pareto plot per metric: x = PD compliance, marker shape = method,
colour = dataset, top right is always better, and a ring marks the best neural method per dataset.
It writes pgfplots `.tex` files (`preview_combined.tex` compiles on its own) and PNG previews.

**Running on a Slurm cluster.** The scripts are plain bash, so wrap the one you need. Adapt the
resources and add your site's partition and account options:

```bash
sbatch --gres=gpu:1 --time=2-00:00:00 --mem=64G --wrap "bash gflownet/run_gfn.sh --dataset enzymes"
sbatch --cpus-per-task=32 --time=12:00:00 --wrap "bash cpu/run_cpsat.sh --dataset comm20"
```

Use `--stage` to split a long run, for example training in one job and sampling plus timing in the
next.

## Option reference

Every script prints its description, its flags and their current defaults with `--help`. Flags take
the form `--name value` or `--name=value`. A bare boolean flag (`--smoke`) means 1. Every flag can
also be set as an environment variable with the upper-case name (`--n-samples 20` is the same as
`N_SAMPLES=20`); the flag wins.

### Common to the method scripts

These flags work with every `<folder>/run_*.sh` except `run_pdc_grid.sh` (see its own
section). `run_fiber_pool.sh` takes only `--dataset`, `--out`, `--seed` and `--smoke` from this table.

| Flag | Default | Meaning |
|---|---|---|
| `--dataset` | required | comm20, enzymes, planar, sbm, tree, lobster or qm9 (`run_fiber_pool.sh`: comm20, enzymes) |
| `--stage` | `all` | `train`, `sample`, `time` or `all`. Re-running skips a finished training run, resumes an interrupted one from its checkpoint, and refuses to continue one trained with different settings. |
| `--out` | `outputs/<method>/<dataset>[/<variant>]` | run directory |
| `--seed` | 42 (ConStruct, DiGress, fiber pool: 0) | random seed |
| `--device` | `auto` (solvers: `cpu`) | `auto` (cuda if torch sees a GPU), `cuda` or `cpu`; the solvers are CPU only |
| `--smoke` | off | tiny settings, written under `<out>/smoke` (PD-Diffusion: `<out>_smoke`) |
| `--resume` | `auto` | `0` starts training over (PD-GFN, filtration GFN, TAGG, ConStruct, DiGress) |
| `-h`, `--help` | | print the description and every flag with its default for this dataset |

### `gflownet/run_gfn.sh` (PD-GFN)

| Flag | Meaning |
|---|---|
| `--epochs`, `--warmup`, `--bc-passes` | trajectory-balance epochs, offline TB warm-up passes, behaviour-cloning passes |
| `--rollouts`, `--real-frac`, `--explore-eps` | rollouts per target per step, share of replay from real graphs, random-move probability |
| `--lr`, `--lr-z`, `--lr-schedule`, `--lr-min-ratio` | learning rates (policy, log Z), `constant` or `cosine` schedule |
| `--num-layers`, `--num-emb`, `--rank`, `--pd-emb` | network size |
| `--beta`, `--scorer`, `--backward`, `--tb-loss` | reward and loss |
| `--lookahead N` | look-ahead mask in training and sampling (0 = off, which is what we report); `--sample-lookahead` for sampling only |
| `--n-samples`, `--sample-split`, `--sample-targets` | samples per target, split, number of targets |
| `--labeler gt\|mpnn\|none` | qm9 atom/bond labeller after sampling (default `gt` on qm9, `none` elsewhere) |
| `--time-k`, `--time-targets`, `--time-max-seconds` | timing protocol |
| `--extra-train-args "..."` | any other `topo_gfn.train` flags |

### `gflownet/run_gfn_filt.sh` (filtrations, forward mask, BC pool)

The `run_gfn.sh` training, sampling and timing flags, plus:

| Flag | Default | Meaning |
|---|---|---|
| `--filtration` | `degree` | one of the six filtrations |
| `--feasibility off\|exact` | `off` | forward feasibility mask in training and sampling (degree only) |
| `--sample-feasibility off\|exact` | the checkpoint's (enzymes: `exact`) | feasibility mask at sampling and timing only (degree only) |
| `--tie-fix 0\|1` | 0 | canonical orientation for tied merges (degree only) |
| `--bc-pool FILE` | none | `pool.pkl` from `run_fiber_pool.sh`, for behaviour cloning (degree only) |
| `--pair-mlp`, `--pair-features` | 0 | extra pair terms on the cycle logits |
| `--soft-mask` | 0 | relaxed masks with this logit penalty (degree only) |
| `--sample-ckpt` | `ckpt.pt` | checkpoint to sample |

```bash
bash gflownet/run_gfn_filt.sh --dataset comm20 --filtration superlevel_degree
bash gflownet/run_gfn_filt.sh --dataset enzymes --sample-feasibility exact
bash gflownet/run_fiber_pool.sh --dataset comm20        # then:
bash gflownet/run_gfn_filt.sh --dataset comm20 --bc-pool outputs/fiber_pool/comm20/comm20_pooled7_b5_w0_K200/pool.pkl
```

* For a filtration other than degree, the `pd_compliance` reported by `evaluate.sh` is still
  checked against the *degree* diagram. The run's own compliance (against its filtration's diagram)
  is `pd_compliant_of_completed` in the run's `sample_metrics_*.json`.
* The forward mask is slow on larger graphs: about 1 s per graph on comm20 and about 46 s on
  enzymes (GH200).
* On comm20, clique_complex and clustering complete only about 3 % of samples. Our runs with them
  hit the time limit at epochs 3060 and 1836 of 6000.

### `gflownet/run_fiber_pool.sh` (Fiber MH pool)

| Flag | Default | Meaning |
|---|---|---|
| `--scorer pooled7\|size6` | `pooled7` | descriptor scorer s(G) |
| `--beta` | 5 | inverse temperature on s(G) |
| `--w 0\|1` | 0 | exponent of the labelling count m(G) |
| `--k`, `--thin`, `--burn`, `--scramble` | 200, 200, 20000, 2000 | graphs per target, and the chain schedule |

### `pd_diffusion/run_pdc.sh` (PD-Diffusion)

| Flag | Meaning |
|---|---|
| `--noise` | `switch` (edge switching), `construct` (absorbing), `digress` (marginal), `degswap` (degree-preserving swaps; untested recipe) |
| `--loss`, `--guide` | grid shortcuts, see below |
| `--version hard\|soft`, `--gamma`, `--lambda-mask` | training loss: hard = legal-move loss; soft = gamma × bottleneck surrogate (gamma 0 = cross-entropy only) |
| `--compliance-loss pdm`, `--gamma-pdm`, `--balance`, `--balance-mode` | TAGG's PDM loss, and balancing of the compliance terms against the cross-entropy |
| `--guidance none\|tam` | TAGG's TAM denoiser |
| `--epochs`, `--batch-size`, `--n-layers`, `--lr`, `--t` | training |
| `--n-samples`, `--backtrack`, `--temperature`, `--final auto\|constructive\|free` | sampling |
| `--pd-mask 1`, `--pd-mask-hard 1` | PD-guided reverse chain; the hard version forbids distance-increasing moves |
| `--from-run DIR` | sample and time from another run's checkpoint |
| `--data-root DIR` | data root (default `$REPRO_DATA`) |
| `--stage prepare` | qm9 only: builds the typed QM9 split if it is missing |

The grid shortcuts set the underlying flags for one cell:

| `--loss` | trains with | | `--guide` | samples with |
|---|---|---|---|---|
| `none` | denoising cross-entropy only | | `none` | plain reverse diffusion |
| `bottleneck` | + soft bottleneck-distance term to the target PD | | `tam` | TAGG's attention module (a different network) |
| `legal` | + hard legal-move loss | | `mask` | the PD mask at every reverse step |
| `pdm` | + TAGG's PDM loss | | | |

```bash
bash pd_diffusion/run_pdc.sh --dataset comm20 --noise digress --loss legal --guide mask  # one cell
bash pd_diffusion/run_pdc_grid.sh --dataset comm20       # the whole 3 × 4 × 3 grid
bash pd_diffusion/run_pdc_grid.sh --dataset enzymes --noises switch,digress --losses none,legal --dry-run
```

### `pd_diffusion/run_pdc_grid.sh` (PD-Diffusion grid)

| Flag | Default | Meaning |
|---|---|---|
| `--noises` | `switch,construct,digress` | add `degswap` explicitly (it uses the switch recipe, untested) |
| `--losses` | `none,bottleneck,legal,pdm` | |
| `--guides` | `none,tam,mask` | |
| `--stage` | `all` | `train`, `sample`, `time` or `all`, to split the grid across jobs |
| `--smoke`, `--dry-run` | off | |
| `-- ...` | | everything after `--` is passed to every `run_pdc.sh` call |

The grid has its own protocol, the one behind our grid figures: the same epochs and network for
every cell of a dataset (comm20 100k epochs / 5 layers, enzymes 16.7k / 8, qm9 1k / 9 with batch
1024), one sample per test diagram, no backtracking, and compliance losses balanced against the
cross-entropy (0.01, grad mode). Each network is trained once: `--guide none` and `--guide mask`
sample the same checkpoint, and TAM trains its own. A full grid is 24 trainings and 36 sampled cells.

### `baselines/run_tagg.sh`, `run_construct.sh`, `run_digress.sh` (diffusion baselines)

| Flag | Meaning |
|---|---|
| `--variant plain\|tagg` | ConStruct and DiGress only: with or without TAGG's module (PDM loss + TAM bias); the default is the better variant per dataset |
| `--epochs`, `--batch-size`, `--n-layers`, `--diffusion-steps`, `--lr` | training |
| `--pdm-weight`, `--alpha-1` | loss weights (TAGG: `--alpha-1` is the weight of the edge cross-entropy) |
| `--cond-samples` | TAGG: samples per test graph in the PD-conditional arm |
| `--n-test-seeds`, `--val-scan-topk` | ConStruct and DiGress test protocol (defaults 5 and 3) |
| `--time-batch`, `--time-batches` | timing protocol |
| `--extra-overrides "..."` | any other hydra overrides |
| `--dry-run` | print the commands without running anything |
| `--best-run` | informational only: where the defaults come from |

### `cpu/run_cpsat.sh`, `run_algo3.sh` (exact solvers)

| Flag | Meaning |
|---|---|
| `--mode fixed\|ttk` | `fixed`: generate for the whole budget per PD; `ttk`: stop a PD at `--k` graphs or at the budget |
| `--budget`, `--k` | seconds per PD, target number of graphs per PD |
| `--workers` | CP-SAT: search workers per solve call; Algorithm 3: independent processes per PD (needs `--mode fixed`) |
| `--time-limit` | CP-SAT: seconds per solve call |
| `--save-max` | compliant graphs kept per PD |
| `--max-targets`, `--split`, `--data-root` | which diagrams |

### Other scripts

| Script | Flags |
|---|---|
| `setup.sh` | `--only pdgraph\|tagg`, `--force` (rebuild), `--check` (import check only) |
| `prepare_data.sh` | `--datasets LIST`, `--data DIR`, `--force`, `--strict` (an unexpected md5 is an error) |
| `run_all.sh` | `--datasets LIST`, `--methods LIST` (gfn pdc tagg construct digress cpsat algo3), `--smoke`, `--all-pairs`, `--dry-run` |
| `smoke_test.sh` | the `run_all.sh` flags; default `--datasets comm20` |
| `evaluate.sh` | `--only LIST`, `--force`, `--outputs DIR`, `--results DIR`, `--data DIR`, `--sbm-env NAME` |
| `plots.sh` | `--results DIR`, `--csv FILE`, `--out DIR`, `--exclude LIST` |

### Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `REPRO_DATA` | `datasets/` | data root |
| `REPRO_OUT` | `outputs/` | run outputs |
| `REPRO_RESULTS` | `results/` | metrics and plots |
| `REPRO_ENV_PREFIX` | conda's default | directory holding the `pdgraph` and `tagg` environments |
| `REPRO_OUT_SMOKE`, `REPRO_RESULTS_SMOKE` | `outputs_smoke/`, `results_smoke/` | smoke-test outputs |
| `PDC_TAGG_ROOT` | `baselines/tagg` | TAGG code used by PD-Diffusion's `tam` guidance and `pdm` loss |

## Outputs

```
outputs/
  gfn/<dataset>/                                          PD-GFN
  gfn_filt/<dataset>/<filtration>[_feas<mode>][_pool-<pool>_rf<frac>]/
  fiber_pool/<dataset>/<dataset>_<scorer>_b<beta>_w<w>_K<K>/pool.pkl
  pdc/<dataset>/<noise>[-<loss>][-<guide>]/               PD-Diffusion
  pdc_grid/<dataset>/models/<noise>-<loss>-<plain|tam>/   and   pdc_grid/<dataset>/<noise>-<loss>-<guide>/
  tagg/<dataset>/
  construct/<dataset>/<variant>/    digress/<dataset>/<variant>/
  cpsat/<dataset>/    algo3/<dataset>/
results/
  metrics.csv  metrics.json  train_vs_test.csv
  plots/       pareto_combined.tex, preview_combined.tex, png/
```

Each run directory holds:

* `run_config.txt`: every resolved setting.
* `SAMPLES`: the path of the sample file and its format, which `evaluate.sh` reads.
* `timing.json`: seconds per sample, batch size, number of samples, hardware.
* The method's own checkpoints, samples and logs.

## Hardware notes and known limitations

* **Timing.** Generation times are comparable only when every method runs on the same GPU. Our
  numbers come from one NVIDIA GH200, one method after another, with one untimed warm-up call and
  CUDA synchronisation around the timed calls. The `time` stage of every script uses this protocol.
* **Platform.** Both environment files target Linux x86-64 with CUDA. For aarch64, see the note in
  `baselines/envs/tagg.yml`. The environment files have not yet been built from scratch on a clean
  machine, so check that they resolve on your system.
* **What has been tested.**
  * End to end on a CPU at smoke settings:
    * PD-GFN on comm20, enzymes and tree, and on qm9 up to the molecule metrics (which need rdkit);
    * PD-Diffusion with switch, construct and digress noise on comm20, plus enzymes, tree, lobster
      and qm9;
    * a comm20 slice of the PD-Diffusion grid;
    * `run_gfn_filt.sh` with all six filtrations, the forward mask and a pool, and `run_fiber_pool.sh`;
    * Algorithm 3;
    * `evaluate.sh` and `plots.sh`.
  * `evaluate.sh` reproduces our reported metrics exactly on every row checked (PD-GFN,
    PD-Diffusion, TAGG, ConStruct, Algorithm 3).
  * Only dry-run so far: training, sampling and timing of TAGG, ConStruct and DiGress, and CP-SAT.
* **TAGG module in the ConStruct/DiGress baselines.** The `--variant tagg` code in
  `baselines/construct_digress` predates a fix to the gradient of the PDM loss, and our runs of that
  variant used the fixed code. Re-training it here may give different numbers. The `plain` variants are unaffected.
* **Loss balancer revision.** Two PD-Diffusion recipes (enzymes/digress, qm9/construct) were trained
  with an earlier revision of the loss balancer (see `pd_diffusion/config/pdc.sh`). Expect close but not
  bit-identical numbers for them.
* **Seeds.** The default seed is 42. Our PD-Diffusion runs used seed 0 (pass `--seed 0`). The
  ConStruct and DiGress scripts already default to seed 0, as our runs did. Our TAGG runs were
  unseeded.
* **Untested defaults.** Every (dataset, method) pair outside the methods table runs with a copied
  recipe, marked "untested default" in its config and in `--help`. This includes the solver budgets
  for tree, lobster and qm9, TAGG on qm9, ConStruct and DiGress on tree, lobster and qm9, PD-Diffusion
  on tree and lobster (and with construct / digress noise on planar and sbm), and the filtration GFN
  outside comm20 and enzymes-degree.
* **Unsupported combinations.**
  * `run_gfn_filt.sh`: the feasibility mask, the tie fix, `--bc-pool` and `--soft-mask` work with
    `--filtration degree` only, and the script refuses them otherwise.
  * `run_gfn_filt.sh`: `--bc-pool` cannot be combined with `--single-target` or `--max-nodes`.
  * `run_fiber_pool.sh` supports comm20 and enzymes only.
  * `run_algo3.sh`: `--workers > 1` needs `--mode fixed`.
  * PD-Diffusion's `tam` guidance and `pdm` loss import TAGG's code from `baselines/tagg` (or
    `$PDC_TAGG_ROOT`).

## Layout

```
README.md  CONVENTIONS.md
setup.sh  prepare_data.sh  smoke_test.sh  run_all.sh  evaluate.sh  plots.sh    top-level entry points
gflownet/        PD-GFN (ours)
  run_gfn.sh  run_gfn_filt.sh  run_fiber_pool.sh
  config/        gfn.sh, gfn_filt.sh: per-dataset defaults
  topo_gfn/      the GFlowNet (MDP, masks, policy, training, sampling, timing harness time_to_k)
  filt_gfn/      the same GFlowNet with pluggable filtrations; scripts/fiber_pool.py (Fiber MH pool)
pd_diffusion/    PD-Diffusion (ours)
  run_pdc.sh  run_pdc_grid.sh
  config/        pdc.sh
  pd_construct/  the PD-conditioned diffusion model
  ConStruct-main/  the parts of ConStruct that pd_construct imports as a library
baselines/       TAGG, ConStruct, DiGress (and their "+ TAGG" variants)
  run_tagg.sh  run_construct.sh  run_digress.sh  prepare_baseline_data.sh
  config/        tagg.sh, construct.sh, digress.sh
  envs/          tagg.yml (the tagg conda environment)
  tagg/          TAGG, with our additions
  construct_digress/  ConStruct / DiGress drivers, hydra configs and the vendored ConStruct package
cpu/             exact CPU solvers
  run_algo3.sh  run_cpsat.sh
  config/        solvers.sh
  solvers/       Algorithm 3 (algo3.py) and the CP-SAT model (cp_sat.py)
common/          shared by the folders above
  common.sh      bash helpers sourced by every script ($REPRO, run_py, flag parsing, --help)
  envs/          pdgraph.yml (the pdgraph conda environment)
  eval/          the uniform evaluation (evaluate.sh) and the Pareto plots (plots.sh)
  prep/          the shared train/val/test split (prepare_data.sh)
```

Each of the five folders has a short `README.md`. The scripts find the package root from their own
location, so they can be called from any directory, but every command in this README is written
from the package root. `run_py` (in `common/common.sh`) puts `gflownet/`, `pd_diffusion/`, `cpu/` and
`common/` on `PYTHONPATH`, so the Python packages import each other across folders: PD-Diffusion
uses `topo_gfn`, and the solvers are timed by `topo_gfn.time_to_k`.

`CONVENTIONS.md` describes the interface every `run_*.sh` follows, for adding a method.

## Citation

If you use this code, please cite our paper (placeholder until publication):

```bibtex
@inproceedings{TODO,
  title     = {TODO},
  author    = {TODO},
  booktitle = {TODO},
  year      = {TODO}
}
```

## License

License: to be decided (placeholder). Third-party code keeps its upstream license: see
`baselines/tagg/LICENSE`, `pd_diffusion/ConStruct-main/LICENSE` and
`baselines/construct_digress/baselines/ConStruct/LICENSE`.
