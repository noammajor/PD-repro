# common/ -- shared code

Used by the top-level scripts and by every method folder.

| Path | What it is |
|---|---|
| `common.sh` | bash helpers sourced by every script: `$REPRO` (package root), `run_py` (runs Python in a conda env with `gflownet/`, `pd_diffusion/`, `cpu/` and `common/` on `PYTHONPATH`), flag parsing, `--help` |
| `envs/pdgraph.yml` | the `pdgraph` conda environment (PD-GFN, PD-Diffusion, solvers, data, evaluation, plots) |
| `prep/` | Python package: the shared train/val/test split (`prepare_data.sh`) |
| `eval/` | Python package: the uniform metrics (`evaluate.sh`, definitions in `eval/metrics.py`), the Pareto plots (`plots.sh`) and the timing summary of the solvers (`eval/ttk_timing.py`) |

There is nothing to run here directly; use the top-level scripts, from the package root:

```bash
bash prepare_data.sh --datasets comm20    # build the shared split (common/prep)
bash evaluate.sh                          # metrics for every run -> results/metrics.csv (common/eval)
bash plots.sh                             # Pareto plots -> results/plots/
```
