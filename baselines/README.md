# baselines/ -- TAGG, ConStruct, DiGress

The neural baselines: TAGG (PD-conditional arm) and the unconditional ConStruct and DiGress, each
also with TAGG's module (`--variant tagg`: PDM loss + TAM attention bias).

| Path | What it is |
|---|---|
| `run_tagg.sh` | TAGG: train -> PD-conditional sampling -> time |
| `run_construct.sh` | ConStruct, `--variant plain\|tagg` |
| `run_digress.sh` | DiGress, `--variant plain\|tagg` (runs `run_construct.sh` with the DiGress drivers) |
| `prepare_baseline_data.sh` | builds the baselines' data formats from the shared split (called by `prepare_data.sh`, and by the run scripts on first use) |
| `config/tagg.sh`, `config/construct.sh`, `config/digress.sh` | per-dataset defaults |
| `envs/tagg.yml` | the `tagg` conda environment (also used by `evaluate.sh` for SBM validity) |
| `tagg/` | TAGG, with our additions (`repro_*.py`) |
| `construct_digress/` | the `train_{construct,digress}[_tagg].py` drivers, their hydra `configs/`, the `topo_gen/` helpers and the vendored ConStruct package (`construct_digress/baselines/ConStruct/`) |

These scripts run in their code directory (`tagg/src` or `construct_digress`). Apart from
`../common/common.sh` and the shared split built by `prepare_data.sh`, they need nothing from the
other folders.

From the package root:

```bash
bash baselines/run_tagg.sh --dataset comm20                      # our best TAGG run on comm20
bash baselines/run_construct.sh --dataset planar --variant tagg
bash baselines/run_digress.sh --dataset sbm --dry-run            # print the python commands only
```

Outputs go to `outputs/tagg/`, `outputs/construct/` and `outputs/digress/`. See the top-level
`README.md` for every option.
