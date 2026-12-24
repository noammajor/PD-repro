# pd_diffusion/ -- PD-Diffusion (ours)

Discrete graph diffusion conditioned on the target persistence diagram, with edge-switching,
absorbing (ConStruct), marginal (DiGress) or degree-swap noise. It is our method but not a GFlowNet,
so it has its own folder.

| Path | What it is |
|---|---|
| `run_pdc.sh` | PD-Diffusion: train -> sample -> time for one (dataset, noise), with our best settings |
| `run_pdc_grid.sh` | the grid noise x compliance loss x guidance, one `run_pdc.sh` call per cell |
| `config/pdc.sh` | per-(dataset, noise) defaults and the grid protocol |
| `pd_construct/` | Python package: the PD-conditioned model, losses, PD projector, sampling, timing (`pd_construct/METHOD.md`) |
| `ConStruct-main/` | the parts of ConStruct that `pd_construct` imports as a library (unmodified) |

`pd_construct` also imports `topo_gfn` from `../gflownet/` (PD schedule, persistence) and, for the
`tam` guidance and the `pdm` loss only, TAGG from `../baselines/tagg/` (override with
`PDC_TAGG_ROOT`). Environment: `pdgraph` (`../common/envs/pdgraph.yml`).

From the package root:

```bash
bash pd_diffusion/run_pdc.sh --dataset comm20 --noise switch          # our best comm20 run
bash pd_diffusion/run_pdc.sh --dataset comm20 --noise switch --help   # every flag with its default
bash pd_diffusion/run_pdc_grid.sh --dataset comm20 --dry-run          # print the grid's commands
```

Outputs go to `outputs/pdc/` and `outputs/pdc_grid/`. See the top-level `README.md` for every option.
