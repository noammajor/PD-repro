# gflownet/ -- PD-GFN (ours)

The GFlowNet that builds a graph edge by edge under masks that keep its degree-filtration persistence
diagram on course to the target diagram.

| Path | What it is |
|---|---|
| `run_gfn.sh` | PD-GFN: train -> sample -> time, with our best settings per dataset |
| `run_gfn_filt.sh` | the same GFlowNet with a pluggable filtration, the forward feasibility mask, the tie fix and behaviour cloning from a Fiber MH pool |
| `run_fiber_pool.sh` | Fiber MH pool (MCMC over graphs with the target's PD and degrees), the `--bc-pool` of `run_gfn_filt.sh` |
| `config/gfn.sh`, `config/gfn_filt.sh` | per-dataset defaults of the two GFlowNet scripts |
| `topo_gfn/` | Python package: MDP, PD masks, policy, trajectory-balance training, sampling, and `time_to_k.py`, the timing harness shared with the CPU solvers in `../cpu/` |
| `topo_gfn/scripts/` | standalone analysis and plotting scripts (not called by the run scripts) |
| `filt_gfn/` | Python package: `topo_gfn` with the filtration as a plug-in (`filt_gfn/FILTRATIONS.md`); `filt_gfn/scripts/fiber_pool.py` builds the Fiber MH pool |

Environment: `pdgraph` (`../common/envs/pdgraph.yml`). On qm9, `run_gfn.sh` labels atoms and bonds
with `pd_construct.labeler` from `../pd_diffusion/`.

From the package root:

```bash
bash gflownet/run_gfn.sh --dataset comm20            # our best comm20 run
bash gflownet/run_gfn.sh --dataset comm20 --help     # every flag with its comm20 default
bash gflownet/run_gfn_filt.sh --dataset comm20 --filtration triangle
```

Outputs go to `outputs/gfn/`, `outputs/gfn_filt/` and `outputs/fiber_pool/`. See the top-level
`README.md` for every option.
