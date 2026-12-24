# cpu/ -- exact CPU solvers

Generators that return a graph whose degree-filtration persistence diagram equals the target
exactly, or fail. Nothing to train; they run on the CPU.

| Path | What it is |
|---|---|
| `run_algo3.sh` | Algorithm 3, the randomised constructive generator |
| `run_cpsat.sh` | the CP-SAT model of the degree-filtration diagram (OR-Tools) |
| `config/solvers.sh` | per-dataset budgets, workers and time limits of both |
| `solvers/` | Python package: `algo3.py` (+ `generation_helpers.py`, `result.py`) and `cp_sat.py` |

Both scripts run `python -m topo_gfn.time_to_k --method algo3|cpsat`: the timing harness lives in
`../gflownet/topo_gfn/time_to_k.py` because PD-GFN is timed with the same protocol, and it imports
the solvers from `solvers/`. Algorithm 3 also uses `topo_gfn.utils.persistence`. Environment:
`pdgraph` (`../common/envs/pdgraph.yml`).

From the package root:

```bash
bash cpu/run_algo3.sh --dataset comm20
bash cpu/run_cpsat.sh --dataset sbm --workers 16 --budget 600
bash cpu/run_algo3.sh --dataset comm20 --help      # every flag with its comm20 default
```

Outputs go to `outputs/algo3/` and `outputs/cpsat/`. See the top-level `README.md` for every option.
