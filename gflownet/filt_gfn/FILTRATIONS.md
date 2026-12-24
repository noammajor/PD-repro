# filt_gfn: one filtration per run

`filt_gfn` is a refactored copy of `topo_gfn` (PD-GFN). The original is untouched and stays
degree-only.

Here the filtration is a plug-in. The user picks one (`--filtration <name>`), and that filtration alone defines the run:

| What | Where it comes from |
|---|---|
| stages (which vertices exist when) | the rank of each vertex's value under the filtration |
| merge / cycle quotas per stage | that filtration's persistence diagram of the source graph |
| which moves are legal | that filtration's value-consistency rule (below) |
| what the network reads | that filtration's diagram, and node features in its values |

There is no stacking: no degree backbone plus an extra mask. `--filtration degree` is the original
MDP bit for bit (same masks, features, diagram rows; original checkpoints load).

## The rule that replaces degree capacity

The schedule numbers the vertices by ascending stage, so every slot has an intended value
(`sched.value[v]`). A plug-in gives bounds `(lb, ub)` on what each vertex's value can still become.
A move is legal only if every intended value stays inside its bounds; on a finished state the
bounds are exact, so only graphs with the target diagram finish. Sound bounds make the rule pure
pruning (no graph with the target diagram is lost); loose bounds only cost completion rate.

## Plug-ins (`filtrations/`, one file each)

| name | value of a vertex | rule | degrees fixed? |
|---|---|---|---|
| `degree` | degree | capacity (the original) | yes |
| `superlevel_degree` | -degree (hubs first) | capacity + "remaining capacity can still be filled" | yes |
| `clique_complex` | degree, on the clique complex | capacity + closed stages have the target's clique diagram + fill budget and look-ahead in the running stage | yes |
| `triangle` | triangles through the vertex | count now <= target <= what addable pairs and the remaining cycle edges can still give | no |
| `clustering` | local clustering coefficient | some reachable (degree, triangle count) gives exactly the target | no |
| `avg_neighbor_degree` | mean degree of the neighbours | some reachable (degree, neighbour-degree sum) gives exactly the target | no |

Forman curvature is an edge filtration and is not a plug-in yet (see `filtrations/forman.py`).

"Degrees fixed: no" means the target set is every graph with that filtration's diagram, whatever its
degree sequence. That is a different set from the degree-based one.

## Adding a filtration

Subclass `filtrations.base.Filtration`, implement `values(A)` (exact value of every vertex of a
finished graph) and `bounds(s)` (or override `ok(child, parent)`), register it in
`filtrations/__init__.py`, and run `python filt_gfn/tests/test_plugins.py --filtrations <name>` (from `gflownet/`).

## Running

```bash
python -m filt_gfn.train --dataset comm20 --filtration triangle --out runs_filt/my_run ...
bash gflownet/run_gfn_filt.sh --dataset comm20 --filtration triangle     # from the package root
```

`run_gfn_filt.sh` writes to `outputs/gfn_filt/<dataset>/<filtration>[...]/`.

## Multi-step feasibility mask (degree only)

`--feasibility exact` (train.py and sample.py; default `off` = the original masks) also drops
every move whose child fails a SOUND completability test (`filtrations/feasibility.py`): an
integer program over the still-open pairs (per-vertex remaining capacity, per-stage edge counts,
cycle-phase pairs inside components) plus an exhaustive, budgeted search of the current phase
when at most 2 merges or 2 cycles remain. Sound = it never removes a completable state, so the
compliant terminals and their path counts are unchanged (checked exhaustively:
`python filt_gfn/tests/test_plugins.py --filtrations degree --feasibility exact`). Saved in the
checkpoint args; sample.py `--feasibility exact` applies it to any checkpoint (no parameters).
