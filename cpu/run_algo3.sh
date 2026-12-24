#!/usr/bin/env bash
# run_algo3.sh -- Algorithm 3 exact construction baseline (CPU; uniform fiber construction, Ji et al.):
# for every test diagram, run the randomised constructive generator again and again (fresh seed each);
# a run either returns a graph with exactly that degree-filtration PD or fails.
#
# Usage: bash cpu/run_algo3.sh --dataset <name> [--flag value ...]
#
# Examples:
#   bash cpu/run_algo3.sh --dataset comm20
#   bash cpu/run_algo3.sh --dataset enzymes --workers 16  # 16 independent processes per PD
#   bash cpu/run_algo3.sh --dataset comm20 --smoke        # 2 targets, 3 s each
#
# Runs python -m topo_gfn.time_to_k --method algo3 in the pdgraph env (the generator is
# cpu/solvers/algo3.py; the timing harness gflownet/topo_gfn/time_to_k.py is shared with PD-GFN).
# There is nothing to train; sample and time are the same run (the generator is timed while it
# generates).
# Outputs under --out (default outputs/algo3/<dataset>, or .../smoke):
#   time_to_k/<ds>_algo3_w<W>_t<B>_test.json          per-PD counts and times
#   time_to_k/<ds>_algo3_w<W>_t<B>_test.graphs.jsonl  the first --save-max compliant graphs per PD
#   SAMPLES, timing.json (wall-clock seconds per returned graph, failed runs included), run_config.txt
set -euo pipefail
source "$(dirname "$0")/../common/common.sh"
source "$REPRO/cpu/config/solvers.sh"
parse_flags "$@"
default SMOKE ""
if [[ -z "${DATASET:-}" ]]; then
    if [[ -n "${HELP:-}" ]]; then DATASET=comm20; HELP_NOTE="(no --dataset given: comm20 shown; use --dataset <name> --help for another dataset)"
    else die "--dataset is required (comm20|enzymes|planar|sbm|tree|lobster|qm9); -h for help"; fi
fi
[[ "$SMOKE" == 1 ]] && solver_smoke_defaults
algo3_defaults "$DATASET"
default SEED 42
default SPLIT test
default STAGE all
default MAX_TARGETS ""          # empty = every PD of the split
default DATA_ROOT "$REPRO_DATA"
if [[ "$SMOKE" == 1 ]]; then default OUT "$REPRO_OUT/algo3/$DATASET/smoke"; else default OUT "$REPRO_OUT/algo3/$DATASET"; fi
default DEVICE cpu              # accepted for symmetry with the other run_*.sh; Algorithm 3 is CPU only
VARS="DATASET MODE BUDGET WORKERS K SAVE_MAX SEED SPLIT MAX_TARGETS STAGE OUT DATA_ROOT SMOKE DEVICE"
if [[ -n "${HELP:-}" ]]; then
    # shellcheck disable=SC2086
    show_help $VARS
    echo
    echo "Notes:"
    echo "  --mode fixed: generate for the whole --budget (s) per PD; --mode ttk: stop a PD at --k graphs or --budget"
    echo "  --workers N: N independent processes per PD, each for the whole budget (needs --mode fixed)"
    exit 0
fi
case "$STAGE" in all|train|sample|time) ;; *) die "--stage must be train|sample|time|all, got '$STAGE'" ;; esac
case "$MODE" in fixed|ttk) ;; *) die "--mode must be fixed|ttk, got '$MODE'" ;; esac
[[ -f "$DATA_ROOT/$DATASET/processed/$SPLIT.pt" ]] || die "no $DATA_ROOT/$DATASET/processed/$SPLIT.pt: run  bash prepare_data.sh --datasets $DATASET"

mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
save_config "$OUT" $VARS
[[ "$WORKERS" -le 1 || "$MODE" == fixed ]] || die "--workers > 1 needs --mode fixed"
if [[ "$STAGE" == train ]]; then log "Algorithm 3 has nothing to train"; exit 0; fi

TAG="_w${WORKERS}_t${BUDGET}"
ARGS=(-m topo_gfn.time_to_k --method algo3 --dataset "$DATASET" --data-root "$DATA_ROOT" --out "$OUT"
      --split "$SPLIT" --save-graphs --save-max "$SAVE_MAX" --k "$K" --max-seconds "$BUDGET"
      --workers "$WORKERS" --seed "$SEED" --tag "$TAG")
[[ "$MODE" == fixed ]] && ARGS+=(--fixed-budget)
[[ -n "$MAX_TARGETS" ]] && ARGS+=(--max-targets "$MAX_TARGETS")
export OMP_NUM_THREADS=1
echo "+ python ${ARGS[*]}"
run_py pdgraph "${ARGS[@]}"
JS="$OUT/time_to_k/${DATASET}_algo3${TAG}_${SPLIT}.json"
[[ -f "$JS" ]] || die "time_to_k wrote no $JS"
run_py pdgraph -m eval.ttk_timing "$OUT" "$JS"
log "Algorithm 3 $DATASET done -> $OUT (SAMPLES, timing.json)"
