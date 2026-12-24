#!/usr/bin/env bash
# run_cpsat.sh -- CP-SAT exact solver baseline (CPU): for every test diagram, solve "a graph whose
# degree-filtration PD equals this one" with OR-Tools CP-SAT, one solve call per graph (fresh seed each).
#
# Usage: bash cpu/run_cpsat.sh --dataset <name> [--flag value ...]
#
# Examples:
#   bash cpu/run_cpsat.sh --dataset comm20
#   bash cpu/run_cpsat.sh --dataset sbm --workers 16 --budget 600
#   bash cpu/run_cpsat.sh --dataset comm20 --smoke  # 2 targets, 3 s each
#
# Runs python -m topo_gfn.time_to_k --method cpsat in the pdgraph env (the CP-SAT model is
# cpu/solvers/cp_sat.py; the timing harness gflownet/topo_gfn/time_to_k.py is shared with PD-GFN).
# There is nothing to train; sample and time are the same run (the solver is timed while it
# generates).
# Outputs under --out (default outputs/cpsat/<dataset>, or .../smoke):
#   time_to_k/<ds>_cpsat_w<W>_t<B>_test.json          per-PD counts and times
#   time_to_k/<ds>_cpsat_w<W>_t<B>_test.graphs.jsonl  the compliant graphs (format ttk_jsonl)
#   SAMPLES, timing.json (seconds per returned graph, failed attempts included), run_config.txt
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
cpsat_defaults "$DATASET"
default SEED 42
default SPLIT test
default STAGE all
default MAX_TARGETS ""          # empty = every PD of the split
default DATA_ROOT "$REPRO_DATA"
if [[ "$SMOKE" == 1 ]]; then default OUT "$REPRO_OUT/cpsat/$DATASET/smoke"; else default OUT "$REPRO_OUT/cpsat/$DATASET"; fi
default DEVICE cpu              # accepted for symmetry with the other run_*.sh; CP-SAT is CPU only
VARS="DATASET MODE BUDGET TIME_LIMIT WORKERS K SAVE_MAX SEED SPLIT MAX_TARGETS STAGE OUT DATA_ROOT SMOKE DEVICE"
if [[ -n "${HELP:-}" ]]; then
    # shellcheck disable=SC2086
    show_help $VARS
    echo
    echo "Notes:"
    echo "  --mode fixed: generate for the whole --budget (s) per PD; --mode ttk: stop a PD at --k graphs or --budget"
    echo "  --workers: CP-SAT search workers per solve call; --time-limit: seconds per solve call"
    exit 0
fi
case "$STAGE" in all|train|sample|time) ;; *) die "--stage must be train|sample|time|all, got '$STAGE'" ;; esac
case "$MODE" in fixed|ttk) ;; *) die "--mode must be fixed|ttk, got '$MODE'" ;; esac
[[ -f "$DATA_ROOT/$DATASET/processed/$SPLIT.pt" ]] || die "no $DATA_ROOT/$DATASET/processed/$SPLIT.pt: run  bash prepare_data.sh --datasets $DATASET"

mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
save_config "$OUT" $VARS
if [[ "$STAGE" == train ]]; then log "CP-SAT has nothing to train"; exit 0; fi

TAG="_w${WORKERS}_t${BUDGET}"
ARGS=(-m topo_gfn.time_to_k --method cpsat --dataset "$DATASET" --data-root "$DATA_ROOT" --out "$OUT"
      --split "$SPLIT" --save-graphs --save-max "$SAVE_MAX" --k "$K" --max-seconds "$BUDGET"
      --time-limit "$TIME_LIMIT" --cp-sat-workers "$WORKERS" --seed "$SEED" --tag "$TAG")
[[ "$MODE" == fixed ]] && ARGS+=(--fixed-budget)
[[ -n "$MAX_TARGETS" ]] && ARGS+=(--max-targets "$MAX_TARGETS")
export OMP_NUM_THREADS=1
echo "+ python ${ARGS[*]}"
run_py pdgraph "${ARGS[@]}"
JS="$OUT/time_to_k/${DATASET}_cpsat${TAG}_${SPLIT}.json"
[[ -f "$JS" ]] || die "time_to_k wrote no $JS"
run_py pdgraph -m eval.ttk_timing "$OUT" "$JS"
log "CP-SAT $DATASET done -> $OUT (SAMPLES, timing.json)"
