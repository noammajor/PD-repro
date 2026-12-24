#!/usr/bin/env bash
# evaluate.sh -- the same metrics for every sample file under outputs/, written to results/metrics.csv.
#
# Usage: bash evaluate.sh [--only LIST] [--force] [--outputs DIR] [--results DIR] [--data DIR] [--sbm-env NAME]
#
# Examples:
#   bash evaluate.sh                      # every run under $REPRO_OUT (default outputs/)
#   bash evaluate.sh --only gfn/comm20    # rows whose path contains one of these (comma list)
#   bash evaluate.sh --force              # recompute rows whose sample file did not change
#
# Flags:
#   --only LIST      evaluate only runs whose path contains one of these strings
#   --force          recompute rows that are already up to date
#   --outputs DIR    where the runs are (default $REPRO_OUT)
#   --results DIR    where to write (default $REPRO_RESULTS, i.e. results/)
#   --data DIR       data root (default $REPRO_DATA)
#   --sbm-env NAME   environment with graph_tool, for SBM validity (default tagg)
#
# One row per run directory outputs/<method>/<dataset>[/<variant>] that holds a SAMPLES pointer file
# ("<path> <format>"; formats gfn_pkl, gfn_labeled_pkl, pdc_pkl, tagg_npz, digress_txt, ttk_jsonl,
# bench_jsonl, nls_pairs). A timing.json next to it fills the time columns. The metric definitions
# are in the docstring of common/eval/metrics.py. SBM validity needs graph_tool, which is only in the
# tagg environment: it is computed there if that environment exists; otherwise SBM validity (and
# the validity part of V.U.N.) is left empty, with a message.
# Writes results/metrics.csv, results/metrics.json (everything, including errors) and
# results/train_vs_test.csv.
set -euo pipefail
source "$(dirname "$0")/common/common.sh"
parse_flags "$@"
default OUTPUTS "$REPRO_OUT"
default RESULTS "${REPRO_RESULTS:-$REPRO/results}"
default DATA "$REPRO_DATA"
default ONLY ""
default FORCE ""
default SBM_ENV tagg
if [[ -n "${HELP:-}" ]]; then
    print_header
    echo; echo "Current values: --outputs $OUTPUTS  --results $RESULTS  --data $DATA  --sbm-env $SBM_ENV"
    exit 0
fi
[[ -d "$OUTPUTS" ]] || die "no outputs directory $OUTPUTS (run some run_*.sh first)"

# python of the env with graph_tool, for SBM validity (same lookup as run_py)
SBM_PY=""
if [[ -n "$REPRO_ENV_PREFIX" && -x "$REPRO_ENV_PREFIX/$SBM_ENV/bin/python" ]]; then
    SBM_PY="$REPRO_ENV_PREFIX/$SBM_ENV/bin/python"
elif command -v conda >/dev/null 2>&1 && conda run -n "$SBM_ENV" true >/dev/null 2>&1; then
    SBM_PY="conda run --no-capture-output -n $SBM_ENV python"
fi
if [[ -n "$SBM_PY" ]] && ! $SBM_PY -c "import graph_tool.all" >/dev/null 2>&1; then
    log "env '$SBM_ENV' has no graph_tool"
    SBM_PY=""
fi
if find "$OUTPUTS" -path "*/sbm*" -name SAMPLES 2>/dev/null | grep -q . && [[ -z "$SBM_PY" ]]; then
    log "NOTE: no '$SBM_ENV' env with graph_tool -> SBM validity is skipped (sbm validity empty, VUN without"
    log "      validity). Build it with  bash setup.sh --only $SBM_ENV  and re-run evaluate.sh --only sbm --force"
fi

ARGS=(-m eval.metrics --outputs "$OUTPUTS" --data-root "$DATA" --results "$RESULTS")
[[ -n "$SBM_PY" ]] && ARGS+=(--sbm-python "$SBM_PY")
[[ -n "$FORCE" ]] && ARGS+=(--force)
if [[ -n "$ONLY" ]]; then
    # shellcheck disable=SC2046
    set -- $(echo "$ONLY" | tr ',' ' ')
    ARGS+=(--only "$@")
fi
echo "+ python ${ARGS[*]}"
mkdir -p "$RESULTS"
set +e
run_py pdgraph "${ARGS[@]}"
rc=$?
set -e
[[ -f "$RESULTS/metrics.csv" ]] && log "metrics: $RESULTS/metrics.csv  (plots: bash plots.sh)"
[[ $rc -eq 0 ]] || log "some rows failed: see the 'error' column of $RESULTS/metrics.csv (traceback in metrics.json)"
exit $rc
