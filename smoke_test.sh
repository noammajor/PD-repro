#!/usr/bin/env bash
# smoke_test.sh -- check the plumbing of every method in a few minutes on a CPU.
#
# Usage: bash smoke_test.sh [--datasets LIST] [--methods LIST] [any run_all.sh flag]
#
# Examples:
#   bash smoke_test.sh                          # comm20, every method
#   bash smoke_test.sh --datasets comm20,tree   # more datasets
#   bash smoke_test.sh --methods gfn,pdc        # only some methods
#
# Runs run_all.sh --smoke: tiny training, a handful of samples, timing, then evaluate.sh and
# plots.sh. Numbers from a smoke run mean nothing. Outputs go to outputs_smoke/ and results_smoke/
# (override with REPRO_OUT_SMOKE / REPRO_RESULTS_SMOKE), so they never mix with real runs.
set -uo pipefail
source "$(dirname "$0")/common/common.sh"
export REPRO_OUT="${REPRO_OUT_SMOKE:-$REPRO/outputs_smoke}"
export REPRO_RESULTS="${REPRO_RESULTS_SMOKE:-$REPRO/results_smoke}"
for a in "$@"; do case "$a" in -h|--help) print_header; exit 0 ;; esac; done
ARGS=("$@")
has_datasets=""
for a in "$@"; do case "$a" in --datasets|--datasets=*) has_datasets=1 ;; esac; done
[[ -z "$has_datasets" ]] && ARGS+=(--datasets comm20)
exec bash "$REPRO/run_all.sh" --smoke "${ARGS[@]}"
