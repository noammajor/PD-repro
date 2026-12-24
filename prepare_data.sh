#!/usr/bin/env bash
# prepare_data.sh -- download the raw data and build the shared train/val/test split every method uses.
#
# Usage: bash prepare_data.sh [--datasets LIST] [--data DIR] [--force] [--strict]
#
# Examples:
#   bash prepare_data.sh                           # all: comm20 enzymes planar sbm tree lobster qm9
#   bash prepare_data.sh --datasets comm20,tree    # some datasets (comma or space separated)
#   bash prepare_data.sh --data /path/to/datasets  # somewhere other than datasets/
#
# Flags:
#   --datasets LIST  datasets to build (default: all seven)
#   --data DIR       data root (default: $REPRO_DATA, i.e. datasets/)
#   --force          rebuild datasets that already exist
#   --strict         treat a raw download with an unexpected md5 as an error
#
# Writes $REPRO_DATA/<dataset>/processed/{train,val,test}.pt. Raw downloads go to
# $REPRO_DATA/<dataset>/raw/:
#   comm20 / planar / sbm   SPECTRE's community_12_21_100.pt / planar_64_200.pt / sbm_200.pt
#   enzymes                 TU ENZYMES.zip
#   tree / lobster          tree.pkl / lobster.pkl from the ConStruct repository
#   qm9                     qm9.zip (DeepChem: gdb9.sdf, gdb9.sdf.csv) + uncharacterized.txt (figshare)
# The split code is in common/prep/ (see its docstring). The script then builds the TAGG and
# ConStruct/DiGress data formats with baselines/prepare_baseline_data.sh.
set -euo pipefail
source "$(dirname "$0")/common/common.sh"
parse_flags "$@"
default DATASETS "comm20 enzymes planar sbm tree lobster qm9"
default DATA "$REPRO_DATA"
default FORCE ""
default STRICT ""
if [[ -n "${HELP:-}" ]]; then
    print_header
    echo; echo "Current values: --datasets '$DATASETS'  --data $DATA"
    exit 0
fi
export REPRO_DATA="$DATA"
mkdir -p "$REPRO_DATA"
DS_LIST="$(echo "$DATASETS" | tr ',' ' ')"
# shellcheck disable=SC2086
set -- $DS_LIST
ARGS=(-m prep.prepare_datasets --out "$REPRO_DATA" --datasets "$@")
[[ -n "$FORCE" ]] && ARGS+=(--force)
[[ -n "$STRICT" ]] && ARGS+=(--strict)
echo "+ python ${ARGS[*]}"
run_py pdgraph "${ARGS[@]}"

if [[ -f "$REPRO/baselines/prepare_baseline_data.sh" ]]; then
    log "baseline data formats: baselines/prepare_baseline_data.sh"
    bash "$REPRO/baselines/prepare_baseline_data.sh" --datasets "$(echo "$DS_LIST" | tr ' ' ',')" \
        ${FORCE:+--force} --data "$REPRO_DATA"
else
    log "baselines/prepare_baseline_data.sh not found: baseline data formats not built"
fi
log "datasets ready under $REPRO_DATA"
