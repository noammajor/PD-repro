#!/usr/bin/env bash
# run_pdc_grid.sh -- the PD-Diffusion grid: noise x compliance loss x guidance on one dataset.
#
# Usage: bash pd_diffusion/run_pdc_grid.sh --dataset <name> [--noises LIST] [--losses LIST]
#            [--guides LIST] [--stage train|sample|time|all] [--smoke] [--dry-run] [-- run_pdc.sh flags]
#
# Examples:
#   bash pd_diffusion/run_pdc_grid.sh --dataset comm20                       # the full 3 x 4 x 3 grid
#   bash pd_diffusion/run_pdc_grid.sh --dataset enzymes --losses none,legal  # part of it
#   bash pd_diffusion/run_pdc_grid.sh --dataset comm20 --noises degswap      # degree-swap noise (opt-in)
#   bash pd_diffusion/run_pdc_grid.sh --dataset comm20 --stage train         # training only (one cluster job)
#   bash pd_diffusion/run_pdc_grid.sh --dataset comm20 --dry-run             # print the commands
#
# Flags:
#   --noises LIST    switch,construct,digress (default); add degswap explicitly
#   --losses LIST    none,bottleneck,legal,pdm (default)
#   --guides LIST    none,tam,mask (default)
#
# The grid has its own protocol (pd_diffusion/config/pdc.sh, pdc_grid_protocol): the same epochs and
# network for every cell of a dataset, one sample per test diagram, no backtracking, and compliance
# losses balanced to the cross-entropy (0.01, grad mode). Each model is trained once: cells that
# differ only in sampling (guide none vs mask) share a checkpoint; TAM is a different network and
# trains its own. Models go to outputs/pdc_grid/<ds>/models/<noise>-<loss>-<plain|tam>, cells to
# outputs/pdc_grid/<ds>/<noise>-<loss>-<guide> (each with SAMPLES and timing.json, so evaluate.sh
# picks them up). Anything after -- is passed to every run_pdc.sh call (e.g. -- --seed 0).
set -uo pipefail
source "$(dirname "$0")/../common/common.sh"
PASS=()
ARGS=()
while [[ $# -gt 0 ]]; do
    if [[ "$1" = -- ]]; then shift; PASS=("$@"); break; fi
    ARGS+=("$1"); shift
done
parse_flags ${ARGS[@]+"${ARGS[@]}"}
default NOISES "switch,construct,digress"
default LOSSES "none,bottleneck,legal,pdm"
default GUIDES "none,tam,mask"
default STAGE all
default SMOKE ""
default DRY_RUN ""
if [[ -n "${HELP:-}" ]]; then
    print_header
    exit 0
fi
[[ -n "${DATASET:-}" ]] || die "--dataset is required; -h for help"
case "$STAGE" in train|sample|time|all) ;; *) die "--stage must be train|sample|time|all" ;; esac

ROOT="$REPRO_OUT/pdc_grid/$DATASET${SMOKE:+_smoke}"
COMMON=(--dataset "$DATASET")
[[ -n "$SMOKE" ]] && COMMON+=(--smoke)
OK=0; FAILED=()
call() {   # call <label> <run_pdc.sh args...>
    local label=$1; shift
    if [[ -n "$DRY_RUN" ]]; then echo "+ bash pd_diffusion/run_pdc.sh $* ${PASS[*]+${PASS[*]}}"; return; fi
    echo "=================== $label"
    if bash "$REPRO/pd_diffusion/run_pdc.sh" "$@" ${PASS[@]+"${PASS[@]}"}; then OK=$((OK + 1)); else FAILED+=("$label"); fi
}
# the grid protocol, exported so run_pdc.sh keeps it over its per-run defaults
source "$REPRO/pd_diffusion/config/pdc.sh"
[[ -n "$SMOKE" ]] || pdc_grid_protocol "$DATASET"
for v in EPOCHS N_LAYERS BATCH_SIZE N_SAMPLES BACKTRACK TEMPERATURE; do [[ -n "${!v:-}" ]] && export "$v"; done

for n in ${NOISES//,/ }; do
    for l in ${LOSSES//,/ }; do
        bal=(); [[ "$l" != none ]] && bal=(--balance 0.01 --balance-mode grad)
        for arch in plain tam; do
            # guides that use this network
            guides=()
            for g in ${GUIDES//,/ }; do
                if [[ "$arch" = tam && "$g" = tam ]] || [[ "$arch" = plain && "$g" != tam ]]; then guides+=("$g"); fi
            done
            [[ ${#guides[@]} -eq 0 ]] && continue
            model="$ROOT/models/$n-$l-$arch"
            if [[ "$STAGE" = all || "$STAGE" = train ]]; then
                call "train $n-$l-$arch" "${COMMON[@]}" --noise "$n" --loss "$l" --guide "${guides[0]}" \
                    ${bal[@]+"${bal[@]}"} --out "$model" --stage train
            fi
            for g in "${guides[@]}"; do
                for st in sample time; do
                    [[ "$STAGE" = all || "$STAGE" = "$st" ]] || continue
                    call "$st $n-$l-$g" "${COMMON[@]}" --noise "$n" --loss "$l" --guide "$g" \
                        ${bal[@]+"${bal[@]}"} --out "$ROOT/$n-$l-$g" --from-run "$model" --stage "$st"
                done
            done
        done
    done
done
[[ -n "$DRY_RUN" ]] && exit 0
echo
echo "grid $DATASET: $OK ok, ${#FAILED[@]} failed  ($ROOT)"
for f in ${FAILED[@]+"${FAILED[@]}"}; do echo "  FAILED: $f"; done
[[ ${#FAILED[@]} -eq 0 ]]
