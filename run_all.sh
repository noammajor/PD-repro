#!/usr/bin/env bash
# run_all.sh -- every method of the paper comparison on one or more datasets, then evaluate.sh and plots.sh.
#
# Usage: bash run_all.sh [--datasets LIST] [--methods LIST] [--smoke] [--all-pairs] [--dry-run]
#
# Examples:
#   bash run_all.sh                             # the full comparison (GPU; takes days)
#   bash run_all.sh --datasets comm20,enzymes   # some datasets
#   bash run_all.sh --methods gfn,pdc --dry-run # print the commands only
#
# Flags:
#   --datasets LIST  default comm20,enzymes,planar,sbm,tree,lobster,qm9
#   --methods LIST   default gfn,pdc,tagg,construct,digress,cpsat,algo3
#   --smoke          tiny settings, minutes on a CPU (this is what smoke_test.sh runs)
#   --all-pairs      also run the (dataset, method) pairs that are not in the paper (untested defaults)
#   --dry-run        print the commands without running them
#
# By default each dataset runs exactly the methods in the paper's plots:
#   gfn                  every dataset
#   pdc (PD-Diffusion)   switch noise: comm20 enzymes planar sbm qm9;
#                        ConStruct and DiGress noise: comm20 enzymes qm9
#   tagg                 comm20 enzymes planar sbm tree lobster
#   construct, digress   comm20 enzymes planar sbm     (unconditional baselines)
#   cpsat, algo3         comm20 enzymes planar sbm     (exact solvers, CPU)
# Every run uses the per-dataset defaults of its script; to change a setting, call the method
# script directly. A failing run is reported and the rest continue.
set -uo pipefail
source "$(dirname "$0")/common/common.sh"
parse_flags "$@"
default DATASETS "comm20,enzymes,planar,sbm,tree,lobster,qm9"
default METHODS "gfn,pdc,tagg,construct,digress,cpsat,algo3"
default SMOKE ""
default ALL_PAIRS ""
default DRY_RUN ""
if [[ -n "${HELP:-}" ]]; then
    print_header
    exit 0
fi

in_list() { case ",$2," in *",$1,"*) return 0 ;; *) return 1 ;; esac; }

# the (dataset, method[, noise]) pairs in our plots
ran() {   # ran <dataset> <method> [noise]
    local ds=$1 m=$2 n=${3:-}
    [[ -n "$ALL_PAIRS" ]] && return 0
    case "$m" in
        gfn) return 0 ;;
        pdc) case "$n" in
                 switch) in_list "$ds" "comm20,enzymes,planar,sbm,qm9" ;;
                 *)      in_list "$ds" "comm20,enzymes,qm9" ;;
             esac ;;
        tagg) in_list "$ds" "comm20,enzymes,planar,sbm,tree,lobster" ;;
        construct|digress|cpsat|algo3) in_list "$ds" "comm20,enzymes,planar,sbm" ;;
        *) return 1 ;;
    esac
}

SMOKE_FLAG=()
[[ -n "$SMOKE" ]] && SMOKE_FLAG=(--smoke)
OK=(); FAILED=()
go() {   # go <label> <script> <args...>
    local label=$1; shift
    echo "=================== $label"
    if [[ -n "$DRY_RUN" ]]; then
        echo "+ bash $*"; return 0
    fi
    if bash "$REPRO/$@"; then OK+=("$label"); else FAILED+=("$label"); fi
}

for ds in ${DATASETS//,/ }; do
    for m in ${METHODS//,/ }; do
        case "$m" in
            pdc)
                for n in switch construct digress; do
                    ran "$ds" pdc "$n" && go "pdc/$ds/$n" pd_diffusion/run_pdc.sh --dataset "$ds" --noise "$n" ${SMOKE_FLAG[@]+"${SMOKE_FLAG[@]}"}
                done ;;
            gfn)                    ran "$ds" "$m" && go "$m/$ds" "gflownet/run_$m.sh" --dataset "$ds" ${SMOKE_FLAG[@]+"${SMOKE_FLAG[@]}"} ;;
            tagg|construct|digress) ran "$ds" "$m" && go "$m/$ds" "baselines/run_$m.sh" --dataset "$ds" ${SMOKE_FLAG[@]+"${SMOKE_FLAG[@]}"} ;;
            cpsat|algo3)            ran "$ds" "$m" && go "$m/$ds" "cpu/run_$m.sh" --dataset "$ds" ${SMOKE_FLAG[@]+"${SMOKE_FLAG[@]}"} ;;
            *) die "unknown method '$m' (gfn pdc tagg construct digress cpsat algo3)" ;;
        esac
    done
done

[[ -n "$DRY_RUN" ]] && exit 0
echo "=================== evaluate + plots"
bash "$REPRO/evaluate.sh" && bash "$REPRO/plots.sh" || FAILED+=("evaluate/plots")
echo
echo "finished: ${#OK[@]} ok, ${#FAILED[@]} failed"
for f in "${FAILED[@]+"${FAILED[@]}"}"; do echo "  FAILED: $f"; done
echo "results: ${REPRO_RESULTS:-$REPRO/results}/metrics.csv, plots in ${REPRO_RESULTS:-$REPRO/results}/plots/"
[[ ${#FAILED[@]} -eq 0 ]]
