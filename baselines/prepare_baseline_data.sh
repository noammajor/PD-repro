#!/usr/bin/env bash
# baselines/prepare_baseline_data.sh -- the data directories of the TAGG / ConStruct / DiGress
# baselines, built from the shared split so that every method trains and tests on the same graphs.
#
# Usage: bash baselines/prepare_baseline_data.sh [DATASET ...] [--datasets LIST] [--data DIR]
#                                          [--only raw|tagg|construct|all] [--force] [--dry-run]
#                                          [--include-qm9-processing]
#
# Examples:
#   bash baselines/prepare_baseline_data.sh                  # every dataset with a shared split
#   bash baselines/prepare_baseline_data.sh --only tagg sbm  # TAGG's processing of sbm
#   bash baselines/prepare_baseline_data.sh --dry-run        # print the commands only
#
# Called by prepare_data.sh after it built $REPRO_DATA/<ds>/processed/{train,val,test}.pt;
# run_tagg.sh / run_construct.sh / run_digress.sh call it for their dataset when its directory is
# missing. Produces, per dataset <ds>, under $REPRO_DATA/baselines/<ds>/:
#   raw/{train,val,test}.pt   the shared split as lists of dense (n, n) adjacency tensors, split order
#                             kept (a symlink to $REPRO_DATA/<ds>/raw when that holds the same lists,
#                             else written from processed/; both give identical tensors)
#   tagg/raw -> ../raw        TAGG's data dir (dataset.datadir of run_tagg.sh)
#   tagg/processed/           TAGG's SpectreGraphDataset.process(): one Data per graph + its landscape
#                             mu_G0 (L=4, S=16)                                   [--only tagg | all]
#   construct/raw -> ../raw   the ConStruct / DiGress data dir (dataset.datadir of run_construct.sh)
#   construct/processed/      ConStruct's SpectreGraphDataset.process() + mu_{train,val,test}.npy,
#                             mu_mean.npy (5 landscapes x resolution 100 per H0/H1 -> 1000-dim)
#                                                                                 [--only construct | all]
# ref_metrics.pkl (ConStruct's reference MMDs) is computed by the drivers on first use.
# qm9 (~118k graphs) gets raw/ by default; its TAGG / ConStruct processing (per-graph persistent
# homology, minutes to hours) runs only with --include-qm9-processing or when qm9 is a positional
# argument (as the run scripts pass it).
# Needs: raw: the tagg env (or pdgraph, torch only); tagg / construct processing: the tagg env
# (skipped with a note if it does not exist yet; the run scripts then build it on first use).
set -euo pipefail
source "$(dirname "$0")/../common/common.sh"
parse_flags "$@"

ALL="comm20 enzymes planar sbm tree lobster qm9"
# parse_flags gives a bare switch the next word as its value (--dry-run comm20 -> DRY_RUN=comm20):
# put such a word back among the datasets
for _sw in DRY_RUN FORCE INCLUDE_QM9_PROCESSING; do
    _v="${!_sw:-}"
    if [[ -n "$_v" && "$_v" != 0 && "$_v" != 1 ]]; then POSITIONAL=("$_v" ${POSITIONAL[@]+"${POSITIONAL[@]}"}); printf -v "$_sw" '%s' 1; fi
done
# --data DIR: the shared data root (holds <ds>/processed/{train,val,test}.pt); default $REPRO_DATA
if [[ -n "${DATA:-}" && "${DATA:-}" != 1 ]]; then
    REPRO_DATA="$(mkdir -p "$DATA" && cd "$DATA" && pwd)"
fi
export REPRO_DATA
default ONLY all
default DRY_RUN 0
default FORCE 0
default INCLUDE_QM9_PROCESSING 0
case "$ONLY" in raw|tagg|construct|all) ;; *) die "--only must be raw|tagg|construct|all, got '$ONLY'" ;; esac

if [[ -n "${HELP:-}" ]]; then
    print_header
    exit 0
fi

# datasets: positional args, else --datasets / --dataset, else all with a shared split
if [[ ${#POSITIONAL[@]} -gt 0 ]]; then
    LIST="${POSITIONAL[*]}"
    EXPLICIT=1; FROM_POSITIONAL=1
elif [[ -n "${DATASETS:-}${DATASET:-}" ]]; then
    LIST="${DATASETS:-} ${DATASET:-}"; LIST="${LIST//,/ }"
    EXPLICIT=1; FROM_POSITIONAL=0
else
    LIST="$ALL"
    EXPLICIT=0; FROM_POSITIONAL=0
fi

env_exists() {
    local env="$1"
    [[ -n "$REPRO_ENV_PREFIX" && -x "$REPRO_ENV_PREFIX/$env/bin/python" ]] && return 0
    command -v conda >/dev/null 2>&1 && conda run -n "$env" true >/dev/null 2>&1
}
run() {   # run <env> <workdir> <python args...>
    local env="$1" dir="$2"; shift 2
    if [[ "$DRY_RUN" == 1 ]]; then
        printf '[dry-run] cd %q && PYTHONPATH=%q python' "$dir" "$REPRO_PYTHONPATH"; printf ' %q' "$@"; printf '\n'
    else
        ( cd "$dir" && run_py "$env" "$@" )
    fi
}

HAVE_TAGG=0; RAW_ENV=""
if [[ "$DRY_RUN" == 1 ]]; then
    HAVE_TAGG=1; RAW_ENV=tagg
elif env_exists tagg; then
    HAVE_TAGG=1; RAW_ENV=tagg
elif env_exists pdgraph; then
    RAW_ENV=pdgraph
else
    die "neither the 'tagg' nor the 'pdgraph' environment exists: run  bash setup.sh  (or set REPRO_ENV_PREFIX)"
fi
if [[ "$DRY_RUN" != 1 && "$HAVE_TAGG" == 1 && "$(uname -s)" == Linux ]]; then
    # graph_tool vs torch's bundled libgomp (TAGG imports graph_tool first, ConStruct may not)
    P="$(run_py tagg -c 'import sys; print(sys.prefix)' 2>/dev/null | tail -1 || true)"
    [[ -n "$P" && -f "$P/lib/libgomp.so.1" ]] && export LD_PRELOAD="$P/lib/libgomp.so.1${LD_PRELOAD:+:$LD_PRELOAD}"
fi
FORCE_FLAG=(); [[ "$FORCE" == 1 ]] && FORCE_FLAG=(--force)

n_done=0
for ds in $LIST; do
    case " $ALL " in *" $ds "*) ;; *) die "unknown dataset '$ds' (one of: $ALL)" ;; esac
    if [[ ! -f "$REPRO_DATA/$ds/processed/test.pt" && "$DRY_RUN" != 1 ]]; then
        [[ "$EXPLICIT" == 1 ]] && die "no shared split for $ds ($REPRO_DATA/$ds/processed/test.pt): run  bash prepare_data.sh"
        log "baseline data: no shared split for $ds yet -> skipped"
        continue
    fi
    BASE="$REPRO_DATA/baselines/$ds"

    # 1. the shared split as dense adjacency lists + the tagg/ and construct/ data dirs linking to them
    run "$RAW_ENV" "$REPRO/baselines/construct_digress" repro_shared_raw.py --data-root "$REPRO_DATA" --dataset "$ds" \
        ${FORCE_FLAG[@]+"${FORCE_FLAG[@]}"}

    heavy_ok=1
    # qm9's processing runs only when named as a positional argument (run scripts) or with the flag,
    # not for a plain list (--datasets ... from prepare_data.sh)
    if [[ "$ds" == qm9 && "$INCLUDE_QM9_PROCESSING" != 1 && "$FROM_POSITIONAL" != 1 ]]; then
        heavy_ok=0
        log "baseline data: qm9 processing skipped (slow; --include-qm9-processing, or done on first qm9 run)"
    fi
    if [[ "$heavy_ok" == 1 && "$ONLY" != raw && "$HAVE_TAGG" != 1 ]]; then
        log "baseline data: env 'tagg' not found -> TAGG / ConStruct processing of $ds skipped (done on first run)"
        heavy_ok=0
    fi

    # 2. TAGG's processing (landscapes L=4, S=16)
    if [[ "$heavy_ok" == 1 && ( "$ONLY" == all || "$ONLY" == tagg ) ]]; then
        if [[ "$FORCE" == 1 && "$DRY_RUN" != 1 ]]; then rm -rf "$BASE/tagg/processed"; fi
        if [[ -f "$BASE/tagg/processed/test.pt" && "$DRY_RUN" != 1 ]]; then
            log "baseline data: $BASE/tagg/processed present (kept; --force rebuilds)"
        else
            run tagg "$REPRO/baselines/tagg/src" repro_prepare_tagg.py --dataset "$ds" --root "$BASE/tagg"
        fi
    fi

    # 3. ConStruct / DiGress processing + persistence landscapes
    if [[ "$heavy_ok" == 1 && ( "$ONLY" == all || "$ONLY" == construct ) ]]; then
        if [[ "$FORCE" == 1 && "$DRY_RUN" != 1 ]]; then rm -rf "$BASE/construct/processed"; fi
        if [[ -f "$BASE/construct/processed/mu_mean.npy" && "$DRY_RUN" != 1 ]]; then
            log "baseline data: $BASE/construct/processed present (kept; --force rebuilds)"
        else
            run tagg "$REPRO/baselines/construct_digress" repro_prepare_dataset.py --dataset "$ds" --root "$BASE/construct" \
                ${FORCE_FLAG[@]+"${FORCE_FLAG[@]}"}
        fi
    fi
    n_done=$((n_done + 1))
done
log "baseline data: $n_done dataset(s) under $REPRO_DATA/baselines"
