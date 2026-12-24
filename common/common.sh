# common/common.sh -- shared helpers for every script in this package. Source it, do not execute it:
#
#   source "$(dirname "$0")/common/common.sh"       # top-level scripts
#   source "$(dirname "$0")/../common/common.sh"    # scripts in gflownet/ pd_diffusion/ baselines/ cpu/
#
# Sets REPRO (package root), REPRO_DATA, REPRO_OUT, REPRO_ENV_PREFIX and REPRO_PYTHONPATH, and defines
# die, log, run_py, parse_flags, default, device_default, save_config, print_header and show_help.
# Must stay compatible with bash 3.2 (the macOS system bash): no associative arrays, no ${var,,}.
REPRO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export REPRO
export REPRO_DATA="${REPRO_DATA:-$REPRO/datasets}"
export REPRO_OUT="${REPRO_OUT:-$REPRO/outputs}"
export REPRO_ENV_PREFIX="${REPRO_ENV_PREFIX:-}"      # set if the envs live outside conda's default dir
export PYTHONUNBUFFERED=1
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
# the folders holding Python packages: topo_gfn, filt_gfn | pd_construct | solvers | eval, prep
export REPRO_PYTHONPATH="$REPRO/gflownet:$REPRO/pd_diffusion:$REPRO/cpu:$REPRO/common"

die() { echo "error: $*" >&2; exit 1; }
log() { echo "[repro] $*" >&2; }

# run_py <env-name> <python args...> : python of that conda env, with $REPRO_PYTHONPATH on PYTHONPATH
run_py() {
    local env="$1"; shift
    local py
    if [[ -n "$REPRO_ENV_PREFIX" && -x "$REPRO_ENV_PREFIX/$env/bin/python" ]]; then
        py="$REPRO_ENV_PREFIX/$env/bin/python"
    elif command -v conda >/dev/null 2>&1 && conda run -n "$env" true >/dev/null 2>&1; then
        py="conda run --no-capture-output -n $env python"
    else
        die "environment '$env' not found: run  bash setup.sh  (or set REPRO_ENV_PREFIX)"
    fi
    log "PYTHONPATH=$REPRO_PYTHONPATH $py $*"
    PYTHONPATH="$REPRO_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}" $py "$@"
}

# parse_flags "$@" : --key value  ->  shell var KEY (dashes -> underscores, upper case); --flag alone -> 1
# Unknown keys are accepted and exported, so each script decides what it uses.
POSITIONAL=()
_up() { local k="${1#--}"; echo "$k" | tr '[:lower:]-' '[:upper:]_'; }       # --foo-bar -> FOO_BAR (bash 3 safe)
parse_flags() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -h|--help) HELP=1; shift ;;
            --*=*) local k; k="$(_up "${1%%=*}")"; printf -v "$k" '%s' "${1#*=}"; shift ;;
            --*)   local k; k="$(_up "$1")"
                   if [[ $# -gt 1 && "$2" != --* ]]; then printf -v "$k" '%s' "$2"; shift 2
                   else printf -v "$k" '%s' 1; shift; fi ;;
            *) POSITIONAL+=("$1"); shift ;;
        esac
    done
}

# default VAR value : set VAR unless already set (by a flag or the environment)
default() { [[ -n "${!1:-}" ]] || printf -v "$1" '%s' "$2"; }

device_default() {
    run_py "${1:-pdgraph}" -c "import torch; print('cuda' if torch.cuda.is_available() else 'cpu')" 2>/dev/null | tail -1
}

# save_config <out> VAR... : resolved settings next to the outputs
save_config() {
    local out="$1"; shift
    mkdir -p "$out"
    { echo "# $(date -u +%Y-%m-%dT%H:%M:%SZ) $0"; for v in "$@"; do echo "$v=${!v:-}"; done; } > "$out/run_config.txt"
}

# print_header [script] : print the script's leading comment block (its description, usage, examples)
print_header() {
    awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "${1:-$0}"
}

# show_help VAR... : print the script's header, then every flag with its resolved default
# (HELP_HEADER names another file whose header to print, for scripts that exec a shared one)
show_help() {
    print_header "${HELP_HEADER:-$0}"
    echo
    echo "Flags (current defaults${DATASET:+ for --dataset $DATASET}):"
    [[ -z "${HELP_NOTE:-}" ]] || echo "$HELP_NOTE"
    for v in "$@"; do printf "  --%-22s %s\n" "$(echo "$v" | tr '[:upper:]_' '[:lower:]-')" "${!v:-}"; done
}
