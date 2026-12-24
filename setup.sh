#!/usr/bin/env bash
# setup.sh -- build the conda environments common/envs/pdgraph.yml and baselines/envs/tagg.yml.
#
# Usage: bash setup.sh [--force] [--only NAME[,NAME]] [--check]
#
# Examples:
#   bash setup.sh                    # build the environments that do not exist yet
#   bash setup.sh --only pdgraph     # build one environment
#   bash setup.sh --check            # only run the import check of each environment
#
# Flags:
#   --force        remove and rebuild existing environments
#   --only LIST    comma-separated subset of the env names (pdgraph, tagg)
#   --check        skip building; only run the import check
#
# Uses mamba if available, else conda. With REPRO_ENV_PREFIX set, env <name> is created at
# $REPRO_ENV_PREFIX/<name> (--prefix); otherwise by name in conda's default envs directory.
# The scripts find the environments the same way. After pdgraph is built, the optional EDeN package
# (NSPDK MMD for qm9) is installed; a failure there only disables that one metric.
set -euo pipefail
source "$(dirname "$0")/common/common.sh"
parse_flags "$@"
default FORCE ""
default ONLY ""
default CHECK ""
if [[ -n "${HELP:-}" ]]; then
    print_header
    exit 0
fi

if command -v mamba >/dev/null 2>&1; then CONDA=mamba
elif command -v conda >/dev/null 2>&1; then CONDA=conda
else die "neither mamba nor conda found: install Miniforge (https://github.com/conda-forge/miniforge) first"; fi
log "using $CONDA"

# import check per env (python statement run inside the env)
check_stmt() {
    case "$1" in
        pdgraph) echo "import torch, torch_geometric, numpy, scipy, networkx, gudhi, ortools, pytorch_lightning, hydra, omegaconf, torchmetrics, rdkit, sklearn, pandas, matplotlib, ot, pygsp, fcd_torch; from ortools.sat.python import cp_model; print('pdgraph ok: torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| pyg', torch_geometric.__version__, '| ortools', ortools.__version__, '| gudhi', gudhi.__version__, '| rdkit', rdkit.__version__)" ;;
        tagg)    echo "import torch, torch_geometric, graph_tool.all, networkx, numpy; print('tagg ok: torch', torch.__version__, 'cuda', torch.cuda.is_available(), '| graph_tool', graph_tool.__version__)" ;;
        *)       echo "import sys; print('$1 ok:', sys.version.split()[0])" ;;
    esac
}

env_exists() {   # env_exists <name>
    if [[ -n "$REPRO_ENV_PREFIX" ]]; then [[ -x "$REPRO_ENV_PREFIX/$1/bin/python" ]]
    else conda env list 2>/dev/null | awk '{print $1}' | grep -qx "$1"; fi
}

env_python() {   # command running python of env <name>
    if [[ -n "$REPRO_ENV_PREFIX" ]]; then echo "$REPRO_ENV_PREFIX/$1/bin/python"
    else echo "conda run --no-capture-output -n $1 python"; fi
}

ENVS=(); ENV_FILES=()
for y in "$REPRO"/common/envs/*.yml "$REPRO"/baselines/envs/*.yml; do   # pdgraph, then tagg
    [[ -e "$y" ]] || continue
    n="$(basename "$y" .yml)"
    if [[ -n "$ONLY" ]] && ! echo ",$ONLY," | grep -q ",$n,"; then continue; fi
    ENVS+=("$n"); ENV_FILES+=("$y")
done
[[ ${#ENVS[@]} -gt 0 ]] || die "no env files matched in $REPRO/common/envs or $REPRO/baselines/envs (only='$ONLY')"

FAILED=()
for i in "${!ENVS[@]}"; do
    n="${ENVS[$i]}"; y="${ENV_FILES[$i]}"
    if [[ -n "$REPRO_ENV_PREFIX" ]]; then target=(--prefix "$REPRO_ENV_PREFIX/$n"); mkdir -p "$REPRO_ENV_PREFIX"
    else target=(--name "$n"); fi
    if [[ -n "$CHECK" ]]; then :
    elif env_exists "$n" && [[ -z "$FORCE" ]]; then
        log "env '$n' exists: skipped (--force rebuilds it)"
    else
        if env_exists "$n"; then
            log "removing env '$n' (--force)"
            $CONDA env remove -y "${target[@]}" || true
        fi
        log "creating env '$n' from $y"
        echo "+ $CONDA env create -y -f $y ${target[*]}"
        if ! $CONDA env create -y -f "$y" "${target[@]}"; then
            # older conda has no -y for env create
            $CONDA env create -f "$y" "${target[@]}" || { FAILED+=("$n"); log "env '$n' FAILED"; continue; }
        fi
        if [[ "$n" == pdgraph ]]; then
            log "optional: EDeN (NSPDK MMD for qm9); a failure here only disables that one metric"
            # shellcheck disable=SC2046
            $(env_python "$n") -m pip install "git+https://github.com/fabriziocosta/EDeN.git" \
                || log "warning: EDeN not installed -> nspdk_mmd will read 'package missing: eden'"
        fi
    fi
done

echo
echo "== import check (re-run any time with: bash setup.sh --check) =="
for n in "${ENVS[@]}"; do
    if ! env_exists "$n"; then echo "  $n: MISSING"; continue; fi
    echo "+ $(env_python "$n") -c \"$(check_stmt "$n" | cut -c1-80)...\""
    # shellcheck disable=SC2046
    if $(env_python "$n") -c "$(check_stmt "$n")"; then :; else echo "  $n: import check FAILED"; FAILED+=("$n"); fi
done
echo
echo "To verify by hand:"
for n in "${ENVS[@]}"; do echo "  $(env_python "$n") -c \"$(check_stmt "$n")\""; done
[[ ${#FAILED[@]} -eq 0 ]] || die "failed: ${FAILED[*]}"
log "all environments ready"
