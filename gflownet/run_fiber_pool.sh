#!/usr/bin/env bash
# run_fiber_pool.sh -- Fiber MH pool: exact samples on each target's fiber, used as the behaviour-cloning
# pool of run_gfn_filt.sh --bc-pool (CPU, one core).
#
# Usage: bash gflownet/run_fiber_pool.sh --dataset <comm20|enzymes> [--flag value ...]
#
# Examples:
#   bash gflownet/run_fiber_pool.sh --dataset comm20          # our pool comm20_pooled7_b5_w0_K200 (~0.5 h)
#   bash gflownet/run_fiber_pool.sh --dataset enzymes         # 376 targets, ~5-10 h
#   bash gflownet/run_fiber_pool.sh --dataset comm20 --smoke  # tiny chain, checks the plumbing
#
# For every TRAIN target, K graphs from the exact degree-PD target distribution
#     pi(G) ∝ exp(beta * s(G)) * m(G)^w   on the target's fiber (same degree per vertex, same
#                                         H0 + H1 degree diagram)
# by a degree-preserving swap Metropolis-Hastings chain (gflownet/filt_gfn/scripts/fiber_pool.py):
# scramble the source with --scramble accepted beta=0 swaps, --burn proposals, then one graph
# every --thin proposals until K. Every pooled graph is checked to have its target's degrees and
# diagram. -> <out>/<dataset>_<scorer>_b<beta>_w<w>_K<K>/pool.pkl, which filt_gfn.train
# validates again before behaviour cloning on it (--filtration degree only).
set -euo pipefail
source "$(dirname "$0")/../common/common.sh"
parse_flags "$@"

ENV=pdgraph
DATASETS_POOL="comm20 enzymes"
if [[ -z "${DATASET:-}" ]]; then
    if [[ -n "${HELP:-}" ]]; then DATASET=comm20; HELP_NOTE="(no --dataset given: comm20 shown)"
    else die "--dataset is required (one of: $DATASETS_POOL). See --help."; fi
fi

# ---- tiny chain for --smoke (flags still win) ----
if [[ "${SMOKE:-0}" == 1 ]]; then
    default K 2;  default THIN 2;  default BURN 10;  default SCRAMBLE 20
    default OUT "$REPRO_OUT/fiber_pool/$DATASET/smoke"
fi

# ---- defaults = the settings of our pool comm20_pooled7_b5_w0_K200 ----
default SCORER pooled7            # pooled7 = descriptor scorer of the GFN (7 descriptors, pooled
                                  # train mean/std) | size6 = per-size, 6 descriptors
default BETA 5                    # inverse temperature on s(G)
default W 0                       # 0 | 1: exponent of the labelling count m(G)
default K 200                     # graphs per target
default THIN 200                  # proposals between recorded graphs
default BURN 20000                # proposals before the first record
default SCRAMBLE 2000             # accepted beta=0 swaps first (never start at the source graph)
default SEED 0
default OUT "$REPRO_OUT/fiber_pool/$DATASET"

VARS="DATASET SCORER BETA W K THIN BURN SCRAMBLE SEED OUT SMOKE"
if [[ -n "${HELP:-}" ]]; then
    # shellcheck disable=SC2086
    show_help $VARS
    cat <<'EOF'

Notes:
  --dataset   comm20 | enzymes (the pools we built; other datasets are not supported by fiber_pool.py)
  --scorer    pooled7 | size6;  --w 0 | 1
  --smoke     K 2, thin 2, burn 10, scramble 20 under <out>=outputs/fiber_pool/<ds>/smoke
  The pool directory name carries scorer, beta, w and K only; a re-run with other thin / burn /
  scramble / seed into the same directory is refused (see its pool_cmd.txt).
  Use it with:  bash gflownet/run_gfn_filt.sh --dataset <ds> --bc-pool <out>/<tag>/pool.pkl
EOF
    exit 0
fi

case " $DATASETS_POOL " in *" $DATASET "*) ;; *) die "--dataset must be one of: $DATASETS_POOL" ;; esac
case "$SCORER" in pooled7|size6) ;; *) die "--scorer must be pooled7|size6, got '$SCORER'" ;; esac
case "$W" in 0|1) ;; *) die "--w must be 0|1, got '$W'" ;; esac
[[ -f "$REPRO_DATA/$DATASET/processed/train.pt" ]] || \
    die "no $REPRO_DATA/$DATASET/processed/train.pt -- run  bash prepare_data.sh  (or set REPRO_DATA)"

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
TAG="${DATASET}_${SCORER}_b$(printf '%g' "$BETA")_w${W}_K${K}"     # = fiber_pool.pool_name
POOL_DIR="$OUT/$TAG"
CMD_NOW="--dataset $DATASET --scorer $SCORER --beta $BETA --w $W --K $K --thin $THIN --burn $BURN --scramble $SCRAMBLE --seed $SEED"
if [[ -f "$POOL_DIR/pool_cmd.txt" && "$(cat "$POOL_DIR/pool_cmd.txt")" != "$CMD_NOW" ]]; then
    die "$POOL_DIR holds a pool built with other settings (see its pool_cmd.txt). Use another --out."
fi
mkdir -p "$POOL_DIR"
# shellcheck disable=SC2086
save_config "$POOL_DIR" $VARS
echo "$CMD_NOW" > "$POOL_DIR/pool_cmd.txt"
log "fiber pool $DATASET -> $POOL_DIR/pool.pkl"

if [[ -f "$POOL_DIR/pool.pkl" ]]; then
    log "pool: $POOL_DIR/pool.pkl exists (same settings) -> skipping"
else
    # shellcheck disable=SC2086
    run_py "$ENV" "$REPRO/gflownet/filt_gfn/scripts/fiber_pool.py" $CMD_NOW --data-root "$REPRO_DATA" --out "$OUT"
    [[ -f "$POOL_DIR/pool.pkl" ]] || die "fiber_pool.py wrote no $POOL_DIR/pool.pkl"
fi
log "done: $POOL_DIR/pool.pkl  (use: bash gflownet/run_gfn_filt.sh --dataset $DATASET --bc-pool $POOL_DIR/pool.pkl)"
