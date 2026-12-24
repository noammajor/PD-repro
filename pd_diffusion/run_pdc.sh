#!/usr/bin/env bash
# run_pdc.sh -- PD-Diffusion (pd_construct): discrete diffusion on ConStruct's graph transformer,
# conditioned on the target PD. prepare (qm9 only) -> train -> sample -> time
#
# Usage: bash pd_diffusion/run_pdc.sh --dataset <name> [--noise switch|construct|digress|degswap]
#                                     [--flag value ...]
#
# Examples:
#   bash pd_diffusion/run_pdc.sh --dataset comm20 --noise switch              # our best settings
#   bash pd_diffusion/run_pdc.sh --dataset comm20 --noise digress --loss legal --guide mask  # one grid cell
#   bash pd_diffusion/run_pdc.sh --dataset enzymes --noise construct --smoke  # tiny CPU run
#   bash pd_diffusion/run_pdc.sh --dataset qm9 --noise switch --help          # every flag with its default
#
# Defaults depend on (dataset, noise); see pd_diffusion/config/pdc.sh. --loss and --guide are shortcuts
# that set the low-level flags of one cell of the noise x compliance-loss x guidance grid
# (run_pdc_grid.sh).
# Training resumes from <out>/last.ckpt when it exists.
set -euo pipefail
source "$(dirname "$0")/../common/common.sh"
source "$REPRO/pd_diffusion/config/pdc.sh"

ENV_NAME=pdgraph
parse_flags "$@"

# ---- dataset / noise
if [[ -z "${DATASET:-}" ]]; then
    if [[ -n "${HELP:-}" ]]; then DATASET=comm20; HELP_NOTE="(no --dataset given: comm20 shown; use --dataset <name> --help for another dataset)"
    else die "--dataset is required (comm20|enzymes|planar|sbm|tree|lobster|qm9); -h for help"; fi
fi
default NOISE switch
case "$NOISE" in
    switch) ;;
    construct|absorb|absorbing|ConStruct) NOISE=construct ;;
    digress|marginal|DiGress) NOISE=digress ;;
    degswap) ;;
    *) die "--noise must be switch, construct, digress or degswap (got '$NOISE')" ;;
esac

# ---- grid axes (optional): --loss and --guide set the low-level flags below; explicit flags still win
case "${LOSS:-}" in
    "") ;;
    none)       default VERSION soft; default GAMMA 0; default COMPLIANCE_LOSS none ;;
    bottleneck) default VERSION soft; default GAMMA 1; default COMPLIANCE_LOSS none ;;
    legal)      default VERSION hard; default COMPLIANCE_LOSS none ;;
    pdm)        default VERSION soft; default GAMMA 0; default COMPLIANCE_LOSS pdm ;;
    *) die "--loss must be none, bottleneck, legal or pdm (got '$LOSS')" ;;
esac
case "${GUIDE:-}" in
    "") ;;
    none) default GUIDANCE none; default PD_MASK 0; default PD_MASK_HARD 0; default FINAL free ;;
    tam)  default GUIDANCE tam;  default PD_MASK 0; default PD_MASK_HARD 0; default FINAL free ;;
    mask) default GUIDANCE none; default PD_MASK 1; default FINAL constructive
          [[ "$NOISE" = switch ]] && default PD_MASK_HARD 1 || default PD_MASK_HARD 0 ;;
    *) die "--guide must be none, tam or mask (got '$GUIDE')" ;;
esac

# ---- smoke: tiny CPU-sized settings (explicit flags still win); recipe flags stay as tuned
if [[ -n "${SMOKE:-}" && "${SMOKE}" != 0 ]]; then
    SMOKE=1
    default EPOCHS 1; default T 50; default N_LAYERS 2; default BATCH_SIZE 16; default MAX_TRAIN 32
    default N_SAMPLES 2; default MAX_TARGETS 3; default TIME_TARGETS 2; default CKPT_EVERY 1
else
    SMOKE=0
fi

pdc_defaults "$DATASET" "${NOISE/degswap/switch}"      # degswap: the switch recipe
[[ "$NOISE" = degswap ]] && PDC_STATUS="untested default (degree-swap noise on the $DATASET/switch recipe)"

default SEED 42
default DEVICE auto
default STAGE all
default DATA_ROOT "$REPRO_DATA"
default QM9_RAW "$DATA_ROOT/qm9/raw"
CELL="$NOISE${LOSS:+-$LOSS}${GUIDE:+-$GUIDE}"
if [[ "$SMOKE" = 1 ]]; then default OUT "$REPRO_OUT/pdc/$DATASET/${CELL}_smoke"
else default OUT "$REPRO_OUT/pdc/$DATASET/$CELL"; fi
default FROM_RUN "$OUT"          # sample/time from the checkpoint of another run dir (shared models)

VARS="DATASET NOISE LOSS GUIDE STAGE OUT FROM_RUN DATA_ROOT SEED DEVICE SMOKE \
VERSION EPOCHS BATCH_SIZE N_LAYERS LR T GAMMA LAMBDA_MASK Q GUIDANCE COMPLIANCE_LOSS GAMMA_PDM \
BALANCE BALANCE_MODE BALANCE_CLIP PROJECTOR LOCALITY COND_PAIRING CKPT_EVERY MAX_NODES MAX_TRAIN NUM_WORKERS \
N_SAMPLES BACKTRACK TEMPERATURE K_MAX FINAL PD_MASK PD_MASK_HARD PD_MASK_STRENGTH PROPERTY \
SAMPLE_BATCH MAX_TARGETS SPLIT CKPT TIME_TARGETS TIME_BATCH QM9_RAW"

if [[ -n "${HELP:-}" ]]; then
    # shellcheck disable=SC2086
    show_help $VARS
    cat <<EOF

Notes (defaults above are for --dataset $DATASET --noise $NOISE: $PDC_STATUS):
  --noise      switch (edge switching, ours) | construct (ConStruct absorbing) | digress (DiGress marginal)
               | degswap (degree-preserving swaps, ours; untested recipe)
  --loss       grid axis, sets --version/--gamma/--compliance-loss:
               none (CE only) | bottleneck (soft, gamma 1) | legal (hard, legal-move) | pdm (TAGG's PDM)
  --guide      grid axis, sets --guidance/--pd-mask/--final:
               none | tam (TAGG's TAM; a different model) | mask (PD mask, constructive ending)
  --from-run   sample/time with <dir>/<ckpt> instead of <out>/<ckpt> (cells that share a model)
  --stage      prepare | train | sample | time | all  (prepare only does something for qm9)
  --smoke      tiny run (1 epoch, T 50, 2 layers, 32 train graphs, 3 targets x 2 samples)
  --version    hard (legal-move loss) | soft (gamma x bottleneck surrogate; gamma 0 = CE only)
  --final      auto (hard: constructive, soft: free) | constructive | free
  --pd-mask 1  PD-guided reverse chain; --pd-mask-hard 1 forbids distance-increasing moves
  --guidance   none | tam (TAGG's TAM denoiser; imports TAGG's code from baselines/tagg)
  --compliance-loss pdm   add TAGG's PDM loss (imports TAGG's code from baselines/tagg)
  --cond-pairing 1        also condition on the PD's birth-death pairing (not used by our best runs)
  --device     auto | cuda | cpu        --seed: our runs used 0
  Training resumes from <out>/last.ckpt when it exists.
  Outputs: <out>/last.ckpt, samples_<split>*.pkl, sample_metrics_<split>*.json, SAMPLES, timing.json
  Env vars: REPRO_DATA (data root, default datasets/), REPRO_OUT, REPRO_ENV_PREFIX, PDC_TAGG_ROOT
EOF
    exit 0
fi

export WANDB_MODE="${WANDB_MODE:-disabled}" MPLBACKEND="${MPLBACKEND:-Agg}"

if [[ "$DEVICE" = auto ]]; then
    DEVICE="$(device_default "$ENV_NAME")"
    [[ "$DEVICE" = cuda || "$DEVICE" = cpu ]] || die "could not detect the device (torch in env '$ENV_NAME'?)"
fi

case "$STAGE" in prepare|train|sample|time|all) ;; *) die "--stage must be prepare|train|sample|time|all" ;; esac
is_on() { [[ -n "${1:-}" && "$1" != 0 && "$1" != false ]]; }
want() { [[ "$STAGE" = all || "$STAGE" = "$1" ]]; }

log "pd_construct $DATASET noise=$NOISE ($PDC_STATUS) -> $OUT"
mkdir -p "$OUT"
# shellcheck disable=SC2086
save_config "$OUT" $VARS PDC_STATUS

PROC="$DATA_ROOT/$DATASET/processed"

# ---- prepare (qm9: typed molecules, DiGress's encoding, one target per distinct test PD)
if want prepare && [[ "$DATASET" = qm9 ]]; then
    if [[ -f "$PROC/types.json" ]]; then
        log "qm9 typed data present ($PROC/types.json): nothing to prepare"
    elif [[ -f "$PROC/train.pt" ]]; then
        die "$PROC/train.pt exists but has no types.json: it is an untyped QM9. pd_construct needs the typed
       split from pd_construct.prepare_qm9 --test-distinct-pd (same graphs, plus atom/bond labels).
       Rebuild it (prepare_data.sh) or point --data-root at a typed copy."
    else
        if [[ ! -f "$QM9_RAW/gdb9.sdf" || ! -f "$QM9_RAW/gdb9.sdf.csv" || ! -f "$QM9_RAW/uncharacterized.txt" ]]; then
            log "downloading QM9 raw files into $QM9_RAW (the files torch_geometric's QM9 uses)"
            mkdir -p "$QM9_RAW"
            command -v curl >/dev/null 2>&1 || die "curl not found; put gdb9.sdf, gdb9.sdf.csv, uncharacterized.txt in $QM9_RAW"
            curl -fL -o "$QM9_RAW/qm9.zip" https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/molnet_publish/qm9.zip
            (cd "$QM9_RAW" && unzip -o qm9.zip >/dev/null && rm -f qm9.zip)
            curl -fL -o "$QM9_RAW/uncharacterized.txt" https://ndownloader.figshare.com/files/3195404
        fi
        run_py "$ENV_NAME" -m pd_construct.prepare_qm9 --raw "$QM9_RAW" --out "$PROC" --test-distinct-pd
    fi
fi
[[ "$STAGE" = prepare ]] && exit 0

[[ -f "$PROC/train.pt" && -f "$PROC/test.pt" ]] \
    || die "no data at $PROC/{train,val,test}.pt: run  bash prepare_data.sh  (or set REPRO_DATA / --data-root)"
if [[ "$DATASET" = qm9 && ! -f "$PROC/types.json" ]]; then
    die "qm9 needs the typed split ($PROC/types.json): run  bash pd_diffusion/run_pdc.sh --dataset qm9 --stage prepare"
fi
if [[ "$GUIDANCE" = tam || "$COMPLIANCE_LOSS" = pdm ]]; then
    TAGG_DIR="${PDC_TAGG_ROOT:-$REPRO/baselines/tagg}"
    [[ -f "$TAGG_DIR/src/models/transformer_model.py" ]] \
        || die "guidance=tam / compliance-loss=pdm import TAGG's code from $TAGG_DIR/src (missing); set PDC_TAGG_ROOT"
fi

# ---- train
if want train; then
    TRAIN_ARGS=(--dataset "$DATASET" --data-root "$DATA_ROOT" --out "$OUT"
        --version "$VERSION" --noise "$NOISE" --projector "$PROJECTOR" --locality "$LOCALITY"
        --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --T "$T" --n-layers "$N_LAYERS" --lr "$LR"
        --gamma "$GAMMA" --guidance "$GUIDANCE" --gamma-pdm "$GAMMA_PDM" --lambda-mask "$LAMBDA_MASK"
        --balance "$BALANCE" --balance-mode "$BALANCE_MODE" --balance-clip "$BALANCE_CLIP" --q "$Q"
        --seed "$SEED" --max-nodes "$MAX_NODES" --max-train "$MAX_TRAIN" --ckpt-every "$CKPT_EVERY"
        --num-workers "$NUM_WORKERS" --device "$DEVICE")
    [[ "$COMPLIANCE_LOSS" = pdm ]] && TRAIN_ARGS+=(--compliance-loss pdm)
    if is_on "$COND_PAIRING"; then TRAIN_ARGS+=(--cond-pairing); else TRAIN_ARGS+=(--no-cond-pairing); fi
    run_py "$ENV_NAME" -m pd_construct.train "${TRAIN_ARGS[@]}"
fi

[[ "$FROM_RUN" = /* ]] || FROM_RUN="$PWD/$FROM_RUN"
CKPT_PATH="$FROM_RUN/$CKPT"
# sampling flags shared by sample and time
SAMPLE_COMMON=(--temperature "$TEMPERATURE" --k-max "$K_MAX" --backtrack "$BACKTRACK" --final "$FINAL"
    --pd-mask-strength "$PD_MASK_STRENGTH" --seed "$SEED" --device "$DEVICE")
[[ -n "$PROPERTY" ]] && SAMPLE_COMMON+=(--property "$PROPERTY")
if is_on "$PD_MASK" || is_on "$PD_MASK_HARD"; then SAMPLE_COMMON+=(--pd-mask); fi
if is_on "$PD_MASK_HARD"; then SAMPLE_COMMON+=(--pd-mask-hard); fi

# ---- sample (+ pd_construct's own evaluation: compliance, bottleneck, distinct graphs)
if want sample; then
    [[ -f "$CKPT_PATH" ]] || die "no checkpoint $CKPT_PATH: run --stage train first"
    STAMP="$OUT/.sample_start"; : > "$STAMP"
    run_py "$ENV_NAME" -m pd_construct.sample --run "$OUT" --ckpt "$CKPT_PATH" --dataset "$DATASET" \
        --data-root "$DATA_ROOT" --split "$SPLIT" --n-samples "$N_SAMPLES" --max-targets "$MAX_TARGETS" \
        --batch-size "$SAMPLE_BATCH" "${SAMPLE_COMMON[@]}"
    # sample.py names the file after its flags (samples_<split>[_n..][_bt..][_final][_T..].pkl): newest one
    PKL="$(ls -t "$OUT"/samples_"$SPLIT"*.pkl 2>/dev/null | head -1 || true)"
    [[ -n "$PKL" && ! "$STAMP" -nt "$PKL" ]] || die "sampling wrote no new samples_${SPLIT}*.pkl in $OUT"
    rm -f "$STAMP"
    PKL="$(cd "$(dirname "$PKL")" && pwd)/$(basename "$PKL")"
    printf '%s\n%s\n' "$PKL" "pdc_pkl" > "$OUT/SAMPLES"
    log "samples: $PKL (pointer in $OUT/SAMPLES)"
fi

# ---- time (one untimed warm-up in-process; synchronize + perf_counter; first TIME_TARGETS test PDs)
if want time; then
    [[ -f "$CKPT_PATH" ]] || die "no checkpoint $CKPT_PATH: run --stage train first"
    run_py "$ENV_NAME" -m pd_construct.time_sampling --run "$OUT" --ckpt "$CKPT_PATH" --dataset "$DATASET" \
        --data-root "$DATA_ROOT" --split "$SPLIT" --targets "$TIME_TARGETS" --n-samples "$N_SAMPLES" \
        --batch-size "$TIME_BATCH" "${SAMPLE_COMMON[@]}" --out "$OUT/timing.json"
fi

log "done: $OUT"
