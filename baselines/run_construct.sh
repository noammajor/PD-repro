#!/usr/bin/env bash
# run_construct.sh -- ConStruct, unconditional baseline (--variant tagg = ConStruct + TAGG's module:
# PDM loss + TAM bias). run_digress.sh runs this same script for DiGress. train -> sample -> time
#
# Usage: bash baselines/run_construct.sh --dataset <name> [--variant plain|tagg] [--flag value ...]
#
# Examples:
#   bash baselines/run_construct.sh --dataset comm20                 # our best settings (baselines/config/construct.sh)
#   bash baselines/run_construct.sh --dataset planar --variant tagg  # the other variant
#   bash baselines/run_construct.sh --dataset comm20 --smoke         # tiny CPU run, checks the plumbing
#   bash baselines/run_construct.sh --dataset sbm --dry-run          # print the python commands only
#   bash baselines/run_construct.sh --dataset tree --help            # every flag with its tree default
#
# Code: baselines/construct_digress (train_{construct,digress}[_tagg].py drivers, hydra configs/, the
# ConStruct package). Env: tagg (baselines/envs/tagg.yml). Data: $REPRO_DATA/baselines/<ds>/construct
# (the shared split in ConStruct's format, plus persistence landscapes mu_*.npy), built on first use
# by baselines/prepare_baseline_data.sh.
#
# Stages (--stage all = train, sample, time):
#   train   python train_<method>[_tagg].py <experiment>=<ds> <hyper-parameters> ->
#           <out>/checkpoints/<name>/{last,epoch=*}.ckpt (5 lowest val NLL), train_timing.json.
#           Resumes from last.ckpt when present.
#   sample  the driver's own test protocol: the --val-scan-topk lowest-NLL checkpoints are sampled
#           on val, the one with the best mean MMD is tested with --n-test-seeds seeds
#           (0, 1000, ...) x |test| graphs -> <out>/test/seed=*/generated_samples_rank0.txt.
#           All seeds concatenated -> <out>/generated_samples_rank0.txt.
#           --variant tagg: graph i of each seed is conditioned on test graph i (node count + mu).
#           Writes <out>/SAMPLES ("<path> digress_txt").
#   time    repro_time_sampling.py: loads the tested checkpoint, 1 untimed warm-up sample_batch,
#           then --time-batches calls of --time-batch graphs, CUDA-synchronised perf_counter
#           -> <out>/timing.json.
set -euo pipefail
source "$(dirname "$0")/../common/common.sh"

METHOD="${REPRO_BASELINE_METHOD:-construct}"
case "$METHOD" in construct|digress) ;; *) die "REPRO_BASELINE_METHOD must be construct or digress" ;; esac
source "$REPRO/baselines/config/construct.sh"
[[ "$METHOD" == digress ]] && source "$REPRO/baselines/config/digress.sh"
parse_flags "$@"

ENV=tagg
DATASETS_ALL="comm20 enzymes planar sbm tree lobster qm9"
if [[ -z "${DATASET:-}" ]]; then
    if [[ -n "${HELP:-}" ]]; then
        HELP_NOTE="(no --dataset given: comm20 shown; use --dataset <name> --help for another dataset)"
        DATASET=comm20
    else
        die "--dataset is required (one of: $DATASETS_ALL). See --help."
    fi
fi
case " $DATASETS_ALL " in *" $DATASET "*) ;; *) die "unknown dataset '$DATASET' (one of: $DATASETS_ALL)" ;; esac

"${METHOD}_default_variant" "$DATASET"
case "$VARIANT" in plain|tagg) ;; *) die "--variant must be plain or tagg, got '$VARIANT'" ;; esac

# ---- tiny settings for --smoke (before the config, so they win over it; flags still win) ----
if [[ "${SMOKE:-0}" == 1 ]]; then
    default EPOCHS 2;  default BATCH_SIZE 16;  default CHECK_VAL_EVERY 1
    default N_LAYERS 2;  default DIFFUSION_STEPS 20;  default NUMBER_CHAIN_STEPS 10
    default MLP_X 16; default MLP_E 8; default MLP_Y 16
    default DX 16; default DE 8; default DY 8; default N_HEAD 2; default FF_X 16; default FF_E 8; default FF_Y 16
    default N_TEST_SEEDS 1;  default VAL_SCAN_TOPK 1
    default FINAL_SAVE 0;  default FINAL_CHAINS 0
    default TIME_BATCH 4;  default TIME_BATCHES 1
    default OUT "$REPRO_OUT/$METHOD/$DATASET/$VARIANT/smoke"
fi

"${METHOD}_defaults" "$DATASET" "$VARIANT"

# ---- run-level defaults ----
default SEED 0                     # train.seed of our runs (their config default)
default DEVICE auto
default OUT "$REPRO_OUT/$METHOD/$DATASET/$VARIANT"
default STAGE all
default RESUME auto                # auto: continue <out>/checkpoints/<name>/last.ckpt | 0: start over
default FINAL_SAVE 20              # graphs drawn as png at test (visualisation only)
default FINAL_CHAINS 10            # chains saved as gif at test, plain variant only (visualisation only)
default EXTRA_OVERRIDES ""         # any other hydra overrides, quoted, e.g. "train.clip_grad=1.0"
default DRY_RUN 0

VARS="DATASET VARIANT SEED DEVICE OUT STAGE SMOKE BEST_RUN
      EPOCHS BATCH_SIZE LR WEIGHT_DECAY TRANSITION DIFFUSION_STEPS N_LAYERS
      MLP_X MLP_E MLP_Y DX DE DY N_HEAD FF_X FF_E FF_Y LAMBDA_TRAIN REV_PROJ PDM_WEIGHT TAM_MU_DIM
      CHECK_VAL_EVERY NUMBER_CHAIN_STEPS RESUME EXTRA_OVERRIDES
      N_TEST_SEEDS VAL_SCAN_TOPK FINAL_SAVE FINAL_CHAINS TIME_BATCH TIME_BATCHES DRY_RUN"
VARS=$(echo $VARS)

if [[ -n "${HELP:-}" ]]; then
    [[ "$METHOD" == digress ]] && HELP_HEADER="$REPRO/baselines/run_digress.sh"
    # shellcheck disable=SC2086
    show_help $VARS
    cat <<EOF

Notes:
  --variant           plain = $METHOD alone | tagg = + TAGG module (PDM loss weight --pdm-weight, TAM bias,
                      conditioned on each test graph's mu at test). Default = what our best run used.
  --stage             train | sample | time | all
  --device auto       = cuda if torch sees a GPU, else cpu (cpu hides the GPUs: CUDA_VISIBLE_DEVICES="")
  --smoke             tiny settings (2 epochs, 2 layers, 20 diffusion steps) under <out>/smoke
  --dry-run           print the python commands (and data preparation) without running anything
  --best-run          informational only: which of our runs these defaults come from
  Env vars with the same upper-case names work too (flag wins). Data root: \$REPRO_DATA.
EOF
    exit 0
fi

case "$STAGE" in all|train|sample|time) ;; *) die "--stage must be train|sample|time|all, got '$STAGE'" ;; esac
[[ -f "$REPRO_DATA/$DATASET/processed/test.pt" ]] || [[ "$DRY_RUN" == 1 ]] || \
    die "no $REPRO_DATA/$DATASET/processed/test.pt -- run  bash prepare_data.sh  (or set REPRO_DATA)"

CODE="$REPRO/baselines/construct_digress"
DATA_DIR="$REPRO_DATA/baselines/$DATASET/construct"
if [[ "$VARIANT" == tagg ]]; then
    DRIVER="train_${METHOD}_tagg"; EXP_GROUP="${METHOD}_tagg_experiment"; RUN_NAME="${METHOD}_${DATASET}_tagg"
    case "$METHOD" in construct) CONFIG_NAME=config_tagg ;; digress) CONFIG_NAME=config_digress_tagg ;; esac
else
    DRIVER="train_${METHOD}"; EXP_GROUP="${METHOD}_experiment"; RUN_NAME="${METHOD}_${DATASET}"
    case "$METHOD" in construct) CONFIG_NAME=config ;; digress) CONFIG_NAME=config_digress ;; esac
fi

export WANDB_MODE=disabled HYDRA_FULL_ERROR=1 MPLBACKEND=Agg

# py <log|-> <python args...> : run in the tagg env from the code dir (or only print it with --dry-run)
py() {
    local logf="$1"; shift
    if [[ "$DRY_RUN" == 1 ]]; then
        printf '[dry-run] cd %q && PYTHONPATH=%q python' "$CODE" "$REPRO_PYTHONPATH"; printf ' %q' "$@"; printf '\n'
    elif [[ "$logf" == - ]]; then
        ( cd "$CODE" && run_py "$ENV" "$@" )
    else
        ( cd "$CODE" && run_py "$ENV" "$@" ) 2>&1 | tee "$logf"
    fi
}

# ---- device, env prefix (libgomp: torch's own copy breaks graph_tool unless conda's is preloaded) ----
if [[ "$DRY_RUN" != 1 ]]; then
    PROBE="$(run_py "$ENV" -c 'import sys, torch; print(sys.prefix); print("cuda" if torch.cuda.is_available() else "cpu")' | tail -2)"
    ENV_SYS_PREFIX="$(echo "$PROBE" | head -1)"; HAVE="$(echo "$PROBE" | tail -1)"
    [[ "$DEVICE" == auto ]] && DEVICE="$HAVE"
    [[ "$DEVICE" == cuda && "$HAVE" != cuda ]] && die "--device cuda, but torch in env '$ENV' sees no GPU"
    if [[ "$(uname -s)" == Linux && -f "$ENV_SYS_PREFIX/lib/libgomp.so.1" ]]; then
        export LD_PRELOAD="$ENV_SYS_PREFIX/lib/libgomp.so.1${LD_PRELOAD:+:$LD_PRELOAD}"
    fi
fi
if [[ "$DEVICE" == cpu ]]; then
    export CUDA_VISIBLE_DEVICES=""
elif [[ "$DEVICE" == cuda && -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES=0         # the driver uses every visible GPU (DDP); our runs used one
fi

if [[ "$DRY_RUN" == 1 ]]; then
    log "$METHOD ($VARIANT) $DATASET -> $OUT (stage $STAGE, device $DEVICE) -- dry run: nothing is executed"
else
    mkdir -p "$OUT"
    OUT="$(cd "$OUT" && pwd)"
    # shellcheck disable=SC2086
    save_config "$OUT" $VARS
    log "$METHOD ($VARIANT) $DATASET -> $OUT (stage $STAGE, device $DEVICE)"
fi

# ---- data: the shared split as ConStruct's data dir (+ mu_*.npy), built once ----
if [[ ! -f "$DATA_DIR/processed/mu_mean.npy" ]]; then
    if [[ "$DRY_RUN" == 1 ]]; then
        echo "[dry-run] bash $REPRO/baselines/prepare_baseline_data.sh --only construct $DATASET"
    else
        bash "$REPRO/baselines/prepare_baseline_data.sh" --only construct "$DATASET"
    fi
fi

# ---- orca (orbit MMD) is a C++ binary: compile it for this machine once ----
ORCA_DIR="$CODE/baselines/ConStruct/ConStruct/analysis/orca"
if [[ ! -x "$ORCA_DIR/orca" ]]; then
    CXX_BIN="${CXX:-$(command -v g++ || command -v c++ || echo g++)}"
    if [[ "$DRY_RUN" == 1 ]]; then echo "[dry-run] $CXX_BIN -O2 -std=c++11 -o $ORCA_DIR/orca $ORCA_DIR/orca.cpp"
    else "$CXX_BIN" -O2 -std=c++11 -o "$ORCA_DIR/orca" "$ORCA_DIR/orca.cpp" || die "could not compile $ORCA_DIR/orca.cpp"; fi
fi

# ---- hydra overrides: the hyper-parameters, identical for train / sample / time ----
HP=("$EXP_GROUP=$DATASET" "general.name=$RUN_NAME" general.wandb=disabled
    "train.n_epochs=$EPOCHS" "train.batch_size=$BATCH_SIZE" "train.lr=$LR" "train.weight_decay=$WEIGHT_DECAY"
    "train.seed=$SEED"
    "model.transition=$TRANSITION" "model.diffusion_steps=$DIFFUSION_STEPS" "model.n_layers=$N_LAYERS"
    "model.hidden_mlp_dims.X=$MLP_X" "model.hidden_mlp_dims.E=$MLP_E" "model.hidden_mlp_dims.y=$MLP_Y"
    "model.hidden_dims.dx=$DX" "model.hidden_dims.de=$DE" "model.hidden_dims.dy=$DY"
    "model.hidden_dims.n_head=$N_HEAD" "model.hidden_dims.dim_ffX=$FF_X" "model.hidden_dims.dim_ffE=$FF_E"
    "model.hidden_dims.dim_ffy=$FF_Y" "model.lambda_train=$LAMBDA_TRAIN" "model.rev_proj=$REV_PROJ"
    "general.check_val_every_n_epochs=$CHECK_VAL_EVERY" "general.number_chain_steps=$NUMBER_CHAIN_STEPS"
    "general.final_model_samples_to_save=$FINAL_SAVE" "general.final_model_chains_to_save=$FINAL_CHAINS"
    "dataset.datadir='$DATA_DIR'")
if [[ "$VARIANT" == tagg ]]; then
    HP+=("++model.use_pdm=True" "++model.alpha_2=$PDM_WEIGHT" "++model.use_tam=True" "++model.tam_mu_dim=$TAM_MU_DIM")
fi
if [[ -n "$EXTRA_OVERRIDES" ]]; then
    read -r -a _extra <<< "$EXTRA_OVERRIDES"
    HP+=("${_extra[@]}")
fi
CKPT_DIR="$OUT/checkpoints/$RUN_NAME"
want() { [[ "$STAGE" == all || "$STAGE" == "$1" ]]; }

# ------------------------------------------------------------------------------------- train
if want train; then
    CMD_NOW="$DRIVER ${HP[*]}"
    if [[ "$RESUME" == 0 && "$DRY_RUN" != 1 ]]; then
        rm -rf "$CKPT_DIR" "$OUT/TRAINED" "$OUT/train_cmd.txt"
    elif [[ -f "$OUT/train_cmd.txt" && "$(cat "$OUT/train_cmd.txt")" != "$CMD_NOW" ]]; then
        die "$OUT holds a run trained with other settings (see $OUT/train_cmd.txt). Use another --out, or --resume 0 to start over."
    fi
    if [[ -f "$OUT/TRAINED" && -f "$CKPT_DIR/last.ckpt" ]]; then
        log "train: $OUT/TRAINED exists (same settings) -> skipping; --resume 0 retrains"
    else
        TRAIN_ARGS=("$DRIVER.py" "${HP[@]}" "hydra.run.dir='$OUT'")
        if [[ -f "$CKPT_DIR/last.ckpt" ]]; then
            log "train: resuming from $CKPT_DIR/last.ckpt"
            TRAIN_ARGS+=("general.resume='$CKPT_DIR/last.ckpt'")
        fi
        [[ "$DRY_RUN" == 1 ]] || echo "$CMD_NOW" > "$OUT/train_cmd.txt"
        py "$OUT/train.log" "${TRAIN_ARGS[@]}"
        [[ "$DRY_RUN" == 1 ]] || date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/TRAINED"
    fi
fi

# ------------------------------------------------------------------------------------ sample
if want sample; then
    [[ -f "$CKPT_DIR/last.ckpt" || "$DRY_RUN" == 1 ]] || die "no $CKPT_DIR/last.ckpt -- run --stage train first"
    # the driver evaluates the checkpoints of the directory of general.test_only (top-k by val NLL)
    py "$OUT/sample.log" "$DRIVER.py" "${HP[@]}" "general.test_only='$CKPT_DIR/last.ckpt'" \
        "++general.n_test_seeds=$N_TEST_SEEDS" "++general.val_scan_topk=$VAL_SCAN_TOPK" \
        "hydra.run.dir='$OUT'" "hydra.output_subdir=.hydra_sample"
    SAMPLE_FILE="$OUT/generated_samples_rank0.txt"
    if [[ "$DRY_RUN" == 1 ]]; then
        echo "[dry-run] cat $OUT/test/seed={0..$(( (N_TEST_SEEDS - 1) * 1000 ))}/generated_samples_rank0.txt > $SAMPLE_FILE"
    else
        : > "$SAMPLE_FILE"
        s=0
        while [[ $s -lt $N_TEST_SEEDS ]]; do
            f="$OUT/test/seed=$(( s * 1000 ))/generated_samples_rank0.txt"
            [[ -f "$f" ]] || die "the test wrote no $f"
            cat "$f" >> "$SAMPLE_FILE"
            s=$(( s + 1 ))
        done
        echo "$SAMPLE_FILE digress_txt" > "$OUT/SAMPLES"
        log "samples: $SAMPLE_FILE (digress_txt, $N_TEST_SEEDS seed(s) x |test|) -> $OUT/SAMPLES"
    fi
fi

# -------------------------------------------------------------------------------------- time
if want time; then
    # the checkpoint the test picked (seed_aggregate.json "best_ckpt"), else the newest epoch / last
    CKPT=""
    if [[ -f "$OUT/test/seed_aggregate.json" ]]; then
        CKPT="$(sed -n 's/.*"best_ckpt": *"\([^"]*\)".*/\1/p' "$OUT/test/seed_aggregate.json" | head -1)"
        [[ -f "$CKPT" ]] || CKPT=""
    fi
    [[ -n "$CKPT" ]] || CKPT="$(ls -t "$CKPT_DIR"/epoch=*.ckpt 2>/dev/null | head -1 || true)"
    [[ -n "$CKPT" ]] || CKPT="$CKPT_DIR/last.ckpt"
    [[ -f "$CKPT" || "$DRY_RUN" == 1 ]] || die "no checkpoint under $CKPT_DIR -- run --stage train first"
    py "$OUT/time.log" repro_time_sampling.py --config-name "$CONFIG_NAME" "${HP[@]}" \
        "++timing.driver=$DRIVER" "++timing.method=$METHOD" "++timing.ckpt='$CKPT'" \
        "++timing.batch=$TIME_BATCH" "++timing.batches=$TIME_BATCHES" "++timing.seed=$SEED" \
        "++timing.out='$OUT/timing.json'" "hydra.run.dir='$OUT/timing_run'" "hydra.output_subdir=null"
    [[ "$DRY_RUN" == 1 ]] || log "timing -> $OUT/timing.json"
fi

log "done: $OUT"
