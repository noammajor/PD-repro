#!/usr/bin/env bash
# run_tagg.sh -- TAGG baseline, PD-conditional arm: topology-aware discrete graph diffusion (PDM loss +
# TAM attention bias), sampled conditioned on each test graph's persistence landscape and node count.
# train -> sample -> time
#
# Usage: bash baselines/run_tagg.sh --dataset <name> [--flag value ...]
#
# Examples:
#   bash baselines/run_tagg.sh --dataset comm20          # our best settings (baselines/config/tagg.sh)
#   bash baselines/run_tagg.sh --dataset comm20 --smoke  # tiny CPU run, checks the plumbing
#   bash baselines/run_tagg.sh --dataset tree --dry-run  # print the python commands only
#   bash baselines/run_tagg.sh --dataset planar --help   # every flag with its planar default
#
# Code: baselines/tagg (TAGG with our additions). Env: tagg (baselines/envs/tagg.yml). Data:
# $REPRO_DATA/baselines/<ds>/tagg (the shared split in TAGG's format, landscapes L=4, S=16), built on
# first use by baselines/prepare_baseline_data.sh.
#
# Stages (--stage all = train, sample, time):
#   train   python src/main.py +experiment=<ds> <hyper-parameters>: trains (resumes from the newest
#           last*.ckpt under <out>/checkpoints/), then TAGG's own unconditional test (mean landscape
#           over the training graphs) -> <out>/checkpoints/<ds>/last*.ckpt, generated_adjs_uncond.npz,
#           metrics_uncond.txt
#   sample  the PD-conditional arm on the same checkpoint, --cond-samples samples per test graph, each
#           conditioned on that graph's landscape and node count -> <out>/generated_adjs_cond.npz
#           (graph-major: sample j belongs to test graph j // k), metrics_cond.txt.
#           Writes <out>/SAMPLES ("<path> tagg_npz").
#   time    src/repro_time_tagg.py: 1 untimed warm-up, then --time-batches calls of --time-batch
#           PD-conditional samples, CUDA-synchronised perf_counter -> <out>/timing.json.
set -euo pipefail
source "$(dirname "$0")/../common/common.sh"
source "$REPRO/baselines/config/tagg.sh"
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

# ---- tiny settings for --smoke (before the config, so they win over it; flags still win) ----
# 1 epoch, 8 test samples, and the tiny network of configs/experiment/debug.yaml
if [[ "${SMOKE:-0}" == 1 ]]; then
    default EPOCHS 1;  default BATCH_SIZE 16;  default CHECK_VAL_EVERY 1;  default SAMPLE_EVERY_VAL 1000
    default N_LAYERS 2;  default DIFFUSION_STEPS 20;  default NUMBER_CHAIN_STEPS 10
    default MLP_X 17; default MLP_E 18; default MLP_Y 19
    default DX 20; default DE 21; default DY 22; default N_HEAD 5; default FF_X 23; default FF_E 24; default FF_Y 25
    default SAMPLES_TO_GENERATE 4;  default SAMPLES_TO_SAVE 2
    default FINAL_SAMPLES 8;  default FINAL_SAVE 8;  default FINAL_CHAINS 1
    default COND_SAMPLES 1
    default TIME_BATCH 4;  default TIME_BATCHES 1
    default OUT "$REPRO_OUT/tagg/$DATASET/smoke"
fi

tagg_defaults "$DATASET"

# ---- run-level defaults ----
default SEED 42                    # our TAGG runs were not seeded; this seeds Lightning (+train.seed)
default DEVICE auto
default OUT "$REPRO_OUT/tagg/$DATASET"
default STAGE all
default RESUME auto                # auto: continue the newest <out>/checkpoints/*/last*.ckpt | 0: start over
default EXTRA_OVERRIDES ""         # any other hydra overrides, quoted, e.g. "train.clip_grad=1.0"
default DRY_RUN 0

VARS="DATASET SEED DEVICE OUT STAGE SMOKE BEST_RUN
      EPOCHS BATCH_SIZE LR WEIGHT_DECAY TRANSITION NOISE_SCHEDULE DIFFUSION_STEPS N_LAYERS EXTRA_FEATURES
      MLP_X MLP_E MLP_Y DX DE DY DV N_HEAD FF_X FF_E FF_Y ALPHA_1 PDM_WEIGHT
      CHECK_VAL_EVERY SAMPLE_EVERY_VAL SAMPLES_TO_GENERATE SAMPLES_TO_SAVE
      FINAL_SAMPLES FINAL_SAVE FINAL_CHAINS NUMBER_CHAIN_STEPS COND_SAMPLES
      RESUME EXTRA_OVERRIDES TIME_BATCH TIME_BATCHES DRY_RUN"
VARS=$(echo $VARS)

if [[ -n "${HELP:-}" ]]; then
    # shellcheck disable=SC2086
    show_help $VARS
    cat <<EOF

Notes:
  --alpha-1 / --pdm-weight   L = L_CE^V + alpha_1 L_CE^E + pdm_weight L_PDM (model.lambda_train[0], model.use_pdm_loss)
  --final-samples     samples of TAGG's unconditional test after training (mean landscape)
  --cond-samples      samples per shared test graph in the PD-conditional arm (--stage sample)
  --stage             train | sample | time | all
  --device auto       = cuda if torch sees a GPU, else cpu (cpu hides the GPUs: CUDA_VISIBLE_DEVICES="")
  --smoke             tiny settings (1 epoch, 2 layers, 20 diffusion steps) under <out>/smoke
  --dry-run           print the python commands (and data preparation) without running anything
  --best-run          informational only: which of our runs these defaults come from
  Env vars with the same upper-case names work too (flag wins). Data root: \$REPRO_DATA.
EOF
    exit 0
fi

case "$STAGE" in all|train|sample|time) ;; *) die "--stage must be train|sample|time|all, got '$STAGE'" ;; esac
[[ -f "$REPRO_DATA/$DATASET/processed/test.pt" ]] || [[ "$DRY_RUN" == 1 ]] || \
    die "no $REPRO_DATA/$DATASET/processed/test.pt -- run  bash prepare_data.sh  (or set REPRO_DATA)"

CODE="$REPRO/baselines/tagg"
DATA_DIR="$REPRO_DATA/baselines/$DATASET/tagg"
export WANDB_MODE=disabled HYDRA_FULL_ERROR=1 MPLBACKEND=Agg

# py <log|-> <python args...> : run in the tagg env from src/ (or only print it with --dry-run)
py() {
    local logf="$1"; shift
    if [[ "$DRY_RUN" == 1 ]]; then
        printf '[dry-run] cd %q && PYTHONPATH=%q python' "$CODE/src" "$REPRO_PYTHONPATH"; printf ' %q' "$@"; printf '\n'
    elif [[ "$logf" == - ]]; then
        ( cd "$CODE/src" && run_py "$ENV" "$@" )
    else
        ( cd "$CODE/src" && run_py "$ENV" "$@" ) 2>&1 | tee "$logf"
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
GPUS=1
if [[ "$DEVICE" == cpu ]]; then
    export CUDA_VISIBLE_DEVICES=""; GPUS=0
elif [[ "$DEVICE" == cuda && -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES=0
fi

if [[ "$DRY_RUN" == 1 ]]; then
    log "TAGG $DATASET -> $OUT (stage $STAGE, device $DEVICE) -- dry run: nothing is executed"
else
    mkdir -p "$OUT"
    OUT="$(cd "$OUT" && pwd)"
    # shellcheck disable=SC2086
    save_config "$OUT" $VARS
    log "TAGG $DATASET -> $OUT (stage $STAGE, device $DEVICE)"
fi

# ---- data: TAGG's data dir on the shared split, built once ----
if [[ ! -f "$DATA_DIR/processed/test.pt" ]]; then
    if [[ "$DRY_RUN" == 1 ]]; then
        echo "[dry-run] bash $REPRO/baselines/prepare_baseline_data.sh --only tagg $DATASET"
    else
        bash "$REPRO/baselines/prepare_baseline_data.sh" --only tagg "$DATASET"
    fi
fi

# ---- orca (orbit MMD) is a C++ binary: compile it for this machine once ----
ORCA_DIR="$CODE/src/analysis/orca"
if [[ ! -x "$ORCA_DIR/orca" ]]; then
    CXX_BIN="${CXX:-$(command -v g++ || command -v c++ || echo g++)}"
    if [[ "$DRY_RUN" == 1 ]]; then echo "[dry-run] $CXX_BIN -O2 -std=c++11 -o $ORCA_DIR/orca $ORCA_DIR/orca.cpp"
    else "$CXX_BIN" -O2 -std=c++11 -o "$ORCA_DIR/orca" "$ORCA_DIR/orca.cpp" || die "could not compile $ORCA_DIR/orca.cpp"; fi
fi

# ---- hydra overrides: the hyper-parameters, identical for train / sample (test_only rebuilds the net) ----
HP=("+experiment=$DATASET" general.wandb=disabled "general.gpus=$GPUS"
    "train.n_epochs=$EPOCHS" "train.batch_size=$BATCH_SIZE" "train.lr=$LR" "train.weight_decay=$WEIGHT_DECAY"
    "++train.seed=$SEED"
    "model.transition=$TRANSITION" "model.diffusion_noise_schedule=$NOISE_SCHEDULE"
    "model.diffusion_steps=$DIFFUSION_STEPS" "model.n_layers=$N_LAYERS" "model.extra_features=$EXTRA_FEATURES"
    "model.hidden_mlp_dims.X=$MLP_X" "model.hidden_mlp_dims.E=$MLP_E" "model.hidden_mlp_dims.y=$MLP_Y"
    "model.hidden_dims.dx=$DX" "model.hidden_dims.de=$DE" "model.hidden_dims.dy=$DY" "model.hidden_dims.dv=$DV"
    "model.hidden_dims.n_head=$N_HEAD" "model.hidden_dims.dim_ffX=$FF_X" "model.hidden_dims.dim_ffE=$FF_E"
    "model.hidden_dims.dim_ffy=$FF_Y" "model.lambda_train=[$ALPHA_1,0]" "model.use_pdm_loss=$PDM_WEIGHT"
    "general.check_val_every_n_epochs=$CHECK_VAL_EVERY" "general.sample_every_val=$SAMPLE_EVERY_VAL"
    "general.samples_to_generate=$SAMPLES_TO_GENERATE" "general.samples_to_save=$SAMPLES_TO_SAVE"
    "general.final_model_samples_to_generate=$FINAL_SAMPLES" "general.final_model_samples_to_save=$FINAL_SAVE"
    "general.final_model_chains_to_save=$FINAL_CHAINS" "general.number_chain_steps=$NUMBER_CHAIN_STEPS"
    "dataset.datadir='$DATA_DIR/'")
if [[ -n "$EXTRA_OVERRIDES" ]]; then
    read -r -a _extra <<< "$EXTRA_OVERRIDES"
    HP+=("${_extra[@]}")
fi
latest_ckpt() { ls -t "$OUT"/checkpoints/*/last*.ckpt 2>/dev/null | head -1 || true; }
# TAGG's sampling metrics always write generated_adjs.npz into the run dir: keep each arm's under its name
keep_arm() {
    local arm="$1" logf="$2"
    [[ "$DRY_RUN" == 1 ]] && { echo "[dry-run] mv $OUT/generated_adjs.npz $OUT/generated_adjs_$arm.npz"; return 0; }
    [[ -f "$OUT/generated_adjs.npz" ]] || die "TAGG wrote no $OUT/generated_adjs.npz ($arm arm)"
    mv "$OUT/generated_adjs.npz" "$OUT/generated_adjs_$arm.npz"
    { grep "Sampling statistics" "$logf" || true; } | tail -1 > "$OUT/metrics_$arm.txt"
    log "$arm arm: $(cat "$OUT/metrics_$arm.txt")"
}
want() { [[ "$STAGE" == all || "$STAGE" == "$1" ]]; }

# ------------------------------------------------------------------------------------- train
if want train; then
    CMD_NOW="main.py ${HP[*]}"
    if [[ "$RESUME" == 0 && "$DRY_RUN" != 1 ]]; then
        rm -rf "$OUT/checkpoints" "$OUT/TRAINED" "$OUT/train_cmd.txt"
    elif [[ -f "$OUT/train_cmd.txt" && "$(cat "$OUT/train_cmd.txt")" != "$CMD_NOW" ]]; then
        die "$OUT holds a run trained with other settings (see $OUT/train_cmd.txt). Use another --out, or --resume 0 to start over."
    fi
    if [[ -f "$OUT/TRAINED" && -n "$(latest_ckpt)" ]]; then
        log "train: $OUT/TRAINED exists (same settings) -> skipping; --resume 0 retrains"
    else
        TRAIN_ARGS=(main.py "${HP[@]}" "general.name=$DATASET" "hydra.run.dir='$OUT'")
        CKPT="$(latest_ckpt)"
        if [[ -n "$CKPT" ]]; then
            log "train: resuming from $CKPT"
            TRAIN_ARGS+=("general.resume='$CKPT'")
        fi
        [[ "$DRY_RUN" == 1 ]] || echo "$CMD_NOW" > "$OUT/train_cmd.txt"
        py "$OUT/train_uncond.log" "${TRAIN_ARGS[@]}"
        keep_arm uncond "$OUT/train_uncond.log"
        [[ "$DRY_RUN" == 1 ]] || date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/TRAINED"
    fi
fi

# ------------------------------------------------------------------------------------ sample
if want sample; then
    CKPT="$(latest_ckpt)"
    if [[ -z "$CKPT" ]]; then
        [[ "$DRY_RUN" == 1 ]] || die "no last*.ckpt under $OUT/checkpoints -- run --stage train first"
        CKPT="$OUT/checkpoints/$DATASET/last.ckpt"
    fi
    # test_only makes main.py chdir into the run dir, so the samples land next to the unconditional ones;
    # hydra.run.dir keeps this run's .hydra/ from replacing the training config
    py "$OUT/test_cond.log" main.py "${HP[@]}" "general.test_only='$CKPT'" "general.conditional_sampling=True" \
        "general.cond_samples_per_graph=$COND_SAMPLES" "general.name=${DATASET}_cond" \
        "hydra.run.dir='$OUT/hydra_cond'"
    keep_arm cond "$OUT/test_cond.log"
    if [[ "$DRY_RUN" != 1 ]]; then
        echo "$OUT/generated_adjs_cond.npz tagg_npz" > "$OUT/SAMPLES"
        log "samples: $OUT/generated_adjs_cond.npz (tagg_npz, $COND_SAMPLES per test graph, graph-major) -> $OUT/SAMPLES"
    fi
fi

# -------------------------------------------------------------------------------------- time
if want time; then
    [[ -n "$(latest_ckpt)" || "$DRY_RUN" == 1 ]] || die "no last*.ckpt under $OUT/checkpoints -- run --stage train first"
    py "$OUT/time.log" repro_time_tagg.py --run "$OUT" --dataset "$DATASET" --pd-data-root "$REPRO_DATA" \
        --batch "$TIME_BATCH" --batches "$TIME_BATCHES" --seed "$SEED" --device "$DEVICE" --out "$OUT/timing.json"
    [[ "$DRY_RUN" == 1 ]] || log "timing -> $OUT/timing.json"
fi

log "done: $OUT"
