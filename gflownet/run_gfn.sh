#!/usr/bin/env bash
# run_gfn.sh -- PD-GFN: a GFlowNet (trajectory balance) that builds a graph edge by edge under the PD
# masks, so that its degree-filtration persistence diagram matches the target. train -> sample -> time
#
# Usage: bash gflownet/run_gfn.sh --dataset <comm20|enzymes|planar|sbm|tree|lobster|qm9> [--flag value ...]
#
# Examples:
#   bash gflownet/run_gfn.sh --dataset comm20          # our best settings for comm20 (gflownet/config/gfn.sh)
#   bash gflownet/run_gfn.sh --dataset comm20 --smoke  # tiny CPU run, checks the plumbing
#   bash gflownet/run_gfn.sh --dataset sbm --stage sample --n-samples 20
#   bash gflownet/run_gfn.sh --dataset qm9 --help      # every flag with its qm9 default
#
# Stages (--stage all = train, sample, time):
#   train   python -m topo_gfn.train   -> <out>/ckpt.pt, history.json, scorer.json
#           Re-running resumes from <out>/ckpt.pt (same settings) or skips a finished run;
#           --resume 0 starts over.
#   sample  python -m topo_gfn.sample  -> <out>/samples_<split>[_n<T>][_s<N>].pkl (+ metrics json, pngs)
#           qm9: atoms and bonds are then labelled by pd_construct.labeler (--labeler gt, trained once
#           into <out>/labeler_qm9_gt_d256_l6/) -> samples_<split>_labeled_gt.pkl
#           Writes <out>/SAMPLES ("<path> <format>", format gfn_pkl | gfn_labeled_pkl).
#   time    python -m topo_gfn.time_to_k --method gfn: one untimed warm-up rollout, then rollouts one
#           at a time (CUDA-synchronised perf_counter) on the first --time-targets PDs of the split
#           until --time-k compliant graphs each -> <out>/timing.json, with seconds_per_sample =
#           generation seconds / attempts (failed attempts included). qm9: structure generation only
#           (the labeller is not timed).
set -euo pipefail
source "$(dirname "$0")/../common/common.sh"
source "$REPRO/gflownet/config/gfn.sh"
parse_flags "$@"

ENV=pdgraph
DATASETS_ALL="comm20 enzymes planar sbm tree lobster qm9"
if [[ -z "${DATASET:-}" ]]; then
    if [[ -n "${HELP:-}" ]]; then
        HELP_NOTE="(no --dataset given: comm20 shown; use --dataset <name> --help for another dataset)"
        DATASET=comm20
    else
        die "--dataset is required (one of: $DATASETS_ALL). See --help."
    fi
fi

# ---- tiny settings for --smoke (before the config, so they win over it; flags still win) ----
if [[ "${SMOKE:-0}" == 1 ]]; then
    default EPOCHS 2;  default WARMUP 1;  default BC_PASSES 1;  default ROLLOUTS 1
    default BATCH_SIZE 16;  default NUM_EMB 32;  default NUM_LAYERS 2;  default PD_EMB 16
    default CKPT_EVERY 1
    default N_SAMPLES 2
    default TIME_TARGETS 2;  default TIME_MAX_SECONDS 5;  default TIME_MAX_ATTEMPTS 20
    case "$DATASET" in
      comm20|lobster) ;;                                   # 64 train targets: keep them all
      *) default SINGLE_TARGET 0 ;;                        # one train target: seconds per epoch
    esac
    # qm9's labeller needs every test target; elsewhere sample only a few
    [[ "$DATASET" == qm9 ]] || default SAMPLE_TARGETS 4
    default LABELER_EPOCHS 1;  default LABELER_D 32;  default LABELER_LAYERS 2;  default LABELER_LIMIT 512
    default OUT "$REPRO_OUT/gfn/$DATASET/smoke"
fi

gfn_defaults "$DATASET"

# ---- run-level defaults ----
default SEED 42
default DEVICE auto
default OUT "$REPRO_OUT/gfn/$DATASET"
default STAGE all
default THREADS 1                 # torch threads; the rollout is single-threaded numpy
default CKPT_EVERY 10             # epochs between checkpoints (resume granularity)
default RESUME auto               # auto: continue <out>/ckpt.pt if present | 0: start over
default MAX_NODES ""              # skip graphs larger than this (train and eval); empty = all
default SINGLE_TARGET ""          # train on one target only (sanity / smoke); empty = all
default EXTRA_TRAIN_ARGS ""       # any other topo_gfn.train flags, quoted
default SAMPLE_TARGETS ""         # sample only N random targets of the split; empty = all
default SAMPLE_SEED 0
default SAMPLE_LOOKAHEAD ""       # forward feasibility mask at sampling only (off; not in our tables)
default TIME_K 1
default TIME_TARGETS 5
default TIME_MAX_SECONDS 20
default TIME_MAX_ATTEMPTS ""
default TIME_BATCH 1
default TIME_SPLIT test
default LABELER_EPOCHS 50
default LABELER_D 256
default LABELER_LAYERS 6
default LABELER_HEADS 8
default LABELER_LR 5e-4
default LABELER_BATCH 512
default LABELER_SEED 0
default LABELER_LIMIT 0           # first N molecules per split when training the labeller (0 = all)
default LABELINGS 1
default LABEL_TEMPERATURE 1.0

VARS="DATASET SEED DEVICE OUT STAGE SMOKE
      EPOCHS WARMUP BC_PASSES REAL_FRAC ROLLOUTS LR_SCHEDULE LR LR_Z LR_MIN_RATIO
      BATCH_SIZE MICRO_BATCH NUM_LAYERS NUM_EMB NUM_MLP_LAYERS RANK PD_EMB
      BETA SCORER BACKWARD TB_LOSS EXPLORE_EPS NUM_FROM_REPLAY REPLAY_CAPACITY GRAD_CLIP
      LOOKAHEAD MAX_NODES SINGLE_TARGET THREADS CKPT_EVERY RESUME EXTRA_TRAIN_ARGS
      N_SAMPLES SAMPLE_SPLIT SAMPLE_TARGETS SAMPLE_SEED SAMPLE_LOOKAHEAD
      LABELER LABELER_EPOCHS LABELER_D LABELER_LAYERS LABELER_HEADS LABELER_LR LABELER_BATCH
      LABELER_SEED LABELER_LIMIT LABELINGS LABEL_TEMPERATURE
      TIME_K TIME_TARGETS TIME_MAX_SECONDS TIME_MAX_ATTEMPTS TIME_BATCH TIME_SPLIT"
VARS=$(echo $VARS)    # one line

if [[ -n "${HELP:-}" ]]; then
    # shellcheck disable=SC2086
    show_help $VARS
    cat <<'EOF'

Notes:
  --device auto       = cuda if torch sees a GPU, else cpu
  --stage             train | sample | time | all
  --lookahead N       forward feasibility mask (train + sample). 0 = off = what we report.
  --labeler           qm9: gt (GraphTransformer labeller, our tables) | mpnn | none
  --smoke             tiny settings (2 epochs, small net, few targets) under <out>=outputs/gfn/<ds>/smoke
  Env vars with the same upper-case names work too (flag wins). Data root: $REPRO_DATA.
EOF
    exit 0
fi

case "$STAGE" in all|train|sample|time) ;; *) die "--stage must be train|sample|time|all, got '$STAGE'" ;; esac
case "$LABELER" in none|gt|mpnn) ;; *) die "--labeler must be none|gt|mpnn, got '$LABELER'" ;; esac
case " $DATASETS_ALL " in *" $DATASET "*) ;; *) die "unknown dataset '$DATASET'" ;; esac
[[ -d "$REPRO_DATA/$DATASET/processed" ]] || \
    die "no $REPRO_DATA/$DATASET/processed -- run  bash prepare_data.sh  (or set REPRO_DATA)"

export OMP_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS"
export MPLBACKEND=Agg
if [[ "$DEVICE" == auto ]]; then
    DEVICE="$(device_default "$ENV")"
    [[ -n "$DEVICE" ]] || die "could not query torch in env '$ENV'"
fi
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
# shellcheck disable=SC2086
save_config "$OUT" $VARS
log "PD-GFN $DATASET -> $OUT (stage $STAGE, device $DEVICE)"

want() { [[ "$STAGE" == all || "$STAGE" == "$1" ]]; }

# ------------------------------------------------------------------------------------- train
if want train; then
    # hyper-parameters (what makes a run "the same run"); paths / device / threads come after
    TRAIN_HP=(--dataset "$DATASET" --seed "$SEED"
        --n-epochs "$EPOCHS" --offline-warmup "$WARMUP" --bc-passes "$BC_PASSES"
        --replay-real-frac "$REAL_FRAC" --rollouts-per-target "$ROLLOUTS"
        --lr-schedule "$LR_SCHEDULE" --lr "$LR" --lr-z "$LR_Z" --lr-min-ratio "$LR_MIN_RATIO"
        --batch-size "$BATCH_SIZE" --micro-batch "$MICRO_BATCH"
        --num-layers "$NUM_LAYERS" --num-emb "$NUM_EMB" --num-mlp-layers "$NUM_MLP_LAYERS"
        --rank "$RANK" --pd-emb "$PD_EMB"
        --beta "$BETA" --scorer "$SCORER" --backward "$BACKWARD" --tb-loss "$TB_LOSS"
        --explore-eps "$EXPLORE_EPS" --num-from-replay "$NUM_FROM_REPLAY"
        --replay-capacity "$REPLAY_CAPACITY" --grad-clip "$GRAD_CLIP" --lookahead "$LOOKAHEAD")
    [[ -n "$MAX_NODES" ]] && TRAIN_HP+=(--max-nodes "$MAX_NODES")
    [[ -n "$SINGLE_TARGET" ]] && TRAIN_HP+=(--single-target "$SINGLE_TARGET")
    if [[ -n "$EXTRA_TRAIN_ARGS" ]]; then
        read -r -a _extra <<< "$EXTRA_TRAIN_ARGS"
        TRAIN_HP+=("${_extra[@]}")
    fi
    CMD_NOW="${TRAIN_HP[*]}"
    TRAIN_ARGS=(-m topo_gfn.train "${TRAIN_HP[@]}" --data-root "$REPRO_DATA" --out "$OUT"
                --device "$DEVICE" --threads "$THREADS" --ckpt-every "$CKPT_EVERY")
    if [[ "$RESUME" == 0 ]]; then
        rm -f "$OUT/ckpt.pt" "$OUT/ckpt.pt.tmp" "$OUT/history.json" "$OUT/TRAINED" "$OUT/train_cmd.txt"
    elif [[ -f "$OUT/train_cmd.txt" && "$(cat "$OUT/train_cmd.txt")" != "$CMD_NOW" ]]; then
        die "$OUT holds a run trained with other settings (see $OUT/train_cmd.txt). Use another --out, or --resume 0 to start over."
    fi
    if [[ -f "$OUT/TRAINED" && -f "$OUT/ckpt.pt" ]]; then
        log "train: $OUT/TRAINED exists (same settings) -> skipping; --resume 0 retrains"
    else
        [[ -f "$OUT/ckpt.pt" ]] && { log "train: resuming from $OUT/ckpt.pt"; TRAIN_ARGS+=(--resume); }
        echo "$CMD_NOW" > "$OUT/train_cmd.txt"
        run_py "$ENV" "${TRAIN_ARGS[@]}"
        date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/TRAINED"
    fi
fi

# ------------------------------------------------------------------------------------ sample
if want sample; then
    [[ -f "$OUT/ckpt.pt" ]] || die "no $OUT/ckpt.pt -- run --stage train first"
    SAMPLE_ARGS=(-m topo_gfn.sample --run "$OUT" --data-root "$REPRO_DATA" --split "$SAMPLE_SPLIT"
                 --n-samples "$N_SAMPLES" --seed "$SAMPLE_SEED" --device "$DEVICE" --threads "$THREADS")
    [[ -n "$SAMPLE_TARGETS" ]] && SAMPLE_ARGS+=(--max-targets "$SAMPLE_TARGETS")
    [[ -n "$SAMPLE_LOOKAHEAD" ]] && SAMPLE_ARGS+=(--lookahead "$SAMPLE_LOOKAHEAD")
    MARK="$OUT/.sample_start"
    touch "$MARK"; sleep 1
    run_py "$ENV" "${SAMPLE_ARGS[@]}"
    # the file topo_gfn.sample just wrote (its name carries _n<T> / _s<N> / _la<N> tags)
    SAMPLE_FILE="$(find "$OUT" -maxdepth 1 -name "samples_${SAMPLE_SPLIT}*.pkl" ! -name '*_labeled*' \
                   -newer "$MARK" | head -1)"
    rm -f "$MARK"
    [[ -n "$SAMPLE_FILE" ]] || die "topo_gfn.sample wrote no samples_${SAMPLE_SPLIT}*.pkl in $OUT"
    FORMAT=gfn_pkl

    if [[ "$LABELER" != none ]]; then
        # qm9 atoms + bonds: p(molecule) = p(skeleton) * p(labels | skeleton); labelling never
        # changes the diagram, so compliance is the GFN's.
        if [[ "$LABELER" == mpnn ]]; then LAB_DIR="$OUT/labeler_qm9_d${LABELER_D}_l${LABELER_LAYERS}"
        else LAB_DIR="$OUT/labeler_qm9_${LABELER}_d${LABELER_D}_l${LABELER_LAYERS}"; fi
        if [[ ! -f "$LAB_DIR/labeler.pt" ]]; then
            LT_ARGS=(-m pd_construct.labeler train --data-root "$REPRO_DATA" --out "$LAB_DIR"
                     --arch "$LABELER" --epochs "$LABELER_EPOCHS" --d "$LABELER_D"
                     --layers "$LABELER_LAYERS" --heads "$LABELER_HEADS" --lr "$LABELER_LR"
                     --batch "$LABELER_BATCH" --seed "$LABELER_SEED" --device "$DEVICE")
            [[ "$LABELER_LIMIT" != 0 ]] && LT_ARGS+=(--limit "$LABELER_LIMIT")
            run_py "$ENV" "${LT_ARGS[@]}"
        else
            log "labeller: reusing $LAB_DIR/labeler.pt"
        fi
        # pd_construct.labeler reads <run>/samples_<split>.pkl; for a tagged file label in a side dir
        LABEL_RUN="$OUT"
        if [[ "$(basename "$SAMPLE_FILE")" != "samples_${SAMPLE_SPLIT}.pkl" ]]; then
            LABEL_RUN="$OUT/label_$(basename "$SAMPLE_FILE" .pkl)"
            mkdir -p "$LABEL_RUN"
            ln -sf "../$(basename "$SAMPLE_FILE")" "$LABEL_RUN/samples_${SAMPLE_SPLIT}.pkl"
        fi
        run_py "$ENV" -m pd_construct.labeler label --ckpt "$LAB_DIR/labeler.pt" --gfn-run "$LABEL_RUN" \
            --data-root "$REPRO_DATA" --split "$SAMPLE_SPLIT" --labelings "$LABELINGS" \
            --temperature "$LABEL_TEMPERATURE" --seed "$SAMPLE_SEED" --device "$DEVICE"
        LTAG=""; [[ "$LABELER" != mpnn ]] && LTAG="_$LABELER"
        LTAG="$LTAG$(awk -v t="$LABEL_TEMPERATURE" 'BEGIN{ if (t+0 != 1) printf "_t%g", t }')"
        SAMPLE_FILE="$LABEL_RUN/samples_${SAMPLE_SPLIT}_labeled${LTAG}.pkl"
        [[ -f "$SAMPLE_FILE" ]] || die "labeller wrote no $SAMPLE_FILE"
        FORMAT=gfn_labeled_pkl
    fi
    echo "$SAMPLE_FILE $FORMAT" > "$OUT/SAMPLES"
    log "samples: $SAMPLE_FILE ($FORMAT) -> $OUT/SAMPLES"
fi

# -------------------------------------------------------------------------------------- time
if want time; then
    [[ -f "$OUT/ckpt.pt" ]] || die "no $OUT/ckpt.pt -- run --stage train first"
    TIME_ARGS=(-m topo_gfn.time_to_k --method gfn --run "$OUT" --data-root "$REPRO_DATA"
               --split "$TIME_SPLIT" --k "$TIME_K" --max-targets "$TIME_TARGETS"
               --max-seconds "$TIME_MAX_SECONDS" --batch "$TIME_BATCH" --seed "$SEED"
               --device "$DEVICE" --threads "$THREADS" --tag _repro --out "$OUT")
    [[ -n "$TIME_MAX_ATTEMPTS" ]] && TIME_ARGS+=(--max-attempts "$TIME_MAX_ATTEMPTS")
    run_py "$ENV" "${TIME_ARGS[@]}"
    DEVTAG=""; [[ "$DEVICE" == cpu ]] && DEVTAG="_cpu"
    TJSON="$OUT/time_to_k/${DATASET}_gfn${DEVTAG}_repro_${TIME_SPLIT}.json"
    [[ -f "$TJSON" ]] || die "topo_gfn.time_to_k wrote no $TJSON"
    run_py "$ENV" -c '
import json, sys
src, dst = sys.argv[1], sys.argv[2]
j = json.load(open(src))
T = j.get("per_target", [])
secs = sum(t.get("seconds_spent") or 0.0 for t in T)   # generation time only, failed attempts included
a, c = j.get("attempts", 0), j.get("compliant", 0)
out = {"method": "gfn", "dataset": j["dataset"], "split": j["split"],
       "seconds_per_sample": secs / a if a else None,
       "seconds_per_compliant": secs / c if c else None,
       "compliance_rate": c / a if a else None,
       "batch": j.get("batch", 1), "n_samples": a, "n_compliant": c,
       "n_targets": j.get("targets_done"), "k": j["k"], "max_seconds_per_target": j["max_seconds"],
       "total_generation_seconds": secs, "hardware": j["hardware"], "device": j.get("device"),
       "protocol": "topo_gfn.time_to_k --method gfn: 1 untimed warm-up rollout, then one rollout per call "
                   "(cuda synchronised, perf_counter) on the first n_targets PDs until k compliant each",
       "source": src}
json.dump(out, open(dst, "w"), indent=1)
print("[time] seconds_per_sample %.4f over %d attempts (%d compliant) on %s" % (out["seconds_per_sample"] or float("nan"), a, c, j["hardware"]))
' "$TJSON" "$OUT/timing.json"
    log "timing -> $OUT/timing.json"
fi

log "done: $OUT"
