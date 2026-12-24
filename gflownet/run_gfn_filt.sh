#!/usr/bin/env bash
# run_gfn_filt.sh -- PD-GFN with a pluggable filtration (filt_gfn), plus the forward feasibility mask,
# the tie fix and behaviour cloning from a Fiber MH pool. train -> sample -> time
#
# Usage: bash gflownet/run_gfn_filt.sh --dataset <name> [--filtration NAME] [--flag value ...]
#
# Examples:
#   bash gflownet/run_gfn_filt.sh --dataset comm20                        # degree filtration, our best settings
#   bash gflownet/run_gfn_filt.sh --dataset comm20 --filtration triangle  # one of the six filtrations
#   bash gflownet/run_gfn_filt.sh --dataset enzymes --sample-feasibility exact
#   bash gflownet/run_gfn_filt.sh --dataset comm20 --bc-pool outputs/fiber_pool/comm20/comm20_pooled7_b5_w0_K200/pool.pkl
#   bash gflownet/run_gfn_filt.sh --dataset enzymes --help                # every flag with its enzymes default
#
# One filtration defines the run: its diagram gives the stages and merge / cycle quotas, its value
# rule gives the legal moves, and the network reads its diagram (gflownet/filt_gfn/FILTRATIONS.md).
# Filtrations: degree, superlevel_degree, triangle, clique_complex, clustering, avg_neighbor_degree.
# --filtration degree is exactly the PD-GFN (run_gfn.sh) MDP. The feasibility mask, the tie fix and
# --bc-pool exist for the degree filtration only.
#
# Stages (--stage all = train, sample, time):
#   train   python -m filt_gfn.train   -> <out>/ckpt.pt, history.json, scorer.json
#           Re-running resumes from <out>/ckpt.pt (same settings) or skips a finished run;
#           --resume 0 starts over.
#   sample  python -m filt_gfn.sample  -> <out>/samples_<split>[_feas<m>][_n<T>][_s<N>].pkl (+ metrics json, pngs)
#           Writes <out>/SAMPLES ("<path> gfn_pkl", same pickle layout as PD-GFN).
#   time    one untimed warm-up rollout, then rollouts one call at a time (CUDA-synchronised
#           perf_counter) on the first --time-targets PDs of the split until --time-k compliant
#           graphs each (compliant = the run's own filtration diagram), with the run's filtration,
#           tie fix and sampling masks -> <out>/timing.json, seconds_per_sample = generation
#           seconds / attempts (failed attempts included).
set -euo pipefail
source "$(dirname "$0")/../common/common.sh"
source "$REPRO/gflownet/config/gfn_filt.sh"
parse_flags "$@"

ENV=pdgraph
DATASETS_ALL="comm20 enzymes planar sbm tree lobster qm9"
FILTRATIONS_ALL="degree superlevel_degree triangle clique_complex clustering avg_neighbor_degree"
if [[ -z "${DATASET:-}" ]]; then
    if [[ -n "${HELP:-}" ]]; then
        HELP_NOTE="(no --dataset given: comm20 shown; use --dataset <name> --help for another dataset)"
        DATASET=comm20
    else
        die "--dataset is required (one of: $DATASETS_ALL). See --help."
    fi
fi
default FILTRATION degree

# ---- tiny settings for --smoke (before the config, so they win over it; flags still win) ----
if [[ "${SMOKE:-0}" == 1 ]]; then
    default EPOCHS 2;  default WARMUP 1;  default BC_PASSES 1;  default ROLLOUTS 1
    default BATCH_SIZE 16;  default NUM_EMB 32;  default NUM_LAYERS 2;  default PD_EMB 16
    default CKPT_EVERY 1
    default N_SAMPLES 2
    default TIME_TARGETS 2;  default TIME_MAX_SECONDS 5;  default TIME_MAX_ATTEMPTS 20
    case "$DATASET" in
      comm20|lobster) ;;                                   # 64 train targets: keep them all
      *) [[ -n "${BC_POOL:-}" ]] || default SINGLE_TARGET 0 ;;   # one train target (a pool needs all)
    esac
    default SAMPLE_TARGETS 4
fi

GFNF_STATUS=""
gfn_filt_defaults "$DATASET" "$FILTRATION"

# ---- run-level defaults ----
default SEED 42
default DEVICE auto
default STAGE all
default THREADS 1                 # torch threads; the rollout is single-threaded numpy
default CKPT_EVERY 10             # epochs between checkpoints (resume granularity)
default CKPT_MINUTES 0
default SNAPSHOT_EVERY 0
default SNAPSHOT_HOURS 0
default RESUME auto
default MAX_NODES ""
default SINGLE_TARGET ""
default INIT_FROM ""
default EXTRA_TRAIN_ARGS ""
default BC_POOL ""
default BC_POOL_REAL_FRAC 0.1
default LABELLING_CORRECTION 0
default LABELLING_REF 0
default COMMUNITY_WEIGHT 2
default TRIANGLE_WEIGHT 2
default GEO_GAMMA_START 0
default GEO_GAMMA_END 4
default GEO_WEIGHT 0
default GEO_MODE chosen
default GEO_CANDIDATES 16
default GEO_REF nearest
default GEO_COMPLETED_ONLY 0
default SOFT_VIOLATION_WEIGHT 5
default SOFT_MISMATCH_WEIGHT 5
default SOFT_OFFSET 10
default SAMPLE_FEASIBILITY ""
default SAMPLE_LOOKAHEAD ""
default SAMPLE_TARGETS ""
default SAMPLE_SEED 0
default SAMPLE_CKPT ckpt.pt
default TIME_K 1
default TIME_TARGETS 5
default TIME_MAX_SECONDS 20
default TIME_MAX_ATTEMPTS ""
default TIME_BATCH 1
default TIME_SPLIT test

# <out> = outputs/gfn_filt/<dataset>/<filtration>[_feas<mode>][_pool-<pool>_rf<frac>] (smoke: .../smoke/...)
VARIANT="$FILTRATION"
[[ "$FEASIBILITY" != off ]] && VARIANT="${VARIANT}_feas$FEASIBILITY"
if [[ -n "$BC_POOL" ]]; then
    [[ -f "$BC_POOL" ]] || die "--bc-pool: no file $BC_POOL (build one with  bash gflownet/run_fiber_pool.sh)"
    BC_POOL="$(cd "$(dirname "$BC_POOL")" && pwd)/$(basename "$BC_POOL")"
    VARIANT="${VARIANT}_pool-$(basename "$(dirname "$BC_POOL")")_rf$BC_POOL_REAL_FRAC"
fi
if [[ "${SMOKE:-0}" == 1 ]]; then default OUT "$REPRO_OUT/gfn_filt/$DATASET/smoke/$VARIANT"
else default OUT "$REPRO_OUT/gfn_filt/$DATASET/$VARIANT"; fi

# Every flag, grouped for --help: "VAR  description" ("== title" starts a group).
FLAGS_DOC='== run
DATASET            comm20 | enzymes | planar | sbm | tree | lobster | qm9
SEED               training seed
DEVICE             auto (cuda if torch sees a GPU, else cpu) | cuda | cpu
OUT                run directory (checkpoint, samples, timing)
STAGE              train | sample | time | all
SMOKE              1 = tiny settings (2 epochs, small net, few targets) under <out>=.../smoke/<variant>
THREADS            torch CPU threads (keep 1: the rollout is numpy, threads only add sync cost)
== masks / filtration
FILTRATION         degree | superlevel_degree | triangle | clique_complex | clustering | avg_neighbor_degree
FEASIBILITY        off | exact: multi-step feasibility mask in training AND sampling (degree only; out dir _feas<mode>)
SAMPLE_FEASIBILITY off | exact: feasibility mask in the sample + time stages only (empty = the checkpoint'"'"'s; degree only)
TIE_FIX            1 = canonical orientation for tied merges (u < v)
LOOKAHEAD          one-step look-ahead mask (train + sample) in states with <= N legal moves; 0 = off
SAMPLE_LOOKAHEAD   look-ahead in the sample + time stages only (empty = the checkpoint'"'"'s)
SOFT_MASK          > 0: relaxed masks, rule-breaking moves allowed at this logit penalty (degree only); 0 = exact MDP
SOFT_VIOLATION_WEIGHT relaxed masks: log-reward penalty per rule broken
SOFT_MISMATCH_WEIGHT  relaxed masks: log-reward penalty per diagram point off
SOFT_OFFSET        relaxed masks: extra log-reward penalty for any non-compliant graph
== training
EPOCHS             trajectory-balance epochs (full passes over the train targets)
WARMUP             offline TB passes on backward walks of the real graphs, before any rollout
BC_PASSES          behaviour-cloning passes (max log P_F of real backward walks), run first
BC_POOL            pool.pkl of exact samples (bash gflownet/run_fiber_pool.sh): BC / warmup walk back from pooled graphs (degree only)
BC_POOL_REAL_FRAC  with --bc-pool: share of BC / warmup visits that use the real graph
REAL_FRAC          share of each step'"'"'s replay drawn from the real train graphs
ROLLOUTS           on-policy rollouts per target per step (all enter the TB loss)
LR_SCHEDULE        constant | cosine (both LRs decay to LR_MIN_RATIO over the on-policy steps)
LR                 policy learning rate
LR_Z               logZ learning rate
LR_MIN_RATIO       cosine floor
BATCH_SIZE         targets per gradient step
MICRO_BATCH        trajectories per backward pass (memory only, same result)
EXPLORE_EPS        per-step chance of a uniformly random legal move in training rollouts
NUM_FROM_REPLAY    replay trajectories added to each step
REPLAY_CAPACITY    replay buffer size
GRAD_CLIP          gradient-norm clip
TB_LOSS            mse | huber
HUBER_DELTA        --tb-loss huber: linear beyond this residual
CURRICULUM_EVERY   real-prefix curriculum: policy places the last 1 + (epoch-1)//N edges; 0 = off
INIT_FROM          fine-tune: start from the model weights of this ckpt.pt
MAX_NODES          skip graphs larger than this (train and eval); empty = all
SINGLE_TARGET      train on this one target index only (sanity / smoke); empty = all
CKPT_EVERY         epochs between checkpoints (resume granularity)
CKPT_MINUTES       also checkpoint mid-epoch every N minutes; 0 = off
SNAPSHOT_EVERY     keep a copy ckpt_e<epoch>.pt every N epochs; 0 = off
SNAPSHOT_HOURS     keep a copy every H hours; 0 = off
RESUME             auto (continue <out>/ckpt.pt if present) | 0 (start over)
EXTRA_TRAIN_ARGS   any other filt_gfn.train flags, quoted
== reward
SCORER             descriptor | size_descriptor | spectral | community | tricomm | geo | geofid | constant
BETA               log R = BETA * s(H)
BACKWARD           maxlikelihood (learned P_B) | uniform
LABELLING_CORRECTION 1 = subtract log m(G) (number of merge/cycle records) from log R
LABELLING_REF      1 (with --labelling-correction): subtract log m(G) - log m(G*) instead
COMMUNITY_WEIGHT   --scorer community | tricomm: penalty per community of difference
TRIANGLE_WEIGHT    --scorer tricomm: penalty for the relative triangle gap
GEO_GAMMA_START    --scorer geofid: fidelity exponent at the first epoch
GEO_GAMMA_END      --scorer geofid: fidelity exponent at the last epoch
GEO_WEIGHT         per-choice geometric term (needs <data>/<ds>/processed/train_substates.pt, python -m filt_gfn.substates); 0 = off
GEO_MODE           chosen | candidates
GEO_CANDIDATES     --geo-mode candidates: next edges scored per state (0 = all legal)
GEO_REF            nearest | random saved walk to compare with
GEO_COMPLETED_ONLY 1 = geometric term on completed rollouts only
== model
NUM_LAYERS         GNN layers
NUM_EMB            node embedding size
NUM_MLP_LAYERS     MLP layers per head
RANK               rank of the bilinear pair (edge-choice) head
PD_EMB             width of the target-diagram encoder (conditioning)
PAIR_MLP           1 = zero-initialised pair-relation MLP on the Cycle logits
PAIR_FEATURES      1 = zero-initialised common-neighbour / 2-hop / 3-hop bias on the Cycle logits
== sampling
N_SAMPLES          rollouts per held-out target
SAMPLE_SPLIT       split the targets come from
SAMPLE_TARGETS     sample only N random targets of the split; empty = all
SAMPLE_SEED        sampling seed
SAMPLE_CKPT        checkpoint file in <out> to sample (e.g. ckpt_e00200.pt; outputs get _e<epoch>)
== timing
TIME_K             compliant graphs to reach per PD
TIME_TARGETS       first N PDs of the split
TIME_MAX_SECONDS   generation-time budget per PD
TIME_MAX_ATTEMPTS  attempt budget per PD; empty = none
TIME_BATCH         rollouts per timed call (time shared equally)
TIME_SPLIT         split of the timed PDs'
VARS=$(echo "$FLAGS_DOC" | awk '!/^==/ && NF {print $1}' | tr '\n' ' ')

if [[ -n "${HELP:-}" ]]; then
    print_header
    echo
    echo "Flags (current defaults for --dataset $DATASET --filtration $FILTRATION: $GFNF_STATUS):"
    [[ -z "${HELP_NOTE:-}" ]] || echo "$HELP_NOTE"
    while IFS= read -r line; do
        case "$line" in
          "== "*) printf "\n%s:\n" "${line#== }" ;;
          *) v="${line%% *}"; d="${line#"$v"}"; d="${d#"${d%%[! ]*}"}"
             printf "  --%-22s %-13s %s\n" "$(echo "$v" | tr '[:upper:]_' '[:lower:]-')" "${!v:--}" "$d" ;;
        esac
    done <<< "$FLAGS_DOC"
    cat <<'EOF'

Notes:
  Boolean flags take 1 / 0; a bare --tie-fix means 1. Env vars with the same upper-case names work
  too (flag wins). Data root: $REPRO_DATA.
  Evaluation (evaluate.sh) checks compliance against the DEGREE-filtration diagram; for another
  filtration the sampler's own check is in <out>/sample_metrics_<split>*.json (pd_compliant_of_completed).
EOF
    exit 0
fi

case "$STAGE" in all|train|sample|time) ;; *) die "--stage must be train|sample|time|all, got '$STAGE'" ;; esac
case " $DATASETS_ALL " in *" $DATASET "*) ;; *) die "unknown dataset '$DATASET'" ;; esac
case " $FILTRATIONS_ALL " in *" $FILTRATION "*) ;; *) die "--filtration must be one of: $FILTRATIONS_ALL" ;; esac
case "$FEASIBILITY" in off|exact) ;; *) die "--feasibility must be off|exact, got '$FEASIBILITY'" ;; esac
case "$SAMPLE_FEASIBILITY" in ""|off|exact) ;; *) die "--sample-feasibility must be off|exact, got '$SAMPLE_FEASIBILITY'" ;; esac
if [[ "$FILTRATION" != degree ]]; then
    [[ "$FEASIBILITY" == off && "$SAMPLE_FEASIBILITY" != exact ]] || \
        die "the feasibility mask exists for --filtration degree only (got --filtration $FILTRATION)"
    [[ -z "$BC_POOL" ]] || die "--bc-pool holds graphs with the target's DEGREE diagram: --filtration degree only"
    [[ "$SOFT_MASK" == 0 ]] || die "--soft-mask is defined for --filtration degree only"
fi
[[ -z "$BC_POOL" || ( -z "$SINGLE_TARGET" && -z "$MAX_NODES" ) ]] || \
    die "--bc-pool indexes the full train split: drop --single-target / --max-nodes"
[[ "$LABELLING_REF" == 0 || "$LABELLING_CORRECTION" == 1 ]] || die "--labelling-ref needs --labelling-correction 1"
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
save_config "$OUT" $VARS GFNF_STATUS
log "filt_gfn $DATASET, filtration $FILTRATION -> $OUT (stage $STAGE, device $DEVICE)"
log "defaults: $GFNF_STATUS"

want() { [[ "$STAGE" == all || "$STAGE" == "$1" ]]; }

# ------------------------------------------------------------------------------------- train
if want train; then
    # hyper-parameters (what makes a run "the same run"); paths / device / threads come after
    TRAIN_HP=(--dataset "$DATASET" --seed "$SEED" --filtration "$FILTRATION" --feasibility "$FEASIBILITY"
        --n-epochs "$EPOCHS" --offline-warmup "$WARMUP" --bc-passes "$BC_PASSES"
        --replay-real-frac "$REAL_FRAC" --rollouts-per-target "$ROLLOUTS"
        --lr-schedule "$LR_SCHEDULE" --lr "$LR" --lr-z "$LR_Z" --lr-min-ratio "$LR_MIN_RATIO"
        --batch-size "$BATCH_SIZE" --micro-batch "$MICRO_BATCH"
        --num-layers "$NUM_LAYERS" --num-emb "$NUM_EMB" --num-mlp-layers "$NUM_MLP_LAYERS"
        --rank "$RANK" --pd-emb "$PD_EMB"
        --beta "$BETA" --scorer "$SCORER" --backward "$BACKWARD"
        --tb-loss "$TB_LOSS" --huber-delta "$HUBER_DELTA"
        --explore-eps "$EXPLORE_EPS" --num-from-replay "$NUM_FROM_REPLAY"
        --replay-capacity "$REPLAY_CAPACITY" --grad-clip "$GRAD_CLIP"
        --curriculum-every "$CURRICULUM_EVERY" --lookahead "$LOOKAHEAD"
        --soft-mask "$SOFT_MASK" --soft-violation-weight "$SOFT_VIOLATION_WEIGHT"
        --soft-mismatch-weight "$SOFT_MISMATCH_WEIGHT" --soft-offset "$SOFT_OFFSET"
        --community-weight "$COMMUNITY_WEIGHT" --triangle-weight "$TRIANGLE_WEIGHT"
        --geo-gamma "$GEO_GAMMA_START" "$GEO_GAMMA_END"
        --geo-weight "$GEO_WEIGHT" --geo-mode "$GEO_MODE" --geo-candidates "$GEO_CANDIDATES"
        --geo-ref "$GEO_REF")
    [[ "$TIE_FIX" == 1 ]] && TRAIN_HP+=(--tie-fix)
    [[ "$PAIR_MLP" == 1 ]] && TRAIN_HP+=(--pair-mlp)
    [[ "$PAIR_FEATURES" == 1 ]] && TRAIN_HP+=(--pair-features)
    [[ "$GEO_COMPLETED_ONLY" == 1 ]] && TRAIN_HP+=(--geo-completed-only)
    [[ "$LABELLING_CORRECTION" == 1 ]] && TRAIN_HP+=(--labelling-correction)
    [[ "$LABELLING_REF" == 1 ]] && TRAIN_HP+=(--labelling-ref)
    [[ -n "$BC_POOL" ]] && TRAIN_HP+=(--bc-pool "$BC_POOL" --bc-pool-real-frac "$BC_POOL_REAL_FRAC")
    [[ -n "$INIT_FROM" ]] && TRAIN_HP+=(--init-from "$INIT_FROM")
    [[ -n "$MAX_NODES" ]] && TRAIN_HP+=(--max-nodes "$MAX_NODES")
    [[ -n "$SINGLE_TARGET" ]] && TRAIN_HP+=(--single-target "$SINGLE_TARGET")
    if [[ -n "$EXTRA_TRAIN_ARGS" ]]; then
        read -r -a _extra <<< "$EXTRA_TRAIN_ARGS"
        TRAIN_HP+=("${_extra[@]}")
    fi
    CMD_NOW="${TRAIN_HP[*]}"
    TRAIN_ARGS=(-m filt_gfn.train "${TRAIN_HP[@]}" --data-root "$REPRO_DATA" --out "$OUT"
                --device "$DEVICE" --threads "$THREADS" --ckpt-every "$CKPT_EVERY"
                --ckpt-minutes "$CKPT_MINUTES" --snapshot-every "$SNAPSHOT_EVERY"
                --snapshot-hours "$SNAPSHOT_HOURS")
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
    [[ -f "$OUT/$SAMPLE_CKPT" ]] || die "no $OUT/$SAMPLE_CKPT -- run --stage train first"
    SAMPLE_ARGS=(-m filt_gfn.sample --run "$OUT" --ckpt "$SAMPLE_CKPT" --data-root "$REPRO_DATA"
                 --split "$SAMPLE_SPLIT" --n-samples "$N_SAMPLES" --seed "$SAMPLE_SEED"
                 --device "$DEVICE" --threads "$THREADS")
    [[ -n "$SAMPLE_TARGETS" ]] && SAMPLE_ARGS+=(--max-targets "$SAMPLE_TARGETS")
    [[ -n "$SAMPLE_LOOKAHEAD" ]] && SAMPLE_ARGS+=(--lookahead "$SAMPLE_LOOKAHEAD")
    [[ -n "$SAMPLE_FEASIBILITY" ]] && SAMPLE_ARGS+=(--feasibility "$SAMPLE_FEASIBILITY")
    MARK="$OUT/.sample_start"
    touch "$MARK"; sleep 1
    run_py "$ENV" "${SAMPLE_ARGS[@]}"
    # the file filt_gfn.sample just wrote (its name carries _e / _la / _feas / _n / _s tags)
    SAMPLE_FILE="$(find "$OUT" -maxdepth 1 -name "samples_${SAMPLE_SPLIT}*.pkl" -newer "$MARK" | head -1)"
    rm -f "$MARK"
    [[ -n "$SAMPLE_FILE" ]] || die "filt_gfn.sample wrote no samples_${SAMPLE_SPLIT}*.pkl in $OUT"
    echo "$SAMPLE_FILE gfn_pkl" > "$OUT/SAMPLES"
    log "samples: $SAMPLE_FILE (gfn_pkl) -> $OUT/SAMPLES"
fi

# -------------------------------------------------------------------------------------- time
if want time; then
    [[ -f "$OUT/ckpt.pt" ]] || die "no $OUT/ckpt.pt -- run --stage train first"
    run_py "$ENV" -c '
import json, sys, time
from pathlib import Path
import torch
from filt_gfn.actions import rule_of
from filt_gfn.env import TopoEnv
from filt_gfn.gfn import TopoSampler
from filt_gfn.sample import load_model
from filt_gfn.train import load_targets

run, root, split, k, n_pd, max_s, max_a, batch, seed, dev, threads, feas, la = sys.argv[1:]
k, n_pd, max_s, batch, threads = int(k), int(n_pd), float(max_s), int(batch), int(threads)
max_a = int(max_a) if max_a else None
torch.set_num_threads(threads)
torch.manual_seed(int(seed))
ckpt = torch.load(Path(run) / "ckpt.pt", map_location=dev, weights_only=False)
a = ckpt["args"]
model = load_model(ckpt, dev)
if la:
    model.lookahead = int(la)
feas = feas or a.get("feasibility", "off")
mk = dict(filtration=a.get("filtration", "degree"), tie_fix=a.get("tie_fix", False))
if feas != "off":
    mk["feasibility"] = feas
tg = load_targets(a["dataset"], split, root, a.get("max_nodes"), **mk)[:n_pd]
sampler = TopoSampler(model, temp_type=a.get("temp_type", 1.0), temp_merge=a.get("temp_merge", 1.0),
                      temp_cycle=a.get("temp_cycle", 1.0))
cuda = dev.startswith("cuda")

def rollout(env):
    if cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    ts = sampler.sample([env] * batch, keep_states=False)
    if cuda:
        torch.cuda.synchronize()
    return time.perf_counter() - t0, ts

rollout(TopoEnv(tg[0][0]))                                  # warm-up, not counted
per = []
for i, (sched, _) in enumerate(tg):
    env, filt, n = TopoEnv(sched), rule_of(sched), sched.num_nodes
    att = ok = 0
    spent = 0.0
    while ok < k and spent < max_s and not (max_a and att >= max_a):
        dt, ts = rollout(env)
        spent += dt
        att += len(ts)
        ok += sum(bool(t.completed) and bool(filt.compliant(t.terminal.adj[:n, :n])) for t in ts)  # off the clock
    per.append({"target": i, "n": n, "attempts": att, "compliant": ok, "reached_k": ok >= k,
                "seconds_spent": spent})
    print("[time] PD %3d n=%3d | %d compliant (k=%d) | %d attempts | %.3f s" % (i, n, ok, k, att, spent), flush=True)
secs = sum(p["seconds_spent"] for p in per)
A, C = sum(p["attempts"] for p in per), sum(p["compliant"] for p in per)
hw = torch.cuda.get_device_name(0) if cuda else "cpu, %d thread(s)" % threads
out = {"method": "gfn_filt", "dataset": a["dataset"], "split": split, "filtration": mk["filtration"],
       "tie_fix": mk["tie_fix"], "feasibility": feas, "lookahead": model.lookahead,
       "seconds_per_sample": secs / A if A else None, "seconds_per_compliant": secs / C if C else None,
       "compliance_rate": C / A if A else None, "batch": batch, "n_samples": A, "n_compliant": C,
       "n_targets": len(per), "k": k, "max_seconds_per_target": max_s, "max_attempts_per_target": max_a,
       "total_generation_seconds": secs, "hardware": hw + (", batch %d" % batch if batch > 1 else ""),
       "device": dev, "ckpt_epoch": ckpt.get("epoch"),
       "protocol": "filt_gfn.time_to_k --method gfn protocol with the run filtration / tie fix / masks: 1 untimed "
                   "warm-up rollout, then one call of TIME_BATCH rollouts at a time (cuda synchronised, perf_counter) "
                   "on the first n_targets PDs until k compliant each; compliance checked off the clock",
       "per_target": per}
json.dump(out, open(Path(run) / "timing.json", "w"), indent=1)
print("[time] seconds_per_sample %.4f over %d attempts (%d compliant) on %s"
      % (out["seconds_per_sample"] or float("nan"), A, C, out["hardware"]))
' "$OUT" "$REPRO_DATA" "$TIME_SPLIT" "$TIME_K" "$TIME_TARGETS" "$TIME_MAX_SECONDS" "$TIME_MAX_ATTEMPTS" \
      "$TIME_BATCH" "$SEED" "$DEVICE" "$THREADS" "$SAMPLE_FEASIBILITY" "$SAMPLE_LOOKAHEAD"
    log "timing -> $OUT/timing.json"
fi

log "done: $OUT"
