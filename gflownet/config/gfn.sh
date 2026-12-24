# gflownet/config/gfn.sh -- PD-GFN (run_gfn.sh) defaults per dataset = our best runs (regular PD masks).
# Sourced by run_gfn.sh after flag parsing: `default VAR value` only fills what the user did not set
# (flag or environment variable), so every value here can be overridden.
#
# Values not listed per dataset are topo_gfn.train's own defaults, which every best run used.
#
#   dataset  epochs warmup bc    real  rollouts lr-sched  eps  samples/target
#   comm20   6000   1000   1000  0.5   4        cosine    0.1  10
#   enzymes  1000   100    300   0.5   4        cosine    0    100
#   planar   1000   100    300   0.5   1        constant  0    10
#   sbm      1000   100    300   0.5   4        cosine    0    10
#   tree     1000   100    300   0.5   4        cosine    0    10
#   lobster  1000   100    300   0.5   4        cosine    0    10
#   qm9      30     2      3     0.5   4        cosine    0    10   + atom/bond labeller (pd_construct.labeler --arch gt)

gfn_defaults() {
    local ds="$1"

    # ---- dataset-specific (first, so the shared block below cannot pre-empt them) ----
    case "$ds" in
      comm20)
        default EPOCHS 6000; default WARMUP 1000; default BC_PASSES 1000; default REAL_FRAC 0.5
        default ROLLOUTS 4;  default LR_SCHEDULE cosine; default EXPLORE_EPS 0.1 ;;
      enzymes)
        default EPOCHS 1000; default WARMUP 100;  default BC_PASSES 300;  default REAL_FRAC 0.5
        default ROLLOUTS 4;  default LR_SCHEDULE cosine
        default N_SAMPLES 100 ;;                       # our enzymes numbers use 100 samples per target
      planar)
        default EPOCHS 1000; default WARMUP 100;  default BC_PASSES 300;  default REAL_FRAC 0.5
        default ROLLOUTS 1;  default LR_SCHEDULE constant ;;
      sbm|tree|lobster)
        default EPOCHS 1000; default WARMUP 100;  default BC_PASSES 300;  default REAL_FRAC 0.5
        default ROLLOUTS 4;  default LR_SCHEDULE cosine ;;
      qm9)
        default EPOCHS 30;   default WARMUP 2;    default BC_PASSES 3;    default REAL_FRAC 0.5
        default ROLLOUTS 4;  default LR_SCHEDULE cosine
        # atom/bond labeller after sampling: pd_construct.labeler --arch gt (GraphTransformer), 50 epochs
        default LABELER         gt
        default LABELER_EPOCHS  50
        default LABELER_D       256
        default LABELER_LAYERS  6
        default LABELER_HEADS   8
        default LABELER_LR      5e-4
        default LABELER_BATCH   512
        default LABELINGS       1
        default LABEL_TEMPERATURE 1.0 ;;
      *) die "unknown dataset '$ds' (comm20|enzymes|planar|sbm|tree|lobster|qm9)" ;;
    esac

    # ---- shared by every best run (topo_gfn.train defaults) ----
    default BACKWARD        maxlikelihood   # learned P_B (all best runs)
    default SCORER          descriptor      # reward s(H): descriptor distance to the train family
    default BETA            1               # log R = BETA * s(H)
    default BATCH_SIZE      64              # targets per gradient step
    default MICRO_BATCH     8               # trajectories per backward pass (memory only, same result)
    default NUM_LAYERS      4               # GNN layers
    default NUM_EMB         128             # node embedding size
    default NUM_MLP_LAYERS  1
    default RANK            32              # rank of the bilinear pair (edge-choice) head
    default PD_EMB          64              # PD-encoder width (conditioning)
    default LR              1e-4
    default LR_Z            1e-3            # logZ learning rate
    default LR_MIN_RATIO    0.1             # cosine floor
    default TB_LOSS         mse
    default NUM_FROM_REPLAY 16              # replay trajectories per step
    default REPLAY_CAPACITY 5000
    default GRAD_CLIP       10
    default EXPLORE_EPS     0
    default LOOKAHEAD       0               # forward feasibility mask: OFF (we report regular masks only)
    default N_SAMPLES       10              # rollouts per held-out target at sampling
    default SAMPLE_SPLIT    test
    default LABELER         none            # qm9 only: atom/bond labeller after sampling
}
