# gflownet/config/gfn_filt.sh -- filtration GFlowNet (run_gfn_filt.sh) defaults per (dataset, filtration).
# Sourced by run_gfn_filt.sh after flag parsing: `default VAR value` only fills what the user did not
# set (flag or environment variable), so every value here can be overridden.
#
# filt_gfn is topo_gfn with the filtration as a plug-in (gflownet/filt_gfn/FILTRATIONS.md);
# --filtration degree is the topo_gfn MDP exactly.
#
#   comm20   every filtration: 6000 epochs, warmup 1000, BC 1000, real 0.5, 4 rollouts, cosine LR.
#            degree, superlevel_degree, triangle and avg_neighbor_degree finished and were sampled
#            (10 per target, feasibility off). Our clique_complex run stopped at epoch 3060/6000
#            (~36 s/epoch on a GPU) and clustering at 1836/6000 (~57 s/epoch): same recipe, unfinished.
#   enzymes  degree: behaviour cloning only (3000 passes, no TB epochs), sampled with the forward
#            feasibility mask (SAMPLE_FEASIBILITY=exact, 10 per target). Other filtrations: untested.
#   planar, sbm, tree, lobster, qm9: never run with filt_gfn. Untested defaults = the PD-GFN recipe of
#            gflownet/config/gfn.sh, which is the same MDP under --filtration degree. qm9 has no atom/bond
#            labeller here: samples are skeletons (structure metrics only).
#
# Values not listed per dataset are filt_gfn.train's own defaults (every run above used them),
# except BACKWARD=maxlikelihood.
# GFNF_STATUS is informational: it is printed by --help and saved in run_config.txt.

gfn_filt_defaults() {
    local ds="$1" filt="$2"

    case "$ds" in
      comm20)
        default EPOCHS 6000; default WARMUP 1000; default BC_PASSES 1000; default REAL_FRAC 0.5
        default ROLLOUTS 4;  default LR_SCHEDULE cosine
        case "$filt" in
          clique_complex) GFNF_STATUS="comm20 recipe (our run with it stopped at epoch 3060/6000)" ;;
          clustering)     GFNF_STATUS="comm20 recipe (our run with it stopped at epoch 1836/6000)" ;;
          *)              GFNF_STATUS="tuned (our best run)" ;;
        esac ;;
      enzymes)
        default EPOCHS 0;    default WARMUP 0;    default BC_PASSES 3000; default REAL_FRAC 0
        default ROLLOUTS 1;  default LR_SCHEDULE constant
        if [[ "$filt" == degree ]]; then
            default SAMPLE_FEASIBILITY exact
            GFNF_STATUS="tuned (our best run: behaviour cloning only, sampled with feasibility exact)"
        else
            GFNF_STATUS="untested default (enzymes degree recipe, without its degree-only feasibility mask)"
        fi ;;
      planar)
        default EPOCHS 1000; default WARMUP 100;  default BC_PASSES 300;  default REAL_FRAC 0.5
        default ROLLOUTS 1;  default LR_SCHEDULE constant
        GFNF_STATUS="untested default (the PD-GFN planar recipe)" ;;
      sbm|tree|lobster)
        default EPOCHS 1000; default WARMUP 100;  default BC_PASSES 300;  default REAL_FRAC 0.5
        default ROLLOUTS 4;  default LR_SCHEDULE cosine
        GFNF_STATUS="untested default (the PD-GFN ${ds} recipe)" ;;
      qm9)
        default EPOCHS 30;   default WARMUP 2;    default BC_PASSES 3;    default REAL_FRAC 0.5
        default ROLLOUTS 4;  default LR_SCHEDULE cosine
        GFNF_STATUS="untested default (PD-GFN qm9 recipe without the labeller: skeletons only)" ;;
      *) die "unknown dataset '$ds' (comm20|enzymes|planar|sbm|tree|lobster|qm9)" ;;
    esac

    # ---- shared by every run above (filt_gfn.train defaults, plus BACKWARD=maxlikelihood) ----
    default BACKWARD        maxlikelihood   # learned P_B
    default SCORER          descriptor      # reward s(H): descriptor distance to the train family
    default BETA            1               # log R = BETA * s(H)
    default TB_LOSS         mse
    default HUBER_DELTA     10
    default EXPLORE_EPS     0
    default BATCH_SIZE      64              # targets per gradient step
    default MICRO_BATCH     8               # trajectories per backward pass (memory only)
    default LR              1e-4
    default LR_Z            1e-3            # logZ learning rate
    default LR_MIN_RATIO    0.1             # cosine floor
    default NUM_FROM_REPLAY 16              # replay trajectories per step
    default REPLAY_CAPACITY 5000
    default GRAD_CLIP       10
    default CURRICULUM_EVERY 0
    default NUM_LAYERS      4               # GNN layers
    default NUM_EMB         128             # node embedding size
    default NUM_MLP_LAYERS  1
    default RANK            32              # rank of the bilinear pair (edge-choice) head
    default PD_EMB          64              # PD-encoder width (conditioning)
    default PAIR_MLP        0
    default PAIR_FEATURES   0
    default FEASIBILITY     off             # train + sample; off in every run above
    default TIE_FIX         0
    default LOOKAHEAD       0
    default SOFT_MASK       0
    default N_SAMPLES       10              # rollouts per held-out target at sampling
    default SAMPLE_SPLIT    test
}
