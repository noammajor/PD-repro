# baselines/config/construct.sh -- ConStruct baseline (run_construct.sh) defaults per (dataset, variant)
# = our best runs.
# Sourced by run_construct.sh after flag parsing: `default VAR value` only fills what the user did not set.
#
# Variants: plain = ConStruct (train_construct.py); tagg = ConStruct + TAGG's module (PDM loss + TAM
# attention bias, train_construct_tagg.py). Code in baselines/construct_digress.
#
# All runs: absorbing_edges transition, 500 diffusion steps, 10 layers, hidden_mlp X128 E64 y128,
# hidden dx256 de64 dy64 8 heads ffX256 ffE64 ffy256, lambda_train [1,2,5,0], AdamW lr 2e-4, wd 1e-12,
# check_val_every 300, train seed 0. Our runs trained until a wall-clock limit; EPOCHS below is the
# last epoch each run reached, so a fresh run trains as long as ours did. Test protocol (the
# driver's general.test_only path): the 3 lowest-val-NLL checkpoints are sampled on val, and the one
# with the lowest mean MMD is tested with 5 seeds x |test| graphs.
#
#   dataset  variant  EPOCHS  best checkpoint   (default variant = the better one per dataset)
#   comm20   tagg     44400   epoch=2399        default
#   enzymes  tagg     30600   epoch=30599       default
#   planar   plain    98700   epoch=58499       default (rev_proj=planar)
#   sbm      plain    11100   epoch=10499       default
#   comm20   plain    97800   epoch=84899
#   enzymes  plain    14400   epoch=899
#   planar   tagg     19800   epoch=19799       (rev_proj=planar)
#   sbm      tagg     20700   epoch=20699
#   tree, lobster, qm9: UNTESTED DEFAULTS (never run): ConStruct's own tree / lobster / qm9 configs
#   (rev_proj tree / lobster), qm9 as plain graphs (heavy-atom skeletons).
#
# Known limitation: the "tagg" variant in baselines/construct_digress predates a fix to the PDM loss's
# gradient that our tagg runs used. The plain variant does not use the PDM loss and is unaffected.
# BEST_RUN is informational: it is printed by --help and saved in run_config.txt.

construct_default_variant() {
    case "$1" in
      comm20|enzymes) default VARIANT tagg ;;
      *)              default VARIANT plain ;;
    esac
}

construct_defaults() {
    local ds="$1" var="$2"
    case "$ds/$var" in
      comm20/tagg)    default BEST_RUN "tuned (our best run, best variant)"
                      default EPOCHS 44400; default BATCH_SIZE 32; default PDM_WEIGHT 0.001 ;;
      comm20/plain)   default BEST_RUN "tuned (our run of the other variant)"
                      default EPOCHS 97800; default BATCH_SIZE 64 ;;
      enzymes/tagg)   default BEST_RUN "tuned (our best run, best variant)"
                      default EPOCHS 30600; default BATCH_SIZE 16; default PDM_WEIGHT 0.0001 ;;
      enzymes/plain)  default BEST_RUN "tuned (our run of the other variant)"
                      default EPOCHS 14400; default BATCH_SIZE 64 ;;
      planar/plain)   default BEST_RUN "tuned (our best run, best variant)"
                      default EPOCHS 98700; default BATCH_SIZE 64 ;;
      planar/tagg)    default BEST_RUN "tuned (our run of the other variant)"
                      default EPOCHS 19800; default BATCH_SIZE 32; default PDM_WEIGHT 0.001 ;;
      sbm/plain)      default BEST_RUN "tuned (our best run, best variant)"
                      default EPOCHS 11100; default BATCH_SIZE 64 ;;
      sbm/tagg)       default BEST_RUN "tuned (our run of the other variant)"
                      default EPOCHS 20700; default BATCH_SIZE 16; default PDM_WEIGHT 0.0001 ;;
      tree/plain)     default BEST_RUN "UNTESTED DEFAULT"; default EPOCHS 20000; default BATCH_SIZE 64 ;;
      tree/tagg)      default BEST_RUN "UNTESTED DEFAULT"; default EPOCHS 20000; default BATCH_SIZE 32
                      default PDM_WEIGHT 0.001 ;;
      lobster/plain)  default BEST_RUN "UNTESTED DEFAULT"; default EPOCHS 20000; default BATCH_SIZE 32 ;;
      lobster/tagg)   default BEST_RUN "UNTESTED DEFAULT"; default EPOCHS 20000; default BATCH_SIZE 16
                      default PDM_WEIGHT 0.001 ;;
      qm9/plain)      default BEST_RUN "UNTESTED DEFAULT"; default EPOCHS 1000; default BATCH_SIZE 512 ;;
      qm9/tagg)       default BEST_RUN "UNTESTED DEFAULT"; default EPOCHS 1000; default BATCH_SIZE 128
                      default PDM_WEIGHT 0.001 ;;
      */plain|*/tagg) die "unknown dataset '$ds' (comm20|enzymes|planar|sbm|tree|lobster|qm9)" ;;
      *) die "--variant must be plain or tagg, got '$var'" ;;
    esac
    default PDM_WEIGHT 0                # plain: no PDM loss / no TAM (use_pdm / use_tam False)

    # ConStruct's structural projector during sampling (its own planar / tree / lobster setting)
    case "$ds" in
      planar|tree|lobster) default REV_PROJ "$ds" ;;
      *)                   default REV_PROJ False ;;
    esac
    construct_shared_defaults "$ds"
    default TRANSITION absorbing_edges
}

# shared with baselines/config/digress.sh (same backbone, same data, same test protocol)
construct_shared_defaults() {
    local ds="$1"
    case "$ds" in
      qm9)  # ConStruct's qm9 config
        default N_LAYERS 5
        default MLP_X 256; default MLP_E 128; default MLP_Y 128
        default FF_E 128;  default FF_Y 128
        default CHECK_VAL_EVERY 5 ;;
      *)
        default N_LAYERS 10
        default MLP_X 128; default MLP_E 64; default MLP_Y 128
        default FF_E 64;   default FF_Y 256
        default CHECK_VAL_EVERY 300 ;;
    esac
    default DX 256; default DE 64; default DY 64; default N_HEAD 8; default FF_X 256
    default DIFFUSION_STEPS 500
    default LR 0.0002
    default WEIGHT_DECAY 1e-12
    default LAMBDA_TRAIN "[1,2,5,0]"
    default TAM_MU_DIM 1000             # persistence landscapes: 2 x 5 landscapes x resolution 100
    default NUMBER_CHAIN_STEPS 50
    default N_TEST_SEEDS 5              # test: seeds 0, 1000, ..., each |test| graphs
    default VAL_SCAN_TOPK 3             # test: val-scan the 3 lowest-NLL checkpoints, keep the best MMD
    default TIME_BATCH 64               # timing: graphs per sample_batch call
    default TIME_BATCHES 2              # timing: timed calls after the warm-up
}
