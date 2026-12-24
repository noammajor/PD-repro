# baselines/config/digress.sh -- DiGress baseline (run_digress.sh) defaults per (dataset, variant)
# = our best runs. Sourced by run_digress.sh (through run_construct.sh) after flag parsing and after
# baselines/config/construct.sh, whose construct_shared_defaults holds the backbone settings both share.
#
# DiGress here = the ConStruct backbone with the marginal transition and no projector:
# train_digress.py (plain) and train_digress_tagg.py (+ TAGG's module: PDM loss + TAM bias), in
# baselines/construct_digress. Same backbone / optimiser / test protocol as
# baselines/config/construct.sh. EPOCHS = the last epoch each run reached (our runs trained until a
# wall-clock limit).
#
#   dataset  variant  EPOCHS  best checkpoint   (default variant = the better one per dataset)
#   comm20   tagg     83400   epoch=56399       default
#   enzymes  tagg     30000   epoch=29999       default
#   planar   tagg     40800   epoch=38699       default
#   sbm      plain    24900   epoch=12599       default
#   comm20   plain    88500   epoch=88499
#   enzymes  plain    16800   epoch=16799
#   planar   plain    48000   epoch=32099
#   sbm      tagg     20400   epoch=20399
#   tree, lobster, qm9: UNTESTED DEFAULTS (never run).
#
# Known limitation: as for ConStruct, the "tagg" variant in baselines/construct_digress predates the
# PDM-loss fix that our tagg runs used.

digress_default_variant() {
    case "$1" in
      comm20|enzymes|planar) default VARIANT tagg ;;
      *)                     default VARIANT plain ;;
    esac
}

digress_defaults() {
    local ds="$1" var="$2"
    case "$ds/$var" in
      comm20/tagg)    default BEST_RUN "tuned (our best run, best variant)"
                      default EPOCHS 83400; default BATCH_SIZE 32; default PDM_WEIGHT 0.001 ;;
      comm20/plain)   default BEST_RUN "tuned (our run of the other variant)"
                      default EPOCHS 88500; default BATCH_SIZE 64 ;;
      enzymes/tagg)   default BEST_RUN "tuned (our best run, best variant)"
                      default EPOCHS 30000; default BATCH_SIZE 16; default PDM_WEIGHT 0.0001 ;;
      enzymes/plain)  default BEST_RUN "tuned (our run of the other variant)"
                      default EPOCHS 16800; default BATCH_SIZE 64 ;;
      planar/tagg)    default BEST_RUN "tuned (our best run, best variant)"
                      default EPOCHS 40800; default BATCH_SIZE 32; default PDM_WEIGHT 0.001 ;;
      planar/plain)   default BEST_RUN "tuned (our run of the other variant)"
                      default EPOCHS 48000; default BATCH_SIZE 64 ;;
      sbm/plain)      default BEST_RUN "tuned (our best run, best variant)"
                      default EPOCHS 24900; default BATCH_SIZE 64 ;;
      sbm/tagg)       default BEST_RUN "tuned (our run of the other variant)"
                      default EPOCHS 20400; default BATCH_SIZE 16; default PDM_WEIGHT 0.0001 ;;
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
    default PDM_WEIGHT 0
    default REV_PROJ False              # DiGress: no projector
    construct_shared_defaults "$ds"
    default TRANSITION marginal
}
