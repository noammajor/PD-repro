# pd_diffusion/config/pdc.sh -- PD-Diffusion (run_pdc.sh) defaults per (dataset, noise) = our best runs.
# Sourced by run_pdc.sh after common/common.sh. pdc_defaults only fills variables that are still unset,
# so a flag (--epochs 10) or an environment variable (EPOCHS=10) always wins.
#
# Training settings are those of the best run per (dataset, noise); sampling settings are the ones
# behind the reported numbers (samples, backtracking, temperature, final step, PD mask).
#
# Fixed for every run (not flags; ConStruct's model defaults in pd_construct/model.default_cfg):
#   hidden_mlp_dims X/E/y 256/128/128; hidden_dims dx 256, de 64, dy 64, 8 heads, ffX 256,
#   ffE 128, ffy 128; dropout 0.1; AdamW(amsgrad) weight decay 1e-12; extra + spectral features on.
#
# Common to every best run: T 500 diffusion steps, lr 2e-4, q 10, lambda_mask 1, gamma_pdm 1,
# projector none, locality 0, k_max 1, property none, pd_mask_strength 2 (annealed), cond_pairing
# off. Our runs used training seed 0 (this package's --seed default is 42; pass --seed 0 to match).
#
# Flag meanings (pd_construct/train.py, sample.py):
#   version     hard = CE + legal-move mask loss (lambda_mask); soft = CE + gamma * bottleneck
#               surrogate (gamma 0 = CE only)
#   compliance_loss pdm = add TAGG's PDM loss (gamma_pdm); balance > 0 = rescale compliance terms
#               to CE (balance_mode grad); guidance tam = TAGG's TAM denoiser
#   final       auto = constructive for a hard checkpoint, free (chain output) for a soft one
#   pd_mask     tilt the reverse chain towards moves that do not increase the distance to the PD
#
# Loss balancer: two runs below (enzymes/digress, qm9/construct) were trained with an earlier
# revision of the balancer (revision 1: validation reset the running scale). This code implements
# revision 2 (balance.py: no reset, ratio clipped by balance_clip), so expect close but not
# identical numbers for those two.
# PDC_STATUS is informational: it is printed by --help and saved in run_config.txt.

pdc_defaults() {
    local ds="$1" nz="$2"
    PDC_STATUS=""
    case "$ds/$nz" in
    # ------------------------------------------------------------------ tuned (best runs)
    comm20/switch)  # compliance 0.745
        PDC_STATUS="tuned (our best run)"
        default VERSION soft; default GAMMA 0; default EPOCHS 100000; default N_LAYERS 5
        default BATCH_SIZE 64; default N_SAMPLES 10; default BACKTRACK 10; default FINAL constructive ;;
    comm20/construct)  # compliance 0.625
        PDC_STATUS="tuned (our best run)"
        default VERSION soft; default GAMMA 1.0; default EPOCHS 100000; default N_LAYERS 5
        default BATCH_SIZE 64; default N_SAMPLES 10; default BACKTRACK 10; default FINAL constructive ;;
    comm20/digress)  # compliance 0.75
        PDC_STATUS="tuned (our best run)"
        default VERSION soft; default GAMMA 0; default EPOCHS 100000; default N_LAYERS 5
        default BATCH_SIZE 64; default N_SAMPLES 1; default BACKTRACK 0; default FINAL constructive
        default PD_MASK 1 ;;
    enzymes/switch)  # compliance 0.444
        PDC_STATUS="tuned (our best run)"
        default VERSION hard; default EPOCHS 35000; default N_LAYERS 5; default BATCH_SIZE 64
        default N_SAMPLES 10; default BACKTRACK 10; default TEMPERATURE 0.25; default FINAL auto ;;
    enzymes/construct)  # compliance 0.426
        PDC_STATUS="tuned (our best run)"
        default VERSION hard; default EPOCHS 35000; default N_LAYERS 8; default BATCH_SIZE 64
        default N_SAMPLES 10; default BACKTRACK 10; default FINAL auto ;;
    enzymes/digress)  # compliance 0.350
        # trained with balancer revision 1; this code implements revision 2 (see the header)
        PDC_STATUS="tuned (our best run; trained with balancer revision 1, this code has revision 2)"
        default VERSION soft; default GAMMA 0; default COMPLIANCE_LOSS pdm; default GAMMA_PDM 1.0
        default BALANCE 0.01; default BALANCE_MODE grad
        default EPOCHS 16700; default N_LAYERS 8; default BATCH_SIZE 64
        default N_SAMPLES 1; default BACKTRACK 0; default FINAL constructive; default PD_MASK 1 ;;
    planar/switch)  # compliance 0.1875
        PDC_STATUS="tuned (our best run)"
        default VERSION hard; default EPOCHS 1000; default N_LAYERS 5; default BATCH_SIZE 64
        default N_SAMPLES 10; default BACKTRACK 10; default FINAL auto ;;
    sbm/switch)  # compliance 0.005
        PDC_STATUS="tuned (our best run)"
        default VERSION hard; default EPOCHS 20000; default N_LAYERS 5; default BATCH_SIZE 32
        default N_SAMPLES 10; default BACKTRACK 30; default FINAL auto ;;
    qm9/switch)  # compliance 0.850
        PDC_STATUS="tuned (our best run)"
        default VERSION soft; default GAMMA 0; default GUIDANCE tam
        default EPOCHS 1000; default N_LAYERS 9; default BATCH_SIZE 1024
        default N_SAMPLES 1; default BACKTRACK 0; default FINAL auto ;;
    qm9/construct)  # compliance 0.879
        # trained with balancer revision 1 (see the header)
        PDC_STATUS="tuned (our best run; trained with balancer revision 1, this code has revision 2)"
        default VERSION hard; default GUIDANCE tam; default BALANCE 0.01; default BALANCE_MODE grad
        default EPOCHS 1000; default N_LAYERS 9; default BATCH_SIZE 1024
        default N_SAMPLES 1; default BACKTRACK 0; default FINAL free ;;
    qm9/digress)  # compliance 0.938
        PDC_STATUS="tuned (our best run)"
        default VERSION soft; default GAMMA 0
        default EPOCHS 1000; default N_LAYERS 9; default BATCH_SIZE 1024
        default N_SAMPLES 1; default BACKTRACK 0; default FINAL constructive; default PD_MASK 1 ;;
    # ------------------------------------------------------------------ untested defaults
    # Never run. Training = the same dataset's switch run (or planar's for tree/lobster, the
    # closest SPECTRE-style synthetic set we ran) with the noise changed; sampling = that noise's
    # recipe from comm20/enzymes (construct: 10 samples, backtracking; digress: soft CE-only
    # training, 1 sample, constructive ending + PD mask).
    planar/construct|tree/construct|lobster/construct)
        PDC_STATUS="untested default (planar switch training + construct-noise sampling recipe)"
        default VERSION hard; default EPOCHS 1000; default N_LAYERS 5; default BATCH_SIZE 64
        default N_SAMPLES 10; default BACKTRACK 10; default FINAL auto ;;
    planar/digress|tree/digress|lobster/digress)
        PDC_STATUS="untested default (planar epochs/layers/batch + digress recipe: soft, gamma 0, pd-mask)"
        default VERSION soft; default GAMMA 0; default EPOCHS 1000; default N_LAYERS 5; default BATCH_SIZE 64
        default N_SAMPLES 1; default BACKTRACK 0; default FINAL constructive; default PD_MASK 1 ;;
    tree/switch|lobster/switch)
        PDC_STATUS="untested default (copy of the planar/switch recipe)"
        default VERSION hard; default EPOCHS 1000; default N_LAYERS 5; default BATCH_SIZE 64
        default N_SAMPLES 10; default BACKTRACK 10; default FINAL auto ;;
    sbm/construct)
        PDC_STATUS="untested default (sbm switch training recipe, noise=construct)"
        default VERSION hard; default EPOCHS 20000; default N_LAYERS 5; default BATCH_SIZE 32
        default N_SAMPLES 10; default BACKTRACK 30; default FINAL auto ;;
    sbm/digress)
        PDC_STATUS="untested default (sbm epochs/layers/batch + digress recipe: soft, gamma 0, pd-mask)"
        default VERSION soft; default GAMMA 0; default EPOCHS 20000; default N_LAYERS 5; default BATCH_SIZE 32
        default N_SAMPLES 1; default BACKTRACK 0; default FINAL constructive; default PD_MASK 1 ;;
    *)
        die "no pd_construct defaults for dataset '$ds' with noise '$nz' (datasets: comm20 enzymes planar sbm tree lobster qm9; noise: switch construct digress)" ;;
    esac

    # ---- common to every run (training)
    default T 500
    default LR 2e-4
    default GAMMA 1.0              # soft version only; a hard run ignores it
    default LAMBDA_MASK 1.0        # hard version only
    default Q 10
    default GUIDANCE none
    default COMPLIANCE_LOSS ""
    default GAMMA_PDM 1.0
    default BALANCE 0
    default BALANCE_MODE value
    default BALANCE_CLIP 10        # revision-2 balancer only (no effect when balance = 0)
    default PROJECTOR none
    default LOCALITY 0
    default COND_PAIRING 0         # 1 = also condition on the PD pairing (not used by our best runs)
    default CKPT_EVERY 10
    default MAX_NODES 0
    default MAX_TRAIN 0
    default NUM_WORKERS 0
    # ---- common to every run (sampling)
    default TEMPERATURE 1.0
    default K_MAX 1
    default PD_MASK 0
    default PD_MASK_HARD 0
    default PD_MASK_STRENGTH 2.0
    default PROPERTY ""            # planar|tree: ConStruct-style property projector (not used by our best runs)
    default SAMPLE_BATCH 64
    default MAX_TARGETS 0          # 0 = every test target
    default SPLIT test
    default CKPT last.ckpt
    # ---- timing protocol
    default TIME_TARGETS 20
    default TIME_BATCH 64
}

# The grid's own protocol (run_pdc_grid.sh): every cell of a dataset trains with the same epochs and
# network, samples ONE graph per test diagram with no backtracking, and balances any compliance loss
# to CE (balance 0.01, grad mode). comm20 / enzymes / qm9 are the grids we ran; other datasets keep
# their best-run epochs and layers (untested grid).
pdc_grid_protocol() {
    case "$1" in
        comm20)  default EPOCHS 100000; default N_LAYERS 5 ;;
        enzymes) default EPOCHS 16700;  default N_LAYERS 8 ;;
        qm9)     default EPOCHS 1000;   default N_LAYERS 9; default BATCH_SIZE 1024 ;;
    esac
    default N_SAMPLES 1; default BACKTRACK 0; default TEMPERATURE 1.0
}
