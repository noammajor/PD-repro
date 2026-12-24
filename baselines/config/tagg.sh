# baselines/config/tagg.sh -- TAGG baseline (run_tagg.sh, PD-conditional arm) defaults per dataset
# = our best runs.
# Sourced by run_tagg.sh after flag parsing: `default VAR value` only fills what the user did not set
# (flag or environment variable), so every value here can be overridden.
#
# Each run = baselines/tagg/configs/experiment/<ds>.yaml plus the overrides below. All runs: marginal
# transition, cosine schedule, extra_features all, lr 1e-4, weight decay 1e-12, dv = 64 (landscape
# L=4, S=16), then the conditional arm with 10 samples per test graph, each conditioned on that
# graph's landscape mu_G0 and node count.
#
#   dataset  overrides on top of configs/experiment/<ds>.yaml
#   comm20   train.n_epochs=20000 model.lambda_train=[1,0]
#   enzymes  train.n_epochs=3000 train.batch_size=64
#   planar   train.n_epochs=10000
#   sbm      model.use_pdm_loss=0.0001
#   tree     model.use_pdm_loss=0   (no PDM loss: best of our PDM-weight sweep)
#   lobster  model.use_pdm_loss=0
#   qm9      UNTESTED DEFAULT (never run): configs/experiment/qm9.yaml
#
# Our comm20 / enzymes / planar runs used torch 2.5.1 + CUDA 12.1 on x86-64 (baselines/envs/tagg.yml);
# the sbm / tree / lobster runs used an aarch64 GH200 environment
# (baselines/tagg/scripts/tagg_aarch64.yml).
# BEST_RUN is informational: it is printed by --help and saved in run_config.txt.

tagg_defaults() {
    local ds="$1"
    case "$ds" in
      comm20)
        default BEST_RUN "tuned (our best run)"
        default EPOCHS 20000;  default BATCH_SIZE 256
        default N_LAYERS 8;    default DIFFUSION_STEPS 500
        default MLP_X 256; default MLP_E 128; default MLP_Y 128
        default DX 256; default DE 64; default DY 64; default N_HEAD 8
        default FF_X 256; default FF_E 128; default FF_Y 128
        default ALPHA_1 1;     default PDM_WEIGHT 0.001     # alpha_1 = 1, not the 0.001 of TAGG's paper (Table 6)
        default CHECK_VAL_EVERY 100; default SAMPLE_EVERY_VAL 10
        default SAMPLES_TO_GENERATE 20; default SAMPLES_TO_SAVE 20
        default FINAL_SAMPLES 20; default FINAL_SAVE 20; default FINAL_CHAINS 10 ;;
      enzymes)
        default BEST_RUN "tuned (our best run)"
        default EPOCHS 3000;   default BATCH_SIZE 64        # the config's 256 runs out of GPU memory
        default N_LAYERS 8;    default DIFFUSION_STEPS 500
        default MLP_X 256; default MLP_E 128; default MLP_Y 128
        default DX 256; default DE 64; default DY 64; default N_HEAD 8
        default FF_X 256; default FF_E 128; default FF_Y 128
        default ALPHA_1 1;     default PDM_WEIGHT 0.0001
        default CHECK_VAL_EVERY 100; default SAMPLE_EVERY_VAL 10
        default SAMPLES_TO_GENERATE 20; default SAMPLES_TO_SAVE 20
        default FINAL_SAMPLES 117; default FINAL_SAVE 20; default FINAL_CHAINS 10 ;;
      planar)
        default BEST_RUN "tuned (our best run)"
        default EPOCHS 10000;  default BATCH_SIZE 64
        default N_LAYERS 10;   default DIFFUSION_STEPS 1000
        default MLP_X 128; default MLP_E 64; default MLP_Y 128
        default DX 256; default DE 64; default DY 64; default N_HEAD 8
        default FF_X 256; default FF_E 64; default FF_Y 256
        default ALPHA_1 1;     default PDM_WEIGHT 0.001
        default CHECK_VAL_EVERY 100; default SAMPLE_EVERY_VAL 4
        default SAMPLES_TO_GENERATE 40; default SAMPLES_TO_SAVE 9
        default FINAL_SAMPLES 40; default FINAL_SAVE 30; default FINAL_CHAINS 20 ;;
      sbm)
        default BEST_RUN "tuned (our best run)"
        default EPOCHS 1000;   default BATCH_SIZE 12
        default N_LAYERS 8;    default DIFFUSION_STEPS 1000
        default MLP_X 128; default MLP_E 64; default MLP_Y 128
        default DX 256; default DE 64; default DY 64; default N_HEAD 8
        default FF_X 256; default FF_E 64; default FF_Y 256
        default ALPHA_1 1;     default PDM_WEIGHT 0.0001
        default CHECK_VAL_EVERY 100; default SAMPLE_EVERY_VAL 4
        default SAMPLES_TO_GENERATE 40; default SAMPLES_TO_SAVE 9
        default FINAL_SAMPLES 40; default FINAL_SAVE 30; default FINAL_CHAINS 20 ;;
      tree)
        default BEST_RUN "tuned (our best run)"
        default EPOCHS 1000;   default BATCH_SIZE 64
        default N_LAYERS 10;   default DIFFUSION_STEPS 1000
        default MLP_X 128; default MLP_E 64; default MLP_Y 128
        default DX 256; default DE 64; default DY 64; default N_HEAD 8
        default FF_X 256; default FF_E 64; default FF_Y 256
        default ALPHA_1 1;     default PDM_WEIGHT 0
        default CHECK_VAL_EVERY 100; default SAMPLE_EVERY_VAL 4
        default SAMPLES_TO_GENERATE 20; default SAMPLES_TO_SAVE 9
        default FINAL_SAMPLES 40; default FINAL_SAVE 20; default FINAL_CHAINS 10 ;;
      lobster)
        default BEST_RUN "tuned (our best run)"
        default EPOCHS 1000;   default BATCH_SIZE 32
        default N_LAYERS 10;   default DIFFUSION_STEPS 1000
        default MLP_X 128; default MLP_E 64; default MLP_Y 128
        default DX 256; default DE 64; default DY 64; default N_HEAD 8
        default FF_X 256; default FF_E 64; default FF_Y 256
        default ALPHA_1 1;     default PDM_WEIGHT 0
        default CHECK_VAL_EVERY 100; default SAMPLE_EVERY_VAL 4
        default SAMPLES_TO_GENERATE 20; default SAMPLES_TO_SAVE 9
        default FINAL_SAMPLES 20; default FINAL_SAVE 20; default FINAL_CHAINS 10 ;;
      qm9)
        default BEST_RUN "UNTESTED DEFAULT (TAGG never trained on qm9)"
        default EPOCHS 200;    default BATCH_SIZE 512
        default N_LAYERS 8;    default DIFFUSION_STEPS 500
        default MLP_X 256; default MLP_E 128; default MLP_Y 128
        default DX 256; default DE 64; default DY 64; default N_HEAD 8
        default FF_X 256; default FF_E 128; default FF_Y 128
        default ALPHA_1 1;     default PDM_WEIGHT 0.001
        default CHECK_VAL_EVERY 10; default SAMPLE_EVERY_VAL 10
        default SAMPLES_TO_GENERATE 64; default SAMPLES_TO_SAVE 9
        default FINAL_SAMPLES 354; default FINAL_SAVE 20; default FINAL_CHAINS 10 ;;
      *) die "unknown dataset '$ds' (comm20|enzymes|planar|sbm|tree|lobster|qm9)" ;;
    esac

    # ---- shared by every best run ----
    default LR 0.0001
    default WEIGHT_DECAY 1e-12
    default TRANSITION marginal
    default NOISE_SCHEDULE cosine
    default EXTRA_FEATURES all
    default DV 64                       # landscape dimension L*S = 4*16; fixed by the data processing
    default COND_SAMPLES 10             # samples per shared test graph in the conditional arm
    default NUMBER_CHAIN_STEPS 50
    default TIME_BATCH 64               # timing: samples per sample_batch call
    default TIME_BATCHES 2              # timing: timed calls after the warm-up
}
