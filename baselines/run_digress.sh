#!/usr/bin/env bash
# run_digress.sh -- DiGress, unconditional baseline (--variant tagg = DiGress + TAGG's module: PDM loss
# + TAM bias). train -> sample -> time
#
# Usage: bash baselines/run_digress.sh --dataset <name> [--variant plain|tagg] [--flag value ...]
#
# Examples:
#   bash baselines/run_digress.sh --dataset comm20         # our best settings (variant tagg for comm20)
#   bash baselines/run_digress.sh --dataset sbm --smoke    # tiny CPU run
#   bash baselines/run_digress.sh --dataset planar --help  # every flag with its planar default
#
# Runs run_construct.sh with the DiGress drivers train_digress[_tagg].py (ConStruct backbone,
# marginal transition, no projector) and the defaults of baselines/config/digress.sh; same data,
# stages, test protocol and timing. Outputs under outputs/digress/<dataset>/<variant>/.
set -euo pipefail
REPRO_BASELINE_METHOD=digress exec bash "$(cd "$(dirname "$0")" && pwd)/run_construct.sh" "$@"
