#!/usr/bin/env bash
# plots.sh -- Pareto plots (PD compliance vs each metric) from results/metrics.csv into results/plots/.
#
# Usage: bash plots.sh [--results DIR] [--csv FILE] [--out DIR] [--exclude LIST]
#
# Examples:
#   bash plots.sh                    # after bash evaluate.sh
#   bash plots.sh --exclude smoke    # leave out rows whose method_id contains these (comma list)
#   bash plots.sh --results DIR      # the --results DIR evaluate.sh wrote to
#
# One plot per metric with every method (marker shape) and dataset (colour): x = PD compliance (%),
# top right is better (lower-is-better metrics have an inverted y axis), unconditional baselines at
# 0 %, and a ring marks the best neural method per dataset. Writes pareto_combined.tex (pgfplots,
# one figure* per metric), pareto_combined_preamble.tex, preview_combined.tex (compiles on its own)
# and png/*.png.
set -euo pipefail
source "$(dirname "$0")/common/common.sh"
parse_flags "$@"
default RESULTS "${REPRO_RESULTS:-$REPRO/results}"          # same flag as evaluate.sh
default CSV "$RESULTS/metrics.csv"
default OUT "$RESULTS/plots"
default EXCLUDE ""
if [[ -n "${HELP:-}" ]]; then
    print_header
    echo; echo "Current values: --csv $CSV  --out $OUT  --exclude '$EXCLUDE'"
    exit 0
fi
[[ -f "$CSV" ]] || die "no $CSV: run  bash evaluate.sh  first"
ARGS=(-m eval.pareto --csv "$CSV" --out "$OUT")
if [[ -n "$EXCLUDE" ]]; then
    # shellcheck disable=SC2046
    set -- $(echo "$EXCLUDE" | tr ',' ' ')
    ARGS+=(--exclude "$@")
fi
echo "+ python ${ARGS[*]}"
run_py pdgraph "${ARGS[@]}"
log "plots in $OUT (pdflatex $OUT/preview_combined.tex for the pgfplots version)"
