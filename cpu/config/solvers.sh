# cpu/config/solvers.sh -- per-dataset defaults of the exact solvers (run_cpsat.sh, run_algo3.sh).
# A flag or an environment variable of the same name wins (common/common.sh `default`).
#
# Both run topo_gfn.time_to_k on the TEST split's diagrams, one graph per solver call:
#   MODE=fixed : every PD gets the whole BUDGET seconds of generation (--fixed-budget), keeping every
#                compliant graph (SAVE_MAX per PD in the graphs file)
#   MODE=ttk   : stop a PD after K compliant graphs or BUDGET seconds (time-to-k)
#   WORKERS    : CP-SAT search workers in one solve call (cpsat) / independent processes per PD (algo3)
#
# comm20, enzymes, planar and sbm use the settings of our runs; tree, lobster and qm9 were never
# run, so their budgets are untested guesses.

cpsat_defaults() {   # cpsat_defaults <dataset>
    case "$1" in
        comm20)  # our reported run used a separate bulk-generation script (up to 1000 distinct graphs
                 # per PD, 32 workers, not in this package); closest time_to_k setting: 100 s, 32 workers
                 default MODE fixed; default BUDGET 100;  default WORKERS 32; default K 5 ;;
        enzymes) # time-to-k, 32 CP-SAT workers, stop at k=5 or 1800 s per PD
                 default MODE ttk;   default BUDGET 1800; default WORKERS 32; default K 5 ;;
        planar)  # as comm20: bulk run in our results; closest time_to_k setting: 200 s, 32 workers
                 default MODE fixed; default BUDGET 200;  default WORKERS 32; default K 5 ;;
        sbm)     # 64 CP-SAT workers, fixed budget 2100 s per PD
                 default MODE fixed; default BUDGET 2100; default WORKERS 64; default K 5 ;;
        tree|lobster)   # untested default: stop at 10 graphs (the evaluation cap) per PD
                 default MODE ttk;   default BUDGET 600;  default WORKERS 32; default K 10 ;;
        qm9)     # untested default: 354 small targets (<= 9 heavy atoms)
                 default MODE ttk;   default BUDGET 60;   default WORKERS 8;  default K 10 ;;
        *) die "unknown dataset '$1' (comm20|enzymes|planar|sbm|tree|lobster|qm9)" ;;
    esac
    default TIME_LIMIT "$BUDGET"    # seconds per solve call
    default SAVE_MAX 1000           # compliant graphs kept per PD in the graphs file (counts cover all)
}

algo3_defaults() {   # algo3_defaults <dataset>
    case "$1" in
        comm20)  # fixed wall-clock budget 100 s per PD, 1 process
                 default MODE fixed; default BUDGET 100;  default WORKERS 1; default K 5 ;;
        enzymes) # fixed wall-clock budget 120 s per PD, 1 process
                 default MODE fixed; default BUDGET 120;  default WORKERS 1; default K 5 ;;
        planar)  # fixed wall-clock budget 200 s per PD, 1 process
                 default MODE fixed; default BUDGET 200;  default WORKERS 1; default K 5 ;;
        sbm)     # fixed wall-clock budget 2100 s per PD, 1 process
                 default MODE fixed; default BUDGET 2100; default WORKERS 1; default K 5 ;;
        tree|lobster)   # untested default
                 default MODE fixed; default BUDGET 120;  default WORKERS 1; default K 5 ;;
        qm9)     # untested default
                 default MODE fixed; default BUDGET 10;   default WORKERS 1; default K 5 ;;
        *) die "unknown dataset '$1' (comm20|enzymes|planar|sbm|tree|lobster|qm9)" ;;
    esac
    default SAVE_MAX 1000
}

# --smoke: 2 targets, a few seconds per PD, few workers (set before the per-dataset defaults)
solver_smoke_defaults() {
    default MAX_TARGETS 2
    default BUDGET 3
    default TIME_LIMIT 3
    default WORKERS 2
    default MODE fixed
    default SAVE_MAX 20
}
