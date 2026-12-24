"""timing.json + SAMPLES for a topo_gfn.time_to_k run (run_cpsat.sh, run_algo3.sh).

    python -m eval.ttk_timing <out> <time_to_k/....json>

seconds_per_sample = generation wall-clock seconds per RETURNED graph: sum over PDs of the time spent
(failed attempts included; the off-clock diagram check excluded) / graphs returned. Exact solvers
return only compliant graphs, so this is also seconds_per_compliant. With N Algorithm 3 processes
per PD the time is the PD's wall time (all N run in parallel), see "hardware".
"""
import json
import os
import sys


def main(out, js):
    J = json.load(open(js))
    P = J.get("per_target", [])
    spent = sum(float(p.get("seconds_spent") or 0.0) for p in P)
    ok = sum(int(p.get("compliant") or 0) for p in P)
    att = sum(int(p.get("attempts") or 0) for p in P)
    hw = J.get("hardware", "cpu")
    t = {"method": J.get("method"), "dataset": J.get("dataset"), "split": J.get("split"),
         "seconds_per_sample": (spent / ok) if ok else None,
         "seconds_per_compliant": (spent / ok) if ok else None,
         "seconds_per_attempt": (spent / att) if att else None,
         "n_samples": ok, "attempts": att, "seconds_total": spent, "batch": 1,
         "targets_done": J.get("targets_done"), "n_targets": J.get("n_targets"),
         "targets_reached_k": J.get("targets_reached_k"), "k": J.get("k"),
         "fixed_budget": J.get("fixed_budget"), "max_seconds_per_pd": J.get("max_seconds"),
         "hardware": hw, "source": (os.path.relpath(js, out) if os.path.abspath(js).startswith(os.path.abspath(out) + os.sep)
                                     else os.path.abspath(js)),
         "definition": "generation wall-clock seconds per returned graph (failed attempts included, "
                       "compliance check excluded), from topo_gfn.time_to_k"}
    with open(os.path.join(out, "timing.json"), "w") as f:
        json.dump(t, f, indent=1)
    g = js[:-len(".json")] + ".graphs.jsonl"
    with open(os.path.join(out, "SAMPLES"), "w") as f:
        f.write(f"{os.path.abspath(g)} ttk_jsonl\n")          # one line "<abs path> <format>" (all run_*.sh)
    print(f"[timing] {ok} graphs returned over {len(P)} PDs, {spent:.1f} s -> "
          f"{t['seconds_per_sample'] if ok else 'n/a'} s per graph ({hw}); wrote {out}/timing.json, {out}/SAMPLES")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
