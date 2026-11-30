#!/usr/bin/env bash
# run_all.sh — Reproduce every experiment and figure of the repository.
#
# Usage (from anywhere):
#     bash run_all.sh
#     PYTHON=.venv/bin/python bash run_all.sh     # use a specific interpreter
#
# Text results go to results/{alpha_linesearch,fixed_alpha}/, figures to
# figures/, and one log per script to logs/. The whole run takes about
# two hours on a laptop (Apple M2); the subgroup experiments dominate.
set -u
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
mkdir -p logs

# run <log-name> <script> [args...]: run one script, keep its output in logs/.
run() {
    local name="$1"; shift
    echo "[$(date +%H:%M:%S)] $name ..."
    if "$PY" "$@" > "logs/$name.log" 2>&1; then
        echo "    ok"
    else
        echo "    *** FAILED -> see logs/$name.log"
    fi
}

# 1. Regression test: PJS must never exceed a published optimum.
"$PY" verify_bks.py | tail -3
if [ "${PIPESTATUS[0]}" -ne 0 ]; then
    echo "verify_bks.py FAILED — stopping here."
    exit 1
fi

# 2. Experiments, in both alpha modes. The per-instance alpha line search
#    (--alpha-linesearch) is the setting reported in the theses; the fixed
#    alpha = 0.7 run is kept for comparison.
for mode in alpha_linesearch fixed_alpha; do
    if [ "$mode" = alpha_linesearch ]; then flag=(--alpha-linesearch); else flag=(); fi
    run "all_instances_$mode"               all_instances.py               ${flag[@]+"${flag[@]}"}
    run "regulator_$mode"                   regulator.py                   ${flag[@]+"${flag[@]}"}
    run "regulator_coverage_$mode"          regulator_coverage.py          ${flag[@]+"${flag[@]}"}
    run "regulator_subgroups_$mode"         regulator_subgroups.py         ${flag[@]+"${flag[@]}"}
    run "cross_audit_$mode"                 cross_audit.py                 ${flag[@]+"${flag[@]}"}
    run "subgroups_seed_sensitivity_$mode"  subgroups_seed_sensitivity.py  ${flag[@]+"${flag[@]}"}
    run "pareto_frontier_$mode"             pareto_frontier.py             ${flag[@]+"${flag[@]}"}
    run "pareto_tmax_$mode"                 pareto_tmax.py                 ${flag[@]+"${flag[@]}"}
done

# 3. Experiments that do not depend on the alpha mode.
run alpha_line_search   alpha_line_search.py    # sweep of alpha on the baseline
run static_baseline     static_baseline.py      # always fixed alpha = 0.7

# 4. Figures built from the line-search results.
run make_figures            make_figures.py
run plot_frontiers_overlay  plot_frontiers_overlay.py
run plot_audit_ecdf         plot_audit_ecdf.py
run plot_cross_audit        plot_cross_audit.py

echo "[$(date +%H:%M:%S)] done."
