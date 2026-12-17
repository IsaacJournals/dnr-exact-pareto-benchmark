#!/usr/bin/env bash
# Run 2 entry point: reproduces every run-2 output from the run-1 exhaustive tables.
# Deterministic given the seeds (tuning 100-104, benchmark 0-29, mechanisms 2026); wall-clock
# columns (wall_s_*, cpu_s_*) are the only fields that differ between executions.
# The benchmark (r3) stores every finished run in <root>/cache_run2/bench/ and skips runs already
# stored there (resumable); delete that folder (or pass --force to r3_bench.py) for a from-scratch run.
# Total about 7 h on 4 cores (r3 dominates).
# Usage: bash src/run2/run_all.sh [nproc] [RUN_LABEL]
#   expects the layout  <root>/src (run-1 code), <root>/src/run2, <root>/data, <root>/results (run-1 outputs)
#   outputs go to $PARETO_OUT/{results,figures,logs}/run2/ (default: the repository root)
set -euo pipefail
NPROC=${1:-4}
export RUN_LABEL=${2:-STANDARD_RUN}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
export PARETO_OUT=${PARETO_OUT:-$REPO_ROOT}
LOG="${PARETO_OUT%/}/logs/run2/"
mkdir -p "$LOG"
PY="python -u"
cd "$HERE"
echo "run2 start $(date -u +%FT%TZ) label=$RUN_LABEL nproc=$NPROC" | tee -a "${LOG}run_all.log"
$PY r1_checks.py              > "${LOG}r1_checks.log" 2>&1
$PY r2_tune.py "$NPROC"       > "${LOG}r2_tune.log" 2>&1
$PY r2b_operator_check.py     > "${LOG}r2b_operator_check.log" 2>&1
$PY r3_bench.py "$NPROC" 33-R0,69-R0,33-R1,33-R2,69-R1,69-R2,69-R0-F3 > "${LOG}r3_bench.log" 2>&1
$PY r4_mechanisms.py          > "${LOG}r4_mechanisms.log" 2>&1
$PY r5_stats.py               > "${LOG}r5_stats.log" 2>&1
$PY r6_figures.py             > "${LOG}r6_figures.log" 2>&1
$PY r6_figures.py --verify   >> "${LOG}r6_figures.log" 2>&1
$PY r7_docs.py                > "${LOG}r7_docs.log" 2>&1
echo "run2 end $(date -u +%FT%TZ)" | tee -a "${LOG}run_all.log"
