#!/usr/bin/env bash
# Run 3 entry point (design: src/run3/RUN3_DESIGN.md). Re-uses src/run2 modules unchanged.
# Deterministic: all random streams seeded (pymoo seed = run seed; repair 10000+seed; duplicate filter
# 20000+seed; RS/PLS rng = seed; tuning seeds 100-109; P1 subset studies 31; P5 samples 5/7; P6 LHS 2027).
# Resumable: every optimisation run is stored in <root>/cache_run3[_smoke]/<part>/<instance>/<run>.{pkl,npz} as
# soon as it ends and is skipped when present; delete that folder for a from-scratch run.
# Usage:
#   SMOKE:  RUN3_SMOKE=1 bash src/run3/run_all.sh 4      -> results/run3_smoke/, logs/run3_smoke/
#   FULL:   bash src/run3/run_all.sh 4                   -> results/run3/,       logs/run3/
#   subset: RUN3_PARTS="P0 P5 P6" bash src/run3/run_all.sh 4
# pandapower (P5d) runs in a separate venv so that the pinned numpy/pandas of the benchmark are not changed:
#   python3 -m venv /opt/venv_pp && /opt/venv_pp/bin/pip install pandapower pyarrow   (created below if missing)
set -euo pipefail
NPROC=${1:-4}
export RUN3_SMOKE=${RUN3_SMOKE:-0}
PARTS=${RUN3_PARTS:-"P0 P7 P1 P1A P2 P3 P4 P5 P6 P8 EST"}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
TAG=$([ "$RUN3_SMOKE" = "1" ] && echo run3_smoke || echo run3)
LOG="$ROOT/logs/$TAG/"; mkdir -p "$LOG" "$ROOT/results/$TAG/"
export RUN3_PP_PYTHON=${RUN3_PP_PYTHON:-/opt/venv_pp/bin/python}
if [ ! -x "$RUN3_PP_PYTHON" ]; then
  (python3 -m venv /opt/venv_pp && /opt/venv_pp/bin/pip install -q pandapower pyarrow) > "${LOG}venv_pp.log" 2>&1 || echo "pandapower venv could not be created; P5(d) will be skipped" | tee -a "${LOG}run_all.log"
fi
PY="python3 -u"
cd "${TMPDIR:-/tmp}"   # run from a local folder: a transiently unavailable network-mount cwd breaks Python imports
STAGES="$ROOT/results/$TAG/stage_times.csv"; [ -f "$STAGES" ] || echo "stage,start_utc,end_utc,seconds,exit" > "$STAGES"
stage () {   # stage NAME command...
  local name=$1; shift; local t0=$(date +%s); local s0=$(date -u +%FT%TZ)
  echo "[$s0] $name start" | tee -a "${LOG}run_all.log"
  set +e; "$@" > "${LOG}${name}.log" 2>&1; local rc=$?; set -e
  local t1=$(date +%s); echo "$name,$s0,$(date -u +%FT%TZ),$((t1-t0)),$rc" >> "$STAGES"
  echo "[$(date -u +%FT%TZ)] $name end rc=$rc ($((t1-t0)) s)" | tee -a "${LOG}run_all.log"
  [ $rc -eq 0 ] || { echo "stage $name failed, see ${LOG}${name}.log"; exit $rc; }
}
echo "run3 start $(date -u +%FT%TZ) smoke=$RUN3_SMOKE nproc=$NPROC parts=$PARTS" | tee -a "${LOG}run_all.log"
for P in $PARTS; do
  case $P in
    P0)  stage p0_precheck   $PY "$HERE/p0_precheck.py" ;;
    P7)  stage p7_harder     $PY "$HERE/p7_harder.py" ;;
    P1)  stage p1_bench      $PY "$HERE/p1_bench.py" "$NPROC" ;;
    P1A) stage p1_pooled     $PY "$HERE/p1_pooled.py" ;;
    P2)  stage p2_mechanism  $PY "$HERE/p2_mechanism.py" "$NPROC" ;;
    P3)  stage p3_cap        $PY "$HERE/p3_cap.py" "$NPROC" ;;
    P4)  stage p4_tuning     $PY "$HERE/p4_tuning.py" "$NPROC" ;;
    P5)  stage p5_pfcheck    $PY "$HERE/p5_pfcheck.py" "$NPROC" ;;
    P6)  stage p6_reliability $PY "$HERE/p6_reliability.py" "$NPROC" ;;
    P8)  stage p8_outcomes   $PY "$HERE/p8_outcomes.py" ;;
    EST) if [ "$RUN3_SMOKE" = "1" ]; then stage estimate_cost $PY "$HERE/estimate_cost.py"; fi ;;
    *) echo "unknown part $P"; exit 2 ;;
  esac
done
echo "run3 end $(date -u +%FT%TZ)" | tee -a "${LOG}run_all.log"
