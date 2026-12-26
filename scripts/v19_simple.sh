#!/bin/bash
# v19 simple planner (pre-registered: proposal/simple_planner_v19.md)
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
PY=~/venvs/trnwm/bin/python; OUT=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v19
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { echo "[$(date '+%F %T')] $*" | tee -a $OUT/pipeline.log; }
log "dev item cache (Expert 1, visual speed)"; $PY -m trnwm.eval_simple devcache > $OUT/devcache.log 2>&1 || { log "devcache FAILED"; exit 1; }
log "dev evaluation";   $PY -m trnwm.eval_simple dev > $OUT/dev.log 2>&1 || { log "dev FAILED"; exit 1; }
if $PY -c "import json,sys; sys.exit(0 if json.load(open('$OUT/dev_decision.json'))['accepted'] else 1)"; then
  log "accepted on dev -> single test run"; $PY -m trnwm.eval_simple test > $OUT/test.log 2>&1 || log "test FAILED"
else
  log "rejected on dev -> no test run (pre-registered)"; $PY -m trnwm.eval_simple report > $OUT/report.log 2>&1
fi
log "DONE"; touch $OUT/DONE
