#!/bin/bash
# v22 P2 distance-bounded planning (pre-registered: proposal/p2_v22.md)
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
PY=~/venvs/trnwm/bin/python; OUT=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v22
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $OUT
log() { echo "[$(date '+%F %T')] $*" | tee -a $OUT/pipeline.log; }
[ -f $OUT/dev_items/tartan.json ] || { log "items"; $PY -m trnwm.eval_p2 items > $OUT/items.log 2>&1 || { log "items FAILED"; exit 1; }; }
[ -f $OUT/itemcache_dev/tartan.npz ] || { log "cache"; $PY -m trnwm.eval_p2 cache > $OUT/cache.log 2>&1 || { log "cache FAILED"; exit 1; }; }
log "dev";   $PY -m trnwm.eval_p2 dev > $OUT/dev.log 2>&1 || { log "dev FAILED"; exit 1; }
if $PY -c "import json,sys; sys.exit(0 if json.load(open('$OUT/dev_decision.json'))['test_allowed'] else 1)"; then
  log "accepted on dev -> single test run"; $PY -m trnwm.eval_p2 test > $OUT/test.log 2>&1 || log "test FAILED"
else
  log "not accepted on dev -> no test run (pre-registered)"; $PY -m trnwm.eval_p2 report > $OUT/report.log 2>&1
fi
log "DONE"; touch $OUT/DONE
