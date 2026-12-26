#!/usr/bin/env bash
# GO Stanford redo after the setup crash + focal-length deviation. Waits for the main Step 3 pipeline to finish
# (avoids races on cache/go_stanford), then: embodiment calibration -> item cache -> evaluation -> report.
set -uo pipefail
PY=~/venvs/trnwm/bin/python
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
O=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/step3.log; }
filt() { grep -v -E "Warn|enc = nn|warn|Loading weights"; }
while [ ! -f $O/STEP3_DONE ]; do sleep 20; done
log "GO Stanford redo: embodiment calibration"
$PY -m trnwm.go_setup 2>&1 | filt > $O/go_setup2.log
log "GO Stanford redo: item cache"
$PY -m trnwm.itemcache go_stanford 2>&1 | filt >> $O/itemcache.log
log "GO Stanford redo: evaluation"
$PY -m trnwm.eval_items go_stanford 2>&1 | filt > $O/eval_items_go.log
$PY -m trnwm.report_v4_step3 2>&1 | filt | tee -a $O/step3.log
log "GO STANFORD REDO DONE"
echo "GO STANFORD REDO DONE $(date '+%F %T')" > $O/GO_DONE
