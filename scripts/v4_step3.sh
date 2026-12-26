#!/usr/bin/env bash
# Step 3 (detached): track 2 (calibration audit) in background; track 1 (GO Stanford calibration -> item caches ->
# evaluation of pre-registered configurations on the frozen items) in foreground; then the report.
# Launch: setsid nohup scripts/v4_step3.sh > runs/v4/step3.out 2>&1 < /dev/null &
set -uo pipefail
PY=~/venvs/trnwm/bin/python
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
O=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/step3.log; }
filt() { grep -v -E "Warn|enc = nn|warn"; }
log "track 2: calibration audit (background)"
( $PY -m trnwm.calib_audit 2>&1 | filt > $O/calib_audit.log; echo "[$(date '+%F %T')] track 2 done" >> $O/step3.log ) &
T2=$!
log "track 1: GO Stanford embodiment calibration (calibration pool only)"
$PY -m trnwm.go_setup 2>&1 | filt > $O/go_setup.log
log "track 1: item caches"
$PY -m trnwm.itemcache recon scand sacson tartan go_stanford 2>&1 | filt > $O/itemcache.log
log "track 1: evaluation on frozen items"
$PY -m trnwm.eval_items recon scand sacson tartan go_stanford 2>&1 | filt > $O/eval_items.log
log "track 1 done; waiting for track 2"
wait $T2
$PY -m trnwm.report_v4_step3 2>&1 | filt | tee -a $O/step3.log
log "STEP 3 DONE"
echo "STEP 3 DONE $(date '+%F %T')" > $O/STEP3_DONE
