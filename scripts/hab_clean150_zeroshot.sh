#!/bin/bash
# Clean150 zero-shot test run (pre-registered: proposal/habitat_clean150_zeroshot.md). Waits for the dev pilot to finish.
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
PY=~/venvs/trnwm/bin/python; R=${TRNWM_ROOT:-/mnt/data1/latent_nav}; OUT=$R/runs/hab_clean150; TASKS=$R/external/injepa_clean150/clean150_tasks.json
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $OUT
log() { echo "[$(date '+%F %T')] $*" | tee -a $OUT/pipeline.log; }
log "waiting for dev pilot (runs/hab_pilot/DONE)"
while [ ! -f $R/runs/hab_pilot/DONE ]; do sleep 30; done
for S in 0 1 2; do
  for A in S-32 PRIOR; do
    log "run $A seed $S"; $PY -m trnwm.hab_agent run $A $TASKS $OUT $S > $OUT/run_${A}_s$S.log 2>&1 || log "run $A seed $S FAILED"
  done
done
log "report"; $PY -m trnwm.hab_clean150 report > $OUT/report.log 2>&1 || log "report FAILED"
log "DONE"; touch $OUT/DONE
