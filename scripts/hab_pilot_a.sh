#!/bin/bash
# Habitat pilot (a), zero-shot (pre-registered: proposal/habitat_pilot_a.md)
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
PY=~/venvs/trnwm/bin/python; OUT=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/hab_pilot
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { echo "[$(date '+%F %T')] $*" | tee -a $OUT/pipeline.log; }
for A in ${AGENTS:-S-32 PRIOR E1 RANDOM}; do
  log "run $A"; $PY -m trnwm.hab_agent run $A > $OUT/run_$A.log 2>&1 || log "run $A FAILED"
done
log "report"; $PY -m trnwm.hab_agent report > $OUT/report.log 2>&1 || log "report FAILED"
log "DONE"; touch $OUT/DONE
