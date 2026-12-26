#!/usr/bin/env bash
# Stage A2 diagnostics (detached): D3 on CPU in parallel with D1+D4 then D2+D5 on GPU; then the verdict report.
# Launch: setsid nohup scripts/v4_diag.sh > runs/v4/diag.out 2>&1 < /dev/null &
set -uo pipefail
PY=~/venvs/trnwm/bin/python
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
O=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v4
mkdir -p $O/diag
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/diag.log; }
filt() { grep -v -E "Warn|enc = nn|warn"; }
log "start D3 (CPU, background)"
( $PY -m trnwm.diag_v4 d3 2>&1 | filt > $O/diag/d3.log ) &
D3=$!
log "start D1+D4"
$PY -m trnwm.diag_v4 d1d4 2>&1 | filt > $O/diag/d1d4.log
log "start D2+D5"
$PY -m trnwm.diag_v4 d2d5 2>&1 | filt > $O/diag/d2d5.log
wait $D3
log "D3 finished"
$PY -m trnwm.report_v4_diag 2>&1 | filt | tee -a $O/diag.log
log "V4 DIAGNOSTICS DONE"
echo "V4 DIAGNOSTICS DONE $(date '+%F %T')" > $O/DIAG_DONE
