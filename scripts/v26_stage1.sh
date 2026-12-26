#!/bin/bash
# v26 stage 1 (proposal/speed_v26.md): five speed-network variants on fold 0, two at a time, then the held-out check
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
export TRNWM_ROOT=${TRNWM_ROOT:-$PWD}; PY=~/venvs/trnwm/bin/python; O=$TRNWM_ROOT/runs/v26; mkdir -p $O
log(){ echo "[$(date '+%F %T')] $*" | tee -a $O/pipeline.log; }
tr(){ n=$1; shift; [ -e $O/${n}_f0.pt ] && return; log "train $n"; $PY -m trnwm.speednet2 train --name $n --fold 0 "$@" > $O/train_${n}_f0.log 2>&1 || log "$n FAILED"; }
tr base & tr all --balance --residual --depth & wait
tr bal --balance & tr res --residual & wait
tr dep --depth
log check; $PY -m trnwm.speednet2 check base bal res dep all > $O/check.log 2>&1 && log DONE || log "check FAILED"
