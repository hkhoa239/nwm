#!/usr/bin/env bash
# TRL validation stage (proposal/wm_novel_mechanisms.md §5, §8). Validation data only. Outputs: runs/v11/.
set -uo pipefail
PY=~/venvs/trnwm/bin/python
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
O=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v11
mkdir -p $O
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRNWM_MMAP=1
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/pipeline.log; }
filt() { grep --line-buffered -v -E "Warn|warn|enc = nn|Loading weights"; }
log "TRL: train variance head (3000 steps, frozen v3 residual)"
$PY -m trnwm.trl train --steps 3000 2>&1 | filt > $O/train_varhead.log
log "TRL: validation evaluation (Q1-Q4, controls)"
$PY -m trnwm.trl eval 2>&1 | filt > $O/eval.log
log "TRL DONE"
echo "TRL DONE $(date '+%F %T')" > $O/DONE
