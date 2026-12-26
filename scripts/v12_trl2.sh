#!/usr/bin/env bash
# TRL-v2 validation (proposal/wm_novel_mechanisms.md §10, §10a). Validation data only. Outputs: runs/v12/.
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
O=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v12
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRNWM_MMAP=1
echo "[$(date '+%F %T')] TRL-v2 start" >> $O/pipeline.log
~/venvs/trnwm/bin/python -m trnwm.trl2 2>&1 | grep --line-buffered -v -E "Warn|warn|enc = nn|Loading weights" > $O/eval.log
echo "[$(date '+%F %T')] TRL-v2 done" >> $O/pipeline.log
echo "TRL2 DONE $(date '+%F %T')" > $O/DONE
