#!/usr/bin/env bash
# Options 2 and 3 (proposal/wm_novel_mechanisms.md §12). Validation only. Outputs: runs/v13/.
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
O=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v13
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRNWM_MMAP=1
echo "[$(date '+%F %T')] options 2+3 start" >> $O/pipeline.log
~/venvs/trnwm/bin/python -m trnwm.trl3 2>&1 | grep --line-buffered -v -E "Warn|warn|enc = nn|Loading weights" > $O/eval.log
echo "[$(date '+%F %T')] options 2+3 done" >> $O/pipeline.log
echo "OPT23 DONE $(date '+%F %T')" > $O/DONE
