#!/usr/bin/env bash
# Supplementary (not pre-registered): Bayes-risk planner on the original seed-0 MatNWM-protocol draw (Table 1 of the paper).
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
R=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs; O=$R/v14/matnwm500
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRNWM_MMAP=1
filt() { grep --line-buffered -v -E "Warn|warn|enc = nn|Loading weights"; }
echo "[$(date '+%F %T')] start" >> $O/pipeline.log
~/venvs/trnwm/bin/python -m trnwm.e10 eval --cache-dir $R/v4/itemcache_matnwm500 --out-dir $O 2>&1 | filt > $O/eval.log
~/venvs/trnwm/bin/python -m trnwm.e10 report --out-dir $O --title "Supplementary (not pre-registered): Bayes-risk planner on the original MatNWM-protocol draw (seed 0)" 2>&1 | filt > $O/report.log
echo "[$(date '+%F %T')] done" >> $O/pipeline.log; echo "DONE $(date '+%F %T')" > $O/DONE
