#!/usr/bin/env bash
# E10: pre-registered test confirmation of the Bayes-risk planner (proposal/solutions_v4.md, "E10 pre-registration").
set -uo pipefail
PY=~/venvs/trnwm/bin/python
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
R=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs
O=$R/v14/e10
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRNWM_MMAP=1
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/pipeline.log; }
filt() { grep --line-buffered -v -E "Warn|warn|enc = nn|Loading weights"; }
log "E10 1/5: fresh item draw (seed 2, horizon 8, no frame overlap with any earlier list)"
$PY -m trnwm.items --n 500 --horizon 8 --seed 2 --exclude-dir $R/v4/items $R/v4/items_matnwm500 $R/v6/items_h32 $R/v10/exp2/items_h32 nwm100 \
  --out $O/items --title "E10 test item lists (500/dataset or all qualifying, seed 2, horizon 8, no frame overlap with earlier lists)" --skip-index 2>&1 | filt | tee -a $O/pipeline.log
log "E10 2/5: item caches"
$PY -m trnwm.itemcache recon scand sacson tartan go_stanford --items-dir $O/items --out-dir $O/itemcache 2>&1 | filt >> $O/pipeline.log
log "E10 3/5: calibration on 6-step validation items"
$PY -m trnwm.e10 calib 2>&1 | filt >> $O/pipeline.log
log "E10 4/5: evaluation (3 evaluation seeds)"
$PY -m trnwm.e10 eval 2>&1 | filt > $O/eval.log
log "E10 5/5: report"
$PY -m trnwm.e10 report 2>&1 | filt > $O/report.log
log "E10 DONE"
echo "E10 DONE $(date '+%F %T')" > $O/DONE
