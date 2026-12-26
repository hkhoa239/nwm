#!/usr/bin/env bash
# MatNWM-protocol evaluation (detached): 500 items/dataset (seed-0 draw, nested with the 200-item pilot) -> item caches ->
# evaluation with 3 evaluation seeds -> report. Pre-registered in proposal/solutions_v4.md.
set -uo pipefail
PY=~/venvs/trnwm/bin/python
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
R=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { echo "[$(date '+%F %T')] $*" | tee -a $R/matnwm.log; }
filt() { grep -v -E "Warn|enc = nn|warn|Loading weights"; }
log "draw 500 items/dataset (seed 0, same rule)"
$PY -m trnwm.items --n 500 --out $R/items_matnwm500 --title "MatNWM-protocol item lists (500/dataset)" --skip-index 2>&1 | filt | tee -a $R/matnwm.log
log "item caches"
$PY -m trnwm.itemcache recon sacson scand tartan go_stanford --items-dir $R/items_matnwm500 --out-dir $R/itemcache_matnwm500 2>&1 | filt >> $R/matnwm.log
log "evaluation, 3 evaluation seeds"
$PY -m trnwm.eval_items recon sacson scand tartan go_stanford --cache $R/itemcache_matnwm500 --out $R/eval_matnwm.json --seeds 0 1 2 2>&1 | filt > $R/eval_matnwm.log
$PY -m trnwm.report_matnwm 2>&1 | filt | tee -a $R/matnwm.log
log "MATNWM DONE"
echo "MATNWM DONE $(date '+%F %T')" > $R/MATNWM_DONE
