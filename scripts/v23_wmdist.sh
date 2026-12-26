#!/bin/bash
# v23 distance-focused world models (pre-registered: proposal/wm_distance_v23.md)
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
PY=~/venvs/trnwm/bin/python; R=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs; OUT=$R/v23
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRNWM_MMAP=1
mkdir -p $OUT
log() { echo "[$(date '+%F %T')] $*" | tee -a $OUT/pipeline.log; }
COMMON="--dev-split $R/v16/dev_split.json --steps 45000 --soft --sky --d 384 --layers 8 --rank-weight 0.2 --rank-tau 0.05"
log "reference W3 / W2 collect"
[ -f $OUT/W3/v22_tartan.npz ] || $PY -m trnwm.eval_v23 collect W3 $R/v17/W3/residual.pt > $OUT/collect_W3.log 2>&1 || { log "collect W3 FAILED"; exit 1; }
[ -f $OUT/W2/v22_tartan.npz ] || $PY -m trnwm.eval_v23 collect W2 $R/v17/W2/residual.pt > $OUT/collect_W2.log 2>&1 || log "collect W2 FAILED (reference only)"
$PY -c "from trnwm.eval_v23 import verify; w=verify(); print('W3 reproduction', w); assert w < 1e-4" >> $OUT/pipeline.log 2>&1 || { log "W3 reproduction FAILED -> stop"; exit 1; }
log "fill page cache"; for d in recon scand sacson tartan; do cat ${TRNWM_ROOT:-/mnt/data1/latent_nav}/cache/$d/* > /dev/null 2>&1; done
for cell in W4 W5; do
  case $cell in W4) X="--along-rank";; W5) X="--nbr-weight 0.2";; esac
  if [ ! -f $OUT/$cell/DONE ]; then
    log "train $cell $X"
    ionice -c2 -n7 $PY -m trnwm.train_residual $COMMON $X --out $OUT/$cell > $OUT/train_$cell.log 2>&1 || { log "train $cell FAILED"; continue; }
    touch $OUT/$cell/DONE
  fi
  log "collect $cell"; $PY -m trnwm.eval_v23 collect $cell $OUT/$cell/residual.pt > $OUT/collect_$cell.log 2>&1 || log "collect $cell FAILED"
  log "wmdev eval $cell"; $PY -m trnwm.wmdev eval --name v23_$cell --ckpt $OUT/$cell/residual.pt > $OUT/wmdev_$cell.log 2>&1 || log "wmdev $cell FAILED"
done
log "report"; $PY -m trnwm.eval_v23 report > $OUT/report.log 2>&1 || log "report FAILED"
log "DONE"; touch $OUT/DONE
