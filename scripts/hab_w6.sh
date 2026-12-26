#!/bin/bash
# E5: retrain W6 from scratch on the existing habitat cache (pre-registered: proposal/habitat_clean150_w6.md)
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
export TRNWM_ROOT=${TRNWM_ROOT:-$PWD} TRNWM_MMAP=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=~/venvs/trnwm/bin/python; OUT=$TRNWM_ROOT/runs/hab_train; W=$OUT/W6_full
[ -e $W ] && { echo "$W exists; refusing to overwrite"; exit 1; }
mkdir -p $W
log() { echo "[$(date '+%F %T')] $*" | tee -a $W/pipeline.log; }
log "fill page cache"; for d in recon scand sacson tartan habitat; do cat cache/$d/feats.npy cache/$d/depth.npy > /dev/null; done
log "train W6"
$PY -m trnwm.train_residual --dev-split $OUT/dev_split_v16_plus_hab.json --ds recon scand sacson tartan habitat \
  --bs 128 --lr 3e-4 --seed 0 --steps 45000 --soft --sky --d 384 --layers 8 --rank-weight 0.2 --rank-tau 0.05 --out $W > $W/train.log 2>&1 \
  || { log "train W6 FAILED"; exit 1; }
log "robot-data dev evaluation"
$PY -m trnwm.wmdev eval --name W6 --ckpt $W/residual.pt > $W/eval_robot_dev.log 2>&1 || log "robot dev eval FAILED"
log "DONE"; touch $W/DONE
