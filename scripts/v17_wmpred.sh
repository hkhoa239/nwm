#!/bin/bash
# v17: pose-ranking loss x capacity (pre-registered: proposal/wm_prediction_plan_v17.md). Dev data only.
# Sequential trainings (parallel mmap runs were killed by systemd-oomd in v16). Finished cells are skipped on restart.
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
PY=~/venvs/trnwm/bin/python
OUT=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v17
V16=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v16
mkdir -p $OUT
export HF_HUB_OFFLINE=1
log() { echo "[$(date '+%F %T')] $*" | tee -a $OUT/pipeline.log; }
done_ckpt() { [ -f "$1" ] && $PY -c "import torch,sys; c=torch.load('$1',map_location='cpu'); sys.exit(0 if c['step']>=c['args']['steps'] else 1)"; }
log "fill page cache"
for ds in recon scand sacson tartan; do cat ${TRNWM_ROOT:-/mnt/data1/latent_nav}/cache/$ds/feats.npy ${TRNWM_ROOT:-/mnt/data1/latent_nav}/cache/$ds/depth.npy > /dev/null; done
BASE="--bs 128 --lr 3e-4 --seed 0 --soft --sky --dev-split $V16/dev_split.json"
declare -A FLAGS=( [W1]="--steps 15000 --rank-weight 0.2 --rank-tau 0.05"
                   [W2]="--steps 45000 --d 384 --layers 8"
                   [W3]="--steps 45000 --d 384 --layers 8 --rank-weight 0.2 --rank-tau 0.05" )
for W in W1 W2 W3; do
  if done_ckpt $OUT/$W/residual.pt; then log "$W already trained; skipped"; continue; fi
  rm -rf $OUT/$W
  log "train $W ${FLAGS[$W]}"
  $PY -m trnwm.train_residual $BASE ${FLAGS[$W]} --out $OUT/$W > $OUT/train_$W.log 2>&1
  log "eval $W"
  $PY -m trnwm.wmdev eval --name $W --ckpt $OUT/$W/residual.pt > $OUT/eval_$W.log 2>&1
done
$PY -m trnwm.report_v17 > $OUT/report.log 2>&1
log "DONE"
touch $OUT/DONE
