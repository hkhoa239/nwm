#!/bin/bash
# Option (b) step 1: MP3D training data + world model W6 (plan: proposal/habitat_train_b.md)
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
PY=~/venvs/trnwm/bin/python; SIMPY=${TRNWM_VLN:-/mnt/data1/vln}/envs/vln-sim/bin/python; R=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs; OUT=$R/hab_train
export HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p $OUT
log() { echo "[$(date '+%F %T')] $*" | tee -a $OUT/pipeline.log; }
log "render trajectories"; (cd trnwm/hab && $SIMPY -u gentrain.py 2>&1 | grep -E "^\[gentrain\]|Error|Traceback|line [0-9]" > $OUT/gentrain.log) || { log "gentrain FAILED"; exit 1; }
log "index + calib"; $PY -m trnwm.hab_dataset index > $OUT/index.log 2>&1 || { log "index FAILED"; exit 1; }
log "feature/depth cache"; $PY -c "from trnwm.prepare import build_cache; build_cache('habitat')" > $OUT/cache.log 2>&1 || { log "cache FAILED"; exit 1; }
log "fill page cache"; for d in recon scand sacson tartan habitat; do cat ${TRNWM_ROOT:-/mnt/data1/latent_nav}/cache/$d/feats.npy ${TRNWM_ROOT:-/mnt/data1/latent_nav}/cache/$d/depth.npy > /dev/null; done
log "train W6"
TRNWM_MMAP=1 ionice -c2 -n7 $PY -m trnwm.train_residual --dev-split $OUT/dev_split_v16_plus_hab.json --ds recon scand sacson tartan habitat \
  --steps 45000 --soft --sky --d 384 --layers 8 --rank-weight 0.2 --rank-tau 0.05 --out $OUT/W6 > $OUT/train_W6.log 2>&1 || { log "train W6 FAILED"; exit 1; }
log "DONE"; touch $OUT/DONE
