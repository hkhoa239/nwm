#!/bin/bash
# v16: world-model feature prediction, Step 0 + Step 1 items 1-4 (pre-registered: proposal/wm_prediction_plan.md).
# Dev data only (held-out training trajectories). Never touches the frozen test items.
# Run history:
#   2026-12-20: 5 parallel trainings (shared mmap) died at ~17:20, cause unknown -> killed_20261220/
#   2026-12-21: same, under systemd-run --user, killed by systemd-oomd (memory pressure) -> oomkilled_20261221/
# Now: trainings run one at a time with the caches in RAM (no shared-page-cache thrashing); a finished variant
# (checkpoint at step 15000) is skipped, so the script can simply be restarted.
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
PY=~/venvs/trnwm/bin/python
OUT=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v16
export HF_HUB_OFFLINE=1
log() { echo "[$(date '+%F %T')] $*" | tee -a $OUT/pipeline.log; }
done_ckpt() { [ -f "$1" ] && $PY -c "import torch,sys; sys.exit(0 if torch.load('$1',map_location='cpu')['step']>=15000 else 1)"; }

[ -f $OUT/dev_split.json ] || $PY -m trnwm.wmdev split
if ls $OUT/devcache/{recon,scand,sacson,tartan}.npz >/dev/null 2>&1; then
  log "dev cache exists (Step 0a done); skipped"
else
  log "Step 0a + dev cache (images)"
  ionice -c2 -n7 $PY -m trnwm.wmdev cache recon scand sacson tartan > $OUT/cache.log 2>&1
  $PY -m trnwm.wmdev selfcheck >> $OUT/cache.log 2>&1
fi

COMMON="--steps 15000 --bs 128 --lr 3e-4 --seed 0 --dev-split $OUT/dev_split.json"
declare -A FLAGS=( [V0]="" [V1]="--soft" [V2]="--soft --sky" [V3]="--soft --memory"
                   [V4]="--soft --offsets -24 -20 -16 -12 -8 -6 -4 -2 2 4 6 8 12 16 20 24" )
for V in V0 V1 V2 V3 V4; do
  if done_ckpt $OUT/$V/residual.pt; then log "$V already trained; skipped"; continue; fi
  rm -rf $OUT/$V
  log "train $V ${FLAGS[$V]}"
  ionice -c2 -n7 $PY -m trnwm.train_residual $COMMON --out $OUT/$V ${FLAGS[$V]} > $OUT/train_$V.log 2>&1
done
log "trainings done"
$PY -m trnwm.wmdev eval --name T > $OUT/eval_T.log 2>&1
for V in V0 V1 V2 V3 V4; do
  log "eval $V"
  $PY -m trnwm.wmdev eval --name $V --ckpt $OUT/$V/residual.pt > $OUT/eval_$V.log 2>&1
done
$PY -m trnwm.wmdev report > $OUT/report.log 2>&1
log "DONE"
touch $OUT/DONE
