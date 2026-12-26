#!/bin/bash
# v24 (proposal/speednet_v24.md): SpeedNet folds -> out-of-fold speeds -> path priors OLD/NEW x 3 seeds -> dev decision.
# Sequential (parallel mmap runs were killed by systemd-oomd in v16). Finished stages are skipped on restart.
# Launch: setsid nohup scripts/v24_speednet.sh > runs/v24/pipeline.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
export TRNWM_ROOT=${TRNWM_ROOT:-$PWD} TRNWM_MMAP=1
PY=~/venvs/trnwm/bin/python; O=$TRNWM_ROOT/runs/v24; mkdir -p $O/speednet
log(){ echo "[$(date '+%F %T')] $*" | tee -a $O/pipeline.log; }
trap 'log "FAILED at line $LINENO"; touch $O/FAILED' ERR
rm -f $O/FAILED
for f in 0 1 2 -1; do
  [ -e $O/speednet/speednet_f$f.pt ] || { log "speednet fold $f"; $PY -m trnwm.speednet train --fold $f > $O/speednet/train_f$f.log 2>&1; }
done
[ -e $O/speednet/calib.json ] || { log "out-of-fold speeds"; $PY -m trnwm.speednet predict > $O/speednet/predict.log 2>&1; }
[ -e $O/speed_dev.json ] || { log "speed accuracy on dev"; $PY -m trnwm.eval_v24 speed > $O/speed_dev.log 2>&1; }
touch $O/SPEED_DONE
for s in 0 1 2; do for arm in new old; do
  D=$O/prior_${arm}_s$s; [ -e $D/DONE ] && continue
  rm -rf $D; log "prior $arm seed $s"
  if [ $arm = new ]; then X="--speed-source speednet"; else X="--speed-key vo_speed_v3"; fi
  $PY -m trnwm.train_prior --steps 20000 --bs 256 --speed $X --dev-split $TRNWM_ROOT/runs/v16/dev_split.json --val-every 2500 --seed $s --out $D > $O/train_prior_${arm}_s$s.log 2>&1
  touch $D/DONE
done; done
log "dev evaluation"; $PY -m trnwm.eval_v24 dev > $O/dev.log 2>&1
log "done"; touch $O/DONE
