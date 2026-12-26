#!/bin/bash
# v31 (proposal/rae_split_v31.md): retrain the v30 recipe on RAE-NWM's split, then select weights on dev and test once. Resumable; finished stages are skipped.
# Launch: setsid nohup scripts/rae_split_v31.sh > rae_root/runs/v31/pipeline.out 2>&1 < /dev/null &
set -euo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
export PYTHONPATH=$PWD TRNWM_ROOT=$PWD/rae_root TRNWM_MMAP=1 HF_HUB_OFFLINE=1 TRNWM_TRAIN_DS="recon scand sacson" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; unset TRNWM_CACHE
PY="$HOME/venvs/trnwm/bin/python -W ignore"; R=$TRNWM_ROOT/runs; O=$R/v31; S=$O/stage; L=$O/log; DS="recon scand sacson"; DEV=$R/v16/dev_split.json
mkdir -p $S $L $R/v24/speednet $R/v26 $R/v30 $R/v17; exec 9>$O/lock; flock -n 9 || { echo "already running"; exit 1; }
log(){ echo "[$(date '+%F %T')] $*" | tee -a $O/pipeline.log; }
trap 'log "FAILED: $CUR"; touch $O/FAILED' ERR; rm -f $O/FAILED; CUR=
do_(){ CUR=$1; [ -e $S/$1 ] && return 0; log "$1"; local n=$1; shift; "$@" > $L/$n.log 2>&1; touch $S/$n; }
do_ index $PY -m trnwm.prepare index --ds $DS
do_ dev $PY -m trnwm.rae_split dev
do_ items $PY -m trnwm.rae_split items
do_ frames $PY -m trnwm.speednet frames
do_ calib $PY -m trnwm.prepare calib --ds $DS
do_ pca $PY -m trnwm.prepare pca --ds $DS
for d in scand sacson recon; do do_ cache_$d $PY -m trnwm.prepare cache --ds $d; done
do_ goal_table $PY -m trnwm.goal_table --ds $DS
for f in 0 1 2 -1; do do_ speednet_f$f $PY -m trnwm.speednet train --fold $f; done
do_ speednet_predict $PY -m trnwm.speednet predict
for s in 0 1 2; do do_ prior_s$s $PY -m trnwm.train_prior --steps 20000 --bs 256 --speed --speed-source speednet --dev-split $DEV --val-every 2500 --seed $s --out $R/v24/prior_new_s$s; done
for f in 0 1 2 -1; do do_ speednet2_f$f $PY -m trnwm.speednet2 train --name all --fold $f --balance --residual --depth; done
do_ speednet2_predict $PY -m trnwm.speednet2 predict all
for f in 0 -1; do do_ goal_f$f $PY -m trnwm.goalspeed train --name goal --fold $f --bs 340; done
do_ tables $PY -m trnwm.rae_split tables
do_ w3 $PY -m trnwm.train_residual --bs 128 --lr 3e-4 --seed 0 --soft --sky --dev-split $DEV --steps 45000 --d 384 --layers 8 --rank-weight 0.2 --rank-tau 0.05 --out $R/v17/W3
for s in dev test; do do_ itemcache_$s $PY -m trnwm.itemcache $DS --items-dir $O/items_$s --out-dir $O/itemcache/$s; done
for d in $DS; do do_ plan_dev_$d $PY -m trnwm.rae_split plan dev $d; done
do_ select $PY -m trnwm.rae_split select
for d in $DS; do do_ plan_test_$d $PY -m trnwm.rae_split plan test $d; done
do_ report $PY -m trnwm.rae_split report
log DONE; touch $O/DONE
