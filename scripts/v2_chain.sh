#!/usr/bin/env bash
# v2 pipeline after the camera-model correction (fisheye rectification for RECON/SACSoN, odometry-fit pinhole for
# SCAND/TartanDrive, TartanDrive hood mask). Waits for the re-cache, then runs everything. Outputs: runs/v2/.
set -uo pipefail
PY=~/venvs/trnwm/bin/python
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
LOG=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/cache_v2.log
OUT=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v2
mkdir -p $OUT
until grep -q "sacson done" $LOG; do sleep 20; done
$PY -m trnwm.goal_table --ds sacson --procs 10 2>&1 | grep -E "\[e1|Error|Traceback" | tee -a $OUT/goal_tables.log
until grep -q "recon done" $LOG; do sleep 30; done
$PY -m trnwm.goal_table --ds recon --procs 14 2>&1 | grep -E "\[e1|Error|Traceback" | tee -a $OUT/goal_tables.log
$PY -m trnwm.h2_test scand tartan sacson recon 2>&1 | grep -v Warn | tee $OUT/h2_test.log
cp ${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/h2_test.json $OUT/h2_test.json
export TRNWM_MMAP=1
$PY -m trnwm.train_residual --steps 15000 --bs 128 --out $OUT/residual > $OUT/train_residual.log 2>&1 &
$PY -m trnwm.train_residual --steps 15000 --bs 128 --soft --out $OUT/residual_soft > $OUT/train_residual_soft.log 2>&1 &
$PY -m trnwm.train_prior --steps 20000 --bs 256 --out $OUT/prior > $OUT/train_prior.log 2>&1 &
wait
$PY -m trnwm.diag_residual $OUT/residual/residual.pt $OUT/residual_soft/residual.pt 2>&1 | grep -v -E "Warn|enc = nn" | tee $OUT/diag_residual.log
cp ${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/diag_residual.json $OUT/diag_residual.json
$PY -m trnwm.tune_planner --residual $OUT/residual/residual.pt --prior $OUT/prior/prior.pt --out $OUT/tune_planner.json 2>&1 | grep -v -E "Warn|enc = nn" | tee $OUT/tune.log
BETA=$($PY -c "import json;s=json.load(open('$OUT/tune_planner.json'))['selected'];print(s.split('beta=')[1])")
echo "selected beta=$BETA" | tee -a $OUT/tune.log
$PY -m trnwm.eval_offline --beta $BETA --residual $OUT/residual/residual.pt --prior $OUT/prior/prior.pt --out $OUT/eval_offline_strict.json 2>&1 | grep -v -E "Warn|enc = nn" > $OUT/eval_strict.log
$PY -m trnwm.eval_offline --beta $BETA --residual $OUT/residual_soft/residual.pt --prior $OUT/prior/prior.pt --out $OUT/eval_offline_soft.json 2>&1 | grep -v -E "Warn|enc = nn" > $OUT/eval_soft.log
echo "V2 CHAIN DONE $(date '+%F %T')" | tee $OUT/DONE
