#!/usr/bin/env bash
# R3 (detached): released RAE-NWM-B through its own planner on (1) NWM's 100 items [reproduction], (2) our frozen 500 items
# seed 0, (3) SACSoN speed-calibrated seed 0, (4) seeds 1-2, (5) 49-step shard (first 100 items). Report after each stage.
set -uo pipefail
PY=~/venvs/trnwm/bin/python
cd ${TRNWM_ROOT:-/mnt/data1/latent_nav}/trnwm
O=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v8; R=$O/raenwm; I=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v4/items_matnwm500
mkdir -p $R
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=${TRNWM_ROOT:-/mnt/data1/latent_nav}/envs/raenwm_pkgs:${TRNWM_ROOT:-/mnt/data1/latent_nav}/trnwm HF_HUB_OFFLINE=1
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/r3.log; }
run() { log "run $*"; $PY -m trnwm.raenwm_runner "$@" 2>&1 | grep --line-buffered -E "\[items\]|items,|saved|Error|Traceback" >> $O/r3_runs.log; }
report() { $PY -m trnwm.r3_analysis 2>&1 | grep -v Warn | tee -a $O/r3.log; }
for ds in recon sacson scand; do run --ds $ds --nwm100 --num_steps 5 --seed 0 --batch_size 2 --out $R/${ds}_nwm100_s5_seed0.npz; done; report
for ds in recon sacson scand; do run --ds $ds --items $I/$ds.json --num_steps 5 --seed 0 --batch_size 2 --out $R/${ds}_ours_s5_seed0.npz; done; report
MU=$($PY -c "from trnwm.eval_items import Index; print((Index('sacson').train_fit_speed() / 0.255) / 64)")
log "SACSoN-cal forward mu = $MU (train-fit speed / spacing / 64)"
run --ds sacson --items $I/sacson.json --num_steps 5 --seed 0 --batch_size 2 --mu_fwd $MU --out $R/sacson_ours_s5_seed0_cal.npz; report
for s in 1 2; do for ds in recon sacson scand; do run --ds $ds --items $I/$ds.json --num_steps 5 --seed $s --batch_size 2 --out $R/${ds}_ours_s5_seed$s.npz; done; report; done
for ds in recon sacson scand; do run --ds $ds --items $I/$ds.json --n_items 100 --num_steps 50 --seed 0 --batch_size 2 --out $R/${ds}_ours_s50_seed0_shard100.npz; done; report
log "R3 DONE"; echo "R3 DONE $(date '+%F %T')" > $O/R3_DONE
