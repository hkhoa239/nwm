#!/usr/bin/env bash
# R3, reordered (2026-12-11, logged in proposal/solutions_v4.md): fairness gate (49-step runs) before the long seeds.
# Skips any run whose output already exists.
set -uo pipefail
PY=~/venvs/trnwm/bin/python
cd ${TRNWM_ROOT:-/mnt/data1/latent_nav}/trnwm
O=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v8; R=$O/raenwm; I=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v4/items_matnwm500
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=${TRNWM_ROOT:-/mnt/data1/latent_nav}/envs/raenwm_pkgs:${TRNWM_ROOT:-/mnt/data1/latent_nav}/trnwm HF_HUB_OFFLINE=1
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/r3.log; }
run() { out="${@: -1}"; if [ -f "$out" ]; then log "skip (exists) $out"; return; fi; log "run $*"; $PY -m trnwm.raenwm_runner "$@" 2>&1 | grep --line-buffered -E "\[items\]|items,|saved|Error|Traceback" >> $O/r3_runs.log; }
report() { $PY -m trnwm.r3_analysis 2>&1 | grep -v Warn | tee -a $O/r3.log; }
# 1. reproduction on NWM's 100 items, 4 steps (finish)
for ds in recon sacson scand; do run --ds $ds --nwm100 --num_steps 5 --seed 0 --batch_size 2 --out $R/${ds}_nwm100_s5_seed0.npz; done; report
# 2. NEW diagnostic: same items at the released 49 steps, first 30 per dataset
for ds in recon sacson scand; do run --ds $ds --nwm100 --n_items 30 --num_steps 50 --seed 0 --batch_size 2 --out $R/${ds}_nwm100_s50_seed0_first30.npz; done; report
# 3. primary, seed 0, 4 steps, our 500 items
for ds in recon sacson scand; do run --ds $ds --items $I/$ds.json --num_steps 5 --seed 0 --batch_size 2 --out $R/${ds}_ours_s5_seed0.npz; done; report
# 4. faithfulness shard moved up: first 100 of our items at the released 49 steps
for ds in recon sacson scand; do run --ds $ds --items $I/$ds.json --n_items 100 --num_steps 50 --seed 0 --batch_size 2 --out $R/${ds}_ours_s50_seed0_shard100.npz; done; report
# 5. SACSoN speed-calibrated
MU=$($PY -c "from trnwm.eval_items import Index; print((Index('sacson').train_fit_speed() / 0.255) / 64)")
log "SACSoN-cal forward mu = $MU"
run --ds sacson --items $I/sacson.json --num_steps 5 --seed 0 --batch_size 2 --mu_fwd $MU --out $R/sacson_ours_s5_seed0_cal.npz; report
# 6. evaluation seeds 1-2
for s in 1 2; do for ds in recon sacson scand; do run --ds $ds --items $I/$ds.json --num_steps 5 --seed $s --batch_size 2 --out $R/${ds}_ours_s5_seed$s.npz; done; report; done
log "R3 DONE"; echo "R3 DONE $(date '+%F %T')" > $O/R3_DONE
