#!/usr/bin/env bash
# M-C long-horizon pipeline (detached). Pre-registered in proposal/wm_method_plan.md (M-C).
set -uo pipefail
PY=~/venvs/trnwm/bin/python
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
O=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v6
mkdir -p $O
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRNWM_MMAP=1
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/mc.log; }
filt() { grep --line-buffered -v -E "Warn|enc = nn|warn|Loading weights"; }
log "stage 1a: frozen long-horizon items (500/dataset, t+32 valid)"
$PY -m trnwm.items --n 500 --horizon 32 --out $O/items_h32 --title "M-C long-horizon item lists (500/dataset, t+32)" --skip-index 2>&1 | filt | tee -a $O/mc.log
log "stage 1b: long hindsight tables (CPU) || item caches (GPU)"
( $PY -m trnwm.goal_table --ds recon scand sacson tartan --long --procs 14 2>&1 | filt > $O/goal_table_long.log ) &
GT=$!
$PY -m trnwm.mc_long itemcache 2>&1 | filt > $O/itemcache.log
wait $GT
log "stage 2: train long prior and critics N/R/T (parallel)"
( $PY -m trnwm.train_prior --steps 20000 --bs 256 --speed --speed-source prior --table e1_train_long --val-every 2500 --out $O/prior_long 2>&1 | filt > $O/train_prior_long.log ) &
for m in norender render transport; do
  ( $PY -m trnwm.train_critic --mode $m --steps 6000 --table e1_train_long --scale-neg --out $O/critic_$m 2>&1 | filt > $O/train_critic_$m.log ) &
done
wait
log "stage 3: choose lam_c on validation"
$PY -m trnwm.mc_long tune 2>&1 | filt > $O/tune_long.log
log "stage 4: test at H = 8, 16, 32"
$PY -m trnwm.mc_long eval 2>&1 | filt > $O/eval_long.log
$PY -m trnwm.mc_long report 2>&1 | filt | tee -a $O/mc.log
log "M-C DONE"
echo "M-C DONE $(date '+%F %T')" > $O/DONE
