#!/usr/bin/env bash
# Experiments 1-3 (pre-registered in proposal/solutions_v4.md, "Experiments 1–3"). Outputs: runs/v10/.
# 1: TR-NWM's world model in MatNWM's planning harness. Then 3 (LOEO) trains in the background while 2 (fresh-draw
# long-horizon + co-visibility) runs; 3 is evaluated after its training.
# Launch: setsid nohup scripts/v10_exp123.sh > ${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v10/pipeline.out 2>&1 < /dev/null & disown
set -uo pipefail
PY=~/venvs/trnwm/bin/python
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
R=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs
O=$R/v10
mkdir -p $O/exp1 $O/exp2 $O/exp3/train $O/exp3/eval
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/pipeline.log; }
filt() { grep --line-buffered -v -E "Warn|warn|enc = nn|Loading weights"; }
ok_ckpt() { [ -f "$1" ] && echo ok || echo MISSING; }

# ------------------------------------------------------------------ Experiment 1
log "EXP1: TR-NWM world model in MatNWM's harness (4 columns x 3 evaluation seeds x 500 items)"
$PY -m trnwm.harness_matnwm --out $O/exp1/eval.npz 2>&1 | filt > $O/exp1/eval.log
$PY -m trnwm.report_exp1 2>&1 | filt > $O/exp1/report.log
log "EXP1 done: $(grep -A 6 '^Verdict against' $O/exp1/EXP1_RESULTS.md 2>/dev/null | grep '^- ' | tr '\n' ' ')"
echo "EXP1 DONE $(date '+%F %T')" > $O/DONE_EXP1

# ------------------------------------------------------------------ Experiment 3 training (background)
log "EXP3: LOEO training in background (residual + speed prior per held-out robot)"
export TRNWM_MMAP=1
ALL="recon sacson scand tartan"
tp=()
for e in $ALL; do
  rest=$(echo $ALL | tr ' ' '\n' | grep -v "^$e$" | tr '\n' ' ')
  $PY -m trnwm.train_residual --steps 15000 --bs 128 --seed 0 --ds $rest --out $O/exp3/train/residual_wo_$e > $O/exp3/train/train_residual_wo_$e.log 2>&1 &
  tp+=($!)
  $PY -m trnwm.train_prior --steps 20000 --bs 256 --speed --speed-key vo_speed_v3 --val-every 2500 --seed 0 --ds $rest \
    --out $O/exp3/train/prior_wo_$e > $O/exp3/train/train_prior_wo_$e.log 2>&1 &
  tp+=($!)
done
log "EXP3 training pids: ${tp[*]}"

# ------------------------------------------------------------------ Experiment 2 (foreground)
log "EXP2: fresh long-horizon draw (seed 1, no overlap with M-C items)"
$PY -m trnwm.items --n 500 --horizon 32 --seed 1 --exclude-dir $R/v6/items_h32 --out $O/exp2/items_h32 \
  --title "Experiment 2 fresh long-horizon item lists (500/dataset, t+32, seed 1, no overlap with M-C)" --skip-index 2>&1 | filt | tee -a $O/pipeline.log
$PY -m trnwm.mc_long itemcache --items-dir $O/exp2/items_h32 --cache-dir $O/exp2/itemcache_h32 2>&1 | filt > $O/exp2/itemcache.log
$PY -m trnwm.mc_long eval --cache-dir $O/exp2/itemcache_h32 --out $O/exp2/eval_long.json 2>&1 | filt > $O/exp2/eval_long.log
$PY -m trnwm.exp2 covis 2>&1 | filt > $O/exp2/covis.log
$PY -m trnwm.exp2 report 2>&1 | filt > $O/exp2/report.log
log "EXP2 done"
echo "EXP2 DONE $(date '+%F %T')" > $O/DONE_EXP2

# ------------------------------------------------------------------ Experiment 3 evaluation
for p in "${tp[@]}"; do wait $p || log "EXP3 training process $p exited with an error"; done
for e in $ALL; do log "EXP3 checkpoints wo_$e: residual $(ok_ckpt $O/exp3/train/residual_wo_$e/residual.pt), prior $(ok_ckpt $O/exp3/train/prior_wo_$e/prior.pt)"; done
$PY -m trnwm.exp3 eval 2>&1 | filt > $O/exp3/eval.log
$PY -m trnwm.exp3 report 2>&1 | filt > $O/exp3/report.log
log "EXP3 done"
echo "EXP1-3 DONE $(date '+%F %T')" > $O/DONE
