#!/usr/bin/env bash
# R2 continuation after the speed-key deviation (proposal/solutions_v4.md, R2 deviations, 2026-12-12 00:10):
# retrain the seed-1/2 speed priors with the v3 speed calibration, train the seed-1/2 critics in parallel,
# then evaluate seeds 1 and 2 (all ablations), then the critics for seeds 0-2. Outputs: runs/v9/.
# Launch: setsid nohup scripts/v9_r2_fix.sh > ${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v9/pipeline_fix.out 2>&1 < /dev/null & disown
set -uo pipefail
PY=~/venvs/trnwm/bin/python
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
O=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v9
T=$O/train
E=$O/eval
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRNWM_MMAP=1
IO="ionice -c2 -n7"
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/pipeline.log; }
filt() { grep --line-buffered -v -E "Warn|warn|enc = nn|Loading weights"; }
ok_ckpt() { [ -f "$1" ] && echo ok || echo MISSING; }

log "FIX stage A: speed priors s1 s2 with --speed-key vo_speed_v3; critics R/N for s1 s2 (parallel)"
pp=(); cp=()
for s in 1 2; do
  $IO $PY -m trnwm.train_prior --steps 20000 --bs 256 --speed --val-every 2500 --seed $s --speed-key vo_speed_v3 \
    --out $T/prior_speed_s$s > $T/train_prior_speed_s$s.log 2>&1 &
  pp+=($!)
done
for s in 1 2; do
  for m in render norender; do
    $IO $PY -m trnwm.train_critic --mode $m --steps 6000 --seed $s --residual $T/residual_s$s/residual.pt \
      --out $T/critic_${m}_s$s > $T/train_critic_${m}_s$s.log 2>&1 &
    cp+=($!)
  done
done
log "prior pids ${pp[*]}; critic pids ${cp[*]}"
for p in "${pp[@]}"; do wait $p || log "prior training $p exited with an error"; done
for s in 1 2; do log "checkpoint prior_speed_s$s/prior.pt: $(ok_ckpt $T/prior_speed_s$s/prior.pt)"; done

log "FIX stage B: all ablations for training seeds 1 and 2"
for s in 1 2; do
  $IO $PY -m trnwm.eval_r2 --tseed $s --out $E 2>&1 | filt >> $O/eval_t$s.log
done
$PY -m trnwm.report_r2 2>&1 | filt | tee -a $O/pipeline.log
log "R2 + ABLATIONS DONE"
echo "R2 + ABLATIONS DONE $(date '+%F %T')" > $O/DONE_ABLATIONS

log "FIX stage C: critics"
for p in "${cp[@]}"; do wait $p || log "critic training $p exited with an error"; done
for s in 1 2; do for m in render norender; do log "checkpoint critic_${m}_s$s: $(ok_ckpt $T/critic_${m}_s$s/critic.pt)"; done; done
for s in 0 1 2; do
  $IO $PY -m trnwm.eval_r2 --tseed $s --out $E --critics 2>&1 | filt >> $O/eval_critics.log
done
$PY -m trnwm.report_r2 2>&1 | filt | tee -a $O/pipeline.log
log "V9 DONE"
echo "V9 DONE $(date '+%F %T')" > $O/DONE
