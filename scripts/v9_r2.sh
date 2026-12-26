#!/usr/bin/env bash
# R2 (training seeds) + ablation table + critic seeds, on the frozen MatNWM-protocol items.
# Pre-registered in proposal/solutions_v4.md ("R2 and ablation table"). Outputs: runs/v9/.
# Launch (detached, survives closing the editor):
#   setsid nohup scripts/v9_r2.sh > ${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v9/pipeline.out 2>&1 < /dev/null & disown
set -uo pipefail
PY=~/venvs/trnwm/bin/python
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
O=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v9
T=$O/train
E=$O/eval
mkdir -p $T $E
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRNWM_MMAP=1
IO="ionice -c2 -n7"
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/pipeline.log; }
filt() { grep --line-buffered -v -E "Warn|warn|enc = nn|Loading weights"; }
ok_ckpt() { [ -f "$1" ] && echo ok || echo MISSING; }

log "stage 1: training in background (residual s1 s2; speed prior s1 s2; no-speed prior s0 s1 s2)"
pids=()
for s in 1 2; do
  $IO $PY -m trnwm.train_residual --steps 15000 --bs 128 --seed $s --out $T/residual_s$s > $T/train_residual_s$s.log 2>&1 &
  pids+=($!)
  $IO $PY -m trnwm.train_prior --steps 20000 --bs 256 --speed --val-every 2500 --seed $s --out $T/prior_speed_s$s > $T/train_prior_speed_s$s.log 2>&1 &
  pids+=($!)
done
for s in 0 1 2; do
  $IO $PY -m trnwm.train_prior --steps 20000 --bs 256 --val-every 2500 --seed $s --out $T/prior_nospeed_s$s > $T/train_prior_nospeed_s$s.log 2>&1 &
  pids+=($!)
done
log "training pids: ${pids[*]}"

log "stage 1b: evaluate training seed 0 (all ablations except A5, which needs the no-speed prior)"
$IO $PY -m trnwm.eval_r2 --tseed 0 --out $E --only A0_full A1_no_prior A2_beta0 A3_prior_top A4_no_visual_speed \
  A6_no_expert2 A7_e2_transport_only A8_no_expert1 A9_no_gate A10_collision_on 2>&1 | filt >> $O/eval_t0.log
log "seed 0 evaluated; waiting for training"
for p in "${pids[@]}"; do wait $p || log "training process $p exited with an error"; done
for c in residual_s1/residual.pt residual_s2/residual.pt prior_speed_s1/prior.pt prior_speed_s2/prior.pt \
         prior_nospeed_s0/prior.pt prior_nospeed_s1/prior.pt prior_nospeed_s2/prior.pt; do
  log "checkpoint $c: $(ok_ckpt $T/$c)"
done

log "stage 2: A5 for seed 0, then all ablations for seeds 1 and 2"
$IO $PY -m trnwm.eval_r2 --tseed 0 --out $E 2>&1 | filt >> $O/eval_t0.log          # resumable: only A5 is left
for s in 1 2; do
  $IO $PY -m trnwm.eval_r2 --tseed $s --out $E 2>&1 | filt >> $O/eval_t$s.log
done
$PY -m trnwm.report_r2 2>&1 | filt | tee -a $O/pipeline.log
log "R2 + ABLATIONS DONE"
echo "R2 + ABLATIONS DONE $(date '+%F %T')" > $O/DONE_ABLATIONS

log "stage 3: critics R and N for training seeds 1, 2 (each against its own residual)"
cp=()
for s in 1 2; do
  for m in render norender; do
    $IO $PY -m trnwm.train_critic --mode $m --steps 6000 --seed $s --residual $T/residual_s$s/residual.pt \
      --out $T/critic_${m}_s$s > $T/train_critic_${m}_s$s.log 2>&1 &
    cp+=($!)
  done
done
for p in "${cp[@]}"; do wait $p || log "critic training $p exited with an error"; done
for s in 0 1 2; do
  $IO $PY -m trnwm.eval_r2 --tseed $s --out $E --critics 2>&1 | filt >> $O/eval_critics.log
done
$PY -m trnwm.report_r2 2>&1 | filt | tee -a $O/pipeline.log
log "V9 DONE"
echo "V9 DONE $(date '+%F %T')" > $O/DONE
