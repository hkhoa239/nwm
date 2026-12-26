#!/usr/bin/env bash
# M-B pipeline (detached): train critics N/R/T in parallel -> choose lam_c on validation -> test on MatNWM 500 items -> report.
set -uo pipefail
PY=~/venvs/trnwm/bin/python
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
O=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v5
mkdir -p $O
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRNWM_MMAP=1
log() { echo "[$(date '+%F %T')] $*" | tee -a $O/critic.log; }
filt() { grep -v -E "Warn|enc = nn|warn|Loading weights"; }
log "train critics (norender, render, transport) in parallel"
for m in norender render transport; do
  ( $PY -m trnwm.train_critic --mode $m --steps 6000 --out $O/critic_$m 2>&1 | filt > $O/train_critic_$m.log ) &
done
wait
log "critics trained: $(for m in norender render transport; do grep VAL $O/train_critic_$m.log | tail -1 | grep -o 'mean_loss [0-9.]* best [0-9.]*' | sed "s/^/$m /"; done | tr '\n' ';')"
log "choose lam_c on validation"
$PY -m trnwm.tune_critic --critics $O/critic_render/critic.pt $O/critic_norender/critic.pt $O/critic_transport/critic.pt --out $O/tune_critic.json 2>&1 | filt > $O/tune_critic.log
log "test on MatNWM-protocol 500 items (3 evaluation seeds)"
$PY -m trnwm.eval_critic --tune $O/tune_critic.json --out $O/eval_critic.json 2>&1 | filt > $O/eval_critic.log
$PY -m trnwm.report_critic 2>&1 | filt | tee -a $O/critic.log
log "M-B DONE"
echo "M-B DONE $(date '+%F %T')" > $O/DONE
