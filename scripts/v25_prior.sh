#!/bin/bash
# v25 (proposal/prior_v25.md): confirm averaging, then attention and control priors x 3 seeds, then the dev decision
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
export TRNWM_ROOT=${TRNWM_ROOT:-$PWD} TRNWM_MMAP=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=~/venvs/trnwm/bin/python; O=$TRNWM_ROOT/runs/v25; mkdir -p $O
log(){ echo "[$(date '+%F %T')] $*" | tee -a $O/pipeline.log; }
[ -e $O/confirm.json ] || { log confirm; $PY -m trnwm.eval_v25 confirm > $O/confirm.log 2>&1 || log "confirm FAILED"; }
for s in 0 1 2; do for arm in attn conv; do
  D=$O/prior_${arm}_s$s; [ -e $D/DONE ] && continue
  rm -rf $D; log "prior $arm seed $s"
  $PY -m trnwm.train_prior --arch $arm --steps 12000 --bs 256 --speed --speed-source speednet --dev-split $TRNWM_ROOT/runs/v16/dev_split.json --val-every 2000 --seed $s --out $D > $O/train_${arm}_s$s.log 2>&1 || { log "$arm $s FAILED"; exit 1; }
  touch $D/DONE
done; done
log "dev decision"; $PY -m trnwm.eval_v25 prior > $O/prior.log 2>&1 || { log "decision FAILED"; exit 1; }
log DONE; touch $O/DONE
