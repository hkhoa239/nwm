#!/bin/bash
# v26 stage 2 (proposal/speed_v26.md): chosen variant "all" on folds 1, 2, -1 -> out-of-fold speeds -> path prior seed(s) -> dev evaluation
set -uo pipefail
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
export TRNWM_ROOT=${TRNWM_ROOT:-$PWD} TRNWM_MMAP=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=~/venvs/trnwm/bin/python; O=$TRNWM_ROOT/runs/v26; SEEDS=${SEEDS:-0}; rm -f $O/STAGE2_DONE
log(){ echo "[$(date '+%F %T')] $*" | tee -a $O/pipeline.log; }; die(){ log "$* FAILED"; exit 1; }
tr(){ [ -e $O/all_f$1.pt ] && return; log "speed network fold $1"; $PY -m trnwm.speednet2 train --name all --fold $1 --balance --residual --depth > $O/train_all_f$1.log 2>&1; }
tr 1 & tr 2 & wait; tr -1; for f in 0 1 2 -1; do [ -e $O/all_f$f.pt ] || die "fold $f"; done
[ -e $O/calib.json ] || { log "out-of-fold speeds"; $PY -m trnwm.speednet2 predict all > $O/predict.log 2>&1 || die predict; }
for s in $SEEDS; do [ -e $O/prior_s$s/DONE ] && continue; rm -rf $O/prior_s$s; log "path prior seed $s"
  $PY -m trnwm.train_prior --steps 20000 --bs 256 --speed --speed-source speednet2 --dev-split $TRNWM_ROOT/runs/v16/dev_split.json --val-every 2500 --seed $s --out $O/prior_s$s > $O/train_prior_s$s.log 2>&1 || die "prior $s"; touch $O/prior_s$s/DONE; done
log evaluate
for st in dev nwm100; do for p in "recon sacson" "scand tartan"; do for d in $p; do $PY -m trnwm.eval_v26 $st $d $SEEDS > $O/eval_${st}_$d.log 2>&1 & done; wait; done; $PY -m trnwm.eval_v26 report $st > $O/report_$st.log 2>&1 || die "report $st"; done
log "STAGE 2 DONE"; touch $O/STAGE2_DONE
