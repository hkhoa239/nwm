#!/usr/bin/env bash
# World-model diagnostics (detached). Pre-registered in proposal/wm_method_plan.md.
set -uo pipefail
PY=~/venvs/trnwm/bin/python
cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.."
R=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs/v4/wm_diag
mkdir -p $R
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
filt() { grep -v -E "Warn|enc = nn|warn|Loading weights"; }
$PY -m trnwm.wm_diag strata 2>&1 | filt > $R/strata.log
$PY -m trnwm.wm_diag oracle 2>&1 | filt > $R/oracle.log
echo "WM DIAG DONE $(date '+%F %T')" > $R/DONE
