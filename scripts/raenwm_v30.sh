#!/bin/bash
# proposal/raenwm_v30.md: waits for the fidelity test, fixes the setting by rule, runs the queue one GPU job at a time. Resumable: start it again.
cd "$(dirname "$0")/.."; export TRNWM_ROOT=$PWD PYTHONPATH=$PWD TRNWM_MMAP=1 HF_HUB_OFFLINE=1; O=runs/raenwm_v30; PY="$HOME/venvs/nwm/bin/python -W ignore -m trnwm.raenwm_v30"
while pgrep -f "trnwm.raenwm_v30 fidelity" > /dev/null; do sleep 10; done
[ -f $O/setting.txt ] || $PY rule || exit 1
S=$(cat $O/setting.txt); echo "setting $S $(date)"
job() { for i in 1 2 3; do $PY "$@" && return 0; echo "retry $i: $* $(date)"; sleep 30; done; echo "FAILED $*"; return 1; }
job nwm100 scand $S; job new500 recon $S; job new500 scand $S; job nwm100 recon $S
for w in new500 nwm100; do for d in recon scand; do job $w $d 4x8; done; done
$PY report > $O/report.txt 2>&1; echo "DONE $(date)"
