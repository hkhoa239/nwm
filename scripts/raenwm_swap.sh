#!/bin/bash
# proposal/raenwm_swap_v31.md. Shares the GPU: waits for 8.5 GB free, steps aside (exit 3) when memory is short. Resumable: start it again.
cd "$(dirname "$0")/.."; export TRNWM_ROOT=$PWD/rae_root PYTHONPATH=$PWD TRNWM_MMAP=1 HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4; O=rae_root/runs/v31/swap; mkdir -p $O
A="nice -n 10 $HOME/venvs/nwm/bin/python -W ignore -m trnwm.raenwm_swap"; B="nice -n 10 $HOME/venvs/trnwm/bin/python -W ignore -m trnwm.raenwm_swap"
job() { local n=0; while true; do
  until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 8500 ]; do sleep 20; done
  "$@"; c=$?; [ $c = 0 ] && return 0; [ $c = 3 ] && { sleep 60; continue; }; n=$((n+1)); echo "error $c: $* $(date)"; [ $n -ge 3 ] && { echo "FAILED $*"; exit 1; }; sleep 30; done; }
for d in recon sacson scand; do job $A own $d 100 8; done
for d in recon sacson scand; do job $A paths dev $d 30; done
[ -f $O/beta.json ] || CUDA_VISIBLE_DEVICES= $B beta || exit 1
for d in recon sacson scand; do job $A paths test $d 100; done
for d in recon sacson scand; do [ -f $O/w3_$d.npz ] || job $B w3 $d 100; done
for d in recon sacson scand; do job $A own $d 100 1; done
CUDA_VISIBLE_DEVICES= $B report > $O/report.txt 2>&1 && echo "DONE $(date)"
