#!/bin/bash
# waits for scripts/rae_split_v31.sh to finish, then runs the pre-registered cue ablation once
cd "$(dirname "$(readlink -f "$0")")/.."; O=$PWD/rae_root/runs/v31
export PYTHONPATH=$PWD TRNWM_ROOT=$PWD/rae_root TRNWM_TRAIN_DS="recon scand sacson" CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4
until [ -e $O/DONE ]; do [ -e $O/FAILED ] && { echo "queue failed, ablation not run"; exit 1; }; sleep 60; done
$HOME/venvs/trnwm/bin/python -W ignore -m trnwm.ablate_v31 final
