#!/usr/bin/env bash
# End-to-end TR-NWM pipeline on the four NWM robot datasets, as run on 2026-12-10.
# Run from ${TRNWM_ROOT:-/mnt/data1/latent_nav}/trnwm:   PY=~/venvs/trnwm/bin/python scripts/train_all.sh
set -euo pipefail
PY=${PY:-python}
DS="scand tartan sacson recon"
RUNS=${TRNWM_ROOT:-/mnt/data1/latent_nav}/runs

# 1) data preparation (each step writes to ${TRNWM_ROOT:-/mnt/data1/latent_nav}/cache/<ds>/)
$PY -m trnwm.prepare index --ds $DS          # safe trajectory index (allow-list unpickler), NWM splits + eval items
$PY -m trnwm.prepare calib --ds $DS          # MoGe-2 intrinsics (median) + camera height/pitch (RANSAC ground plane)
$PY -m trnwm.prepare pca   --ds $DS          # 384 -> 128 PCA of DINOv2-S patch tokens
$PY -m trnwm.prepare cache --ds $DS          # cached features (12x16x128) + metric depth (48x64)
$PY -m trnwm.prepare fov   --ds $DS          # self-calibrate the field of view from odometry (rotation-dominant pairs)
$PY -m trnwm.goal_table --ds $DS             # keypoint-PnP Expert 1 + depth scale / noise / speed prior (training data only)

# 2) training: one 48 GB GPU, caches memory-mapped and shared through the OS page cache
export TRNWM_MMAP=1
$PY -m trnwm.train_residual --steps 15000 --bs 128 --out $RUNS/residual &
$PY -m trnwm.train_residual --steps 15000 --bs 128 --soft --out $RUNS/residual_soft &   # ablation A3 / §7.7 fallback
$PY -m trnwm.train_prior    --steps 20000 --bs 256 --out $RUNS/prior &
wait

# 3) diagnostics, validation-only tuning, offline evaluation on NWM's predefined 100-item sets
$PY -m trnwm.diag_residual $RUNS/residual/residual.pt $RUNS/residual_soft/residual.pt
$PY -m trnwm.tune_planner --residual $RUNS/residual/residual.pt --prior $RUNS/prior/prior.pt
$PY -m trnwm.eval_offline --beta 1.0 --residual $RUNS/residual/residual.pt      --prior $RUNS/prior/prior.pt --out $RUNS/eval_offline_strict.json
$PY -m trnwm.eval_offline --beta 1.0 --residual $RUNS/residual_soft/residual.pt --prior $RUNS/prior/prior.pt --out $RUNS/eval_offline_soft.json
