"""Paths and per-dataset metadata for TR-NWM."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav"))   # override on other machines
DATA = ROOT / "data" / "robot_nwm"
CKPT = ROOT / "data" / "checkpoints"
NWM_SPLITS = ROOT / "external" / "nwm" / "data_splits"
CACHE = Path(os.environ.get("TRNWM_CACHE", ROOT / "cache"))   # feature/depth cache (large, sequential files); TRNWM_CACHE=cache_v1 re-runs v1
RUNS = ROOT / "runs"

# dataset name in data/robot_nwm -> name used by NWM splits/configs
SPLIT_NAME = {"recon": "recon", "scand": "scand", "sacson": "sacson", "tartan": "tartan_drive", "go_stanford": "go_stanford"}

# NWM's per-dataset normalisation constant (external/nwm/config/data_config.yaml), used ONLY to report
# the legacy step-unit metrics. TR-NWM itself works in metres.
METRIC_WAYPOINT_SPACING = {"recon": 0.25, "scand": 0.38, "tartan": 0.72, "go_stanford": 0.12, "sacson": 0.255}

# NWM's per-dataset CEM prior mean (normalised units), for the "CEM prior mean" reference row.
NWM_CEM_MU = {"recon": (-0.1, 0.0, 0.0), "tartan": (0.5, 0.0, 0.0), "scand": (-0.25, 0.0, 0.0), "sacson": (-0.33, 0.0, 0.0)}
NWM_ACTION_MIN = (-2.5, -4.0)
NWM_ACTION_MAX = (5.0, 4.0)

TRAIN_DATASETS = os.environ.get("TRNWM_TRAIN_DS", "recon scand sacson tartan").split()   # v31 trains on RAE-NWM's three datasets
EVAL_DATASETS = ["recon", "scand", "sacson", "tartan"]

# feature-grid geometry (all datasets are 4:3)
IMG_H, IMG_W = 168, 224          # DINOv2 input (multiple of 14)
GRID_H, GRID_W = 12, 16          # DINOv2 patch grid
DEPTH_H, DEPTH_W = 48, 64        # cached depth grid
FEAT_DIM = 128                   # PCA-reduced DINOv2-S feature dimension
