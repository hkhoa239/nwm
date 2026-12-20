"""Embodiment calibration for GO Stanford (Step 3, track 1), using ONLY its calibration pool (split 0 in
cache/go_stanford/index.npz: trajectories not named in NWM's GO Stanford test files). No model is trained here.

camera model -> mount (height, pitch) -> feature/depth cache of a seed-0 subset of 400 calibration trajectories
(stride 2) -> Expert-1 tables (depth scale, Expert-1 sigma, speed prior) -> visual-speed table and its v4 calibration.

python -m trnwm.go_setup
"""
import numpy as np

from . import prepare
from .camera_calib import calibrate_camera
from .goal_table import build as build_goal_table
from .prepare import load_index
from .speed_table import build as build_speed_table

DS = "go_stanford"
N_TRAJ = 400
STRIDE = 2


def calib_rows():
    idx = load_index(DS)
    cal = np.where(idx["split"] == 0)[0]
    pick = np.sort(np.random.default_rng(0).choice(cal, min(N_TRAJ, len(cal)), replace=False))
    rows = [(int(i), t) for i in pick for t in range(0, int(idx["offsets"][i + 1] - idx["offsets"][i]), STRIDE)]
    return np.array(rows, dtype=np.int64)


def focal_rule():
    """Deviation (2026-12-11, calibration-pool data only): GO Stanford's odometry-based pinhole fit (f/W 0.35, HFOV 110 deg,
    10.7 deg bearing error, on the search-grid edge) disagrees with two independent odometry-free estimates: the
    rotation-only pixel fit (f/W ~1.5) and MoGe's intrinsics (f/W ~1.7). Rule: if the odometry fit differs from the
    rotation-only fit by > 1.5x and MoGe agrees with the rotation-only fit within 20%, use the rotation-only focal length."""
    import json
    import math
    from .config import CACHE
    cam_p, cal_p = CACHE / DS / "camera.json", CACHE / DS / "calib.json"
    cam, cal = json.load(open(cam_p)), json.load(open(cal_p))
    f_odo, f_rot, f_moge = cam["pinhole_best"]["f_rel"], cam["rotonly_pix"]["pinhole"]["f_rel"], cal["K_norm_moge"][0]
    use = cam["model"] == "pinhole" and abs(math.log(f_odo / f_rot)) > math.log(1.5) and abs(math.log(f_moge / f_rot)) < math.log(1.2)
    if use:
        cam["pinhole_best_odometry"] = dict(cam["pinhole_best"])
        cam["pinhole_best"] = {"f_rel": f_rot, "median_err_deg": None, "hfov_deg": math.degrees(2 * math.atan(0.5 / f_rot)),
                               "source": "rotation_only (odometry fit rejected by focal_rule)"}
        json.dump(cam, open(cam_p, "w"), indent=1)
    print(f"[go_setup] focal rule: odometry {f_odo:.2f}, rotation-only {f_rot:.2f}, MoGe {f_moge:.2f} -> "
          f"{'use rotation-only' if use else 'keep odometry fit'}", flush=True)
    return use


def main():
    calibrate_camera(DS)
    prepare.calibrate(DS)                              # first pass also records MoGe's own intrinsics
    if focal_rule():
        prepare.calibrate(DS)                          # mount re-fitted with the corrected field of view
    rows = calib_rows()
    print(f"[go_setup] caching {len(rows)} calibration-pool frames from {N_TRAJ} trajectories", flush=True)
    prepare.select_rows = lambda ds, s: rows          # build_cache's frame selection -> calibration subset only
    prepare.build_cache(DS, STRIDE)
    build_goal_table(DS, n_train=30000, procs=14)
    build_speed_table(DS, procs=14)


if __name__ == "__main__":
    main()
