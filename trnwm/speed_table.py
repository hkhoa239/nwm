"""Visual speed from the context frames (component C-B of the v3 pipeline).

NWM's planner receives the 4 most recent frames t-3..t as context (external/nwm/config/eval_config.yaml,
trajectory_eval_context_size: 4; datasets.py), so a speed estimate from images t-3 and t stays within the protocol.
We use the same keypoint-PnP matcher as Expert 1 (frame t's cached depth, frame t-3's image): the translation of
frame t-3 in frame t, divided by 3, is the recent speed (metres/step after the global depth scale).

Calibration (training part of e1_train only, never validation or test): robust linear map from visual recent speed to
the demonstrated future speed (arc length of the hindsight path / horizon), with residual sigma. Where the visual
estimate fails (< MIN_INL inliers), the embodiment prior p0 (speed_prior) is used. Upper bound with odometry instead of
vision (2026-12-11, training trajectories): R^2 0.50 / 0.62 / 0.71 / 0.84 for RECON / SCAND / SACSoN / TartanDrive.

python -m trnwm.speed_table --ds recon scand sacson tartan
"""
import argparse
import json
import time

import numpy as np

from .config import CACHE
from .data import DSCache
from .goal_table import run_pool

MIN_INL = 15
BACK = 3


def _jobs(c, rows_all, rows):
    """(traj, t, t-3) jobs for current-frame rows; None where t-3 < 0."""
    jobs, keep = [], []
    for r in rows:
        i, t = rows_all[int(r)]
        if t - BACK >= 0:
            jobs.append((int(i), int(t), int(t - BACK))); keep.append(True)
        else:
            keep.append(False)
    return jobs, np.array(keep)


def _expand(est, keep):
    out = np.zeros((len(keep), 6))
    out[keep] = est
    return out


def build(ds, procs=16):
    c = DSCache(ds, in_ram=False)
    rows_all = np.load(CACHE / ds / "rows.npz")["rows"]
    z = np.load(CACHE / ds / "e1_train.npz")
    t0 = time.time()
    jobs, keep = _jobs(c, rows_all, z["rows"][:, 0])
    est = _expand(run_pool(c, jobs, procs), keep)
    np.savez(CACHE / ds / "speed_train.npz", est=est)
    print(f"[speed] {ds}: {len(jobs)} training rows in {(time.time() - t0) / 60:.1f} min, ok {(est[:, 0] * (est[:, 4] >= MIN_INL)).mean():.2f}", flush=True)
    ze = np.load(CACHE / ds / "e1_eval.npz")
    ev = [(int(i), int(t), int(t - BACK)) for i, t, _ in ze["items"]]          # eval items already require t-3 >= 0
    est_ev = run_pool(c, ev, procs)
    np.savez(CACHE / ds / "speed_eval.npz", est=est_ev)
    print(f"[speed] {ds}: {len(ev)} eval items" + (f", ok {(est_ev[:, 0] * (est_ev[:, 4] >= MIN_INL)).mean():.2f}" if len(ev) else ""), flush=True)
    calibrate(ds)


def visual_speed(est, depth_scale):
    v = np.hypot(est[:, 1], est[:, 2]) * depth_scale / BACK
    ok = (est[:, 0] > 0) & (est[:, 4] >= MIN_INL)
    return v, ok


def _odometry_past_speed(c, z, rows_all):
    past = np.full(len(z["rows"]), np.nan)
    for k, r in enumerate(z["rows"][:, 0]):
        i, t = rows_all[r]
        if t >= BACK:
            past[k] = sum(np.linalg.norm(c.pose(i, s + 1)[0] - c.pose(i, s)[0]) for s in range(t - BACK, t)) / BACK
    return past


def calibrate(ds, min_corr=0.5):
    """v4 calibration (S2 in proposal/solutions_v4.md): ordinary least squares on all successful training-part rows
    (no trimming), sigma = residual standard deviation, and the visual speed is used only if it correlates >= min_corr
    with odometry speed over the same context window (training part). The v3 calibration (trimmed LS + MAD sigma,
    which collapsed on SCAND) is kept under "vo_speed_v3" for reproducibility."""
    c = DSCache(ds, in_ram=False)
    z = np.load(CACHE / ds / "e1_train.npz"); sp = np.load(CACHE / ds / "speed_train.npz")["est"]
    rows_all = np.load(CACHE / ds / "rows.npz")["rows"]
    hor = (rows_all[z["rows"][:, 1], 1] - rows_all[z["rows"][:, 0], 1]).astype(float)
    P = np.concatenate([np.zeros((len(z["paths"]), 1, 2)), z["paths"]], 1)
    fut = np.linalg.norm(np.diff(P, axis=1), axis=-1).sum(1) / hor              # demonstrated future speed (m/step)
    n = len(hor)
    perm = np.random.default_rng(0).permutation(n)
    tr = np.zeros(n, bool); tr[perm[: int(0.9 * n)]] = True                       # same split as train_prior.Table
    v, ok = visual_speed(sp, c.depth_scale)
    past = _odometry_past_speed(c, z, rows_all)
    m = tr & ok & np.isfinite(v)
    A = np.stack([v[m], np.ones(m.sum())], 1); y = fut[m]
    w, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ w
    mc = m & np.isfinite(past)
    corr = float(np.corrcoef(v[mc], past[mc])[0, 1])
    spd = c.calib["speed_prior"]
    cal = {"a": float(w[0]), "b": float(w[1]), "sigma": float(r.std()), "min_inl": MIN_INL, "back": BACK,
           "ok_rate_train": float(ok[tr].mean()), "r2_train": float(1 - r.var() / y.var()),
           "corr_visual_vs_odometry_past": corr, "min_corr": min_corr, "use_visual": bool(corr >= min_corr),
           "sigma_prior_only": float(spd["v_std"]), "n_fit": int(m.sum()), "method": "OLS, no trimming, sigma=residual std (v4/S2)"}
    calib = json.load(open(CACHE / ds / "calib.json"))
    if "vo_speed" in calib and "vo_speed_v3" not in calib:
        calib["vo_speed_v3"] = calib["vo_speed"]
    calib["vo_speed"] = cal
    json.dump(calib, open(CACHE / ds / "calib.json", "w"), indent=1)
    print(f"[speed-calib v4] {ds}: future = {w[0]:.3f} * visual + {w[1]:.3f}; residual sigma {cal['sigma']:.3f} m/step "
          f"(prior-only {spd['v_std']:.3f}); R^2 {cal['r2_train']:.2f}; corr(visual, odometry) {corr:.2f} -> use_visual={cal['use_visual']}", flush=True)


def speed_estimate(est, calib, key="vo_speed"):
    """Per-item speed prior (v_hat, v_sd, ok) in m/step from a speed table. Falls back to the embodiment prior where the
    visual estimate failed or (v4) where the visual speed is not informative for this dataset (use_visual=False).
    key="vo_speed_v3" reproduces the v3 calibration (used to build the v3 prior's inputs)."""
    cal, spd = calib[key], calib["speed_prior"]
    v, ok = visual_speed(est, calib.get("depth_scale", 1.0))
    ok = ok & bool(cal.get("use_visual", True))
    v_hat = np.where(ok, cal["a"] * v + cal["b"], spd["v_mean"])
    v_sd = np.where(ok, cal["sigma"], spd["v_std"])
    return np.maximum(v_hat, 0.0), np.maximum(v_sd, 1e-3), ok


def load_speed(ds, which, calib, key="vo_speed"):
    est = np.load(CACHE / ds / f"speed_{which}.npz")["est"]
    return speed_estimate(est, calib, key)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", nargs="+", required=True)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--calib-only", action="store_true")
    a = ap.parse_args()
    for ds in a.ds:
        calibrate(ds) if a.calib_only else build(ds, a.procs)
