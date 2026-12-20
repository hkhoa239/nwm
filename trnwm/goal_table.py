"""Precomputed Expert-1 (keypoint PnP) goal estimates + calibrated goal posterior (proposal §5.4).

python -m trnwm.goal_table --ds scand tartan sacson recon

Writes cache/<ds>/e1_train.npz (training subset, used to train the path prior with hindsight goals),
cache/<ds>/e1_eval.npz (NWM evaluation items) and adds to calib.json:
  depth_scale     : median(||t_odom|| / ||t_e1||) over confident training pairs (metric-depth bias of MoGe)
  e1_sigma        : robust (1.4826 * MAD) forward / lateral / yaw errors of scaled Expert 1 on training pairs
  speed_prior     : nominal forward displacement per step (mean) and its spread (embodiment prior p0)

The goal posterior fuses Expert 1 with the embodiment prior p0 along the forward axis (product of Gaussians),
which is the Bayesian form of Corollary 4.1: when vision carries little forward information, p0 dominates.
"""
import argparse
import json
import multiprocessing as mp
import time

import numpy as np
from PIL import Image

from .config import CACHE, DATA
from .data import DSCache, goal_items

_G = {}


def _init(ds, names, K, h, pitch):
    from .camera import static_mask
    _G.update(ds=ds, names=names, K=K, h=h, pitch=pitch, mask=static_mask(ds, (48, 64)))


def _work(a):
    from .expert1_pnp import estimate
    i_c, t_c, t_g, depth = a
    ds, names = _G["ds"], _G["names"]
    try:
        from .camera import rectifier
        rect = rectifier(ds)
        ic = np.array(Image.open(DATA / ds / names[i_c] / f"{t_c}.jpg").convert("L"))
        ig = np.array(Image.open(DATA / ds / names[i_c] / f"{t_g}.jpg").convert("L"))
        if rect is not None:
            ic, ig = rect(ic), rect(ig)
        r = estimate(ic, ig, depth, _G["K"], _G["h"], _G["pitch"], mask=_G["mask"] if _G["mask"].any() else None)
    except Exception:
        r = None
    if r is None:
        return (0, 0.0, 0.0, 0.0, 0, 0.0)
    return (1, *r["xi"].tolist(), r["n_inl"], r["rms_px"])


def run_pool(c, jobs, procs=16):
    """jobs: list of (traj, t_cur, t_goal). Uses UNSCALED depth (scale is fitted afterwards)."""
    args = [(i, t, tg, (np.asarray(c.depth[c.row(i, t)], dtype=np.float32))) for i, t, tg in jobs]
    with mp.get_context("fork").Pool(procs, initializer=_init, initargs=(c.ds, list(c.idx["names"]), c.calib["K_norm"], c.h, c.pitch)) as p:
        out = p.map(_work, args, chunksize=32)
    return np.array(out, dtype=np.float64)


def build(ds, n_train=30000, procs=16):
    c = DSCache(ds, in_ram=False)
    c.depth_scale = 1.0
    rng = np.random.default_rng(0)
    # ---- training subset (hindsight goals at offsets 6..12, same as the path-prior items)
    rows, paths, goals = goal_items(c)
    sel = rng.choice(len(rows), min(n_train, len(rows)), replace=False)
    inv = {}
    off = c.idx["offsets"]
    rows_all = np.load(CACHE / ds / "rows.npz")["rows"]       # row -> (traj, t)
    jobs = []
    for k in sel:
        rc, rg = rows[k]
        i, t = rows_all[rc]; _, tg = rows_all[rg]
        jobs.append((int(i), int(t), int(tg)))
    t0 = time.time()
    est = run_pool(c, jobs, procs)
    np.savez(CACHE / ds / "e1_train.npz", rows=rows[sel], paths=paths[sel], goals=goals[sel], est=est)
    print(f"[e1] {ds}: {len(jobs)} training pairs in {(time.time() - t0) / 60:.1f} min, ok {est[:, 0].mean():.2f}", flush=True)
    # ---- evaluation items (NWM's 100-item set): current t, goal t+8
    names = {n: j for j, n in enumerate(c.idx["names"])}
    ev = [(names[n], t, t + 8) for n, t, *_ in c.nav_eval() if n in names and t - 3 >= 0 and t + 8 < c.traj_len(names[n])
          and c.row(names[n], t) >= 0 and c.row(names[n], t + 8) >= 0]
    est_ev = run_pool(c, ev, procs)
    np.savez(CACHE / ds / "e1_eval.npz", items=np.array(ev), est=est_ev)
    print(f"[e1] {ds}: {len(ev)} eval items" + (f", ok {est_ev[:, 0].mean():.2f}" if len(ev) else ""), flush=True)
    calibrate(ds)


def build_long(ds, offsets=(6, 8, 12, 16, 24, 32), n_train=30000, procs=16):
    """M-C: hindsight table with long goal offsets -> cache/<ds>/e1_train_long.npz. Calibrations are NOT refitted
    (depth scale, relative Expert-1 sigma and speed prior are reused from the 8-step table)."""
    c = DSCache(ds, in_ram=False)
    c.depth_scale = 1.0
    rng = np.random.default_rng(0)
    rows, paths, goals = goal_items(c, goal_offsets=offsets)
    sel = rng.choice(len(rows), min(n_train, len(rows)), replace=False)
    rows_all = np.load(CACHE / ds / "rows.npz")["rows"]
    jobs = []
    for k in sel:
        rc, rg = rows[k]
        i, t = rows_all[rc]; _, tg = rows_all[rg]
        jobs.append((int(i), int(t), int(tg)))
    t0 = time.time()
    est = run_pool(c, jobs, procs)
    hor = np.array([tg - t for _, t, tg in jobs])
    np.savez(CACHE / ds / "e1_train_long.npz", rows=rows[sel], paths=paths[sel], goals=goals[sel], est=est, hor=hor)
    print(f"[e1-long] {ds}: {len(jobs)} pairs in {(time.time() - t0) / 60:.1f} min; Expert-1 ok by horizon: "
          + ", ".join(f"{h}: {(est[hor == h, 0] > 0).mean():.2f} (n={int((hor == h).sum())})" for h in offsets), flush=True)


def calibrate(ds):
    z = np.load(CACHE / ds / "e1_train.npz")
    est, goals = z["est"], z["goals"]
    ok = (est[:, 0] > 0) & (np.linalg.norm(goals[:, :2], axis=1) > 0.3)
    e = est[ok, 1:4]; g = goals[ok]
    # scale only from the well-tracked regime (>=40 inliers, ground-truth distance < 4 m): on TartanDrive the raw
    # ratio grows with distance (0.9 at <2 m, 34 at >8 m) because long motions are not tracked, not because of depth
    n_inl = est[ok, 4]
    dist_gt = np.linalg.norm(g[:, :2], axis=1)
    good = (np.linalg.norm(e[:, :2], axis=1) > 0.05) & (n_inl >= 40) & (dist_gt < 4.0)
    if good.sum() < 50:
        good = (np.linalg.norm(e[:, :2], axis=1) > 0.05) & (n_inl >= 20) & (dist_gt < 4.0)
    scale = float(np.median(dist_gt[good] / np.linalg.norm(e[good, :2], axis=1)))
    es = e.copy(); es[:, :2] *= scale
    mad = lambda x: float(1.4826 * np.median(np.abs(x - np.median(x))))
    dy = np.arctan2(np.sin(es[:, 2] - g[:, 2]), np.cos(es[:, 2] - g[:, 2]))
    dist = np.maximum(np.linalg.norm(g[:, :2], axis=1), 0.5)
    sig = {"fwd": mad(es[:, 0] - g[:, 0]), "lat": mad(es[:, 1] - g[:, 1]), "yaw": mad(dy),
           "fwd_bias": float(np.median(es[:, 0] - g[:, 0])),
           "fwd_rel": mad((es[:, 0] - g[:, 0]) / dist), "lat_rel": mad((es[:, 1] - g[:, 1]) / dist)}
    # embodiment prior p0: forward displacement per step and its spread, from training odometry
    c = DSCache(ds, in_ram=False)
    v = []
    for i in np.where(c.idx["split"] == 0)[0][::2]:
        L = c.traj_len(i)
        for t in range(0, L - 8, 4):
            v.append(c.rel_pose(i, t, t + 8)[0] / 8)
    v = np.array(v)
    cal = json.load(open(CACHE / ds / "calib.json"))
    cal.update({"depth_scale": scale, "e1_sigma": sig, "e1_train_ok_rate": float((est[:, 0] > 0).mean()),
                "speed_prior": {"v_mean": float(v.mean()), "v_std": float(v.std())}, "height_m_scaled": cal["height_m"] * scale})
    json.dump(cal, open(CACHE / ds / "calib.json", "w"), indent=1)
    print(f"[e1-calib] {ds}: depth scale {scale:.3f} (camera height {cal['height_m_scaled']:.2f} m) | sigma fwd {sig['fwd']:.2f} m "
          f"lat {sig['lat']:.2f} m yaw {np.degrees(sig['yaw']):.1f} deg | speed prior {v.mean():.3f}+-{v.std():.3f} m/step", flush=True)


def e1_evidence(est, calib):
    """Scaled Expert-1 evidence: mean (N,3), std (N,3), ok (N,). Std grows with distance, shrinks with inliers
    (both calibrated on training pairs: relative MAD of forward/lateral error)."""
    s = calib["depth_scale"]; sg = calib["e1_sigma"]
    ok = est[:, 0] > 0
    x, y = est[:, 1] * s, est[:, 2] * s
    d = np.maximum(np.hypot(x, y), 0.5)
    w = np.sqrt(np.clip(est[:, 4], 1, None) / 20.0)
    sd_f = np.maximum(sg.get("fwd_rel", 0.5) * d / w, 0.1)
    sd_l = np.maximum(sg.get("lat_rel", 0.15) * d / w, 0.05)
    sd_y = np.maximum(sg["yaw"] / w, 0.01)
    mean = np.stack([np.where(ok, x, 0.0), np.where(ok, y, 0.0), np.where(ok, est[:, 3], 0.0)], 1)
    std = np.stack([np.where(ok, sd_f, 5.0), np.where(ok, sd_l, 5.0), np.where(ok, sd_y, 3.0)], 1)
    return mean, std, ok


def posterior(est, calib, horizon, use_speed_prior=True, v_hat=None, v_sd=None):
    """Goal posterior for the planner's goal term. With use_speed_prior, Expert 1 is fused with the embodiment
    prior p0 along the forward axis (product of Gaussians, Cor. 4.1); otherwise vision alone. Where Expert 1
    failed the planner masks the goal term, so the fallback here only sets the lattice scale."""
    sp = calib["speed_prior"]
    mean, std, ok = e1_evidence(est, calib)
    # per-item speed prior (v3: visual speed from the context frames, trnwm.speed_table) or the embodiment prior p0
    mu0 = horizon * (sp["v_mean"] if v_hat is None else np.asarray(v_hat))
    sd0 = np.maximum(horizon * (sp["v_std"] if v_sd is None else np.asarray(v_sd)), 0.05)
    if use_speed_prior:
        prec = 1 / std[:, 0] ** 2 + 1 / sd0 ** 2
        fwd = np.where(ok, (mean[:, 0] / std[:, 0] ** 2 + mu0 / sd0 ** 2) / prec, mu0)
        fsd = np.where(ok, 1 / np.sqrt(prec), np.maximum(sd0, 0.6 * mu0))
    else:
        fwd = np.where(ok, mean[:, 0], mu0)
        fsd = np.where(ok, std[:, 0], np.maximum(sd0, 0.6 * mu0))
    m = mean.copy(); m[:, 0] = fwd
    sd = std.copy(); sd[:, 0] = fsd
    return m, sd, ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", nargs="+", required=True)
    ap.add_argument("--n-train", type=int, default=30000)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--calib-only", action="store_true")
    ap.add_argument("--long", action="store_true", help="M-C: build e1_train_long.npz (goal offsets 6..32)")
    a = ap.parse_args()
    for ds in a.ds:
        if a.long:
            build_long(ds, n_train=a.n_train, procs=a.procs)
        else:
            calibrate(ds) if a.calib_only else build(ds, a.n_train, a.procs)
