"""Camera-model self-calibration from odometry (fisheye vs pinhole) and static ego-pixel masks.

python -m trnwm.camera_calib --ds recon sacson tartan scand

For rotation-dominant frame pairs, matched keypoint bearings must satisfy b2 = R_c^T b1, where R_c is the camera
rotation implied by the odometry yaw change. The camera model (and its parameters) that best explains the matches is
selected. Fisheye is chosen only if it beats the best pinhole fit by a clear margin (median angular error < 0.8x).
Writes cache/<ds>/camera.json and a visual check image runs/camera_check_<ds>.jpg.
"""
import argparse
import json
import math

import cv2
import numpy as np
from PIL import Image

from .camera import Fisheye, Pinhole, rectify_maps
from .config import CACHE, DATA, RUNS
from .geometry import cam_to_body_rotation
from .prepare import load_index


def _img(ds, idx, i, t, gray=True):
    im = Image.open(DATA / ds / idx["names"][i] / f"{t}.jpg").convert("L" if gray else "RGB")
    return np.array(im)


def _rot_pairs(idx, n=160, seed=0):
    P, Y, off = idx["positions"], idx["yaw"], idx["offsets"]
    rng = np.random.default_rng(seed)
    tr = np.where(idx["split"] == 0)[0]
    out = []
    for _ in range(200000):
        i = int(rng.choice(tr)); L = int(off[i + 1] - off[i])
        if L < 6:
            continue
        t = int(rng.integers(0, L - 4)); k = int(rng.integers(1, 4))
        a, b = off[i] + t, off[i] + t + k
        dy = math.atan2(math.sin(Y[b] - Y[a]), math.cos(Y[b] - Y[a]))
        tr_ = np.linalg.norm(P[b] - P[a])
        if math.radians(6) < abs(dy) < math.radians(35) and tr_ < 0.6:
            out.append((i, t, t + k, dy))
            if len(out) >= n:
                break
    return out


def _matches(a, b, up):
    sift = cv2.SIFT_create(nfeatures=2000)
    if up != 1:
        a = cv2.resize(a, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
        b = cv2.resize(b, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
    ka, da = sift.detectAndCompute(a, None); kb, db = sift.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return None
    m = [x for x, y in cv2.BFMatcher().knnMatch(da, db, k=2) if x.distance < 0.75 * y.distance]
    if len(m) < 10:
        return None
    pa = np.array([ka[x.queryIdx].pt for x in m]) / up
    pb = np.array([kb[x.trainIdx].pt for x in m]) / up
    return pa, pb


def _err(model, pa, pb, dyaw, pitch):
    Rbc = cam_to_body_rotation(np.array([pitch], dtype=np.float32)).numpy()[0].astype(np.float64)
    c, s = math.cos(dyaw), math.sin(dyaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    Rc = Rbc.T @ Rz @ Rbc                       # orientation of camera 2 in camera-1 coordinates
    b1, b2 = model.unproject(pa), model.unproject(pb)
    pred = b1 @ Rc                              # = (Rc^T b1^T)^T
    return np.degrees(np.arccos(np.clip((pred * b2).sum(1), -1, 1)))


def _rot_only_pix_err(model, pa, pb, iters=3, keep=0.7):
    """Fit the best rotation b2 ~ R b1 from the matches themselves (no odometry), return median PIXEL reprojection
    error. Pixel error, unlike angular error, does not reward an artificially narrow field of view."""
    b1, b2 = model.unproject(pa), model.unproject(pb)
    w = np.ones(len(b1), bool)
    for _ in range(iters):
        U, _, Vt = np.linalg.svd(b2[w].T @ b1[w])
        R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
        pred = b1 @ R.T
        if isinstance(model, Pinhole):
            z = np.maximum(pred[:, 2], 1e-3)
            uv = np.stack([model.cx + model.f * pred[:, 0] / z, model.cy + model.f * pred[:, 1] / z], 1)
        else:
            uv = model.project(pred)
        e = np.linalg.norm(uv - pb, axis=1)
        e = np.where(pred[:, 2] > 0.05, e, 1e3)
        w = e <= np.quantile(e, keep)
    return float(np.median(e))


def calibrate_camera(ds, n_pairs=160, n_frames=300):
    idx = load_index(ds)
    tr = np.where(idx["split"] == 0)[0]
    rng = np.random.default_rng(0)
    # ---- mean image -> vignette / principal point
    imgs = []
    for _ in range(n_frames):
        i = int(rng.choice(tr)); L = int(idx["offsets"][i + 1] - idx["offsets"][i])
        imgs.append(_img(ds, idx, i, int(rng.integers(0, L))).astype(np.float32))
    stack = np.stack(imgs)
    H, W = stack.shape[1:]
    mean = stack.mean(0)
    valid = mean > 25
    dark_frac = 1 - valid.mean()
    if dark_frac > 0.02:
        vv, uu = np.nonzero(valid)
        cx, cy = float(uu.mean()) + 0.5, float(vv.mean()) + 0.5
    else:
        cx, cy = W / 2, H / 2
    # ---- rotation-pair bearing consistency
    up = 2 if W < 300 else 1
    pairs = []
    for i, t0, t1, dy in _rot_pairs(idx, n_pairs):
        m = _matches(_img(ds, idx, i, t0), _img(ds, idx, i, t1), up)
        if m is not None:
            pairs.append((m[0], m[1], dy))
    pitch = 0.0

    def score(model):
        e = np.concatenate([_err(model, pa, pb, dy, pitch) for pa, pb, dy in pairs])
        return float(np.median(e))

    def score_pix(model):
        return float(np.median([_rot_only_pix_err(model, pa, pb) for pa, pb, _ in pairs]))

    pin = [(fr, score(Pinhole(fr * W, cx, cy, W, H))) for fr in np.linspace(0.25, 2.5, 46)]
    fis = [(fr, k1, score(Fisheye(fr * W, k1, cx, cy, W, H))) for fr in np.linspace(0.15, 1.0, 35) for k1 in (-0.15, -0.1, -0.05, 0.0, 0.05, 0.1)]
    bp = min(pin, key=lambda x: x[1]); bf = min(fis, key=lambda x: x[2])
    # odometry-free criterion (primary): rotation fitted from the matches, pixel reprojection error
    pin_px = [(fr, score_pix(Pinhole(fr * W, cx, cy, W, H))) for fr in np.linspace(0.25, 2.5, 24)]
    fis_px = [(fr, k1, score_pix(Fisheye(fr * W, k1, cx, cy, W, H))) for fr in np.linspace(0.15, 1.0, 18) for k1 in (-0.15, -0.1, -0.05, 0.0, 0.05, 0.1)]
    bpp = min(pin_px, key=lambda x: x[1]); bfp = min(fis_px, key=lambda x: x[2])
    use_fe = (bfp[2] < 0.85 * bpp[1]) or (bf[2] < 0.8 * bp[1])
    if use_fe and bfp[2] < 0.85 * bpp[1]:
        bf = (bfp[0], bfp[1], bf[2])          # take fisheye parameters from the odometry-free fit
    cam = {"W": W, "H": H, "cx_px": cx, "cy_px": cy, "dark_corner_frac": float(dark_frac), "n_rot_pairs": len(pairs),
           "pinhole_best": {"f_rel": bp[0], "median_err_deg": bp[1], "hfov_deg": math.degrees(2 * math.atan(0.5 / bp[0]))},
           "fisheye_best": {"f_rel": bf[0], "k1": bf[1], "median_err_deg": bf[2]},
           "rotonly_pix": {"pinhole": {"f_rel": bpp[0], "median_px": bpp[1]}, "fisheye": {"f_rel": bfp[0], "k1": bfp[1], "median_px": bfp[2]}}}
    if use_fe:
        fe = Fisheye(bf[0] * W, bf[1], cx, cy, W, H)
        rw, rh = (W, H) if W >= 300 else (2 * W, 2 * H)
        # widest virtual pinhole FOV (<= 120 deg) whose image stays inside the valid fisheye region
        hfov = 60
        for cand in range(60, 125, 5):
            mx, my, _ = rectify_maps(fe, rw, rh, cand)
            pts = np.stack([mx[[0, 0, -1, -1, 0, -1, rh // 2, rh // 2], [0, -1, 0, -1, rw // 2, rw // 2, 0, -1]],
                            my[[0, 0, -1, -1, 0, -1, rh // 2, rh // 2], [0, -1, 0, -1, rw // 2, rw // 2, 0, -1]]], 1)
            inside = (pts[:, 0] >= 0) & (pts[:, 0] < W) & (pts[:, 1] >= 0) & (pts[:, 1] < H)
            if inside.all() and valid[np.clip(pts[:, 1].astype(int), 0, H - 1), np.clip(pts[:, 0].astype(int), 0, W - 1)].all():
                hfov = cand
        cam.update({"model": "fisheye_equidistant", "f_px": fe.f, "k1": fe.k1, "rect_w": rw, "rect_h": rh, "rect_hfov_deg": hfov,
                    "rect_K_norm": rectify_maps(fe, rw, rh, hfov)[2]})
    else:
        cam.update({"model": "pinhole"})
    # ---- static ego-pixel mask (e.g. vehicle hood): low temporal variation across many trajectories
    rect = (lambda im: im)
    if use_fe:
        mx, my, _ = rectify_maps(Fisheye(cam["f_px"], cam["k1"], cx, cy, W, H), cam["rect_w"], cam["rect_h"], cam["rect_hfov_deg"])
        rect = (lambda im, mx=mx, my=my: cv2.remap(im, mx, my, cv2.INTER_LINEAR))
    frames = np.stack([rect(im) for im in stack[:120]])
    # ego-pixels (hood, robot body) stay still while the scene moves: mean |I_{t+2} - I_t| within moving trajectories
    diffs = []
    for _ in range(300):
        i = int(rng.choice(tr)); L = int(idx["offsets"][i + 1] - idx["offsets"][i])
        if L < 4:
            continue
        t = int(rng.integers(0, L - 2))
        o = idx["offsets"][i]
        if np.linalg.norm(idx["positions"][o + t + 2] - idx["positions"][o + t]) < 0.2:
            continue
        a_ = rect(_img(ds, idx, i, t).astype(np.float32)); b_ = rect(_img(ds, idx, i, t + 2).astype(np.float32))
        diffs.append(np.abs(a_ - b_))
    md = np.mean(diffs, 0)
    md = cv2.GaussianBlur(md, (0, 0), 2)
    rel = md / (np.median(md) + 1e-6)
    m = (rel < 0.65).astype(np.uint8)          # hood ~0.3-0.6, scene ~1.0 (TartanDrive, measured 2026-12-10)
    # keep only components touching the bottom border (ego-vehicle), ignore small blobs
    n, lab = cv2.connectedComponents(m)
    keep = np.zeros_like(m)
    for k in range(1, n):
        comp = lab == k
        if comp[-1].any() and comp.mean() > 0.01:
            keep |= comp.astype(np.uint8)
    m48 = cv2.resize(keep.astype(np.float32), (64, 48), interpolation=cv2.INTER_AREA) > 0.5
    cam["static_mask_frac"] = float(m48.mean())
    if m48.mean() > 0.005:
        cam["static_mask_48x64"] = m48.astype(int).tolist()
    json.dump(cam, open(CACHE / ds / "camera.json", "w"), indent=1)
    # ---- visual check: raw | rectified | static mask overlay
    raw = imgs[0].astype(np.uint8)
    vis = [cv2.resize(raw, (320, 240))]
    if use_fe:
        vis.append(cv2.resize(cv2.remap(raw, mx, my, cv2.INTER_LINEAR), (320, 240)))
    ov = cv2.resize(frames[0].astype(np.uint8), (320, 240)).copy()
    ov[cv2.resize(m48.astype(np.uint8), (320, 240), interpolation=cv2.INTER_NEAREST) > 0] = 255
    vis.append(ov)
    cv2.imwrite(str(RUNS / f"camera_check_{ds}.jpg"), np.concatenate(vis, 1))
    print(f"[camera] {ds}: {cam['model']} | pinhole best f/W {bp[0]:.2f} (HFOV {cam['pinhole_best']['hfov_deg']:.0f}°) err {bp[1]:.2f}° | "
          f"fisheye best f/W {bf[0]:.2f} k1 {bf[1]:+.2f} err {bf[2]:.2f}° | pairs {len(pairs)} | dark corners {dark_frac:.2f} | "
          f"rot-only px: pinhole {bpp[1]:.2f} (f/W {bpp[0]:.2f}) fisheye {bfp[2]:.2f} (f/W {bfp[0]:.2f} k1 {bfp[1]:+.2f}) | static mask {cam['static_mask_frac']:.3f}" + (f" | rectified {cam['rect_w']}x{cam['rect_h']} HFOV {cam['rect_hfov_deg']}°" if use_fe else ""), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", nargs="+", required=True)
    a = ap.parse_args()
    for ds in a.ds:
        calibrate_camera(ds)
