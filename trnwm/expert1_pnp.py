"""Expert 1, v2: keypoint matching + single-view metric depth + PnP, refined to planar SE(2).

Why (diagnosed 2026-12-10 on SCAND training pairs):
  * patch-level DINO matching with cross-frame depth differences left forward translation unidentified
    (corr(est, gt) ~ 0.0); per-frame monocular depth scale fluctuates by ~18% (median |log ratio|), which swamps
    depth-difference cues -- an empirical instance of the forward-axis weakness in Prop. 4;
  * PnP uses the CURRENT frame's depth only, plus precise 2D keypoints in the goal image, so cross-frame depth
    inconsistency does not enter.
Returns the goal pose (x, y, yaw) in the current body frame, the inlier count and a residual statistic.
"""
import numpy as np
import cv2
from scipy.optimize import least_squares

from .geometry import cam_to_body_rotation

_SIFT = None
_BF = None


def _feat():
    global _SIFT, _BF
    if _SIFT is None:
        _SIFT = cv2.SIFT_create(nfeatures=3000)
        _BF = cv2.BFMatcher()
    return _SIFT, _BF


def _K_pix(Kn, W, H):
    return np.array([[Kn[0] * W, 0, Kn[2] * W], [0, Kn[1] * H, Kn[3] * H], [0, 0, 1.0]])


def _planar_project(params, Xb, Kp, Rbc, tbc):
    """Project current-body points Xb into the goal camera for planar goal pose params=(x,y,yaw)."""
    x, y, th = params
    c, s = np.cos(th), np.sin(th)
    # current body -> goal body: X_g = R(th)^T (X - t)
    d = Xb - np.array([x, y, 0.0])
    Xg = np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], d[:, 2]], 1)
    Xc = (Xg - tbc) @ Rbc            # body -> camera: R_bc^T (X - t_bc)
    z = np.maximum(Xc[:, 2], 1e-3)
    u = Kp[0, 0] * Xc[:, 0] / z + Kp[0, 2]
    v = Kp[1, 1] * Xc[:, 1] / z + Kp[1, 2]
    return np.stack([u, v], 1), Xc[:, 2]


def estimate(img_cur, img_goal, depth_cur, Kn, height, pitch, ratio=0.85, reproj=3.0, max_range=30.0, min_inl=6, mask=None):
    """img_* uint8 grayscale (H,W); depth_cur (h,w) metric z-depth (any resolution). Returns dict or None."""
    sift, bf = _feat()
    if img_cur.shape[1] < 300:                   # low-resolution datasets (e.g. SACSoN 160x120): upsample for keypoints
        img_cur = cv2.resize(img_cur, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        img_goal = cv2.resize(img_goal, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    H, W = img_cur.shape
    km = None
    if mask is not None:                         # exclude static ego-pixels (vehicle hood) from keypoints
        km = (cv2.resize(mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) == 0).astype(np.uint8) * 255
    ka, da = sift.detectAndCompute(img_cur, km)
    kb, db = sift.detectAndCompute(img_goal, km)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return None
    m = [x for x, y in bf.knnMatch(da, db, k=2) if x.distance < ratio * y.distance]
    if len(m) < min_inl:
        return None
    pa = np.array([ka[x.queryIdx].pt for x in m]); pb = np.array([kb[x.trainIdx].pt for x in m])
    Dup = cv2.resize(depth_cur.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
    z = Dup[pa[:, 1].astype(int).clip(0, H - 1), pa[:, 0].astype(int).clip(0, W - 1)]
    ok = z > 0                                  # far points still constrain rotation; MoGe depth is capped at 80 m
    if ok.sum() < 8:
        return None
    Kp = _K_pix(Kn, W, H)
    Xc = np.stack([(pa[ok, 0] - Kp[0, 2]) / Kp[0, 0] * z[ok], (pa[ok, 1] - Kp[1, 2]) / Kp[1, 1] * z[ok], z[ok]], 1)
    Xc = Xc.astype(np.float64)
    succ, rv, tv, inl = cv2.solvePnPRansac(Xc, pb[ok].astype(np.float64), Kp, None, reprojectionError=reproj, iterationsCount=500, flags=cv2.SOLVEPNP_EPNP)
    if not succ or inl is None or len(inl) < min_inl:
        return None
    R, _ = cv2.Rodrigues(rv)
    Rbc = cam_to_body_rotation(np.array([pitch], dtype=np.float32)).numpy()[0].astype(np.float64)
    tbc = np.array([0.0, 0.0, height])
    Rcg, tcg = R.T, -R.T @ tv.ravel()
    Rb = Rbc @ Rcg @ Rbc.T
    tb = Rbc @ tcg + tbc - Rb @ tbc
    tilt = np.degrees(np.arccos(np.clip(Rb[2, 2], -1, 1)))
    x0 = np.array([tb[0], tb[1], np.arctan2(Rb[1, 0], Rb[0, 0])])
    if tilt > 15 or not np.all(np.isfinite(x0)) or np.linalg.norm(x0[:2]) > max_range:
        x0 = np.zeros(3)                        # fall back to identity initialisation for the planar solve
    idx = inl.ravel()
    Xb = Xc[idx] @ Rbc.T + tbc                  # current camera -> current body
    uv = pb[ok][idx]

    def resid(p):
        pr, zc = _planar_project(p, Xb, Kp, Rbc, tbc)
        r = (pr - uv).ravel()
        return np.where(np.repeat(zc, 2) > 0.1, r, 50.0)

    sol = least_squares(resid, x0, loss="huber", f_scale=reproj, max_nfev=50)
    r = np.linalg.norm(sol.fun.reshape(-1, 2), axis=1)
    n_inl = int((r < reproj).sum())
    xi = sol.x.copy(); xi[2] = np.arctan2(np.sin(xi[2]), np.cos(xi[2]))
    if n_inl < min_inl or np.linalg.norm(xi[:2]) > max_range:
        return None
    return {"xi": xi, "n_inl": n_inl, "rms_px": float(np.sqrt(np.mean(np.minimum(r, 3 * reproj) ** 2))), "n_match": len(m)}
