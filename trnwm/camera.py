"""Generic central camera models and rectification to a virtual pinhole camera (proposal §3: camera model kappa).

The first full run (2026-12-10) assumed pinhole cameras everywhere. RECON and SACSoN are fisheye (dark circular
corners, curved straight lines), which broke geometric transport (H2) on those datasets. Here:
  * an equidistant fisheye model  r = f * (theta + k1 * theta^3)  about principal point (cx, cy) in pixels;
  * rectification maps to a virtual pinhole camera with exactly known intrinsics, so every downstream module
    (DINOv2, MoGe, Expert 1, transport) works on correctly modelled images.
"""
import json
import math

import numpy as np

from .config import CACHE


class Fisheye:
    def __init__(self, f, k1, cx, cy, W, H):
        self.f, self.k1, self.cx, self.cy, self.W, self.H = float(f), float(k1), float(cx), float(cy), int(W), int(H)

    def unproject(self, uv):
        """pixels (N,2) -> unit bearings (N,3) in the OpenCV camera frame. Inverts r(theta) by Newton steps."""
        dx, dy = uv[:, 0] - self.cx, uv[:, 1] - self.cy
        r = np.hypot(dx, dy) / self.f
        th = r.copy()
        for _ in range(8):                       # solve th + k1 th^3 = r
            g = th + self.k1 * th ** 3 - r
            th = th - g / (1 + 3 * self.k1 * th ** 2)
        phi = np.arctan2(dy, dx)
        s = np.sin(th)
        return np.stack([s * np.cos(phi), s * np.sin(phi), np.cos(th)], 1)

    def project(self, b):
        """unit bearings (N,3) -> pixels (N,2)."""
        th = np.arccos(np.clip(b[:, 2] / np.linalg.norm(b, axis=1), -1, 1))
        phi = np.arctan2(b[:, 1], b[:, 0])
        r = self.f * (th + self.k1 * th ** 3)
        return np.stack([self.cx + r * np.cos(phi), self.cy + r * np.sin(phi)], 1)


class Pinhole:
    def __init__(self, f, cx, cy, W, H):
        self.f, self.cx, self.cy, self.W, self.H = float(f), float(cx), float(cy), int(W), int(H)

    def unproject(self, uv):
        x = (uv[:, 0] - self.cx) / self.f
        y = (uv[:, 1] - self.cy) / self.f
        b = np.stack([x, y, np.ones_like(x)], 1)
        return b / np.linalg.norm(b, axis=1, keepdims=True)


def rectify_maps(fe: Fisheye, out_w, out_h, hfov_deg):
    """cv2.remap maps from a virtual pinhole camera (out_w x out_h, horizontal FOV hfov_deg) into the fisheye image."""
    fp = 0.5 * out_w / math.tan(math.radians(hfov_deg) / 2)
    u, v = np.meshgrid(np.arange(out_w) + 0.5, np.arange(out_h) + 0.5)
    b = np.stack([(u - out_w / 2) / fp, (v - out_h / 2) / fp, np.ones_like(u)], -1).reshape(-1, 3)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    uv = fe.project(b) - 0.5
    mx = uv[:, 0].reshape(out_h, out_w).astype(np.float32)
    my = uv[:, 1].reshape(out_h, out_w).astype(np.float32)
    K_norm = [fp / out_w, fp / out_h, 0.5, 0.5]
    return mx, my, K_norm


_RECT = {}


def rectifier(ds):
    """Returns a function img(H,W[,3]) uint8 -> rectified image, or None if the dataset has no fisheye calibration."""
    if ds in _RECT:
        return _RECT[ds]
    p = CACHE / ds / "camera.json"
    fn = None
    if p.exists():
        cam = json.load(open(p))
        if cam.get("model") == "fisheye_equidistant":
            import cv2
            fe = Fisheye(cam["f_px"], cam["k1"], cam["cx_px"], cam["cy_px"], cam["W"], cam["H"])
            mx, my, _ = rectify_maps(fe, cam["rect_w"], cam["rect_h"], cam["rect_hfov_deg"])

            def fn(img, mx=mx, my=my):
                return cv2.remap(img, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    _RECT[ds] = fn
    return fn


def static_mask(ds, shape):
    """Boolean mask (True = static ego-pixel such as a vehicle hood) resized to `shape`, or all-False."""
    p = CACHE / ds / "camera.json"
    if not p.exists():
        return np.zeros(shape, bool)
    cam = json.load(open(p))
    if "static_mask_48x64" not in cam:
        return np.zeros(shape, bool)
    m = np.array(cam["static_mask_48x64"], dtype=np.float32)
    import cv2
    return cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_AREA) > 0.5
