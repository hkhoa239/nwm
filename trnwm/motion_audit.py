"""Motion-label audit: is transport limited by the camera model or by the odometry labels?

For rotation-dominant held-out pairs, compares (a) odometry yaw vs visual (Expert-1 PnP) yaw, and (b) co-visible
transport-vs-copy feature error when transport is driven by odometry motion vs by visual motion.
Found 2026-12-11: SACSoN odometry yaw disagrees with vision by 8.3 deg (median) over 2-4 frames; with visual motion,
transport beats copy by 17%, with odometry motion it loses.

python -m trnwm.motion_audit scand tartan sacson recon
"""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import geometry as G
from .camera import rectifier, static_mask
from .config import DATA, GRID_H, GRID_W, RUNS, TRAIN_DATASETS
from .data import DSCache
from .expert1_pnp import estimate


@torch.no_grad()
def audit(ds, n=400, dev="cuda"):
    c = DSCache(ds, in_ram=False)
    rect = rectifier(ds); K0 = c.calib["K_norm"]
    m48 = static_mask(ds, (48, 64))
    T = []
    for i in np.where(c.idx["split"] == 1)[0]:
        L = c.traj_len(i)
        for tt in range(0, L - 4, 2):
            for k in (2, 4):
                if c.row(i, tt) >= 0 and c.row(i, tt + k) >= 0:
                    g = c.rel_pose(i, tt, tt + k)
                    if abs(g[2]) > np.radians(10):
                        T.append((i, tt, tt + k, *g))
    T = np.array(T)
    T = T[np.random.default_rng(0).choice(len(T), min(n, len(T)), replace=False)]
    load = lambda i, t: (lambda im: rect(im) if rect else im)(np.array(Image.open(DATA / ds / c.idx["names"][int(i)] / f"{int(t)}.jpg").convert("L")))
    vis, keep = [], []
    for j, (i, t0, t1, *g) in enumerate(T):
        r = estimate(load(i, t0), load(i, t1), c.frame(c.row(int(i), int(t0)))[1].numpy(), K0, c.h * c.depth_scale, c.pitch,
                     mask=m48 if m48.any() else None)
        if r is not None and r["n_inl"] >= 15:
            vis.append(r["xi"]); keep.append(j)
    T, vis = T[keep], np.array(vis)
    yd = np.degrees(np.abs(np.arctan2(np.sin(vis[:, 2] - T[:, 5]), np.cos(vis[:, 2] - T[:, 5]))))
    rs = [c.row(int(i), int(t)) for i, t in T[:, :2]]; rt = [c.row(int(i), int(t)) for i, t in T[:, [0, 2]]]
    fs = torch.stack([c.frame(r)[0] for r in rs]).to(dev); ft = torch.stack([c.frame(r)[0] for r in rt]).to(dev)
    dsrc = torch.stack([c.frame(r)[1] for r in rs]).to(dev); B = len(T)
    K = torch.tensor(K0, device=dev)[None].expand(B, -1)
    h = torch.full((B,), c.h * c.depth_scale, device=dev); p = torch.full((B,), c.pitch, device=dev)
    out = {"n_pairs": int(B), "yaw_disagreement_deg_median": float(np.median(yd)), "yaw_disagreement_deg_p90": float(np.percentile(yd, 90))}
    for name, dxi in [("odometry", T[:, 3:6]), ("visual", vis)]:
        Ft, M, _ = G.transport(fs, dsrc, K, h, p, torch.tensor(dxi, dtype=torch.float32, device=dev), K, h, p, (GRID_H, GRID_W))
        cov = (M > 0.5) & (~c.static12).to(dev)[None].expand_as(M)
        out[f"{name}_transport"] = float((1 - F.cosine_similarity(Ft, ft, dim=1))[cov].mean())
        out[f"{name}_copy"] = float((1 - F.cosine_similarity(fs, ft, dim=1))[cov].mean())
    print(f"{ds:7s} n={B} | yaw |visual-odometry| median {out['yaw_disagreement_deg_median']:.1f}° (p90 {out['yaw_disagreement_deg_p90']:.1f}°) | "
          f"odometry-driven transport {out['odometry_transport']:.3f} vs copy {out['odometry_copy']:.3f} | "
          f"visual-driven transport {out['visual_transport']:.3f} vs copy {out['visual_copy']:.3f}", flush=True)
    return out


if __name__ == "__main__":
    res = {ds: audit(ds) for ds in (sys.argv[1:] or TRAIN_DATASETS)}
    p = RUNS / "v2" / "motion_audit.json"
    prev = json.load(open(p)) if p.exists() else {}
    prev.update(res)
    json.dump(prev, open(p, "w"), indent=1)
