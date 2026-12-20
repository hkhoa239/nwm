"""Step 3, track 2 (proposal/solutions_v4.md, frozen rules): camera pitch/height calibration audit and fix.

C-diag : near-band (0.5-3 m) vs far-band (3-8 m) per-frame ground slopes on 300 validation frames; MoGe default tokens vs
         900 tokens on 60 of them. Rule: |far - near| median slope difference > 2 deg -> depth curvature, else pitch error.
C-fix  : mount_v4 (pitch, height) re-fitted from the cached 48x64 depth (full band, 1000 training-part frames).
Checks : driven-path collision hard-rejection with mount_v4 (global ground, z0 0.2) <= 4% on >= 3 of 4 datasets, and
         Expert 1 median |along| not significantly worse (paired CI) on any dataset after rebuilding it with mount_v4.
Writes runs/v4/calib_audit.json and calib.json["mount_v4"] (old values kept). Models are NOT retrained.

python -m trnwm.calib_audit
"""
import json
import math
import multiprocessing as mp
import os

import numpy as np
import torch
from PIL import Image

from . import geometry as G
from .camera import rectifier
from .config import CACHE, DATA, RUNS, TRAIN_DATASETS
from .data import DSCache, goal_items
from .planner import collision_cost, occupancy_grid
from .valset import val_indices


def fit_band(points, valid, h, x0, x1, iters=(0.30, 0.15, 0.08), min_pts=40):
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    cand = valid & (x > x0) & (x < x1) & (y.abs() < 4.0) & (z.abs() < max(0.5, 0.35 * h))
    A = torch.stack([x, y, torch.ones_like(x)], -1); w = cand.float()
    eye = 1e-3 * torch.eye(3, device=points.device)
    for thr in iters:
        th = torch.linalg.solve(torch.einsum("bn,bni,bnj->bij", w, A, A) + eye, torch.einsum("bn,bni,bn->bi", w, A, z))
        r = z - (A @ th[..., None])[..., 0]
        w = (cand & (r.abs() < thr * max(1.0, h))).float()
    t15 = math.tan(math.radians(15))
    return th, (w.sum(1) >= min_pts) & (th[:, 0].abs() < t15) & (th[:, 1].abs() < t15)


def lift(c, depth, h, pitch, dev="cuda"):
    B = depth.shape[0]
    pts, val = G.lift(depth, c.K[None].expand(B, -1).to(dev), torch.full((B,), h, device=dev), torch.full((B,), pitch, device=dev))
    return pts.reshape(B, -1, 3), val.reshape(B, -1)


def depths(c, rows, dev="cuda"):
    return torch.stack([c.frame(int(r))[1] for r in rows]).to(dev)


@torch.no_grad()
def diag(ds, dev="cuda"):
    from .frontend import Frontend
    c = DSCache(ds, in_ram=False); h = c.h * c.depth_scale
    z, rows_all, va = val_indices(ds, 300)
    rows = z["rows"][va, 0]
    d = depths(c, rows)
    pts, val = lift(c, d, h, c.pitch)
    out = {}
    for name, (x0, x1) in {"near": (0.5, 3.0), "far": (3.0, 8.0), "full": (0.5, 8.0)}.items():
        th, ok = fit_band(pts, val, h, x0, x1)
        a = th[ok, 0].cpu().numpy(); cc = th[ok, 2].cpu().numpy()
        out[name] = {"slope_deg_median": float(np.degrees(np.arctan(np.median(a)))), "offset_m_median": float(np.median(cc)), "ok": float(ok.float().mean())}
    # MoGe default tokens vs 900 tokens on 60 frames
    fe = Frontend(dev, load_dino=False); rect = rectifier(ds)
    ims = []
    for r in rows[:60]:
        i, t = rows_all[int(r)]
        im = np.array(Image.open(DATA / ds / c.idx["names"][int(i)] / f"{int(t)}.jpg").convert("RGB"))
        ims.append(rect(im) if rect is not None else im)
    x = torch.from_numpy(np.ascontiguousarray(np.stack(ims))).permute(0, 3, 1, 2)
    tok = {}
    for nt in (900, None):
        dd = fe.depth_grid(x, c.calib["fov_x_deg"], num_tokens=nt, chunk=8).float().to(dev) * c.depth_scale
        p2, v2 = lift(c, dd, h, c.pitch)
        th, ok = fit_band(p2, v2, h, 0.5, 8.0)
        tok["default" if nt is None else str(nt)] = float(np.degrees(np.arctan(np.median(th[ok, 0].cpu().numpy()))))
    out["moge_tokens_full_band_slope_deg"] = tok
    diff = out["far"]["slope_deg_median"] - out["near"]["slope_deg_median"]
    out["far_minus_near_deg"] = diff
    out["verdict"] = "depth curvature (far vs near slope differ > 2 deg)" if abs(diff) > 2.0 else "pitch error (single plane fits near and far)"
    print(f"[C-diag] {ds}: slope near {out['near']['slope_deg_median']:+.2f}°, far {out['far']['slope_deg_median']:+.2f}°, full {out['full']['slope_deg_median']:+.2f}° "
          f"| MoGe 900 tokens {tok['900']:+.2f}° vs default {tok['default']:+.2f}° -> {out['verdict']}", flush=True)
    return out


@torch.no_grad()
def refit(ds, n=1000, dev="cuda"):
    c = DSCache(ds, in_ram=False); h = c.h * c.depth_scale
    z = np.load(CACHE / ds / "e1_train.npz"); nrow = len(z["rows"])
    tr = np.random.default_rng(0).permutation(nrow)[: int(0.9 * nrow)]
    rows = np.unique(z["rows"][np.random.default_rng(2).choice(tr, min(n, len(tr)), replace=False), 0])
    d = depths(c, rows)
    pitch, hh = c.pitch, h
    for _ in range(3):                                   # pitch from the slope, then height from the offset
        pts, val = lift(c, d, hh, pitch)
        th, ok = fit_band(pts, val, hh, 0.5, 8.0)
        a = float(np.median(th[ok, 0].cpu().numpy())); cc = float(np.median(th[ok, 2].cpu().numpy()))
        pitch = pitch + math.atan(a); hh = hh - cc
    pts, val = lift(c, d, hh, pitch)
    th, ok = fit_band(pts, val, hh, 0.5, 8.0)
    res = {"pitch_rad": pitch, "height_m": hh / c.depth_scale, "height_m_scaled": hh, "n_frames": int(len(rows)),
           "residual_slope_deg": float(np.degrees(np.arctan(np.median(th[ok, 0].cpu().numpy())))), "residual_offset_m": float(np.median(th[ok, 2].cpu().numpy())),
           "old_pitch_rad": c.pitch, "old_height_m_scaled": h}
    cal = json.load(open(CACHE / ds / "calib.json")); cal["mount_v4"] = res
    tmp = CACHE / ds / "calib.json.tmp"                 # atomic: track 1 may be reading calib.json concurrently
    json.dump(cal, open(tmp, "w"), indent=1); os.replace(tmp, CACHE / ds / "calib.json")
    print(f"[C-fix] {ds}: pitch {math.degrees(c.pitch):+.2f}° -> {math.degrees(pitch):+.2f}°, camera height {h:.2f} -> {hh:.2f} m "
          f"(residual slope {res['residual_slope_deg']:+.2f}°)", flush=True)
    return res


@torch.no_grad()
def collision_fp(ds, h, pitch, n=1000, dev="cuda"):
    c = DSCache(ds, in_ram=False)
    rows, paths, _ = goal_items(c, goal_offsets=(8,))
    sel = np.random.default_rng(1).choice(len(rows), min(n, len(rows)), replace=False)
    hard = []
    for s in range(0, len(sel), 100):
        k = sel[s:s + 100]
        pts, val = lift(c, depths(c, rows[k, 0]), h, pitch)
        occ, meta = occupancy_grid(pts, val)
        cc = collision_cost(occ, meta, torch.as_tensor(paths[k], device=dev)[:, None])[:, 0]
        hard.append((cc > 0.5).float().cpu().numpy())
    return float(np.concatenate(hard).mean())


def e1_along(ds, h_raw, pitch, procs=12):
    from .goal_table import _init, _work
    from .diag_v4 import boot
    c = DSCache(ds, in_ram=False)
    z, rows_all, va = val_indices(ds, 400)
    args = []
    for j in va:
        rc, rg = z["rows"][j]; i, t = rows_all[rc]; _, tg = rows_all[rg]
        args.append((int(i), int(t), int(tg), np.asarray(c.depth[rc], np.float32)))
    with mp.get_context("spawn").Pool(procs, initializer=_init, initargs=(ds, list(c.idx["names"]), c.calib["K_norm"], h_raw, pitch)) as p:
        new = np.array(p.map(_work, args, chunksize=8), dtype=np.float64)
    old = z["est"][va]; gt = z["goals"][va]; s = c.depth_scale
    u = np.stack([np.cos(gt[:, 2]), np.sin(gt[:, 2])], 1)
    al = lambda e: np.abs(((e[:, 1:3] * s - gt[:, :2]) * u).sum(1))
    both = (old[:, 0] > 0) & (new[:, 0] > 0)
    return {"ok_old": float((old[:, 0] > 0).mean()), "ok_new": float((new[:, 0] > 0).mean()), "n_both": int(both.sum()),
            "median_abs_along_old": float(np.median(al(old)[both])), "median_abs_along_new": float(np.median(al(new)[both])),
            "mean_diff_new_minus_old": boot(al(new)[both] - al(old)[both])}


def main():
    out = {}
    for ds in TRAIN_DATASETS:
        r = {"diag": diag(ds), "mount_v4": refit(ds)}
        c = DSCache(ds, in_ram=False)
        m = r["mount_v4"]
        r["collision_fp_old"] = collision_fp(ds, c.h * c.depth_scale, c.pitch)
        r["collision_fp_v4"] = collision_fp(ds, m["height_m_scaled"], m["pitch_rad"])
        r["e1"] = e1_along(ds, m["height_m"], m["pitch_rad"])
        e = r["e1"]["mean_diff_new_minus_old"]
        print(f"[C-check] {ds}: driven-path hard rejection {100 * r['collision_fp_old']:.1f}% -> {100 * r['collision_fp_v4']:.1f}% | Expert 1 ok "
              f"{r['e1']['ok_old']:.2f} -> {r['e1']['ok_new']:.2f}, median |along| {r['e1']['median_abs_along_old']:.3f} -> {r['e1']['median_abs_along_new']:.3f} m "
              f"(mean diff {e[0]:+.3f} [{e[1]:+.3f}, {e[2]:+.3f}])", flush=True)
        out[ds] = r
    n_fp = sum(out[d]["collision_fp_v4"] <= 0.04 for d in out)
    n_worse = sum(out[d]["e1"]["mean_diff_new_minus_old"][1] > 0 for d in out)
    out["acceptance"] = {"collision_fp_le_4pct_datasets": int(n_fp), "e1_significantly_worse_datasets": int(n_worse),
                         "accepted": bool(n_fp >= 3 and n_worse == 0)}
    print("ACCEPTANCE:", out["acceptance"], flush=True)
    json.dump(out, open(RUNS / "v4" / "calib_audit.json", "w"), indent=1)


if __name__ == "__main__":
    main()
