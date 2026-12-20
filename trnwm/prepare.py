"""Data preparation: trajectory index, per-dataset camera calibration, PCA, feature/depth cache.

python -m trnwm.prepare index  --ds scand sacson tartan recon
python -m trnwm.prepare calib  --ds scand sacson tartan recon
python -m trnwm.prepare pca    --ds scand sacson tartan recon
python -m trnwm.prepare cache  --ds scand ...  [--train-stride 2]

Cache layout (cache/<ds>/): index.npz, calib.json, rows.npz, feats.npy (N,D,12,16) f16, depth.npy (N,48,64) f16.
"""
import argparse
import json
import math
import random
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .config import CACHE, DATA, NWM_SPLITS, SPLIT_NAME, FEAT_DIM, GRID_H, GRID_W, DEPTH_H, DEPTH_W
from .safe_io import load_pickle, load_traj


# ---------------------------------------------------------------- index
def build_index(ds):
    out = CACHE / ds
    out.mkdir(parents=True, exist_ok=True)
    names, split, lengths, pos, yaw = [], [], [], [], []
    for s_id, s in enumerate(["train", "test"]):
        f = NWM_SPLITS / SPLIT_NAME[ds] / s / "traj_names.txt"
        if not f.exists():
            continue
        for n in [l.strip() for l in open(f) if l.strip()]:
            d = DATA / ds / n
            p = d / "traj_data.pkl"
            if not p.exists():
                continue
            t = load_traj(p)
            if t is None or len(t[0]) < 10:
                continue
            if not (d / f"{len(t[0]) - 1}.jpg").exists():   # trajectory images must be complete
                continue
            names.append(n); split.append(s_id); lengths.append(len(t[0])); pos.append(t[0]); yaw.append(t[1])
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    np.savez(out / "index.npz", names=np.array(names), split=np.array(split, np.int8), offsets=offsets,
             positions=np.concatenate(pos).astype(np.float64), yaw=np.concatenate(yaw).astype(np.float64))
    # NWM's predefined 100-item planning evaluation set (curr_time, goal = curr + 8)
    ev = NWM_SPLITS / SPLIT_NAME[ds] / "test" / "navigation_eval.pkl"
    if ev.exists():
        items = load_pickle(ev)
        json.dump([[str(a), int(b), int(c), int(d)] for a, b, c, d in items], open(out / "nav_eval.json", "w"))
    print(f"[index] {ds}: {len(names)} trajectories ({sum(1 for s in split if s == 0)} train / {sum(1 for s in split if s == 1)} test), "
          f"{offsets[-1]} frames")


def load_index(ds):
    z = np.load(CACHE / ds / "index.npz")
    return {k: z[k] for k in z.files}


# ---------------------------------------------------------------- calibration
def ground_plane_mount(points, mask, iters=300, thr=0.05):
    """RANSAC plane on the lower 40% of a MoGe point map (camera frame, OpenCV). Returns (height, pitch) or None."""
    H = points.shape[0]
    P = points[int(0.6 * H):][mask[int(0.6 * H):]]
    P = P[np.isfinite(P).all(1)]
    if len(P) < 200:
        return None
    best, best_n, best_d = 0, None, None
    rng = np.random.default_rng(0)
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        if np.linalg.norm(n) < 1e-8:
            continue
        n /= np.linalg.norm(n)
        d = -n @ s[0]
        inl = np.abs(P @ n + d) < thr * np.maximum(1.0, np.abs(P[:, 2]) / 5)
        if inl.sum() > best:
            best, best_n, best_d = inl.sum(), n, d
    if best < 0.3 * len(P):
        return None
    n, d = best_n, best_d
    if n[1] > 0:                # make the normal point up (-y in camera)
        n, d = -n, -d
    height = abs(d)
    # up vector in camera coords for pitch phi (down positive) is R_bc^T e_z = (0, -cos phi, -sin phi)
    pitch = math.atan2(-n[2], -n[1])
    return height, pitch


def _rect_img(ds, f):
    from .camera import rectifier
    img = np.array(Image.open(f).convert("RGB"))
    r = rectifier(ds)
    return r(img) if r is not None else img


def calibrate(ds, n_frames=240, device="cuda"):
    from .frontend import Frontend
    fe = Frontend(device, load_dino=False)
    idx = load_index(ds)
    rng = random.Random(0)
    tr = [i for i in range(len(idx["names"])) if idx["split"][i] == 0]
    fx, fy, cx, cy, hs, ps = [], [], [], [], [], []
    for i in rng.sample(tr, min(n_frames, len(tr))):
        L = idx["offsets"][i + 1] - idx["offsets"][i]
        f = DATA / ds / idx["names"][i] / f"{rng.randrange(L)}.jpg"
        img = torch.from_numpy(np.ascontiguousarray(_rect_img(ds, f))).permute(2, 0, 1)[None]
        out = fe.moge_raw(img)
        K = out["intrinsics"][0].float().cpu().numpy()
        fx.append(K[0, 0]); fy.append(K[1, 1]); cx.append(K[0, 2]); cy.append(K[1, 2])
    K = [float(np.median(fx)), float(np.median(fy)), float(np.median(cx)), float(np.median(cy))]
    K_moge = list(K)
    cam_p = CACHE / ds / "camera.json"
    cam_src = "moge"
    if cam_p.exists():                     # camera model from odometry self-calibration (trnwm.camera_calib)
        cam = json.load(open(cam_p))
        if cam["model"] == "fisheye_equidistant":
            K, cam_src = list(cam["rect_K_norm"]), "fisheye_rectified"
        else:
            fr = cam["pinhole_best"]["f_rel"]
            K, cam_src = [fr, fr * cam["W"] / cam["H"], 0.5, 0.5], "pinhole_odometry_fit"
    fov_x = math.degrees(2 * math.atan(0.5 / K[0]))
    for i in rng.sample(tr, min(n_frames, len(tr))):     # mount, with the fixed FOV
        L = idx["offsets"][i + 1] - idx["offsets"][i]
        f = DATA / ds / idx["names"][i] / f"{rng.randrange(L)}.jpg"
        img = torch.from_numpy(np.ascontiguousarray(_rect_img(ds, f))).permute(2, 0, 1)[None]
        out = fe.moge_raw(img, fov_x)
        r = ground_plane_mount(out["points"][0].float().cpu().numpy(), out["mask"][0].cpu().numpy())
        if r is not None:
            hs.append(r[0]); ps.append(r[1])
    calib = {"K_norm": K, "fov_x_deg": fov_x, "camera_source": cam_src, "K_norm_moge": K_moge, "height_m": float(np.median(hs)) if hs else 0.5,
             "pitch_rad": float(np.median(ps)) if ps else 0.0, "n_mount_fits": len(hs),
             "height_iqr": [float(np.percentile(hs, 25)), float(np.percentile(hs, 75))] if hs else None,
             "fx_iqr": [float(np.percentile(fx, 25)), float(np.percentile(fx, 75))]}
    json.dump(calib, open(CACHE / ds / "calib.json", "w"), indent=1)
    print(f"[calib] {ds}: {calib}")


def load_calib(ds):
    return json.load(open(CACHE / ds / "calib.json"))


# ---------------------------------------------------------------- frame selection
def select_rows(ds, train_stride):
    idx = load_index(ds)
    rows = []
    ev_trajs = set()
    evf = CACHE / ds / "nav_eval.json"
    if evf.exists():
        ev_trajs = {a for a, *_ in json.load(open(evf))}
    for i, n in enumerate(idx["names"]):
        L = int(idx["offsets"][i + 1] - idx["offsets"][i])
        if idx["split"][i] == 0:
            rows += [(i, t) for t in range(0, L, train_stride)]
        elif n in ev_trajs:
            rows += [(i, t) for t in range(L)]          # every frame of evaluation trajectories
    return np.array(rows, dtype=np.int64)


class _Frames(Dataset):
    def __init__(self, ds, names, rows):
        self.ds, self.names, self.rows = ds, names, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, k):
        from .camera import rectifier
        i, t = self.rows[k]
        img = np.array(Image.open(DATA / self.ds / self.names[i] / f"{t}.jpg").convert("RGB"))
        rect = rectifier(self.ds)
        if rect is not None:
            img = rect(img)
        return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1)


def fit_dataset_pca(datasets, per_ds=600, device="cuda"):
    from .frontend import Frontend, fit_pca
    fe = Frontend(device, load_moge=False)
    toks = []
    for ds in datasets:
        idx = load_index(ds)
        rows = select_rows(ds, 2)
        rows = rows[np.random.default_rng(0).choice(len(rows), min(per_ds, len(rows)), replace=False)]
        dl = DataLoader(_Frames(ds, idx["names"], rows), batch_size=64, num_workers=6)
        for x in dl:
            toks.append(fe.dino_tokens(x).cpu())
    mean, comp, ratio = fit_pca(toks, FEAT_DIM)
    np.savez(CACHE / "pca.npz", mean=mean, comp=comp, explained=ratio, datasets=np.array(datasets))
    print(f"[pca] {FEAT_DIM} dims explain {ratio:.3f} of DINOv2-S token variance ({sum(t.shape[0] for t in toks)} frames)")


def build_cache(ds, train_stride=2, batch=64, device="cuda"):
    from .frontend import Frontend
    fe = Frontend(device)
    p = np.load(CACHE / "pca.npz")
    fe.set_pca(p["mean"], p["comp"])
    calib = load_calib(ds)
    idx = load_index(ds)
    rows = select_rows(ds, train_stride)
    N = len(rows)
    out = CACHE / ds
    np.savez(out / "rows.npz", rows=rows)
    feats = np.lib.format.open_memmap(out / "feats.npy", mode="w+", dtype=np.float16, shape=(N, FEAT_DIM, GRID_H, GRID_W))
    depth = np.lib.format.open_memmap(out / "depth.npy", mode="w+", dtype=np.float16, shape=(N, DEPTH_H, DEPTH_W))
    from .camera import static_mask
    static48 = static_mask(ds, (DEPTH_H, DEPTH_W))
    dl = DataLoader(_Frames(ds, idx["names"], rows), batch_size=batch, num_workers=8, pin_memory=True)
    t0, k = time.time(), 0
    for x in dl:
        b = x.shape[0]
        feats[k:k + b] = fe.project(fe.dino_tokens(x)).cpu().numpy()
        dg = fe.depth_grid(x, calib["fov_x_deg"]).cpu().numpy()
        dg[:, static48] = 0                      # static ego-pixels (vehicle hood) are never lifted
        depth[k:k + b] = dg
        k += b
        if (k // batch) % 50 == 0:
            el = time.time() - t0
            print(f"[cache] {ds} {k}/{N} frames, {k / el:.0f} fps, eta {(N - k) / max(k / el, 1e-6) / 60:.1f} min", flush=True)
    feats.flush(); depth.flush()
    print(f"[cache] {ds} done: {N} frames in {(time.time() - t0) / 60:.1f} min")


def fit_fov(ds, n_pairs=400, device="cuda"):
    """Self-calibrate the horizontal field of view from training odometry.

    Rotation transport does not depend on depth scale, so on yaw-dominant training pairs the correct FOV is the
    one for which transported features beat 'copy the source cell' by the largest margin. (Found necessary on
    2026-12-10: MoGe's FOV estimate for SCAND was 45 deg, but transport only beats copy at ~75 deg.)
    """
    import torch.nn.functional as F
    from .data import DSCache, train_pairs
    from . import geometry as G
    c = DSCache(ds, in_ram=False)
    P = train_pairs(c, offsets=(2, 4, 8))
    # moderate turns with limited translation: large spins (>35 deg) are often odometry-yaw noise and have little overlap
    t = np.hypot(P[:, 2], P[:, 3])
    yaw = np.abs(P[:, 4])
    sel = (yaw > np.radians(10)) & (yaw < np.radians(35)) & (t < 1.0)
    if sel.sum() < 100:
        sel = (yaw > np.radians(10)) & (yaw < np.radians(35)) & (t < 2.0)
    P = P[sel]
    P = P[np.random.default_rng(0).choice(len(P), min(n_pairs, len(P)), replace=False)]
    rs, rt = P[:, 0].astype(int), P[:, 1].astype(int)
    load = lambda arr, r: torch.from_numpy(np.stack([np.asarray(arr[i], dtype=np.float32) for i in r])).to(device)
    fs, ft = load(c.feats, rs), load(c.feats, rt)
    dsrc = load(c.depth, rs) * c.depth_scale
    dxi = torch.tensor(P[:, 2:5], dtype=torch.float32, device=device)
    B = len(P)
    h = torch.full((B,), c.h * c.depth_scale, device=device); p = torch.full((B,), c.pitch, device=device)
    K0 = c.calib["K_norm"]; aspect = K0[1] / K0[0]
    best, rows = None, []
    for fov in range(30, 125, 5):
        fx = 0.5 / math.tan(math.radians(fov) / 2)
        K = torch.tensor([fx, fx * aspect, 0.5, 0.5], device=device)[None].expand(B, -1)
        Ft, M, _ = G.transport(fs, dsrc, K, h, p, dxi, K, h, p, (GRID_H, GRID_W))
        cov = M > 0.5
        if cov.sum() < 100:
            continue
        gain = ((1 - F.cosine_similarity(Ft, ft, dim=1)) - (1 - F.cosine_similarity(fs, ft, dim=1)))[cov].mean().item()
        rows.append((fov, gain))
        if best is None or gain < best[1]:
            best = (fov, gain)
    cal = load_calib(ds)
    fx = 0.5 / math.tan(math.radians(best[0]) / 2)
    cal.update({"K_norm_moge": cal.get("K_norm_moge", cal["K_norm"]), "fov_x_deg_moge": cal.get("fov_x_deg_moge", cal["fov_x_deg"]),
                "K_norm": [fx, fx * aspect, 0.5, 0.5], "fov_x_deg": float(best[0]), "fov_selfcal": rows,
                "fov_selfcal_pairs": int(B), "fov_selfcal_mean_abs_yaw_deg": float(np.degrees(np.abs(P[:, 4])).mean())})
    json.dump(cal, open(CACHE / ds / "calib.json", "w"), indent=1)
    print(f"[fov] {ds}: MoGe {cal['fov_x_deg_moge']:.0f} deg -> self-calibrated {best[0]} deg "
          f"(transport-minus-copy {best[1]:+.3f}; {B} pairs, mean |yaw| {cal['fov_selfcal_mean_abs_yaw_deg']:.0f} deg)")


def fit_depth_scale(ds, n_pairs=3000, min_inl=12, device="cuda"):
    """Per-dataset metric-depth scale from TRAINING odometry.

    Scaling both point clouds by s scales the Expert-1 translation by s exactly (rotation unchanged), so
    s = median(||t_odometry|| / ||t_expert1||) over confident training pairs. Camera height is rescaled with it.
    """
    from .data import DSCache
    from .goal import expert1
    c = DSCache(ds, in_ram=False)
    c.depth_scale = 1.0
    rng = np.random.default_rng(0)
    cand = []
    for i in np.where(c.idx["split"] == 0)[0]:
        L = c.traj_len(i)
        for t in range(0, L - 8, 2):
            if c.row(i, t) >= 0 and c.row(i, t + 8) >= 0:
                g = c.rel_pose(i, t, t + 8)
                if np.linalg.norm(g[:2]) > 0.5:
                    cand.append((c.row(i, t), c.row(i, t + 8), *g))
    cand = np.array(cand)
    cand = cand[rng.choice(len(cand), min(n_pairs, len(cand)), replace=False)]
    ratios, yaw_err = [], []
    for s in range(0, len(cand), 128):
        b = cand[s:s + 128]
        B = len(b)
        f = lambda rows, k: torch.stack([c.frame(int(r))[k] for r in rows]).to(device)
        cal = (c.K[None].expand(B, -1).to(device), torch.full((B,), c.h, device=device), torch.full((B,), c.pitch, device=device))
        e = expert1(f(b[:, 0], 0), f(b[:, 0], 1), cal, f(b[:, 1], 0), f(b[:, 1], 1), cal)
        good = (e["n_inl"] >= min_inl).cpu().numpy()
        te = e["xi"][:, :2].norm(dim=-1).cpu().numpy()
        tg = np.linalg.norm(b[:, 2:4], axis=1)
        ok = good & (te > 0.05)
        ratios += list(tg[ok] / te[ok])
        dy = e["xi"][:, 2].cpu().numpy() - b[:, 4]
        yaw_err += list(np.degrees(np.abs(np.arctan2(np.sin(dy), np.cos(dy))))[good])
    scale = float(np.median(ratios))
    cal_d = load_calib(ds)
    cal_d.update({"depth_scale": scale, "depth_scale_iqr": [float(np.percentile(ratios, 25)), float(np.percentile(ratios, 75))],
                  "depth_scale_n": len(ratios), "expert1_train_yaw_err_deg_median": float(np.median(yaw_err)),
                  "height_m_scaled": cal_d["height_m"] * scale})
    json.dump(cal_d, open(CACHE / ds / "calib.json", "w"), indent=1)
    print(f"[scale] {ds}: depth scale {scale:.3f} (IQR {cal_d['depth_scale_iqr'][0]:.2f}-{cal_d['depth_scale_iqr'][1]:.2f}, n={len(ratios)}), "
          f"camera height -> {cal_d['height_m_scaled']:.2f} m, Expert-1 yaw err median {np.median(yaw_err):.1f} deg")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["index", "calib", "pca", "cache", "scale", "fov"])
    ap.add_argument("--ds", nargs="+", required=True)
    ap.add_argument("--train-stride", type=int, default=2)
    a = ap.parse_args()
    if a.step == "pca":
        fit_dataset_pca(a.ds)
    else:
        for ds in a.ds:
            {"index": build_index, "calib": calibrate, "cache": lambda d: build_cache(d, a.train_stride),
             "scale": fit_depth_scale, "fov": fit_fov}[a.step](ds)
