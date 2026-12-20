"""Stage A2 diagnostics D1-D5 (proposal/solutions_v4.md §5, frozen 2026-12-11). Validation/training data only.

  d1d4 : D1 per-frame depth scale from the ground plane (M3); D4 Expert 1 with per-frame ground-rescaled depth (M3)
  d2d5 : D2 decision rule (M1 vs M2) + NC-D2; D5 speed-knowledge bound (M5)
  d3   : D3 ground-plane flow speedometer (M3) + NC-D3 (CPU)
python -m trnwm.diag_v4 d1d4|d2d5|d3
"""
import json
import math
import multiprocessing as mp
import os
import sys

import numpy as np
import torch

from . import geometry as G
from .config import CACHE, DATA, RUNS, TRAIN_DATASETS
from .data import DSCache

OUT = RUNS / "v4" / "diag"
N_VAL = int(os.environ.get("TRNWM_NVAL", 400))


def boot(x, n=5000, stat=np.mean):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return [float("nan")] * 3
    rng = np.random.default_rng(0)
    m = np.array([stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n)])
    return [float(stat(x)), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


# ----------------------------------------------------------------------------- D1 / D4
def fit_plane(points, valid, h, iters=(0.30, 0.15, 0.08), min_pts=50):
    """Trimmed LS plane z = a x + b y + c on points near the calibrated ground; band widened to max(0.5, 0.35 h) so a
    per-frame scale error of up to ~35% still finds the ground. Returns theta (B,3), ok (B,)."""
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    band = max(0.5, 0.35 * h)
    cand = valid & (x > 0.5) & (x < 8.0) & (y.abs() < 4.0) & (z.abs() < band)
    A = torch.stack([x, y, torch.ones_like(x)], -1); w = cand.float()
    eye = 1e-3 * torch.eye(3, device=points.device)
    for thr in iters:
        th = torch.linalg.solve(torch.einsum("bn,bni,bnj->bij", w, A, A) + eye, torch.einsum("bn,bni,bn->bi", w, A, z))
        r = z - (A @ th[..., None])[..., 0]
        w = (cand & (r.abs() < thr * max(1.0, h))).float()
    t15 = math.tan(math.radians(15))
    ok = (w.sum(1) >= min_pts) & (th[:, 0].abs() < t15) & (th[:, 1].abs() < t15)
    return th, ok


@torch.no_grad()
def frame_scales(c, rows, dev="cuda"):
    """Per-frame depth scale k = 1 - c/h (k=1: frame's depth consistent with the calibrated camera height)."""
    h = c.h * c.depth_scale
    ks, oks = [], []
    for s in range(0, len(rows), 128):
        r = rows[s:s + 128]; B = len(r)
        d = torch.stack([c.frame(int(x))[1] for x in r]).to(dev)
        pts, val = G.lift(d, c.K[None].expand(B, -1).to(dev), torch.full((B,), h, device=dev), torch.full((B,), c.pitch, device=dev))
        th, ok = fit_plane(pts.reshape(B, -1, 3), val.reshape(B, -1), h)
        ks.append((1 - th[:, 2] / h).cpu().numpy()); oks.append(ok.cpu().numpy())
    return np.concatenate(ks), np.concatenate(oks)


def d1(ds):
    from .valset import val_indices
    c = DSCache(ds, in_ram=False)
    z, _, va = val_indices(ds, N_VAL)
    rc, rg = z["rows"][va, 0], z["rows"][va, 1]
    kc, okc = frame_scales(c, rc); kg, okg = frame_scales(c, rg)
    k = np.concatenate([kc[okc], kg[okg]])
    both = okc & okg
    res = {"n_frames": int(len(rc) * 2), "fit_ok_rate": float(np.concatenate([okc, okg]).mean()),
           "median_k": float(np.median(k)), "robust_spread": float(1.4826 * np.median(np.abs(k - np.median(k)))),
           "median_abs_k_cur_minus_k_goal": float(np.median(np.abs(kc[both] - kg[both]))),
           "spread_ci": boot(k, stat=lambda x: 1.4826 * np.median(np.abs(x - np.median(x))), n=1000)}
    print(f"[D1] {ds}: ground fit ok {res['fit_ok_rate']:.2f} | per-frame depth scale k: median {res['median_k']:.3f}, robust spread "
          f"{res['robust_spread']:.3f} [{res['spread_ci'][1]:.3f},{res['spread_ci'][2]:.3f}] | median |k_cur - k_goal| (8 steps apart) "
          f"{res['median_abs_k_cur_minus_k_goal']:.3f}", flush=True)
    return res, {int(r): (float(kk), bool(o)) for r, kk, o in zip(rc, kc, okc)}


def d4(ds, kmap, procs=12):
    from .goal_table import _init, _work
    from .valset import val_indices
    c = DSCache(ds, in_ram=False)
    z, rows_all, va = val_indices(ds, N_VAL)
    keep, args = [], []
    for j in va:
        rc, rg = z["rows"][j]
        k, ok = kmap.get(int(rc), (1.0, False))
        if not ok or not (0.3 < k < 3.0):
            continue
        i, t = rows_all[rc]; _, tg = rows_all[rg]
        args.append((int(i), int(t), int(tg), np.asarray(c.depth[rc], np.float32) / k)); keep.append(j)
    # spawn, not fork: this process has already initialised CUDA (D1)
    with mp.get_context("spawn").Pool(procs, initializer=_init, initargs=(ds, list(c.idx["names"]), c.calib["K_norm"], c.h, c.pitch)) as p:
        new = np.array(p.map(_work, args, chunksize=8), dtype=np.float64)
    keep = np.array(keep)
    old = z["est"][keep]; gt = z["goals"][keep]; s = c.depth_scale
    u = np.stack([np.cos(gt[:, 2]), np.sin(gt[:, 2])], 1)
    along = lambda e: ((e[:, 1:3] * s - gt[:, :2]) * u).sum(1)
    a_old, a_new = np.abs(along(old)), np.abs(along(new))
    both = (old[:, 0] > 0) & (new[:, 0] > 0)
    diff = a_new[both] - a_old[both]
    res = {"n": int(len(keep)), "ok_old": float((old[:, 0] > 0).mean()), "ok_new": float((new[:, 0] > 0).mean()), "n_both": int(both.sum()),
           "median_abs_along_old": float(np.median(a_old[both])) if both.any() else None,
           "median_abs_along_new": float(np.median(a_new[both])) if both.any() else None,
           "mean_diff_abs_along_new_minus_old": boot(diff), "median_diff": boot(diff, stat=np.median, n=2000)}
    print(f"[D4] {ds}: Expert-1 ok {res['ok_old']:.2f} -> {res['ok_new']:.2f} (rescaled) | on {res['n_both']} pairs both ok: median |along| "
          f"{res['median_abs_along_old']:.3f} -> {res['median_abs_along_new']:.3f} m; mean diff {res['mean_diff_abs_along_new_minus_old'][0]:+.3f} "
          f"[{res['mean_diff_abs_along_new_minus_old'][1]:+.3f},{res['mean_diff_abs_along_new_minus_old'][2]:+.3f}]", flush=True)
    return res


# ----------------------------------------------------------------------------- D2 / D5
def _along_cross(end, gt_path):
    t = gt_path[:, -1] - gt_path[:, -2]; t = t / t.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    d = end - gt_path[:, -1]
    return (d * t).sum(-1), d[:, 0] * (-t[:, 1]) + d[:, 1] * t[:, 0]


def _plen(xy):
    p = torch.cat([torch.zeros_like(xy[..., :1, :]), xy], -2)
    return (p[..., 1:, :] - p[..., :-1, :]).norm(dim=-1).sum(-1)


@torch.no_grad()
def d2(ds, tag, residual, prior, cfg, speed_key, dev="cuda"):
    from .planner import plan
    from .speed_table import load_speed
    from .valset import build_ctx, val_indices
    c = DSCache(ds, in_ram=False)
    z, _, va = val_indices(ds, N_VAL)
    vh, vs, vok = load_speed(ds, "train", c.calib, key=speed_key)
    acc = {k: {"along": [], "cross": [], "ate": [], "len_err": []} for k in ("a_argmax", "b_top_component", "c_mixture_mean", "d_mbr_nearest_mean", "nc_mbr_other_item")}
    for s in range(0, len(va), 50):
        idx = va[s:s + 50]
        ctx, gt = build_ctx(c, z, idx, dev, speed=(vh[idx], vs[idx], vok[idx]), prior_goal_dim=prior.goal_dim)
        ctx["gen"] = torch.Generator(device=dev).manual_seed(0)
        o = plan(ctx, cfg, prior=prior, residual=residual)
        logits, mu, _ = prior(*ctx["prior_in"])
        B = len(idx); ar = torch.arange(B, device=dev)
        mix = (logits.softmax(1)[..., None, None] * mu).sum(1)
        cand = o["cand_xy"]
        nearest = lambda m: cand[ar, ((cand - m[:, None]) ** 2).sum(-1).mean(-1).argmin(1)]
        paths = {"a_argmax": o["xy"], "b_top_component": mu[ar, logits.argmax(1)], "c_mixture_mean": mix,
                 "d_mbr_nearest_mean": nearest(mix), "nc_mbr_other_item": nearest(mix.roll(1, 0))}
        gp = gt["path"]
        for k, p in paths.items():
            a, cr = _along_cross(p[:, -1], gp)
            acc[k]["along"].append(a.cpu().numpy()); acc[k]["cross"].append(cr.cpu().numpy())
            acc[k]["ate"].append((p - gp).norm(dim=-1).pow(2).mean(-1).sqrt().cpu().numpy())
            acc[k]["len_err"].append((_plen(p) - _plen(gp)).cpu().numpy())
    A = {k: {m: np.concatenate(v) for m, v in d.items()} for k, d in acc.items()}
    gl = None
    res = {}
    for k, d in A.items():
        res[k] = {"along_bias": boot(d["along"]), "along_rms": float(np.sqrt((d["along"] ** 2).mean())), "cross_rms": float(np.sqrt((d["cross"] ** 2).mean())),
                  "length_bias": boot(d["len_err"]), "ate": boot(d["ate"]), "ate_minus_argmax": boot(d["ate"] - A["a_argmax"]["ate"])}
    print(f"[D2 {tag}] {ds}: " + " | ".join(f"{k}: along bias {v['along_bias'][0]:+.3f}, ATE {v['ate'][0]:.3f} ({v['ate_minus_argmax'][0]:+.3f})" for k, v in res.items()), flush=True)
    return res


def _odometry_speed_tables(c, z, rows_all):
    from .speed_table import _odometry_past_speed
    past = _odometry_past_speed(c, z, rows_all)
    hor = (rows_all[z["rows"][:, 1], 1] - rows_all[z["rows"][:, 0], 1]).astype(float)
    P = np.concatenate([np.zeros((len(z["paths"]), 1, 2)), z["paths"]], 1)
    fut = np.linalg.norm(np.diff(P, axis=1), axis=-1).sum(1) / hor
    n = len(hor); perm = np.random.default_rng(0).permutation(n)
    tr = np.zeros(n, bool); tr[perm[: int(0.9 * n)]] = True
    m = tr & np.isfinite(past)
    A = np.stack([past[m], np.ones(m.sum())], 1); w, *_ = np.linalg.lstsq(A, fut[m], rcond=None)
    sig = float((fut[m] - A @ w).std())
    return past, fut, w, sig


@torch.no_grad()
def d5(ds, residual, prior, cfg, dev="cuda"):
    from .planner import plan
    from .speed_table import load_speed
    from .valset import build_ctx, val_indices
    c = DSCache(ds, in_ram=False)
    z, rows_all, va = val_indices(ds, N_VAL)
    spd = c.calib["speed_prior"]
    past, fut, w, sig = _odometry_speed_tables(c, z, rows_all)
    n = len(z["rows"])
    vis = load_speed(ds, "train", c.calib)
    srcs = {"dataset_prior": (np.full(n, spd["v_mean"]), np.full(n, spd["v_std"]), np.zeros(n, bool)),
            "visual_v4": vis,
            "oracle_odometry_past_speed": (np.where(np.isfinite(past), w[0] * np.nan_to_num(past) + w[1], spd["v_mean"]),
                                           np.where(np.isfinite(past), sig, spd["v_std"]), np.isfinite(past)),
            "oracle_future_speed": (fut, np.full(n, 0.01), np.ones(n, bool))}
    res = {"odometry_regression": {"a": float(w[0]), "b": float(w[1]), "sigma": sig}}
    for name, (vh, vs, vok) in srcs.items():
        al, ate = [], []
        for s in range(0, len(va), 50):
            idx = va[s:s + 50]
            ctx, gt = build_ctx(c, z, idx, dev, speed=(vh[idx], vs[idx], vok[idx]), prior_goal_dim=prior.goal_dim)
            ctx["gen"] = torch.Generator(device=dev).manual_seed(0)
            o = plan(ctx, cfg, prior=prior, residual=residual)
            a, _ = _along_cross(o["xy"][:, -1], gt["path"])
            al.append(a.cpu().numpy()); ate.append((o["xy"] - gt["path"]).norm(dim=-1).pow(2).mean(-1).sqrt().cpu().numpy())
        al, ate = np.concatenate(al), np.concatenate(ate)
        res[name] = {"ate": boot(ate), "along_bias": boot(al), "along_rms": float(np.sqrt((al ** 2).mean()))}
        print(f"[D5] {ds} speed={name:28s} ATE {res[name]['ate'][0]:.3f} | along bias {res[name]['along_bias'][0]:+.3f}, along RMS {res[name]['along_rms']:.3f}", flush=True)
    return res


# ----------------------------------------------------------------------------- D3 (CPU)
_W = {}


def _d3_init(ds, names, K, h, pitch):
    import cv2
    from .camera import rectifier, static_mask
    cv2.setNumThreads(1)
    _W.update(ds=ds, names=names, K=np.asarray(K, float), h=float(h), pitch=float(pitch), rect=rectifier(ds), static=static_mask(ds, (48, 64)),
              sift=cv2.SIFT_create(nfeatures=1500), masks={})


def _ground(u, v, W, H):
    K, h, p = _W["K"], _W["h"], _W["pitch"]
    x = ((u + 0.5) / W - K[2]) / K[0]; y = ((v + 0.5) / H - K[3]) / K[1]
    ray = np.stack([x, y, np.ones_like(x)], -1)
    R0 = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])
    cp, sp = math.cos(p), math.sin(p)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    d = ray @ (Ry @ R0).T
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(d[..., 2] < -1e-3, -h / d[..., 2], np.nan)
    return s[..., None] * d[..., :2]


def _load(i, t, Wd=320):
    import cv2
    from PIL import Image
    im = np.array(Image.open(DATA / _W["ds"] / _W["names"][i] / f"{t}.jpg").convert("L"))
    if _W["rect"] is not None:
        im = _W["rect"](im)
    H = int(round(Wd * im.shape[0] / im.shape[1]))
    return cv2.resize(im, (Wd, H), interpolation=cv2.INTER_AREA)


def _kabsch_speed(P0, P1, min_n):
    """P0 = R P1 + T (robot moved by T from frame a to frame b), trimmed; returns |T| or nan."""
    if len(P0) < min_n:
        return np.nan
    sel = np.ones(len(P0), bool)
    for _ in range(4):
        m0, m1 = P0[sel].mean(0), P1[sel].mean(0)
        U, _, Vt = np.linalg.svd((P1[sel] - m1).T @ (P0[sel] - m0))
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1] *= -1; R = Vt.T @ U.T
        T = m0 - R @ m1
        r = np.linalg.norm(P0 - (P1 @ R.T + T), axis=1)
        sel = r < max(2.5 * np.median(r), 0.05)
    return float(np.linalg.norm(T)) if sel.sum() >= min_n else np.nan


def _ground_mask(H, W):
    key = (H, W)
    if key not in _W["masks"]:
        vv, uu = np.mgrid[0:H, 0:W]
        g = _ground(uu.astype(float), vv.astype(float), W, H)
        st = _W["static"]
        sm = st[(vv * st.shape[0] // H).clip(0, st.shape[0] - 1), (uu * st.shape[1] // W).clip(0, st.shape[1] - 1)]
        ok = (~sm) & np.isfinite(g[..., 0]) & (g[..., 0] > 1.0) & (g[..., 0] < 5.0) & (np.abs(g[..., 1]) < 3.0)
        _W["masks"][key] = (ok.astype(np.uint8) * 255)
    return _W["masks"][key]


def _pair_speed_sift(a, b):
    """Deviation (2026-12-11): keypoint matches (SIFT, ratio 0.8) restricted to the ground region, same ground geometry
    and trimmed Kabsch as the dense-flow variant; added because dense flow underestimated ground motion in the smoke test."""
    import cv2
    H, W = a.shape
    m = _ground_mask(H, W)
    ka, da = _W["sift"].detectAndCompute(a, m); kb, db = _W["sift"].detectAndCompute(b, m)
    if da is None or db is None or len(ka) < 10 or len(kb) < 10:
        return np.nan
    good = [x[0] for x in cv2.BFMatcher().knnMatch(da, db, k=2) if len(x) == 2 and x[0].distance < 0.85 * x[1].distance]
    if len(good) < 15:
        return np.nan
    pa = np.array([ka[g.queryIdx].pt for g in good]); pb = np.array([kb[g.trainIdx].pt for g in good])
    g0 = _ground(pa[:, 0] - 0.5, pa[:, 1] - 0.5, W, H); g1 = _ground(pb[:, 0] - 0.5, pb[:, 1] - 0.5, W, H)
    ok = np.isfinite(g0[:, 0]) & np.isfinite(g1[:, 0]) & (g1[:, 0] > 0.3) & (g1[:, 0] < 7.0)
    return _kabsch_speed(g0[ok], g1[ok], 15)


def _pair_speed(a, b):
    import cv2
    H, W = a.shape
    if "dis" not in _W:                          # deviation: DIS flow (large-displacement capable) instead of Farneback
        _W["dis"] = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = _W["dis"].calc(a, b, None)
    vv, uu = np.mgrid[2:H:4, 2:W:4]
    st = _W["static"]
    sm = st[(vv * st.shape[0] // H).clip(0, st.shape[0] - 1), (uu * st.shape[1] // W).clip(0, st.shape[1] - 1)]
    g0 = _ground(uu.astype(float), vv.astype(float), W, H)
    keep = (~sm) & np.isfinite(g0[..., 0]) & (g0[..., 0] > 1.0) & (g0[..., 0] < 5.0) & (np.abs(g0[..., 1]) < 3.0)
    f = flow[vv, uu]
    u1, v1 = uu + f[..., 0], vv + f[..., 1]
    g1 = _ground(u1, v1, W, H)
    keep &= (u1 >= 0) & (u1 < W) & (v1 >= 0) & (v1 < H) & np.isfinite(g1[..., 0]) & (g1[..., 0] > 0.3) & (g1[..., 0] < 7.0)
    return _kabsch_speed(g0[keep], g1[keep], 150)


def _d3_work(a):
    i, t, mode, L = a
    try:
        if mode == "real":
            ims = [_load(i, s) for s in range(t - 3, t + 1)]
            pairs = [(ims[j], ims[j + 1]) for j in range(3)]
        else:                                    # NC-D3: second frame replaced by a far frame of the same trajectory
            far = t + 20 if t + 20 < L else max(t - 23, 0)
            fim = _load(i, far)
            pairs = [(_load(i, s), fim) for s in range(t - 3, t)]
        out = []
        for fn in (_pair_speed, _pair_speed_sift):
            sp = [x for x in (fn(p, q) for p, q in pairs) if np.isfinite(x)]
            out.append(float(np.mean(sp)) if sp else np.nan)
        return out
    except Exception:
        return [np.nan, np.nan]


def d3(ds, n=int(os.environ.get("TRNWM_ND3", 600)), procs=12):
    from .speed_table import _odometry_past_speed, visual_speed
    c = DSCache(ds, in_ram=False)
    z = np.load(CACHE / ds / "e1_train.npz"); rows_all = np.load(CACHE / ds / "rows.npz")["rows"]
    nrow = len(z["rows"]); perm = np.random.default_rng(0).permutation(nrow)
    tr = perm[: int(0.9 * nrow)]
    cand = [j for j in tr if rows_all[z["rows"][j, 0]][1] >= 3]
    sel = np.array(cand)[np.random.default_rng(1).choice(len(cand), min(n, len(cand)), replace=False)]
    past = _odometry_past_speed(c, z, rows_all)[sel]
    vis, vok = visual_speed(np.load(CACHE / ds / "speed_train.npz")["est"][sel], c.depth_scale)
    # Deviation (2026-12-11): the v2 mount pitch is off by a few degrees (per-frame ground planes rise with distance by a
    # median 2-5 deg). Correct it per dataset by the median fitted slope on these training frames (scale-free: a plane's
    # orientation does not depend on depth scale), and restrict the ground region to 1-5 m.
    h = c.h * c.depth_scale
    rows_c = z["rows"][sel, 0]
    with torch.no_grad():
        dd = torch.stack([c.frame(int(r))[1] for r in rows_c]).cuda(); B = len(rows_c)
        pts, val = G.lift(dd, c.K[None].expand(B, -1).cuda(), torch.full((B,), h, device="cuda"), torch.full((B,), c.pitch, device="cuda"))
        th, okp = fit_plane(pts.reshape(B, -1, 3), val.reshape(B, -1), h)
    slope = float(np.median(th[okp, 0].cpu().numpy()))
    pitch_corr = c.pitch + math.atan(slope)
    del dd, pts, val
    jobs = []
    for mode in ("real", "shuffled"):
        for j in sel:
            i, t = rows_all[z["rows"][j, 0]]
            jobs.append((int(i), int(t), mode, c.traj_len(int(i))))
    with mp.get_context("spawn").Pool(procs, initializer=_d3_init, initargs=(ds, list(c.idx["names"]), c.calib["K_norm"], h, pitch_corr)) as p:
        out = np.array(p.map(_d3_work, jobs, chunksize=4), dtype=float)          # (2n, 2): [dense flow, ground SIFT]
    flow, shuf = out[: len(sel), 0], out[len(sel):, 0]
    kp, kps = out[: len(sel), 1], out[len(sel):, 1]

    def corr_ci(x, y):
        m = np.isfinite(x) & np.isfinite(y)
        x, y = x[m], y[m]
        if len(x) < 10:
            return [float("nan")] * 3 + [int(len(x))]
        rng = np.random.default_rng(0); bs = []
        for _ in range(2000):
            k = rng.integers(0, len(x), len(x)); bs.append(np.corrcoef(x[k], y[k])[0, 1])
        return [float(np.corrcoef(x, y)[0, 1]), float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5)), int(len(x))]

    res = {"n_rows": int(len(sel)), "pitch_calibrated_deg": math.degrees(c.pitch), "pitch_corrected_deg": math.degrees(pitch_corr),
           "flow_valid_rate": float(np.isfinite(flow).mean()),
           "corr_flow_vs_odometry": corr_ci(flow, past), "corr_pnp_vs_odometry_same_rows": corr_ci(np.where(vok, vis, np.nan), past),
           "nc_corr_shuffled_flow_vs_odometry": corr_ci(shuf, past),
           "flow_over_odometry_median_ratio": float(np.nanmedian(flow / np.maximum(past, 1e-3))),
           "sift_valid_rate": float(np.isfinite(kp).mean()), "corr_sift_vs_odometry": corr_ci(kp, past),
           "nc_corr_shuffled_sift_vs_odometry": corr_ci(kps, past), "sift_over_odometry_median_ratio": float(np.nanmedian(kp / np.maximum(past, 1e-3)))}
    print(f"[D3] {ds}: ground-flow speed valid {res['flow_valid_rate']:.2f}, corr with odometry {res['corr_flow_vs_odometry'][0]:.2f} "
          f"[{res['corr_flow_vs_odometry'][1]:.2f},{res['corr_flow_vs_odometry'][2]:.2f}] (n={res['corr_flow_vs_odometry'][3]}) | "
          f"PnP same rows {res['corr_pnp_vs_odometry_same_rows'][0]:.2f} | NC shuffled {res['nc_corr_shuffled_flow_vs_odometry'][0]:.2f} | "
          f"median flow/odometry ratio {res['flow_over_odometry_median_ratio']:.2f} || ground-SIFT valid {res['sift_valid_rate']:.2f}, corr "
          f"{res['corr_sift_vs_odometry'][0]:.2f} [{res['corr_sift_vs_odometry'][1]:.2f},{res['corr_sift_vs_odometry'][2]:.2f}], NC {res['nc_corr_shuffled_sift_vs_odometry'][0]:.2f}, "
          f"ratio {res['sift_over_odometry_median_ratio']:.2f}", flush=True)
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    what = sys.argv[1]
    if what == "d1d4":
        r1, r4 = {}, {}
        for ds in TRAIN_DATASETS:
            r1[ds], kmap = d1(ds)
            r4[ds] = d4(ds, kmap)
        json.dump(r1, open(OUT / "d1.json", "w"), indent=1); json.dump(r4, open(OUT / "d4.json", "w"), indent=1)
    elif what == "d2d5":
        from .eval_offline import load_models
        r2, r5 = {}, {}
        for tag in ("v3_speedprior", "v2prior"):
            t = json.load(open(RUNS / "v3" / f"tune_{'speedprior' if tag == 'v3_speedprior' else 'v2prior'}.json"))
            residual, prior = load_models(t["residual"], t["prior"], "cuda")
            for ds in TRAIN_DATASETS:
                r2.setdefault(tag, {})[ds] = d2(ds, tag, residual, prior, t["selected"]["cfg"], "vo_speed_v3")
            if tag == "v2prior":
                for ds in TRAIN_DATASETS:
                    r5[ds] = d5(ds, residual, prior, t["selected"]["cfg"])
        json.dump(r2, open(OUT / "d2.json", "w"), indent=1); json.dump(r5, open(OUT / "d5.json", "w"), indent=1)
    elif what == "d3":
        r3 = {ds: d3(ds) for ds in TRAIN_DATASETS}
        json.dump(r3, open(OUT / "d3.json", "w"), indent=1)


if __name__ == "__main__":
    main()
