"""Validation items for planner diagnostics: the held-out 10% of the hindsight training tables (training-split
trajectories, goal offset 8), exactly as in tune_planner and train_prior.Table. Never NWM test items."""
import numpy as np
import torch

from . import geometry as G
from .config import CACHE, GRID_H, GRID_W
from .goal import patch_points, speed_summary, summary_from_posterior
from .goal_table import e1_evidence, posterior


def val_indices(ds, n=200):
    z = np.load(CACHE / ds / "e1_train.npz")
    rows_all = np.load(CACHE / ds / "rows.npz")["rows"]
    hor = rows_all[z["rows"][:, 1], 1] - rows_all[z["rows"][:, 0], 1]
    perm = np.random.default_rng(0).permutation(len(hor))
    va = perm[int(0.9 * len(hor)):]
    return z, rows_all, va[hor[va] == 8][:n]


def build_ctx(c, z, idx, dev="cuda", speed_prior=True, seed=0, speed=None, prior_goal_dim=7, horizon=8):
    """Planner context for table rows idx (same construction as tune_planner). Also returns goal depth and GT.
    speed: optional (v_hat, v_sd, ok) arrays for these rows (v3 visual speed prior, trnwm.speed_table)."""
    est = z["est"][idx]
    em, es_, ok = e1_evidence(est, c.calib)
    vh, vs, vok = speed if speed is not None else (None, None, None)
    pm, ps, _ = posterior(est, c.calib, horizon, use_speed_prior=speed_prior, v_hat=vh, v_sd=vs)
    rc, rg = z["rows"][idx, 0], z["rows"][idx, 1]
    B = len(rc)
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
    fc = T(np.stack([c.frame(int(r))[0].numpy() for r in rc])); dc = T(np.stack([c.frame(int(r))[1].numpy() for r in rc]))
    fg = T(np.stack([c.frame(int(r))[0].numpy() for r in rg])); dg = T(np.stack([c.frame(int(r))[1].numpy() for r in rg]))
    cal = (c.K[None].expand(B, -1).to(dev), torch.full((B,), c.h * c.depth_scale, device=dev), torch.full((B,), c.pitch, device=dev))
    Xp, vp = patch_points(dc, *cal)
    dgrid = torch.where(vp, Xp[..., :2].norm(dim=-1), torch.zeros_like(vp, dtype=torch.float)).view(B, GRID_H, GRID_W)
    hgrid = torch.where(vp, Xp[..., 2], torch.zeros_like(vp, dtype=torch.float)).view(B, GRID_H, GRID_W)
    pts, pval = G.lift(dc, *cal)
    okt = torch.as_tensor(ok, device=dev)
    e1 = {"xi": T(pm), "std": T(ps), "ok": okt, "n_inl": T(est[:, 4]), "rms": T(est[:, 5])}
    gsum = summary_from_posterior(T(em), T(es_), okt, e1["n_inl"])
    spd = c.calib["speed_prior"]
    if prior_goal_dim == 10:
        Lh = T(horizon * vh) if vh is not None else torch.full((B,), horizon * spd["v_mean"], device=dev)
        Ls = T(horizon * vs) if vs is not None else torch.full((B,), horizon * spd["v_std"], device=dev)
        gsum = torch.cat([gsum, speed_summary(Lh, Ls, T(vok) if vok is not None else torch.zeros(B, device=dev))], -1)
    ctx = {"feat_c": fc, "depth_c": dc, "cal_c": cal, "feat_g": fg, "cal_g": cal, "e1": e1,
           "points": pts.reshape(B, -1, 3), "pvalid": pval.reshape(B, -1),
           "prior_in": (fc, fg, dgrid, hgrid, gsum),
           "fallback_L": torch.full((B,), horizon * spd["v_mean"], device=dev),
           "gen": torch.Generator(device=dev).manual_seed(seed)}
    if vh is not None:
        ctx["L_prior"] = T(horizon * vh); ctx["L_prior_sd"] = T(horizon * vs)
    gt = {"path": T(z["paths"][idx]), "goal": T(z["goals"][idx]), "depth_g": dg, "e1_ok": ok, "rows": (rc, rg)}
    return ctx, gt
