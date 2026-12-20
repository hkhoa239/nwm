"""Planner (proposal §5.5): lattice + prior proposals, exact geometric cost, prior-regularized selection (Prop. 8).

Candidates are metric arc-length paths of T=8 points (body frame). The selected path is time-parametrized
uniformly over the horizon (constant speed), which is how the 8 output waypoints are produced.
"""
import math
import torch
import torch.nn.functional as F

from . import geometry as G
from .goal import expert2_scores


def two_arc_paths(k1, k2, L, T=8, sub=8):
    """Paths with curvature k1 on the first half and k2 on the second. k1,k2,L: (...,). Returns xy (...,T,2), yaw_end (...)."""
    n = T * sub
    s = torch.linspace(0, 1, n + 1, device=L.device)                     # normalised arc length
    kap = torch.where(s[:-1] < 0.5, k1[..., None], k2[..., None])        # (...,n)
    ds = L[..., None] / n
    th = torch.cat([torch.zeros_like(kap[..., :1]), torch.cumsum(kap * ds, -1)], -1)  # heading at nodes
    thm = 0.5 * (th[..., 1:] + th[..., :-1])
    x = torch.cat([torch.zeros_like(kap[..., :1]), torch.cumsum(torch.cos(thm) * ds, -1)], -1)
    y = torch.cat([torch.zeros_like(kap[..., :1]), torch.cumsum(torch.sin(thm) * ds, -1)], -1)
    idx = torch.arange(sub, n + 1, sub, device=L.device)
    return torch.stack([x[..., idx], y[..., idx]], -1), th[..., -1]


def path_yaw_end(xy):
    d = xy[..., -1, :] - xy[..., -2, :]
    return torch.atan2(d[..., 1], d[..., 0])


def path_length(xy):
    """Polyline length from the origin through xy (...,T,2)."""
    pts = torch.cat([torch.zeros_like(xy[..., :1, :]), xy], -2)
    return (pts[..., 1:, :] - pts[..., :-1, :]).norm(dim=-1).sum(-1)


def arc_length_to(p):
    """Length of the constant-curvature arc from the origin (heading 0) through point p (...,2)."""
    c = p.norm(dim=-1).clamp(min=1e-3)
    kap = 2 * p[..., 1] / c ** 2
    ang = 2 * torch.asin((c * kap.abs() / 2).clamp(max=1.0))
    return torch.where(kap.abs() < 1e-3, c, ang / kap.abs().clamp(min=1e-6))


def lattice(L_hat, n_k=13, kmax=2.5, factors=(0.6, 0.75, 0.9, 1.0, 1.1, 1.25, 1.4)):
    """(B,) estimated path length -> candidate paths (B,N,8,2), yaw_end (B,N)."""
    B = L_hat.shape[0]
    ks = torch.linspace(-kmax, kmax, n_k, device=L_hat.device)
    fs = torch.tensor(factors, device=L_hat.device)
    k1, k2, f = torch.meshgrid(ks, ks, fs, indexing="ij")
    k1, k2, f = k1.reshape(-1), k2.reshape(-1), f.reshape(-1)
    L = L_hat[:, None] * f[None]
    xy, yaw = two_arc_paths(k1[None].expand(B, -1), k2[None].expand(B, -1), L)
    return xy, yaw


def fit_ground(points, valid, iters=(0.30, 0.15, 0.08), min_pts=50, max_tilt_deg=15.0):
    """Per-frame ground plane z = a*x + b*y + c by trimmed least squares on points near the calibrated ground
    (0.5-8 m ahead, |y| < 4 m, |z| < 0.5 m). Returns the plane height at every point (B,N); 0 where the fit fails
    (too few support points or implausible tilt), i.e. fall back to the global mount calibration."""
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    cand = valid & (x > 0.5) & (x < 8.0) & (y.abs() < 4.0) & (z.abs() < 0.5)
    A = torch.stack([x, y, torch.ones_like(x)], -1)
    w = cand.float()
    eye = 1e-3 * torch.eye(3, device=points.device)
    for thr in iters:
        AtA = torch.einsum("bn,bni,bnj->bij", w, A, A) + eye
        Atz = torch.einsum("bn,bni,bn->bi", w, A, z)
        th = torch.linalg.solve(AtA, Atz)
        r = z - (A @ th[..., None])[..., 0]
        w = (cand & (r.abs() < thr)).float()
    tmax = math.tan(math.radians(max_tilt_deg))
    good = (w.sum(1) >= min_pts) & (th[:, 0].abs() < tmax) & (th[:, 1].abs() < tmax)
    plane = (A @ th[..., None])[..., 0]
    return torch.where(good[:, None], plane, torch.zeros_like(plane))


def occupancy_grid(points, valid, res=0.1, xr=(-2.0, 12.0), yr=(-7.0, 7.0), zband=(0.2, 1.6), radius=0.3,
                   ground="global", band_slope=0.0):
    """BEV obstacle grid from lifted body-frame points (B,N,3), dilated by the robot radius.
    ground="global": heights relative to the calibrated mount plane (v1/v2 behaviour).
    ground="frame": heights relative to a per-frame fitted ground plane (fit_ground).
    band_slope: the lower obstacle threshold grows by band_slope * range (m per m), absorbing residual tilt."""
    B = points.shape[0]
    nx, ny = int((xr[1] - xr[0]) / res), int((yr[1] - yr[0]) / res)
    occ = torch.zeros(B, nx * ny + 1, device=points.device)
    ix = ((points[..., 0] - xr[0]) / res).long()
    iy = ((points[..., 1] - yr[0]) / res).long()
    z = points[..., 2] - (fit_ground(points, valid) if ground == "frame" else 0.0)
    lo = zband[0] + band_slope * points[..., :2].norm(dim=-1)
    ok = valid & (z > lo) & (z < zband[1]) & (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    cell = torch.where(ok, ix * ny + iy, torch.full_like(ix, nx * ny))
    occ.scatter_add_(1, cell, ok.float())
    occ = (occ[:, :-1].view(B, 1, nx, ny) >= 2).float()
    r = max(1, int(round(radius / res)))
    occ = F.max_pool2d(occ, 2 * r + 1, stride=1, padding=r)[:, 0]
    return occ, (xr, yr, res)


def collision_cost(occ, meta, xy):
    """Fraction of (densified) path points inside dilated obstacles, ignoring the first 0.3 m. xy (B,N,T,2)."""
    (xr, yr, res) = meta
    B, N, T, _ = xy.shape
    pts = torch.cat([torch.zeros_like(xy[:, :, :1]), xy], 2)
    dense = torch.lerp(pts[:, :, :-1, None], pts[:, :, 1:, None], torch.linspace(0, 1, 5, device=xy.device)[None, None, None, :, None]).reshape(B, N, -1, 2)
    nx, ny = occ.shape[1:]
    ix = ((dense[..., 0] - xr[0]) / res).long().clamp(0, nx - 1)
    iy = ((dense[..., 1] - yr[0]) / res).long().clamp(0, ny - 1)
    hit = occ.view(B, -1).gather(1, (ix * ny + iy).view(B, -1)).view(B, N, -1)
    far = dense.norm(dim=-1) > 0.3
    return (hit * far).sum(-1) / far.sum(-1).clamp(min=1)


def goal_samples(e1, S=32, gen=None):
    """Samples from a Gaussian approximation of the Expert-1 posterior, shared across candidates (CRN)."""
    xi = e1["xi"]
    B = xi.shape[0]
    if "std" in e1:                                   # calibrated fused posterior (goal_table.posterior)
        eps = torch.randn(B, S, 3, device=xi.device, generator=gen)
        return xi[:, None] + eps * e1["std"][:, None]
    rng_xy = xi[:, :2].norm(dim=-1)
    sig_xy = 0.05 + 0.03 * rng_xy + e1["rms"] / torch.sqrt(e1["n_inl"].clamp(min=1))
    sig_th = 0.05 + 0.5 * e1["rms"] / (rng_xy + 1.0) / torch.sqrt(e1["n_inl"].clamp(min=1))
    eps = torch.randn(B, S, 3, device=xi.device, generator=gen)
    return xi[:, None] + eps * torch.stack([sig_xy, sig_xy, sig_th], -1)[:, None]


def goal_cost(xy, yaw, gs, l_theta=0.5):
    """E_goal [ ||p_T - p_g|| + l_theta |yaw_T - yaw_g| ] with shared samples gs (B,S,3)."""
    dp = (xy[:, :, None, -1, :] - gs[:, None, :, :2]).norm(dim=-1)
    dth = G.wrap(yaw[:, :, None] - gs[:, None, :, 2]).abs()
    return (dp + l_theta * dth).mean(-1)


@torch.no_grad()
def plan(ctx, cfg, prior=None, residual=None, critic=None):
    """ctx: dict with feat_c, depth_c, cal_c, feat_g, cal_g, e1, points, pvalid, prior_in (optional), fallback_L.
    cfg: dict(beta, tau, lam_c, lam_2, use_prior, use_expert2, use_collision, n_prior).
    Returns dict with xy (B,8,2), yaw (B,), and the candidate set for oracle analysis."""
    e1 = ctx["e1"]
    B = e1["xi"].shape[0]
    dev = e1["xi"].device
    ok = e1["ok"]
    if cfg.get("gate_rel") is not None:          # v3: use Expert 1 only when its relative posterior spread is small
        rel = e1["std"][:, :2].norm(dim=-1) / e1["xi"][:, :2].norm(dim=-1).clamp(min=0.5)
        ok = ok & (rel < cfg["gate_rel"])
    L_fb = ctx["L_prior"] if (cfg.get("use_speed", True) and "L_prior" in ctx) else ctx["fallback_L"]
    L_hat = torch.where(ok, arc_length_to(e1["xi"][:, :2]), L_fb)
    xy, yaw = lattice(L_hat)
    logp = None
    if cfg.get("use_prior") and prior is not None:
        logits, mu, logsig = prior(*ctx["prior_in"])
        k = cfg.get("n_prior", 32)
        top = logits.topk(min(k, logits.shape[1]), dim=1).indices
        pxy = mu.gather(1, top[:, :, None, None].expand(-1, -1, mu.shape[2], 2))
        xy = torch.cat([xy, pxy], 1)
        yaw = torch.cat([yaw, path_yaw_end(pxy)], 1)
        logp = prior.log_prob(logits, mu, logsig, xy)
    gs = goal_samples(e1, gen=ctx.get("gen"))
    J = goal_cost(xy, yaw, gs, cfg.get("l_theta", 0.5))
    # if the goal estimate failed, the goal term is uninformative: rely on the prior (if any)
    # Without a prior, keep the fallback (speed-prior) goal term so the choice is still defined (G0).
    if logp is not None:
        # where the goal estimate failed (or was gated out): no goal term, or (v3) a soft path-length term around the
        # per-item speed prior, in units of its standard deviation
        Jf = torch.zeros_like(J)
        if cfg.get("len_w", 0.0) > 0 and "L_prior" in ctx:
            Lc = path_length(xy)
            Jf = cfg["len_w"] * (Lc - ctx["L_prior"][:, None]).abs() / ctx["L_prior_sd"][:, None].clamp(min=0.05)
        J = torch.where(ok[:, None], J, Jf)
        if not cfg.get("use_goal", True):          # ablation: drop the Expert-1 goal term entirely
            J = torch.where(ok[:, None], torch.zeros_like(J), J)
    if cfg.get("use_collision", True):
        occ, meta = occupancy_grid(ctx["points"], ctx["pvalid"], zband=(cfg.get("z0", 0.2), 1.6),
                                   ground=cfg.get("ground", "global"), band_slope=cfg.get("band_slope", 0.0))
        cc = collision_cost(occ, meta, xy)
        J = J + cfg.get("lam_c", 2.0) * cc
        J = torch.where(cc > cfg.get("hard_coll", 0.5), torch.full_like(J, 1e6), J)   # hard constraint (Prop. 8b)
    obj = -J / cfg.get("tau", 0.1)
    if logp is not None:
        obj = obj + cfg.get("beta", 0.0) * logp
    parts = {"J": J, "logp": logp, "obj_pre": obj}
    if cfg.get("use_expert2", False):
        # rendered likelihood only for the top-k candidates (proposal §5.5: k <= 64 renders)
        k = min(cfg.get("k2", 64), obj.shape[1])
        top = obj.topk(k, dim=1).indices
        ends = torch.cat([xy[:, :, -1, :], yaw[..., None]], -1).gather(1, top[..., None].expand(-1, -1, 3))
        s2 = expert2_scores(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], ctx["feat_g"], ctx["cal_g"], ends,
                            residual if cfg.get("use_residual", True) else None)
        obj_top = obj.gather(1, top) + cfg.get("lam_2", 1.0) * s2 / cfg.get("tau", 0.1)
        obj = torch.full_like(obj, -float("inf")).scatter(1, top, obj_top)
        parts.update(top=top, s2=s2)
    if cfg.get("use_critic", False) and critic is not None:
        # M-B: learned, calibrated world-model critic on the top-k candidates (logits ~ log-likelihood + const)
        from .critic import critic_scores
        k = min(cfg.get("k2", 64), obj.shape[1])
        top = obj.topk(k, dim=1).indices
        ends = torch.cat([xy[:, :, -1, :], yaw[..., None]], -1).gather(1, top[..., None].expand(-1, -1, 3))
        sc = critic_scores(critic, ctx, ends, residual)
        obj_top = obj.gather(1, top) + cfg.get("lam_c", 1.0) * sc
        obj = torch.full_like(obj, -float("inf")).scatter(1, top, obj_top)
        parts.update(top_c=top, critic=sc)
    best = obj.argmax(1)
    ar = torch.arange(B, device=dev)
    return {"xy": xy[ar, best], "yaw": yaw[ar, best], "cand_xy": xy, "cand_yaw": yaw, "obj": obj, "parts": parts}
