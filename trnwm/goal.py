"""SE(2) goal posterior (proposal §5.4).

Expert 1 (geometric): mutual-nearest-neighbour matching of frozen features between the current view and the
goal image, both lifted to metric 3D in their own body frames, then RANSAC + weighted planar Procrustes:
    X_cur ≈ R(θ) Y_goal + t,   (t, θ) = pose of the goal frame in the current body frame.
Expert 2 (rendered likelihood): transport (+ residual) of the current view to a candidate endpoint, rendered
with the goal's camera, scored by coverage-weighted cosine agreement with the goal features.
"""
import math
import torch
import torch.nn.functional as F

from . import geometry as G
from .config import GRID_H, GRID_W


def patch_points(depth, K, h, pitch):
    """Depth (B,48,64) -> patch-level body points (B,192,3) and validity, by masked 4x4 mean pooling."""
    B = depth.shape[0]
    m = (depth > 0).float()
    num = F.adaptive_avg_pool2d((depth * m)[:, None], (GRID_H, GRID_W))[:, 0]
    den = F.adaptive_avg_pool2d(m[:, None], (GRID_H, GRID_W))[:, 0]
    d = torch.where(den > 0.5, num / den.clamp(min=1e-6), torch.zeros_like(num))
    X, valid = G.lift(d, K, h, pitch)
    return X.reshape(B, -1, 3), valid.reshape(B, -1)


def _kabsch2d(Y, X, w):
    """Weighted 2D Procrustes per hypothesis. Y,X (...,n,2), w (...,n) -> theta (...), t (...,2)."""
    ws = w.sum(-1, keepdim=True).clamp(min=1e-8)
    my = (w[..., None] * Y).sum(-2) / ws
    mx = (w[..., None] * X).sum(-2) / ws
    Yc, Xc = Y - my[..., None, :], X - mx[..., None, :]
    sxx = (w * (Yc[..., 0] * Xc[..., 0] + Yc[..., 1] * Xc[..., 1])).sum(-1)
    sxy = (w * (Yc[..., 0] * Xc[..., 1] - Yc[..., 1] * Xc[..., 0])).sum(-1)
    th = torch.atan2(sxy, sxx)
    c, s = torch.cos(th), torch.sin(th)
    t = mx - torch.stack([c * my[..., 0] - s * my[..., 1], s * my[..., 0] + c * my[..., 1]], -1)
    return th, t


def _apply(th, t, Y):
    c, s = torch.cos(th)[..., None], torch.sin(th)[..., None]
    return torch.stack([c * Y[..., 0] - s * Y[..., 1] + t[..., 0:1], s * Y[..., 0] + c * Y[..., 1] + t[..., 1:2]], -1)


@torch.no_grad()
def expert1(feat_c, depth_c, cal_c, feat_g, depth_g, cal_g, n_hyp=256, sim_thr=0.5, gen=None):
    """Batched geometric goal estimate.

    feat_* (B,D,12,16), depth_* (B,48,64), cal_* = (K (B,4), h (B,), pitch (B,)).
    Returns dict: xi (B,3) goal pose in current frame, n_inl (B,), rms (B,), n_match (B,), ok (B,) bool.
    """
    B = feat_c.shape[0]
    dev = feat_c.device
    Xc, vc = patch_points(depth_c, *cal_c)
    Yg, vg = patch_points(depth_g, *cal_g)
    fc = F.normalize(feat_c.flatten(2).transpose(1, 2), dim=-1)
    fg = F.normalize(feat_g.flatten(2).transpose(1, 2), dim=-1)
    S = fc @ fg.transpose(1, 2)                                  # (B,192cur,192goal)
    S = S.masked_fill(~vc[:, :, None] | ~vg[:, None, :], -2)
    j = S.argmax(2)                                              # best goal patch for each current patch
    i_back = S.argmax(1)                                         # best current patch for each goal patch
    ar = torch.arange(S.shape[1], device=dev)[None].expand(B, -1)
    mutual = (i_back.gather(1, j) == ar) & (S.gather(2, j[..., None])[..., 0] > sim_thr)
    X = Xc                                                       # (B,192,3) current
    Y = Yg.gather(1, j[..., None].expand(-1, -1, 3))             # matched goal points
    w_match = mutual.float()
    n_match = w_match.sum(1)
    # depth-dependent inlier threshold (metric depth error grows with range)
    rng_c = X[..., :2].norm(dim=-1)
    thr = 0.15 + 0.08 * rng_c                                    # (B,192)
    # RANSAC: 2-point hypotheses sampled among mutual matches
    probs = w_match + 1e-12
    idx = torch.multinomial(probs.repeat_interleave(n_hyp, 0), 2, replacement=False, generator=gen).view(B, n_hyp, 2)
    Ys = Y[..., :2].gather(1, idx.view(B, -1, 1).expand(-1, -1, 2)).view(B, n_hyp, 2, 2)
    Xs = X[..., :2].gather(1, idx.view(B, -1, 1).expand(-1, -1, 2)).view(B, n_hyp, 2, 2)
    th, t = _kabsch2d(Ys, Xs, torch.ones(B, n_hyp, 2, device=dev))
    pred = _apply(th, t, Y[:, None, :, :2].expand(-1, n_hyp, -1, -1))
    res = (pred - X[:, None, :, :2]).norm(dim=-1)                # (B,n_hyp,192)
    dz = (Y[:, None, :, 2] - X[:, None, :, 2]).abs()
    inl = (res < thr[:, None]) & (dz < thr[:, None]) & mutual[:, None]
    score = inl.float().sum(-1)
    best = score.argmax(1)
    inl_b = inl[torch.arange(B), best].float()
    th_b, t_b = th[torch.arange(B), best], t[torch.arange(B), best]
    # IRLS refinement (Huber-like weights scaled by the depth-dependent threshold)
    w = inl_b
    for _ in range(3):
        th_b, t_b = _kabsch2d(Y[..., :2], X[..., :2], w)
        r = (_apply(th_b, t_b, Y[..., :2]) - X[..., :2]).norm(dim=-1)
        w = mutual.float() * (r < 2 * thr).float() / (1 + (r / thr) ** 2)
    n_inl = (w > 0.5).float().sum(1)
    rms = torch.sqrt((w * r ** 2).sum(1) / w.sum(1).clamp(min=1e-6))
    ok = n_inl >= 6
    xi = torch.stack([t_b[:, 0], t_b[:, 1], G.wrap(th_b)], -1)
    return {"xi": xi, "n_inl": n_inl, "rms": rms, "n_match": n_match, "ok": ok}


def summary_from_posterior(mean, std, ok, n_inl):
    """Path-prior goal summary from the fused goal posterior (goal_table.posterior). All (B,...) tensors."""
    return torch.stack([mean[:, 0], mean[:, 1], torch.cos(mean[:, 2]), torch.sin(mean[:, 2]),
                        torch.log1p(n_inl), torch.log(std[:, 0].clamp(min=1e-3)), ok.float()], -1)


def speed_summary(L_hat, L_sd, ok):
    """v3 path-prior input: expected path length to the goal from the speed prior (horizon * v_hat), its log spread,
    and whether the visual speed estimate succeeded. All (B,) tensors -> (B,3)."""
    return torch.stack([L_hat, torch.log(L_sd.clamp(min=1e-3)), ok.float()], -1)


def goal_summary(e1):
    """Fixed-size goal-posterior summary used by the path prior (proposal §5.6)."""
    xi = e1["xi"]
    ok = e1["ok"].float()
    return torch.stack([xi[:, 0] * ok, xi[:, 1] * ok, torch.cos(xi[:, 2]) * ok, torch.sin(xi[:, 2]) * ok,
                        torch.log1p(e1["n_inl"]), e1["rms"].clamp(max=3.0), ok], -1)


@torch.no_grad()
def expert2_scores(feat_c, depth_c, cal_c, feat_g, cal_g, endpoints, residual=None, return_maps=False, chunk=1024):
    """Rendered-likelihood score for candidate endpoints. endpoints (B,N,3). Returns (B,N) scores in [-1,1].
    Renders at most `chunk` candidates at once (items are split, never candidates). return_maps=True also returns
    the per-cell cosine map and weight map (B,N,12,16) and coverage M, for diagnostics."""
    B, N = endpoints.shape[:2]
    per = max(1, chunk // max(N, 1))
    if B > per:
        outs = [expert2_scores(feat_c[i:i + per], depth_c[i:i + per], tuple(x[i:i + per] for x in cal_c), feat_g[i:i + per],
                               tuple(x[i:i + per] for x in cal_g), endpoints[i:i + per], residual, return_maps, chunk)
                for i in range(0, B, per)]
        if not return_maps:
            return torch.cat(outs, 0)
        return tuple(torch.cat([o[j] for o in outs], 0) for j in range(4))
    rep = lambda x: x.repeat_interleave(N, 0)
    Kc, hc, pc = cal_c
    if residual is not None and getattr(residual, "sky", False):
        depth_c = G.sky_fill(depth_c, Kc, pc)        # v16+ world models (ego pixels lie below the horizon: no mask needed)
    Kg, hg, pg = cal_g
    Ft, M, Dt = G.transport(rep(feat_c), rep(depth_c), rep(Kc), rep(hc), rep(pc), endpoints.reshape(-1, 3),
                            rep(Kg), rep(hg), rep(pg), (GRID_H, GRID_W))
    wimg = M
    if residual is not None:
        ray_t = G.ray_embedding(rep(Kg), GRID_H, GRID_W, Ft.device)
        Ds = F.adaptive_avg_pool2d(depth_c[:, None], (GRID_H, GRID_W))[:, 0]
        ray_s = G.ray_embedding(Kc, GRID_H, GRID_W, Ft.device)
        Ft, _, _ = residual(Ft, M, Dt, ray_t, rep(feat_c), rep(Ds), rep(ray_s))
        wimg = M + 0.3 * (1 - M)
    cos = F.cosine_similarity(Ft, rep(feat_g), dim=1)            # (B*N,12,16)
    s = (cos * wimg).sum((1, 2)) / wimg.sum((1, 2)).clamp(min=1e-6)
    if return_maps:
        hw = cos.shape[1:]
        return s.view(B, N), cos.view(B, N, *hw), wimg.view(B, N, *hw), M.view(B, N, *hw)
    return s.view(B, N)
