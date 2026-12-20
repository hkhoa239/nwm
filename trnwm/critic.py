"""M-B: learned, calibrated world-model critic (proposal/wm_method_plan.md, pre-registered 2026-12-11).

Nested variants (same architecture, same training batches; only the inputs differ):
  "norender"  : candidate pose + current features + goal features
  "render"    : + world-model rendering at the candidate pose (transport + frozen residual), coverage, rendered*goal
  "transport" : as "render" but the rendering is pure geometric transport (no learned residual)
Scores are logits of an InfoNCE classifier over candidate sets (calibrated log-likelihood up to a constant).
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import geometry as G
from .config import FEAT_DIM, GRID_H, GRID_W

MODES = ("norender", "render", "transport")


def pose_encoding(ends):
    """ends (...,3) metric (x, y, yaw) -> (...,6)."""
    x, y, th = ends[..., 0], ends[..., 1], ends[..., 2]
    r = torch.sqrt(x * x + y * y + 1e-9)
    return torch.stack([x, y, th.cos(), th.sin(), torch.log1p(r), torch.atan2(y, x)], -1)


@torch.no_grad()
def render(feat_c, depth_c, cal, ends, residual=None, chunk=1024):
    """World-model rendering of the current frame at candidate endpoints. feat_c (B,C,h,w), depth_c (B,dh,dw), cal (K,h,p)
    each (B,...), ends (B,N,3). Returns F (B,N,C,h,w) and coverage M (B,N,h,w). Same computation as goal.expert2_scores."""
    B, N = ends.shape[:2]
    per = max(1, chunk // max(N, 1))
    Fs, Ms = [], []
    for s in range(0, B, per):
        sl = slice(s, s + per); b = feat_c[sl].shape[0]
        rep = lambda x: x.repeat_interleave(N, 0)
        Kc, hc, pc = (x[sl] for x in cal)
        Ft, M, Dt = G.transport(rep(feat_c[sl]), rep(depth_c[sl]), rep(Kc), rep(hc), rep(pc), ends[sl].reshape(-1, 3),
                                rep(Kc), rep(hc), rep(pc), (GRID_H, GRID_W))
        if residual is not None:
            ray_t = G.ray_embedding(rep(Kc), GRID_H, GRID_W, Ft.device)
            Ds = F.adaptive_avg_pool2d(depth_c[sl][:, None], (GRID_H, GRID_W))[:, 0]
            ray_s = G.ray_embedding(Kc, GRID_H, GRID_W, Ft.device)
            Ft, _, _ = residual(Ft, M, Dt, ray_t, rep(feat_c[sl]), rep(Ds), rep(ray_s))
        Fs.append(Ft.float().view(b, N, *Ft.shape[1:])); Ms.append(M.float().view(b, N, *M.shape[1:]))
    return torch.cat(Fs), torch.cat(Ms)


class Critic(nn.Module):
    def __init__(self, mode, feat_dim=FEAT_DIM, d=128):
        super().__init__()
        assert mode in MODES
        self.mode = mode
        in_ch = 2 * feat_dim if mode == "norender" else 4 * feat_dim + 1
        self.conv = nn.Sequential(nn.Conv2d(in_ch, d, 1), nn.GELU(), nn.Conv2d(d, d, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(d, d, 3, stride=2, padding=1), nn.GELU(), nn.Conv2d(d, d, 3, stride=2, padding=1), nn.GELU(),
                                  nn.AdaptiveAvgPool2d(1))
        self.pose = nn.Sequential(nn.Linear(6, d), nn.GELU(), nn.Linear(d, d))
        self.head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, feat_c, feat_g, ends, rend=None, cover=None):
        """feat_c/feat_g (B,C,h,w); ends (B,N,3); rend (B,N,C,h,w) and cover (B,N,h,w) for render modes. -> (B,N) logits."""
        B, N = ends.shape[:2]
        fc = F.normalize(feat_c, dim=1)[:, None].expand(-1, N, -1, -1, -1)
        fg = F.normalize(feat_g, dim=1)[:, None].expand(-1, N, -1, -1, -1)
        if self.mode == "norender":
            x = torch.cat([fc, fg], 2)
        else:
            fr = F.normalize(rend, dim=2)
            x = torch.cat([fr, fg, fr * fg, fc, cover[:, :, None]], 2)
        z = self.conv(x.reshape(B * N, *x.shape[2:])).flatten(1)
        p = self.pose(pose_encoding(ends).reshape(B * N, -1))
        return self.head(torch.cat([z, p], 1)).view(B, N)


def load_critic(path, dev="cuda"):
    ck = torch.load(path, map_location=dev)
    m = Critic(ck["mode"]).to(dev).eval()
    m.load_state_dict(ck["model"])
    return m


@torch.no_grad()
def critic_scores(critic, ctx, ends, residual):
    """Planner hook: critic logits for candidate endpoints ends (B,N,3) given the planner context."""
    if critic.mode == "norender":
        return critic(ctx["feat_c"], ctx["feat_g"], ends)
    rend, cover = render(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], ends, residual if critic.mode == "render" else None)
    return critic(ctx["feat_c"], ctx["feat_g"], ends, rend, cover)


# ----------------------------------------------------------------------------- negatives
CROSS = (0.25, 0.5, 1.0)
YAW = (5.0, 10.0, 20.0)
ALONG = (0.3, 0.6, 1.0)


def negatives(goal, gen, n_cross=5, n_yaw=5, n_along=3, n_mix=2, scale_dist=False):
    """goal (B,3) true goal pose -> candidates (B,K,3) with the truth at index 0, K = 1 + n_cross + n_yaw + n_along + n_mix.
    scale_dist (M-C): translational perturbations scaled by max(1, |goal| / 2.5 m) so difficulty is comparable across horizons."""
    B = goal.shape[0]; dev = goal.device
    sc = (goal[:, :2].norm(dim=-1) / 2.5).clamp(min=1.0)[:, None] if scale_dist else torch.ones(B, 1, device=dev)
    th = goal[:, 2]
    u = torch.stack([th.cos(), th.sin()], -1); nrm = torch.stack([-th.sin(), th.cos()], -1)
    pick = lambda vals, n: torch.tensor(vals, device=dev)[torch.randint(0, len(vals), (B, n), generator=gen, device=dev)] * \
        (torch.randint(0, 2, (B, n), generator=gen, device=dev) * 2 - 1)
    out = [goal[:, None]]
    c = pick(CROSS, n_cross) * sc; e = goal[:, None].repeat(1, n_cross, 1); e[..., :2] += c[..., None] * nrm[:, None]; out.append(e)
    y = pick(YAW, n_yaw); e = goal[:, None].repeat(1, n_yaw, 1); e[..., 2] += torch.deg2rad(y); out.append(e)
    a = pick(ALONG, n_along) * sc; e = goal[:, None].repeat(1, n_along, 1); e[..., :2] += a[..., None] * u[:, None]; out.append(e)
    e = goal[:, None].repeat(1, n_mix, 1)
    rc = (torch.rand(B, n_mix, generator=gen, device=dev) * 3 - 1.5) * sc; ra = (torch.rand(B, n_mix, generator=gen, device=dev) * 2 - 1) * sc
    ry = torch.deg2rad(torch.rand(B, n_mix, generator=gen, device=dev) * 50 - 25)
    e[..., :2] += rc[..., None] * nrm[:, None] + ra[..., None] * u[:, None]; e[..., 2] += ry; out.append(e)
    return torch.cat(out, 1)
