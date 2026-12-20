"""Residual network: learns ONLY what geometry cannot predict (proposal §5.3, Props. 1 and 5).

The final prediction is F_hat = M * F_transport + (1 - M) * P, where M is the geometric coverage. No action
embedding is given to the network (the "no learned action path" principle; ablation A2 adds one).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GRID_H, GRID_W


class Residual(nn.Module):
    def __init__(self, feat_dim=128, d=256, layers=6, heads=8, use_source=True, action_embedding=False, soft=False):
        super().__init__()
        n = GRID_H * GRID_W
        self.use_source, self.action_embedding, self.soft = use_source, action_embedding, soft
        self.inp_t = nn.Linear(feat_dim + 4, d)          # transported feat, coverage, log-depth, ray(2)
        self.inp_s = nn.Linear(feat_dim + 3, d)          # source feat, log-depth, ray(2)
        self.pos = nn.Parameter(torch.zeros(1, 2 * n, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        if action_embedding:
            self.act = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
        enc = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(enc, layers)
        self.norm = nn.LayerNorm(d)
        self.head_f = nn.Linear(d, feat_dim)
        self.head_d = nn.Linear(d, 1)
        # P = F_source(same cell) + correction: start exactly at the strong "copy" baseline (zero-initialised head)
        nn.init.zeros_(self.head_f.weight); nn.init.zeros_(self.head_f.bias)

    def forward(self, Ft, M, Dt, ray_t, Fs, Ds, ray_s, dxi=None):
        B, C, H, W = Ft.shape
        tok = lambda x: x.flatten(2).transpose(1, 2)
        logd_t = torch.log1p(Dt).unsqueeze(1) * (M > 0).unsqueeze(1)
        xt = self.inp_t(torch.cat([tok(Ft), tok(M.unsqueeze(1)), tok(logd_t), tok(ray_t)], -1))
        if self.action_embedding and dxi is not None:
            a = torch.stack([dxi[:, 0], dxi[:, 1], torch.cos(dxi[:, 2]), torch.sin(dxi[:, 2])], -1)
            xt = xt + self.act(a)[:, None, :]
        if self.use_source:
            logd_s = torch.log1p(Ds).unsqueeze(1)
            xs = self.inp_s(torch.cat([tok(Fs), tok(logd_s), tok(ray_s)], -1))
            x = torch.cat([xt, xs], 1) + self.pos
        else:
            x = xt + self.pos[:, : H * W]
        y = self.norm(self.enc(x))[:, : H * W]
        P = Fs + self.head_f(y).transpose(1, 2).reshape(B, C, H, W)
        logD = self.head_d(y).transpose(1, 2).reshape(B, 1, H, W)[:, 0]
        m = M.unsqueeze(1)
        if self.soft:
            # soft factorization (proposal §7.7 fallback / A3): learned correction everywhere, anchored on transport
            # where covered and on the source cell elsewhere
            F_hat = m * (Ft + self.head_f(y).transpose(1, 2).reshape(B, C, H, W)) + (1 - m) * P
        else:
            F_hat = m * Ft + (1 - m) * P
        D_hat = M * Dt + (1 - M) * torch.expm1(logD.clamp(max=5.0))
        return F_hat, D_hat, P


def residual_loss(F_hat, D_hat, F_tgt, D_tgt, M, floor=0.02, keep=None):
    """Coverage-weighted loss: weight (1-M)+floor, so gradients come from the non-co-visible region.
    keep (optional, same shape as M): 0 for static ego-pixels, which are excluded."""
    w = (1 - M) + floor
    if keep is not None:
        w = w * keep
    cos = 1 - F.cosine_similarity(F_hat, F_tgt, dim=1)
    mse = ((F_hat - F_tgt) ** 2).mean(1) / (F_tgt.pow(2).mean(1).mean() + 1e-6)
    lf = ((cos + 0.25 * mse) * w).sum() / w.sum()
    valid = (D_tgt > 0).float() * w
    ld = ((torch.log1p(D_hat.clamp(min=0)) - torch.log1p(D_tgt)).abs() * valid).sum() / valid.sum().clamp(min=1)
    return lf + 0.5 * ld, {"loss_feat": lf.item(), "loss_depth": ld.item()}
