"""v16 world-model variants (proposal/wm_prediction_plan.md): training pairs with optional memory frames and arbitrary
(also negative) offsets restricted to a trajectory subset, and the matching batch/forward code.

With memory=False, sky=False and offsets (2, 4, 8, 16), forward_v16 computes exactly what train_residual.forward does
(checked in wmdev.selfcheck)."""
import numpy as np
import torch
import torch.nn.functional as F

from . import geometry as G
from .camera import static_mask
from .config import DEPTH_H, DEPTH_W, GRID_H, GRID_W
from .data import _rel

MEM_BACK = (2, 4, 6)          # past frames used in training (the training cache has stride 2)


NBR = (-4, -2, 2, 4)          # v23: real neighbour frames of the target (cached frames only; stride 2)
NBR_MIN_SEP = 0.10            # m: neighbours closer than this to the target are not used as negatives


def pairs_v16(c, offsets, trajs, memory=False, nbr=False):
    """Rows (src, tgt, dx, dy, dth[, p_row, p_dx, p_dy, p_dth] x len(MEM_BACK)) for cached frames of `trajs`.
    The target pose is expressed in the source frame; memory poses are the target pose in each past frame."""
    P, Y, off = c.idx["positions"], c.idx["yaw"], c.idx["offsets"]
    trajs = np.asarray(sorted(trajs), dtype=np.int64)
    g, tr = [], []
    for i in trajs:
        ts = np.arange(int(off[i + 1] - off[i]))
        ok = c.row_of[off[i] + ts] >= 0
        g.append(off[i] + ts[ok]); tr.append(np.full(ok.sum(), i))
    g, tr = np.concatenate(g), np.concatenate(tr)
    start, end = off[tr], off[tr + 1]
    out = []
    for k in offsets:
        b = g + k
        ok = (b >= start) & (b < end)
        a, b2, st = g[ok], b[ok], start[ok]
        ok2 = c.row_of[b2] >= 0
        a, b2, st = a[ok2], b2[ok2], st[ok2]
        cols = [c.row_of[a][:, None], c.row_of[b2][:, None], _rel(P, Y, a, b2)]
        if memory:
            for m in MEM_BACK:
                p = a - m
                okp = p >= st
                pc = np.where(okp, p, a)
                row = np.where(okp, c.row_of[pc], -1)
                cols += [row[:, None], _rel(P, Y, pc, b2)]
        if nbr:                                   # v23: target-neighbour rows (-1 = unavailable or too close)
            for j in NBR:
                q = b2 + j
                okq = (q >= st) & (q < off[tr[ok][ok2] + 1])
                qc = np.where(okq, q, b2)
                far = np.hypot(*_rel(P, Y, b2, qc)[:, :2].T) >= NBR_MIN_SEP
                row = np.where(okq & far & (c.row_of[qc] >= 0), c.row_of[qc], -1)
                cols.append(row[:, None])
        out.append(np.concatenate(cols, 1))
    return np.concatenate(out).astype(np.float64)


class Batcher:
    def __init__(self, c, dev):
        self.c, self.dev = c, dev
        self.static48 = torch.from_numpy(static_mask(c.ds, (DEPTH_H, DEPTH_W))).to(dev)
        self.keep = (~c.static12).to(dev).float()

    def cal(self, B):
        c, dev = self.c, self.dev
        return (c.K[None].expand(B, -1).to(dev), torch.full((B,), c.h * c.depth_scale, device=dev), torch.full((B,), c.pitch, device=dev))

    def _load(self, rows):
        c, dev = self.c, self.dev
        f = torch.from_numpy(c.feats[rows].astype(np.float32)).to(dev, non_blocking=True)
        d = torch.from_numpy(c.depth[rows].astype(np.float32)).to(dev) * c.depth_scale
        return f, d

    def batch(self, pairs, sel, memory=False, nbr=False):
        P = pairs[sel]
        rs, rt = P[:, 0].astype(np.int64), P[:, 1].astype(np.int64)
        fs, dsrc = self._load(rs)
        ft, dtgt = self._load(rt)
        dxi = torch.from_numpy(P[:, 2:5].astype(np.float32)).to(self.dev)
        out = {"fs": fs, "ft": ft, "dsrc": dsrc, "dtgt": dtgt, "dxi": dxi}
        if memory:
            pf, pd, px = [], [], []
            for j in range(len(MEM_BACK)):
                col = 5 + 4 * j
                r = P[:, col].astype(np.int64)
                f, d = self._load(np.where(r >= 0, r, rs))
                d = d * torch.from_numpy((r >= 0).astype(np.float32)).to(self.dev)[:, None, None]
                pf.append(f); pd.append(d); px.append(torch.from_numpy(P[:, col + 1:col + 4].astype(np.float32)).to(self.dev))
            out["pf"], out["pd"], out["px"] = torch.stack(pf, 1), torch.stack(pd, 1), torch.stack(px, 1)
        if nbr:
            c0 = 5 + (4 * len(MEM_BACK) if memory else 0)
            r = P[:, c0:c0 + len(NBR)].astype(np.int64)
            f, _ = self._load(np.where(r >= 0, r, rt[:, None]).reshape(-1))
            out["fn"] = f.view(len(P), len(NBR), *f.shape[1:])
            out["fn_ok"] = torch.from_numpy(r >= 0).to(self.dev)
        return out


def render(model, fs, dsrc, dxi, cal_s, cal_t, sky=False, static48=None, past=None, mem_drop=0.0, gen=None):
    """World-model prediction at target pose dxi. fs (B,C,h,w), dsrc (B,dh,dw) metres, dxi (B,3).
    past: (pf (B,P,C,h,w), pd (B,P,dh,dw) metres, px (B,P,3) target pose in each past frame) or None.
    Returns F_hat, D_hat, M, Ft, Dt (model=None -> transport only)."""
    Kc, hc, pc = cal_s
    Kt, ht, pt = cal_t
    if sky:
        dsrc = G.sky_fill(dsrc, Kc, pc, static48)
    if past is None:
        Ft, M, Dt = G.transport(fs, dsrc, Kc, hc, pc, dxi, Kt, ht, pt, (GRID_H, GRID_W))
    else:
        pf, pd, px = past
        B, Pn = pd.shape[:2]
        if sky:
            pd = G.sky_fill(pd.reshape(B * Pn, *pd.shape[2:]), Kc.repeat_interleave(Pn, 0), pc.repeat_interleave(Pn, 0), static48).reshape(pd.shape)
        if mem_drop > 0:
            keep = (torch.rand(B, Pn, device=pd.device, generator=gen) >= mem_drop).float()
            pd = pd * keep[..., None, None]
        feats = torch.cat([fs[:, None], pf], 1)
        depths = torch.cat([dsrc[:, None], pd], 1)
        dxis = torch.cat([dxi[:, None], px], 1)
        Ft, M, Dt = G.transport_multi(feats, depths, Kc, hc, pc, dxis, Kt, ht, pt, (GRID_H, GRID_W))
    if model is None:
        return Ft, Dt, M, Ft, Dt
    ray_t = G.ray_embedding(Kt, GRID_H, GRID_W, Ft.device)
    ray_s = G.ray_embedding(Kc, GRID_H, GRID_W, Ft.device)
    Ds = F.adaptive_avg_pool2d(dsrc[:, None], (GRID_H, GRID_W))[:, 0]
    F_hat, D_hat, _ = model(Ft, M, Dt, ray_t, fs, Ds, ray_s, dxi)
    return F_hat, D_hat, M, Ft, Dt


def forward_v16(model, bt: Batcher, b, sky=False, memory=False, mem_drop=0.0, use_residual=True):
    B = b["fs"].shape[0]
    cal = bt.cal(B)
    past = (b["pf"], b["pd"], b["px"]) if memory else None
    F_hat, D_hat, M, Ft, Dt = render(model if use_residual else None, b["fs"], b["dsrc"], b["dxi"], cal, cal, sky, bt.static48, past, mem_drop)
    Dtgt = F.adaptive_avg_pool2d(b["dtgt"][:, None], (GRID_H, GRID_W))[:, 0]
    return F_hat, D_hat, b["ft"], Dtgt, M, Ft, b["fs"]


# ---------------------------------------------------------------- v17: pose-ranking loss
def op_score(Fh, M, ft, keep):
    """The planner's score (goal.expert2_scores weights M + 0.3(1-M)), restricted to non-ego cells. (B,)"""
    w = (M + 0.3 * (1 - M)) * keep
    cos = F.cosine_similarity(Fh.float(), ft.float(), dim=1)
    return (cos * w).sum((1, 2)) / w.sum((1, 2)).clamp(min=1e-6)


def perturb(dxi, gen=None, kinds=(0, 1, 2)):
    """One random wrong pose per sample, in the target frame: along-track or cross-track 0.25-0.75 m, or yaw 5-15 deg.
    kinds restricts the family (0 along, 1 cross, 2 yaw); the default reproduces v17 exactly."""
    B = dxi.shape[0]
    dev = dxi.device
    if tuple(kinds) == (0, 1, 2):
        kind = torch.randint(0, 3, (B,), device=dev, generator=gen)
    else:
        kt = torch.as_tensor(kinds, device=dev)
        kind = kt[torch.randint(0, len(kt), (B,), device=dev, generator=gen)]
    sign = torch.randint(0, 2, (B,), device=dev, generator=gen).float() * 2 - 1
    u = torch.rand(B, device=dev, generator=gen)
    d = torch.zeros(B, 3, device=dev)
    d[:, 0] = torch.where(kind == 0, sign * (0.25 + 0.5 * u), torch.zeros_like(u))
    d[:, 1] = torch.where(kind == 1, sign * (0.25 + 0.5 * u), torch.zeros_like(u))
    d[:, 2] = torch.where(kind == 2, sign * torch.deg2rad(5 + 10 * u), torch.zeros_like(u))
    return G.se2_compose(dxi, d)


def rank_loss(model, bt, b, F_pos, M_pos, sky, tau, kinds=(0, 1, 2)):
    """softplus((s_neg - s_pos) / tau): the prediction at the true pose must score higher against the true future
    than the prediction at a nearby wrong pose (same model, same source frame)."""
    B = b["fs"].shape[0]
    cal = bt.cal(B)
    dneg = perturb(b["dxi"], kinds=kinds)
    F_neg, _, M_neg, _, _ = render(model, b["fs"], b["dsrc"], dneg, cal, cal, sky, bt.static48, None)
    keep = bt.keep[None]
    s_pos = op_score(F_pos, M_pos, b["ft"], keep)
    s_neg = op_score(F_neg, M_neg, b["ft"], keep)
    loss = F.softplus((s_neg - s_pos) / tau).mean()
    return loss, {"loss_rank": loss.item(), "rank_acc": (s_pos > s_neg).float().mean().item()}


def along_rank_loss(model, bt, b, F_pos, M_pos, sky, tau):
    """v23 W4: two wrong poses per sample, one always along-track, one cross-track or yaw (mean of the two losses)."""
    la, ia = rank_loss(model, bt, b, F_pos, M_pos, sky, tau, kinds=(0,))
    lo, io = rank_loss(model, bt, b, F_pos, M_pos, sky, tau, kinds=(1, 2))
    return 0.5 * (la + lo), {"loss_rank_along": ia["loss_rank"], "rank_acc_along": ia["rank_acc"],
                             "loss_rank_other": io["loss_rank"], "rank_acc_other": io["rank_acc"]}


def nbr_contrast_loss(F_pos, M_pos, b, keep, tau):
    """v23 W5: the prediction at the true pose must score higher against the true future frame than against the real
    frames 2 and 4 steps before / after it (listwise softmax over the target and its valid neighbours)."""
    s0 = op_score(F_pos, M_pos, b["ft"], keep)                                   # (B,)
    B, J = b["fn_ok"].shape
    sn = op_score(F_pos.repeat_interleave(J, 0), M_pos.repeat_interleave(J, 0), b["fn"].flatten(0, 1), keep).view(B, J)
    logits = torch.cat([s0[:, None], sn.masked_fill(~b["fn_ok"], -1e4)], 1) / tau
    use = b["fn_ok"].any(1)
    if not use.any():
        return F_pos.sum() * 0, {"loss_nbr": 0.0, "nbr_acc": float("nan")}
    loss = F.cross_entropy(logits[use].float(), torch.zeros(int(use.sum()), dtype=torch.long, device=logits.device))
    acc = (logits[use].argmax(1) == 0).float().mean().item()
    return loss, {"loss_nbr": loss.item(), "nbr_acc": acc}
