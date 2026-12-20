"""Train the residual network (proposal §5.3) on cached features.

python -m trnwm.train_residual --steps 30000 --bs 128 --out runs/residual
"""
import argparse
import os
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import geometry as G
from .config import GRID_H, GRID_W, RUNS, TRAIN_DATASETS
from .data import DSCache, train_pairs
from .residual import Residual, residual_loss


def cal_tensors(c, B, dev):
    return (c.K[None].expand(B, -1).to(dev), torch.full((B,), c.h * c.depth_scale, device=dev), torch.full((B,), c.pitch, device=dev))


def make_batch(c, pairs, sel, dev):
    rs, rt = pairs[sel, 0].astype(np.int64), pairs[sel, 1].astype(np.int64)
    ds_ = c.depth_scale
    fs = torch.from_numpy(c.feats[rs].astype(np.float32)).to(dev, non_blocking=True)
    ft = torch.from_numpy(c.feats[rt].astype(np.float32)).to(dev, non_blocking=True)
    dsrc = torch.from_numpy(c.depth[rs].astype(np.float32)).to(dev) * ds_
    dtgt = torch.from_numpy(c.depth[rt].astype(np.float32)).to(dev) * ds_
    dxi = torch.from_numpy(pairs[sel, 2:5].astype(np.float32)).to(dev)
    return fs, ft, dsrc, dtgt, dxi


def forward(model, c, batch, dev, use_residual=True):
    fs, ft, dsrc, dtgt, dxi = batch
    B = fs.shape[0]
    K, h, p = cal_tensors(c, B, dev)
    Ft, M, Dt = G.transport(fs, dsrc, K, h, p, dxi, K, h, p, (GRID_H, GRID_W))
    ray = G.ray_embedding(K, GRID_H, GRID_W, dev)
    Ds = F.adaptive_avg_pool2d(dsrc[:, None], (GRID_H, GRID_W))[:, 0]
    Dtgt = F.adaptive_avg_pool2d(dtgt[:, None], (GRID_H, GRID_W))[:, 0]
    if use_residual:
        F_hat, D_hat, _ = model(Ft, M, Dt, ray, fs, Ds, ray, dxi)
    else:
        F_hat, D_hat = Ft, Dt
    return F_hat, D_hat, ft, Dtgt, M, Ft, fs


@torch.no_grad()
def validate(model, caches, val_pairs, dev, n=2048):
    model.eval()
    out = {}
    for c, P in zip(caches, val_pairs):
        if len(P) == 0:
            continue
        sel = np.random.default_rng(0).choice(len(P), min(n, len(P)), replace=False)
        acc = {k: [] for k in ["cov_tr", "cov_res", "cov_copy", "unc_res", "unc_copy", "unc_mean", "frac_unc"]}
        for s in range(0, len(sel), 256):
            b = make_batch(c, P, sel[s:s + 256], dev)
            F_hat, _, ft, _, M, Ft, fs = forward(model, c, b, dev)
            cd = lambda a: 1 - F.cosine_similarity(a, ft, dim=1)          # cosine distance per cell
            ok = (~c.static12).to(dev)[None].expand_as(M)
            cov, unc = (M > 0.5) & ok, (M <= 0.5) & ok
            meanf = ft.mean((2, 3), keepdim=True).mean(0, keepdim=True).expand_as(ft)
            acc["cov_tr"].append(cd(Ft)[cov]); acc["cov_res"].append(cd(F_hat)[cov]); acc["cov_copy"].append(cd(fs)[cov])
            acc["unc_res"].append(cd(F_hat)[unc]); acc["unc_copy"].append(cd(fs)[unc]); acc["unc_mean"].append(cd(meanf)[unc])
            acc["frac_unc"].append(unc.float().mean((1, 2)))
        out[c.ds] = {k: float(torch.cat(v).mean()) for k, v in acc.items()}
    model.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ds", nargs="+", default=TRAIN_DATASETS)
    ap.add_argument("--out", default=str(RUNS / "residual"))
    ap.add_argument("--action-embedding", action="store_true", help="ablation A2")
    ap.add_argument("--no-source", action="store_true")
    ap.add_argument("--soft", action="store_true", help="soft factorization (§7.7 fallback, ablation A3)")
    ap.add_argument("--seed", type=int, default=0, help="training seed (R2); 0 reproduces the original runs")
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    caches = [DSCache(d, in_ram=os.environ.get("TRNWM_MMAP") != "1") for d in a.ds]   # mmap: share the OS page cache across runs
    pairs = [train_pairs(c) for c in caches]
    # validation pairs from (held-out) test trajectories cached at stride 1
    val_pairs = []
    for c in caches:
        P = []
        for i in np.where(c.idx["split"] == 1)[0]:
            L = c.traj_len(i)
            for t in range(0, L - 16, 4):
                for k in (2, 4, 8, 16):
                    if c.row(i, t) >= 0 and c.row(i, t + k) >= 0:
                        P.append((c.row(i, t), c.row(i, t + k), *c.rel_pose(i, t, t + k)))
        val_pairs.append(np.array(P, dtype=np.float64) if P else np.zeros((0, 5)))
    print({c.ds: (len(p), len(v)) for c, p, v in zip(caches, pairs, val_pairs)}, flush=True)
    model = Residual(use_source=not a.no_source, action_embedding=a.action_embedding, soft=a.soft).to(dev)
    print(f"residual params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 1000) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    log = open(out / "log.jsonl", "a")
    json.dump(vars(a), open(out / "args.json", "w"))
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    per = a.bs // len(caches)
    for step in range(1, a.steps + 1):
        loss_tot, info = 0, {}
        opt.zero_grad(set_to_none=True)
        for c, P in zip(caches, pairs):                          # balanced over datasets
            sel = rng.integers(0, len(P), per)
            b = make_batch(c, P, sel, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                F_hat, D_hat, ft, Dtgt, M, _, _ = forward(model, c, b, dev)
            keep = (~c.static12).to(dev).float()[None].expand_as(M)
            loss, inf = residual_loss(F_hat.float(), D_hat.float(), ft, Dtgt, torch.zeros_like(M) if a.soft else M, keep=keep)
            (loss / len(caches)).backward()
            loss_tot += loss.item() / len(caches)
            for k, v in inf.items():
                info[f"{c.ds}/{k}"] = v
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 200 == 0:
            rec = {"step": step, "loss": loss_tot, "lr": sched.get_last_lr()[0], "it_s": step / (time.time() - t0), **info}
            print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if "/" not in k}), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
        if step % 5000 == 0 or step == a.steps:
            v = validate(model, caches, val_pairs, dev)
            log.write(json.dumps({"step": step, "val": v}) + "\n"); log.flush()
            print("VAL", step, json.dumps(v), flush=True)
            torch.save({"model": model.state_dict(), "args": vars(a), "step": step}, out / "residual.pt")


if __name__ == "__main__":
    main()
