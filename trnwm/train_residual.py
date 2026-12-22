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
    # v16 (proposal/wm_prediction_plan.md); without --dev-split the original code path below is used unchanged
    ap.add_argument("--dev-split", default=None, help="JSON {ds: [traj ids]} held out of training and used for validation")
    ap.add_argument("--sky", action="store_true", help="lift invalid above-horizon cells at 500 m")
    ap.add_argument("--memory", action="store_true", help="splat past frames t-2, t-4, t-6 together with the source")
    ap.add_argument("--mem-drop", type=float, default=0.25)
    ap.add_argument("--offsets", type=int, nargs="+", default=[2, 4, 8, 16])
    # v17 (proposal/wm_prediction_plan_v17.md)
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--rank-weight", type=float, default=0.0, help="pose-ranking loss weight (0 = off)")
    ap.add_argument("--rank-tau", type=float, default=0.05)
    ap.add_argument("--along-rank", action="store_true", help="v23 W4: one along-track + one cross/yaw negative per sample")
    ap.add_argument("--nbr-weight", type=float, default=0.0, help="v23 W5: neighbour-frame contrastive loss weight (0 = off)")
    a = ap.parse_args()
    if a.dev_split:
        return main_v16(a)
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


def main_v16(a):
    from .wmcore import Batcher, forward_v16, pairs_v16
    dev = "cuda"
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    split = json.load(open(a.dev_split))
    caches = [DSCache(d, in_ram=os.environ.get("TRNWM_MMAP") != "1") for d in a.ds]
    pairs, val_pairs, bts = [], [], []
    for c in caches:
        held = set(split[c.ds])
        tr = [i for i in np.where(c.idx["split"] == 0)[0] if int(i) not in held]
        pairs.append(pairs_v16(c, a.offsets, tr, a.memory, nbr=a.nbr_weight > 0))
        V = pairs_v16(c, (2, 4, 8, 16), sorted(held), a.memory)
        val_pairs.append(V[np.sort(np.random.default_rng(0).choice(len(V), min(2048, len(V)), replace=False))])
        bts.append(Batcher(c, dev))
    print({c.ds: (len(p), len(v)) for c, p, v in zip(caches, pairs, val_pairs)}, flush=True)
    model = Residual(d=a.d, layers=a.layers, use_source=not a.no_source, action_embedding=a.action_embedding, soft=a.soft).to(dev)
    print(f"residual params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 1000) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    log = open(out / "log.jsonl", "a")
    json.dump(vars(a), open(out / "args.json", "w"))
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    per = a.bs // len(caches)
    from .wmcore import along_rank_loss, nbr_contrast_loss, rank_loss

    @torch.no_grad()
    def validate_v16():
        model.eval()
        res = {}
        for c, V, bt in zip(caches, val_pairs, bts):
            acc = {k: [] for k in ("cov_tr", "cov_res", "cov_copy", "unc_res", "unc_copy", "frac_unc")}
            for s0 in range(0, len(V), 256):
                b = bt.batch(V, np.arange(s0, min(s0 + 256, len(V))), a.memory)
                F_hat, _, ft, _, M, Ft, fs = forward_v16(model, bt, b, a.sky, a.memory, 0.0)
                cd = lambda x: 1 - F.cosine_similarity(x, ft, dim=1)
                ok = (bt.keep > 0)[None].expand_as(M)
                cov, unc = (M > 0.5) & ok, (M <= 0.5) & ok
                acc["cov_tr"].append(cd(Ft)[cov]); acc["cov_res"].append(cd(F_hat)[cov]); acc["cov_copy"].append(cd(fs)[cov])
                acc["unc_res"].append(cd(F_hat)[unc]); acc["unc_copy"].append(cd(fs)[unc]); acc["frac_unc"].append(unc.float().mean((1, 2)))
            res[c.ds] = {k: float(torch.cat(v).mean()) for k, v in acc.items()}
        model.train()
        return res

    for step in range(1, a.steps + 1):
        loss_tot, info = 0, {}
        opt.zero_grad(set_to_none=True)
        for c, P, bt in zip(caches, pairs, bts):
            b = bt.batch(P, rng.integers(0, len(P), per), a.memory, nbr=a.nbr_weight > 0)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                F_hat, D_hat, ft, Dtgt, M, _, _ = forward_v16(model, bt, b, a.sky, a.memory, a.mem_drop)
            keep = bt.keep[None].expand_as(M)
            loss, inf = residual_loss(F_hat.float(), D_hat.float(), ft, Dtgt, torch.zeros_like(M) if a.soft else M, keep=keep)
            if a.rank_weight > 0:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lr_, inf_r = (along_rank_loss if a.along_rank else rank_loss)(model, bt, b, F_hat, M, a.sky, a.rank_tau)
                loss = loss + a.rank_weight * lr_
                inf.update(inf_r)
            if a.nbr_weight > 0:
                ln, inf_n = nbr_contrast_loss(F_hat.float(), M, b, bt.keep[None], a.rank_tau)
                loss = loss + a.nbr_weight * ln
                inf.update(inf_n)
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
            v = validate_v16()
            log.write(json.dumps({"step": step, "val": v}) + "\n"); log.flush()
            print("VAL", step, json.dumps(v), flush=True)
            torch.save({"model": model.state_dict(), "args": vars(a), "step": step}, out / "residual.pt")


if __name__ == "__main__":
    main()
