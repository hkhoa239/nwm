"""Train the metric path prior (proposal §5.6) with hindsight goals.

Goal summaries come from the SAME Expert 1 (keypoint PnP) + calibrated posterior used at test time
(cache/<ds>/e1_train.npz from trnwm.goal_table), so training and test inputs match.

python -m trnwm.train_prior --steps 20000 --bs 256 --out runs/prior
"""
import argparse
import os
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .config import CACHE, GRID_H, GRID_W, RUNS, TRAIN_DATASETS
from .data import DSCache
from .goal import patch_points, speed_summary, summary_from_posterior
from .goal_table import e1_evidence
from .prior import PathPrior, kmeans_paths


def geom_grids(dc, cal):
    B = dc.shape[0]
    X, v = patch_points(dc, *cal)
    dgrid = torch.where(v, X[..., :2].norm(dim=-1), torch.zeros_like(v, dtype=torch.float)).view(B, GRID_H, GRID_W)
    hgrid = torch.where(v, X[..., 2], torch.zeros_like(v, dtype=torch.float)).view(B, GRID_H, GRID_W)
    return dgrid, hgrid


def cal_t(c, B, dev):
    return (c.K[None].expand(B, -1).to(dev), torch.full((B,), c.h * c.depth_scale, device=dev), torch.full((B,), c.pitch, device=dev))


class Table:
    """Per-dataset hindsight items with precomputed goal posteriors (horizon = goal offset in steps)."""

    def __init__(self, c: DSCache, split_frac=0.9, speed=False, table="e1_train", speed_source="visual", speed_key="vo_speed", dev_split=None):
        z = np.load(CACHE / c.ds / f"{table}.npz")
        self.c = c
        self.rows, self.paths, self.goals, est = z["rows"], z["paths"], z["goals"], z["est"]
        self.mean, self.std, self.ok = e1_evidence(est, c.calib)     # raw (scaled) Expert-1 evidence; the prior learns its own fusion
        self.n_inl = est[:, 4]
        self.speed = speed
        if speed:                                                    # v3: visual speed from the context frames (speed_table)
            rows_all = np.load(CACHE / c.ds / "rows.npz")["rows"]
            hor = (rows_all[self.rows[:, 1], 1] - rows_all[self.rows[:, 0], 1]).astype(np.float64)
            if speed_source == "prior":                               # M-C: dataset speed prior only (carries the horizon)
                spd = c.calib["speed_prior"]
                vh, vs, self.vok = np.full(len(hor), spd["v_mean"]), np.full(len(hor), spd["v_std"]), np.zeros(len(hor), bool)
            elif speed_source in ("speednet", "speednet2"):                          # v24: out-of-fold SpeedNet predictions (trnwm.speednet)
                sn = np.load(CACHE / c.ds / f"{speed_source}_train.npz"); vh, vs = sn["v"], sn["sd"]; self.vok = np.isfinite(vh)
                spd = c.calib["speed_prior"]                           # t < 3: no context, dataset prior with ok = 0
                vh, vs = np.where(self.vok, vh, spd["v_mean"]), np.where(self.vok, vs, spd["v_std"])
            else:
                from .speed_table import load_speed
                vh, vs, self.vok = load_speed(c.ds, "train", c.calib, key=speed_key)   # must match the key used at test time
            self.L_hat, self.L_sd = hor * vh, hor * vs               # expected length to the goal at this item's horizon
        n = len(self.rows)
        perm = np.random.default_rng(0).permutation(n)
        if dev_split:                                                 # v24: no row of a dev recording in training or validation
            rows_all = np.load(CACHE / c.ds / "rows.npz")["rows"]
            perm = perm[~np.isin(rows_all[self.rows[perm, 0], 0], json.load(open(dev_split))[c.ds])]; n = len(perm)
        self.tr, self.va = perm[: int(split_frac * n)], perm[int(split_frac * n):]

    def batch(self, sel, dev):
        c = self.c
        rc, rg = self.rows[sel, 0], self.rows[sel, 1]
        fc = torch.from_numpy(c.feats[rc].astype(np.float32)).to(dev)
        fg = torch.from_numpy(c.feats[rg].astype(np.float32)).to(dev)
        dc = torch.from_numpy(c.depth[rc].astype(np.float32)).to(dev) * c.depth_scale
        dgrid, hgrid = geom_grids(dc, cal_t(c, len(sel), dev))
        T = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)
        g = summary_from_posterior(T(self.mean[sel]), T(self.std[sel]), T(self.ok[sel]), T(self.n_inl[sel]))
        if self.speed:
            g = torch.cat([g, speed_summary(T(self.L_hat[sel]), T(self.L_sd[sel]), T(self.vok[sel]))], -1)
        return (fc, fg, dgrid, hgrid, g), torch.from_numpy(self.paths[sel]).to(dev)


@torch.no_grad()
def validate(model, tables, dev):
    model.eval()
    res = {}
    for tb in tables:
        nll, ade1, ade5 = [], [], []
        for s in range(0, len(tb.va), 256):
            inp, gt = tb.batch(tb.va[s:s + 256], dev)
            logits, mu, logsig = model(*inp)
            nll.append(-model.log_prob(logits, mu, logsig, gt[:, None])[:, 0])
            top = logits.topk(5, 1).indices
            cand = mu.gather(1, top[:, :, None, None].expand(-1, -1, mu.shape[2], 2))
            ade = (cand - gt[:, None]).norm(dim=-1).mean(-1)
            ade1.append(ade[:, 0]); ade5.append(ade.min(1).values)
        res[tb.c.ds] = {"nll": float(torch.cat(nll).mean()), "ade_top1_m": float(torch.cat(ade1).mean()), "minade5_m": float(torch.cat(ade5).mean())}
    model.train()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--anchors", type=int, default=64)
    ap.add_argument("--ds", nargs="+", default=TRAIN_DATASETS)
    ap.add_argument("--out", default=str(RUNS / "prior"))
    ap.add_argument("--speed", action="store_true", help="v3: add the visual-speed summary to the goal input (goal_dim 10)")
    ap.add_argument("--val-every", type=int, default=5000)
    ap.add_argument("--table", default="e1_train", help="hindsight table (e1_train_long for M-C)")
    ap.add_argument("--speed-source", default="visual", choices=["visual", "prior", "speednet", "speednet2"])
    ap.add_argument("--dev-split", default=None, help="v24: json {ds: [trajectory ids]} to leave out")
    ap.add_argument("--seed", type=int, default=0, help="training seed (R2); 0 reproduces the original runs")
    ap.add_argument("--speed-key", default="vo_speed", help="speed calibration for the speed summary; vo_speed_v3 = the v3 prior's inputs (R2)")
    ap.add_argument("--arch", default="conv", choices=["conv", "attn"], help="attn = v25 attention prior (trnwm.prior_attn)")
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tables = [Table(DSCache(d, in_ram=os.environ.get("TRNWM_MMAP") != "1"), speed=a.speed, table=a.table, speed_source=a.speed_source, speed_key=a.speed_key, dev_split=a.dev_split) for d in a.ds]
    print({t.c.ds: (len(t.tr), len(t.va), float(t.ok.mean())) for t in tables}, flush=True)
    pool = np.concatenate([t.paths[t.tr][rng.choice(len(t.tr), min(15000, len(t.tr)), replace=False)] for t in tables])
    anchors = kmeans_paths(pool, a.anchors)
    np.save(out / "anchors.npy", anchors)
    goal_dim = 10 if a.speed else 7
    if a.arch == "attn":
        from .prior_attn import AttnPathPrior
        model = AttnPathPrior(anchors, goal_dim=goal_dim).to(dev)
    else:
        model = PathPrior(anchors, goal_dim=goal_dim).to(dev)
    best = float("inf")
    print(f"prior params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 500) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    log = open(out / "log.jsonl", "a")
    json.dump(vars(a), open(out / "args.json", "w"))
    per = a.bs // len(tables)
    t0 = time.time()
    for step in range(1, a.steps + 1):
        opt.zero_grad(set_to_none=True)
        tot = 0
        for tb in tables:                                   # balanced over datasets / embodiments
            inp, gt = tb.batch(rng.choice(tb.tr, per), dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.arch == "attn"):
                logits, mu, logsig = model(*inp)
            loss = model.nll(logits.float(), mu.float(), logsig.float(), gt)
            (loss / len(tables)).backward()
            tot += loss.item() / len(tables)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 200 == 0:
            rec = {"step": step, "nll": tot, "it_s": step / (time.time() - t0)}
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if step % a.val_every == 0 or step == a.steps:
            ck = {"model": model.state_dict(), "args": vars(a), "step": step, "goal_dim": goal_dim}   # tensors only (safe weights_only load)
            torch.save(ck, out / "prior_last.pt")
            val = validate(model, tables, dev)
            mnll = float(np.mean([v["nll"] for v in val.values()]))
            if mnll < best:                                  # checkpoint selection by mean validation NLL (plan item I7)
                best = mnll; torch.save(ck, out / "prior.pt")
            print("VAL", step, json.dumps(val), f"mean_nll {mnll:.3f} best {best:.3f}", flush=True)
            log.write(json.dumps({"step": step, "val": val, "mean_nll": mnll, "best": best}) + "\n"); log.flush()


if __name__ == "__main__":
    main()
