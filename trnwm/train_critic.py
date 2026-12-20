"""Train an M-B critic variant (norender | render | transport). Same seed => identical batches and negatives across
variants. Training part (90%) of e1_train on the 4 training datasets; held-out 10% (horizon 8) for validation.

TRNWM_MMAP=1 python -m trnwm.train_critic --mode render --out runs/v5/critic_render
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import CACHE, RUNS, TRAIN_DATASETS
from .critic import Critic, negatives, render
from .data import DSCache
from .eval_offline import load_models
from .valset import val_indices


class Pairs:
    def __init__(self, ds, table="e1_train"):
        self.c = DSCache(ds, in_ram=os.environ.get("TRNWM_MMAP") != "1")
        z = np.load(CACHE / ds / f"{table}.npz")
        self.rows, self.goals = z["rows"], z["goals"]
        n = len(self.rows); perm = np.random.default_rng(0).permutation(n)
        self.tr = perm[: int(0.9 * n)]                         # same split as train_prior.Table
        if table == "e1_train":
            _, _, self.va = val_indices(ds, 400)
        else:                                                  # M-C: first 400 of the held-out 10% (mixed horizons)
            self.va = perm[int(0.9 * n):][:400]

    def batch(self, sel, dev):
        c = self.c; B = len(sel)
        fc = torch.stack([c.frame(int(r))[0] for r in self.rows[sel, 0]]).to(dev)
        dc = torch.stack([c.frame(int(r))[1] for r in self.rows[sel, 0]]).to(dev)
        fg = torch.stack([c.frame(int(r))[0] for r in self.rows[sel, 1]]).to(dev)
        cal = (c.K[None].expand(B, -1).to(dev), torch.full((B,), c.h * c.depth_scale, device=dev), torch.full((B,), c.pitch, device=dev))
        return fc, dc, fg, cal, torch.as_tensor(self.goals[sel], dtype=torch.float32, device=dev)


def forward(critic, residual, fc, dc, fg, cal, ends):
    if critic.mode == "norender":
        return critic(fc, fg, ends)
    rend, cover = render(fc, dc, cal, ends, residual if critic.mode == "render" else None)
    return critic(fc, fg, ends, rend, cover)


@torch.no_grad()
def validate(critic, residual, tables, dev, scale_dist=False):
    critic.eval()
    out = {}
    for tb in tables:
        gen = torch.Generator(device=dev).manual_seed(123)
        loss, acc, pw = [], [], {"cross": [], "yaw": [], "along": [], "mix": []}
        for s in range(0, len(tb.va), 50):
            fc, dc, fg, cal, goal = tb.batch(tb.va[s:s + 50], dev)
            ends = negatives(goal, gen, scale_dist=scale_dist)
            lg = forward(critic, residual, fc, dc, fg, cal, ends).float()
            loss.append(F.cross_entropy(lg, torch.zeros(len(lg), dtype=torch.long, device=dev), reduction="none"))
            acc.append((lg.argmax(1) == 0).float())
            groups = {"cross": slice(1, 6), "yaw": slice(6, 11), "along": slice(11, 14), "mix": slice(14, 16)}
            for g, sl in groups.items():
                pw[g].append((lg[:, :1] > lg[:, sl]).float().mean(1))
        out[tb.c.ds] = {"loss": float(torch.cat(loss).mean()), "top1": float(torch.cat(acc).mean()),
                        **{f"pairwise_{g}": float(torch.cat(v).mean()) for g, v in pw.items()}}
    critic.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["norender", "render", "transport"])
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--per-ds", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--out", required=True)
    ap.add_argument("--table", default="e1_train")
    ap.add_argument("--scale-neg", action="store_true", help="M-C: scale translational negatives by goal distance")
    ap.add_argument("--seed", type=int, default=0, help="training seed (R2); 0 reproduces the original runs")
    ap.add_argument("--residual", default=str(RUNS / "v2" / "residual" / "residual.pt"), help="frozen residual (same training seed)")
    a = ap.parse_args()
    dev = "cuda"
    torch.manual_seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    residual, _ = load_models(a.residual, None, dev)
    for p in residual.parameters():
        p.requires_grad_(False)
    tables = [Pairs(d, a.table) for d in TRAIN_DATASETS]
    critic = Critic(a.mode).to(dev)
    print(f"[critic {a.mode}] params {sum(p.numel() for p in critic.parameters()) / 1e6:.2f} M", flush=True)
    opt = torch.optim.AdamW(critic.parameters(), lr=a.lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 300) * 0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)))
    rng = np.random.default_rng(a.seed)                             # identical batches across variants (same seed)
    gen = torch.Generator(device=dev).manual_seed(a.seed)           # identical negatives across variants (same seed)
    best = float("inf"); log = open(out / "log.jsonl", "a"); t0 = time.time()
    json.dump(vars(a), open(out / "args.json", "w"))
    for step in range(1, a.steps + 1):
        opt.zero_grad(set_to_none=True); tot = 0.0
        for tb in tables:
            fc, dc, fg, cal, goal = tb.batch(rng.choice(tb.tr, a.per_ds), dev)
            ends = negatives(goal, gen, scale_dist=a.scale_neg)
            lg = forward(critic, residual, fc, dc, fg, cal, ends)
            loss = F.cross_entropy(lg.float(), torch.zeros(len(lg), dtype=torch.long, device=dev))
            (loss / len(tables)).backward(); tot += loss.item() / len(tables)
        torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
        opt.step(); sched.step()
        if step % 200 == 0:
            rec = {"step": step, "loss": tot, "it_s": step / (time.time() - t0)}
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if step % a.val_every == 0 or step == a.steps:
            val = validate(critic, residual, tables, dev, a.scale_neg)
            m = float(np.mean([v["loss"] for v in val.values()]))
            if m < best:
                best = m
                torch.save({"model": critic.state_dict(), "mode": a.mode, "step": step, "val": val}, out / "critic.pt")
            print("VAL", step, json.dumps({k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in val.items()}), f"mean_loss {m:.3f} best {best:.3f}", flush=True)
            log.write(json.dumps({"step": step, "val": val, "mean_loss": m}) + "\n"); log.flush()


if __name__ == "__main__":
    main()
