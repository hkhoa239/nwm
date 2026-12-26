"""v30 travel speed from context frames + goal image (proposal/goal_speed_v30.md).

python -m trnwm.goalspeed train --name goal --fold 0      # runs/v30/goal_f0.pt
python -m trnwm.goalspeed train --name nogoal --fold 0 --nogoal
python -m trnwm.goalspeed check goal nogoal               # held-out fold 0
"""
import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CACHE, METRIC_WAYPOINT_SPACING, RUNS, TRAIN_DATASETS
from .prepare import load_calib, load_index
from .speednet import Block, folds, stack
from .speednet2 import BINS, Data

OUT = RUNS / "v30"


def pool_depth(d):
    """(B,48,64) metric depth, 0 = invalid -> (B,12,16) mean log depth over valid pixels, validity"""
    m = (d > 0).float(); l = torch.log(d.clamp(.1, 80)) * m; a = F.avg_pool2d(l[:, None], 4)[:, 0]; w = F.avg_pool2d(m[:, None], 4)[:, 0]
    return a / w.clamp(min=1e-3), (w > .25).float()


class GoalSpeed(nn.Module):
    def __init__(self, goal=True, ch=(32, 64, 96, 128, 192)):
        super().__init__(); self.goal = goal; c = (8,) + tuple(ch)
        self.body = nn.Sequential(*[Block(c[i], c[i + 1]) for i in range(5)])
        self.past = nn.Sequential(nn.Flatten(), nn.Dropout(.1), nn.Linear(192 * 12, 256), nn.GELU(), nn.Linear(256, 6))
        if goal:
            self.lt = nn.Parameter(torch.tensor([math.log(10.), math.log(30.)])); self.corr = nn.Conv2d(192, 48, 1)
            self.match = nn.Sequential(Block(48 + 18, 128), nn.Dropout2d(.05), Block(128, 192))
            y, x = torch.meshgrid(torch.linspace(-1, 1, 12), torch.linspace(-1, 1, 16), indexing="ij"); self.register_buffer("xy", torch.stack([x, y], -1).reshape(-1, 2), persistent=False)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(.1), nn.Linear(192 * 12 * (2 if goal else 1) + 1, 256), nn.GELU(), nn.Linear(256, 2))

    def forward(self, x, d, fc=None, fg=None, dg=None):
        x = (x - x.mean((1, 2, 3), keepdim=True)) / (x.std((1, 2, 3), keepdim=True) + .05); B = len(x)
        h = self.body(torch.cat([x, x[:, :3] - x[:, 3:], F.interpolate(torch.log1p(d.clamp(0, 80))[:, None] - 1.5, size=x.shape[-2:], mode="nearest")], 1)); p = self.past(h).float(); past = F.softplus(p[:, :3]) * .5
        cur = past.mean(1); z = [h.flatten(1), cur[:, None].detach()]
        if self.goal:
            a = F.normalize(fc.float().flatten(2), dim=1).transpose(1, 2); b = F.normalize(fg.float().flatten(2), dim=1); C = a @ b; (lc, vc), (lg, vg) = pool_depth(d), pool_depth(dg); lg, vg = lg.flatten(1), vg.flatten(1); f = []
            for t in self.lt.exp():
                w = torch.softmax(C * t, -1); u = w @ self.xy; wv = w * vg[:, None]; o = wv.sum(-1); ld = (wv @ lg[..., None])[..., 0] / o.clamp(min=1e-3)
                f += [u - self.xy, ((ld - lc.flatten(1)) * vc.flatten(1))[..., None], ((ld.exp() - lc.flatten(1).exp()).clamp(-5, 5) * vc.flatten(1))[..., None] / 2, o[..., None], (w * C).sum(-1, keepdim=True)]
            f += [C.max(-1, keepdim=True)[0], C.max(1)[0][..., None], lc.flatten(1)[..., None] - 1.5, vc.flatten(1)[..., None], self.xy.expand(B, -1, -1)]
            f = torch.cat(f, -1).transpose(1, 2)
            g = torch.cat([self.corr(C.transpose(1, 2).reshape(B, 192, 12, 16)), f.reshape(B, -1, 12, 16)], 1); z.insert(1, self.match(g).flatten(1))
        o = self.head(torch.cat(z, 1)).float(); return F.softplus(cur + .3 * o[:, 0], beta=20), o[:, 1].clamp(-5, 1), past, p[:, 3:]


class Pairs(Data):
    """Data windows whose goal frame (t+8) is cached as well"""
    def __init__(self, ds, keep):
        super().__init__(ds, keep); ix = load_index(ds); rows = np.load(CACHE / ds / "rows.npz")["rows"]; r = np.full(int(ix["offsets"][-1]), -1); r[ix["offsets"][rows[:, 0]] + rows[:, 1]] = np.arange(len(rows))
        self.q = r[self.g + 8]; assert (self.q >= 0).all(); self.f = np.load(CACHE / ds / "feats.npy", mmap_mode="r")
    def get(self, j, goal=True):
        dep = lambda q: torch.from_numpy(np.nan_to_num(np.stack([self.d[k] for k in q]).astype(np.float32), posinf=0) * np.float32(self.s))
        x = [self.frames(j), dep(self.r[j])]
        return x + ([torch.from_numpy(np.stack([self.f[k] for k in self.r[j]])), torch.from_numpy(np.stack([self.f[k] for k in self.q[j]])), dep(self.q[j])] if goal else [])


def train(a):
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); goal = not a.nogoal; D = []
    for ds in TRAIN_DATASETS: f = folds(ds); D.append(Pairs(ds, (f >= 0) & (f != a.fold)))
    net = GoalSpeed(goal).cuda(); print("params", sum(p.numel() for p in net.parameters()) / 1e6, "pairs", [len(d.g) for d in D], flush=True); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 500) * .5 * (1 + math.cos(math.pi * s / a.steps))); per = a.bs // 4; pool = ThreadPoolExecutor(6)
    def make(S):
        P = [d.get(j, goal) for d, j in zip(D, S)]; return [torch.cat(x) for x in zip(*P)], torch.from_numpy(np.concatenate([d.v[j] for d, j in zip(D, S)])), torch.from_numpy(np.concatenate([d.aux[j] for d, j in zip(D, S)])), torch.tensor(np.repeat([d.sc for d in D], per), dtype=torch.float32)
    draw = lambda: [np.sort(d.draw(rng, per, True)) for d in D]; q = [pool.submit(make, draw()) for _ in range(8)]; t0 = time.time()
    for step in range(1, a.steps + 1):
        X, v, aux, sc = q.pop(0).result(); q.append(pool.submit(make, draw())); X = [t.cuda(non_blocking=True) for t in X]; v, aux, sc = v.cuda(), aux.cuda(), sc.cuda(); X[0] = X[0].float() / 255; B = len(v)
        fl = torch.rand(B, device="cuda") < .5; X = [torch.where(fl.view(-1, *[1] * (t.dim() - 1)), t.flip(-1), t) for t in X]; aux[:, 3:] = torch.where(fl[:, None], -aux[:, 3:], aux[:, 3:])
        X[0] = (X[0].clamp(1e-3, 1) ** torch.exp(.3 * torch.randn(B, 1, 1, 1, device="cuda"))) * (1 + .05 * torch.randn(B, 4, 1, 1, device="cuda"))
        with torch.autocast("cuda", dtype=torch.bfloat16): mu, ls, past, yaw = net(*X)
        nll = .5 * ((v - mu) / ls.exp()) ** 2 + ls; nll = (nll * (ls.exp() / sc).detach().clamp(.05, 2) ** .5).mean(); lp = ((past - aux[:, :3]).abs() / sc[:, None]).mean()
        loss = nll + lp + .3 * ((yaw - aux[:, 3:]).abs() / .1).mean(); opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
        if step % 500 == 0 or step in (50, 100): print(json.dumps({"step": step, "nll": round(nll.item(), 3), "past": round(lp.item(), 3), "mae": round(((mu - v).abs() / sc).mean().item(), 3), "it_s": round(step / (time.time() - t0), 1)}), flush=True)
    torch.save({"model": net.state_dict(), "goal": goal, "args": vars(a)}, OUT / f"{a.name}_f{a.fold}.pt")


def load(name, fold): c = torch.load(OUT / f"{name}_f{fold}.pt", map_location="cuda", weights_only=True); n = GoalSpeed(c["goal"]).cuda().eval(); n.load_state_dict(c["model"]); return n


@torch.no_grad()
def infer(net, get, n, bs=256):
    M, S, P = [], [], []
    for a in range(0, n, bs):
        X = [t.cuda() for t in get(slice(a, a + bs))]; X[0] = X[0].float() / 255
        r = [net(*x) for x in (X, [t.flip(-1) for t in X])]; M.append((r[0][0] + r[1][0]) / 2); S.append(((r[0][1] + r[1][1]) / 2).exp()); P.append((r[0][2] + r[1][2]) / 2)
    return tuple(torch.cat(x).cpu().numpy() for x in (M, S, P))


def check(names):
    res = {}
    for ds in TRAIN_DATASETS:
        D = Pairs(ds, folds(ds) == 0); u = METRIC_WAYPOINT_SPACING[ds]; rng = np.random.default_rng(0); n = np.bincount(D.b); j = np.sort(np.concatenate([rng.permutation(np.where(D.b == k)[0])[:800] for k in range(len(n)) if n[k]])); w = (n / np.maximum(np.bincount(D.b[j], minlength=len(n)), 1))[D.b[j]]; gt = D.v[j] / u; now = D.aux[j, :3].mean(1) / u
        ids, k = np.unique(D.traj[j], return_inverse=True); bt = rng.integers(0, len(ids), (2000, len(ids))); E = {"TRUE current speed": np.abs(now - gt)}
        for nm in names:
            net = load(nm, 0); m, s, p = infer(net, lambda sl: D.get(j[sl], net.goal), len(j)); E[nm] = np.abs(m / u - gt)
        ch = np.abs(now - gt) > .3
        for nm, e in E.items():
            r = {t: float(np.average(e[q], weights=w[q])) if q.any() else None for t, q in (("all", gt > -1), ("slow", gt < .6), ("speed changes >.3", ch))}
            if nm == names[0]:
                for t, q in (("all", gt > -1), ("slow", gt < .6)): d = (e - E[names[1]]) * w * q; a = np.bincount(k, d)[bt].sum(1) / np.maximum(np.bincount(k, w * q)[bt].sum(1), 1e-9); r[t + " diff vs " + names[1]] = np.percentile(a, [2.5, 97.5]).round(4).tolist()
            res[f"{ds} {nm}"] = r; print(f"{ds:7s}{nm:20s}", {a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items()}, flush=True)
    json.dump(res, open(OUT / "check_fold0.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["train", "check"]); ap.add_argument("names", nargs="*"); ap.add_argument("--name"); ap.add_argument("--fold", type=int, default=0); ap.add_argument("--steps", type=int, default=10000); ap.add_argument("--bs", type=int, default=256); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--nogoal", action="store_true")
    a = ap.parse_args(); OUT.mkdir(parents=True, exist_ok=True); train(a) if a.cmd == "train" else check(a.names)
