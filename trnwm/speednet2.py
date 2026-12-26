"""v26 speed network (proposal/speed_v26.md): SpeedNet with three optional changes against overestimating slow robots.

  --balance   sample windows by inverse square root of how common their speed is (per dataset)
  --residual  future speed = mean of the predicted past step lengths + a learned change; past steps weigh 1.0 in the loss instead of 0.3
  --depth     current MoGe metric depth as an input (image motion x depth = metric motion)

python -m trnwm.speednet2 train --name N --fold F [flags]     # runs/v26/N_fF.pt
python -m trnwm.speednet2 check NAMES...                       # held-out fold 0, by true speed (training recordings only)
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
from .speednet import H, W, Block, folds, load_gray, stack, windows

OUT = RUNS / "v26"
BINS = np.array([0, .2, .4, .6, .8, 1., 1.2, 1.5, 2., 1e9])                    # true future speed, dataset steps per step


class SpeedNet2(nn.Module):
    def __init__(self, residual=False, depth=False, ch=(32, 64, 96, 128, 192)):
        super().__init__()
        self.residual, self.depth = residual, depth; c = (7 + int(depth),) + tuple(ch)
        self.body = nn.Sequential(*[Block(c[i], c[i + 1]) for i in range(len(ch))])
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.1), nn.Linear(ch[-1] * 12, 256), nn.GELU(), nn.Linear(256, 8))

    def forward(self, x, d=None):
        """x (B,4,96,128) in [0,1]; d (B,48,64) metric depth, 0 = invalid -> future mean speed, log sd, past steps (B,3), yaw rates (B,3)"""
        x = (x - x.mean((1, 2, 3), keepdim=True)) / (x.std((1, 2, 3), keepdim=True) + 0.05)
        i = [x, x[:, :3] - x[:, 3:]]
        if self.depth: i.append(F.interpolate(torch.log1p(d.clamp(0, 80))[:, None] - 1.5, size=(H, W), mode="nearest"))
        o = self.head(self.body(torch.cat(i, 1))).float()
        past = F.softplus(o[:, 2:5]) * 0.5 if self.residual else o[:, 2:5]
        mu = F.softplus(past.mean(1) + 0.3 * o[:, 0], beta=20) if self.residual else F.softplus(o[:, 0]) * 0.5
        return mu, o[:, 1].clamp(-5, 1), past, o[:, 5:]


class Data:
    """windows whose current frame has cached depth, so every variant trains and is checked on the same windows"""
    def __init__(self, ds, keep):
        ix = load_index(ds); off = ix["offsets"]; rows = np.load(CACHE / ds / "rows.npz")["rows"]; r = np.full(int(off[-1]), -1); r[off[rows[:, 0]] + rows[:, 1]] = np.arange(len(rows))
        g, v, aux = windows(ds, keep); ok = r[g] >= 0; self.ds, self.g, self.v, self.aux, self.r = ds, g[ok], v[ok], aux[ok], r[g[ok]]
        self.m = np.load(CACHE / ds / "ctx96.npy", mmap_mode="r"); self.d = np.load(CACHE / ds / "depth.npy", mmap_mode="r"); self.s = load_calib(ds)["depth_scale"]
        b = np.digitize(self.v / METRIC_WAYPOINT_SPACING[ds], BINS) - 1; n = np.bincount(b, minlength=len(BINS)); w = n[b] ** -0.5; self.p = np.cumsum(w / w.sum()); self.b = b
        self.traj = np.searchsorted(off, self.g, side="right") - 1; self.sc = float(self.v.std())

    def draw(self, rng, n, balance): return np.minimum(np.searchsorted(self.p, rng.random(n)), len(self.g) - 1) if balance else rng.integers(0, len(self.g), n)
    def frames(self, j): return stack(self.m, self.g[j])
    def depth(self, j): return torch.from_numpy(np.nan_to_num(np.stack([self.d[k] for k in self.r[j]]).astype(np.float32), posinf=0) * self.s)


def train(a):
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); D = []
    for ds in TRAIN_DATASETS:
        f = folds(ds); D.append(Data(ds, (f >= 0) & (f != a.fold)))
    net = SpeedNet2(a.residual, a.depth).cuda(); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.05)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 500) * 0.5 * (1 + math.cos(math.pi * s / a.steps)))
    pool = ThreadPoolExecutor(5); per = a.bs // len(D); draw = lambda: [np.sort(d.draw(rng, per, a.balance)) for d in D]
    make = lambda S: tuple(torch.cat(x) for x in zip(*[(d.frames(j), d.depth(j), torch.from_numpy(d.v[j]), torch.from_numpy(d.aux[j]), torch.full((per,), d.sc)) for d, j in zip(D, S)]))
    q = [pool.submit(make, draw()) for _ in range(6)]; t0 = time.time()
    for step in range(1, a.steps + 1):
        x, dp, v, aux, sc = (t.cuda(non_blocking=True) for t in q.pop(0).result()); q.append(pool.submit(make, draw())); x = x.float() / 255; B = len(x)
        fl = torch.rand(B, device="cuda") < 0.5; x = torch.where(fl[:, None, None, None], x.flip(-1), x); dp = torch.where(fl[:, None, None], dp.flip(-1), dp); aux[:, 3:] = torch.where(fl[:, None], -aux[:, 3:], aux[:, 3:])
        x = (x.clamp(1e-3, 1) ** torch.exp(0.3 * torch.randn(B, 1, 1, 1, device="cuda"))) * (1 + 0.05 * torch.randn(B, 4, 1, 1, device="cuda"))
        with torch.autocast("cuda", dtype=torch.bfloat16): mu, ls, past, yaw = net(x, dp)
        nll = 0.5 * ((v - mu) / ls.exp()) ** 2 + ls; nll = (nll * (ls.exp() / sc).detach().clamp(0.05, 2) ** 0.5).mean()
        lp = ((past - aux[:, :3]).abs() / sc[:, None]).mean(); loss = nll + (1.0 if a.residual else 0.3) * lp + 0.3 * ((yaw - aux[:, 3:]).abs() / 0.1).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if step % 500 == 0 or step == 100: print(json.dumps({"step": step, "nll": round(nll.item(), 3), "past": round(lp.item(), 3), "it_s": round(step / (time.time() - t0), 1)}), flush=True)
    OUT.mkdir(parents=True, exist_ok=True); torch.save({"model": net.state_dict(), "args": vars(a)}, OUT / f"{a.name}_f{a.fold}.pt")


def load_net(name, fold):
    c = torch.load(OUT / f"{name}_f{fold}.pt", map_location="cuda", weights_only=True); n = SpeedNet2(c["args"]["residual"], c["args"]["depth"]).cuda().eval(); n.load_state_dict(c["model"]); return n


@torch.no_grad()
def infer(net, get, n, bs=256):
    """get(slice) -> frames uint8, depth; average with the mirrored view"""
    M, S = [], []
    for a in range(0, n, bs):
        x, d = get(slice(a, a + bs)); x = x.cuda().float() / 255; d = d.cuda(); m1, s1, *_ = net(x, d); m2, s2, *_ = net(x.flip(-1), d.flip(-1)); M.append((m1 + m2) / 2); S.append(((s1 + s2) / 2).exp())
    return torch.cat(M).cpu().numpy(), torch.cat(S).cpu().numpy()


def check(names):
    from .eval_simple import boot_draws, ci
    res = {}
    for ds in TRAIN_DATASETS:
        D = Data(ds, folds(ds) == 0); u = METRIC_WAYPOINT_SPACING[ds]; rng = np.random.default_rng(0); n = np.bincount(D.b)
        j = np.sort(np.concatenate([rng.permutation(np.where(D.b == k)[0])[:1500] for k in range(len(n)) if n[k]])); w = (n / np.maximum(np.bincount(D.b[j], minlength=len(n)), 1))[D.b[j]]; gt = D.v[j] / u; E = {}
        for nm in names:
            m, s = infer(load_net(nm, 0), lambda sl: (D.frames(j[sl]), D.depth(j[sl])), len(j)); m = m / u; e = np.abs(m - gt); E[nm] = e; slow = gt < 0.6
            r = {"mae": float(np.average(e, weights=w)), "mae_slow": float(np.average(e[slow], weights=w[slow])) if slow.any() else None, "bias_slow": float(np.average((m - gt)[slow], weights=w[slow])) if slow.any() else None,
                 "mae_bins": [round(float(e[D.b[j] == k].mean()), 3) for k in range(len(n)) if n[k]]}
            if slow.any() and nm != names[0]: d = (e - E[names[0]])[slow]; r["slow_minus_" + names[0]] = [float(d.mean()), *map(float, ci(boot_draws(d, D.traj[j][slow])))]
            res[f"{ds} {nm}"] = r; print(f"{ds:7s}{nm:10s}", {k: ([round(x, 3) for x in v] if isinstance(v, list) else v and round(v, 3)) for k, v in r.items()}, flush=True)
    json.dump(res, open(OUT / "check_fold0.json", "w"), indent=1)


def predict(name):
    """out-of-fold speeds for the path prior's training items -> cache/<ds>/speednet2_train.npz; sd scale -> runs/v26/calib.json (v24 recipe)"""
    nets = [load_net(name, k) for k in range(3)]; cal = {}
    for ds in TRAIN_DATASETS:
        f = folds(ds); off = load_index(ds)["offsets"]; z = np.load(CACHE / ds / "e1_train.npz"); cr = z["rows"][:, 0]; cur = np.load(CACHE / ds / "rows.npz")["rows"][cr]; g = off[cur[:, 0]] + cur[:, 1]
        v = np.full(len(g), np.nan); sd = np.full(len(g), np.nan); zs = []; A = Data(ds, f >= 0)
        dep = lambda q: torch.from_numpy(np.nan_to_num(np.stack([A.d[k] for k in q]).astype(np.float32), posinf=0) * A.s)
        for k in range(3):
            j = np.where((f[cur[:, 0]] == k) & (cur[:, 1] >= 3))[0]; v[j], sd[j] = infer(nets[k], lambda sl: (stack(A.m, g[j[sl]]), dep(cr[j[sl]])), len(j))
            D = Data(ds, f == k); q = np.sort(np.random.default_rng(k).permutation(len(D.g))[:6000]); a, b = infer(nets[k], lambda sl: (D.frames(q[sl]), D.depth(q[sl])), len(q)); zs.append((D.v[q] - a) / b)
        c = float(np.sqrt(np.mean(np.concatenate(zs) ** 2))); cal[ds] = {"sd_scale": c}; np.savez(CACHE / ds / "speednet2_train.npz", v=v, sd=np.maximum(sd * c, 1e-3)); print(ds, cal[ds], "without estimate", int(np.isnan(v).sum()), flush=True)
    cal["name"] = name; json.dump(cal, open(OUT / "calib.json", "w"), indent=1)


def items_speed2(ds, z, fold=-1):
    """(v_hat, v_sd, ok) for run_cfg; z needs names, t, depth_c (item-cache format, unscaled depth)"""
    cal = json.load(open(OUT / "calib.json")); s = load_calib(ds)["depth_scale"]; k = cal[ds]["sd_scale"] if ds in cal else float(np.mean([c["sd_scale"] for c in cal.values() if isinstance(c, dict)]))
    X = torch.from_numpy(np.stack([np.stack([load_gray(ds, n, int(t) - q) for q in (3, 2, 1, 0)]) for n, t in zip(z["names"], z["t"])])); d = torch.from_numpy(np.nan_to_num(np.asarray(z["depth_c"], np.float32), posinf=0) * s)
    m, sd = infer(load_net(cal["name"], fold), lambda sl: (X[sl], d[sl]), len(X)); return m.astype(np.float64), np.maximum(sd * k, 1e-3).astype(np.float64), np.ones(len(m), bool)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["train", "check", "predict"]); ap.add_argument("names", nargs="*"); ap.add_argument("--name"); ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--steps", type=int, default=12000); ap.add_argument("--bs", type=int, default=256); ap.add_argument("--seed", type=int, default=0)
    for f in ("balance", "residual", "depth"): ap.add_argument("--" + f, action="store_true")
    a = ap.parse_args(); {"train": lambda: train(a), "check": lambda: check(a.names), "predict": lambda: predict(a.names[0])}[a.cmd]()
