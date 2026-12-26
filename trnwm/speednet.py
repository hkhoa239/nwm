"""Learned speed from the four context frames (proposal/speednet_v24.md).

SpeedNet sees only the grayscale frames t-3..t at 96x128 (stacked) and predicts the mean speed over the NEXT 8 steps (arc
length / 8, m/step) with a standard deviation; past forward speed and yaw rate are auxiliary targets. It is trained on
training recordings only, never on dev or test recordings. The path prior is trained on out-of-fold predictions.

python -m trnwm.speednet frames              # decode training recordings -> cache/<ds>/ctx96.npy
python -m trnwm.speednet train --fold 0|1|2  # leaves one third of the training recordings out
python -m trnwm.speednet train --fold -1     # all training recordings except dev (used at test time)
python -m trnwm.speednet predict             # cache/<ds>/speednet_train.npz (out of fold), runs/v24/speednet/calib.json
"""
import argparse
import json
import math
import multiprocessing as mp
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CACHE, DATA, RUNS, TRAIN_DATASETS
from .prepare import load_index

OUT = RUNS / "v24" / "speednet"
DEV_SPLIT = RUNS / "v16" / "dev_split.json"
H, W, HOR, NF = 96, 128, 8, 3


def load_gray(ds, name, t):
    im = cv2.imread(str(DATA / ds / str(name) / f"{t}.jpg"), cv2.IMREAD_GRAYSCALE)
    assert im is not None, (ds, name, t)
    return cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)


def _decode(a):
    ds, name, o, L = a
    cv2.setNumThreads(1)
    m = np.load(CACHE / ds / "ctx96.npy", mmap_mode="r+")
    for t in range(L):
        m[o + t] = load_gray(ds, name, t)
    return L


def frames():
    for ds in TRAIN_DATASETS:
        ix = load_index(ds); off = ix["offsets"]; f = CACHE / ds / "ctx96.npy"; t0 = time.time()
        np.lib.format.open_memmap(f, mode="w+", dtype=np.uint8, shape=(int(off[-1]), H, W)).flush()
        jobs = [(ds, str(ix["names"][i]), int(off[i]), int(off[i + 1] - off[i])) for i in np.where(ix["split"] == 0)[0]]
        with mp.get_context("spawn").Pool(12) as p:
            n = sum(p.imap_unordered(_decode, jobs, chunksize=8))
        print(f"[frames] {ds}: {n} frames of {len(jobs)} training recordings in {time.time() - t0:.0f} s", flush=True)


class Block(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.c1 = nn.Conv2d(a, b, 3, 2, 1); self.c2 = nn.Conv2d(b, b, 3, 1, 1); self.c3 = nn.Conv2d(b, b, 3, 1, 1)
        self.n1, self.n2, self.n3 = (nn.GroupNorm(8, b) for _ in range(3))

    def forward(self, x):
        x = F.gelu(self.n1(self.c1(x)))
        return F.gelu(x + self.n3(self.c3(F.gelu(self.n2(self.c2(x))))))


class SpeedNet(nn.Module):
    def __init__(self, ch=(32, 64, 96, 128, 192)):
        super().__init__()
        c = (7,) + tuple(ch)                                   # 4 frames + 3 differences to the current frame
        self.body = nn.Sequential(*[Block(c[i], c[i + 1]) for i in range(len(ch))])
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.1), nn.Linear(ch[-1] * 3 * 4, 256), nn.GELU(), nn.Linear(256, 8))

    def forward(self, x):
        """x (B,4,96,128) float in [0,1] -> future speed mean, log sd (m/step), aux (B,6)"""
        x = (x - x.mean((1, 2, 3), keepdim=True)) / (x.std((1, 2, 3), keepdim=True) + 0.05)
        o = self.head(self.body(torch.cat([x, x[:, :3] - x[:, 3:]], 1))).float()
        return F.softplus(o[:, 0]) * 0.5, o[:, 1].clamp(-5, 1), o[:, 2:]


def folds(ds):
    """fold id per recording: 0..2 for training recordings, -2 dev, -3 test"""
    ix = load_index(ds); dev = json.load(open(DEV_SPLIT))[ds]; dev = dev["trajectories"] if isinstance(dev, dict) else dev
    f = np.full(len(ix["names"]), -3); tr = np.setdiff1d(np.where(ix["split"] == 0)[0], dev); f[dev] = -2
    f[np.random.default_rng(24).permutation(tr)] = np.arange(len(tr)) % NF
    return f


def windows(ds, keep):
    """global index of frame t, future mean speed, and aux targets for all windows of the recordings in `keep`"""
    ix = load_index(ds); off = ix["offsets"]; P, Y = ix["positions"], ix["yaw"]
    s = np.r_[np.linalg.norm(np.diff(P, axis=0), axis=1), 0]; c = np.r_[0, np.cumsum(s)]        # c[b]-c[a]: arc length a->b
    g = np.concatenate([np.arange(off[i] + 3, off[i + 1] - HOR) for i in np.where(keep)[0] if off[i + 1] - off[i] > HOR + 3])
    dy = lambda a: np.arctan2(np.sin(Y[a + 1] - Y[a]), np.cos(Y[a + 1] - Y[a]))
    aux = np.stack([s[g - 3], s[g - 2], s[g - 1], dy(g - 3), dy(g - 2), dy(g - 1)], 1)
    return g, ((c[g + HOR] - c[g]) / HOR).astype(np.float32), aux.astype(np.float32)


def stack(m, g):
    return torch.from_numpy(np.stack([m[g - 3], m[g - 2], m[g - 1], m[g]], 1))


def train(fold, steps, bs, seed=0, lr=1e-3):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); dev = "cuda"
    data = []
    for ds in TRAIN_DATASETS:
        f = folds(ds); keep = (f >= 0) & (f != fold); g, v, aux = windows(ds, keep)
        data.append((np.load(CACHE / ds / "ctx96.npy", mmap_mode="r"), g, v, aux, float(v.std())))
        print(f"[train] fold {fold} {ds}: {keep.sum()} recordings, {len(g)} windows", flush=True)
    net = SpeedNet().to(dev); print(f"params {sum(p.numel() for p in net.parameters()) / 1e6:.2f} M", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.05)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, s / 500) * 0.5 * (1 + math.cos(math.pi * s / steps)))
    per = bs // len(data); t0 = time.time(); run = np.zeros(2)
    from concurrent.futures import ThreadPoolExecutor
    pool = ThreadPoolExecutor(6)
    draw = lambda: [(k, np.sort(rng.integers(0, len(d[1]), per))) for k, d in enumerate(data)]
    def make(sel):
        return (torch.cat([stack(data[k][0], data[k][1][j]) for k, j in sel]), torch.cat([torch.from_numpy(data[k][2][j]) for k, j in sel]),
                torch.cat([torch.from_numpy(data[k][3][j]) for k, j in sel]), torch.cat([torch.full((per,), data[k][4]) for k, _ in sel]))
    q = [pool.submit(make, draw()) for _ in range(8)]
    for step in range(1, steps + 1):
        x, v, aux, sc = q.pop(0).result(); q.append(pool.submit(make, draw()))
        x, v, aux, sc = (a.to(dev, non_blocking=True) for a in (x, v, aux, sc)); x = x.float() / 255
        B = len(x); fl = torch.rand(B, device=dev) < 0.5                       # mirror: yaw rates change sign
        x = torch.where(fl[:, None, None, None], x.flip(-1), x); aux[:, 3:] = torch.where(fl[:, None], -aux[:, 3:], aux[:, 3:])
        x = (x.clamp(1e-3, 1) ** torch.exp(0.3 * torch.randn(B, 1, 1, 1, device=dev))) * (1 + 0.05 * torch.randn(B, 4, 1, 1, device=dev))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            mu, ls, a = net(x)
        nll = 0.5 * ((v - mu) / ls.exp()) ** 2 + ls
        nll = (nll * (ls.exp() / sc).detach().clamp(0.05, 2) ** 0.5).mean()       # beta-NLL: keeps hard samples in play
        al = ((a[:, :3] - aux[:, :3]).abs() / sc[:, None]).mean() + ((a[:, 3:] - aux[:, 3:]).abs() / 0.1).mean()
        loss = nll + 0.3 * al
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        if step % 500 == 0 or step == 100:
            print(json.dumps({"step": step, "nll": round(nll.item(), 3), "aux": round(al.item(), 3), "it_s": round(step / (time.time() - t0), 1)}), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"model": net.state_dict(), "fold": fold, "steps": steps, "bs": bs, "seed": seed}, OUT / f"speednet_f{fold}.pt")


def load_net(fold):
    n = SpeedNet().cuda().eval(); n.load_state_dict(torch.load(OUT / f"speednet_f{fold}.pt", map_location="cuda", weights_only=True)["model"]); return n


@torch.no_grad()
def infer(net, get, n, bs=512):
    """mean of the prediction and that of the mirrored frames"""
    M, S = [], []
    for a in range(0, n, bs):
        x = get(slice(a, a + bs)).cuda().float() / 255
        m1, s1, _ = net(x); m2, s2, _ = net(x.flip(-1)); M.append((m1 + m2) / 2); S.append(((s1 + s2) / 2).exp())
    return torch.cat(M).cpu().numpy(), torch.cat(S).cpu().numpy()


def items_speed(ds, names, ts, net=None, cal=None):
    """(v_hat, v_sd, ok) for run_cfg, from the raw context frames of arbitrary items"""
    net = net or load_net(-1); cal = cal or json.load(open(OUT / "calib.json"))
    X = torch.from_numpy(np.stack([np.stack([load_gray(ds, n, int(t) - k) for k in (3, 2, 1, 0)]) for n, t in zip(names, ts)]))
    m, s = infer(net, lambda sl: X[sl], len(X))
    k = cal[ds]["sd_scale"] if ds in cal else float(np.mean([c["sd_scale"] for c in cal.values()]))
    return m.astype(np.float64), np.maximum(s * k, 1e-3).astype(np.float64), np.ones(len(m), bool)


def predict():
    nets = [load_net(k) for k in range(NF)]; cal = {}
    for ds in TRAIN_DATASETS:
        f = folds(ds); m = np.load(CACHE / ds / "ctx96.npy", mmap_mode="r"); ix = load_index(ds)
        z = np.load(CACHE / ds / "e1_train.npz"); ra = np.load(CACHE / ds / "rows.npz")["rows"]; cur = ra[z["rows"][:, 0]]
        g = ix["offsets"][cur[:, 0]] + cur[:, 1]; v = np.full(len(g), np.nan); sd = np.full(len(g), np.nan); res = []
        for k in range(NF):
            j = np.where((f[cur[:, 0]] == k) & (cur[:, 1] >= 3))[0]; v[j], sd[j] = infer(nets[k], lambda s: stack(m, g[j[s]]), len(j))
            wg, wv, _ = windows(ds, f == k); q = np.random.default_rng(k).permutation(len(wg))[:6000]; a, b = infer(nets[k], lambda s: stack(m, wg[q[s]]), len(q)); res.append((wv[q], a, b))
        gt, a, b = (np.concatenate(x) for x in zip(*res)); zz = (gt - a) / b
        cal[ds] = {"sd_scale": float(np.sqrt(np.mean(zz ** 2))), "oof_mae": float(np.abs(gt - a).mean()), "oof_r2": float(1 - np.mean((gt - a) ** 2) / gt.var()),
                   "constant_mae": float(np.abs(gt - np.median(gt)).mean())}
        np.savez(CACHE / ds / "speednet_train.npz", v=v, sd=np.maximum(sd * cal[ds]["sd_scale"], 1e-3)); print(ds, cal[ds], "rows without estimate (dev or t<3):", int(np.isnan(v).sum()), flush=True)
    json.dump(cal, open(OUT / "calib.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["frames", "train", "predict"])
    ap.add_argument("--fold", type=int, default=-1); ap.add_argument("--steps", type=int, default=12000); ap.add_argument("--bs", type=int, default=256)
    a = ap.parse_args()
    {"frames": frames, "predict": predict, "train": lambda: train(a.fold, a.steps, a.bs)}[a.cmd]()
