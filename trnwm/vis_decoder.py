"""Visualization-only decoder: frozen DINOv2-PCA features (128 x 12 x 16) -> RGB (96 x 128, rectified camera).

Used ONLY to render feature-space predictions as images for the paper's qualitative figure (as DINO-WM does). It is not
part of TR-NWM, is not used by any planner or metric, and does not change any reported number.
Training data: cached frames of TRAINING trajectories only (split 0) of the four training datasets; images are rectified
exactly as for the feature cache (camera.rectifier). Monitoring: held-out test-trajectory frames (split 1).
Loss: L1 + 0.5 x distance between channel-normalised AlexNet features (LPIPS backbone, no learned weights).

python -m trnwm.vis_decoder train      ->  runs/v15/vis_decoder/decoder.pt, log.json
"""
import json
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from .config import DATA, RUNS, TRAIN_DATASETS
from .data import DSCache

OUT = RUNS / "v15" / "vis_decoder"
H_OUT, W_OUT = 96, 128
DEV = "cuda"


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.b = nn.Sequential(nn.GroupNorm(8, c), nn.GELU(), nn.Conv2d(c, c, 3, padding=1), nn.GroupNorm(8, c), nn.GELU(),
                               nn.Conv2d(c, c, 3, padding=1))

    def forward(self, x):
        return x + self.b(x)


class Decoder(nn.Module):
    def __init__(self, C=128):
        super().__init__()
        ch = (256, 192, 128, 64)
        L = [nn.Conv2d(C, ch[0], 3, padding=1), ResBlock(ch[0]), ResBlock(ch[0])]
        for a, b in zip(ch[:-1], ch[1:]):
            L += [nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(a, b, 3, padding=1), ResBlock(b), ResBlock(b)]
        L += [nn.GroupNorm(8, ch[-1]), nn.GELU(), nn.Conv2d(ch[-1], 3, 3, padding=1)]
        self.net = nn.Sequential(*L)

    def forward(self, f):
        return torch.sigmoid(self.net(f.float()))


def load_image(args):
    ds, name, t = args
    from .camera import rectifier
    img = np.array(Image.open(DATA / ds / name / f"{t}.jpg").convert("RGB"))
    r = rectifier(ds)
    if r is not None:
        img = r(img)
    return np.array(Image.fromarray(img).resize((W_OUT, H_OUT), Image.BICUBIC))


def sample(ds, split, n, seed):
    c = DSCache(ds, in_ram=False)
    rows = c.rows; sp = c.idx["split"][rows[:, 0]]
    cand = np.where(sp == split)[0]
    sel = np.sort(np.random.default_rng(seed).choice(cand, min(n, len(cand)), replace=False))
    feats = np.asarray(c.feats[sel], dtype=np.float16)
    jobs = [(ds, str(c.idx["names"][rows[k, 0]]), int(rows[k, 1])) for k in sel]
    with Pool(8) as p:
        imgs = np.stack(p.map(load_image, jobs, chunksize=32))
    return feats, imgs


class Perceptual(nn.Module):
    def __init__(self):
        super().__init__()
        import torchvision
        m = torchvision.models.alexnet()
        m.load_state_dict(torch.load(torch.hub.get_dir() + "/checkpoints/alexnet-owt-7be5be79.pth", map_location="cpu"))
        self.f = m.features[:12].eval()
        for p in self.f.parameters():
            p.requires_grad_(False)
        self.register_buffer("mu", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("sd", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.taps = (1, 4, 7, 9, 11)

    def feats(self, x):
        x = (x - self.mu) / self.sd; out = []
        for i, l in enumerate(self.f):
            x = l(x)
            if i in self.taps:
                out.append(x / (x.norm(dim=1, keepdim=True) + 1e-6))
        return out

    def forward(self, a, b):
        return sum(((u - v) ** 2).sum(1).mean() for u, v in zip(self.feats(a), self.feats(b)))


def load(path=OUT / "decoder.pt"):
    d = Decoder().to(DEV).eval(); d.load_state_dict(torch.load(path, map_location=DEV)["model"]); return d


def train(n_train=5000, n_val=300, steps=12000, bs=64, lr=3e-4):
    torch.manual_seed(0); OUT.mkdir(parents=True, exist_ok=True); t0 = time.time()
    tr = [sample(ds, 0, n_train, 0) for ds in TRAIN_DATASETS]
    va = [sample(ds, 1, n_val, 1) for ds in TRAIN_DATASETS]
    print(f"[dec] loaded {sum(len(f) for f, _ in tr)} train / {sum(len(f) for f, _ in va)} val frames in {time.time() - t0:.0f}s", flush=True)
    Xf = torch.as_tensor(np.concatenate([f for f, _ in tr])).to(DEV)
    Xi = torch.as_tensor(np.concatenate([i for _, i in tr])).permute(0, 3, 1, 2).to(DEV)
    dec, per = Decoder().to(DEV), Perceptual().to(DEV)
    print(f"[dec] params {sum(p.numel() for p in dec.parameters()) / 1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW(dec.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    g = torch.Generator(device=DEV).manual_seed(0); log = []
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(Xf), (bs,), device=DEV, generator=g)
        f, y = Xf[idx].float(), Xi[idx].float() / 255
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = dec(f)
            loss = F.l1_loss(p.float(), y) + 0.5 * per(p.float(), y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
        if step % 1000 == 0 or step == steps:
            dec.eval(); r = {"step": step, "train_loss": round(loss.item(), 4)}
            with torch.no_grad():
                for ds, (f_, i_) in zip(TRAIN_DATASETS, va):
                    pv = dec(torch.as_tensor(f_, device=DEV).float())
                    r[f"val_l1_{ds}"] = round(float(F.l1_loss(pv, torch.as_tensor(i_, device=DEV).permute(0, 3, 1, 2).float() / 255)), 4)
            dec.train(); log.append(r); print(json.dumps(r), flush=True)
    torch.save({"model": dec.state_dict(), "steps": steps, "n_train_per_ds": n_train, "out_hw": (H_OUT, W_OUT)}, OUT / "decoder.pt")
    json.dump({"log": log, "note": __doc__}, open(OUT / "log.json", "w"), indent=1)
    print("[dec] saved", OUT / "decoder.pt", f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["train"]:
        train()
