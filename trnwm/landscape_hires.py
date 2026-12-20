"""Stage A, T2 high-resolution arm: is along-track information present in the goal image at higher resolution?

Same items, perturbations and ranking-accuracy metric as trnwm.landscape, but the photometric and depth scores use
MoGe-2 depth recomputed at MoGe's default token count, pooled to 240x320, and the grey image at 240x320, rendered at
60x80 (5x finer than Expert 2's 12x16 grid). If these scores are still blind along-track, the information is absent
at this horizon (candidate C5); if they become informative, resolution is the bottleneck (candidate C3, intervention I2c).

python -m trnwm.landscape_hires
"""
import json

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import geometry as G
from .camera import rectifier, static_mask
from .config import DATA, RUNS, TRAIN_DATASETS
from .data import DSCache
from .frontend import Frontend
from .landscape import accuracy, perturbations
from .valset import build_ctx, val_indices

SRC_HW, OUT_HW = (240, 320), (60, 80)


def load_rgb(ds, c, rows, rect):
    ims = []
    for r in rows:
        i, t = c.rows[int(r)]
        im = np.array(Image.open(DATA / ds / c.idx["names"][int(i)] / f"{int(t)}.jpg").convert("RGB"))
        if rect is not None:
            im = rect(im)
        ims.append(np.asarray(Image.fromarray(im).resize((SRC_HW[1], SRC_HW[0]), Image.BILINEAR)))
    return torch.from_numpy(np.stack(ims)).permute(0, 3, 1, 2)


def hires_depth(fe, rgb, fov, scale):
    outs = [fe.moge_raw(rgb[s:s + 8], fov, None) for s in range(0, rgb.shape[0], 8)]
    d = torch.cat([o["depth"] for o in outs]).float()
    m = torch.cat([o["mask"] for o in outs]).float() * torch.isfinite(d).float()
    d = torch.nan_to_num(d, nan=0.0, posinf=0.0) * m
    num = F.adaptive_avg_pool2d(d[:, None], SRC_HW); den = F.adaptive_avg_pool2d(m[:, None], SRC_HW)
    return (torch.where(den > 0.5, num / den.clamp(min=1e-6), torch.zeros_like(num))[:, 0] * scale).clamp(max=80.0)


def grey_norm(rgb, mask):
    g = rgb.float().mean(1)
    v = g[:, ~mask] if mask.any() else g.flatten(1)
    return ((g - v.mean(1)[:, None, None]) / v.std(1).clamp(min=1e-3)[:, None, None])[:, None]


@torch.no_grad()
def main(n=200, dev="cuda"):
    fe = Frontend(dev, load_dino=False)
    res = {}
    for ds in TRAIN_DATASETS:
        c = DSCache(ds, in_ram=False)
        z, _, va = val_indices(ds, n)
        rect = rectifier(ds)
        msrc = torch.from_numpy(static_mask(ds, SRC_HW)).to(dev); mout = torch.from_numpy(static_mask(ds, OUT_HW)).to(dev)
        acc, labs, e1ok, cover = {"photometric_hires": [], "depth_hires": []}, None, [], []
        for s in range(0, len(va), 25):
            idx = va[s:s + 25]
            ctx, gt = build_ctx(c, z, idx, dev)
            rc, rg = load_rgb(ds, c, gt["rows"][0], rect), load_rgb(ds, c, gt["rows"][1], rect)
            dc = hires_depth(fe, rc, c.calib["fov_x_deg"], c.depth_scale).to(dev); dg = hires_depth(fe, rg, c.calib["fov_x_deg"], c.depth_scale).to(dev)
            dc = torch.where(msrc[None], torch.zeros_like(dc), dc)
            ic, ig = grey_norm(rc.to(dev), msrc), grey_norm(rg.to(dev), msrc)
            eps, labs = perturbations(gt["goal"])
            B, K = eps.shape[:2]
            rep = lambda x: x.repeat_interleave(K, 0)
            K_, h_, p_ = ctx["cal_c"]
            It, M, Dt = G.transport(rep(ic), rep(dc), rep(K_), rep(h_), rep(p_), eps.reshape(-1, 3), rep(K_), rep(h_), rep(p_), OUT_HW)
            Ig = rep(F.adaptive_avg_pool2d(ig, OUT_HW))[:, 0]
            valid_g = F.adaptive_avg_pool2d((dg > 0).float()[:, None], OUT_HW)[:, 0] > 0.99
            Dg = F.adaptive_avg_pool2d(dg[:, None], OUT_HW)[:, 0]
            keep = (M > 0.5) & ~mout[None]
            kd = keep & rep(valid_g) & (Dt > 0.05)
            acc["photometric_hires"].append((-(((It[:, 0] - Ig).abs() * keep).sum((1, 2)) / keep.sum((1, 2)).clamp(min=1))).view(B, K).cpu().numpy())
            acc["depth_hires"].append((-(((Dt.clamp(min=0.05).log() - rep(Dg).clamp(min=0.05).log()).abs() * kd).sum((1, 2))
                                         / kd.sum((1, 2)).clamp(min=1))).view(B, K).cpu().numpy())
            cover.append(keep.float().mean((1, 2)).view(B, K)[:, 0].cpu().numpy())
            e1ok.append(gt["e1_ok"])
        sc = {k: np.concatenate(v) for k, v in acc.items()}
        e1ok = np.concatenate(e1ok).astype(bool)
        res[ds] = {"n": int(len(e1ok)), "coverage_at_truth": float(np.concatenate(cover).mean()),
                   "all": {k: accuracy(v, labs, np.ones(len(e1ok), bool)) for k, v in sc.items()},
                   "e1_fail": {k: accuracy(v, labs, ~e1ok) for k, v in sc.items()},
                   "e1_ok": {k: accuracy(v, labs, e1ok) for k, v in sc.items()}}
        cols = list(res[ds]["all"]["photometric_hires"].keys())
        print(f"\n== {ds} (n={len(e1ok)}, co-visible at truth {res[ds]['coverage_at_truth']:.2f}) ranking accuracy (0.5 = blind)")
        print(f"{'score':20s}" + "".join(f"{c_:>11s}" for c_ in cols))
        for k, v in res[ds]["all"].items():
            print(f"{k:20s}" + "".join(f"{v[c_][0]:11.2f}" for c_ in cols), flush=True)
    json.dump(res, open(RUNS / "v2" / "stageA" / "landscape_hires.json", "w"), indent=1)


if __name__ == "__main__":
    main()
