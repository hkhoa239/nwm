"""Stage A, test T2 (candidates C3 vs C5): can each score tell the true goal pose from a perturbed one?

For validation items, the ground-truth 8-step endpoint is perturbed along-track (along the goal heading), cross-track
and in yaw. Each score is evaluated at the true and perturbed endpoints; the ranking accuracy (fraction of
item x sign pairs where the true endpoint scores higher; ties count 0.5) is 0.5 for a blind score and 1.0 for a perfect one.

Scores: Expert 2 as in the planner (DINO cosine on 12x16, with residual), Expert 2 transport-only, rendered depth
(transported metric depth vs goal-frame depth, 24x32, co-visible cells), photometric (transported 48x64 grey image vs
goal image, 24x32, co-visible cells), and the NC1 control (Expert 2 against a goal from another item).
Prespecified subgroup: items where Expert 1 succeeded vs failed.

python -m trnwm.landscape
"""
import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import geometry as G
from .camera import rectifier, static_mask
from .config import DATA, RUNS, TRAIN_DATASETS
from .data import DSCache
from .eval_offline import load_models
from .goal import expert2_scores
from .valset import build_ctx, val_indices

DELTAS = (0.25, 0.5, 1.0)          # metres
YAWS = (5.0, 10.0)                 # degrees
OUT_HW = (24, 32)


def perturbations(goal):
    """goal (B,3) -> endpoints (B,K,3) with index 0 = truth, plus labels."""
    th = goal[:, 2]
    u = torch.stack([th.cos(), th.sin()], -1); n = torch.stack([-th.sin(), th.cos()], -1)
    eps, lab = [goal], [("truth", 0.0)]
    for axis, vec in (("along", u), ("cross", n)):
        for d in DELTAS:
            for sgn in (1, -1):
                e = goal.clone(); e[:, :2] += sgn * d * vec; eps.append(e); lab.append((axis, d))
    for a in YAWS:
        for sgn in (1, -1):
            e = goal.clone(); e[:, 2] += sgn * math.radians(a); eps.append(e); lab.append(("yaw", a))
    return torch.stack(eps, 1), lab


def load_grey(ds, c, rows, rect, mask48):
    out = []
    for r in rows:
        i, t = c.rows[int(r)]
        im = np.array(Image.open(DATA / ds / c.idx["names"][int(i)] / f"{int(t)}.jpg").convert("L"))
        if rect is not None:
            im = rect(im)
        g = np.asarray(Image.fromarray(im).resize((64, 48), Image.BILINEAR), np.float32)
        v = g[~mask48] if mask48.any() else g.reshape(-1)
        out.append((g - v.mean()) / max(v.std(), 1e-3))
    return torch.from_numpy(np.stack(out))[:, None]


def render_scores(ctx, gt, img_c, img_g, endpoints, residual, static24):
    B, K = endpoints.shape[:2]
    rep = lambda x: x.repeat_interleave(K, 0)
    K_, h_, p_ = ctx["cal_c"]
    s = {"expert2": expert2_scores(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], ctx["feat_g"], ctx["cal_g"], endpoints, residual),
         "expert2_transport_only": expert2_scores(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], ctx["feat_g"], ctx["cal_g"], endpoints, None),
         "nc1_shuffled_goal": expert2_scores(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], ctx["feat_g"].roll(1, 0), ctx["cal_g"], endpoints, residual)}
    It, M, Dt = G.transport(rep(img_c), rep(ctx["depth_c"]), rep(K_), rep(h_), rep(p_), endpoints.reshape(-1, 3),
                            rep(K_), rep(h_), rep(p_), OUT_HW)
    Ig = rep(F.adaptive_avg_pool2d(img_g, OUT_HW))[:, 0]
    dg = gt["depth_g"]
    valid_g = F.adaptive_avg_pool2d((dg > 0).float()[:, None], OUT_HW)[:, 0] > 0.99
    Dg = F.adaptive_avg_pool2d(dg[:, None], OUT_HW)[:, 0]
    keep = (M > 0.5) & ~static24[None]
    kd = keep & rep(valid_g) & (Dt > 0.05)
    s["photometric"] = -(((It[:, 0] - Ig).abs() * keep).sum((1, 2)) / keep.sum((1, 2)).clamp(min=1)).view(B, K)
    s["depth"] = -((((Dt.clamp(min=0.05)).log() - rep(Dg).clamp(min=0.05).log()).abs() * kd).sum((1, 2)) / kd.sum((1, 2)).clamp(min=1)).view(B, K)
    s["coverage"] = keep.float().mean((1, 2)).view(B, K)
    return s


def accuracy(sc, lab, sel):
    """Ranking accuracy per (axis, magnitude) over items in boolean mask sel, with a bootstrap 95% CI."""
    out = {}
    keys = sorted(set(l for l in lab[1:]), key=lambda x: (x[0], x[1]))
    for key in keys:
        cols = [j for j, l in enumerate(lab) if l == key]
        win = np.stack([(sc[:, 0] > sc[:, j]).astype(float) + 0.5 * (sc[:, 0] == sc[:, j]) for j in cols], 1)[sel].mean(1)
        if len(win) == 0:
            continue
        rng = np.random.default_rng(0)
        bs = win[rng.integers(0, len(win), (2000, len(win)))].mean(1)
        out[f"{key[0]}_{key[1]:g}"] = [float(win.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    return out


@torch.no_grad()
def main(n=200, dev="cuda"):
    from .config import RUNS as R
    residual, _ = load_models(str(R / "v2" / "residual" / "residual.pt"), None, dev)
    res = {}
    for ds in TRAIN_DATASETS:
        c = DSCache(ds, in_ram=False)
        z, rows_all, va = val_indices(ds, n)
        rect = rectifier(ds); m48 = static_mask(ds, (48, 64)); s24 = torch.from_numpy(static_mask(ds, OUT_HW)).to(dev)
        acc_scores, labs, e1ok = {}, None, []
        for s in range(0, len(va), 25):
            idx = va[s:s + 25]
            ctx, gt = build_ctx(c, z, idx, dev)
            img_c = load_grey(ds, c, gt["rows"][0], rect, m48).to(dev); img_g = load_grey(ds, c, gt["rows"][1], rect, m48).to(dev)
            eps, labs = perturbations(gt["goal"])
            sc = render_scores(ctx, gt, img_c, img_g, eps, residual, s24)
            for k, v in sc.items():
                acc_scores.setdefault(k, []).append(v.cpu().numpy())
            e1ok.append(gt["e1_ok"])
        sc = {k: np.concatenate(v) for k, v in acc_scores.items()}
        e1ok = np.concatenate(e1ok).astype(bool)
        allm = np.ones(len(e1ok), bool)
        res[ds] = {"n": int(len(e1ok)), "e1_ok_rate": float(e1ok.mean()), "coverage_at_truth": float(sc["coverage"][:, 0].mean()),
                   "all": {k: accuracy(v, labs, allm) for k, v in sc.items() if k != "coverage"},
                   "e1_fail": {k: accuracy(v, labs, ~e1ok) for k, v in sc.items() if k != "coverage"},
                   "e1_ok": {k: accuracy(v, labs, e1ok) for k, v in sc.items() if k != "coverage"}}
        print(f"\n== {ds} (n={len(e1ok)}, Expert-1 ok {e1ok.mean():.2f}) ranking accuracy (0.5 = blind)")
        cols = list(res[ds]["all"]["expert2"].keys())
        print(f"{'score':24s}" + "".join(f"{c_:>11s}" for c_ in cols))
        for k, v in res[ds]["all"].items():
            print(f"{k:24s}" + "".join(f"{v[c_][0]:11.2f}" for c_ in cols), flush=True)
    json.dump(res, open(RUNS / "v2" / "stageA" / "landscape.json", "w"), indent=1)


if __name__ == "__main__":
    main()
