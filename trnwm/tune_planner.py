"""Choose the planner's prior weight beta (ablation A14) and speed-prior use on VALIDATION items only.

Validation items are the held-out 10% of the hindsight training tables (trajectories from the training split,
goal offset 8), never NWM's test items. Score: metric ATE of the 8 output waypoints against the
arc-length-resampled demonstrated path.

python -m trnwm.tune_planner --residual runs/residual/residual.pt --prior runs/prior/prior.pt
"""
import argparse
import json

import numpy as np
import torch

from . import geometry as G
from .config import CACHE, GRID_H, GRID_W, RUNS, TRAIN_DATASETS
from .data import DSCache
from .eval_offline import load_models
from .goal import patch_points, summary_from_posterior
from .goal_table import e1_evidence, posterior
from .planner import plan


@torch.no_grad()
def run(residual, prior, betas, n=200, dev="cuda"):
    out = {}
    for ds in TRAIN_DATASETS:
        c = DSCache(ds, in_ram=False)
        z = np.load(CACHE / ds / "e1_train.npz")
        rows_all = np.load(CACHE / ds / "rows.npz")["rows"]
        hor = rows_all[z["rows"][:, 1], 1] - rows_all[z["rows"][:, 0], 1]
        perm = np.random.default_rng(0).permutation(len(hor))
        va = perm[int(0.9 * len(hor)):]                      # same held-out split as train_prior.Table
        va = va[hor[va] == 8][:n]
        est = z["est"][va]
        em, es_, ok = e1_evidence(est, c.calib)
        res = {}
        for sp in (True, False):
            pm, ps, _ = posterior(est, c.calib, 8, use_speed_prior=sp)
            for beta in betas:
                errs = []
                for s in range(0, len(va), 50):
                    sl = slice(s, s + 50)
                    rc, rg = z["rows"][va[sl], 0], z["rows"][va[sl], 1]
                    B = len(rc)
                    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
                    fc = T(np.stack([c.frame(int(r))[0].numpy() for r in rc])); dc = T(np.stack([c.frame(int(r))[1].numpy() for r in rc]))
                    fg = T(np.stack([c.frame(int(r))[0].numpy() for r in rg]))
                    cal = (c.K[None].expand(B, -1).to(dev), torch.full((B,), c.h * c.depth_scale, device=dev), torch.full((B,), c.pitch, device=dev))
                    Xp, vp = patch_points(dc, *cal)
                    dgrid = torch.where(vp, Xp[..., :2].norm(dim=-1), torch.zeros_like(vp, dtype=torch.float)).view(B, GRID_H, GRID_W)
                    hgrid = torch.where(vp, Xp[..., 2], torch.zeros_like(vp, dtype=torch.float)).view(B, GRID_H, GRID_W)
                    pts, pval = G.lift(dc, *cal)
                    okt = torch.as_tensor(ok[sl], device=dev)
                    e1 = {"xi": T(pm[sl]), "std": T(ps[sl]), "ok": okt, "n_inl": T(est[sl, 4]), "rms": T(est[sl, 5])}
                    ctx = {"feat_c": fc, "depth_c": dc, "cal_c": cal, "feat_g": fg, "cal_g": cal, "e1": e1,
                           "points": pts.reshape(B, -1, 3), "pvalid": pval.reshape(B, -1),
                           "prior_in": (fc, fg, dgrid, hgrid, summary_from_posterior(T(em[sl]), T(es_[sl]), okt, e1["n_inl"])),
                           "fallback_L": torch.full((B,), 8 * c.calib["speed_prior"]["v_mean"], device=dev),
                           "gen": torch.Generator(device=dev).manual_seed(0)}
                    cfg = {"use_prior": True, "beta": beta, "use_expert2": True, "use_residual": True, "lam_2": 1.0}
                    o = plan(ctx, cfg, prior=prior, residual=residual)
                    gt = T(z["paths"][va[sl]])
                    errs.append((o["xy"] - gt).norm(dim=-1).pow(2).mean(-1).sqrt().cpu().numpy())
                res[f"sp={int(sp)},beta={beta}"] = float(np.concatenate(errs).mean())
        out[ds] = res
        print(ds, json.dumps({k: round(v, 3) for k, v in res.items()}), flush=True)
    keys = list(next(iter(out.values())).keys())
    mean = {k: float(np.mean([out[d][k] for d in out])) for k in keys}
    best = min(mean, key=mean.get)
    print("MEAN over datasets:", json.dumps({k: round(v, 3) for k, v in mean.items()}))
    print("SELECTED (validation):", best)
    return out, mean, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--residual", default=str(RUNS / "residual" / "residual.pt"))
    ap.add_argument("--prior", default=str(RUNS / "prior" / "prior.pt"))
    ap.add_argument("--out", default=str(RUNS / "tune_planner.json"))
    a = ap.parse_args()
    residual, prior = load_models(a.residual, a.prior, "cuda")
    out, mean, best = run(residual, prior, betas=[0.0, 0.01, 0.03, 0.1, 0.3, 1.0])
    json.dump({"per_dataset": out, "mean": mean, "selected": best}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
