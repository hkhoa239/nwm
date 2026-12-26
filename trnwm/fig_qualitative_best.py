"""Figs. 3-4 of the arXiv paper: the STRONGEST items of the final method on the test items of RAE-NWM's split, chosen by a fixed rule and labelled as such in the captions.
The neutral choice (median / 90th percentile, trnwm.fig_qualitative_v31) is the appendix figure.

Plans: path-prior seed 0; among the items whose ATE of the final method is below the dataset median, the largest margin over the better of the two drawn baselines
(best of 32, straight line); the second item is the next one from another recording. Views: the largest drop in mean cosine distance from copying to W3's prediction,
among items whose co-visible fraction is at least 1/4 (otherwise transport has almost nothing to move; the rule was added after seeing SACSoN item 257 with 0).
Items with a clearly visible person are skipped (SKIP_*) and the next one is taken.

TRNWM_ROOT=$PWD/rae_root python -m trnwm.fig_qualitative_best errors   # GPU -> rae_root/runs/v31/view_errors.npz (per-item version of qual_stats)
python -m trnwm.fig_qualitative_best candidates                       # -> /tmp/figchk/best_{plans,views}.png
TRNWM_ROOT=$PWD/rae_root python -m trnwm.fig_qualitative_best cells    # GPU -> rae_root/runs/v31/best/cells_<ds>.npz
python -m trnwm.fig_qualitative_best                                  # -> docs/arxiv/figures/{best_plans,best_views}.pdf, best_provenance.json
"""
import json
import sys

import numpy as np

from . import fig_qualitative_v30 as Q
from . import fig_qualitative_v31 as V

SKIP_PLANS = {"recon": [], "sacson": [61], "scand": [490, 230, 144, 314, 4, 41, 241, 397, 296, 45, 321, 332, 186]}
SKIP_VIEWS = {"recon": [], "sacson": [169], "scand": [157, 32, 232, 38, 415, 39, 472, 52, 96, 74, 2, 452]}
O = V.O; BEST = O / "best"; v31_data = Q.data


def plan_order(ds, E, c):
    m = np.minimum(E["pick"], E["line"]) - E["ours"]; o = [int(i) for i in np.argsort(-m, kind="stable") if E["ours"][i] < np.median(E["ours"])]
    first = next(i for i in o if i not in SKIP_PLANS[ds]); return {"best 1": o, "best 2": [i for i in o if c["names"][i] != c["names"][first]]}


def view_order(ds): z = np.load(O / "view_errors.npz"); return [int(i) for i in np.argsort(-(z[f"{ds}_copy"] - z[f"{ds}_pred"]), kind="stable") if z[f"{ds}_covis"][i] >= .25]


def data(ds): gt, P, E, _, mu, c = v31_data(ds); return gt, P, E, plan_order(ds, E, c), mu, c


def data_views(ds): gt, P, E, _, mu, c = v31_data(ds); return gt, P, E, {"typical": view_order(ds)}, mu, c


def errors():
    import torch
    import torch.nn.functional as F

    from . import geometry as G
    from .camera import static_mask
    from .config import GRID_H, GRID_W, RUNS
    from .eval_items import Index
    from .eval_offline import load_models
    from .prepare import load_calib
    w3, _ = load_models(str(RUNS / "v17" / "W3" / "residual.pt"), None, "cuda"); assert w3.sky; R = {}; st = json.load(open(O / "qual_stats.json"))
    for ds in V.DS3:
        _, _, c = Q.files(ds); ix = Index(ds); cal = load_calib(ds); s = cal.get("depth_scale", 1.); ep, ec, cv = [], [], []
        xi = torch.tensor(np.array([[*q[0][-1], float(np.ravel(q[1])[-1])] for q in (ix.local_path(int(i), int(t), 8) for i, t in zip(c["traj"], c["t"]))], np.float32), device="cuda"); keep = torch.as_tensor(~static_mask(ds, (GRID_H, GRID_W)), device="cuda").float()
        for o in range(0, len(xi), 50):
            t = lambda k: torch.as_tensor(np.asarray(c[k][o:o + 50], np.float32), device="cuda"); fc, fg, dc = t("feats_c"), t("feats_g"), t("depth_c") * s; B = len(fc)
            K = torch.tensor(cal["K_norm"], dtype=torch.float32, device="cuda")[None].expand(B, -1); C = (K, torch.full((B,), float(cal["height_m"]) * s, device="cuda"), torch.full((B,), float(cal["pitch_rad"]), device="cuda"))
            with torch.no_grad():
                d = G.sky_fill(dc, K, C[2]); Ft, M, _ = G.transport(fc, d, *C, xi[o:o + 50], *C, (GRID_H, GRID_W)); ray = G.ray_embedding(K, GRID_H, GRID_W, "cuda"); Fh, _, _ = w3(Ft, M, _, ray, fc, F.adaptive_avg_pool2d(d[:, None], (GRID_H, GRID_W))[:, 0], ray)
            m = lambda x: (((1 - F.cosine_similarity(x, fg, dim=1)) * keep).sum((1, 2)) / keep.sum()).cpu().numpy(); ep.append(m(Fh)); ec.append(m(fc)); cv.append((((M > .5).float().reshape(B, GRID_H, GRID_W) * keep).sum((1, 2)) / keep.sum()).cpu().numpy())
        R[f"{ds}_pred"], R[f"{ds}_copy"], R[f"{ds}_covis"] = map(np.concatenate, (ep, ec, cv))
        assert abs(R[f"{ds}_pred"].mean() - st[ds]["error_prediction"]) < 1e-4 and abs(R[f"{ds}_copy"].mean() - st[ds]["error_copy"]) < 1e-4; print(ds, "ok")
    np.savez(O / "view_errors.npz", **R)


def candidates(n=6):
    from PIL import Image, ImageDraw
    ve = np.load(O / "view_errors.npz")
    for name in ("plans", "views"):
        S = Image.new("RGB", (n * 410, 3 * 170), "white"); d = ImageDraw.Draw(S)
        for a, ds in enumerate(V.DS3):
            _, _, E, od, _, c = data(ds); o = [i for i in (od["best 1"] if name == "plans" else view_order(ds)) if i not in (SKIP_PLANS if name == "plans" else SKIP_VIEWS)[ds]][:n]
            for j, i in enumerate(o):
                lab = "ours %.2f pick %.2f line %.2f" % tuple(E[k][i] for k in ("ours", "pick", "line")) if name == "plans" else "copy %.2f pred %.2f" % (ve[f"{ds}_copy"][i], ve[f"{ds}_pred"][i])
                d.text((j * 410 + 5, a * 170 + 2), f"{ds} {i} {lab} {c['names'][i][-22:]}", fill="black")
                for m, dt in enumerate((0, 8)): S.paste(Q.image(ds, c, i, dt, (200, 150)), (j * 410 + m * 202 + 5, a * 170 + 15))
        S.save(f"/tmp/figchk/best_{name}.png")


def setup_views(): BEST.mkdir(exist_ok=True); Q.data, Q.SKIP, V.CELLS, V.VIEWS_PDF = data_views, SKIP_VIEWS, BEST, "best_views.pdf"


def cells(): setup_views(); V.cells(V.DS3)


def main():
    Q.data, Q.SKIP, Q.TITLES, Q.PLANS_PDF = data, SKIP_PLANS, ("Strongest item", "Second strongest item"), "best_plans.pdf"
    out = {"script": "trnwm/fig_qualitative_best.py", "selection": "strongest items of the final method, see the header", "source": "rae_root/runs/v31/plans_<ds>.npz, view_errors.npz; world model rae_root/runs/v17/W3; path-prior seed 0", "plans": Q.plans({ds: Q.data(ds) for ds in V.DS3})}
    setup_views(); out["views"] = V.views({ds: Q.data(ds) for ds in V.DS3}); json.dump(out, open(V.FIG / "best_provenance.json", "w"), indent=1); print(json.dumps(out))


if __name__ == "__main__": {"errors": errors, "candidates": candidates, "cells": cells}[sys.argv[1]]() if len(sys.argv) > 1 else main()
