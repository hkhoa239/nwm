"""Qualitative figures of the arXiv paper on the test items of RAE-NWM's split: the final method only (RECON, SACSoN, SCAND). GO Stanford is not shown, its results are of earlier models.

Same item rule as fig_qualitative_v30: path-prior seed 0; the item whose ATE is closest to the median ("typical") and to the 90th percentile ("hard");
items with a clearly visible person are skipped (SKIP) and the next one in the same order is taken. Nothing is re-planned (runs/v31/plans_<ds>.npz).

python -m trnwm.fig_qualitative_v31 candidates           # contact sheet -> /tmp/qual_candidates.png
TRNWM_ROOT=$PWD/rae_root python -m trnwm.fig_qualitative_v31 cells recon sacson scand   # GPU
TRNWM_ROOT=$PWD/rae_root python -m trnwm.fig_qualitative_v31 stats   # GPU -> rae_root/runs/v31/qual_stats.json
python -m trnwm.fig_qualitative_v31                      # original root -> docs/arxiv/figures/{qual_plans,qual_views}.pdf, qual_provenance.json
"""
import json
import sys
from pathlib import Path

import numpy as np

from . import fig_qualitative_v30 as Q
from .config import GRID_H, GRID_W, ROOT

REPO = Path(__file__).resolve().parents[1]; RR = REPO / "rae_root"; O = RR / "runs" / "v31"; DS3 = ("recon", "sacson", "scand"); FIG = REPO / "docs" / "arxiv" / "figures"
Q.SKIP = {ds: [] for ds in Q.ALL5}; Q.SKIP["scand"] = [21, 327, 385, 396, 68, 285, 62, 11, 42, 54, 337, 461, 269, 263, 306, 415, 255]        # a person is clearly visible
CELLS, VIEWS_PDF = O, "qual_views.pdf"
old_files, old_image = Q.files, Q.image


def files(ds):
    if ds == "go_stanford": return old_files(ds)
    z = dict(np.load(O / f"plans_{ds}.npz")); c = dict(np.load(O / "itemcache" / "test" / f"{ds}.npz")); it = json.load(open(O / "items_test" / f"{ds}.json"))["items"]
    assert [int(t) for _, t in it] == c["t"].tolist(); c["names"] = np.array([n for n, _ in it]); return z, z, c


def image(ds, c, i, dt, size=(320, 240)):
    if ds == "go_stanford": return old_image(ds, c, i, dt, size)
    return Q.Image.open(RR / "data" / "robot_nwm" / ds / str(c["names"][i]) / f"{int(c['t'][i]) + dt}.jpg").convert("RGB").resize(size, Q.Image.LANCZOS)


Q.files, Q.image, Q.DSS = files, image, DS3


def cells(names):
    """typical items: W3 rendered at the recorded end pose exactly as in goal.expert2_scores (checked against its cosine map)"""
    import torch
    import torch.nn.functional as F

    from . import geometry as G
    from .camera import static_mask
    from .config import RUNS
    from .eval_items import Index
    from .eval_offline import load_models
    from .fig_overview import rgb_of
    from .goal import expert2_scores
    from .prepare import load_calib
    w3, _ = load_models(str(RUNS / "v17" / "W3" / "residual.pt"), None, "cuda"); assert w3.sky
    for ds in names:
        gt, _, _, order, _, c = Q.data(ds); i = Q.pick(ds, order)["typical"]; cal = load_calib(ds); s = cal.get("depth_scale", 1.); t = lambda k: torch.as_tensor(np.asarray(c[k][i:i + 1], np.float32), device="cuda")
        fc, fg, dc = t("feats_c"), t("feats_g"), t("depth_c") * s; K = torch.tensor(cal["K_norm"], dtype=torch.float32, device="cuda")[None]; C = (K, torch.full((1,), float(cal["height_m"]) * s, device="cuda"), torch.full((1,), float(cal["pitch_rad"]), device="cuda"))
        p, yaw = Index(ds).local_path(int(c["traj"][i]), int(c["t"][i]), 8); yaw = float(np.ravel(yaw)[-1]); assert np.allclose(p, gt[i], atol=1e-4); xi = torch.tensor([[*map(float, p[-1]), yaw]], dtype=torch.float32, device="cuda")
        with torch.no_grad():
            d = G.sky_fill(dc, K, C[2]); Ft, M, Dt = G.transport(fc, d, *C, xi, *C, (GRID_H, GRID_W)); ray = G.ray_embedding(K, GRID_H, GRID_W, "cuda"); Fh, _, _ = w3(Ft, M, Dt, ray, fc, F.adaptive_avg_pool2d(d[:, None], (GRID_H, GRID_W))[:, 0], ray); _, cos, _, _ = expert2_scores(fc, dc, C, fg, C, xi[:, None], w3, True)
        cd = lambda a: (1 - F.cosine_similarity(a, fg, dim=1))[0].cpu().numpy(); eh, ec = cd(Fh), cd(fc); assert np.abs((1 - eh) - cos[0, 0].cpu().numpy()).max() < 1e-4
        n = lambda a: a[0].cpu().numpy(); keep = ~static_mask(ds, (GRID_H, GRID_W)); st = np.concatenate([n(fc)[:3].reshape(3, -1), n(fg)[:3].reshape(3, -1)], 1); lo, hi = np.percentile(st, 2, 1), np.percentile(st, 98, 1); m = n(M) > .5; tr = rgb_of(n(Ft), lo, hi); tr[~m] = .87
        np.savez(CELLS / f"cells_{ds}.npz", i=i, tr=tr, pred=rgb_of(n(Fh), lo, hi), true=rgb_of(n(fg), lo, hi), ec=ec, eh=eh, keep=keep, m=m); print(ds, "item", i, "copy", ec[keep].mean().round(3), "prediction", eh[keep].mean().round(3))


def views(D):
    plt = Q.style(); DSS = Q.DSS; cw, ch, gap, x0, y0 = .80, .60, .035, .17, .23; W, H = x0 + 7 * (cw + gap), y0 + len(DSS) * (ch + gap) + .24; fig = plt.figure(figsize=(W, H)); T_ = lambda x, y, s, **k: fig.text(x / W, 1 - y / H, s, **{"ha": "center", "va": "center", **k}); prov = {}
    for r, ds in enumerate(DSS):
        *_, order, _, c = D[ds]; i = Q.pick(ds, order)["typical"]; z = np.load(CELLS / f"cells_{ds}.npz"); assert int(z["i"]) == i; keep, m, ec, eh = z["keep"], z["m"], z["ec"], z["eh"]; y = y0 + r * (ch + gap); T_(.08, y + ch / 2, Q.NAME[ds], rotation=90, fontsize=7.5 if ds != "go_stanford" else 7)
        for j, im in enumerate((np.asarray(image(ds, c, i, 0)), np.asarray(image(ds, c, i, 8)), z["tr"], z["pred"], z["true"])): Q.put(fig, x0 + j * (cw + gap), y, cw, ch, im, W, H, interpolation="lanczos" if j < 2 else "nearest")
        for j, e in ((5, ec), (6, eh)):
            a = Q.put(fig, x0 + j * (cw + gap), y, cw, ch, np.where(keep, e, np.nan), W, H, cmap="magma", vmin=0, vmax=.7, interpolation="nearest"); a.set_facecolor("#BBBBBB"); a.text(.96, .06, f"{e[keep].mean():.2f}", transform=a.transAxes, ha="right", va="bottom", color="white", fontsize=7, weight="bold", bbox=dict(fc="black", ec="none", alpha=.55, pad=1))
        prov[ds] = {"item": i, "covisible_fraction": round(float(m[keep].mean()), 3), "error_copy": round(float(ec[keep].mean()), 4), "error_prediction": round(float(eh[keep].mean()), 4)}
    for j, l in enumerate(("Current $o_t$", "Future $o_{t+8}$", r"Transport $\tilde{F}_\xi$", r"Prediction $\hat{F}_\xi$", r"True $\Phi_{t+8}$", "Error, copying", "Error, prediction")): T_(x0 + j * (cw + gap) + cw / 2, .12, l)
    Q.put(fig, x0 + 5 * (cw + gap) + .2, y0 + len(DSS) * (ch + gap) + .06, 2 * cw + gap - .4, .06, np.linspace(0, 1, 256)[None], W, H, cmap="magma"); T_(x0 + 5 * (cw + gap) + .1, y0 + len(DSS) * (ch + gap) + .09, "0", fontsize=7); T_(x0 + 7 * (cw + gap) - .1, y0 + len(DSS) * (ch + gap) + .09, "0.7", fontsize=7)
    fig.savefig(FIG / VIEWS_PDF, dpi=300); plt.close(fig); return prov


def stats(): Q.ALL5 = DS3; Q.T = O; Q.stats()


def main():
    D = {ds: Q.data(ds) for ds in Q.DSS}; out = {"script": "trnwm/fig_qualitative_v31.py", "source": "rae_root/runs/v31/plans_<ds>.npz, world model rae_root/runs/v17/W3; path-prior seed 0", "plans": Q.plans(D), "views": views(D)}
    json.dump(out, open(FIG / "qual_provenance.json", "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]; {"candidates": lambda: Q.candidates(), "stats": stats, "cells": lambda: cells(a[1:])}[a[0]]() if a else main()
