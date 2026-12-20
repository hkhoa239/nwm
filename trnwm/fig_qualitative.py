"""Assets for the qualitative transport / residual figure (docs/ijcai/figures/trnwm_qualitative.drawio).

(a) One test item per dataset (RECON, SCAND, SACSoN, TartanDrive; seed-0 MatNWM-protocol draw, goal 8 steps ahead):
    frames o_t and o_{t+8}; frozen features Phi(o_t) (= the copy baseline); exact SE(2) transport to the ground-truth pose
    (odometry), non-co-visible cells grey; transport + learned residual F_hat (the model's prediction); the true future
    features Phi(o_{t+8}); per-cell cosine distance to the true features for copy and for the model.
    Item rule (fixed before viewing): the item whose model error (mean per-cell cosine distance, non-ego cells) is closest
    to the dataset median over the 500 items; items whose frames show a person are skipped (SKIP, logged in provenance).
(b) Held-out test-trajectory diagnostics already in runs/v2/diag_residual.json (main residual checkpoint; 4096 pairs per
    dataset, horizons 2/4/8/16 pooled): cosine distance to the true future features in co-visible and non-co-visible cells.

python -m trnwm.fig_qualitative candidates   # list rule-ranked items per dataset + contact sheet (for the person check)
python -m trnwm.fig_qualitative              # write docs/ijcai/figures/assets_qualitative/
"""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import geometry as G
from .camera import static_mask
from .config import DATA, GRID_H, GRID_W, ROOT, RUNS
from .eval_items import Index
from .eval_offline import load_models
from .fig_overview import rgb_of, save_grid, cmap_png
from .fig_motivation import cal_tensors

OUT = ROOT / "docs" / "ijcai" / "figures" / "assets_qualitative"
CACHE = RUNS / "v4" / "itemcache_matnwm500"
DSS = ("recon", "scand", "sacson", "tartan")
K = 8
DEV = "cuda"
SKIP = {"recon": [], "scand": [], "sacson": [], "tartan": []}     # item indices skipped because a person is visible
ERR_MAX = 0.7                                                       # colour scale of the error maps (cosine distance)


@torch.no_grad()
def predict(ds, rows, z, ix, residual):
    B = len(rows); s, cal = cal_tensors(ds, B)
    T = lambda key: torch.as_tensor(z[key][rows].astype(np.float32), device=DEV)
    fc, fg, dc = T("feats_c"), T("feats_g"), T("depth_c") * s
    xi = []
    for r in rows:
        P, yaw = ix.local_path(int(z["traj"][r]), int(z["t"][r]), K)
        xi.append([P[-1][0], P[-1][1], yaw])
    xi = torch.tensor(np.array(xi), dtype=torch.float32, device=DEV)
    Ft, M, Dt = G.transport(fc, dc, *cal, xi, *cal, (GRID_H, GRID_W))
    ray = G.ray_embedding(cal[0], GRID_H, GRID_W, DEV)
    Ds = F.adaptive_avg_pool2d(dc[:, None], (GRID_H, GRID_W))[:, 0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        F_hat, _, _ = residual(Ft, M, Dt, ray, fc, Ds, ray)
    cd = lambda a: 1 - F.cosine_similarity(a.float(), fg, dim=1)
    return dict(fc=fc, fg=fg, Ft=Ft, M=M, F_hat=F_hat.float(), e_copy=cd(fc), e_tr=cd(Ft), e_hat=cd(F_hat))


def rank(ds, residual):
    z = dict(np.load(CACHE / f"{ds}.npz")); ix = Index(ds); keep = torch.as_tensor(~static_mask(ds, (GRID_H, GRID_W)), device=DEV)
    N = len(z["t"]); err = []
    for a in range(0, N, 100):
        o = predict(ds, list(range(a, min(a + 100, N))), z, ix, residual)
        err.append((o["e_hat"] * keep).sum((1, 2)).cpu().numpy() / float(keep.sum()))
    err = np.concatenate(err)
    return z, ix, err, np.argsort(np.abs(err - np.median(err)), kind="stable")


def model():
    tb = json.load(open(RUNS / "v3" / "tune_speedprior.json"))
    residual, _ = load_models(tb["residual"], None, DEV)
    return residual, tb["residual"]


def candidates():
    residual, _ = model(); sheet = []
    for ds in DSS:
        z, ix, err, order = rank(ds, residual)
        print(ds, "median", round(float(np.median(err)), 3), [(int(i), round(float(err[i]), 3)) for i in order[:5]])
        for i in order[:5]:
            n, t = str(z["names"][i]), int(z["t"][i])
            sheet.append([Image.open(DATA / ds / n / f"{s}.jpg").convert("RGB").resize((200, 150)) for s in (t, t + K)])
    S = Image.new("RGB", (2 * 205, len(sheet) * 155), "white")
    for r, row in enumerate(sheet):
        for c, im in enumerate(row):
            S.paste(im, (c * 205, r * 155))
    S.save(OUT / "_candidates.png"); print("contact sheet:", OUT / "_candidates.png", "(rows: 5 per dataset in", DSS, ")")


def bar_plot(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "svg.fonttype": "none"})
    d = json.load(open(RUNS / "v2" / "diag_residual.json"))
    key = [k for k in d if k.endswith("/residual/residual.pt")][0]; r = d[key]
    names = {"recon": "RECON", "scand": "SCAND", "sacson": "SACSoN", "tartan": "TartanDr."}
    fig, axs = plt.subplots(2, 1, figsize=(3.0, 3.25), sharex=True)
    x = np.arange(len(DSS)); w = 0.26
    c_copy, c_tr, c_res = "#B0B0B0", "#7FB77E", "#E69F00"
    for lab, c, off, k in (("copy", c_copy, -w, "cov_copy"), ("transport", c_tr, 0, "cov_tr"), ("res", c_res, w, "cov_res")):
        axs[0].bar(x + off, [r[ds][k] for ds in DSS], w, color=c, edgecolor="white", lw=0.4)
    for lab, c, off, k in (("copy", c_copy, -w / 2, "unc_copy"), ("res", c_res, w / 2, "unc_res")):
        axs[1].bar(x + off, [r[ds][k] for ds in DSS], w, color=c, edgecolor="white", lw=0.4)
    for ax, t in zip(axs, ("co-visible cells", "non-co-visible cells")):
        ax.set_ylim(0, 0.5); ax.set_yticks([0, 0.2, 0.4])
        ax.text(0.02, 0.97, t, transform=ax.transAxes, fontsize=8.5, va="top", ha="left", color="#333333")
        ax.grid(True, axis="y", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    axs[1].set_xticks(x); axs[1].set_xticklabels([names[d] for d in DSS], fontsize=8.5)
    fig.supylabel("cosine distance to true future features  ↓", fontsize=8.5, x=0.02)
    fig.legend(handles=[Patch(color=c_copy, label="copy"), Patch(color=c_tr, label="transport"), Patch(color=c_res, label="+ residual")],
               loc="upper center", ncol=3, fontsize=8, frameon=False, handlelength=1.0, columnspacing=0.8, bbox_to_anchor=(0.56, 1.0))
    fig.tight_layout(pad=0.3, h_pad=0.4, rect=(0.04, 0, 1, 0.93))
    fig.savefig(path.with_suffix(".svg")); fig.savefig(path.with_suffix(".png"), dpi=300); plt.close(fig)
    return key, {ds: {k: round(v, 3) for k, v in r[ds].items()} for ds in DSS}


def colorbar(path):
    import matplotlib
    g = matplotlib.colormaps["magma"](np.linspace(0, 1, 256))[None, :, :3]
    Image.fromarray((np.repeat(g, 8, 0) * 255).astype(np.uint8)).resize((256, 8)).save(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    residual, res_path = model()
    prov = {"script": "trnwm/trnwm/fig_qualitative.py", "residual": res_path, "horizon": K, "items": {}}
    for ds in DSS:
        z, ix, err, order = rank(ds, residual)
        r = int(next(i for i in order if int(i) not in SKIP[ds]))
        name, t = str(z["names"][r]), int(z["t"][r])
        o = {k: v[0].cpu().numpy() for k, v in predict(ds, [r], z, ix, residual).items()}
        keep = ~static_mask(ds, (GRID_H, GRID_W)); cov = (o["M"] > 0.5) & keep
        for nm, s in (("cur", t), ("fut", t + K)):
            Image.open(DATA / ds / name / f"{s}.jpg").convert("RGB").resize((160, 120), Image.BICUBIC).save(OUT / f"{ds}_{nm}.jpg", quality=92)
        stack = np.concatenate([o["fc"][:3].reshape(3, -1), o["fg"][:3].reshape(3, -1)], 1)
        lo, hi = np.percentile(stack, 2, 1), np.percentile(stack, 98, 1)
        save_grid(rgb_of(o["fc"], lo, hi), OUT / f"{ds}_phi.png")
        save_grid(rgb_of(o["Ft"], lo, hi), OUT / f"{ds}_transport.png", mask=o["M"] > 0.5)
        save_grid(rgb_of(o["F_hat"], lo, hi), OUT / f"{ds}_pred.png")
        save_grid(rgb_of(o["fg"], lo, hi), OUT / f"{ds}_target.png")
        for k in ("e_copy", "e_hat"):
            e = np.where(keep, o[k], np.nan)
            cmap_png(np.nan_to_num(e, nan=0.0), OUT / f"{ds}_{k}.png", "magma", 0.0, ERR_MAX)
        prov["items"][ds] = {"item_index": r, "trajectory": name, "t": t, "skipped_for_person": SKIP[ds],
                             "median_model_error": round(float(np.median(err)), 4), "item_model_error": round(float(err[r]), 4),
                             "copy_error": round(float(o["e_copy"][keep].mean()), 4), "model_error": round(float(o["e_hat"][keep].mean()), 4),
                             "covisible_fraction": round(float(cov.sum() / keep.sum()), 3),
                             "covisible": {"copy": round(float(o["e_copy"][cov].mean()), 4), "transport": round(float(o["e_tr"][cov].mean()), 4),
                                           "model": round(float(o["e_hat"][cov].mean()), 4)},
                             "non_covisible": {"copy": round(float(o["e_copy"][keep & ~cov].mean()), 4),
                                               "model": round(float(o["e_hat"][keep & ~cov].mean()), 4)}}
    key, diag = bar_plot(OUT / "bars"); colorbar(OUT / "cbar.png")
    prov["bars"] = {"source": "runs/v2/diag_residual.json[" + key + "]", "values": diag,
                    "definition": "mean per-cell cosine distance to the true future DINOv2-PCA features; co-visible = transport coverage "
                                  "M > 0.5; ego cells excluded; 4096 pairs per dataset from held-out test trajectories; horizons 2/4/8/16"}
    prov["note"] = ("error maps: per-cell cosine distance, colour scale 0..%.1f (magma), ego cells black; feature maps: PCA channels 0-2, "
                    "one colour scale per row; grey cells in the transport map are not co-visible" % ERR_MAX)
    json.dump(prov, open(OUT / "provenance.json", "w"), indent=1)
    print(json.dumps(prov, indent=1))


if __name__ == "__main__":
    candidates() if len(sys.argv) > 1 and sys.argv[1] == "candidates" else main()
