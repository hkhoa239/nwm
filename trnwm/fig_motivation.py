"""Assets for the motivation figure (docs/ijcai/figures/trnwm_motivation.drawio).

(a) How much of the future view is fixed by geometry: the current frame o_t of one SACSoN item and the true
    future frames o_{t+k}, k in {2, 4, 8}, with the co-visible cells of exact SE(2) transport (coverage M > 0.5 on the model's
    12x16 grid, ground-truth odometry, cached MoGe-2 depth, the model's own calibration) left clear and the cells the residual
    must fill tinted. Ego-vehicle cells (static mask) are excluded from the percentages. Descriptive only.
    Item rule (fixed before viewing): SACSoN, seed-0 MatNWM-protocol draw; the item whose +8 coverage is closest to the
    dataset mean; items whose frames show a person are skipped (the first-ranked item, index 57, shows none).
    Also the mean coverage over all 500 items of the seed-0 MatNWM-protocol draw (RECON, SACSoN, SCAND), for the caption.
(b) ATE relative to the straight line (each relative to the straight line on its own item draw) vs trainable parameters, on
    MatNWM's protocol: MatNWM published values (trnwm/report_matnwm.py, SACSoN speed-calibrated = the value most favourable
    to MatNWM) and our argmax planner (runs/v4/eval_matnwm.json, the pre-registered protocol result used in the abstract).

python -m trnwm.fig_motivation   ->   docs/ijcai/figures/assets_motivation/
"""
import json

import numpy as np
import torch
from PIL import Image, ImageDraw

from . import geometry as G
from .camera import static_mask
from .config import DATA, GRID_H, GRID_W, ROOT, RUNS
from .eval_items import Index
from .prepare import load_calib
from .report_matnwm import MATNWM

OUT = ROOT / "docs" / "ijcai" / "figures" / "assets_motivation"
CACHE = RUNS / "v4" / "itemcache_matnwm500"
SP_MAT = {"recon": 0.25, "sacson": 0.255, "scand": 0.36}
DEV = "cuda"
KS = (2, 4, 8)


def cal_tensors(ds, B):
    c = load_calib(ds); s = float(c.get("depth_scale", 1.0))
    K = torch.tensor(c["K_norm"], dtype=torch.float32, device=DEV)[None].expand(B, -1)
    h = torch.full((B,), float(c["height_m"]) * s, device=DEV); p = torch.full((B,), float(c["pitch_rad"]), device=DEV)
    return s, (K, h, p)


@torch.no_grad()
def coverage(ds, rows, z, ix, k):
    """Coverage masks (B,12,16) of transport from frame t to the true pose at t+k (ground-truth odometry)."""
    B = len(rows); s, cal = cal_tensors(ds, B)
    dc = torch.as_tensor(z["depth_c"][rows].astype(np.float32), device=DEV) * s
    fc = torch.as_tensor(z["feats_c"][rows].astype(np.float32), device=DEV)
    xi = []
    for r in rows:
        P, yaw = ix.local_path(int(z["traj"][r]), int(z["t"][r]), k)
        xi.append([P[-1][0], P[-1][1], yaw])
    xi = torch.tensor(np.array(xi), dtype=torch.float32, device=DEV)
    _, M, _ = G.transport(fc, dc, *cal, xi, *cal, (GRID_H, GRID_W))
    return (M > 0.5).cpu().numpy()


def overlay(img, covis, keep, path):
    """Tint the non-co-visible cells (residual) orange; co-visible cells stay clear; ego cells grey."""
    W, H = img.size; cw, ch = W / GRID_W, H / GRID_H
    base = img.convert("RGBA"); lay = Image.new("RGBA", base.size, (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    for i in range(GRID_H):
        for j in range(GRID_W):
            box = [j * cw, i * ch, (j + 1) * cw - 1, (i + 1) * ch - 1]
            if not keep[i, j]:
                d.rectangle(box, fill=(60, 60, 60, 110))
            elif not covis[i, j]:
                d.rectangle(box, fill=(230, 159, 0, 120))
    Image.alpha_composite(base, lay).convert("RGB").save(path, quality=92)


def ratio_plot(path, vals):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "svg.fonttype": "none"})
    col = {"RECON": "#0072B2", "SACSoN": "#E69F00", "SCAND": "#009E73"}
    mk = {"MatNWM M1": "^", "MatNWM M4": "o", "TR-NWM (ours)": "*"}
    fig, ax = plt.subplots(figsize=(3.3, 2.35))
    ax.axhspan(1.0, 1.45, color="#C0392B", alpha=0.06, lw=0)
    ax.axhline(1.0, color="#555555", ls=(0, (4, 2)), lw=1.0)
    ax.text(3.2, 1.015, "straight line", fontsize=8.5, color="#555555", va="bottom")
    for (model, ds), (x, y) in vals.items():
        ax.scatter([x], [y], marker=mk[model], s=110 if model.startswith("TR") else 38, color=col[ds],
                   edgecolor="black" if model.startswith("TR") else "none", lw=0.6, zorder=3)
    ax.annotate("", xy=(8.5, 0.6), xytext=(185, 0.6), arrowprops=dict(arrowstyle="<->", color="#333333", lw=0.9))
    ax.text(40, 0.61, "30–46× fewer", ha="center", va="bottom", fontsize=8.5)
    ax.set_xscale("log"); ax.set_xlim(3, 600); ax.set_ylim(0.55, 1.32)
    ax.set_xlabel("Trainable parameters (M, log)"); ax.set_ylabel("ATE / straight line  ↓")
    ax.grid(True, which="major", color="#e5e5e5", lw=0.6); ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    from matplotlib.lines import Line2D
    h1 = [Line2D([], [], ls="", marker="s", color=c, ms=6, label=d) for d, c in col.items()]
    h2 = [Line2D([], [], ls="", marker=m, color="#444444" if not k.startswith("TR") else "white", mec="black", ms=9 if k.startswith("TR") else 5.5,
                 label=k) for k, m in mk.items()]
    l1 = ax.legend(handles=h1, loc="upper left", fontsize=8, frameon=False, handletextpad=0.2, borderaxespad=0.2, ncol=3, columnspacing=0.8)
    ax.add_artist(l1)
    ax.legend(handles=h2, loc="center", bbox_to_anchor=(0.47, 0.38), fontsize=8, frameon=False, handletextpad=0.3, labelspacing=0.3)
    fig.tight_layout(pad=0.3)
    fig.savefig(path.with_suffix(".svg")); fig.savefig(path.with_suffix(".png"), dpi=300); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prov = {"script": "trnwm/trnwm/fig_motivation.py"}
    # ---------------------------------------------------------------- (a) the overview figure's item
    ds = "sacson"; z = dict(np.load(CACHE / f"{ds}.npz")); ix = Index(ds); N = len(z["t"])
    keep_ = ~static_mask(ds, (GRID_H, GRID_W))
    c8 = np.concatenate([coverage(ds, list(range(a, min(a + 100, N))), z, ix, 8)[:, keep_].mean(1) for a in range(0, N, 100)])
    SKIP_PERSON = set()                       # item indices skipped because a person is visible (none needed so far)
    r = int(next(i for i in np.argsort(np.abs(c8 - c8.mean()), kind="stable") if int(i) not in SKIP_PERSON))
    name, t = str(z["names"][r]), int(z["t"][r])
    keep = ~static_mask(ds, (GRID_H, GRID_W))
    Image.open(DATA / ds / name / f"{t}.jpg").convert("RGB").resize((240, 180), Image.BICUBIC).save(OUT / "cur.jpg", quality=92)
    prov["a"] = {"dataset": ds, "trajectory": name, "t": t, "item_index": r, "coverage": {},
                 "rule": "SACSoN; +8 coverage closest to the dataset mean (%.3f); items showing a person skipped" % c8.mean()}
    for k in KS:
        m = coverage(ds, [r], z, ix, k)[0]
        img = Image.open(DATA / ds / name / f"{t + k}.jpg").convert("RGB").resize((240, 180), Image.BICUBIC)
        overlay(img, m, keep, OUT / f"fut_{k}.jpg")
        prov["a"]["coverage"][f"+{k}"] = round(float(m[keep].mean()), 3)
    # population: mean coverage over all 500 items per dataset (descriptive)
    pop = {}
    for d in ("recon", "sacson", "scand"):
        zz = dict(np.load(CACHE / f"{d}.npz")); ixx = Index(d); kp = ~static_mask(d, (GRID_H, GRID_W)); N = len(zz["t"])
        pop[d] = {}
        for k in (1, 2, 4, 8):
            fr = []
            for a in range(0, N, 100):
                m = coverage(d, list(range(a, min(a + 100, N))), zz, ixx, k)
                fr.append(m[:, kp].mean(1))
            pop[d][f"+{k}"] = round(float(np.concatenate(fr).mean()), 3)
    prov["a"]["population_mean_coverage"] = pop
    prov["a"]["definition"] = ("fraction of non-ego cells of the 12x16 grid with transport coverage M > 0.5, transporting frame t "
                               "to the ground-truth pose at t+k; cached MoGe-2 depth with the dataset depth scale; sky / invalid "
                               "depth is never covered")

    # ---------------------------------------------------------------- (b) ratio to the straight line vs parameters
    ev = json.load(open(RUNS / "v4" / "eval_matnwm.json"))
    line = MATNWM["MatNWM: straight line, train-fit speed (no model)"]
    col = {"RECON": 0, "SACSoN": 2, "SCAND": 3}                       # MATNWM tuple: RECON, SACSoN, SACSoN-cal., SCAND
    vals = {}
    for key, lab, p in (("MatNWM: M1, 2 draws (2x2 NFE)", "MatNWM M1", 207.4), ("MatNWM: M4, 2 draws (2x2 NFE)", "MatNWM M4", 315.7)):
        for dsn, c in col.items():
            vals[(lab, dsn)] = (p, MATNWM[key][c] / line[c])
    from .paper_tables import params
    n = params(); p_ours = (n["residual"] + n["prior"]) / 1e6
    for d, dsn in (("recon", "RECON"), ("sacson", "SACSoN"), ("scand", "SCAND")):
        pi = ev[d]["per_item"]
        a_ = float(np.array(pi["B_v3_selected"])[:, 2].mean()); b_ = float(np.array(pi["E0_straight_train_speed"])[:, 2].mean())
        vals[("TR-NWM (ours)", dsn)] = (p_ours, a_ / b_)
    ratio_plot(OUT / "ratio", vals)
    prov["b"] = {"points": {f"{m} | {d}": [round(x, 2), round(y, 3)] for (m, d), (x, y) in vals.items()},
                 "sources": "MatNWM Tab. 2-3 (trnwm/report_matnwm.py MATNWM; SACSoN speed-calibrated); ours runs/v4/eval_matnwm.json "
                            "B_v3_selected and E0_straight_train_speed (metric ATE, same draw); params from checkpoints",
                 "note": "each planner relative to the straight line on its own item draw; indirect comparison (different draws, same rule)"}
    json.dump(prov, open(OUT / "provenance.json", "w"), indent=1)
    print(json.dumps(prov, indent=1))


if __name__ == "__main__":
    main()
