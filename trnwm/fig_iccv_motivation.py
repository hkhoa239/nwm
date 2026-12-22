"""Assets for the ICCV motivation figure (docs/iccv/figures/motivation.drawio -> motivation.pdf). CPU only, dev data only.

(a) How much of a future view is fixed by geometry. One SACSoN DEV item (runs/v16/devcache, the dev items of the paper's
    world-model study): the current frame o_t and the true frames o_{t+k}, k in {2, 4, 8}. Cells of the model's 12x16 grid
    that exact SE(2) transport of o_t's features reaches (coverage M > 0.5; ground-truth relative pose; cached MoGe-2 depth
    with the dataset depth scale; sky at 500 m exactly as in ParallaxWM's own transport) are left clear, the rest (what the
    residual must supply) is tinted. Ego-vehicle cells (static mask) are greyed and excluded from the percentages, which
    therefore follow the definition of the paper's cov0c numbers (runs/v16/eval/T.npz). Descriptive only.
    Item rule (fixed before viewing any image): SACSoN dev items; the item whose +8 coverage is closest to the SACSoN dev
    mean; items whose frames show a person are skipped (SKIP_PERSON lists any skipped item, with the reason).
(b) ATE relative to the straight line vs trainable parameters on MatNWM's protocol. MatNWM: published values
    (report_matnwm.MATNWM, SACSoN speed-calibrated, the value most favourable to MatNWM), each relative to MatNWM's own
    straight line; parameters = active world-model parameters from MatNWM Tab. 3. Ours: the same numbers as Table 1 of the
    draft (paper_iccv.tab_test): ParallaxWM's world model in the lattice planner (runs/v18/swap.json, W3), relative to the
    straight line on our own draw (runs/v4/eval_matnwm.json); parameters = all trainable parameters (world model + path
    prior). If runs/iccv_test/test.json (the pre-registered S-32 test) exists, the S-32 points are used instead.

python -m trnwm.fig_iccv_motivation   ->   docs/iccv/figures/assets_motivation/
"""
import json

import numpy as np
import torch
from PIL import Image, ImageDraw

from .camera import static_mask
from .config import DATA, GRID_H, GRID_W, ROOT, RUNS
from .prepare import load_index
from .report_matnwm import MATNWM
from .wmdev import DevItems, rel

OUT = ROOT / "docs" / "iccv" / "figures" / "assets_motivation"
SP_MAT = {"recon": 0.25, "sacson": 0.255, "scand": 0.36}
DEV = "cpu"
KS = (2, 4, 8)
DS = "sacson"
SKIP_PERSON = {}                    # dev item index -> reason (filled only after viewing the ranked candidates)
TINT = (230, 159, 0, 125)           # Okabe-Ito orange: cells the residual must supply
EGO = (70, 70, 70, 150)


def coverage(D, idx, rows, k, names):
    """(len(rows),12,16) bool coverage of exact transport (sky at 500 m) from frame t to the true pose at t+k."""
    ends = torch.tensor(np.array([rel(idx, int(D.z["traj"][r]), int(D.z["t"][r]), int(D.z["t"][r]) + k) for r in rows]),
                        dtype=torch.float32)[:, None]
    _, M = D.render(None, torch.as_tensor(rows), ends, sky=True)
    return (M[:, 0] > 0.5).numpy()


def overlay(img, covis, keep, path):
    W, H = img.size; cw, ch = W / GRID_W, H / GRID_H
    base = img.convert("RGBA"); lay = Image.new("RGBA", base.size, (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    for i in range(GRID_H):
        for j in range(GRID_W):
            box = [round(j * cw), round(i * ch), round((j + 1) * cw) - 1, round((i + 1) * ch) - 1]
            if not keep[i, j]:
                d.rectangle(box, fill=EGO)
            elif not covis[i, j]:
                d.rectangle(box, fill=TINT)
    Image.alpha_composite(base, lay).convert("RGB").save(path, quality=92)


def ratio_plot(path, vals, p_ours, p_mat, ours_lab, size=(2.5, 1.62)):
    """Drawn at its printed size (Fig. 1b is placed at 2.5 in wide), so 8 pt here is 8 pt in the paper."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "svg.fonttype": "none", "axes.linewidth": 0.7,
                         "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.minor.width": 0.5})
    col = {"RECON": "#0072B2", "SACSoN": "#E69F00", "SCAND": "#009E73"}
    mk = {"MatNWM M1": "^", "MatNWM M4": "o", ours_lab: "*"}
    ys = [y for _, y in vals.values()]
    lo, hi = min(ys), max(ys)
    XR = 2600                                                          # room for the dataset names
    fig, ax = plt.subplots(figsize=size)
    ax.axhline(1.0, color="#555555", ls=(0, (4, 2)), lw=0.9)
    ax.text(XR * 0.97, 1.0 + 0.015, "straight line", fontsize=7.5, color="#555555", va="bottom", ha="right")
    for (model, ds), (x, y) in vals.items():
        star = model == ours_lab
        ax.scatter([x], [y], marker=mk[model], s=75 if star else 26, color=col[ds], edgecolor="black" if star else "none",
                   lw=0.5, zorder=3)
    for ds, c in col.items():                                          # dataset names right of the MatNWM points
        y = vals[("MatNWM M4", ds)][1]
        ax.text(max(p_mat) * 1.3, y, ds, color=c, fontsize=8, ha="left", va="center", fontweight="bold")
    ya = lo - 0.075
    ax.annotate("", xy=(p_ours * 1.15, ya), xytext=(min(p_mat) / 1.1, ya), arrowprops=dict(arrowstyle="<->", color="#333333", lw=0.8))
    ax.text(1.3 * np.sqrt(p_ours * min(p_mat)), ya + 0.012, f"{min(p_mat) / p_ours:.0f}–{max(p_mat) / p_ours:.0f}× fewer",
            ha="center", va="bottom", fontsize=8)
    ax.set_xscale("log"); ax.set_xlim(6, XR); ax.set_ylim(ya - 0.045, max(1.0, hi) + 0.1)
    ax.set_xlabel("Trainable parameters (M)", labelpad=1); ax.set_ylabel("ATE / straight line", labelpad=2)
    ax.tick_params(pad=1.5, length=2.5)
    ax.grid(True, which="major", color="#e5e5e5", lw=0.5); ax.set_axisbelow(True)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    xo, yo = max(((x, y) for (m, _), (x, y) in vals.items() if m == ours_lab), key=lambda v: v[1])
    ax.text(xo, yo + 0.045, "Ours", ha="center", va="bottom", fontsize=8, fontweight="bold")   # direct label
    from matplotlib.lines import Line2D
    h2 = [Line2D([], [], ls="", marker=mk[k], color="#444444", ms=4.5, label=k) for k in ("MatNWM M1", "MatNWM M4")]
    ax.legend(handles=h2, loc="upper left", fontsize=8, frameon=False, handletextpad=0.1, borderaxespad=0.1,
              labelspacing=0.25, borderpad=0.1)
    fig.subplots_adjust(left=0.165, right=0.99, bottom=0.22, top=0.99)
    fig.savefig(path.with_suffix(".svg")); fig.savefig(path.with_suffix(".png"), dpi=300); plt.close(fig)


@torch.no_grad()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prov = {"script": "trnwm/trnwm/fig_iccv_motivation.py"}
    # ---------------------------------------------------------------- (a)
    D = DevItems(DS, DEV); idx = load_index(DS)
    names = {int(i): (n, int(t)) for i, (_, n, t) in enumerate(json.load(open(RUNS / "v16" / "dev_items" / f"{DS}.json"))["items"])}
    keep = ~static_mask(DS, (GRID_H, GRID_W))
    # consistency: the +8 pose from the index equals the cached goal pose used for the paper's coverage numbers
    chk = np.array([rel(idx, int(D.z["traj"][r]), int(D.z["t"][r]), int(D.z["t"][r]) + 8) for r in range(D.N)])
    assert np.allclose(chk, D.z["nb_pose"][:, 3], atol=1e-6), "pose mismatch"
    assert all(names[r][1] == int(D.z["t"][r]) for r in range(D.N))
    c8 = np.concatenate([coverage(D, idx, list(range(a, min(a + 50, D.N))), 8, names)[:, keep].mean(1) for a in range(0, D.N, 50)])
    t_npz = np.load(RUNS / "v16" / "eval" / "T.npz")
    assert np.allclose(c8, t_npz[f"{DS}/cov0c_sky"], atol=1e-6), "coverage differs from runs/v16/eval/T.npz"
    order = [int(i) for i in np.argsort(np.abs(c8 - c8.mean()), kind="stable")]
    r = next(i for i in order if i not in SKIP_PERSON)
    name, t = names[r]
    Image.open(DATA / DS / name / f"{t}.jpg").convert("RGB").resize((240, 180), Image.BICUBIC).save(OUT / "cur.jpg", quality=92)
    prov["a"] = {"dataset": DS, "source": "runs/v16/devcache (dev items, runs/v16/dev_items)", "trajectory": name, "t": t,
                 "dev_item_index": r, "rank_order_first10": order[:10], "skipped_person": SKIP_PERSON,
                 "rule": "SACSoN dev items; +8 coverage (sky at 500 m) closest to the SACSoN dev mean (%.3f); items showing "
                         "a person skipped" % c8.mean(), "coverage": {}}
    for k in KS:
        m = coverage(D, idx, [r], k, names)[0]
        img = Image.open(DATA / DS / name / f"{t + k}.jpg").convert("RGB").resize((240, 180), Image.BICUBIC)
        overlay(img, m, keep, OUT / f"fut_{k}.jpg")
        prov["a"]["coverage"][f"+{k}"] = round(float(m[keep].mean()), 3)
    prov["a"]["n_ego_cells"] = int((~keep).sum())
    prov["a"]["dev_mean_coverage_+8_sky"] = {d: round(float(t_npz[f"{d}/cov0c_sky"].mean()), 3) for d in ("recon", "scand", "sacson", "tartan")}
    prov["a"]["dev_mean_coverage_+8_base"] = {d: round(float(t_npz[f"{d}/cov0c_base"].mean()), 3) for d in ("recon", "scand", "sacson", "tartan")}
    prov["a"]["definition"] = ("fraction of non-ego cells of the 12x16 grid with transport coverage M > 0.5, transporting "
                               "frame t to the ground-truth pose at t+k; identical to runs/v16/eval/T.npz cov0c_sky for k=8 "
                               "(asserted)")

    # ---------------------------------------------------------------- (b)
    ev = json.load(open(RUNS / "v4" / "eval_matnwm.json"))
    tf = RUNS / "iccv_test" / "test.json"
    line_ours = {d: float(np.array(ev[d]["per_item"]["E0_straight_train_speed"])[:, 2].mean() / SP_MAT[d]) for d in SP_MAT}
    if tf.exists():
        tst = json.load(open(tf)); ours = {d: tst[d]["S-32"]["ate_m"] / SP_MAT[d] for d in SP_MAT}
        ours_lab, ours_src = "ParallaxWM (S-32)", str(tf.relative_to(ROOT))
    else:
        v18 = json.load(open(RUNS / "v18" / "swap.json")); ours = {d: v18[d]["summary"]["W3"]["ate_m"] / SP_MAT[d] for d in SP_MAT}
        ours_lab, ours_src = "ParallaxWM (lattice planner)", "runs/v18/swap.json summary.W3.ate_m"
    line = MATNWM["MatNWM: straight line, train-fit speed (no model)"]
    col = {"RECON": 0, "SACSoN": 2, "SCAND": 3}                       # MATNWM tuple: RECON, SACSoN, SACSoN-cal., SCAND
    lcol = {"RECON": 0, "SACSoN": 1, "SCAND": 3}                      # the straight line has no calibrated column
    from .paper_iccv import PUB_MATNWM_PARAMS
    vals, p_mat = {}, []
    for key, lab in (("MatNWM: M1, 2 draws (2x2 NFE)", "MatNWM M1"), ("MatNWM: M4, 2 draws (2x2 NFE)", "MatNWM M4")):
        p = PUB_MATNWM_PARAMS[key]; p_mat.append(p)
        for dsn in col:
            vals[(lab, dsn)] = (p, MATNWM[key][col[dsn]] / line[lcol[dsn]])
    sd = lambda p: torch.load(p, map_location="cpu", weights_only=False)["model"]
    cnt = lambda s: sum(v.numel() for kk, v in s.items() if kk != "anchors" and v.dtype.is_floating_point)
    p_ours = (cnt(sd(RUNS / "v17" / "W3" / "residual.pt")) + cnt(sd(RUNS / "v3" / "prior_speed" / "prior.pt"))) / 1e6
    for d, dsn in (("recon", "RECON"), ("sacson", "SACSoN"), ("scand", "SCAND")):
        vals[(ours_lab, dsn)] = (p_ours, ours[d] / line_ours[d])
    ratio_plot(OUT / "ratio", vals, p_ours, p_mat, ours_lab)
    prov["b"] = {"points": {f"{m} | {d}": [round(x, 2), round(y, 3)] for (m, d), (x, y) in vals.items()},
                 "ours_label": ours_lab, "ours_source": ours_src,
                 "ours_ate_matnwm_units": {d: round(v, 3) for d, v in ours.items()},
                 "our_straight_line_matnwm_units": {d: round(v, 3) for d, v in line_ours.items()},
                 "params_ratio": [round(min(p_mat) / p_ours, 2), round(max(p_mat) / p_ours, 2)],
                 "sources": "MatNWM Tab. 2-3 (report_matnwm.MATNWM; SACSoN speed-calibrated, divided by MatNWM's SACSoN "
                            "straight line); params: MatNWM Tab. 3 active world-model parameters, ours = W3 + path prior "
                            "checkpoints (trainable)",
                 "note": "each planner relative to the straight line on its own item draw; indirect comparison"}
    json.dump(prov, open(OUT / "provenance.json", "w"), indent=1)
    print(json.dumps(prov, indent=1))


if __name__ == "__main__":
    main()
