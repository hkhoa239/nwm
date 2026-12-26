"""Qualitative figures of the arXiv paper, from the stored paths of the single test run (runs/v30_test/new500_<ds>.npz; nothing is re-planned;
GO Stanford: the calibrated method, runs/go_calib/test).

Item rule, fixed before any image was viewed: training seed 0 of the path prior; per reported dataset the test item whose ATE of the final
method is closest to the dataset median ("typical") and the one closest to the 90th percentile ("hard"). Items in which a person is
visible are skipped (SKIP) and the next one in the same order is taken. Baselines play no role in the choice.

fig (a) qual_plans.pdf : both items of the four reported datasets: o_t, o_g and the plans from above.
fig (b) qual_views.pdf : the typical items: transport and prediction of world model W3 at the recorded end pose, and the error maps.

python -m trnwm.fig_qualitative_v30 candidates   # contact sheet for the person check -> /tmp/qual_candidates.png
python -m trnwm.fig_qualitative_v30 stats        # the same quantities over all 500 items -> runs/v30_test/qual_stats.json
python -m trnwm.fig_qualitative_v30              # -> docs/arxiv/figures/{qual_plans,qual_views}.pdf, qual_provenance.json
"""
import json
import sys

import numpy as np
from PIL import Image, ImageDraw

from .config import DATA, GRID_H, GRID_W, ROOT, RUNS

T = RUNS / "v30_test"; FIG = ROOT / "docs" / "arxiv" / "figures"
ALL5 = ("recon", "sacson", "scand", "tartan", "go_stanford"); DSS = ("recon", "sacson", "scand", "go_stanford"); MAT = {"recon": .25, "sacson": .255, "scand": .36, "tartan": .72, "go_stanford": .12}
NAME = {"recon": "RECON", "sacson": "SACSoN", "scand": "SCAND", "tartan": "TartanDrive", "go_stanford": "GO Stanford"}
SKIP = {ds: [] for ds in ALL5}                       # item indices skipped because a person is visible
SKIP["scand"] = [85, 205, 168, 199, 35, 19, 203, 236, 38, 371, 207, 240, 423, 336, 4, 177, 413]
TITLES = ("Typical item (median error)", "Hard item (90th percentile)"); PLANS_PDF = "qual_plans.pdf"
RED, BLUE, GREY = "#D55E00", "#0072B2", "#7A7A7A"


def files(ds):
    """plans, prior paths, features; GO Stanford: the method calibrated on that robot and its own test draw (trnwm.go_calib)"""
    if ds == "go_stanford": g = RUNS / "go_calib" / "test"; z = dict(np.load(g / "fig.npz")); return z, z, np.load(g / "cache" / f"{ds}.npz")
    return dict(np.load(T / f"new500_{ds}.npz")), np.load(T / f"prior_{ds}.npz"), np.load(T / "itemcache" / f"{ds}.npz")


def data(ds):
    z, q, c = files(ds); assert (z["t"] == c["t"]).all() and (z["traj"] == c["traj"]).all()
    line = np.zeros_like(z["gt"]); line[..., 0] = np.arange(1, 9) * float(q["v_fit"])
    P = {"ours": z["v30"][0], "pick": z["pick best of 32"][0], "line": line}; E = {k: np.sqrt(((p - z["gt"]) ** 2).sum(-1).mean(-1)) / MAT[ds] for k, p in P.items()}
    order = {n: np.argsort(np.abs(E["ours"] - np.percentile(E["ours"], p)), kind="stable") for n, p in (("typical", 50), ("hard", 90))}
    return z["gt"], P, E, order, q["mu0"], c


def image(ds, c, i, dt, size=(320, 240)): return Image.open(DATA / ds / str(c["names"][i]) / f"{int(c['t'][i]) + dt}.jpg").convert("RGB").resize(size, Image.LANCZOS)


def pick(ds, order): return {n: int(next(i for i in o if int(i) not in SKIP[ds])) for n, o in order.items()}


def candidates(n=5):
    S = Image.new("RGB", (n * 2 * 205 + 10, len(DSS) * 2 * 170), "white"); d = ImageDraw.Draw(S)
    for a, ds in enumerate(DSS):
        *_, order, _, c = data(ds)
        for b, k in enumerate(("typical", "hard")):
            for j, i in enumerate([i for i in order[k] if int(i) not in SKIP[ds]][:n]):
                y = (2 * a + b) * 170; d.text((j * 410 + 5, y + 2), f"{ds} {k} #{j} item {i}", fill="black")
                for m, dt in enumerate((0, 8)): S.paste(image(ds, c, i, dt, (200, 150)), (j * 410 + m * 202 + 5, y + 15))
    S.save("/tmp/qual_candidates.png")


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7.5, "mathtext.fontset": "cm", "pdf.fonttype": 42}); return plt


def put(fig, x, y, w, h, im=None, W=1, H=1, **kw):
    a = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H]); a.set_xticks([]); a.set_yticks([])
    for q in a.spines.values(): q.set_linewidth(.4); q.set_color("#555555")
    if im is not None: a.imshow(im, aspect="auto", **kw)
    return a


def plans(D):
    """rows: datasets; left block typical item, right block hard item"""
    from matplotlib.lines import Line2D
    plt = style(); iw, ih, bw, gap, x0, y0 = .93, .70, .70, .04, .17, .36; bl = 2 * iw + bw + 2 * gap + .30; W, H = x0 + 2 * bl + .06, y0 + len(DSS) * (ih + gap) + .22; fig = plt.figure(figsize=(W, H)); prov = {}
    T_ = lambda x, y, s, **k: fig.text(x / W, 1 - y / H, s, **{"ha": "center", "va": "center", **k})
    for r, ds in enumerate(DSS):
        gt, P, E, order, mu, c = D[ds]; y = y0 + r * (ih + gap); T_(.08, y + ih / 2, NAME[ds], rotation=90, fontsize=7.5)
        for b, (kind, i) in enumerate(pick(ds, order).items()):
            x = x0 + b * (bl + .06)
            for m, dt in enumerate((0, 8)): put(fig, x + m * (iw + gap), y, iw, ih, np.asarray(image(ds, c, i, dt)), W, H, interpolation="lanczos")
            xb = x + 2 * (iw + gap); a = put(fig, xb, y, bw, ih, None, W, H); f = lambda p: (-p[..., 1], p[..., 0]); z = lambda p: np.concatenate([np.zeros((1, 2)), p])
            for m in mu[i]: a.plot(*f(z(m)), color="#D9D9D9", lw=.4, zorder=1)
            for k, col, ls, lw in (("line", GREY, (0, (1, 1.2)), 1.1), ("pick", BLUE, (0, (3, 1.2)), 1.2), ("gt", "black", "-", 1.5), ("ours", RED, "-", 1.5)):
                q = z(gt[i] if k == "gt" else P[k][i]); a.plot(*f(q), color=col, ls=ls, lw=lw, zorder=3, solid_capstyle="round"); a.plot(*f(q[-1]), "o", color=col, ms=2.2, zorder=4)
            A = np.concatenate([z(gt[i])] + [P[k][i] for k in P]); u, v = f(A); s = max(np.ptp(u), np.ptp(v), .3) * 1.22; cx, cy = (u.max() + u.min()) / 2, (v.max() + v.min()) / 2
            a.set_xlim(cx - s / 2 * bw / ih, cx + s / 2 * bw / ih); a.set_ylim(cy - s / 2, cy + s / 2); a.set_facecolor("white")
            L = max(l for l in (.1, .2, .5, 1, 2, 5) if l < .36 * s); X, Y = (cx - s / 2 * bw / ih + .06 * s if cx < .2 * s else cx + s / 2 * bw / ih - .06 * s - L), cy - s / 2 + .06 * s; a.plot([X, X + L], [Y, Y], color="black", lw=1, solid_capstyle="butt", zorder=5); a.text(X + L / 2, Y + .03 * s, f"{L:g} m", fontsize=5.5, ha="center", va="bottom", zorder=5)
            for j, (k, col) in enumerate((("ours", RED), ("pick", BLUE), ("line", GREY))): T_(xb + bw + .16, y + ih * (.22 + .28 * j), f"{E[k][i]:.2f}", color=col, fontsize=7)
            prov[f"{ds} {kind}"] = {"item": i, "trajectory": str(c["names"][i]), "t": int(c["t"][i]), "ate_step_units": {k: round(float(E[k][i]), 4) for k in E}, "skipped_person_visible": [int(o) for o in order[kind][:list(order[kind]).index(i)]]}
    for b, t in enumerate(TITLES):
        x = x0 + b * (bl + .06); T_(x + bl / 2 - .02, .09, t, fontsize=8, weight="bold")
        for q, s in ((iw / 2, "Current $o_t$"), (iw * 1.5 + gap, "Goal $o_g$"), (2 * (iw + gap) + bw / 2, "Plans"), (2 * (iw + gap) + bw + .16, "ATE")): T_(x + q, .26, s)
    fig.legend(handles=[Line2D([], [], color="black", lw=1.5, label="recorded path"), Line2D([], [], color=RED, lw=1.5, label="PolarNWM"), Line2D([], [], color=BLUE, lw=1.2, ls=(0, (3, 1.2)), label="best of 32 paths"),
                        Line2D([], [], color=GREY, lw=1.1, ls=(0, (1, 1.2)), label="straight line"), Line2D([], [], color="#D0D0D0", lw=.8, label="prior paths")], loc="lower center", ncol=5, frameon=False, fontsize=7.5, handlelength=2, columnspacing=1.6, bbox_to_anchor=(.5, -.005), borderpad=0)
    fig.savefig(FIG / PLANS_PDF, dpi=300); plt.close(fig); return prov


def views(D):
    """typical items: W3 rendered at the recorded end pose exactly as in goal.expert2_scores (checked against its cosine map)"""
    import torch
    import torch.nn.functional as F

    from . import geometry as G
    from .camera import static_mask
    from .prepare import load_calib
    from .eval_items import Index
    from .eval_offline import load_models
    from .fig_overview import rgb_of
    from .goal import expert2_scores
    w3, _ = load_models(str(RUNS / "v17" / "W3" / "residual.pt"), None, "cuda"); plt = style(); prov = {}
    cw, ch, gap, x0, y0 = .80, .60, .035, .17, .23; W, H = x0 + 7 * (cw + gap), y0 + len(DSS) * (ch + gap) + .24; fig = plt.figure(figsize=(W, H)); T_ = lambda x, y, s, **k: fig.text(x / W, 1 - y / H, s, **{"ha": "center", "va": "center", **k})
    for r, ds in enumerate(DSS):
        gt, P, E, order, mu, c = D[ds]; i = pick(ds, order)["typical"]; cal = load_calib(ds); s = cal.get("depth_scale", 1.); t = lambda k: torch.as_tensor(np.asarray(c[k][i:i + 1], np.float32), device="cuda")
        fc, fg, dc = t("feats_c"), t("feats_g"), t("depth_c") * s; K = torch.tensor(cal["K_norm"], dtype=torch.float32, device="cuda")[None]; C = (K, torch.full((1,), float(cal["height_m"]) * s, device="cuda"), torch.full((1,), float(cal["pitch_rad"]), device="cuda"))
        p, yaw = Index(ds).local_path(int(c["traj"][i]), int(c["t"][i]), 8); yaw = float(np.ravel(yaw)[-1]); assert np.allclose(p, gt[i], atol=1e-4); xi = torch.tensor([[*map(float, p[-1]), yaw]], dtype=torch.float32, device="cuda")
        with torch.no_grad():
            d = G.sky_fill(dc, K, C[2]); assert w3.sky; Ft, M, Dt = G.transport(fc, d, *C, xi, *C, (GRID_H, GRID_W)); ray = G.ray_embedding(K, GRID_H, GRID_W, "cuda"); Fh, _, _ = w3(Ft, M, Dt, ray, fc, F.adaptive_avg_pool2d(d[:, None], (GRID_H, GRID_W))[:, 0], ray)
            _, cos, _, _ = expert2_scores(fc, dc, C, fg, C, xi[:, None], w3, True)
        cd = lambda a: (1 - F.cosine_similarity(a, fg, dim=1))[0].cpu().numpy(); eh, ec = cd(Fh), cd(fc); assert np.abs((1 - eh) - cos[0, 0].cpu().numpy()).max() < 1e-4
        n = lambda a: a[0].cpu().numpy(); keep = ~static_mask(ds, (GRID_H, GRID_W)); st = np.concatenate([n(fc)[:3].reshape(3, -1), n(fg)[:3].reshape(3, -1)], 1); lo, hi = np.percentile(st, 2, 1), np.percentile(st, 98, 1); m = n(M) > .5
        tr = rgb_of(n(Ft), lo, hi); tr[~m] = .87; y = y0 + r * (ch + gap); T_(.08, y + ch / 2, NAME[ds], rotation=90, fontsize=7.5 if ds != "go_stanford" else 7)
        for j, im in enumerate((np.asarray(image(ds, c, i, 0)), np.asarray(image(ds, c, i, 8)), tr, rgb_of(n(Fh), lo, hi), rgb_of(n(fg), lo, hi))): put(fig, x0 + j * (cw + gap), y, cw, ch, im, W, H, interpolation="lanczos" if j < 2 else "nearest")
        for j, e in ((5, ec), (6, eh)):
            a = put(fig, x0 + j * (cw + gap), y, cw, ch, np.where(keep, e, np.nan), W, H, cmap="magma", vmin=0, vmax=.7, interpolation="nearest"); a.set_facecolor("#BBBBBB"); a.text(.96, .06, f"{e[keep].mean():.2f}", transform=a.transAxes, ha="right", va="bottom", color="white", fontsize=7, weight="bold", bbox=dict(fc="black", ec="none", alpha=.55, pad=1))
        prov[ds] = {"item": i, "covisible_fraction": round(float(m[keep].mean()), 3), "error_copy": round(float(ec[keep].mean()), 4), "error_prediction": round(float(eh[keep].mean()), 4), "error_copy_covisible": round(float(ec[keep & m].mean()), 4), "error_prediction_covisible": round(float(eh[keep & m].mean()), 4),
                    "error_copy_rest": round(float(ec[keep & ~m].mean()), 4) if (keep & ~m).any() else None, "error_prediction_rest": round(float(eh[keep & ~m].mean()), 4) if (keep & ~m).any() else None}
    for j, l in enumerate(("Current $o_t$", "Future $o_{t+8}$", r"Transport $\tilde{F}_\xi$", r"Prediction $\hat{F}_\xi$", r"True $\Phi_{t+8}$", "Error, copying", "Error, prediction")): T_(x0 + j * (cw + gap) + cw / 2, .12, l)
    a = put(fig, x0 + 5 * (cw + gap) + .2, y0 + len(DSS) * (ch + gap) + .06, 2 * cw + gap - .4, .06, np.linspace(0, 1, 256)[None], W, H, cmap="magma"); T_(x0 + 5 * (cw + gap) + .1, y0 + len(DSS) * (ch + gap) + .09, "0", fontsize=7); T_(x0 + 7 * (cw + gap) - .1, y0 + len(DSS) * (ch + gap) + .09, "0.7", fontsize=7)
    fig.savefig(FIG / "qual_views.pdf", dpi=300); plt.close(fig); return prov


def main():
    D = {ds: data(ds) for ds in DSS}; out = {"script": "trnwm/fig_qualitative_v30.py", "source": "runs/v30_test/new500_<ds>.npz (GO Stanford: calibrated method, runs/go_calib/test/fig.npz), prior training seed 0; world model runs/v17/W3", "plans": plans(D), "views (mean cosine distance to the true features, robot cells excluded)": views(D)}
    json.dump(out, open(FIG / "qual_provenance.json", "w"), indent=1); print(json.dumps(out, indent=1))


def stats():
    """how representative the shown items are: share of items on which the final method beats the best of 32 (mean over 3 seeds), and the
    mean cosine distance to the true features of W3's prediction at the recorded end pose and of copying (robot cells excluded)"""
    import torch
    import torch.nn.functional as F

    from . import geometry as G
    from .camera import static_mask
    from .eval_items import Index
    from .eval_offline import load_models
    from .prepare import load_calib
    w3, _ = load_models(str(RUNS / "v17" / "W3" / "residual.pt"), None, "cuda"); assert w3.sky; R = {}
    for ds in ALL5:
        z, _, c = files(ds); e = lambda k: np.sqrt(((z[k] - z["gt"][None]) ** 2).sum(-1).mean(-1)); ix = Index(ds); cal = load_calib(ds); s = cal.get("depth_scale", 1.); ep, ec = [], []
        xi = torch.tensor(np.array([[*q[0][-1], float(np.ravel(q[1])[-1])] for q in (ix.local_path(int(i), int(t), 8) for i, t in zip(c["traj"], c["t"]))], np.float32), device="cuda"); keep = torch.as_tensor(~static_mask(ds, (GRID_H, GRID_W)), device="cuda").float()
        for o in range(0, len(xi), 50):
            t = lambda k: torch.as_tensor(np.asarray(c[k][o:o + 50], np.float32), device="cuda"); fc, fg, dc = t("feats_c"), t("feats_g"), t("depth_c") * s; B = len(fc); K = torch.tensor(cal["K_norm"], dtype=torch.float32, device="cuda")[None].expand(B, -1); C = (K, torch.full((B,), float(cal["height_m"]) * s, device="cuda"), torch.full((B,), float(cal["pitch_rad"]), device="cuda"))
            with torch.no_grad(): d = G.sky_fill(dc, K, C[2]); Ft, M, Dt = G.transport(fc, d, *C, xi[o:o + 50], *C, (GRID_H, GRID_W)); ray = G.ray_embedding(K, GRID_H, GRID_W, "cuda"); Fh, _, _ = w3(Ft, M, Dt, ray, fc, F.adaptive_avg_pool2d(d[:, None], (GRID_H, GRID_W))[:, 0], ray)
            m = lambda x: (((1 - F.cosine_similarity(x, fg, dim=1)) * keep).sum((1, 2)) / keep.sum()).cpu().numpy(); ep.append(m(Fh)); ec.append(m(fc))
        ep, ec = np.concatenate(ep), np.concatenate(ec); R[ds] = {"items": len(ep), "closer_than_pick32": float((e("v30") < e("pick best of 32")).mean()), "error_prediction": float(ep.mean()), "error_copy": float(ec.mean()), "prediction_better_than_copy": float((ep < ec).mean())}
    json.dump(R, open(T / "qual_stats.json", "w"), indent=1); print(json.dumps(R, indent=1))


if __name__ == "__main__": {"candidates": candidates, "stats": stats}[sys.argv[1]]() if len(sys.argv) > 1 else main()
