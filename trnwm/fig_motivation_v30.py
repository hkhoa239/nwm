"""Fig. 1 of the arXiv paper: the world model judges direction, not distance.

Data: development set A (runs/v19), items with a recorded end point at least 1 m away, world model W3, as in diag_v21 (Q2). The recorded end
pose is moved along or across the line from the start to that end point, with its heading kept; accuracy = share of items whose recorded pose
scores higher than the moved one (mean of both signs, then mean of the four datasets; 95% interval over recordings).

Example rule, fixed before any image was viewed: the item whose mean score drops at 0.5 m along and across the track are jointly closest to the
median drops of all items (each distance divided by the interquartile range); items in which a person is visible are skipped (SKIP).

python -m trnwm.fig_motivation_v30 collect      # GPU -> runs/v30/score_shape.{npz,json}
python -m trnwm.fig_motivation_v30 candidates   # -> /tmp/mot_candidates.png
python -m trnwm.fig_motivation_v30              # GPU -> docs/arxiv/figures/motivation_v30.pdf
"""
import json
import sys

import numpy as np

from .config import DATA, ROOT, RUNS
from .fig_qualitative_v30 import NAME

ALL4 = ("recon", "sacson", "scand", "tartan"); DS = ALL4[:3]        # DS: reported in the paper
IC = RUNS / "v19" / "itemcache_dev"; OUT = RUNS / "v30"
D = np.array([.1, .2, .3, .4, .5, .6, .7, .8, .9, 1.]); OFF = np.r_[-D[::-1], D]
SKIP = [("sacson", 181)]                                           # (dataset, item) skipped because a person is visible


def scorer(ds):
    """f(items, poses (B,N,3)) -> W3 scores, with the inputs of the planner"""
    import torch

    from .eval_offline import load_models
    from .goal import expert2_scores
    from .prepare import load_calib
    w3, _ = load_models(str(RUNS / "v17" / "W3" / "residual.pt"), None, "cuda"); z = dict(np.load(IC / f"{ds}.npz")); cal = load_calib(ds); s = cal.get("depth_scale", 1.)

    @torch.no_grad()
    def f(j, P):
        t = lambda k: torch.as_tensor(z[k][j].astype(np.float32), device="cuda"); B = len(j)
        C = (torch.tensor(cal["K_norm"], dtype=torch.float32, device="cuda")[None].expand(B, -1), torch.full((B,), float(cal["height_m"]) * s, device="cuda"), torch.full((B,), float(cal["pitch_rad"]), device="cuda"))
        return expert2_scores(t("feats_c"), t("depth_c") * s, C, t("feats_g"), C, torch.as_tensor(P, dtype=torch.float32, device="cuda"), w3).float().cpu().numpy()
    return z, f


def axes(g):
    r = np.linalg.norm(g[:, :2], axis=1); u = g[:, :2] / np.maximum(r, 1e-3)[:, None]; return r, u, np.stack([-u[:, 1], u[:, 0]], 1)


def collect():
    S = {}; stored = json.load(open(RUNS / "v21" / "diag.json"))["v19"]["per_ds"]; rng = np.random.default_rng(0); acc = {}; bo = {}
    for ds in ALL4:
        q = np.load(RUNS / "v21" / f"v19_{ds}.npz"); g = q["gt_end"]; r, u, n = axes(g); z, f = scorer(ds); assert (z["traj"] == q["traj"]).all()
        P = np.concatenate([g[:, None], *[np.concatenate([g[:, None, :2] + OFF[None, :, None] * v[:, None], np.repeat(g[:, None, 2:], len(OFF), 1)], -1) for v in (u, n)]], 1)
        s = np.concatenate([f(np.arange(a, min(a + 50, len(g))), P[a:a + 50]) for a in range(0, len(g), 50)]); S[ds] = s; m = r >= 1; win = (s[:, :1] > s[:, 1:]).astype(float)
        for k, nm in enumerate(("along", "cross")):
            w = win[:, 1 * k * len(OFF):(k + 1) * len(OFF)]; w = (w[:, len(D):] + w[:, :len(D)][:, ::-1]) / 2
            for d in (.5, 1.): a = np.mean([stored[ds]["Q2_pair_acc"][f"{nm}{sg}{d:g}"] for sg in "-+"]); b = w[m][:, np.isclose(D, d)].mean(); assert abs(a - b) < .006, (ds, nm, d, a, b)
            acc.setdefault(nm, []).append(w[m].mean(0)); ids, c = np.unique(z["traj"][m], return_inverse=True); j = rng.integers(0, len(ids), (2000, len(ids))); X = np.stack([np.bincount(c, x) for x in w[m].T], 1); bo.setdefault(nm, []).append(X[j].sum(1) / np.bincount(c)[j].sum(1)[:, None])
    R = {"offset_m": D.tolist(), "items": {ds: int((axes(np.load(RUNS / "v21" / f"v19_{ds}.npz")["gt_end"])[0] >= 1).sum()) for ds in ALL4}, **{nm: {"mean": np.mean(acc[nm], 0).tolist(), "per_ds": {ds: a.tolist() for ds, a in zip(ALL4, acc[nm])}, "ci": np.percentile(np.mean(bo[nm], 0), [2.5, 97.5], axis=0).tolist()} for nm in acc}}
    np.savez(OUT / "score_shape.npz", **S); json.dump(R, open(OUT / "score_shape.json", "w"), indent=1); print({k: np.round(R[k]["mean"], 3).tolist() for k in ("along", "cross")}, R["items"])


def pool3():
    """curves over the three reported datasets, from the stored scores and the same bootstrap draws -> score_shape3.json"""
    S = np.load(OUT / "score_shape.npz"); old = json.load(open(OUT / "score_shape.json")); rng = np.random.default_rng(0); acc = {}; bo = {}
    for ds in ALL4:
        q = np.load(RUNS / "v21" / f"v19_{ds}.npz"); m = axes(q["gt_end"])[0] >= 1; s = S[ds]; win = (s[:, :1] > s[:, 1:]).astype(float)
        for k, nm in enumerate(("along", "cross")):
            w = win[:, k * len(OFF):(k + 1) * len(OFF)]; w = (w[:, len(D):] + w[:, :len(D)][:, ::-1]) / 2; acc.setdefault(nm, []).append(w[m].mean(0)); ids, c = np.unique(q["traj"][m], return_inverse=True); j = rng.integers(0, len(ids), (2000, len(ids))); X = np.stack([np.bincount(c, x) for x in w[m].T], 1); bo.setdefault(nm, []).append(X[j].sum(1) / np.bincount(c)[j].sum(1)[:, None])
    for nm in acc: assert np.allclose(np.mean(acc[nm], 0), old[nm]["mean"]) and np.allclose(np.percentile(np.mean(bo[nm], 0), [2.5, 97.5], axis=0), old[nm]["ci"])
    R = {"offset_m": D.tolist(), "items": {d: old["items"][d] for d in DS}, **{nm: {"mean": np.mean(acc[nm][:3], 0).tolist(), "ci": np.percentile(np.mean(bo[nm][:3], 0), [2.5, 97.5], axis=0).tolist()} for nm in acc}}; json.dump(R, open(OUT / "score_shape3.json", "w"), indent=1); print({k: np.round(R[k]["mean"], 3).tolist() for k in ("along", "cross")}, R["items"])


def ranked():
    S = np.load(OUT / "score_shape.npz"); K = []; X = []; h = len(OFF); i5 = [int(np.argmin(np.abs(OFF - d))) for d in (-.5, .5)]
    for ds in DS:
        s = S[ds]; r = axes(np.load(RUNS / "v21" / f"v19_{ds}.npz")["gt_end"])[0]
        for i in np.where(r >= 1)[0]: K.append((ds, int(i))); X.append([s[i, 0] - s[i, [1 + a + k * h for a in i5]].mean() for k in (0, 1)])
    X = np.array(X); q = np.percentile(X, [25, 50, 75], axis=0); o = np.argsort((np.abs(X - q[1]) / (q[2] - q[0])).sum(1), kind="stable"); return [(K[j], X[j].tolist()) for j in o], q[1].tolist()


def frame(ds, i, dt, size=(320, 240)):
    from PIL import Image
    z = np.load(IC / f"{ds}.npz"); return Image.open(DATA / ds / str(z["names"][i]) / f"{int(z['t'][i]) + dt}.jpg").convert("RGB").resize(size, Image.LANCZOS)


def candidates(n=9):
    from PIL import Image, ImageDraw
    S = Image.new("RGB", (3 * 610, 3 * 245), "white"); d = ImageDraw.Draw(S)
    for j, ((ds, i), x) in enumerate([k for k in ranked()[0] if k[0] not in SKIP][:n]):
        X, Y = (j % 3) * 610, (j // 3) * 245; d.text((X + 4, Y + 2), f"#{j} {ds} {i} drops along/cross {x[0]:.3f}/{x[1]:.3f}", fill="black")
        for m, dt in enumerate((0, 8)): S.paste(frame(ds, i, dt, (296, 222)), (X + m * 302 + 4, Y + 16))
    S.save("/tmp/mot_candidates.png")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 7.5, "mathtext.fontset": "cm", "pdf.fonttype": 42, "axes.linewidth": .5, "xtick.major.width": .5, "ytick.major.width": .5, "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5})
    BLUE, RED, GREY = "#0072B2", "#D55E00", "#6E6E6E"; order, med = ranked(); (ds, i), drop = next(k for k in order if k[0] not in SKIP); R = json.load(open(OUT / "score_shape3.json"))
    g = np.load(RUNS / "v21" / f"v19_{ds}.npz")["gt_end"][i:i + 1]; r, u, n = axes(g); z, f = scorer(ds); t = np.linspace(-1, 1, 33); A, C = np.meshgrid(t, t, indexing="ij")          # A along (rows), C across, left positive
    P = np.concatenate([g[0, :2] + A.reshape(-1, 1) * u[0] + C.reshape(-1, 1) * n[0], np.full((A.size, 1), g[0, 2])], 1)[None]; M = f(np.array([i]), P)[0].reshape(A.shape)
    W, H = 5.66, 1.82; fig = plt.figure(figsize=(W, H)); ax = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H]); T = lambda x, s, **k: fig.text(x / W, 1 - .08 / H, s, ha="center", va="center", fontsize=8, weight="bold", **k)
    for y, dt, l in ((.98, 0, "current $o_t$"), (.18, 8, "goal $o_g$")):
        a = ax(.02, y, .87, .655); a.imshow(np.asarray(frame(ds, i, dt)), aspect="auto", interpolation="lanczos"); a.set_xticks([]); a.set_yticks([]); fig.text(.455 / W, (y - .075) / H, l, ha="center", va="center")
    a = ax(1.25, .32, 1.26, 1.26); lo = M.min(); im = a.imshow(M[:, ::-1], origin="lower", extent=(-1.03, 1.03, -1.03, 1.03), cmap="viridis", vmin=lo, vmax=M.max(), interpolation="bilinear"); a.contour(-t[::-1], t, M[:, ::-1], levels=np.linspace(lo, M.max(), 7)[2:-1], colors="white", linewidths=.4, alpha=.7)
    a.plot(0, 0, "*", ms=8, mfc="white", mec="black", mew=.6); a.set_xticks((-1, 0, 1)); a.set_yticks((-1, 0, 1)); a.set_xlabel("across track (m)", labelpad=1); a.set_ylabel("along track (m)", labelpad=-2)
    a = ax(3.02, .32, 1.08, 1.26); x = R["offset_m"]
    for k, c in (("cross", BLUE), ("along", RED)): a.fill_between(x, *(100 * np.array(v) for v in R[k]["ci"]), color=c, alpha=.18, lw=0); a.plot(x, 100 * np.array(R[k]["mean"]), color=c, lw=1.6, ls="-" if k == "cross" else (0, (4, 1.2)))
    a.axhline(50, color=GREY, lw=.7, ls=":"); a.text(.98, 50.8, "chance", ha="right", va="bottom", color=GREY, fontsize=6.5); j = 6; a.text(x[j] - .05, 100 * R["cross"]["mean"][j] + 2.0, "across", color=BLUE, ha="right", va="bottom", weight="bold"); a.text(x[j], 100 * R["along"]["mean"][j] - 3, "along", color=RED, ha="left", va="top", weight="bold")
    a.set_xlim(0, 1); a.set_ylim(48, 100); a.set_xticks((0, .5, 1)); a.set_xticklabels(("0", "0.5", "1")); a.set_yticks((50, 75, 100)); a.set_xlabel("displacement (m)", labelpad=1); a.set_ylabel("accuracy (%)", labelpad=0); [a.spines[q].set_visible(False) for q in ("top", "right")]
    a = ax(4.24, .10, 1.40, 1.52); a.set_xlim(-.62, .78); a.set_ylim(0, 1.52); a.axis("off"); th = np.radians(27); y0 = .10; v = np.linspace(0, 1, 60); bez = lambda q, L: np.stack([L * v ** 2 * np.sin(q), y0 + L * (1.1 * v * (1 - v) + v ** 2 * np.cos(q))], 1)
    for q in np.radians((-34, -20, -6, 10, 46)): a.plot(*bez(q, 1.12).T, color="#D5D5D5", lw=1, zorder=1)
    B = bez(th, 1.22); k = 44; a.plot(*B[k - 1:].T, color=BLUE, lw=1.2, ls=(0, (2.5, 1.3)), zorder=2); a.plot(*B[:k].T, color=BLUE, lw=2.4, zorder=3, solid_capstyle="round"); a.plot(*B[k - 1], "o", color=RED, ms=5, zorder=5)
    d = np.gradient(B, axis=0); d /= np.linalg.norm(d, axis=1)[:, None]; N = np.stack([d[:, 1], -d[:, 0]], 1); Q = (B + .10 * N)[:k]; a.plot(*Q.T, color=RED, lw=1.2, zorder=4)
    for e in (0, k - 1): a.plot(*np.stack([Q[e] - .035 * N[e], Q[e] + .035 * N[e]], 1), color=RED, lw=1.2, zorder=4)
    a.plot(0, y0, "o", color="#333333", ms=5.5, zorder=6); a.text(-.02, 1.50, "direction: world model", color=BLUE, weight="bold", ha="center", va="top"); a.text(.23, .30, "distance:\nspeed", color=RED, weight="bold", ha="left", va="center", linespacing=1.05)
    c = ax(2.57, .44, .05, 1.02); c.imshow(np.linspace(0, 1, 128)[:, None], origin="lower", aspect="auto", cmap="viridis"); c.set_xticks([]); c.set_yticks([]); fig.text(2.595 / W, 1.51 / H, "high", ha="center", va="center", fontsize=6); fig.text(2.595 / W, .385 / H, "low", ha="center", va="center", fontsize=6)
    T(1.86, "World-model score"); T(3.50, "True pose preferred"); T(4.93, "Our plan"); T(.455, "Observation")
    fig.savefig(ROOT / "docs" / "arxiv" / "figures" / "motivation_v30.pdf", dpi=300)
    json.dump({"script": "trnwm/fig_motivation_v30.py", "example": {"dataset": ds, "item": i, "score_drop_0.5m_along_cross": drop, "median_drop": med, "recorded_distance_m": float(r[0]), "skipped_person_visible": SKIP}, "curves": "runs/v30/score_shape3.json"}, open(ROOT / "docs" / "arxiv" / "figures" / "motivation_provenance.json", "w"), indent=1); print(ds, i, drop, med, float(r[0]))


if __name__ == "__main__": {"collect": collect, "pool3": pool3, "candidates": candidates}[sys.argv[1]]() if len(sys.argv) > 1 else main()
