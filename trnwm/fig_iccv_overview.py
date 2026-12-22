"""Real example panels for the ICCV overview figure (docs/iccv/figures/overview.drawio -> overview.pdf). CPU only, dev data.

Re-runs, for ONE dev item, exactly the S-32 planner of the pre-registered v19 dev study (trnwm.eval_simple dev,
runs/v19/dev.json): the v3 speed path prior (runs/v3/prior_speed) proposes its 32 most probable paths, ParallaxWM (W3,
runs/v17/W3) renders each end pose and the score of Eq. (3) (goal.expert2_scores) picks one. The reproduced legacy ATE is
asserted to equal the logged dev value. Nothing here is tuned; the images are illustrations.

Item rule (fixed before looking at any image): RECON dev items (runs/v19/itemcache_dev); among items whose ground-truth
end yaw satisfies |yaw| >= 0.35 rad (a visible turn, so transport visibly moves the view), the one whose S-32 legacy ATE
is closest to the median S-32 ATE over all 300 RECON dev items.

Renders: the transported map F~ (grey: not co-visible) and ParallaxWM's prediction F^ at the selected path's end pose,
and F^ at the best-, median- and lowest-scoring of the 32 candidates.

python -m trnwm.fig_iccv_overview   ->   docs/iccv/figures/assets_overview/*.png|jpg, provenance.json
"""
import json

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import geometry as G
from .config import DATA, GRID_H, GRID_W, ROOT, RUNS
from .eval_items import Index, metrics, run_cfg
from .eval_offline import load_models
from .goal import expert2_scores
from .planner import path_yaw_end
from .prepare import load_calib
from .speed_table import speed_estimate

DSN = "recon"
K = 32
OUT = ROOT / "docs" / "iccv" / "figures" / "assets_overview"
UP = 8                                        # 12x16 grid -> 96x128 thumbnails


def rgb_of(feat, lo, hi):
    x = (feat[:3] - lo[:, None, None]) / (hi - lo)[:, None, None]
    return np.clip(x, 0, 1).transpose(1, 2, 0)


def save_grid(rgb, path, mask=None):
    im = (rgb * 255).astype(np.uint8)
    if mask is not None:
        im[~mask] = (222, 222, 222)
    Image.fromarray(im).resize((GRID_W * UP, GRID_H * UP), Image.NEAREST).save(path, optimize=True)


def cmap_png(a, path, cmap, lo, hi, size, resample=Image.BILINEAR):
    import matplotlib
    c = matplotlib.colormaps[cmap](np.clip((a - lo) / (hi - lo), 0, 1))[..., :3]
    Image.fromarray((c * 255).astype(np.uint8)).resize(size, resample).save(path, optimize=True)


def _ax(lim):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(1.55, 1.55), dpi=250)
    ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1]); ax.set_aspect("equal"); ax.axis("off")
    return plt, fig, ax


XY = lambda p: (-p[..., 1], p[..., 0])        # body frame (x forward, y left) -> plot (right, up)
P0 = lambda p: np.vstack([[0, 0], p])


def scale_bar(ax, lim):
    x0, y0 = lim[0][0] + 0.06 * (lim[0][1] - lim[0][0]), lim[1][0] + 0.05 * (lim[1][1] - lim[1][0])
    ax.plot([x0, x0 + 1.0], [y0, y0], color="black", lw=1.4)
    ax.text(x0 + 0.5, y0 + 0.03 * (lim[1][1] - lim[1][0]), "1 m", ha="center", va="bottom", fontsize=8)


def prior_plot(path, mu, prob, top, lim):
    """All 64 component means (grey, opacity by mixture weight); the top-K proposals dark."""
    plt, fig, ax = _ax(lim)
    pn = prob / prob.max(); st = set(top.tolist())
    for i in np.argsort(prob):
        if i not in st:
            ax.plot(*XY(P0(mu[i])), color="#b0b0b0", lw=0.35, alpha=0.25 + 0.5 * pn[i])
    for i in top:
        ax.plot(*XY(P0(mu[i])), color="#444444", lw=0.45 + 0.5 * pn[i], alpha=0.5 + 0.5 * pn[i])
    ax.plot([0], [0], marker="^", color="black", ms=3.5)
    scale_bar(ax, lim)
    fig.subplots_adjust(0, 0, 1, 1); fig.savefig(path, transparent=True); plt.close(fig)


def score_plot(path, cands, s, pick, gt, lim, marks):
    """The K proposals coloured by world-model score (viridis), the selected path (blue) and the ground truth (dashed)."""
    import matplotlib
    plt, fig, ax = _ax(lim)
    cm = matplotlib.colormaps["viridis"]; sn = (s - s.min()) / (s.max() - s.min())
    for i in np.argsort(s):
        ax.plot(*XY(P0(cands[i])), color=cm(sn[i]), lw=0.7, alpha=0.9)
    ax.plot(*XY(P0(gt)), color="black", lw=1.0, ls=(0, (2.5, 1.5)))
    ax.plot(*XY(P0(pick)), color="#1f4e9c", lw=1.7)
    for i, mk in marks:
        e = cands[i][-1]
        ax.plot(*XY(e), marker=mk, ms=4.5, color=cm(sn[i]), mec="black", mew=0.5)
    ax.plot([0], [0], marker="^", color="black", ms=3.5)
    scale_bar(ax, lim)
    fig.subplots_adjust(0, 0, 1, 1); fig.savefig(path, transparent=True); plt.close(fig)


def score_bars(path, s, best, marks):
    """Score of each of the K proposals (x: prior rank), coloured like score_plot; the selected one outlined in blue."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cm = matplotlib.colormaps["viridis"]; sn = (s - s.min()) / (s.max() - s.min())
    fig, ax = plt.subplots(figsize=(3.0, 1.15), dpi=300)
    x = np.arange(1, len(s) + 1)
    lo = s.min() - 0.25 * (s.max() - s.min())
    ax.bar(x, s - lo, bottom=lo, color=[cm(v) for v in sn], width=0.8, lw=0)
    ax.bar([best + 1], [s[best] - lo], bottom=lo, color="none", edgecolor="#1f4e9c", lw=1.6, width=0.95)
    for i, mk in marks:
        ax.plot([i + 1], [s[i] + 0.06 * (s.max() - lo)], marker=mk, ms=4.5, color=cm(sn[i]), mec="black", mew=0.5, ls="")
    ax.set_ylim(lo, s.max() + 0.16 * (s.max() - lo)); ax.set_xlim(0.3, len(s) + 0.7)
    ax.set_xticks([1, len(s)]); ax.set_xticklabels(["1", str(len(s))])
    ax.tick_params(labelsize=9, length=2, pad=1); ax.set_yticks([])
    ax.set_xlabel("proposal (prior rank)", fontsize=9, labelpad=0)
    for sp_ in ("top", "right", "left"):
        ax.spines[sp_].set_visible(False)
    fig.subplots_adjust(0.02, 0.24, 0.99, 0.99); fig.savefig(path, transparent=True); plt.close(fig)


def colorbar_png(path):
    import matplotlib
    c = matplotlib.colormaps["viridis"](np.linspace(0, 1, 256))[None, :, :3].repeat(8, 0)
    Image.fromarray((c * 255).astype(np.uint8)).resize((256, 10)).save(path)


# ============================================================================= v2 style (reference-like overview)
# Paths are drawn as smooth curves (cubic spline, chord-length parameter) through the origin and their 8 waypoints; the
# waypoints themselves are unchanged. Robot start: green dot.
OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "sky": "#56B4E9", "verm": "#D55E00", "grey": "#9a9a9a"}
SEL = "#1f4e9c"


def smooth(p, n=60):
    from scipy.interpolate import CubicSpline
    q = np.vstack([[0.0, 0.0], np.asarray(p, float)])
    d = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    keep = np.concatenate([[True], np.diff(d) > 1e-6])
    q, d = q[keep], d[keep]
    if len(q) < 3:
        return q
    return CubicSpline(d, q, bc_type="natural")(np.linspace(0, d[-1], n))


def _fig(w, h):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    return plt, plt.figure(figsize=(w, h), dpi=300)


def _curve(ax, p, color, lw, alpha=1.0, ls="-", arrow=False, z=2):
    c = smooth(p); x, y = XY(c)
    ax.plot(x, y, color=color, lw=lw, alpha=alpha, ls=ls, solid_capstyle="round", zorder=z)
    if arrow and len(c) > 6:
        ax.annotate("", xy=(x[-1], y[-1]), xytext=(x[-5], y[-5]), zorder=z,
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, alpha=alpha, mutation_scale=7 + 3 * lw, shrinkA=0, shrinkB=0))


def _robot(ax, ms=6):
    ax.plot([0], [0], marker="o", ms=ms, color=OI["green"], mec="black", mew=0.6, zorder=6)


def _win(pts, pad=0.12, aspect=1.0):
    x, y = XY(np.asarray(pts).reshape(-1, 2))
    x = np.append(x, 0); y = np.append(y, 0)
    cx, cy = 0.5 * (x.max() + x.min()), 0.5 * (y.max() + y.min())
    w, h = (x.max() - x.min()) * (1 + 2 * pad) + 0.2, (y.max() - y.min()) * (1 + 2 * pad) + 0.2
    if w / h < aspect:
        w = h * aspect
    else:
        h = w / aspect
    return (cx - w / 2, cx + w / 2), (cy - h / 2, cy + h / 2)


def art_anchors(path, anchors, prob):
    """The 64 anchor paths of the prior (k-means over all training data), end dots shaded by this item's mixture weight."""
    import matplotlib
    plt, fig = _fig(1.4, 1.4); ax = fig.add_axes([0, 0, 1, 1])
    cm = matplotlib.colormaps["Purples"]; pn = prob / prob.max()
    for i in np.argsort(prob):
        _curve(ax, anchors[i], "#b8b8c8", 0.6, z=1)
    for i in np.argsort(prob):
        e = anchors[i][-1]
        ax.plot(*XY(e), marker="o", ms=2.6 + 2.2 * pn[i], color=cm(0.25 + 0.75 * pn[i]), mec="white", mew=0.3, zorder=3)
    _robot(ax, 4.5)
    xl, yl = _win(anchors, 0.04, 1.0)
    ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect("equal"); ax.axis("off")
    fig.savefig(path, transparent=True); plt.close(fig)


def art_refined(path, anchors, mu, prob, n=8):
    """For the n most probable components: anchor path (dashed grey) -> refined mean mu = anchor + offset (orange)."""
    plt, fig = _fig(1.4, 1.4); ax = fig.add_axes([0, 0, 1, 1])
    idx = np.argsort(-prob)[:n]
    for i in idx:
        _curve(ax, anchors[i], "#9a9a9a", 0.8, ls=(0, (2, 1.5)), z=1)
        _curve(ax, mu[i], OI["orange"], 1.1, z=2)
        a, b = anchors[i][-1], mu[i][-1]
        if np.linalg.norm(b - a) > 0.05:
            ax.annotate("", xy=XY(b), xytext=XY(a), arrowprops=dict(arrowstyle="-|>", color="#555555", lw=0.7, mutation_scale=6,
                                                                       shrinkA=1, shrinkB=1), zorder=4)
        ax.plot(*XY(a), marker="o", ms=3, color="white", mec="#777777", mew=0.6, zorder=3)
        ax.plot(*XY(b), marker="o", ms=3.4, color=OI["orange"], mec="black", mew=0.4, zorder=5)
    _robot(ax, 4.5)
    xl, yl = _win(np.concatenate([anchors[idx], mu[idx]]), 0.06, 1.0)
    ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect("equal"); ax.axis("off")
    fig.savefig(path, transparent=True); plt.close(fig)
    return idx


def art_candidates(path, cands, prob_top):
    """The K proposals (top-K refined means) as smooth arrows, darker = more probable under the prior."""
    import matplotlib
    plt, fig = _fig(1.4, 1.4); ax = fig.add_axes([0, 0, 1, 1])
    cm = matplotlib.colormaps["YlOrBr"]; pn = (prob_top - prob_top.min()) / (prob_top.max() - prob_top.min() + 1e-9)
    for i in np.argsort(prob_top):
        _curve(ax, cands[i], cm(0.35 + 0.6 * pn[i]), 0.9 + 0.6 * pn[i], arrow=True)
    _robot(ax, 4.5)
    xl, yl = _win(cands, 0.08, 1.0)
    ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect("equal"); ax.axis("off")
    fig.savefig(path, transparent=True); plt.close(fig)


def _wedge(ax, pose, fov, L, color, alpha):
    x, y, yaw = pose
    from matplotlib.patches import Polygon
    a0, a1 = yaw - fov / 2, yaw + fov / 2
    pts_b = [(x, y), (x + L * np.cos(a0), y + L * np.sin(a0)), (x + L * np.cos(a1), y + L * np.sin(a1))]
    pts = [XY(np.array(p)) for p in pts_b]
    ax.add_patch(Polygon(pts, closed=True, facecolor=color, alpha=alpha, edgecolor=color, lw=1.0, zorder=1))
    for q in pts[1:]:
        ax.plot([pts[0][0], q[0]], [pts[0][1], q[1]], color=color, lw=1.0, zorder=2)


def art_bev(path, dc, Kc, hc, pc, rgb_cells, pose, cand_path, fov):
    """Bird's-eye view of exact transport: MoGe-2 depth of o_t lifted to 3-D (points coloured by their DINOv2 cell, PCA
    channels 0-2), the current camera (grey) and the camera at the candidate end pose xi (blue) with their fields of view."""
    X, valid = G.lift(dc, Kc, hc, pc)
    X, valid = X[0].numpy(), valid[0].numpy()
    Hd, Wd = valid.shape
    ii, jj = np.meshgrid(np.arange(Hd), np.arange(Wd), indexing="ij")
    col = rgb_cells[(ii * GRID_H) // Hd, (jj * GRID_W) // Wd]
    P = X[valid][:, :2]; Cc = col[valid]
    plt, fig = _fig(1.9, 1.9); ax = fig.add_axes([0, 0, 1, 1])
    core = np.stack([np.percentile(P, q, 0) for q in (2, 98)])                 # window: bulk of the points, path, pose
    box = np.array([[core[0, 0], core[0, 1]], [core[1, 0], core[1, 1]], [core[0, 0], core[1, 1]], [core[1, 0], core[0, 1]]])
    xl, yl = _win(np.concatenate([cand_path, [[pose[0], pose[1]]], box]), 0.04, 1.0)
    L = 0.22 * (xl[1] - xl[0])                                                 # short frustums: cameras, not ranges
    tips = [[pose[0] + 1.1 * L * np.cos(pose[2] + a), pose[1] + 1.1 * L * np.sin(pose[2] + a)] for a in (-fov / 2, fov / 2)]
    tips += [[1.1 * L * np.cos(a), 1.1 * L * np.sin(a)] for a in (-fov / 2, fov / 2)]
    xl, yl = _win(np.concatenate([cand_path, [[pose[0], pose[1]]], box, tips]), 0.03, 1.0)
    _wedge(ax, (0, 0, 0), fov, L, "#555555", 0.18)
    _wedge(ax, pose, fov, L, SEL, 0.22)
    x, y = XY(P)
    inside = (x > xl[0]) & (x < xl[1]) & (y > yl[0]) & (y < yl[1])
    ax.scatter(x[inside], y[inside], c=Cc[inside], s=3.0, linewidths=0, zorder=3)
    _curve(ax, cand_path, SEL, 1.4, arrow=True, z=4)
    _robot(ax, 5)
    ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect("equal"); ax.axis("off")
    fig.savefig(path, transparent=True); plt.close(fig)


def art_foresight(path, cands, s, shown, renders):
    """Visual foresight: every proposal (smooth, coloured by its world-model score) and the predicted features F^ at the
    end poses of the best-, median- and lowest-scoring proposals, linked to their end points."""
    import matplotlib
    from matplotlib.patches import ConnectionPatch
    cm = matplotlib.colormaps["viridis"]; sn = (s - s.min()) / (s.max() - s.min())
    W_, H_ = 3.6, 2.1
    plt, fig = _fig(W_, H_)
    ax = fig.add_axes([0.27, 0.03, 0.46, 0.94])
    for i in np.argsort(s):
        _curve(ax, cands[i], cm(sn[i]), 1.0, alpha=0.95)
    _robot(ax, 5)
    xl, yl = _win(cands, 0.06, (0.46 * W_) / (0.94 * H_))
    ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect("equal"); ax.axis("off")
    left = [nm for nm in ("best", "median", "lowest") if XY(cands[shown[nm]][-1])[0] < 0]
    right = [nm for nm in ("best", "median", "lowest") if nm not in left]
    tw, th = 0.215, 0.215 * (W_ / H_) * 0.75                                     # 4:3 thumbnails
    slots = {}
    for side, names in (("L", left), ("R", right)):
        ys = {1: [0.5 - th / 2], 2: [0.56, 0.10], 3: [0.66, 0.36, 0.06]}.get(len(names), [])
        for nm, y0 in zip(names, ys):
            slots[nm] = (0.02 if side == "L" else 1 - 0.02 - tw, y0)
    for nm, (x0, y0) in slots.items():
        i = shown[nm]; c = cm(sn[i])
        ins = fig.add_axes([x0, y0 + 0.07, tw, th])
        ins.imshow(renders[nm], interpolation="nearest"); ins.set_xticks([]); ins.set_yticks([])
        for sp_ in ins.spines.values():
            sp_.set_edgecolor(c); sp_.set_linewidth(2.0)
        fig.text(x0 + tw / 2, y0 - 0.02, f"s = {s[i]:.2f}", ha="center", va="bottom", fontsize=13)   # 3.6 in shown at 2.29 in
        e = XY(smooth(cands[i])[-1])
        ax.plot(*e, marker="*", ms=9, color=OI["orange"], mec="black", mew=0.5, zorder=7)
        side_x = 1.0 if x0 < 0.5 else 0.0
        con = ConnectionPatch(xyA=(side_x, 0.5), coordsA=ins.transAxes, xyB=e, coordsB=ax.transData, ls=(0, (3, 2)),
                              color="#555555", lw=0.9, zorder=6)
        fig.add_artist(con)
    fig.savefig(path, transparent=True); plt.close(fig)


def art_exec(path, cands, pick, gt):
    """Executed proposal (blue arrow) vs. the ground-truth path (dashed); other proposals faint."""
    plt, fig = _fig(1.5, 1.5); ax = fig.add_axes([0, 0, 1, 1])
    for c in cands:
        _curve(ax, c, "#cfcfcf", 0.6, z=1)
    _curve(ax, gt, "black", 1.2, ls=(0, (3, 2)), z=3)
    _curve(ax, pick, SEL, 2.0, arrow=True, z=4)
    _robot(ax, 5)
    xl, yl = _win(np.concatenate([cands, gt[None]]), 0.06, 1.0)
    ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_aspect("equal"); ax.axis("off")
    fig.savefig(path, transparent=True); plt.close(fig)


def art_bars(path, s, best):
    import matplotlib
    cm = matplotlib.colormaps["viridis"]; sn = (s - s.min()) / (s.max() - s.min())
    plt, fig = _fig(2.3, 1.0)
    ax = fig.add_axes([0.02, 0.04, 0.96, 0.94])
    x = np.arange(1, len(s) + 1); lo = s.min() - 0.25 * (s.max() - s.min())
    ax.bar(x, s - lo, bottom=lo, color=[cm(v) for v in sn], width=0.78, lw=0)
    ax.bar([best + 1], [s[best] - lo], bottom=lo, color="none", edgecolor=SEL, lw=1.6, width=1.0)
    ax.annotate("", xy=(best + 1, s[best] + 0.02 * (s.max() - lo)), xytext=(best + 1, s[best] + 0.2 * (s.max() - lo)),
                arrowprops=dict(arrowstyle="-|>", color=SEL, lw=1.2, mutation_scale=8))
    ax.set_ylim(lo, s.max() + 0.24 * (s.max() - lo)); ax.set_xlim(0.3, len(s) + 0.7)
    ax.set_xticks([]); ax.set_yticks([])                                     # printed ~1 in wide: no text inside
    for sp_ in ("top", "right", "left"):
        ax.spines[sp_].set_visible(False)
    fig.savefig(path, transparent=True); plt.close(fig)


@torch.no_grad()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z = dict(np.load(RUNS / "v19" / "itemcache_dev" / f"{DSN}.npz"))
    dev = json.load(open(RUNS / "v19" / "dev.json"))[DSN]
    assert dev["traj"] == z["traj"].tolist(), "dev.json item order differs from the item cache"
    s32 = np.array(dev[f"S-{K}"]); ix = Index(DSN); calib = load_calib(DSN); v_fit = ix.train_fit_speed()
    yaw = np.array([ix.local_path(int(z["traj"][k]), int(z["t"][k]), 8)[1] for k in range(len(s32))])
    ok = np.where(np.abs(yaw) >= 0.35)[0]
    k = int(ok[np.argmin(np.abs(s32[ok] - np.median(s32)))])

    tb = json.load(open(RUNS / "v3" / "tune_speedprior.json"))
    _, prior = load_models(None, tb["prior"], "cpu")
    w3, _ = load_models(str(RUNS / "v17" / "W3" / "residual.pt"), None, "cpu")
    key = "vo_speed_v3" if "vo_speed_v3" in calib else "vo_speed"
    sp = tuple(np.asarray(a)[k:k + 1] for a in speed_estimate(z["speed_est"], calib, key))
    N = len(z["t"])
    zk = {n: (v[k:k + 1] if (v.ndim > 0 and v.shape[0] == N) else v) for n, v in z.items()}
    rec = {}

    def hook(prior_, residual, ctx):
        logits, mu, _ = prior_(*ctx["prior_in"])
        top = logits.topk(K, dim=1).indices
        xy = torch.gather(mu, 1, top[..., None, None].expand(-1, -1, *mu.shape[2:]))
        yw = path_yaw_end(xy)
        ends = torch.cat([xy[:, :, -1], yw[..., None]], -1)
        s = expert2_scores(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], ctx["feat_g"], ctx["cal_g"], ends, residual)
        rec.update(logits=logits[0], mu=mu[0], top=top[0], xy=xy[0], yaw=yw[0], ends=ends[0], s=s[0], ctx=ctx)
        return None

    run_cfg(DSN, zk, calib, w3, prior, hook, sp, v_fit, dev="cpu")
    best = int(rec["s"].argmax())
    pick, pick_yaw = rec["xy"][best].numpy(), float(rec["yaw"][best])
    ate = float(metrics(DSN, ix, zk, pick[None], np.array([pick_yaw]))[0, 0])
    assert abs(ate - s32[k]) < 1e-3, f"S-{K} not reproduced on CPU: {ate} vs logged {s32[k]}"

    # ---- renders at candidate end poses (the same computation as goal.expert2_scores)
    ctx = rec["ctx"]; fc, fg, dc = ctx["feat_c"], ctx["feat_g"], ctx["depth_c"]; Kc, hc, pc = ctx["cal_c"]
    dsky = G.sky_fill(dc, Kc, pc)

    def render(i):
        xi = rec["ends"][i][None]
        Ft, M, Dt = G.transport(fc, dsky, Kc, hc, pc, xi, Kc, hc, pc, (GRID_H, GRID_W))
        ray = G.ray_embedding(Kc, GRID_H, GRID_W, Ft.device)
        Ds = F.adaptive_avg_pool2d(dsky[:, None], (GRID_H, GRID_W))[:, 0]
        Fh, _, _ = w3(Ft, M, Dt, ray, fc, Ds, ray)
        w = M + 0.3 * (1 - M)
        sc = float(((F.cosine_similarity(Fh, fg, dim=1) * w).sum() / w.sum()))
        assert abs(sc - float(rec["s"][i])) < 1e-4, (sc, float(rec["s"][i]))
        return Ft[0].numpy(), (M[0] > 0.5).numpy(), Fh[0].numpy(), float(M[0].mean())

    stack = np.concatenate([fc[0, :3].reshape(3, -1).numpy(), fg[0, :3].reshape(3, -1).numpy()], 1)
    lo, hi = np.percentile(stack, 2, 1), np.percentile(stack, 98, 1)
    save_grid(rgb_of(fc[0].numpy(), lo, hi), OUT / "feat_c.png")
    save_grid(rgb_of(fg[0].numpy(), lo, hi), OUT / "feat_g.png")
    Ft, Mb, Fh, mcov = render(best)
    save_grid(rgb_of(Ft, lo, hi), OUT / "transport.png", mask=Mb)
    save_grid(rgb_of(Fh, lo, hi), OUT / "render.png")
    s = rec["s"].numpy(); order = np.argsort(-s)
    shown = {"best": int(order[0]), "median": int(order[len(order) // 2]), "lowest": int(order[-1])}
    for nm, i in shown.items():
        save_grid(rgb_of(render(i)[2], lo, hi), OUT / f"render_{nm}.png")
    dnp = dc[0].numpy(); valid = dnp > 0                                  # MoGe-2 marks sky / invalid as 0
    inv = np.where(valid, 1.0 / np.maximum(dnp, 0.3), 0.0)
    cmap_png(inv, OUT / "depth.png", "magma", 0.0, np.percentile(inv[valid], 99), size=(160, 120))
    colorbar_png(OUT / "viridis_bar.png")

    # ---- frames
    name, t, tr = str(z["names"][k]), int(z["t"][k]), int(z["traj"][k])
    for q in range(4):
        Image.open(DATA / DSN / name / f"{t - 3 + q}.jpg").convert("RGB").resize((160, 120), Image.BICUBIC).save(OUT / f"ctx_{q}.jpg", quality=90)
    Image.open(DATA / DSN / name / f"{t + 8}.jpg").convert("RGB").resize((160, 120), Image.BICUBIC).save(OUT / "goal.jpg", quality=90)

    # ---- path plots (metres, body frame of o_t; one window for both)
    gt, gyaw = ix.local_path(tr, t, 8)
    mu = rec["mu"].numpy(); prob = torch.softmax(rec["logits"], -1).numpy(); top = rec["top"].numpy(); cands = rec["xy"].numpy()
    pts = np.concatenate([cands.reshape(-1, 2), gt, np.zeros((1, 2))])
    px, py = -pts[:, 1], pts[:, 0]
    half = 0.5 * max(px.max() - px.min(), py.max() - py.min()) * 1.15 + 0.3
    cx, cy = 0.5 * (px.max() + px.min()), 0.5 * (py.max() + py.min())
    lim = ((cx - half, cx + half), (cy - half - 0.05 * half, cy + half - 0.05 * half))
    prior_plot(OUT / "prior.png", mu, prob, top, lim)
    marks = [(shown["best"], "o"), (shown["median"], "s"), (shown["lowest"], "D")]
    score_plot(OUT / "scores.png", cands, s, pick, gt, lim, marks)
    score_bars(OUT / "score_bars.png", s, best, marks)

    # ---- v2 (reference-style) panels
    anchors = prior.anchors.numpy()
    art_anchors(OUT / "v2_anchors.png", anchors, prob)
    ref_idx = art_refined(OUT / "v2_refined.png", anchors, mu, prob)
    art_candidates(OUT / "v2_candidates.png", cands, prob[top])
    rgb_cells = rgb_of(fc[0].numpy(), lo, hi)
    art_bev(OUT / "v2_bev.png", dc, Kc, hc, pc, rgb_cells, rec["ends"][best].numpy(), pick, np.radians(calib["fov_x_deg"]))
    rnd = {nm: (rgb_of(render(i)[2], lo, hi) * 255).astype(np.uint8) for nm, i in shown.items()}
    art_foresight(OUT / "v2_foresight.png", cands, s, shown, rnd)
    art_exec(OUT / "v2_exec.png", cands, pick, gt)
    art_bars(OUT / "v2_bars.png", s, best)

    prov = {"script": "trnwm/trnwm/fig_iccv_overview.py", "dataset": DSN, "cache": "runs/v19/itemcache_dev",
            "dev_result": "runs/v19/dev.json", "item_index": k, "trajectory": name, "t": t, "goal_t": t + 8,
            "rule": "RECON dev items; |GT end yaw| >= 0.35 rad; S-32 legacy ATE closest to the median S-32 ATE over all 300 items",
            "n_items_with_turn": int(len(ok)), "item_S32_ate_legacy": round(float(s32[k]), 4),
            "median_S32_ate_legacy": round(float(np.median(s32)), 4), "reproduced_ate_legacy_cpu": round(ate, 4),
            "K": K, "selected_candidate": best, "selected_end_pose_m_rad": [round(float(v), 3) for v in rec["ends"][best].tolist()],
            "gt_end_pose_m_rad": [round(float(v), 3) for v in list(gt[-1]) + [gyaw]],
            "scores": {"max": round(float(s.max()), 4), "median": round(float(np.median(s)), 4), "min": round(float(s.min()), 4)},
            "shown_renders": {nm: {"candidate": i, "score": round(float(s[i]), 4), "prior_rank": int(i)} for nm, i in shown.items()},
            "selected_prior_rank": best, "scores_by_prior_rank": [round(float(v), 4) for v in s], "prior_mass_top32": round(float(prob[top].sum()), 3),
            "coverage_fraction_selected": round(float(Mb.mean()), 3), "refined_panel_components": [int(i) for i in ref_idx],
            "fov_x_deg": round(float(calib["fov_x_deg"]), 2),
            "paths_drawn": "v2_* images draw paths as cubic splines through the origin and the 8 waypoints (waypoints unchanged)",
            "note": "Illustration only. Feature maps show PCA channels 0-2 of the frozen DINOv2-S features, one colour scale for "
                    "current, goal, transported and predicted maps; grey cells are not co-visible. Candidates are indexed by "
                    "prior rank (0 = most probable)."}
    json.dump(prov, open(OUT / "provenance.json", "w"), indent=1)
    print(json.dumps(prov, indent=1))


if __name__ == "__main__":
    main()
