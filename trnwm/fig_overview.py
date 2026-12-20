"""Real example panels for the method-overview figure (docs/ijcai/figures/trnwm_overview.drawio).

Re-runs, for ONE item, exactly the seed-0 evaluation chunk of the supplementary Bayes-risk run on the seed-0 MatNWM-protocol
draw (runs/v14/matnwm500, cache runs/v4/itemcache_matnwm500): same chunk (so the same K=4 reference goals), same prior
sample generator seed, same temperature T (runs/v14/e10/calib.json). Nothing here is tuned; the images are illustrations.

Item rule (fixed before looking at the images): RECON; among items whose ground-truth end yaw satisfies |yaw| >= 0.35 rad
(a visible turn, so that transport visibly moves the view), take the one whose Bayes-risk ATE (mean over the run's
3 evaluation seeds, runs/v14/matnwm500/eval_recon.npz) is closest to the median Bayes-risk ATE over all 500 RECON items.

Renders (transported map, coverage, residual render, variance) are shown for the highest-weight prior sample at the middle
Gauss-Hermite node (s = 1).

python -m trnwm.fig_overview   ->   docs/ijcai/figures/assets/*.png|jpg, provenance.json
"""
import json

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import geometry as G
from .config import DATA, GRID_H, GRID_W, ROOT, RUNS
from .e10 import CHUNK, E10, ctx_from_cache, mbr_pick, models
from .eval_items import Index
from .planner import plan
from .prepare import load_calib
from .speed_table import speed_estimate
from .trl import DEV, N_ANCH_SAMPLES, SIG_LOGS, sample_prior
from .trl2 import GH_Z, REF_SHIFTS, gh_ll, marg

DSN = "recon"
CACHE = RUNS / "v4" / "itemcache_matnwm500"
RUN = RUNS / "v14" / "matnwm500"
OUT = ROOT / "docs" / "ijcai" / "figures" / "assets"
UP = 8                                        # 12x16 grid -> 96x128 thumbnails


def pick_item(z, ix):
    e = np.load(RUN / f"eval_{DSN}.npz", allow_pickle=True)
    ate = e["m_BR"][:, 0]
    yaw = np.array([ix.local_path(int(z["traj"][k]), int(z["t"][k]), 8)[1] for k in range(len(ate))])
    ok = np.where(np.abs(yaw) >= 0.35)[0]
    k = int(ok[np.argmin(np.abs(ate[ok] - np.median(ate)))])
    return k, float(ate[k]), float(np.median(ate)), int(len(ok))


def rgb_of(feat, lo, hi):
    x = (feat[:3] - lo[:, None, None]) / (hi - lo)[:, None, None]
    return np.clip(x, 0, 1).transpose(1, 2, 0)


def save_grid(rgb, path, mask=None):
    im = (rgb * 255).astype(np.uint8)
    if mask is not None:
        im[~mask] = (222, 222, 222)
    Image.fromarray(im).resize((GRID_W * UP, GRID_H * UP), Image.NEAREST).save(path, optimize=True)


def cmap_png(a, path, cmap, lo, hi, size=(GRID_W * UP, GRID_H * UP), resample=Image.NEAREST):
    import matplotlib
    c = matplotlib.colormaps[cmap](np.clip((a - lo) / (hi - lo), 0, 1))[..., :3]
    Image.fromarray((c * 255).astype(np.uint8)).resize(size, resample).save(path, optimize=True)


def path_plot(path, spaths, w, gt, pick=None, lim=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(1.55, 1.55), dpi=250)
    xy = lambda p: (-p[..., 1], p[..., 0])               # body frame (x forward, y left) -> plot (right, up)
    if w is None:                                       # every N_ANCH_SAMPLES-th sample is an anchor mean (eps = 0)
        for i, p in enumerate(spaths):
            m = i % N_ANCH_SAMPLES == 0
            ax.plot(*xy(np.vstack([[0, 0], p])), color="#555555" if m else "#a0a0a0", lw=0.7 if m else 0.35, alpha=0.8 if m else 0.3)
    else:
        o = np.argsort(w); wn = w / w.max()
        cm = matplotlib.colormaps["Reds"]
        for i in o:
            ax.plot(*xy(np.vstack([[0, 0], spaths[i]])), color=cm(0.25 + 0.75 * wn[i]), lw=0.3 + 0.6 * wn[i], alpha=0.15 + 0.85 * wn[i])
    ax.plot(*xy(np.vstack([[0, 0], gt])), color="black", lw=1.0, ls=(0, (2.5, 1.5)))
    if pick is not None:
        ax.plot(*xy(np.vstack([[0, 0], pick])), color="#1f4e9c", lw=1.6)
    ax.plot([0], [0], marker="^", color="black", ms=3.5)
    ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1]); ax.set_aspect("equal"); ax.axis("off")
    x0, y0 = lim[0][0] + 0.06 * (lim[0][1] - lim[0][0]), lim[1][0] + 0.05 * (lim[1][1] - lim[1][0])
    ax.plot([x0, x0 + 1.0], [y0, y0], color="black", lw=1.0)
    ax.text(x0 + 0.5, y0 + 0.03 * (lim[1][1] - lim[1][0]), "1 m", ha="center", va="bottom", fontsize=5)
    fig.subplots_adjust(0, 0, 1, 1); fig.savefig(path, transparent=True); plt.close(fig)


def extra_plot(path, gt, lim, ends=None, val=None, cands=None, pick=None):
    """End-point scatter coloured by val (likelihood map) or candidate paths, same frame/window as path_plot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(1.55, 1.55), dpi=250)
    xy = lambda p: (-p[..., 1], p[..., 0])
    if ends is not None:
        o = np.argsort(val)
        ax.scatter(*xy(ends[o]), c=val[o], cmap="viridis", s=5, linewidths=0, vmin=np.percentile(val, 5), vmax=val.max())
    if cands is not None:
        for c in cands:
            ax.plot(*xy(np.vstack([[0, 0], c])), color="#7a8fb0", lw=0.5, alpha=0.7)
    if pick is not None:
        ax.plot(*xy(np.vstack([[0, 0], pick])), color="#1f4e9c", lw=1.6)
    ax.plot(*xy(np.vstack([[0, 0], gt])), color="black", lw=1.0, ls=(0, (2.5, 1.5)))
    ax.plot([0], [0], marker="^", color="black", ms=3.5)
    ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1]); ax.set_aspect("equal"); ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1); fig.savefig(path, transparent=True); plt.close(fig)


@torch.no_grad()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, residual, prior, head, sd = models()
    T = json.load(open(E10 / "calib.json"))["T"]
    z = dict(np.load(CACHE / f"{DSN}.npz")); calib_ = load_calib(DSN); ix = Index(DSN); v_fit = ix.train_fit_speed()
    sp = speed_estimate(z["speed_est"], calib_, "vo_speed_v3" if "vo_speed_v3" in calib_ else "vo_speed")
    k, ate_k, ate_med, n_turn = pick_item(z, ix)
    a = (k // CHUNK) * CHUNK; N = len(z["t"]); sl = slice(a, min(a + CHUNK, N)); B = sl.stop - sl.start; j = k - a
    sd_ = 0                                                                 # evaluation seed 0 of the run
    ctx = ctx_from_cache(z, calib_, prior, sp, v_fit, sl, sd_)
    o = plan(ctx, cfg, prior=prior, residual=residual)
    top = o["parts"]["top"]; ar = torch.arange(B, device=DEV)[:, None]
    cxy, cyaw = o["cand_xy"][ar, top], o["cand_yaw"][ar, top]
    spaths, sends, _, lwp = sample_prior(prior, ctx["prior_in"], torch.Generator(device=DEV).manual_seed(100000 * sd_ + a))
    fg = ctx["feat_g"]; refs = [torch.roll(fg, shifts=s % B, dims=0) for s in REF_SHIFTS]
    ls = gh_ll(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], [fg] + refs, sends, residual, head, sd)
    lw = lwp + marg(ls[0] - torch.stack(ls[1:]).mean(0), T)
    w = torch.softmax(lw, -1)
    bxy, _ = mbr_pick(cxy, cyaw, spaths, w)

    # ---- frames
    name, t, tr = str(z["names"][k]), int(z["t"][k]), int(z["traj"][k])
    for s in range(t - 3, t + 1):
        Image.open(DATA / DSN / name / f"{s}.jpg").convert("RGB").resize((160, 120), Image.BICUBIC).save(OUT / f"ctx_{s - t + 3}.jpg", quality=88)
    Image.open(DATA / DSN / name / f"{t + 8}.jpg").convert("RGB").resize((160, 120), Image.BICUBIC).save(OUT / "goal.jpg", quality=88)

    # ---- front end
    fc = ctx["feat_c"][j:j + 1]; fgj = fg[j:j + 1]; dc = ctx["depth_c"][j:j + 1]
    stack = np.concatenate([fc[0, :3].reshape(3, -1).cpu().numpy(), fgj[0, :3].reshape(3, -1).cpu().numpy()], 1)
    lo, hi = np.percentile(stack, 2, 1), np.percentile(stack, 98, 1)
    save_grid(rgb_of(fc[0].cpu().numpy(), lo, hi), OUT / "feat_c.png")
    save_grid(rgb_of(fgj[0].cpu().numpy(), lo, hi), OUT / "feat_g.png")
    dnp = dc[0].cpu().numpy(); valid = dnp > 0                               # MoGe-2 marks sky / invalid as 0
    inv = np.where(valid, 1.0 / np.maximum(dnp, 0.3), 0.0)                    # near = bright, invalid = far (dark)
    cmap_png(inv, OUT / "depth.png", "magma", 0.0, np.percentile(inv[valid], 99), size=(160, 120), resample=Image.BILINEAR)

    # ---- render at the highest-weight sample, s = 1
    i_star = int(w[j].argmax())
    xi = sends[j:j + 1, i_star]
    cal = tuple(c[j:j + 1] for c in ctx["cal_c"])
    Ft, M, Dt = G.transport(fc, dc, *cal, xi, *cal, (GRID_H, GRID_W))
    ray = G.ray_embedding(cal[0], GRID_H, GRID_W, DEV)
    Ds = F.adaptive_avg_pool2d(dc[:, None], (GRID_H, GRID_W))[:, 0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        F_hat, D_hat, _ = residual(Ft, M, Dt, ray, fc, Ds, ray)
    logv = head(F_hat.float(), M, D_hat.float(), ray)
    Mb = (M[0] > 0.5).cpu().numpy()
    save_grid(rgb_of(Ft[0].float().cpu().numpy(), lo, hi), OUT / "transport.png", mask=Mb)
    cmap_png(M[0].float().cpu().numpy(), OUT / "coverage.png", "gray", 0, 1)
    save_grid(rgb_of(F_hat[0].float().cpu().numpy(), lo, hi), OUT / "render.png")
    lv = logv[0].cpu().numpy()
    cmap_png(lv, OUT / "variance.png", "viridis", np.percentile(lv, 2), np.percentile(lv, 98))

    # ---- prior samples and posterior (metres, body frame of o_t)
    gt, gyaw = ix.local_path(tr, t, 8)
    P = spaths[j].cpu().numpy(); W = w[j].cpu().numpy(); pick = bxy[j].cpu().numpy()
    r = max(np.linalg.norm(gt[-1]), np.linalg.norm(pick[-1]))                  # window: start, GT end and pick, with margin
    half = 1.5 * r; cx, cy = -0.5 * gt[-1][1], 0.5 * gt[-1][0] + 0.15 * r
    lim = ((cx - half, cx + half), (cy - half, cy + half))
    path_plot(OUT / "prior_samples.png", P, None, gt, lim=lim)
    hp = 0.95 * r; cyp = 0.5 * gt[-1][0] + 0.25 * r                         # tighter window: posterior mass is near the GT
    path_plot(OUT / "posterior.png", P, W, gt, pick=pick, lim=((cx - hp, cx + hp), (cyp - hp, cyp + hp)))

    lim_post = ((cx - hp, cx + hp), (cyp - hp, cyp + hp))
    lbar = marg(ls[0] - torch.stack(ls[1:]).mean(0), T)[j].cpu().numpy()        # world-model evidence per sample (no prior)
    extra_plot(OUT / "lbar.png", gt, lim_post, ends=P[:, -1], val=lbar)
    hc = 0.75 * r; cyc = 0.5 * gt[-1][0] + 0.1 * r                          # candidates: tighter window
    extra_plot(OUT / "candidates.png", gt, ((cx - hc, cx + hc), (cyc - hc, cyc + hc)), cands=cxy[j].cpu().numpy(), pick=pick)

    # ---- transported view at the three Gauss-Hermite scale nodes (same sample)
    for q, zq in enumerate(GH_Z.tolist()):
        sq = float(np.exp(SIG_LOGS * zq))
        Fq, Mq, _ = G.transport(fc, dc * sq, *cal, xi, *cal, (GRID_H, GRID_W))
        save_grid(rgb_of(Fq[0].float().cpu().numpy(), lo, hi), OUT / f"transport_s{q + 1}.png", mask=(Mq[0] > 0.5).cpu().numpy())

    # ---- the K = 4 reference goals actually used for this item (torch.roll within the chunk)
    ref_items = [a + (j - sh % B) % B for sh in REF_SHIFTS]
    for q, ri in enumerate(ref_items):
        Image.open(DATA / DSN / str(z["names"][ri]) / f"{int(z['t'][ri]) + 8}.jpg").convert("RGB").resize((120, 90), Image.BICUBIC).save(OUT / f"refgoal_{q}.jpg", quality=88)

    ess = float(1.0 / (W ** 2).sum())
    prov = {"script": "trnwm/trnwm/fig_overview.py", "dataset": DSN, "cache": str(CACHE.relative_to(ROOT)),
            "run": str(RUN.relative_to(ROOT)), "item_index": k, "trajectory": name, "t": t, "goal_t": t + 8,
            "rule": "RECON; |GT end yaw| >= 0.35 rad; Bayes-risk ATE (mean of 3 eval seeds) closest to the dataset median",
            "n_items_with_turn": n_turn, "item_BR_ate_mean3seeds": ate_k, "median_BR_ate": float(np.median(np.load(RUN / f"eval_{DSN}.npz")["m_BR"][:, 0])),
            "eval_seed_reproduced": sd_, "chunk": [a, sl.stop], "T": T, "n_prior_samples": int(P.shape[0]),
            "n_candidates": int(cxy.shape[1]), "render_sample": i_star, "render_scale_node": "s=1 (z=0)",
            "render_end_pose_m_rad": [round(float(v), 4) for v in xi[0].tolist()],
            "gt_end_pose_m_rad": [round(float(v), 4) for v in list(gt[-1]) + [gyaw]],
            "posterior_ESS": round(ess, 1), "coverage_fraction": round(float(Mb.mean()), 3),
            "pick_end_m": [round(float(v), 3) for v in pick[-1]],
            "reference_goal_items": ref_items, "scale_nodes": [round(float(np.exp(SIG_LOGS * zq)), 4) for zq in GH_Z.tolist()],
            "pick_rmse_vs_gt_m": round(float(np.sqrt(((pick - gt) ** 2).sum(-1).mean())), 3),
            "note": "Illustration only. Feature maps show PCA channels 0-2 of the frozen DINOv2-S features, one colour scale "
                    "for current, goal, transported and rendered maps; grey cells in the transported map are not co-visible."}
    json.dump(prov, open(OUT / "provenance.json", "w"), indent=1)
    print(json.dumps(prov, indent=1))


if __name__ == "__main__":
    main()
