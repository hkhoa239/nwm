"""Qualitative: why TR-NWM picks better paths although its feature predictions are no better than a generative model's.

Score maps over a grid of candidate END POINTS (top-down, robot at the origin, forward = up), for the Fig. 3 test items
(SCAND: nearly straight; RECON: a turn), goal 8 steps ahead:
  (1) RAE-NWM-B: its planner's own score (DINO-latent distance of the imagined final frame to the goal), straight-line
      candidates in its own 'line' convention, one sample each (trnwm.baseline_frames grid; qualitative only);
  (2) TR-NWM goal likelihood alone (centred, scale-marginalized, tempered; end yaw = straight-line heading);
  (3) TR-NWM metric path prior, end-point density;
  (4) posterior = prior x likelihood, with the plan the Bayes-risk planner actually chose (seed-0 evaluation context).
Everything is computed on the grid; no metric is reported (the distances in provenance.json are descriptive checks).

python -m trnwm.landscape_qual grid    # write the shared grids (run first)
python -m trnwm.landscape_qual maps    # our maps + figure (after trnwm.baseline_frames grid <ds>)
"""
import json
import sys

import numpy as np
import torch

from .config import ROOT, RUNS
from .e10 import CHUNK, E10, ctx_from_cache, mbr_pick, models
from .eval_items import Index
from .planner import plan
from .prepare import load_calib
from .speed_table import speed_estimate
from .trl import DEV, sample_prior
from .trl2 import REF_SHIFTS, gh_ll, marg

OUT = ROOT / "docs" / "ijcai" / "figures" / "assets_landscape"
SRC = ROOT / "docs" / "ijcai" / "figures" / "assets_qualitative" / "provenance.json"
CACHE = RUNS / "v4" / "itemcache_matnwm500"
DSS = ("scand", "recon")
NG = 19                                      # grid points per axis (goal-similarity panels: same candidates for both models)
NF = 61                                      # fine grid for the prior and posterior panels


def item(ds):
    it = json.load(open(SRC))["items"][ds]
    z = dict(np.load(CACHE / f"{ds}.npz")); ix = Index(ds)
    r = it["item_index"]; P, yaw = ix.local_path(int(z["traj"][r]), int(z["t"][r]), 8)
    return it, z, ix, r, P, yaw


def grid():
    OUT.mkdir(parents=True, exist_ok=True)
    for ds in DSS:
        it, z, ix, r, P, yaw = item(ds)
        L = float(np.linalg.norm(P[-1]))
        xs = np.linspace(0.1 * L, 2.0 * L, NG)                 # forward (m)
        ys = np.linspace(-0.95 * L, 0.95 * L, NG)              # lateral, + = left (m)
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        json.dump({"ds": ds, "trajectory": it["trajectory"], "t": it["t"], "item_index": r, "xs": xs.tolist(), "ys": ys.tolist(),
                   "points": np.stack([X.ravel(), Y.ravel()], 1).tolist(), "gt_path": P.tolist(), "gt_yaw": float(yaw)},
                  open(OUT / f"grid_{ds}.json", "w"))
        print(ds, "grid written: L = %.2f m, %d points" % (L, NG * NG))


@torch.no_grad()
def our_maps(ds):
    cfg, residual, prior, head, sd = models(); T = json.load(open(E10 / "calib.json"))["T"]
    g = json.load(open(OUT / f"grid_{ds}.json"))
    it, z, ix, r, P, yaw = item(ds)
    calib_ = load_calib(ds); v_fit = ix.train_fit_speed()
    sp = speed_estimate(z["speed_est"], calib_, "vo_speed_v3" if "vo_speed_v3" in calib_ else "vo_speed")
    N = len(z["t"]); a = (r // CHUNK) * CHUNK; sl = slice(a, min(a + CHUNK, N)); B = sl.stop - sl.start; j = r - a
    ctx = ctx_from_cache(z, calib_, prior, sp, v_fit, sl, 0)                         # seed-0 evaluation context
    o = plan(ctx, cfg, prior=prior, residual=residual)
    top = o["parts"]["top"]; ar = torch.arange(B, device=DEV)[:, None]
    cxy, cyaw = o["cand_xy"][ar, top], o["cand_yaw"][ar, top]
    spaths, sends, _, lwp = sample_prior(prior, ctx["prior_in"], torch.Generator(device=DEV).manual_seed(a))
    fg = ctx["feat_g"]; refs = [torch.roll(fg, shifts=s % B, dims=0) for s in REF_SHIFTS]
    ls = gh_ll(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], [fg] + refs, sends, residual, head, sd)
    w = torch.softmax(lwp + marg(ls[0] - torch.stack(ls[1:]).mean(0), T), -1)
    plan_xy = mbr_pick(cxy, cyaw, spaths, w)[0][j].cpu().numpy()                     # the Bayes action actually chosen
    # goal likelihood (end yaw = straight-line heading, as the baseline's line candidates), rendered for item j only with
    # its own reference goals (refs[k][j] is item j's k-th reference goal in the evaluation chunk)
    cal_j = tuple(c[j:j + 1] for c in ctx["cal_c"])
    goals_j = [x[j:j + 1] for x in [fg] + refs]

    def lik(p):
        p = torch.as_tensor(p, dtype=torch.float32, device=DEV)
        e = torch.cat([p, torch.atan2(p[:, 1], p[:, 0])[:, None]], 1)[None].contiguous()
        lg = gh_ll(ctx["feat_c"][j:j + 1], ctx["depth_c"][j:j + 1], cal_j, goals_j, e, residual, head, sd)
        return marg(lg[0] - torch.stack(lg[1:]).mean(0), T)[0].cpu().numpy()

    logits, mu, logsig = prior(*ctx["prior_in"])
    pi = torch.softmax(logits[j], -1); m_end = mu[j, :, -1, :]; s2 = torch.exp(logsig[j]) ** 2

    def logprior(p):              # end-point density of the anchor mixture (per-step isotropic noise -> end variance s^2)
        p = torch.as_tensor(p, dtype=torch.float32, device=DEV)
        d2 = ((p[:, None, :] - m_end[None]) ** 2).sum(-1)
        return torch.logsumexp(torch.log(pi)[None] - 0.5 * d2 / s2[None] - torch.log(2 * np.pi * s2)[None], -1).cpu().numpy()

    xs, ys = np.array(g["xs"]), np.array(g["ys"])
    hx, hy = 0.5 * (xs[1] - xs[0]), 0.5 * (ys[1] - ys[0])                          # same extent as the coarse cells
    fx, fy = np.linspace(xs[0] - hx, xs[-1] + hx, NF), np.linspace(ys[0] - hy, ys[-1] + hy, NF)
    FX, FY = np.meshgrid(fx, fy, indexing="ij"); fine = np.stack([FX.ravel(), FY.ravel()], 1)
    return {"lbar": lik(np.array(g["points"])), "lbar_fine": lik(fine), "logprior_fine": logprior(fine), "fx": fx, "fy": fy,
            "plan": plan_xy, "cands": cxy[j].cpu().numpy()}


def plot(maps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "svg.fonttype": "none"})
    fig, axs = plt.subplots(len(DSS), 4, figsize=(9.2, 2.65 * len(DSS)), constrained_layout=True)
    titles = ("RAE-NWM-B: goal similarity", "TR-NWM: goal likelihood", "TR-NWM: metric path prior", "posterior → plan")
    prov = {}
    for r_, ds in enumerate(DSS):
        g = json.load(open(OUT / f"grid_{ds}.json")); m = maps[ds]
        xs, ys = np.array(g["xs"]), np.array(g["ys"]); gt = np.array(g["gt_path"]); pts = np.array(g["points"])
        rae = np.load(OUT / f"rae_cost_{ds}.npz")["cost"] if (OUT / f"rae_cost_{ds}.npz").exists() else None
        lin = lambda s: (s - s.min()) / max(s.max() - s.min(), 1e-9)          # score shape, 1 = best candidate
        lp, lb = m["logprior_fine"], m["lbar_fine"]
        logscale = lambda v: np.clip((v - v.max() + 6.0) / 6.0, 0, 1)         # densities: top 6 nats, log scale
        pri = logscale(lp); post = logscale(lb + lp)
        panels = [None if rae is None else lin(-rae), lin(m["lbar"]), pri, post]
        grids = [(xs, ys), (xs, ys), (m["fx"], m["fy"]), (m["fx"], m["fy"])]
        best = {}
        for c, (ax, val) in enumerate(zip(axs[r_], panels)):
            y0 = xs[0] - 0.5 * (xs[1] - xs[0])
            ax.set_aspect("equal"); ax.set_xlim(-ys.max(), -ys.min()); ax.set_ylim(y0, xs[-1] + 0.5 * (xs[1] - xs[0]))
            gx, gy = grids[c]
            if val is not None:
                ax.pcolormesh(-gy, gx, val.reshape(len(gx), len(gy)), cmap="magma", shading="nearest", vmin=0, vmax=1)
            else:
                ax.text(0.5, 0.5, "not run", transform=ax.transAxes, ha="center", va="center")
            ax.plot(-np.r_[0, gt[:, 1]], np.r_[0, gt[:, 0]], color="white", lw=1.6, ls=(0, (3, 2)))
            ax.plot([-gt[-1, 1]], [gt[-1, 0]], marker="o", ms=6, mfc="none", mec="white", mew=1.6)
            ax.plot([0], [y0], marker="^", color="#7FD3FF", ms=9, clip_on=False, zorder=5)
            if c in (0, 1) and val is not None:
                k = int(np.argmax(val)); best[("rae", "lik")[c]] = pts[k].tolist()
                ax.plot([-pts[k, 1]], [pts[k, 0]], marker="x", ms=9, mew=2.4, color="#3CC8FF" if c == 0 else "#FFB000")
            if c == 3:
                ax.plot(-np.r_[0, m["plan"][:, 1]], np.r_[0, m["plan"][:, 0]], color="#FFB000", lw=2.2)
            ax.set_xticks([]); ax.set_yticks([])
            if r_ == 0:
                ax.set_title(titles[c], fontsize=9.5)
            if c == 0:
                ax.set_ylabel({"scand": "SCAND (straight)", "recon": "RECON (turn)"}[ds], fontsize=9.5)
        err = lambda p: round(float(np.linalg.norm(np.array(p) - gt[-1])), 3)
        prov[ds] = {"trajectory": g["trajectory"], "t": g["t"], "gt_end_m": gt[-1].round(3).tolist(),
                    "end_error_m": {"rae_best_grid_point": err(best["rae"]) if "rae" in best else None,
                                    "our_likelihood_best_grid_point": err(best["lik"]), "our_plan_end": err(m["plan"][-1])},
                    "note": "descriptive check on one item; grid spacing %.2f m forward, %.2f m lateral" % (xs[1] - xs[0], ys[1] - ys[0])}
    from matplotlib.lines import Line2D
    k = dict(ls="", markersize=8)
    fig.legend(handles=[Line2D([], [], color="#333333", lw=1.6, ls=(0, (3, 2)), label="true path"),
                        Line2D([], [], marker="o", mfc="none", mec="#333333", mew=1.6, label="true end", **k),
                        Line2D([], [], marker="x", color="#3CC8FF", mew=2.4, label="best goal similarity (RAE-NWM-B)", **k),
                        Line2D([], [], marker="x", color="#FFB000", mew=2.4, label="best goal likelihood (TR-NWM)", **k),
                        Line2D([], [], color="#FFB000", lw=2.2, label="TR-NWM plan (Bayes action)")],
               loc="lower center", ncol=5, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.045))
    fig.savefig(OUT / "landscape.png", dpi=250, bbox_inches="tight"); fig.savefig(OUT / "landscape.pdf", bbox_inches="tight"); plt.close(fig)
    json.dump(prov, open(OUT / "provenance.json", "w"), indent=1)
    print(json.dumps(prov, indent=1))


def main():
    if sys.argv[1:] == ["grid"]:
        grid()
    elif sys.argv[1:] == ["maps"]:
        maps = {}
        for ds in DSS:
            maps[ds] = our_maps(ds)
            np.savez(OUT / f"ours_{ds}.npz", **maps[ds])
        plot(maps)


if __name__ == "__main__":
    main()
