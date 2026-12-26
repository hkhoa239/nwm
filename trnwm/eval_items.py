"""Step 3, track 1: evaluate the pre-registered configurations (proposal/solutions_v4.md, Step 3) on the frozen S5 items.

E0 straight line at train-fit speed | E1p v2 prior top component | A v2 full | B v3 as selected | B4 B with v4 speed calib.
Primary contrast B - A (legacy ATE, paired, 95% bootstrap CI, Holm over datasets).

python -m trnwm.eval_items recon scand sacson tartan go_stanford
"""
import json
import sys

import numpy as np
import torch

from . import geometry as G
from .config import GRID_H, GRID_W, METRIC_WAYPOINT_SPACING, RUNS
from .eval_offline import load_models
from .goal import patch_points, speed_summary, summary_from_posterior
from .goal_table import e1_evidence, posterior
from .metrics import metric_errors, nwm_ate_rpe
from .planner import plan
from .prepare import load_calib, load_index
from .speed_table import speed_estimate

IC = RUNS / "v4" / "itemcache"
A_CFG = {"use_prior": True, "beta": 1.0, "use_expert2": True, "use_residual": True, "lam_2": 1.0, "tau": 0.1, "use_collision": True}


class Index:
    def __init__(self, ds):
        self.idx = load_index(ds)

    def pose(self, i, t):
        o = self.idx["offsets"][i] + t
        return self.idx["positions"][o], self.idx["yaw"][o]

    def rel_pose(self, i, t0, t1):
        p0, y0 = self.pose(i, t0); p1, y1 = self.pose(i, t1)
        d = p1 - p0; c, s = np.cos(y0), np.sin(y0)
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], np.arctan2(np.sin(y1 - y0), np.cos(y1 - y0))])

    def local_path(self, i, t0, n):
        P = np.stack([self.rel_pose(i, t0, t0 + k) for k in range(1, n + 1)])
        return P[:, :2], P[-1, 2]

    def train_fit_speed(self):
        off = self.idx["offsets"]; v = []
        for i in np.where(self.idx["split"] == 0)[0][::3]:
            L = int(off[i + 1] - off[i])
            for t in range(0, L - 8, 8):
                v.append(self.rel_pose(i, t, t + 8)[0] / 8)
        return float(np.mean(v))


@torch.no_grad()
def run_cfg(ds, z, calib, residual, prior, cfg, speed, v_fit, dev="cuda", bs=25, seed=0, critic=None):
    """Returns per-item planned xy (N,8,2), end yaw (N,), and candidate sets' oracle path (N,8,2) + yaw."""
    s = calib.get("depth_scale", 1.0)
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
    est = z["e1_est"]
    vh, vs, vok = speed if speed is not None else (None, None, None)
    pm, ps, pok = posterior(est, calib, 8, use_speed_prior=True, v_hat=vh, v_sd=vs)
    em, es_, _ = e1_evidence(est, calib)
    K = torch.tensor(calib["K_norm"], dtype=torch.float32)
    h, p = float(calib["height_m"]) * s, float(calib["pitch_rad"])
    xy_out, yaw_out, cand = [], [], []
    gen = torch.Generator(device=dev).manual_seed(seed)
    N = len(est)
    for a in range(0, N, bs):
        sl = slice(a, a + bs); B = len(range(N)[sl])
        fc = T(z["feats_c"][sl].astype(np.float32)); fg = T(z["feats_g"][sl].astype(np.float32))
        dc = T(z["depth_c"][sl].astype(np.float32)) * s
        cal = (K[None].expand(B, -1).to(dev), torch.full((B,), h, device=dev), torch.full((B,), p, device=dev))
        okt = torch.as_tensor(pok[sl], device=dev)
        e1 = {"xi": T(pm[sl]), "std": T(ps[sl]), "ok": okt, "n_inl": T(est[sl, 4]), "rms": T(est[sl, 5])}
        Xp, vp = patch_points(dc, *cal)
        dgrid = torch.where(vp, Xp[..., :2].norm(dim=-1), torch.zeros_like(vp, dtype=torch.float)).view(B, GRID_H, GRID_W)
        hgrid = torch.where(vp, Xp[..., 2], torch.zeros_like(vp, dtype=torch.float)).view(B, GRID_H, GRID_W)
        pts, pval = G.lift(dc, *cal)
        gsum = summary_from_posterior(T(em[sl]), T(es_[sl]), okt, e1["n_inl"])
        if prior is not None and prior.goal_dim == 10:
            spd = calib["speed_prior"]
            Lh = T(8 * vh[sl]) if vh is not None else torch.full((B,), 8 * spd["v_mean"], device=dev)
            Ls = T(8 * vs[sl]) if vs is not None else torch.full((B,), 8 * spd["v_std"], device=dev)
            gsum = torch.cat([gsum, speed_summary(Lh, Ls, T(vok[sl]) if vok is not None else torch.zeros(B, device=dev))], -1)
        ctx = {"feat_c": fc, "depth_c": dc, "cal_c": cal, "feat_g": fg, "cal_g": cal, "e1": e1,
               "depth_g": T(z["depth_g"][sl].astype(np.float32)) * s if "depth_g" in z else None,
               "points": pts.reshape(B, -1, 3), "pvalid": pval.reshape(B, -1), "gen": gen,
               "prior_in": (fc, fg, dgrid, hgrid, gsum), "fallback_L": torch.full((B,), 8 * v_fit, device=dev)}
        if vh is not None:
            ctx["L_prior"] = T(8 * vh[sl]); ctx["L_prior_sd"] = T(8 * vs[sl])
        if callable(cfg):                                                 # v21 diagnostics: per-batch hook, records go to `cand`
            cand.append(cfg(prior, residual, ctx))
            continue
        if isinstance(cfg, str) and cfg.startswith("simple:"):         # v19 simple planner (proposal/simple_planner_v19.md)
            from .simple_planner import simple_plan
            parts = cfg.split(":")
            xy, yw = simple_plan(prior, residual, ctx, int(parts[1]), two_way=len(parts) > 2 and parts[2] == "2way")
            xy_out.append(xy.cpu().numpy()); yaw_out.append(yw.cpu().numpy())
            continue
        if isinstance(cfg, str) and cfg.startswith("bayes"):          # v25 amendment 2: bayes or bayes:beta
            from .simple_planner import BETA, bayes_plan
            xy, yw = bayes_plan(prior, residual, ctx, float(cfg.split(":")[1]) if ":" in cfg else BETA)
            xy_out.append(xy.cpu().numpy()); yaw_out.append(yw.cpu().numpy())
            continue
        if isinstance(cfg, str) and cfg.startswith("mean:"):           # v25 mean:K:beta (proposal/prior_v25.md)
            from .simple_planner import mean_plan
            xy, yw = mean_plan(prior, residual, ctx, int(cfg.split(":")[1]), float(cfg.split(":")[2]))
            xy_out.append(xy.cpu().numpy()); yaw_out.append(yw.cpu().numpy())
            continue
        if isinstance(cfg, str) and cfg.startswith(("p2a:", "p2b:")):    # v22 P2 (proposal/p2_v22.md)
            from .simple_planner import p2_band, p2_rotate
            k = int(cfg.split(":")[1])
            xy, yw = (p2_band if cfg.startswith("p2a") else p2_rotate)(prior, residual, ctx, k)
            xy_out.append(xy.cpu().numpy()); yaw_out.append(yw.cpu().numpy())
            continue
        if cfg == "prior_top":
            logits, mu, _ = prior(*ctx["prior_in"])
            xy = mu[torch.arange(B, device=dev), logits.argmax(1)]
            d = xy[:, -1] - xy[:, -2]
            xy_out.append(xy.cpu().numpy()); yaw_out.append(torch.atan2(d[:, 1], d[:, 0]).cpu().numpy())
            continue
        o = plan(ctx, cfg, prior=prior, residual=residual, critic=critic)
        xy_out.append(o["xy"].cpu().numpy()); yaw_out.append(o["yaw"].cpu().numpy())
        cand.append((o["cand_xy"].cpu().numpy(), o["cand_yaw"].cpu().numpy()))
    if not xy_out:
        return None, None, cand
    return np.concatenate(xy_out), np.concatenate(yaw_out), cand


def metrics(ds, ix, z, xy, yaw):
    sp = METRIC_WAYPOINT_SPACING[ds]
    out = []
    for k in range(len(xy)):
        gt_xy, gt_yaw = ix.local_path(int(z["traj"][k]), int(z["t"][k]), 8)
        ate, rpe = nwm_ate_rpe(xy[k] / sp, gt_xy / sp)
        am, fde, dh = metric_errors(xy[k], float(yaw[k]), gt_xy, gt_yaw)
        out.append([ate, rpe, am, fde, dh])
    return np.array(out)


def boot_p(d, n=10000):
    rng = np.random.default_rng(0); m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), float(min(1.0, 2 * min((m <= 0).mean(), (m >= 0).mean())))


def main():
    import argparse
    from pathlib import Path
    global IC
    ap = argparse.ArgumentParser()
    ap.add_argument("ds", nargs="+")
    ap.add_argument("--cache", default=str(IC))
    ap.add_argument("--out", default=str(RUNS / "v4" / "eval_items.json"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    a = ap.parse_args()
    IC = Path(a.cache)
    dsets = a.ds
    tA = {"residual": str(RUNS / "v2" / "residual" / "residual.pt"), "prior": str(RUNS / "v2" / "prior" / "prior.pt")}
    tB = json.load(open(RUNS / "v3" / "tune_speedprior.json"))
    resA, priA = load_models(tA["residual"], tA["prior"], "cuda")
    resB, priB = load_models(tB["residual"], tB["prior"], "cuda")
    cfgB = tB["selected"]["cfg"]
    res = {}
    out = Path(a.out)
    for ds in dsets:
        try:
            res[ds] = eval_ds(ds, resA, priA, resB, priB, cfgB, a.seeds)
        except Exception as e:                   # one dataset failing must not lose the others
            print(f"[eval_items] {ds} FAILED: {type(e).__name__}: {e}", flush=True)
            continue
        prev = json.load(open(out)) if out.exists() else {}
        prev[ds] = res[ds]; json.dump(prev, open(out, "w"), indent=1)
    holm_update(out)


def holm_update(out):
    """Holm over all datasets present in eval_items.json for the primary contrast B - A."""
    res = json.load(open(out))
    ps = sorted((res[d]["B_minus_A_legacy_ate"][3], d) for d in res)
    m = len(ps); run = 0.0
    for k, (p, d) in enumerate(ps):
        run = max(run, min(1.0, (m - k) * p)); res[d]["B_minus_A_holm_p"] = run
    json.dump(res, open(out, "w"), indent=1)
    print("Holm-adjusted p (B - A):", {d: round(res[d]["B_minus_A_holm_p"], 4) for d in res}, flush=True)


def eval_ds(ds, resA, priA, resB, priB, cfgB, seeds=(0,)):
    if True:
        z = dict(np.load(IC / f"{ds}.npz"))
        calib = load_calib(ds); ix = Index(ds); v_fit = ix.train_fit_speed()
        key_b = "vo_speed_v3" if "vo_speed_v3" in calib else "vo_speed"
        spB = speed_estimate(z["speed_est"], calib, key_b); spB4 = speed_estimate(z["speed_est"], calib, "vo_speed")
        rows = {}
        straight = np.tile(np.stack([np.arange(1, 9) * v_fit, np.zeros(8)], 1)[None], (len(z["t"]), 1, 1))
        rows["E0_straight_train_speed"] = metrics(ds, ix, z, straight, np.zeros(len(z["t"])))
        xy, yw, _ = run_cfg(ds, z, calib, resA, priA, "prior_top", None, v_fit); rows["E1p_v2_prior_top"] = metrics(ds, ix, z, xy, yw)
        # stochastic planners: per-item metrics averaged over evaluation seeds (MatNWM protocol: mean over 3 seeds)
        seed_means = {}
        for name, args in (("A_v2_full", (resA, priA, A_CFG, None)), ("B_v3_selected", (resB, priB, cfgB, spB)),
                           ("B4_v3_v4speed", (resB, priB, cfgB, spB4))):
            per = []
            for sd in seeds:
                xy, yw, cand = run_cfg(ds, z, calib, args[0], args[1], args[2], args[3], v_fit, seed=sd)
                per.append(metrics(ds, ix, z, xy, yw))
                if name == "A_v2_full" and sd == seeds[0]:
                    candA = cand
            rows[name] = np.mean(per, 0)
            seed_means[name] = [float(p[:, 0].mean()) for p in per]
        # oracle: best candidate of A's candidate set (bounds proposal quality)
        ob = []
        k0 = 0
        for cxy, cyw in candA:
            for b in range(len(cxy)):
                gt_xy, _ = ix.local_path(int(z["traj"][k0]), int(z["t"][k0]), 8)
                j = int(np.sqrt(((cxy[b] - gt_xy[None]) ** 2).sum(-1).mean(-1)).argmin()); ob.append((cxy[b, j], cyw[b, j])); k0 += 1
        rows["oracle_A_candidates"] = metrics(ds, ix, z, np.stack([o[0] for o in ob]), np.array([o[1] for o in ob]))
        summ = {k: dict(zip(["ate", "rpe", "ate_m", "fde_m", "head_deg"], map(float, v.mean(0)))) for k, v in rows.items()}
        d = rows["B_v3_selected"][:, 0] - rows["A_v2_full"][:, 0]
        r = {"n": int(len(z["t"])), "items_sha256": str(z["items_sha256"]), "speed_key_B": key_b, "summary": summ,
             "seeds": list(seeds), "legacy_ate_per_seed": seed_means,
                   "per_item": {k: v.tolist() for k, v in rows.items()}, "B_minus_A_legacy_ate": boot_p(d),
                   "B4_minus_B_legacy_ate": boot_p(rows["B4_v3_v4speed"][:, 0] - rows["B_v3_selected"][:, 0])}
        print(f"\n== {ds} (n={len(z['t'])}) legacy ATE / RPE | metric ATE m | FDE m | heading deg")
        for k, m in summ.items():
            print(f"  {k:26s} {m['ate']:6.2f} {m['rpe']:6.2f} | {m['ate_m']:6.2f} | {m['fde_m']:6.2f} | {m['head_deg']:6.1f}", flush=True)
        b = r["B_minus_A_legacy_ate"]
        print(f"  B - A: {b[0]:+.3f} [{b[1]:+.3f}, {b[2]:+.3f}], bootstrap p {b[3]:.4f}", flush=True)
        return r


if __name__ == "__main__":
    main()
