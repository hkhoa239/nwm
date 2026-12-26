"""Offline evaluation on NWM's predefined 100-item planning sets (external/nwm/data_splits/<ds>/test/navigation_eval.pkl).

Reports the legacy NWM metric (translation-only ATE/RPE in step units, identical to NWM's evo call) and the
proposal's metric protocol (metric ATE, final position error, final heading error).

python -m trnwm.eval_offline --residual runs/residual/residual.pt --prior runs/prior/prior.pt
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import geometry as G
from .config import EVAL_DATASETS, GRID_H, GRID_W, METRIC_WAYPOINT_SPACING, NWM_CEM_MU, NWM_ACTION_MIN, NWM_ACTION_MAX, RUNS
from .data import DSCache
from .goal import patch_points, summary_from_posterior
from .goal_table import posterior, e1_evidence
from .config import CACHE
from .metrics import nwm_ate_rpe, metric_errors
from .planner import plan
from .prior import PathPrior
from .residual import Residual

# Published numbers on the same 100-item sets (NWM paper, Tab. 7; ATE/RPE, step units). For reference only.
PUBLISHED = {
    "GNM": {"recon": (1.87, 0.73), "sacson": (3.71, 1.00), "tartan": (6.65, 1.62), "scand": (2.12, 0.61)},
    "NoMaD": {"recon": (1.95, 0.53), "sacson": (3.73, 0.96), "tartan": (6.32, 1.31), "scand": (2.24, 0.49)},
    "NWM (planning, 1B)": {"recon": (1.13, 0.35), "sacson": (4.12, 0.96), "tartan": (5.63, 1.18), "scand": (1.28, 0.33)},
}


def train_fit_speed(c):
    """Mean forward displacement per step over training windows (an embodiment parameter: nominal speed)."""
    v = []
    for i in np.where(c.idx["split"] == 0)[0][::3]:
        L = c.traj_len(i)
        for t in range(0, L - 8, 8):
            v.append(c.rel_pose(i, t, t + 8)[0] / 8)
    return float(np.mean(v))


def straight(n, step):
    return np.stack([np.arange(1, n + 1) * step, np.zeros(n)], 1)


def load_models(res_path, prior_path, dev):
    residual = prior = None
    if res_path and Path(res_path).exists():
        ck = torch.load(res_path, map_location=dev)
        a = ck["args"]
        residual = Residual(d=a.get("d", 256), layers=a.get("layers", 6), use_source=not a.get("no_source", False),
                            action_embedding=a.get("action_embedding", False), soft=a.get("soft", False)).to(dev).eval()
        residual.load_state_dict(ck["model"])
        residual.sky = bool(a.get("sky", False))        # v16+: lift invalid above-horizon depth at 500 m (geometry.sky_fill)
    if prior_path and Path(prior_path).exists():
        ck = torch.load(prior_path, map_location=dev)
        cls = PathPrior
        if ck.get("args", {}).get("arch") == "attn":
            from .prior_attn import AttnPathPrior as cls
        prior = cls(ck["model"]["anchors"].cpu().numpy(), goal_dim=ck.get("goal_dim", 7)).to(dev).eval()
        prior.load_state_dict(ck["model"])
    return residual, prior


@torch.no_grad()
def evaluate(ds, residual, prior, cfgs, dev="cuda", bs=25, seed=0, speed=False, speed_const=None):
    """speed=True (v3): per-item visual speed prior from the context frames (trnwm.speed_table) in the goal posterior,
    the lattice scale and the planner's length term; and as path-prior input when the prior was trained with it."""
    c = DSCache(ds, in_ram=False)
    z = np.load(CACHE / ds / "e1_eval.npz")                 # precomputed keypoint-PnP Expert 1 on NWM's items
    items = [(int(i), int(t)) for i, t, _ in z["items"]]
    est_all = z["est"]
    vh = vs = vok = None
    if speed and speed_const is not None:             # (v, sd) m/step for every item, e.g. NWM's hand-set CEM prior
        vh, vs, vok = np.full(len(items), speed_const[0]), np.full(len(items), speed_const[1]), np.ones(len(items), bool)
    elif speed:
        from .speed_table import load_speed
        vh, vs, vok = load_speed(ds, "eval", c.calib)
    pm, ps, pok = posterior(est_all, c.calib, 8, use_speed_prior=True, v_hat=vh, v_sd=vs)
    pm0, ps0, _ = posterior(est_all, c.calib, 8, use_speed_prior=False)
    em, es_, _ = e1_evidence(est_all, c.calib)
    sp = METRIC_WAYPOINT_SPACING[ds]
    v_fit = train_fit_speed(c)
    mu = NWM_CEM_MU[ds][0]
    v_cem = ((mu + 1) / 2 * (NWM_ACTION_MAX[0] - NWM_ACTION_MIN[0]) + NWM_ACTION_MIN[0]) * sp   # metres per step
    gen = torch.Generator(device=dev).manual_seed(seed)
    res = {k: [] for k in ["straight_train_fit", "cem_prior_mean"] + list(cfgs) + ["prior_only", "oracle"]}
    e1_err = []
    timing = {}
    for s in range(0, len(items), bs):
        chunk = items[s:s + bs]
        B = len(chunk)
        rc = [c.row(i, t) for i, t in chunk]
        rg = [c.row(i, t + 8) for i, t in chunk]
        fc = torch.stack([c.frame(r)[0] for r in rc]).to(dev)
        dc = torch.stack([c.frame(r)[1] for r in rc]).to(dev)
        fg = torch.stack([c.frame(r)[0] for r in rg]).to(dev)
        dg = torch.stack([c.frame(r)[1] for r in rg]).to(dev)
        cal = (c.K[None].expand(B, -1).to(dev), torch.full((B,), c.h * c.depth_scale, device=dev), torch.full((B,), c.pitch, device=dev))
        sl = slice(s, s + B)
        T = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)
        e1_ok = pok[sl]
        okt = torch.as_tensor(e1_ok, device=dev)
        e1 = {"xi": T(pm[sl]), "std": T(ps[sl]), "ok": okt, "n_inl": T(est_all[sl, 4]), "rms": T(est_all[sl, 5])}
        e1_nop0 = {"xi": T(pm0[sl]), "std": T(ps0[sl]), "ok": okt, "n_inl": T(est_all[sl, 4]), "rms": T(est_all[sl, 5])}
        Xp, vp = patch_points(dc, *cal)
        dgrid = torch.where(vp, Xp[..., :2].norm(dim=-1), torch.zeros_like(vp, dtype=torch.float)).view(B, GRID_H, GRID_W)
        hgrid = torch.where(vp, Xp[..., 2], torch.zeros_like(vp, dtype=torch.float)).view(B, GRID_H, GRID_W)
        pts, pval = G.lift(dc, *cal)
        gsum = summary_from_posterior(T(em[sl]), T(es_[sl]), T(e1_ok), e1["n_inl"])
        if prior is not None and prior.goal_dim == 10:
            from .goal import speed_summary
            spd = c.calib["speed_prior"]
            Lh = T(8 * vh[sl]) if speed else torch.full((B,), 8 * spd["v_mean"], device=dev)
            Ls = T(8 * vs[sl]) if speed else torch.full((B,), 8 * spd["v_std"], device=dev)
            gsum = torch.cat([gsum, speed_summary(Lh, Ls, T(vok[sl]) if speed else torch.zeros(B, device=dev))], -1)
        ctx = {"feat_c": fc, "depth_c": dc, "cal_c": cal, "feat_g": fg, "cal_g": cal, "e1": e1,
               "points": pts.reshape(B, -1, 3), "pvalid": pval.reshape(B, -1), "gen": gen,
               "prior_in": (fc, fg, dgrid, hgrid, gsum),
               "fallback_L": torch.full((B,), 8 * v_fit, device=dev)}
        if speed:
            ctx["L_prior"] = T(8 * vh[sl]); ctx["L_prior_sd"] = T(8 * vs[sl])
        outs = {}
        for k, cfg in cfgs.items():
            cx = dict(ctx, e1=(e1 if cfg.get("speed_prior", True) else e1_nop0))
            torch.cuda.synchronize(); t0 = time.time()
            outs[k] = plan(cx, cfg, prior=prior if cfg.get("use_prior") else None, residual=residual)
            torch.cuda.synchronize(); timing.setdefault(k, []).append((time.time() - t0) / B)
        if prior is not None:
            logits, mu_p, _ = prior(*ctx["prior_in"])
            p_only = mu_p[torch.arange(B), logits.argmax(1)]
        for b, (i, t) in enumerate(chunk):
            gt_xy, gt_yaw = c.local_path(i, t, 8)
            gxi = c.rel_pose(i, t, t + 8)
            xi = e1["xi"][b].cpu().numpy()                 # fused posterior mean
            raw = est_all[s + b]
            raw_xy = raw[1:3] * c.depth_scale
            e1_err.append([np.linalg.norm(xi[:2] - gxi[:2]), abs(np.degrees(np.arctan2(np.sin(xi[2] - gxi[2]), np.cos(xi[2] - gxi[2])))),
                           xi[0] - gxi[0], float(e1_ok[b]),
                           np.linalg.norm(raw_xy - gxi[:2]) if e1_ok[b] else np.nan, abs(xi[1] - gxi[1])])

            def rec(xy, yaw_end):
                ate, rpe = nwm_ate_rpe(xy / sp, gt_xy / sp)
                am, fde, dh = metric_errors(xy, yaw_end, gt_xy, gt_yaw)
                return {"ate": ate, "rpe": rpe, "ate_m": am, "fde_m": fde, "head_deg": dh}

            res["straight_train_fit"].append(rec(straight(8, v_fit), 0.0))
            res["cem_prior_mean"].append(rec(straight(8, v_cem), 0.0))
            for k, o in outs.items():
                res[k].append(rec(o["xy"][b].cpu().numpy(), float(o["yaw"][b])))
            if prior is not None:
                pxy = p_only[b].cpu().numpy()
                d = pxy[-1] - pxy[-2]
                res["prior_only"].append(rec(pxy, float(np.arctan2(d[1], d[0]))))
            # oracle: best candidate of the richest variant (bounds proposal quality)
            last = outs[list(outs)[-1]]
            cxy = last["cand_xy"][b].cpu().numpy()
            ates = np.sqrt(((cxy - gt_xy[None]) ** 2).sum(-1).mean(-1))
            j = int(ates.argmin())
            res["oracle"].append(rec(cxy[j], float(last["cand_yaw"][b, j])))
    summ = {k: {m: float(np.mean([r[m] for r in v])) for m in v[0]} for k, v in res.items() if v}
    e1_err = np.array(e1_err)
    diag = {"n_items": len(items), "train_fit_speed_m_per_step": v_fit, "cem_prior_speed_m_per_step": v_cem,
            "expert1_ok_rate": float(e1_err[:, 3].mean()),
            "posterior_pos_err_m": float(np.median(e1_err[:, 0])), "posterior_lat_err_m": float(np.median(e1_err[:, 5])),
            "posterior_yaw_err_deg": float(np.median(e1_err[:, 1])), "posterior_forward_bias_m": float(np.median(e1_err[:, 2])),
            "raw_expert1_pos_err_m": float(np.nanmedian(e1_err[:, 4])) if np.isfinite(e1_err[:, 4]).any() else None,
            "planner_s_per_decision_batched": {k: float(np.mean(v)) for k, v in timing.items()},
            # per-item legacy ATE / RPE and metric ATE, in item order, for paired comparisons between runs
            "items": [list(x) for x in items],
            "per_item": {k: [[r["ate"], r["rpe"], r["ate_m"]] for r in v] for k, v in res.items() if v}}
    return summ, diag


DEFAULT_CFGS = {
    "G0_geometry_only": {"use_prior": False, "use_expert2": False, "use_collision": True},
    "TRNWM_lattice_E2": {"use_prior": False, "use_expert2": True, "use_residual": True, "lam_2": 1.0},
    "TRNWM_prior_proposals_b0": {"use_prior": True, "beta": 0.0, "use_expert2": True, "use_residual": True, "lam_2": 1.0},
    "TRNWM_full_b": {"use_prior": True, "beta": 0.02, "use_expert2": True, "use_residual": True, "lam_2": 1.0},
    "G0_no_speed_prior": {"use_prior": False, "use_expert2": False, "use_collision": True, "speed_prior": False},
    "TRNWM_full_b_no_speed_prior": {"use_prior": True, "beta": 0.02, "use_expert2": True, "use_residual": True, "lam_2": 1.0, "speed_prior": False},
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--residual", default=str(RUNS / "residual" / "residual.pt"))
    ap.add_argument("--prior", default=str(RUNS / "prior" / "prior.pt"))
    ap.add_argument("--ds", nargs="+", default=EVAL_DATASETS)
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--out", default=str(RUNS / "eval_offline.json"))
    a = ap.parse_args()
    dev = "cuda"
    residual, prior = load_models(a.residual, a.prior, dev)
    cfgs = json.loads(json.dumps(DEFAULT_CFGS))
    if a.beta is not None:
        # Same beta for the full model and its no-speed-prior ablation, so the ablation isolates the speed prior.
        # (v1 left the ablation at beta=0.02, which confounded beta with the speed prior.)
        cfgs["TRNWM_full_b"]["beta"] = a.beta
        cfgs["TRNWM_full_b_no_speed_prior"]["beta"] = a.beta
    if prior is None:
        cfgs = {k: v for k, v in cfgs.items() if not v.get("use_prior")}
    if residual is None:
        for v in cfgs.values():
            v["use_residual"] = False
    allres = {}
    for ds in a.ds:
        summ, diag = evaluate(ds, residual, prior, cfgs, dev)
        allres[ds] = {"summary": summ, "diag": diag}
        print(f"\n== {ds}  (n={diag['n_items']}; Expert-1 ok {diag['expert1_ok_rate']:.2f}; posterior pos err {diag['posterior_pos_err_m']:.2f} m "
              f"(raw E1 {diag['raw_expert1_pos_err_m']}), lat {diag['posterior_lat_err_m']:.2f} m, yaw {diag['posterior_yaw_err_deg']:.1f} deg)")
        print(f"{'method':32s} {'ATE':>6s} {'RPE':>6s} | {'ATE_m':>6s} {'FDE_m':>6s} {'head°':>6s}")
        for k, m in summ.items():
            print(f"{k:32s} {m['ate']:6.2f} {m['rpe']:6.2f} | {m['ate_m']:6.2f} {m['fde_m']:6.2f} {m['head_deg']:6.1f}")
        for k, v in PUBLISHED.items():
            if ds in v:
                print(f"{'[published] ' + k:32s} {v[ds][0]:6.2f} {v[ds][1]:6.2f} |   (not reported)")
    json.dump({"cfgs": cfgs, "results": allres}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
