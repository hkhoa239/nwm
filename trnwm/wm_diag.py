"""World-model diagnostics for the method paper (proposal/wm_method_plan.md, frozen 2026-12-11).

  oracle : W-diag-1. Along-/cross-/yaw ranking accuracy of rendered scores with the current frame's depth rescaled by the
           oracle pair scale k = |Expert-1 translation| / |odometry translation|, paired against no rescaling (W1 vs W2).
  strata : W-diag-2. v3 with vs without Expert 2 on the MatNWM-protocol 500 items, by quartile of ground-truth lateral
           endpoint displacement: legacy ATE, final cross-track error, heading error.
python -m trnwm.wm_diag oracle|strata
"""
import json
import sys

import numpy as np
import torch

from .config import RUNS, TRAIN_DATASETS
from .data import DSCache
from .eval_offline import load_models
from .landscape import accuracy, load_grey, perturbations, render_scores
from .valset import build_ctx, val_indices

OUT = RUNS / "v4" / "wm_diag"


def boot(x, n=5000):
    x = np.asarray(x, float); rng = np.random.default_rng(0)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


@torch.no_grad()
def oracle(n=400, dev="cuda"):
    from .camera import rectifier, static_mask
    residual, _ = load_models(str(RUNS / "v2" / "residual" / "residual.pt"), None, dev)
    res = {}
    for ds in TRAIN_DATASETS:
        c = DSCache(ds, in_ram=False)
        z, _, va = val_indices(ds, n)
        est = z["est"][va]; gt = z["goals"][va]
        te = np.hypot(est[:, 1], est[:, 2]) * c.depth_scale; tg = np.hypot(gt[:, 0], gt[:, 1])
        k = te / np.maximum(tg, 1e-6)
        keep = (est[:, 0] > 0) & (tg > 0.5) & (k > 0.3) & (k < 3.0)
        idx_all, k_all = va[keep], k[keep]
        rect = rectifier(ds); m48 = static_mask(ds, (48, 64)); s24 = torch.from_numpy(static_mask(ds, (24, 32))).to(dev)
        sc = {"plain": {}, "oracle": {}}; labs = None
        for s in range(0, len(idx_all), 25):
            idx, kk = idx_all[s:s + 25], k_all[s:s + 25]
            ctx, g = build_ctx(c, z, idx, dev)
            ic = load_grey(ds, c, g["rows"][0], rect, m48).to(dev); ig = load_grey(ds, c, g["rows"][1], rect, m48).to(dev)
            eps, labs = perturbations(g["goal"])
            for tag in ("plain", "oracle"):
                cx = dict(ctx)
                if tag == "oracle":
                    cx["depth_c"] = ctx["depth_c"] / torch.as_tensor(kk, dtype=torch.float32, device=dev)[:, None, None]
                out = render_scores(cx, g, ic, ig, eps, residual, s24)
                for key in ("expert2", "expert2_transport_only", "photometric"):
                    sc[tag].setdefault(key, []).append(out[key].cpu().numpy())
        r = {"n": int(len(idx_all)), "k_median": float(np.median(k_all)), "k_robust_spread": float(1.4826 * np.median(np.abs(k_all - np.median(k_all))))}
        for tag in sc:
            r[tag] = {key: accuracy(np.concatenate(v), labs, np.ones(len(idx_all), bool)) for key, v in sc[tag].items()}
        res[ds] = r
        print(f"[W-diag-1] {ds}: n={r['n']} (Expert-1 ok pairs), oracle scale k median {r['k_median']:.2f}, spread {r['k_robust_spread']:.2f}", flush=True)
        for key in ("expert2", "expert2_transport_only", "photometric"):
            p, o = r["plain"][key], r["oracle"][key]
            print(f"    {key:24s} along ±0.5 m: {p['along_0.5'][0]:.2f} -> {o['along_0.5'][0]:.2f} | along ±1 m: {p['along_1'][0]:.2f} -> {o['along_1'][0]:.2f} "
                  f"| cross ±0.5 m: {p['cross_0.5'][0]:.2f} -> {o['cross_0.5'][0]:.2f} | yaw 5°: {p['yaw_5'][0]:.2f} -> {o['yaw_5'][0]:.2f}", flush=True)
    sup = sum(any(res[d]["oracle"][k]["along_0.5"][0] >= 0.65 for k in ("expert2", "expert2_transport_only", "photometric")) for d in res)
    res["verdict"] = {"datasets_with_along05_ge_0.65_under_oracle": int(sup),
                      "W1_supported": bool(sup >= 3),
                      "W2_supported": bool(all(res[d]["oracle"][k]["along_0.5"][0] < 0.60 for d in TRAIN_DATASETS for k in ("expert2", "expert2_transport_only", "photometric")))}
    print("[W-diag-1] verdict:", res["verdict"], flush=True)
    json.dump(res, open(OUT / "oracle_scale.json", "w"), indent=1)


@torch.no_grad()
def strata(dev="cuda"):
    from .eval_items import Index, run_cfg
    from .prepare import load_calib
    from .speed_table import speed_estimate
    from .metrics import metric_errors, nwm_ate_rpe
    from .config import METRIC_WAYPOINT_SPACING
    t = json.load(open(RUNS / "v3" / "tune_speedprior.json"))
    residual, prior = load_models(t["residual"], t["prior"], dev)
    cfg = t["selected"]["cfg"]
    res = {}
    for ds in ("recon", "sacson", "scand", "tartan", "go_stanford"):
        z = dict(np.load(RUNS / "v4" / "itemcache_matnwm500" / f"{ds}.npz"))
        calib = load_calib(ds); ix = Index(ds); v_fit = ix.train_fit_speed()
        sp = speed_estimate(z["speed_est"], calib, "vo_speed_v3" if "vo_speed_v3" in calib else "vo_speed")
        out = {}
        for tag, cc in (("with_E2", cfg), ("no_E2", dict(cfg, use_expert2=False))):
            xy, yw, _ = run_cfg(ds, z, calib, residual, prior, cc, sp, v_fit, seed=0)
            rows = []
            for kk in range(len(xy)):
                gxy, gyaw = ix.local_path(int(z["traj"][kk]), int(z["t"][kk]), 8)
                ate, _ = nwm_ate_rpe(xy[kk] / METRIC_WAYPOINT_SPACING[ds], gxy / METRIC_WAYPOINT_SPACING[ds])
                _, _, dh = metric_errors(xy[kk], float(yw[kk]), gxy, gyaw)
                tng = gxy[-1] - gxy[-2]; tng = tng / max(np.linalg.norm(tng), 1e-6)
                d = xy[kk, -1] - gxy[-1]
                rows.append([ate, abs(d[0] * -tng[1] + d[1] * tng[0]), dh, abs(gxy[-1, 1])])
            out[tag] = np.array(rows)
        lat = out["with_E2"][:, 3]
        q = np.quantile(lat, [0.25, 0.5, 0.75])
        bins = np.digitize(lat, q)                              # 0 = straightest (Q1) ... 3 = sharpest (Q4)
        r = {"lateral_quartile_edges_m": q.tolist(), "quartiles": {}}
        for b in range(4):
            m = bins == b
            r["quartiles"][f"Q{b + 1}"] = {
                "n": int(m.sum()),
                "ate_with_E2": float(out["with_E2"][m, 0].mean()),
                "ate_noE2_minus_E2": boot(out["no_E2"][m, 0] - out["with_E2"][m, 0]),
                "cross_noE2_minus_E2_m": boot(out["no_E2"][m, 1] - out["with_E2"][m, 1]),
                "heading_noE2_minus_E2_deg": boot(out["no_E2"][m, 2] - out["with_E2"][m, 2])}
        r["all"] = {"ate_noE2_minus_E2": boot(out["no_E2"][:, 0] - out["with_E2"][:, 0]),
                    "cross_noE2_minus_E2_m": boot(out["no_E2"][:, 1] - out["with_E2"][:, 1]),
                    "heading_noE2_minus_E2_deg": boot(out["no_E2"][:, 2] - out["with_E2"][:, 2])}
        res[ds] = r
        f = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]"
        print(f"[W-diag-2] {ds}: removing Expert 2 changes (positive = Expert 2 helps):", flush=True)
        for qn, v in list(r["quartiles"].items()) + [("all", r["all"])]:
            print(f"    {qn:4s} ATE {f(v['ate_noE2_minus_E2'])} | cross-track m {f(v['cross_noE2_minus_E2_m'])} | heading ° {f(v['heading_noE2_minus_E2_deg'])}", flush=True)
    json.dump(res, open(OUT / "strata.json", "w"), indent=1)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"oracle": oracle, "strata": strata}[sys.argv[1]]()
