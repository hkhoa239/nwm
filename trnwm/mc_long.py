"""M-C: does the world model's advantage grow with horizon? (proposal/wm_method_plan.md, pre-registered 2026-12-11)

  itemcache : features/depth of current frame t and goals t+8, t+16, t+32 for the frozen long-horizon items; Expert 1 per H
  tune      : lam_c per critic variant on validation (held-out 10% of e1_train_long, horizons 8/16/32)
  eval      : test on the frozen items at H = 8, 16, 32 (paired across horizons)
  report    : runs/v6/MC_RESULTS.md from JSON
python -m trnwm.mc_long itemcache|tune|eval|report
"""
import json
from pathlib import Path
import multiprocessing as mp
import sys

import numpy as np
import torch

from . import geometry as G
from .config import CACHE, GRID_H, GRID_W, METRIC_WAYPOINT_SPACING, RUNS, TRAIN_DATASETS
from .critic import load_critic
from .eval_offline import load_models
from .goal import patch_points, speed_summary, summary_from_posterior
from .goal_table import e1_evidence, posterior
from .metrics import metric_errors, nwm_ate_rpe
from .planner import plan
from .prepare import load_calib, load_index

V6 = RUNS / "v6"
HS = (8, 16, 32)
DS_ALL = ("recon", "sacson", "scand", "tartan", "go_stanford")
LAMS = (0.3, 1.0, 3.0, 10.0, 30.0)
NAME = {"recon": "RECON", "sacson": "SACSoN", "scand": "SCAND", "tartan": "TartanDrive", "go_stanford": "GO Stanford"}


def base_cfg():
    cfg = dict(json.load(open(RUNS / "v3" / "tune_speedprior.json"))["selected"]["cfg"])
    cfg.update(use_expert2=False, use_critic=False)            # P0: no world model, no critic
    return cfg


# ----------------------------------------------------------------------------- itemcache
def itemcache(procs=12, items_dir=None, out_dir=None):
    from .goal_table import _init, _work
    from .itemcache import _frames
    out = Path(out_dir) if out_dir else V6 / "itemcache_h32"; out.mkdir(parents=True, exist_ok=True)
    items_dir = Path(items_dir) if items_dir else V6 / "items_h32"
    for ds in DS_ALL:
        rec = json.load(open(items_dir / f"{ds}.json")); items = rec["items"]
        idx = load_index(ds); name2i = {str(n): j for j, n in enumerate(idx["names"])}
        ti = np.array([name2i[n] for n, _ in items])
        fc, dc = _frames(ds, [(n, t) for n, t in items])
        arr = {"names": np.array([n for n, _ in items]), "t": np.array([t for _, t in items]), "traj": ti, "feats_c": fc, "depth_c": dc,
               "items_sha256": rec["items_sha256"]}
        calib = load_calib(ds)
        for H in HS:
            fg, _ = _frames(ds, [(n, t + H) for n, t in items])
            args = [(int(ti[k]), int(t), int(t + H), dc[k].astype(np.float32)) for k, (n, t) in enumerate(items)]
            with mp.get_context("spawn").Pool(procs, initializer=_init, initargs=(ds, list(idx["names"]), calib["K_norm"], float(calib["height_m"]), float(calib["pitch_rad"]))) as p:
                e1 = np.array(p.map(_work, args, chunksize=4), dtype=np.float64)
            arr[f"feats_g{H}"] = fg; arr[f"e1_{H}"] = e1
            print(f"[itemcache] {ds} H={H}: Expert-1 ok {(e1[:, 0] > 0).mean():.2f}", flush=True)
        np.savez(out / f"{ds}.npz", **arr)


# ----------------------------------------------------------------------------- planner context at horizon H
def make_ctx(calib, fc, dc, fg, est, H, prior, v_fit, dev="cuda"):
    s = calib.get("depth_scale", 1.0); spd = calib["speed_prior"]; B = len(est)
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
    vh, vs = np.full(B, spd["v_mean"]), np.full(B, spd["v_std"])
    pm, ps, pok = posterior(est, calib, H, use_speed_prior=True, v_hat=vh, v_sd=vs)
    em, es_, _ = e1_evidence(est, calib)
    K = torch.tensor(calib["K_norm"], dtype=torch.float32)
    cal = (K[None].expand(B, -1).to(dev), torch.full((B,), float(calib["height_m"]) * s, device=dev), torch.full((B,), float(calib["pitch_rad"]), device=dev))
    okt = torch.as_tensor(pok, device=dev)
    e1 = {"xi": T(pm), "std": T(ps), "ok": okt, "n_inl": T(est[:, 4]), "rms": T(est[:, 5])}
    Xp, vp = patch_points(dc, *cal)
    dgrid = torch.where(vp, Xp[..., :2].norm(dim=-1), torch.zeros_like(vp, dtype=torch.float)).view(B, GRID_H, GRID_W)
    hgrid = torch.where(vp, Xp[..., 2], torch.zeros_like(vp, dtype=torch.float)).view(B, GRID_H, GRID_W)
    pts, pval = G.lift(dc, *cal)
    gsum = summary_from_posterior(T(em), T(es_), okt, e1["n_inl"])
    if prior.goal_dim == 10:
        gsum = torch.cat([gsum, speed_summary(T(H * vh), T(H * vs), torch.zeros(B, device=dev))], -1)
    return {"feat_c": fc, "depth_c": dc, "cal_c": cal, "feat_g": fg, "cal_g": cal, "e1": e1, "points": pts.reshape(B, -1, 3),
            "pvalid": pval.reshape(B, -1), "prior_in": (fc, fg, dgrid, hgrid, gsum), "fallback_L": torch.full((B,), H * v_fit, device=dev),
            "L_prior": T(H * vh), "L_prior_sd": T(H * vs)}


def models():
    residual, _ = load_models(str(RUNS / "v2" / "residual" / "residual.pt"), None, "cuda")
    _, prior = load_models(None, str(V6 / "prior_long" / "prior.pt"), "cuda")
    critics = {m: load_critic(str(V6 / f"critic_{m}" / "critic.pt")) for m in ("norender", "render", "transport")}
    return residual, prior, critics


# ----------------------------------------------------------------------------- tune (validation only)
@torch.no_grad()
def tune(n=150, dev="cuda"):
    from .data import DSCache
    residual, prior, critics = models()
    base = base_cfg()
    bank = []
    for ds in TRAIN_DATASETS:
        c = DSCache(ds, in_ram=False)
        z = np.load(CACHE / ds / "e1_train_long.npz")
        perm = np.random.default_rng(0).permutation(len(z["rows"])); va = perm[int(0.9 * len(perm)):]
        spd = c.calib["speed_prior"]
        for H in HS:
            idx = va[z["hor"][va] == H][:n]
            from .valset import build_ctx
            for s in range(0, len(idx), 50):
                ii = idx[s:s + 50]; B = len(ii)
                ctx, gt = build_ctx(c, z, ii, dev, speed=(np.full(B, spd["v_mean"]), np.full(B, spd["v_std"]), np.zeros(B, bool)),
                                    prior_goal_dim=prior.goal_dim, horizon=H)
                bank.append((ds, H, ctx, gt["path"]))

    def ate(cfg, critic=None):
        acc = {}
        for ds, H, ctx, gp in bank:
            ctx["gen"] = torch.Generator(device=dev).manual_seed(0)
            o = plan(ctx, cfg, prior=prior, residual=residual, critic=critic)
            acc.setdefault((ds, H), []).append((o["xy"] - gp).norm(dim=-1).pow(2).mean(-1).sqrt().cpu().numpy())
        return {f"{d}|{h}": float(np.concatenate(v).mean()) for (d, h), v in acc.items()}

    ref = ate(base)
    print("P0 (no world model, no critic):", {k: round(v, 3) for k, v in ref.items()}, flush=True)
    out = {"reference_P0": ref, "records": [], "selected": {}}
    for mode, cr in critics.items():
        best = None
        for lam in LAMS:
            r = ate(dict(base, use_critic=True, lam_c=lam), cr)
            crit = float(np.mean([r[k] / ref[k] for k in r]))
            out["records"].append({"mode": mode, "lam_c": lam, "crit": crit, "ate": r})
            print(f"[{mode:9s}] lam_c={lam:<5} crit {crit:.3f}", flush=True)
            if best is None or crit < best[1]:
                best = (lam, crit)
        out["selected"][mode] = {"lam_c": best[0], "crit": best[1]}
        print(f"SELECTED {mode}: lam_c={best[0]} crit {best[1]:.3f}", flush=True)
    json.dump(out, open(V6 / "tune_long.json", "w"), indent=1)


# ----------------------------------------------------------------------------- eval (frozen items)
def boot(d, n=10000):
    d = np.asarray(d, float); rng = np.random.default_rng(0); m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return [float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), float(min(1.0, 2 * min((m <= 0).mean(), (m >= 0).mean())))]


@torch.no_grad()
def evaluate(dev="cuda", bs=25, cache_dir=None, out_json=None):
    from .eval_items import Index
    residual, prior, critics = models()
    tl = json.load(open(V6 / "tune_long.json")); base = base_cfg()              # frozen M-C tuning (validation only)
    cache_dir = Path(cache_dir) if cache_dir else V6 / "itemcache_h32"; out_json = Path(out_json) if out_json else V6 / "eval_long.json"
    cfgs = {"P0_no_world_model": (base, None)}
    for mode, tag in (("norender", "N_norender"), ("render", "R_render"), ("transport", "T_transport")):
        cfgs[tag] = (dict(base, use_critic=True, lam_c=tl["selected"][mode]["lam_c"]), critics[mode])
    res = {}
    for ds in DS_ALL:
        z = dict(np.load(cache_dir / f"{ds}.npz"))
        calib = load_calib(ds); ix = Index(ds); v_fit = ix.train_fit_speed(); s = calib.get("depth_scale", 1.0); sp = METRIC_WAYPOINT_SPACING[ds]
        N = len(z["t"]); res[ds] = {"n": int(N), "items_sha256": str(z["items_sha256"])}
        for H in HS:
            gts = []
            for k in range(N):
                i, t = int(z["traj"][k]), int(z["t"][k])
                P = np.stack([ix.rel_pose(i, t, t + j * H // 8) for j in range(1, 9)])
                gts.append((P[:, :2], P[-1, 2]))
            out = {}
            straight = np.stack([np.arange(1, 9) * (H / 8) * v_fit, np.zeros(8)], 1)
            out["straight_train_speed"] = (np.tile(straight[None], (N, 1, 1)), np.zeros(N))
            run = {k: ([], []) for k in list(cfgs) + ["prior_top"]}
            for a in range(0, N, bs):
                sl = slice(a, a + bs)
                T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
                fc = T(z["feats_c"][sl].astype(np.float32)); fg = T(z[f"feats_g{H}"][sl].astype(np.float32))
                dc = T(z["depth_c"][sl].astype(np.float32)) * s
                ctx = make_ctx(calib, fc, dc, fg, z[f"e1_{H}"][sl], H, prior, v_fit)
                logits, mu, _ = prior(*ctx["prior_in"])
                pt = mu[torch.arange(len(mu), device=dev), logits.argmax(1)]; d_ = pt[:, -1] - pt[:, -2]
                run["prior_top"][0].append(pt.cpu().numpy()); run["prior_top"][1].append(torch.atan2(d_[:, 1], d_[:, 0]).cpu().numpy())
                for tag, (cfg, cr) in cfgs.items():
                    ctx["gen"] = torch.Generator(device=dev).manual_seed(0)
                    o = plan(ctx, cfg, prior=prior, residual=residual, critic=cr)
                    run[tag][0].append(o["xy"].cpu().numpy()); run[tag][1].append(o["yaw"].cpu().numpy())
            for k, (xs, ys) in run.items():
                out[k] = (np.concatenate(xs), np.concatenate(ys))
            M = {}
            for k, (xy, yw) in out.items():
                rows = []
                for j in range(N):
                    gxy, gyaw = gts[j]
                    ate, _ = nwm_ate_rpe(xy[j] / sp, gxy / sp)
                    am, _, dh = metric_errors(xy[j], float(yw[j]), gxy, gyaw)
                    tg = gxy[-1] - gxy[-2]; tg = tg / max(np.linalg.norm(tg), 1e-6); d = xy[j, -1] - gxy[-1]
                    rows.append([ate, am, dh, abs(d[0] * -tg[1] + d[1] * tg[0]), abs(gxy[-1, 1])])
                M[k] = np.array(rows)
            lat = M["P0_no_world_model"][:, 4]; q = np.quantile(lat, [0.25, 0.5, 0.75]); bins = np.digitize(lat, q)
            r = {"summary": {k: {"ate": float(v[:, 0].mean()), "ate_m": float(v[:, 1].mean()), "head_deg": float(v[:, 2].mean()), "cross_m": float(v[:, 3].mean())} for k, v in M.items()},
                 "per_item_ate": {k: v[:, 0].tolist() for k, v in M.items()}, "contrasts": {}}
            for x, y in (("R_render", "N_norender"), ("R_render", "P0_no_world_model"), ("N_norender", "P0_no_world_model"), ("T_transport", "R_render")):
                r["contrasts"][f"{x}-{y}"] = {"ate": boot(M[x][:, 0] - M[y][:, 0]), "head_deg": boot(M[x][:, 2] - M[y][:, 2]),
                                              "cross_m": boot(M[x][:, 3] - M[y][:, 3]), "Q4_ate": boot(M[x][bins == 3, 0] - M[y][bins == 3, 0])}
            res[ds][f"H{H}"] = r
            c = r["contrasts"]["R_render-N_norender"]
            print(f"[{ds} H={H}] " + " | ".join(f"{k} {v['ate']:.2f}" for k, v in r["summary"].items())
                  + f" || R-N ATE {c['ate'][0]:+.3f} [{c['ate'][1]:+.3f},{c['ate'][2]:+.3f}] Q4 {c['Q4_ate'][0]:+.3f} heading {c['head_deg'][0]:+.2f}", flush=True)
        dR = np.array(res[ds]["H32"]["per_item_ate"]["R_render"]) - np.array(res[ds]["H32"]["per_item_ate"]["N_norender"])
        d8 = np.array(res[ds]["H8"]["per_item_ate"]["R_render"]) - np.array(res[ds]["H8"]["per_item_ate"]["N_norender"])
        res[ds]["trend_RminusN_H32_minus_H8"] = boot(dR - d8)
        json.dump(res, open(out_json, "w"), indent=1)
    ps = sorted((res[d]["H32"]["contrasts"]["R_render-N_norender"]["ate"][3], d) for d in DS_ALL)
    run_ = 0.0
    for k, (p, d) in enumerate(ps):
        run_ = max(run_, min(1.0, (len(ps) - k) * p)); res[d]["holm_p_H32_RminusN"] = run_
    sig = sum(res[d]["H32"]["contrasts"]["R_render-N_norender"]["ate"][0] < 0 and res[d]["holm_p_H32_RminusN"] < 0.05 for d in DS_ALL)
    trend = sum(res[d]["trend_RminusN_H32_minus_H8"][2] < 0 for d in DS_ALL)
    res["verdict"] = {"H32_R_better_than_N_holm": int(sig), "trend_negative_datasets": int(trend),
                      "supported": bool(sig >= 3 and trend >= 3), "falsified": bool(sig == 0)}
    print("VERDICT:", res["verdict"], flush=True)
    json.dump(res, open(out_json, "w"), indent=1)


# ----------------------------------------------------------------------------- report
def report():
    e = json.load(open(V6 / "eval_long.json")); t = json.load(open(V6 / "tune_long.json"))
    ci = lambda v, nd=3: f"{v[0]:+.{nd}f} [{v[1]:+.{nd}f}, {v[2]:+.{nd}f}]" + ("" if v[1] < 0 < v[2] else " **")
    L = []; w = L.append
    w("# M-C: does the world model's advantage grow with horizon?\n")
    w("Generated by `python -m trnwm.mc_long report`. Pre-registered in `proposal/wm_method_plan.md` (M-C). 500 frozen items per dataset, "
      "each evaluated at H = 8, 16 and 32 steps (8 waypoints at k·H/8). One training seed, one evaluation seed. ** = 95% bootstrap CI excludes 0.\n")
    w("Validation-selected critic weights: " + ", ".join(f"{m} λ_c = {s['lam_c']} (criterion {s['crit']:.3f})" for m, s in t["selected"].items()) + ".\n")
    for H in HS:
        w(f"## H = {H} steps: legacy ATE (lower is better)\n")
        keys = list(e[DS_ALL[0]][f"H{H}"]["summary"].keys())
        w("| configuration | " + " | ".join(NAME[d] for d in DS_ALL) + " |")
        w("|---|" + "---|" * len(DS_ALL))
        for k in keys:
            w(f"| {k} | " + " | ".join(f"{e[d][f'H{H}']['summary'][k]['ate']:.2f}" for d in DS_ALL) + " |")
        w("\n| R − N | " + " | ".join(NAME[d] for d in DS_ALL) + " |")
        w("|---|" + "---|" * len(DS_ALL))
        for m, lab in (("ate", "legacy ATE"), ("Q4_ate", "ATE, sharpest quartile"), ("head_deg", "heading °"), ("cross_m", "cross-track m")):
            w(f"| {lab} | " + " | ".join(ci(e[d][f"H{H}"]["contrasts"]["R_render-N_norender"][m], 2 if m == "head_deg" else 3) for d in DS_ALL) + " |")
        w("")
    w("## Trend and verdict\n")
    w("| Dataset | (R − N) at H=32 minus (R − N) at H=8 | Holm p, R − N at H=32 |")
    w("|---|---|---|")
    for d in DS_ALL:
        w(f"| {NAME[d]} | {ci(e[d]['trend_RminusN_H32_minus_H8'])} | {e[d]['holm_p_H32_RminusN']:.4f} |")
    v = e["verdict"]
    w(f"\n**Pre-registered verdict:** R better than N at H = 32 (Holm) on {v['H32_R_better_than_N_holm']}/5; negative trend on {v['trend_negative_datasets']}/5 → "
      + ("**SUPPORTED**" if v["supported"] else ("**FALSIFIED**" if v["falsified"] else "**indeterminate**")) + ".\n")
    (V6 / "MC_RESULTS.md").write_text("\n".join(L) + "\n")
    print(f"wrote {V6 / 'MC_RESULTS.md'}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["itemcache", "tune", "eval", "report"])
    ap.add_argument("--items-dir", default=None); ap.add_argument("--cache-dir", default=None); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "itemcache":
        itemcache(items_dir=a.items_dir, out_dir=a.cache_dir)
    elif a.cmd == "eval":
        evaluate(cache_dir=a.cache_dir, out_json=a.out)
    else:
        {"tune": tune, "report": report}[a.cmd]()
