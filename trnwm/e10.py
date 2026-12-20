"""E10: pre-registered test confirmation of the Bayes-risk planner (proposal/solutions_v4.md, "E10 pre-registration").

  calib : fit T (KDE log score) and per-axis interval inflation on the first 300 unused 6-step validation items per
          training dataset (no test data)
  eval  : fresh MatNWM-protocol items (runs/v14/e10/items, seed 2, no frame overlap with any earlier list), 3 evaluation
          seeds; variants v3, BR, BR-prior, BR-shuf, BR-v3scores, straight line
  report: runs/v14/e10/E10_RESULTS.md, e10.json

python -m trnwm.e10 calib|eval|report
"""
import json
import sys

import numpy as np
import torch

from . import geometry as G
from .config import GRID_H, GRID_W, RUNS, TRAIN_DATASETS
from .data import DSCache
from .eval_items import Index, boot_p, metrics
from .eval_offline import load_models
from .goal import patch_points, speed_summary, summary_from_posterior
from .goal_table import e1_evidence, posterior
from .matnwm_tables import cluster_boot
from .planner import plan
from .prepare import load_calib
from .speed_table import load_speed, speed_estimate
from .trl import DEV, feat_std, kde_logscore, load_head, sample_prior
from .trl2 import REF_SHIFTS, TEMPS, gh_ll, marg, wrap
from .trl3 import val_rows
from .valset import build_ctx

E10 = RUNS / "v14" / "e10"
DS = ("recon", "scand", "sacson", "tartan", "go_stanford")
SP_MAT = {"recon": 0.25, "sacson": 0.255, "scand": 0.36}
CAL_N = 300
CHUNK = 40


def models():
    tb = json.load(open(RUNS / "v3" / "tune_speedprior.json"))
    residual, prior = load_models(tb["residual"], tb["prior"], DEV)
    return tb["selected"]["cfg"], residual, prior, load_head(), feat_std()


def is_moments(lw, ends):
    w = torch.softmax(lw, -1); x = ends
    mean = (w[..., None] * x).sum(1)
    mean[:, 2] = torch.atan2((w * torch.sin(x[..., 2])).sum(1), (w * torch.cos(x[..., 2])).sum(1))
    dx = x - mean[:, None]; dx[..., 2] = wrap(dx[..., 2])
    return mean, (w[..., None] * dx ** 2).sum(1).sqrt().clamp(min=1e-4)


# ----------------------------------------------------------------------------- calibration on 6-step validation items
@torch.no_grad()
def calib():
    cfg, residual, prior, head, sd = models()
    data = {}
    for ds in TRAIN_DATASETS:
        c = DSCache(ds, in_ram=False); z, va = val_rows(ds, 6); va = va[:CAL_N]
        vh, vs, vok = load_speed(ds, "train", c.calib, key="vo_speed_v3")
        R = {k: [] for k in ("sends", "lwp", "ll", "gt_end")}
        for s0 in range(0, len(va), CHUNK):
            idx = va[s0:s0 + CHUNK]; B = len(idx)
            ctx, gt = build_ctx(c, z, idx, DEV, speed=(vh[idx], vs[idx], vok[idx]), prior_goal_dim=prior.goal_dim, horizon=6)
            _, sends, _, lwp = sample_prior(prior, ctx["prior_in"], torch.Generator(device=DEV).manual_seed(7000 + s0))
            fg = ctx["feat_g"]; refs = [torch.roll(fg, shifts=k % B, dims=0) for k in REF_SHIFTS]
            ls = gh_ll(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], [fg] + refs, sends, residual, head, sd)
            R["sends"].append(sends); R["lwp"].append(lwp); R["ll"].append(ls[0] - torch.stack(ls[1:]).mean(0)); R["gt_end"].append(gt["goal"])
        data[ds] = {k: torch.cat(v) for k, v in R.items()}
        print(f"[e10 calib] {ds}: {len(va)} six-step validation items", flush=True)
    hxy = {ds: 0.05 * float(d["gt_end"][:, :2].norm(dim=-1).median()) + 0.05 for ds, d in data.items()}
    T = max(TEMPS, key=lambda t: sum(float(kde_logscore(d["sends"], d["lwp"] + marg(d["ll"], t), d["gt_end"], hxy[ds]).mean()) for ds, d in data.items()))
    infl = {}
    for ds, d in data.items():
        mean, std = is_moments(d["lwp"] + marg(d["ll"], T), d["sends"])
        e = d["gt_end"] - mean; e[:, 2] = wrap(e[:, 2])
        infl[ds] = (torch.quantile(e.abs() / std, 0.9, dim=0) / 1.645).tolist()
    E10.mkdir(parents=True, exist_ok=True)
    json.dump({"T": T, "inflation": infl, "n_per_dataset": CAL_N, "horizon": 6}, open(E10 / "calib.json", "w"), indent=1)
    print(f"[e10 calib] T = {T}; inflation = {infl}", flush=True)


# ----------------------------------------------------------------------------- planner context from the item cache
def ctx_from_cache(z, calib_, prior, sp, v_fit, sl, seed):
    """Same construction as trnwm.eval_items.run_cfg (v3's test-time context)."""
    s = calib_.get("depth_scale", 1.0)
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=DEV)
    est = z["e1_est"][sl]; vh, vs, vok = (sp[0][sl], sp[1][sl], sp[2][sl])
    pm, ps, pok = posterior(est, calib_, 8, use_speed_prior=True, v_hat=vh, v_sd=vs)
    em, es_, _ = e1_evidence(est, calib_)
    K = torch.tensor(calib_["K_norm"], dtype=torch.float32)
    h, p = float(calib_["height_m"]) * s, float(calib_["pitch_rad"])
    fc = T(z["feats_c"][sl].astype(np.float32)); fg = T(z["feats_g"][sl].astype(np.float32))
    dc = T(z["depth_c"][sl].astype(np.float32)) * s
    B = fc.shape[0]
    cal = (K[None].expand(B, -1).to(DEV), torch.full((B,), h, device=DEV), torch.full((B,), p, device=DEV))
    okt = torch.as_tensor(pok, device=DEV)
    e1 = {"xi": T(pm), "std": T(ps), "ok": okt, "n_inl": T(est[:, 4]), "rms": T(est[:, 5])}
    Xp, vp = patch_points(dc, *cal)
    dgrid = torch.where(vp, Xp[..., :2].norm(dim=-1), torch.zeros_like(vp, dtype=torch.float)).view(B, GRID_H, GRID_W)
    hgrid = torch.where(vp, Xp[..., 2], torch.zeros_like(vp, dtype=torch.float)).view(B, GRID_H, GRID_W)
    pts, pval = G.lift(dc, *cal)
    gsum = summary_from_posterior(T(em), T(es_), okt, e1["n_inl"])
    gsum = torch.cat([gsum, speed_summary(T(8 * vh), T(8 * vs), T(vok))], -1)       # v3 prior: goal_dim 10
    return {"feat_c": fc, "depth_c": dc, "cal_c": cal, "feat_g": fg, "cal_g": cal, "e1": e1,
            "points": pts.reshape(B, -1, 3), "pvalid": pval.reshape(B, -1), "gen": torch.Generator(device=DEV).manual_seed(seed),
            "prior_in": (fc, fg, dgrid, hgrid, gsum), "fallback_L": torch.full((B,), 8 * v_fit, device=DEV),
            "L_prior": T(8 * vh), "L_prior_sd": T(8 * vs)}


def mbr_pick(cxy, cyaw, spaths, w):
    risk = []
    for a in range(0, w.shape[0], 64):
        diff = cxy[a:a + 64, :, None] - spaths[a:a + 64, None]
        risk.append((diff.pow(2).sum(-1).mean(-1).sqrt() * w[a:a + 64, None]).sum(-1))
    j = torch.cat(risk).argmin(1); ar = torch.arange(len(j), device=DEV)
    return cxy[ar, j], cyaw[ar, j]


@torch.no_grad()
def evaluate(seeds=(0, 1, 2), cache_dir=None, out_dir=None):
    cfg, residual, prior, head, sd = models()
    T = json.load(open(E10 / "calib.json"))["T"]                    # always E10's validation-only calibration
    cache_dir = cache_dir or E10 / "itemcache"; out_dir = out_dir or E10; out_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for ds in DS:
        z = dict(np.load(cache_dir / f"{ds}.npz")); calib_ = load_calib(ds); ix = Index(ds); v_fit = ix.train_fit_speed()
        sp = speed_estimate(z["speed_est"], calib_, "vo_speed_v3" if "vo_speed_v3" in calib_ else "vo_speed")
        N = len(z["t"]); V = {k: [] for k in ("v3", "BR", "BR_prior", "BR_shuf", "BR_v3scores")}
        post = {"mean": [], "std": []}
        for sd_ in seeds:
            acc = {k: ([], []) for k in V}; pm_, ps_ = [], []
            for a in range(0, N, CHUNK):
                sl = slice(a, min(a + CHUNK, N)); B = sl.stop - sl.start
                ctx = ctx_from_cache(z, calib_, prior, sp, v_fit, sl, sd_)
                o = plan(ctx, cfg, prior=prior, residual=residual)
                top = o["parts"]["top"]; ar = torch.arange(B, device=DEV)[:, None]
                cxy, cyaw = o["cand_xy"][ar, top], o["cand_yaw"][ar, top]
                spaths, sends, _, lwp = sample_prior(prior, ctx["prior_in"], torch.Generator(device=DEV).manual_seed(100000 * sd_ + a))
                fg = ctx["feat_g"]; fg_shuf = torch.roll(fg, shifts=B // 2, dims=0)
                refs = [torch.roll(fg, shifts=k % B, dims=0) for k in REF_SHIFTS]
                ls = gh_ll(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], [fg, fg_shuf] + refs, sends, residual, head, sd)
                ref = torch.stack(ls[2:]).mean(0)
                lw = lwp + marg(ls[0] - ref, T)
                v3s = torch.softmax(o["parts"]["obj_pre"].gather(1, top) + cfg["lam_2"] * o["parts"]["s2"] / cfg["tau"], -1)
                dd = cxy[:, :, None] - cxy[:, None]
                j = (dd.pow(2).sum(-1).mean(-1).sqrt() * v3s[:, None]).sum(-1).argmin(1); arr = torch.arange(B, device=DEV)
                picks = {"v3": (o["xy"], o["yaw"]),
                         "BR": mbr_pick(cxy, cyaw, spaths, torch.softmax(lw, -1)),
                         "BR_prior": mbr_pick(cxy, cyaw, spaths, torch.softmax(lwp, -1)),
                         "BR_shuf": mbr_pick(cxy, cyaw, spaths, torch.softmax(lwp + marg(ls[1] - ref, T), -1)),
                         "BR_v3scores": (cxy[arr, j], cyaw[arr, j])}
                for k, (xy, yw) in picks.items():
                    acc[k][0].append(xy.cpu().numpy()); acc[k][1].append(yw.cpu().numpy())
                m_, s_ = is_moments(lw, sends); pm_.append(m_.cpu().numpy()); ps_.append(s_.cpu().numpy())
            for k in V:
                V[k].append(metrics(ds, ix, z, np.concatenate(acc[k][0]), np.concatenate(acc[k][1])))
            post["mean"].append(np.concatenate(pm_)); post["std"].append(np.concatenate(ps_))
            print(f"[e10] {ds} seed {sd_}: " + " | ".join(f"{k} {V[k][-1][:, 0].mean():.3f}" for k in V), flush=True)
        straight = np.tile(np.stack([np.arange(1, 9) * v_fit, np.zeros(8)], 1)[None], (N, 1, 1))
        res = {k: np.mean(v, 0) for k, v in V.items()}
        res["line"] = metrics(ds, ix, z, straight, np.zeros(N))
        gt_end = np.stack([np.r_[ix.local_path(int(z["traj"][k]), int(z["t"][k]), 8)[0][-1], ix.local_path(int(z["traj"][k]), int(z["t"][k]), 8)[1]] for k in range(N)])
        np.savez(out_dir / f"eval_{ds}.npz", traj=np.asarray(z["traj"]), gt_end=gt_end, post_mean=np.mean(post["mean"], 0), post_std=np.mean(post["std"], 0),
                 per_seed_ate={k: [float(x[:, 0].mean()) for x in v] for k, v in V.items()}, **{f"m_{k}": v for k, v in res.items()})
        out[ds] = {k: float(v[:, 0].mean()) for k, v in res.items()}
        print(f"[e10] {ds} (n={N}) mean over seeds: " + " | ".join(f"{k} {v:.3f}" for k, v in out[ds].items()), flush=True)
    json.dump(out, open(out_dir / "eval_summary.json", "w"), indent=1)


# ----------------------------------------------------------------------------- report with the pre-registered rule
def holm(ps):
    o = sorted(range(len(ps)), key=lambda i: ps[i]); h = [0.0] * len(ps); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (len(ps) - k) * ps[i])); h[i] = run
    return h


def report(out_dir=None, title=None):
    from .report_matnwm import MATNWM
    cal = json.load(open(E10 / "calib.json"))
    NAME = {"recon": "RECON", "scand": "SCAND", "sacson": "SACSoN", "tartan": "TartanDrive", "go_stanford": "GO Stanford"}
    out_dir = out_dir or E10
    E = {ds: dict(np.load(out_dir / f"eval_{ds}.npz", allow_pickle=True)) for ds in DS}
    L = []; w = L.append; J = {"T": cal["T"], "per_dataset": {}}
    fmt = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    w(f"# {title or 'E10: test confirmation of the Bayes-risk planner'}\n")
    w(f"Generated by `python -m trnwm.e10 report`. Pre-registration: `proposal/solutions_v4.md` (E10). Fresh MatNWM-protocol draw "
      f"(seed 2, goal 8 steps, no frame overlap with any earlier list); 3 evaluation seeds; T = {cal['T']} fitted on 6-step "
      "validation items only. Legacy ATE in NWM step units unless stated.\n")
    w("## ATE\n")
    w("| Variant | " + " | ".join(f"{NAME[d]} (n={len(E[d]['traj'])})" for d in DS) + " |"); w("|---|" + "---|" * len(DS))
    for k, lab in (("line", "straight line, train-fit speed"), ("v3", "v3 (argmax)"), ("BR_prior", "Bayes-risk, prior-only posterior"),
                   ("BR", "**Bayes-risk, TRL posterior (BR)**"), ("BR_shuf", "Bayes-risk, shuffled goals"), ("BR_v3scores", "Bayes-risk over v3's own scores")):
        w(f"| {lab} | " + " | ".join(f"{E[d]['m_' + k][:, 0].mean():.3f}" for d in DS) + " |")
    w("\n## Contrasts (paired; item 95% CI; trajectory-cluster CI)\n")
    w("| Contrast | " + " | ".join(NAME[d] for d in DS) + " |"); w("|---|" + "---|" * len(DS))
    C = {}
    for a, b, lab in (("BR", "v3", "(i) BR − v3"), ("BR", "BR_prior", "(ii) BR − BR-prior (world model)"), ("BR_prior", "v3", "(iii) BR-prior − v3 (decision rule)"),
                      ("BR_shuf", "BR_prior", "control: BR-shuf − BR-prior"), ("BR", "BR_v3scores", "BR − Bayes-risk over v3's scores")):
        cells = []
        for d in DS:
            dd = E[d]["m_" + a][:, 0] - E[d]["m_" + b][:, 0]
            it = boot_p(dd); cl = cluster_boot(dd, E[d]["traj"])
            C.setdefault(lab, {})[d] = {"item": it, "cluster": cl}
            cells.append(f"{fmt(it)}; cl. [{cl[1]:+.3f}, {cl[2]:+.3f}]")
        w(f"| {lab} | " + " | ".join(cells) + " |")
    pri = C["(i) BR − v3"]; hp = dict(zip(TRAIN_DATASETS, holm([pri[d]["item"][3] for d in TRAIN_DATASETS])))
    better = [d for d in TRAIN_DATASETS if pri[d]["cluster"][2] < 0 and hp[d] < 0.05]
    ctrl = all(C["control: BR-shuf − BR-prior"][d]["cluster"][2] >= 0 for d in DS)
    confirmed = len(better) >= 3 and ctrl
    w(f"\nHolm p for (i): " + ", ".join(f"{NAME[d]} {hp[d]:.4f}" for d in TRAIN_DATASETS) + ".")
    w(f"\n**{'E10 rule applied descriptively (this run is NOT pre-registered)' if title else 'Pre-registered rule'}:** BR better than v3 (cluster CI below 0 and Holm p < 0.05) on {len(better)}/4 training datasets "
      f"({', '.join(NAME[d] for d in better) or 'none'}); one-sided shuffle control {'holds' if ctrl else 'FAILS'} → "
      f"**{'CONFIRMED' if confirmed else 'NOT CONFIRMED'}**.\n")
    w("## MatNWM units (indirect comparison with MatNWM's published rows)\n")
    M = {"recon": 0, "sacson": 2, "scand": 3}
    w("| | RECON | SACSoN (vs cal.) | SCAND |"); w("|---|---|---|---|")
    for lab, k in (("straight line (this draw)", "line"), ("v3", "v3"), ("BR", "BR")):
        w(f"| {lab} | " + " | ".join(f"{E[d]['m_' + k][:, 2].mean() / SP_MAT[d]:.2f}" for d in ("recon", "sacson", "scand")) + " |")
    for k in ("MatNWM: straight line, train-fit speed (no model)", "MatNWM: M1, 2 draws (2x2 NFE)", "MatNWM: M4, 2 draws (2x2 NFE)", "MatNWM: Monolithic, 2 draws (2x2 NFE)"):
        w(f"| {k} (published) | " + " | ".join(f"{MATNWM[k][M[d]]:.2f}" for d in ("recon", "sacson", "scand")) + " |")
    w("\n## Interval coverage on the test items (inflation fitted on 6-step validation items)\n")
    w("| Dataset | along 50% / 90% | lateral 50% / 90% | yaw 50% / 90% |"); w("|---|---|---|---|")
    for d in TRAIN_DATASETS:
        e = E[d]["gt_end"] - E[d]["post_mean"]; e[:, 2] = np.arctan2(np.sin(e[:, 2]), np.cos(e[:, 2])); f = np.array(cal["inflation"][d])
        zf = np.abs(e) / (E[d]["post_std"] * f)
        w(f"| {NAME[d]} | " + " | ".join(f"{(zf[:, j] <= 0.6745).mean():.2f} / {(zf[:, j] <= 1.645).mean():.2f}" for j in range(3)) + " |")
    J.update(contrasts=C, holm=hp, better=better, control=ctrl, confirmed=confirmed,
             means={d: {k[2:]: float(E[d][k][:, 0].mean()) for k in E[d] if k.startswith("m_")} for d in DS})
    (out_dir / "E10_RESULTS.md").write_text("\n".join(L) + "\n")
    json.dump(J, open(out_dir / "e10.json", "w"), indent=1, default=float)
    print("\n".join(L))


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["calib", "eval", "report"])
    ap.add_argument("--cache-dir", default=None); ap.add_argument("--out-dir", default=None); ap.add_argument("--title", default=None)
    a = ap.parse_args()
    od = Path(a.out_dir) if a.out_dir else None
    if a.cmd == "calib":
        calib()
    elif a.cmd == "eval":
        evaluate(cache_dir=Path(a.cache_dir) if a.cache_dir else None, out_dir=od)
    else:
        report(out_dir=od, title=a.title)
