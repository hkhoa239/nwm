"""TRL-v2 (proposal/wm_novel_mechanisms.md §10): the calibrated transport-residual likelihood as the scorer inside v3's own
64-candidate preselection, with Gauss-Hermite scale marginalization, optional re-fitted Expert 1, and per-axis interval
calibration. Validation data only: calibration = the first 400 eight-step validation items per dataset (seen in v1);
evaluation = the remaining, never-used ones.

python -m trnwm.trl2            # -> runs/v12/TRL2_VAL.md, runs/v12/trl2_val.json
"""
import json
import math

import numpy as np
import torch

from .config import RUNS, TRAIN_DATASETS
from .data import DSCache
from .eval_offline import load_models
from .goal_table import e1_evidence
from .planner import plan
from .speed_table import load_speed
from .trl import (DEV, SIG_LOGS, boot, decide, feat_std, kde_logscore, load_head, loglik, metrics, sample_prior, spearman)
from .valset import build_ctx, val_indices

V12 = RUNS / "v12"
CAL_N = 400
GH_Z = torch.tensor([-math.sqrt(3.0), 0.0, math.sqrt(3.0)], device=DEV)
GH_LW = torch.log(torch.tensor([1 / 6, 2 / 3, 1 / 6], device=DEV))
TEMPS = [2.0 ** k for k in range(-2, 17)]
REF_SHIFTS = (5, 11, 17, 23)                   # reference goals for the goal-specific information (§10a)


def gh_ll(fc, dc, cal, fg_list, ends, residual, head, sd):
    """Raw log-likelihood at the 3 Gauss-Hermite scale nodes: list (per goal) of (B,N,3)."""
    B, N = ends.shape[:2]
    e3 = ends[:, :, None].expand(B, N, 3, 3).reshape(B, 3 * N, 3)
    sc = torch.exp(SIG_LOGS * GH_Z).repeat(N)[None].expand(B, -1).contiguous()
    return [r["var"].view(B, N, 3) for r in loglik(fc, dc, cal, fg_list, e3, sc, residual, head, sd)]


def marg(ll3, T):
    return torch.logsumexp(ll3 / T + GH_LW, -1)


def wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


@torch.no_grad()
def collect(chunk=40):
    tb = json.load(open(RUNS / "v3" / "tune_speedprior.json")); cfg = tb["selected"]["cfg"]
    residual, prior = load_models(tb["residual"], tb["prior"], DEV)
    head = load_head(); sd = feat_std()
    data = {}
    for ds in TRAIN_DATASETS:
        c = DSCache(ds, in_ram=False)
        z, _, va = val_indices(ds, 10 ** 6)                                 # all eight-step validation rows, fixed order
        vh, vs, vok = load_speed(ds, "train", c.calib, key="vo_speed_v3")
        R = {}
        add = lambda k, v: R.setdefault(k, []).append(v)
        for s0 in range(0, len(va), chunk):
            idx = va[s0:s0 + chunk]
            ctx, gt = build_ctx(c, z, idx, DEV, speed=(vh[idx], vs[idx], vok[idx]), prior_goal_dim=prior.goal_dim)
            ctx["gen"] = torch.Generator(device=DEV).manual_seed(0)
            o = plan(ctx, cfg, prior=prior, residual=residual)                   # v3: its 64 preselected candidates
            ctx["gen"] = torch.Generator(device=DEV).manual_seed(0)
            o0 = plan(ctx, dict(cfg, use_expert2=False), prior=prior, residual=residual)
            top = o["parts"]["top"]
            ar = torch.arange(len(idx), device=DEV)[:, None]
            cxy = o["cand_xy"][ar, top]; cyaw = o["cand_yaw"][ar, top]
            cends = torch.cat([cxy[:, :, -1], cyaw[..., None]], -1)
            logits, mu, logsig = prior(*ctx["prior_in"])
            logpi = prior.log_prob(logits, mu, logsig, cxy)
            gen = torch.Generator(device=DEV).manual_seed(1000 + s0)
            spaths, sends, anch, lwp = sample_prior(prior, ctx["prior_in"], gen)
            fg = ctx["feat_g"]; fg_shuf = torch.roll(fg, shifts=len(idx) // 2, dims=0)
            refs = [torch.roll(fg, shifts=k % len(idx), dims=0) for k in REF_SHIFTS]
            lc = gh_ll(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], [fg, fg_shuf] + refs, cends, residual, head, sd)
            ls = gh_ll(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], [fg] + refs, sends, residual, head, sd)
            ref_c = torch.stack(lc[2:]).mean(0); ref_s = torch.stack(ls[1:]).mean(0)
            ll_c, ll_c_shuf, ll_s = lc[0] - ref_c, lc[1] - ref_c, ls[0] - ref_s      # goal-specific information (§10a)
            ll_c_raw = lc[0]
            em, es, ok = e1_evidence(z["est"][idx], c.calib)
            T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=DEV)
            for k, v in (("v3_xy", o["xy"]), ("v3_yaw", o["yaw"]), ("v3noE2_xy", o0["xy"]), ("v3noE2_yaw", o0["yaw"]),
                         ("cxy", cxy), ("cyaw", cyaw), ("cends", cends), ("logpi", logpi), ("ll_c", ll_c), ("ll_c_shuf", ll_c_shuf), ("ll_c_raw", ll_c_raw),
                         ("spaths", spaths), ("sends", sends), ("lwp", lwp), ("ll_s", ll_s), ("em", T(em)), ("es", T(es)),
                         ("ok", torch.as_tensor(ok, device=DEV)), ("gt_path", gt["path"]), ("gt_end", gt["goal"])):
                add(k, v)
            R["anch"] = anch
        data[ds] = {k: (torch.cat(v) if isinstance(v, list) else v) for k, v in R.items()}
        print(f"[trl2] {ds}: {len(va)} eight-step validation items (calibration {CAL_N}, evaluation {len(va) - CAL_N})", flush=True)
    return data


def sub(d, sl):
    return {k: (v if k == "anch" else v[sl]) for k, v in d.items()}


def e1_term(ends, em, es, ok, kappa):
    d = ends - em[:, None]; d[..., 2] = wrap(d[..., 2])
    s = es[:, None] * kappa
    lw = (-0.5 * (d / s) ** 2 - torch.log(s)).sum(-1)
    return torch.where(ok[:, None], lw, torch.zeros_like(lw))


def is_moments(d, T):
    """Importance-sampling posterior over the end pose (prior samples, world-model likelihood only)."""
    lw = d["lwp"] + marg(d["ll_s"], T)
    w = torch.softmax(lw, -1)
    x = d["sends"].clone()
    mean = (w[..., None] * x).sum(1)
    yaw_m = torch.atan2((w * torch.sin(x[..., 2])).sum(1), (w * torch.cos(x[..., 2])).sum(1)); mean[:, 2] = yaw_m
    dx = x - mean[:, None]; dx[..., 2] = wrap(dx[..., 2])
    std = (w[..., None] * dx ** 2).sum(1).sqrt().clamp(min=1e-4)
    return lw, mean, std


def evaluate():
    data = collect()
    cal = {ds: sub(d, slice(0, CAL_N)) for ds, d in data.items()}
    ev = {ds: sub(d, slice(CAL_N, None)) for ds, d in data.items()}
    hxy = {ds: 0.05 * float(d["gt_path"][:, -1].norm(dim=-1).median()) + 0.05 for ds, d in cal.items()}
    # ---- fit on calibration items only
    best = None
    for T in TEMPS:
        sc = sum(float(kde_logscore(d["sends"], d["lwp"] + marg(d["ll_s"], T), d["gt_end"], hxy[ds]).mean()) for ds, d in cal.items())
        if best is None or sc > best[0]:
            best = (sc, T)
    T = best[1]
    kappa, infl = {}, {}
    for ds, d in cal.items():
        ok = d["ok"]
        r = (d["gt_end"][ok] - d["em"][ok]); r[:, 2] = wrap(r[:, 2])
        kappa[ds] = ((r / d["es"][ok]) ** 2).mean(0).sqrt().clamp(min=0.1)
        _, mean, std = is_moments(d, T)
        e = (d["gt_end"] - mean); e[:, 2] = wrap(e[:, 2])
        infl[ds] = torch.quantile((e.abs() / std), 0.9, dim=0) / 1.645
    print(f"[trl2] T = {T}; kappa = { {k: v.tolist() for k, v in kappa.items()} }; inflation = { {k: v.tolist() for k, v in infl.items()} }", flush=True)
    # ---- evaluation items
    T_raw = T
    res = {"T": T, "kappa": {k: v.tolist() for k, v in kappa.items()}, "inflation": {k: v.tolist() for k, v in infl.items()}, "per_dataset": {}}
    for ds, d in ev.items():
        B = d["cends"].shape[0]; ar = torch.arange(B, device=DEV)
        pick = lambda score: (d["cxy"][ar, score.argmax(1)], d["cyaw"][ar, score.argmax(1)])
        sc = {"trl2": d["logpi"] + marg(d["ll_c"], T),
              "trl2_e1cal": d["logpi"] + marg(d["ll_c"], T) + e1_term(d["cends"], d["em"], d["es"], d["ok"], kappa[ds]),
              "trl2_noWM": d["logpi"],
              "trl2_raw": d["logpi"] + marg(d["ll_c_raw"], T_raw),
              "trl2_shuf": d["logpi"] + marg(d["ll_c_shuf"], T)}
        out = {"v3": metrics(ds, d["v3_xy"], d["v3_yaw"], d["gt_path"], d["gt_end"]),
               "v3noE2": metrics(ds, d["v3noE2_xy"], d["v3noE2_yaw"], d["gt_path"], d["gt_end"])}
        for k, s in sc.items():
            out[k] = metrics(ds, *pick(s), d["gt_path"], d["gt_end"])
        lw, mean, std = is_moments(d, T)
        out["is_mean"] = metrics(ds, *decide(d["spaths"], d["sends"], d["anch"], lw), d["gt_path"], d["gt_end"])
        # ---- calibration (Q1) and information (Q2) of the importance-sampling posterior
        e = (d["gt_end"] - mean); e[:, 2] = wrap(e[:, 2])
        wp = torch.softmax(d["lwp"], -1); xp = d["sends"]
        mp = (wp[..., None] * xp).sum(1); dp = xp - mp[:, None]; dp[..., 2] = wrap(dp[..., 2])
        stdp = (wp[..., None] * dp ** 2).sum(1).sqrt()
        calib = {}
        for j, ax in enumerate(("along", "lateral", "yaw")):
            zf = e[:, j].abs() / (std[:, j] * infl[ds][j])
            z0 = e[:, j].abs() / std[:, j]
            calib[ax] = {"cov50_inflated": float((zf <= 0.6745).float().mean()), "cov90_inflated": float((zf <= 1.645).float().mean()),
                         "cov50_raw": float((z0 <= 0.6745).float().mean()), "cov90_raw": float((z0 <= 1.645).float().mean()),
                         "spearman_std_err": spearman(std[:, j].cpu().numpy(), e[:, j].abs().cpu().numpy()),
                         "log_info_gain": float(torch.log((stdp[:, j] / std[:, j]) ** 2).mean())}
        res["per_dataset"][ds] = {"n_eval": int(B), "metrics": {k: {m: v.cpu().numpy().tolist() for m, v in mm.items()} for k, mm in out.items()},
                                  "calibration": calib}
        print(f"[trl2] {ds} (n={B}): " + " | ".join(f"{k} {float(v['ate_legacy'].mean()):.3f}" for k, v in out.items()), flush=True)
    V12.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(V12 / "trl2_val.json", "w"))
    report(res)


def report(res):
    DS = list(res["per_dataset"]); NAME = {"recon": "RECON", "scand": "SCAND", "sacson": "SACSoN", "tartan": "TartanDrive"}
    M = lambda ds, k: np.array(res["per_dataset"][ds]["metrics"][k]["ate_legacy"])
    Hd = lambda ds, k: np.array(res["per_dataset"][ds]["metrics"][k]["head_deg"])
    ci = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    L = []; w = L.append; V = {}
    w("# TRL-v2 validation (proposal/wm_novel_mechanisms.md §10)\n")
    w(f"Generated by `python -m trnwm.trl2`. Calibration: first {CAL_N} eight-step validation items per dataset (fit T = {res['T']}, "
      "Expert-1 κ, interval inflation). **Evaluation: the remaining, never-used eight-step validation items.** Legacy ATE in step "
      "units (heading error in brackets). All TRL-v2 variants choose among v3's own 64 preselected candidates.\n")
    rows = [("v3", "v3 (β log π − J/τ + λ₂ cosine/τ; gate)"), ("v3noE2", "v3 without Expert 2"), ("trl2", "**TRL-v2: log π + ℓ̄/T**"),
            ("trl2_e1cal", "TRL-v2 + re-fitted Expert 1"), ("trl2_noWM", "TRL-v2, world model off (log π only)"),
            ("trl2_shuf", "TRL-v2, shuffled goals"), ("trl2_raw", "frozen-spec variant: raw likelihood (no reference goals)"),
            ("is_mean", "v1-style posterior mean over prior samples")]
    w("| Variant | " + " | ".join(f"{NAME[d]} (n={res['per_dataset'][d]['n_eval']})" for d in DS) + " |"); w("|---|" + "---|" * len(DS))
    for k, lab in rows:
        w(f"| {lab} | " + " | ".join(f"{M(d, k).mean():.3f} ({Hd(d, k).mean():.1f}°)" for d in DS) + " |")
    w("\n## Q3 (paired item bootstrap)\n")
    w("| | " + " | ".join(NAME[d] for d in DS) + " |"); w("|---|" + "---|" * len(DS))
    q3a, q3b, harm = 0, 0, 0
    c_tr = {d: boot(M(d, "trl2") - M(d, "v3")) for d in DS}
    c_wm2 = {d: boot(M(d, "trl2_noWM") - M(d, "trl2")) for d in DS}
    c_wm3 = {d: boot(M(d, "v3noE2") - M(d, "v3")) for d in DS}
    w("| TRL-v2 − v3 (negative = TRL-v2 better) | " + " | ".join(ci(c_tr[d]) for d in DS) + " |")
    w("| world-model contribution in v3: (v3 w/o Expert 2) − v3 | " + " | ".join(ci(c_wm3[d]) for d in DS) + " |")
    w("| **world-model contribution in TRL-v2: (log π only) − TRL-v2** | " + " | ".join(ci(c_wm2[d]) for d in DS) + " |")
    w("| heading: (log π only) − TRL-v2 (°) | " + " | ".join(ci(boot(Hd(d, "trl2_noWM") - Hd(d, "trl2"))) for d in DS) + " |")
    w("| TRL-v2 + re-fitted Expert 1 − TRL-v2 | " + " | ".join(ci(boot(M(d, "trl2_e1cal") - M(d, "trl2"))) for d in DS) + " |")
    for d in DS:
        q3a += c_tr[d][1] <= 0; q3b += c_wm2[d][0] > c_wm3[d][0]; harm += c_wm2[d][2] < 0
    V["Q3"] = bool(q3a >= 3 and q3b >= 3 and harm == 0)
    w(f"\nQ3: not significantly worse than v3 on {q3a}/4; world-model contribution larger than in v3 on {q3b}/4; datasets where it "
      f"significantly hurts: {harm} → **{'pass' if V['Q3'] else 'fail'}**.\n")
    w("## Q4 (negative control)\n")
    q4 = []
    for d in DS:
        diff = M(d, "trl2_shuf").mean() - M(d, "trl2_noWM").mean(); rel = diff / M(d, "trl2_noWM").mean()
        q4.append(abs(rel) <= 0.02)
        w(f"- {NAME[d]}: shuffled − world model off = {diff:+.3f} ({100 * rel:+.1f}%)")
    V["Q4"] = all(q4)
    w(f"\nQ4 → **{'pass' if V['Q4'] else 'fail'}**.\n")
    w("## Q1 and Q2 (importance-sampling posterior, world model only)\n")
    w("| Dataset | axis | 50% cov. (inflated / raw) | 90% cov. (inflated / raw) | Spearman(std, |error|) | log info gain |")
    w("|---|---|---|---|---|---|")
    okd = 0
    for d in DS:
        good = True
        for ax, c in res["per_dataset"][d]["calibration"].items():
            good &= abs(c["cov50_inflated"] - 0.5) <= 0.05 and abs(c["cov90_inflated"] - 0.9) <= 0.05
            w(f"| {NAME[d]} | {ax} | {c['cov50_inflated']:.2f} / {c['cov50_raw']:.2f} | {c['cov90_inflated']:.2f} / {c['cov90_raw']:.2f} | "
              f"{c['spearman_std_err']:+.2f} | {c['log_info_gain']:+.2f} |")
        okd += good
    V["Q1"] = okd >= 3
    w(f"\nQ1: datasets with all axes within ±5 points: {okd}/4 → **{'pass' if V['Q1'] else 'fail'}**.\n")
    go = V["Q1"] and V["Q3"] and V["Q4"]
    w(f"## Decision (pre-set rule: confirm only if Q1, Q3 and Q4 pass): **{'GO to test confirmation' if go else 'NO-GO'}**\n")
    res["verdict"] = V
    (V12 / "TRL2_VAL.md").write_text("\n".join(L) + "\n")
    json.dump(res, open(V12 / "trl2_val.json", "w"))
    print("\n".join(L))


if __name__ == "__main__":
    evaluate()
