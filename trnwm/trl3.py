"""Options 2 and 3 (proposal/wm_novel_mechanisms.md §12), validation only, on never-used ten- and twelve-step items.

Option 2: v3's objective with its cosine world-model term replaced by the goal-specific TRL score, weight fitted for ATE.
Option 3: minimum expected path error (MBR) over v3's 64 candidates under the calibrated TRL posterior.

python -m trnwm.trl3        # -> runs/v13/OPT23_VAL.md, runs/v13/opt23.json
"""
import json

import numpy as np
import torch

from .config import CACHE, RUNS, TRAIN_DATASETS
from .data import DSCache
from .eval_offline import load_models
from .planner import plan
from .speed_table import load_speed
from .trl import DEV, boot, feat_std, kde_logscore, load_head, metrics, sample_prior
from .trl2 import REF_SHIFTS, TEMPS, gh_ll, marg
from .valset import build_ctx

V13 = RUNS / "v13"
FIT_N = 300
KAPPAS = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
LAM2S = [0.0, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]


def val_rows(ds, h):
    """Held-out 10% of the hindsight table (as valset.val_indices) restricted to goal offset h, fixed order."""
    z = np.load(CACHE / ds / "e1_train.npz"); rows_all = np.load(CACHE / ds / "rows.npz")["rows"]
    hor = rows_all[z["rows"][:, 1], 1] - rows_all[z["rows"][:, 0], 1]
    perm = np.random.default_rng(0).permutation(len(hor)); va = perm[int(0.9 * len(hor)):]
    return z, va[hor[va] == h]


@torch.no_grad()
def collect(chunk=40):
    tb = json.load(open(RUNS / "v3" / "tune_speedprior.json")); cfg = tb["selected"]["cfg"]
    residual, prior = load_models(tb["residual"], tb["prior"], DEV)
    head = load_head(); sd = feat_std()
    data = {}
    for ds in TRAIN_DATASETS:
        c = DSCache(ds, in_ram=False)
        vh, vs, vok = load_speed(ds, "train", c.calib, key="vo_speed_v3")
        R = {}
        add = lambda k, v: R.setdefault(k, []).append(v)
        for h in (10, 12):
            z, va = val_rows(ds, h)
            for s0 in range(0, len(va), chunk):
                idx = va[s0:s0 + chunk]; B = len(idx)
                ctx, gt = build_ctx(c, z, idx, DEV, speed=(vh[idx], vs[idx], vok[idx]), prior_goal_dim=prior.goal_dim, horizon=h)
                ctx["gen"] = torch.Generator(device=DEV).manual_seed(0)
                o = plan(ctx, cfg, prior=prior, residual=residual)
                top = o["parts"]["top"]; ar = torch.arange(B, device=DEV)[:, None]
                cxy = o["cand_xy"][ar, top]; cyaw = o["cand_yaw"][ar, top]
                cends = torch.cat([cxy[:, :, -1], cyaw[..., None]], -1)
                gen = torch.Generator(device=DEV).manual_seed(5000 + 1000 * h + s0)
                spaths, sends, anch, lwp = sample_prior(prior, ctx["prior_in"], gen)
                fg = ctx["feat_g"]; fg_shuf = torch.roll(fg, shifts=B // 2, dims=0)
                refs = [torch.roll(fg, shifts=k % B, dims=0) for k in REF_SHIFTS]
                lc = gh_ll(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], [fg, fg_shuf] + refs, cends, residual, head, sd)
                ls = gh_ll(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], [fg, fg_shuf] + refs, sends, residual, head, sd)
                rc = torch.stack(lc[2:]).mean(0); rs = torch.stack(ls[2:]).mean(0)
                for k, v in (("v3_xy", o["xy"]), ("v3_yaw", o["yaw"]), ("obj_pre", o["parts"]["obj_pre"].gather(1, top)), ("s2", o["parts"]["s2"]),
                             ("cxy", cxy), ("cyaw", cyaw), ("ll_c", lc[0] - rc), ("ll_c_shuf", lc[1] - rc), ("ll_c_raw", lc[0]),
                             ("spaths", spaths), ("lwp", lwp), ("sends", sends), ("ll_s", ls[0] - rs), ("ll_s_shuf", ls[1] - rs),
                             ("gt_path", gt["path"]), ("gt_end", gt["goal"]),
                             ("horizon", torch.full((B,), h, device=DEV)), ("rank", torch.arange(s0, s0 + B, device=DEV))):
                    add(k, v)
            print(f"[opt23] {ds} h={h}: {len(va)} items", flush=True)
        data[ds] = {k: torch.cat(v) for k, v in R.items()}
        data[ds]["tau"] = cfg["tau"]; data[ds]["lam2"] = cfg["lam_2"]
    return data


def split(d):
    fit = (d["horizon"] == 10) & (d["rank"] < FIT_N)
    return {k: (v[fit] if isinstance(v, torch.Tensor) else v) for k, v in d.items()}, {k: (v[~fit] if isinstance(v, torch.Tensor) else v) for k, v in d.items()}


def choose(d, score):
    ar = torch.arange(score.shape[0], device=DEV)
    j = score.argmax(1)
    return d["cxy"][ar, j], d["cyaw"][ar, j]


def mbr(d, w):
    """argmin over candidates of sum_i w_i RMSE(candidate, sample path_i)."""
    risk = []
    for a in range(0, w.shape[0], 64):                                        # chunked: (b,64,S,8,2) per step
        diff = d["cxy"][a:a + 64, :, None] - d["spaths"][a:a + 64, None]
        risk.append((diff.pow(2).sum(-1).mean(-1).sqrt() * w[a:a + 64, None]).sum(-1))
    return choose(d, -torch.cat(risk))


def ate_of(ds, d, xy, yaw):
    return metrics(ds, xy, yaw, d["gt_path"], d["gt_end"])


def evaluate():
    data = collect()
    F, E = {}, {}
    for ds, d in data.items():
        F[ds], E[ds] = split(d)
    hxy = {ds: 0.05 * float(d["gt_path"][:, -1].norm(dim=-1).median()) + 0.05 for ds, d in F.items()}
    # ---- fit on the fit split
    T = max(TEMPS, key=lambda t: sum(float(kde_logscore(d["sends"], d["lwp"] + marg(d["ll_s"], t), d["gt_end"], hxy[ds]).mean()) for ds, d in F.items()))
    base = {ds: float(ate_of(ds, d, *choose(d, d["obj_pre"]))["ate_legacy"].mean()) for ds, d in F.items()}
    crit = lambda f: np.mean([float(ate_of(ds, d, *f(d))["ate_legacy"].mean()) / base[ds] for ds, d in F.items()])
    lam2 = min(LAM2S, key=lambda l: crit(lambda d: choose(d, d["obj_pre"] + l * d["s2"] / d["tau"])))
    kap = min(KAPPAS, key=lambda k: crit(lambda d: choose(d, d["obj_pre"] + k * marg(d["ll_c"], T))))
    kap_raw = min(KAPPAS, key=lambda k: crit(lambda d: choose(d, d["obj_pre"] + k * marg(d["ll_c_raw"], T))))
    print(f"[opt23] fitted: T={T}, lambda2={lam2} (v3 had {data['recon']['lam2']}), kappa={kap}, kappa_raw={kap_raw}", flush=True)
    res = {"fitted": {"T": T, "lam2_refit": lam2, "kappa": kap, "kappa_raw": kap_raw, "lam2_v3": data["recon"]["lam2"]}, "per_dataset": {}}
    for ds, d in E.items():
        wpost = torch.softmax(d["lwp"] + marg(d["ll_s"], T), -1)
        V = {"v3": (d["v3_xy"], d["v3_yaw"]),
             "v3_noWM": choose(d, d["obj_pre"]),
             "v3_refit": choose(d, d["obj_pre"] + lam2 * d["s2"] / d["tau"]),
             "opt2": choose(d, d["obj_pre"] + kap * marg(d["ll_c"], T)),
             "opt2_raw": choose(d, d["obj_pre"] + kap_raw * marg(d["ll_c_raw"], T)),
             "opt2_shuf": choose(d, d["obj_pre"] + kap * marg(d["ll_c_shuf"], T)),
             "opt3": mbr(d, wpost),
             "opt3_noWM": mbr(d, torch.softmax(d["lwp"], -1)),
             "opt3_shuf": mbr(d, torch.softmax(d["lwp"] + marg(d["ll_s_shuf"], T), -1)),
             "opt3_v3post": None}
        # MBR over v3's own 64 candidates with v3's own scores as the distribution (no TRL)
        v3s = torch.softmax(d["obj_pre"] + d["lam2"] * d["s2"] / d["tau"], -1)
        dd = d["cxy"][:, :, None] - d["cxy"][:, None]; risk = (dd.pow(2).sum(-1).mean(-1).sqrt() * v3s[:, None]).sum(-1)
        V["opt3_v3post"] = choose(d, -risk)
        out = {k: ate_of(ds, d, *v) for k, v in V.items()}
        res["per_dataset"][ds] = {"n_eval": int(len(d["gt_path"])), "n_h10": int((d["horizon"] == 10).sum()), "n_h12": int((d["horizon"] == 12).sum()),
                                  "horizon": d["horizon"].cpu().numpy().tolist(),
                                  "metrics": {k: {m: x.cpu().numpy().tolist() for m, x in mm.items()} for k, mm in out.items()}}
        print(f"[opt23] {ds} (n={len(d['gt_path'])}): " + " | ".join(f"{k} {float(v['ate_legacy'].mean()):.3f}" for k, v in out.items()), flush=True)
    V13.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(V13 / "opt23.json", "w"))
    report(res)


def report(res):
    DS = list(res["per_dataset"]); NAME = {"recon": "RECON", "scand": "SCAND", "sacson": "SACSoN", "tartan": "TartanDrive"}
    M = lambda ds, k: np.array(res["per_dataset"][ds]["metrics"][k]["ate_legacy"])
    Hd = lambda ds, k: np.array(res["per_dataset"][ds]["metrics"][k]["head_deg"])
    ci = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" + (" **" if (v[1] > 0 or v[2] < 0) else "")
    f = res["fitted"]
    L = []; w = L.append
    w("# Options 2 and 3: TRL score inside v3, and minimum expected error (validation)\n")
    w(f"Generated by `python -m trnwm.trl3`. Specification: `proposal/wm_novel_mechanisms.md` §12. Never-used validation items: "
      f"fit split = first {FIT_N} ten-step items per dataset; evaluation = remaining ten-step + all twelve-step items. All variants choose "
      f"among v3's 64 preselected candidates. Fitted: T = {f['T']}, κ = {f['kappa']} (raw {f['kappa_raw']}), re-fitted λ₂ = {f['lam2_refit']} "
      f"(v3: {f['lam2_v3']}). Legacy ATE in step units (heading error in brackets). ** = 95% CI excludes 0.\n")
    rows = [("v3", "v3 (as selected)"), ("v3_noWM", "v3 without the world-model term"), ("v3_refit", "v3, cosine weight re-fitted"),
            ("opt2", "**Option 2: TRL goal-specific score inside v3**"), ("opt2_raw", "Option 2 with the raw likelihood (exploratory)"),
            ("opt2_shuf", "Option 2, shuffled goals"), ("opt3", "**Option 3: minimum expected error, TRL posterior**"),
            ("opt3_noWM", "Option 3, prior-only posterior"), ("opt3_shuf", "Option 3, shuffled goals"), ("opt3_v3post", "minimum expected error over v3's own scores")]
    w("| Variant | " + " | ".join(f"{NAME[d]} (n={res['per_dataset'][d]['n_eval']})" for d in DS) + " |"); w("|---|" + "---|" * len(DS))
    for k, lab in rows:
        w(f"| {lab} | " + " | ".join(f"{M(d, k).mean():.3f} ({Hd(d, k).mean():.1f}°)" for d in DS) + " |")
    w("\n## Paired contrasts (negative = the first variant is better)\n")
    w("| Contrast | " + " | ".join(NAME[d] for d in DS) + " |"); w("|---|" + "---|" * len(DS))
    C = [("opt2", "v3", "Option 2 − v3"), ("opt2", "v3_refit", "Option 2 − v3 re-fitted (score effect)"), ("opt2_raw", "v3", "Option 2 raw − v3"),
         ("opt3", "v3", "Option 3 − v3"), ("opt3", "opt3_v3post", "Option 3 − MBR over v3's scores"),
         ("opt2", "v3_noWM", "world-model contribution, Option 2"), ("v3", "v3_noWM", "world-model contribution, v3"),
         ("opt3", "opt3_noWM", "world-model contribution, Option 3"),
         ("opt2_shuf", "v3_noWM", "Option 2 shuffled − no world model (≈ 0)"), ("opt3_shuf", "opt3_noWM", "Option 3 shuffled − no world model (≈ 0)")]
    J = {}
    for a, b, lab in C:
        cells = {d: boot(M(d, a) - M(d, b)) for d in DS}; J[lab] = cells
        w(f"| {lab} | " + " | ".join(ci(cells[d]) for d in DS) + " |")
    w("\n## Candidate for test confirmation? (CI of option − v3 below 0 on ≥ 3/4 datasets, shuffle within ±2%)\n")
    for opt, sh, nw in (("opt2", "opt2_shuf", "v3_noWM"), ("opt3", "opt3_shuf", "opt3_noWM")):
        better = sum(boot(M(d, opt) - M(d, "v3"))[2] < 0 for d in DS)
        shuf = all(abs(M(d, sh).mean() - M(d, nw).mean()) / M(d, nw).mean() <= 0.02 for d in DS)
        w(f"- **{opt}**: better than v3 on {better}/4; shuffle control within ±2%: {'yes' if shuf else 'no'} → "
          f"**{'candidate' if better >= 3 and shuf else 'not a candidate'}**")
    w("\n## By horizon (ATE)\n")
    w("| Variant | " + " | ".join(f"{NAME[d]} h10 / h12" for d in DS) + " |"); w("|---|" + "---|" * len(DS))
    for k, lab in rows[:1] + rows[3:4] + rows[6:7]:
        cells = []
        for d in DS:
            hz = np.array(res["per_dataset"][d]["horizon"]); m = M(d, k)
            cells.append(f"{m[hz == 10].mean():.3f} / {m[hz == 12].mean():.3f}")
        w(f"| {lab} | " + " | ".join(cells) + " |")
    (V13 / "OPT23_VAL.md").write_text("\n".join(L) + "\n")
    json.dump({"contrasts": J, "fitted": f}, open(V13 / "opt23_contrasts.json", "w"))
    print("\n".join(L))


if __name__ == "__main__":
    evaluate()
