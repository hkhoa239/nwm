"""v21 diagnostic (pre-registered in proposal/diag_v21.md): why K=64 fails; direction vs distance.

python -m trnwm.diag_v21 collect    # GPU: scores for all 64 prior components + controlled perturbations, v19 and v20 dev caches
python -m trnwm.diag_v21 report     # CPU: analysis -> runs/v21/diag.json, DIAG_RESULTS.md
"""
import json
import sys

import numpy as np
import torch

from . import geometry as G
from .config import METRIC_WAYPOINT_SPACING, RUNS
from .eval_items import Index, run_cfg
from .eval_simple import boot_draws, ci, models
from .goal import expert2_scores
from .planner import path_yaw_end
from .prepare import load_calib
from .speed_table import speed_estimate

OUT = RUNS / "v21"
SETS = {"v19": RUNS / "v19" / "itemcache_dev", "v20": RUNS / "v20" / "itemcache_dev"}
DS = ("recon", "scand", "sacson", "tartan")
D_M = (-1.0, -0.5, -0.25, 0.25, 0.5, 1.0)
D_YAW = (-20, -10, -5, 5, 10, 20)
NP = 1 + 2 * len(D_M) + len(D_YAW)          # true pose, along, cross, yaw


def gt_ends(ix, z):
    out = []
    for k in range(len(z["t"])):
        xy, yw = ix.local_path(int(z["traj"][k]), int(z["t"][k]), 8)
        out.append(np.r_[xy[-1], yw])
    return np.array(out, np.float32), np.stack([ix.local_path(int(z["traj"][k]), int(z["t"][k]), 8)[0] for k in range(len(z["t"]))])


def make_hook(gt_end):
    st = {"i": 0}

    @torch.no_grad()
    def hook(prior, res, ctx):
        B = ctx["feat_c"].shape[0]; i0 = st["i"]; st["i"] += B; dev = ctx["feat_c"].device
        logits, mu, _ = prior(*ctx["prior_in"])
        lp = logits.log_softmax(1)
        top = logits.topk(64, dim=1).indices                                  # same ordering as simple_plan
        xy = torch.gather(mu, 1, top[..., None, None].expand(-1, -1, *mu.shape[2:]))
        ends = torch.cat([xy[:, :, -1], path_yaw_end(xy)[..., None]], -1)
        args = (ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], ctx["feat_g"], ctx["cal_g"])
        s, cos, w, M = expert2_scores(*args, ends, res, return_maps=True)
        gshare = (w * (1 - M)).sum((2, 3)) / w.sum((2, 3)).clamp(min=1e-6)
        s_cov = (cos * M).sum((2, 3)) / M.sum((2, 3)).clamp(min=1e-6)
        Kc, _, pc = ctx["cal_c"]
        d_sky = G.sky_fill(ctx["depth_c"], Kc, pc)                            # transport-only, same sky handling as W3
        s_geo = expert2_scores(ctx["feat_c"], d_sky, *args[2:], ends, None)
        # controlled perturbations of the true end pose
        g = torch.as_tensor(gt_end[i0:i0 + B], device=dev)
        r = g[:, :2].norm(dim=1, keepdim=True).clamp(min=1e-3); u = g[:, :2] / r; n = torch.stack([-u[:, 1], u[:, 0]], 1)
        P = [g]
        for vec in (u, n):
            for d in D_M:
                P.append(torch.cat([g[:, :2] + d * vec, g[:, 2:]], 1))
        for a in D_YAW:
            P.append(torch.cat([g[:, :2], g[:, 2:] + np.radians(a)], 1))
        P = torch.stack(P, 1)
        sp = expert2_scores(*args, P, res)
        f = lambda x: x.float().cpu().numpy()
        return {"xy": f(xy), "lp": f(torch.gather(lp, 1, top)), "s": f(s), "s_cov": f(s_cov), "s_geo": f(s_geo),
                "gshare": f(gshare), "cov": f(M.mean((2, 3))), "s_pert": f(sp)}
    return hook


def collect():
    OUT.mkdir(parents=True, exist_ok=True)
    _, prior, w3 = models()
    for name, ic in SETS.items():
        for ds in DS:
            z = dict(np.load(ic / f"{ds}.npz"))
            calib = load_calib(ds); ix = Index(ds); v_fit = ix.train_fit_speed()
            key = "vo_speed_v3" if "vo_speed_v3" in calib else "vo_speed"
            sp = speed_estimate(z["speed_est"], calib, key)
            ge, gxy = gt_ends(ix, z)
            _, _, recs = run_cfg(ds, z, calib, w3, prior, make_hook(ge), sp, v_fit, seed=0)
            out = {k: np.concatenate([r[k] for r in recs]) for k in recs[0]}
            np.savez_compressed(OUT / f"{name}_{ds}.npz", gt_end=ge, gt_xy=gxy, traj=z["traj"], **out)
            print(f"[v21] {name} {ds}: {len(ge)} items", flush=True)


# ---------------------------------------------------------------- analysis
def load(name, ds):
    z = dict(np.load(OUT / f"{name}_{ds}.npz"))
    sp = METRIC_WAYPOINT_SPACING[ds]
    z["ate"] = np.sqrt(((z["xy"] - z["gt_xy"][:, None]) ** 2).sum(-1).mean(-1)) / sp        # (N,64) legacy ATE
    r = np.linalg.norm(z["gt_end"][:, :2], axis=1); u = z["gt_end"][:, :2] / np.maximum(r, 1e-3)[:, None]
    n = np.stack([-u[:, 1], u[:, 0]], 1); c = z["xy"][:, :, -1]
    z["along"] = (c * u[:, None]).sum(-1) - r[:, None]; z["cross"] = (c * n[:, None]).sum(-1); z["r"] = r
    return z


def pick(z, K, key="s"):
    return z[key][:, :K].argmax(1)


def take(a, j):
    return a[np.arange(len(j)), j]


def pooled(dsvals, dsgroups):
    """dsvals/dsgroups: per-dataset arrays. Returns mean of per-dataset means and its 95% cluster-bootstrap CI."""
    pts, dr = [], []
    for v, g in zip(dsvals, dsgroups):
        if len(v) == 0:
            continue
        pts.append(float(np.mean(v))); dr.append(boot_draws(v, g))
    return [float(np.mean(pts)), *ci(np.mean(dr, 0))]


def per_ds(v, g):
    return [float(np.mean(v)), *ci(boot_draws(v, g))] if len(v) else [float("nan")] * 3


def analyse(name):
    Z = {ds: load(name, ds) for ds in DS}
    R = {"per_ds": {}, "pooled": {}}
    acc = {k: ([], []) for k in ["dATE_sw", "dgshare_sw", "dalong_sw", "dcross_sw", "along_minus_cross_sw", "oracle_gain",
                                 "gap_s", "gap_cov", "gap_geo", "pa_cross_minus_along_0.5", "q3_cross", "q3_along"]}
    for ds, z in Z.items():
        tr = z["traj"]; d = {}
        j32, j64 = pick(z, 32), pick(z, 64); sw = j32 != j64
        d["n"] = int(len(tr)); d["frac_switched"] = float(sw.mean())
        d["S32_ate"], d["S64_ate"], d["PRIOR_ate"] = (float(take(z["ate"], j).mean()) for j in (j32, j64, np.zeros_like(j32)))
        d["prior_prob_pick_sw"] = {"S32": float(np.exp(take(z["lp"], j32[sw])).mean()) if sw.any() else None,
                                   "S64": float(np.exp(take(z["lp"], j64[sw])).mean()) if sw.any() else None}
        d["prior_mass_rank33_64"] = float(np.exp(z["lp"][:, 32:]).sum(1).mean())
        vals = {"dATE_sw": (take(z["ate"], j64) - take(z["ate"], j32))[sw],
                "dgshare_sw": (take(z["gshare"], j64) - take(z["gshare"], j32))[sw]}
        m = sw & (z["r"] >= 0.5)
        a = (np.abs(take(z["along"], j64)) - np.abs(take(z["along"], j32)))[m]
        c = (np.abs(take(z["cross"], j64)) - np.abs(take(z["cross"], j32)))[m]
        vals.update({"dalong_sw": a, "dcross_sw": c, "along_minus_cross_sw": a - c})
        vals["oracle_gain"] = z["ate"][:, :32].min(1) - z["ate"][:, :64].min(1)
        for key, nm in (("s", "gap_s"), ("s_cov", "gap_cov"), ("s_geo", "gap_geo")):
            vals[nm] = take(z["ate"], pick(z, 64, key)) - take(z["ate"], pick(z, 32, key))
        d["S_ate_by_scorer"] = {key: {K: float(take(z["ate"], pick(z, K, key)).mean()) for K in (8, 16, 32, 64)} for key in ("s", "s_cov", "s_geo")}
        # Q2 controlled pair accuracy (items with true range >= 1 m)
        q = z["r"] >= 1.0; sp = z["s_pert"][q]; s0 = sp[:, :1]; win = (s0 > sp[:, 1:]).astype(float)
        L = len(D_M)
        d["Q2_n"] = int(q.sum())
        d["Q2_pair_acc"] = {**{f"along{dm:+g}": float(win[:, i].mean()) for i, dm in enumerate(D_M)},
                            **{f"cross{dm:+g}": float(win[:, L + i].mean()) for i, dm in enumerate(D_M)},
                            **{f"yaw{dy:+d}": float(win[:, 2 * L + i].mean()) for i, dy in enumerate(D_YAW)}}
        i5 = [D_M.index(-0.5), D_M.index(0.5)]
        vals["pa_cross_minus_along_0.5"] = win[:, [L + i for i in i5]].mean(1) - win[:, i5].mean(1)
        # Q3 natural candidates: S-32 minus PRIOR in |cross| and |along|
        m3 = z["r"] >= 0.5; j0 = np.zeros_like(j32)
        vals["q3_cross"] = (np.abs(take(z["cross"], j32)) - np.abs(take(z["cross"], j0)))[m3]
        vals["q3_along"] = (np.abs(take(z["along"], j32)) - np.abs(take(z["along"], j0)))[m3]
        d["Q3_abs_m"] = {nm: {"along": float(np.abs(take(z["along"], j))[m3].mean()), "cross": float(np.abs(take(z["cross"], j))[m3].mean())}
                         for nm, j in (("PRIOR", j0), ("S32", j32), ("S64", j64))}
        grp = {"dATE_sw": tr[sw], "dgshare_sw": tr[sw], "dalong_sw": tr[m], "dcross_sw": tr[m], "along_minus_cross_sw": tr[m],
               "pa_cross_minus_along_0.5": tr[q], "q3_cross": tr[m3], "q3_along": tr[m3]}
        for k, v in vals.items():
            g = grp.get(k, tr)
            d[k] = per_ds(v, g); acc[k][0].append(v); acc[k][1].append(g)
        R["per_ds"][ds] = d
    for k, (v, g) in acc.items():
        R["pooled"][k] = pooled(v, g)
    p = R["pooled"]
    red = lambda gk: 1 - p[gk][0] / p["gap_s"][0] if p["gap_s"][0] > 0 else float("nan")
    R["gap_reduction"] = {"s_cov": red("gap_cov"), "s_geo": red("gap_geo")}
    R["readings"] = {
        "H_guess": bool(p["dgshare_sw"][1] > 0 and R["gap_reduction"]["s_cov"] >= 0.5),
        "H_distance": bool(p["along_minus_cross_sw"][1] > 0),
        "Q2_premise": bool(p["pa_cross_minus_along_0.5"][0] >= 0.10 and p["pa_cross_minus_along_0.5"][1] > 0),
        "Q3_premise": bool(p["q3_cross"][2] < 0 and p["q3_along"][1] >= -0.02),
    }
    R["readings"]["H_anchor"] = bool(p["oracle_gain"][2] < 0.02 and not R["readings"]["H_guess"] and not R["readings"]["H_distance"])
    return R


def verify():
    """Sanity: recomputed S-32 / S-64 picks reproduce runs/v19/dev.json per-item ATE."""
    v19 = json.load(open(RUNS / "v19" / "dev.json")); worst = 0.0
    for ds in DS:
        z = load("v19", ds)
        for K in (32, 64):
            worst = max(worst, float(np.abs(take(z["ate"], pick(z, K)) - np.array(v19[ds][f"S-{K}"])).max()))
    return worst


def report():
    worst = verify()
    print(f"[v21] reproduction of v19 S-32/S-64 per-item ATE: max abs diff {worst:.2e}", flush=True)
    assert worst < 1e-4, "recomputed picks do not reproduce v19: stop (pre-registered)"
    res = {"reproduction_max_abs_diff": worst, **{n: analyse(n) for n in SETS}}
    json.dump(res, open(OUT / "diag.json", "w"), indent=1)
    f = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    L = ["# v21 diagnostic: why K=64 fails; direction vs distance\n",
         f"Generated by `python -m trnwm.diag_v21 report` from `runs/v21/diag.json`. Pre-registration: `proposal/diag_v21.md`. "
         f"v19 = exploratory set (S-64 failure already known); v20 = replication set. Reproduction of v19 picks: max abs diff {worst:.1e}. "
         "Legacy ATE; [ ] = 95% trajectory-cluster bootstrap CI; pooled = mean of per-dataset means.\n"]
    for n in SETS:
        R = res[n]; p = R["pooled"]
        L += [f"## {n}\n", "| | " + " | ".join(DS) + " |", "|---|" + "---|" * len(DS)]
        row = lambda lab, fn: L.append(f"| {lab} | " + " | ".join(fn(R['per_ds'][ds]) for ds in DS) + " |")
        row("PRIOR / S-32 / S-64 ATE", lambda d: f"{d['PRIOR_ate']:.3f} / {d['S32_ate']:.3f} / {d['S64_ate']:.3f}")
        row("switched items", lambda d: f"{d['frac_switched']:.0%}")
        row("prior mass in ranks 33–64", lambda d: f"{d['prior_mass_rank33_64']:.3f}")
        row("prior prob of pick (switched) S-32 / S-64", lambda d: f"{d['prior_prob_pick_sw']['S32']:.3f} / {d['prior_prob_pick_sw']['S64']:.4f}" if d['prior_prob_pick_sw']['S32'] is not None else "—")
        for k, lab in (("dATE_sw", "ΔATE on switched (64−32)"), ("dgshare_sw", "Δ guessed share (64−32)"), ("dalong_sw", "Δ|along| m (64−32)"),
                       ("dcross_sw", "Δ|cross| m (64−32)"), ("oracle_gain", "oracle gain top-64 vs top-32")):
            row(lab, lambda d, k=k: f"{d[k][0]:+.3f}")
        for key, lab in (("s", "S-8/16/32/64, W3 score"), ("s_cov", "… covered-cells score"), ("s_geo", "… transport-only score")):
            row(lab, lambda d, key=key: " / ".join(f"{d['S_ate_by_scorer'][key][K]:.2f}" for K in (8, 16, 32, 64)))
        row("Q2 pair acc along ±0.5 / cross ±0.5 / yaw ±10°", lambda d: "{:.2f} / {:.2f} / {:.2f}".format(
            (d['Q2_pair_acc']['along-0.5'] + d['Q2_pair_acc']['along+0.5']) / 2, (d['Q2_pair_acc']['cross-0.5'] + d['Q2_pair_acc']['cross+0.5']) / 2,
            (d['Q2_pair_acc']['yaw-10'] + d['Q2_pair_acc']['yaw+10']) / 2))
        row("Q3 |along| m PRIOR / S-32", lambda d: f"{d['Q3_abs_m']['PRIOR']['along']:.2f} / {d['Q3_abs_m']['S32']['along']:.2f}")
        row("Q3 |cross| m PRIOR / S-32", lambda d: f"{d['Q3_abs_m']['PRIOR']['cross']:.2f} / {d['Q3_abs_m']['S32']['cross']:.2f}")
        L += ["", "**Pooled:**"]
        for k, lab in (("dATE_sw", "ΔATE on switched items"), ("dgshare_sw", "Δ guessed share"), ("along_minus_cross_sw", "Δ|along| − Δ|cross| (m)"),
                       ("oracle_gain", "oracle gain"), ("gap_s", "S-64 − S-32, W3 score"), ("gap_cov", "S-64 − S-32, covered-cells score"),
                       ("gap_geo", "S-64 − S-32, transport-only score"), ("pa_cross_minus_along_0.5", "Q2 pair acc cross − along (0.5 m)"),
                       ("q3_cross", "Q3 S-32 − PRIOR |cross| (m)"), ("q3_along", "Q3 S-32 − PRIOR |along| (m)")):
            L.append(f"- {lab}: {f(p[k])}")
        g = R["gap_reduction"]
        L.append(f"- gap reduction vs W3 score: covered-cells {g['s_cov']:.0%}, transport-only {g['s_geo']:.0%}")
        L += ["", "**Pre-registered readings:** " + ", ".join(f"{k} = {'YES' if v else 'no'}" for k, v in R["readings"].items()), ""]
    both = {k: res["v19"]["readings"][k] and res["v20"]["readings"][k] for k in res["v19"]["readings"]}
    L += ["## Holds on both sets (the pre-registered requirement)\n", ", ".join(f"{k} = **{'YES' if v else 'no'}**" for k, v in both.items())]
    (OUT / "DIAG_RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"collect": collect, "report": report}[sys.argv[1]]()
