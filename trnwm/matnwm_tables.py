"""R1: MatNWM-format tables on the frozen MatNWM-protocol 500-item lists (plan: proposal/solutions_v4.md, "R1").

python -m trnwm.matnwm_tables run      -> runs/v7/matnwm_tables.json
python -m trnwm.matnwm_tables report   -> runs/v7/MATNWM_TABLES.md
"""
import json
import sys

import numpy as np

from .config import METRIC_WAYPOINT_SPACING, RUNS
from .critic import load_critic
from .eval_items import A_CFG, Index, boot_p, run_cfg
from .eval_offline import load_models
from .metrics import metric_errors, nwm_ate_rpe
from .prepare import load_calib
from .speed_table import speed_estimate

V7 = RUNS / "v7"
DS = ("recon", "sacson", "scand", "tartan", "go_stanford")
NAME = {"recon": "RECON", "sacson": "SACSoN", "scand": "SCAND", "tartan": "TartanDrive", "go_stanford": "GO Stanford"}
SEEDS = (0, 1, 2)
COLS = ["ate", "rpe", "ate_m", "head_deg", "ex2", "ey2"]


def item_metrics(xy, yaw, gxy, gyaw, sp):
    ate, rpe = nwm_ate_rpe(xy / sp, gxy / sp)
    am, _, dh = metric_errors(xy, float(yaw), gxy, gyaw)
    e = (xy - gxy) / sp
    return [ate, rpe, am, dh, float((e[:, 0] ** 2).mean()), float((e[:, 1] ** 2).mean())]


def summarize(M):
    return {"ate": float(M[:, 0].mean()), "rpe": float(M[:, 1].mean()), "ate_m": float(M[:, 2].mean()), "head_deg": float(M[:, 3].mean()),
            "ex": float(np.sqrt(M[:, 4].mean())), "ey": float(np.sqrt(M[:, 5].mean()))}


def cluster_boot(d, groups, n=5000):
    """Trajectory-cluster bootstrap of the mean of d (resample whole trajectories)."""
    d = np.asarray(d, float); g = np.unique(groups, return_inverse=True)[1]
    G = g.max() + 1
    sums = np.bincount(g, weights=d, minlength=G); cnts = np.bincount(g, minlength=G)
    rng = np.random.default_rng(0)
    pick = rng.integers(0, G, (n, G))
    w = np.apply_along_axis(lambda r: np.bincount(r, minlength=G), 1, pick)
    m = (w * sums).sum(1) / np.maximum((w * cnts).sum(1), 1)
    return [float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), int(G)]


def run():
    from .matched_prior import cem_speed
    V7.mkdir(parents=True, exist_ok=True)
    tB = json.load(open(RUNS / "v3" / "tune_speedprior.json")); tc = json.load(open(RUNS / "v5" / "tune_critic.json"))
    resA, priA = load_models(str(RUNS / "v2" / "residual" / "residual.pt"), str(RUNS / "v2" / "prior" / "prior.pt"), "cuda")
    resB, priB = load_models(tB["residual"], tB["prior"], "cuda")
    cfgB = tB["selected"]["cfg"]
    crit = {m: (load_critic(tc["selected"][m]["critic"]), tc["selected"][m]["lam_c"]) for m in ("render", "norender")}
    planners = {"v2": (resA, priA, A_CFG, None, False),
                "v3": (resB, priB, cfgB, None, True),
                "v3_no_expert2": (resB, priB, dict(cfgB, use_expert2=False), None, True),
                "v3_critic_R": (resB, priB, dict(cfgB, use_expert2=False, use_critic=True, lam_c=crit["render"][1]), crit["render"][0], True),
                "v3_critic_N": (resB, priB, dict(cfgB, use_expert2=False, use_critic=True, lam_c=crit["norender"][1]), crit["norender"][0], True)}
    out = {}
    for ds in DS:
        z = dict(np.load(RUNS / "v4" / "itemcache_matnwm500" / f"{ds}.npz"))
        calib = load_calib(ds); ix = Index(ds); v_fit = ix.train_fit_speed(); sp = METRIC_WAYPOINT_SPACING[ds]
        spB = speed_estimate(z["speed_est"], calib, "vo_speed_v3" if "vo_speed_v3" in calib else "vo_speed")
        N = len(z["t"])
        gts = [ix.local_path(int(z["traj"][k]), int(z["t"][k]), 8) for k in range(N)]
        R = {}
        # ---- planners, averaged over evaluation seeds
        cand0 = None
        for name, (res, pri, cfg, cr, use_sp) in planners.items():
            per = []
            for sd in SEEDS:
                xy, yw, cand = run_cfg(ds, z, calib, res, pri, cfg, spB if use_sp else None, v_fit, seed=sd, critic=cr)
                per.append(np.array([item_metrics(xy[k], yw[k], *gts[k], sp) for k in range(N)]))
                if name == "v3" and sd == 0:
                    cand0 = cand
            R[name] = np.mean(per, 0)
            print(f"[{ds}] {name}: ATE {R[name][:, 0].mean():.3f}", flush=True)
        # ---- task calibration (no world model)
        zero = np.zeros((8, 2))
        R["zero_motion"] = np.array([item_metrics(zero, 0.0, *gts[k], sp) for k in range(N)])
        line = np.stack([np.arange(1, 9) * v_fit, np.zeros(8)], 1)
        R["line_train_fit"] = np.array([item_metrics(line, 0.0, *gts[k], sp) for k in range(N)])
        if ds != "go_stanford":
            v_cem = cem_speed(ds)[0]
            lc = np.stack([np.arange(1, 9) * v_cem, np.zeros(8)], 1)
            R["line_nwm_handset_speed"] = np.array([item_metrics(lc, 0.0, *gts[k], sp) for k in range(N)])
        cxy = np.concatenate([c[0] for c in cand0]); cyw = np.concatenate([c[1] for c in cand0])
        rng = np.random.default_rng(0)
        rs, ob, o3 = [], [], []
        for k in range(N):
            gxy, gyaw = gts[k]
            a_all = np.sqrt((((cxy[k] - gxy[None]) / sp) ** 2).sum(-1).mean(-1))       # legacy-ATE proxy per candidate
            order = np.argsort(a_all)
            ob.append(item_metrics(cxy[k, order[0]], cyw[k, order[0]], gxy, gyaw, sp))
            o3.append(np.mean([item_metrics(cxy[k, j], cyw[k, j], gxy, gyaw, sp) for j in order[:3]], 0))
            reps = []
            for _ in range(20):
                j = rng.choice(cxy.shape[1], 3, replace=False)
                mp = cxy[k, j].mean(0); d = mp[-1] - mp[-2]
                reps.append(item_metrics(mp, np.arctan2(d[1], d[0]), gxy, gyaw, sp))
            rs.append(np.mean(reps, 0))
        R["random_shooting_3_of_ours"] = np.array(rs); R["oracle_best_of_ours"] = np.array(ob); R["oracle_mean3_of_ours"] = np.array(o3)
        # ---- breakdowns
        lat = np.array([np.abs(g[0][:, 1]).max() / sp for g in gts])
        qe = np.quantile(lat, [0.25, 0.5, 0.75]); qb = np.digitize(lat, qe)
        hard = R["line_train_fit"][:, 0] > np.median(R["line_train_fit"][:, 0])
        r = {"n": int(N), "items_sha256": str(z["items_sha256"]), "summary": {k: summarize(v) for k, v in R.items()},
             "curvature_edges_step_units": qe.tolist(),
             "quartiles": {k: [float(v[qb == b, 0].mean()) for b in range(4)] for k, v in R.items()},
             "halves": {k: {"near_line": float(v[~hard, 0].mean()), "far_from_line": float(v[hard, 0].mean())} for k, v in R.items()},
             "contrasts": {}}
        fams = {"F1_v3_minus_line": ("v3", "line_train_fit"), "F2_v3_minus_v2": ("v3", "v2"), "F3_R_minus_N": ("v3_critic_R", "v3_critic_N"),
                "F4_v3_minus_noE2": ("v3", "v3_no_expert2"), "R_minus_v3": ("v3_critic_R", "v3")}
        for fk, (a, b) in fams.items():
            d = R[a][:, 0] - R[b][:, 0]
            r["contrasts"][fk] = {"item": boot_p(d), "cluster": cluster_boot(d, z["traj"]),
                                  "Q4": boot_p(d[qb == 3]), "far_half": boot_p(d[hard]), "near_half": boot_p(d[~hard])}
        dRv = R["v3_critic_R"][:, 0] - R["v3"][:, 0]
        r["noninferiority_R_vs_v3"] = {"margin": 0.05 * float(R["v3"][:, 0].mean()), "upper_ci": boot_p(dRv)[2],
                                       "non_inferior": bool(boot_p(dRv)[2] < 0.05 * float(R["v3"][:, 0].mean()))}
        out[ds] = r
        json.dump(out, open(V7 / "matnwm_tables.json", "w"), indent=1)
    for fk in ("F1_v3_minus_line", "F2_v3_minus_v2", "F3_R_minus_N", "F4_v3_minus_noE2"):
        ps = sorted((out[d]["contrasts"][fk]["item"][3], d) for d in DS)
        run_ = 0.0
        for k, (p, d) in enumerate(ps):
            run_ = max(run_, min(1.0, (len(ps) - k) * p)); out[d]["contrasts"][fk]["holm_p"] = run_
    json.dump(out, open(V7 / "matnwm_tables.json", "w"), indent=1)
    print("done", flush=True)


def report():
    e = json.load(open(V7 / "matnwm_tables.json"))
    ci = lambda v, nd=3: f"{v[0]:+.{nd}f} [{v[1]:+.{nd}f}, {v[2]:+.{nd}f}]" + ("" if v[1] < 0 < v[2] else " **")
    ROWS = [("zero_motion", "Zero motion"), ("line_nwm_handset_speed", "Straight line, NWM hand-set planner speed"),
            ("line_train_fit", "Straight line, train-fit speed"), ("random_shooting_3_of_ours", "Random shooting (mean of 3 of our candidates, 20 reps)"),
            ("v2", "TR-NWM v2"), ("v3_no_expert2", "TR-NWM v3 without world model (Expert 2 off)"), ("v3", "**TR-NWM v3 (selected on validation)**"),
            ("v3_critic_N", "v3, critic without rendering (N)"), ("v3_critic_R", "v3, world-model critic (R)"),
            ("oracle_mean3_of_ours", "Oracle: mean of 3 closest of our candidates"), ("oracle_best_of_ours", "Oracle: best of our candidates")]
    L = []; w = L.append
    w("# R1: MatNWM-format tables on our frozen 500-item lists\n")
    w("Generated by `python -m trnwm.matnwm_tables report` from `runs/v7/matnwm_tables.json`. Plan: `proposal/solutions_v4.md` (R1). "
      "Items: `runs/v4/items_matnwm500/` (500 per dataset, drawn at random with seed 0 from the NWM test trajectories). Planner rows average "
      "per-item metrics over evaluation seeds 0–2. **One training seed.** Many of these outcomes were seen before this analysis, so the tests "
      "are pre-specified but not confirmatory. ** = 95% CI excludes 0.\n")
    w("Our oracle and random-shooting rows use our own candidate set (lattice + prior proposals, about 1,200 per item), not MatNWM's 120 CEM "
      "draws, so they are not numerically comparable with MatNWM's rows.\n")
    w("## 1. Planning accuracy (MatNWM Tables 2 and S14 format)\n")
    w("Legacy ATE / RPE (step units) · forward / lateral trajectory RMSE e_x / e_y (step units) · heading error (°)\n")
    for d in DS:
        w(f"**{NAME[d]}** (n = {e[d]['n']})\n")
        w("| Plan | ATE | RPE | e_x / e_y | heading ° | metric ATE (m) |")
        w("|---|---|---|---|---|---|")
        for k, lab in ROWS:
            s = e[d]["summary"].get(k)
            if s:
                w(f"| {lab} | {s['ate']:.3f} | {s['rpe']:.3f} | {s['ex']:.2f} / {s['ey']:.2f} | {s['head_deg']:.1f} | {s['ate_m']:.3f} |")
        w("")
    w("## 2. Curvature quartiles (MatNWM Table 5 / S17 format)\n")
    w("Quartiles of the ground truth's maximum lateral excursion max_{t≤8} |y_t| (step units); 125 items each; ATE.\n")
    for d in DS:
        q = e[d]["curvature_edges_step_units"]
        w(f"**{NAME[d]}** (edges {q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f})\n")
        w("| Plan | Q1 straightest | Q2 | Q3 | Q4 sharpest |")
        w("|---|---|---|---|---|")
        for k, lab in ROWS:
            if k in e[d]["quartiles"] and not k.startswith("oracle") and k != "zero_motion":
                w(f"| {lab} | " + " | ".join(f"{x:.2f}" for x in e[d]["quartiles"][k]) + " |")
        w("")
    w("## 3. Difficulty halves (MatNWM Table S16 format; split at the median error of the train-fit straight line)\n")
    w("| Dataset | Plan | near the line | far from the line |")
    w("|---|---|---|---|")
    for d in DS:
        for k in ("line_train_fit", "v2", "v3_no_expert2", "v3", "v3_critic_R"):
            h = e[d]["halves"][k]
            w(f"| {NAME[d]} | {dict(ROWS)[k]} | {h['near_line']:.3f} | {h['far_from_line']:.3f} |")
    w("\n## 4. Paired contrasts (ATE; item bootstrap, trajectory-cluster bootstrap, Holm within each family of 5 datasets)\n")
    fam = {"F1_v3_minus_line": "F1: v3 − train-fit straight line", "F2_v3_minus_v2": "F2: v3 − v2", "F3_R_minus_N": "F3: critic R − critic N",
           "F4_v3_minus_noE2": "F4: v3 − v3 without world model", "R_minus_v3": "critic R − v3 (descriptive)"}
    for fk, lab in fam.items():
        w(f"**{lab}**\n")
        w("| Dataset | item CI | trajectory-cluster CI (trajectories) | Holm p | Q4 | far-from-line half |")
        w("|---|---|---|---|---|---|")
        for d in DS:
            c = e[d]["contrasts"][fk]
            w(f"| {NAME[d]} | {ci(c['item'])} | {ci(c['cluster'])} ({c['cluster'][3]}) | {c.get('holm_p', float('nan')):.4f} | {ci(c['Q4'])} | {ci(c['far_half'])} |")
        w("")
    w("**Non-inferiority (MatNWM's 5% margin): v3 with critic R vs v3**\n")
    w("| Dataset | margin (5% of v3 ATE) | upper 95% bound of R − v3 | non-inferior? |")
    w("|---|---|---|---|")
    for d in DS:
        n_ = e[d]["noninferiority_R_vs_v3"]
        w(f"| {NAME[d]} | {n_['margin']:.3f} | {n_['upper_ci']:+.3f} | {'yes' if n_['non_inferior'] else 'no'} |")
    (V7 / "MATNWM_TABLES.md").write_text("\n".join(L) + "\n")
    print(f"wrote {V7 / 'MATNWM_TABLES.md'}")


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
