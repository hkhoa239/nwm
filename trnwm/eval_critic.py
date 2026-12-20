"""M-B test on the MatNWM-protocol 500 items (pre-registered in proposal/wm_method_plan.md).
Configurations: v3 as selected (Expert 2), and v3 with Expert 2 replaced by critic R (render), N (norender), T (transport),
each with its validation-selected lam_c. 3 evaluation seeds. Primary contrast R - N (legacy ATE, paired, Holm over datasets).

python -m trnwm.eval_critic --tune runs/v5/tune_critic.json --out runs/v5/eval_critic.json
"""
import argparse
import json

import numpy as np
import torch

from .config import METRIC_WAYPOINT_SPACING, RUNS
from .critic import load_critic
from .eval_items import Index, boot_p, run_cfg
from .eval_offline import load_models
from .metrics import metric_errors, nwm_ate_rpe
from .prepare import load_calib
from .speed_table import speed_estimate

DS = ("recon", "sacson", "scand", "tartan", "go_stanford")


def per_item(ds, ix, z, xy, yaw):
    sp = METRIC_WAYPOINT_SPACING[ds]; rows = []
    for k in range(len(xy)):
        gxy, gyaw = ix.local_path(int(z["traj"][k]), int(z["t"][k]), 8)
        ate, _ = nwm_ate_rpe(xy[k] / sp, gxy / sp)
        _, _, dh = metric_errors(xy[k], float(yaw[k]), gxy, gyaw)
        tg = gxy[-1] - gxy[-2]; tg = tg / max(np.linalg.norm(tg), 1e-6); d = xy[k, -1] - gxy[-1]
        rows.append([ate, abs(d[0] * -tg[1] + d[1] * tg[0]), dh, abs(gxy[-1, 1])])
    return np.array(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--cache", default=str(RUNS / "v4" / "itemcache_matnwm500"))
    ap.add_argument("--ds", nargs="+", default=list(DS))
    a = ap.parse_args()
    tc = json.load(open(a.tune)); tb = json.load(open(RUNS / "v3" / "tune_speedprior.json"))
    residual, prior = load_models(tb["residual"], tb["prior"], "cuda")
    base = tb["selected"]["cfg"]
    variants = {"v3_E2": (base, None)}
    for mode, tag in (("render", "R_render"), ("norender", "N_norender"), ("transport", "T_transport")):
        s = tc["selected"].get(mode)
        if s:
            variants[tag] = (dict(base, use_expert2=False, use_critic=True, lam_c=s["lam_c"]), load_critic(s["critic"]))
    res = {}
    for ds in a.ds:
        z = dict(np.load(f"{a.cache}/{ds}.npz"))
        calib = load_calib(ds); ix = Index(ds); v_fit = ix.train_fit_speed()
        sp = speed_estimate(z["speed_est"], calib, "vo_speed_v3" if "vo_speed_v3" in calib else "vo_speed")
        M = {}
        for tag, (cfg, cr) in variants.items():
            per = []
            for sd in a.seeds:
                xy, yw, _ = run_cfg(ds, z, calib, residual, prior, cfg, sp, v_fit, seed=sd, critic=cr)
                per.append(per_item(ds, ix, z, xy, yw))
            M[tag] = np.mean(per, 0)
        lat = M["v3_E2"][:, 3]; q = np.quantile(lat, [0.25, 0.5, 0.75]); bins = np.digitize(lat, q)
        r = {"n": int(len(lat)), "summary": {t: {"ate": float(v[:, 0].mean()), "cross_m": float(v[:, 1].mean()), "head_deg": float(v[:, 2].mean())} for t, v in M.items()},
             "contrasts": {}, "quartile_edges_m": q.tolist()}
        pairs = [("R_render", "N_norender"), ("R_render", "v3_E2"), ("T_transport", "R_render"), ("N_norender", "v3_E2")]
        for x, y in pairs:
            if x in M and y in M:
                key = f"{x}-{y}"
                r["contrasts"][key] = {"ate": boot_p(M[x][:, 0] - M[y][:, 0]), "cross_m": boot_p(M[x][:, 1] - M[y][:, 1]),
                                       "head_deg": boot_p(M[x][:, 2] - M[y][:, 2]),
                                       "quartiles_ate": {f"Q{b + 1}": boot_p(M[x][bins == b, 0] - M[y][bins == b, 0]) for b in range(4)},
                                       "quartiles_head": {f"Q{b + 1}": boot_p(M[x][bins == b, 2] - M[y][bins == b, 2]) for b in range(4)}}
        res[ds] = r
        print(f"\n== {ds} (n={r['n']}) legacy ATE | cross-track m | heading °", flush=True)
        for t, v in r["summary"].items():
            print(f"  {t:12s} {v['ate']:.3f} | {v['cross_m']:.3f} | {v['head_deg']:.2f}", flush=True)
        for k, v in r["contrasts"].items():
            c = v["ate"]; q4 = v["quartiles_ate"]["Q4"]
            print(f"  {k:24s} ATE {c[0]:+.3f} [{c[1]:+.3f},{c[2]:+.3f}] p={c[3]:.4f} | Q4 {q4[0]:+.3f} [{q4[1]:+.3f},{q4[2]:+.3f}] | heading {v['head_deg'][0]:+.2f}", flush=True)
    key = "R_render-N_norender"
    ps = sorted((res[d]["contrasts"][key]["ate"][3], d) for d in res if key in res[d]["contrasts"])
    run = 0.0
    for k, (p, d) in enumerate(ps):
        run = max(run, min(1.0, (len(ps) - k) * p)); res[d]["holm_p_R_minus_N"] = run
    better = sum(res[d]["contrasts"][key]["ate"][0] < 0 and res[d].get("holm_p_R_minus_N", 1) < 0.05 for d in res if key in res[d]["contrasts"])
    res["verdict"] = {"R_better_than_N_holm_datasets": int(better), "world_model_claim_supported": bool(better >= 3),
                      "falsified": bool(all(res[d]["contrasts"][key]["ate"][0] >= 0 or res[d]["contrasts"][key]["ate"][2] >= 0 for d in a.ds if key in res[d]["contrasts"]))}
    print("VERDICT:", res["verdict"], flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
