"""v24 (pre-registered in proposal/speednet_v24.md): S-32 with W3 and the path prior retrained on SpeedNet speeds.

python -m trnwm.eval_v24 speed   # speed accuracy on the dev items
python -m trnwm.eval_v24 dev     # planning on the dev items, 3 prior training seeds per arm, decision
"""
import json
import sys

import numpy as np

from .config import METRIC_WAYPOINT_SPACING, RUNS
from .eval_items import Index, metrics, run_cfg
from .eval_offline import load_models
from .eval_s32 import MAT_SP, W3
from .eval_simple import boot_draws, ci
from .prepare import load_calib
from .speed_table import speed_estimate
from .speednet import items_speed

OUT = RUNS / "v24"
DS = ("recon", "scand", "sacson", "tartan")
SEEDS = (0, 1, 2)
ARMS = {"OLD": "prior_old_s{}", "NEW": "prior_new_s{}"}      # both trained without the dev recordings


def dev_items(ds):
    return dict(np.load(RUNS / "v19" / "itemcache_dev" / f"{ds}.npz"))


def speeds(ds, z, arm):
    return items_speed(ds, z["names"], z["t"]) if arm == "NEW" else speed_estimate(z["speed_est"], load_calib(ds), "vo_speed_v3")


def true_speed(ix, z):
    P = np.stack([ix.local_path(int(i), int(t), 8)[0] for i, t in zip(z["traj"], z["t"])])
    return np.linalg.norm(np.diff(np.pad(P, ((0, 0), (1, 0), (0, 0))), axis=1), axis=-1).sum(1) / 8


def speed():
    out = {}
    for ds in DS:
        z = dev_items(ds); ix = Index(ds); gt = true_speed(ix, z); v_const = load_calib(ds)["speed_prior"]["v_mean"]; r = {}
        for k, (v, s) in {"constant": (np.full(len(gt), v_const), None), "OLD": speeds(ds, z, "OLD")[:2], "NEW": speeds(ds, z, "NEW")[:2]}.items():
            e = v - gt
            r[k] = {"mae_m_per_step": float(np.abs(e).mean()), "corr": float(np.corrcoef(v, gt)[0, 1]) if v.std() > 1e-9 else None,
                    "z_rms": None if s is None else float(np.sqrt(np.mean((e / s) ** 2)))}
        out[ds] = r; print(ds, json.dumps(r), flush=True)
    json.dump(out, open(OUT / "speed_dev.json", "w"), indent=1)


def dev():
    res = {}
    for ds in DS:
        z = dev_items(ds); ix = Index(ds); cal = load_calib(ds); vf = ix.train_fit_speed(); f = METRIC_WAYPOINT_SPACING[ds] / MAT_SP[ds]; res[ds] = {"traj": z["traj"].tolist()}
        for arm, pat in ARMS.items():
            sp = speeds(ds, z, arm)
            for cfg, nm in (("simple:32", "S-32"), ("prior_top", "PRIOR")):
                per = []
                for s in SEEDS:
                    p = OUT / pat.format(s) / "prior.pt"; assert p.exists(), p
                    w3, pr = load_models(str(W3), str(p), "cuda")
                    xy, yw, _ = run_cfg(ds, z, cal, w3, pr, cfg, sp, vf); per.append(metrics(ds, ix, z, xy, yw)[:, 0] * f)
                res[ds][f"{nm} {arm}"] = np.mean(per, 0).tolist(); res[ds][f"{nm} {arm} seeds"] = np.mean(per, 1).tolist()
        print(ds, {k: round(float(np.mean(v)), 3) for k, v in res[ds].items() if k != "traj"}, flush=True)
    dec = {}
    for nm in ("S-32", "PRIOR"):
        pts, dr = [], []
        for ds in DS:
            d = np.array(res[ds][f"{nm} NEW"]) - np.array(res[ds][f"{nm} OLD"]); b = boot_draws(d, res[ds]["traj"]); pts.append(d.mean()); dr.append(b)
            dec[f"{nm} {ds}"] = [float(d.mean()), *ci(b)]
        dec[f"{nm} pooled"] = [float(np.mean(pts)), *ci(np.mean(dr, 0))]
    dec["accepted"] = bool(dec["S-32 pooled"][2] < 0 and all(dec[f"S-32 {ds}"][1] <= 0 for ds in DS))
    json.dump({"decision": dec, "res": res}, open(OUT / "dev.json", "w")); print(json.dumps(dec, indent=1))


def nwm100():
    """NWM's 100-item sets (DEV set, descriptive): NWM units. ORIG = the paper's prior (runs/v3/prior_speed)."""
    from .eval_s32 import PRIOR, items_nwm100
    s32 = json.load(open(RUNS / "nwm100_s32" / "per_item.json"))["datasets"]; nom = json.load(open(RUNS / "nwm100_nomad" / "results.json")); res = {}
    for ds in DS:
        z = items_nwm100(ds); ix = Index(ds); cal = load_calib(ds); vf = ix.train_fit_speed(); z["names"] = [str(ix.idx["names"][int(i)]) for i in z["traj"]]
        gt = true_speed(ix, z); r = {"traj": np.asarray(z["traj"]).tolist(), "ORIG": s32[ds]["legacy_ate"]["S-32"], "NOMAD": nom[ds]["per_item"]}
        assert r["traj"] == s32[ds]["traj"] == nom[ds]["traj"] and np.asarray(z["t"]).tolist() == s32[ds]["t"] == nom[ds]["t"]
        for arm, pat in ARMS.items():
            sp = speeds(ds, z, arm); r[f"speed_mae {arm}"] = float(np.abs(sp[0] - gt).mean()); r[f"speed_bias {arm}"] = float((sp[0] - gt).mean())
            for cfg, nm in (("simple:32", "S-32"), ("prior_top", "PRIOR")):
                per = []
                for s in SEEDS:
                    w3, pr = load_models(str(W3), str(OUT / pat.format(s) / "prior.pt"), "cuda")
                    xy, yw, _ = run_cfg(ds, z, cal, w3, pr, cfg, sp, vf); per.append(metrics(ds, ix, z, xy, yw)[:, 0])
                r[f"{nm} {arm}"] = np.mean(per, 0).tolist(); r[f"{nm} {arm} seeds"] = np.mean(per, 1).tolist()
        for a, b in (("S-32 NEW", "S-32 OLD"), ("S-32 NEW", "ORIG"), ("S-32 NEW", "NOMAD")):
            d = np.array(r[a]) - np.array(r[b]); r[f"{a} - {b}"] = [float(d.mean()), *ci(boot_draws(d, r["traj"]))]
        res[ds] = r; print(ds, {k: (round(float(np.mean(v)), 3) if len(np.shape(v)) == 0 or len(v) > 3 else [round(x, 3) for x in v]) for k, v in r.items() if k != "traj"}, flush=True)
    json.dump(res, open(OUT / "nwm100.json", "w"))


if __name__ == "__main__":
    {"speed": speed, "dev": dev, "nwm100": nwm100}[sys.argv[1]]()
