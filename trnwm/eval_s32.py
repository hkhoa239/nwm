"""E1 (pre-registered in proposal/s32_test_e1.md): S-32 with world model W3 on two item sets.

  matnwm500  the frozen seed-0 draw, 500 items x 5 datasets (TEST)  -> runs/iccv_test/{test,per_item}.json, E1_RESULTS.md
  nwm100     NWM's navigation_eval items (DEV: speed-biased, used during development) -> runs/nwm100_s32/...

python -m trnwm.eval_s32 check       # dev items only: must reproduce runs/v19/dev.json and runs/v3/eval_speedprior.json
python -m trnwm.eval_s32 nwm100
python -m trnwm.eval_s32 matnwm500   # refuses to overwrite an existing result
"""
import json
import sys

import numpy as np
import torch

from .config import CACHE, METRIC_WAYPOINT_SPACING, RUNS
from .data import DSCache
from .eval_items import Index, metrics, run_cfg
from .eval_offline import load_models, straight
from .eval_simple import boot_draws, ci
from .planner import path_yaw_end
from .prepare import load_calib
from .simple_planner import _ranked_paths
from .speed_table import speed_estimate

K = 32
RAND_SEEDS = (0, 1, 2)
W3 = RUNS / "v17" / "W3" / "residual.pt"
PRIOR = RUNS / "v3" / "prior_speed" / "prior.pt"
OUT = {"matnwm500": RUNS / "iccv_test", "nwm100": RUNS / "nwm100_s32"}
DS = {"matnwm500": ("recon", "scand", "sacson", "tartan", "go_stanford"), "nwm100": ("recon", "scand", "sacson", "tartan")}
MAT_SP = {"recon": 0.25, "sacson": 0.255, "scand": 0.36, "tartan": 0.72, "go_stanford": 0.12}
PLANNERS = ("S-32", "PRIOR", "RAND-32", "ORACLE-32", "LINE")
CONTRASTS = (("S-32", "PRIOR"), ("S-32", "LINE"), ("S-32", "RAND-32"), ("S-32", "ORACLE-32"))


def models():
    """load_models returns None for a missing file, so check the paths instead of trusting the ones stored in JSON."""
    for p in (W3, PRIOR):
        assert p.exists(), p
    return load_models(str(W3), str(PRIOR), "cuda")


def items_nwm100(ds):
    """NWM's items from the feature cache, in run_cfg's item-cache format (same inputs as eval_offline.evaluate)."""
    c = DSCache(ds, in_ram=False)
    e = np.load(CACHE / ds / "e1_eval.npz"); it = e["items"]
    row = lambda off: np.array([c.row(int(i), int(t) + off) for i, t, _ in it])
    assert (row(0) >= 0).all() and (row(8) >= 0).all()
    # raw cached depth: DSCache.frame() already applies depth_scale, and run_cfg applies it again
    cur, goal = [(np.asarray(c.feats[r]), np.asarray(c.depth[r])) for r in (row(0), row(8))]
    return {"traj": it[:, 0], "t": it[:, 1], "feats_c": cur[0], "depth_c": cur[1], "feats_g": goal[0],
            "depth_g": goal[1], "e1_est": e["est"], "speed_est": np.load(CACHE / ds / "speed_eval.npz")["est"]}


def items_matnwm500(ds):
    z = dict(np.load(RUNS / "v4" / "itemcache_matnwm500" / f"{ds}.npz"))
    rec = json.load(open(RUNS / "v4" / "items_matnwm500" / f"{ds}.json"))
    assert str(z["items_sha256"]) == rec["items_sha256"]
    assert [[n, t] for n, t in zip(z["names"].tolist(), z["t"].tolist())] == rec["items"]
    return z


def evaluate(ds, z, residual, prior):
    """{planner: (N, 5) array of legacy ATE, legacy RPE, ATE m, FDE m, heading deg}"""
    calib = load_calib(ds); ix = Index(ds); v_fit = ix.train_fit_speed()
    sp = speed_estimate(z["speed_est"], calib, "vo_speed_v3" if "vo_speed_v3" in calib else "vo_speed")
    go = lambda cfg: run_cfg(ds, z, calib, residual, prior, cfg, sp, v_fit)
    r = {}
    for name, cfg in (("S-32", f"simple:{K}"), ("PRIOR", "prior_top")):
        xy, yw, _ = go(cfg); r[name] = metrics(ds, ix, z, xy, yw)

    def proposals(prior_, _res, ctx):
        xy = _ranked_paths(prior_, ctx, K)
        return xy.cpu().numpy(), path_yaw_end(xy).cpu().numpy()
    rec = go(proposals)[2]
    P = np.concatenate([a for a, _ in rec]); Y = np.concatenate([b for _, b in rec]); N = len(P); n = np.arange(N)
    assert P.shape == (N, K, 8, 2)
    per = []
    for s in RAND_SEEDS:
        j = np.random.default_rng(s).integers(0, K, N); per.append(metrics(ds, ix, z, P[n, j], Y[n, j]))
    r["RAND-32"] = np.mean(per, 0)
    gt = np.stack([ix.local_path(int(i), int(t), 8)[0] for i, t in zip(z["traj"], z["t"])])
    j = np.sqrt(((P - gt[:, None]) ** 2).sum(-1).mean(-1)).argmin(1)
    r["ORACLE-32"] = metrics(ds, ix, z, P[n, j], Y[n, j])
    r["LINE"] = metrics(ds, ix, z, np.repeat(straight(8, v_fit)[None], N, 0), np.zeros(N))
    assert (r["ORACLE-32"][:, 2] <= r["S-32"][:, 2] + 1e-4).all(), "S-32 is not one of the 32 proposals"
    return r


def contrast(a, b, traj):
    d = a - b; lo, hi = ci(boot_draws(d, traj))
    return [float(d.mean()), lo, hi, "better" if hi < 0 else ("worse" if lo > 0 else "no detectable difference")]


def main(which):
    out = OUT[which]
    assert not (out / "test.json").exists(), f"{out}/test.json exists: this evaluation is run once"
    residual, prior = models()
    summ, per = {}, {}
    for ds in DS[which]:
        z = globals()[f"items_{which}"](ds); r = evaluate(ds, z, residual, prior); tr = np.asarray(z["traj"])
        summ[ds] = {k: {"ate": float(v[:, 0].mean()), "ate_m": float(v[:, 2].mean())} for k, v in r.items()}
        per[ds] = {"n": len(tr), "n_traj": int(len(np.unique(tr))), "traj": tr.tolist(), "t": np.asarray(z["t"]).tolist(),
                   "legacy_ate": {k: v[:, 0].tolist() for k, v in r.items()}, "ate_m": {k: v[:, 2].tolist() for k, v in r.items()},
                   "head_deg_mean": {k: float(v[:, 4].mean()) for k, v in r.items()},
                   "contrasts_legacy": {f"{a} - {b}": contrast(r[a][:, 0], r[b][:, 0], tr) for a, b in CONTRASTS}}
        if which == "matnwm500":
            full = np.array(json.load(open(RUNS / "v18" / "swap.json"))[ds]["per_item_legacy_ate"]["W3"])
            per[ds]["contrasts_legacy"]["S-32 - LATTICE+W3 (v18)"] = contrast(r["S-32"][:, 0], full, tr)
        print(f"[{which}] {ds}: " + "  ".join(f"{k} {summ[ds][k]['ate']:.3f}" for k in PLANNERS), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "prereg": "proposal/s32_test_e1.md"}
    json.dump({"meta": meta, "datasets": per}, open(out / "per_item.json", "w"))
    json.dump(summ, open(out / "test.json", "w"), indent=1)
    report(which)


def report(which):
    out = OUT[which]; per = json.load(open(out / "per_item.json"))["datasets"]
    title = ("500-item seed-0 draw (MatNWM protocol): TEST" if which == "matnwm500" else
             "NWM's predefined 100-item sets: DEV (speed-biased, used during development)")
    L = [f"# S-32 with W3: {title}\n", f"Generated by `python -m trnwm.eval_s32 {which}`. Pre-registration: `proposal/s32_test_e1.md`. "
         "One training seed. S-32, PRIOR, ORACLE-32 and LINE are deterministic; RAND-32 is the mean of 3 seeds.\n",
         "ATE in MatNWM units (NWM units in parentheses where they differ).\n",
         "| Dataset | items (trajectories) | " + " | ".join(PLANNERS) + " |", "|---|---|" + "---|" * len(PLANNERS)]
    for ds, p in per.items():
        f = METRIC_WAYPOINT_SPACING[ds] / MAT_SP[ds]; m = {k: float(np.mean(p["legacy_ate"][k])) for k in PLANNERS}
        L.append(f"| {ds} | {p['n']} ({p['n_traj']}) | " + " | ".join(f"{m[k] * f:.3f}" + (f" ({m[k]:.3f})" if abs(f - 1) > 1e-9 else "") for k in PLANNERS) + " |")
    L += ["", "Paired differences, MatNWM units, [95% trajectory-cluster bootstrap CI]; negative = S-32 better.\n"]
    ks = list(next(iter(per.values()))["contrasts_legacy"])
    L += ["| Dataset | " + " | ".join(ks) + " |", "|---|" + "---|" * len(ks)]
    for ds, p in per.items():
        f = METRIC_WAYPOINT_SPACING[ds] / MAT_SP[ds]
        L.append(f"| {ds} | " + " | ".join("{:+.3f} [{:+.3f}, {:+.3f}] {}".format(*[x * f for x in p["contrasts_legacy"][k][:3]], p["contrasts_legacy"][k][3]) for k in ks) + " |")
    (out / "RESULTS.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


def check():
    """Dev data only: v19's dev cache against runs/v19/dev.json; the nwm100 loader against the stored v3 prior and line."""
    residual, prior = models(); ref = json.load(open(RUNS / "v19" / "dev.json")); v3 = json.load(open(RUNS / "v3" / "eval_speedprior.json"))["results"]
    ok = True
    for ds in DS["nwm100"]:
        r = evaluate(ds, dict(np.load(RUNS / "v19" / "itemcache_dev" / f"{ds}.npz")), residual, prior)
        for k in ("S-32", "PRIOR"):
            a, b = r[k][:, 0].mean(), np.mean(ref[ds][k]); ok &= abs(a - b) <= 0.005; print(f"[check] v19 dev {ds} {k}: {a:.4f} stored {b:.4f}", flush=True)
        z = items_nwm100(ds); calib = load_calib(ds); ix = Index(ds); vf = ix.train_fit_speed()
        st = v3[ds]["diag"] if "diag" in v3[ds] else v3[ds]; assert [[int(i), int(t)] for i, t in zip(z["traj"], z["t"])] == st["items"]
        xy, yw, _ = run_cfg(ds, z, calib, residual, prior, "prior_top", speed_estimate(z["speed_est"], calib, "vo_speed_v3"), vf)
        ln = metrics(ds, ix, z, np.repeat(straight(8, vf)[None], len(xy), 0), np.zeros(len(xy)))
        for k, m, sk in (("PRIOR", metrics(ds, ix, z, xy, yw), "prior_only"), ("LINE", ln, "straight_train_fit")):
            b = np.array(st["per_item"][sk])[:, 0]; e = np.abs(m[:, 0] - b).max(); ok &= bool(e <= 0.02)
            print(f"[check] nwm100 {ds} {k}: {m[:, 0].mean():.4f} stored {b.mean():.4f}, max per-item difference {e:.1e}", flush=True)
    print("[check]", "OK" if ok else "MISMATCH")


if __name__ == "__main__":
    check() if sys.argv[1] == "check" else main(sys.argv[1])
