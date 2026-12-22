"""v19 (pre-registered in proposal/simple_planner_v19.md): simple planner vs FULL (v3 argmax + W3) vs PRIOR.

python -m trnwm.eval_simple devcache   # Expert-1 / speed item cache for the v16 dev items
python -m trnwm.eval_simple dev        # choose K (first 150 items), non-inferiority (last 150)
python -m trnwm.eval_simple test       # only if accepted on dev: one run on the seed-0 MatNWM 500 draw
python -m trnwm.eval_simple report
"""
import hashlib
import json
import sys

import numpy as np

from .config import METRIC_WAYPOINT_SPACING, RUNS
from .eval_items import Index, metrics, run_cfg
from .eval_offline import load_models
from .prepare import load_calib
from .speed_table import speed_estimate

OUT = RUNS / "v19"
DEV_DS = ("recon", "scand", "sacson", "tartan")
TEST_DS = ("recon", "scand", "sacson", "tartan", "go_stanford")
KS = (8, 16, 32, 64)
SEEDS = (0, 1, 2)
MARGIN, PER_DS = 0.03, 0.05
MAT_SP = {"recon": 0.25, "sacson": 0.255, "scand": 0.36}


def boot_draws(d, groups, n=5000, seed=0):
    d = np.asarray(d, float); g = np.unique(groups, return_inverse=True)[1]; G = g.max() + 1
    sums = np.bincount(g, weights=d, minlength=G); cnts = np.bincount(g, minlength=G)
    pick = np.random.default_rng(seed).integers(0, G, (n, G))
    return sums[pick].sum(1) / np.maximum(cnts[pick].sum(1), 1)


def ci(x):
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def models():
    tb = json.load(open(RUNS / "v3" / "tune_speedprior.json"))
    _, prior = load_models(None, tb["prior"], "cuda")
    w3, _ = load_models(str(RUNS / "v17" / "W3" / "residual.pt"), None, "cuda")
    return tb["selected"]["cfg"], prior, w3


def run(ds, z, cfg_name, cfg, prior, w3, seeds):
    calib = load_calib(ds); ix = Index(ds); v_fit = ix.train_fit_speed()
    key = "vo_speed_v3" if "vo_speed_v3" in calib else "vo_speed"
    sp = speed_estimate(z["speed_est"], calib, key)
    per = []
    for sd in seeds:
        xy, yw, _ = run_cfg(ds, z, calib, w3, prior, cfg, sp, v_fit, seed=sd)
        per.append(metrics(ds, ix, z, xy, yw)[:, 0])
    print(f"[v19] {ds} {cfg_name}: legacy ATE {np.mean(per, 0).mean():.3f}", flush=True)
    return np.mean(per, 0)


def devcache():
    from .itemcache import build
    (OUT / "dev_items").mkdir(parents=True, exist_ok=True)
    for ds in DEV_DS:
        rec = json.load(open(RUNS / "v16" / "dev_items" / f"{ds}.json"))
        items = [(n, t) for _, n, t in rec["items"]]
        sha = hashlib.sha256(json.dumps(items).encode()).hexdigest()
        json.dump({"items": items, "items_sha256": sha, "source": "runs/v16/dev_items"}, open(OUT / "dev_items" / f"{ds}.json", "w"))
        build(ds, items_dir=OUT / "dev_items", out_dir=OUT / "itemcache_dev")


def dev():
    cfg, prior, w3 = models()
    res = {}
    for ds in DEV_DS:
        z = dict(np.load(OUT / "itemcache_dev" / f"{ds}.npz"))
        r = {"traj": z["traj"].tolist(), "FULL": run(ds, z, "FULL", cfg, prior, w3, SEEDS).tolist(),
             "PRIOR": run(ds, z, "PRIOR", "prior_top", prior, w3, (0,)).tolist()}
        for K in KS:
            r[f"S-{K}"] = run(ds, z, f"S-{K}", f"simple:{K}", prior, w3, (0,)).tolist()
        res[ds] = r
        json.dump(res, open(OUT / "dev.json", "w"))
    decide(res)


def decide(res):
    sel = {K: float(np.mean([np.mean(res[ds][f"S-{K}"][:150]) for ds in DEV_DS])) for K in KS}
    Kstar = min(sel, key=sel.get)
    pts, draws, per = [], [], {}
    for ds in DEV_DS:
        d = np.array(res[ds][f"S-{Kstar}"][150:]) - np.array(res[ds]["FULL"][150:])
        dr = boot_draws(d, np.array(res[ds]["traj"][150:]))
        per[ds] = (float(d.mean()), *ci(dr)); pts.append(d.mean()); draws.append(dr)
    pooled = (float(np.mean(pts)), *ci(np.mean(draws, 0)))
    ok = pooled[2] < MARGIN and all(v[1] <= PER_DS for v in per.values())
    dec = {"K_selection_first150": sel, "K_star": Kstar, "noninf_last150": per, "pooled": pooled, "accepted": bool(ok)}
    json.dump(dec, open(OUT / "dev_decision.json", "w"), indent=1)
    print(json.dumps(dec, indent=1), flush=True)
    return dec


def test():
    dec = json.load(open(OUT / "dev_decision.json"))
    assert dec["accepted"], "simple planner was not accepted on dev: no test run (pre-registered)"
    K = dec["K_star"]
    cfg, prior, w3 = models()
    v18 = json.load(open(RUNS / "v18" / "swap.json"))
    out = {}
    for ds in TEST_DS:
        z = dict(np.load(RUNS / "v4" / "itemcache_matnwm500" / f"{ds}.npz"))
        s = run(ds, z, f"S-{K}", f"simple:{K}", prior, w3, (0,))
        full = np.array(v18[ds]["per_item_legacy_ate"]["W3"])
        d = s - full
        lo, hi = ci(boot_draws(d, z["traj"]))
        out[ds] = {"K": K, "simple": float(s.mean()), "full_v18": float(full.mean()), "old_table1": float(np.mean(v18[ds]["per_item_legacy_ate"]["old"])),
                   "diff": [float(d.mean()), lo, hi], "verdict": "better" if hi < 0 else ("worse" if lo > 0 else "no detectable difference"),
                   "per_item": s.tolist()}
        json.dump(out, open(OUT / "test.json", "w"), indent=1)
    report()


def report():
    dec = json.load(open(OUT / "dev_decision.json")); res = json.load(open(OUT / "dev.json"))
    L = ["# v19: simple planner (prior proposes K paths, world model picks the best)\n",
         "Generated by `python -m trnwm.eval_simple report`. Pre-registration: `proposal/simple_planner_v19.md`. World model: v17 W3. "
         "Legacy ATE (NWM step units). [ ] = 95% trajectory-cluster bootstrap CI.\n",
         "## Dev (300 held-out-trajectory items per dataset; the prior saw these trajectories in training)\n",
         "| Planner | " + " | ".join(DEV_DS) + " |", "|---|" + "---|" * len(DEV_DS)]
    for k in ["PRIOR", "FULL"] + [f"S-{K}" for K in KS]:
        L.append(f"| {k} | " + " | ".join(f"{np.mean(res[ds][k]):.3f}" for ds in DEV_DS) + " |")
    L += ["", f"K chosen on the first 150 items: **K = {dec['K_star']}** (pooled {', '.join(f'K={k}: {v:.3f}' for k, v in dec['K_selection_first150'].items())}).", "",
          f"Non-inferiority on the last 150 items (S-{dec['K_star']} − FULL; margin +{MARGIN} pooled, +{PER_DS} per dataset):", ""]
    L += [f"- {ds}: {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for ds, v in dec["noninf_last150"].items()]
    p = dec["pooled"]
    L += [f"- pooled: {p[0]:+.3f} [{p[1]:+.3f}, {p[2]:+.3f}] → **{'ACCEPTED' if dec['accepted'] else 'REJECTED'}**", ""]
    if (OUT / "test.json").exists():
        t = json.load(open(OUT / "test.json"))
        L += ["## Test (seed-0 MatNWM-protocol draw, 500 items per dataset; run once)\n",
              "| Dataset | Table 1 (v3 + old WM) | FULL (v3 + W3, v18) | **Simple** | Simple − FULL | verdict | Simple in MatNWM units |", "|---|---|---|---|---|---|---|"]
        for ds, r in t.items():
            mu = f"{r['simple'] * METRIC_WAYPOINT_SPACING[ds] / MAT_SP[ds]:.2f}" if ds in MAT_SP else "—"
            d = r["diff"]
            L.append(f"| {ds} | {r['old_table1']:.3f} | {r['full_v18']:.3f} | **{r['simple']:.3f}** | {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}] | {r['verdict']} | {mu} |")
    (OUT / "V19_RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"devcache": devcache, "dev": dev, "test": test, "report": report}[sys.argv[1]]()
