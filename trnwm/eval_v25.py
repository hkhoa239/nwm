"""v25 (proposal/prior_v25.md), DEV data only.  confirm: averaging against argmax on the v20 and v22 dev items.
prior: attention prior against the old one on the v19 dev items.     python -m trnwm.eval_v25 {confirm|prior}"""
import json
import sys

import numpy as np

from .config import METRIC_WAYPOINT_SPACING, RUNS
from .eval_items import Index, metrics, run_cfg
from .eval_offline import load_models
from .eval_s32 import MAT_SP, W3
from .eval_simple import boot_draws, ci
from .eval_v24 import DS, speeds
from .prepare import load_calib

OUT = RUNS / "v25"; MEAN = "mean:32:40"; ARG = "simple:32"


def score(cache, prior, cfgs, ds):
    z = dict(np.load(RUNS / cache / "itemcache_dev" / f"{ds}.npz")); ix = Index(ds); sp = speeds(ds, z, "NEW"); f = METRIC_WAYPOINT_SPACING[ds] / MAT_SP[ds]
    w3, pr = load_models(str(W3), str(prior), "cuda"); assert w3 is not None and pr is not None, prior
    out = {}
    for c in cfgs:
        xy, yw, _ = run_cfg(ds, z, load_calib(ds), w3, pr, c, sp, ix.train_fit_speed()); out[c] = metrics(ds, ix, z, xy, yw)[:, 0] * f
    return out, z["traj"]


def contrast(D):
    """D {ds: (difference per item, trajectory)} -> per dataset and pooled mean with 95% CI"""
    b = {d: boot_draws(x, t) for d, (x, t) in D.items()}; r = {d: [float(x.mean()), *map(float, ci(b[d]))] for d, (x, t) in D.items()}
    r["pooled"] = [float(np.mean([v[0] for v in r.values()])), *map(float, ci(np.mean(list(b.values()), 0)))]
    return r


def confirm():
    res = {}
    for cache in ("v20", "v22"):
        D, m = {}, {}
        for ds in DS:
            r, t = score(cache, RUNS / "v24" / "prior_new_s0" / "prior.pt", (ARG, MEAN), ds); D[ds] = (r[MEAN] - r[ARG], t); m[ds] = {k: float(v.mean()) for k, v in r.items()}
        res[cache] = {"ate": m, "mean_minus_argmax": contrast(D)}; print(cache, json.dumps(res[cache]), flush=True)
    res["confirmed"] = all(res[c]["mean_minus_argmax"]["pooled"][2] < 0 and all(res[c]["mean_minus_argmax"][d][1] <= 0 for d in DS) for c in ("v20", "v22"))
    print("confirmed", res["confirmed"]); json.dump(res, open(OUT / "confirm.json", "w"), indent=1)


def prior():
    P = {}
    for ds in DS:
        for arm in ("attn", "conv"):
            rs = [score("v19", OUT / f"prior_{arm}_s{s}" / "prior.pt", (MEAN, ARG, "prior_top"), ds) for s in (0, 1, 2)]; t = rs[0][1]
            for c in (MEAN, ARG, "prior_top"): P[(ds, arm, c)] = (np.mean([r[0][c] for r in rs], 0), t, [float(r[0][c].mean()) for r in rs])
        print(ds, {f"{a} {c}": [round(x, 3) for x in P[(ds, a, c)][2]] for a in ("attn", "conv") for c in (MEAN, ARG, "prior_top")}, flush=True)
    R = {c: contrast({ds: (P[(ds, "attn", c)][0] - P[(ds, "conv", c)][0], P[(ds, "attn", c)][1]) for ds in DS}) for c in (MEAN, ARG, "prior_top")}
    q = R[MEAN]; R["accepted"] = q["pooled"][2] < 0 and all(q[d][1] <= 0 for d in DS); R["seeds"] = {" ".join(k): v[2] for k, v in P.items()}
    print(json.dumps(R, indent=1)); json.dump(R, open(OUT / "prior.json", "w"), indent=1)


if __name__ == "__main__":
    {"confirm": confirm, "prior": prior}[sys.argv[1]]()
