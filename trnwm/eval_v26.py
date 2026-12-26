"""v26 stage 2 (proposal/speed_v26.md): path prior on SpeedNet2 speeds against the v24 prior, Bayes rule. DEV data only.
python -m trnwm.eval_v26 {dev|nwm100} DATASET SEEDS...   then   python -m trnwm.eval_v26 report {dev|nwm100}"""
import json
import sys

import numpy as np

from .config import METRIC_WAYPOINT_SPACING, RUNS
from .eval_items import Index, metrics, run_cfg
from .eval_offline import load_models
from .eval_s32 import MAT_SP, W3, items_nwm100
from .eval_v24 import DS, speeds, true_speed
from .eval_v25 import contrast
from .prepare import load_calib
from .speednet2 import items_speed2

OUT = RUNS / "v26"


def one(st, ds, seeds):
    ix = Index(ds); z = items_nwm100(ds) if st == "nwm100" else dict(np.load(RUNS / "v19" / "itemcache_dev" / f"{ds}.npz")); z["names"] = [str(ix.idx["names"][int(i)]) for i in z["traj"]]
    f = 1.0 if st == "nwm100" else METRIC_WAYPOINT_SPACING[ds] / MAT_SP[ds]; g = true_speed(ix, z); u = METRIC_WAYPOINT_SPACING[ds]; o = {"traj": z["traj"], "true_speed": g / u}
    for arm, sp, pat in (("old", speeds(ds, z, "NEW"), RUNS / "v24" / "prior_new_s{}"), ("new", items_speed2(ds, z), OUT / "prior_s{}")):
        o[f"speed_{arm}"] = sp[0] / u
        for s in seeds:
            w3, pr = load_models(str(W3), str(pat).format(s) + "/prior.pt", "cuda"); assert w3 is not None and pr is not None
            for c in ("bayes", "simple:32"):
                xy, yw, _ = run_cfg(ds, z, load_calib(ds), w3, pr, c, sp, ix.train_fit_speed()); o[f"{arm}|{c}|{s}"] = metrics(ds, ix, z, xy, yw)[:, 0] * f
    np.savez(OUT / f"eval_{st}_{ds}.npz", **o); print("done", st, ds, flush=True)


def report(st):
    Z = {d: np.load(OUT / f"eval_{st}_{d}.npz") for d in DS}; m = lambda d, a, c: np.mean([Z[d][k] for k in Z[d].files if k.startswith(f"{a}|{c}|")], 0); r = {}
    for c in ("bayes", "simple:32"):
        for a in ("old", "new"): r[f"{a} {c}"] = {d: float(m(d, a, c).mean()) for d in DS}
        r[f"new-old {c}"] = contrast({d: (m(d, "new", c) - m(d, "old", c), Z[d]["traj"]) for d in DS})
    for a in ("old", "new"): r[f"speed {a}"] = {d: {"pred": float(Z[d][f"speed_{a}"].mean()), "true": float(Z[d]["true_speed"].mean()), "mae": float(np.abs(Z[d][f"speed_{a}"] - Z[d]["true_speed"]).mean())} for d in DS}
    json.dump(r, open(OUT / f"report_{st}.json", "w"), indent=1)
    for k, v in r.items(): print(st, k, {a: ([round(x, 3) for x in b] if isinstance(b, list) else {p: round(q, 3) for p, q in b.items()} if isinstance(b, dict) else round(b, 3)) for a, b in v.items()})


if __name__ == "__main__":
    report(sys.argv[2]) if sys.argv[1] == "report" else one(sys.argv[1], sys.argv[2], [int(s) for s in sys.argv[3:]])
