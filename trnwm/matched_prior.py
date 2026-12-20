"""Like-for-like check (EXPLORATORY, development set): our planner given the SAME per-dataset speed prior that the
NWM/OpenNWM planners use (NWM's hand-set CEM mean and spread, external/nwm/config/data_hyperparams_plan.yaml,
identical in OpenNWM/nwm/conf/plan_config.yaml), instead of the speed fitted on our training data.

python -m trnwm.matched_prior
"""
import json

import numpy as np

from .config import EVAL_DATASETS, METRIC_WAYPOINT_SPACING as SP, NWM_ACTION_MAX as HI, NWM_ACTION_MIN as LO, NWM_CEM_MU, RUNS
from .eval_offline import evaluate, load_models

VAR = {"recon": 0.02, "scand": 0.04, "sacson": 0.03, "tartan": 0.07}     # CEM var_scale (used as std) for forward


def cem_speed(ds):
    v = ((NWM_CEM_MU[ds][0] + 1) / 2 * (HI[0] - LO[0]) + LO[0]) * SP[ds]
    return max(v, 0.0), VAR[ds] * (HI[0] - LO[0]) / 2 * SP[ds]


def main():
    out = {}
    for tag in ("speedprior", "v2prior"):
        t = json.load(open(RUNS / "v3" / f"tune_{tag}.json"))
        cfg = dict(t["selected"]["cfg"]); cfg.setdefault("len_w", 0.0)
        residual, prior = load_models(t["residual"], t["prior"], "cuda")
        cfgs = {"own_speed_prior": cfg, "own_with_len_term": dict(cfg, len_w=1.0)}
        for ds in EVAL_DATASETS:
            v, sd = cem_speed(ds)
            s_c, _ = evaluate(ds, residual, prior, cfgs, speed=True, speed_const=(v, sd))
            out.setdefault(tag, {})[ds] = {"cem_speed": v, "cem_sd": sd, "summary": s_c}
            print(f"[{tag}] {ds}: NWM hand-set speed {v:.3f}±{sd:.3f} m/step -> ATE/RPE " + " | ".join(
                f"{k} {m['ate']:.2f}/{m['rpe']:.2f}" for k, m in s_c.items() if k in cfgs or k in ("cem_prior_mean", "prior_only")), flush=True)
    json.dump(out, open(RUNS / "v3" / "matched_prior.json", "w"), indent=1)


if __name__ == "__main__":
    main()
