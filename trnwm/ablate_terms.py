"""Which planner term helps or hurts? Drop one term of  beta*log pi - J/tau (+ Expert 2)  at a time, same beta.

Paired over the 100 NWM test items, against the full planner of the same run. Read-only (no training).

python -m trnwm.ablate_terms --residual R --prior P --beta 1.0 --out runs/v2/ablate_v2.json
TRNWM_CACHE=.../cache_v1 python -m trnwm.ablate_terms --residual runs/residual/residual.pt --prior runs/prior/prior.pt --out runs/v2/ablate_v1.json
"""
import argparse
import json

import numpy as np

from .config import EVAL_DATASETS
from .eval_offline import evaluate, load_models
from .paired import boot_ci


def cfgs(beta):
    full = {"use_prior": True, "beta": beta, "use_expert2": True, "use_residual": True, "lam_2": 1.0}
    return {
        "full": full,
        "no_goal": dict(full, use_goal=False),
        "no_expert2": dict(full, use_expert2=False),
        "expert2_transport_only": dict(full, use_residual=False),
        "no_collision": dict(full, use_collision=False),
        "prior_and_expert2_only": dict(full, use_goal=False, use_collision=False),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--residual", required=True); ap.add_argument("--prior", required=True)
    ap.add_argument("--beta", type=float, default=1.0); ap.add_argument("--ds", nargs="+", default=EVAL_DATASETS)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    residual, prior = load_models(a.residual, a.prior, "cuda")
    out = {}
    for ds in a.ds:
        summ, diag = evaluate(ds, residual, prior, cfgs(a.beta))
        pi = diag["per_item"]
        base = np.array(pi["full"])[:, 0]
        out[ds] = {"summary": summ, "vs_full": {}}
        line = [f"{ds:7s} full {base.mean():.2f}"]
        for k in list(cfgs(a.beta))[1:] + ["prior_only"]:
            d = np.array(pi[k])[:, 0] - base
            lo, hi = boot_ci(d)
            out[ds]["vs_full"][k] = {"ate": float(np.array(pi[k])[:, 0].mean()), "diff": float(d.mean()), "ci95": [lo, hi]}
            sig = "*" if not (lo < 0 < hi) else ""
            line.append(f"{k} {d.mean():+.2f}{sig}")
        print(" | ".join(line), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
