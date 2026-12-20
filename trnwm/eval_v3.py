"""Evaluate a validation-selected v3 configuration on NWM's 100-item sets (DEVELOPMENT set: already seen in v1/v2),
with one-component ablations and paired comparisons against v1 and v2 on the same items.

python -m trnwm.eval_v3 runs/v3/tune_<tag>.json --out runs/v3/eval_<tag>.json
"""
import argparse
import json

import numpy as np

from .config import EVAL_DATASETS, RUNS
from .eval_offline import evaluate, load_models
from .paired import boot_ci

V2 = {"use_prior": True, "beta": 1.0, "use_expert2": True, "use_residual": True, "lam_2": 1.0, "tau": 0.1, "use_collision": True}
COLL_KEYS = ("use_collision", "ground", "z0", "band_slope")


def ablations(cfg):
    base = {k: v for k, v in cfg.items() if k not in COLL_KEYS}
    out = {"v3_selected": cfg,
           "v3_collision_global": dict(base, use_collision=True),
           "v3_collision_off": dict(base, use_collision=False),
           "v3_no_expert2": dict(cfg, use_expert2=False)}
    if cfg.get("gate_rel") is not None:
        out["v3_no_gate"] = {k: v for k, v in cfg.items() if k != "gate_rel"}
    if cfg.get("len_w", 0) > 0:
        out["v3_no_length_term"] = dict(cfg, len_w=0.0)
    if cfg.get("lam_2", 1.0) != 1.0:
        out["v3_lam2_1"] = dict(cfg, lam_2=1.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tune"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = json.load(open(a.tune))
    cfg, speed = t["selected"]["cfg"], t["selected"]["speed"]
    residual, prior = load_models(t["residual"], t["prior"], "cuda")
    c_sp = ablations(cfg)
    c_ns = {"v3_no_speed": {k: v for k, v in cfg.items() if k != "len_w"}, "v2_config": V2}
    results = {}
    for ds in EVAL_DATASETS:
        s1, d1 = evaluate(ds, residual, prior, c_sp if speed else dict(c_sp, **c_ns), speed=speed)
        if speed:
            s2, d2 = evaluate(ds, residual, prior, c_ns, speed=False)
            for k in c_ns:
                s1[k] = s2[k]; d1["per_item"][k] = d2["per_item"][k]
            assert d1["items"] == d2["items"]
        results[ds] = {"summary": s1, "diag": d1}
        print(f"\n== {ds} (n={d1['n_items']}) legacy ATE / RPE | metric ATE m")
        for k, m in s1.items():
            print(f"  {k:28s} {m['ate']:6.2f} {m['rpe']:6.2f} | {m['ate_m']:6.2f}", flush=True)
    paired = {}
    for tag, path in (("v1", RUNS / "v2" / "paired_v1_strict.json"), ("v2", RUNS / "v2" / "paired_v2_strict.json")):
        ref = json.load(open(path))["results"]
        paired[tag] = {}
        for ds in EVAL_DATASETS:
            dr = ref[ds]["diag"]; dn = results[ds]["diag"]
            assert dr["items"] == dn["items"], f"{ds}: item lists differ"
            x = np.array(dr["per_item"]["TRNWM_full_b"])[:, 0]; y = np.array(dn["per_item"]["v3_selected"])[:, 0]
            d = y - x; lo, hi = boot_ci(d)
            paired[tag][ds] = {"ref": float(x.mean()), "v3": float(y.mean()), "diff": float(d.mean()), "ci95": [lo, hi],
                               "v3_better": int((d < -1e-6).sum()), "n": int(len(d))}
            print(f"[paired vs {tag}] {ds}: {x.mean():.2f} -> {y.mean():.2f}  diff {d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]", flush=True)
    json.dump({"tune": a.tune, "selected": t["selected"], "cfgs": dict(c_sp, **c_ns), "results": results, "paired": paired},
              open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
