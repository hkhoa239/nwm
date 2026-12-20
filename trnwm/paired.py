"""Paired per-item comparison of two eval_offline runs on the same test items (bootstrap over items).

Captures item-sampling noise only, not training-seed noise (that needs several seeds: Step 2).

python -m trnwm.paired runs/v2/paired_v1_strict.json runs/v2/paired_v2_strict.json --out runs/v2/paired_v1_v2.json
"""
import argparse
import json

import numpy as np

METHODS = ["TRNWM_full_b", "TRNWM_full_b_no_speed_prior", "prior_only", "TRNWM_prior_proposals_b0", "G0_geometry_only", "oracle"]


def boot_ci(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def compare(a, b, methods=METHODS, metric=0):
    """metric index into per_item rows: 0 = legacy ATE, 1 = RPE, 2 = metric ATE (m). Positive diff = b worse."""
    out = {}
    for ds in a["results"]:
        if ds not in b["results"]:
            continue
        da, db = a["results"][ds]["diag"], b["results"][ds]["diag"]
        assert da["items"] == db["items"], f"{ds}: item lists differ"
        out[ds] = {}
        for k in methods:
            if k not in da["per_item"] or k not in db["per_item"]:
                continue
            x = np.array(da["per_item"][k])[:, metric]; y = np.array(db["per_item"][k])[:, metric]
            d = y - x
            lo, hi = boot_ci(d)
            out[ds][k] = {"a": float(x.mean()), "b": float(y.mean()), "diff": float(d.mean()), "ci95": [lo, hi],
                          "b_better": int((d < -1e-6).sum()), "b_worse": int((d > 1e-6).sum()), "n": int(len(d))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--out")
    ap.add_argument("--within", action="store_true", help="also compare methods within run b (full vs prior_only)")
    args = ap.parse_args()
    a, b = json.load(open(args.a)), json.load(open(args.b))
    res = {"legacy_ate": compare(a, b, metric=0), "metric_ate_m": compare(a, b, metric=2)}
    # within-run: does the full planner beat its own prior? (paired over items)
    within = {}
    for tag, run in (("a", a), ("b", b)):
        within[tag] = {}
        for ds, r in run["results"].items():
            pi = r["diag"]["per_item"]
            if "TRNWM_full_b" in pi and "prior_only" in pi:
                d = np.array(pi["TRNWM_full_b"])[:, 0] - np.array(pi["prior_only"])[:, 0]
                within[tag][ds] = {"full_minus_prior_only": float(d.mean()), "ci95": list(boot_ci(d))}
    res["within_full_vs_prior_only_legacy_ate"] = within
    print("legacy ATE (step units): run b minus run a, paired over items, 95% bootstrap CI")
    for ds, r in res["legacy_ate"].items():
        for k, v in r.items():
            sig = "" if v["ci95"][0] < 0 < v["ci95"][1] else ("  <- b worse" if v["diff"] > 0 else "  <- b better")
            print(f"  {ds:7s} {k:28s} a {v['a']:.2f}  b {v['b']:.2f}  diff {v['diff']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]  "
                  f"b better on {v['b_better']}/{v['n']}{sig}")
    print("full planner minus prior-only (legacy ATE), within each run:")
    for tag, r in within.items():
        print("  run " + tag + ": " + "; ".join(f"{ds} {v['full_minus_prior_only']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]" for ds, v in r.items()))
    if args.out:
        json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
