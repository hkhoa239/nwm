"""v22 (pre-registered in proposal/p2_v22.md): P2 distance-bounded planning, fresh dev items.
python -m trnwm.eval_p2 items|cache|dev|test|report"""
import hashlib
import json
import sys

import numpy as np

from .config import DATA, METRIC_WAYPOINT_SPACING, RUNS
from .eval_simple import MAT_SP, boot_draws, ci, models, run
from .prepare import load_index

OUT = RUNS / "v22"
DS = ("recon", "scand", "sacson", "tartan")
TEST_DS = ("recon", "scand", "sacson", "tartan", "go_stanford")
P2 = {"P2a-4": "p2a:4", "P2a-8": "p2a:8", "P2a-16": "p2a:16", "P2b-2": "p2b:2", "P2b-4": "p2b:4", "P2b-8": "p2b:8"}
MARGIN, PER_DS = 0.03, 0.05


def items():
    (OUT / "dev_items").mkdir(parents=True, exist_ok=True)
    split = json.load(open(RUNS / "v16" / "dev_split.json"))
    for ds in DS:
        idx = load_index(ds); off = idx["offsets"]; name2i = {str(n): i for i, n in enumerate(idx["names"])}
        used = {}
        for i, _, t in json.load(open(RUNS / "v16" / "dev_items" / f"{ds}.json"))["items"]:
            used.setdefault(int(i), []).append(int(t))
        for n, t in json.load(open(RUNS / "v20" / "dev_items" / f"{ds}.json"))["items"]:
            used.setdefault(name2i[str(n)], []).append(int(t))
        win = [(int(i), t) for i in split[ds] for t in range(3, int(off[i + 1] - off[i]) - 11)
               if all(abs(t - u) > 11 for u in used.get(int(i), []))]
        out = []
        for k in np.random.default_rng(2).permutation(len(win)):
            i, t = win[k]; n = str(idx["names"][i])
            if all((DATA / ds / n / f"{t + d}.jpg").exists() for d in range(-3, 12)):
                out.append((n, int(t)))
                if len(out) == 300:
                    break
        sha = hashlib.sha256(json.dumps(out).encode()).hexdigest()
        json.dump({"items": out, "items_sha256": sha, "rule": "proposal/p2_v22.md"}, open(OUT / "dev_items" / f"{ds}.json", "w"))
        print(f"[v22] {ds}: {len(win)} eligible windows, {len(out)} items, sha {sha[:12]}", flush=True)


def cache():
    from .itemcache import build
    for ds in DS:
        build(ds, items_dir=OUT / "dev_items", out_dir=OUT / "itemcache_dev")


def dev():
    cfg, prior, w3 = models()
    res = {}
    for ds in DS:
        z = dict(np.load(OUT / "itemcache_dev" / f"{ds}.npz"))
        r = {"traj": z["traj"].tolist(), "FULL": run(ds, z, "FULL", cfg, prior, w3, (0, 1, 2)).tolist(),
             "PRIOR": run(ds, z, "PRIOR", "prior_top", prior, w3, (0,)).tolist(),
             "S-32": run(ds, z, "S-32", "simple:32", prior, w3, (0,)).tolist()}
        for nm, c in P2.items():
            r[nm] = run(ds, z, nm, c, prior, w3, (0,)).tolist()
        res[ds] = r
        json.dump(res, open(OUT / "dev.json", "w"))
    decide(res)


def half(res, ds, which):
    """Amendment 1 (proposal/p2_v22.md): first / second half of each dataset's items (second half gets the odd item)."""
    n = len(res[ds]["traj"])
    return slice(0, n // 2) if which == "first" else slice(n // 2, n)


def contrast(res, a, b, which):
    per, pts, draws = {}, [], []
    for ds in DS:
        sl = half(res, ds, which)
        d = (np.array(res[ds][a]) - np.array(res[ds][b]))[sl]
        dr = boot_draws(d, np.array(res[ds]["traj"])[sl])
        per[ds] = (float(d.mean()), *ci(dr)); pts.append(d.mean()); draws.append(dr)
    return per, (float(np.mean(pts)), *ci(np.mean(draws, 0)))


def decide(res):
    last = "last"
    sel = {nm: float(np.mean([np.mean(res[ds][nm][half(res, ds, "first")]) for ds in DS])) for nm in P2}
    best = min(sel, key=sel.get)
    per_s, pool_s = contrast(res, best, "S-32", last)
    per_f, pool_f = contrast(res, best, "FULL", last)
    helps = pool_s[2] < 0 and all(v[0] <= PER_DS for v in per_s.values())
    noninf = pool_f[2] < MARGIN and all(v[0] <= PER_DS for v in per_f.values())
    dec = {"selection_first_half": sel, "P2_star": best, "cfg": P2[best], "vs_S32_second_half": {"per": per_s, "pooled": pool_s},
           "vs_FULL_second_half": {"per": per_f, "pooled": pool_f}, "helps": bool(helps), "noninferior": bool(noninf),
           "test_allowed": bool(helps and noninf)}
    json.dump(dec, open(OUT / "dev_decision.json", "w"), indent=1)
    print(json.dumps(dec, indent=1), flush=True)
    return dec


def test():
    dec = json.load(open(OUT / "dev_decision.json"))
    assert dec["test_allowed"], "P2 not accepted on dev: no test run (pre-registered)"
    cfg, prior, w3 = models()
    v18 = json.load(open(RUNS / "v18" / "swap.json"))
    out = {}
    for ds in TEST_DS:
        z = dict(np.load(RUNS / "v4" / "itemcache_matnwm500" / f"{ds}.npz"))
        s = run(ds, z, dec["P2_star"], dec["cfg"], prior, w3, (0,))
        full = np.array(v18[ds]["per_item_legacy_ate"]["W3"]); d = s - full
        lo, hi = ci(boot_draws(d, z["traj"]))
        out[ds] = {"p2": float(s.mean()), "full_v18": float(full.mean()), "old_table1": float(np.mean(v18[ds]["per_item_legacy_ate"]["old"])),
                   "diff": [float(d.mean()), lo, hi], "verdict": "better" if hi < 0 else ("worse" if lo > 0 else "no detectable difference"),
                   "per_item": s.tolist()}
        json.dump(out, open(OUT / "test.json", "w"), indent=1)
    report()


def report():
    res = json.load(open(OUT / "dev.json")); dec = json.load(open(OUT / "dev_decision.json"))
    names = ["PRIOR", "FULL", "S-32"] + list(P2)
    f = lambda v: f"{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]"
    L = ["# v22: P2 distance-bounded planning\n",
         "Generated by `python -m trnwm.eval_p2 report`. Pre-registration: `proposal/p2_v22.md`. World model W3; legacy ATE (NWM step units); "
         "[ ] = 95% trajectory-cluster bootstrap CI. Fresh dev items (seed 2); the path prior saw these trajectories in training.\n",
         "## Dev, all 300 items (exploratory overview)\n", "| Planner | " + " | ".join(DS) + " | pooled |", "|---|" + "---|" * (len(DS) + 1)]
    for v in names:
        m = [np.mean(res[ds][v]) for ds in DS]
        L.append(f"| {v} | " + " | ".join(f"{x:.3f}" for x in m) + f" | {np.mean(m):.3f} |")
    L += ["", f"Selection on the first half of each dataset: " + ", ".join(f"{k} {v:.3f}" for k, v in dec["selection_first_half"].items())
          + f" → **{dec['P2_star']}**", "", "Decision contrasts on the second half:", ""]
    for key, lab in (("vs_S32_second_half", f"{dec['P2_star']} − S-32 (primary)"), ("vs_FULL_second_half", f"{dec['P2_star']} − FULL (non-inferiority, margin +{MARGIN})")):
        c = dec[key]
        L.append(f"- **{lab}:** " + "; ".join(f"{ds} {f(v)}" for ds, v in c["per"].items()) + f"; pooled {f(c['pooled'])}")
    L += ["", f"P2 helps: **{'YES' if dec['helps'] else 'NO'}**. Non-inferior to FULL: **{'YES' if dec['noninferior'] else 'NO'}**. "
          f"Test run: **{'allowed' if dec['test_allowed'] else 'not run (pre-registered)'}**.", ""]
    if (OUT / "test.json").exists():
        t = json.load(open(OUT / "test.json"))
        L += ["## Test (seed-0 MatNWM-protocol draw, 500 items per dataset; run once)\n",
              "| Dataset | Table 1 (v3 + old WM) | FULL (v3 + W3, v18) | **P2** | P2 − FULL | verdict | P2 in MatNWM units |", "|---|---|---|---|---|---|---|"]
        for ds, r in t.items():
            mu = f"{r['p2'] * METRIC_WAYPOINT_SPACING[ds] / MAT_SP[ds]:.2f}" if ds in MAT_SP else "—"
            L.append(f"| {ds} | {r['old_table1']:.3f} | {r['full_v18']:.3f} | **{r['p2']:.3f}** | {f(r['diff'])} | {r['verdict']} | {mu} |")
    (OUT / "V22_RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    {"items": items, "cache": cache, "dev": dev, "test": test, "report": report}[sys.argv[1]]()
