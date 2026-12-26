"""Distance-cue ablation and results by turning and speed (proposal/ablation_cues_v31.md): python -m trnwm.ablate_v31 interim|final"""
import json
import sys

import numpy as np

from . import final_v30 as F30
from .config import METRIC_WAYPOINT_SPACING
from .fuse import bayes, length
from .paper_extra import boot
from .rae_split import DS3, GRID, MAT, OUT, UNIVERSAL, err, lik, pooled_lik, sized

CUES = ("current speed", "world-model score", "plan length", "goal network")
drop = lambda w, i: tuple(0 if j == i else x for j, x in enumerate(w)); only = lambda w, i: tuple(1 if j == i else 0 for j in range(4))


def load(files):
    zs = [np.load(f) for f in files]; return {k: zs[0][k] if zs[0][k].ndim == 0 else np.concatenate([z[k] for z in zs]) for k in zs[0].files}


def avg(z, ds, f): return np.mean([err(f(k), z["gt"]) for k in range(3)], 0) / MAT[ds]


def reselect(ds, i):
    z = load([OUT / f"dev_{ds}.npz"]); u = METRIC_WAYPOINT_SPACING[ds]; M = lik(ds); B = [bayes(z[f"mu{k}"], z[f"lg{k}"], z[f"s{k}"], 80) for k in range(3)]
    C = sorted({drop(g, i) for g in GRID if g[0] * (i != 0) + g[3] * (i != 3) > 0}); return C[int(np.argmin([avg(z, ds, lambda k: sized(z, k, w, M, u, B[k])).mean() for w in C]))]


def main(st):
    out = OUT / ("ablation.json" if st == "final" else "interim/ablation.json"); assert st == "interim" or not out.exists(), "final is run once"
    W = {d: tuple(json.load(open(OUT / "weights.json"))[d]["weights"]) for d in DS3} if st == "final" else F30.WEIGHTS; E, T, GR, RW = {}, {}, {}, {}
    for ds in DS3:
        z = load([OUT / f"test_{ds}.npz"] if st == "final" else [OUT / "interim" / f"step20000_{ds}{q}.npz" for q in ("", "_101", "_102")]); u = METRIC_WAYPOINT_SPACING[ds]; n = len(z["gt"]); T[ds] = z["traj"]
        B, B0 = ([bayes(z[f"mu{k}"], z[f"lg{k}"], z[f"s{k}"], b) for k in range(3)] for b in (80, 0)); e = E[ds] = {}
        for tag, w, M in (("", W[ds], lik(ds)), ("one configuration: ", UNIVERSAL, pooled_lik())):
            f = lambda w_, P=B: avg(z, ds, lambda k: sized(z, k, w_, M, u, P[k])); e[tag + "full"] = f(w)
            for i, c in enumerate(CUES): e[f"{tag}without {c}"] = f(drop(w, i))
            for i, c in enumerate(CUES): e[f"{tag}only {c}"] = f(only(w, i))
            e[tag + "no world model"] = f(drop(w, 1), B0)
        if st == "final":
            for i, c in enumerate(CUES): w_ = reselect(ds, i); RW[f"{ds} without {c}"] = w_; M = lik(ds); e[f"without {c}, reselected"] = avg(z, ds, lambda k: sized(z, k, w_, M, u, B[k]))
        tl = length(z["gt"]); e["no distance step"] = avg(z, ds, lambda k: B[k]); e["true length"] = avg(z, ds, lambda k: B[k] * (tl / np.maximum(length(B[k]), 1e-6))[:, None, None])
        def pick(k): top = np.argsort(-z[f"lg{k}"], 1)[:, :32]; return z[f"mu{k}"][np.arange(n), np.take_along_axis(top, np.take_along_axis(z[f"s{k}"], top, 1).argmax(1)[:, None], 1)[:, 0]]
        ln = np.zeros_like(z["gt"]); ln[..., 0] = np.arange(1, 9) * float(z["v_fit"]); e["best of 32"] = avg(z, ds, pick); e["straight line"] = avg(z, ds, lambda k: ln)
        end = z["gt"][:, -1]; a = np.degrees(np.abs(np.arctan2(end[:, 1], end[:, 0]))); a[np.linalg.norm(end, axis=-1) < u] = np.nan; v = tl / 8 / u
        GR[ds] = {"straight <5": a < 5, "gentle 5-20": (a >= 5) & (a <= 20), "sharp >20": a > 20, "slow <0.6": v < .6, "normal 0.6-1.2": (v >= .6) & (v <= 1.2), "fast >1.2": v > 1.2}
    ci = lambda x: [round(float(q), 3) for q in np.percentile(x, [2.5, 97.5])]; R = {"weights": W, "reselected": RW, "items": {d: len(T[d]) for d in DS3}, "cues": {}, "groups": {}}
    for m in E["recon"]:
        ref = "one configuration: full" if m.startswith("one") else "full"; D = {d: E[d][m] - E[d][ref] for d in DS3}; b = [boot(D[d], T[d], np.random.default_rng(0)) for d in DS3]; at = [float(E[d][m].mean()) for d in DS3]
        R["cues"][m] = {"ate": [round(x, 3) for x in at + [np.mean(at)]], "diff": [round(float(x), 3) for x in [*(D[d].mean() for d in DS3), np.mean([D[d].mean() for d in DS3])]], "ci": [ci(x) for x in b] + [ci(np.mean(b, 0))]}
    tr = np.concatenate([T[d] + 10**7 * i for i, d in enumerate(DS3)])
    for g in GR["recon"]:
        q = np.concatenate([GR[d][g] for d in DS3]); P = {m: np.concatenate([E[d][m] for d in DS3])[q] for m in ("full", "no world model", "no distance step", "best of 32", "straight line")}
        R["groups"][g] = {"n": [int(GR[d][g].sum()) for d in DS3], "ate": {m: round(float(p.mean()), 3) for m, p in P.items()}, "minus full": {m: [round(float((p - P["full"]).mean()), 3), *ci(boot(p - P["full"], tr[q], np.random.default_rng(0)))] for m, p in P.items() if m != "full"}}
    json.dump(R, open(out, "w"), indent=1)
    for m, r in R["cues"].items(): print(f"{m:46s}", r["ate"], "diff", r["diff"], "ci mean", r["ci"][3], "per ds", r["ci"][:3])
    for g, r in R["groups"].items(): print(g, r)


if __name__ == "__main__": main(sys.argv[1])
