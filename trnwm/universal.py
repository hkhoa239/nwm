"""One configuration for all datasets (proposal/universal_config.md); CPU only, from stored planner outputs.

Universal: the default of trnwm.final_v30, frozen before the test (weights current speed .5, W3 score 0, plan length 1, goal network 1; one error
fit pooled over the training datasets), beta 80. Speeds are in dataset steps ("step") or, stricter, in units of 0.25 m everywhere ("metre").

python -m trnwm.universal dev    # development items, set A and the slow-robot set -> runs/universal/dev.json
python -m trnwm.universal test   # test draw -> runs/universal/test.json (refuses a second run)
"""
import json
import sys

import numpy as np

from .config import METRIC_WAYPOINT_SPACING, RUNS
from .final_v30 import DEFAULT, MAT, OUT, UNIT, speed
from .fuse import bayes, cands, length
from .paper_extra import DS4, summ

D = RUNS / "universal"; err = lambda p, gt: np.sqrt(((p - gt) ** 2).sum(-1).mean(-1))


def plan(m, past, goal, u, unit):
    """m: averaged path in metres; past, goal: speeds in steps of u -> path rescaled with the default configuration, speeds in steps of unit"""
    L = length(m) / 8 / unit; v = speed("default", past * u / unit, goal * u / unit, L, None); return m * (np.clip(v, .03, None) / np.maximum(L, .03))[:, None, None]


def average(z, k, past, u):
    half = length(z["v28"][k]) / 8 / u; L = 2 * half - past; return z["v28"][k] * (L / half)[:, None, None]      # undo the rescaling of v28 (as in paper_extra)


def test3():
    """the stored test run again with the mean over the three reported datasets added (pooled3) -> test3.json; every earlier value must be identical"""
    test("test3.json"); a, b = (json.load(open(D / f)) for f in ("test.json", "test3.json")); assert all(a[k] == b[k] for k in a); print("identical to test.json")


def test(name="test.json"):
    f = D / name; assert name != "test.json" or not f.exists(), "the test draw is run once"; assert DEFAULT == (.5, 0, 1, 1); P, T, S = {}, {}, {}
    z = np.load(OUT / "new500_go_stanford.npz")                                                                     # check: reproduces the stored plans of the default configuration
    for k in range(3): assert np.abs(plan(average(z, k, z["past"], UNIT), z["past"], z["goal"], UNIT, UNIT) - z["v30"][k]).max() < 1e-3
    ref = json.load(open(OUT / "paper.json"))
    for ds in DS4:
        z = np.load(OUT / f"new500_{ds}.npz"); q = np.load(OUT / f"prior_{ds}.npz"); u, gt, a, g = METRIC_WAYPOINT_SPACING[ds], z["gt"], z["past"], z["goal"]; E = {}; add = lambda n, p: E.setdefault(n, []).append(err(p, gt))
        for k in range(3):
            m = average(z, k, a, u); pm = bayes(q[f"mu{k}"], q[f"lg{k}"], np.zeros_like(q[f"lg{k}"]), 0)
            add("universal", plan(m, a, g, u, u)); add("universal metre", plan(m, a, g, u, UNIT)); add("universal, no world model", plan(pm, a, g, u, u)); add("tuned", z["v30"][k]); add("average", m); add("current speed only", z["v28"][k]); add("pick 32", z["pick best of 32"][k])
        ln = np.zeros_like(gt); ln[..., 0] = np.arange(1, 9) * float(q["v_fit"]); add("line", ln); P[ds] = {n: np.mean(v, 0) for n, v in E.items()}; T[ds] = z["traj"]
        for a_, b_ in (("tuned", "full"), ("average", "average"), ("pick 32", "pick 32"), ("line", "line")): assert abs(P[ds][a_].mean() / MAT[ds] - ref[ds]["ate"][b_]) < 1e-5
        s = length(gt) / 8 / u < .6; S[ds] = {"n": int(s.sum()), "ate": {n: float(v[s].mean() / MAT[ds]) for n, v in P[ds].items()}}
    R = summ(P, [("universal", b) for b in ("tuned", "average", "current speed only", "pick 32", "line", "universal, no world model", "universal metre")] + [("universal metre", b) for b in ("tuned", "pick 32")], T, MAT, DS4); R["slow"] = S
    json.dump(R, open(f, "w"), indent=1); show(R)


def dev():
    R = {}
    for st in ("dev", "slow"):
        P, T = {}, {}
        for ds in DS4:
            if not (RUNS / f"v30/sig_f0_{st}_{ds}.npz").exists(): continue
            c = np.load(RUNS / f"v27/conf_{st}_{ds}.npz"); u, gt = METRIC_WAYPOINT_SPACING[ds], c["gt"]; a, g = c["past"].mean(1), np.load(RUNS / f"v30/sig_f0_{st}_{ds}.npz")["v"]; E = {}
            for mu, lg, s in cands(st, ds):
                m = bayes(mu, lg, s, 80); add = lambda n, p: E.setdefault(n, []).append(err(p, gt)); add("average", m); add("universal", plan(m, a, g, u, u)); add("universal metre", plan(m, a, g, u, UNIT)); add("current speed only", m * ((length(m) / 8 / u + a) / 2 / np.maximum(length(m) / 8 / u, .03))[:, None, None])
            P[ds] = {n: np.mean(v, 0) for n, v in E.items()}; T[ds] = c["traj"]
        R[st] = summ(P, [("universal", "average"), ("universal", "current speed only")], T, MAT, [d for d in DS4 if d in P]); print(st); show(R[st])
    json.dump(R, open(D / "dev.json", "w"), indent=1)


def nwm100():
    """NWM's 100 predefined items (development items, 77 public ones for SACSoN), descriptive; NWM units (SCAND 0.38 m) -> nwm100.json"""
    P, T = {}, {}; ref = json.load(open(OUT / "nwm100.json"))
    for ds in DS4:
        z = np.load(OUT / f"nwm100_{ds}.npz"); u, gt, a, g = METRIC_WAYPOINT_SPACING[ds], z["gt"], z["past"], z["goal"]; E = {}; add = lambda n, p: E.setdefault(n, []).append(err(p, gt))
        for k, (mu, lg, s) in enumerate(cands("nwm100", ds)):
            m = average(z, k, a, u); assert len(mu) == len(gt) and np.abs(m - bayes(mu, lg, s, 80)).max() < 2e-2; pm = bayes(mu, lg, s * 0, 0)
            add("universal", plan(m, a, g, u, u)); add("universal, no world model", plan(pm, a, g, u, u)); add("tuned", z["v30"][k]); add("average", m); add("current speed only", z["v28"][k]); add("pick 32", z["pick best of 32"][k])
        P[ds] = {n: np.mean(v, 0) for n, v in E.items()}; T[ds] = z["traj"]; assert abs(P[ds]["tuned"].mean() / u - ref[ds]["v30"]["ate"]) < 1e-6; print(ds, len(gt))
    R = summ(P, [("universal", b) for b in ("tuned", "average", "current speed only", "pick 32", "universal, no world model")], T, METRIC_WAYPOINT_SPACING, DS4); json.dump(R, open(D / "nwm100.json", "w"), indent=1); show(R)


def show(R):
    for k, v in R.items(): print(k, json.dumps(v if k == "slow" else {a: ({n: round(x, 3) for n, x in b.items()} if a == "ate" else [round(x, 3) for x in b]) for a, b in v.items()}))


if __name__ == "__main__": D.mkdir(exist_ok=True); {"dev": dev, "nwm100": nwm100, "test": test, "test3": test3}[sys.argv[1]]()
