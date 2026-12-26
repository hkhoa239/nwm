"""Frozen v30 method and its single run on a fresh 500-item draw (proposal/test500_v30.md).

Direction: mean of the prior's 64 paths, weight ~ prior probability x exp(80 x W3 score).
Distance: that path rescaled to the posterior median speed given current-speed estimate, goal network, plan length and W3 score along the path.

python -m trnwm.final_v30 pooled          # default likelihoods for a robot without its own data -> runs/v30/pooled.npz
python -m trnwm.final_v30 run SET DS...   # SET: nwm100 | new500 -> runs/v30_test/<set>_<ds>.npz
python -m trnwm.final_v30 report SET      # -> runs/v30_test/<set>.json
"""
import json
import sys

import numpy as np
import torch

from .config import METRIC_WAYPOINT_SPACING, RUNS, TRAIN_DATASETS
from .fuse import G, SB, V, bayes, lap, length, likelihoods

OUT = RUNS / "v30_test"; IC = RUNS / "v30_test" / "itemcache"; ALL = ("recon", "scand", "sacson", "tartan", "go_stanford")
WEIGHTS = {"scand": (.5, 0, .3, .5), "sacson": (.5, 40, 2, .5), "tartan": (1, 0, 1, 1), "recon": (.5, 20, 2, .5)}        # current speed, W3 score, plan length, goal network
DEFAULT = (.5, 0, 1, 1); UNIT = .25                                                                                     # robot without its own weights: speeds in units of 0.25 m/step
MAT = {"recon": .25, "sacson": .255, "scand": .36, "tartan": .72, "go_stanford": .12}


def lik(ds):
    if ds in WEIGHTS: M = likelihoods(ds); Q = np.load(RUNS / "v30/lik_f0.npz"); return M["mp"], M["bp"], Q[ds + "_m"], Q[ds + "_b"]
    p = np.load(RUNS / "v30/pooled.npz"); return p["mc"], p["bc"], p["mg"], p["bg"]


def binned(est, y):
    ce, md, b = [], [], []; k = np.digitize(y, SB) - 1
    for i in range(len(SB) - 1):
        q = k == i
        if q.sum() >= 60: r = est[q] - y[q]; ce.append(y[q].mean()); md.append(np.median(r)); b.append(max(np.abs(r - md[-1]).mean(), .03))
    return np.interp(V, ce, md), np.interp(V, ce, b)


def pooled():
    """equal number of pairs per training dataset, dataset steps as in training"""
    from .goalspeed import Pairs, folds, infer, load
    z = np.load(RUNS / "v27/len_train.npz"); rng = np.random.default_rng(0); n = np.bincount(z["B"]).min(); j = np.concatenate([rng.permutation(np.where(z["B"] == i)[0])[:n] for i in range(4)]); mc, bc = binned(z["X"][j, 3].astype(float), z["Y"][j]); net = load("goal", 0); E, Y = [], []
    for ds in TRAIN_DATASETS:
        D = Pairs(ds, folds(ds) == 0); u = METRIC_WAYPOINT_SPACING[ds]; y = D.v / u; b = np.digitize(y, SB) - 1; j = np.sort(np.concatenate([rng.permutation(np.where(b == k)[0])[:400] for k in range(9)])); E.append(infer(net, lambda s: D.get(j[s]), len(j))[0] / u); Y.append(y[j])
    mg, bg = binned(np.concatenate(E), np.concatenate(Y)); np.savez(RUNS / "v30/pooled.npz", mc=mc, bc=bc, mg=mg, bg=bg)


def speed(ds, past, goal, L, sc):
    """all speeds in steps/step of the unit used for ds -> posterior median"""
    a, c, d, g = WEIGHTS.get(ds, DEFAULT); mc, bc, mg, bg = lik(ds)
    x = a * lap(past[:, None] - V - mc, bc) + d * lap(L[:, None] - V, .05 + .15 * V) + g * lap(goal[:, None] - V - mg, bg)
    if c: x = x + c * np.stack([np.interp(V, G, s) for s in sc])
    p = np.cumsum(np.exp(x - x.max(1, keepdims=True)), 1); return V[(p < .5 * p[:, -1:]).sum(1)]


@torch.no_grad()
def run(st, names):
    from . import goalspeed as GS
    from .collect_cands import score
    from .eval_s32 import items_nwm100
    from .eval_v26 import W3, Index, load_calib, load_models, run_cfg, speeds
    from .goal import expert2_scores
    from .planner import path_yaw_end
    from .speednet2 import load_gray, load_net
    OUT.mkdir(exist_ok=True); s2, gn = load_net("all", -1), GS.load("goal", -1)
    for ds in names:
        f = OUT / f"{st}_{ds}.npz"; assert not f.exists(), f"{f} exists: each set is run once"
        u = METRIC_WAYPOINT_SPACING[ds] if ds in WEIGHTS else UNIT; ix = Index(ds); cal = load_calib(ds); z = items_nwm100(ds) if st == "nwm100" else dict(np.load(IC / f"{ds}.npz")); z["names"] = [str(ix.idx["names"][int(i)]) for i in z["traj"]]; sp = speeds(ds, z, "NEW"); N = len(z["t"])
        X = torch.from_numpy(np.stack([np.stack([load_gray(ds, n, int(t) - q) for q in (3, 2, 1, 0)]) for n, t in zip(z["names"], z["t"])])); dep = lambda k: torch.from_numpy(np.nan_to_num(np.asarray(z[k], np.float32), posinf=0) * np.float32(cal["depth_scale"])); dc, dg = dep("depth_c"), dep("depth_g"); fc, fg = (torch.from_numpy(np.asarray(z[k], np.float32)) for k in ("feats_c", "feats_g"))
        past = torch.cat([s2(X[a:a + 100].cuda().float() / 255, dc[a:a + 100].cuda())[2] for a in range(0, N, 100)]).cpu().numpy().mean(1) / u; goal = GS.infer(gn, lambda s: [X[s], dc[s], fc[s], fg[s], dg[s]], N)[0] / u
        gt = np.stack([ix.local_path(int(i), int(t), 8)[0] for i, t in zip(z["traj"], z["t"])]); P = {n: [] for n in ("v30", "v28", "bayes20", "pick best of 32")}; W = {"past": past, "goal": goal}
        for k in range(3):
            w, pr = load_models(str(W3), str(RUNS / f"v24/prior_new_s{k}/prior.pt"), "cuda"); go = lambda h: run_cfg(ds, z, cal, w, pr, h, sp, ix.train_fit_speed())[2]
            r = go(score); mu, lg, s = (np.concatenate([a[i] for a in r]) for i in range(3)); b20, m = bayes(mu, lg, s, 20), bayes(mu, lg, s, 80); L = length(m) / 8 / u; sc = None
            if WEIGHTS.get(ds, DEFAULT)[1]:
                at = [0]
                def curve(p_, w_, ctx):
                    n = len(ctx["feat_c"]); x = torch.from_numpy(b20[at[0]:at[0] + n]).float().cuda(); at[0] += n; q = x[:, None] * torch.from_numpy(G[None] * 8 * u / np.maximum(length(x.cpu().numpy()), .05)[:, None]).float().cuda()[..., None, None]
                    return (expert2_scores(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], ctx["feat_g"], ctx["cal_g"], torch.cat([q[:, :, -1], path_yaw_end(q)[..., None]], -1), w_).float().cpu().numpy(),)
                sc = np.concatenate([a[0] for a in go(curve)])
            sz = lambda l: m * (np.clip(l, .03, None) / np.maximum(L, .03))[:, None, None]; top = np.argsort(-lg, 1)[:, :32]; best = np.take_along_axis(top, np.take_along_axis(s, top, 1).argmax(1)[:, None], 1)[:, 0]
            P["v30"].append(sz(speed(ds, past, goal, L, sc))); P["v28"].append(sz((L + past) / 2)); P["bayes20"].append(b20); P["pick best of 32"].append(mu[np.arange(N), best])
        np.savez(f, gt=gt, traj=z["traj"], t=z["t"], **W, **{n: np.stack(v) for n, v in P.items()}); print(st, ds, N, flush=True)


def report(st):
    rng = np.random.default_rng(0); res = {}; B = {}; M4 = {}; names = ("v30", "v28", "bayes20", "pick best of 32")
    for ds in ALL:
        if not (OUT / f"{st}_{ds}.npz").exists(): continue
        z = np.load(OUT / f"{st}_{ds}.npz"); E = {n: np.sqrt(((z[n] - z["gt"][None]) ** 2).sum(-1).mean(-1)) for n in names}; u, w = METRIC_WAYPOINT_SPACING[ds], MAT[ds]; ids, k = np.unique(z["traj"], return_inverse=True); j = rng.integers(0, len(ids), (5000, len(ids))); c = np.bincount(k)
        r = {"items": len(k), "recordings": len(ids), "true_speed_m": float(length(z["gt"]).mean() / 8)}
        for n in names: r[n] = {"ate": float(E[n].mean() / u), "ate_matnwm": float(E[n].mean() / w), "ate_m": float(E[n].mean()), "per_seed_matnwm": (E[n].mean(1) / w).tolist()}
        for n in names[1:]: d = (E["v30"] - E[n]).mean(0) / w; v = np.bincount(k, d)[j].sum(1) / c[j].sum(1); r["v30-" + n] = [float(d.mean()), *np.percentile(v, [2.5, 97.5]).tolist()]; B.setdefault(n, {})[ds] = v; M4.setdefault(n, {})[ds] = d.mean()
        sl = length(z["gt"]) / 8 / u < .6
        if sl.sum() >= 10: r["slow items (<0.6)"] = {"n": int(sl.sum()), **{n: float(E[n].mean(0)[sl].mean() / w) for n in names}}
        res[ds] = r
    four = [d for d in ALL[:4] if d in res]; res["mean of 4 datasets"] = {**{n: float(np.mean([res[d][n]["ate_matnwm"] for d in four])) for n in names}, **{"v30-" + n: [float(np.mean([M4[n][d] for d in four])), *np.percentile(np.mean([B[n][d] for d in four], 0), [2.5, 97.5]).tolist()] for n in B}}
    json.dump(res, open(OUT / f"{st}.json", "w"), indent=1); fm = lambda x: json.loads(json.dumps(x), parse_float=lambda s: round(float(s), 3))
    for d, r in res.items(): print(d, *[f"\n    {k}: {v}" for k, v in fm(r).items()])


if __name__ == "__main__":
    {"pooled": pooled, "report": lambda: report(sys.argv[2]), "run": lambda: run(sys.argv[2], sys.argv[3:])}[sys.argv[1]]()
