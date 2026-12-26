"""v31: the frozen v30 recipe retrained and tested on RAE-NWM's split (proposal/rae_split_v31.md).

Everything lives in a separate root (rae_root/, TRNWM_ROOT) so that the NWM-split results stay untouched; scripts/rae_split_v31.sh sets the environment.

python -m trnwm.rae_split setup              # run with the ORIGINAL root: links and split lists -> rae_root/
python -m trnwm.rae_split dev                # new development hold-out: 10% of the training recordings (v16 rule and seed)
python -m trnwm.rae_split items              # 500 test items per dataset (seed 0) and 500 development items
python -m trnwm.rae_split tables             # error fits of the current-speed estimate and goal network (v27, v30 recipes)
python -m trnwm.rae_split plan SET DS...     # SET dev|test -> runs/v31/<set>_<ds>.npz (all parts of the method, 3 prior seeds)
python -m trnwm.rae_split select             # per-dataset distance weights on the development items -> runs/v31/weights.json
python -m trnwm.rae_split report             # -> runs/v31/results.json
python -m trnwm.rae_split check DS           # ORIGINAL root: this file reproduces final_v30's stored test plans
"""
import itertools
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import torch

from . import final_v30 as F30
from .config import CACHE, METRIC_WAYPOINT_SPACING, NWM_SPLITS, ROOT, RUNS, TRAIN_DATASETS
from .fuse import G, SB, V, bayes, length

OUT = RUNS / "v31"; DS3 = ("recon", "sacson", "scand"); MAT = F30.MAT; IC = OUT / "itemcache"; UNIVERSAL = F30.DEFAULT
RAE = {"recon": 1.36, "sacson": 2.91, "scand": 1.14}                                   # published by RAE-NWM; on unreleased items
GRID = [g for g in itertools.product((0, .5, 1), (0, 20, 40), (.3, 1, 2), (0, .5, 1)) if g[0] + g[3] > 0]      # v30's grid; current speed, W3 score, plan length, goal network
err = lambda p, gt: np.sqrt(((p - gt) ** 2).sum(-1).mean(-1))


def setup():
    new = ROOT / "rae_root"; rd = lambda p: [l.strip() for l in open(p) if l.strip()]; info = {}
    def link(a, b):
        b.parent.mkdir(parents=True, exist_ok=True)
        if not b.is_symlink(): b.symlink_to(a)
    link(ROOT / "data" / "checkpoints", new / "data" / "checkpoints"); link(ROOT / "external" / "raenwm", new / "external" / "raenwm")
    for d in ("recon", "scand"): link(ROOT / "data" / "robot_nwm" / d, new / "data" / "robot_nwm" / d)
    for src in (ROOT / "data" / "robot_nwm" / "sacson", ROOT / "data" / "downloads" / "sacson_missing"):
        for p in sorted(src.iterdir()):
            if p.is_dir(): link(p, new / "data" / "robot_nwm" / "sacson" / p.name)
    strip = lambda n: re.sub(r"^(scand_bags_|random_mdps_|Bags_)", "", n)
    for ds in DS3:
        have = {}; seen = {}
        for h in sorted(os.listdir(new / "data" / "robot_nwm" / ds)): have.setdefault(strip(h) if ds == "scand" else h, []).append(h)
        for s in ("train", "test"):
            L = rd(ROOT / "external" / "raenwm" / "data_splits" / ds / s / "traj_names.txt"); m = []
            for n in L:
                h = have.get(strip(n) if ds == "scand" else n, []); assert len(h) < 2, (n, h); m += h
            seen[s] = set(m); f = new / "external" / "nwm" / "data_splits" / ds / s / "traj_names.txt"; f.parent.mkdir(parents=True, exist_ok=True); f.write_text("\n".join(m) + "\n"); info[f"{ds} {s}"] = {"listed": len(L), "available": len(m)}
        assert not seen["train"] & seen["test"]
        (new / "cache" / ds).mkdir(parents=True, exist_ok=True); (new / "cache" / ds / "camera.json").write_bytes((CACHE / ds / "camera.json").read_bytes())     # lens model of the robot, unchanged
    (new / "runs" / "v31").mkdir(parents=True, exist_ok=True); json.dump(info, open(new / "runs" / "v31" / "split.json", "w"), indent=1); print(json.dumps(info, indent=1))


def dev():
    from .prepare import load_index
    f = RUNS / "v16" / "dev_split.json"; assert not f.exists(); f.parent.mkdir(parents=True, exist_ok=True); sp = {}
    for ds in TRAIN_DATASETS:
        tr = np.where(load_index(ds)["split"] == 0)[0]; p = np.random.default_rng(16).permutation(len(tr)); sp[ds] = [int(i) for i in np.sort(tr[p[:math.ceil(.1 * len(tr))]])]; print(ds, len(sp[ds]), "of", len(tr))
    json.dump(sp, open(f, "w"))


def items():
    import hashlib
    from .items import sample
    from .prepare import load_index
    sp = json.load(open(RUNS / "v16" / "dev_split.json"))
    for ds in DS3:
        sample(ds, 500, OUT / "items_test", 8, 0)
        ix = load_index(ds); off = ix["offsets"]; w = [(i, t) for i in sp[ds] for t in range(3, int(off[i + 1] - off[i]) - 8)]; w = [w[k] for k in np.random.default_rng(1).permutation(len(w))[:500]]
        L = [[str(ix["names"][i]), int(t)] for i, t in w]; f = OUT / "items_dev" / f"{ds}.json"; f.parent.mkdir(exist_ok=True)
        json.dump({"dataset": ds, "rule": "uniform over windows of the development recordings, seed 1", "items": L, "items_sha256": hashlib.sha256(json.dumps(L, separators=(",", ":")).encode()).hexdigest()}, open(f, "w"))


@torch.no_grad()
def tables():
    """runs/v27/len_train.npz (columns 0-3 only: past steps and their mean) and runs/v30/lik_f0.npz, as for v30"""
    from . import goalspeed as GS
    from .prepare import load_index
    from .speednet2 import Data, folds, load_net, stack
    nets = [load_net("all", k) for k in range(3)]; X, Y, B = [], [], []
    for di, ds in enumerate(TRAIN_DATASETS):
        u = METRIC_WAYPOINT_SPACING[ds]; f = folds(ds); ix = load_index(ds); off = ix["offsets"]; rows = np.load(CACHE / ds / "rows.npz")["rows"]; cr, gr = np.load(CACHE / ds / "e1_train.npz")["rows"].T; cu = rows[cr]; hor = rows[gr, 1] - cu[:, 1]
        D = Data(ds, f >= 0); g = off[cu[:, 0]] + cu[:, 1]; past = np.full((len(g), 3), np.nan); v = np.load(CACHE / ds / "speednet2_train.npz")["v"]
        for k in range(3):
            j = np.where((f[cu[:, 0]] == k) & (cu[:, 1] >= 3))[0]
            for a in range(0, len(j), 512):
                q = j[a:a + 512]; d = torch.from_numpy(np.nan_to_num(np.stack([D.d[r] for r in cr[q]]).astype(np.float32), posinf=0) * D.s); past[q] = nets[k](stack(D.m, g[q]).cuda().float() / 255, d.cuda())[2].cpu().numpy() / u
        c = np.r_[0, np.cumsum(np.r_[np.linalg.norm(np.diff(ix["positions"], axis=0), axis=1), 0])]; y = (c[g + hor] - c[g]) / hor / u; ke = np.isfinite(past[:, 0]) & np.isfinite(v) & (hor >= 4) & (hor <= 16)
        X.append(np.c_[past, past.mean(1)][ke]); Y.append(y[ke]); B.append(np.full(ke.sum(), di)); print(ds, ke.sum(), flush=True)
    (RUNS / "v27").mkdir(exist_ok=True); np.savez(RUNS / "v27" / "len_train.npz", X=np.concatenate(X).astype(np.float32), Y=np.concatenate(Y), B=np.concatenate(B)); net = GS.load("goal", 0); o = {}
    for ds in TRAIN_DATASETS:
        D = GS.Pairs(ds, folds(ds) == 0); u = METRIC_WAYPOINT_SPACING[ds]; rng = np.random.default_rng(1); y = D.v / u; b = np.digitize(y, SB) - 1; j = np.sort(np.concatenate([rng.permutation(np.where(b == k)[0])[:500] for k in range(9)])); r = GS.infer(net, lambda sl: D.get(j[sl]), len(j))[0] / u - y[j]; ce, md, bb = [], [], []
        for k in range(9):
            q = b[j] == k
            if q.sum() >= 30: ce.append(y[j][q].mean()); md.append(np.median(r[q])); bb.append(max(np.abs(r[q] - md[-1]).mean(), .03))
        o[ds + "_m"] = np.interp(V, ce, md); o[ds + "_b"] = np.interp(V, ce, bb)
    np.savez(RUNS / "v30" / "lik_f0.npz", **o)
    z = np.load(RUNS / "v27" / "len_train.npz"); rng = np.random.default_rng(0); K = range(len(TRAIN_DATASETS)); n = np.bincount(z["B"]).min(); j = np.concatenate([rng.permutation(np.where(z["B"] == i)[0])[:n] for i in K]); mc, bc = F30.binned(z["X"][j, 3].astype(float), z["Y"][j]); E, Y = [], []
    for ds in TRAIN_DATASETS:
        D = GS.Pairs(ds, folds(ds) == 0); u = METRIC_WAYPOINT_SPACING[ds]; y = D.v / u; b = np.digitize(y, SB) - 1; j = np.sort(np.concatenate([rng.permutation(np.where(b == k)[0])[:400] for k in range(9)])); E.append(GS.infer(net, lambda s: D.get(j[s]), len(j))[0] / u); Y.append(y[j])
    mg, bg = F30.binned(np.concatenate(E), np.concatenate(Y)); np.savez(RUNS / "v30" / "pooled.npz", mc=mc, bc=bc, mg=mg, bg=bg)


def lik(ds):
    """likelihoods() of trnwm.fuse, current-speed part only (the keypoint part is not used by v30)"""
    z = np.load(RUNS / "v27" / "len_train.npz"); m = z["B"] == list(TRAIN_DATASETS).index(ds); mp, bp = F30.binned(z["X"][m, 3].astype(float), z["Y"][m]); Q = np.load(RUNS / "v30" / "lik_f0.npz"); return mp, bp, Q[ds + "_m"], Q[ds + "_b"]


def pooled_lik(): p = np.load(RUNS / "v30" / "pooled.npz"); return p["mc"], p["bc"], p["mg"], p["bg"]


def speed(w, M, past, goal, L, sc):
    """final_v30.speed with explicit weights and error fits"""
    from .fuse import lap
    a, c, d, g = w; mc, bc, mg, bg = M; x = a * lap(past[:, None] - V - mc, bc) + d * lap(L[:, None] - V, .05 + .15 * V) + g * lap(goal[:, None] - V - mg, bg)
    if c: x = x + c * np.stack([np.interp(V, G, s) for s in sc])
    p = np.cumsum(np.exp(x - x.max(1, keepdims=True)), 1); return V[(p < .5 * p[:, -1:]).sum(1)]


@torch.no_grad()
def parts(ds, z):
    """every quantity final_v30.run computes, before the distance weights"""
    from . import goalspeed as GS
    from .collect_cands import score
    from .eval_v26 import W3, Index, load_calib, load_models, run_cfg, speeds
    from .goal import expert2_scores
    from .planner import path_yaw_end
    from .speednet2 import load_gray, load_net
    s2, gn = load_net("all", -1), GS.load("goal", -1); u = METRIC_WAYPOINT_SPACING[ds]; ix = Index(ds); cal = load_calib(ds); z["names"] = [str(ix.idx["names"][int(i)]) for i in z["traj"]]; sp = speeds(ds, z, "NEW"); N = len(z["t"])
    X = torch.from_numpy(np.stack([np.stack([load_gray(ds, n, int(t) - q) for q in (3, 2, 1, 0)]) for n, t in zip(z["names"], z["t"])])); dep = lambda k: torch.from_numpy(np.nan_to_num(np.asarray(z[k], np.float32), posinf=0) * np.float32(cal["depth_scale"])); dc, dg = dep("depth_c"), dep("depth_g"); fc, fg = (torch.from_numpy(np.asarray(z[k], np.float32)) for k in ("feats_c", "feats_g"))
    past = torch.cat([s2(X[a:a + 100].cuda().float() / 255, dc[a:a + 100].cuda())[2] for a in range(0, N, 100)]).cpu().numpy().mean(1) / u; goal = GS.infer(gn, lambda s: [X[s], dc[s], fc[s], fg[s], dg[s]], N)[0] / u
    o = dict(gt=np.stack([ix.local_path(int(i), int(t), 8)[0] for i, t in zip(z["traj"], z["t"])]), traj=z["traj"], t=z["t"], past=past, goal=goal, v_fit=ix.train_fit_speed())
    for k in range(3):
        w, pr = load_models(str(W3), str(RUNS / f"v24/prior_new_s{k}/prior.pt"), "cuda"); assert w is not None and pr is not None; go = lambda h: run_cfg(ds, z, cal, w, pr, h, sp, ix.train_fit_speed())[2]
        r = go(score); mu, lg, s = (np.concatenate([a[i] for a in r]) for i in range(3)); b20 = bayes(mu, lg, s, 20); at = [0]
        def curve(p_, w_, ctx):
            n = len(ctx["feat_c"]); x = torch.from_numpy(b20[at[0]:at[0] + n]).float().cuda(); at[0] += n; q = x[:, None] * torch.from_numpy(G[None] * 8 * u / np.maximum(length(x.cpu().numpy()), .05)[:, None]).float().cuda()[..., None, None]
            return (expert2_scores(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], ctx["feat_g"], ctx["cal_g"], torch.cat([q[:, :, -1], path_yaw_end(q)[..., None]], -1), w_).float().cpu().numpy(),)
        o.update({f"mu{k}": mu, f"lg{k}": lg, f"s{k}": s, f"sc{k}": np.concatenate([a[0] for a in go(curve)])})
    return o


def sized(z, k, w, M, u, m=None):
    m = bayes(z[f"mu{k}"], z[f"lg{k}"], z[f"s{k}"], 80) if m is None else m; L = length(m) / 8 / u; return m * (np.clip(speed(w, M, z["past"], z["goal"], L, z[f"sc{k}"]), .03, None) / np.maximum(L, .03))[:, None, None]


def plan(st, names):
    for ds in names:
        f = OUT / f"{st}_{ds}.npz"; assert not f.exists(), f"{f} exists: each set is run once"; assert st == "dev" or (OUT / "weights.json").exists(), "weights must be fixed before the test"
        np.savez(f, **parts(ds, dict(np.load(IC / st / f"{ds}.npz")))); print(st, ds, "done", flush=True)


def check(ds):
    z = parts(ds, dict(np.load(RUNS / "v30_test" / "itemcache" / f"{ds}.npz"))); ref = np.load(RUNS / "v30_test" / f"new500_{ds}.npz"); u = METRIC_WAYPOINT_SPACING[ds]
    a, b = lik(ds), F30.lik(ds); print("error fits equal", [float(np.abs(x - y).max()) for x, y in zip(a, b)]); p = np.stack([sized(z, k, F30.WEIGHTS[ds], b, u) for k in range(3)]); d = np.abs(p - ref["v30"]); print(ds, "max difference to stored plans (m)", float(d.max()), "ATE", err(p, ref["gt"]).mean() / MAT[ds], err(ref["v30"], ref["gt"]).mean() / MAT[ds])


def select():
    W = {}
    for ds in DS3:
        z = np.load(OUT / f"dev_{ds}.npz"); u = METRIC_WAYPOINT_SPACING[ds]; M = lik(ds); B = [bayes(z[f"mu{k}"], z[f"lg{k}"], z[f"s{k}"], 80) for k in range(3)]; slow = length(z["gt"]) / 8 / u < .6
        E = np.stack([np.mean([err(sized(z, k, w, M, u, B[k]), z["gt"]) for k in range(3)], 0) for w in GRID]) / MAT[ds]; i = int(E.mean(1).argmin()); un = np.mean([err(sized(z, k, UNIVERSAL, pooled_lik(), u, B[k]), z["gt"]) for k in range(3)]) / MAT[ds]
        W[ds] = {"weights": GRID[i], "dev_ate": float(E[i].mean()), "dev_ate_universal": float(un), "v30_weights": F30.WEIGHTS[ds], "dev_ate_v30_weights": float(E[GRID.index(F30.WEIGHTS[ds])].mean()), "slow_items": int(slow.sum())}; print(ds, W[ds], flush=True)
    f = OUT / "weights.json"; assert not f.exists(); json.dump(W, open(f, "w"), indent=1)


def report():
    from .paper_extra import boot
    rng = np.random.default_rng(0); W = json.load(open(OUT / "weights.json")); R, BS = {}, {}
    for ds in DS3:
        z = np.load(OUT / f"test_{ds}.npz"); gt, u = z["gt"], METRIC_WAYPOINT_SPACING[ds]; P = {}; add = lambda n, p: P.setdefault(n, []).append(err(p, gt) / MAT[ds])
        for k in range(3):
            mu, lg, s = z[f"mu{k}"], z[f"lg{k}"], z[f"s{k}"]; I = np.arange(len(gt)); top = np.argsort(-lg, 1)[:, :32]; o = np.argsort(-s, 1)[:, :3]
            add("PolarNWM", sized(z, k, tuple(W[ds]["weights"]), lik(ds), u)); add("PolarNWM, one configuration", sized(z, k, UNIVERSAL, pooled_lik(), u)); add("PolarNWM, v30 weights", sized(z, k, F30.WEIGHTS[ds], lik(ds), u))
            add("prior average, no world model", bayes(mu, lg, s, 0)); add("pick best of 32", mu[I, np.take_along_axis(top, np.take_along_axis(s, top, 1).argmax(1)[:, None], 1)[:, 0]]); add("mean of top 3", np.take_along_axis(mu, o[..., None, None], 1).mean(1))
        ln = np.zeros_like(gt); ln[..., 0] = np.arange(1, 9) * float(z["v_fit"]); add("straight line", ln); E = {n: np.mean(v, 0) for n, v in P.items()}; b = boot(E["PolarNWM"], z["traj"], rng)
        R[ds] = {"items": len(gt), "recordings": len(np.unique(z["traj"])), "weights": W[ds]["weights"], "ate": {n: float(v.mean()) for n, v in E.items()}, "ate per seed": [float(v.mean()) for v in P["PolarNWM"]], "ci": np.percentile(b, [2.5, 97.5]).tolist(), "RAE-NWM published": RAE[ds]}
    R["mean of 3"] = {n: float(np.mean([R[d]["ate"][n] for d in DS3])) for n in R["recon"]["ate"]}; R["mean of 3"]["RAE-NWM published"] = float(np.mean(list(RAE.values())))
    json.dump(R, open(OUT / "results.json", "w"), indent=1); print(json.dumps(R, indent=1))


if __name__ == "__main__":
    a = sys.argv[1:]; {"plan": lambda: plan(a[1], a[2:]), "check": lambda: check(a[1])}.get(a[0], globals().get(a[0]))()
