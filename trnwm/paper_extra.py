"""Descriptive rows for the paper with the frozen v30 models (nothing is chosen here).

python -m trnwm.paper_extra prior   # GPU: path prior outputs on the test draw -> runs/v30_test/prior_<ds>.npz
python -m trnwm.paper_extra tables  # CPU -> runs/v30_test/paper.json (test rows, contrasts), runs/v30/dev_select.json (dev, sets A and B)
"""
import json
import sys

import numpy as np

from .config import METRIC_WAYPOINT_SPACING, RUNS
from .final_v30 import ALL, DEFAULT, IC, MAT, OUT, UNIT, WEIGHTS, speed
from .fuse import bayes, length

DS4 = ("recon", "sacson", "scand", "tartan"); DS3 = DS4[:3]        # DS3: datasets reported in the paper (TartanDrive left out by the authors, 2026-12-24)


def prior():
    import torch
    from .eval_v26 import W3, Index, load_calib, load_models, run_cfg, speeds
    for ds in ALL:
        z = dict(np.load(IC / f"{ds}.npz")); ix = Index(ds); z["names"] = [str(ix.idx["names"][int(i)]) for i in z["traj"]]; sp = speeds(ds, z, "NEW"); vf = ix.train_fit_speed(); o = {"v_fit": vf}
        for k in range(3):
            w, pr = load_models(str(W3), str(RUNS / f"v24/prior_new_s{k}/prior.pt"), "cuda")
            with torch.no_grad(): r = run_cfg(ds, z, load_calib(ds), w, pr, lambda p, _, c: [x.float().cpu().numpy() for x in p(*c["prior_in"])[:2]], sp, vf)[2]
            o[f"lg{k}"], o[f"mu{k}"] = (np.concatenate([a[i] for a in r]) for i in (0, 1))
        np.savez(OUT / f"prior_{ds}.npz", **o); print(ds, "training speed", round(vf, 3), flush=True)


def boot(d, t, rng, n=5000):
    ids, k = np.unique(t, return_inverse=True); j = rng.integers(0, len(ids), (n, len(ids))); return np.bincount(k, d)[j].sum(1) / np.bincount(k)[j].sum(1)


def summ(P, contrasts, trajs, scale, sets):
    """P[ds][name] (N,) errors in metres -> means and paired contrasts per dataset and pooled over DS4"""
    rng = np.random.default_rng(0); R = {ds: {"ate": {n: float(e.mean() / scale[ds]) for n, e in P[ds].items()}} for ds in P}; pool = {}; pool3 = {}; s3 = [d for d in DS3 if d in P]
    for a, b in contrasts:
        B = {}
        for ds in P: d = (P[ds][a] - P[ds][b]) / scale[ds]; B[ds] = (d.mean(), boot(d, trajs[ds], rng)); R[ds][f"{a} - {b}"] = [float(B[ds][0]), *np.percentile(B[ds][1], [2.5, 97.5]).tolist()]
        pool[f"{a} - {b}"] = [float(np.mean([B[d][0] for d in sets])), *np.percentile(np.mean([B[d][1] for d in sets], 0), [2.5, 97.5]).tolist()]
        pool3[f"{a} - {b}"] = [float(np.mean([B[d][0] for d in s3])), *np.percentile(np.mean([B[d][1] for d in s3], 0), [2.5, 97.5]).tolist()]
    R["pooled3"] = {"ate": {n: float(np.mean([R[d]["ate"][n] for d in s3])) for n in P[s3[0]]}, **pool3}
    R["pooled"] = {"ate": {n: float(np.mean([R[d]["ate"][n] for d in sets])) for n in P[sets[0]]}, **pool}; return R


def tables():
    P, T, seeds, slow = {}, {}, {}, {}
    for ds in ALL:
        z = np.load(OUT / f"new500_{ds}.npz"); q = np.load(OUT / f"prior_{ds}.npz"); u = METRIC_WAYPOINT_SPACING[ds] if ds in WEIGHTS else UNIT; gt = z["gt"]; past = z["past"]; Lg = length(gt); e = lambda p: np.sqrt(((p - gt) ** 2).sum(-1).mean(-1)); E = {}
        add = lambda n, v: E.setdefault(n, []).append(v); rs = lambda p, l: p * (np.clip(l, .03, None) * 8 * u / np.maximum(length(p), .03 * 8 * u))[:, None, None]
        for k in range(3):
            mu, lg = q[f"mu{k}"], q[f"lg{k}"]; i = np.arange(len(mu)); pm = bayes(mu, lg, np.zeros_like(lg), 0)
            half = length(z["v28"][k]) / 8 / u; L80 = 2 * half - past; m80 = z["v28"][k] * (L80 / half)[:, None, None]                     # undo the rescaling of v28
            assert np.abs(length(m80) / 8 / u - L80).max() < 1e-3
            add("full", e(z["v30"][k])); add("current speed only", e(z["v28"][k])); add("average", e(m80)); add("pick 32", e(z["pick best of 32"][k])); add("average, true length", e(rs(m80, Lg / 8 / u)))
            add("prior top", e(mu[i, lg.argmax(1)])); add("prior mean", e(pm)); add("oracle 64", np.sqrt(((mu - gt[:, None]) ** 2).sum(-1).mean(-1)).min(1))
            W = WEIGHTS.get(ds, DEFAULT); L = length(pm) / 8 / u
            import trnwm.final_v30 as F
            keep = F.WEIGHTS.get(ds)
            if keep is not None: F.WEIGHTS[ds] = (W[0], 0, W[2], W[3])
            add("no world model", e(rs(pm, speed(ds, past, z["goal"], L, None))))
            if keep is not None: F.WEIGHTS[ds] = keep
        ln = np.zeros_like(gt); ln[..., 0] = np.arange(1, 9) * float(q["v_fit"]); add("line", e(ln))
        seeds[ds] = {n: (np.mean(v, 1) / MAT[ds]).tolist() for n, v in E.items()}; P[ds] = {n: np.mean(v, 0) for n, v in E.items()}; T[ds] = z["traj"]
        s = Lg / 8 / METRIC_WAYPOINT_SPACING[ds] < .6; slow[ds] = {"n": int(s.sum()), "ate": {n: float(v[s].mean() / MAT[ds]) for n, v in P[ds].items()} if s.sum() >= 10 else None}
    con = [("full", b) for b in ("current speed only", "average", "pick 32", "prior top", "prior mean", "no world model", "line")] + [("average", "pick 32"), ("average", "prior mean"), ("current speed only", "average")]
    R = summ(P, con, T, MAT, DS4); R["per_seed"] = seeds; R["slow"] = slow
    ref = json.load(open(OUT / "new500.json"))
    for ds in ALL: assert abs(ref[ds]["v30"]["ate_matnwm"] - R[ds]["ate"]["full"]) < 1e-6 and abs(ref[ds]["pick best of 32"]["ate_matnwm"] - R[ds]["ate"]["pick 32"]) < 1e-6
    json.dump(R, open(OUT / "paper.json", "w"), indent=1)
    for k in (*ALL, "pooled", "pooled3"): print(k, {a: round(b, 3) for a, b in R[k]["ate"].items()}); print("    ", {a: np.round(b, 3).tolist() for a, b in R[k].items() if a != "ate"})
    dev = {}
    for st, f in (("A", "v25/diag_{}.npz"), ("B", "v28/cand_v20_{}.npz")):
        P, T, D = {}, {}, {}
        for ds in DS4:
            q = np.load(RUNS / f.format(ds)); c = np.load(RUNS / f"v27/conf_{'dev' if st == 'A' else 'v20'}_{ds}.npz"); gt = c["gt"]; E, sw, da, dc, tl = {}, [], [], [], []; e = lambda p: np.sqrt(((p - gt) ** 2).sum(-1).mean(-1)); h = gt[:, -1] / np.maximum(np.linalg.norm(gt[:, -1], axis=-1, keepdims=True), 1e-6)
            for k in range(3):
                mu, lg, s = q[f"mu{k}"], q[f"lg{k}"], q[f"sc{k}"].astype(float); i = np.arange(len(mu)); rk = np.argsort(-lg, 1, kind="stable"); pick = {}
                for K in (1, 8, 16, 32, 64): t = rk[:, :K]; pick[K] = t[i, np.take_along_axis(s, t, 1).argmax(1)]; E.setdefault(f"S-{K}" if K > 1 else "prior top", []).append(e(mu[i, pick[K]]))
                E.setdefault("prior mean", []).append(e(bayes(mu, lg, s * 0, 0)))
                for b in (20, 80): E.setdefault(f"average {b}", []).append(e(bayes(mu, lg, s, b)))
                err = lambda p: mu[i, p][:, -1] - gt[:, -1]; al = lambda p: np.abs((err(p) * h).sum(-1)); cr = lambda p: np.abs(err(p)[:, 0] * h[:, 1] - err(p)[:, 1] * h[:, 0]); x = pick[32] != pick[64]; sw.append(x); da.append(np.where(x, al(pick[64]) - al(pick[32]), 0)); dc.append(np.where(x, cr(pick[64]) - cr(pick[32]), 0)); pr = np.exp(lg - lg.max(1, keepdims=True)); pr /= pr.sum(1, keepdims=True); tl.append(np.take_along_axis(pr, rk[:, 32:], 1).sum(1).mean())
            P[ds] = {n: np.mean(v, 0) for n, v in E.items()}; T[ds] = c["traj"]; D[ds] = (np.sum(sw, 0).astype(float), np.sum(da, 0), np.sum(dc, 0), float(np.mean(tl)))
        r = summ(P, [("average 80", "S-32"), ("S-32", "prior top"), ("S-64", "S-32"), ("average 80", "prior mean")], T, MAT, DS4); rng = np.random.default_rng(0)
        for n, w in (("along", 1), ("cross", 2)):
            pt, bs = [], []
            for ds in DS4: ids, k = np.unique(T[ds], return_inverse=True); j = rng.integers(0, len(ids), (5000, len(ids))); a, b = np.bincount(k, D[ds][w]), np.bincount(k, D[ds][0]); pt.append(a.sum() / b.sum()); bs.append(a[j].sum(1) / np.maximum(b[j].sum(1), 1))
            r[f"switch3 {n}"] = [float(np.mean(pt[:3])), *np.percentile(np.mean(bs[:3], 0), [2.5, 97.5]).tolist()]
            r[f"switch {n}"] = [float(np.mean(pt)), *np.percentile(np.mean(bs, 0), [2.5, 97.5]).tolist()]
        r["switched fraction"] = float(np.mean([D[d][0].mean() / 3 for d in DS4])); r["prior mass rank 33-64"] = float(np.mean([D[d][3] for d in DS4])); r["switched fraction3"] = float(np.mean([D[d][0].mean() / 3 for d in DS3])); r["prior mass rank 33-64 3"] = float(np.mean([D[d][3] for d in DS3])); dev[st] = r
        print("DEV", st, {a: round(b, 3) for a, b in r["pooled"]["ate"].items()}, {a: np.round(b, 3).tolist() for a, b in r["pooled"].items() if a != "ate"}, {a: np.round(r[a], 3).tolist() for a in ("switch along", "switch cross", "switched fraction", "prior mass rank 33-64")})
    json.dump(dev, open(RUNS / "v30/dev_select.json", "w"), indent=1)


if __name__ == "__main__": {"prior": prior, "tables": tables}[sys.argv[1]]()
