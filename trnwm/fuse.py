"""v29 distance by Bayes' rule over four signals (proposal/distance_v29.md).

Path shape = Bayes plan, beta 80. Its length = posterior median of speed v (dataset steps/step), with
  log p(v) = a log p(current-speed estimate | v) + b log p(keypoint distance | v) + c score_W3(v) + d log Laplace(plan speed | v).
The first two likelihoods are fitted per dataset on training recordings; (a,b,c,d) per dataset on the slow set and v19 dev.

python -m trnwm.fuse curves SET DS...   # world-model score along 17 lengths of each seed's Bayes-20 path -> runs/v29/curve_<set>_<ds>.npz
python -m trnwm.fuse report             # -> runs/v29/confirm.json
"""
import json
import os
import sys

import numpy as np
from scipy.special import logsumexp

from .config import METRIC_WAYPOINT_SPACING, RUNS, TRAIN_DATASETS
from .length_net import SETS

V = np.arange(.02, 3.5, .02); SB = np.array([0, .15, .3, .45, .6, .8, 1, 1.25, 1.6, 9]); G = np.arange(.1, 1.75, .1); DS = ("scand", "sacson", "tartan", "recon")
WEIGHTS = {"scand": (1, .5, 40, .3), "sacson": (.5, .5, 40, 1), "tartan": (1, .5, 0, .3), "recon": (.5, 1, 20, 2)}


def lap(r, b): return -np.abs(r) / b - np.log(2 * b)


def likelihoods(ds):
    z = np.load(RUNS / "v27/len_train.npz"); m = z["B"] == list(TRAIN_DATASETS).index(ds); x, y = z["X"][m].astype(float), z["Y"][m]
    bi = np.digitize(y, SB) - 1; ce, bp, mp, pk = [], [], [], []; ok = x[:, 6] > 0; edges = np.quantile(x[ok, 9], [1 / 3, 2 / 3]); gi = np.digitize(x[:, 9], edges); K = {g: [] for g in range(3)}
    for b in range(len(SB) - 1):
        m = bi == b
        if m.sum() < 60: continue
        r = x[m, 3] - y[m]; md = np.median(r); ce.append(y[m].mean()); mp.append(md); bp.append(max(np.abs(r - md).mean(), .03)); pk.append((ok[m].sum() + 1) / (m.sum() + 2))
        for g in range(3):
            q = m & ok & (gi == g); r = x[q, 7] - y[q]
            if q.sum() < 30: K[g].append((np.nan,) * 3); continue
            K[g].append(max(((np.logaddexp(np.log(1 - e) + lap(r - c, s), np.log(e / 4)).sum(), c, s, e) for c in (np.median(r), 0.) for s in (.03, .05, .08, .12, .2, .3, .5) for e in (.05, .1, .2, .35, .5, .7)), key=lambda t: t[0])[1:])
    ce = np.array(ce); f = lambda a: np.interp(V, ce, a); KK = {}
    for g in range(3):
        a = np.array(K[g], float); o = np.isfinite(a[:, 0]); KK[g] = [np.interp(V, ce[o], a[o, i]) for i in range(3)] if o.any() else None
    return dict(mp=f(mp), bp=f(bp), pk=f(pk), edges=edges, K=KK)


def speed(M, w, past, pn, ok, inl, sc, L):
    a, b, c, d = w; lp = a * lap(past[:, None] - V - M["mp"], M["bp"]); k = np.zeros((len(past), len(V))); g = np.digitize(np.log1p(inl) / 3, M["edges"])
    for i in range(len(past)):
        if ok[i] and M["K"][g[i]] is not None: m, s, e = M["K"][g[i]]; k[i] = np.log(M["pk"]) + np.logaddexp(np.log(1 - e) + lap(pn[i] - V - m, s), np.log(e / 4))
        else: k[i] = np.log(1 - M["pk"])
    lp = lp + b * k + c * np.stack([np.interp(V, G, s) for s in sc]) + d * lap(L[:, None] - V, .05 + .15 * V)
    p = np.exp(lp - logsumexp(lp, 1, keepdims=True)); return V[(np.cumsum(p, 1) < .5).sum(1)]


def bayes(mu, lg, sc, beta): w = lg - logsumexp(lg, 1, keepdims=True) + beta * sc.astype(float); w = np.exp(w - logsumexp(w, 1, keepdims=True)); return (w[..., None, None] * mu).sum(1)
def length(m): return np.linalg.norm(np.diff(np.concatenate([m[:, :1] * 0, m], 1), axis=1), axis=-1).sum(1)


def cands(st, ds):
    if st in ("dev", "nwm100"): z = np.load(RUNS / ("v25/diag_" if st == "dev" else "v25/cand100_") .__add__(f"{ds}.npz"))
    else: z = np.load(RUNS / f"v28/cand_{st}_{ds}.npz")
    if st == "nwm100": return [(z[f"n{k}"][..., :16].reshape(-1, 64, 8, 2), z[f"n{k}"][..., 16], z[f"n{k}"][..., 17]) for k in range(3)]
    return [(z[f"mu{k}"], z[f"lg{k}"], z[f"sc{k}"]) for k in range(3)]


def curves(st, names):
    import torch
    from .eval_v26 import W3, Index, items_nwm100, load_calib, load_models, run_cfg, speeds
    from .goal import expert2_scores
    from .goal_table import e1_evidence
    from .planner import path_yaw_end
    (RUNS / "v29").mkdir(exist_ok=True)
    for ds in names:
        u = METRIC_WAYPOINT_SPACING[ds]; ix = Index(ds); z = dict(np.load(RUNS / SETS[st] / f"{ds}.npz")) if SETS[st] else items_nwm100(ds); z["names"] = [str(ix.idx["names"][int(i)]) for i in z["traj"]]; sp = speeds(ds, z, "NEW"); cal = load_calib(ds); S = []
        w, pr = load_models(str(W3), str(RUNS / "v24/prior_new_s0/prior.pt"), "cuda")
        for c in cands(st, ds):
            m = bayes(*c, 20); at = [0]
            def f(p_, w_, ctx):
                n = len(ctx["feat_c"]); x = torch.from_numpy(m[at[0]:at[0] + n]).float().cuda(); at[0] += n; L = length(x.cpu().numpy())
                k = torch.from_numpy(G[None] * 8 * u / np.maximum(L, .05)[:, None]).float().cuda(); q = x[:, None] * k[..., None, None]
                return (expert2_scores(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], ctx["feat_g"], ctx["cal_g"], torch.cat([q[:, :, -1], path_yaw_end(q)[..., None]], -1), w_).float().cpu().numpy(),)
            with torch.no_grad(): S.append(np.concatenate([a[0] for a in run_cfg(ds, z, cal, w, pr, f, sp, ix.train_fit_speed())[2]]))
            assert at[0] == len(m)
        mn, _, ok = e1_evidence(z["e1_est"], cal); np.savez(RUNS / "v29" / f"curve_{st}_{ds}.npz", sc=np.stack(S), pn=np.hypot(mn[:, 0], mn[:, 1]) / 8 / u, ok=ok, inl=z["e1_est"][:, 4]); print(ds, st, len(ok), flush=True)


def errors(st, ds):
    """per-item error (seeds averaged): current method, beta 80 + average (v28), this method"""
    u = METRIC_WAYPOINT_SPACING[ds]; C = np.load(RUNS / f"v27/conf_{st}_{ds}.npz"); W = np.load(RUNS / "v29" / f"curve_{st}_{ds}.npz"); M = likelihoods(ds); past = C["past"].mean(1); E = {n: [] for n in ("bayes20", "v28", "bayes80", "v29")}
    for k, c in enumerate(cands(st, ds)):
        assert np.abs(bayes(*c, 20) - C["m"][k]).max() < 1e-2; m = bayes(*c, 80); L = length(m) / 8 / u; e = lambda q: np.sqrt(((q - C["gt"]) ** 2).sum(-1).mean(-1)) / u; r = lambda l: m * (np.clip(l, .03, None) / np.maximum(L, .03))[:, None, None]
        E["bayes20"].append(e(C["m"][k])); E["bayes80"].append(e(m)); E["v28"].append(e(r((L + past) / 2))); E["v29"].append(e(r(speed(M, WEIGHTS[ds], past, W["pn"], W["ok"].astype(bool), W["inl"], W["sc"][k], L))))
    return {n: np.mean(x, 0) for n, x in E.items()}, C["traj"], C["t"].astype(int), np.stack(E["v29"]).mean(1)


def report():
    rng = np.random.default_rng(0); res = {}
    for name, ss in (("confirm", ("v20", "v22")), ("slow", ("slow",)), ("dev", ("dev",)), ("nwm100", ("nwm100",))):
        B = {}; res[name] = {}
        for ds in DS:
            P = []
            for s in ss:
                if not (RUNS / "v29" / f"curve_{s}_{ds}.npz").exists(): continue
                e, tr, t, ps = errors(s, ds); keep = np.ones(len(t), bool)
                if name == "confirm":
                    for c in ("slow", "dev"):
                        f = RUNS / f"v27/conf_{c}_{ds}.npz"
                        if f.exists(): q = np.load(f); keep &= ~((tr[:, None] == q["traj"]) & (np.abs(t[:, None] - q["t"].astype(int)) <= 12)).any(1)
                P.append(({n: x[keep] for n, x in e.items()}, tr[keep], ps))
            if not P: continue
            e = {n: np.concatenate([p[0][n] for p in P]) for n in P[0][0]}; ids, k = np.unique(np.concatenate([p[1] for p in P]), return_inverse=True); j = rng.integers(0, len(ids), (4000, len(ids))); c = np.bincount(k); r = {n: float(x.mean()) for n, x in e.items()}
            for n in ("v28", "v29"): v = np.bincount(k, e[n] - e["bayes20"])[j].sum(1) / c[j].sum(1); B.setdefault(n, []).append(v); r[n + "-bayes20"] = [r[n] - r["bayes20"], *np.percentile(v, [2.5, 97.5]).tolist()]
            r.update(items=len(k), recordings=len(ids), v29_per_seed=[p[2].tolist() for p in P]); res[name][ds] = r
        for n, v in B.items(): res[name]["mean " + n + "-bayes20"] = [float(np.mean([res[name][d][n + "-bayes20"][0] for d in DS if d in res[name]])), *np.percentile(np.mean(v, 0), [2.5, 97.5]).tolist()]
    c = res["confirm"]
    if len([d for d in DS if d in c]) == 4: res["decision"] = {n: {"H1": c[f"mean {n}-bayes20"][2] < 0, "H2_scand": c["scand"][n + "-bayes20"][2] < 0, "guard": all(c[d][n] <= 1.02 * c[d]["bayes20"] for d in DS)} for n in ("v28", "v29")}
    json.dump(res, open(RUNS / "v29/confirm.json", "w"), indent=1)
    for n, r in res.items():
        print(n)
        for k, v in r.items(): print("  ", k, {a: (np.round(b, 3).tolist() if not isinstance(b, (bool, int)) else b) for a, b in v.items()} if isinstance(v, dict) else np.round(v, 3).tolist())


if __name__ == "__main__": curves(sys.argv[2], sys.argv[3:]) if sys.argv[1] == "curves" else report()
