"""Few-shot calibration of the distance step for GO Stanford (proposal/go_calib.md). No network is trained; other datasets are untouched.

Calibration recordings: split 0 of cache/go_stanford/index.npz, only sessions (name without its last two fields) that do not occur in NWM's test
files; sessions are split at random (seed 0) into "fit" (likelihoods, speeds, scale) and "dev" (choice of the variant). "test" is a new draw.

python -m trnwm.go_calib items          # -> runs/go_calib/{fit,dev,test}/items/go_stanford.json (test: no frame shared with earlier draws)
python -m trnwm.go_calib signals SET    # GPU -> runs/go_calib/SET/sig.npz (needs SET/cache from trnwm.itemcache)
"""
import hashlib
import json
import sys

import numpy as np

from .config import DATA, RUNS

DS = "go_stanford"; OUT = RUNS / "go_calib"; UNIT = .25; MATU = .12
sess = lambda n: n.rsplit("_", 2)[0]


def items():
    from .prepare import load_index
    ix = load_index(DS); names = [str(n) for n in ix["names"]]; sp = ix["split"]; L = np.diff(ix["offsets"]); T = {sess(n) for n, s in zip(names, sp) if s == 1}
    S = sorted({sess(n) for n, s in zip(names, sp) if s == 0} - T); S = [S[i] for i in np.random.default_rng(0).permutation(len(S))]; h = len(S) * 2 // 3; G = {"fit": set(S[:h]), "dev": set(S[h:])}; used = {}
    for f in (RUNS / "v4/items_matnwm500", RUNS / "v30_test/items"):
        for n, t in json.load(open(f / f"{DS}.json"))["items"]: used.setdefault(n, []).append(t)
    for k, N, seed in (("fit", 1000, 40), ("dev", 500, 41), ("test", 500, 42)):
        ok = lambda n, s: s == 1 if k == "test" else s == 0 and sess(n) in G[k]
        W = [(n, t) for n, s, l in zip(names, sp, L) if ok(n, s) for t in range(3, l - 8) if k != "test" or all(abs(t - q) > 11 for q in used.get(n, []))]; I = []
        for j in np.random.default_rng(seed).permutation(len(W)):
            n, t = W[j]
            if all((DATA / DS / n / f"{q}.jpg").exists() for q in range(t - 3, t + 9)): I.append([n, int(t)])
            if len(I) == N: break
        p = OUT / k / "items"; p.mkdir(parents=True, exist_ok=True); h_ = hashlib.sha256(json.dumps(I).encode()).hexdigest(); f = p / f"{DS}.json"; assert not f.exists()
        json.dump({"dataset": DS, "set": k, "seed": seed, "n_windows": len(W), "items_sha256": h_, "items": I}, open(f, "w")); print(k, len(I), "windows", len(W), "recordings", len({n for n, _ in I}), "sessions", len({sess(n) for n, _ in I}), h_)


def signals(st):
    import torch

    from . import goalspeed as GS
    from .eval_v26 import W3, Index, load_calib, load_models, run_cfg, speeds
    from .fuse import length
    from .goal import expert2_scores
    from .planner import path_yaw_end
    from .speednet2 import load_gray, load_net
    f = OUT / st / "sig.npz"; assert not f.exists(), "each set is run once"
    ix = Index(DS); cal = load_calib(DS); z = dict(np.load(OUT / st / "cache" / f"{DS}.npz")); z["names"] = [str(n) for n in z["names"]]; N = len(z["t"]); sp = speeds(DS, z, "NEW"); s2, gn = load_net("all", -1), GS.load("goal", -1)
    X = torch.from_numpy(np.stack([np.stack([load_gray(DS, n, int(t) - q) for q in (3, 2, 1, 0)]) for n, t in zip(z["names"], z["t"])])); dep = lambda k: torch.from_numpy(np.nan_to_num(np.asarray(z[k], np.float32), posinf=0) * np.float32(cal["depth_scale"])); dc, dg = dep("depth_c"), dep("depth_g"); fc, fg = (torch.from_numpy(np.asarray(z[k], np.float32)) for k in ("feats_c", "feats_g"))
    with torch.no_grad(): past = torch.cat([s2(X[a:a + 100].cuda().float() / 255, dc[a:a + 100].cuda())[2] for a in range(0, N, 100)]).cpu().numpy().mean(1)
    goal = GS.infer(gn, lambda s: [X[s], dc[s], fc[s], fg[s], dg[s]], N)[0]; gt = np.stack([ix.local_path(int(i), int(t), 8)[0] for i, t in zip(z["traj"], z["t"])]); o = {"gt": gt, "past": past, "goal": goal, "traj": z["traj"], "t": z["t"]}
    scale = None if st == "fit" else float(np.load(OUT / "fit" / "scale.npy"))

    def hook(prior, res, ctx):
        lg, mu, _ = prior(*ctx["prior_in"]); mu = mu.float(); r = [mu.cpu().numpy(), lg.float().cpu().numpy()]
        for k in () if scale is None else (1., scale):
            q = mu * k; e = torch.cat([q[:, :, -1], path_yaw_end(q)[..., None]], -1); r.append(expert2_scores(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], ctx["feat_g"], ctx["cal_g"], e, res).float().cpu().numpy())
        return r
    for k in range(3):
        w, pr = load_models(str(W3), str(RUNS / f"v24/prior_new_s{k}/prior.pt"), "cuda")
        with torch.no_grad(): r = run_cfg(DS, z, cal, w, pr, hook, sp, ix.train_fit_speed())[2]
        for n, a in zip(("mu", "lg", "s1_", "sk_"), zip(*r)): o[f"{n}{k}"] = np.concatenate(a)
    if st == "fit":
        W = [np.exp(o[f"lg{k}"] - o[f"lg{k}"].max(1, keepdims=True)) for k in range(3)]; pm = np.concatenate([((w / w.sum(1, keepdims=True))[..., None, None] * o[f"mu{k}"]).sum(1) for k, w in enumerate(W)]); np.save(OUT / "fit" / "scale.npy", np.median(length(gt)) / np.median(length(pm))); print("path scale", np.load(OUT / "fit" / "scale.npy"))
    np.savez(f, **o); print(st, N, "true m/step", np.percentile(length(gt) / 8, [5, 50, 95]).round(3), "past", np.median(past), "goal", np.median(goal))


V = np.arange(.004, .40, .004); EDGE = np.array([0, .03, .06, .09, .11, .13, .15, .17, .2, 9])   # speeds in m/step
SIMPLE = {"paths": "s1_", "beta": 80, "ac": 0., "ag": 0.}                                                      # direction of the frozen method, length = median calibration speed


def model():
    """fitted on "fit": speed distribution of this robot and the error of the two speed networks given the true speed"""
    from .fuse import length
    z = np.load(OUT / "fit" / "sig.npz"); y = length(z["gt"]) / 8; m = {"v0": float(np.median(y)), "mean_line": float(z["gt"][:, -1, 0].mean() / 8)}
    m["logp"] = np.log(np.exp(-.5 * ((V[:, None] - y) / .01) ** 2).mean(1) + 1e-6); b = np.digitize(y, EDGE) - 1
    for k in ("past", "goal"):
        c = [(y[b == i].mean(), np.median(z[k][b == i] - y[b == i]), z[k][b == i]) for i in range(len(EDGE) - 1) if (b == i).sum() >= 30]; m[k] = (np.interp(V, [q[0] for q in c], [q[1] for q in c]), np.interp(V, [q[0] for q in c], [max(np.abs(q[2] - q[0] - q[1]).mean(), .01) for q in c]))
    return m


def plan(z, k, m, cfg):
    """path of prior seed k under cfg: weighted average of the paths, rescaled to the inferred speed of this robot"""
    from .fuse import bayes, lap, length
    q = bayes(z[f"mu{k}"], z[f"lg{k}"], z[f"{cfg['paths']}{k}"], cfg["beta"]); lp = np.repeat(m["logp"][None], len(q), 0)
    for n, a in (("past", cfg["ac"]), ("goal", cfg["ag"])): lp = lp + a * lap(z[n][:, None] - V - m[n][0], m[n][1])
    p = np.cumsum(np.exp(lp - lp.max(1, keepdims=True)), 1); v = V[(p < .5 * p[:, -1:]).sum(1)]; v = np.full(len(q), m["v0"]) if cfg["ac"] == cfg["ag"] == 0 else v
    return q * (8 * v / np.maximum(length(q), .02))[:, None, None]


def ate(p, gt): return np.sqrt(((p - gt) ** 2).sum(-1).mean(-1)) / MATU
def line(n, v): q = np.zeros((n, 8, 2)); q[..., 0] = np.arange(1, 9) * v; return q


def baselines(z, m):
    """frozen uncalibrated method, straight line as in the paper (mean speed of the whole pool) and at this calibration's median speed"""
    from .eval_items import Index
    from .final_v30 import speed
    from .fuse import bayes, length
    E = {}; gt = z["gt"]; r = []
    for k in range(3): q = bayes(z[f"mu{k}"], z[f"lg{k}"], z[f"s1_{k}"], 80); L = length(q) / 8 / UNIT; r.append(ate(q * (np.clip(speed(DS, z["past"] / UNIT, z["goal"] / UNIT, L, None), .03, None) / np.maximum(L, .03))[:, None, None], gt))
    E["uncalibrated"] = np.mean(r, 0); E["line (paper)"] = ate(line(len(gt), Index(DS).train_fit_speed()), gt); E["line (calibration median)"] = ate(line(len(gt), m["v0"]), gt); return E


def boot(d, tr):
    ids, k = np.unique(tr, return_inverse=True); j = np.random.default_rng(0).integers(0, len(ids), (5000, len(ids))); v = np.bincount(k, d)[j].sum(1) / np.bincount(k)[j].sum(1); return [float(d.mean()), *np.percentile(v, [2.5, 97.5]).tolist()]


def select():
    z = dict(np.load(OUT / "dev" / "sig.npz")); m = model(); R = []
    for pa in ("s1_", "sk_"):
        for be in (0, 20, 80):
            for ac in (0., .5, 1.):
                for ag in (0., .5, 1.): c = {"paths": pa, "beta": be, "ac": ac, "ag": ag}; R.append((float(np.mean([ate(plan(z, k, m, c), z["gt"]).mean() for k in range(3)])), c))
    R.sort(key=lambda r: r[0]); print("median speed", m["v0"], "scale", np.load(OUT / "fit/scale.npy")); [print(round(e, 3), c) for e, c in R[:6]]; print("..."); [print(round(e, 3), c) for e, c in R if c["ac"] == c["ag"] == 0]
    for n, e in baselines(z, m).items(): print(f"{n}: {e.mean():.3f}")
    from .fuse import length
    q = [plan(z, k, m, SIMPLE) for k in range(3)]; print("true length:", round(float(np.mean([ate(p * (length(z["gt"]) / length(p))[:, None, None], z["gt"]).mean() for p in q])), 3)); json.dump([[e, c] for e, c in R], open(OUT / "select.json", "w"), indent=1)


def report():
    cfg = json.load(open(OUT / "final.json")); z = dict(np.load(OUT / "test" / "sig.npz")); m = model(); E = baselines(z, m); P = np.stack([plan(z, k, m, cfg) for k in range(3)]); S = np.stack([ate(p, z["gt"]) for p in P]); E["calibrated"] = S.mean(0)
    cw = dict(cfg, beta=0); E["calibrated, no world model"] = np.mean([ate(plan(z, k, m, cw), z["gt"]) for k in range(3)], 0)
    R = {"config": cfg, "items": len(z["t"]), "recordings": len(np.unique(z["traj"])), "ate": {n: float(e.mean()) for n, e in E.items()}, "per_seed": S.mean(1).tolist(), **{f"calibrated - {n}": boot(E["calibrated"] - e, z["traj"]) for n, e in E.items() if n != "calibrated"}}
    json.dump(R, open(OUT / "test.json", "w"), indent=1); np.savez(OUT / "test" / "plans.npz", plans=P); print(json.dumps(R, indent=1))


def table():
    """all rows of the ablation table on the calibrated robot, from the stored outputs of the one test run (descriptive) -> table2.json, test/fig.npz"""
    from .eval_items import Index
    from .fuse import bayes, length
    cfg = json.load(open(OUT / "final.json")); z = dict(np.load(OUT / "test" / "sig.npz")); m = model(); gt = z["gt"]; sc = float(np.load(OUT / "fit/scale.npy")); i = np.arange(len(gt)); P = {}; add = lambda n, p: P.setdefault(n, []).append(p)
    for k in range(3):
        mu, lg, s = sc * z[f"mu{k}"], z[f"lg{k}"], z[f"sk_{k}"]; top = np.argsort(-lg, 1)[:, :32]; a = bayes(mu, lg, s, cfg["beta"])
        add("pick 32", mu[i, top[i, np.take_along_axis(s, top, 1).argmax(1)]]); add("average", a); add("current speed only", plan(z, k, m, dict(cfg, ac=1., ag=0.))); add("full", plan(z, k, m, cfg)); add("no world model", plan(z, k, m, dict(cfg, beta=0))); add("average, true length", a * (length(gt) / np.maximum(length(a), .02))[:, None, None])
    v = Index(DS).train_fit_speed(); P["line"] = [line(len(gt), v)]; E = {n: np.mean([ate(p, gt) for p in q], 0) for n, q in P.items()}; T = json.load(open(OUT / "test.json"))["ate"]; assert abs(E["full"].mean() - T["calibrated"]) < 1e-9 and abs(E["line"].mean() - T["line (paper)"]) < 1e-9 and abs(E["no world model"].mean() - T["calibrated, no world model"]) < 1e-9
    R = {"ate": {n: float(e.mean()) for n, e in E.items()}, **{f"full - {n}": boot(E["full"] - e, z["traj"]) for n, e in E.items() if n != "full"}}; json.dump(R, open(OUT / "table2.json", "w"), indent=1); print(json.dumps(R, indent=1))
    np.savez(OUT / "test" / "fig.npz", gt=gt, traj=z["traj"], t=z["t"], v_fit=v, mu0=sc * z["mu0"], **{"v30": np.stack(P["full"]), "pick best of 32": np.stack(P["pick 32"])})


if __name__ == "__main__": {"table": table, "items": items, "signals": lambda: signals(sys.argv[2]), "select": select, "report": report}[sys.argv[1]]()
