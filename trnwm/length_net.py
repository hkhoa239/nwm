"""v27 learned plan length (proposal/length_v27.md): rescale the Bayes plan to the average of its own length and a predicted length.

python -m trnwm.length_net fit            # runs/v27/len_train.npz -> runs/v27/length.pt
python -m trnwm.length_net plans DS...    # Bayes plans + predicted speeds, prior seeds 0-2 -> runs/v27/conf_<set>_<ds>.npz
python -m trnwm.length_net report         # -> runs/v27/confirm.json
"""
import json
import sys

import numpy as np
import torch
import torch.nn as nn

from .config import METRIC_WAYPOINT_SPACING, RUNS
from .speednet2 import BINS, items_speed2, load_gray, load_net

OUT = RUNS / "v27"
SETS = {"v20": "v20/itemcache_dev", "v22": "v22/itemcache_dev", "slow": "v27/itemcache_slow", "dev": "v19/itemcache_dev", "nwm100": None}
DS = ("recon", "scand", "sacson", "tartan")


def feats(past, new, sd):
    """past (n,3), future speed, sd, all in dataset steps per step"""
    return np.stack([*past.T, past.mean(1), new, np.log(sd)], 1).astype(np.float32)


def mlp(): return nn.Sequential(nn.Linear(6, 64), nn.GELU(), nn.Dropout(.1), nn.Linear(64, 64), nn.GELU(), nn.Linear(64, 1)).cuda()


def fit(gamma=.75, steps=2500):
    z = np.load(OUT / "len_train.npz"); X, Y, B = z["X"][:, :6], z["Y"], z["B"]; mu, sd = X.mean(0), X.std(0) + 1e-6; w = np.zeros(len(Y)); S = []
    for d in np.unique(B):
        m = B == d; b = np.digitize(Y[m], BINS); v = np.bincount(b, minlength=11)[b].astype(float) ** -gamma; w[m] = v / v.sum()
    x, y, W = torch.from_numpy(X).float().cuda(), torch.from_numpy(Y).float().cuda(), torch.from_numpy(w).cuda(); A = (x - torch.from_numpy(mu).cuda()) / torch.from_numpy(sd).cuda()
    for s in range(3):
        torch.manual_seed(s); n = mlp(); o = torch.optim.AdamW(n.parameters(), 1e-3, weight_decay=.05); c = torch.optim.lr_scheduler.CosineAnnealingLR(o, steps)
        for _ in range(steps):
            j = torch.multinomial(W, 2048, True); l = (x[j, 3] + .3 * n(A[j])[:, 0] - y[j]).abs().mean(); o.zero_grad(); l.backward(); o.step(); c.step()
        S.append(n.state_dict())
    torch.save({"nets": S, "mu": torch.from_numpy(mu), "sd": torch.from_numpy(sd), "gamma": gamma}, OUT / "length.pt")


@torch.no_grad()
def predict(X):
    c = torch.load(OUT / "length.pt", map_location="cuda", weights_only=True); x = torch.from_numpy(X).float().cuda(); r = []
    for s in c["nets"]: n = mlp().eval(); n.load_state_dict(s); r.append(x[:, 3] + .3 * n((x - c["mu"]) / c["sd"])[:, 0])
    return torch.stack(r).mean(0).cpu().numpy()


def rescale(m, L, l): return m * (np.clip(l, .03, None) / np.maximum(L, .03))[:, None, None]


@torch.no_grad()
def plans(names):
    from .eval_v26 import W3, Index, items_nwm100, load_calib, load_models, run_cfg, speeds
    from .simple_planner import bayes_plan
    net = load_net("all", -1)
    for ds in names:
        u = METRIC_WAYPOINT_SPACING[ds]; cal = load_calib(ds); ix = Index(ds)
        for st, p in SETS.items():
            if p and not (RUNS / p / f"{ds}.npz").exists(): continue
            z = dict(np.load(RUNS / p / f"{ds}.npz")) if p else items_nwm100(ds); z["names"] = [str(ix.idx["names"][int(i)]) for i in z["traj"]]
            v, s, _ = items_speed2(ds, z); old = speeds(ds, z, "NEW")
            I = torch.from_numpy(np.stack([np.stack([load_gray(ds, n, int(t) - q) for q in (3, 2, 1, 0)]) for n, t in zip(z["names"], z["t"])])); d = torch.from_numpy(np.nan_to_num(z["depth_c"].astype(np.float32), posinf=0) * cal["depth_scale"])
            past = torch.cat([net(I[a:a + 100].cuda().float() / 255, d[a:a + 100].cuda())[2] for a in range(0, len(I), 100)]).cpu().numpy() / u; M = []
            for k in range(3):
                w, pr = load_models(str(W3), str(RUNS / f"v24/prior_new_s{k}/prior.pt"), "cuda")
                r = run_cfg(ds, z, cal, w, pr, lambda P, W, c: (bayes_plan(P, W, c)[0].float().cpu().numpy(),), old, ix.train_fit_speed())[2]; M.append(np.concatenate([a[0] for a in r]))
            gt = np.stack([ix.local_path(int(i), int(t), 8)[0] for i, t in zip(z["traj"], z["t"])])
            np.savez(OUT / f"conf_{st}_{ds}.npz", m=np.stack(M), past=past, pred=predict(feats(past, v / u, s / u)), gt=gt, traj=z["traj"], t=z["t"]); print(ds, st, len(gt), flush=True)


def report():
    rng = np.random.default_rng(0); res = {}; E = {}
    q = {(s, d): dict(np.load(OUT / f"conf_{s}_{d}.npz")) for s in SETS for d in DS if (OUT / f"conf_{s}_{d}.npz").exists()}
    for (s, d), z in q.items():
        u = METRIC_WAYPOINT_SPACING[d]; e = {n: [] for n in ("plan", "average", "learned")}
        for m in z["m"]:
            L = np.linalg.norm(np.diff(np.concatenate([m[:, :1] * 0, m], 1), axis=1), axis=-1).sum(1) / 8 / u
            for n, l in (("plan", L), ("average", (L + z["past"].mean(1)) / 2), ("learned", (L + z["pred"]) / 2)): e[n].append(np.sqrt(((rescale(m, L, l) - z["gt"]) ** 2).sum(-1).mean(-1)) / u)
        keep = np.ones(len(z["t"]), bool)
        if s in ("v20", "v22"):
            for c in ("slow", "dev"):
                if (c, d) in q: keep &= ~((z["traj"][:, None] == q[c, d]["traj"]) & (np.abs(z["t"][:, None].astype(int) - q[c, d]["t"].astype(int)) <= 12)).any(1)
        E[s, d] = ({n: np.mean(x, 0)[keep] for n, x in e.items()}, z["traj"][keep], np.stack(e["learned"])[:, keep].mean(1) - np.stack(e["plan"])[:, keep].mean(1))
    for name, ss in (("confirm", ("v20", "v22")), ("slow", ("slow",)), ("dev", ("dev",)), ("nwm100", ("nwm100",))):
        B = {}; res[name] = {}
        for d in DS:
            p = [E[s, d] for s in ss if (s, d) in E]
            if not p: continue
            e = {n: np.concatenate([x[0][n] for x in p]) for n in p[0][0]}; ids, k = np.unique(np.concatenate([x[1] for x in p]), return_inverse=True); j = rng.integers(0, len(ids), (4000, len(ids))); c = np.bincount(k); r = {n: float(x.mean()) for n, x in e.items()}
            for b in ("plan", "average"): v = np.bincount(k, e["learned"] - e[b])[j].sum(1) / c[j].sum(1); B.setdefault(b, []).append(v); r["learned-" + b] = [r["learned"] - r[b], *np.percentile(v, [2.5, 97.5]).tolist()]
            r.update(items=len(k), recordings=len(ids), per_seed={s: E[s, d][2].tolist() for s in ss if (s, d) in E}); res[name][d] = r
        for b, v in B.items(): res[name]["mean learned-" + b] = [float(np.mean([r["learned-" + b][0] for k, r in res[name].items() if k in DS])), *np.percentile(np.mean(v, 0), [2.5, 97.5]).tolist()]
    c = res["confirm"]; h1 = c["mean learned-plan"][2] < 0; g = all(c[d]["learned"] <= 1.02 * c[d]["plan"] for d in DS); res["decision"] = {"H1": h1, "H2_scand": c["scand"]["learned-plan"][2] < 0, "guard": g, "adopt": h1 and g}
    json.dump(res, open(OUT / "confirm.json", "w"), indent=1)
    for n, r in res.items(): print(n, *[f"\n   {k} " + json.dumps(v if not isinstance(v, dict) else {a: b for a, b in v.items() if a != 'per_seed'}, default=str) for k, v in r.items()])


if __name__ == "__main__":
    {"fit": fit, "report": report}[sys.argv[1]]() if sys.argv[1] != "plans" else plans(sys.argv[2:])
